"""Part 2 — p11_fast_core parity + liveness gates.

Contract (6-part mandate, Part 2):
  * `p11_fast_core` COMPILED and ACTIVE (backend pyo3|ctypes here),
  * every kernel max_abs_diff < 1e-6 against the existing Python math
    it claims to mirror,
  * the NumPy fallback implements the same formulas.
References are the LIVE implementations — backtest.wr_continuous.settle,
app.edge_model._reynolds/_vpin/EdgeNet.forward, app.horizon.fpt_minutes,
app.advanced.fracdiff_series, app.barriers.breakeven_ratchet and the
FlyWire pass_mb core loop — not restatements of the Rust code.
"""
from __future__ import annotations

import numpy as np

import p11_fast_core as fc

TOL = 1e-6


# ───────────────────────── liveness ─────────────────────────

def test_backend_is_compiled_and_active():
    assert fc.BACKEND in ("pyo3", "ctypes"), (
        f"p11_fast_core must be compiled+active, got fallback "
        f"'{fc.BACKEND}' — run scripts/build_rust_core.sh")


def test_public_api_present():
    for fn in (fc.simulate_barriers_batch, fc.compute_physics_batch,
               fc.propagate_connectome, fc.nn_forward_batch,
               fc.nn_online_step, fc.emotion_scores,
               fc.emotion_vad_stats):
        assert callable(fn)


# ───────────────────── 1. barriers vs settle ─────────────────────

def _paths(seed: int = 11, n: int = 200, t: int = 40):
    rng = np.random.default_rng(seed)
    entry = np.full(n, 100.0)
    sl = np.full(n, 1.0)
    rr = np.full(n, 2.0)
    side = np.where(rng.random(n) < 0.5, 1, -1).astype(np.int32)
    drift = rng.normal(0, 0.3, (n, t))
    closes = 100.0 + np.cumsum(drift, axis=1)
    highs = closes + rng.uniform(0.0, 0.6, (n, t))
    lows = closes - rng.uniform(0.0, 0.6, (n, t))
    # plant a guaranteed hit on some rows so all exit paths exercise
    closes[0::7, t // 2] = 100.0 + 3.0        # TP for long rows
    highs[0::7, t // 2] = 104.0
    lows[1::7, t // 3] = 98.4                 # SL for long rows
    lows[2::7, t // 3] = 96.0
    return highs, lows, closes, entry, sl, rr, side


def test_barriers_match_wr_settle():
    from backtest.wr_continuous import settle
    highs, lows, closes, entry, sl, rr, side = _paths()
    out = fc.simulate_barriers_batch(
        highs, lows, closes, entry, sl, rr, side, use_ratchet=False)
    n, t = highs.shape
    for i in range(n):
        path = [(highs[i, k], lows[i, k], closes[i, k]) for k in range(t)]
        win, bps, xi = settle(float(entry[i]), int(side[i]),
                              float(sl[i]), float(rr[i]), path)
        assert int(out["res"][i]) == win, f"row {i} outcome"
        assert int(out["exit_i"][i]) == xi, f"row {i} exit index"
        assert abs(float(out["bps"][i]) - bps) < TOL, (
            f"row {i} bps {out['bps'][i]} vs {bps}")


def test_barriers_ratchet_matches_barriers_module():
    """Ratchet-on path must follow app.barriers.breakeven_ratchet
    (60% trigger, entry+rt buffer, favour-only, never past target)."""
    from app.barriers import BE_RATCHET_FRAC, breakeven_ratchet
    highs, lows, closes, entry, sl, rr, side = _paths(seed=23, n=60,
                                                      t=40)
    rt = 12.0
    out = fc.simulate_barriers_batch(
        highs, lows, closes, entry, sl, rr, side,
        ratchet_frac=BE_RATCHET_FRAC, rt_bps=rt, use_ratchet=True)

    def ref(i: int):
        e, sdist, r2 = float(entry[i]), float(sl[i]), float(rr[i])
        sd = 1.0 if side[i] > 0 else -1.0
        target = e + sd * r2 * sdist
        stop = e - sd * sdist
        t = highs.shape[1]
        for k in range(t):
            px = highs[i, k] if sd > 0 else lows[i, k]
            rat = breakeven_ratchet(e, stop, target, float(px),
                                    direction=int(side[i]),
                                    round_trip_bps=rt)
            if rat["ratchet"]:
                stop = rat["stop"]
            if (lows[i, k] <= stop) if sd > 0 else (highs[i, k] >= stop):
                return 0, k, stop
            if (highs[i, k] >= target) if sd > 0 else (lows[i, k] <= target):
                return 1, k, target
        mv = sd * (closes[i, t - 1] / e - 1.0)
        return (1 if mv > 0 else 0), t - 1, closes[i, t - 1]

    for i in range(highs.shape[0]):
        win, xi, xpx = ref(i)
        assert int(out["res"][i]) == win, f"row {i}"
        assert int(out["exit_i"][i]) == xi, f"row {i} exit"
        pnl = (1.0 if side[i] > 0 else -1.0) * (xpx / entry[i] - 1.0)
        assert abs(float(out["bps"][i]) - pnl * 1e4) < TOL, f"row {i} bps"


# ───────────────── 2. physics vs edge/horizon/advanced ─────────────────

def test_physics_matches_reference():
    from app.advanced import fracdiff_series
    from app.edge_model import _reynolds, _vpin
    from app.horizon import FPT_Z, fpt_minutes
    rng = np.random.default_rng(5)
    n, t = 12, 400
    closes = 100.0 + np.cumsum(rng.normal(0, 0.5, (n, t)), axis=1)
    volumes = rng.uniform(1, 50, (n, t))
    sigma = rng.uniform(0.1, 2.0, n)
    tf = np.full(n, 5.0)
    out = fc.compute_physics_batch(closes, volumes, closes,
                                   d=0.4, z=FPT_Z, tf_minutes=tf,
                                   sigma=sigma)
    for i in range(n):
        assert abs(out["reynolds"][i] - _reynolds(closes[i])) < TOL
        assert abs(out["vpin"][i] - _vpin(closes[i], volumes[i])) < TOL
        assert abs(out["fpt"][i]
                   - fpt_minutes(float(sigma[i]), 5.0, 5.0, FPT_Z)) < TOL
        ref_fd = fracdiff_series(list(closes[i]), d=0.4)
        got = out["fracdiff"][i]
        assert len(got) == len(ref_fd), f"row {i} fracdiff len"
        if ref_fd:
            assert float(np.max(np.abs(got - np.asarray(ref_fd)))) < TOL


# ───────────────── 3. connectome vs flywire pass_mb ─────────────────

def test_connectome_matches_flywire_loop():
    """CSR matvec + ReLU + APL top-5% — the exact pass_mb core loop."""
    import math as _math
    rng = np.random.default_rng(7)
    n, nnz_per = 96, 12
    # build a random CSR with sorted indices (scipy convention)
    rows = np.repeat(np.arange(n), nnz_per)
    cols = rng.integers(0, n, n * nnz_per)
    data = rng.normal(0, 0.2, n * nnz_per).astype(np.float32)
    order = np.lexsort((cols, rows))
    rows, cols, data = rows[order], cols[order], data[order]
    # real callers hand us a scipy CSR (flywire builds one) — use its
    # canonical arrays so duplicate (row,col) pairs are pre-summed
    from scipy import sparse
    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    indptr = np.ascontiguousarray(W.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(W.indices, dtype=np.int64)
    data = np.ascontiguousarray(W.data, dtype=np.float32)
    h0 = rng.uniform(0, 1, n).astype(np.float32)
    kc_local = np.arange(0, n, 2, dtype=np.int64)
    sparsity = 0.05
    hops = 3

    # reference: flywire.pass_mb core (Wm @ h; ReLU; APL top-5%)
    h = h0.copy()
    k_keep = max(1, _math.ceil(sparsity * len(kc_local)))
    ref = h.copy()
    for _ in range(hops):
        ref = W @ ref
        np.maximum(ref, 0.0, out=ref)
        vals = ref[kc_local].copy()
        thresh = np.partition(vals, -k_keep)[-k_keep]
        keep = np.where(vals >= thresh, vals, 0.0)
        ref[kc_local] = keep

    got = fc.propagate_connectome(indptr, indices, data, h0, hops=hops,
                                  kc_local=kc_local, sparsity=sparsity)
    assert got.dtype == np.float32
    diff = float(np.max(np.abs(got.astype(np.float64)
                               - ref.astype(np.float64))))
    assert diff < TOL, f"connectome max_abs_diff={diff}"


# ───────────────── 4. nn_forward vs EdgeNet.forward ─────────────────

def test_nn_forward_matches_edgenet():
    from app.edge_model import FEAT_DIM, SEQ_LEN, EdgeNet
    rng = np.random.default_rng(3)
    net = EdgeNet(seed=7)
    seqs = rng.normal(0, 1, (6, SEQ_LEN, FEAT_DIM)).astype(np.float32)
    out = fc.nn_forward_batch(seqs, net.p)
    for r in range(seqs.shape[0]):
        ref = net.forward(seqs[r], train=False)
        assert float(np.max(np.abs(out["dir"][r] - ref["dir"]))) < TOL
        assert float(np.max(np.abs(out["rung"][r] - ref["rung"]))) < TOL
        assert float(np.max(np.abs(out["gate"][r] - ref["gate"]))) < TOL
        assert abs(float(out["hor"][r]) - ref["hor"]) < TOL
        assert float(np.max(np.abs(out["attr"][r] - ref["attr"]))) < TOL
        assert float(np.max(np.abs(out["att"][r] - ref["att"]))) < TOL


# ───────────────── 5. nn_online_step vs learning math ─────────────────

def test_nn_online_step_matches_learning_update():
    """EWC + global clip + AdamW — learning.LiveOnlineNet._adamw_step
    second half (the update math after grads are summed)."""
    import math as _math
    rng = np.random.default_rng(17)
    sizes = [48 * 48, 48 * 48, 48 * 48, 48, 48, 48 * 8, 8]  # _TRAINABLE
    offs = np.cumsum([0] + sizes).astype(np.int64)
    total = int(offs[-1])
    theta = rng.normal(0, 0.05, total)
    m = rng.normal(0, 0.01, total)
    v = rng.uniform(0.001, 0.01, total)
    g = rng.normal(0, 0.1, total)
    fisher = rng.uniform(0.5, 1.5, total)
    anchor = theta + rng.normal(0, 0.01, total)
    n_batch, step, lr = 16, 300, 1e-3
    beta1, beta2, ewc_l, wd = 0.9, 0.999, 1.0, 1e-4

    th2, m2, v2 = fc.nn_online_step(
        offs, theta, m, v, g, fisher, anchor,
        n_batch=n_batch, step=step, lr=lr, beta1=beta1, beta2=beta2,
        ewc_l=ewc_l, wd=wd)

    # reference: verbatim update from learning._adamw_step
    th, mm, vv = theta.copy(), m.copy(), v.copy()
    nb = max(n_batch, 1)
    norm2 = 0.0
    gadj = np.empty_like(g)
    for k in range(len(offs) - 1):
        s, e = int(offs[k]), int(offs[k + 1])
        gg = g[s:e] / nb + ewc_l * fisher[s:e] * (th[s:e] - anchor[s:e])
        gadj[s:e] = gg
        norm2 += float((gg ** 2).sum())
    scale = (1.0 / _math.sqrt(norm2)) if _math.sqrt(norm2) > 1.0 else 1.0
    b1t = 1.0 - beta1 ** step
    b2t = 1.0 - beta2 ** step
    for k in range(len(offs) - 1):
        s, e = int(offs[k]), int(offs[k + 1])
        gg = gadj[s:e] * scale
        mm[s:e] = mm[s:e] * beta1 + (1.0 - beta1) * gg
        vv[s:e] = vv[s:e] * beta2 + (1.0 - beta2) * (gg * gg)
        mh = mm[s:e] / b1t
        vh = vv[s:e] / b2t
        th[s:e] = th[s:e] - lr * (mh / (np.sqrt(vh) + 1e-8) + wd * th[s:e])

    assert float(np.max(np.abs(th2 - th))) < TOL
    assert float(np.max(np.abs(m2 - mm))) < TOL
    assert float(np.max(np.abs(v2 - vv))) < TOL


# ───────────────── 6. NumPy fallback honesty ─────────────────────────

def test_numpy_fallback_matches_reference():
    highs, lows, closes, entry, sl, rr, side = _paths(seed=31, n=30,
                                                      t=30)
    ref = fc._numpy_backend.simulate_barriers_batch(
        highs, lows, closes, entry, sl, rr, side, use_ratchet=False)
    from backtest.wr_continuous import settle
    for i in range(30):
        path = [(highs[i, k], lows[i, k], closes[i, k])
                for k in range(highs.shape[1])]
        win, bps, xi = settle(float(entry[i]), int(side[i]),
                              float(sl[i]), float(rr[i]), path)
        assert int(ref["res"][i]) == win
        assert int(ref["exit_i"][i]) == xi
        assert abs(float(ref["bps"][i]) - bps) < TOL


def test_numpy_fallback_forward_matches_too():
    from app.edge_model import FEAT_DIM, SEQ_LEN, EdgeNet
    rng = np.random.default_rng(9)
    net = EdgeNet(seed=7)
    seqs = rng.normal(0, 1, (3, SEQ_LEN, FEAT_DIM)).astype(np.float32)
    ref = fc._numpy_backend.nn_forward_batch(seqs, net.p)
    for r in range(3):
        out = net.forward(seqs[r], train=False)
        assert float(np.max(np.abs(ref["dir"][r] - out["dir"]))) < TOL
        assert float(np.max(np.abs(ref["gate"][r] - out["gate"]))) < TOL


# ───────────────────── 6. emotion kernels (2026-12) ─────────────────────

def _emotion_reference(v, a, d, *, fg=None, stats=None):
    """app.emotion.ekman_scores with the compiled kernel disabled."""
    import os

    from app.emotion import ekman_scores
    had = os.environ.get("P11_EMOTION")
    os.environ["P11_EMOTION"] = "0"
    try:
        return ekman_scores(v, a, d, fg=fg, stats=stats)
    finally:
        if had is None:
            os.environ.pop("P11_EMOTION", None)
        else:
            os.environ["P11_EMOTION"] = had


def test_emotion_scores_match_reference():
    """ctypes/pyo3 kernel vs the reference Python math — raw path, rolling
    z-score path, and the Fear & Greed coupling, all < 1e-6."""
    from app.emotion import PROTOTYPES, _rolling_vad_stats
    hist = [(0.5, 0.5, 0.5), (0.6, 0.4, 0.5), (0.5, 0.5, 0.6),
            (0.4, 0.5, 0.5), (0.55, 0.45, 0.5), (0.5, 0.55, 0.45),
            (0.45, 0.5, 0.55), (0.5, 0.5, 0.5), (0.52, 0.48, 0.5),
            (0.48, 0.52, 0.5), (0.3, 0.7, 0.4), (0.7, 0.3, 0.6)]
    stats = _rolling_vad_stats(hist)
    pts = [(0.925, 0.65, 0.75), (0.10, 0.95, 0.15), (0.5, 0.5, 0.5),
           (0.35, 0.40, 0.40), (0.70, 0.70, 0.70), (0.60, 0.60, 0.55)]
    fgs = [None, 10.0, 35.0, 50.0, 65.0, 90.0]
    order = list(PROTOTYPES)
    for use_stats in (None, stats):
        for pt in pts:
            for fg in fgs:
                inten, dist = fc.emotion_scores(*pt, fg=fg, stats=use_stats)
                ref = _emotion_reference(*pt, fg=fg, stats=use_stats)
                for i, name in enumerate(order):
                    assert abs(inten[i] - ref[name]["intensity"]) < TOL, (
                        name, pt, fg, inten[i], ref[name]["intensity"])
                    assert abs(dist[i] - ref[name]["distance"]) < TOL, (
                        name, pt, fg, dist[i], ref[name]["distance"])


def test_emotion_vad_stats_match_reference():
    from app.emotion import _rolling_vad_stats
    hist = [(0.5, 0.5, 0.5), (0.6, 0.4, 0.5), (0.5, 0.5, 0.6),
            (0.4, 0.5, 0.5), (0.55, 0.45, 0.5), (0.5, 0.55, 0.45),
            (0.45, 0.5, 0.55), (0.5, 0.5, 0.5), (0.9, 0.1, 0.2),
            (0.2, 0.9, 0.8)]
    assert fc.emotion_vad_stats(hist[:5]) is None   # thin window
    got = fc.emotion_vad_stats(hist)
    had = __import__("os").environ.get("P11_EMOTION")
    __import__("os").environ["P11_EMOTION"] = "0"
    try:
        ref = _rolling_vad_stats(hist)
    finally:
        if had is None:
            __import__("os").environ.pop("P11_EMOTION", None)
        else:
            __import__("os").environ["P11_EMOTION"] = had
    assert ref is not None and got is not None
    for k in range(3):
        assert abs(got[0][k] - ref[0][k]) < TOL
        assert abs(got[1][k] - ref[1][k]) < TOL
        for j in range(3):
            assert abs(got[2][k][j] - ref[2][k][j]) < TOL


def test_emotion_numpy_fallback_matches_reference():
    from app.emotion import PROTOTYPES, _rolling_vad_stats
    hist = [(0.5, 0.5, 0.5)] * 8 + [(0.7, 0.3, 0.6)] * 4
    stats = _rolling_vad_stats(hist)
    order = list(PROTOTYPES)
    for pt, fg in (((0.925, 0.65, 0.75), None),
                   ((0.5, 0.5, 0.5), 72.0),
                   ((0.35, 0.40, 0.40), 30.0),
                   ((0.70, 0.70, 0.70), 10.0)):
        inten, dist = fc._numpy_backend.emotion_scores(
            *pt, fg=fg, stats=stats)
        ref = _emotion_reference(*pt, fg=fg, stats=stats)
        for i, name in enumerate(order):
            assert abs(inten[i] - ref[name]["intensity"]) < TOL
            assert abs(dist[i] - ref[name]["distance"]) < TOL
    assert fc._numpy_backend.emotion_vad_stats(hist[:3]) is None
