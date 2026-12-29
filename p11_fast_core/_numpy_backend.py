"""Pure-NumPy fallback for p11_fast_core (backend = "numpy").

Every function mirrors the reference Python math exactly (the same
formulas the Rust kernels implement); used automatically when no
compiled backend is available, and directly by the parity tests.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "compute_physics_batch",
    "emotion_scores",
    "emotion_vad_stats",
    "nn_forward_batch",
    "nn_online_step",
    "propagate_connectome",
    "simulate_barriers_batch",
]


def simulate_barriers_batch(
    highs, lows, closes, entry, sl_dist, r_ratio, side, *,
    ratchet_frac=0.60, rt_bps=12.0, use_ratchet=False,
) -> dict[str, np.ndarray]:
    h = np.asarray(highs, dtype=np.float64)
    lo = np.asarray(lows, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    e = np.asarray(entry, dtype=np.float64)
    sd_ = np.asarray(sl_dist, dtype=np.float64)
    rr = np.asarray(r_ratio, dtype=np.float64)
    sn = np.asarray(side, dtype=np.int64)
    n = e.shape[0]
    t = h.shape[1]
    rf = (np.full(n, float(ratchet_frac)) if np.isscalar(ratchet_frac)
          else np.asarray(ratchet_frac, dtype=np.float64))
    rt = (np.full(n, float(rt_bps)) if np.isscalar(rt_bps)
          else np.asarray(rt_bps, dtype=np.float64))
    if np.isscalar(use_ratchet) or isinstance(use_ratchet, bool):
        ur = np.full(n, 1 if use_ratchet else 0, dtype=np.uint8)
    else:
        ur = np.asarray(use_ratchet, dtype=np.uint8)
    res = np.zeros(n, dtype=np.int32)
    ei = np.zeros(n, dtype=np.int32)
    ep = np.zeros(n, dtype=np.float64)
    bps = np.zeros(n, dtype=np.float64)
    for i in range(n):
        e_i = float(e[i])
        sl = float(sd_[i])
        tp = float(rr[i]) * sl
        side_i = 1.0 if sn[i] > 0 else -1.0
        orig = e_i - side_i * sl
        target = e_i + side_i * tp
        stop = orig
        ratcheted = False
        outcome = 0
        exit_i = t - 1
        exit_px = float(c[i, t - 1])
        settled = False
        for k in range(t):
            if ur[i] and not ratcheted and e_i > 0.0 and target != e_i:
                px = float(h[i, k] if side_i > 0 else lo[i, k])
                progress = (px - e_i) / (target - e_i)
                if math.isfinite(progress) and progress + 1e-12 >= rf[i]:
                    ns = e_i + side_i * e_i * max(rt[i], 0.0) / 1e4
                    if side_i > 0:
                        ns = min(ns, target)
                        if ns > stop:
                            stop = ns
                            ratcheted = True
                    else:
                        ns = max(ns, target)
                        if ns < stop:
                            stop = ns
                            ratcheted = True
            if side_i > 0:
                hit_sl = float(lo[i, k]) <= stop
                hit_tp = float(h[i, k]) >= target
            else:
                hit_sl = float(h[i, k]) >= stop
                hit_tp = float(lo[i, k]) <= target
            if hit_sl:
                outcome, exit_i, exit_px = 0, k, stop
                settled = True
                break
            if hit_tp:
                outcome, exit_i, exit_px = 1, k, target
                settled = True
                break
        if not settled:
            mv = side_i * (float(c[i, t - 1]) / e_i - 1.0) if e_i else 0.0
            outcome = 1 if mv > 0.0 else 0
            exit_i = t - 1
            exit_px = float(c[i, t - 1])
        pnl = side_i * (exit_px / e_i - 1.0) if e_i else 0.0
        res[i] = outcome
        ei[i] = exit_i
        ep[i] = exit_px
        bps[i] = pnl * 1e4
    return {"res": res, "exit_i": ei, "exit_px": ep, "bps": bps}


def compute_physics_batch(
    closes, volumes=None, prices=None, *, d=0.4, z=1.2816,
    tf_minutes=None, sigma=None,
) -> dict[str, Any]:
    c = np.asarray(closes, dtype=np.float64)
    n, t = c.shape
    v = (np.asarray(volumes, dtype=np.float64)
         if volumes is not None else np.ones_like(c))
    p = np.asarray(prices if prices is not None else closes,
                   dtype=np.float64)
    tf = (np.full(n, 1.0) if tf_minutes is None
          else np.asarray(tf_minutes, dtype=np.float64))
    sg = (np.zeros(n) if sigma is None
          else np.asarray(sigma, dtype=np.float64))
    rey = np.zeros(n)
    vpin = np.zeros(n)
    fpt = np.zeros(n)
    counts = np.zeros(n, dtype=np.int32)
    rows: list[np.ndarray] = []
    for i in range(n):
        s = c[i]
        # Reynolds (edge_model._reynolds)
        if t < 31:
            rey[i] = 0.0
        else:
            w = s[t - 31:]
            net = abs(float(w[-1] - w[0]))
            path = float(np.sum(np.abs(np.diff(w))))
            rey[i] = float(np.clip(net / path, 0.0, 1.0)) if path > 0 else 0.0
        # VPIN (edge_model._vpin)
        nb = min(60, t - 1)
        if nb < 10:
            vpin[i] = 0.5
        else:
            up = np.diff(s[-(nb + 1):]) > 0
            vv = v[i, -nb:]
            buy = float(vv[up].sum()) if up.any() else 0.0
            sell = float(vv[~up].sum()) if (~up).any() else 0.0
            tot = buy + sell
            vpin[i] = abs(buy - sell) / tot if tot > 0 else 0.5
        # FPT minutes (horizon.fpt_minutes)
        sabs = abs(float(sg[i]))
        mm = max(float(tf[i]), 1e-9)
        if sabs <= 0:
            fpt[i] = 0.0
        else:
            fpt[i] = round((z * sabs) ** 2 / mm, 2)
        # frac-diff (advanced.fracdiff_*)
        row = p[i]
        if t < 30:
            counts[i] = 0
            rows.append(np.zeros(0))
            continue
        lp = np.array([math.log(x) if x > 0 else 0.0 for x in row])
        wts = [1.0]
        for k in range(1, min(t, 64)):
            wk = -wts[-1] * (d - k + 1) / k
            if abs(wk) < 1e-4:
                break
            wts.append(wk)
        nw = len(wts)
        out = np.empty(t - (nw - 1))
        for idx in range(len(out)):
            ii = nw - 1 + idx
            out[idx] = sum(wts[k] * lp[ii - k] for k in range(nw))
        counts[i] = len(out)
        rows.append(out)
    return {"reynolds": rey, "vpin": vpin, "fpt": fpt,
            "fracdiff_counts": counts, "fracdiff": rows}


def propagate_connectome(
    indptr, indices, vals, h, *, hops=3, kc_local=None, sparsity=0.05,
) -> np.ndarray:
    ip = np.asarray(indptr, dtype=np.int64)
    ix = np.asarray(indices, dtype=np.int64)
    vv = np.asarray(vals, dtype=np.float32)
    cur = np.asarray(h, dtype=np.float32).copy()
    kc = (np.asarray(kc_local, dtype=np.int64)
          if kc_local is not None else np.zeros(0, dtype=np.int64))
    n = cur.shape[0]
    k_keep = max(1, math.ceil(sparsity * len(kc))) if len(kc) else 0
    for _hop in range(int(hops)):
        nxt = np.zeros(n, dtype=np.float32)
        for r in range(n):
            s, e = int(ip[r]), int(ip[r + 1])
            acc = np.float32(0.0)
            for p in range(s, e):
                acc = np.float32(acc + vv[p] * cur[int(ix[p])])
            nxt[r] = acc
        np.maximum(nxt, np.float32(0.0), out=nxt)
        if len(kc) and k_keep:
            vals_k = nxt[kc].copy()
            thresh = np.partition(vals_k, -k_keep)[-k_keep]
            keep = np.where(vals_k >= thresh, vals_k, np.float32(0.0))
            nxt[kc] = keep
        cur = nxt
    return cur


def _gelu(x: np.ndarray) -> np.ndarray:
    return x * 0.5 * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(np.clip(x - float(np.max(x)), -30.0, 30.0))
    return e / max(float(e.sum()), 1e-12)


def _layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6) * g + b


def nn_forward_batch(seqs, params) -> dict[str, np.ndarray]:
    """EdgeNet forward (train=False) — mirrors app.EdgeNet.forward."""
    x0 = np.asarray(seqs, dtype=np.float32)
    if x0.ndim == 2:
        x0 = x0[None]
    n, _t, _f = x0.shape
    p = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    dirs, rungs, gates, hors, attrs, atts = [], [], [], [], [], []
    for r in range(n):
        x = x0[r]
        q, k_, vv = x @ p["Wq"], x @ p["Wk"], x @ p["Wv"]
        att = _softmax((q[-1] @ k_.T) / np.sqrt(48.0))
        pooled = att @ vv
        n1 = _layer_norm(pooled, p["ln1_g"], p["ln1_b"])
        xh = n1 @ p["Wo"]
        a1, bs1 = xh @ p["W1"], _sigmoid(xh @ p["Wg"])
        z1 = _gelu(a1) * bs1
        u1 = xh + z1 @ p["W2"]
        ub2 = (u1 - u1.mean()) / (u1.std() + 1e-6)
        x1 = ub2 * p["ln2_g"] + p["ln2_b"]
        a2, bs2 = x1 @ p["W3"], _sigmoid(x1 @ p["Wg3"])
        z2 = _gelu(a2) * bs2
        u2 = x1 + z2 @ p["W4"]
        ub3 = (u2 - u2.mean()) / (u2.std() + 1e-6)
        x2 = ub3 * p["ln3_g"] + p["ln3_b"]
        g_mix = _softmax(x2 @ p["W_gate"] + p["b_gate"])
        gates.append(g_mix)
        moe = np.zeros(48, dtype=np.float32)
        for ei in range(3):
            a_i = x2 @ p[f"W_E{ei}"]
            b_i = x2 @ p[f"W_G{ei}"]
            pre = _gelu(a_i) * _sigmoid(b_i)
            moe = moe + np.float32(g_mix[ei]) * (pre @ p[f"W_O{ei}"])
        u3 = x2 + moe
        ub4 = (u3 - u3.mean()) / (u3.std() + 1e-6)
        x3 = ub4 * p["ln4_g"] + p["ln4_b"]
        dirs.append((x3 @ p["W_dir"] + p["b_dir"]).reshape(2, 4))
        rungs.append(x3 @ p["W_rung"] + p["b_rung"])
        hors.append(float(_sigmoid(x3 @ p["W_hor"] + p["b_hor"])[0]))
        attrs.append(att @ x)
        atts.append(att)
    return {
        "dir": np.asarray(dirs, dtype=np.float32),
        "rung": np.asarray(rungs, dtype=np.float32),
        "gate": np.asarray(gates if gates else np.zeros((n, 0)),
                           dtype=np.float32),
        "hor": np.asarray(hors, dtype=np.float32),
        "attr": np.asarray(attrs, dtype=np.float32),
        "att": np.asarray(atts, dtype=np.float32),
    }


def nn_online_step(
    offsets, theta, m, v, g_raw, fisher, anchor, *,
    n_batch, step, lr, beta1=0.9, beta2=0.999, ewc_l=1.0, wd=1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    off = np.asarray(offsets, dtype=np.int64)
    th = np.asarray(theta, dtype=np.float64).copy()
    mm = np.asarray(m, dtype=np.float64).copy()
    vv = np.asarray(v, dtype=np.float64).copy()
    gr = np.asarray(g_raw, dtype=np.float64)
    fi = np.asarray(fisher, dtype=np.float64)
    an = np.asarray(anchor, dtype=np.float64)
    nb = max(int(n_batch), 1)
    norm2 = 0.0
    for key in range(len(off) - 1):
        s, e = int(off[key]), int(off[key + 1])
        g = gr[s:e] / nb
        g = g + ewc_l * fi[s:e] * (th[s:e] - an[s:e])
        norm2 += float((g * g).sum())
    scale = (1.0 / math.sqrt(norm2)) if math.sqrt(norm2) > 1.0 else 1.0
    b1t = 1.0 - beta1 ** int(step)
    b2t = 1.0 - beta2 ** int(step)
    for key in range(len(off) - 1):
        s, e = int(off[key]), int(off[key + 1])
        g = gr[s:e] / nb
        g = g + ewc_l * fi[s:e] * (th[s:e] - an[s:e])
        g = g * scale
        mm[s:e] = mm[s:e] * beta1 + (1.0 - beta1) * g
        vv[s:e] = vv[s:e] * beta2 + (1.0 - beta2) * (g * g)
        mh = mm[s:e] / b1t
        vh = vv[s:e] / b2t
        th[s:e] = th[s:e] - lr * (mh / (np.sqrt(vh) + 1e-8) + wd * th[s:e])
    return th, mm, vv


# ═══════════════ emotion (2026-12 Sadness-fix kernels) ═══════════════
# Mirror of app/emotion._rolling_vad_stats + ekman_scores: rolling
# z-scored VAD statistics and 8-prototype cosine+Mahalanobis scoring
# with the Fear & Greed comparison-point coupling. Plain floats, Python
# half-even round() — bit-identical to the reference by construction.

_EKMAN_SIGMA = 0.55
_FG_BIAS_HI, _FG_BIAS_LO = 58.0, 42.0
_FG_BIAS_STRENGTH = 0.75
_VAD_MIN_N = 8
_VAD_STD_FLOOR = 0.03
_COS_W, _MAHA_W = 1.0, 1.0
_PROTOTYPES = (
    (0.75, 0.35, 0.45),      # enjoyment
    (0.55, 0.75, 0.25),      # greed
    (-0.55, 0.70, -0.65),    # fear
    (-0.55, 0.60, 0.45),     # anger
    (-0.60, 0.05, 0.25),     # disgust
    (0.00, 0.85, -0.15),     # surprise
    (-0.65, -0.55, -0.55),   # sadness
    (0.00, 0.00, 0.00),      # neutral
)
_GREED_IDX, _FEAR_IDX = 1, 2


def _inv3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    A = e * i - f * h
    B = -(d * i - f * g)
    C = d * h - e * g
    det = a * A + b * B + c * C
    if abs(det) < 1e-12:
        return None
    return [[A / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [B / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [C / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def emotion_vad_stats(hist):
    """(mean[3], std[3], R⁻¹ 3×3) or None below the minimum window."""
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in hist]
    n = len(pts)
    if n < _VAD_MIN_N:
        return None
    mean = [sum(p[k] for p in pts) / n for k in range(3)]
    var = [sum((p[k] - mean[k]) ** 2 for p in pts) / n for k in range(3)]
    std = [max(v ** 0.5, _VAD_STD_FLOOR) for v in var]
    R = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i == j:
                R[i][j] = var[i] / (std[i] * std[i]) + 0.05
            else:
                cv = sum((p[i] - mean[i]) * (p[j] - mean[j])
                         for p in pts) / n
                R[i][j] = cv / (std[i] * std[j])
    rinv = _inv3(R)
    if rinv is None:
        return None
    return mean, std, rinv


def emotion_scores(valence, arousal, dominance, *, fg=None, stats=None):
    """(intensity[8], distance[8]) in PROTOTYPES order."""
    if stats is not None:
        mean, std, cov_inv = stats
        z = [math.tanh((float(x) - mean[k]) / std[k])
             for k, x in enumerate((valence, arousal, dominance))]
    else:
        cov_inv = None
        z = [2.0 * float(valence) - 1.0,
             2.0 * float(arousal) - 1.0,
             2.0 * float(dominance) - 1.0]
    if fg is not None:
        if fg > _FG_BIAS_HI:
            t = min(1.0, (fg - _FG_BIAS_HI) / (100.0 - _FG_BIAS_HI))
            target = _PROTOTYPES[_GREED_IDX]
        elif fg < _FG_BIAS_LO:
            t = min(1.0, (_FG_BIAS_LO - fg) / _FG_BIAS_LO)
            target = _PROTOTYPES[_FEAR_IDX]
        else:
            t, target = 0.0, None
        if target is not None:
            w = _FG_BIAS_STRENGTH * t
            z = [(1.0 - w) * z[k] + w * target[k] for k in range(3)]
        z = [max(-1.0, min(1.0, v)) for v in z]
    nz = sum(v * v for v in z) ** 0.5
    inten: list[float] = []
    dist: list[float] = []
    for p in _PROTOTYPES:
        diff = [z[k] - p[k] for k in range(3)]
        np_ = sum(v * v for v in p) ** 0.5
        if nz > 1e-9 and np_ > 1e-9:
            cos = sum(z[k] * p[k] for k in range(3)) / (nz * np_)
        else:
            cos = 1.0
        cos_d = 1.0 - max(-1.0, min(1.0, cos))
        if cov_inv is not None:
            mv = [sum(cov_inv[i][k] * diff[k] for k in range(3))
                  for i in range(3)]
            maha = sum(diff[k] * mv[k] for k in range(3))
        else:
            maha = sum(v * v for v in diff)
        d2 = _COS_W * cos_d + _MAHA_W * max(maha, 0.0)
        inten.append(round(max(0.0, min(0.99,
                math.exp(-d2 / (2.0 * _EKMAN_SIGMA ** 2)))), 4))
        dist.append(round(max(d2, 0.0) ** 0.5, 4))
    return inten, dist


# ══════════════ price-action kernels (Part 2 mandate) ══════════════
# Reference mirrors of rust_core/src/price_action.rs — the detector
# registry in app/price_action.py calls p11_fast_core.pa_* which lands
# here whenever the native library predates these symbols.

def pa_pivots(highs, lows, left: int = 5, right: int = 5):
    """Fractal swing indices — strict vs every other window bar."""
    h = [float(x) for x in highs]
    lo = [float(x) for x in lows]
    n = len(h)
    hi_idx, lo_idx = [], []
    for i in range(max(0, left), max(0, n - right)):
        is_hi = True
        is_lo = True
        for k in range(i - left, i + right + 1):
            if k == i or k < 0 or k >= n:
                continue
            if h[k] >= h[i]:
                is_hi = False
            if lo[k] <= lo[i]:
                is_lo = False
            if not is_hi and not is_lo:
                break
        if is_hi:
            hi_idx.append(i)
        if is_lo:
            lo_idx.append(i)
    return (np.asarray(hi_idx, dtype=np.int64),
            np.asarray(lo_idx, dtype=np.int64))


def pa_atr(highs, lows, closes, period: int = 14) -> np.ndarray:
    """Trailing mean true range series (per-index window = min(period, i))."""
    h = [float(x) for x in highs]
    lo = [float(x) for x in lows]
    c = [float(x) for x in closes]
    n = len(h)
    out = np.zeros(n, dtype=np.float64)
    want = max(1, int(period))
    for i in range(n):
        if i == 0:
            out[i] = 0.0
            continue
        p = min(want, i)
        p = max(1, p)
        start = i + 1 - p
        total = 0.0
        for k in range(start, i + 1):
            tr = h[k] - lo[k]
            a, b = abs(h[k] - c[k - 1]), abs(lo[k] - c[k - 1])
            tr = max(tr, a)
            tr = max(tr, b)
            total += tr
        out[i] = total / p
    return out


def pa_candle_stats(opens, highs, lows, closes) -> dict:
    """Per-bar body/range/lower/upper wick magnitudes."""
    n = len(opens)
    body = np.zeros(n, dtype=np.float64)
    rng = np.zeros(n, dtype=np.float64)
    lw = np.zeros(n, dtype=np.float64)
    uw = np.zeros(n, dtype=np.float64)
    for i in range(n):
        o, h = float(opens[i]), float(highs[i])
        l, c = float(lows[i]), float(closes[i])
        body[i] = abs(c - o)
        rng[i] = h - l
        lw[i] = (min(c, o)) - l
        uw[i] = h - (max(c, o))
    return {"body": body, "rng": rng, "lw": lw, "uw": uw}


def pa_nr_flags(highs, lows, window: int = 4) -> np.ndarray:
    """1 where the bar's range is the smallest of the trailing window."""
    h = [float(x) for x in highs]
    lo = [float(x) for x in lows]
    n = len(h)
    w = max(2, int(window))
    out = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if i + 1 < w:
            continue
        r_i = h[i] - lo[i]
        if all((h[k] - lo[k]) >= r_i for k in range(i + 1 - w, i)):
            out[i] = 1
    return out


def pa_fvg_scan(highs, lows):
    """3-candle FVG zones: (zone_lo, zone_hi, flag) with flag ±1/0."""
    h = [float(x) for x in highs]
    lo = [float(x) for x in lows]
    n = len(h)
    zone_lo = np.zeros(n, dtype=np.float64)
    zone_hi = np.zeros(n, dtype=np.float64)
    flag = np.zeros(n, dtype=np.int8)
    for i in range(2, n):
        if h[i - 2] < lo[i]:
            zone_lo[i], zone_hi[i], flag[i] = h[i - 2], lo[i], 1
        elif lo[i - 2] > h[i]:
            zone_lo[i], zone_hi[i], flag[i] = h[i], lo[i - 2], -1
    return zone_lo, zone_hi, flag


def pa_engulfing(opens, closes) -> np.ndarray:
    """Strict 2-bar engulfing: +1 bull, -1 bear, 0 none."""
    o = [float(x) for x in opens]
    c = [float(x) for x in closes]
    n = len(o)
    out = np.zeros(n, dtype=np.int8)
    for i in range(1, n):
        o1, c1 = o[i - 1], c[i - 1]
        o2, c2 = o[i], c[i]
        b1, b2 = abs(c1 - o1), abs(c2 - o2)
        if b1 <= 0 or b2 < b1:
            continue
        if c2 > o2 and c1 < o1 and c2 >= o1 and o2 <= c1:
            out[i] = 1
        elif c2 < o2 and c1 > o1 and c2 <= o1 and o2 >= c1:
            out[i] = -1
    return out
