"""Part-6 deep rebuild — native batch/consensus/physics contracts.

Extends `test_fast_core_parity.py` (the original 10 kernels) with the
Part-6 exports:

  * `formulas_batch` — batched F01–F44 FFI: shapes, finiteness,
    determinism, z_win behaviour, null-slice legality, NaN scalars.
  * consensus kernels vs `app.sidechain.consensus_direction` — the LIVE
    Python combination (the Part-2 ablation's locked reference).
  * `kyle_lambda` vs `app.micro_alpha.kyle_lambda` — the LIVE causal OLS.
  * `ou_fpt_probs` contract — probabilities in [0,1], monotone in R,
    driftless agreement at 1:1 (≈0.469), both schemes.
  * langevin / kramers / physics_votes finiteness + shape.

References are the LIVE implementations, not restatements of the Rust.
"""
from __future__ import annotations

import numpy as np

import p11_fast_core as fc

TOL = 1e-6


# ─────────────────────────── liveness ───────────────────────────
def test_new_exports_present():
    for fn in (fc.formulas_batch, fc.ou_fpt_probs, fc.langevin_energy,
               fc.kramers_escape, fc.kyle_lambda, fc.physics_votes,
               fc.consensus_trimmed_mean, fc.consensus_weighted_median,
               fc.consensus_kde_mode):
        assert callable(fn)


# ───────────────────── formulas_batch contract ──────────────────
def _mini_inputs(n: int = 48) -> dict:
    rng = np.random.default_rng(7)
    px = 100.0 + np.cumsum(rng.normal(0, 0.2, n))
    return {
        "n": n, "w": 40, "z_win": 16,
        "p": px, "v": rng.uniform(1, 9, n), "t": np.arange(n, dtype=float),
        "o": px + rng.normal(0, 0.05, n),
        "h": px + np.abs(rng.normal(0.3, 0.1, n)),
        "l": px - np.abs(rng.normal(0.3, 0.1, n)),
        "off": np.arange(n + 1, dtype=np.int64) * 3,
        # per-bar scalars incl. the NaN-absent contract
        "liq": np.full(n, np.nan), "brain": np.ones(n),
        "conf": np.full(n, np.nan), "rt_bps": np.zeros(n),
    }


def test_formulas_batch_shape_and_finite():
    n = 48
    raw, z = fc.formulas_batch(_mini_inputs(n))
    assert raw.shape == (n, 44) and z.shape == (n, 44)
    assert np.isfinite(raw).all(), "raw must be zero-NaN/Inf"
    assert np.isfinite(z).all(), "z must be zero-NaN/Inf"


def test_formulas_batch_deterministic():
    a_raw, a_z = fc.formulas_batch(_mini_inputs())
    b_raw, b_z = fc.formulas_batch(_mini_inputs())
    np.testing.assert_array_equal(a_raw, b_raw)
    np.testing.assert_array_equal(a_z, b_z)


def test_formulas_batch_zwin_changes_z_not_raw():
    base = _mini_inputs()
    raw16, z16 = fc.formulas_batch(dict(base, z_win=16))
    raw64, z64 = fc.formulas_batch(dict(base, z_win=64))
    np.testing.assert_array_equal(raw16, raw64)   # raw is z-independent
    assert not np.allclose(z16, z64), "z window must affect z"


def test_formulas_batch_null_slices_legal():
    # only the tape arrays; every ring/history field absent (null, len 0)
    n = 12
    raw, z = fc.formulas_batch({
        "n": n, "w": 40,
        "p": np.full(n, 100.0), "o": np.full(n, 100.0),
        "h": np.full(n, 100.5), "l": np.full(n, 99.5),
        "v": np.ones(n), "t": np.arange(n, dtype=float),
        "off": np.arange(n + 1, dtype=np.int64),
    })
    assert np.isfinite(raw).all() and np.isfinite(z).all()


# ─────────────── consensus kernels vs sidechain (live) ──────────
def test_consensus_parity_vs_sidechain():
    from app.sidechain import consensus_direction
    rng = np.random.default_rng(21)
    checked = {"mean": 0, "median": 0, "kde": 0, "mean+median": 0,
               "mean+median+kde": 0}
    for _ in range(60):
        vals = rng.normal(0, 0.4, 7)
        wts = rng.uniform(0.1, 1.0, 7)
        # the native KDE kernel is vals-only (wrapper contract); the
        # sidechain helper takes weights — compare kde-bearing stats on
        # uniform weights where the two are the same function
        w_kde = np.ones(7)
        for stat in checked:
            w_use = w_kde if "kde" in stat else wts
            py = consensus_direction(vals, w_use, stat=stat)
            m = fc.consensus_trimmed_mean(vals, w_use)
            d = fc.consensus_weighted_median(vals, w_use)
            k = fc.consensus_kde_mode(vals)[0]
            if stat == "mean":
                v_rs = m
            elif stat == "median":
                v_rs = d
            elif stat == "kde":
                v_rs = k
            elif stat == "mean+median":
                v_rs = 0.5 * (m + d)
            else:
                v_rs = (m + d + k) / 3.0
            rs = 1 if v_rs > 1e-9 else (-1 if v_rs < -1e-9 else 0)
            assert rs == py, (
                f"{stat}: python side {py} != rust side {rs} "
                f"(value {v_rs:.6f}) vals={vals}")
            checked[stat] += 1
    assert all(v == 60 for v in checked.values())


def test_consensus_values_sane():
    v = np.array([-0.8, -0.1, 0.0, 0.2, 0.4, 0.9, 0.5])
    w = np.ones(7)
    m = fc.consensus_trimmed_mean(v, w)
    assert v.min() <= m <= v.max()
    d = fc.consensus_weighted_median(v, w)
    assert d in set(v.tolist())
    mode, dens = fc.consensus_kde_mode(v)
    assert v.min() <= mode <= v.max() and dens >= 0


# ─────────────────── kyle λ vs micro_alpha (live) ───────────────
def test_kyle_lambda_matches_micro_alpha():
    from types import SimpleNamespace

    from app.micro_alpha import kyle_lambda
    rng = np.random.default_rng(5)
    n, window = 200, 60
    c = 100.0 + np.cumsum(rng.normal(0, 0.15, n))
    v = rng.uniform(1, 8, n)
    tb = rng.uniform(0, 1, n) * v
    bars = SimpleNamespace(c=c, v=v, taker_buy_v=tb)
    i = n - 1
    ref = kyle_lambda(bars, i, window=window)
    assert np.isfinite(ref)
    px = np.log(np.maximum(c[i - window:i + 1], 1e-12))
    dp = np.diff(px)
    got = fc.kyle_lambda(dp,
                         tb[i - window + 1:i + 1],
                         v[i - window + 1:i + 1])
    assert abs(got - ref) < TOL, (got, ref)


# ─────────────────────── fpt / physics contracts ────────────────
def _mc_tp_first(entry: float, sl: float, R: float, T: int,
                 sigma: float, nu: float = 0.0, n: int = 20000,
                 seed: int = 1) -> float:
    """Reference: Monte-Carlo P(TP before SL) — SL fixed at -sl, TP at
    +sl*R (the harness geometry), Gaussian steps with drift nu."""
    r = np.random.default_rng(seed)
    paths = entry + np.cumsum(r.normal(nu, sigma, (n, T)), axis=1)
    hs = paths <= entry - sl
    ht = paths >= entry + sl * R
    fs = np.where(hs.any(1), hs.argmax(1), 10 ** 9)
    ft = np.where(ht.any(1), ht.argmax(1), 10 ** 9)
    return float((ft < fs).mean())


def test_ou_fpt_contracts():
    rng = np.random.default_rng(11)
    prices = 100.0 + np.cumsum(rng.normal(0, 0.4, 400))
    sl = float(np.std(np.diff(prices)) * 20)
    nu = float((prices[-1] - prices[0]) / len(prices))
    for scheme in (0, 1):
        p = fc.ou_fpt_probs(prices, sl, horizon=200.0, scheme=scheme)
        assert p.shape == (3,)
        assert np.isfinite(p).all()
        assert (p >= 0).all() and (p <= 1).all()
        # monotone in R: a wider TP can never be likelier than a nearer one
        assert p[0] >= p[1] - 1e-9 >= p[2] - 2e-9, p
        # MC-anchored: within 0.05 of the reference first-passage at all
        # three ratios (measured worst |diff| = 0.029 across the receipt
        # windows; the old drift-fit regime was off by up to 0.45).
        for k, R in enumerate((1.0, 1.5, 2.0)):
            mc = _mc_tp_first(prices[0], sl, R, 200, 0.4, nu)
            assert abs(p[k] - mc) < 0.05, (scheme, R, p[k], mc)
    # the two schemes agree with each other (shared model, split only)
    p0 = fc.ou_fpt_probs(prices, sl, 200.0, 0)
    p1 = fc.ou_fpt_probs(prices, sl, 200.0, 1)
    assert np.max(np.abs(p0 - p1)) < 0.01, (p0, p1)
    # driftless 1:1 sits at the symmetric first-passage ≈ 0.5
    w = np.cumsum(rng.normal(0, 0.4, 399))
    w = np.concatenate([[0.0], w])
    w = w - w[-1] * np.arange(400) / 399.0
    dr = 100.0 + w
    pd = fc.ou_fpt_probs(dr, 1.0, 200.0, 1)
    assert abs(pd[0] - 0.5) < 0.02, pd


def test_langevin_kramers_votes_finite():
    rng = np.random.default_rng(9)
    px = 100.0 + np.cumsum(rng.normal(0, 0.3, 300))
    e = fc.langevin_energy(px, horizon=24)
    k = fc.kramers_escape(px, barrier=2.0)
    assert np.isfinite(e) and np.isfinite(k)
    v = fc.physics_votes(px, np.full(300, 4.0), w=120)
    assert isinstance(v, np.ndarray) and np.isfinite(v).all()
