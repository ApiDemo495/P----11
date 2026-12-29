"""Lean tests for kept app/alpha_lab.py and app/barriers.py core math."""
from __future__ import annotations

import numpy as np

from app import alpha_lab as lab
from app.barriers import FRICTION_MULT, breakeven_ratchet, friction_floor_bps, levels, vol_scaled


def _synth_bars(n: int = 800, seed: int = 42) -> lab.Bars:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float) * 60.0
    r = rng.normal(0.0, 0.0025, size=n)
    c = 100.0 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.001, size=n)))
    low = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.001, size=n)))
    v = rng.uniform(50.0, 500.0, size=n)
    tb = v * rng.uniform(0.35, 0.65, size=n)
    qv = v * c
    return lab.Bars(
        t=t, o=o, h=h, l=low, c=c, v=v,
        quote_v=qv, trades=rng.integers(5, 50, size=n).astype(float),
        taker_buy_v=tb, taker_buy_qv=tb * c,
    )


def test_purged_folds_respect_embargo() -> None:
    folds = lab.purged_folds(600, folds=5, embargo=20)
    assert len(folds) == 5
    for tr, te in folds:
        lo, hi = int(te.min()), int(te.max())
        assert not np.any((tr >= lo - 20) & (tr <= hi + 20))


def test_triple_barrier_sl_first_ties_both_sides() -> None:
    b = lab.Bars(
        t=np.array([0.0, 60.0, 120.0]),
        o=np.array([100.0, 100.0, 100.0]),
        h=np.array([100.5, 105.0, 101.0]),
        l=np.array([99.5, 95.0, 99.0]),
        c=np.array([100.0, 100.0, 100.0]),
        v=np.array([10.0, 10.0, 10.0]),
    )
    rl = lab.triple_barrier(b, 0, horizon=2, pt_frac=0.02, sl_frac=0.02, direction=1)
    rs = lab.triple_barrier(b, 0, horizon=2, pt_frac=0.02, sl_frac=0.02, direction=-1)
    assert rl["barrier"] == "sl" and rl["label"] == -1 and rl["ret"] < 0
    assert rs["barrier"] == "sl" and rs["label"] == -1 and rs["ret"] < 0


def test_barrier_levels_and_breakeven_guard() -> None:
    long = levels(100.0, 1, 40.0, tf="TF4", friction_bps=12.0)
    short = levels(100.0, -1, 40.0, tf="TF4", friction_bps=12.0)
    assert long["sl"] < long["entry"] < long["tp"]
    assert short["tp"] < short["entry"] < short["sl"]
    assert friction_floor_bps(12.0) == FRICTION_MULT * 12.0
    assert vol_scaled(40.0, tf="TF4", friction_bps=12.0)["tp_bps"] >= friction_floor_bps(12.0)
    # Huge fee must NEVER push long stop above current price px.
    r = breakeven_ratchet(100.0, 99.0, 100.2, 100.15, direction=1, round_trip_bps=80.0)
    assert r["stop"] <= 100.15


def test_evaluate_symbol_smoke() -> None:
    b = _synth_bars(900, seed=7)
    r = lab.evaluate_symbol(b, horizon=8, friction_bps=12.0)
    assert "after" in r and "before" in r and "barriers" in r
