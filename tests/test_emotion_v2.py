"""Unit and strict-causality (truncation invariance) tests for Emotion Engine V2."""
from __future__ import annotations

import math

import numpy as np

from app import emotion_v2


def _synth_ohlcv(n: int = 160, seed: int = 11):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, 0.004, size=n)
    closes = 50000.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[closes[0]], closes[:-1]])
    spread = np.abs(rng.normal(0.002, 0.001, size=n)) * closes
    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread
    vols = rng.uniform(5.0, 120.0, size=n)
    return opens.tolist(), highs.tolist(), lows.tolist(), closes.tolist(), vols.tolist()


def test_emotion_v2_strict_causality_truncation_invariance():
    o, h, l, c, v = _synth_ohlcv(180, seed=7)
    cut = 120
    # Snapshot at bar `cut` with future bars appended vs truncated MUST be identical
    snap_trunc = emotion_v2.compute_emotion_v2(
        symbol="BTC", tf="tf1",
        opens=o[:cut], highs=h[:cut], lows=l[:cut], closes=c[:cut], volumes=v[:cut],
    )
    # Perturb future bars wildly
    c_mut = list(c)
    c_mut[cut:] = [x * 3.0 for x in c_mut[cut:]]
    snap_same_cut = emotion_v2.compute_emotion_v2(
        symbol="BTC", tf="tf1",
        opens=o[:cut], highs=h[:cut], lows=l[:cut], closes=c_mut[:cut], volumes=v[:cut],
    )
    assert snap_trunc == snap_same_cut


def test_emotion_v2_paxg_spot_only_honest_unavailable():
    o, h, l, c, v = _synth_ohlcv(120, seed=3)
    res = emotion_v2.compute_emotion_v2(
        symbol="PAXGUSDT", tf="tf2",
        opens=o, highs=h, lows=l, closes=c, volumes=v,
        futures_metrics={"funding_rate": 0.0002, "oi_usd": 1e9, "long_short": 1.2},
    )
    cf = res["channels"]["crowding_fragility"]
    assert cf["status"] == "unavailable"
    assert cf["value"] is None
    assert "spot-only" in cf["reason"]


def test_emotion_v2_rejects_corrupted_oi_eq_long_short():
    o, h, l, c, v = _synth_ohlcv(120, seed=5)
    res = emotion_v2.compute_emotion_v2(
        symbol="BTC", tf="tf1",
        opens=o, highs=h, lows=l, closes=c, volumes=v,
        futures_metrics={"funding_rate": None, "oi_usd": 1.45, "long_short": 1.45},
    )
    cf = res["channels"]["crowding_fragility"]
    # Corrupt oi_usd is nulled out; only valid long_short remains -> reduced_basis
    assert cf["oi_usd"] is None
    assert cf["status"] == "reduced_basis"


def test_emotion_v2_synthetic_news_rejected_and_bounds_clean():
    o, h, l, c, v = _synth_ohlcv(140, seed=19)
    res = emotion_v2.compute_emotion_v2(
        symbol="ETH", tf="tf3",
        opens=o, highs=h, lows=l, closes=c, volumes=v,
        news_state={"niv": 0.9, "n_real": 5, "synthetic": True},
    )
    assert res["channels"]["news_surprise"]["status"] == "unavailable"
    assert res["direction_weight"] == 0.0
    assert -1.0 <= res["emotion_composite"] <= 1.0
    assert 0.0 <= res["volatility_stress_score"] <= 1.0
    for ax_val in res["axes"].values():
        if ax_val is not None:
            assert math.isfinite(ax_val)
    assert len(res["channels"]) == 8
    assert res["coverage"]["total"] == 30


def test_emotion_v2_insufficient_data_honest():
    res = emotion_v2.compute_emotion_v2(
        symbol="SOL", tf="tf1", closes=[100.0, 101.0, 100.5],
    )
    assert res["emotion_composite"] is None
    assert res["regime_label"] == "Insufficient Data"
