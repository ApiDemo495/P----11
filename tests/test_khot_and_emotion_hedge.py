"""Unit & integration tests for KH-OT-TE operator and verified emotion+hedge edge module."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.emotion_hedge_edge import VERIFIED_CHANNELS, compute_emotion_hedge_edge
from app.khot_operator import (
    _safe_z,
    compute_hamiltonian_state,
    compute_koopman_metrics,
    compute_te_leader_matrix,
    compute_wasserstein_shift,
    khot_asset_signal,
)

ROOT = Path(__file__).resolve().parents[1]


def test_safe_z_handles_zero_and_nan():
    zeros = np.zeros(50, dtype=np.float64)
    out = _safe_z(zeros, 20)
    assert np.all(out == 0.0)
    arr = np.arange(50, dtype=np.float64)
    arr[10] = float("nan")
    arr[11] = float("inf")
    out2 = _safe_z(arr, 20)
    assert np.all(np.isfinite(out2))


def test_koopman_wasserstein_hamiltonian_and_te_contracts():
    rng = np.random.default_rng(7)
    state = rng.normal(0, 1, size=(120, 4))
    kp = compute_koopman_metrics(state, lags=3, reg=0.25)
    assert 0.0 <= kp["stability"] <= 1.0
    assert -3.0 <= kp["proj_ret"] <= 3.0

    # Stationary vs sharp shift must raise W_1 distance and cut risk_scale
    stat_r = rng.normal(0, 0.01, size=300)
    shift_r = stat_r.copy()
    shift_r[-48:] = rng.normal(-0.025, 0.04, size=48)
    w_stat = compute_wasserstein_shift(stat_r)
    w_shift = compute_wasserstein_shift(shift_r)
    assert w_shift["w1_dist"] > w_stat["w1_dist"]
    assert w_shift["w1_risk_scale"] < w_stat["w1_risk_scale"]

    closes = 100.0 * np.exp(np.cumsum(shift_r))
    ham_shock = compute_hamiltonian_state(closes, w1_dist=0.95, koopman_rho=0.9)
    assert ham_shock["state"] == "SHOCK_ABSTAIN"

    # TE matrix must produce non-zero directed edge when asset 0 leads asset 1 by 4 bars
    base = rng.normal(0, 0.01, size=270)
    mat = np.column_stack([base, np.roll(base, 4) * 0.8 + rng.normal(0, 0.005, size=270), rng.normal(0, 0.01, size=270)])
    leaders, te_imp, edges = compute_te_leader_matrix(mat, ["AAAUSDT", "BBBUSDT", "CCCUSDT"], lag=4, window=240)
    assert leaders["AAAUSDT"] > leaders["CCCUSDT"]
    assert abs(te_imp["BBBUSDT"]) > 0.0
    assert edges and edges[0]["from"] == "AAA" and edges[0]["to"] == "BBB"


def test_khot_asset_signal_abstains_on_short_history():
    res = khot_asset_signal(
        closes=np.ones(50),
        volumes=np.ones(50),
        taker_buy=np.ones(50) * 0.5,
        funding=np.zeros(50),
    )
    assert res["ok"] is False
    assert res["side"] == 0
    assert res["risk_scale"] == 0.0


def test_emotion_hedge_excludes_paxg_and_missing_lake():
    p = compute_emotion_hedge_edge("PAXG")
    assert p["ok"] is False
    assert p["status"] == "excluded_spot_only"
    assert p["signals"] == {}

    m = compute_emotion_hedge_edge("BTC", lake_db=ROOT / "data/missing_lake.db")
    assert m["ok"] is False
    assert m["status"] == "lake_missing"
    assert VERIFIED_CHANNELS == ("E_EMOTION_CONT", "E_RETAIL_LS_FADE", "H_FUND_FADE_7D")
