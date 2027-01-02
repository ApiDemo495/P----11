"""Unit tests for non-physics frontier operators and dedicated PAXG gold-only alpha."""
from __future__ import annotations

import math

import numpy as np

from app.alpha_frontier import (
    compute_frontier_bundle,
    fisher_rao_signed_velocity,
    hawkes_signed_intensity,
    path_signature_levy_area,
    rough_vol_vr_break,
    tda_h1_persistence_score,
    trade_complexity_signal,
    wasserstein1_signed_shift,
)
from app.gold_only_alpha import (
    gold_macro_score,
    gold_session_filter,
    gold_technical_regime,
)


def test_frontier_operators_handle_zeros_and_short_arrays() -> None:
    z = np.zeros(80, dtype=np.float64)
    assert path_signature_levy_area(z, z) == 0.0
    assert wasserstein1_signed_shift(z[:24], z) == 0.0
    assert fisher_rao_signed_velocity(z[:24], z) == 0.0
    vr, h = rough_vol_vr_break(z)
    assert vr == 0.0 and 0.0 <= h <= 1.0
    assert hawkes_signed_intensity(z) == 0.0
    assert tda_h1_persistence_score(z) == 0.0
    tc = trade_complexity_signal(z, z, z, z)
    assert tc["flow_imb_24h"] == 0.0 and tc["wash_penalty"] == 0.0


def test_frontier_bundle_finite_and_bounded() -> None:
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 0.01, size=200)
    lead = np.roll(r, -1)
    lead[-1] = 0.02
    v = rng.uniform(100.0, 500.0, size=200)
    tr = rng.uniform(50.0, 200.0, size=200)
    tb = v * 0.55
    basis = rng.normal(2.0, 5.0, size=200)
    dvol = np.linspace(50.0, 62.0, 200)

    out = compute_frontier_bundle(r, lead, v, tr, tb, basis_bps=basis, dvol=dvol, bybit_basis_bps=basis * 0.8)
    for k, val in out.items():
        assert math.isfinite(float(val)), f"{k} not finite: {val}"
    assert -1.0 <= out["sig_levy_area"] <= 1.0
    assert -1.0 <= out["w1_shift"] <= 1.0
    assert -1.0 <= out["fisher_rao_vel"] <= 1.0
    assert -1.0 <= out["flow_imb_24h"] <= 1.0
    assert out["dvol_chg_24h"] > 0.0


def test_levy_area_antisymmetry() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 0.01, size=60)
    y = rng.normal(0.0, 0.01, size=60)
    a_xy = path_signature_levy_area(x, y)
    a_yx = path_signature_levy_area(y, x)
    assert math.isclose(a_xy, -a_yx, abs_tol=1e-9)


def test_gold_only_macro_and_session_literal_zeros() -> None:
    gm0 = gold_macro_score(dxy_chg_20d=0.0, us10y_chg_20d=0.0, vix_level=18.0, vix_chg_5d=0.0, hy_chg_20d=0.0)
    assert gm0["dollar_channel"] == 0.0
    assert gm0["real_yield_channel"] == 0.0
    assert gm0["safe_haven_vix"] == 0.0
    assert gm0["credit_stress"] == 0.0
    assert gm0["gold_macro_score"] == 0.0

    # Falling DXY + falling US10Y + rising VIX -> bullish gold macro score
    gm_bull = gold_macro_score(dxy_chg_20d=-0.03, us10y_chg_20d=-0.10, vix_level=28.0, vix_chg_5d=0.25)
    assert gm_bull["gold_macro_score"] > 0.4

    s_ny = gold_session_filter(14)
    assert s_ny["ny_overlap"] and s_ny["active_gold_session"]
    s_asia = gold_session_filter(2)
    assert s_asia["asia_quiet"] and not s_asia["active_gold_session"]


def test_gold_technical_regime_is_spot_long_only() -> None:
    n = 1500
    closes = np.linspace(2000.0, 2400.0, n)
    highs = closes * 1.002
    lows = closes * 0.998
    vols = np.full(n, 100.0)
    reg = gold_technical_regime(closes, highs, lows, vols, utc_hour=14)
    assert reg["ready"] is True
    assert reg["market"] == "spot"
    assert reg["venue"] == "spot_generic"
    assert reg["long_only"] is True
    assert reg["long_bias"] > 0.8
    assert reg["action"] == "LONG_SPOT_CANDIDATE"
