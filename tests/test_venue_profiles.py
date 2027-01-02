"""Tests for pluggable Execution Venue Profiles and exchange-filter safety guards."""
from __future__ import annotations

import pytest

from app import exchange_filters as ef
from app import venue_profiles as vp


def test_all_five_presets_and_bnb_discount() -> None:
    presets = vp.builtin_presets()
    assert set(presets) == {"binance_usdm", "bybit_perp", "okx_perp", "spot_generic", "custom_cfd"}

    b = presets["binance_usdm"]
    assert b.fee_rt_bps_only(maker=False) == 10.0
    assert b.fee_rt_bps_only(maker=True) == 4.0
    b.bnb_discount_enabled = True
    assert b.fee_rt_bps_only(maker=False) == 9.0
    assert b.fee_rt_bps_only(maker=True) == 3.6

    sp = presets["spot_generic"]
    assert sp.long_only is True and sp.uses_funding is False
    assert sp.fee_rt_bps_only(maker=False) == 20.0
    sp.bnb_discount_enabled = True
    assert sp.fee_rt_bps_only(maker=False) == 15.0

    assert presets["bybit_perp"].fee_rt_bps_only(maker=False) == 11.0
    assert presets["okx_perp"].fee_rt_bps_only(maker=False) == 10.0


def test_btc_eth_step_floor_and_never_rounds_up_risk() -> None:
    presets = vp.builtin_presets()
    b = presets["binance_usdm"]
    # Below $50k BTC, $50 min notional / $49k = 0.00102 -> ceil to 0.002 BTC (~$98)
    qty, mn = vp.min_legal_notional(b, "BTC", 49_000.0)
    assert qty == 0.002
    assert mn == pytest.approx(98.0, abs=0.1)

    elig_10 = vp.asset_eligibility(b, "BTC", 49_000.0, equity_usdt=10.0, risk_pct=1.0, stop_bps=150.0)
    assert elig_10["eligible"] is False
    assert elig_10["approved_qty"] == 0.0  # floored, NEVER rounded up!
    assert "LEVERAGE" in elig_10["badge"] or "NEEDS" in elig_10["badge"]

    # ETH $20 min notional / $2000 = 0.01 ETH
    eq, emn = vp.min_legal_notional(b, "ETH", 2_000.0)
    assert eq == 0.01 and emn == pytest.approx(20.0, abs=0.1)


def test_cfd_effective_leverage_and_min_stop_guards() -> None:
    cfd = vp.builtin_presets()["custom_cfd"]
    elig = vp.asset_eligibility(cfd, "BTC", 49_200.0, equity_usdt=10.0, stop_bps=150.0)
    assert elig["eligible"] is False
    assert "EFFECTIVE LEVERAGE" in elig["badge"]
    assert elig["effective_leverage_at_min"] == pytest.approx(49.2, abs=0.5)

    tight = vp.asset_eligibility(cfd, "BTC", 49_200.0, equity_usdt=1_000.0, stop_bps=10.0)
    assert tight["eligible"] is False
    assert "MIN STOP" in tight["badge"]


def test_reduce_only_exits_exempt_from_min_notional() -> None:
    cfd = vp.builtin_presets()["custom_cfd"]
    res = ef.legal_order_for_profile(
        "BTCUSDT", 60_000.0, 0.01, -1, profile=cfd, equity_usdt=10.0, reduce_only=True
    )
    assert res["ok"] is True
    assert res["reduce_only"] is True
    assert "REDUCE-ONLY" in res["badge"]


def test_venue_profiles_api_roundtrip(monkeypatch, tmp_path) -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setattr(vp, "PROFILE_STATE_PATH", tmp_path / "venue_profile.json")
    client = TestClient(app)
    r = client.get("/api/venue-profiles?equity=10")
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True and d["active_id"] == "binance_usdm"
    assert set(d["eligibility"]) == {"BTC", "ETH", "BNB", "SOL", "PAXG"}

    r2 = client.put("/api/venue-profiles/active", json={"id": "bybit_perp", "overrides": {"slippage_bps": 1.5}})
    assert r2.status_code == 200 and r2.json()["active"]["id"] == "bybit_perp"
    # Restore default preset
    client.put("/api/venue-profiles/active", json={"id": "binance_usdm"})
