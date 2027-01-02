"""Tests for app/profit_engines.py and its loss-blocker guardrails."""
from __future__ import annotations

from app import profit_engines as pe


def test_loss_blocker_catches_every_losing_setup() -> None:
    b_short = pe.loss_blocker_check("BTC", 60, equity_usdt=10.0)
    assert b_short["blocked"] is True
    assert any("<24h" in r for r in b_short["reasons"])

    b_paxg = pe.loss_blocker_check("PAXG", 24 * 60, equity_usdt=100.0)
    assert b_paxg["blocked"] is True
    assert any("PAXG" in r for r in b_paxg["reasons"])

    b_chop = pe.loss_blocker_check("BTC", 21 * 24 * 60, equity_usdt=100.0, ker_24h=0.10)
    assert b_chop["blocked"] is True
    assert any("KER" in r for r in b_chop["reasons"])

    b_lev = pe.loss_blocker_check("BTC", 21 * 24 * 60, equity_usdt=100.0, leverage=3.0)
    assert b_lev["blocked"] is True
    assert any("leverage" in r for r in b_lev["reasons"])

    b_rungs = pe.loss_blocker_check("BTC", 21 * 24 * 60, equity_usdt=10.0, rungs=4)
    assert b_rungs["blocked"] is True
    assert any("MIN_NOTIONAL" in r for r in b_rungs["reasons"])

    ok = pe.loss_blocker_check("BTC", 21 * 24 * 60, equity_usdt=100.0, leverage=1.0, ker_24h=0.45, rungs=1)
    assert ok["blocked"] is False
    assert ok["verdict"] == "ALLOWED"


def test_profit_engine_snapshot_and_endpoints() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    snap = pe.profit_engine_snapshot(equity_usdt=10.0)
    assert snap["ok"] is True
    assert snap["allocation_plan"]["mode"] == "SINGLE_ASSET_TREND_OR_CASH"
    assert len(snap["loss_blockers_active"]) >= 4

    snap_big = pe.profit_engine_snapshot(equity_usdt=100.0)
    assert snap_big["allocation_plan"]["mode"] == "HYBRID_60_CARRY_40_TSMOM_LO"

    client = TestClient(app)
    r = client.get("/api/profit-engines?equity=10")
    assert r.status_code == 200 and r.json()["ok"] is True
    r2 = client.get("/api/profit-engines/block-check?asset=BTC&minutes=60&equity=10")
    assert r2.status_code == 200 and r2.json()["blocked"] is True
