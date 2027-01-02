"""Comprehensive tests for app/trigger_engine.py and Paper Book pending triggers."""
from __future__ import annotations

import time

from app import paper_book as pb
from app import trigger_engine as te


def test_dynamic_rr_strictly_clamped_1_to_3() -> None:
    lo = te.dynamic_rr(ker=0.0, room_atr=0.0)
    hi = te.dynamic_rr(ker=5.0, room_atr=50.0)
    mid = te.dynamic_rr(ker=0.30, room_atr=3.0)
    assert 1.0 <= lo <= 3.0
    assert 1.0 <= hi <= 3.0
    assert 1.0 <= mid <= 3.0
    assert lo < mid <= hi


def test_drift_breaker_trips_on_bad_pf_or_loss_streak() -> None:
    assert te.check_drift_breaker([{"pnl_bps": -10}] * 3)["tripped"] is False  # warmup
    bad = [{"pnl_bps": -50.0}] * 10
    r = te.check_drift_breaker(bad)
    assert r["tripped"] is True and r["pf"] == 0.0 and r["loss_streak"] >= 6

    good = [{"pnl_bps": 100.0}, {"pnl_bps": -50.0}] * 6
    assert te.check_drift_breaker(good)["tripped"] is False


def test_pending_trigger_lifecycle_stop_vs_limit_and_cancel(tmp_path) -> None:
    book = pb.LocalPaperBook(path=str(tmp_path / "pb.db"), initial_equity=10.0)
    t0 = time.time()

    # 1. Pre-entry invalidation cancels trigger cleanly without opening position
    tr1 = book.arm_trigger(
        symbol="BTC", action="BUY_STOP", side="BUY", order_type="STOP",
        trigger_price=65_000.0, invalidation_price=62_000.0, sl=63_000.0, tp=69_000.0,
        expiry_hours=24.0, now_ts=t0,
    )
    assert tr1["ok"] is True
    ev1 = book.process_triggers({"BTC": 61_900.0}, now_ts=t0 + 60.0)
    assert ev1[0]["event"] == "invalidated"
    assert book.status()["open_count"] == 0

    # 2. Expiry cancels trigger cleanly
    tr2 = book.arm_trigger(
        symbol="ETH", action="BUY_LIMIT", side="BUY", order_type="LIMIT",
        trigger_price=2_000.0, invalidation_price=1_850.0, sl=1_900.0, tp=2_200.0,
        expiry_hours=1.0, now_ts=t0,
    )
    ev2 = book.process_triggers({"ETH": 2_050.0}, now_ts=t0 + 4000.0)
    assert ev2[0]["event"] == "expired"
    assert tr2["ok"] is True

    # 3. LIMIT requires STRICT penetration (exact touch does NOT fill!)
    tr3 = book.arm_trigger(
        symbol="SOL", action="BUY_LIMIT", side="BUY", order_type="LIMIT",
        trigger_price=100.0, invalidation_price=90.0, sl=95.0, tp=110.0,
        expiry_hours=24.0, now_ts=t0,
    )
    assert tr3["ok"] is True
    assert book.process_triggers({"SOL": 100.0}, now_ts=t0 + 60.0) == []  # exact touch != penetration
    ev3 = book.process_triggers({"SOL": 99.5}, now_ts=t0 + 120.0)
    assert ev3[0]["event"] == "filled"
    assert book.status()["open_count"] == 1

    # 4. STOP fills on touch and charges taker + slippage
    tr4 = book.arm_trigger(
        symbol="BNB", action="BUY_STOP", side="BUY", order_type="STOP",
        trigger_price=500.0, invalidation_price=470.0, sl=480.0, tp=540.0,
        expiry_hours=24.0, now_ts=t0,
    )
    assert tr4["ok"] is True
    ev4 = book.process_triggers({"BNB": 500.0}, now_ts=t0 + 120.0)
    assert ev4[0]["event"] == "filled"
    assert ev4[0]["position"]["entry"] > 500.0  # slippage applied on STOP entry
    book.close()


def test_trigger_snapshot_default_wait_and_api_endpoints() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    snap = te.trigger_snapshot(equity_usdt=10.0)
    assert snap["ok"] is True
    assert snap["recalibration"]["rr_range"] == [1.0, 3.0]
    paxg = next(x for x in snap["triggers"] if x["asset"] == "PAXG")
    assert paxg["state"] == "WAIT"
    assert "20 bp" in paxg["reason"]

    client = TestClient(app)
    r = client.get("/api/triggers?equity=10")
    assert r.status_code == 200 and r.json()["ok"] is True
    r2 = client.get("/api/profit-engines?equity=10")
    assert r2.status_code == 200 and r2.json()["ok"] is True
