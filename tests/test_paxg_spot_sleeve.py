"""Regression tests for first-class PAXGUSDT spot_generic experimental sleeve."""
from __future__ import annotations

import sqlite3

import numpy as np

from app import cost_gate, orderflow_engine, trigger_engine
from app import venue_profiles as vp
from app.advanced import pairs_vote
from app.agent_committee import lead_lag_vote
from app.news import NewsSystem
from app.paper_book import LocalPaperBook


def _seed_paxg_spot_db(db_path, n: int = 1600, trend: float = 0.0003) -> None:
    con = sqlite3.connect(str(db_path))
    con.execute(
        "CREATE TABLE IF NOT EXISTS bars ("
        "symbol TEXT, market TEXT, interval TEXT, open_time_ms INTEGER, "
        "open REAL, high REAL, low REAL, close REAL, volume REAL, "
        "taker_buy_base REAL, trades INTEGER)"
    )
    t0 = 1_700_000_000_000
    px = 2000.0
    rows = []
    for i in range(n):
        o = px
        c = px * (1.0 + trend + 0.0005 * np.sin(i / 7.0))
        h = max(o, c) * 1.002
        l = min(o, c) * 0.998
        v = 100.0
        rows.append(("PAXGUSDT", "spot", "1h", t0 + i * 3_600_000, o, h, l, c, v, v * 0.55, 100))
        px = c
    con.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_paxg_trigger_uses_spot_only_and_experimental_disclosure(tmp_path):
    db = tmp_path / "lake.db"
    _seed_paxg_spot_db(db, n=1600, trend=0.0003)
    # Even when active profile is binance_usdm (perp), PAXG MUST auto-route to spot_generic
    prof = vp.builtin_presets()["binance_usdm"]
    snap = trigger_engine.trigger_snapshot(db_path=db, equity_usdt=10.0, profile=prof)
    paxg = next(x for x in snap["triggers"] if x["asset"] == "PAXG")
    assert paxg["market"] == "spot"
    assert paxg["venue_profile"] == "spot_generic"
    assert paxg["long_only"] is True
    assert paxg["uses_funding"] is False
    assert paxg["funding_apr_168h_pct"] is None
    assert paxg["sleeve"] == "PAXG_tsmom_30_60_LO"
    assert paxg["paper_only"] is True and paxg["experimental"] is True
    assert "EXPERIMENTAL" in paxg["status_badge"]
    assert paxg["paxg_6y_stats"]["oos_2025_2026"]["dsr"] == 0.523
    assert paxg["state"] in ("WAIT", "ARMED", "ACTIVE")
    if paxg["state"] == "ARMED":
        assert paxg["side"] == "BUY"
        assert paxg["sl_price"] < paxg["trigger_price"] < paxg["tp1_price"] < paxg["tp4_price"]


def test_paxg_paper_book_rejects_short_and_charges_spot_fee(tmp_path):
    pb = LocalPaperBook(path=str(tmp_path / "pb.db"), initial_equity=10.0)
    try:
        bad = pb.open_position(symbol="PAXG", tf="position", side="SELL", entry=3000.0, tp=2900.0, sl=3050.0)
        assert bad["ok"] is False and "long-only" in bad["error"]
        bad_tr = pb.arm_trigger(
            symbol="PAXG", action="SELL_STOP", side="SELL", order_type="STOP",
            trigger_price=2990.0, invalidation_price=3020.0, sl=3050.0, tp=2850.0,
        )
        assert bad_tr["ok"] is False and "long-only" in bad_tr["error"]
        good = pb.open_position(symbol="PAXG", tf="position", side="BUY", entry=3000.0, tp=3300.0, sl=2900.0, notional=5.0)
        assert good["ok"] is True
        # spot_generic default taker = 20 bp RT => 10 bp per side ($5 * 0.001 = $0.005)
        assert abs(good["fee_open"] - 0.005) < 1e-6
    finally:
        pb.close()


def test_paxg_orderflow_never_queries_futures_um(tmp_path, monkeypatch):
    db = tmp_path / "lake.db"
    _seed_paxg_spot_db(db, n=150, trend=0.0001)
    # Plant a poison futures_um row so any futures_um query would expose itself
    con = sqlite3.connect(str(db))
    con.execute(
        "INSERT INTO bars VALUES ('PAXGUSDT','futures_um','1h',?,99999,99999,99999,99999,1,1,1)",
        (1_800_000_000_000,),
    )
    con.commit()
    con.close()
    monkeypatch.setattr(orderflow_engine, "LAKE_DB", db)
    bars = orderflow_engine._load_lake_delta_bars("PAXG", limit=24)
    assert bars and all(b["market"] == "spot" for b in bars)
    assert all(b["c"] < 10_000 for b in bars)


def test_paxg_cost_gate_and_peer_exclusions_and_news_terms():
    m = cost_gate.measured("PAXG", "position")
    assert m["n"] == 21 and m["gross_bp"] == 207.05
    g = cost_gate.gate("PAXG", "position", 22.0)
    assert g["state"] == "unproven" and g["evidence"] == "insufficient"
    assert "paxg_tsmom_spot" in cost_gate.SLEEVES
    assert cost_gate.SLEEVES["paxg_tsmom_spot"]["qualifies"] is False
    # Peer basket exclusions
    series = [100.0 * (1.001 ** i) for i in range(120)]
    assert pairs_vote("PAXG", series, {"BTC": series, "ETH": series})["vote"] == 0.0
    assert pairs_vote("BTC", series, {"PAXG": series})["vote"] == 0.0
    ll = lead_lag_vote(
        {"closes": series[-10:], "peer_returns_by_symbol": {"PAXG": [0.01] * 10}},
        symbol="BTC",
    )
    assert ll.direction == 0.0
    # Gold/PAXG news terms preserved
    terms = NewsSystem._MARKET_TERMS
    for kw in ("paxg", "gold", "bullion", "xau"):
        assert kw in terms
