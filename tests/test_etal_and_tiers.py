"""Unit tests for Phase 10C 4-tier formula badge system and isolated ETAL mode."""
from __future__ import annotations

from pathlib import Path

from app.etal_mode import ETAL_FEE_RT_BP, ETAL_TIMEFRAMES, compute_etal_8tf_backtest
from app.formula_tiers import classify_formula_tier, tier_badge


def test_four_tier_classification_boundaries() -> None:
    assert classify_formula_tier(oos_net_bp=12.0, oos_pf=1.50, oos_wr_pct=60.0, n_oos=50) == "TIER1_PROMOTED"
    assert classify_formula_tier(oos_net_bp=10.0, oos_pf=1.30, oos_wr_pct=56.5, n_oos=50) == "TIER2_MIDDLE"
    assert classify_formula_tier(oos_net_bp=5.0, oos_pf=1.11, oos_wr_pct=53.1, n_oos=50) == "TIER3_BORDERLINE"
    assert classify_formula_tier(oos_net_bp=1.5, oos_pf=1.03, oos_wr_pct=50.0, n_oos=50) == "TIER4_WATCHLIST"
    assert classify_formula_tier(oos_net_bp=-0.5, oos_pf=0.98, oos_wr_pct=49.0, n_oos=50) == "DELETED"
    assert classify_formula_tier(oos_net_bp=0.0, oos_pf=1.00, oos_wr_pct=50.0, n_oos=50) == "DELETED"
    assert classify_formula_tier(oos_net_bp=50.0, oos_pf=2.0, oos_wr_pct=70.0, n_oos=12) == "LOW_N"
    assert classify_formula_tier(oos_net_bp=0.0, oos_pf=0.0, oos_wr_pct=0.0, n_oos=0, needs_book=True) == "FLAT_NEEDS_BOOK"

    b1 = tier_badge("TIER1_PROMOTED")
    assert b1["live_eligible"] is True
    b4 = tier_badge("TIER4_WATCHLIST")
    assert b4["live_eligible"] is False


def test_etal_timeframes_and_isolation() -> None:
    assert len(ETAL_TIMEFRAMES) == 7
    groups = [tf["group"] for tf in ETAL_TIMEFRAMES]
    assert groups.count("intraday") == 2
    assert groups.count("swing") == 5
    assert groups.count("monthly") == 0
    assert [tf["hours"] for tf in ETAL_TIMEFRAMES] == [6, 12, 24, 72, 120, 168, 360]
    assert len({tf["formula"] for tf in ETAL_TIMEFRAMES if tf["group"] == "intraday"} &
               {tf["formula"] for tf in ETAL_TIMEFRAMES if tf["group"] == "swing"}) == 0
    assert ETAL_FEE_RT_BP == 22.0

    # Missing lake.db must fail closed cleanly (never fake gold prices)
    res = compute_etal_8tf_backtest(lake_db=Path("data/does_not_exist.db"))
    assert res["ok"] is False
    assert res["mode"] == "etal"
    assert res["timeframes"] == []


def test_etal_ui_spelling_contract() -> None:
    html = Path("static/index.html").read_text(encoding="utf-8")
    js = Path("static/app.js").read_text(encoding="utf-8")
    assert 'data-mode="etal"' in html
    assert ">ETAL<" in html
    assert "btn-mode-etal" in js
    assert "setInterval(" in js
