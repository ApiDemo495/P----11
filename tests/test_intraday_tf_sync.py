"""Regression pins ensuring intraday research & UI stay locked to app.config.TIMEFRAMES."""
from __future__ import annotations

from pathlib import Path

from app.config import (
    INTRADAY_MAX_TRADES_PER_DAY,
    INTRADAY_MIN_TRADES_PER_DAY,
    TF_MAX_DURATION_MIN,
    TF_ORDER,
    TIMEFRAMES,
    TWO_TO_ONE_LANE,
)
from app.intraday_engine import ACTIVE_WEIGHTS, compute_intraday_rankings
from scripts import research_intraday_2to4_6y as research_mod

ROOT = Path(__file__).resolve().parents[1]


def test_research_lane_specs_match_ascending_config():
    specs = research_mod.build_lane_specs()
    assert [s["tf"] for s in specs] == TF_ORDER == ["tf1", "tf2", "tf3", "tf4", "tf5"]
    for s in specs:
        tf = s["tf"]
        assert s["target_min"] == TIMEFRAMES[tf]["minutes"]
        assert s["configured_max_duration_min"] == TF_MAX_DURATION_MIN[tf]
        assert s["actual_hold_h"] == max(1, round(TF_MAX_DURATION_MIN[tf] / 60.0))
        assert s["actual_hold_min"] == s["actual_hold_h"] * 60
        assert INTRADAY_MIN_TRADES_PER_DAY <= s["trades_per_day"] <= INTRADAY_MAX_TRADES_PER_DAY
        expected_rr = 2.0 if tf in ("tf4", "tf5") else 1.5
        assert s["rr"] == expected_rr
    # Strictly non-decreasing hold hours across ascending lanes
    holds = [s["actual_hold_h"] for s in specs]
    assert holds == sorted(holds)
    # Digest is deterministic
    assert research_mod.compute_config_digest(specs) == research_mod.compute_config_digest(specs)


def test_no_stale_tf1_36h_labels_in_active_intraday_sources():
    for rel in ("app/intraday_engine.py", "scripts/research_intraday_2to4_6y.py", "static/nexus_ui.js"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "TF1 (max 36h" not in txt, f"stale TF1 36h label left in {rel}"
        assert "maker_tf1_36h" not in txt, f"stale maker_tf1_36h key left in {rel}"
        assert "taker_tf5_12h" not in txt, f"stale taker_tf5_12h key left in {rel}"
        assert "maker_tf5_12h" not in txt, f"stale maker_tf5_12h key left in {rel}"
    # UI reads active weights dynamically from API
    nx_js = (ROOT / "static/nexus_ui.js").read_text(encoding="utf-8")
    assert "intra.active_weights" in nx_js
    assert "NX_XS_LEADER_MOM</b> (0.40)" not in nx_js


def test_two_to_one_lane_and_active_weights_consistent():
    assert TWO_TO_ONE_LANE == "tf5"
    assert TIMEFRAMES[TWO_TO_ONE_LANE]["minutes"] == 720
    assert abs(sum(ACTIVE_WEIGHTS.values()) - 1.0) < 1e-9
    # Verify intraday engine rejects missing lake cleanly without inventing bars
    res = compute_intraday_rankings(
        tf="tf5",
        lake_db=ROOT / "data/does_not_exist_lake.db",
        basket_db=ROOT / "data/does_not_exist_basket.db",
    )
    assert res["ok"] is False
    assert res["picks"] == []
