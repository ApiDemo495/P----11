"""Contract + unit tests for the WR-tier abstention feature (2026-12-10).

The mission's five acceptance criteria, pinned:
  1. OFF (default) — zero stopping: worth path untouched, no gate keys;
  2. ON + five tier floors (0.50 … 0.90) on the CALIBRATED probability;
  3. WAIT — TIER FILTER with the exact abstention_reason wording;
  4. the Future Trade Window Forecaster payload (countdown, timestamp
     window, catalyst/session, trigger price);
  5. walk-forward honesty: Wilson-LCB margins, no raw-confidence pass.
"""
from __future__ import annotations

import inspect
import math


# ── tier presets ──────────────────────────────────────────────────────
def test_wr_tiers_match_the_mission_floors():
    from app.mandate_cfg import (
        DEFAULT_TIER,
        TIER_ORDER,
        WR_TIERS,
        tier_label,
        tier_target,
    )
    assert TIER_ORDER == ("easy", "normal", "ok_ok", "hard", "extreme")
    assert [WR_TIERS[t]["min_win_prob"] for t in TIER_ORDER] == \
        [0.50, 0.60, 0.70, 0.80, 0.90]
    assert DEFAULT_TIER == "easy"
    assert tier_target("extreme") == 0.90
    assert tier_label("ok_ok") == "OK OK"
    # unknown tier falls back to Easy's floor, never to 0
    assert tier_target("nope") == 0.50
    assert tier_label(None) == "Easy"


# ── Wilson LCB safety margin ─────────────────────────────────────────
def test_wilson_lcb_is_conservative_and_shrinks_with_n():
    from app.calib import wilson_lcb
    assert wilson_lcb(0, 0) == 0.0
    p_hat = 0.90
    small = wilson_lcb(p_hat * 40, 40)
    big = wilson_lcb(p_hat * 400, 400)
    assert 0.0 < small < p_hat          # margin present
    assert small < big < p_hat          # margin shrinks as n grows
    assert wilson_lcb(40, 40) <= 1.0
    # more wins, same n → never a lower bound
    assert wilson_lcb(30, 40) <= wilson_lcb(35, 40)


# ── TierCalibrator (memory-only instance, no live store) ─────────────
def _mem_tier():
    import os
    import tempfile

    from app.calib import TierCalibrator
    return TierCalibrator(path=os.path.join(
        tempfile.mkdtemp(), "no_such_tier_store.json"))


def test_tier_calibrator_falls_back_until_evidence_exists():
    tc = _mem_tier()
    fit, src = tc.fit_for("BTC", "tf1", 2.0)
    assert fit is None and src == "insufficient"


def test_tier_calibrator_lcb_never_exceeds_the_point_estimate():
    from app.calib import calibrated_win_prob, wilson_lcb
    tc = _mem_tier()
    # separable lanes: high conf wins, low conf loses
    for i in range(60):
        conf = 0.55 + (i % 6) * 0.07           # 0.55 … 0.90
        won = conf >= 0.72
        tc.observe("BTC", "tf1", 2.0, conf, won)
    fit, src = tc.fit_for("BTC", "tf1", 2.0)
    assert fit is not None and src == "tier-lane"
    out = calibrated_win_prob("BTC", "tf1", 2.0, 0.85, tier_calib=tc)
    assert out["p"] is not None
    assert out["source"] == "tier-lane"
    assert out["p"] <= out["point"] + 1e-9        # LCB ≤ point
    assert 0.0 <= out["p"] <= 1.0
    # and the LCB really is the Wilson bound of the fitted rate
    assert math.isclose(out["p"],
                        wilson_lcb(out["point"] * fit["n"], fit["n"]),
                        abs_tol=1e-3)


def test_tier_calibrator_lane_fallback_chain():
    tc = _mem_tier()
    # fit ONLY the pooled *|* rung: every exact lane misses
    for i in range(45):
        tc.observe("SOL", "tf5", 1.5, 0.5 + (i % 5) * 0.1, i % 2 == 0)
    tc._lanes["*|*"] = tc._lanes.pop(
        tc._key("SOL", "tf5", 1.5))          # simulate a foreign lane
    tc._refit_all()
    fit, src = tc.fit_for("BTC", "tf1", 2.0)
    assert fit is not None and src == "tier-pooled"


def test_calibrated_win_prob_never_returns_raw_confidence():
    """The core honesty rule: no calibrated evidence → None, so the
    gate WAITs. Raw confidence is never forwarded as a probability."""
    import os
    import tempfile

    from app.calib import Calibrator, calibrated_win_prob
    empty_c = Calibrator(path=os.path.join(
        tempfile.mkdtemp(), "no_such_calib.json"))
    out = calibrated_win_prob("BTC", "tf1", 2.0, 0.93,
                              calib=empty_c, tier_calib=_mem_tier())
    assert out["p"] is None
    assert out["source"] not in ("raw", "confidence")


# ── geometry projection + tier_geometry ──────────────────────────────
def test_project_p_at_r_identity_and_edge_carry_over():
    from app.rr_geometry import project_p_at_r
    assert project_p_at_r(0.58, 2.0, 2.0) == 0.58
    # damped edge: (0.58 − 1/3) × EDGE_TRANSFER(0.5) = 0.1233
    # → p(1:1) = 0.5 + 0.1233 (the receipt-validated carry-over)
    from app.rr_geometry import EDGE_TRANSFER
    p1 = project_p_at_r(0.58, 2.0, 1.0)
    assert math.isclose(p1, 0.5 + (0.58 - 1 / 3) * EDGE_TRANSFER,
                        abs_tol=1e-3)
    # among tightened candidates the fair share orders them (1:1 > 1.5:1)
    assert project_p_at_r(0.58, 2.0, 1.5) < project_p_at_r(0.58, 2.0, 1.0)
    assert 0.0 <= project_p_at_r(0.99, 2.0, 1.0) <= 1.0


def test_tier_geometry_picks_widest_clearing_r_and_respects_rr_min():
    from app.rr_geometry import tier_geometry
    g = tier_geometry(stop_bps=100.0, round_trip_bps=12.0,
                      p_base=0.64, r_base=2.0, target=0.62)
    assert g["feasible"] is True
    # 2:1 projects to 0.64 ≥ 0.62 but its EV at stop100/rt12 is
    # 0.64 − 0.56 > 0 — widest rung wins, so the shipped pair stays
    assert g["r"] == 2.0
    assert g["p_est"] >= 0.62 and g["ev"] > 0
    # tightening path: base below the floor, 1:1 clears it net-EV+
    g3 = tier_geometry(stop_bps=100.0, round_trip_bps=12.0,
                       p_base=0.58, r_base=2.0, target=0.62)
    assert g3["feasible"] and g3["r"] == 1.0
    assert g3["p_est"] >= 0.62 and g3["ev"] > 0
    # never below the standing RR_MIN = 1 doctrine
    assert g["r"] >= 1.0
    # a tier already cleared at the shipped geometry keeps it (widest)
    g2 = tier_geometry(stop_bps=100.0, round_trip_bps=12.0,
                       p_base=0.80, r_base=2.0, target=0.70)
    assert g2["feasible"] and g2["r"] == 2.0


def test_tier_geometry_refuses_when_no_rung_is_net_ev_positive():
    from app.rr_geometry import tier_geometry
    # tiny edge + fat fees: even 1:1 cannot beat the breakeven
    g = tier_geometry(stop_bps=8.0, round_trip_bps=25.0,
                      p_base=0.36, r_base=2.0, target=0.90)
    assert g["feasible"] is False
    assert g["r"] is None
    assert "net-EV" in (g.get("reason") or "")


# ── verdict gate ─────────────────────────────────────────────────────
def _worth(**kw):
    from app.verdict import worth_the_trade
    base = {"direction": 1, "confidence": 0.85, "entry": 100.0,
            "tp": 110.0, "sl": 95.0, "ratio": 2.0}
    base.update(kw)
    return worth_the_trade(**base)


def test_off_path_is_untouched():
    r = _worth()                                  # defaults = OFF
    assert "abstention" not in r
    assert r["label"] in ("WORTH IT", "NOT WORTH IT")


def test_on_gate_holds_with_the_exact_reason_wording():
    r = _worth(abstention_enabled=True, tier="hard", calibrated_p=0.642)
    assert r["worth"] is False
    assert r["label"] == "WAIT — TIER FILTER"
    assert r["why"] == "Calibrated WR 64.2% < Hard (80%)"
    a = r["abstention"]
    assert a["passed"] is False and a["target"] == 0.80
    assert a["calibrated_win_prob"] == 0.642
    assert "forecaster" in (r.get("detail") or "")


def test_on_gate_passes_at_or_above_the_floor():
    r = _worth(abstention_enabled=True, tier="easy", calibrated_p=0.50)
    assert r["abstention"]["passed"] is True
    # passing the tier does not bypass the ordinary verdict
    assert r["label"] in ("WORTH IT", "NOT WORTH IT")


def test_on_gate_with_no_calibration_waits_never_raw_passes():
    r = _worth(abstention_enabled=True, tier="easy", calibrated_p=None)
    assert r["worth"] is False
    assert r["label"] == "WAIT — TIER FILTER"
    assert "Calibration insufficient" in r["why"]
    assert r["abstention"]["calibrated_win_prob"] is None


# ── forecaster ───────────────────────────────────────────────────────
def test_wait_quantiles_fallback_then_interarrival():
    from app.horizon import WAIT_LADDER_P50, wait_quantiles
    w = wait_quantiles([])
    assert w["source"].startswith("fallback-ladder")
    assert w["p50_bars"] == WAIT_LADDER_P50[0]
    assert w["p90_bars"] > w["p50_bars"]
    w2 = wait_quantiles([5, 7, 9, 12, 20, 30, 44])
    assert w2["source"] == "inter-arrival"
    assert w2["p50_bars"] < w2["p90_bars"]


def test_fpt_trigger_price_is_symmetric_and_sigma_scaled():
    from app.horizon import fpt_trigger_price
    up = fpt_trigger_price(3000.0, 5.0, 60.0, 120.0, True)
    dn = fpt_trigger_price(3000.0, 5.0, 60.0, 120.0, False)
    assert up is not None and dn is not None
    assert up > 3000.0 > dn
    assert math.isclose(up - 3000.0, 3000.0 - dn, rel_tol=1e-9)
    # zero σ → honest None, never a fake trigger
    assert fpt_trigger_price(3000.0, 0.0, 60.0, 120.0, True) is None


def test_next_trade_forecast_payload_and_catalyst_blend():
    from app.horizon import next_trade_forecast
    # hazard far away (100 bars × 60 min) → sooner catalyst blends in
    fc = next_trade_forecast(
        now=1_760_000_000.0,
        wait={"p50_bars": 100.0, "p90_bars": 200.0, "samples": 9,
              "source": "inter-arrival"},
        tf_minutes=60.0, symbol="BTC", tf="tf1",
        current_price=3000.0, sigma_per_bar=5.0,
        trigger_long=3010.0, trigger_short=2990.0, direction=1,
        tier="hard", target=0.80, calibrated_p=0.64)
    assert fc["status"] == "NO TRADE YET"
    assert fc["countdown"] and fc["expected_at_utc"].endswith("UTC")
    assert fc["high_certainty_by_utc"] > fc["expected_at_utc"]
    assert fc["trigger_price"] == 3010.0
    assert fc["catalyst"] and fc["catalyst_blended"] is True
    assert fc["expected_minutes"] < fc["expected_minutes_hazard"]
    # hazard sooner than the catalyst → no blend, hazard heads the card
    fc2 = next_trade_forecast(
        now=1_760_000_000.0,
        wait={"p50_bars": 1.0, "p90_bars": 4.0, "samples": 40,
              "source": "inter-arrival"},
        tf_minutes=60.0, catalyst={"minutes": 300.0, "utc": "x"})
    assert fc2["catalyst_blended"] is False
    assert fc2["expected_minutes"] == fc2["expected_minutes_hazard"]


def test_clock_next_catalyst_is_on_the_8h_grid():
    import datetime as dt

    from app.clock import next_catalyst
    # 2026-12-10 07:00 UTC → next boundary 08:00 UTC (London + funding)
    ts = dt.datetime(2026, 12, 10, 7, 0, tzinfo=dt.UTC).timestamp()
    c = next_catalyst(ts)
    assert c["minutes"] == 60.0          # 07:00 → 08:00 boundary
    assert c["utc"] == "2026-12-10 08:00:00 UTC"
    assert "funding-reset" in c["kinds"]
    assert any(k.startswith("session-open:") for k in c["kinds"])
    assert 0 < c["minutes"] <= 480


# ── settings + API contracts ─────────────────────────────────────────
def test_settings_seed_the_toggle_off_by_default():
    from app.agents import AgentManager
    ag = AgentManager()
    assert ag.settings["abstention_enabled"] is False
    assert ag.settings["abstention_tier"] == "easy"
    # PUT /api/settings accepts them (configure keeps known keys)
    ag.configure(abstention_enabled=True, abstention_tier="extreme")
    assert ag.settings["abstention_enabled"] is True
    assert ag.settings["abstention_tier"] == "extreme"


def test_engine_and_route_carry_the_toggle():
    from app.engine import PredictionEngine
    sig = inspect.signature(PredictionEngine.start_analyse)
    assert "abstention" in sig.parameters and "tier" in sig.parameters
    from app.main import analyse_start
    sig2 = inspect.signature(analyse_start)
    assert "abstention" in sig2.parameters and "tier" in sig2.parameters


def test_engine_tier_gate_waits_without_calibration_and_off_skips(
        monkeypatch):
    """Engine-level contract with a minimal stub (no full boot)."""
    import os
    import tempfile

    import app.calib as calib_mod
    from app.calib import Calibrator, TierCalibrator
    from app.engine import PredictionEngine
    tmp = tempfile.mkdtemp()
    monkeypatch.setattr(
        calib_mod, "_default",
        Calibrator(path=os.path.join(tmp, "c.json")))
    monkeypatch.setattr(
        calib_mod, "_tier_default",
        TierCalibrator(path=os.path.join(tmp, "t.json")))
    eng = PredictionEngine.__new__(PredictionEngine)
    eng._analyse_ctx = {}
    eng.agents = type("A", (), {"settings": {"abstention_enabled": False,
                                             "abstention_tier": "easy"}})()
    # OFF → the gate does not exist (continuous path untouched)
    out = PredictionEngine._tier_gate(eng, "BTC", "tf1", 0.9)
    assert out["enabled"] is False
    # ON via request context, no calibrated lane anywhere → WAIT
    eng._analyse_ctx[("BTC", "tf1")] = {"abstention": True,
                                        "tier": "extreme"}
    out2 = PredictionEngine._tier_gate(eng, "BTC", "tf1", 0.9, pop=True)
    assert out2["enabled"] is True
    assert out2["p"] is None          # honest: never raw confidence
    assert out2["passed"] is False
    assert "insufficient" in (out2.get("reason") or "")
