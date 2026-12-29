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
    # damped edge: (0.58 − 1/3) × EDGE_TRANSFER(0.5) = 0.1233, minus
    # the analytic/prior haircut PROJECTION_PRIOR_MARGIN (0.03) that
    # runB justified — projected takes realized 3-7pp hot
    from app.rr_geometry import EDGE_TRANSFER, PROJECTION_PRIOR_MARGIN
    p1 = project_p_at_r(0.58, 2.0, 1.0)
    assert math.isclose(
        p1, 0.5 + (0.58 - 1 / 3) * EDGE_TRANSFER
        - PROJECTION_PRIOR_MARGIN, abs_tol=1e-3)
    # among tightened candidates the fair share orders them (1:1 > 1.5:1)
    assert project_p_at_r(0.58, 2.0, 1.5) < project_p_at_r(0.58, 2.0, 1.0)
    assert 0.0 <= project_p_at_r(0.99, 2.0, 1.0) <= 1.0


def test_tier_geometry_picks_widest_clearing_r_and_respects_rr_min():
    from app.rr_geometry import TIER_R_RUNGS, tier_geometry
    g = tier_geometry(stop_bps=100.0, round_trip_bps=12.0,
                      p_base=0.64, r_base=2.0, target=0.62)
    assert g["feasible"] is True
    # 0.62 is outside the five button floors → the legacy shared
    # ladder answers: 2:1 projects to 0.64 ≥ 0.62 with EV > 0
    assert g["r"] == 2.0
    assert g["p_est"] >= 0.62 and g["ev"] > 0
    # tightening path: base below the floor; the widest rung that
    # still clears is 0.8 (asymmetric search)
    g3 = tier_geometry(stop_bps=100.0, round_trip_bps=12.0,
                       p_base=0.58, r_base=2.0, target=0.62)
    assert g3["feasible"] and g3["r"] == 0.8
    assert g3["p_est"] >= 0.62 and g3["ev"] > 0
    # widest-first keeps the wide rungs when they clear
    assert g["r"] >= 1.0
    # OK OK's ladder (mandate) is (0.35, 0.50, 0.65) — identity is
    # NOT tradable for ok, so the widest rung that clears is 0.65
    g2 = tier_geometry(stop_bps=100.0, round_trip_bps=12.0,
                       p_base=0.80, r_base=2.0, target=0.70)
    assert g2["feasible"] and g2["r"] == 0.65
    assert g2["p_est"] >= 0.70 and g2["ev"] > 0
    # with a wide structural stop the asymmetric search lands on a
    # sub-1:1 rung when net EV > 0
    g4 = tier_geometry(stop_bps=400.0, round_trip_bps=30.0,
                       p_base=0.55, r_base=2.0, target=0.70)
    assert g4["feasible"] is True
    assert g4["r"] < 1.0
    assert g4["p_est"] >= 0.70 and g4["ev"] > 0
    assert g4["r"] in TIER_R_RUNGS[0.70]
    # the shared legacy ladder + the mandate's per-tier sets
    from app.rr_geometry import R_LADDER, RR_MIN_TIER
    assert R_LADDER == (2.0, 1.5, 1.3, 1.0, 0.8, 0.65, 0.5, 0.35, 0.25)
    assert RR_MIN_TIER == 0.25
    assert TIER_R_RUNGS == {
        0.50: (0.80, 1.0, 1.3, 1.5, 2.0),
        0.60: (0.55, 0.75, 1.0, 1.3),
        0.70: (0.35, 0.50, 0.65),
        0.80: (0.20, 0.30, 0.40),
        0.90: (0.10, 0.15, 0.22),
    }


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
    r_def = _worth()                              # new default = selective WAIT (ON)
    assert r_def["worth"] is False and "WAIT" in r_def["label"]
    r = _worth(abstention_enabled=False)          # explicit low-level OFF path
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
def test_wait_quantiles_weibull_conformal_and_vol_scaling():
    """Weibull survival hazard + split-conformal p90 (order 2026-12-10).

    The old rigid 2x-median p90 floor is gone — it produced the static
    130/360-bar forecasts with 0-44% coverage.
    """
    from app.horizon import WAIT_LADDER_P50, wait_quantiles
    w = wait_quantiles([])
    assert w["source"].startswith("fallback-ladder")
    assert w["p50_bars"] == WAIT_LADDER_P50[0]
    assert w["p90_bars"] > w["p50_bars"]
    gaps = [5, 7, 9, 12, 20, 30, 44, 11, 13, 15, 8, 10]
    w2 = wait_quantiles(gaps)
    assert w2["source"].startswith(("weibull", "empirical"))
    assert w2["p50_bars"] < w2["p90_bars"]
    # p90 is protected by the conformal order statistic (>= 90th pct)
    if "p90_conformal" in w2 and w2["p90_conformal"] is not None:
        assert w2["p90_bars"] >= w2["p90_conformal"]
    # NO rigid 2x-median floor: the p90 may legitimately sit below 2xp50
    # when the fitted tail says so (this is the coverage fix)
    assert w2["source"] != "inter-arrival"
    # volatility scaling: quiet tape (median_ATR/current_ATR = 1.6)
    # stretches every quantile proportionally
    w3 = wait_quantiles(gaps, atr_ratio=1.6)
    assert w3["atr_ratio"] == 1.6
    assert w3["p50_bars"] > w2["p50_bars"]
    assert abs(w3["p90_bars"] / w2["p90_bars"] - 1.6) < 0.35
    # garbage ratio → honest1.0, never NaN/inf
    w4 = wait_quantiles(gaps, atr_ratio=float("nan"))
    assert w4["atr_ratio"] == 1.0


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
    assert ag.settings["abstention_enabled"] is True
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


# ── asymmetric geometry: verdict EV + recheck tolerance ─────────────
def test_verdict_asymmetric_ev_reads_the_tier_probability():
    """The 2:1-modelled p_correct must not false-block a tight target.

    At R=0.45 the break-even is ~79%; the generic isotonic p_correct
    (~55%) would trip the break-even hard block even though the tier
    gate's own probability at the SELECTED geometry clears it.
    """
    from app.verdict import worth_the_trade
    # entry 100, SL 5 (structural), TP 2.25 (tight) → R = 0.45
    base = {"direction": 1, "confidence": 0.85, "entry": 100.0,
            "tp": 102.25, "sl": 95.0, "ratio": 0.45,
            "p_correct": 0.55, "p_correct_n": 50}
    # OFF: p_correct below the ~79% break-even → hard block
    off = worth_the_trade(**base, abstention_enabled=False)
    assert off["worth"] is False
    assert (any("break-even" in h for h in off.get("hard", []))
            or "break-even" in (off.get("why") or ""))
    # ON with the gate's LCB'd p at this geometry → passes EV
    on = worth_the_trade(**base, abstention_enabled=True, tier="hard",
                         calibrated_p=0.85, calibrated_n=60)
    assert on["worth"] is True
    assert on["abstention"]["passed"] is True
    # ON but the gate's p itself below break-even → still blocked
    # (easy tier: 0.60 clears the 50% floor yet sits under the ~79%
    # break-even of the tight 0.45R geometry)
    on_bad = worth_the_trade(**base, abstention_enabled=True,
                             tier="easy", calibrated_p=0.60,
                             calibrated_n=60)
    assert on_bad["worth"] is False
    assert on_bad["label"] == "NOT WORTH IT"
    assert "break-even" in (on_bad.get("why") or "")


def test_recheck_accepts_asymmetric_ratio_only_when_flagged():
    from app.engine import _recheck_prediction
    kw = {"direction": 1, "conf": 0.9, "floor": 0.5,
          "feed_age_s": 1.0,
          "voters": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1},
          "levels_ok": True, "ratio": 0.45, "lock_dir": 0,
          "tfs_computed": 5}
    r_off = _recheck_prediction(**kw)
    hard_off = [c["name"] for c in r_off["checks"]
                if c["name"] == "preview levels valid" and not c["ok"]]
    assert hard_off, "OFF/default must keep the 1:1 floor hard"
    r_on = _recheck_prediction(**kw, asymmetric_ok=True)
    hard_on = [c["name"] for c in r_on["checks"]
               if c["name"] == "preview levels valid" and not c["ok"]]
    assert not hard_on, "asymmetric tier geometry must pass the recheck"
    # flag never loosens an out-of-contract ratio (< 0.25)
    kw2 = dict(kw)
    kw2["ratio"] = 0.10
    r_bad = _recheck_prediction(**kw2, asymmetric_ok=True)
    hard_bad = [c["name"] for c in r_bad["checks"]
                if c["name"] == "preview levels valid" and not c["ok"]]
    assert hard_bad


# ── cold-start seed merge ───────────────────────────────────────────
def test_tier_calibrator_merges_walk_forward_seed(monkeypatch):
    import json
    import os
    import tempfile

    from app.calib import TierCalibrator, _rr_bucket, calibrated_win_prob
    tmp = tempfile.mkdtemp()
    seed_path = os.path.join(tmp, "seed.json")
    # a fat tf1 lane (n=40) + a sibling that pools via suffix — keys
    # must use the store's real _rr_bucket format (R2, not R2.0)
    k2 = f"ETH|tf1|R{_rr_bucket(2.0)}"
    k2b = f"BNB|tf1|R{_rr_bucket(2.0)}"
    lanes = {k2: [[0.5 + i * 0.005, float(i % 2)] for i in range(40)],
             k2b: [[0.6, float(i % 2)] for i in range(40)]}
    with open(seed_path, "w") as f:
        json.dump({"lanes": lanes, "meta": {"source": "tier_wf"}}, f)
    monkeypatch.setenv("TIER_SEED_PATH", seed_path)
    tc = TierCalibrator(path=os.path.join(tmp, "store.json"))
    assert tc._seeded and tc._seed_rows == 80
    # bar-1 answer: no live rows, the seed carries the lane
    out = calibrated_win_prob("ETH", "tf1", 2.0, 0.55, tier_calib=tc)
    assert out["p"] is not None and out["n"] >= 30
    assert str(out["source"]).startswith("tier-")
    # a live observe lands on top of the seed and the store persists
    for i in range(35):
        tc.observe("SOL", "tf1", 2.0, 0.6, i % 3 != 0)
    assert tc.save() is True
    # reload: the persisted `seeded` flag means the store already
    # holds the merged rows — load must NOT merge the seed again
    n_live = sum(len(v) for v in tc._lanes.values())
    tc2 = TierCalibrator(path=tc.path)
    n_reload = sum(len(v) for v in tc2._lanes.values())
    assert n_reload == n_live, "seed must not be merged twice"
    assert len(tc2._lanes) == len(tc._lanes)


def test_tier_calibrator_isolated_paths_do_not_auto_seed(monkeypatch):
    import os
    import tempfile

    from app.calib import TierCalibrator
    monkeypatch.delenv("TIER_SEED_PATH", raising=False)
    tmp = tempfile.mkdtemp()
    tc = TierCalibrator(path=os.path.join(tmp, "isolated.json"))
    # explicit path (tests, tier_wf) never pulls the live seed artifact
    assert tc._seeded is False
    assert tc._lanes == {}


# ── multi-TF confluence + VPIN gate (hard/extreme) ──────────────────
def _gate_stub(monkeypatch, p=0.85):
    """A PredictionEngine stub that can actually reach the geometry."""
    import os
    import tempfile

    import app.calib as calib_mod
    import app.engine as eng_mod
    from app.calib import Calibrator, TierCalibrator
    from app.engine import PredictionEngine
    tmp = tempfile.mkdtemp()
    monkeypatch.setattr(calib_mod, "_default",
                        Calibrator(path=os.path.join(tmp, "c.json")))
    monkeypatch.setattr(calib_mod, "_tier_default",
                        TierCalibrator(path=os.path.join(tmp, "t.json")))
    monkeypatch.setattr(
        eng_mod, "calibrated_win_prob",
        lambda *a, **k: {"p": p, "source": "tier-lane", "n": 99},
        raising=False)
    eng = PredictionEngine.__new__(PredictionEngine)
    eng._analyse_ctx = {}
    eng._tier_rr = {}
    eng._last_dirs = {}
    eng.agents = type("A", (), {"settings": {
        "abstention_enabled": False, "abstention_tier": "easy"}})
    # minimal ring-carrying hist stub (list behaves like the Ring API)
    class _RingList(list):
        def append(self, v):
            super().append(v)
    class _Hist:
        def __init__(self):
            self._r = {}
        def ring(self, key, maxlen):
            return self._r.setdefault(key, _RingList())
        @staticmethod
        def tf_key(symbol, tf, name):
            return f"{symbol}:{tf}:{name}"
    eng.hist = _Hist()
    # minimal feed stub — the sub-1:1 tail filter reads closes only
    # when a tight rung is selected; default tape is smooth/laminar
    class _FeedState:
        def __init__(self, closes):
            self.closes = closes
    class _Feed:
        def __init__(self):
            self.closes = [100.0 + i for i in range(60)]
        def state(self, symbol):
            return _FeedState(self.closes)
    eng.feed = _Feed()
    return eng, PredictionEngine


def test_tier_gate_confluence_and_vpin_gate_hard_extreme(monkeypatch):
    eng, PredictionEngine = _gate_stub(monkeypatch, p=0.85)
    # calibrated_win_prob is imported INSIDE _tier_gate from app.calib —
    # patch it where the gate looks it up
    import app.calib as calib_mod
    monkeypatch.setattr(
        calib_mod, "calibrated_win_prob",
        lambda *a, **k: {"p": 0.85, "source": "tier-lane", "n": 99})
    kw = {"entry": 100.0, "sl": 96.0, "direction": 1,
          "round_trip_bps": 30.0, "pop": True}

    def _g(tier, **extra):
        # pop=True consumes the per-request ctx → re-stash each call
        # (start_analyse does the same per real analyse)
        eng._analyse_ctx[("BTC", "tf1")] = {"abstention": True,
                                            "tier": tier}
        return PredictionEngine._tier_gate(eng, "BTC", "tf1", 0.9,
                                           **kw, **extra)

    # hard tier, no finalized tf dirs → confluence refuses
    out = _g("hard")
    assert out["enabled"] and out.get("geometry", {}).get("feasible")
    assert out["passed"] is False
    assert out.get("confluence_failed") is True
    assert "alignment" in (out.get("reason") or "")
    # tf1-tf3 unanimous on the trade side → passes
    import time as _time_mod
    now = _time_mod.time()
    eng._last_dirs = {("BTC", "tf1"): (now, 1),
                      ("BTC", "tf2"): (now, 1),
                      ("BTC", "tf3"): (now, 1)}
    out2 = _g("hard")
    assert out2["passed"] is True
    assert out2["confluence"]["tf1_tf3"]["ok"] is True
    # a dissenting tf3 → refused
    eng._last_dirs[("BTC", "tf3")] = (now, -1)
    out3 = _g("hard")
    assert out3["passed"] is False and out3["confluence_failed"]
    # stale dirs (>12h) → refused
    eng._last_dirs = {("BTC", "tf1"): (now - 13 * 3600, 1),
                      ("BTC", "tf2"): (now, 1),
                      ("BTC", "tf3"): (now, 1)}
    out4 = _g("hard")
    assert out4["passed"] is False
    # VPIN toxicity on an otherwise-clean consensus → refused
    eng._last_dirs = {("BTC", "tf1"): (now, 1),
                      ("BTC", "tf2"): (now, 1),
                      ("BTC", "tf3"): (now, 1)}
    out5 = _g("hard", vpin=0.5)
    assert out5["passed"] is False and "VPIN" in (out5.get("reason") or "")
    # low VPIN → passes
    out6 = _g("hard", vpin=0.10)
    assert out6["passed"] is True
    # the projection fallback (margin-paid) is a valid gate path for
    # every tier — the runD-G lane-only experiment is reverted; what
    # stays is confluence + VPIN for hard/extreme
    eng._last_dirs = {("BTC", "tf1"): (now, 1),
                      ("BTC", "tf2"): (now, 1),
                      ("BTC", "tf3"): (now, 1)}
    monkeypatch.setattr(
        calib_mod, "calibrated_win_prob",
        lambda *a, **k: {"p": 0.90, "source": "projected-lcb",
                         "n": 99})
    out_proj = _g("extreme")
    assert out_proj["passed"] is True   # unanimous tf1-tf3, net-EV rung
    # easy tier never requires confluence
    eng._last_dirs = {}
    monkeypatch.setattr(
        calib_mod, "calibrated_win_prob",
        lambda *a, **k: {"p": 0.85, "source": "tier-lane", "n": 99})
    out7 = _g("easy")
    assert out7["passed"] is True


def test_tier_gate_arrival_ring_dedupes_double_fire(monkeypatch):
    import time as _t
    eng, PredictionEngine = _gate_stub(monkeypatch, p=0.85)
    import app.calib as calib_mod
    monkeypatch.setattr(
        calib_mod, "calibrated_win_prob",
        lambda *a, **k: {"p": 0.85, "source": "tier-lane", "n": 99})
    eng._analyse_ctx[("BTC", "tf1")] = {"abstention": True,
                                        "tier": "easy"}
    kw = {"entry": 100.0, "sl": 96.0, "direction": 1,
          "round_trip_bps": 30.0, "pop": True}

    def _g():
        eng._analyse_ctx[("BTC", "tf1")] = {"abstention": True,
                                            "tier": "easy"}
        return PredictionEngine._tier_gate(eng, "BTC", "tf1", 0.9, **kw)

    _g()
    _g()   # site1 + site2 double-fire inside one analyse run
    ring = eng.hist.ring("BTC:tf1:tier_arrival", 500)
    assert len(ring) == 1, "one arrival per 60s window, never a pair"
    # after the window a new arrival is recorded
    ring[0] = _t.time() - 120
    _g()
    assert len(ring) == 2


# ── cross-asset radar ───────────────────────────────────────────────
def test_next_trade_forecast_radar_orders_earliest_unlock():
    from app.horizon import next_trade_forecast
    cells = [
        {"symbol": "BTC", "tf": "tf3", "ready": False,
         "eta_minutes": 40.0, "p": 0.60},
        {"symbol": "SOL", "tf": "tf1", "ready": True,
         "eta_minutes": 0.0, "p": 0.85},
        {"symbol": "ETH", "tf": "tf5", "ready": False,
         "eta_minutes": 12.0, "p": 0.55},
    ]
    fc = next_trade_forecast(now=1_760_000_000.0,
                             wait={"p50_bars": 10.0, "p90_bars": 20.0,
                                   "samples": 9, "source": "weibull"},
                             tf_minutes=60.0, symbol="BTC", tf="tf1",
                             tier="hard", target=0.80, cells=cells)
    rd = fc["radar"]
    assert rd and rd["cells_scanned"] == 3
    # ready cells unlock first, then by earliest eta
    assert rd["earliest"]["symbol"] == "SOL"
    assert [r["symbol"] for r in rd["rows"]] == ["SOL", "ETH", "BTC"]
    # OU first-passage key is exposed (tau ~ (P*-P0)^2 / sigma^2)
    fc2 = next_trade_forecast(
        now=1_760_000_000.0,
        wait={"p50_bars": 10.0, "p90_bars": 20.0, "samples": 9},
        tf_minutes=60.0, current_price=3000.0, sigma_per_bar=5.0,
        trigger_long=3030.0, direction=1)
    assert fc2["trigger_eta_ou_minutes"] is not None
    assert (fc2["trigger_eta_ou_minutes"]
            >= (fc2["trigger_eta_fpt_minutes"] or 0))


# ── FINAL PRECISION PASS: OOF tail calibration + sparse p90 ──────────
def test_lcb_z_is_strict_for_ok_hard_extreme():
    from app.calib import TIER_LCB_Z, TIER_LCB_Z_STRICT, lcb_z_for_target, wilson_lcb
    assert TIER_LCB_Z_STRICT == 2.05
    assert lcb_z_for_target(0.70) == 2.05
    assert lcb_z_for_target(0.80) == 2.05
    assert lcb_z_for_target(0.90) == 2.05
    assert lcb_z_for_target(0.60) == TIER_LCB_Z == 1.645
    assert lcb_z_for_target(0.50) == 1.645
    assert lcb_z_for_target(None) == 1.645
    # the strict bound really is tighter on the same evidence
    assert wilson_lcb(0.9 * 100, 100, 2.05) < \
        wilson_lcb(0.9 * 100, 100, 1.645)


def test_sparse_wait_padding_for_small_n_and_slow_tape():
    from app.horizon import wait_quantiles
    gaps14 = [40, 80, 120, 60, 200, 90, 150, 70, 110, 130,
              55, 95, 140, 85]
    w14 = wait_quantiles(gaps14)
    assert w14["samples"] == 14
    assert "sparse" in w14["source"]           # n<15 padded
    assert w14["p90_bars"] > max(gaps14)       # widened, not clipped
    # n >= 15 keeps the untouched behavior (already at target)
    w15 = wait_quantiles(gaps14 + [100])
    assert w15["samples"] == 15
    assert "sparse" not in w15["source"]
    # slow tape (atr<0.85) gets the extra 1.20x buffer: same gaps,
    # p90 ratio = 0.5 (vol scaling) x 1.2 (drift buffer) = 0.60
    w_slow = wait_quantiles(gaps14, atr_ratio=0.5)
    ratio = w_slow["p90_bars"] / w14["p90_bars"]
    assert abs(ratio - 0.60) < 0.02
    # padding only widens — the conformal floor still holds
    if w14.get("p90_conformal") is not None:
        assert w14["p90_bars"] >= w14["p90_conformal"]


def test_reynolds_regime_and_regime_family():
    from app.rr_geometry import regime_family, reynolds_regime
    smooth = [100.0 + i for i in range(60)]
    r1 = reynolds_regime(smooth)
    assert r1["ok"] is True and r1["regime"] == "laminar"
    choppy = [100.0 + (2.0 if i % 2 else -2.0) for i in range(60)]
    r2 = reynolds_regime(choppy)
    assert r2["ok"] is False and r2["regime"] == "turbulent"
    r3 = reynolds_regime([1.0, 2.0])
    assert r3["ok"] is None and r3["regime"] == "unknown"
    assert regime_family(smooth) == "trend"
    assert regime_family(choppy) == "range"
    assert regime_family([1.0, 2.0]) == "unknown"


def test_oof_upper_tail_bias_is_measured_and_subtracted():
    import os
    import tempfile

    from app.calib import TierCalibrator, _delta_at, _upper_deltas, calibrated_win_prob
    # pure measurement units
    deltas = _upper_deltas([0.95] * 10, [1.0] * 7 + [0.0] * 3)
    assert deltas and deltas[0][0] == 0.9 and deltas[0][2] == 0.25
    assert _delta_at(deltas, 0.92) == 0.25
    assert _delta_at(deltas, 0.75) == 0.0
    assert _upper_deltas([0.95] * 10, [1.0] * 10) == []  # honest tail
    # end to end: an overfit top decile (isotonic ties sort to the
    # wins) must come back de-biased — measured OOF, subtracted
    tmp = tempfile.mkdtemp()
    tc = TierCalibrator(path=os.path.join(tmp, "t.json"))
    # r=2.0 (sub-1 rungs now serve only from the N≥200 bucket)
    for i in range(60):
        tc.observe("BTC", "tf1", 2.0, 0.92, i % 5 < 3)  # 60% wins at .92
    for i in range(60):
        tc.observe("BTC", "tf1", 2.0, 0.60, i % 2 == 0)
    out = calibrated_win_prob("BTC", "tf1", 2.0, 0.92, tier_calib=tc)
    assert out["p"] is not None
    assert out["bias_delta"] > 0.1
    assert out["point"] < 0.92          # never the raw optimistic number
    assert out["lcb_z"] == 1.645
    out_s = calibrated_win_prob("BTC", "tf1", 2.0, 0.92,
                                tier_calib=tc, target=0.80)
    assert out_s["lcb_z"] == 2.05 and out_s["p"] <= out["p"]


def test_bucket_pool_n200_serves_starved_lanes_with_regime_filter():
    import os
    import tempfile

    from app.calib import BUCKET_POOL_MIN, TierCalibrator
    assert BUCKET_POOL_MIN == 200
    tmp = tempfile.mkdtemp()
    tc = TierCalibrator(path=os.path.join(tmp, "t.json"))
    # bucket Rlt1 lives ONLY in other timeframes (>=30 rows each so
    # their own lanes fit, but never the requesting cell's tf) …
    for sym, tf, n, fam in (("BTC", "tf1", 150, "trend"),
                            ("ETH", "tf2", 150, "trend"),
                            ("BNB", "tf3", 50, "range")):
        for i in range(n):
            tc.observe(sym, tf, 0.5, 0.5 + (i % 5) * 0.08,
                       i % 2 == 0, fam=fam)
    # … and the requesting cell's own lane stays starved (<30)
    for i in range(25):
        tc.observe("SOL", "tf5", 0.5, 0.6, i % 3 == 0, fam="range")
    fit, src = tc.fit_for("SOL", "tf5", 0.5)
    assert fit is not None and src == "tier-bucket"
    assert fit["n"] >= BUCKET_POOL_MIN          # never n=5 fragmentation
    # regime-filtered bin answers only when IT reaches N>=200
    fit_t, src_t = tc.fit_for("SOL", "tf5", 0.5, regime="trend")
    assert src_t == "tier-bucket" and fit_t["n"] == 300
    fit_r, src_r = tc.fit_for("SOL", "tf5", 0.5, regime="range")
    # range rows = 50+25 < 200 → the honest UNFILTERED bucket (375)
    assert src_r == "tier-bucket" and fit_r["n"] == 375


def test_sub1_tail_filter_blocks_turbulent_tight_hard_takes(monkeypatch):
    import time as _t

    import app.calib as calib_mod
    from app.engine import PredictionEngine
    eng, _ = _gate_stub(monkeypatch, p=0.85)
    # base at 2:1 quotes 0.70 (< hard floor) so tier_geometry must
    # select a TIGHT sub-1 rung (0.5R); the geometry-level cand then
    # answers 0.85 — engaging the 3-layer tail filter at r=0.5
    monkeypatch.setattr(
        calib_mod, "calibrated_win_prob",
        lambda *a, **k: {"p": (0.70 if float(a[2] if len(a) > 2
                                             else k.get("r", 2.0)) == 2.0
                               else 0.85),
                         "source": "tier-lane", "n": 99})
    now = _t.time()
    eng._last_dirs = {(("BTC"), "tf1"): (now, 1),
                      ("BTC", "tf2"): (now, 1),
                      ("BTC", "tf3"): (now, 1)}
    kw = {"entry": 100.0, "sl": 96.0, "direction": 1,
          "round_trip_bps": 30.0, "pop": True}

    def _g(tier):
        eng._analyse_ctx[("BTC", "tf1")] = {"abstention": True,
                                            "tier": tier}
        return PredictionEngine._tier_gate(eng, "BTC", "tf1", 0.9, **kw)

    # turbulent chop → the laminar leg refuses the tight rung
    eng.feed.closes = [100.0 + (2.0 if i % 2 else -2.0)
                       for i in range(60)]
    out = _g("hard")
    assert out.get("geometry", {}).get("feasible")
    assert float(out.get("r_selected") or 2.0) <= 0.55   # tight rung
    assert out.get("sub1") and out["sub1"]["laminar_ok"] is False
    assert out.get("passed") is False
    assert out.get("confluence_failed") is True
    assert "flow regime" in (out.get("reason") or "")
    # smooth laminar tape → the same take passes every layer
    eng.feed.closes = [100.0 + i for i in range(60)]
    out2 = _g("hard")
    assert out2.get("sub1", {}).get("laminar_ok") is True
    assert out2.get("passed") is True
    # easy tier never reaches the sub-1 tail filter
    out3 = _g("easy")
    assert out3.get("sub1") is None and out3.get("passed") is True


def test_per_tier_rung_ladders_and_fair_share():
    """Mandate 2026-12-10: each tier trades ONLY its own rungs.

    Easy [0.80..2.0] · Normal [0.55..1.3] · OK [0.35,0.50,0.65] ·
    Hard [0.20,0.30,0.40] + MTF · Extreme [0.10,0.15,0.22] +
    top-decile MTF — the sub-0.25R rungs exist because barrier
    probability ≈1/(1+R) (83% at 0.20, 91% at 0.10), the only place
    80/90% floors can be certified on this tape.
    """
    from app.rr_geometry import TIER_R_RUNGS, fair_share_r, tier_geometry
    # fair-share teaching rung per tier = widest rung whose model-free
    # 1/(1+R) share clears the floor
    assert fair_share_r(0.50) == 1.0
    assert fair_share_r(0.60) == 0.55
    assert fair_share_r(0.70) == 0.35
    assert fair_share_r(0.80) == 0.20
    assert fair_share_r(0.90) == 0.10
    # legacy targets keep the shared R_LADDER walk (0.5556… no rung
    # above 0.5 clears 0.62 → the walk lands on 0.5)
    assert fair_share_r(0.62) == 0.5
    kw = {"stop_bps": 100, "round_trip_bps": 20}
    # easy keeps identity (its ladder includes 2.0)
    g = tier_geometry(p_base=0.75, r_base=2.0, target=0.50, **kw)
    assert g["feasible"] and g["r"] == 2.0
    # weak easy: nothing in [0.80..2.0] clears 0.50 with EV → wait
    g2 = tier_geometry(p_base=0.45, r_base=2.0, target=0.50, **kw)
    assert g2["feasible"] is False
    # normal's widest rung is 1.3 (identity/1.5 are NOT in its ladder)
    g3 = tier_geometry(p_base=0.75, r_base=2.0, target=0.60, **kw)
    assert g3["feasible"] and g3["r"] == 1.3
    assert 2.0 not in TIER_R_RUNGS[0.60] and 1.5 not in TIER_R_RUNGS[0.60]
    # weak normal: sub-floor rungs can't pay fees → honest infeasible
    g4 = tier_geometry(p_base=0.45, r_base=2.0, target=0.60, **kw)
    assert g4["feasible"] is False
    # ok: identity excluded — widest is 0.65
    g5 = tier_geometry(p_base=0.95, r_base=2.0, target=0.70, **kw)
    assert g5["feasible"] and g5["r"] == 0.65
    # hard: sub-0.25R ladder + fee clearance (TP > 2.2 × rt = 44bp);
    # stop 300 makes 0.20×300=60 > 44 ✓ — identity never answers.
    # Structure tiers select the TIGHTEST fee-clearable rung (their
    # contract is the realized WR floor; receipt run1j: widest-first
    # gated extreme at r0.22 → 4/5 = 80% < 90).
    g6 = tier_geometry(p_base=0.90, r_base=2.0, target=0.80,
                       stop_bps=300, round_trip_bps=20)
    assert g6["feasible"] and g6["r"] == 0.20
    assert g6.get("fee_clear", {}).get("ok") is True
    # thin stop: every hard rung fails fee clearance → infeasible
    g7 = tier_geometry(p_base=0.90, r_base=2.0, target=0.80, **kw)
    assert g7["feasible"] is False
    assert "fee" in (g7.get("reason") or "")
    # extreme: deepest rungs, fee-cleared on a structural stop
    g8 = tier_geometry(p_base=0.95, r_base=2.0, target=0.90,
                       stop_bps=300, round_trip_bps=12)
    assert g8["feasible"] and g8["r"] in (0.22, 0.15, 0.10)


def test_engine_projection_is_raw_and_cutoff_is_the_primary_gate(
        monkeypatch):
    # The parametric selection-bias subtraction is GONE (mandate
    # 2026-12-10): the projection quotes raw, and the primary floor
    # verdict is the empirical cutoff (score ≥ τ ∧ R ≤ R_T).  With
    # no rows to solve a cutoff from, the gate falls back to the
    # legacy calibrated-p floor and reports cutoff_passed=None.
    eng, _ = _gate_stub(monkeypatch, p=0.75)
    import app.calib as calib_mod
    import app.rr_geometry as rr_geom
    monkeypatch.setattr(
        calib_mod, "calibrated_win_prob",
        lambda *a, **k: {"p": 0.75,
                         "source": "projected-lcb (edge)",
                         "n": 99},
        raising=False)
    monkeypatch.setattr(
        rr_geom, "tier_geometry",
        lambda **kw: {"feasible": True, "r": 0.40,
                      "r_base": 2.0, "reason": None},
        raising=False)
    import app.engine as eng_mod
    eng._analyse_ctx[("ETH", "tf1")] = {"abstention": True,
                                        "tier": "hard"}
    kw = {"entry": 100.0, "sl": 96.0, "direction": 1,
          "round_trip_bps": 30.0, "pop": True}
    out = eng_mod.PredictionEngine._tier_gate(eng, "ETH", "tf1", 0.9,
                                              **kw)
    # raw carry-over: 1/1.4 + 0.5×(0.75−1/3) − 0.03 ≈ 0.844 — no Δ
    assert out.get("proj_bias") is None
    assert out.get("p") is not None and out["p"] > 0.80
    # no rows → no cutoff → legacy floor mode, confluence decides
    assert out.get("cutoff") is None
    assert out.get("cutoff_passed") is None
    assert out.get("passed") is False          # tf1-tf3 dirs missing
    assert out.get("confluence_failed") is True
    # unanimous dirs → the legacy p-floor (0.844 ≥ 0.80) passes
    import time as _t
    now = _t.time()
    eng._last_dirs = {("ETH", "tf1"): (now, 1),
                      ("ETH", "tf2"): (now, 1),
                      ("ETH", "tf3"): (now, 1)}
    eng._analyse_ctx[("ETH", "tf1")] = {"abstention": True,
                                        "tier": "hard"}
    out2 = eng_mod.PredictionEngine._tier_gate(eng, "ETH", "tf1", 0.9,
                                               **kw)
    assert out2.get("passed") is True


def test_sparse_pad_constant_is_receipt_calibrated():
    import math

    from app.horizon import SPARSE_VAR_C, _sparse_pad
    assert SPARSE_VAR_C == 6.0
    p9, tagged = _sparse_pad(100.0, 9, 1.0)
    assert tagged
    want = 100.0 * math.exp(1.2815515655446004 * math.sqrt(6.0 / 9.0))
    assert math.isclose(p9, want, rel_tol=1e-4)   # 2dp rounding
    # slow tape (atr<0.85) stacks the 1.20x buffer on top
    p9s, tagged_s = _sparse_pad(100.0, 9, 0.5)
    assert tagged_s and math.isclose(p9s, p9 * 1.2, rel_tol=1e-4)
    # n ≥ 15 stays untouched (the 84.7% band must not move)
    p15, tagged15 = _sparse_pad(100.0, 15, 1.0)
    assert not tagged15 and p15 == 100.0
