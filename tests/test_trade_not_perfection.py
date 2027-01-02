"""Not-perfection: the gate must trade on measured edge, not unanimity.

Reports that drove this file:

* "recheck system not working it always say no trade ... like pessimistic
  model, it always seems negativity" — the analysis gate was a flat AND of
  seven checks, so one soft disagreement blocked every call;
* "trades are changing in mid time" — the simulator's live 1 Hz step used
  PER-MINUTE drift/vol per second (60x too fast), which hit TP/SL within
  seconds and let synthetic news drive an emergency re-lock every minute;
* "chart price and analyse price aren't matching" — the board never said
  which instant each price belonged to.
"""
import math
import random
import time

from app.engine import _recheck_prediction

GOOD = dict(direction=1, conf=0.42, floor=0.35, feed_age_s=2.0,
            voters={"fused": 1, "emotion": 1, "physics": 1, "news": -1,
                    "hedge": 1},
            levels_ok=True, ratio=2.0, lock_dir=1, tfs_computed=5)


def _engine_src() -> str:
    """app/engine.py plus the Part-1 extracted modules.

    Source pins read the WHOLE engine: methods moved into
    engine_features/tiers/analyse/serialize/continuous still carry
    the exact code these tests assert on.
    """
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "app"
    return "".join((root / p).read_text() for p in (
        "engine.py", "engine_core.py", "engine_cycle.py", "engine_locks.py", "engine_settle.py", "engine_features.py", "engine_tiers.py",
        "engine_analyse.py", "engine_serialize.py",
        "engine_continuous.py"))


def test_a_split_vote_near_the_floor_still_trades():
    """The market is never unanimous: 2/5 agreeing at 0.30/0.35 must be
    callable (smaller size is the tier's job, not a veto)."""
    r = _recheck_prediction(**{**GOOD, "conf": 0.30, "lock_dir": 0,
                               "voters": {"fused": 1, "emotion": -1,
                                          "physics": -1, "news": 0,
                                          "hedge": 1}})
    assert r["passed"], r["verdict"]
    assert r["score"] >= r["threshold"]
    # …and it is honest about what was not perfect
    assert "subsystem consensus" in r["failed"]
    assert "confidence above floor" in r["failed"]


def test_very_weak_confidence_still_issues_side_with_risk_note():
    r = _recheck_prediction(**{**GOOD, "conf": 0.10})
    assert r["passed"]
    assert "conviction within reach of the floor" in r["failed"]
    assert "confidence above floor" in r["failed"]
    assert "score is not a veto" in r["verdict"]


def test_verdict_names_what_would_have_to_change():
    r = _recheck_prediction(**{**GOOD, "conf": 0.30, "ratio": 0.7})
    assert not r["passed"]
    assert "preview levels valid" in r["hard_failed"]
    assert r["threshold"] and r["score"] is not None


def test_synthetic_news_can_never_relock_a_trade():
    from app.news import NewsSystem

    ns = NewsSystem.__new__(NewsSystem)          # no network, no threads
    now = time.time()
    ns.items = [
        {"ts": now, "source": "sim", "synthetic": True, "reliability": 0.95,
         "relevance_by_asset": {"BTC": 0.9}, "headline": "MARKET CRASH sim"},
        {"ts": now, "source": "seed", "synthetic": True, "reliability": 0.92,
         "relevance_by_asset": {"BTC": 0.8}, "headline": "HALT trading seed"},
    ]
    assert ns.critical("BTC") == []                 # cannot trigger
    assert len(ns.critical("BTC", include_synthetic=True)) == 2  # display only


def test_simulator_live_step_is_calibrated_per_minute():
    """60 one-second steps must produce the documented per-minute sigma."""
    from app.feed import SIM_BASE_VOL_MIN

    rng = random.Random(11)
    for sym in ("BTC", "ETH"):
        sigma_1s = SIM_BASE_VOL_MIN[sym] / math.sqrt(60.0)
        p = 100.0
        marks = []
        for _ in range(2000):
            for _s in range(60):
                p *= math.exp(rng.gauss(0.0002 / 60.0, sigma_1s))
            marks.append(p)
        rets = [(b - a) / a for a, b in zip(marks, marks[1:])]
        mu = sum(rets) / len(rets)
        sd = (sum((r - mu) ** 2 for r in rets) / len(rets)) ** 0.5
        assert abs(sd - SIM_BASE_VOL_MIN[sym]) < 0.25 * SIM_BASE_VOL_MIN[sym], (
            f"{sym}: 1-min sigma {sd:.6f} vs target {SIM_BASE_VOL_MIN[sym]}")


def test_simulator_regimes_are_stored_in_minutes():
    with open("app/feed.py") as _fh:
        src = _fh.read()
    assert "reg[\"left\"] -= 1.0 / 60.0" in src        # 1 Hz -> minutes
    assert "reg[\"drift\"] / 60.0" in src              # drift per minute
    assert "SIM_BASE_VOL_MIN[sym] / math.sqrt(60.0)" in src
    assert "SIM_REGIME_MIN" in src


def test_tier_never_silently_defaults_to_a_coin_flip():
    src = _engine_src()
    seg = src[src.index("def _tier_for"):src.index("def _direction_ladder")]
    assert "persisted |score| ring" in seg          # survives restarts
    assert '"tier": "watch-only" if no_side else "full"' in seg
    # Weak evidence never scales a directional call; only a flat call has no size.
    assert "full size by directive" in seg
    assert "calib_source" in seg
    assert "tier_rule" in seg


def test_snapshot_reports_price_provenance():
    src = _engine_src()
    assert '"price_asof"' in src and '"delta_bps"' in src
    with open("static/app.js") as _fh:
        js = _fh.read()
    assert "PRICE PROVENANCE" in js
    assert "same tape, one instant behind" in js


def test_insignificant_negative_expectancy_does_not_veto():
    """-21 bp/window with t ≈ -1.3 is noise, not evidence: it must not shut
    the gate (the "always NO TRADE" report), but it must be printed."""
    r = _recheck_prediction(**{**GOOD, "exp_bps": -21.0, "exp_n": 60,
                               "exp_sd": 124.0, "exp_bps_all": -7.5,
                               "exp_n_all": 437})
    assert "measured expectancy (settled ledger)" not in r["hard_failed"]
    assert "measured expectancy (settled ledger)" in r["failed"]
    _exp = [c for c in r["checks"]
            if c["name"] == "measured expectancy (settled ledger)"][0]
    assert "not significant" in _exp["detail"]
    assert "t=-1.31" in _exp["detail"]
    assert r["passed"], r["verdict"]

    # even significant negative expectancy is exposed as risk rather than
    # used to silently abstain; the customer chooses whether to accept it.
    r2 = _recheck_prediction(**{**GOOD, "exp_bps": -21.0, "exp_n": 400,
                                "exp_sd": 100.0})
    assert "measured expectancy (settled ledger)" in r2["failed"]
    assert "measured expectancy (settled ledger)" not in r2["hard_failed"]
    assert r2["passed"]
    assert "significant" in next(c["detail"] for c in r2["checks"]
                                 if c["name"] == "measured expectancy (settled ledger)")


def test_tier_why_is_never_a_bare_label():
    """A watch-only window must carry the measured reason it was cut."""
    src = _engine_src()
    assert '"tier_why"' in src
    assert "noise floor" in src and "tape veto" in src


def test_tier_probability_and_floor_share_one_scale():
    """P(side) and its score floor are shown together; every tier is full.
    """
    from app.engine import PredictionEngine
    eng = PredictionEngine.__new__(PredictionEngine)
    eng.score_hist = {}
    eng.hist = type("H", (), {"ring": lambda self, k, n: [],
                              "tf_key": staticmethod(lambda s, t, f: f"{s}|{t}|{f}")})()
    # no history at all: the documented absolute floor (0.02), labelled
    a = eng._tier_for("BTC", "tf2", 0.005, strength=0.98)
    assert a["tier"] == "full" and a["p_side"] < 0.6
    assert a["calib_source"].startswith("absolute floor")
    assert "voter agreement 0.98" in a["calib_source"]
    # score at the floor -> quarter band entered only above 1.0x
    b = eng._tier_for("BTC", "tf2", 0.019, strength=0.98)
    assert b["tier"] == "full" and b["score_floor_ratio"] < 1.0
    # Score evidence and probability still move monotonically, but never
    # resize the call.
    q = eng._tier_for("BTC", "tf2", 0.024, strength=0.98)
    assert q["tier"] == "full" and 1.1 < q["score_floor_ratio"] < 1.4
    h = eng._tier_for("BTC", "tf2", 0.04, strength=0.98)
    assert h["tier"] == "full" and 1.9 < h["score_floor_ratio"] < 2.1
    f = eng._tier_for("BTC", "tf2", 0.08, strength=0.98)
    assert f["tier"] == "full"
    assert f["p_side"] > h["p_side"] > q["p_side"] > b["p_side"]


def test_restored_tier_cannot_contradict_the_measured_band():
    """Historical tier values are normalized to the full-size contract."""
    src = _engine_src()
    seg = src[src.index('if lock_row.get("contract_tier"):'):
              src.index('if lock_row.get("contract_confidence")')]
    assert 'cyc.tier = "full"' in seg
