"""Analysis recheck: quality checks disclose risk, never silence a side.
Only invalid contract geometry, stale/missing runtime inputs, and a conflict
with a frozen lock prevent this pass from being called executable."""
from app.engine import _recheck_prediction

GOOD = dict(direction=1, conf=0.42, floor=0.35, feed_age_s=2.0,
            voters={"fused": 1, "emotion": 1, "physics": 1, "news": -1,
                    "hedge": 1},
            levels_ok=True, ratio=2.0, lock_dir=1, tfs_computed=5)


def test_all_checks_pass_produces_prediction():
    r = _recheck_prediction(**GOOD)
    assert r["passed"] and r["failed"] == []


def test_subfloor_confidence_issues_side_and_discloses_risk():
    r = _recheck_prediction(**{**GOOD, "conf": 0.001})
    assert r["passed"] and "confidence above floor" in r["failed"]
    assert "SIGNAL ISSUED" in r["verdict"]


def test_contradicting_the_lock_supersedes_informationally():
    """2026-12: a fresh ANALYSE may flip the side — the seal SUPERSEDES
    the open lock (predlock.supersede) and the ladder re-aligns to the
    new side. The mismatch stays visible as INFORMATIONAL evidence, but
    it is no longer a hard veto (the 100%-RECHECK-fail defect)."""
    r = _recheck_prediction(**{**GOOD, "direction": -1,
                               "voters": {"fused": -1, "emotion": -1,
                                          "physics": -1, "news": -1,
                                          "hedge": -1}})
    assert r["passed"]
    assert "agrees with locked call" in r["failed"]
    chk = next(c for c in r["checks"]
               if c["name"] == "agrees with locked call")
    assert chk["hard"] is False
    assert "supersedes_prior_lock" in chk["detail"]


def test_split_vote_and_stale_feed_blocked():
    r = _recheck_prediction(**{**GOOD, "feed_age_s": 99,
                               "voters": {"fused": 1, "emotion": -1,
                                          "physics": -1, "news": 0,
                                          "hedge": 1}})
    assert not r["passed"]
    assert "live data" in r["failed"] and "subsystem consensus" in r["failed"]


def test_broken_levels_blocked():
    r = _recheck_prediction(**{**GOOD, "levels_ok": False, "ratio": 1.2})
    assert not r["passed"] and "preview levels valid" in r["failed"]
    # The gate rejects malformed preview geometry; the published contract
    # is separately normalized to exactly 2:1 at the preserved stop.
    r2 = _recheck_prediction(**{**GOOD, "ratio": 0.7})
    assert not r2["passed"] and "preview levels valid" in r2["failed"]
    r3 = _recheck_prediction(**{**GOOD, "ratio": 1.0})
    assert "preview levels valid" not in r3["failed"]


def test_negative_measured_expectancy_is_disclosed_not_vetoed():
    r = _recheck_prediction(**{**GOOD, "exp_bps": -4.2, "exp_n": 40})
    assert r["passed"] and "measured expectancy (settled ledger)" in r["failed"]
    r2 = _recheck_prediction(**{**GOOD, "exp_bps": 3.1, "exp_n": 40})
    assert r2["passed"]
    r3 = _recheck_prediction(**{**GOOD, "exp_bps": -4.2, "exp_n": 5})
    assert r3["passed"]  # too few settled windows; explicitly unmeasured


def test_strong_context_price_action_conflict_is_disclosed():
    r = _recheck_prediction(**{**GOOD, "pa_conflict": True})
    assert r["passed"]
    assert "strong opposing price action" in r["failed"]
    assert "risk disclosed" in next(c["detail"] for c in r["checks"]
                                    if c["name"] == "strong opposing price action")
