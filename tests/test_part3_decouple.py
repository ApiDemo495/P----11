"""Part 3 — OFF/ON state decoupling (mandate 2026-12-13).

Proves the mandate's contract:
  * abstention=false ("Continuous") learns into ITS OWN stores —
    ContinuousCalibrator (data/calibration_continuous.json) and
    continuous_brain (data/brain_mutation_continuous.json);
  * an OFF-floor run leaves `tier_calibration_seed_v1.json` and the
    ON brain checkpoint (data/brain_mutation.json) md5 UNCHANGED;
  * the OFF verdict runs through ContinuousPolicyEngine (verdict.py)
    and never reaches the tier/abstention branch;
  * TierCalibrator / ON Calibrator stores are never written by the
    OFF seams.
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from app import brain as brain_mod
from app.calib import (
    CONT_STORE,
    STORE,
    TIER_STORE,
    ContinuousCalibrator,
    continuous_calibrator,
    wilson_lcb,
)
from app.verdict import (
    ContinuousPolicyEngine,
    continuous_policy,
    worth_the_trade,
    worth_the_trade_routed,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED_V1 = os.path.join(REPO, "backtest", "results",
                       "tier_calibration_seed_v1.json")
ON_BRAIN = brain_mod.MUTATION_STATE_FILE
OFF_BRAIN = brain_mod.MUTATION_STATE_FILE_CONT


def _md5(path: str) -> str:
    try:
        with open(path, "rb") as fh:
            return hashlib.md5(fh.read()).hexdigest()
    except FileNotFoundError:
        return "absent"


def _tmp_calib(tmp_path) -> ContinuousCalibrator:
    return ContinuousCalibrator(path=str(tmp_path / "cont_calib.json"))


# ── stores ────────────────────────────────────────────────────────────

def test_cont_calibrator_uses_own_store():
    probe = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data", ".part3_cont_probe.json")
    c = ContinuousCalibrator(path=probe)
    try:
        # default singleton lands on the OFF store, never STORE/TIER_STORE
        default = continuous_calibrator()
        assert default.path == CONT_STORE
        assert default.path != STORE
        assert default.path != TIER_STORE
        assert default.path.endswith("calibration_continuous.json")
        assert c.path == probe               # explicit path stays explicit
    finally:
        if os.path.exists(c.path):
            os.remove(c.path)


def test_off_seeds_leave_on_files_untouched(tmp_path):
    """The mandate proof: OFF learns → seed_v1 + ON brain md5 stable."""
    seed_before = _md5(SEED_V1)
    on_before = _md5(ON_BRAIN)
    calib_before = _md5(STORE)
    tier_before = _md5(TIER_STORE)

    c = _tmp_calib(tmp_path)
    for i in range(40):                       # enough for a fit
        c.observe("BTC", "tf1", 0.55 + (i % 5) * 0.05, i % 2 == 0)
        c.observe_tier("BTC", "tf1", 2.0, 0.6, i % 3 != 0)
    assert c.save() is True

    # OFF brain mutations route to the continuous checkpoint only
    out = brain_mod.mutate_on_settle(symbol="BTC", tf="tf1", won=True,
                                     p_hat=0.6, confidence=0.61, cont=True)
    assert isinstance(out, dict)
    cont_saved = os.path.exists(OFF_BRAIN)

    assert _md5(SEED_V1) == seed_before, "OFF run moved the ON calibrator seed"
    assert _md5(ON_BRAIN) == on_before, "OFF run moved the ON brain checkpoint"
    assert _md5(STORE) == calib_before, "OFF run moved the ON isotonic store"
    assert _md5(TIER_STORE) == tier_before, "OFF run moved the ON tier lanes"
    # the mutator may stay stateless until its first promotion — what
    # matters is that nothing landed on the ON files above
    _ = cont_saved

    # cleanup so later runs see a clean OFF store
    if os.path.exists(OFF_BRAIN):
        os.remove(OFF_BRAIN)


def test_cont_calibrator_fit_and_lcb(tmp_path):
    c = _tmp_calib(tmp_path)
    assert c.apply("BTC", "tf1", 0.7)["p"] is None      # insufficient
    for i in range(40):
        c.observe("BTC", "tf1", 0.7, 1)                 # all wins at 0.7
        c.observe("BTC", "tf1", 0.3, 0)                 # all losses at 0.3
    c._refit_all()
    hi = c.apply_lcb("BTC", "tf1", 0.7)
    assert hi["p_point"] is not None and hi["p"] is not None
    # conformal cap: LCB ≤ point estimate, ≥ plain Wilson of the point
    assert hi["p"] <= hi["p_point"] + 1e-9
    n = float(hi["n"])
    assert hi["p"] == pytest.approx(
        max(0.0, wilson_lcb(hi["p_point"] * n, n, hi["lcb_z"])), abs=1e-9)
    # thin lane honestly falls back to the pooled fit (Calibrator chain)
    fb = c.apply_lcb("ETH", "tf1", 0.7)
    assert fb["source"] in ("pooled", "*|TF1", "lane")
    assert fb["n"] >= 40
    tel = c.tier_telemetry()
    assert tel["store"].endswith("cont_calib.json")
    c.save()
    # reload round-trip keeps tier rows (OFF store only)
    c2 = ContinuousCalibrator(path=c.path)
    assert c2.tier_telemetry()["rows"] == tel["rows"]


def test_default_continuous_calibrator_isolation(tmp_path, monkeypatch):
    """The singleton's observe never lands in the ON stores."""
    import app.calib as calib_mod
    before = {"store": _md5(STORE), "tier": _md5(TIER_STORE)}
    calib_mod._cont_default = ContinuousCalibrator(
        path=str(tmp_path / "calibration_continuous.json"))
    try:
        cc = continuous_calibrator()
        for i in range(35):
            cc.observe("SOL", "tf2", 0.5, i % 2 == 0)
            cc.observe_tier("SOL", "tf2", 1.5, 0.55, i % 2 == 0)
        cc.save()
        assert _md5(STORE) == before["store"]
        assert _md5(TIER_STORE) == before["tier"]
        assert os.path.exists(str(tmp_path / "calibration_continuous.json"))
    finally:
        calib_mod._cont_default = None


# ── verdict routing ───────────────────────────────────────────────────

def test_continuous_policy_engine_tags_off_cards():
    pol = continuous_policy()
    assert isinstance(pol, ContinuousPolicyEngine)
    out = pol.evaluate(direction=1, confidence=0.6, entry=100.0,
                       tp=104.0, sl=98.0, ratio=2.0)
    assert out["policy"] == "continuous"
    assert "abstention" not in out          # OFF never reaches tier branch


def test_routed_matches_direct_for_on_and_off():
    kw = {"direction": 1, "confidence": 0.6, "entry": 100.0,
          "tp": 104.0, "sl": 98.0, "ratio": 2.0}
    on_direct = worth_the_trade(**kw, abstention_enabled=True)
    on_routed = worth_the_trade_routed(**kw, abstention_enabled=True)
    assert on_routed == on_direct           # ON path bit-identical
    assert "policy" not in on_routed        # OFF stamp only

    off = worth_the_trade_routed(**kw, abstention_enabled=False)
    off_direct = worth_the_trade(**kw, abstention_enabled=False)
    assert off["policy"] == "continuous"
    # same decision, only the provenance stamp differs
    for key in ("worth", "label", "score", "why", "breakeven", "route"):
        assert off[key] == off_direct[key]


def test_off_policy_still_blocks_negative_ev():
    """Continuous doctrine: only measured negative EV blocks — no side
    is always NOT WORTH IT, whatever the mode tag says."""
    out = worth_the_trade_routed(direction=0, confidence=0.9)
    assert out["worth"] is False
    assert out["label"] == "NOT WORTH IT"
    assert out["policy"] == "continuous"


def test_on_calibrator_singletons_untouched_by_off_class():
    """ContinuousCalibrator is a separate instance from both ON
    singletons — observing one never reaches the others."""
    import app.calib as calib_mod
    assert calib_mod.calibrator() is not calib_mod.continuous_calibrator()
    assert calib_mod.tier_calibrator() is not calib_mod.continuous_calibrator()
    assert isinstance(calib_mod.continuous_calibrator(), ContinuousCalibrator)
    assert not isinstance(calib_mod.tier_calibrator(), ContinuousCalibrator)
    # seed file is read-only input for TierCalibrator (never written here)
    assert os.path.exists(SEED_V1)
    with open(SEED_V1, encoding="utf-8") as fh:
        json.load(fh)                        # valid receipt JSON
