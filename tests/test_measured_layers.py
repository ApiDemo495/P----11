"""End-to-end proof that the 2026-12-04 measurement actually ships.

Unit tests prove the statistics; this file proves the ENGINE carries them.
It boots the real engine on the synthetic feed the rest of the suite uses,
runs one GRC pass, and asserts that:

* every lane publishes ``lane`` — its own window, its measured execution
  multiple (1..8x) and the horizon in minutes, plus the artifact's reason;
* the emotion block carries ``measured`` (Hurst/VR, permutation p, sign
  entropy) and every one of those sub-blocks either measured or states why;
* the physics block carries ``measured`` beside (not inside) the UFP;
* the hedge block carries HF4–HF6 and a ``combined_measured`` that can only
  shrink the footprint, never flip its sign.

Nothing here asserts a WIN RATE. That lives in
``backtest/results/{tf_policy,trust_model}.md`` — the app is not allowed to
promise one and neither is this test.
"""
from __future__ import annotations

import pytest

from app import tf_policy, trust_model


@pytest.fixture()
def live_engine():
    """The booted engine the rest of the suite uses (real GRC cadence)."""
    from test_engine import make_engine, _boot, run
    engine, feed, _emitted = make_engine()
    run(_boot(engine))
    return engine, feed


def _pass_once(engine):
    """One full GRC cycle: analysis -> agents -> published systems."""
    import time
    from test_engine import run
    run(engine.on_grc(time.time()))
    return engine.display_systems


def test_every_lane_publishes_its_measured_life(live_engine):
    engine, _feed = live_engine
    systems = _pass_once(engine)
    assert systems, "one GRC pass must publish display systems"
    for (sym, tf), block in systems.items():
        lane = block.get("lane")
        assert lane, f"{sym}|{tf} published no lane block"
        assert lane["window_minutes"] > 0
        # the rule: life is the window times 1..8, never an arbitrary number
        assert 1 <= lane["horizon_mult"] <= 8
        assert lane["horizon_minutes"] == \
            lane["window_minutes"] * lane["horizon_mult"]
        # and the measurement is explained, not just printed
        assert lane.get("why") or lane.get("source")


def test_the_horizon_comes_from_the_artifact_not_a_constant(live_engine):
    engine, _feed = live_engine
    systems = _pass_once(engine)
    # whatever the artifact says for this lane is what the engine published
    for (sym, tf), block in systems.items():
        want = tf_policy.horizon(sym, tf)
        assert block["lane"]["horizon_mult"] == want["mult"]
        assert block["lane"]["horizon_minutes"] == want["horizon_minutes"]


def test_emotion_publishes_measured_affect(live_engine):
    engine, _feed = live_engine
    systems = _pass_once(engine)
    for (sym, tf), block in systems.items():
        em = block.get("emotion") or {}
        if not em:
            continue
        m = em.get("measured")
        assert m, f"{sym}|{tf} emotion has no measured affect block"
        for key in ("regime_memory", "credibility", "information"):
            sub = m.get(key) or {}
            # measured, or refused with a reason — never a silent zero
            assert sub.get("ok") or sub.get("reason"), (key, sub)


def test_physics_publishes_measured_beside_the_ufp(live_engine):
    engine, _feed = live_engine
    systems = _pass_once(engine)
    seen_measurement = False
    for (sym, tf), block in systems.items():
        ph = block.get("physics") or {}
        if not ph:
            continue
        m = ph.get("measured")
        assert m, f"{sym}|{tf} physics has no measured diagnostics"
        if m.get("ok"):
            seen_measurement = True
            assert "variance_ratio" in m and "hurst" in m and "entropy" in m
            assert m.get("regime") in ("trending", "reverting", "random walk")
        else:
            assert m.get("reason")
    assert seen_measurement, "no lane measured its tape at all"


def test_hedge_publishes_the_footprint_tests(live_engine):
    engine, _feed = live_engine
    systems = _pass_once(engine)
    seen = False
    for (sym, tf), block in systems.items():
        hf = block.get("hedge") or {}
        if not hf:
            continue
        m = hf.get("measured")
        assert m, f"{sym}|{tf} hedge has no measured block"
        for key in ("kyle", "credibility", "concentration"):
            sub = m.get(key) or {}
            assert sub.get("ok") or sub.get("reason"), (key, sub)
        # the scaled signal can only be smaller in magnitude than the raw
        if (m.get("credibility") or {}).get("ok"):
            assert abs(m["combined_measured"]) <= abs(m["combined"]) + 1e-9
            seen = True
    assert seen


def test_trust_model_is_wired_into_the_chain():
    """The chain consults the measured precedence and the evidence bars."""
    from app.sidechain import resolve
    # a mediocre tape (er below the bar) may not arm the coherence tier
    weak = {"score": 0.02, "gate": 0.02, "conf": 0.9,
            "tape_regime": {"side": -1, "er": 0.31, "regime": "trend_down"},
            "brain_side": -1, "brain_str": 0.4, "last_side": -1}
    side, src, _ = resolve(dict(weak))
    assert src != "tape-coherence", src
    # a one-way tape owns the call
    strong = dict(weak, tape_regime={"side": -1, "er": 0.8,
                                     "regime": "trend_down"})
    side2, src2, _ = resolve(strong)
    assert side2 == -1 and src2 == "tape-coherence", (side2, src2)
    # the brain band is enforced in the chain, not only in the helper
    loud = {"score": 0.0, "gate": 0.02, "conf": 0.9,
            "tape_regime": {"side": 0, "er": 0.0, "regime": "quiet"},
            "brain_side": 1, "brain_str": 0.72, "last_side": 1,
            "score_weak": 1}
    _s3, src3, trace = resolve(dict(loud))
    assert src3 != "brain-consensus", (src3, trace)
    quiet = dict(loud, brain_str=0.42)
    s4, src4, _ = resolve(quiet)
    assert s4 == 1 and src4 == "brain-consensus"


def test_trust_summary_reports_the_measured_numbers():
    s = trust_model.summary()
    assert s["brain_band"] == [0.25, 0.55]
    assert s["tape_min_er"] == pytest.approx(0.40)
    # the pooled cells exist for both slices when the artifact is present
    if s["pooled"]["te"]:
        assert "v6" in s["pooled"]["te"]
