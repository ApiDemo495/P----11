"""Live Arousal + soft-tanh channel normalization (user order 2026-12).

* Arousal = realized-vol ratio blended with MEASURED tick velocity
  (log-ratio vs the tape's own 10-minute baseline); no baseline → the
  vol-only reading, never a fabricated arousal.
* The 21 numbered channels + CERC go through soft-tanh mappers
  (`graded` / `_ev`): strictly inside (0.02, 0.98) for finite inputs,
  monotone, and extreme strengths stay distinguishable — the old hard
  clip tied them at the ceiling.
"""
from __future__ import annotations

import itertools
import math
import time
from types import SimpleNamespace

import pytest


# ── tick velocity ─────────────────────────────────────────────────────
def test_tick_velocity_is_a_log_ratio_against_the_tape_baseline():
    from app.feed import MarketFeed
    now = time.time()
    # 10 ticks in the last 10 s (1/s) + 90 older ticks inside 10 min
    times = [now - 5.0] * 10 + [now - 60.0 - i * 5.0 for i in range(90)]
    v = MarketFeed.tick_velocity(SimpleNamespace(_tick_times=times))
    # recent = 10/10 = 1.0 ; baseline = 100/600 = 1/6 → log(6)
    assert v == pytest.approx(math.log(6.0), abs=1e-6)


def test_tick_velocity_is_none_without_a_baseline():
    from app.feed import MarketFeed
    assert MarketFeed.tick_velocity(SimpleNamespace(_tick_times=[])) is None


# ── arousal blend ─────────────────────────────────────────────────────
def test_arousal_blends_tick_velocity_and_falls_back_to_vol_only():
    from tests.test_emotion_model import _ctx, _em, _noisy
    closes = _noisy(7, 0.0003, 0.004)
    ctx, market = _ctx(closes)
    brain = {"hormones_avg": {"serotonin": 0.6}}
    news = {"polarity": 0.0, "count": 0}
    base = _em().compute(ctx, market, brain, news, None)
    fast = _em().compute(ctx, market, brain, news, None, tick_velocity=2.0)
    slow = _em().compute(ctx, market, brain, news, None, tick_velocity=-2.0)
    a0 = base["core_affect"]["arousal"]
    a_fast = fast["core_affect"]["arousal"]
    a_slow = slow["core_affect"]["arousal"]
    assert base["available"] is True
    # monotone in tick velocity: accelerating tape → higher arousal
    assert a_fast > a0 > a_slow
    # no velocity supplied → identical to the vol-only reading
    again = _em().compute(ctx, market, brain, news, None)
    assert again["core_affect"]["arousal"] == a0
    # the blend stays a graded reading (never pins a bound)
    assert 0.02 < a_fast < 0.98


# ── soft-tanh normalization ───────────────────────────────────────────
def test_graded_is_strictly_inside_the_bounds_and_ordered():
    from app.emotion import graded
    # finite inputs across gains stay strictly inside (0.02, 0.98)
    for gain in (0.5, 1.0, 2.0, 4.0):
        for x in (-10, -4, -1, -0.25, 0, 0.25, 1, 4, 10):
            v = graded(x, gain=gain)
            assert 0.02 < v < 0.98, (gain, x, v)
    # monotone: more signal never reads less
    xs = [-6, -2, -0.5, 0, 0.5, 2, 6]
    seq = [graded(x, gain=1.5) for x in xs]
    assert all(b > a for a, b in itertools.pairwise(seq))
    # the hard-clip defect: extremes must stay DISTINGUISHABLE
    assert graded(4, gain=2.0) != graded(8, gain=2.0)
    assert graded(4, gain=2.0) < graded(8, gain=2.0)


def test_event_channel_floor_is_a_stated_reading_not_a_clip():
    from app.emotion import _ev
    assert _ev(0.0) == pytest.approx(0.02)     # deadband = "not happening"
    assert _ev(0.34) == pytest.approx(0.02)    # below the deadband
    assert 0.02 < _ev(1.5) < 0.98              # rising stays strictly inside
    assert _ev(3.0) > _ev(1.5)                 # ordered, not tied
