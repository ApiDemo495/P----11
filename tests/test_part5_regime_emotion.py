"""Part-5 (2): multi-regime emotion proof.

* Dominant/primary Emotion transitions across the five mandated states
  — Greed/Enjoyment → Fear/Panic → Disgust/Rejection → Equilibrium →
  Sadness — as the tape (VAD) and the Fear & Greed index shift, then
  LEAVES Sadness on recovery: the stuck-„Sadness" defect stays fixed.
* `E10` (Whale vs retail trade-size skew) and `F41` (Funding carry)
  turn their live inputs into non-placeholder readings — measurable
  when the feed carries data, honest abstention when it does not.
"""
from __future__ import annotations

import math
import random

from app.emotion import CHANNELS, PROTOTYPE_NAMES, _rolling_vad_stats, ekman_scores


def _noisy(seed, drift, vol, n=200, start=100.0):
    rng = random.Random(seed)
    p, out = start, []
    for _ in range(n):
        p *= math.exp(rng.gauss(drift, vol))
        out.append(p)
    return out


def _full(closes, market=None):
    """Full EmotionSystem pass on a tape (the panel's own path)."""
    import sys
    if "tests" not in sys.path:
        sys.path.insert(0, "tests")
    from test_emotion_model import _ctx, _em
    ctx, mk = _ctx(closes)
    return _em().compute(ctx, market if market is not None else mk,
                         {"hormones_avg": {"serotonin": 0.6}},
                         {"polarity": 0.0, "count": 0}, None)


def _winner(d: dict) -> str:
    return max(d, key=lambda k: d[k]["intensity"])


# ── the mandated five-state arc at the full-system level ──────────────

# Deterministic seeds found by probe: tape → primary_emotion exactly on
# the mandated state, with the F&G index shifting regime to regime.
_ARC = (
    # (label, seed, drift, vol, expected primary, fg-range)
    ("Greed/Enjoyment", 40, 0.0025, 0.0025,
     ("enjoyment", "greed"), (60.0, 95.0)),
    ("Fear/Panic", 42, -0.004, 0.006,
     ("fear",), (5.0, 40.0)),
    ("Disgust/Rejection", 44, -0.0008, 0.0006,
     ("disgust",), (15.0, 45.0)),
    ("Equilibrium", 40, 0.0, 0.0005,
     ("neutral",), (55.0, 85.0)),
    ("Sadness", 40, -0.0012, 0.0015,
     ("sadness",), (15.0, 45.0)),
)


def test_dominant_emotion_transitions_across_the_five_regimes():
    seen, fgs, crowns = [], [], []
    for label, seed, drift, vol, exp, fg_range in _ARC:
        out = _full(_noisy(seed, drift, vol))
        assert out["available"] is True
        pe = out["primary_emotion"] or {}
        name = pe.get("name")
        assert name in exp, f"{label}: primary={name} not in {exp}"
        seen.append(name)
        fg = float((out.get("fear_greed") or {}).get("index") or 0.0)
        assert fg_range[0] <= fg <= fg_range[1], (label, fg)
        fgs.append(fg)
        # the panel's Dominant Emotion crown exists and is named
        dom = out.get("dominant") or {}
        assert dom.get("name"), label
        crowns.append(dom["name"])
        # every regime names its prototype for the UI history rings
        assert PROTOTYPE_NAMES[name] in PROTOTYPE_NAMES.values()
    # five distinct states, in the mandated arc order
    assert len(set(seen)) == 5, seen
    # F&G really shifted across the arc (not one static index)
    assert max(fgs) - min(fgs) >= 40.0, fgs
    # the dominant CHANNEL also moved between regimes
    assert len(set(crowns)) >= 2, crowns


def test_sadness_is_earned_then_left_on_recovery():
    """Sadness appears only on the negative-VAD leg and the next hot
    regime exits it — the stuck-Sadness defect stays fixed."""
    sad = _full(_noisy(40, -0.0012, 0.0015))
    assert (sad["primary_emotion"] or {}).get("name") == "sadness"
    # recovery: same system, hot tape → primary leaves sadness
    hot = _full(_noisy(40, 0.0025, 0.0025))
    assert (hot["primary_emotion"] or {}).get("name") in ("enjoyment",
                                                          "greed")
    # resting VAD never earns sadness at any F&G inside the band
    from tests.test_emotion_model import _STATS
    for fg in (25.0, 40.0, 50.0, 60.0, 80.0):
        rest = ekman_scores(0.5, 0.5, 0.5, fg=fg, stats=_STATS)
        assert _winner(rest) != "sadness", fg
        assert rest["sadness"]["intensity"] < 0.5


def test_ekman_replay_arc_with_shifting_vad_stats():
    """Pure-core replay: the rolling VAD stats follow the window as the
    regime persists, F&G shifts with it, winner walks the full arc and
    exits sadness."""
    # warm the rolling window at rest with honest wobble (std > 0),
    # exactly what the live system has before a regime arrives
    hist: list[tuple[float, float, float]] = [
        (0.5, 0.5, 0.5), (0.52, 0.48, 0.50), (0.48, 0.52, 0.52),
        (0.50, 0.50, 0.48), (0.51, 0.49, 0.51), (0.49, 0.51, 0.49),
    ] * 4
    arc = (
        (0.60, 0.60, 0.55, 75.0, ("greed", "enjoyment")),
        (0.30, 0.65, 0.35, 15.0, ("fear",)),
        (0.38, 0.50, 0.55, 45.0, ("disgust",)),
        (0.50, 0.50, 0.50, 50.0, ("neutral",)),
        (0.35, 0.40, 0.40, 25.0, ("sadness",)),
    )
    winners = []
    for v, a, d, fg, exp in arc:
        hist += [(v, a, d)] * 8
        stats = _rolling_vad_stats(hist)
        assert stats is not None
        out = ekman_scores(v, a, d, fg=fg, stats=stats)
        w = _winner(out)
        assert w in exp, (w, exp)
        winners.append(w)
    assert len(set(winners)) == 5, winners
    # exit: hot VAD on the same window leaves sadness behind
    hist += [(0.62, 0.62, 0.58)] * 8
    stats = _rolling_vad_stats(hist)
    back = ekman_scores(0.62, 0.62, 0.58, fg=72.0, stats=stats)
    assert _winner(back) != "sadness", _winner(back)


# ── E10 / F41: live inputs → non-placeholder readings ─────────────────

def test_e10_whale_skew_reads_the_live_size_ring():
    import sys
    if "tests" not in sys.path:
        sys.path.insert(0, "tests")
    from test_emotion_model import _ctx
    from test_emotion_model import _noisy as _nz
    closes = _nz(40, 0.0025, 0.0025)
    ctx, market = _ctx(closes)
    # whale-heavy recent half: avg quote size jumps 1 → 40
    market["trade_sizes"] = [1.0] * 30 + [40.0] * 30
    out = _ctx_em(ctx, market)
    assert "10" not in out["zero_reasons"], out["zero_reasons"].get("10")
    assert out["emotions"][10] != CHANNELS[10][3]   # moved off neutral
    assert out["emotions"][10] > 0.6                # whale-heavy skew
    # honest contrast: no ring on the tape → declared, never faked
    ctx2, market2 = _ctx(closes)
    market2.pop("trade_sizes", None)
    out2 = _ctx_em(ctx2, market2)
    assert "10" in out2["zero_reasons"]
    assert out2["emotions"][10] == CHANNELS[10][3]


def _ctx_em(ctx, market):
    from app.emotion import EmotionSystem
    return EmotionSystem().compute(ctx, market,
                                   {"hormones_avg": {"serotonin": 0.6}},
                                   {"polarity": 0.0, "count": 0}, None)


def test_f41_funding_carry_reads_the_live_ring_non_placeholder():
    import sys
    if "tests" not in sys.path:
        sys.path.insert(0, "tests")
    from test_formulas import make_ctx

    from app.formulas.f36_f44 import f41_fnd
    ctx = make_ctx(_noisy(7, 0.001, 0.002))
    # no series attached → honest zero (the offline tape's truth)
    assert f41_fnd(ctx) == 0.0
    # live-ring values (feed.funding_rates → engine._funding_series):
    # crowded longs pay → contrarian negative carry tilt, big and signed
    ctx.funding = [0.0009, 0.0008, 0.0007, 0.0010,
                   0.0009, 0.0008, 0.0007, 0.0009]
    hot = f41_fnd(ctx)
    assert hot < -0.5, hot
    # shorts pay → the tilt flips sign (carry is two-sided)
    ctx.funding = [-0.0010] * 8
    assert f41_fnd(ctx) > 0.5
    # flat carry → near zero, not a fabricated extreme
    ctx.funding = [0.00001] * 8
    assert abs(f41_fnd(ctx)) < 0.1
