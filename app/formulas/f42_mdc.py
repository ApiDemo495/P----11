"""Individual formula module: F42_MDC."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f42_mdc(ctx) -> float:
    """F42 MDC — has the impulse already spent itself?

    Fits the decay of per-bar absolute returns over the window.  A move
    that is *accelerating* (recent bars bigger than earlier bars) has
    continuation odds; a move that is fading has mean-reversion odds.
    Output follows the direction that the decay pattern favours.
    """
    P = _px(ctx)
    if len(P) < 24:
        return 0.0
    n = max(12, min(len(P) - 1, int(getattr(ctx, "W", 60) or 60)))
    seg = P[-(n + 1):]
    d = _diffs(seg)
    if len(d) < 12:
        return 0.0
    half = len(d) // 2
    early = sum(abs(x) for x in d[:half]) / half
    late = sum(abs(x) for x in d[half:]) / max(1, len(d) - half)
    if early <= 1e-12:
        # zero early movement: any late movement is pure acceleration
        accel = 3.0 if late > 1e-12 else 0.0
    else:
        accel = (late / early) - 1.0
    direction = 1.0 if (seg[-1] - seg[0]) > 0 else (
        -1.0 if (seg[-1] - seg[0]) < 0 else 0.0)
    # accelerating -> follow; decelerating -> fade
    strength = math.tanh(accel)
    if accel < 0:
        return _clamp(-direction * math.tanh(-accel) * 0.8)
    return _clamp(direction * strength * 0.8)

