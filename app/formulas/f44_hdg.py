"""Individual formula module: F44_HDG."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f44_hdg(ctx) -> float:
    """F44 HDG — how long does the current state usually last?

    Measures how quickly the tape is changing character (sign flips of
    the per-bar move, normalised).  A choppy tape needs short holds; a
    persistent one supports a long hold.  The output is the *persistence*
    in [-1, +1]: +1 = strongly trending (hold), -1 = chop (exit fast).

    This is the direct answer to the app's core defect — it forces a
    holding period decision instead of flipping every window.
    """
    P = _px(ctx)
    if len(P) < 20:
        return 0.0
    n = max(15, min(len(P) - 1, int(getattr(ctx, "W", 60) or 60) * 2))
    d = _diffs(P[-(n + 1):])
    d = [x for x in d if abs(x) > 1e-12]
    if len(d) < 10:
        return 0.0
    flips = sum(1 for i in range(len(d) - 1)
                if (d[i] > 0) != (d[i + 1] > 0))
    flip_rate = flips / (len(d) - 1)       # 0.5 = coin, 0 = one-way
    # persistence: 1 - 2*flip_rate  ->  +1 one-way, 0 coin, -1 alternating
    pers = 1.0 - 2.0 * flip_rate
    # efficiency: net move vs total path travelled
    net = abs(P[-1] - P[-(n + 1)])
    path = sum(abs(x) for x in d)
    eff = (net / path) if path > 1e-12 else 0.0
    return _clamp(0.5 * pers + 0.5 * math.tanh((eff - 0.2) * 2.0))

