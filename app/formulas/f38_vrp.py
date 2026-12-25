"""Individual formula module: F38_VRP."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f38_vrp(ctx) -> float:
    """F38 VRP — are we being paid to carry risk right now?

    Compares realised volatility over a short window with a longer
    baseline.  Cheap vol (short << long) is when trend-following earns
    its keep; expensive vol means stand down.  The output scales a
    *long* bias when vol is cheap and turns defensive when it is rich —
    it is a sizing signal, not a direction call, so its sign is the
    sign of the current drift weighted by the vol ratio.
    """
    P = _px(ctx)
    if len(P) < 40:
        return 0.0
    W = max(30, min(len(P) - 1, int(getattr(ctx, "W", 60) or 60)))
    short_n = max(5, W // 4)
    long_n = max(20, W)
    s = _stdev(_diffs(P[-short_n - 1:]))
    l = _stdev(_diffs(P[-long_n - 1:]))
    if l <= 1e-12:
        # no volatility at all: the tape is a straight line, so carry is
        # free and the only thing to do is follow it
        drift = _ret(P, min(short_n * 2, len(P) - 1)) or 0.0
        return _clamp(1.0 if drift > 0 else (-1.0 if drift < 0 else 0.0))
    ratio = s / l
    # ratio < 1 -> calm; > 1 -> stressed. Map to [-1, +1] around 1.
    calm = math.tanh((1.0 - ratio) * 2.0)
    drift = _ret(P, min(short_n * 2, len(P) - 1)) or 0.0
    direction = 1.0 if drift > 0 else (-1.0 if drift < 0 else 0.0)
    return _clamp(calm * direction * 0.7 + calm * 0.3)

