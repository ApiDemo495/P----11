"""Individual formula module: F41_FND."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f41_fnd(ctx) -> float:
    """F41 FND — who pays whom to hold this position.

    Perpetual funding is the closest thing to a free lunch in crypto:
    when funding is strongly positive, longs pay shorts, so the crowd is
    long and the carry favours the other side.  The signal is *contrarian
    on crowding, not on price* — a positive funding rate tilts the
    output negative.

    Zero (with a recorded reason) when no funding series is attached —
    the honest state on an offline tape.
    """
    f = getattr(ctx, "funding", None)
    if f is None:
        return 0.0
    try:
        vals = list(f)[-8:]
    except TypeError:
        return 0.0
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    # 0.01 % per 8h is a typical neutral rate; 0.1 % is extreme crowding
    return _clamp(-math.tanh(m / 0.0005))

