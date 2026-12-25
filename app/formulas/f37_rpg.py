"""Individual formula module: F37_RPG."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f37_rpg(ctx) -> float:
    """F37 RPG — how much of the current move is already spent.

    Enters LATE when the impulse is nearly exhausted.  Compares the move
    over the recent third of the window against the move over the whole
    window: if the recent leg is most of the total, the trend is
    exhausted and the formula points the other way (mean reversion at the
    end of a run); if it is early, the trend has room and it agrees.
    """
    P = _px(ctx)
    if len(P) < 24:
        return 0.0
    W = max(12, min(len(P) - 1, int(getattr(ctx, "W", 60) or 60)))
    full = _ret(P, min(W, len(P) - 1))
    third = max(2, W // 3)
    recent = _ret(P, min(third, len(P) - 1))
    if full is None or recent is None:
        return 0.0
    seg = _diffs(P[-(min(W, len(P) - 1)):])
    vol = _stdev(seg) / max(P[-1], EPS)
    zf = _z_move(full, vol)
    zr = _z_move(recent, vol)
    if abs(zf) < 1e-9:
        return 0.0
    spent = zr / zf                     # 1 = all of it was recent, 0 = early
    spent = max(-2.0, min(2.0, spent))
    # early (spent<0.5) -> agree with direction; late (>1) -> fade it
    tilt = math.tanh(zf / 2.0) * (0.5 - 0.5 * spent)
    return _clamp(tilt)

