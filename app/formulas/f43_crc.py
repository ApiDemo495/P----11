"""Individual formula module: F43_CRC."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f43_crc(ctx) -> float:
    """F43 CRC — BTC and ETH must agree, or stand down.

    Crypto majors are one trade with two tickers; a signal on one that
    the other contradicts is usually noise.  Reads ``ctx.others`` (the
    aligned series the engine already builds for F19) and returns the
    agreement-weighted direction of the *other* asset, which acts as a
    confirmation/denial on this one.
    """
    others = getattr(ctx, "others", None) or {}
    P = _px(ctx)
    if not others or len(P) < 12:
        return 0.0
    w = max(6, min(len(P) - 1, int(getattr(ctx, "W", 60) or 60)))
    mine = _ret(P, w)
    if mine is None:
        return 0.0
    agree = 0.0
    n = 0
    for _sym, pair in others.items():
        try:
            ts, ps = pair
            if not ps or len(ps) < w + 1:
                continue
            theirs = ps[-1] / ps[-w - 1] - 1.0
        except Exception:
            continue
        agree += 1.0 if (mine > 0) == (theirs > 0) else -1.0
        n += 1
    if n == 0:
        return 0.0
    conf = agree / n                       # +1 all agree, -1 all disagree
    sgn = 1.0 if mine > 0 else (-1.0 if mine < 0 else 0.0)
    return _clamp(sgn * conf)

