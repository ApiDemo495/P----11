"""Individual formula module: F39_CTX."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f39_ctx(ctx) -> float:
    """F39 CTX — is this window worth trading at all?

    THE central defect this project found: the target projection is
    often SMALLER than the round trip, so a "win" cannot pay for itself.
    This formula makes that condition observable: it returns the signed
    edge-to-cost ratio, clamped — positive when the recent move is large
    relative to the app's own measured round trip, strongly negative when
    the window is pure noise around the cost line.

    It is intentionally capable of returning ~0 for a live window: zero
    here means "cost eats the move", which the trace layer records as a
    real reason rather than a data gap.
    """
    P = _px(ctx)
    if len(P) < 12:
        return 0.0
    w = max(6, min(len(P) - 1, int(getattr(ctx, "W", 60) or 60)))
    r = _ret(P, w)
    if r is None:
        return 0.0
    # The edge actually on offer is the realised move; the question is
    # whether it clears the round trip.  (Using *expected* vol here was a
    # bug: a clean trend has ZERO diff-variance, so the ratio collapsed to
    # zero exactly when the move was largest, inverting the sign.)
    move_bps = abs(r) * 1e4
    try:                                    # the app's own friction table
        from ..hold_policy import round_trip_bps as _rtb
        rt = float(_rtb(getattr(ctx, "symbol", "BTC") or "BTC"))
    except Exception:
        rt = 30.0
    if not (rt > 0):
        rt = 30.0
    ratio = move_bps / rt
    sgn = 1.0 if r > 0 else (-1.0 if r < 0 else 0.0)
    pay = math.tanh(math.log(max(ratio, 1e-6)))     # 0 at ratio=1, +1 at 7x
    return _clamp(sgn * pay)

