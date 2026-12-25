"""Individual formula module: F36_TVF."""
from __future__ import annotations
import math
EPS = 1e-12
from ._f36_44_shared import _px, _clamp, _sma, _ret, _stdev, _diffs, _z_move, _minute_series

def f36_tvf(ctx) -> float:
    """F36 TVF — multi-horizon trend agreement, normalised.

    Three horizons (short/medium/long) each vote on direction; the output
    is the *agreement-weighted* mean.  A trend that points the same way
    on all three horizons is worth far more than one that fights itself,
    and that distinction is what the F1–F35 block was missing.

    Zero only below the declared 12-bar guard. The old hard
    `len(P) < 60` floor silently killed the whole formula on tf1's
    40-bar window — the 2026-12-09 formula audit's only structural
    "DEAD" — while the legs already scale to the ACTIVE chart window
    through W (long leg = W/2 always fits inside P).
    """
    P = _px(ctx)
    if len(P) < 12:
        return 0.0
    W = max(12, min(len(P) - 1, int(getattr(ctx, "W", 60) or 60)))
    legs = (max(3, W // 8), max(6, W // 4), max(12, W // 2))
    votes: list[float] = []
    weights: list[float] = []
    for i, n in enumerate(legs):
        r = _ret(P, n)
        if r is None:
            continue
        # scale each leg by its own volatility so legs are comparable
        seg = _diffs(P[-n - 1:])
        vol = _stdev(seg)
        unit = (vol / max(P[-1], EPS))
        z = _z_move(r, unit) if unit > 0 else _z_move(r, 0.0)
        votes.append(math.tanh(z / 2.0))
        weights.append(1.0 + 0.5 * i)          # longer legs weigh more
    if not votes:
        return 0.0
    tot = sum(weights)
    mean = sum(v * w for v, w in zip(votes, weights)) / tot
    # agreement: 1 when all legs point the same way, 0 when split
    agree = abs(sum(votes)) / len(votes)
    return _clamp(mean * (0.5 + 0.5 * agree))

