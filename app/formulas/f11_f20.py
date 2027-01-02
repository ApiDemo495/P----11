"""Compatibility re-export shim — surviving F20 DRHE + shared current_streak helper."""
from __future__ import annotations

import math

from ..regime import classify_regime
from ._helpers import linear_slope, pct_returns, safe_tanh, sign
from .f20_drhe import _weibull_k_mle, f20_drhe

EPS = 1e-12


def current_streak(ctx) -> tuple[int, int, float]:
    """Return (streak_sign, N, lambda_current) for the live directional streak."""
    W_eff = ctx.W_eff
    if W_eff < 8:
        return 0, 0, 0.0
    span = min(max(W_eff, 8), 30)
    r = pct_returns(ctx.P[-(span + 1):])
    if not r:
        return 0, 0, 0.0
    streak_sign = sign(r[-1])
    if streak_sign == 0:
        return 0, 0, 0.0
    magnitudes: list[float] = []
    for v in reversed(r):
        if sign(v) != streak_sign:
            break
        magnitudes.append(abs(v))
    magnitudes.reverse()
    N = len(magnitudes)
    if N < 3:
        return streak_sign, N, 0.0
    b_est = min(magnitudes) * 0.5
    xs = [float(i) for i in range(1, N + 1)]
    ys = [math.log(max(c - b_est, 1e-12)) for c in magnitudes]
    slope = linear_slope(xs, ys)
    return streak_sign, N, -slope


__all__ = [
    "EPS",
    "_weibull_k_mle",
    "annotations",
    "classify_regime",
    "current_streak",
    "f20_drhe",
    "pct_returns",
    "safe_tanh",
    "sign",
]
