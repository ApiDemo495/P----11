"""Individual formula module: F18_CCMDR."""
from __future__ import annotations
import numpy as np
import math
from ._helpers import (
    abs_changes,
    clamp,
    ema,
    linear_slope,
    mean,
    median,
    pct_returns,
    safe_tanh,
    sign,
    std_pop,
)
from ..config import HIST_SA, HIST_STD_R
EPS = 1e-12
from ..regime import classify_regime  # noqa: F401  (re-export)

def current_streak(ctx) -> tuple[int, int, float]:
    """Return (streak_sign, N, lambda_current) for the live directional streak.

    Shared by the formula itself and by the engine, which commits streak
    outcomes to the auto-learning history strictly once per GRC.
    """
    W_eff = ctx.W_eff
    if W_eff < 8:
        return 0, 0, 0.0
    # STREAK LOOKBACK (guide §3.2): the streak was cut at the window edge,
    # so a run longer than W_eff reported N = W_eff and a run just outside
    # the window reported N = 0 → F18 froze at 0.00. Search the trailing
    # 30 bars instead (a documented, bounded lookback).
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
    return streak_sign, N, -slope            # c_i = A * exp(-lam * i) + B


def f18_ccmdr(ctx) -> float:
    streak_sign, N, lam_current = current_streak(ctx)
    if N < 3:
        return 0.0
    lam_critical = ctx.hist.lambda_critical(ctx.symbol, N)
    if lam_critical is None:
        lam_critical = 0.15                  # early-session default per spec
    return safe_tanh((lam_current - lam_critical) / (abs(lam_critical) + EPS))

