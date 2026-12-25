"""Individual formula module: F08_RTDI."""
from __future__ import annotations
import collections
import math
import numpy as np
from ._helpers import (
    abs_changes,
    clamp,
    excess_kurtosis,
    linear_slope,
    mean,
    pct_returns,
    safe_tanh,
    sign,
    skewness,
    std_pop,
)
from ..config import (
    HIST_CWP,
    HIST_GAMMA_MAX,
    HIST_IDIV,
    HIST_IRECENT_MAX,
    HIST_SS,
    HIST_TAU,
)
EPS = 1e-12
_FIB_SCALES = [1, 2, 3, 5, 8, 13, 21]

def f08_rtdi(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 5:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    V = ctx.V[-(W_eff + 1):]

    pv = sum(p * v for p, v in zip(P, V))
    vv = sum(V)
    if abs(vv) < EPS:
        vwap = mean(P)
    else:
        vwap = pv / vv

    # Tick density = traded volume per minute, NOT a "did the price move"
    # flag.  On the app's native 1-minute tape ~99% of consecutive bars are
    # distinct, so a changed/unchanged flag carries no information and the
    # old formulation was pinned at ~0.000 (Pillar-3 audit, 2026-11-17:
    # sd 0.006 on 1h bars, 0.011 on 1m - structurally unable to vote).
    # Volume is what actually differs minute to minute, and it is the
    # quantity "tick density" names.
    above_mass = below_mass = 0.0
    above_n = below_n = 0
    for i in range(1, len(P)):
        vi = abs(V[i]) if i < len(V) else 0.0
        if P[i] > vwap:
            above_mass += vi
            above_n += 1
        elif P[i] < vwap:
            below_mass += vi
            below_n += 1

    if not above_n or not below_n:
        return 0.0
    rho_above = above_mass / above_n          # mean volume spent above VWAP
    rho_below = below_mass / below_n          # mean volume spent below VWAP
    denom = rho_above + rho_below
    if denom < EPS:
        return 0.0
    return safe_tanh(2.0 * (rho_above - rho_below) / denom)

