"""Individual formula module: F11_MSRC."""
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

def f11_msrc(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 14:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    granularities = [1, 2, 5, 8, 13]
    mu: dict[int, float] = {}
    for g in granularities:
        if g >= len(P):
            return 0.0
        rs = [(P[i] - P[i - g]) / P[i - g] for i in range(g, len(P))
              if abs(P[i - g]) > EPS]
        if not rs:
            return 0.0
        mu[g] = mean(rs)

    total = 0.0
    pairs = 0
    for a_i in range(len(granularities)):
        for b_i in range(a_i + 1, len(granularities)):
            ma = mu[granularities[a_i]]
            mb = mu[granularities[b_i]]
            lo = min(abs(ma), abs(mb))
            hi = max(abs(ma), abs(mb))
            total += sign(ma) * sign(mb) * (lo / (hi + EPS))
            pairs += 1
    if pairs == 0:
        return 0.0
    return clamp(total / pairs, -1.0, 1.0)

