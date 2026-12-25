"""Individual formula module: F13_DIQ."""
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

def f13_diq(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 8:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    V = ctx.V[-(W_eff + 1):]
    r = pct_returns(P)
    n = len(r)

    half = W_eff // 2
    dir_ = sign(P[-1] - P[-1 - min(half, len(P) - 1)])
    if dir_ == 0:
        return 0.0

    mass = 0.0
    vel_num = 0.0
    vel_den = 0.0
    counter = 0.0
    # i = minutes ago, most recent return at i = 0
    for i in range(n):
        idx = n - 1 - i
        decay = math.exp(-0.05 * i)
        v = V[idx + 1] if idx + 1 < len(V) else V[idx]
        rv = r[idx]
        s = sign(rv)
        if s == dir_:
            mass += v * decay
            vel_num += abs(rv) * decay
            vel_den += decay
        else:
            counter += v * abs(rv) * decay

    v_dir = dir_ * (vel_num / vel_den) if vel_den > EPS else 0.0
    counter += EPS
    return safe_tanh(mass * v_dir / counter)

