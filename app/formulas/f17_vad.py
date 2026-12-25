"""Individual formula module: F17_VAD."""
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

def f17_vad(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 22:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    V = ctx.V[-(W_eff + 1):]
    d_p = [P[i] - P[i - 1] for i in range(1, len(P))]
    d_v = [V[i] - V[i - 1] for i in range(1, len(V))]

    v_p = ema(d_p, 10)
    a_p = ema([v_p[i] - v_p[i - 1] for i in range(1, len(v_p))], 10)
    v_v = ema(d_v, 10)
    a_v = ema([v_v[i] - v_v[i - 1] for i in range(1, len(v_v))], 10)
    if not a_p or not a_v:
        return 0.0

    v_p_now = v_p[-1]
    a_p_now = a_p[-1]
    a_v_now = a_v[-1]
    return safe_tanh(
        (a_v_now - a_p_now) / (abs(a_v_now) + abs(a_p_now) + EPS) * sign(v_p_now)
    )

