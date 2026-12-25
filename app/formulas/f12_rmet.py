"""Individual formula module: F12_RMET."""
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

def f12_rmet(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 8:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    V = ctx.V[-(W_eff + 1):]
    W = ctx.W  # base_alpha uses the timeframe duration per spec
    base_alpha = 2.0 / (W + 1)

    # E(0): VWAP of the first W minutes of data (clamped to available samples)
    first = P[:min(len(P), W)]
    first_v = V[:len(first)]
    v_sum = sum(first_v)
    e_prev = (sum(p * v for p, v in zip(first, first_v)) / v_sum) if v_sum > EPS else first[0]

    equilibria: list[float] = [e_prev]
    for i in range(1, len(P)):
        dev = P[i] - e_prev
        # rolling average volume per minute over the window ending at i
        start = max(0, i - W + 1)
        seg_v = V[start:i + 1]
        avg_vol = mean(seg_v)
        v_up = V[i] if P[i] > P[i - 1] else 0.0
        v_dn = V[i] if P[i] < P[i - 1] else 0.0
        r_up = (v_up / avg_vol) if avg_vol > EPS else 0.0
        r_dn = (v_dn / avg_vol) if avg_vol > EPS else 0.0
        a_up = clamp(base_alpha * (1 + r_up), 0.0, 1.0)   # numeric guard (alpha <= 1)
        a_dn = clamp(base_alpha * (1 + r_dn), 0.0, 1.0)
        e_new = e_prev + a_up * max(0.0, dev) + a_dn * min(0.0, dev)
        equilibria.append(e_new)
        e_prev = e_new

    e_now = equilibria[-1]

    # asymmetric bands over the last W minutes
    pts = list(zip(P[-W:], equilibria[-W:]))
    above = [(p - e) ** 2 for p, e in pts if p > e]
    below = [(p - e) ** 2 for p, e in pts if p < e]
    sigma_above = math.sqrt(mean(above)) if above else 0.0
    sigma_below = math.sqrt(mean(below)) if below else 0.0
    u_band = e_now + 2 * sigma_above
    l_band = e_now - 2 * sigma_below

    return safe_tanh((P[-1] - e_now) / (u_band - l_band + EPS))

