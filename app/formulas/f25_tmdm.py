"""Individual formula module: F25_TMDM."""
from __future__ import annotations
import cmath
import math
import numpy as np
from ._helpers import ema, linear_slope, mean, median, pct_returns, safe_tanh, sign, std_pop
from ..config import HIST_R_ANOMALY
EPS = 1e-12

def f25_tmdm(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 12:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    q_count = max(1, W_eff // 3)

    momenta: list[float] = []
    for q in range(q_count):
        start = q
        end = start + 3
        if end >= len(P):
            break
        seg_r = r[start:end]                  # 3 returns inside the sub-window
        sigma_local = std_pop(seg_r)
        if sigma_local < EPS:
            sigma_local = EPS
        momentum_q = (P[end] - P[start]) / (3.0 * sigma_local)
        momenta.append(momentum_q)

    Q = len(momenta)
    if Q < 3:
        return 0.0

    xs = [float(q + 1) for q in range(Q)]
    b = linear_slope(xs, momenta)
    a = mean(momenta) - b * mean(xs)
    horizon_steps = ctx.W // 3
    mu_projected = a + b * (Q + horizon_steps)

    fit = [a + b * x for x in xs]
    resid = [momenta[i] - fit[i] for i in range(Q)]
    sigma_momentum = std_pop(resid)
    if sigma_momentum < EPS:
        if abs(mu_projected) < EPS:
            return 0.0
        # perfectly linear momentum trend: saturate with the projected sign
        return safe_tanh(math.copysign(50.0, mu_projected))
    return safe_tanh(mu_projected / sigma_momentum)

