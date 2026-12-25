"""Individual formula module: F22_BAPR."""
from __future__ import annotations
import cmath
import math
import numpy as np
from ._helpers import ema, linear_slope, mean, median, pct_returns, safe_tanh, sign, std_pop
from ..config import HIST_R_ANOMALY
EPS = 1e-12

def f22_bapr(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 10:
        return 0.0
    P, V = ctx.P[-(W_eff + 1):], ctx.V[-(W_eff + 1):]
    O, H, L = (x[-(W_eff + 1):] for x in ctx.candles())
    n = len(P)
    ema_v = ema(V, 20)
    last = n - 1

    phi_bid = 0.0
    phi_ask = 0.0
    for i in range(n):
        rng = H[i] - L[i]
        price_position = (P[i] - L[i]) / (rng + EPS)
        vol_intensity = V[i] / ema_v[i] if ema_v[i] > EPS else 0.0
        recency = math.exp(-0.03 * (last - i))

        close_open = P[i] - O[i]
        bid_c = (
            price_position * vol_intensity
            * (1.0 + max(0.0, close_open) / (rng + EPS))
        )
        ask_c = (
            (1.0 - price_position) * vol_intensity
            * (1.0 + max(0.0, -close_open) / (rng + EPS))
        )
        phi_bid += bid_c * recency
        phi_ask += ask_c * recency

    return safe_tanh((phi_bid - phi_ask) / (phi_bid + phi_ask + EPS))

