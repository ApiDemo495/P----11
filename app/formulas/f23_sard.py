"""Individual formula module: F23_SARD."""
from __future__ import annotations
import cmath
import math
import numpy as np
from ._helpers import ema, linear_slope, mean, median, pct_returns, safe_tanh, sign, std_pop
from ..config import HIST_R_ANOMALY
EPS = 1e-12

def f23_sard(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 8:
        return 0.0
    P, V = ctx.P[-(W_eff + 1):], ctx.V[-(W_eff + 1):]
    r = pct_returns(P)
    last = len(P) - 1

    def waves(up: bool) -> list[tuple[float, float]]:
        """(absorption, recency_weight) per wave."""
        out: list[tuple[float, float]] = []
        i = 0
        while i < len(r):
            in_wave = (r[i] >= 0) if up else (r[i] <= 0)
            if not in_wave:
                i += 1
                continue
            j = i
            while j + 1 < len(r):
                ok = (r[j + 1] >= 0) if up else (r[j + 1] <= 0)
                if not ok:
                    break
                j += 1
            distance = P[j + 1] - P[i] if up else P[i] - P[j + 1]
            wave_vol = sum(V[i:j + 2])          # minutes i..j+1 of the wave
            absorption = wave_vol / (abs(distance) + EPS)
            wave_age = last - (j + 1)           # minutes since wave end
            out.append((absorption, math.exp(-0.1 * wave_age)))
            i = j + 2
        return out

    def efficiency(ws: list[tuple[float, float]]) -> float:
        if not ws:
            return 0.0
        wsum = sum(w for _, w in ws)
        if wsum <= EPS:
            return 0.0
        weighted_abs = sum(a * w for a, w in ws) / wsum
        return 1.0 / (weighted_abs + EPS)

    ae_buy = efficiency(waves(up=True))
    ae_sell = efficiency(waves(up=False))
    return safe_tanh((ae_buy - ae_sell) / max(ae_buy, ae_sell) + EPS * 0)

