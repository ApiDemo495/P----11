"""Individual formula module: F03_PEM."""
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

def f03_pem(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 10:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    t_last = len(P) - 1

    def runs(up: bool) -> list[float]:
        out: list[float] = []
        i = 0
        while i < len(r):
            in_run = (r[i] >= 0) if up else (r[i] <= 0)
            if not in_run:
                i += 1
                continue
            j = i
            while j + 1 < len(r):
                ok = (r[j + 1] >= 0) if up else (r[j + 1] <= 0)
                if not ok:
                    break
                j += 1
            # run covers returns i..j, price points i..j+1
            p_start = P[i]
            distance = (P[j + 1] - P[i]) if up else (P[i] - P[j + 1])
            energy = sum(v * v for v in r[i:j + 1])
            eff = distance / (energy * p_start + EPS)
            weight = math.exp(-0.1 * (t_last - (j + 1)))
            out.append((eff, weight))
            i = j + 2
        return out

    def weighted(effs: list[tuple[float, float]]) -> float:
        if not effs:
            return 0.0
        wsum = sum(w for _, w in effs)
        if wsum <= EPS:
            return 0.0
        return sum(e * w for e, w in effs) / wsum

    eta_up = weighted(runs(up=True))
    eta_down = weighted(runs(up=False))
    direction = sign(P[-1] - P[0])
    return safe_tanh((eta_up - eta_down) * direction)

