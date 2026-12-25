"""Individual formula module: F14_TCI."""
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

def f14_tci(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 10:
        return 0.0
    r = pct_returns(ctx.P[-(W_eff + 1):])
    if len(r) < 8:
        return 0.0
    abs_r = [abs(v) for v in r]
    med = median(abs_r)
    if med <= EPS:
        return 0.0

    sig = [(i, r[i]) for i in range(len(r)) if abs_r[i] > 1.5 * med]
    n_sig = len(sig)
    if n_sig == 0:
        return 0.0

    B = max(4, W_eff // 10)
    counts = [0] * B
    bin_returns: list[list[float]] = [[] for _ in range(B)]
    for i, rv in sig:
        b = min(B - 1, int(i / len(r) * B))
        counts[b] += 1
        bin_returns[b].append(rv)

    h_sig = 0.0
    for c in counts:
        if c > 0:
            p = c / n_sig
            h_sig -= p * math.log2(p + EPS)
    h_max = math.log2(B)
    if h_max <= EPS:
        return 0.0

    best_bin = max(range(B), key=lambda b: counts[b])
    r_conc = mean(bin_returns[best_bin])
    return clamp((h_max - h_sig) / h_max, 0.0, 1.0) * sign(r_conc)

