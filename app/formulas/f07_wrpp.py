"""Individual formula module: F07_WRPP."""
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

def f07_wrpp(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 8:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    delta = max(3, W_eff // 8)

    def cwp(end_idx: int) -> float:
        if end_idx < 0 or end_idx >= len(r):
            return 0.0
        s = sign(r[end_idx])
        if s == 0:
            return 0.0
        # walk backwards while the sign persists
        L = 0
        i = end_idx
        while i >= 0 and sign(r[i]) == s:
            L += 1
            i -= 1
        if L == 0:
            return 0.0
        acc = 0.0
        for k in range(L):
            val = abs(r[end_idx - k])
            weight = (L - k) / L          # most recent minute gets weight 1.0
            acc += val * weight
        return s * acc

    cur = cwp(len(r) - 1)
    prev = cwp(len(r) - 1 - delta) if len(r) - 1 - delta >= 0 else 0.0
    ctx.intermediates["cwp"] = cur

    sigma_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "cwp"), HIST_CWP)
    if len(sigma_hist) < 5:
        return 0.0
    sigma = sigma_hist.std()
    if sigma < 1e-12:
        return 0.0
    return safe_tanh((cur - prev) / sigma)

