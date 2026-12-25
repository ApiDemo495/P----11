"""Individual formula module: F16_ISA."""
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

def f16_isa(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 16:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    last = len(P) - 1
    r = pct_returns(P)
    recent_start = max(11, last - max(1, W_eff // 4))

    sa = 0.0
    surprise_sum = 0.0
    for k in range(recent_start, last + 1):
        mu_local = (P[k - 1] - P[k - 4]) / 3.0
        p_pred = P[k - 1] + mu_local
        # last 10 returns ENDING at k-1 (known at prediction time): r[j] is the
        # change P[j] -> P[j+1], so the latest usable index is k-2
        window_r = r[max(0, k - 11):k - 1]
        if len(window_r) < 3:
            continue
        sigma_local = std_pop(window_r) * P[k - 1]
        sigma_local = max(sigma_local, EPS)
        surprise = (P[k] - p_pred) ** 2 / (sigma_local ** 2)
        sa += surprise * math.exp(-0.1 * (last - k))
        surprise_sum += P[k] - p_pred
    ctx.intermediates["sa"] = sa

    sa_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "sa"), HIST_SA)
    sa_max = max(sa_hist.vmax(), sa, EPS)
    d_surprise = sign(surprise_sum)
    if d_surprise == 0:
        return 0.0
    return safe_tanh(sa / sa_max * d_surprise)

