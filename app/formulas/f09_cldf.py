"""Individual formula module: F09_CLDF."""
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

def f09_cldf(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 12:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    n = len(r)
    r_mean = mean(r)
    denom = sum((v - r_mean) ** 2 for v in r)
    if denom < 1e-30:
        return 0.0

    l_max = max(1, n // 3)
    l_max = min(l_max, n - 2)
    acf: list[float] = []
    for k in range(1, l_max + 1):
        num = 0.0
        for i in range(0, n - k):
            num += (r[i] - r_mean) * (r[i + k] - r_mean)
        acf.append(num / denom)

    if not acf:
        return 0.0
    rho1 = acf[0]
    threshold = 0.5 * abs(rho1)
    tau_half = l_max
    if abs(rho1) > EPS:
        for idx, val in enumerate(acf, start=1):
            if abs(val) < threshold:
                tau_half = idx
                break
    ctx.intermediates["tau"] = float(tau_half)

    tau_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "tau"), HIST_TAU)
    if len(tau_hist) < 5:
        return 0.0
    tau_base = tau_hist.median()
    if tau_base <= 0:
        return 0.0
    return safe_tanh((tau_half - tau_base) / tau_base * sign(rho1))

