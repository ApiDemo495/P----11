"""Individual formula module: F10_DVDI."""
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

def f10_dvdi(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 8:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    V = ctx.V[-(W_eff + 1):]
    last = len(P) - 1

    p_range = max(P) - min(P)
    cum_v: list[float] = []
    acc = 0.0
    for v in V:
        acc += v
        cum_v.append(acc)
    v_total = cum_v[-1] - cum_v[0]

    i_div = 0.0
    for k in range(1, len(P)):
        np_k = (P[k] - P[0]) / (p_range + EPS)
        nv_k = (cum_v[k] - cum_v[0]) / (v_total + EPS)
        div = np_k - nv_k
        r_sign = sign(P[k] - P[k - 1])
        recency = 1.0 / (1.0 + (last - k) / max(1, W_eff))
        i_div += div * r_sign * recency
    ctx.intermediates["idiv"] = i_div

    idiv_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "idiv"), HIST_IDIV)
    i_max = idiv_hist.vmax()
    i_max = max(i_max, abs(i_div), EPS)
    return safe_tanh(i_div / i_max)

