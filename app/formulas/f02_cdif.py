"""Individual formula module: F02_CDIF."""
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

def f02_cdif(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 16:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)                       # length W_eff
    n = len(r)

    # Cumulative displacement series
    cd: list[float] = []
    acc = 0.0
    for v in r:
        acc += v
        cd.append(acc)

    diffs = [cd[k] - cd[k - 1] for k in range(1, len(cd))]     # == r[1:]
    threshold = 0.3 * std_pop(diffs)

    # inversion at k (index into cd): sign of increments flips and magnitude > threshold
    inversions: list[int] = [0] * len(cd)                      # 1 at inversion points
    for k in range(2, len(cd)):
        d_now = cd[k] - cd[k - 1]
        d_prev = cd[k - 1] - cd[k - 2]
        if sign(d_now) != sign(d_prev) and abs(d_now) > threshold:
            inversions[k] = 1

    # per-quarter buckets across the entire window
    q = max(1, n // 4)
    quarters = [
        sum(inversions[0:q]),
        sum(inversions[q:2 * q]),
        sum(inversions[2 * q:3 * q]),
        sum(inversions[3 * q:]),
    ]
    i_recent = quarters[3]
    ctx.intermediates["irecent"] = float(i_recent)
    i_baseline = (quarters[0] + quarters[1] + quarters[2]) / 3.0
    sigma_i = std_pop([float(x) for x in quarters])
    if sigma_i < 1e-9:
        sigma_i = 1.0

    # Inversion momentum direction
    cd_t = cd[-1]
    i_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "irecent"), HIST_IRECENT_MAX)
    i_max = i_hist.vmax()
    phi = sign(cd_t) * (1.0 - i_recent / (i_max + 1.0))

    return safe_tanh((i_recent - i_baseline) / sigma_i * phi)

