"""Individual formula module: F06_SSBD."""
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

def f06_ssbd(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 20:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    M = 5
    seg_len = len(r) // M
    if seg_len < 3:
        return 0.0

    whole = [mean(r), std_pop(r), skewness(r),
             sum(1 for v in r if v > 0) / len(r)]

    fingerprints: list[list[float]] = []
    for m in range(M):
        seg = r[m * seg_len:(m + 1) * seg_len] if m < M - 1 else r[m * seg_len:]
        if len(seg) < 3:
            seg = r[-max(3, len(r) // M):]
        fingerprints.append([
            mean(seg),
            std_pop(seg),
            skewness(seg),
            sum(1 for v in seg if v > 0) / len(seg),
        ])

    devs: list[list[float]] = []
    for fp in fingerprints:
        normed = []
        for k in range(4):
            base = whole[k] if abs(whole[k]) > EPS else EPS
            normed.append(clamp(fp[k] / base, -50.0, 50.0))
        devs.append(normed)

    dists = [math.sqrt(sum((v - 1.0) ** 2 for v in d)) for d in devs]
    ss_current = 1.0 / (1.0 + mean(dists))
    ctx.intermediates["ss"] = ss_current

    ss_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "ss"), HIST_SS)
    if len(ss_hist) < 2:
        return 0.0
    ss_baseline = ss_hist.mean()
    sigma_ss = ss_hist.std()
    if sigma_ss < 1e-9:
        sigma_ss = 1e-9

    # most anomalous segment
    m_star = max(range(M), key=lambda i: dists[i])
    d_break = sign(fingerprints[m_star][0])

    return safe_tanh((ss_baseline - ss_current) / sigma_ss * d_break)

