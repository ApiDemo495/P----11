"""Individual formula module: F15_ARSI."""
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

def f15_arsi(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 12:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    changes = abs_changes(P)
    atr = mean([abs(c) for c in changes])
    if atr <= EPS:
        return 0.0
    n = len(P)
    last = n - 1
    threshold = 0.5 * atr

    local_max = [i for i in range(1, n - 1) if P[i] > P[i - 1] and P[i] > P[i + 1]]
    local_min = [i for i in range(1, n - 1) if P[i] < P[i - 1] and P[i] < P[i + 1]]

    drops: list[tuple[float, float]] = []   # (speed, recency_weight)
    for mx in local_max:
        nxt = next((m for m in local_min if m > mx), None)
        if nxt is None:
            continue
        drop_size = P[mx] - P[nxt]
        if drop_size <= threshold:
            continue
        target = P[nxt] + 0.5 * drop_size
        recovery_time = None
        for k in range(nxt + 1, n):
            if P[k] >= target:
                recovery_time = k - nxt
                break
        if recovery_time is None:
            recovery_time = max(1, last - nxt)      # penalize: remaining minutes
        speed = 0.5 * drop_size / (recovery_time + 1)
        drops.append((speed, math.exp(-0.1 * (last - nxt))))

    gains: list[tuple[float, float]] = []
    for mn in local_min:
        nxt = next((m for m in local_max if m > mn), None)
        if nxt is None:
            continue
        gain_size = P[nxt] - P[mn]
        if gain_size <= threshold:
            continue
        target = P[nxt] - 0.5 * gain_size
        giveback_time = None
        for k in range(nxt + 1, n):
            if P[k] <= target:
                giveback_time = k - nxt
                break
        if giveback_time is None:
            giveback_time = max(1, last - nxt)
        speed = 0.5 * gain_size / (giveback_time + 1)
        gains.append((speed, math.exp(-0.1 * (last - nxt))))

    def wavg(items: list[tuple[float, float]]) -> float:
        if not items:
            return 0.0
        wsum = sum(w for _, w in items)
        if wsum <= EPS:
            return 0.0
        return sum(s * w for s, w in items) / wsum

    r_drop = wavg(drops)
    r_gain = wavg(gains)
    return safe_tanh((r_drop - r_gain) / (r_drop + r_gain + EPS))

