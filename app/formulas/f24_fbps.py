"""Individual formula module: F24_FBPS."""
from __future__ import annotations

import math

from ._helpers import (
    mean,
    safe_tanh,
)

EPS = 1e-12

def fractal_boundary_levels(ctx) -> tuple[list[float], list[float]]:
    """Levels with exceptionally rough (low-Hölder) price behavior.

    Returns (boundaries_below, boundaries_above) relative to P(t), sorted by
    proximity.  Shared with Formula 29 (Dynamic Level Placement).
    """
    W_eff = ctx.W_eff
    if W_eff < 10:
        return [], []
    P = ctx.P[-(W_eff + 1):]
    p_min, p_max = min(P), max(P)
    if p_max <= p_min:
        return [], []
    grid_n = 100
    spacing = (p_max - p_min) / (grid_n - 1)
    levels = [p_min + k * spacing for k in range(grid_n)]

    # local Hölder exponent per level (delta = 2,3,5; delta=1 is singular)
    # Pre-bucket visits in O(N) instead of scanning P 100× per call.
    inv_sp = 1.0 / spacing
    buckets: list[list[int]] = [[] for _ in range(grid_n)]
    for i, p in enumerate(P):
        k = int((p - p_min) * inv_sp + 0.5)
        if 0 <= k < grid_n:
            buckets[k].append(i)
    h_values: list[float] = []
    for k in range(grid_n):
        visits = buckets[k]
        hs: list[float] = []
        for v in visits:
            acc = []
            for delta in (2, 3, 5):
                if v + delta >= len(P):
                    continue
                d = abs(P[v + delta] - P[v])
                if d < 1e-18:
                    continue
                acc.append(math.log(d) / math.log(delta))
            if acc:
                hs.append(mean(acc))
        h_values.append(mean(hs) if hs else float("nan"))

    valid = [(lv, hv) for lv, hv in zip(levels, h_values) if not math.isnan(hv)]
    if len(valid) < 10:
        return [], []
    hs_sorted = sorted(hv for _, hv in valid)
    p20 = hs_sorted[max(0, int(0.2 * (len(hs_sorted) - 1)))]
    boundary_levels = [lv for lv, hv in valid if hv < p20]

    price = P[-1]
    below = sorted((lv for lv in boundary_levels if lv < price),
                   key=lambda x: price - x)
    above = sorted((lv for lv in boundary_levels if lv > price),
                   key=lambda x: x - price)
    return below, above


def f24_fbps(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 10:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    changes = [P[i] - P[i - 1] for i in range(1, len(P))]
    atr = mean([abs(c) for c in changes]) if changes else 0.0
    if atr <= EPS:
        return 0.0

    price = P[-1]
    below, above = fractal_boundary_levels(ctx)
    p_min, p_max = min(P), max(P)
    # natural fallbacks: window extremes act as outermost boundaries
    d_upper = ((above[0] - price) / atr) if above else max(0.0, (p_max - price) / atr)
    d_lower = ((price - below[0]) / atr) if below else max(0.0, (price - p_min) / atr)
    if not above:
        d_upper = d_upper if d_upper > 0 else 1.0
    if not below:
        d_lower = d_lower if d_lower > 0 else 1.0

    return safe_tanh((d_upper - d_lower) / (d_upper + d_lower + EPS))

