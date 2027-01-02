"""Compatibility re-export shim — surviving formulas + shared fractal_boundary_levels."""
from __future__ import annotations

import math

from ._helpers import mean
from .f27_vcdp import analyze_vol_clusters, f27_vcdp
from .f30_pcv import f30_pcv
from .f31_clre import (
    _ar_fit,
    _ar_iterate,
    _perm_rank,
    _perm_unrank,
    _retro_pair,
    clre_anomaly,
    f31_clre,
    factorial,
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



__all__ = [
    "EPS",
    "_ar_fit",
    "_ar_iterate",
    "_perm_rank",
    "_perm_unrank",
    "_retro_pair",
    "analyze_vol_clusters",
    "annotations",
    "clre_anomaly",
    "f27_vcdp",
    "f30_pcv",
    "f31_clre",
    "factorial",
    "fractal_boundary_levels",
]
