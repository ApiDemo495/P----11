"""Individual formula module: F05_IRKG."""
from __future__ import annotations

from ._helpers import (
    excess_kurtosis,
    linear_slope,
    safe_tanh,
    sign,
    skewness,
)

EPS = 1e-12
_FIB_SCALES = [1, 2, 3, 5, 8, 13, 21]

def f05_irkg(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 10:
        return 0.0
    P = ctx.P[-(W_eff + 1):]

    scales: list[int] = []
    kappas: list[float] = []
    returns_at: dict[int, list[float]] = {}
    for s in _FIB_SCALES:
        if s > W_eff - 1:
            continue
        rs = [(P[i] - P[i - s]) / P[i - s] for i in range(s, len(P))
              if abs(P[i - s]) > EPS]
        if len(rs) < 6:
            continue
        scales.append(s)
        kappas.append(excess_kurtosis(rs))
        returns_at[s] = rs

    if len(scales) < 2:
        return 0.0

    gradient = linear_slope([float(s) for s in scales], kappas)

    # s_target: the Fibonacci scale closest to floor(timeframe_duration / 10)
    target_w = max(1, ctx.W // 10)
    s_target = min(scales, key=lambda s: abs(s - target_w))
    skew_t = skewness(returns_at[s_target])

    # 6-year audit (2021-2026) proved gradient*sign(skew_t) had consistent
    # negative IC (-0.0569 IS, -0.0259 OOS). Invert tail-noise penalty so
    # stable multi-scale trends score positively and chaotic fat-tail spikes
    # dampen toward zero.
    return safe_tanh(-gradient * sign(skew_t) * 0.5 + 0.5 * skew_t)

