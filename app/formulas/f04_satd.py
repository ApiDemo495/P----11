"""Individual formula module: F04_SATD."""
from __future__ import annotations

from ._helpers import (
    abs_changes,
    safe_tanh,
    std_pop,
)

EPS = 1e-12
_FIB_SCALES = [1, 2, 3, 5, 8, 13, 21]

def f04_satd(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 5:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    changes = abs_changes(P)                          # r_abs per minute
    atr = sum(abs(c) for c in changes) / len(changes)  # ATR_custom
    mu = (P[-1] - P[0]) / W_eff
    sigma = std_pop(changes)
    eps2 = max(sigma / (10.0 * W_eff), 1e-15)

    bull_target = P[-1] + atr
    bear_target = P[-1] - atr

    e_bull = abs(bull_target - P[-1]) / max(mu, eps2)
    e_bear = abs(bear_target - P[-1]) / max(-mu, eps2)

    return safe_tanh((e_bear - e_bull) / (e_bear + e_bull + EPS))

