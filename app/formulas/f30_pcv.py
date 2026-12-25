"""Individual formula module: F30_PCV."""
from __future__ import annotations
import cmath
import math
import numpy as np
from ._helpers import ema, linear_slope, mean, median, pct_returns, safe_tanh, sign, std_pop
from ..config import HIST_R_ANOMALY
EPS = 1e-12

def f30_pcv(prices: list[float], cci: float, m: int = 4) -> dict:
    if len(prices) < m + 2:
        return {"pcv": 0.0, "direction": 0.0, "agreement": 1.0,
                "conflict": False}
    # ordinal patterns of order m: pattern[i] = rank of i-th element
    freq = [0] * 24
    total = 0
    for s in range(0, len(prices) - m + 1):
        window = prices[s:s + m]
        order = sorted(range(m), key=lambda i: (-window[i], i))
        ranks = [0] * m
        for rank_pos, idx in enumerate(order):
            ranks[idx] = m - rank_pos           # highest value -> rank m
        freq[_perm_rank(tuple(ranks))] += 1
        total += 1
    if total == 0:
        return {"pcv": 0.0, "direction": 0.0, "agreement": 1.0,
                "conflict": False}

    dir_sum = 0.0
    for j in range(24):
        if freq[j] == 0:
            continue
        ranks = _perm_unrank(j, m)
        dir_score = (ranks[m - 1] - ranks[0]) / (m - 1)
        dir_sum += (freq[j] / total) * dir_score

    cci_sign = sign(cci)
    dir_sign = sign(dir_sum)
    alignment = float(dir_sign * cci_sign)
    agreement = 1.0 - abs(dir_sum - cci) / 2.0
    pcv = agreement * alignment
    return {
        "pcv": pcv,
        "direction": dir_sum,
        "agreement": agreement,
        "conflict": pcv < 0,
    }

