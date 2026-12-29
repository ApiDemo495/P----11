"""Individual formula module: F30_PCV."""
from __future__ import annotations

from ._helpers import (
    sign,
)

EPS = 1e-12


def _perm_rank(ranks: tuple[int, ...]) -> int:
    """Canonical lexicographic index of a permutation of 1..m."""
    m = len(ranks)
    avail = list(range(1, m + 1))
    idx = 0
    for i, r in enumerate(ranks):
        pos = avail.index(r)
        idx = idx * (m - i) + pos
        avail.pop(pos)
    return min(idx, 23)


def _perm_unrank(idx: int, m: int) -> list[int]:
    avail = list(range(1, m + 1))
    out: list[int] = []
    for i in range(m):
        divisor = m - i - 1
        base = factorial(divisor) if divisor > 0 else 1
        pos = idx // base
        idx %= base
        out.append(avail.pop(min(pos, len(avail) - 1)))
    return out


def factorial(n: int) -> int:
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def f30_pcv(prices: list[float], cci: float, m: int = 4) -> dict:
    if len(prices) < m + 2:
        return {"pcv": 0.0, "direction": 0.0, "agreement": 1.0,
                "conflict": False}
    # ordinal patterns of order m: pattern[i] = rank of i-th element
    freq = [0] * 24
    total = 0
    for s in range(len(prices) - m + 1):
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

