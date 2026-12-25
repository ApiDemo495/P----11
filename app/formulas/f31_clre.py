"""Individual formula module: F31_CLRE."""
from __future__ import annotations
import cmath
import math
import numpy as np
from ._helpers import ema, linear_slope, mean, median, pct_returns, safe_tanh, sign, std_pop
from ..config import HIST_R_ANOMALY
EPS = 1e-12

def _ar_fit(series: list[float], p: int) -> tuple[float, list[float]]:
    """Least-squares AR(p) with a tiny ridge for stability: returns (c, a)."""
    n = len(series)
    if n <= p + 1:
        return 0.0, [0.0] * p
    # normal equations for [c, a_1..a_p]
    dim = p + 1
    # build X'X and X'y
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim
    for s in range(p, n):
        row = [1.0] + [series[s - l] for l in range(1, p + 1)]
        y = series[s]
        for a_i in range(dim):
            for b_i in range(dim):
                xtx[a_i][b_i] += row[a_i] * row[b_i]
            xty[a_i] += row[a_i] * y
    for i in range(dim):
        xtx[i][i] += 1e-8 * max(1.0, xtx[i][i])
    # Gaussian elimination
    for col in range(dim):
        piv = max(range(col, dim), key=lambda rr: abs(xtx[rr][col]))
        if abs(xtx[piv][col]) < 1e-18:
            continue
        xtx[col], xtx[piv] = xtx[piv], xtx[col]
        xty[col], xty[piv] = xty[piv], xty[col]
        for rr in range(col + 1, dim):
            f = xtx[rr][col] / xtx[col][col]
            for cc in range(col, dim):
                xtx[rr][cc] -= f * xtx[col][cc]
            xty[rr] -= f * xty[col]
    sol = [0.0] * dim
    for rr in range(dim - 1, -1, -1):
        if abs(xtx[rr][rr]) < 1e-18:
            continue
        acc = xty[rr]
        for cc in range(rr + 1, dim):
            acc -= xtx[rr][cc] * sol[cc]
        sol[rr] = acc / xtx[rr][rr]
    return sol[0], sol[1:]


def _ar_iterate(history: list[float], c: float, a: list[float], steps: int) -> list[float]:
    """Iterate the AR model forward `steps` times from the tail of `history`."""
    buf = list(history)
    p = len(a)
    out: list[float] = []
    for _ in range(steps):
        nxt = c + sum(a[l - 1] * buf[-l] for l in range(1, p + 1))
        buf.append(nxt)
        out.append(nxt)
    return out


def _retro_pair(P: list[float], p: int) -> tuple[list[float], list[float]] | None:
    """Retrodict the first half of P from the structure of the second half.

    Returns (actual, retrodicted) aligned in ascending time for the period
    [t-W .. t-W/2], or None when the data is too short.
    """
    half = max(p + 2, len(P) // 2)
    if half >= len(P) or len(P) - half < 5:
        return None
    retro_src = P[-half:]                       # second half, oldest..newest
    r_rev = list(reversed(retro_src))           # newest..oldest (reversed time)
    c_r, a_r = _ar_fit(r_rev, p)

    # iterate the reversed model far enough to cover reversed indices
    # half .. len(P)-1  (which map to original indices len(P)-1-half .. 0)
    steps = len(P) - p
    preds = _ar_iterate(r_rev[:p], c_r, a_r, steps)   # preds[k] -> rev idx p+k

    segment: list[tuple[int, float]] = []
    for k in range(half - p, len(P) - p):
        q = p + k                                # reversed index
        orig = len(P) - 1 - q
        if orig < 0:
            break
        segment.append((orig, preds[k]))
    if len(segment) < 5:
        return None
    segment.reverse()                            # ascending original time
    act = [P[orig] for orig, _ in segment]
    ret = [val for _, val in segment]
    return act, ret


def f31_clre(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 20:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    p = min(10, max(3, W_eff // 5))
    if len(P) <= p + 2:
        return 0.0

    # Step 1: forward prediction over the timeframe horizon
    c_f, a_f = _ar_fit(P, p)
    forward = _ar_iterate(P, c_f, a_f, max(1, ctx.W))
    p_forward = forward[-1]
    p_now = P[-1]

    # Step 2+3: retrodiction anomaly
    pair = _retro_pair(P, p)
    if pair is None:
        return 0.0
    act, ret = pair
    r_anomaly = sum(((a_ - b_) / (a_ + EPS)) ** 2 for a_, b_ in zip(act, ret))
    r_anomaly /= (W_eff / 2.0)                  # 1/(W/2) normalization per spec

    hist_ring = ctx.hist.ring(
        ctx.hist.tf_key(ctx.symbol, ctx.tf, "ranom"), HIST_R_ANOMALY
    )
    if len(hist_ring) < 5:
        return 0.0                              # bootstrap: neutral
    r_base = hist_ring.mean()
    sigma_r = hist_ring.std()
    if sigma_r < 1e-12:
        sigma_r = 1e-12

    d_retro = sign(p_forward - p_now) * sign(mean([b_ - a_ for a_, b_ in zip(act, ret)]))
    if d_retro == 0:
        return 0.0
    return safe_tanh((r_anomaly - r_base) / sigma_r * d_retro)


def clre_anomaly(ctx) -> float:
    """The R_anomaly intermediate for GRC history recording (F31)."""
    W_eff = ctx.W_eff
    if W_eff < 20:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    p = min(10, max(3, W_eff // 5))
    pair = _retro_pair(P, p)
    if pair is None:
        return 0.0
    act, ret = pair
    r_anomaly = sum(((a_ - b_) / (a_ + EPS)) ** 2 for a_, b_ in zip(act, ret))
    return r_anomaly / (W_eff / 2.0)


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

