"""Individual formula module: F01_RPIC."""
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

def f01_rpic(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 15:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    L = max(3, min(W_eff, ctx.W) // 5)          # L = floor(W/5)
    n_pts = len(P)
    if n_pts < L + 1:
        return 0.0

    # Path Identity Vectors for every (overlapping) sub-window of length L.
    #
    # PERFORMANCE (2026-11-27). This used to build the PIVs in a Python loop
    # and then take the average pairwise Euclidean distance in a DOUBLE loop
    # over the sub-windows. That is O(n^2) with a Python-level inner loop,
    # and it was cheap only because the window was short: at the old 22-minute
    # lane L = 4 and there were ~19 PIVs. When tf1 became the 24-hour 2:1 lane
    # the same first loop had W_eff+1 = 1441 points and L = floor(1441/5) = 288,
    # giving 1154 PIVs and 665k python-level distance evaluations — 7.3 s for
    # ONE formula on ONE cell, i.e. ~1.5 minutes for a single 16-cell pass.
    #
    # The maths is unchanged and the numbers below are identical; only the
    # inner loops are gone. Sliding min/max come from monotonic deques and the
    # rolling sums from cumsum, so the cost is linear in the window, and the
    # PIV distance matrix is a single numpy broadcast.
    n_win = n_pts - L + 1
    arr = np.asarray(P, dtype=np.float64)

    # rolling window sums -> path efficiency (sum |d| over each sub-window)
    diffs_all = np.diff(arr)                      # len n_pts-1
    seg = L - 1                                   # diffs per sub-window
    abs_cum = np.concatenate(([0.0],
                              np.cumsum(np.abs(diffs_all))))
    sum_abs = abs_cum[seg:seg + n_win] - abs_cum[:n_win]

    # sliding max / min and their FIRST index (arguments match max()/min())
    def _slide(vals: np.ndarray, span: int, want_max: bool):
        out = np.empty(n_win, dtype=np.float64)
        idx = np.empty(n_win, dtype=np.int64)
        dq: collections.deque[int] = collections.deque()
        for i in range(len(vals)):
            while dq and (vals[dq[-1]] <= vals[i] if want_max
                          else vals[dq[-1]] >= vals[i]):
                dq.pop()
            dq.append(i)
            if dq[0] <= i - span:
                dq.popleft()
            if i >= span - 1:
                j = i - span + 1
                out[j] = vals[dq[0]]
                idx[j] = dq[0] - j
        return out, idx

    hi, hi_i = _slide(arr, L, True)
    lo, lo_i = _slide(arr, L, False)

    # direction changes: sign(d[i]) != sign(d[i+1]) with both non-zero
    sd = np.sign(diffs_all)
    flips = np.zeros(len(diffs_all), dtype=np.int64)
    if len(diffs_all) > 1:
        nz = (sd[:-1] != 0) & (sd[1:] != 0)
        flips[1:] = (nz & (sd[:-1] != sd[1:])).astype(np.int64)
    flip_cum = np.concatenate(([0], np.cumsum(flips)))
    # flips within sub-window j = number of flip positions in [j, j+seg-1]
    dir_changes = np.maximum(flip_cum[seg:seg + n_win] - flip_cum[:n_win], 0)

    first = arr[:n_win]
    net = arr[L - 1:L - 1 + n_win] - first
    piv = np.column_stack([
        net / np.where(np.abs(first) > EPS, first, EPS),   # [1] net return
        hi - lo,                                           # [2] range
        dir_changes / float(L),                            # [3] reversals
        hi_i / float(L),                                   # [4] peak pos
        lo_i / float(L),                                   # [5] trough pos
        sum_abs / (np.abs(net) + EPS),                     # [6] efficiency
    ])

    n_piv = int(piv.shape[0])
    if n_piv < 2:
        return 0.0

    # Gamma(t): average pairwise Euclidean distance between all PIVs
    _d = piv[:, None, :] - piv[None, :, :]
    _dist = np.sqrt((_d * _d).sum(axis=2))
    total = float(np.triu(_dist, 1).sum())
    gamma = 2.0 * total / (n_piv * (n_piv - 1))
    ctx.intermediates["gamma"] = gamma

    # Gamma_max: maximum Gamma over the last 500 GRC cycles (append happens later)
    gamma_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "gamma"), HIST_GAMMA_MAX)
    g_max = gamma_hist.vmax()
    # COLD-START FIX (guide §3.2): an empty baseline used to make
    # ratio == 1.0 → (1 - ratio) == 0 → F1 read a permanent 0.00 for the
    # whole first session, which is the single most-reported dead formula.
    # With no history the current Gamma is the best available ceiling, so
    # scale it by the 35 % expansion a fresh window typically shows; the
    # ring takes over as soon as one GRC has recorded.
    if g_max <= EPS:
        g_max = max(gamma * 1.35, EPS)
    ratio = gamma / g_max if g_max > EPS else 1.0
    ratio = clamp(ratio, 0.0, 1.0)

    # D_collapse: sign of recent-quarter net returns x (1 - Gamma/Gamma_max)
    quarter_start = int((n_pts - 1) * 0.75)
    recent = piv[quarter_start:] if quarter_start < n_piv else piv
    d_bias = sign(float(np.sum(recent[:, 0])))
    d_collapse = d_bias * (1.0 - ratio)

    return safe_tanh(ratio * d_collapse)

