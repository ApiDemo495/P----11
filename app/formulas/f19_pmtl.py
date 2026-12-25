"""Individual formula module: F19_PMTL."""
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

def f19_pmtl(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 8 or not ctx.others:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    T = ctx.T[-(W_eff + 1):]
    r_t = pct_returns(P)
    n = len(r_t)
    l_max = max(1, W_eff // 4)

    # backward-indexed returns: rt[i] = return at t - i
    rt = list(reversed(r_t))

    num_total = 0.0
    w_total = 0.0
    for sym, (times, prices) in ctx.others.items():
        # forward-fill `other` prices onto the target's minute grid
        # Phase-2c perf: the forward-fill was a Python loop over every target
        # minute (129,600 on the live tape) and the sortedness test a Python
        # all() over the other asset's full tape — 4.1 s of the 7.6 s
        # compute_asset call. For SORTED times the forward-fill is exactly
        # "value at the last time <= ts" = one searchsorted; computed here in
        # NumPy. Unsorted input keeps the original loop (same results).
        _cap = max(256, len(T) * 4)
        _times_in = times[-_cap:] if len(times) > _cap else times
        _prices_in = prices[-_cap:] if len(prices) > _cap else prices
        _t_arr = np.asarray(_times_in, dtype=np.int64)
        _sorted_times = bool(_t_arr.size < 2
                             or np.all(_t_arr[1:] >= _t_arr[:-1]))
        if _sorted_times and len(_t_arr):
            _p_arr = np.asarray(_prices_in, dtype=np.float64)
            # last price per distinct time (dict(zip) kept the last value):
            # sorted input -> keep the final element of each run of equal times
            _last = np.ones(len(_t_arr), dtype=bool)
            _last[:-1] = _t_arr[1:] != _t_arr[:-1]
            _ut, _uv = _t_arr[_last], _p_arr[_last]
            # EXACT replica of the loop below: an exact key match takes its
            # price; otherwise the last MATCHED price is carried forward; only
            # before the first match does the backward "last key <= ts" apply.
            _T = np.asarray(T, dtype=np.int64)
            _pos = np.searchsorted(_ut, _T, side="left")
            _in = _pos < len(_ut)
            _match = np.zeros(len(_T), dtype=bool)
            _match[_in] = _ut[_pos[_in]] == _T[_in]
            _ar = np.arange(len(_T))
            _ff = np.maximum.accumulate(np.where(_match, _ar, -1))
            _vals = np.empty(len(_T), dtype=np.float64)
            _seen = _ff >= 0
            _vals[_seen] = _uv[_pos[_ff[_seen]]]
            if not bool(_seen.all()):
                # the loop sets the backward value ONCE at the first unmatched
                # minute and carries it through the prefix (it is not
                # recomputed per minute) — replicate that exactly.
                _kb = int(np.searchsorted(_ut, _T[0], side="right")) - 1
                if _kb < 0:
                    continue                 # a target minute precedes the data
                _vals[~_seen] = _uv[_kb]
            series = _vals.tolist()
        else:
            other_map: dict[int, float] = dict(zip(times, prices))
            series = []
            last_val = None
            for ts in T:
                if ts in other_map:
                    last_val = other_map[ts]
                if last_val is None:
                    prior = [other_map[t] for t in times if t <= ts]
                    last_val = prior[-1] if prior else None
                if last_val is None:
                    break
                series.append(last_val)
        if len(series) != len(T) or len(series) < 4:
            continue
        ra_fwd = pct_returns(series)
        ra = list(reversed(ra_fwd))          # ra[i] = other's return at t - i
        if len(ra) != n:
            continue

        # Phase-2c: the energy terms are NumPy dots (same value to ~1e-15).
        _ra = np.asarray(ra[:n], dtype=np.float64)
        _rt = np.asarray(rt[:n], dtype=np.float64)
        denom = math.sqrt(float(np.dot(_ra, _ra)) * float(np.dot(_rt, _rt)))
        if denom < EPS:
            continue

        # PERFORMANCE (2026-11-27): the lag sweep was a Python generator per
        # lag over up to n terms. It is a cross-correlation, so evaluate it as
        # one vectorised dot per lag. Identical arithmetic and identical
        # tie-breaking (first lag with strictly greater |ccf| wins, because
        # the comparison below is still sequential and still strict).
        best_lag, best_ccf = 1, 0.0
        for lag in range(1, min(l_max, n - 1) + 1):
            ccf = float(np.dot(_ra[lag:], _rt[:n - lag])) / denom
            if abs(ccf) > abs(best_ccf):
                best_lag, best_ccf = lag, ccf

        lag_sign = sign(best_ccf)
        confidence = abs(best_ccf)
        w = 1.0 / (best_lag + 1)
        # Z-SCORE PAIR (guide §3.2): the raw-return product mixed units with
        # the target's own scale, so F19 read 0.00 on quiet tapes and
        # slammed to ±1 on one volatile bar. Both legs are standardised
        # against their own windows, and the reading is the lead MINUS the
        # self term, squashed — a transfer, not a self-fulfilling echo.
        def _z(seq, i):
            vals = [v for v in seq[:n] if math.isfinite(v)]
            if len(vals) < 3:
                return 0.0
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
            if sd <= EPS:
                return 0.0
            return (seq[i] - mu) / sd
        z_lead = _z(ra, min(best_lag, n - 1))
        z_self = _z(rt, 0)
        num_total += lag_sign * confidence * (z_lead - z_self) * w
        w_total += w

    if w_total <= EPS:
        return 0.0
    return safe_tanh(num_total / w_total)

