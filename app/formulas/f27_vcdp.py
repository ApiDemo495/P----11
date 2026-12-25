"""Individual formula module: F27_VCDP."""
from __future__ import annotations
import cmath
import math
import numpy as np
from ._helpers import ema, linear_slope, mean, median, pct_returns, safe_tanh, sign, std_pop
from ..config import HIST_R_ANOMALY
EPS = 1e-12

def analyze_vol_clusters(ctx) -> dict:
    """Cluster analysis over the window (used by F27 and the GRC commit)."""
    W_eff = ctx.W_eff
    if W_eff < 10:
        return {"in_cluster": False, "run": 0, "gap": 0, "ended": [],
                "cluster_mean_r": 0.0}
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    T = ctx.T[-(W_eff + 1):]
    abs_r = [abs(x) for x in r]
    med = median(abs_r[-50:]) if len(abs_r) >= 20 else median(abs_r)
    if med <= 0:
        med = median(abs_r) or EPS
    thresh = 1.5 * med
    flags = [a > thresh for a in abs_r]

    clusters: list[tuple[int, int]] = []     # (start_idx, end_idx) inclusive in r
    i = 0
    while i < len(flags):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(flags) and flags[j + 1]:
            j += 1
        clusters.append((i, j))
        i = j + 2

    # trailing run status
    in_cluster = bool(flags) and flags[-1]
    run = 0
    if in_cluster:
        k = len(flags) - 1
        while k >= 0 and flags[k]:
            run += 1
            k -= 1

    gap = 0
    last_end_ts = None
    if clusters:
        last_start, last_end = clusters[-1]
        last_end_ts = T[last_end + 1] if last_end + 1 < len(T) else T[-1]
        if not in_cluster:
            gap = len(flags) - 1 - last_end     # minutes since cluster end

    ended: list[tuple[int, float, float]] = []  # (end_ts, duration_min, mean_r)
    for (s, e) in clusters[:-1] if in_cluster else clusters:
        end_ts = T[e + 1] if e + 1 < len(T) else T[-1]
        duration = (e - s + 2)                   # minutes covered by the wave
        mean_r = mean(r[s:e + 1])
        ended.append((end_ts, float(duration), mean_r))

    cluster_mean_r = 0.0
    if clusters:
        s, e = clusters[-1]
        cluster_mean_r = mean(r[s:e + 1])

    return {
        "in_cluster": in_cluster,
        "run": run,
        "gap": gap,
        "ended": ended,
        "cluster_mean_r": cluster_mean_r,
        "last_end_ts": last_end_ts or 0,
    }


def f27_vcdp(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 12:
        return 0.0
    tau_tf = float(ctx.W)
    info = analyze_vol_clusters(ctx)
    hist = ctx.hist

    if info["in_cluster"]:
        durations = hist.vol_cluster_durations.get(ctx.symbol, [])
        age = float(info["run"])
        if len(durations) >= 3:
            mean_dur = sum(durations) / len(durations)
            # Exponential remaining-duration estimate (avoid squaring mean_dur)
            tau_remaining = max(
                1.0,
                mean_dur * math.exp(-age / max(mean_dur, 1.0)),
            )
        else:
            tau_remaining = max(1.0, 0.5 * tau_tf)   # bootstrap: neutral
        trend_sign = sign(info["cluster_mean_r"])
    else:
        gaps = hist.vol_cluster_gaps.get(ctx.symbol, [])
        durations = hist.vol_cluster_durations.get(ctx.symbol, [])
        if len(gaps) >= 3 and durations:
            lam_gap = len(gaps) / sum(gaps)
            mean_dur = sum(durations) / len(durations)
            p_new = 1.0 - math.exp(-lam_gap * tau_tf)
            tau_remaining = p_new * mean_dur
        else:
            tau_remaining = 0.5 * tau_tf             # bootstrap: neutral
        trend_sign = sign(info["cluster_mean_r"]) if info["cluster_mean_r"] else 0

    if trend_sign == 0:
        return 0.0
    ratio = tau_remaining / tau_tf
    return safe_tanh((ratio - 0.5) * 2.0 * trend_sign)

