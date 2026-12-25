"""Individual formula module: F20_DRHE."""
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

def _weibull_k_mle(durations: list[float]) -> float:
    """Newton iteration for the Weibull shape MLE given in the spec."""
    if len(durations) < 3:
        return 1.0
    n = len(durations)
    logs = [math.log(max(d, 1e-9)) for d in durations]
    mean_log = sum(logs) / n
    k = 1.0
    for _ in range(40):
        pow_d = [d ** k for d in durations]
        s_pow = sum(pow_d)
        if s_pow <= 0 or s_pow != s_pow:
            break
        weighted = sum(p * lg for p, lg in zip(pow_d, logs))
        g = weighted / s_pow - 1.0 / k - mean_log
        # derivative (analytic, close Newton step)
        d_weighted = sum(p * lg * lg for p, lg in zip(pow_d, logs))
        d_g = (d_weighted / s_pow - (weighted / s_pow) ** 2) + 1.0 / (k * k)
        if abs(d_g) < 1e-12:
            break
        step = g / d_g
        k_new = clamp(k - step, 0.1, 10.0)
        if abs(k_new - k) < 1e-6:
            k = k_new
            break
        k = k_new
    return k


def f20_drhe(ctx) -> float:
    """Returns T_remaining / tau_timeframe — range 0..5+ (multiplier, not signal)."""
    W_eff = ctx.W_eff
    if W_eff < 12:
        return 1.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    sd = std_pop(r)
    mu = mean(r)
    ctx.intermediates["std_r"] = sd
    trend_strength = abs(mu) / sd if sd > EPS else 0.0

    std_hist = ctx.hist.ring(ctx.hist.tf_key(ctx.symbol, ctx.tf, "std_r"), HIST_STD_R)
    vol_baseline = std_hist.median()
    volatility_level = (sd / vol_baseline) if vol_baseline > EPS else 1.0

    regime = classify_regime(trend_strength, volatility_level)
    from ..history import _regime_to_float
    ctx.intermediates["regime_label"] = _regime_to_float(regime)

    # regime age from GRC history (labels recorded strictly at GRC cadence)
    age_grcs, hist_len = ctx.hist.regime_ages(ctx.symbol, ctx.tf)
    regime_age_minutes = age_grcs * 4     # each GRC step is 4 minutes

    durations = [
        float(d)
        for d in ctx.hist.regime_durations.get((ctx.symbol, ctx.tf, regime), [])
    ]
    tau = float(ctx.W)
    if len(durations) < 3:
        return 1.0                        # insufficient history -> neutral support

    d_avg = mean(durations)
    k = _weibull_k_mle(durations)
    # scale lambda from MLE: lambda = ((1/n) * sum d^k)^(1/k)
    lam = (sum(d ** k for d in durations) / len(durations)) ** (1.0 / k)
    if lam <= EPS:
        return 1.0

    s_age = math.exp(-((regime_age_minutes / lam) ** k))
    # practical approximation prescribed by the spec (valid for k in [0.5, 3])
    t_remaining = max(1.0, d_avg * s_age * (d_avg - regime_age_minutes * (1.0 - s_age)))
    return max(0.0, t_remaining / tau)

