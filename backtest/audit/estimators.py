"""Causal vectorised estimators — the UPGRADED/ADDED audit formulas.

Every function here is strictly backward-looking: element ``i`` of the
returned array depends only on bars ``<= i``.  Rolling statistics use
cumsum/strided windows with explicit ``min_periods`` (NaN during warmup,
never a global ``.fit()``).

Classification (recorded in the audit ledger):

* SIGNAL formulas — carry a natural direction, enter the standalone
  OOS-EV ablation and the GATE-2 retention gate.
* CONTEXT variables — regime/geometry inputs (entropy, Hurst, kinetic
  energy, tail risk) that set R:R / horizon / routing.  They make no
  directional claim, so the EV gate does not apply to them; the contract
  itself mandates entropy/Hurst-driven R:R selection and tail dampening.
"""
from __future__ import annotations

import numpy as np

# ───────────────────────────── helpers ─────────────────────────────────
def rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing w-sample sum; first w-1 entries NaN (min_periods = w)."""
    w = max(1, int(w))
    n = x.size
    cs = np.concatenate(([0.0], np.cumsum(np.nan_to_num(x, nan=0.0))))
    out = np.full(n, np.nan)
    if n < w:
        return out
    out[w - 1:] = cs[w:] - cs[:-w]
    return out


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    w = max(1, int(w))
    out = rolling_sum(x, w) / w
    return out


def rolling_std(x: np.ndarray, w: int) -> np.ndarray:
    """Population std over the trailing w samples (min_periods = w)."""
    w = max(2, int(w))
    n = x.size
    if n <= w:
        return np.full(n, np.nan)
    xf = np.nan_to_num(x, nan=0.0)
    s1 = rolling_sum(xf, w)
    s2 = rolling_sum(xf * xf, w)
    var = np.maximum(s2 / w - (s1 / w) ** 2, 0.0)
    out = np.sqrt(var)
    out[:w] = np.nan
    return out


def sign_arr(x: np.ndarray, tie: int = 1) -> np.ndarray:
    """Forced sign with no zeros: abstention is forbidden."""
    out = np.where(x > 0, 1, np.where(x < 0, -1, tie))
    return out.astype(np.int8)


# ───────────────────────────── MATH ────────────────────────────────────
def frac_diff_weights(d: float, n_w: int) -> np.ndarray:
    """Truncated fractional-difference weights (w_k = (-1)^k C(d, k))."""
    w = np.empty(n_w)
    w[0] = 1.0
    for k in range(1, n_w):
        w[k] = -w[k - 1] * (d - k + 1) / k
    return w


def frac_diff_series(closes: np.ndarray, d: float, n_w: int = 64) -> np.ndarray:
    """Fractional difference of price — long memory, near-stationary.

    Causal truncation: uses the last ``n_w`` closes only.  NaN warmup.
    """
    w = frac_diff_weights(d, n_w)
    n = closes.size
    out = np.full(n, np.nan)
    # vectorised via stride tricks on a reversed window
    if n < n_w:
        return out
    rev = w[::-1]
    # sliding window dot products: build strided view in chunks
    win = np.lib.stride_tricks.sliding_window_view(closes, n_w)
    chunk = 200_000
    for s in range(0, win.shape[0], chunk):
        e = min(win.shape[0], s + chunk)
        out[n_w - 1 + s:n_w - 1 + e] = win[s:e] @ rev
    return out


def hurst_series(closes: np.ndarray, window: int = 480,
                 stride: int = 10) -> np.ndarray:
    """Rolling Hurst exponent (variance-of-variance / rescaled range lite).

    CONTEXT variable.  Coarse-grid evaluation, forward-filled (causal).
    """
    n = closes.size
    window = max(32, int(window))
    if n < window + 8:
        return np.full(n, 0.5)

    def _h(i: int) -> float:
        lo = max(0, i - window + 1)
        seg = closes[lo:i + 1]
        if seg.size < 32:
            return 0.5
        # R/S over dyadic lags: log(std of lag-k diffs) vs log(k)
        ks = np.array([1, 2, 4, 8, 16, 32], dtype=float)
        ys = []
        for k in (1, 2, 4, 8, 16, 32):
            if seg.size <= k:
                break
            d = seg[k:] - seg[:-k]
            ys.append(np.std(d))
        if len(ys) < 4:
            return 0.5
        xs = np.log(ks[:len(ys)])
        ys = np.log(np.maximum(ys, 1e-12))
        var = xs.var()
        if var < 1e-12:
            return 0.5
        slope = float(np.cov(xs, ys)[0, 1] / var)
        # diffusion scaling: std ~ k^H  -> H = slope
        return float(np.clip(slope, 0.0, 1.0))

    pts = np.arange(window, n, stride)
    vals = np.array([_h(int(i)) for i in pts])
    out = np.full(n, 0.5)
    out[:pts[0]] = 0.5
    for j, i in enumerate(pts):
        end = int(pts[j + 1]) if j + 1 < pts.size else n
        out[i:end] = vals[j]
    return out


def ou_z_series(closes: np.ndarray, window: int) -> np.ndarray:
    """Volatility-normalised Ornstein-Uhlenbeck deviation (z-score of price
    vs its trailing mean, scaled by the trailing std of that deviation).

    SIGNAL (mean-reversion direction = -sign(z)).
    """
    ma = rolling_mean(closes, window)
    dev = closes - ma
    sd = rolling_std(dev, window)
    z = dev / np.where(sd > 1e-12, sd, np.nan)
    return z


def kalman_velocity(closes: np.ndarray, q: float = 1e-4,
                    r: float = 1e-3) -> np.ndarray:
    """1-D constant-velocity Kalman filter on log price.

    SIGNAL: direction = sign(velocity).  Strictly sequential/causal.
    """
    n = closes.size
    out = np.full(n, np.nan)
    if n < 2:
        return out
    lp = np.log(np.maximum(closes, 1e-12))
    # state [level, vel]
    x0, x1 = lp[0], 0.0
    p00, p01, p11 = 1.0, 0.0, 1.0
    for i in range(1, n):
        # predict
        x0n = x0 + x1
        p00n = p00 + p01 + p01 + p11 + q
        p01n = p01 + p11
        p11n = p11 + q
        # update
        y = lp[i] - x0n
        s = p00n + r
        k0 = p00n / s
        k1 = p01n / s
        x0 = x0n + k0 * y
        x1 = x1n = x1 + k1 * y
        p00 = (1 - k0) * p00n
        p01 = (1 - k0) * p01n
        p11 = p11n - k1 * p01n
        out[i] = x1
    return out


# ───────────────────────────── EMOTION ─────────────────────────────────
def obi_series(tb: np.ndarray, v: np.ndarray, window: int) -> np.ndarray:
    """Signed order-flow imbalance (order-flow / VPIN-family estimator).

    OBI = sum(2*taker_buy - vol) / sum(vol) over the trailing window.
    SIGNAL: direction = sign(OBI) — informed flow leans one way.
    """
    net = 2.0 * np.nan_to_num(tb, nan=0.0) - np.nan_to_num(v, nan=0.0)
    num = rolling_sum(net, window)
    den = rolling_sum(v, window)
    out = num / np.where(np.abs(den) > 1e-12, den, np.nan)
    return out


def vpin_series(tb: np.ndarray, v: np.ndarray, window: int) -> np.ndarray:
    """VPIN-family order-flow TOXICITY in [0, 1] (regime-only — never a
    direction call).

    Per-bar ``|2*taker_buy - vol| / vol`` — the two-sided fighting /
    churn that a toxic tape prints — averaged over the trailing window:
    heavy both-way flow pushes VPIN toward 1, clean one-sided flow sits
    near 0.  Causal (rolling_mean, first window-1 entries NaN) so GATE 1
    prefix equality holds.  Consumed by the engine's IS-fitted
    ``tox_filter``: skip breakout entries when toxicity exceeds its
    IS quantile (the false-breakout filter for choppy regimes).
    """
    net = 2.0 * np.nan_to_num(tb, nan=0.0) - np.nan_to_num(v, nan=0.0)
    imb = np.abs(net) / np.where(np.abs(v) > 1e-12, np.abs(v), np.nan)
    imb = np.clip(np.nan_to_num(imb, nan=0.0), 0.0, 1.0)
    return rolling_mean(imb, window)


def reynolds_series(tb: np.ndarray, v: np.ndarray, window: int) -> np.ndarray:
    """Market Reynolds number (regime-only): the LAMINAR share of flow.

    ``|sum(net flow)| / sum(|net flow|)`` over the trailing window —
    1.0 = every bar pushed the same way (laminar, efficient transport),
    -> 0 = heavy two-sided fighting that cancels itself (turbulent,
    breakout-hostile).  Distinct from VPIN (mean per-bar churn): this
    measures CROSS-BAR cancellation.  Causal rolling sums; consumed by
    the engine's IS-fitted ``reyn_filter`` alongside the toxicity skip.
    """
    net = 2.0 * np.nan_to_num(tb, nan=0.0) - np.nan_to_num(v, nan=0.0)
    num = np.abs(rolling_sum(net, window))
    den = rolling_sum(np.abs(net), window)
    out = num / np.where(den > 1e-12, den, np.nan)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0)


def wick_sweep_series(o: np.ndarray, h: np.ndarray, l: np.ndarray,
                      c: np.ndarray, lookback: int, atr: np.ndarray) -> np.ndarray:
    """Wick-to-body liquidity-sweep rejection.

    A bar that sweeps the prior ``lookback``-bar low and closes back
    inside is a failed sell-side raid (mirror for the high).  Confirmed
    sweeps weigh double unconfirmed ones.  SIGNAL: direction =
    sign(score) — fade the exhausted raid.
    """
    n = c.size
    out = np.zeros(n)
    if n <= lookback + 1:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    win_l = sliding_window_view(l, lookback)          # win[j] = l[j:j+lb]
    win_h = sliding_window_view(h, lookback)
    prev_low = np.full(n, np.nan)
    prev_high = np.full(n, np.nan)
    prev_low[lookback:] = win_l[:n - lookback].min(axis=1)
    prev_high[lookback:] = win_h[:n - lookback].max(axis=1)
    rng = np.maximum(h - l, 1e-12)
    a = np.where(np.isfinite(atr) & (atr > 0), atr, rng)
    lower = np.where(np.isfinite(prev_low), np.maximum(prev_low - l, 0.0), 0.0)
    upper = np.where(np.isfinite(prev_high), np.maximum(h - prev_high, 0.0), 0.0)
    # rejection confirmation: close back inside the swept level
    conf_low = lower * np.where(np.isfinite(prev_low), c >= prev_low, False)
    conf_high = upper * np.where(np.isfinite(prev_high), c <= prev_high, False)
    score = (2.0 * conf_low + (lower - conf_low)
             - 2.0 * conf_high - (upper - conf_high)) / a
    return score


def vol_price_divergence(c: np.ndarray, v: np.ndarray,
                         window: int) -> np.ndarray:
    """Volume-price divergence at extremes (OBV position vs price position).

    When price sits high in its range but volume flow sits low, the
    retail breakout is exhausted (and mirror).  SIGNAL: direction =
    sign(obv_pos - price_pos) — fade the exhausted move.
    """
    n = c.size
    ret = np.zeros(n)
    ret[1:] = np.diff(c) / np.maximum(c[:-1], 1e-12)
    obv = np.cumsum(np.sign(ret) * np.nan_to_num(v, nan=0.0))
    w = max(4, int(window))

    def _pos(series, i):
        lo = max(0, i - w + 1)
        seg = series[lo:i + 1]
        rng = seg.max() - seg.min()
        if rng <= 1e-12:
            return 0.5
        return float((series[i] - seg.min()) / rng)

    # coarse grid (window statistics change slowly) — causal forward-fill
    stride = max(1, w // 8)
    pts = np.arange(w, n, stride)
    vals = np.empty(pts.size)
    for j, i in enumerate(pts):
        vals[j] = _pos(obv, int(i)) - _pos(c, int(i))
    out = np.zeros(n)
    if pts.size:
        out[:pts[0]] = 0.0
        for j, i in enumerate(pts):
            end = int(pts[j + 1]) if j + 1 < pts.size else n
            out[i:end] = vals[j]
    return out


# ───────────────────────────── HEDGE ───────────────────────────────────
def rolling_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    w = max(4, int(w))
    n = x.size
    if n <= w:
        return np.full(n, np.nan)
    xf, yf = np.nan_to_num(x), np.nan_to_num(y)
    mx, my = rolling_mean(xf, w), rolling_mean(yf, w)
    mxy = rolling_mean(xf * yf, w)
    mxx = rolling_mean(xf * xf, w)
    myy = rolling_mean(yf * yf, w)
    cov = mxy - mx * my
    vx = np.maximum(mxx - mx * mx, 0.0)
    vy = np.maximum(myy - my * my, 0.0)
    out = cov / np.where((vx > 1e-18) & (vy > 1e-18), np.sqrt(vx * vy), np.nan)
    out[:w] = np.nan
    return out


def residual_momentum(c: np.ndarray, ref_c: np.ndarray, window: int,
                      beta_window: int) -> np.ndarray:
    """Cross-asset beta-adjusted residual momentum (Hedge signal).

    ret_resid = sum(ret_self) - beta * sum(ret_ref) over ``window``;
    beta from trailing ``beta_window`` covariance.  SIGNAL: direction =
    sign(residual) — this leg's own edge after the market's move.
    """
    n = c.size
    ra = np.zeros(n)
    rb = np.zeros(n)
    ra[1:] = np.diff(c) / np.maximum(c[:-1], 1e-12)
    rb[1:] = np.diff(ref_c) / np.maximum(ref_c[:-1], 1e-12)
    # causal beta: trailing beta_window (min 100)
    bw = max(100, int(beta_window))
    cov = rolling_mean(ra * rb, bw) - rolling_mean(ra, bw) * rolling_mean(rb, bw)
    var = np.maximum(rolling_mean(rb * rb, bw) - rolling_mean(rb, bw) ** 2, 1e-18)
    beta = cov / var
    beta = np.clip(np.nan_to_num(beta, nan=0.0), -3.0, 3.0)
    mom_a = rolling_sum(ra, window)
    mom_b = rolling_sum(rb, window)
    resid = mom_a - beta * mom_b
    return resid


def corr_breakdown(c: np.ndarray, ref_c: np.ndarray, short: int,
                   long: int) -> np.ndarray:
    """Rolling correlation collapse (short vs long window) — CONTEXT
    (tail/coupling regime; used for dampening and routing).

    Returns are ALIGNED TO THE BAR INDEX (r[k] = log c[k] - log c[k-1]):
    feeding raw ``np.diff`` would shift every element one bar forward
    (element j would read c[j+1]) — a genuine lookahead, caught by
    ``engine.verify_lookahead`` and fixed here.
    """
    n = c.size
    r = np.zeros(n)
    r[1:] = np.diff(np.log(np.maximum(c, 1e-12)))
    rr = np.zeros(n)
    rr[1:] = np.diff(np.log(np.maximum(ref_c, 1e-12)))
    cs = rolling_corr(r, rr, short)
    cl = rolling_corr(r, rr, long)
    return cs - cl


def rolling_kurtosis(x: np.ndarray, w: int) -> np.ndarray:
    """Rolling excess kurtosis — CONTEXT (tail-risk regime / CVaR proxy)."""
    w = max(8, int(w))
    n = x.size
    if n <= w:
        return np.full(n, 0.0)
    xf = np.nan_to_num(x)
    mu = rolling_mean(xf, w)
    m2 = rolling_mean((xf - np.broadcast_to(mu, xf.shape)) ** 2, w)
    m4 = rolling_mean((xf - np.broadcast_to(mu, xf.shape)) ** 4, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = m4 / np.maximum(m2 ** 2, 1e-24) - 3.0
    k[:w] = 0.0
    return np.nan_to_num(k, nan=0.0, posinf=0.0, neginf=0.0)


# ───────────────────────────── PHYSICS ─────────────────────────────────
def fp_drift_diffusion(c: np.ndarray, window: int) -> np.ndarray:
    """Fokker-Planck drift-to-diffusion ratio  mu / sigma^2  (per bar).

    SIGNAL: direction = sign(mu/sigma^2) = sign(mu) — the drift term of
    the Fokker-Planck equation, normalised by the diffusion.
    """
    ret = np.zeros(c.size)
    ret[1:] = np.diff(c) / np.maximum(c[:-1], 1e-12)
    mu = rolling_mean(ret, window)
    var = np.maximum(rolling_std(ret, window) ** 2, 1e-18)
    return mu / var


def shannon_entropy(rets: np.ndarray, window: int, bins: int = 8,
                    stride: int = 10) -> np.ndarray:
    """Rolling Shannon entropy of the return distribution — CONTEXT
    (high-entropy Brownian chop filter mandated for tf1/tf2)."""
    n = rets.size
    window = max(16, int(window))

    def _H(i: int) -> float:
        lo = max(0, i - window + 1)
        seg = rets[lo:i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size < 16:
            return 0.0
        rng = seg.max() - seg.min()
        if rng <= 1e-15:
            return 0.0
        counts, _ = np.histogram(seg, bins=bins, range=(seg.min(), seg.max()))
        p = counts / counts.sum()
        p = p[p > 0]
        return float(-(p * np.log(p)).sum() / np.log(bins))  # normalised 0..1

    pts = np.arange(window, n, stride)
    vals = np.array([_H(int(i)) for i in pts])
    out = np.zeros(n)
    if pts.size:
        out[:pts[0]] = 0.0
        for j, i in enumerate(pts):
            end = int(pts[j + 1]) if j + 1 < pts.size else n
            out[i:end] = vals[j]
    return out


def kinetic_energy(v: np.ndarray, c: np.ndarray, window: int) -> np.ndarray:
    """Market temperature / kinetic energy  E = Volume * (dP)^2 — CONTEXT
    (phase-transition trigger; ratio vs its trailing median)."""
    dp = np.zeros(c.size)
    dp[1:] = np.diff(c)
    e = rolling_mean(np.nan_to_num(v, nan=0.0) * dp * dp, window)
    out = np.zeros(c.size)
    if c.size <= window:
        return out
    stride = max(1, int(window))
    pts = np.arange(window, c.size, stride)
    for j, i in enumerate(pts):
        end = int(pts[j + 1]) if j + 1 < pts.size else c.size
        lo = max(0, int(i) - 4 * window)
        base = np.nanmedian(e[lo:int(i) + 1])
        if not np.isfinite(base) or base <= 1e-18:
            base = 1.0
        out[int(i):end] = e[int(i):end] / base
    return out


# ───────────────────────────── full-series builder ──────────────────────
def momentum(closes: np.ndarray, window: int) -> np.ndarray:
    """Trailing log-momentum over ``window`` bars. SIGNAL: sign(mom)."""
    w = max(1, int(window))
    out = np.full(closes.size, np.nan)
    if closes.size <= w:
        return out
    lc = np.log(np.maximum(closes, 1e-12))
    out[w:] = lc[w:] - lc[:-w]
    return out


def rolling_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray,
                window: int) -> np.ndarray:
    """Simple rolling ATR (mean true range) — causal."""
    n = c.size
    tr = np.zeros(n)
    tr[1:] = np.maximum.reduce([
        h[1:] - l[1:],
        np.abs(h[1:] - c[:-1]),
        np.abs(l[1:] - c[:-1]),
    ])
    w = max(2, int(window))
    atr = rolling_mean(tr, w)
    atr[:w] = np.nan
    return atr


def build_series(tape, tf_minutes: int, *, frac_d: float,
                 ref_close: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Causal full-tape series for the upgraded estimator block.

    Directional candidates (ablation candidates + engine features) plus
    regime-only series (hurst / entropy / kurt / corr-breakdown / kinetic
    — filters and R:R regime keys, never forced into a direction alone).
    Everything is backward-looking; no global fits.
    """
    o, h, l, c = tape.o, tape.h, tape.l, tape.c
    v, tb = tape.v, tape.tb
    n = len(c)
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = np.diff(np.log(np.maximum(c, 1e-12)))
    lane = max(2, int(round(tf_minutes / (tape.bar_minutes or 1.0))))
    ref = c if ref_close is None else ref_close
    atr14 = rolling_atr(h, l, c, 14)
    out: dict[str, np.ndarray] = {}

    # -- directional ------------------------------------------------------
    out["mom"] = momentum(c, lane)
    out["ffd"] = frac_diff_series(c, frac_d, n_w=min(64, max(8, n // 200)))
    out["ou_z"] = ou_z_series(c, window=lane)
    out["kalman"] = kalman_velocity(c)
    out["obi"] = obi_series(tb, v, window=lane)
    out["wick"] = wick_sweep_series(o, h, l, c, lookback=lane, atr=atr14)
    out["vpd"] = vol_price_divergence(c, v, window=lane)
    out["resmom"] = residual_momentum(c, ref, window=lane,
                                      beta_window=max(100, 4 * lane))
    out["fpd"] = fp_drift_diffusion(c, window=lane)

    # -- regime only ------------------------------------------------------
    hwin = max(60, min(max(64, n // 4), 480 * max(1, tf_minutes // 40)))
    out["hurst"] = hurst_series(c, window=hwin)
    out["entropy"] = shannon_entropy(rets, window=lane)
    out["kurt"] = rolling_kurtosis(rets, w=lane)
    out["corr_break"] = corr_breakdown(c, ref, short=max(2, lane // 2),
                                       long=lane)
    out["kinetic"] = kinetic_energy(v, c, window=lane)
    out["vpin"] = vpin_series(tb, v, window=lane)   # toxicity (filter)
    out["reynolds"] = reynolds_series(tb, v, window=lane)  # laminar share

    # -- batch-2 directional (breakout / reversal / lead-lag / calendar) -
    out["donchian"] = donchian(c, h, l, window=max(8, 2 * lane))
    out["rsi"] = -(rsi_series(c, lane) - 50.0)   # reversal: oversold -> +
    out["vwap_dev"] = vwap_deviation(c, v, window=max(8, 4 * lane))
    out["streak"] = streak_series(c, lane)
    out["tod"] = session_drift_map(tape.t, c)    # IS-fitted calendar drift
    out["lead"] = momentum(ref, lane)            # BTC lead (or self for BTC)
    return out


# ─────────────────────── batch-2 directional estimators ─────────────────
def donchian(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray,
             window: int) -> np.ndarray:
    """Donchian breakout position: (close - mid(channel)) / width.

    SIGNAL: sign — price breaking its own N-bar channel (trend Following).
    Causal: channel of the PAST window only (current close included in
    the comparison, channel excludes future bars by construction).
    """
    n = closes.size
    w = max(4, int(window))
    out = np.full(n, np.nan)
    if n <= w:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    wh = sliding_window_view(highs, w)          # wh[j] = highs[j:j+w]
    wl = sliding_window_view(lows, w)
    hh = wh.max(axis=1)
    ll = wl.min(axis=1)
    # channel over bars [i-w, i-1] -> use the window ending at i-1
    out[w:] = (closes[w:] - 0.5 * (hh[:-1] + ll[:-1])) / np.maximum(
        hh[:-1] - ll[:-1], 1e-12)
    return out


def rsi_series(closes: np.ndarray, window: int) -> np.ndarray:
    """Wilder RSI over ``window`` bars. SIGNAL: reversal direction
    ``-(rsi - 50)`` — oversold leans long, overbought leans short."""
    n = closes.size
    w = max(4, int(window))
    out = np.full(n, 50.0)
    if n <= w:
        return out
    delta = np.zeros(n)
    delta[1:] = np.diff(closes)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    # Wilder's smoothing via causal EMA (alpha = 1/w)
    alpha = 1.0 / w
    ag = np.zeros(n)
    al = np.zeros(n)
    ag[0], al[0] = gain[0], loss[0]
    # vectorised recursive filter (single pass, causal)
    one_m = 1.0 - alpha
    # use lfilter-style accumulation in chunks to stay fast
    from scipy.signal import lfilter
    ag = lfilter([alpha], [1, -one_m], gain, zi=[gain[0] * alpha])[0]
    al = lfilter([alpha], [1, -one_m], loss, zi=[loss[0] * alpha])[0]
    rs = ag / np.maximum(al, 1e-12)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[:w] = 50.0
    return out


def vwap_deviation(closes: np.ndarray, volumes: np.ndarray,
                   window: int) -> np.ndarray:
    """Close vs trailing VWAP, normalised by price. SIGNAL: sign —
    price holding above value (institutional bid) leans long."""
    n = closes.size
    w = max(4, int(window))
    pv = closes * np.nan_to_num(volumes, nan=0.0)
    cv = np.cumsum(np.nan_to_num(volumes, nan=0.0))
    cpv = np.cumsum(pv)
    s_v = np.empty(n)
    s_pv = np.empty(n)
    s_v[:] = cv
    s_pv[:] = cpv
    lo = np.clip(np.arange(n) - w, 0, None)
    cnt_v = cv[np.arange(n)] - cv[lo]
    cnt_pv = cpv[np.arange(n)] - cpv[lo]
    vwap = cnt_pv / np.where(cnt_v > 1e-9, cnt_v, np.nan)
    out = (closes - vwap) / np.maximum(closes, 1e-12)
    out[:w] = 0.0
    return np.nan_to_num(out, nan=0.0)


def streak_series(closes: np.ndarray, window: int) -> np.ndarray:
    """Signed streak: (up-bars - down-bars) over the trailing window.
    SIGNAL: sign — short-term continuation."""
    n = closes.size
    w = max(2, int(window))
    up = np.zeros(n)
    dn = np.zeros(n)
    if n < 2:
        return np.zeros(n)
    rise = (closes[1:] > closes[:-1]).astype(np.float64)
    fall = (closes[1:] < closes[:-1]).astype(np.float64)
    up[1:] = rise
    dn[1:] = fall
    cs_u = np.concatenate(([0.0], np.cumsum(up)))
    cs_d = np.concatenate(([0.0], np.cumsum(dn)))
    i = np.arange(n)
    lo = np.clip(i - w, 0, None)
    su = cs_u[i] - cs_u[lo]
    sd = cs_d[i] - cs_d[lo]
    out = (su - sd) / w
    out[:1] = 0.0
    return out


def session_drift_map(t: np.ndarray, closes: np.ndarray,
                      fit_frac: float = 0.5) -> np.ndarray:
    """Hour-of-day drift map fitted on the FIRST ``fit_frac`` of the tape
    only (strictly before any OOS bar), forward-applied everywhere.

    SIGNAL: sign(map[hour]) — the calendar drift of that session.
    No lookahead: the map never sees bars past the fit cut; the value at
    bar i uses only the clock (known in advance) and past-fitted stats.
    """
    n = closes.size
    out = np.zeros(n)
    if n < 100:
        return out
    cut = int(n * fit_frac)
    rets = np.zeros(n)
    rets[1:] = np.diff(np.log(np.maximum(closes, 1e-12)))
    hours = ((t // 3600) % 24).astype(np.int64)
    global_mu = float(np.mean(rets[1:cut]))
    sums = np.zeros(24)
    cnts = np.zeros(24)
    np.add.at(sums, hours[1:cut], rets[1:cut])
    np.add.at(cnts, hours[1:cut], 1.0)
    # shrink toward the global mean (min 200 samples per bucket)
    k = np.maximum(cnts, 200.0)
    mu = (sums + global_mu * 200.0) / k
    out = mu[hours]
    return out
