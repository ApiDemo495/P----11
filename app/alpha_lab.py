"""Alpha lab — the measurement rig behind every fusion upgrade.

This module exists so that a change to the live pipeline can be judged on
real Binance history instead of intuition.  It is deliberately free of
the app's runtime (no feed, no engine, no UI): it takes bars, builds
strictly causal features, labels them with the triple barrier, and scores
them with purged walk-forward validation.

Grounded in the literature this repo cites (see docs/ALPHA_RESEARCH.md):

  * order-flow imbalance / taker imbalance predicts crypto returns over
    hours, with the *persistent* component carrying the signal
    (arXiv 2607.09426 "quarter-hour effect"; arXiv 2602.00776 crypto
    microstructure SHAP study);
  * meta-labeling + triple barrier + purged & embargoed walk-forward
    (Lopez de Prado, AFML ch. 3/4/7);
  * probability calibration scored with Brier / ECE and a calibration
    slope, fitted on out-of-fold predictions only.

Everything here is pure NumPy + stdlib so it can be imported by the
service (to fit live calibrators) and by the CLI backtest alike.

Units: returns are fractional; "bp" means basis points of notional.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field

import numpy as np

# ─────────────────────────────────────────────────────────────────────
# bars
# ─────────────────────────────────────────────────────────────────────


@dataclass
class Bars:
    """OHLCV + the order-flow columns Binance publishes per bar."""

    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    quote_v: np.ndarray = field(default_factory=lambda: np.zeros(0))
    trades: np.ndarray = field(default_factory=lambda: np.zeros(0))
    taker_buy_v: np.ndarray = field(default_factory=lambda: np.zeros(0))
    taker_buy_qv: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __len__(self) -> int:
        return int(self.t.size)

    @property
    def has_flow(self) -> bool:
        return self.taker_buy_v.size == self.t.size and bool(
            np.any(self.taker_buy_v > 0))


def load_csv(path: str) -> Bars:
    """Read a cache file written by scripts/fetch_binance_mirror.py (row-aligned)."""
    cols: dict[str, list[float]] = {}
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        fields = [k for k in (r.fieldnames or []) if k is not None]
        for k in fields:
            cols[k] = []
        for row in r:
            for k in fields:
                val = row.get(k)
                if val in (None, ""):
                    cols[k].append(float("nan"))
                else:
                    try:
                        cols[k].append(float(val))
                    except ValueError:
                        cols[k].append(float("nan"))
    def arr(k: str) -> np.ndarray:
        return np.asarray(cols.get(k, []), dtype=float)
    return Bars(
        t=arr("t"), o=arr("o"), h=arr("h"), l=arr("l"), c=arr("c"),
        v=arr("v"), quote_v=arr("quote_v"), trades=arr("trades"),
        taker_buy_v=arr("taker_buy_v"), taker_buy_qv=arr("taker_buy_qv"))


def resample(bars: Bars, step: int) -> Bars:
    """Aggregate `step` consecutive bars (time-ordered, no gaps assumed)."""
    if step <= 1 or len(bars) < step:
        return bars
    n = len(bars) // step
    idx = np.arange(n) * step
    sl = lambda a, fn: (np.asarray([fn(a[i:i + step]) for i in idx])
                        if a.size == len(bars) else np.zeros(0))
    out = Bars(
        t=bars.t[idx],
        o=bars.o[idx],
        h=sl(bars.h, np.max),
        l=sl(bars.l, np.min),
        c=bars.c[idx + step - 1],
        v=sl(bars.v, np.sum),
        quote_v=sl(bars.quote_v, np.sum),
        trades=sl(bars.trades, np.sum),
        taker_buy_v=sl(bars.taker_buy_v, np.sum),
        taker_buy_qv=sl(bars.taker_buy_qv, np.sum))
    return out


# ─────────────────────────────────────────────────────────────────────
# small numeric helpers (no scipy dependency at runtime)
# ─────────────────────────────────────────────────────────────────────


def _safe(x: float) -> float:
    return float(x) if math.isfinite(x) else 0.0


def _z(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Standardise `x` using the mean/std of `ref` (the train fold)."""
    sd = float(np.std(ref)) or 1e-9
    return (x - float(np.mean(ref))) / sd

# [removed 2026-11-23] zscore — dead code: zero references anywhere


def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    n = a.size
    if n == 0:
        return a
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    # average ties
    sa = a[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + j + 1) / 2.0
        i = j
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 8 or y.size != x.size:
        return 0.0
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean(); ry -= ry.mean()
    d = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return _safe(float((rx * ry).sum()) / d) if d > 1e-12 else 0.0


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 8 or y.size != x.size:
        return 0.0
    xm, ym = x - x.mean(), y - y.mean()
    d = math.sqrt(float((xm * xm).sum()) * float((ym * ym).sum()))
    return _safe(float((xm * ym).sum()) / d) if d > 1e-12 else 0.0


def brier(p: np.ndarray, y: np.ndarray) -> float:
    if p.size == 0 or p.size != y.size:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error (equal-width bins)."""
    if p.size < 20:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total, n = 0.0, p.size
    for k in range(bins):
        m = (p >= edges[k]) & (p < edges[k + 1] if k < bins - 1
                               else p <= edges[k + 1])
        if not np.any(m):
            continue
        total += abs(float(p[m].mean()) - float(y[m].mean())) * float(m.sum())
    return total / n


def calib_slope(p: np.ndarray, y: np.ndarray) -> float:
    """Slope of the reliability line: y ~ a + b·p on logit pairs.

    b = 1 perfectly calibrated, b < 1 overconfident (the common case:
    stated 0.62 realises 0.54), b > 1 underconfident.
    """
    if p.size < 30 or y.size != p.size:
        return float("nan")
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    lp = np.log(pc / (1 - pc))
    if float(np.std(lp)) < 1e-9:
        return float("nan")
    return pearson(lp, y.astype(float))


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1 - eps)
    return np.log(pc / (1 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0,
                 iters: int = 40) -> tuple[np.ndarray, float]:
    """IRLS logistic regression (adds an intercept). Deterministic."""
    n, k = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(k + 1)
    for _ in range(iters):
        p = sigmoid(Xb @ w)
        W = np.clip(p * (1 - p), 1e-6, None)
        g = Xb.T @ (p - y) + l2 * np.r_[0.0, w[1:]]
        H = (Xb * W[:, None]).T @ Xb + l2 * np.eye(k + 1)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return w[1:], float(w[0])

# [removed 2026-11-23] fit_ridge — dead code: zero references anywhere


def isotonic_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators. Returns (knots_x, knots_y) increasing."""
    if x.size == 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order].astype(float)
    w = np.ones_like(ys)
    vy, vw, vx = [], [], []
    for i in range(ys.size):
        cy, cw, cx = ys[i], w[i], [xs[i]]
        while vy and cy < vy[-1]:
            py = vy.pop(); pw = vw.pop(); px = vx.pop()
            cy = (cy * cw + py * pw) / (cw + pw)
            cw += pw
            cx = px + cx
        vy.append(cy); vw.append(cw); vx.append(cx)
    ky = np.asarray(vy, dtype=float)
    kx = np.asarray([float(np.mean(v)) for v in vx], dtype=float)
    return kx, ky


def isotonic_apply(kx: np.ndarray, ky: np.ndarray, x: np.ndarray) -> np.ndarray:
    if kx.size == 0:
        return np.full_like(x, 0.5, dtype=float)
    return np.interp(np.clip(x, kx[0], kx[-1]), kx, ky)


# ─────────────────────────────────────────────────────────────────────
# features — every value at index i uses bars[:i+1] only
# ─────────────────────────────────────────────────────────────────────

FEATURE_NAMES = (
    "mom_z",        # multi-horizon momentum z
    "eff_ratio",    # trend efficiency (1 clean trend, 0 chop)
    "vol_regime",   # short/long realised vol ratio - 1
    "jump_ratio",   # 1 - BV/RV  (jump share of variance)
    "taker_imb",    # EWMA taker imbalance in [-1,1]
    "taker_persist",  # sign-persistence of taker imbalance
    "trade_size",   # large-print asymmetry (signed)
    "vwap_dev",     # close vs volume-weighted price, in σ
    "liquidity",    # quote volume vs its median (liquidity vacuum < 1)
    "range_pos",    # position inside the rolling range, centred
    "season_sin",   # intraday clock phase (quarter-hour effect family)
    "season_cos",
    "xasset",       # market leader's recent return, contrarian
)

TA_FEATURES = ("mom_z", "eff_ratio", "range_pos", "vol_regime", "season_sin",
               "season_cos")
# Thesis sign prior — scoped strictly to 1h–4h short-horizon mean-reversion
# diagnostics in `alpha_lab` (NOT the daily/multi-day trend-following
# `tsmom_engine.py` / `trigger_engine.py` live sleeves, where momentum and
# order-flow confirm direction). Historical reference: `backtest/results/ALPHA_LAB.md`.
# +1 means "keep the sign", -1 means "reversed at 1h–4h". Every live use is
# scored by how often the sign held out-of-sample (see sign_stability).
SIGN_PRIOR = {
    "mom_z": -1.0,        # 3/12/48-bar momentum → reversal
    "eff_ratio": -1.0,    # a clean trend this hour tends to give back
    "range_pos": -1.0,    # top of the range → mean revert
    "vol_regime": -1.0,   # vol expansion → fade
    "jump_ratio": +1.0,   # jump-dominated variance → continuation
    "taker_imb": -1.0,    # aggressive buying → contrarian
    "taker_persist": -1.0,
    "trade_size": +1.0,   # large prints confirm the bar's direction
    "vwap_dev": -1.0,     # stretched off VWAP → revert
    "liquidity": -1.0,    # volume spike → fade
    "season_sin": +1.0,
    "season_cos": +1.0,
    "xasset": -1.0,       # market leader's move → contrarian (validated)
}
# the cross-asset spillover feature: the market leader's recent return,
# used contrarian for every asset (validated on all four).
XASSET_SIGN = -1.0
XASSET_BARS = 6
FLOW_FEATURES = ("taker_imb", "taker_persist", "trade_size", "vwap_dev",
                 "liquidity", "jump_ratio")


def _ewma(a: np.ndarray, halflife: float) -> float:
    if a.size == 0:
        return 0.0
    lam = 0.5 ** (1.0 / max(1e-9, halflife))
    w = lam ** np.arange(a.size)[::-1]
    w = w / w.sum()
    return float((a * w).sum())


def build_features(bars: Bars, need: int = 200,
                   market: Bars | None = None,
                   stride: int = 1) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return (features [n, 12], forward-ready index list, bar index list).

    Rows start at `need` and stop 1 bar before the end so a horizon label
    can still be attached by the caller.
    """
    c = bars.c
    r = np.zeros_like(c)
    r[1:] = np.diff(c) / np.maximum(c[:-1], 1e-12)
    tb = bars.taker_buy_v if bars.has_flow else np.zeros_like(c)
    vol = np.maximum(bars.v, 1e-12)
    tr = np.maximum(bars.trades, 1e-12) if bars.trades.size == c.size else np.full_like(c, 1e-12)
    qv = bars.quote_v if bars.quote_v.size == c.size else np.zeros_like(c)
    rows, idxs = [], []
    hours = None
    if bars.t.size == c.size:
        t_sec = np.where(bars.t > 1e14, bars.t / 1e6,
                         np.where(bars.t > 1e11, bars.t / 1000.0, bars.t))
        hours = (t_sec // 3600) % 24
    hf = bars.has_flow          # hoisted: the property rescans 350k bars
    avg_sz_arr = vol / tr       # hoisted: O(N) instead of O(N^2) inside loop
    _W = 96
    if len(bars) > _W + 1:
        from numpy.lib.stride_tricks import sliding_window_view as _swv
        _qv_med = np.median(_swv(np.maximum(qv, 0.0), _W), axis=1)
        _sz_med = np.median(_swv(avg_sz_arr, _W), axis=1)
    else:
        _qv_med = _sz_med = None
    for i in range(need, len(bars) - 1, max(1, stride)):
        w24 = r[i - 23:i + 1]
        sd24 = float(np.std(w24)) or 1e-9
        # momentum: 3 / 12 / 48 bar returns scaled by their own vol
        m3 = _safe((c[i] / c[i - 3] - 1) / (sd24 * math.sqrt(3)))
        m12 = _safe((c[i] / c[i - 12] - 1) / (sd24 * math.sqrt(12)))
        m48 = _safe((c[i] / c[i - 48] - 1) / (sd24 * math.sqrt(48)))
        mom_z = (m3 + m12 + m48) / 3.0
        # efficiency ratio over 24 bars
        seg = c[i - 24:i + 1]
        net = abs(seg[-1] - seg[0])
        path = float(np.abs(np.diff(seg)).sum()) or 1e-12
        eff = net / path
        # vol regime
        sd96 = float(np.std(r[i - 95:i + 1])) or 1e-9
        vol_reg = sd24 / sd96 - 1.0
        # bipower variation vs realised variance (jump separation)
        rr = np.abs(r[i - 23:i + 1])
        bv = float(np.mean(rr[1:] * rr[:-1])) * (math.pi / 2.0) if rr.size > 2 else 0.0
        rv = float(np.mean(w24 ** 2))
        jump = 1.0 - (bv / rv if rv > 1e-18 else 1.0)
        jump = float(np.clip(jump, -1.0, 1.0))
        # taker imbalance
        imb_hist = (2.0 * tb[i - 23:i + 1] / vol[i - 23:i + 1] - 1.0
                    if hf else np.zeros(24))
        ti = _ewma(imb_hist, 6.0)
        persist = float(np.mean(np.sign(imb_hist[-12:])))
        # large-print asymmetry: avg trade size (volume / trades) now vs 96-bar median
        tsz = float(np.mean(avg_sz_arr[i - 5:i + 1]))
        tsz_med = (float(_sz_med[i - _W]) if _sz_med is not None and i - _W >= 0
                   else float(np.median(avg_sz_arr[max(0, i - 96):i + 1]))) or 1e-12
        size_rel = math.log(max(tsz, 1e-12) / tsz_med)
        trade_size = _safe(math.tanh(size_rel) * math.copysign(1.0, r[i] or 1.0))
        # volume-weighted price deviation
        if qv[i] > 0 and vol[i] > 0:
            vwap = qv[i] / vol[i]
            vwap_dev = _safe((c[i] / vwap - 1.0) / sd24)
        else:
            vwap_dev = 0.0
        # liquidity vacuum
        qmed = (float(_qv_med[i - _W]) if _qv_med is not None and i - _W >= 0
                else float(np.median(qv[max(0, i - 96):i + 1]))) or 1e-12
        liq = _safe(math.log(max(qv[i], 1e-9) / qmed))
        # range position
        hi = float(np.max(bars.h[i - 23:i + 1]))
        lo = float(np.min(bars.l[i - 23:i + 1]))
        rng = hi - lo
        rpos = _safe(((c[i] - lo) / rng - 0.5) * 2.0) if rng > 1e-12 else 0.0
        if hours is not None:
            frac = (bars.t[i] % 86400) / 86400.0
            s_sin, s_cos = math.sin(2 * math.pi * frac), math.cos(2 * math.pi * frac)
        else:
            s_sin = s_cos = 0.0
        if market is not None and market.t.size:
            k = int(np.searchsorted(market.t, bars.t[i], side="right")) - 1
            if k < XASSET_BARS:
                # Strict causality: never clamp missing early history forward
                xa = 0.0
            else:
                k = min(k, market.t.size - 1)
                m_seg = market.c[max(0, k - 95):k + 1]
                m_r = (np.diff(m_seg) / np.maximum(m_seg[:-1], 1e-12)
                       if m_seg.size >= 10 else np.zeros(1))
                m_sd = float(np.std(m_r)) or sd96
                xa = _safe((market.c[k] / market.c[k - XASSET_BARS] - 1.0)
                           / (m_sd * math.sqrt(XASSET_BARS)))
        else:
            xa = 0.0
        rows.append([mom_z, eff, vol_reg, jump, ti, persist, trade_size,
                     vwap_dev, liq, rpos, s_sin, s_cos, xa])
        idxs.append(i)
    X = np.asarray(rows, dtype=float)
    # Winsorise at FIXED bounds. (Full-sample percentiles would leak the
    # future into a past row — the causality test in tests/test_alpha_lab
    # pins this: truncating the tape must not change an earlier row.)
    if X.size:
        X = np.clip(X, -6.0, 6.0)
    return X, np.asarray(idxs, dtype=int), idxs


# ─────────────────────────────────────────────────────────────────────
# triple barrier
# ─────────────────────────────────────────────────────────────────────


def triple_barrier(bars: Bars, i: int, horizon: int,
                   pt_frac: float, sl_frac: float,
                   direction: int = 1) -> dict:
    """Direction-aware first-touch settlement; SL ALWAYS wins ties for both sides.

    Earlier code checked ``l <= dn`` before ``h >= up`` and returned ``-1``
    regardless of trade side, letting shorts win every ambiguous dual-barrier
    candle while longs lost them (and giving shorts inverted R:R).
    """
    if direction not in (-1, 1):
        raise ValueError(f"direction must be -1 or 1, got {direction!r}")
    entry = float(bars.c[i])
    end = min(i + horizon, len(bars) - 1)
    if direction == 1:
        tp_px = entry * (1.0 + pt_frac)
        sl_px = entry * (1.0 - sl_frac)
        for j in range(i + 1, end + 1):
            hit_sl = bars.l[j] <= sl_px
            hit_tp = bars.h[j] >= tp_px
            if hit_sl:
                return {"label": -1, "ret": -sl_frac, "bars": j - i,
                        "barrier": "sl", "ambiguous": bool(hit_tp)}
            if hit_tp:
                return {"label": 1, "ret": pt_frac, "bars": j - i,
                        "barrier": "tp", "ambiguous": False}
        px = float(bars.c[end])
        signed_ret = px / entry - 1.0
        return {"label": int(np.sign(signed_ret)), "ret": signed_ret,
                "bars": end - i, "barrier": "time", "ambiguous": False}
    # Short: TP below entry, SL above entry; SL still checked first.
    tp_px = entry * (1.0 - pt_frac)
    sl_px = entry * (1.0 + sl_frac)
    for j in range(i + 1, end + 1):
        hit_sl = bars.h[j] >= sl_px
        hit_tp = bars.l[j] <= tp_px
        if hit_sl:
            return {"label": -1, "ret": -sl_frac, "bars": j - i,
                    "barrier": "sl", "ambiguous": bool(hit_tp)}
        if hit_tp:
            return {"label": 1, "ret": pt_frac, "bars": j - i,
                    "barrier": "tp", "ambiguous": False}
    px = float(bars.c[end])
    signed_ret = 1.0 - px / entry
    return {"label": int(np.sign(signed_ret)), "ret": signed_ret,
            "bars": end - i, "barrier": "time", "ambiguous": False}


def vol_sigma(bars: Bars, i: int, horizon: int, lookback: int = 200) -> float:
    """Realised vol scaled to `horizon` bars, from bars[:i+1] only."""
    a = max(1, i - lookback)
    seg = bars.c[a:i + 1]
    if seg.size < 10:
        return 0.0
    r = np.diff(seg) / np.maximum(seg[:-1], 1e-12)
    sd = float(np.std(r))
    return sd * math.sqrt(max(1, horizon))


# ─────────────────────────────────────────────────────────────────────
# purged walk-forward
# ─────────────────────────────────────────────────────────────────────


def purged_folds(n: int, folds: int = 4, embargo: int = 0,
                 min_train: float = 0.3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-only splits with an embargo gap at each seam."""
    out = []
    start = int(n * min_train)
    if start < 30:
        return out
    edges = np.linspace(start, n, folds + 1).astype(int)
    for k in range(folds):
        te0, te1 = int(edges[k]), int(edges[k + 1])
        tr1 = max(0, te0 - embargo)
        if te1 - te0 < 10:
            continue
        out.append((np.arange(0, tr1), np.arange(te0, te1)))
    return out


# ─────────────────────────────────────────────────────────────────────
# the evaluation itself
# ─────────────────────────────────────────────────────────────────────


def evaluate_symbol(bars: Bars, horizon: int, friction_bps: float = 12.0,
                    floor: float = 0.35, market: Bars | None = None) -> dict:
    """Before vs after on one asset/horizon, purged walk-forward.

    BEFORE  the app's current tilt: an equal-weight technical composite
            (momentum + efficiency + range position) with the signs as
            published, confidence = |composite|/3, fixed 2:1 vol barriers.
    AFTER   the thesis-signed composite: every feature multiplied by its
            validated sign prior (short-horizon reversal, jump
            continuation, contrarian taker flow, cross-asset spillover),
            z-scored on the train fold, equal-weighted (nothing to
            over-fit), with a meta-label success filter, isotonic
            confidence calibration and vol-scaled barrier multiples
            chosen on the train fold.

    All reported numbers are out-of-fold: each fold trains on its own
    past only and an embargo of `horizon` bars sits at every seam.
    """
    X, idx, _ = build_features(bars, market=market)
    if X.shape[0] < 300:
        return {"n": int(X.shape[0]), "error": "not enough bars"}
    names = list(FEATURE_NAMES)
    col = {n: k for k, n in enumerate(names)}
    ta_cols = [col[n] for n in TA_FEATURES]
    prior = np.asarray([SIGN_PRIOR.get(n, 1.0) for n in names])

    fwd = np.zeros(idx.size)
    for k, i in enumerate(idx):
        j = min(int(i) + horizon, len(bars) - 1)
        fwd[k] = bars.c[j] / bars.c[int(i)] - 1.0
    sig = np.asarray([vol_sigma(bars, int(i), horizon) for i in idx])
    y_up = (fwd > 0).astype(float)

    folds = purged_folds(X.shape[0], folds=5, embargo=horizon)
    if not folds:
        return {"n": int(X.shape[0]), "error": "not enough folds"}

    oos = {"before": [], "after": [], "p_corr": [], "y": [], "fwd": [],
           "sig": [], "idx": [], "kpt": [], "ksl": [], "barriers": []}
    sign_hold: dict[str, list[int]] = {n: [] for n in names}
    feat_ic: dict[str, list[float]] = {n: [] for n in names}
    for tr, te in folds:
        if tr.size < 150 or te.size < 30:
            continue
        Z = np.column_stack([_z(X[:, c], X[tr, c]) for c in range(X.shape[1])])
        # ── BEFORE: published momentum tilt, equal weight ──
        before = Z[:, ta_cols].mean(axis=1)
        # ── AFTER: prior-anchored IC weighting ──
        def _fit_wnorm(rows_idx: np.ndarray) -> tuple[np.ndarray, list[float], list[int]]:
            w_arr = np.zeros(len(names))
            ics, holds = [], []
            for c_i in range(len(names)):
                ic_i = spearman(X[rows_idx, c_i], fwd[rows_idx])
                ag_i = ic_i * prior[c_i]
                w_arr[c_i] = prior[c_i] * max(0.0, ag_i)
                ics.append(ic_i)
                holds.append(1 if ag_i > 0 else 0)
            if np.abs(w_arr).sum() < 1e-9:
                w_arr = prior.copy()
            return w_arr / np.abs(w_arr).sum(), ics, holds

        wnorm, fold_ics, fold_holds = _fit_wnorm(tr)
        for c, nm in enumerate(names):
            sign_hold[nm].append(fold_holds[c])
            feat_ic[nm].append(fold_ics[c])
        after = Z @ wnorm

        # meta-label: inner chronological split so isotonic calibration sees
        # genuinely out-of-sample scores (not weights fitted on the same rows).
        cut = max(60, int(tr.size * 0.7))
        if tr.size - cut >= 30:
            tr_in, val_in = tr[:cut], tr[cut:]
            w_in, _, _ = _fit_wnorm(tr_in)
            af_val = Z[val_in] @ w_in
            ok_val = ((np.sign(af_val) * np.sign(fwd[val_in])) > 0).astype(float)
            kx, ky = isotonic_fit(np.abs(af_val), ok_val)
        else:
            ok_tr = ((np.sign(after[tr]) * np.sign(fwd[tr])) > 0).astype(float)
            kx, ky = isotonic_fit(np.abs(after[tr])[:cut], ok_tr[:cut])
        p_te = isotonic_apply(kx, ky, np.abs(after[te]))

        # barriers chosen on the most recent train-fold slice, net of friction
        fee_frac = float(friction_bps) / 1e4
        best = (2.0, 1.0, -1e18)
        tr_opt = tr[-min(250, tr.size):]
        for kpt in (1.0, 1.5, 2.0, 2.5):
            for ksl in (0.75, 1.0, 1.5):
                ev = 0.0
                for j in tr_opt:
                    if after[j] == 0:
                        continue
                    d = 1 if after[j] > 0 else -1
                    tbj = triple_barrier(bars, int(idx[j]), horizon,
                                         max(1e-5, kpt * sig[j]),
                                         max(1e-5, ksl * sig[j]),
                                         direction=d)
                    ev += tbj["ret"] - fee_frac
                if ev > best[2]:
                    best = (kpt, ksl, ev)
        oos["before"].extend(before[te].tolist())
        oos["after"].extend(after[te].tolist())
        oos["p_corr"].extend(p_te.tolist())
        oos["y"].extend(y_up[te].tolist())
        oos["fwd"].extend(fwd[te].tolist())
        oos["sig"].extend(sig[te].tolist())
        oos["idx"].extend(idx[te].tolist())
        oos["kpt"].extend([best[0]] * len(te))
        oos["ksl"].extend([best[1]] * len(te))
        oos["barriers"].append((best[0], best[1]))

    if not oos["y"]:
        return {"n": int(X.shape[0]), "error": "no out-of-fold rows"}

    bf = np.asarray(oos["before"]); af = np.asarray(oos["after"])
    p_corr = np.asarray(oos["p_corr"]); y = np.asarray(oos["y"])
    fw = np.asarray(oos["fwd"]); sg = np.asarray(oos["sig"])
    ix = np.asarray(oos["idx"])
    kpt_arr = np.asarray(oos["kpt"], dtype=float)
    ksl_arr = np.asarray(oos["ksl"], dtype=float)
    up = y > 0.5

    def sign_acc(score, mask=None):
        m = (np.ones(y.size, bool) if mask is None else mask) & (score != 0)
        return float(np.mean((score[m] > 0) == up[m])) if np.any(m) else float("nan")

    def p_up(score, pc=None):
        base = np.clip(0.5 + 0.5 * np.tanh(score / 2.0), 0.02, 0.98)
        if pc is None:
            return base
        p = np.clip(pc, 0.02, 0.98)
        return np.where(score > 0, p, np.where(score < 0, 1.0 - p, 0.5))

    def ev_bp(score, kpt=None, ksl=None, mask=None, cost=True):
        m = (np.ones(y.size, bool) if mask is None else mask) & (score != 0)
        ii = np.nonzero(m)[0]
        if ii.size == 0:
            return float("nan")
        tot = 0.0
        for j in ii:
            d = 1 if score[j] > 0 else -1
            kp_j = float(kpt if kpt is not None else kpt_arr[j])
            ks_j = float(ksl if ksl is not None else ksl_arr[j])
            tbj = triple_barrier(bars, int(ix[j]), horizon,
                                 max(1e-5, kp_j * sg[j]), max(1e-5, ks_j * sg[j]),
                                 direction=d)
            tot += tbj["ret"]
        bp = tot / ii.size * 1e4
        return bp - (friction_bps if cost else 0.0)

    ks = oos["barriers"] or [(2.0, 1.0)]
    kpt_f = float(np.median([k[0] for k in ks]))
    ksl_f = float(np.median([k[1] for k in ks]))
    conf_b = np.abs(bf) / 3.0
    hi_b = conf_b >= floor
    conf_a = np.abs(af) / 3.0
    hi_a = conf_a >= floor
    gate = hi_a & (p_corr >= 0.52)

    return {
        "n": int(y.size),
        "horizon": horizon,
        "base_rate": float(np.mean(y)),
        "before": {
            "sign_acc": sign_acc(bf), "ic": spearman(bf, fw),
            "brier": brier(p_up(bf), y), "slope": calib_slope(p_up(bf), y),
            "ev_bp": ev_bp(bf, 2.0, 1.0, cost=True),
            "ev_bp_nocost": ev_bp(bf, 2.0, 1.0, cost=False),
        },
        "before_hi": {
            "n": int(hi_b.sum()), "sign_acc": sign_acc(bf, hi_b),
            "ev_bp": ev_bp(bf, 2.0, 1.0, hi_b),
        },
        "after": {
            "sign_acc": sign_acc(af), "ic": spearman(af, fw),
            "brier": brier(p_up(af, p_corr), y), "slope": calib_slope(p_up(af, p_corr), y),
            "p_corr_mean": float(np.mean(p_corr)),
            "ev_bp": ev_bp(af, cost=True),
            "ev_bp_nocost": ev_bp(af, cost=False),
        },
        "after_gated": {
            "n": int(gate.sum()), "sign_acc": sign_acc(af, gate),
            "coverage": float(np.mean(gate)),
            "ev_bp": ev_bp(af, mask=gate),
        },
        "calib": {
            "raw_brier": brier(p_up(af), y),
            "iso_brier": brier(p_up(af, p_corr), y),
            "iso_ece": ece(p_up(af, p_corr), y),
            "iso_slope": calib_slope(p_up(af, p_corr), y),
            "base_rate": float(np.mean(y)),
            "baseline_brier": float(np.mean(y) * (1 - np.mean(y))),
        },
        "barriers": {"k_pt": kpt_f, "k_sl": ksl_f},
        "sign_stability": {n: (float(np.mean(v)) if v else 0.0)
                           for n, v in sign_hold.items()},
        "feature_ic": {n: (float(np.mean(v)) if v else 0.0)
                       for n, v in feat_ic.items()},
        "ic_ta": float(np.mean([abs(v) for v in feat_ic_get(feat_ic, TA_FEATURES)])),
        "ic_flow": float(np.mean([abs(v) for v in feat_ic_get(feat_ic, FLOW_FEATURES)])),
    }


def feat_ic_get(feat_ic: dict[str, list[float]], names) -> list[float]:
    out = []
    for n in names:
        v = feat_ic.get(n) or []
        if v:
            out.append(float(np.mean(v)))
    return out


# ═════════════════════════════════════════════════════════════════════
# DEEP MODE — microstructure ensemble, cost-aware filter, dynamic geometry
# ═════════════════════════════════════════════════════════════════════

# Prior signs for the microstructure block. Contrast with the TA block:
#   * OFI/taker flow and trade-size sweeps are CONTRARIAN at these
#     horizons (validated in the 1h audit and re-checked per fold here);
#   * VPIN / Kyle λ / Amihud are NOT direction calls — they are cost and
#     toxicity states, so they enter as *scaled* regime terms (their sign
#     is fixed by theory: higher toxicity ⇒ less tradable, i.e. −1 when
#     multiplied by the direction of flow pressure);
#   * Hawkes branching is a cascade flag → continuation of the current
#     imbalance, sign +1 on the signed flow.
MICRO_PRIOR = {
    "ofi": -1.0,
    "ofi_persist": -1.0,
    "ofi_long": -1.0,
    "vpin": -1.0,        # toxic windows → fade the pressure
    "kyle": -1.0,        # thin book → fade
    "amihud": -1.0,
    "size_skew": +1.0,   # large sweeps confirm the side they hit
    "hawkes": +1.0,
}


def _micro_row(bars, i: int) -> np.ndarray:
    """One microstructure feature row (see app/micro_alpha.py)."""
    from .micro_alpha import MICRO_NAMES as _MN
    from .micro_alpha import features as _mf
    f = _mf(bars, i)
    return np.asarray([f[k] for k in _MN], dtype=float)


def build_matrix(bars, horizon: int, market=None, need: int = 240,
                 micro=True, stride: int = 1) -> dict:
    """Feature matrix + labels for one lane, all causal.

    Returns arrays: X (n×k), names, idx, fwd, sigma (realised vol scaled to
    the horizon), hurdle_bps (adaptive friction per row).
    """
    from .micro_alpha import MICRO_NAMES as _MN
    from .micro_alpha import friction_bps as _fric
    base_X, idx, _ = build_features(bars, need=need, market=market,
                                    stride=max(1, stride))
    names = list(FEATURE_NAMES)
    cols = [base_X]
    if micro:
        M = np.asarray([_micro_row(bars, int(i)) for i in idx], dtype=float)
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
        cols.append(M)
        names = names + list(_MN)
    X = np.hstack(cols)
    fwd = np.zeros(idx.size)
    sig = np.zeros(idx.size)
    hur = np.zeros(idx.size)
    for k, i in enumerate(idx):
        j = min(int(i) + horizon, len(bars) - 1)
        fwd[k] = bars.c[j] / bars.c[int(i)] - 1.0
        sig[k] = vol_sigma(bars, int(i), horizon)
        hur[k] = _fric(bars, int(i))
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -8, 8)
    prior = np.asarray([SIGN_PRIOR.get(n, 0.0) for n in names])
    mp = np.asarray([MICRO_PRIOR.get(n, 0.0) for n in names])
    prior = np.where(prior != 0.0, prior, mp)
    prior = np.where(prior != 0.0, prior, 1.0)
    return {"X": X, "names": names, "idx": idx, "fwd": fwd, "sigma": sig,
            "hurdle": hur, "prior": prior}


def evaluate_deep(bars, horizon: int, tf: str = "TF1",
                  friction_bps: float | None = None, market=None,
                  gate_p: float = 0.50, friction_mult: float = 3.0,
                  folds: int = 5, stride: int = 1,
                  gate_top: float = 0.20) -> dict:
    """Deep before/after for one lane.

    BEFORE  equal-weight technical blend (momentum signs), fixed 2:1
            vol barriers, fixed 12 bp friction, no filter.
    AFTER   noise-screened prior-signed ridge ensemble over TA + flow +
            microstructure, adaptive friction (Kyle λ), cost-aware
            meta-label P(net > hurdle), tradability gate
            `|score|·σ ≥ friction_mult × hurdle`, and barrier multiples
            fitted on the train fold only.
    """
    from .ensemble import (
        apply_platt,
        fit_platt,
        ic_weights,
        zscore_train,
    )
    m = build_matrix(bars, horizon, market=market, stride=stride)
    X, names, idx = m["X"], m["names"], m["idx"]
    fwd, sig, hurdle, prior = m["fwd"], m["sigma"], m["hurdle"], m["prior"]
    if X.shape[0] < 500:
        return {"error": f"only {X.shape[0]} rows", "n": int(X.shape[0])}
    floor = float(friction_bps if friction_bps is not None else 12.0)

    ta_cols = [names.index(n) for n in TA_FEATURES if n in names]
    from .micro_alpha import MICRO_NAMES as _MN
    flow_cols = [names.index(n) for n in tuple(FLOW_FEATURES) + tuple(_MN)
                 if n in names]
    folds_idx = purged_folds(X.shape[0], folds=folds, embargo=horizon)
    if not folds_idx:
        return {"error": "not enough folds", "n": int(X.shape[0])}

    oos = {k: [] for k in ("before", "after", "p_net", "y", "y_net", "fwd", "sig",
                           "hurdle", "idx", "trade")}
    kept_counts: dict[str, int] = {}
    feat_ic_sum: dict[str, list[float]] = {n: [] for n in names}
    band_used = []
    barrier_choices = []
    for tr, te in folds_idx:
        Z = zscore_train(X, tr)
        # ── BEFORE: equal-weight technical blend ──
        before = Z[:, ta_cols].mean(axis=1)
        # ── AFTER: pruned, prior-signed, ridge ensemble ──
        fit = ic_weights(Z[tr], fwd[tr], prior, n_eff=tr.size)
        after = Z @ fit["w"]
        band_used.append(fit["band"])
        for c, nm in enumerate(names):
            feat_ic_sum[nm].append(float(fit["ic"][c]))
        for c in fit["kept"]:
            kept_counts[names[c]] = kept_counts.get(names[c], 0) + 1
        # ── barrier multiples chosen on the train fold ──
        best = (2.0, 1.0, -1e18)
        for kpt in (1.0, 1.5, 2.0):
            for ksl in (0.75, 1.0, 1.5):
                ev = 0.0
                for j in tr[-min(250, tr.size):]:
                    if after[j] == 0:
                        continue
                    d = 1 if after[j] > 0 else -1
                    tb = triple_barrier(bars, int(idx[j]), horizon,
                                        max(1e-5, kpt * sig[j]),
                                        max(1e-5, ksl * sig[j]),
                                        direction=d)
                    ev += tb["ret"] * 1e4 - max(floor, hurdle[j])
                if ev > best[2]:
                    best = (kpt, ksl, ev)
        barrier_choices.append((best[0], best[1]))
        # ── cost-aware meta-label: P(triple-barrier net > 0 | micro state) ──
        y_net = np.zeros(tr.size, dtype=float)
        for ii_loc, j in enumerate(tr):
            if after[j] == 0:
                continue
            d = 1 if after[j] > 0 else -1
            tb = triple_barrier(bars, int(idx[j]), horizon,
                                max(1e-5, best[0] * sig[j]),
                                max(1e-5, best[1] * sig[j]),
                                direction=d)
            y_net[ii_loc] = 1.0 if (tb["ret"] * 1e4 - max(floor, hurdle[j])) > 0.0 else 0.0
        # Test-fold triple-barrier target matching fit_platt exactly (fixes label mismatch)
        y_net_te = np.zeros(te.size, dtype=float)
        for ii_loc, j in enumerate(te):
            if after[j] == 0:
                continue
            d = 1 if after[j] > 0 else -1
            tb = triple_barrier(bars, int(idx[j]), horizon,
                                max(1e-5, best[0] * sig[j]),
                                max(1e-5, best[1] * sig[j]),
                                direction=d)
            y_net_te[ii_loc] = 1.0 if (tb["ret"] * 1e4 - max(floor, hurdle[j])) > 0.0 else 0.0
        feats_tr = Z[tr][:, flow_cols + ta_cols]
        feats_all = Z[:, flow_cols + ta_cols]
        # Inner chronological split refits ic_weights on tr[:inner_cut] only
        # so fold_top has zero leak from tr[inner_cut:].
        inner_cut = max(60, int(tr.size * 0.7))
        if tr.size - inner_cut >= 30:
            tr_in = tr[:inner_cut]
            val_in = tr[inner_cut:]
            Z_in = zscore_train(X, tr_in)
            fit_in = ic_weights(Z_in[tr_in], fwd[tr_in], prior, n_eff=tr_in.size)
            after_in = Z_in @ fit_in["w"]
            y_net_in = np.zeros(tr_in.size, dtype=float)
            for ii_loc, j in enumerate(tr_in):
                if after_in[j] == 0:
                    continue
                d_in = 1 if after_in[j] > 0 else -1
                tb_in = triple_barrier(bars, int(idx[j]), horizon,
                                       max(1e-5, best[0] * sig[j]),
                                       max(1e-5, best[1] * sig[j]),
                                       direction=d_in)
                y_net_in[ii_loc] = 1.0 if (tb_in["ret"] * 1e4 - max(floor, hurdle[j])) > 0.0 else 0.0
            wc_in, bc_in = fit_platt(Z_in[tr_in][:, flow_cols + ta_cols], y_net_in, l2=6.0)
            p_in_val = apply_platt(Z_in[val_in][:, flow_cols + ta_cols], wc_in, bc_in)
            val_tradable = (sig[val_in] * 1e4) >= (friction_mult * hurdle[val_in])
            fold_top = (float(np.quantile(p_in_val[val_tradable], 1.0 - gate_top))
                        if np.any(val_tradable) else 1.0)
        else:
            fold_top = gate_p
        wc, bc = fit_platt(feats_tr, y_net, l2=6.0)
        p_net_all = apply_platt(feats_all, wc, bc)
        tradable = (sig[te] * 1e4) >= (friction_mult * hurdle[te])
        fold_gate = tradable & (p_net_all[te] >= max(gate_p, fold_top))
        oos["before"].extend(before[te].tolist())
        oos["after"].extend(after[te].tolist())
        oos["p_net"].extend(p_net_all[te].tolist())
        oos["y"].extend((fwd[te] > 0).tolist())
        oos["y_net"].extend(y_net_te.tolist())
        oos["fwd"].extend(fwd[te].tolist())
        oos["sig"].extend(sig[te].tolist())
        oos["hurdle"].extend(hurdle[te].tolist())
        oos["idx"].extend(idx[te].tolist())
        oos["trade"].extend(tradable.tolist())
        oos.setdefault("gate", []).extend(fold_gate.tolist())
        oos.setdefault("kpt", []).extend([best[0]] * len(te))
        oos.setdefault("ksl", []).extend([best[1]] * len(te))
        oos.setdefault("sigma_bps", []).extend((sig[te] * 1e4).tolist())

    bf = np.asarray(oos["before"]); af = np.asarray(oos["after"])
    pn = np.asarray(oos["p_net"]); y = np.asarray(oos["y"], dtype=float)
    y_net_oos = np.asarray(oos["y_net"], dtype=float)
    fw = np.asarray(oos["fwd"]); sg = np.asarray(oos["sig"])
    hu = np.asarray(oos["hurdle"]); ix = np.asarray(oos["idx"])
    kpt_arr = np.asarray(oos["kpt"], dtype=float)
    ksl_arr = np.asarray(oos["ksl"], dtype=float)
    gate = np.asarray(oos["gate"], dtype=bool)
    up = y > 0.5

    def acc(s, mask=None):
        mm = (np.ones(y.size, bool) if mask is None else mask) & (s != 0)
        return float(np.mean((s[mm] > 0) == up[mm])) if np.any(mm) else float("nan")

    def ev(s, mask=None, k_p=None, k_s=None):
        mm = (np.ones(y.size, bool) if mask is None else mask) & (s != 0)
        ii = np.nonzero(mm)[0]
        if ii.size == 0:
            return float("nan")
        tot = 0.0
        for j in ii:
            d = 1 if s[j] > 0 else -1
            kp_j = float(k_p if k_p is not None else kpt_arr[j])
            ks_j = float(k_s if k_s is not None else ksl_arr[j])
            tb = triple_barrier(bars, int(ix[j]), horizon,
                                max(1e-5, kp_j * sg[j]), max(1e-5, ks_j * sg[j]),
                                direction=d)
            tot += tb["ret"] * 1e4 - max(floor, hu[j])
        return float(tot / ii.size)

    trade = np.asarray(oos["trade"], dtype=bool)
    kpt = float(np.mean([c[0] for c in barrier_choices])) if barrier_choices else 2.0
    ksl = float(np.mean([c[1] for c in barrier_choices])) if barrier_choices else 1.0
    out = {
        "n": int(y.size), "tf": tf, "horizon_bars": horizon,
        "before": {"sign_acc": acc(bf), "ic": spearman(bf, fw),
                   "ev_bp": ev(bf, k_p=2.0, k_s=1.0), "ev_sym": ev(bf, k_p=1.0, k_s=1.0)},
        "after": {"sign_acc": acc(af), "ic": spearman(af, fw),
                  "ev_bp": ev(af), "ev_sym": ev(af, k_p=1.0, k_s=1.0)},
        "after_gated": {
            "n": int(gate.sum()), "coverage": float(np.mean(gate)),
            "sign_acc": acc(af, gate), "ev_bp": ev(af, gate),
            "mean_p_net": float(np.mean(pn[gate])) if gate.any() else None,
            "ev_sym": ev(af, gate, k_p=1.0, k_s=1.0),
            "mean_hurdle": float(np.mean(hu[gate])) if gate.any() else None,
        },
        "calib": {
            "net_win_rate": float(np.mean(y_net_oos)),
            "p_net_brier": float(np.mean((pn - y_net_oos) ** 2)),
            "p_net_mean": float(np.mean(pn)),
            "base_rate_win": float(np.mean((np.sign(af) * fw) > 0)),
            "hurdle_mean": float(np.mean(hu)),
        },
        "ensemble": {
            "band": float(np.mean(band_used)) if band_used else 0.0,
            "kept": {k: v for k, v in sorted(kept_counts.items(),
                                            key=lambda kv: -kv[1])[:12]},
            "features": int(len(names)),
            "kept_total": int(sum(kept_counts.values()) / max(1, len(folds_idx))),
        },
        "barriers": {"k_pt": kpt, "k_sl": ksl},
        "feature_ic": {k: (float(np.mean(v)) if v else 0.0)
                       for k, v in feat_ic_sum.items()},
        "tradable_share": float(np.mean(trade)),
        "sigma_bps_mean": (float(np.mean(oos["sigma_bps"]))
                           if oos.get("sigma_bps") else None),
    }
    return out


# ═════════════════════════════════════════════════════════════════════
# CASCADE MODE — event sampling instead of per-bar prediction
# ═════════════════════════════════════════════════════════════════════

CASCADE_GRID = [
    # (lookback bars, trigger multiple of σ over that lookback,
    #  take-profit as a fraction of the trigger move,
    #  stop as a fraction of the trigger move, holding bars)
    # TP >= SL on purpose: fading a cascade means the bounce is the fast
    # part and the continuation is the risk, so the payoff must be at
    # least 1:1 or the geometry needs a win rate no one can deliver.
    (5, 3.0, 1.00, 1.00, 60),
    (5, 4.0, 1.50, 1.00, 120),
    (15, 3.0, 1.00, 1.00, 120),
    (15, 4.0, 1.50, 1.00, 240),
    (15, 5.0, 2.00, 1.00, 240),
    (30, 3.0, 1.00, 0.75, 240),
    (30, 4.0, 1.50, 1.00, 240),
    (30, 5.0, 2.00, 1.00, 360),
]


def _cascade_trades(bars, events, params, fees_bps: float,
                    slip_bps: float = 0.0,
                    funding_bps_per_8h: float = 0.0) -> list[dict]:
    """Settle fade-the-cascade events sequentially with non-overlap lock, taker fee, slip, and funding."""
    k, z_thr, tp_frac, sl_frac, hz = params
    out = []
    c = bars.c
    next_free_i = 0
    fee = float(fees_bps) / 1e4
    slip = float(slip_bps) / 1e4
    fund_per_bar = (float(funding_bps_per_8h) / 1e4) / 480.0  # approx for 1m bars if caller passes 8h rate
    if getattr(bars, "t", None) is not None and len(bars.t) >= 2:
        dt_s = float(bars.t[1] - bars.t[0])
        if dt_s > 1e5:
            dt_s /= 1000.0
        bars_per_8h = max(1.0, (8.0 * 3600.0) / max(dt_s, 1.0))
        fund_per_bar = (float(funding_bps_per_8h) / 1e4) / bars_per_8h
    for ev in sorted(events, key=lambda e: int(e["i"])):
        i = int(ev["i"])
        j = i + 1
        if j < next_free_i or j >= len(c) - 1:
            continue
        side = int(ev["side"])
        raw_entry = float(bars.o[j])
        entry = raw_entry * (1.0 + side * slip)
        move = abs(float(c[i] / c[i - k] - 1.0))
        if entry <= 0 or move <= 0:
            continue
        tp_px = entry * (1 + side * tp_frac * move)
        sl_px = entry * (1 - side * sl_frac * move)
        end = min(j + hz, len(c) - 1)
        done = None
        for t in range(j, end + 1):
            if side > 0:
                if bars.l[t] <= sl_px:
                    ex = sl_px * (1.0 - slip)
                    done = ("sl", ex / entry - 1.0, t - j, t)
                    break
                if bars.h[t] >= tp_px:
                    ex = tp_px * (1.0 - slip)
                    done = ("tp", ex / entry - 1.0, t - j, t)
                    break
            else:
                if bars.h[t] >= sl_px:
                    ex = sl_px * (1.0 + slip)
                    done = ("sl", 1.0 - ex / entry, t - j, t)
                    break
                if bars.l[t] <= tp_px:
                    ex = tp_px * (1.0 + slip)
                    done = ("tp", 1.0 - ex / entry, t - j, t)
                    break
        if done is None:
            ex = float(c[end]) * (1.0 - side * slip)
            g = (ex / entry - 1.0) * side
            done = ("time", g, end - j, end)
        funding_cost = max(0, done[2]) * fund_per_bar
        net = done[1] - fee - funding_cost
        next_free_i = int(done[3]) + 1
        out.append({"taken": True, "i": j, "exit": done[0], "bars": done[2],
                    "gross": done[1], "net": net, "r": net})
    return out


def evaluate_cascade(bars, params, fees_bps: float = 12.0, folds: int = 5,
                     embargo: int = 240) -> dict:
    """Out-of-fold proof for ONE fixed cascade configuration.

    The earlier version searched the grid inside every fold.  That is a
    selection machine: it kept picking the rarest configuration, the test
    fold then held ~25 trades, and the "result" measured the selector, not
    the edge.  Here the parameters are fixed *before* the folds are cut, so
    the out-of-fold number is a plain measurement.  Per-fold dispersion is
    returned so a single lucky fold cannot pass for an edge.
    """
    from .events import cusum_events, sigma_series, trade_stats
    k, z_thr, tp_frac, sl_frac, hz = params
    c = np.asarray(bars.c, dtype=float)
    n = c.size
    if n < 5000:
        return {"error": f"only {n} bars", "n": int(n)}
    sig = sigma_series(bars, 240)
    events = cusum_events(bars, k_bar=k, z_thr=z_thr, sigma=sig,
                          cooldown=2 * k)
    folds_idx = purged_folds(n, folds=folds, embargo=max(embargo, hz))
    if not folds_idx:
        return {"error": "not enough folds"}
    oos: list[dict] = []
    per_fold = []
    for _tr, te in folds_idx:
        lo_i, hi_i = int(te.min()), int(te.max())
        evs = [e for e in events if lo_i <= e["i"] <= hi_i]
        tr = _cascade_trades(bars, evs, params, fees_bps)
        oos.extend(tr)
        per_fold.append(round(trade_stats(tr).get("ev_bp", float("nan")), 2)
                        if tr else 0.0)
    st = trade_stats(oos)
    if st.get("n", 0) == 0:
        return {"error": "no out-of-fold trades", "params": list(params)}
    pos = [f for f in per_fold if f > 0]
    st["params"] = list(params)
    st["folds"] = per_fold
    st["folds_positive"] = f"{len(pos)}/{len(per_fold)}"
    st["bars"] = int(n)
    return st
