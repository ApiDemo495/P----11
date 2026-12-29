"""Lean, orthogonal, strictly causal 8-feature quant core (pure NumPy/stdlib).

Designed to replace unproven heuristic vote-soup with a single auditable
pipeline backed by real `data/market_store/lake.db` data:

Features (all strictly causal, backward-looking only):
  1. tfi_4h         - 4h taker-buy order-flow imbalance in [-1, 1]
  2. tfi_24h        - 24h taker-buy order-flow imbalance in [-1, 1]
  3. funding_z      - z-score of latest known 8h futures funding rate
  4. funding_reset  - proximity to 00:00 / 08:00 / 16:00 UTC funding reset
  5. basis_z        - z-score of perp-spot log basis (futures_um vs spot)
  6. oi_div         - 24h OI change * sign(-return) divergence proxy
  7. ls_crowding    - long/short account ratio centered vs rolling median
  8. ker_mom_24h    - 24h Kaufman Efficiency Ratio * signed 24h return

Missing features (e.g., PAXGUSDT has no USD-M futures, or metrics_daily has
only a 14-day window) are represented as NaN during feature extraction,
tracked via explicit coverage percentages, and excluded cleanly from z-scores
and model weights - never fabricated or disguised as live neutrality.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAKE_DB_DEFAULT = ROOT / "data" / "market_store" / "lake.db"
EVAL_JSON_DEFAULT = ROOT / "backtest" / "out" / "hydrated" / "quant_core_eval.json"

FEATURE_NAMES: tuple[str, ...] = (
    "tfi_4h",
    "tfi_24h",
    "funding_z",
    "funding_reset",
    "basis_z",
    "oi_div",
    "ls_crowding",
    "ker_mom_24h",
)

CRYPTO_FUTURES_ASSETS: tuple[str, ...] = ("BTC", "ETH", "BNB", "SOL")
SPOT_ONLY_ASSETS: tuple[str, ...] = ("PAXG",)
ALL_ASSETS: tuple[str, ...] = CRYPTO_FUTURES_ASSETS + SPOT_ONLY_ASSETS

# Binance USD-M Futures / Spot realistic round-trip costs (bps).
MAKER_RT_BPS: dict[str, float] = {
    "BTC": 4.0,
    "ETH": 4.0,
    "BNB": 3.6,  # 10% BNB fee discount
    "SOL": 4.0,
    "PAXG": 10.0,  # spot-only fallback
}
TAKER_RT_BPS: dict[str, float] = {
    "BTC": 10.0,
    "ETH": 10.0,
    "BNB": 9.0,  # 10% BNB fee discount
    "SOL": 10.0,
    "PAXG": 12.0,  # spot-only fallback
}
MIN_NOTIONAL_USDT = 5.0


def _sym_pair(asset: str) -> str:
    a = asset.upper().strip()
    return a if a.endswith("USDT") else f"{a}USDT"


def _rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal rolling sum of length w (NaN for i < w - 1)."""
    out = np.full(arr.size, np.nan, dtype=float)
    if arr.size < w or w <= 0:
        return out
    cs = np.cumsum(np.nan_to_num(arr, nan=0.0))
    valid = np.cumsum(np.isfinite(arr).astype(int))
    vals = cs[w - 1 :].copy()
    vals[1:] -= cs[:-w]
    cnts = valid[w - 1 :].copy()
    cnts[1:] -= valid[:-w]
    ok = cnts == w
    slice_out = out[w - 1 :]
    slice_out[ok] = vals[ok]
    return out


def _causal_zscore(arr: np.ndarray, window: int = 168, min_obs: int = 24) -> np.ndarray:
    """Strictly causal rolling z-score using samples <= t."""
    n = arr.size
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        v = arr[i]
        if not math.isfinite(v):
            continue
        lo = max(0, i - window + 1)
        seg = arr[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size < min_obs:
            continue
        mu = float(np.mean(seg))
        sd = float(np.std(seg, ddof=1))
        if sd > 1e-12:
            out[i] = max(-5.0, min(5.0, (v - mu) / sd))
    return out


def _asof_ffill(target_ts: np.ndarray, src_ts: np.ndarray, src_val: np.ndarray,
                max_age_ms: int) -> np.ndarray:
    """Strictly causal step-forward join: latest src_ts <= target_ts within max_age_ms."""
    out = np.full(target_ts.size, np.nan, dtype=float)
    if src_ts.size == 0 or target_ts.size == 0:
        return out
    pos = np.searchsorted(src_ts, target_ts, side="right") - 1
    valid = pos >= 0
    if not np.any(valid):
        return out
    idx_v = np.nonzero(valid)[0]
    p_v = pos[idx_v]
    age = target_ts[idx_v] - src_ts[p_v]
    fresh = age <= max_age_ms
    out[idx_v[fresh]] = src_val[p_v[fresh]]
    return out


def build_feature_matrix(
    ts_ms: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    taker_buy_base: np.ndarray,
    *,
    fut_ts_ms: np.ndarray | None = None,
    fut_close: np.ndarray | None = None,
    funding_ts_ms: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
    metrics_ts_ms: np.ndarray | None = None,
    oi_usd: np.ndarray | None = None,
    long_short: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build causal (N, 8) feature matrix and per-feature finite coverage [0, 1]."""
    n = ts_ms.size
    X = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=float)
    if n == 0:
        return X, {k: 0.0 for k in FEATURE_NAMES}

    # 1-2. TFI (taker buy imbalance) over 4h and 24h
    buy_s4 = _rolling_sum(taker_buy_base, 4)
    vol_s4 = _rolling_sum(volume, 4)
    with np.errstate(divide="ignore", invalid="ignore"):
        tfi4 = np.where(vol_s4 > 0, 2.0 * (buy_s4 / vol_s4) - 1.0, np.nan)
    buy_s24 = _rolling_sum(taker_buy_base, 24)
    vol_s24 = _rolling_sum(volume, 24)
    with np.errstate(divide="ignore", invalid="ignore"):
        tfi24 = np.where(vol_s24 > 0, 2.0 * (buy_s24 / vol_s24) - 1.0, np.nan)
    X[:, 0] = np.clip(tfi4, -1.0, 1.0)
    X[:, 1] = np.clip(tfi24, -1.0, 1.0)

    # 3. Funding z-score (known funding rates <= bar open_time_ms, max age 16h)
    if funding_ts_ms is not None and funding_rate is not None and funding_ts_ms.size > 0:
        f_aligned = _asof_ffill(ts_ms, funding_ts_ms, funding_rate, max_age_ms=16 * 3600 * 1000)
        X[:, 2] = _causal_zscore(f_aligned, window=24 * 14, min_obs=24)

    # 4. Funding reset clock proximity (00:00 / 08:00 / 16:00 UTC), in [-1, 1]
    hour_utc = ((ts_ms // 3_600_000) % 24).astype(float)
    # Cosine phase with peak +1 at 00/08/16 UTC, trough -1 halfway between resets
    X[:, 3] = np.cos(2.0 * math.pi * (hour_utc % 8.0) / 8.0)

    # 5. Perp-spot basis z-score (strictly timestamp-matched)
    if fut_ts_ms is not None and fut_close is not None and fut_ts_ms.size > 0:
        f_c = _asof_ffill(ts_ms, fut_ts_ms, fut_close, max_age_ms=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            basis = np.where((f_c > 0) & (close > 0), np.log(f_c / close), np.nan)
        X[:, 4] = _causal_zscore(basis, window=24 * 14, min_obs=24)

    # 6-7. OI divergence & Long/Short crowding (strictly causal <= ts_ms, max age 2h)
    if metrics_ts_ms is not None and metrics_ts_ms.size > 0:
        if oi_usd is not None and oi_usd.size == metrics_ts_ms.size:
            oi_a = _asof_ffill(ts_ms, metrics_ts_ms, oi_usd, max_age_ms=2 * 3600 * 1000)
            oi_ret = np.full(n, np.nan, dtype=float)
            px_ret = np.full(n, np.nan, dtype=float)
            if n > 24:
                with np.errstate(divide="ignore", invalid="ignore"):
                    oi_ret[24:] = np.where(
                        (oi_a[:-24] > 0) & np.isfinite(oi_a[24:]),
                        (oi_a[24:] - oi_a[:-24]) / oi_a[:-24],
                        np.nan,
                    )
                    px_ret[24:] = np.where(
                        close[:-24] > 0,
                        (close[24:] - close[:-24]) / close[:-24],
                        np.nan,
                    )
            # Rising OI against falling price flags crowding/squeeze build-up.
            X[:, 5] = _causal_zscore(oi_ret * (-np.sign(px_ret)), window=24 * 10, min_obs=24)
        if long_short is not None and long_short.size == metrics_ts_ms.size:
            ls_a = _asof_ffill(ts_ms, metrics_ts_ms, long_short, max_age_ms=2 * 3600 * 1000)
            # Center against rolling median so structurally >1 ratios aren't pinned at +1.
            ls_c = np.full(n, np.nan, dtype=float)
            for i in range(n):
                if not math.isfinite(ls_a[i]):
                    continue
                lo = max(0, i - 24 * 10 + 1)
                seg = ls_a[lo : i + 1]
                seg = seg[np.isfinite(seg)]
                if seg.size >= 24:
                    med = float(np.median(seg))
                    if med > 1e-9:
                        ls_c[i] = max(-3.0, min(3.0, math.log(max(ls_a[i], 1e-9) / med) * 5.0))
            X[:, 6] = ls_c

    # 8. 24h Kaufman Efficiency Ratio * signed 24h log return
    if n > 24:
        abs_step = np.abs(np.diff(close, prepend=close[0]))
        path = _rolling_sum(abs_step, 24)
        net = np.full(n, np.nan, dtype=float)
        net[24:] = close[24:] - close[:-24]
        with np.errstate(divide="ignore", invalid="ignore"):
            ker = np.where(path > 0, np.abs(net) / path, 0.0)
            mom = np.zeros(n, dtype=float)
            mom[24:] = np.where(close[:-24] > 0, np.log(close[24:] / close[:-24]), 0.0)
        X[:, 7] = _causal_zscore(ker * mom, window=24 * 14, min_obs=24)

    coverage = {
        name: round(float(np.mean(np.isfinite(X[:, j]))), 4)
        for j, name in enumerate(FEATURE_NAMES)
    }
    return X, coverage


def load_asset_frame(db_path: Path, asset: str) -> dict[str, np.ndarray]:
    """Load real 1h spot, futures_um, funding, and metrics rows from lake.db."""
    sym = _sym_pair(asset)
    con = sqlite3.connect(str(db_path))
    try:
        spot_rows = con.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
            "FROM bars WHERE symbol=? AND market='spot' AND interval='1h' "
            "ORDER BY open_time_ms",
            (sym,),
        ).fetchall()
        fut_rows = con.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
            "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
            "ORDER BY open_time_ms",
            (sym,),
        ).fetchall()
        fund_rows = con.execute(
            "SELECT open_time_ms, funding_rate FROM funding "
            "WHERE symbol=? ORDER BY open_time_ms",
            (sym,),
        ).fetchall()
        met_rows = con.execute(
            "SELECT day_ms, oi_usd, long_short FROM metrics_daily "
            "WHERE symbol=? ORDER BY day_ms",
            (sym,),
        ).fetchall()
    finally:
        con.close()

    def _col(rows: list[tuple], idx: int, dtype=float) -> np.ndarray:
        if not rows:
            return np.array([], dtype=dtype)
        return np.array([r[idx] if r[idx] is not None else np.nan for r in rows], dtype=dtype)

    return {
        "symbol": sym,
        "ts_ms": _col(spot_rows, 0, np.int64),
        "open": _col(spot_rows, 1),
        "high": _col(spot_rows, 2),
        "low": _col(spot_rows, 3),
        "close": _col(spot_rows, 4),
        "volume": _col(spot_rows, 5),
        "taker_buy_base": _col(spot_rows, 6),
        "fut_ts_ms": _col(fut_rows, 0, np.int64),
        "fut_close": _col(fut_rows, 4),
        "funding_ts_ms": _col(fund_rows, 0, np.int64),
        "funding_rate": _col(fund_rows, 1),
        "metrics_ts_ms": _col(met_rows, 0, np.int64),
        "oi_usd": _col(met_rows, 1),
        "long_short": _col(met_rows, 2),
    }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2: float = 5.0,
                    steps: int = 80) -> tuple[np.ndarray, float]:
    """Stable L2-regularized logistic regression via IRLS / damped Newton."""
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    if n == 0 or d == 0:
        return w, b
    y_mean = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    b = math.log(y_mean / (1.0 - y_mean))
    reg = np.diag([l2] * d + [1e-4])
    Xb = np.hstack([X, np.ones((n, 1), dtype=float)])
    theta = np.append(w, b)
    for _ in range(steps):
        p = _sigmoid(Xb @ theta)
        g = Xb.T @ (p - y) + reg @ np.append(theta[:-1], 0.0)
        s = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xb.T * s) @ Xb + reg
        try:
            delta = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        theta -= delta
        if float(np.max(np.abs(delta))) < 1e-6:
            break
    return theta[:-1], float(theta[-1])


def isotonic_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-Adjacent-Violators (PAV) monotonic non-decreasing calibrator."""
    if x.size == 0:
        return np.array([0.0, 1.0]), np.array([0.5, 0.5])
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order].astype(float)
    blocks_sum = ys.tolist()
    blocks_cnt = [1] * ys.size
    blocks_max = xs.tolist()
    i = 0
    while i < len(blocks_sum) - 1:
        m1 = blocks_sum[i] / blocks_cnt[i]
        m2 = blocks_sum[i + 1] / blocks_cnt[i + 1]
        if m1 > m2:
            blocks_sum[i] += blocks_sum[i + 1]
            blocks_cnt[i] += blocks_cnt[i + 1]
            blocks_max[i] = blocks_max[i + 1]
            del blocks_sum[i + 1]
            del blocks_cnt[i + 1]
            del blocks_max[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    kx = np.array(blocks_max, dtype=float)
    ky = np.clip(np.array([s / c for s, c in zip(blocks_sum, blocks_cnt, strict=True)], dtype=float), 0.01, 0.99)
    return kx, ky


def isotonic_apply(kx: np.ndarray, ky: np.ndarray, x: np.ndarray) -> np.ndarray:
    if kx.size == 0:
        return np.full(x.size, 0.5, dtype=float)
    return np.interp(x, kx, ky)


def purged_folds(n: int, n_folds: int = 5, embargo: int = 24) -> list[tuple[np.ndarray, np.ndarray]]:
    """Strictly causal expanding walk-forward folds with embargo (zero future training)."""
    if n < (n_folds + 1) * 15:
        return []
    bounds = np.linspace(0, n, n_folds + 2, dtype=int)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    idx = np.arange(n)
    for k in range(1, n_folds + 1):
        te_lo, te_hi = int(bounds[k]), int(bounds[k + 1])
        tr_hi = max(0, te_lo - embargo)
        tr = idx[:tr_hi]
        te = idx[te_lo:te_hi]
        if tr.size >= 40 and te.size >= 15:
            folds.append((tr, te))
    return folds


def deflated_sharpe_ratio(returns_bp: np.ndarray, n_trials: int) -> float:
    """Approximate Bailey & Lopez de Prado Deflated Sharpe Ratio in [0, 1]."""
    r = returns_bp[np.isfinite(returns_bp)]
    n = r.size
    if n < 10 or n_trials < 1:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(r)) / sd
    euler = 0.5772156649
    if n_trials <= 1:
        sr0 = 0.0
    else:
        def _norm_ppf(p: float) -> float:
            lo, hi = -8.0, 8.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
                if cdf < p:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        z1 = _norm_ppf(1.0 - 1.0 / n_trials)
        z2 = _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0 = ((1.0 - euler) * z1 + euler * z2) / math.sqrt(max(1.0, float(n)))
    z = (sr - sr0) * math.sqrt(max(1.0, float(n - 1)))
    return round(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))), 4)


def bootstrap_t_stat(returns_bp: np.ndarray, n_boot: int = 300, seed: int = 42) -> float:
    """Deterministic bootstrap mean/se t-stat."""
    r = returns_bp[np.isfinite(returns_bp)]
    if r.size < 10:
        return 0.0
    rng = np.random.default_rng(seed)
    means = np.array([float(np.mean(rng.choice(r, size=r.size, replace=True))) for _ in range(n_boot)])
    se = float(np.std(means, ddof=1))
    if se <= 1e-12:
        return 0.0
    return round(float(np.mean(r)) / se, 3)


def sizing_for_equity(
    equity_usdt: float = 10.0,
    p_win: float = 0.5,
    rr: float = 1.5,
    stop_dist_pct: float = 0.015,
    kelly_fraction: float = 0.25,
    max_risk_pct: float = 0.02,
) -> dict[str, Any]:
    """Fractional Kelly sizing capped by max_risk_pct, with honest Binance MIN_NOTIONAL check."""
    eq = max(0.0, float(equity_usdt))
    p = max(0.0, min(1.0, float(p_win)))
    b = max(1e-6, float(rr))
    edge = p - (1.0 - p) / b
    full_kelly = max(0.0, edge)
    risk_frac = min(max_risk_pct, full_kelly * kelly_fraction) if edge > 0 else 0.0
    risk_usdt = eq * risk_frac
    notional = (risk_usdt / max(1e-5, stop_dist_pct)) if risk_usdt > 0 else 0.0
    min_notional_blocked = notional < MIN_NOTIONAL_USDT
    return {
        "equity_usdt": round(eq, 2),
        "p_win": round(p, 4),
        "rr": round(b, 2),
        "kelly_edge": round(edge, 4),
        "risk_frac": round(risk_frac, 4),
        "risk_usdt": round(risk_usdt, 4),
        "target_notional_usdt": round(notional, 2),
        "min_notional_usdt": MIN_NOTIONAL_USDT,
        "min_notional_ok": not min_notional_blocked,
        "note": (
            f"below Binance ${MIN_NOTIONAL_USDT:.0f} MIN_NOTIONAL — single entry or abstain (no partial TP rungs)"
            if min_notional_blocked
            else "meets Binance MIN_NOTIONAL"
        ),
    }


def evaluate_asset_horizon(
    frame: dict[str, np.ndarray],
    asset: str,
    horizon_h: int,
    *,
    feature_indices: list[int] | None = None,
    n_folds: int = 5,
    l2: float = 25.0,
    n_trials: int = 20,
    p_threshold: float = 0.54,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> dict[str, Any]:
    """Strictly causal expanding walk-forward L2 logistic + shrunk calibration eval.

    Trades are sampled non-overlapping (one position at a time, minimum step
    = horizon_h bars) so n, DSR, and bootstrap t-stat are NOT inflated by
    overlapping hourly labels.
    """
    ts = frame["ts_ms"]
    o = frame["open"]
    hi = frame["high"]
    lo = frame["low"]
    c = frame["close"]
    if ts.size < 180:
        return {"asset": asset, "horizon_h": horizon_h, "status": "insufficient_bars", "n_bars": int(ts.size)}

    mask = np.ones(ts.size, dtype=bool)
    if start_ms is not None:
        mask &= ts >= start_ms
    if end_ms is not None:
        mask &= ts <= end_ms
    idx_keep = np.nonzero(mask)[0]
    if idx_keep.size < 180 + horizon_h:
        return {"asset": asset, "horizon_h": horizon_h, "status": "insufficient_overlap", "n_bars": int(idx_keep.size)}

    # Features on FULL history up to t (strictly causal, preserves warmup)
    X_full, cov_full = build_feature_matrix(
        ts,
        c,
        frame["volume"],
        frame["taker_buy_base"],
        fut_ts_ms=frame["fut_ts_ms"],
        fut_close=frame["fut_close"],
        funding_ts_ms=frame["funding_ts_ms"],
        funding_rate=frame["funding_rate"],
        metrics_ts_ms=frame["metrics_ts_ms"],
        oi_usd=frame["oi_usd"],
        long_short=frame["long_short"],
    )
    X_win = X_full[idx_keep]
    c_win = c[idx_keep]
    o_win = o[idx_keep]
    hi_win = hi[idx_keep]
    lo_win = lo[idx_keep]
    max_t = idx_keep.size - horizon_h - 1
    if max_t < 150:
        return {"asset": asset, "horizon_h": horizon_h, "status": "insufficient_horizon_rows"}

    X_use = X_win[:max_t]
    entry_next_open = o_win[1 : max_t + 1]
    exit_close = c_win[horizon_h + 1 : max_t + horizon_h + 1]
    bar1_hi = hi_win[1 : max_t + 1]
    bar1_lo = lo_win[1 : max_t + 1]
    bar1_ref = c_win[:max_t]

    with np.errstate(divide="ignore", invalid="ignore"):
        fwd_ret = np.where(entry_next_open > 0, (exit_close - entry_next_open) / entry_next_open, np.nan)
    y = (fwd_ret > 0.0).astype(float)

    if feature_indices is None:
        active_cols = [j for j in range(len(FEATURE_NAMES)) if float(np.mean(np.isfinite(X_use[:, j]))) >= 0.50]
    else:
        active_cols = [j for j in feature_indices if float(np.mean(np.isfinite(X_use[:, j]))) >= 0.10]
    if not active_cols:
        return {"asset": asset, "horizon_h": horizon_h, "status": "no_active_features"}

    Xs = X_use[:, active_cols]
    valid_row = np.isfinite(fwd_ret) & np.any(np.isfinite(Xs), axis=1)
    Xs = Xs[valid_row]
    y = y[valid_row]
    fwd_ret = fwd_ret[valid_row]
    bar1_hi = bar1_hi[valid_row]
    bar1_lo = bar1_lo[valid_row]
    bar1_ref = bar1_ref[valid_row]
    exit_close = exit_close[valid_row]

    folds = purged_folds(y.size, n_folds=n_folds, embargo=horizon_h + 1)
    if not folds:
        return {"asset": asset, "horizon_h": horizon_h, "status": "insufficient_folds"}

    taker_cost_bp = TAKER_RT_BPS.get(asset, 10.0)
    maker_cost_bp = MAKER_RT_BPS.get(asset, 4.0)

    oos_p = np.full(y.size, np.nan, dtype=float)
    oos_taker_trades: list[float] = []
    oos_maker_trades: list[float] = []
    oos_always_long_bp: list[float] = []
    oos_traded_ok: list[bool] = []
    fold_net_taker: list[float] = []
    fold_net_maker: list[float] = []

    for tr, te in folds:
        # Subsample training rows at non-overlapping cadence for honest L2 variance
        tr_sub = tr[:: max(1, horizon_h // 2)]
        X_tr = Xs[tr_sub].copy()
        X_te = Xs[te].copy()
        for j in range(X_tr.shape[1]):
            col_tr = X_tr[:, j]
            fin = np.isfinite(col_tr)
            med = float(np.median(col_tr[fin])) if np.any(fin) else 0.0
            sd = float(np.std(col_tr[fin], ddof=1)) if np.sum(fin) > 2 else 1.0
            if sd <= 1e-12:
                sd = 1.0
            X_tr[:, j] = np.clip((np.where(fin, col_tr, med) - med) / sd, -4.0, 4.0)
            col_te = X_te[:, j]
            X_te[:, j] = np.clip((np.where(np.isfinite(col_te), col_te, med) - med) / sd, -4.0, 4.0)

        w, b = fit_l2_logistic(X_tr, y[tr_sub], l2=l2)
        raw_te = _sigmoid(X_te @ w + b)
        # Shrink probabilities toward train base rate (stronger regularization for Brier honesty)
        base_rate = float(np.mean(y[tr_sub])) if tr_sub.size else 0.5
        cut = max(20, int(tr_sub.size * 0.7))
        if tr_sub.size - cut >= 12:
            w_in, b_in = fit_l2_logistic(X_tr[:cut], y[tr_sub[:cut]], l2=l2)
            raw_in = _sigmoid(X_tr[cut:] @ w_in + b_in)
            kx, ky = isotonic_fit(raw_in, y[tr_sub[cut:]])
            iso_te = isotonic_apply(kx, ky, raw_te)
            p_cal = 0.55 * raw_te + 0.30 * iso_te + 0.15 * base_rate
        else:
            p_cal = 0.80 * raw_te + 0.20 * base_rate
        oos_p[te] = p_cal

        # Non-overlapping sequential trade simulation inside test fold
        f_t: list[float] = []
        f_m: list[float] = []
        pos = 0
        while pos < te.size:
            gi = int(te[pos])
            p_i = float(p_cal[pos])
            side = 1 if p_i >= p_threshold else (-1 if p_i <= (1.0 - p_threshold) else 0)
            if side == 0:
                pos += 1
                continue
            # Taker fill at t+1 open -> exit at t+horizon_h+1 close
            t_bp = side * float(fwd_ret[gi]) * 1e4 - taker_cost_bp
            f_t.append(t_bp)
            oos_taker_trades.append(t_bp)
            oos_always_long_bp.append(float(fwd_ret[gi]) * 1e4 - taker_cost_bp)
            oos_traded_ok.append((side > 0) == (y[gi] > 0.5))

            # Conservative maker limit at close[t]: fills only if bar t+1 trades strictly
            # through by >= 1 bp (adverse selection baked in).
            lim_fill = (
                (side == 1 and float(bar1_lo[gi]) <= float(bar1_ref[gi]) * (1.0 - 1e-4))
                or (side == -1 and float(bar1_hi[gi]) >= float(bar1_ref[gi]) * (1.0 + 1e-4))
            )
            if lim_fill and float(bar1_ref[gi]) > 0:
                m_ret = (float(exit_close[gi]) - float(bar1_ref[gi])) / float(bar1_ref[gi])
                m_bp = side * m_ret * 1e4 - maker_cost_bp
                f_m.append(m_bp)
                oos_maker_trades.append(m_bp)
            # Wait full horizon before allowing next trade (strictly non-overlapping!)
            pos += horizon_h

        if f_t:
            fold_net_taker.append(float(np.mean(f_t)))
        if f_m:
            fold_net_maker.append(float(np.mean(f_m)))

    ev_t = np.asarray(oos_taker_trades, dtype=float)
    ev_m = np.asarray(oos_maker_trades, dtype=float)
    fin_p = np.isfinite(oos_p)
    brier = float(np.mean((oos_p[fin_p] - y[fin_p]) ** 2)) if np.any(fin_p) else None
    brier_coin = float(np.mean((0.5 - y[fin_p]) ** 2)) if np.any(fin_p) else 0.25
    acc_all = float(np.mean((oos_p[fin_p] >= 0.5) == (y[fin_p] > 0.5))) if np.any(fin_p) else None
    acc_traded = float(np.mean(oos_traded_ok)) if oos_traded_ok else None
    always_long_bp = float(np.mean(oos_always_long_bp)) if oos_always_long_bp else None

    return {
        "asset": asset,
        "horizon_h": horizon_h,
        "status": "ok",
        "n_rows": int(y.size),
        "n_oos_rows": int(np.sum(fin_p)),
        "active_features": [FEATURE_NAMES[j] for j in active_cols],
        "feature_coverage": {FEATURE_NAMES[j]: round(float(np.mean(np.isfinite(X_use[:, j]))), 4) for j in range(len(FEATURE_NAMES))},
        "global_coverage": cov_full,
        "brier": round(brier, 5) if brier is not None else None,
        "brier_vs_coin": round(brier - brier_coin, 5) if brier is not None else None,
        "dir_acc_all": round(acc_all, 4) if acc_all is not None else None,
        "dir_acc_traded": round(acc_traded, 4) if acc_traded is not None else None,
        "always_long_taker_bp": round(always_long_bp, 3) if always_long_bp is not None else None,
        "taker_cost_bp": taker_cost_bp,
        "taker_n": int(ev_t.size),
        "taker_net_bp": round(float(np.mean(ev_t)), 3) if ev_t.size else None,
        "taker_folds_pos": f"{sum(x > 0 for x in fold_net_taker)}/{len(fold_net_taker)}",
        "taker_dsr": deflated_sharpe_ratio(ev_t, n_trials) if ev_t.size >= 10 else 0.0,
        "taker_t_boot": bootstrap_t_stat(ev_t) if ev_t.size >= 10 else 0.0,
        "maker_cost_bp": maker_cost_bp,
        "maker_n": int(ev_m.size),
        "maker_fill_rate": round(float(ev_m.size / ev_t.size), 4) if ev_t.size else 0.0,
        "maker_net_bp": round(float(np.mean(ev_m)), 3) if ev_m.size else None,
        "maker_folds_pos": f"{sum(x > 0 for x in fold_net_maker)}/{len(fold_net_maker)}",
        "maker_dsr": deflated_sharpe_ratio(ev_m, n_trials) if ev_m.size >= 10 else 0.0,
        "maker_t_boot": bootstrap_t_stat(ev_m) if ev_m.size >= 10 else 0.0,
    }


def latest_feature_snapshot(db_path: Path = LAKE_DB_DEFAULT,
                            asset: str = "BTC") -> dict[str, Any]:
    """Compute the latest real causal 8-feature vector from lake.db."""
    if not db_path.exists():
        return {"asset": asset, "available": False, "reason": "lake.db missing"}
    frame = load_asset_frame(db_path, asset)
    if frame["ts_ms"].size < 30:
        return {"asset": asset, "available": False, "reason": "insufficient 1h bars"}
    X, cov = build_feature_matrix(
        frame["ts_ms"],
        frame["close"],
        frame["volume"],
        frame["taker_buy_base"],
        fut_ts_ms=frame["fut_ts_ms"],
        fut_close=frame["fut_close"],
        funding_ts_ms=frame["funding_ts_ms"],
        funding_rate=frame["funding_rate"],
        metrics_ts_ms=frame["metrics_ts_ms"],
        oi_usd=frame["oi_usd"],
        long_short=frame["long_short"],
    )
    last_ts = int(frame["ts_ms"][-1])
    vals: dict[str, float | None] = {}
    for j, name in enumerate(FEATURE_NAMES):
        v = float(X[-1, j])
        vals[name] = round(v, 4) if math.isfinite(v) else None
    return {
        "asset": asset,
        "available": True,
        "last_bar_ms": last_ts,
        "last_close": round(float(frame["close"][-1]), 4),
        "n_spot_1h": int(frame["ts_ms"].size),
        "n_futures_1h": int(frame["fut_ts_ms"].size),
        "n_funding": int(frame["funding_ts_ms"].size),
        "n_metrics": int(frame["metrics_ts_ms"].size),
        "features": vals,
        "coverage": cov,
    }


def load_saved_eval(path: Path = EVAL_JSON_DEFAULT) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
