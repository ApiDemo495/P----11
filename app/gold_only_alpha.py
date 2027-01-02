"""Dedicated PAXG gold-only signals (NEVER applied to crypto perps).

PAXG is strictly routed to `spot_generic` (`market='spot'`, long-only, zero
funding, 22 bp RT fee+slip). All signals are grounded in empirical gold/XAUUSD
determinants (MDPI 2026 dollar-channel proxy, real yields, VIX flight-to-safety,
and London-NY LBMA session microstructure):

  1. gold_dollar_channel: inverse lagged FRED DXY (DTWEXBGS, 2d lag) z-momentum
  2. gold_real_yield_channel: inverse lagged US10Y (DGS10, 2d lag) rate impulse
  3. gold_safe_haven_vix: VIX shock + equity/credit stress (HY spread, 2d lag)
  4. gold_session_vwap_state: London-NY active session (07:00-17:00 UTC) + VWAP trend
  5. gold_vol_regime_trend: low/normal vol regime filtered dual TSMOM (30d/60d)

Pure causal, typed (`mypy --strict` clean), zero physics, zero crypto-beta mixing.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

FloatArr = Any


def _ret(arr: FloatArr, lookback: int) -> float:
    if arr.size <= lookback:
        return 0.0
    p0 = float(arr[-1 - lookback])
    p1 = float(arr[-1])
    if not (p0 > 0.0 and p1 > 0.0 and math.isfinite(p0) and math.isfinite(p1)):
        return 0.0
    return (p1 / p0) - 1.0


def gold_macro_score(
    *,
    dxy_chg_20d: float | None,
    us10y_chg_20d: float | None,
    vix_level: float | None,
    vix_chg_5d: float | None,
    hy_chg_20d: float | None = None,
) -> dict[str, Any]:
    """Causal gold macro tailwind score in [-1, +1] (higher = bullish gold)."""
    d_sig = 0.0 if dxy_chg_20d is None else float(math.tanh(-dxy_chg_20d / 0.015))
    y_sig = 0.0 if us10y_chg_20d is None else float(math.tanh(-us10y_chg_20d / 0.05))
    v_lvl = 0.0 if vix_level is None else float(max(-0.5, min(1.0, (vix_level - 18.0) / 12.0)))
    v_imp = 0.0 if vix_chg_5d is None else float(math.tanh(vix_chg_5d / 0.20))
    hy_sig = 0.0 if hy_chg_20d is None else float(math.tanh(hy_chg_20d / 0.15))

    haven = 0.5 * v_lvl + 0.5 * v_imp
    composite = 0.35 * d_sig + 0.30 * y_sig + 0.25 * haven + 0.10 * hy_sig
    return {
        "dollar_channel": round(d_sig, 4),
        "real_yield_channel": round(y_sig, 4),
        "safe_haven_vix": round(haven, 4),
        "credit_stress": round(hy_sig, 4),
        "gold_macro_score": round(max(-1.0, min(1.0, composite)), 4),
    }


def gold_session_filter(utc_hour: int) -> dict[str, Any]:
    """LBMA / London-NY liquid overlap session flags (07:00-17:00 UTC)."""
    h = int(utc_hour) % 24
    london_open = 7 <= h <= 10
    ny_overlap = 12 <= h <= 16
    asia_quiet = 0 <= h <= 5
    return {
        "utc_hour": h,
        "london_open": london_open,
        "ny_overlap": ny_overlap,
        "active_gold_session": london_open or ny_overlap,
        "asia_quiet": asia_quiet,
    }


def gold_technical_regime(
    closes: FloatArr,
    highs: FloatArr,
    lows: FloatArr,
    volumes: FloatArr,
    utc_hour: int = 12,
) -> dict[str, Any]:
    """Gold-specific spot trend, session VWAP, and volatility-regime filter."""
    if closes.size < 24 * 60 + 5:
        return {
            "ready": False,
            "reason": "need >= 1445 1h PAXG spot bars",
            "long_bias": 0.0,
            "action": "WAIT",
        }
    r10d = _ret(closes, 240)
    r30d = _ret(closes, 720)
    r60d = _ret(closes, 1440)
    c_now = float(closes[-1])

    # Trailing 50d vs 200d (in 1h bars: 1200 vs min(4800, n)) EMA proxies via SMA
    w_fast = min(24 * 20, closes.size)
    w_slow = min(24 * 60, closes.size)
    ma_fast = float(np.mean(closes[-w_fast:]))
    ma_slow = float(np.mean(closes[-w_slow:]))

    # 24h rolling VWAP deviation (typical price)
    tp = (highs[-24:] + lows[-24:] + closes[-24:]) / 3.0
    v24 = np.maximum(volumes[-24:], 1e-12)
    vwap24 = float(np.sum(tp * v24) / np.sum(v24))
    vwap_dev_bps = ((c_now / max(vwap24, 1e-12)) - 1.0) * 10_000.0

    # Realized volatility regime: 7d vs 60d (high-vol shock penalizes spot longs slightly)
    lr = np.diff(np.log(np.maximum(closes[-1441:], 1e-12)))
    rv7 = float(np.std(lr[-168:])) if lr.size >= 168 else 0.0
    rv60 = float(np.std(lr)) if lr.size >= 168 else max(rv7, 1e-12)
    vol_ratio = rv7 / max(rv60, 1e-12)
    sess = gold_session_filter(utc_hour)

    trend_ok = (ma_fast > ma_slow) and (r30d > 0.0 or r60d > 0.0)
    pullback_ok = vwap_dev_bps <= 45.0  # avoid chasing extreme intraday spikes
    long_score = 0.0
    if ma_fast > ma_slow:
        long_score += 0.40
    if r30d > 0.0:
        long_score += 0.25
    if r60d > 0.0:
        long_score += 0.25
    if r10d > 0.0:
        long_score += 0.10
    if vol_ratio > 1.8:
        long_score *= 0.65

    action = "LONG_SPOT_CANDIDATE" if (trend_ok and pullback_ok and vol_ratio < 2.2) else "WAIT_CASH"
    return {
        "ready": True,
        "market": "spot",
        "venue": "spot_generic",
        "long_only": True,
        "r10d": round(r10d, 5),
        "r30d": round(r30d, 5),
        "r60d": round(r60d, 5),
        "ma_fast_gt_slow": bool(ma_fast > ma_slow),
        "vwap24_dev_bps": round(vwap_dev_bps, 2),
        "vol_ratio_7d_60d": round(vol_ratio, 3),
        "session": sess,
        "long_bias": round(max(0.0, min(1.0, long_score)), 4),
        "action": action,
    }
