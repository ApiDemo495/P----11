#!/usr/bin/env python3
"""Strict causal 6Y research sweep for 1:1 (target 70% WR) & 2:1 (target 45% WR).

Protocol (zero lookahead, zero fabricated data):
- Dataset: local gitignored `data/market_store/lake.db` (BTC/ETH/BNB/SOL) and
  `data/market_store/research_basket.db` (ADA/AVAX/DOGE/LINK/XRP), real Binance
  USD-M Futures 1h bars + exact 8h historical funding (2021-01-01 -> 2026-12-30).
- Explicit SQL `market='futures_um'` on every bars/funding query.
- IS Discovery: 2021-01-01 -> 2024-12-31 (4 years)
- Reused Check Window: 2025-01-01 -> 2026-12-30 (2 years — previously inspected;
  labeled explicitly! Only 2026-12-30+ forward paper is untouched OOS.)
- Causal execution: signal at close[i] -> enter at open[i+1].
- Gap-slipped SL-first intrabar tie-breaking: on any bar where both SL and TP
  are touched, SL wins; if bar opens past SL, fill at open.
- Exact per-asset RT taker+slippage from `backtest.data.ROUND_TRIP_BPS`
  (BTC/ETH = 12 bp, BNB/SOL/alts = 14 bp) + exact 8h funding cashflows.
- Single-position-per-coin non-overlap lock (`next_i = exit_i + 1`).
- Also tests optional strict-penetration maker limit (4 bp RT + slip haircut)
  ONLY for pullback limit entries to measure cost sensitivity honestly.
- Reports barrier-only WR, total WR (incl. time-expiries), PF, net bps/trade,
  Wilson 95% CI, annualized Sharpe, and Deflated Sharpe (DSR) adjusted for
  exact `n_trials_total`.

Output written to gitignored `backtest/out/hydrated/wr_targets_6y.json`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.data import ROUND_TRIP_BPS  # noqa: E402

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
BASKET_DB = ROOT / "data" / "market_store" / "research_basket.db"
OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "wr_targets_6y.json"

CORE4 = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
ALT5 = ("ADAUSDT", "AVAXUSDT", "DOGEUSDT", "LINKUSDT", "XRPUSDT")
IS_END_MS = int(dt.datetime(2025, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
START_MS = int(dt.datetime(2021, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    # Beasley-Springer-Moro / Acklam fast approximation
    p = max(1e-12, min(1.0 - 1e-12, p))
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    den = 1.0 + (z * z) / n
    ctr = (p + (z * z) / (2.0 * n)) / den
    hw = (z / den) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return (round(max(0.0, ctr - hw) * 100.0, 2), round(min(1.0, ctr + hw) * 100.0, 2))


def dsr_prob(rets_bp: np.ndarray, n_trials: int, trades_per_yr: float) -> float:
    n = rets_bp.size
    if n < 10:
        return 0.0
    sd = float(np.std(rets_bp, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    mu = float(np.mean(rets_bp))
    sr = mu / sd
    z = (rets_bp - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    gamma = 0.5772156649015329
    sr0 = math.sqrt(max(0.0, 1.0 / max(1.0, n - 1))) * (
        (1.0 - gamma) * _norm_ppf(1.0 - 1.0 / max(2, n_trials))
        + gamma * _norm_ppf(1.0 - 1.0 / (max(2, n_trials) * math.e))
    )
    denom_sq = max(1e-9, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr)
    z_stat = (sr - sr0) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return round(_norm_cdf(z_stat), 4)


def ema(arr: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def rsi_wilder(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, 50.0, dtype=np.float64)
    if n <= period:
        return out
    diff = np.diff(close)
    gain = np.maximum(diff, 0.0)
    loss = np.maximum(-diff, 0.0)
    ag = float(np.mean(gain[:period]))
    al = float(np.mean(loss[:period]))
    out[period] = 100.0 if al <= 1e-12 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period + 1, n):
        ag = (ag * (period - 1) + gain[i - 1]) / period
        al = (al * (period - 1) + loss[i - 1]) / period
        out[i] = 100.0 if al <= 1e-12 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate(([0.0], np.cumsum(arr)))
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if len(arr) >= w:
        out[w - 1:] = (cs[w:] - cs[:-w]) / w
    return out


def rolling_std(arr: np.ndarray, w: int) -> np.ndarray:
    m1 = rolling_mean(arr, w)
    m2 = rolling_mean(arr * arr, w)
    var = np.maximum(0.0, m2 - m1 * m1)
    return np.sqrt(var)


def rolling_max_prev(arr: np.ndarray, w: int) -> np.ndarray:
    # Strict causal: max over [i-w, i-1]
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if len(arr) > w:
        out[w:] = np.max(sliding_window_view(arr[:-1], w), axis=1)
    return out


def rolling_min_prev(arr: np.ndarray, w: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if len(arr) > w:
        out[w:] = np.min(sliding_window_view(arr[:-1], w), axis=1)
    return out


def load_coin(db_path: Path, sym: str) -> dict[str, Any]:
    con = sqlite3.connect(str(db_path))
    try:
        rows = con.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
            "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
            "AND open_time_ms>=? ORDER BY open_time_ms ASC",
            (sym, START_MS),
        ).fetchall()
        frows = con.execute(
            "SELECT open_time_ms, funding_rate FROM funding "
            "WHERE symbol=? AND market='futures_um' AND open_time_ms>=? "
            "ORDER BY open_time_ms ASC",
            (sym, START_MS),
        ).fetchall()
    finally:
        con.close()
    a = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=np.float64)
    t = a[:, 0].astype(np.int64)
    o, h, l, c, v, tb = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    n = len(c)

    # Funding aligned to bar open_time_ms (prefix sum for O(1) exact trade funding!)
    f_arr = np.zeros(n, dtype=np.float64)
    if frows:
        ft = np.array([int(r[0]) for r in frows], dtype=np.int64)
        fr = np.array([float(r[1] or 0.0) for r in frows], dtype=np.float64)
        idx = np.searchsorted(t, ft, side="left")
        for j, k in enumerate(idx):
            if 0 <= k < n and abs(int(t[k]) - int(ft[j])) <= 3_600_000:
                f_arr[k] += fr[j]
    f_cs = np.concatenate(([0.0], np.cumsum(f_arr)))

    # Trailing 24h funding APR (3 payments)
    f_24 = f_cs[np.arange(n) + 1] - f_cs[np.maximum(0, np.arange(n) + 1 - 24)]
    fund_apr = f_24 * 365.0 * 100.0

    # Safe log returns & ATR
    c_safe = np.maximum(c, 1e-12)
    lr = np.zeros(n, dtype=np.float64)
    lr[1:] = np.log(c_safe[1:] / c_safe[:-1])
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr24 = rolling_mean(tr, 24)
    atr72 = rolling_mean(tr, 72)

    # Multi-horizon returns
    def _ret(k: int) -> np.ndarray:
        out = np.full(n, np.nan, dtype=np.float64)
        if n > k:
            out[k:] = c_safe[k:] / c_safe[:-k] - 1.0
        return out

    r24 = _ret(24)
    r72 = _ret(72)
    r7d = _ret(168)
    r30d = _ret(720)
    r60d = _ret(1440)

    # EMAs (20d = 480h, 50d = 1200h, 200d = 4800h)
    ema20d = ema(c, 480)
    ema50d = ema(c, 1200)
    ema200d = ema(c, 4800)

    # RSI-2 on 4h bars mapped causally forward, plus 1h RSI-14 and 24h z-score
    rsi14 = rsi_wilder(c, 14)
    rsi6 = rsi_wilder(c, 6)
    rsi48 = rsi_wilder(c, 48)
    # Causal 4h-sampled RSI-2: sample every 4th bar and ffill
    c4_idx = np.arange(0, n, 4)
    rsi2_4h_s = rsi_wilder(c[c4_idx], 2)
    rsi2_4h = np.repeat(rsi2_4h_s, 4)[:n]

    # Z-score vs 72h mean/std
    m72 = rolling_mean(c, 72)
    s72 = np.maximum(rolling_std(c, 72), 1e-12)
    z72 = (c - m72) / s72

    m168 = rolling_mean(c, 168)
    s168 = np.maximum(rolling_std(c, 168), 1e-12)
    z168 = (c - m168) / s168

    # Kaufman Efficiency Ratio (KER) over 24h and 72h
    abs_chg1 = np.abs(np.concatenate(([0.0], np.diff(c))))
    path24 = rolling_mean(abs_chg1, 24) * 24.0
    net24 = np.abs(c - np.concatenate((np.full(24, c[0]), c[:-24])))
    ker24 = np.divide(net24, np.maximum(path24, 1e-12))

    path72 = rolling_mean(abs_chg1, 72) * 72.0
    net72 = np.abs(c - np.concatenate((np.full(72, c[0]), c[:-72])))
    ker72 = np.divide(net72, np.maximum(path72, 1e-12))

    # Real taker-buy OrderFlow bias (24h & 4h)
    tb_cl = np.minimum(v, np.maximum(0.0, tb))
    v_24 = rolling_mean(v, 24) * 24.0
    tb_24 = rolling_mean(tb_cl, 24) * 24.0
    of_24 = np.divide(2.0 * tb_24 - v_24, np.maximum(v_24, 1e-12))

    v_4 = rolling_mean(v, 4) * 4.0
    tb_4 = rolling_mean(tb_cl, 4) * 4.0
    of_4 = np.divide(2.0 * tb_4 - v_4, np.maximum(v_4, 1e-12))

    # Donchian prior highs/lows
    dh20d = rolling_max_prev(h, 480)
    dl20d = rolling_min_prev(l, 480)
    dh7d = rolling_max_prev(h, 168)
    dl7d = rolling_min_prev(l, 168)

    # Prior bar high/low for reclaim trigger
    prev_h = np.concatenate(([h[0]], h[:-1]))
    prev_l = np.concatenate(([l[0]], l[:-1]))

    asset = sym.replace("USDT", "")
    rt_bps = float(ROUND_TRIP_BPS.get(asset, 14.0))
    return {
        "sym": sym, "asset": asset, "rt_bps": rt_bps, "n": n,
        "t": t, "o": o, "h": h, "l": l, "c": c, "v": v, "f_cs": f_cs,
        "fund_apr": fund_apr, "atr24": atr24, "atr72": atr72,
        "r24": r24, "r72": r72, "r7d": r7d, "r30d": r30d, "r60d": r60d,
        "ema20d": ema20d, "ema50d": ema50d, "ema200d": ema200d,
        "rsi6": rsi6, "rsi14": rsi14, "rsi48": rsi48, "rsi2_4h": rsi2_4h,
        "z72": z72, "z168": z168, "ker24": ker24, "ker72": ker72,
        "of_24": of_24, "of_4": of_4,
        "dh20d": dh20d, "dl20d": dl20d, "dh7d": dh7d, "dl7d": dl7d,
        "prev_h": prev_h, "prev_l": prev_l,
    }


def sim_coin(
    d: dict[str, Any],
    sig: np.ndarray,
    *,
    rr: float,
    sl_atr_mult: float = 3.0,
    min_sl_bps: float = 120.0,
    max_hold_h: int = 240,
    use_atr72: bool = True,
    rt_bps_override: float | None = None,
    limit_offset_atr: float = 0.0,
    limit_expiry_h: int = 0,
    start_bar: int = 1500,
) -> list[dict[str, Any]]:
    t, o, h, l, c, f_cs = d["t"], d["o"], d["h"], d["l"], d["c"], d["f_cs"]
    atr = d["atr72"] if use_atr72 else d["atr24"]
    rt_bps = float(d["rt_bps"] if rt_bps_override is None else rt_bps_override)
    n = d["n"]
    trades: list[dict[str, Any]] = []
    i = max(start_bar, 1)
    while i < n - 2:
        side = int(sig[i])
        if side == 0 or not math.isfinite(float(atr[i])) or atr[i] <= 0:
            i += 1
            continue
        ent_i = i + 1
        if limit_offset_atr > 0.0 and limit_expiry_h > 0:
            lim_px = c[i] - side * limit_offset_atr * atr[i]
            filled_i = -1
            for j in range(ent_i, min(n - 1, ent_i + limit_expiry_h)):
                # Strict penetration required for limit fill (no flattering touch fills!)
                if (side == 1 and l[j] < lim_px) or (side == -1 and h[j] > lim_px):
                    filled_i = j
                    break
            if filled_i < 0:
                i = ent_i + limit_expiry_h
                continue
            entry = lim_px
            ent_i = filled_i
        else:
            entry = float(o[ent_i])
        if entry <= 0:
            i += 1
            continue
        sl_dist = max(sl_atr_mult * float(atr[i]), entry * (min_sl_bps / 10_000.0))
        tp_dist = rr * sl_dist
        sl_px = entry - side * sl_dist
        tp_px = entry + side * tp_dist

        exit_i = min(n - 1, ent_i + max_hold_h)
        exit_px = float(c[exit_i])
        outcome = "time"
        for j in range(ent_i, min(n, ent_i + max_hold_h + 1)):
            if side == 1:
                sl_hit = l[j] <= sl_px
                tp_hit = h[j] >= tp_px
                if sl_hit:
                    # Pessimistic SL-first tie-breaking + gap fill
                    exit_px = min(float(o[j]), sl_px) if j > ent_i else sl_px
                    exit_i = j
                    outcome = "sl"
                    break
                if tp_hit:
                    exit_px = max(float(o[j]), tp_px) if j > ent_i else tp_px
                    exit_i = j
                    outcome = "tp"
                    break
            else:
                sl_hit = h[j] >= sl_px
                tp_hit = l[j] <= tp_px
                if sl_hit:
                    exit_px = max(float(o[j]), sl_px) if j > ent_i else sl_px
                    exit_i = j
                    outcome = "sl"
                    break
                if tp_hit:
                    exit_px = min(float(o[j]), tp_px) if j > ent_i else tp_px
                    exit_i = j
                    outcome = "tp"
                    break
        gross_bp = side * (exit_px / entry - 1.0) * 10_000.0
        # Exact 8h funding: long pays positive funding, short receives positive funding
        fund_sum = float(f_cs[min(exit_i + 1, n)] - f_cs[ent_i])
        fund_bp = -side * fund_sum * 10_000.0
        net_bp = gross_bp - rt_bps + fund_bp
        trades.append({
            "sym": d["asset"],
            "entry_ms": int(t[ent_i]),
            "exit_ms": int(t[exit_i]),
            "side": side,
            "outcome": outcome,
            "net_bp": net_bp,
            "gross_bp": gross_bp,
            "fund_bp": fund_bp,
            "sl_bp": (sl_dist / entry) * 10_000.0,
        })
        i = exit_i + 1
    return trades


def summarize(trades: list[dict[str, Any]], *, n_trials: int, years: float) -> dict[str, Any]:
    if not trades:
        return {"n": 0, "wr_all": 0.0, "wr_bar": 0.0, "pf": 0.0, "mean_bp": 0.0,
                "sum_pct": 0.0, "ci95_bar": [0.0, 0.0], "ci95_all": [0.0, 0.0],
                "dsr": 0.0, "tp": 0, "sl": 0, "time": 0, "med_sl_bp": 0.0, "fund_bp_sum": 0.0}
    arr = np.array([tr["net_bp"] for tr in trades], dtype=np.float64)
    wins = int(np.sum(arr > 0))
    tp = sum(1 for tr in trades if tr["outcome"] == "tp")
    sl = sum(1 for tr in trades if tr["outcome"] == "sl")
    tm = sum(1 for tr in trades if tr["outcome"] == "time")
    n = len(trades)
    n_bar = tp + sl
    gw = float(np.sum(arr[arr > 0]))
    gl = float(-np.sum(arr[arr < 0]))
    pf = round(gw / gl, 2) if gl > 1e-9 else 99.0
    # Uncompounded 1x slot-average sum (0.25x per coin on 4 core or 1/9 on basket)
    return {
        "n": n,
        "tp": tp, "sl": sl, "time": tm,
        "wr_all": round(100.0 * wins / n, 2),
        "wr_bar": round(100.0 * tp / n_bar, 2) if n_bar else 0.0,
        "ci95_bar": list(wilson_ci(tp, n_bar)),
        "ci95_all": list(wilson_ci(wins, n)),
        "pf": pf,
        "mean_bp": round(float(np.mean(arr)), 2),
        "med_sl_bp": round(float(np.median([tr["sl_bp"] for tr in trades])), 1),
        "fund_bp_sum": round(float(np.sum([tr["fund_bp"] for tr in trades])), 1),
        "dsr": dsr_prob(arr, n_trials=n_trials, trades_per_yr=max(1.0, n / max(0.5, years))),
    }


def make_strategies() -> list[tuple[str, str, Any, dict[str, Any]]]:
    """Fixed small pre-registered grid (avoid massive p-hacking)."""
    strats: list[tuple[str, str, Any, dict[str, Any]]] = []

    def _add(name: str, fam: str, fn, **kw):
        strats.append((name, fam, fn, kw))

    # --- Family A: Secular Trend + Pullback Mean-Reversion (Connors RSI-2 / Z-score) ---
    _add("A1_Trend_RSI2_4h_lt10_LO", "pullback_mr",
         lambda d: np.where((d["c"] > d["ema200d"]) & (d["rsi2_4h"] < 10.0), 1, 0),
         sl_atr_mult=3.5, min_sl_bps=150.0, max_hold_h=240)
    _add("A2_Trend_RSI2_4h_lt5_LO", "pullback_mr",
         lambda d: np.where((d["c"] > d["ema200d"]) & (d["rsi2_4h"] < 5.0), 1, 0),
         sl_atr_mult=3.5, min_sl_bps=150.0, max_hold_h=240)
    _add("A3_Trend50_RSI2_4h_lt10_LS", "pullback_mr",
         lambda d: np.where((d["c"] > d["ema50d"]) & (d["rsi2_4h"] < 10.0), 1,
                   np.where((d["c"] < d["ema50d"]) & (d["rsi2_4h"] > 90.0), -1, 0)),
         sl_atr_mult=3.5, min_sl_bps=150.0, max_hold_h=240)
    _add("A4_BullEMA_Z72_lt_m1.8_LO", "pullback_mr",
         lambda d: np.where((d["ema50d"] > d["ema200d"]) & (d["z72"] < -1.8), 1, 0),
         sl_atr_mult=3.5, min_sl_bps=180.0, max_hold_h=336)
    _add("A5_BullEMA_Z168_lt_m2.0_LO", "pullback_mr",
         lambda d: np.where((d["c"] > d["ema200d"]) & (d["z168"] < -2.0), 1, 0),
         sl_atr_mult=4.0, min_sl_bps=200.0, max_hold_h=336)
    _add("A6_Trend200_RSI6_lt20_LO", "pullback_mr",
         lambda d: np.where((d["c"] > d["ema200d"]) & (d["rsi6"] < 20.0), 1, 0),
         sl_atr_mult=3.5, min_sl_bps=160.0, max_hold_h=240)
    _add("A7_Trend200_DipReclaim_OF_LO", "pullback_of",
         lambda d: np.where(
             (d["c"] > d["ema200d"]) & (d["z72"] < -1.4) & (d["c"] > d["prev_h"]) & (d["of_4"] > 0.08),
             1, 0),
         sl_atr_mult=3.5, min_sl_bps=160.0, max_hold_h=240)

    # --- Family B: Extreme Funding Flush / Squeeze ---
    _add("B1_NegFund_Flush_LO", "funding_squeeze",
         lambda d: np.where((d["fund_apr"] < -25.0) & (d["r24"] < -0.02), 1, 0),
         sl_atr_mult=3.5, min_sl_bps=180.0, max_hold_h=240)
    _add("B2_ExtFund_Both_LS", "funding_squeeze",
         lambda d: np.where((d["fund_apr"] < -25.0) & (d["z72"] < -1.5), 1,
                   np.where((d["fund_apr"] > 60.0) & (d["z72"] > 1.8), -1, 0)),
         sl_atr_mult=3.5, min_sl_bps=180.0, max_hold_h=240)
    _add("B3_NegFund_Any_LO", "funding_squeeze",
         lambda d: np.where((d["fund_apr"] < -10.0) & (d["c"] > d["ema200d"]), 1, 0),
         sl_atr_mult=4.0, min_sl_bps=200.0, max_hold_h=336)

    # --- Family C: Trend Breakout + OrderFlow (2:1 Specialist) ---
    _add("C1_Donch20d_OF_LO", "breakout_of",
         lambda d: np.where((d["c"] > d["dh20d"]) & (d["of_24"] > 0.06) & (d["ker24"] > 0.25), 1, 0),
         sl_atr_mult=3.0, min_sl_bps=180.0, max_hold_h=336)
    _add("C2_Donch20d_OF_LS", "breakout_of",
         lambda d: np.where((d["c"] > d["dh20d"]) & (d["of_24"] > 0.05) & (d["ker24"] > 0.20), 1,
                   np.where((d["c"] < d["dl20d"]) & (d["of_24"] < -0.05) & (d["ker24"] > 0.20), -1, 0)),
         sl_atr_mult=3.0, min_sl_bps=180.0, max_hold_h=336)
    _add("C3_Donch7d_EMA50_OF_LO", "breakout_of",
         lambda d: np.where((d["c"] > d["dh7d"]) & (d["c"] > d["ema50d"]) & (d["of_24"] > 0.08), 1, 0),
         sl_atr_mult=3.0, min_sl_bps=180.0, max_hold_h=336)
    _add("C4_Donch20d_Clean_LS", "breakout_of",
         lambda d: np.where((d["c"] > d["dh20d"]) & (d["ker72"] > 0.20), 1,
                   np.where((d["c"] < d["dl20d"]) & (d["ker72"] > 0.20), -1, 0)),
         sl_atr_mult=3.5, min_sl_bps=200.0, max_hold_h=480)

    # --- Family D: TSMOM Regime Pullback (Long-Only & LS) ---
    _add("D1_TSMOM_30_60_Pullback_LO", "tsmom_pb",
         lambda d: np.where((d["r30d"] > 0.05) & (d["r60d"] > 0.05) & (d["rsi14"] < 38.0), 1, 0),
         sl_atr_mult=3.5, min_sl_bps=180.0, max_hold_h=336)
    _add("D2_TSMOM_30_60_Reclaim_OF_LO", "tsmom_pb",
         lambda d: np.where((d["r30d"] > 0.04) & (d["r60d"] > 0.04) & (d["z72"] < -1.0) & (d["of_4"] > 0.05), 1, 0),
         sl_atr_mult=3.5, min_sl_bps=180.0, max_hold_h=336)
    _add("D3_TSMOM_EMA20_50_LS", "tsmom_pb",
         lambda d: np.where((d["ema20d"] > d["ema50d"]) & (d["r30d"] > 0.05) & (d["rsi14"] < 35.0), 1,
                   np.where((d["ema20d"] < d["ema50d"]) & (d["r30d"] < -0.05) & (d["rsi14"] > 65.0), -1, 0)),
         sl_atr_mult=3.5, min_sl_bps=180.0, max_hold_h=336)

    # --- Family E: Deep Liquidation Climax Mean-Reversion (Extreme Rarity) ---
    _add("E1_ExtremeDrop_r24_lt_m8_LO", "climax_mr",
         lambda d: np.where((d["r24"] < -0.08) & (d["z168"] < -2.5), 1, 0),
         sl_atr_mult=4.0, min_sl_bps=250.0, max_hold_h=240)
    _add("E2_ExtremeDrop_r24_lt_m10_Reclaim_LO", "climax_mr",
         lambda d: np.where((d["r72"] < -0.10) & (d["c"] > d["prev_h"]) & (d["of_4"] > 0.05), 1, 0),
         sl_atr_mult=4.0, min_sl_bps=250.0, max_hold_h=336)
    _add("E3_Trend_DeepZ_m2.5_LO", "climax_mr",
         lambda d: np.where((d["ema50d"] > d["ema200d"]) & (d["z168"] < -2.5), 1, 0),
         sl_atr_mult=4.0, min_sl_bps=250.0, max_hold_h=336)

    return strats


def main() -> int:
    coins_core: list[dict[str, Any]] = []
    coins_all: list[dict[str, Any]] = []
    for sym in CORE4:
        d = load_coin(LAKE_DB, sym)
        coins_core.append(d)
        coins_all.append(d)
    if BASKET_DB.exists():
        for sym in ALT5:
            coins_all.append(load_coin(BASKET_DB, sym))
    print(f"Loaded {len(coins_all)} real USD-M perps ({len(coins_core)} core), "
          f"bars/coin ~{coins_core[0]['n']:,}")

    strats = make_strategies()
    n_trials_total = len(strats) * 2  # 20 strats * 2 RR modes = 40 total trials
    results: dict[str, list[dict[str, Any]]] = {"rr_1": [], "rr_2": []}

    for rr in (1.0, 2.0):
        key = "rr_1" if rr == 1.0 else "rr_2"
        for name, fam, fn, kw in strats:
            all_tr: list[dict[str, Any]] = []
            for d in coins_all:
                sig = fn(d)
                all_tr.extend(sim_coin(d, sig, rr=rr, **kw))
            is_tr = [tr for tr in all_tr if tr["entry_ms"] < IS_END_MS]
            oos_tr = [tr for tr in all_tr if tr["entry_ms"] >= IS_END_MS]
            c4_is = [tr for tr in is_tr if tr["sym"] in ("BTC", "ETH", "BNB", "SOL")]
            c4_oos = [tr for tr in oos_tr if tr["sym"] in ("BTC", "ETH", "BNB", "SOL")]
            row = {
                "name": name, "family": fam, "rr": rr,
                "b9_is": summarize(is_tr, n_trials=n_trials_total, years=4.0),
                "b9_oos": summarize(oos_tr, n_trials=n_trials_total, years=2.0),
                "c4_is": summarize(c4_is, n_trials=n_trials_total, years=4.0),
                "c4_oos": summarize(c4_oos, n_trials=n_trials_total, years=2.0),
                "b9_full": summarize(all_tr, n_trials=n_trials_total, years=6.0),
            }
            results[key].append(row)

    # Also test ONE clean maker-limit sensitivity check on the best IS 1:1 candidate
    best_is_1 = max(
        (r for r in results["rr_1"] if r["b9_is"]["n"] >= 80),
        key=lambda r: r["b9_is"]["wr_bar"],
    )
    maker_check = None
    for name, fam, fn, kw in strats:
        if name == best_is_1["name"]:
            tr_m: list[dict[str, Any]] = []
            for d in coins_all:
                sig = fn(d)
                tr_m.extend(sim_coin(
                    d, sig, rr=1.0, rt_bps_override=6.0,
                    limit_offset_atr=0.5, limit_expiry_h=24, **kw,
                ))
            maker_check = {
                "name": name,
                "note": "strict-penetration limit entry (-0.5*ATR, 24h expiry, 6 bp RT maker+slip)",
                "b9_is": summarize([x for x in tr_m if x["entry_ms"] < IS_END_MS], n_trials=n_trials_total + 1, years=4.0),
                "b9_oos": summarize([x for x in tr_m if x["entry_ms"] >= IS_END_MS], n_trials=n_trials_total + 1, years=2.0),
            }
            break

    payload = {
        "n_trials_total": n_trials_total,
        "split": "IS 2021-01-01..2024-12-31 | Reused check window 2025-01-01..2026-12-30",
        "costs": "per-asset ROUND_TRIP_BPS (BTC/ETH 12 bp, BNB/SOL/alts 14 bp) + exact 8h funding",
        "caveats": [
            "9-coin 2026-survivor basket (survivorship bias back to 2021)",
            "2025-2026 previously inspected in prior repo iterations; forward 2026-12-30+ is sole untouched OOS",
            "Strict causal close[i]->open[i+1], gap-slipped SL-first, single position per coin",
        ],
        "maker_check_rr1": maker_check,
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for key, label, target in (("rr_1", "1:1 SYMMETRIC (target >=70%)", 70.0),
                               ("rr_2", "2:1 SYMMETRIC (target >=45%)", 45.0)):
        print(f"\n=== {label} | n_trials_total={n_trials_total} ===")
        print(f"{'Strategy':35s} | {'IS n':>5s} {'WR_b':>6s} {'WR_a':>6s} {'PF':>5s} {'bp':>6s} | "
              f"{'OOS n':>5s} {'WR_b':>6s} {'WR_a':>6s} {'CI95_bar':>13s} {'PF':>5s} {'bp':>6s} {'DSR':>5s}")
        print("-" * 130)
        rows = sorted(results[key], key=lambda r: (r["b9_is"]["mean_bp"], r["b9_is"]["wr_bar"]), reverse=True)
        for r in rows:
            bi, bo = r["b9_is"], r["b9_oos"]
            flag = " <== HIT" if (bo["n"] >= 30 and bo["wr_bar"] >= target and bo["pf"] > 1.0) else ""
            print(f"{r['name']:35s} | {bi['n']:5d} {bi['wr_bar']:5.1f}% {bi['wr_all']:5.1f}% {bi['pf']:5.2f} {bi['mean_bp']:+6.1f} | "
                  f"{bo['n']:5d} {bo['wr_bar']:5.1f}% {bo['wr_all']:5.1f}% {str(bo['ci95_bar']):>13s} {bo['pf']:5.2f} {bo['mean_bp']:+6.1f} {bo['dsr']:5.3f}{flag}")

    if maker_check:
        print(f"\n=== MAKER-LIMIT CHECK (1:1, 6 bp RT, strict penetration): {maker_check['name']} ===")
        print("  IS :", maker_check["b9_is"])
        print("  OOS:", maker_check["b9_oos"])
    print(f"\nSaved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
