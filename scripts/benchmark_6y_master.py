#!/usr/bin/env python3
"""Master 6-Year (2021-01-01 -> 2026-12-29) Causal Benchmark for P----11.

Anti-overfitting lock:
  - IS (Design/Select):  2021-01-01 -> 2024-12-31 (4 full years)
  - OOS (Blind Verify):  2025-01-01 -> 2026-12-29 (2 full years)

Tests:
  A) All 15 q99lab.bots strategies + Malaysian SNR (raw & +OrderFlow) +
     current BO_stp_d20_s2.0_k0.18_LS baseline + TP1-TP4 ladder variants.
  B) $10 -> $100 compounding reality check (exact fees, slip, 8h funding,
     conservative SL-first tie-breaking, liquidation guard).
  C) Tab-by-tab causal IC / WR / t-stat audit for:
     - Normal formulas (F01..F44)
     - Emotion V2 formulas (EF01..EF30)
     - Physics blocks (8 blocks)
     - Hedge Fund suite (HF-T1A..HF-T5C)
     - New candidate replacement formulas (real taker_buy_base CVD/delta,
       absorption, SFP/fakeout, Malaysian SNR, Donchian, TSMOM, LS factor,
       funding z-score, vol squeeze).

Outputs gitignored JSON to `backtest/out/hydrated/benchmark_6y_master.json`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
BASKET_DB = ROOT / "data" / "market_store" / "research_basket.db"
OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "benchmark_6y_master.json"

CORE = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
BASKET = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT")

IS_START_MS = int(dt.datetime(2021, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
IS_END_MS = int(dt.datetime(2024, 12, 31, 23, 59, 59, tzinfo=dt.UTC).timestamp() * 1000)
OOS_START_MS = int(dt.datetime(2025, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)

TAKER_RT_BPS = 12.0   # Binance VIP0 USD-M taker 10 bp RT + 2 bp slippage
MAKER_RT_BPS = 4.0    # Post-only strict-penetration maker 4 bp RT


def _load_asset(conn: sqlite3.Connection, sym: str) -> dict[str, np.ndarray]:
    rows = conn.execute(
        "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base, trades "
        "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
        "ORDER BY open_time_ms ASC",
        (sym,),
    ).fetchall()
    if not rows:
        return {}
    arr = np.array(rows, dtype=float)
    ts = arr[:, 0].astype(np.int64)
    o, h, l, c, v = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
    tb = np.where(np.isfinite(arr[:, 6]), arr[:, 6], 0.5 * v)
    delta = 2.0 * tb - v  # true aggressive buy - aggressive sell volume

    frows = conn.execute(
        "SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC",
        (sym,),
    ).fetchall()
    fts = np.array([r[0] for r in frows], dtype=np.int64) if frows else np.zeros(0, dtype=np.int64)
    fr = np.array([r[1] for r in frows], dtype=float) if frows else np.zeros(0, dtype=float)
    # Map funding to hourly bar index causally (rate paid at funding_time)
    fund_h = np.zeros(len(ts), dtype=float)
    if fts.size:
        idx = np.searchsorted(ts, fts)
        ok = (idx < len(ts)) & (np.abs(ts[np.minimum(idx, len(ts) - 1)] - fts) < 3600_000)
        np.add.at(fund_h, idx[ok], fr[ok])
    # Rolling 7d (168h) annualized funding APR
    csum_f = np.concatenate([[0.0], np.cumsum(fund_h)])
    apr_168 = np.zeros(len(ts), dtype=float)
    if len(ts) > 168:
        apr_168[168:] = (csum_f[169:] - csum_f[:-169]) * (8760.0 / 168.0) * 100.0
    # Cumulative funding per bar for fast trade funding PnL
    return {
        "sym": sym, "ts": ts, "o": o, "h": h, "l": l, "c": c, "v": v,
        "tb": tb, "delta": delta, "fund_h": fund_h, "fund_csum": csum_f, "apr_168": apr_168,
    }


def ema(x: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    a = 2.0 / (span + 1.0)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1.0 - a) * out[i - 1]
    return out


def atr_arr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 72) -> np.ndarray:
    tr = np.empty_like(c, dtype=float)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    return ema(tr, period)


def ker_arr(c: np.ndarray, win: int = 168) -> np.ndarray:
    out = np.zeros_like(c, dtype=float)
    diffs = np.abs(np.diff(c, prepend=c[0]))
    cs = np.concatenate([[0.0], np.cumsum(diffs)])
    if len(c) > win:
        path = cs[win + 1:] - cs[1:-win]
        net = np.abs(c[win:] - c[:-win])
        out[win:] = np.where(path > 1e-12, net / path, 0.0)
    return out


def rolling_max(x: np.ndarray, w: int) -> np.ndarray:
    """Strictly prior max over [i-w, i-1] (causal, excludes current bar i)."""
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full_like(x, np.nan, dtype=float)
    if len(x) > w:
        out[w:] = np.max(sliding_window_view(x[:-1], w), axis=1)
    return out


def rolling_min(x: np.ndarray, w: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full_like(x, np.nan, dtype=float)
    if len(x) > w:
        out[w:] = np.min(sliding_window_view(x[:-1], w), axis=1)
    return out


def _simulate_trades(
    trades_raw: list[dict],
    *,
    label: str,
    equity0: float = 10.0,
    risk_pct: float = 1.0,
    max_lev: float = 1.0,
) -> dict[str, Any]:
    """Chronological non-overlapping-per-asset portfolio stats for IS, OOS, FULL."""
    trades_raw.sort(key=lambda t: t["entry_ts"])

    def _stats(rows: list[dict]) -> dict[str, Any]:
        if not rows:
            return {"n": 0, "wr": 0.0, "pf": 0.0, "ret_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "final_eq": equity0, "mean_bps": 0.0}
        eq = equity0
        peak = equity0
        mdd = 0.0
        wins_bp = losses_bp = 0.0
        n_win = 0
        rets = []
        by_year: dict[int, float] = {}
        for r in rows:
            net_bp = float(r["net_bps"])
            stop_frac = max(0.004, float(r["stop_frac"]))
            # Position notional sized by risk_pct of equity, capped by max_lev * eq
            notional = min(eq * max_lev, (eq * (risk_pct / 100.0)) / stop_frac)
            pnl = notional * (net_bp / 10_000.0)
            eq_new = max(0.01, eq + pnl)
            ret = (eq_new - eq) / max(eq, 1e-9)
            rets.append(ret)
            eq = eq_new
            peak = max(peak, eq)
            mdd = min(mdd, (eq - peak) / peak)
            yr = dt.datetime.fromtimestamp(r["entry_ts"] / 1000, tz=dt.UTC).year
            by_year[yr] = (1.0 + by_year.get(yr, 0.0)) * (1.0 + ret) - 1.0
            if net_bp > 0:
                n_win += 1
                wins_bp += net_bp
            else:
                losses_bp += abs(net_bp)
        pf = round(wins_bp / losses_bp, 3) if losses_bp > 1e-9 else (99.0 if wins_bp > 0 else 0.0)
        mean_r = float(np.mean(rets))
        sd_r = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        span_yrs = max(0.25, (rows[-1]["exit_ts"] - rows[0]["entry_ts"]) / (365.25 * 86400_000))
        tpy = len(rows) / span_yrs
        sharpe = round((mean_r / sd_r) * math.sqrt(tpy), 2) if sd_r > 1e-12 else 0.0
        return {
            "n": len(rows),
            "wr": round(n_win / len(rows) * 100.0, 2),
            "pf": pf,
            "mean_bps": round(float(np.mean([r["net_bps"] for r in rows])), 2),
            "ret_pct": round((eq / equity0 - 1.0) * 100.0, 2),
            "mdd_pct": round(mdd * 100.0, 2),
            "sharpe": sharpe,
            "final_eq": round(eq, 2),
            "by_year": {str(k): round(v * 100.0, 2) for k, v in sorted(by_year.items())},
        }

    is_rows = [r for r in trades_raw if IS_START_MS <= r["entry_ts"] <= IS_END_MS]
    oos_rows = [r for r in trades_raw if r["entry_ts"] >= OOS_START_MS]
    return {
        "name": label,
        "is_2021_2024": _stats(is_rows),
        "oos_2025_2026": _stats(oos_rows),
        "full_6y": _stats(trades_raw),
    }


def _exit_single(d: dict, i: int, side: int, entry: float, sl: float, tp: float, max_hold: int, rt_bps: float) -> tuple[int, float, str]:
    """Strictly causal SL-first single-exit trade resolver with exact 8h funding."""
    h, l, c, fc = d["h"], d["l"], d["c"], d["fund_csum"]
    n = len(c)
    end = min(n - 1, i + max_hold)
    exit_i = end
    exit_px = float(c[end])
    reason = "TIME"
    for j in range(i + 1, end + 1):
        sl_hit = (l[j] <= sl) if side == 1 else (h[j] >= sl)
        tp_hit = (h[j] >= tp) if side == 1 else (l[j] <= tp)
        if sl_hit:  # pessimistic SL-first tie-breaking
            exit_i, exit_px, reason = j, sl, "SL"
            break
        if tp_hit:
            exit_i, exit_px, reason = j, tp, "TP"
            break
    gross_bps = side * (exit_px - entry) / max(entry, 1e-12) * 10_000.0
    # Long pays positive funding, short receives positive funding
    fund_bps = -side * (fc[exit_i + 1] - fc[i + 1]) * 10_000.0
    return exit_i, gross_bps + fund_bps - rt_bps, reason


def _exit_trail(d: dict, i: int, side: int, entry: float, sl0: float, trail_arr: np.ndarray, max_hold: int, rt_bps: float) -> tuple[int, float, str]:
    """Causal trailing-stop exit (Turtle / Donchian / Trend systems)."""
    h, l, c, fc = d["h"], d["l"], d["c"], d["fund_csum"]
    n = len(c)
    end = min(n - 1, i + max_hold)
    sl = sl0
    exit_i = end
    exit_px = float(c[end])
    reason = "TIME"
    for j in range(i + 1, end + 1):
        if side == 1:
            if l[j] <= sl:
                exit_i, exit_px, reason = j, sl, "STOP"
                break
            tv = trail_arr[j]
            if np.isfinite(tv) and tv > sl:
                sl = float(tv)
        else:
            if h[j] >= sl:
                exit_i, exit_px, reason = j, sl, "STOP"
                break
            tv = trail_arr[j]
            if np.isfinite(tv) and tv < sl:
                sl = float(tv)
    gross_bps = side * (exit_px - entry) / max(entry, 1e-12) * 10_000.0
    fund_bps = -side * (fc[exit_i + 1] - fc[i + 1]) * 10_000.0
    return exit_i, gross_bps + fund_bps - rt_bps, reason


def _exit_ladder_tp1_4(
    d: dict, i: int, side: int, entry: float, risk_dist: float,
    rungs: tuple[float, float, float, float] = (0.75, 1.5, 2.5, 4.0),
    weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    be_after_tp1: bool = True,
    max_hold: int = 336,
    rt_bps: float = TAKER_RT_BPS,
) -> tuple[int, float, int]:
    """Causal 4-rung partial TP1-TP4 ladder with pessimistic SL-first per bar."""
    h, l, c, fc = d["h"], d["l"], d["c"], d["fund_csum"]
    n = len(c)
    end = min(n - 1, i + max_hold)
    sl = entry - side * risk_dist
    tps = [entry + side * risk_dist * r for r in rungs]
    filled = [False, False, False, False]
    rem = 1.0
    pnl_bps = 0.0
    exit_i = end
    hit_tp = 0
    for j in range(i + 1, end + 1):
        sl_hit = (l[j] <= sl) if side == 1 else (h[j] >= sl)
        if sl_hit:
            # Close remaining weight at SL
            gross_bps = side * (sl - entry) / entry * 10_000.0
            fund_bps = -side * (fc[j + 1] - fc[i + 1]) * 10_000.0
            pnl_bps += rem * (gross_bps + fund_bps - rt_bps)
            rem = 0.0
            exit_i = j
            break
        for k in range(4):
            if filled[k]:
                continue
            tp_hit = (h[j] >= tps[k]) if side == 1 else (l[j] <= tps[k])
            if tp_hit:
                w = weights[k]
                filled[k] = True
                hit_tp = k + 1
                rem = max(0.0, rem - w)
                gross_bps = side * (tps[k] - entry) / entry * 10_000.0
                fund_bps = -side * (fc[j + 1] - fc[i + 1]) * 10_000.0
                pnl_bps += w * (gross_bps + fund_bps - rt_bps)
                if k == 0 and be_after_tp1:
                    # Move stop to breakeven + fee cover
                    sl = entry * (1.0 + side * (rt_bps * 1.1 / 10_000.0))
        if rem <= 1e-9:
            exit_i = j
            break
    if rem > 1e-9:
        px = float(c[end])
        gross_bps = side * (px - entry) / entry * 10_000.0
        fund_bps = -side * (fc[end + 1] - fc[i + 1]) * 10_000.0
        pnl_bps += rem * (gross_bps + fund_bps - rt_bps)
        exit_i = end
    return exit_i, pnl_bps, hit_tp


def run_strategy_suite(data: dict[str, dict], basket_data: dict[str, dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Run all 20 strategies causally across core 4 (and 9-asset basket)."""
    results: list[dict] = []
    trade_bags: dict[str, list[dict]] = {}

    # Precompute common arrays on core 4
    feats: dict[str, dict] = {}
    for sym, d in data.items():
        c, h, l, _o, v, delta = d["c"], d["h"], d["l"], d["o"], d["v"], d["delta"]
        n = len(c)
        a24 = atr_arr(h, l, c, 24)
        a72 = atr_arr(h, l, c, 72)
        e50 = ema(c, 50)
        e200 = ema(c, 200)
        e504 = ema(c, 504)
        vma168 = ema(v, 168)
        k168 = ker_arr(c, 168)
        hh20d, ll20d = rolling_max(h, 480), rolling_min(l, 480)
        hh10d, ll10d = rolling_max(h, 240), rolling_min(l, 240)
        hh55d, ll55d = rolling_max(h, 1320), rolling_min(l, 1320)
        hh4h, ll4h = rolling_max(h, 48), rolling_min(l, 48)  # 48h (~12 x 4h bars) swing
        hh7d, ll7d = rolling_max(h, 168), rolling_min(l, 168)
        # Delta rolling z-score (real taker_buy_base)
        d_ma = ema(delta, 72)
        d_sd = np.sqrt(np.maximum(ema((delta - d_ma) ** 2, 168), 1e-9))
        d_z = (delta - d_ma) / d_sd
        # Rolling 24h delta sum / volume sum
        cs_d = np.concatenate([[0.0], np.cumsum(delta)])
        cs_v = np.concatenate([[0.0], np.cumsum(v)])
        d_imb24 = np.zeros(n)
        d_imb24[24:] = (cs_d[25:] - cs_d[1:-24]) / np.maximum(cs_v[25:] - cs_v[1:-24], 1e-9)
        # Rolling 14d (336h) return & vol
        ret14 = np.zeros(n)
        ret14[336:] = c[336:] / np.maximum(c[:-336], 1e-9) - 1.0
        # 20-bar BB z-score on 1h / 24h
        cs_c = np.concatenate([[0.0], np.cumsum(c)])
        cs_c2 = np.concatenate([[0.0], np.cumsum(c * c)])
        ma48 = np.full(n, np.nan)
        sd48 = np.full(n, np.nan)
        ma48[48:] = (cs_c[49:] - cs_c[1:-48]) / 48.0
        var48 = (cs_c2[49:] - cs_c2[1:-48]) / 48.0 - ma48[48:] ** 2
        sd48[48:] = np.sqrt(np.maximum(var48, 1e-12))
        bb_z48 = np.where(np.isfinite(sd48) & (sd48 > 1e-9), (c - ma48) / sd48, 0.0)
        # Funding z-score over 30 days (720h)
        apr = d["apr_168"]
        apr_ma = ema(apr, 720)
        apr_sd = np.sqrt(np.maximum(ema((apr - apr_ma) ** 2, 720), 1.0))
        apr_z = (apr - apr_ma) / apr_sd
        feats[sym] = {
            "a24": a24, "a72": a72, "e50": e50, "e200": e200, "e504": e504,
            "vma168": vma168, "k168": k168,
            "hh20d": hh20d, "ll20d": ll20d, "hh10d": hh10d, "ll10d": ll10d,
            "hh55d": hh55d, "ll55d": ll55d, "hh4h": hh4h, "ll4h": ll4h,
            "hh7d": hh7d, "ll7d": ll7d,
            "d_z": d_z, "d_imb24": d_imb24, "ret14": ret14, "bb_z48": bb_z48,
            "apr": apr, "apr_z": apr_z,
        }

    def _run(label: str, fn) -> dict:
        rows = []
        for sym, d in data.items():
            rows.extend(fn(sym, d, feats[sym]))
        trade_bags[label] = rows
        res = _simulate_trades(rows, label=label)
        results.append(res)
        return res

    # 1. Baseline locked BO_stp_d20_s2.0_k0.18_LS
    def s_bo_locked(sym, d, f):
        c, _h, _l, v, ts = d["c"], d["h"], d["l"], d["v"], d["ts"]
        out, i, n = [], 520, len(c)
        while i < n - 360:
            a = f["a72"][i]
            hh, ll = f["hh20d"][i], f["ll20d"][i]
            if not (np.isfinite(hh) and a > 0 and f["k168"][i] >= 0.18 and v[i] >= f["vma168"][i]):
                i += 1
                continue
            side = 0
            if c[i] > hh and c[i] > f["e504"][i] and f["apr"][i] <= 35.0:
                side = 1
            elif c[i] < ll and c[i] < f["e504"][i] and f["apr"][i] >= -35.0:
                side = -1
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.004)
            rr = max(1.0, min(3.0, 1.4 + 1.0 * min(1.0, f["k168"][i]) + 0.6 * min(1.0, f["k168"][i] / 0.35)))
            sl = entry - side * rdist
            tp = entry + side * rdist * rr
            ei, nb, rsn = _exit_single(d, i, side, entry, sl, tp, 336, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 2. q99 S-tier: 4-hour fake breakouts (Swing Failure Pattern / reclaim)
    def s_4h_fakeout(sym, d, f):
        c, h, l, o, _v, ts = d["c"], d["h"], d["l"], d["o"], d["v"], d["ts"]
        out, i, n = [], 200, len(c)
        while i < n - 120:
            hh, ll, a = f["hh4h"][i], f["ll4h"][i], f["a24"][i]
            if not (np.isfinite(hh) and a > 0):
                i += 1
                continue
            side = 0
            # Bearish SFP: wick above 48h high, close back below it
            if h[i] > hh and c[i] < hh and (h[i] - max(o[i], c[i])) > 0.35 * (h[i] - l[i]):
                side = -1
                sl = h[i] + 0.4 * a
            # Bullish SFP: wick below 48h low, close back above it
            elif l[i] < ll and c[i] > ll and (min(o[i], c[i]) - l[i]) > 0.35 * (h[i] - l[i]):
                side = 1
                sl = l[i] - 0.4 * a
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(abs(entry - sl), 0.8 * a, entry * 0.005)
            sl = entry - side * rdist
            tp = entry + side * rdist * 2.0
            ei, nb, rsn = _exit_single(d, i, side, entry, sl, tp, 96, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 3. q99 S-tier: Turtle Rules (1983) System 1 (20d breakout, 10d exit)
    def s_turtle_20_10(sym, d, f):
        c, _h, _l, ts = d["c"], d["h"], d["l"], d["ts"]
        out, i, n = [], 500, len(c)
        while i < n - 720:
            hh, ll, a = f["hh20d"][i], f["ll20d"][i], f["a72"][i]
            if not (np.isfinite(hh) and a > 0):
                i += 1
                continue
            side = 1 if c[i] > hh else (-1 if c[i] < ll else 0)
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            sl0 = entry - side * rdist
            trail = f["ll10d"] if side == 1 else f["hh10d"]
            ei, nb, rsn = _exit_trail(d, i, side, entry, sl0, trail, 720, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 4. Turtle System 2 (55d breakout, 20d exit)
    def s_turtle_55_20(sym, d, f):
        c, _h, _l, ts = d["c"], d["h"], d["l"], d["ts"]
        out, i, n = [], 1340, len(c)
        while i < n - 960:
            hh, ll, a = f["hh55d"][i], f["ll55d"][i], f["a72"][i]
            if not (np.isfinite(hh) and a > 0):
                i += 1
                continue
            side = 1 if c[i] > hh else (-1 if c[i] < ll else 0)
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            sl0 = entry - side * rdist
            trail = f["ll20d"] if side == 1 else f["hh20d"]
            ei, nb, rsn = _exit_trail(d, i, side, entry, sl0, trail, 960, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 5. q99 S-tier claim: Gann angles (1x1 causal ATR-scaled fan from last 7d pivot)
    def s_gann_angles(sym, d, f):
        c, h, l, ts = d["c"], d["h"], d["l"], d["ts"]
        out, i, n = [], 200, len(c)
        piv_px = c[168]
        piv_i = 168
        piv_dir = 1
        while i < n - 240:
            a = f["a72"][i]
            if a <= 0:
                i += 1
                continue
            # Causal swing pivot update every 72h extreme
            if i - piv_i >= 72:
                seg_l, seg_h = l[i - 72:i], h[i - 72:i]
                if np.argmin(seg_l) > np.argmax(seg_h):
                    piv_i = i - 72 + int(np.argmin(seg_l))
                    piv_px, piv_dir = float(l[piv_i]), 1
                else:
                    piv_i = i - 72 + int(np.argmax(seg_h))
                    piv_px, piv_dir = float(h[piv_i]), -1
            dt_b = max(1, i - piv_i)
            g1x1 = piv_px + piv_dir * (0.15 * a * dt_b)
            prev_g = piv_px + piv_dir * (0.15 * a * max(0, dt_b - 1))
            side = 0
            if piv_dir == 1 and c[i - 1] <= prev_g and c[i] > g1x1 and c[i] > f["e200"][i]:
                side = 1
            elif piv_dir == -1 and c[i - 1] >= prev_g and c[i] < g1x1 and c[i] < f["e200"][i]:
                side = -1
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 2.0, 240, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 6. q99 A-tier: 14-day trend (TSMOM)
    def s_tsmom_14d(sym, d, f):
        c, ts = d["c"], d["ts"]
        out, i, n = [], 520, len(c)
        while i < n - 360:
            a, r14 = f["a72"][i], f["ret14"][i]
            if a <= 0 or abs(r14) < 0.04 or f["k168"][i] < 0.16:
                i += 1
                continue
            side = 1 if r14 > 0 else -1
            entry = c[i]
            rdist = max(2.2 * a, entry * 0.006)
            sl = entry - side * rdist
            ei, nb, rsn = _exit_single(d, i, side, entry, sl, entry + side * rdist * 2.2, 336, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 7. q99 B-tier: Gann swings (break of prior 7d swing high/low)
    def s_gann_swings(sym, d, f):
        c, _h, _l, ts = d["c"], d["h"], d["l"], d["ts"]
        out, i, n = [], 200, len(c)
        while i < n - 240:
            hh, ll, a = f["hh7d"][i], f["ll7d"][i], f["a72"][i]
            if not (np.isfinite(hh) and a > 0):
                i += 1
                continue
            side = 1 if (c[i] > hh and c[i - 1] <= hh) else (-1 if (c[i] < ll and c[i - 1] >= ll) else 0)
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 1.8, 168, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 8. q99 B-tier: Betting against the crowd (extreme funding z + taker delta reversal)
    def s_bet_against_crowd(sym, d, f):
        c, ts = d["c"], d["ts"]
        out, i, n = [], 750, len(c)
        while i < n - 240:
            az, dz, a = f["apr_z"][i], f["d_z"][i], f["a72"][i]
            side = 0
            if az > 2.0 and dz < -0.5 and f["apr"][i] > 20.0:
                side = -1
            elif az < -2.0 and dz > 0.5 and f["apr"][i] < -10.0:
                side = 1
            if side == 0 or a <= 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 2.0, 168, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 9. q99 C-tier: Elliott Wave causal impulse-pullback proxy
    def s_elliott_proxy(sym, d, f):
        c, ts = d["c"], d["ts"]
        out, i, n = [], 300, len(c)
        while i < n - 240:
            # Wave 1 impulse + Wave 2 retracement (38-62%) + resume
            a = f["a72"][i]
            r_imp = (c[i - 48] - c[i - 168]) / max(c[i - 168], 1e-9)
            r_pb = (c[i] - c[i - 48]) / max(abs(c[i - 48] - c[i - 168]), 1e-9)
            side = 0
            if r_imp > 0.06 and -0.65 <= r_pb <= -0.35 and c[i] > c[i - 1]:
                side = 1
            elif r_imp < -0.06 and -0.65 <= r_pb <= -0.35 and c[i] < c[i - 1]:
                side = -1
            if side == 0 or a <= 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 2.0, 168, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 10. q99 C-tier: Mean reversion (BB z-score fade in chop)
    def s_mean_rev(sym, d, f):
        c, ts = d["c"], d["ts"]
        out, i, n = [], 200, len(c)
        while i < n - 120:
            bz, a = f["bb_z48"][i], f["a24"][i]
            if f["k168"][i] > 0.25 or a <= 0:
                i += 1
                continue
            side = -1 if bz > 2.2 else (1 if bz < -2.2 else 0)
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 1.5, 72, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 11. q99 D-tier: SMC FVG/OB touch standalone
    def s_smc_fvg(sym, d, f):
        c, h, l, ts = d["c"], d["h"], d["l"], d["ts"]
        out, i, n = [], 100, len(c)
        fvgs = []
        while i < n - 96:
            a = f["a24"][i]
            # Record causal FVG from i-2..i
            if l[i] > h[i - 2] and (l[i] - h[i - 2]) > 0.3 * a:
                fvgs.append((1, h[i - 2], l[i], i))
            elif h[i] < l[i - 2] and (l[i - 2] - h[i]) > 0.3 * a:
                fvgs.append((-1, h[i], l[i - 2], i))
            fvgs = [x for x in fvgs if i - x[3] <= 72][-20:]
            side = 0
            for d_f, lo_f, hi_f, fi in fvgs:
                if i - fi < 2:
                    continue
                if d_f == 1 and l[i] <= hi_f and c[i] >= lo_f:
                    side = 1
                    fvgs.remove((d_f, lo_f, hi_f, fi))
                    break
                if d_f == -1 and h[i] >= lo_f and c[i] <= hi_f:
                    side = -1
                    fvgs.remove((d_f, lo_f, hi_f, fi))
                    break
            if side == 0 or a <= 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(1.8 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 1.8, 72, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 12. q99 D-tier: Volume profile POC fade (rolling 7d volume-weighted modal bin)
    def s_vol_profile(sym, d, f):
        c, v, ts = d["c"], d["v"], d["ts"]
        out, i, n = [], 200, len(c)
        while i < n - 96:
            if i % 4 != 0:
                i += 1
                continue
            cw, vw, a = c[i - 168:i], v[i - 168:i], f["a24"][i]
            lo, hi = float(cw.min()), float(cw.max())
            if hi - lo <= 1e-9 or a <= 0:
                i += 1
                continue
            hist, edges = np.histogram(cw, bins=16, range=(lo, hi), weights=vw)
            poc = float(0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]))
            dist = (c[i] - poc) / a
            side = -1 if dist > 3.0 else (1 if dist < -3.0 else 0)
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, poc, 72, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 13. q99 D-tier: Range trading
    def s_range_fade(sym, d, f):
        c, ts = d["c"], d["ts"]
        out, i, n = [], 200, len(c)
        while i < n - 96:
            hh, ll, a = f["hh7d"][i], f["ll7d"][i], f["a24"][i]
            if not (np.isfinite(hh) and a > 0 and f["k168"][i] < 0.15):
                i += 1
                continue
            rng = hh - ll
            pos = (c[i] - ll) / max(rng, 1e-9)
            side = -1 if pos > 0.92 else (1 if pos < 0.08 else 0)
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(1.8 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 1.5, 72, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 14. q99 F-tier: ICT killzone sweep (13-16 UTC NY open sweep of prior 24h)
    def s_ict_killzone(sym, d, f):
        c, h, l, ts = d["c"], d["h"], d["l"], d["ts"]
        out, i, n = [], 100, len(c)
        hh24, ll24 = rolling_max(h, 24), rolling_min(l, 24)
        while i < n - 72:
            hr = (int(ts[i]) // 3600_000) % 24
            a = f["a24"][i]
            if hr not in (13, 14, 15, 16) or a <= 0 or not np.isfinite(hh24[i]):
                i += 1
                continue
            side = 0
            if h[i] > hh24[i] and c[i] < hh24[i]:
                side = -1
            elif l[i] < ll24[i] and c[i] > ll24[i]:
                side = 1
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(1.5 * a, entry * 0.004)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 2.0, 48, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 15. q99 F-tier: Triangle breakouts (tightening 48h range vs 168h range)
    def s_triangle(sym, d, f):
        c, _h, _l, ts = d["c"], d["h"], d["l"], d["ts"]
        out, i, n = [], 200, len(c)
        hh48, ll48 = f["hh4h"], f["ll4h"]
        while i < n - 120:
            a = f["a24"][i]
            r48 = hh48[i] - ll48[i]
            r168 = f["hh7d"][i] - f["ll7d"][i]
            if not (np.isfinite(r48) and r168 > 0 and r48 < 0.55 * r168 and a > 0):
                i += 1
                continue
            side = 1 if c[i] > hh48[i] else (-1 if c[i] < ll48[i] else 0)
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(1.8 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 2.0, 96, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 16. q99 F-tier: Simple funding-rate fade
    def s_funding_fade(sym, d, f):
        c, ts = d["c"], d["ts"]
        out, i, n = [], 200, len(c)
        while i < n - 168:
            apr, a = f["apr"][i], f["a72"][i]
            side = -1 if apr > 25.0 else (1 if apr < -10.0 else 0)
            if side == 0 or a <= 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 1.5, 96, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 17. Malaysian SNR raw (fresh RBD/DBR body-close pivot zone retest)
    def s_malaysian_snr(sym, d, f, *, require_of: bool = False):
        c, o, h, l, ts = d["c"], d["o"], d["h"], d["l"], d["ts"]
        out, i, n = [], 200, len(c)
        zones = []  # (dir, lvl, created_i, fresh)
        while i < n - 168:
            a = f["a24"][i]
            # Detect Malaysian A-shape (resistance = close[j-1] > open[j-1], close[j] < open[j] at body joint)
            # and V-shape (support = close[j-1] < open[j-1], close[j] > open[j]) with strong impulse away
            if i >= 6 and a > 0:
                j = i - 3
                b1 = c[j - 1] - o[j - 1]
                b2 = c[j] - o[j]
                if b1 > 0.3 * a and b2 < -0.3 * a and (max(c[j - 1], o[j]) - min(c[i], l[i])) > 1.8 * a:
                    zones.append((-1, max(c[j - 1], o[j]), i))  # fresh A-shape resistance
                elif b1 < -0.3 * a and b2 > 0.3 * a and (max(c[i], h[i]) - min(c[j - 1], o[j])) > 1.8 * a:
                    zones.append((1, min(c[j - 1], o[j]), i))   # fresh V-shape support
                zones = [z for z in zones if i - z[2] <= 240][-18:]
            side = 0
            hit_z = None
            for z in zones:
                zdir, zlvl, zci = z
                if i - zci < 4:
                    continue
                if abs(c[i] - zlvl) <= 0.35 * a or (l[i] <= zlvl <= h[i]):
                    if zdir == 1 and c[i] >= zlvl:
                        if (not require_of) or (f["d_z"][i] > 0.3 or f["d_imb24"][i] > 0.02):
                            side, hit_z = 1, z
                            break
                    elif zdir == -1 and c[i] <= zlvl:
                        if (not require_of) or (f["d_z"][i] < -0.3 or f["d_imb24"][i] < -0.02):
                            side, hit_z = -1, z
                            break
            if hit_z is not None:
                zones.remove(hit_z)  # strictly fresh (first touch only)
            if side == 0 or a <= 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.005)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 2.0, 168, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 18. 20d Breakout + Real OrderFlow Delta confirmation (y_zhe_ confluence!)
    def s_bo_plus_of(sym, d, f):
        c, v, ts = d["c"], d["v"], d["ts"]
        out, i, n = [], 520, len(c)
        while i < n - 360:
            a, hh, ll = f["a72"][i], f["hh20d"][i], f["ll20d"][i]
            if not (np.isfinite(hh) and a > 0 and f["k168"][i] >= 0.16 and v[i] >= f["vma168"][i]):
                i += 1
                continue
            side = 0
            if c[i] > hh and c[i] > f["e504"][i] and f["d_imb24"][i] > 0.01 and f["apr"][i] <= 35.0:
                side = 1
            elif c[i] < ll and c[i] < f["e504"][i] and f["d_imb24"][i] < -0.01 and f["apr"][i] >= -35.0:
                side = -1
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.004)
            ei, nb, rsn = _exit_single(d, i, side, entry, entry - side * rdist, entry + side * rdist * 2.2, 336, TAKER_RT_BPS)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": rsn})
            i = ei + 1
        return out

    # 19. TP1-TP4 Ladder on BO_stp_d20_s2.0_k0.18_LS
    def s_bo_tp1_4(sym, d, f, rungs=(0.75, 1.5, 2.5, 4.0), weights=(0.25, 0.25, 0.25, 0.25), be=True):
        c, v, ts = d["c"], d["v"], d["ts"]
        out, i, n = [], 520, len(c)
        while i < n - 360:
            a, hh, ll = f["a72"][i], f["hh20d"][i], f["ll20d"][i]
            if not (np.isfinite(hh) and a > 0 and f["k168"][i] >= 0.18 and v[i] >= f["vma168"][i]):
                i += 1
                continue
            side = 0
            if c[i] > hh and c[i] > f["e504"][i] and f["apr"][i] <= 35.0:
                side = 1
            elif c[i] < ll and c[i] < f["e504"][i] and f["apr"][i] >= -35.0:
                side = -1
            if side == 0:
                i += 1
                continue
            entry = c[i]
            rdist = max(2.0 * a, entry * 0.004)
            ei, nb, htp = _exit_ladder_tp1_4(d, i, side, entry, rdist, rungs=rungs, weights=weights, be_after_tp1=be, max_hold=336)
            out.append({"sym": sym, "entry_ts": int(ts[i]), "exit_ts": int(ts[ei]), "side": side, "net_bps": nb, "stop_frac": rdist / entry, "reason": f"TP{htp}" if htp else "SL_TIME"})
            i = ei + 1
        return out

    # Run all individual strategies
    _run("BO_stp_d20_locked", s_bo_locked)
    _run("BO_d20_plus_OrderFlow", s_bo_plus_of)
    _run("BO_d20_TP1_4_0.75_1.5_2.5_4_BE", lambda s, d, f: s_bo_tp1_4(s, d, f, (0.75, 1.5, 2.5, 4.0), (0.25, 0.25, 0.25, 0.25), True))
    _run("BO_d20_TP1_4_1_2_3_4.5_BE", lambda s, d, f: s_bo_tp1_4(s, d, f, (1.0, 2.0, 3.0, 4.5), (0.25, 0.25, 0.25, 0.25), True))
    _run("BO_d20_TP1_4_1_2_3_4.5_noBE", lambda s, d, f: s_bo_tp1_4(s, d, f, (1.0, 2.0, 3.0, 4.5), (0.25, 0.25, 0.25, 0.25), False))
    _run("q99_S_4h_fake_breakout", s_4h_fakeout)
    _run("q99_S_turtle_20_10", s_turtle_20_10)
    _run("q99_S_turtle_55_20", s_turtle_55_20)
    _run("q99_S_gann_angles", s_gann_angles)
    _run("q99_A_tsmom_14d", s_tsmom_14d)
    _run("q99_B_gann_swings", s_gann_swings)
    _run("q99_B_bet_against_crowd", s_bet_against_crowd)
    _run("q99_C_elliott_proxy", s_elliott_proxy)
    _run("q99_C_mean_reversion", s_mean_rev)
    _run("q99_D_smc_fvg", s_smc_fvg)
    _run("q99_D_volume_profile", s_vol_profile)
    _run("q99_D_range_trading", s_range_fade)
    _run("q99_F_ict_killzone", s_ict_killzone)
    _run("q99_F_triangle_breakout", s_triangle)
    _run("q99_F_funding_fade", s_funding_fade)
    _run("malaysian_snr_raw", lambda s, d, f: s_malaysian_snr(s, d, f, require_of=False))
    _run("malaysian_snr_plus_OF", lambda s, d, f: s_malaysian_snr(s, d, f, require_of=True))

    # 20. q99 A-tier: Cross-sectional Long-Short Factor Basket (9 real futures assets, weekly rebalance)
    common_ts = None
    for sym, d in basket_data.items():
        s = set(d["ts"].tolist())
        common_ts = s if common_ts is None else (common_ts & s)
    if common_ts and len(common_ts) > 5000:
        cts = np.array(sorted(common_ts), dtype=np.int64)
        idx_map = {}
        for sym, d in basket_data.items():
            pos = np.searchsorted(d["ts"], cts)
            idx_map[sym] = pos
        ls_trades = []
        step_h = 168  # weekly rebalance
        lb_h = 336    # 14d momentum factor + low-funding carry
        for k in range(lb_h, len(cts) - step_h, step_h):
            scores = {}
            for sym, d in basket_data.items():
                i0, i1 = int(idx_map[sym][k - lb_h]), int(idx_map[sym][k])
                c0, c1 = d["c"][i0], d["c"][i1]
                mom = (c1 / max(c0, 1e-9)) - 1.0
                # Combine 14d momentum - 0.5 * crowded annualized funding
                apr = d["apr_168"][i1]
                scores[sym] = mom - 0.002 * apr
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            longs = [x[0] for x in ranked[:2]]
            shorts = [x[0] for x in ranked[-2:]]
            # Equal-weight basket return net of fees & exact funding
            legs = []
            for sym, side in [(s, 1) for s in longs] + [(s, -1) for s in shorts]:
                d = basket_data[sym]
                i1, i2 = int(idx_map[sym][k]), int(idx_map[sym][k + step_h])
                gross = side * (d["c"][i2] / d["c"][i1] - 1.0) * 10_000.0
                fund = -side * (d["fund_csum"][i2 + 1] - d["fund_csum"][i1 + 1]) * 10_000.0
                legs.append(gross + fund - TAKER_RT_BPS)
            ls_trades.append({
                "sym": "LS9", "entry_ts": int(cts[k]), "exit_ts": int(cts[k + step_h]),
                "side": 0, "net_bps": float(np.mean(legs)), "stop_frac": 0.05, "reason": "REBAL",
            })
        trade_bags["q99_A_LS_factor_basket9"] = ls_trades
        results.append(_simulate_trades(ls_trades, label="q99_A_LS_factor_basket9"))

    results.sort(key=lambda r: r["is_2021_2024"]["ret_pct"], reverse=True)
    return results, trade_bags


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Fast Spearman IC, sign hit rate, and count."""
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) > 1e-12)
    n = int(ok.sum())
    if n < 30:
        return 0.0, 0.0, n
    xv, yv = x[ok], y[ok]
    rx = np.argsort(np.argsort(xv)).astype(float)
    ry = np.argsort(np.argsort(yv)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    ic = float((rx * ry).sum() / den) if den > 1e-12 else 0.0
    hr = float(np.mean(np.sign(xv) == np.sign(yv)))
    return round(ic, 4), round(hr * 100.0, 2), n


def run_formula_ic_audit(data: dict[str, dict]) -> dict[str, Any]:
    """Audit normal F01-F44, Emotion V2 EF01-EF30, Physics blocks, Hedge Fund HF-T*, and new candidates."""
    from app.emotion_v2 import compute_emotion_v2
    from app.formulas import compute_all
    from app.hedgefund import compute_hedgefund_suite
    from app.models import FormulaContext
    def pb_blocks(*_a, **_kw): raise RuntimeError('physics_blocks removed in Step 3')

    # Sample every 24h across 2021-2026 on BTC & ETH & SOL & BNB (IS vs OOS separated!)
    horizon = 24  # 24h forward return
    buckets_is: dict[str, list[tuple[float, float]]] = {}
    buckets_oos: dict[str, list[tuple[float, float]]] = {}

    def _push(d_map: dict, k: str, val: Any, fwd: float) -> None:
        if val is None or isinstance(val, bool):
            return
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return
        if math.isfinite(fv) and abs(fv) > 1e-9:
            d_map.setdefault(k, []).append((fv, fwd))

    t0 = time.time()
    samples = 0
    for sym, d in data.items():
        c, o, h, l, v, delta, ts, apr = d["c"], d["o"], d["h"], d["l"], d["v"], d["delta"], d["ts"], d["apr_168"]
        n = len(c)
        # Step 48h keeps audit fast (~4,000 samples across 4 assets = strong statistical power!)
        for i in range(520, n - horizon - 1, 48):
            fwd = (c[i + horizon] / c[i] - 1.0)
            target = buckets_is if ts[i] <= IS_END_MS else buckets_oos
            samples += 1
            w = 180
            cw = c[i - w + 1:i + 1].tolist()
            ow = o[i - w + 1:i + 1].tolist()
            hw = h[i - w + 1:i + 1].tolist()
            lw = l[i - w + 1:i + 1].tolist()
            vw = v[i - w + 1:i + 1].tolist()
            f_rate = float(d["fund_h"][max(0, i - 8):i + 1].sum())

            # Normal formulas F01-F44
            try:
                ctx = FormulaContext(
                    symbol=sym[:3], tf="tf5", W=60,
                    P=cw, V=vw, T=list(range(len(cw))), hist=None,
                    O=ow, H=hw, L=lw,
                    funding_rate=f_rate,
                )
                res_f = compute_all(ctx)
                for fid, val in (res_f.values or {}).items():
                    if isinstance(fid, int) and 1 <= fid <= 44:
                        _push(target, f"F{fid:02d}", val, fwd)
            except Exception as exc:
                print(f"[warn] compute_all {sym} i={i}: {exc}", flush=True)

            # Emotion V2 EF01-EF30
            try:
                em = compute_emotion_v2(
                    symbol=sym[:3], tf="tf5",
                    opens=ow, highs=hw, lows=lw, closes=cw, volumes=vw,
                    futures_metrics={"funding_rate": f_rate},
                )
                for frec in em.get("formulas", []):
                    _push(target, frec["id"], frec.get("value"), fwd)
            except Exception as exc:
                print(f"[warn] compute_emotion_v2 {sym} i={i}: {exc}", flush=True)

            # Physics 8 blocks
            try:
                pb = pb_blocks(cw, hw, lw, vw, W=60)
                for bk, bv in pb.items():
                    _push(target, f"PB_{bk}", float(bv.get("side", 0)) * float(bv.get("strength", 0.0)), fwd)
            except Exception as exc:
                print(f"[warn] pb_blocks {sym} i={i}: {exc}", flush=True)

            # Hedge Fund 15 formulas
            try:
                hf = compute_hedgefund_suite(
                    symbol=sym[:3], opens=ow, highs=hw, lows=lw, closes=cw, volumes=vw,
                    futures_metrics={"funding_rate": f_rate},
                )
                for hr in hf.get("formulas", []):
                    _push(target, hr["id"], hr.get("value"), fwd)
            except Exception as exc:
                print(f"[warn] compute_hedgefund_suite {sym} i={i}: {exc}", flush=True)

            # Candidate replacement signals (real taker_buy_base delta + trend + breakout + SFP + carry)
            dw = delta[i - 72 + 1:i + 1]
            vsum72 = max(float(v[i - 72 + 1:i + 1].sum()), 1e-9)
            _push(target, "NEW_delta_imb_24h", float(delta[i - 23:i + 1].sum()) / max(float(v[i - 23:i + 1].sum()), 1e-9), fwd)
            _push(target, "NEW_delta_imb_72h", float(dw.sum()) / vsum72, fwd)
            r14 = float(c[i] / c[i - 336] - 1.0)
            r20 = float(c[i] / c[i - 480] - 1.0)
            _push(target, "NEW_tsmom_14d", r14, fwd)
            _push(target, "NEW_tsmom_20d", r20, fwd)
            hh20 = float(h[i - 480:i].max())
            ll20 = float(l[i - 480:i].min())
            _push(target, "NEW_donchian_pos20d", 2.0 * ((c[i] - ll20) / max(hh20 - ll20, 1e-9)) - 1.0, fwd)
            _push(target, "NEW_funding_carry_contrarian", -apr[i] / 30.0, fwd)
            _push(target, "NEW_vol_adjusted_trend", r14 / max(float(np.std(np.diff(np.log(c[i - 168:i + 1])))) * math.sqrt(336), 1e-6), fwd)
            hh48 = float(h[i - 48:i].max())
            ll48 = float(l[i - 48:i].min())
            sfp = -1.0 if (h[i] > hh48 and c[i] < hh48) else (1.0 if (l[i] < ll48 and c[i] > ll48) else 0.0)
            if sfp != 0.0:
                _push(target, "NEW_4h_sfp", sfp, fwd)

    def _summarize(bmap: dict[str, list[tuple[float, float]]]) -> dict[str, dict]:
        out = {}
        for k, pts in sorted(bmap.items()):
            arr = np.array(pts, dtype=float)
            ic, hr, n = _spearman(arr[:, 0], arr[:, 1])
            out[k] = {"ic": ic, "hr_pct": hr, "n": n}
        return out

    s_is = _summarize(buckets_is)
    s_oos = _summarize(buckets_oos)
    combined = {}
    for k in sorted(set(s_is) | set(s_oos)):
        vis, voos = s_is.get(k, {"ic": 0, "hr_pct": 0, "n": 0}), s_oos.get(k, {"ic": 0, "hr_pct": 0, "n": 0})
        combined[k] = {"is": vis, "oos": voos, "consistent_pos": (vis["ic"] > 0.015 and voos["ic"] > 0.005)}
    print(f"[IC audit] done samples={samples} keys={len(combined)} elapsed={time.time()-t0:.1f}s", flush=True)
    return combined


def main() -> int:
    t0 = time.time()
    print("[bench] loading 6-year core data from lake.db...", flush=True)
    conn = sqlite3.connect(str(LAKE_DB))
    data = {s: _load_asset(conn, s) for s in CORE}
    conn.close()
    for s, d in data.items():
        print(f"  {s}: {len(d['ts'])} bars  {dt.datetime.fromtimestamp(d['ts'][0]/1000, tz=dt.UTC).date()} -> {dt.datetime.fromtimestamp(d['ts'][-1]/1000, tz=dt.UTC).date()}  fund_nonzero={(d['fund_h']!=0).sum()}", flush=True)

    basket_data = dict(data)
    if BASKET_DB.exists():
        bconn = sqlite3.connect(str(BASKET_DB))
        for s in BASKET:
            if s not in basket_data:
                bd = _load_asset(bconn, s)
                if bd:
                    basket_data[s] = bd
        bconn.close()
    print(f"[bench] basket assets loaded: {list(basket_data.keys())}", flush=True)

    print("\n[bench] running 23 strategies across 6 years (2021-2024 IS vs blind 2025-2026 OOS)...", flush=True)
    strat_results, trade_bags = run_strategy_suite(data, basket_data)

    # Select winning uncorrelated IS strategies for Ensemble + $10 -> $100 reality check
    winners_is = [r["name"] for r in strat_results if r["is_2021_2024"]["pf"] >= 1.15 and r["is_2021_2024"]["n"] >= 60 and not r["name"].startswith("BO_d20_TP1_4")]
    ens_trades = []
    for k in ("BO_d20_TP1_4_1_2_3_4.5_noBE", "q99_S_turtle_55_20", "q99_A_LS_factor_basket9", "q99_B_bet_against_crowd", "malaysian_snr_plus_OF"):
        if k in trade_bags:
            ens_trades.extend(trade_bags[k])
    compounding = {
        "ensemble_1x_r1pct": _simulate_trades(list(ens_trades), label="Ensemble_1x_1pct", equity0=10.0, risk_pct=1.0, max_lev=1.0),
        "ensemble_2x_r2pct": _simulate_trades(list(ens_trades), label="Ensemble_2x_2pct", equity0=10.0, risk_pct=2.0, max_lev=2.0),
        "ensemble_3x_r3pct": _simulate_trades(list(ens_trades), label="Ensemble_3x_3pct", equity0=10.0, risk_pct=3.0, max_lev=3.0),
        "bo_locked_1x_r1pct": _simulate_trades(list(trade_bags["BO_stp_d20_locked"]), label="BO_locked_1x_1pct", equity0=10.0, risk_pct=1.0, max_lev=1.0),
        "bo_locked_3x_r3pct": _simulate_trades(list(trade_bags["BO_stp_d20_locked"]), label="BO_locked_3x_3pct", equity0=10.0, risk_pct=3.0, max_lev=3.0),
        "bo_tp14_3x_r3pct": _simulate_trades(list(trade_bags["BO_d20_TP1_4_1_2_3_4.5_noBE"]), label="BO_TP1_4_3x_3pct", equity0=10.0, risk_pct=3.0, max_lev=3.0),
        "turtle_20_10_3x_r2pct": _simulate_trades(list(trade_bags["q99_S_turtle_20_10"]), label="Turtle20_3x_2pct", equity0=10.0, risk_pct=2.0, max_lev=3.0),
        "turtle_55_20_3x_r3pct": _simulate_trades(list(trade_bags["q99_S_turtle_55_20"]), label="Turtle55_3x_3pct", equity0=10.0, risk_pct=3.0, max_lev=3.0),
    }

    print("\n=== STRATEGY RANKING (SORTED BY 2021-2024 IS RETURN, 1x / 1% RISK) ===")
    print(f"{'STRATEGY':32s} | {'IS(21-24) n/WR/PF/Ret/MDD':30s} | {'OOS(25-26) n/WR/PF/Ret/MDD':30s} | {'FULL 6y Ret/MDD/$10->$'}")
    print("-" * 124)
    for r in strat_results:
        si, so, sf = r["is_2021_2024"], r["oos_2025_2026"], r["full_6y"]
        print(
            f"{r['name']:32s} | "
            f"{si['n']:3d}/{si['wr']:5.1f}%/{si['pf']:4.2f}/{si['ret_pct']:+6.1f}%/{si['mdd_pct']:5.1f}% | "
            f"{so['n']:3d}/{so['wr']:5.1f}%/{so['pf']:4.2f}/{so['ret_pct']:+6.1f}%/{so['mdd_pct']:5.1f}% | "
            f"{sf['ret_pct']:+6.1f}% / {sf['mdd_pct']:5.1f}% / ${sf['final_eq']:.2f}"
        )

    print("\n=== $10 -> $100 COMPOUNDING REALITY CHECK (CAUSAL, FEES + FUNDING) ===")
    for k, r in compounding.items():
        si, so, sf = r["is_2021_2024"], r["oos_2025_2026"], r["full_6y"]
        print(f"  {k:24s} IS:{si['ret_pct']:+7.1f}% (DD {si['mdd_pct']:5.1f}%) | OOS:{so['ret_pct']:+7.1f}% (DD {so['mdd_pct']:5.1f}%) | 6y: $10 -> ${sf['final_eq']:7.2f} (Sh {sf['sharpe']:.2f}, PF {sf['pf']:.2f}, n={sf['n']})")

    print("\n[bench] running Tab-by-Tab IC audit (F01-F44, EF01-EF30, Physics, HedgeFund, New)...", flush=True)
    ic_audit = run_formula_ic_audit(data)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "split": {"is": "2021-01-01..2024-12-31", "oos": "2025-01-01..2026-12-29"},
        "costs": {"taker_rt_bps": TAKER_RT_BPS, "maker_rt_bps": MAKER_RT_BPS, "funding": "exact_8h_historical"},
        "winners_is": winners_is,
        "strategies": strat_results,
        "compounding_10_to_100": compounding,
        "formula_ic_audit": ic_audit,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[bench] wrote {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
