#!/usr/bin/env python3
"""True Concurrent Portfolio 6-Year Research (2021-01-01 -> 2026-12-29).

Strict anti-overfitting & honesty guarantees:
  - IS (Design):      2021-01-01 -> 2024-12-31 (4 years)
  - Blind OOS:        2025-01-01 -> 2026-12-29 (2 years)
  - Ex-2021 stress:   2022-01-01 -> 2026-12-29 (5 years)
  - True hourly mark-to-market equity with STRICT concurrent portfolio
    gross leverage cap (NO hidden 4x sequential compounding!).
  - Strictly causal signals at close[t-1], fill at open[t] (next bar!),
    gap-slipped stops, pessimistic SL-first intrabar tie-breaking,
    exact 8h historical funding P&L every hour, Binance VIP0 taker 12 bp RT
    (10 bp fee + 2 bp slip) and maker 4 bp RT strict-penetration fills.
  - Liquidation guard: if equity <= 0.05 (bust), stop trading.

Outputs gitignored JSON to backtest/out/hydrated/research_high_wr_6y.json.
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
OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "research_high_wr_6y.json"

CORE4 = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
BASKET9 = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT",
    "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
)

IS_END_MS = int(dt.datetime(2024, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp() * 1000)
OOS_START_MS = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
EX2021_START_MS = int(dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)

TAKER_SIDE_BPS = 6.0   # 5 bp fee + 1 bp slip per side => 12 bp RT
MAKER_SIDE_BPS = 2.0   # 2 bp maker per side => 4 bp RT (strict penetration only)


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    if x.size == 0:
        return out
    a = 2.0 / (span + 1.0)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1.0 - a) * out[i - 1]
    return out


def _atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 72) -> np.ndarray:
    tr = np.empty_like(c, dtype=float)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    return _ema(tr, period)


def _rolling_max_prev(x: np.ndarray, w: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full(len(x), np.nan, dtype=float)
    if len(x) > w:
        out[w:] = np.max(sliding_window_view(x[:-1], w), axis=1)
    return out


def _rolling_min_prev(x: np.ndarray, w: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full(len(x), np.nan, dtype=float)
    if len(x) > w:
        out[w:] = np.min(sliding_window_view(x[:-1], w), axis=1)
    return out


def _rsi(c: np.ndarray, period: int = 14) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up = np.maximum(d, 0.0)
    dn = np.maximum(-d, 0.0)
    au = _ema(up, 2 * period - 1)
    ad = _ema(dn, 2 * period - 1)
    rs = au / np.maximum(ad, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _ker(c: np.ndarray, win: int = 168) -> np.ndarray:
    out = np.zeros(len(c), dtype=float)
    diffs = np.abs(np.diff(c, prepend=c[0]))
    cs = np.concatenate([[0.0], np.cumsum(diffs)])
    if len(c) > win:
        path = cs[win + 1:] - cs[1:-win]
        net = np.abs(c[win:] - c[:-win])
        out[win:] = np.where(path > 1e-12, net / path, 0.0)
    return out


def load_all() -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    sources = [(LAKE_DB, CORE4), (BASKET_DB, BASKET9[4:])]
    for db, syms in sources:
        con = sqlite3.connect(str(db))
        try:
            for sym in syms:
                rows = con.execute(
                    "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
                    "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
                    "ORDER BY open_time_ms ASC",
                    (sym,),
                ).fetchall()
                arr = np.array(rows, dtype=float)
                ts = arr[:, 0].astype(np.int64)
                o, h, l, c, v = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
                tb = np.where(np.isfinite(arr[:, 6]), arr[:, 6], 0.5 * v)
                delta = 2.0 * tb - v
                frows = con.execute(
                    "SELECT open_time_ms, funding_rate FROM funding "
                    "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC",
                    (sym,),
                ).fetchall()
                fund_h = np.zeros(len(ts), dtype=float)
                if frows:
                    fts = np.array([r[0] for r in frows], dtype=np.int64)
                    fr = np.array([r[1] for r in frows], dtype=float)
                    idx = np.searchsorted(ts, fts)
                    ok = (idx < len(ts)) & (np.abs(ts[np.minimum(idx, len(ts) - 1)] - fts) < 3600_000)
                    np.add.at(fund_h, idx[ok], fr[ok])
                csum_f = np.concatenate([[0.0], np.cumsum(fund_h)])
                apr_168 = np.zeros(len(ts), dtype=float)
                if len(ts) > 168:
                    apr_168[168:] = (csum_f[169:] - csum_f[:-169]) * (8760.0 / 168.0) * 100.0
                # Precompute features causally (all indexed at t use bars <= t)
                a72 = _atr(h, l, c, 72)
                a24 = _atr(h, l, c, 24)
                e20d = _ema(c, 480)
                e50d = _ema(c, 1200)
                e200d = _ema(c, 4800)
                e504 = _ema(c, 504)
                e200h = _ema(c, 200)
                e48h = _ema(c, 48)
                k168 = _ker(c, 168)
                hh20 = _rolling_max_prev(h, 480)
                ll20 = _rolling_min_prev(l, 480)
                hh10 = _rolling_max_prev(h, 240)
                ll10 = _rolling_min_prev(l, 240)
                hh55 = _rolling_max_prev(h, 1320)
                ll55 = _rolling_min_prev(l, 1320)
                hh30 = _rolling_max_prev(h, 720)
                ll30 = _rolling_min_prev(l, 720)
                hh15 = _rolling_max_prev(h, 360)
                ll15 = _rolling_min_prev(l, 360)
                # 24h delta imbalance
                cs_d = np.concatenate([[0.0], np.cumsum(delta)])
                cs_v = np.concatenate([[0.0], np.cumsum(v)])
                of24 = np.zeros(len(c))
                of24[24:] = (cs_d[25:] - cs_d[1:-24]) / np.maximum(cs_v[25:] - cs_v[1:-24], 1e-9)
                # Multi-horizon volatility (720h log-ret std)
                lr = np.zeros(len(c))
                lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))
                cs_r = np.concatenate([[0.0], np.cumsum(lr)])
                cs_r2 = np.concatenate([[0.0], np.cumsum(lr * lr)])
                vol30 = np.full(len(c), 0.01)
                if len(c) > 720:
                    m = (cs_r[721:] - cs_r[1:-720]) / 720.0
                    var = np.maximum((cs_r2[721:] - cs_r2[1:-720]) / 720.0 - m * m, 1e-10)
                    vol30[720:] = np.sqrt(var) * math.sqrt(8760.0)  # annualized
                # RSI on 24h-sampled approx (smooth) & 1h
                rsi24 = _rsi(c, 24)
                rsi48 = _rsi(c, 48)
                # BB z-score 72h
                cs_c = np.concatenate([[0.0], np.cumsum(c)])
                cs_c2 = np.concatenate([[0.0], np.cumsum(c * c)])
                bbz = np.zeros(len(c))
                if len(c) > 96:
                    mc = (cs_c[97:] - cs_c[1:-96]) / 96.0
                    vc = np.maximum((cs_c2[97:] - cs_c2[1:-96]) / 96.0 - mc * mc, 1e-12)
                    bbz[96:] = (c[96:] - mc) / np.sqrt(vc)
                out[sym] = {
                    "sym": sym, "ts": ts, "o": o, "h": h, "l": l, "c": c, "v": v,
                    "fund_h": fund_h, "apr_168": apr_168,
                    "a24": a24, "a72": a72, "e48h": e48h, "e200h": e200h,
                    "e504": e504, "e20d": e20d, "e50d": e50d, "e200d": e200d,
                    "k168": k168, "vol30": vol30, "of24": of24,
                    "hh10": hh10, "ll10": ll10, "hh15": hh15, "ll15": ll15,
                    "hh20": hh20, "ll20": ll20, "hh30": hh30, "ll30": ll30,
                    "hh55": hh55, "ll55": ll55,
                    "rsi24": rsi24, "rsi48": rsi48, "bbz": bbz,
                    "lr": lr,
                }
        finally:
            con.close()
    return out


def align_panel(data: dict[str, dict], syms: tuple[str, ...]) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Align all symbols onto a common sorted hourly timestamp grid."""
    common = np.array(sorted(set(data[syms[0]]["ts"].tolist()).union(
        *[set(data[s]["ts"].tolist()) for s in syms[1:]]
    )), dtype=np.int64)
    # Build aligned arrays using forward-fill only for missing close; valid mask for real bars
    T = len(common)
    ts_map = {int(t): i for i, t in enumerate(common)}
    panel: dict[str, dict[str, np.ndarray]] = {}
    for s in syms:
        d = data[s]
        valid = np.zeros(T, dtype=bool)
        idx = np.fromiter((ts_map[int(t)] for t in d["ts"]), dtype=np.int64, count=len(d["ts"]))
        aligned: dict[str, np.ndarray] = {}
        valid[idx] = True
        for k, arr in d.items():
            if k in ("sym", "ts"):
                continue
            buf = np.zeros(T, dtype=float) if k in ("fund_h", "v", "lr") else np.full(T, np.nan, dtype=float)
            buf[idx] = arr
            if k not in ("fund_h", "v", "lr"):
                # ffill NaNs only after first valid observation (strictly causal)
                last = np.nan
                for t in range(T):
                    if np.isfinite(buf[t]):
                        last = buf[t]
                    elif np.isfinite(last):
                        buf[t] = last
            aligned[k] = buf
        aligned["valid"] = valid
        panel[s] = aligned
    return common, panel


def _metrics(eq_curve: np.ndarray, ts: np.ndarray, trades: list[dict], start_ms: int, end_ms: int | None = None) -> dict[str, Any]:
    mask = ts >= start_ms
    if end_ms is not None:
        mask &= ts <= end_ms
    if mask.sum() < 24:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "ret_pct": 0.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0, "final_eq": 10.0}
    sub_eq = eq_curve[mask]
    sub_ts = ts[mask]
    # Rebase equity to $10 at window start for fair comparison
    eq0 = max(float(sub_eq[0]), 1e-6)
    norm = sub_eq / eq0 * 10.0
    final_eq = float(norm[-1])
    ret_pct = (final_eq / 10.0 - 1.0) * 100.0
    yrs = max(0.1, (int(sub_ts[-1]) - int(sub_ts[0])) / (365.25 * 86400_000))
    cagr = ((max(final_eq, 0.01) / 10.0) ** (1.0 / yrs) - 1.0) * 100.0
    peak = np.maximum.accumulate(norm)
    dd = (norm - peak) / np.maximum(peak, 1e-9)
    mdd = float(np.min(dd)) * 100.0
    # Daily returns for clean Sharpe (avoid hourly autocorr noise)
    d_eq = norm[::24]
    d_ret = np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-9)
    sd = float(np.std(d_ret, ddof=1)) if len(d_ret) > 2 else 0.0
    sharpe = (float(np.mean(d_ret)) / sd * math.sqrt(365.25)) if sd > 1e-12 else 0.0
    calmar = (cagr / abs(mdd)) if abs(mdd) > 0.5 else 0.0
    tr = [r for r in trades if r["entry_ts"] >= start_ms and (end_ms is None or r["entry_ts"] <= end_ms)]
    if tr:
        wins = [r["pnl_usd"] for r in tr if r["pnl_usd"] > 0]
        losses = [abs(r["pnl_usd"]) for r in tr if r["pnl_usd"] <= 0]
        wr = len(wins) / len(tr) * 100.0
        pf = (sum(wins) / sum(losses)) if sum(losses) > 1e-9 else (99.0 if wins else 0.0)
        avg_r = float(np.mean([r["r_mult"] for r in tr]))
    else:
        wr, pf, avg_r = 0.0, 0.0, 0.0
    # Year-by-year returns
    by_year: dict[str, float] = {}
    years = sorted({dt.datetime.fromtimestamp(int(x) / 1000, tz=dt.timezone.utc).year for x in sub_ts})
    for yr in years:
        ym = np.array([dt.datetime.fromtimestamp(int(x) / 1000, tz=dt.timezone.utc).year == yr for x in sub_ts])
        ye = norm[ym]
        if len(ye) >= 2:
            by_year[str(yr)] = round((float(ye[-1]) / max(float(ye[0]), 1e-9) - 1.0) * 100.0, 1)
    return {
        "n": len(tr),
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "avg_r": round(avg_r, 3),
        "ret_pct": round(ret_pct, 1),
        "cagr_pct": round(cagr, 1),
        "mdd_pct": round(mdd, 1),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "final_eq": round(final_eq, 2),
        "by_year": by_year,
    }


def _hit_100_date(eq_curve: np.ndarray, ts: np.ndarray, start_eq: float = 10.0) -> str | None:
    scaled = eq_curve / max(float(eq_curve[0]), 1e-9) * start_eq
    hit = np.where(scaled >= 100.0)[0]
    if hit.size == 0:
        return None
    return dt.datetime.fromtimestamp(int(ts[hit[0]]) / 1000, tz=dt.timezone.utc).strftime("%Y-%m-%d")


def sim_sleeve_portfolio(
    common: np.ndarray,
    panel: dict[str, dict],
    syms: tuple[str, ...],
    *,
    label: str,
    breakout: str = "hh20",          # hh20 | hh55 | dual
    trail: str = "10",               # 10 | 20 | dual | chand3
    max_lev: float = 1.0,            # STRICT total concurrent gross portfolio leverage!
    slot_cap: float = 0.25,          # max fraction of eq per asset (before max_lev scaling)
    sl_atr: float = 2.0,
    partial_frac: float = 0.0,       # e.g. 0.35 sold at partial_r
    partial_r: float = 1.2,
    be_after_partial: bool = False,
    filter_ema: bool = False,        # require close > e504 for long, < e504 for short
    filter_of: bool = False,         # require 24h delta confirms side
    filter_fund: float = 999.0,      # max abs 7d funding APR
    filter_breadth: bool = False,    # require >=50% basket aligned w/ e20d
    inv_vol: bool = False,           # inverse-ATR vol sizing
    fee_side_bps: float = TAKER_SIDE_BPS,
    start_idx: int = 1350,
    pullback_maker: bool = False,    # enter via post-only LIMIT pullback (strict penetration)
    fill_miss_prob: float = 0.0,     # deterministic skip rule if pullback misses deeply
    long_only: bool = False,
    risk_per_trade_pct: float = 0.0, # if >0, size by risk/stop_frac up to slot_cap
) -> dict[str, Any]:
    """True hourly mark-to-market concurrent portfolio simulator."""
    T = len(common)
    eq = 10.0
    eq_curve = np.full(T, eq, dtype=float)
    pos: dict[str, dict | None] = {s: None for s in syms}
    pending_lim: dict[str, dict | None] = {s: None for s in syms}
    trades: list[dict] = []

    # Precompute basket breadth causally (fraction of syms above e20d at bar t)
    breadth = np.zeros(T, dtype=float)
    if filter_breadth:
        cnt_up = np.zeros(T, dtype=float)
        cnt_tot = np.zeros(T, dtype=float)
        for s in syms:
            ok = panel[s]["valid"] & np.isfinite(panel[s]["e20d"]) & np.isfinite(panel[s]["c"])
            cnt_tot += ok.astype(float)
            cnt_up += (ok & (panel[s]["c"] > panel[s]["e20d"])).astype(float)
        breadth = np.where(cnt_tot > 0, cnt_up / cnt_tot, 0.5)

    # Which sub-sleeves are active per symbol
    def _cfg_for(s: str, slv_tag: str) -> tuple[str, str, str, str]:
        if slv_tag == "S20":
            return "hh20", "ll20", "ll10", "hh10"
        if slv_tag == "S55":
            return "hh55", "ll55", "ll20", "hh20"
        return "hh30", "ll30", "ll15", "hh15"

    sleeves = ("S20", "S55") if breakout == "dual" else (("S20",) if breakout == "hh20" else (("S55",) if breakout == "hh55" else ("S30",)))
    # Track per (symbol, sleeve)
    state: dict[tuple[str, str], dict | None] = {(s, slv): None for s in syms for slv in sleeves}
    pending: dict[tuple[str, str], dict | None] = {(s, slv): None for s in syms for slv in sleeves}
    n_slots = len(syms) * len(sleeves)

    for t in range(start_idx, T):
        # 1. Update open positions intrabar & mark-to-market using strictly bar t
        gross_notional_open = 0.0
        unreal_total = 0.0
        # Realize funding & mark
        for key, p in list(state.items()):
            if p is None:
                continue
            s = key[0]
            ps = panel[s]
            if not ps["valid"][t]:
                unreal_total += p["side"] * p["qty"] * (ps["c"][t - 1] - p["entry"])
                gross_notional_open += p["qty"] * ps["c"][t - 1]
                continue
            o, h, l, c = ps["o"][t], ps["h"][t], ps["l"][t], ps["c"][t]
            side = p["side"]
            # Hourly funding payment on open notional
            f_rate = ps["fund_h"][t]
            if f_rate != 0.0:
                f_pnl = -side * (p["qty"] * c) * f_rate
                eq += f_pnl
                p["fund_pnl"] += f_pnl

            # Check SL FIRST (pessimistic intrabar + gap slip)
            sl = p["sl"]
            sl_hit = (l <= sl) if side == 1 else (h >= sl)
            if sl_hit:
                # Gap-slipped fill if bar opened past stop
                fill_px = (min(o, sl) if side == 1 else max(o, sl))
                fee = p["qty"] * fill_px * (fee_side_bps / 10_000.0)
                gross = side * (fill_px - p["entry"]) * p["qty"]
                eq += gross - fee
                tot_pnl = p["realized_pnl"] + gross - fee + p["fund_pnl"] - p["fee_open"]
                init_risk = max(p["init_qty"] * p["rdist"], 1e-9)
                trades.append({
                    "sym": s, "sleeve": key[1], "entry_ts": p["entry_ts"], "exit_ts": int(common[t]),
                    "side": side, "pnl_usd": tot_pnl, "r_mult": tot_pnl / init_risk,
                    "reason": "PART_STOP" if p["partial_done"] else "STOP",
                })
                state[key] = None
                continue

            # Partial TP hit (uncapped runner remains!)
            if partial_frac > 0.0 and not p["partial_done"]:
                tp_px = p["entry"] + side * p["rdist"] * partial_r
                tp_hit = (h >= tp_px) if side == 1 else (l <= tp_px)
                if tp_hit:
                    sell_qty = p["qty"] * partial_frac
                    fee = sell_qty * tp_px * (MAKER_SIDE_BPS / 10_000.0)
                    gross = side * (tp_px - p["entry"]) * sell_qty
                    eq += gross - fee
                    p["realized_pnl"] += gross - fee
                    p["qty"] -= sell_qty
                    p["partial_done"] = True
                    if be_after_partial:
                        be_px = p["entry"] * (1.0 + side * (fee_side_bps * 2.2 / 10_000.0))
                        if (side == 1 and be_px > p["sl"]) or (side == -1 and be_px < p["sl"]):
                            p["sl"] = be_px

            # Update trailing stop using strictly PRIOR completed bar (t-1 -> causal for t+1)
            _, _, tl_lo_k, tl_hi_k = _cfg_for(s, key[1])
            if trail == "chand3":
                a_prev = ps["a72"][t]
                if np.isfinite(a_prev) and a_prev > 0:
                    p["peak"] = max(p["peak"], h) if side == 1 else min(p["peak"], l)
                    tv = p["peak"] - side * 3.5 * a_prev
                else:
                    tv = np.nan
            else:
                tv = ps[tl_lo_k][t] if side == 1 else ps[tl_hi_k][t]
            if np.isfinite(tv):
                if side == 1 and tv > p["sl"]:
                    p["sl"] = float(tv)
                elif side == -1 and tv < p["sl"]:
                    p["sl"] = float(tv)

            gross_notional_open += p["qty"] * c
            unreal_total += side * p["qty"] * (c - p["entry"])

        mtm_eq = eq + unreal_total
        eq_curve[t] = max(0.01, mtm_eq)
        if mtm_eq <= 0.15:
            eq_curve[t:] = 0.01
            break

        # 2. Check pending maker limit pullback entries (strict penetration!)
        if pullback_maker:
            for key, pl in list(pending.items()):
                if pl is None:
                    continue
                s = key[0]
                ps = panel[s]
                if t > pl["exp_t"]:
                    pending[key] = None
                    continue
                if state[key] is not None or not ps["valid"][t]:
                    continue
                side = pl["side"]
                # Cancel if invalidated
                if (side == 1 and ps["l"][t] <= pl["inv"]) or (side == -1 and ps["h"][t] >= pl["inv"]):
                    pending[key] = None
                    continue
                # Strict penetration required for post-only maker fill
                hit = (ps["l"][t] < pl["lim"]) if side == 1 else (ps["h"][t] > pl["lim"])
                if not hit:
                    continue
                if fill_miss_prob > 0.0 and ((t + hash(s)) % 4 == 0):
                    # Deterministic conservative miss simulation
                    pending[key] = None
                    continue
                # Check concurrent leverage budget
                avail_not = max(0.0, mtm_eq * max_lev - gross_notional_open)
                notional = min(pl["notional"], avail_not)
                if notional < 0.05:
                    pending[key] = None
                    continue
                entry_px = pl["lim"]
                qty = notional / entry_px
                fee_o = notional * (MAKER_SIDE_BPS / 10_000.0)
                eq -= fee_o
                state[key] = {
                    "side": side, "entry": entry_px, "qty": qty, "init_qty": qty,
                    "sl": entry_px - side * pl["rdist"], "rdist": pl["rdist"],
                    "entry_ts": int(common[t]), "fee_open": fee_o,
                    "realized_pnl": 0.0, "fund_pnl": 0.0, "partial_done": False,
                    "peak": entry_px,
                }
                gross_notional_open += notional
                pending[key] = None

        # 3. Check NEW entry signals using STRICTLY bar t-1 close -> fill at bar t open
        if t < 1 or t >= T - 1:
            continue
        p_t = t - 1
        for s in syms:
            ps = panel[s]
            if not (ps["valid"][t] and ps["valid"][p_t]):
                continue
            c_prev = ps["c"][p_t]
            a_prev = ps["a72"][p_t]
            if not (np.isfinite(c_prev) and np.isfinite(a_prev) and a_prev > 0 and c_prev > 0):
                continue
            for slv in sleeves:
                key = (s, slv)
                if state[key] is not None:
                    continue
                if pullback_maker and pending[key] is not None:
                    continue
                hi_k, lo_k, _, _ = _cfg_for(s, slv)
                hh = ps[hi_k][p_t]
                ll = ps[lo_k][p_t]
                if not (np.isfinite(hh) and np.isfinite(ll)):
                    continue
                side = 1 if c_prev > hh else (-1 if (c_prev < ll and not long_only) else 0)
                if side == 0:
                    continue
                if filter_ema:
                    em = ps["e504"][p_t]
                    if not np.isfinite(em):
                        continue
                    if (side == 1 and c_prev < em) or (side == -1 and c_prev > em):
                        continue
                if filter_of:
                    ofv = ps["of24"][p_t]
                    if side == 1 and ofv < -0.02:
                        continue
                    if side == -1 and ofv > 0.02:
                        continue
                if filter_fund < 900.0:
                    ap = ps["apr_168"][p_t]
                    if (side == 1 and ap > filter_fund) or (side == -1 and ap < -filter_fund):
                        continue
                if filter_breadth:
                    br = breadth[p_t]
                    if side == 1 and br < 0.45:
                        continue
                    if side == -1 and br > 0.55:
                        continue

                # Sizing: strictly capped by concurrent max_lev!
                avail_not = max(0.0, mtm_eq * max_lev - gross_notional_open)
                if avail_not < 0.05:
                    continue
                base_not = mtm_eq * slot_cap
                if inv_vol:
                    # Target ~60% annualized vol per slot scaled smoothly
                    av = max(0.25, float(ps["vol30"][p_t]))
                    base_not = mtm_eq * max_lev / n_slots * min(1.8, 0.70 / av)
                rdist = max(sl_atr * a_prev, c_prev * 0.006)
                if risk_per_trade_pct > 0.0:
                    stop_frac = rdist / max(c_prev, 1e-9)
                    risk_not = (mtm_eq * risk_per_trade_pct / 100.0) / max(stop_frac, 0.005)
                    base_not = min(base_not, risk_not)
                notional = min(base_not, avail_not)
                if notional < 0.05:
                    continue

                if pullback_maker:
                    # Rest limit pullback 0.45 * ATR inside breakout level
                    lim_px = c_prev - side * 0.45 * a_prev
                    pending[key] = {
                        "side": side, "lim": lim_px,
                        "inv": lim_px - side * 2.2 * a_prev,
                        "rdist": rdist, "notional": notional, "exp_t": t + 36,
                    }
                    continue

                # Next-bar OPEN fill with taker fee + slippage
                entry_px = ps["o"][t]
                if not np.isfinite(entry_px) or entry_px <= 0:
                    continue
                qty = notional / entry_px
                fee_o = notional * (fee_side_bps / 10_000.0)
                eq -= fee_o
                state[key] = {
                    "side": side, "entry": entry_px, "qty": qty, "init_qty": qty,
                    "sl": entry_px - side * rdist, "rdist": rdist,
                    "entry_ts": int(common[t]), "fee_open": fee_o,
                    "realized_pnl": 0.0, "fund_pnl": 0.0, "partial_done": False,
                    "peak": entry_px,
                }
                gross_notional_open += notional

    # Close remaining open positions at final bar for honest accounting
    for key, p in list(state.items()):
        if p is None:
            continue
        s = key[0]
        px = float(panel[s]["c"][-1])
        fee = p["qty"] * px * (fee_side_bps / 10_000.0)
        gross = p["side"] * (px - p["entry"]) * p["qty"]
        eq += gross - fee
        tot_pnl = p["realized_pnl"] + gross - fee + p["fund_pnl"] - p["fee_open"]
        init_risk = max(p["init_qty"] * p["rdist"], 1e-9)
        trades.append({
            "sym": s, "sleeve": key[1], "entry_ts": p["entry_ts"], "exit_ts": int(common[-1]),
            "side": p["side"], "pnl_usd": tot_pnl, "r_mult": tot_pnl / init_risk, "reason": "OPEN_MTM",
        })

    ts_slice = common[start_idx:]
    eq_slice = eq_curve[start_idx:]
    return {
        "name": label,
        "max_lev": max_lev,
        "n_syms": len(syms),
        "hit_100_utc": _hit_100_date(eq_slice, ts_slice),
        "is_2021_2024": _metrics(eq_slice, ts_slice, trades, int(ts_slice[0]), IS_END_MS),
        "oos_2025_2026": _metrics(eq_slice, ts_slice, trades, OOS_START_MS, None),
        "ex2021_2022_2026": _metrics(eq_slice, ts_slice, trades, EX2021_START_MS, None),
        "full_6y": _metrics(eq_slice, ts_slice, trades, int(ts_slice[0]), None),
    }


def sim_tsmom_portfolio(
    common: np.ndarray,
    panel: dict[str, dict],
    syms: tuple[str, ...],
    *,
    label: str,
    max_lev: float = 1.0,
    rebal_h: int = 24,
    deadband: float = 0.08,
    fee_side_bps: float = TAKER_SIDE_BPS,
    start_idx: int = 1440,
    top_k_only: int = 0,  # if >0, concentrate into top_k strongest abs-trend coins
) -> dict[str, Any]:
    """Moskowitz-Ooi-Pedersen multi-horizon volatility-targeted TSMOM (causal)."""
    T = len(common)
    eq = 10.0
    eq_curve = np.full(T, eq, dtype=float)
    pos_qty = {s: 0.0 for s in syms}
    trades: list[dict] = []
    entry_px = {s: 0.0 for s in syms}
    entry_ts = {s: 0 for s in syms}

    for t in range(start_idx, T):
        # 1. Hourly PnL & funding on existing holdings
        for s in syms:
            q = pos_qty[s]
            if abs(q) < 1e-12:
                continue
            ps = panel[s]
            if not ps["valid"][t]:
                continue
            prev_c = ps["c"][t - 1]
            cur_c = ps["c"][t]
            eq += q * (cur_c - prev_c)
            if ps["fund_h"][t] != 0.0:
                eq += -q * cur_c * ps["fund_h"][t]
        eq_curve[t] = max(0.01, eq)
        if eq <= 0.15:
            eq_curve[t:] = 0.01
            break

        # 2. Periodic rebalance using STRICTLY t-1 signals at t open
        if t % rebal_h != 0:
            continue
        p_t = t - 1
        scores = {}
        vols = {}
        for s in syms:
            ps = panel[s]
            if not (ps["valid"][t] and ps["valid"][p_t] and p_t >= 1440):
                continue
            c0 = ps["c"][p_t]
            if not (np.isfinite(c0) and c0 > 0):
                continue
            r7 = c0 / max(ps["c"][p_t - 168], 1e-9) - 1.0
            r14 = c0 / max(ps["c"][p_t - 336], 1e-9) - 1.0
            r30 = c0 / max(ps["c"][p_t - 720], 1e-9) - 1.0
            r60 = c0 / max(ps["c"][p_t - 1440], 1e-9) - 1.0
            av = max(0.25, float(ps["vol30"][p_t]))
            # Risk-normalized trend score
            sc = (
                0.20 * math.tanh(r7 / (av * math.sqrt(7 / 365)))
                + 0.30 * math.tanh(r14 / (av * math.sqrt(14 / 365)))
                + 0.30 * math.tanh(r30 / (av * math.sqrt(30 / 365)))
                + 0.20 * math.tanh(r60 / (av * math.sqrt(60 / 365)))
            )
            scores[s] = sc
            vols[s] = av

        if not scores:
            continue
        active_syms = list(scores.keys())
        if top_k_only > 0:
            active_syms = sorted(active_syms, key=lambda x: abs(scores[x]), reverse=True)[:top_k_only]
        raw_w = {}
        for s in syms:
            if s not in active_syms or abs(scores[s]) < 0.22:
                raw_w[s] = 0.0
            else:
                raw_w[s] = (scores[s] / vols[s])
        tot = sum(abs(v) for v in raw_w.values())
        tgt_w = {s: (raw_w[s] / tot * max_lev if tot > max_lev else raw_w[s]) for s in syms}
        # Scale up to use target gross when strong consensus
        if 0 < tot < max_lev:
            scale = min(max_lev / tot, 1.5)
            tgt_w = {s: raw_w[s] * scale for s in syms}
        # Execute rebalance delta with deadband
        for s in syms:
            ps = panel[s]
            if not ps["valid"][t]:
                continue
            px = ps["o"][t]
            if not np.isfinite(px) or px <= 0:
                continue
            cur_w = (pos_qty[s] * px) / max(eq, 1e-9)
            if abs(tgt_w[s] - cur_w) < deadband:
                continue
            new_q = (tgt_w[s] * eq) / px
            dq = new_q - pos_qty[s]
            eq -= abs(dq) * px * (fee_side_bps / 10_000.0)
            # Track flip/close trades for WR/PF reporting
            if abs(pos_qty[s]) > 1e-12 and (abs(new_q) < 1e-12 or np.sign(new_q) != np.sign(pos_qty[s])):
                pnl = pos_qty[s] * (px - entry_px[s])
                trades.append({
                    "sym": s, "sleeve": "TSMOM", "entry_ts": entry_ts[s], "exit_ts": int(common[t]),
                    "side": 1 if pos_qty[s] > 0 else -1, "pnl_usd": pnl,
                    "r_mult": pnl / max(abs(pos_qty[s] * entry_px[s]) * 0.05, 1e-9), "reason": "REBAL",
                })
                entry_px[s] = px if abs(new_q) > 1e-12 else 0.0
                entry_ts[s] = int(common[t])
            elif abs(pos_qty[s]) < 1e-12 and abs(new_q) > 1e-12:
                entry_px[s] = px
                entry_ts[s] = int(common[t])
            pos_qty[s] = new_q

    ts_slice = common[start_idx:]
    eq_slice = eq_curve[start_idx:]
    return {
        "name": label,
        "max_lev": max_lev,
        "n_syms": len(syms),
        "hit_100_utc": _hit_100_date(eq_slice, ts_slice),
        "is_2021_2024": _metrics(eq_slice, ts_slice, trades, int(ts_slice[0]), IS_END_MS),
        "oos_2025_2026": _metrics(eq_slice, ts_slice, trades, OOS_START_MS, None),
        "ex2021_2022_2026": _metrics(eq_slice, ts_slice, trades, EX2021_START_MS, None),
        "full_6y": _metrics(eq_slice, ts_slice, trades, int(ts_slice[0]), None),
    }


def sim_trend_dip_sniper(
    common: np.ndarray,
    panel: dict[str, dict],
    syms: tuple[str, ...],
    *,
    label: str,
    max_lev: float = 1.0,
    tp_r: float = 1.5,
    sl_atr: float = 1.8,
    max_hold: int = 168,
    fee_side_bps: float = TAKER_SIDE_BPS,
    start_idx: int = 1440,
) -> dict[str, Any]:
    """High-WR pullback sniper INSIDE confirmed higher-TF trend (strictly causal)."""
    T = len(common)
    eq = 10.0
    eq_curve = np.full(T, eq, dtype=float)
    state: dict[str, dict | None] = {s: None for s in syms}
    trades: list[dict] = []

    for t in range(start_idx, T):
        gross_open = 0.0
        unreal = 0.0
        for s in syms:
            p = state[s]
            if p is None:
                continue
            ps = panel[s]
            if not ps["valid"][t]:
                gross_open += p["qty"] * ps["c"][t - 1]
                unreal += p["side"] * p["qty"] * (ps["c"][t - 1] - p["entry"])
                continue
            o, h, l, c = ps["o"][t], ps["h"][t], ps["l"][t], ps["c"][t]
            side = p["side"]
            if ps["fund_h"][t] != 0.0:
                fp = -side * (p["qty"] * c) * ps["fund_h"][t]
                eq += fp
                p["fund_pnl"] += fp
            sl_hit = (l <= p["sl"]) if side == 1 else (h >= p["sl"])
            tp_hit = (h >= p["tp"]) if side == 1 else (l <= p["tp"])
            exit_px = None
            rsn = ""
            if sl_hit:
                exit_px = min(o, p["sl"]) if side == 1 else max(o, p["sl"])
                rsn = "SL"
            elif tp_hit:
                exit_px = p["tp"]
                rsn = "TP"
            elif t - p["entry_t"] >= max_hold:
                exit_px = c
                rsn = "TIME"
            if exit_px is not None:
                fee = p["qty"] * exit_px * (fee_side_bps / 10_000.0)
                gross = side * (exit_px - p["entry"]) * p["qty"]
                eq += gross - fee
                tot = gross - fee + p["fund_pnl"] - p["fee_open"]
                trades.append({
                    "sym": s, "sleeve": "DIP", "entry_ts": p["entry_ts"], "exit_ts": int(common[t]),
                    "side": side, "pnl_usd": tot, "r_mult": tot / max(p["qty"] * p["rdist"], 1e-9), "reason": rsn,
                })
                state[s] = None
                continue
            gross_open += p["qty"] * c
            unreal += side * p["qty"] * (c - p["entry"])
        mtm = eq + unreal
        eq_curve[t] = max(0.01, mtm)
        if mtm <= 0.15:
            eq_curve[t:] = 0.01
            break
        p_t = t - 1
        for s in syms:
            if state[s] is not None:
                continue
            ps = panel[s]
            if not (ps["valid"][t] and ps["valid"][p_t]):
                continue
            c0 = ps["c"][p_t]
            a = ps["a72"][p_t]
            e20d, e50d = ps["e20d"][p_t], ps["e50d"][p_t]
            rsi = ps["rsi48"][p_t]
            bbz = ps["bbz"][p_t]
            if not (np.isfinite(c0) and np.isfinite(a) and np.isfinite(e50d) and a > 0):
                continue
            side = 0
            # Buy sharp dip in confirmed uptrend
            if e20d > e50d and c0 > e50d and rsi < 42.0 and bbz < -1.0:
                side = 1
            # Short sharp rally in confirmed downtrend
            elif e20d < e50d and c0 < e50d and rsi > 58.0 and bbz > 1.0:
                side = -1
            if side == 0:
                continue
            avail = max(0.0, mtm * max_lev - gross_open)
            notional = min(mtm * (max_lev / len(syms)), avail)
            if notional < 0.05:
                continue
            entry_px = ps["o"][t]
            rdist = max(sl_atr * a, entry_px * 0.01)
            qty = notional / entry_px
            fee_o = notional * (fee_side_bps / 10_000.0)
            eq -= fee_o
            state[s] = {
                "side": side, "entry": entry_px, "qty": qty, "rdist": rdist,
                "sl": entry_px - side * rdist, "tp": entry_px + side * rdist * tp_r,
                "entry_ts": int(common[t]), "entry_t": t, "fee_open": fee_o, "fund_pnl": 0.0,
            }
            gross_open += notional

    ts_slice = common[start_idx:]
    eq_slice = eq_curve[start_idx:]
    return {
        "name": label,
        "max_lev": max_lev,
        "n_syms": len(syms),
        "hit_100_utc": _hit_100_date(eq_slice, ts_slice),
        "is_2021_2024": _metrics(eq_slice, ts_slice, trades, int(ts_slice[0]), IS_END_MS),
        "oos_2025_2026": _metrics(eq_slice, ts_slice, trades, OOS_START_MS, None),
        "ex2021_2022_2026": _metrics(eq_slice, ts_slice, trades, EX2021_START_MS, None),
        "full_6y": _metrics(eq_slice, ts_slice, trades, int(ts_slice[0]), None),
    }


def main() -> None:
    t0 = time.time()
    print("Loading 9 real perpetual futures (2021-2026, ~472k 1h bars)...")
    data = load_all()
    common4, panel4 = align_panel(data, CORE4)
    common9, panel9 = align_panel(data, BASKET9)
    print(f"Aligned core4 T={len(common4)}, basket9 T={len(common9)} in {time.time()-t0:.1f}s")

    tests = [
        # Core 4 baseline (TRUE concurrent leverage cap!)
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_T20_10_pure_1x", breakout="hh20", max_lev=1.0, slot_cap=0.25),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_T55_20_pure_1x", breakout="hh55", max_lev=1.0, slot_cap=0.25),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_Dual_20_55_pure_1x", breakout="dual", max_lev=1.0, slot_cap=0.125),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_Dual_20_55_pure_2x", breakout="dual", max_lev=2.0, slot_cap=0.25),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_Dual_Hybrid35@1.2R_noBE_1x", breakout="dual", max_lev=1.0, slot_cap=0.125, partial_frac=0.35, partial_r=1.2, be_after_partial=False),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_Dual_Hybrid35@1.2R_BE_1x", breakout="dual", max_lev=1.0, slot_cap=0.125, partial_frac=0.35, partial_r=1.2, be_after_partial=True),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_Dual_Hybrid40@1.5R_noBE_2x", breakout="dual", max_lev=2.0, slot_cap=0.25, partial_frac=0.40, partial_r=1.5, be_after_partial=False),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_Dual_OF_Fund_1x", breakout="dual", max_lev=1.0, slot_cap=0.125, filter_of=True, filter_fund=35.0),
        lambda: sim_sleeve_portfolio(common4, panel4, CORE4, label="C4_Dual_OF_Fund_Hybrid_2x", breakout="dual", max_lev=2.0, slot_cap=0.25, partial_frac=0.35, partial_r=1.2, filter_of=True, filter_fund=35.0),
        # 9-Coin CTA Risk-Parity Diversification
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_T20_10_RP_1x", breakout="hh20", max_lev=1.0, inv_vol=True),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_T55_20_RP_1x", breakout="hh55", max_lev=1.0, inv_vol=True),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_RP_1x", breakout="dual", max_lev=1.0, inv_vol=True),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_RP_2x", breakout="dual", max_lev=2.0, inv_vol=True),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_Hybrid35@1.2R_noBE_RP_1x", breakout="dual", max_lev=1.0, inv_vol=True, partial_frac=0.35, partial_r=1.2, be_after_partial=False),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_Hybrid35@1.2R_noBE_RP_2x", breakout="dual", max_lev=2.0, inv_vol=True, partial_frac=0.35, partial_r=1.2, be_after_partial=False),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_Hybrid35@1.2R_OF_RP_1x", breakout="dual", max_lev=1.0, inv_vol=True, partial_frac=0.35, partial_r=1.2, filter_of=True, filter_fund=35.0),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_Hybrid35@1.2R_OF_RP_2x", breakout="dual", max_lev=2.0, inv_vol=True, partial_frac=0.35, partial_r=1.2, filter_of=True, filter_fund=35.0),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_EMA_Breadth_RP_1x", breakout="dual", max_lev=1.0, inv_vol=True, filter_ema=True, filter_breadth=True),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_MakerPullback_RP_1x", breakout="dual", max_lev=1.0, inv_vol=True, pullback_maker=True, fill_miss_prob=0.25, partial_frac=0.35, partial_r=1.2),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_Chand3.5_Hybrid_RP_1x", breakout="dual", trail="chand3", max_lev=1.0, inv_vol=True, partial_frac=0.35, partial_r=1.2),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_LongOnly_RP_1x", breakout="dual", max_lev=1.0, inv_vol=True, long_only=True, partial_frac=0.35, partial_r=1.2),
        lambda: sim_sleeve_portfolio(common9, panel9, BASKET9, label="B9_Dual_FeeStress20bp_RP_1x", breakout="dual", max_lev=1.0, inv_vol=True, fee_side_bps=10.0),
        # TSMOM & High-WR Dip Sniper
        lambda: sim_tsmom_portfolio(common9, panel9, BASKET9, label="B9_TSMOM_RP_1x", max_lev=1.0),
        lambda: sim_tsmom_portfolio(common9, panel9, BASKET9, label="B9_TSMOM_RP_2x", max_lev=2.0),
        lambda: sim_tsmom_portfolio(common9, panel9, BASKET9, label="B9_TSMOM_Top4_1x", max_lev=1.0, top_k_only=4),
        lambda: sim_tsmom_portfolio(common9, panel9, BASKET9, label="B9_TSMOM_Top4_2x", max_lev=2.0, top_k_only=4),
        lambda: sim_trend_dip_sniper(common9, panel9, BASKET9, label="B9_TrendDip_1.5R_1x", max_lev=1.0, tp_r=1.5),
        lambda: sim_trend_dip_sniper(common9, panel9, BASKET9, label="B9_TrendDip_2.0R_1x", max_lev=1.0, tp_r=2.0),
    ]

    results = []
    print(f"\n{'NAME':34s} {'LEV':>3s} | {'IS Eq':>7s} {'IS WR':>5s} {'IS PF':>5s} {'IS DD':>6s} | {'OOS Eq':>7s} {'OOS WR':>6s} {'OOS PF':>6s} {'OOS DD':>6s} | {'6Y Eq':>8s} {'WR':>5s} {'PF':>5s} {'Sh':>4s} {'DD':>6s} {'$100':>10s}")
    print("-" * 150)
    for fn in tests:
        r = fn()
        results.append(r)
        is_m, oo_m, ex_m, f_m = r["is_2021_2024"], r["oos_2025_2026"], r["ex2021_2022_2026"], r["full_6y"]
        print(
            f"{r['name']:34s} {r['max_lev']:3.1f} | "
            f"${is_m['final_eq']:6.2f} {is_m['wr']:4.1f}% {is_m['pf']:5.2f} {is_m['mdd_pct']:5.1f}% | "
            f"${oo_m['final_eq']:6.2f} {oo_m['wr']:5.1f}% {oo_m['pf']:6.2f} {oo_m['mdd_pct']:5.1f}% | "
            f"${f_m['final_eq']:7.2f} {f_m['wr']:4.1f}% {f_m['pf']:5.2f} {f_m['sharpe']:4.2f} {f_m['mdd_pct']:5.1f}% {str(r['hit_100_utc'] or '-'):>10s}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "assumptions": {
            "entry": "next-bar open (causal close[t-1] signal)",
            "stops": "pessimistic SL-first, gap-slipped",
            "taker_rt_bps": TAKER_SIDE_BPS * 2,
            "maker_rt_bps": MAKER_SIDE_BPS * 2,
            "funding": "exact 8h historical funding paid/received hourly",
            "concurrency": "STRICT true mark-to-market hourly portfolio leverage cap",
        },
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} concurrent portfolio tests to {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
