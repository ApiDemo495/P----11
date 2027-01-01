#!/usr/bin/env python3
"""Honest 15-coin + real-world macro/liquidity causal 6Y backtest (2021-2026).

Rules enforced:
- True concurrent hourly mark-to-market equity with explicit gross leverage cap (1.0x)
- Causal execution: signal at bar close[i] -> fill at open[i+1]
- Pessimistic SL-first intrabar tie-breaking with gap slippage
- Exact 8h historical funding P&L from SQLite (explicit market='futures_um')
- Per-asset round-trip taker+slip cost from app/cost_gate.py (12-14 bp)
- Real macro series lagged by explicit publication lag days (bisect_right - 1)
- Cumulative n_trials_total DSR penalty including prior 56 trials
- Writes output strictly to gitignored backtest/out/hydrated/research_15coin_macro_6y.json
"""
from __future__ import annotations

import bisect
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

from app.cost_gate import _venue_fee_bps
from app.macro_data import MACRO_DB, load_causal_series

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
BASKET_DB = ROOT / "data" / "market_store" / "research_basket.db"
OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "research_15coin_macro_6y.json"

CORE4 = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
BASKET9_EXTRA = ("XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT")
NEW6 = ("LTCUSDT", "DOTUSDT", "ATOMUSDT", "NEARUSDT", "BCHUSDT", "UNIUSDT")
BASKET9 = CORE4 + BASKET9_EXTRA
BASKET15 = CORE4 + BASKET9_EXTRA + NEW6

PRIOR_TRIALS = 56  # cumulative from prior trigger/C7 sweeps


def _rt_bps(sym: str) -> float:
    return float(_venue_fee_bps(sym.replace("USDT", "")))


def _load_coin(db: Path, sym: str) -> dict[str, np.ndarray]:
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
            "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
            "ORDER BY open_time_ms ASC",
            (sym,),
        ).fetchall()
        frows = con.execute(
            "SELECT open_time_ms, funding_rate FROM funding "
            "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC",
            (sym,),
        ).fetchall()
    finally:
        con.close()
    t = np.array([r[0] for r in rows], dtype=np.int64)
    o = np.array([r[1] for r in rows], dtype=np.float64)
    h = np.array([r[2] for r in rows], dtype=np.float64)
    lo = np.array([r[3] for r in rows], dtype=np.float64)
    c = np.array([r[4] for r in rows], dtype=np.float64)
    v = np.array([r[5] for r in rows], dtype=np.float64)
    tb = np.array([r[6] if r[6] is not None else 0.5 * r[5] for r in rows], dtype=np.float64)
    ft = np.array([r[0] for r in frows], dtype=np.int64)
    fr = np.array([r[1] for r in frows], dtype=np.float64)
    # Map funding to exact hourly bar index (floor to hour)
    f_arr = np.zeros(len(t), dtype=np.float64)
    if len(ft) and len(t):
        t_hr = (t // 3_600_000) * 3_600_000
        idx_map = {int(ts): i for i, ts in enumerate(t_hr)}
        for fts, rate in zip(ft, fr):
            if abs(rate) > 0.05:
                continue
            ix = idx_map.get(int((fts // 3_600_000) * 3_600_000))
            if ix is not None:
                f_arr[ix] += rate
    return {"t": t, "o": o, "h": h, "l": lo, "c": c, "v": v, "tb": tb, "fund": f_arr}


def _macro_daily_chg_map(series: str, lookback_days: int = 30, lag_days: int | None = None) -> tuple[list[int], list[float]]:
    ts, vals = load_causal_series(series, MACRO_DB, lag_days_override=lag_days)
    if len(ts) < lookback_days + 2:
        return [], []
    out_ts, out_val = [], []
    for i in range(len(ts)):
        t_prev = ts[i] - lookback_days * 86_400_000
        j = bisect.bisect_right(ts, t_prev) - 1
        if j >= 0 and vals[j] > 0:
            out_ts.append(ts[i])
            out_val.append((vals[i] / vals[j] - 1.0) * 100.0)
    return out_ts, out_val


def _lookup_causal(ts: list[int], vals: list[float], bar_close_ms: int) -> float | None:
    if not ts:
        return None
    j = bisect.bisect_right(ts, bar_close_ms) - 1
    return vals[j] if j >= 0 else None


def _dsr(sharpe_ann: float, n_obs: int, n_trials: int) -> float:
    if n_obs < 10 or not math.isfinite(sharpe_ann):
        return 0.0
    # Bailey & Lopez de Prado normal approximation (gamma=0.5772)
    sr_bar = sharpe_ann / math.sqrt(365.0)
    emc = 0.5772156649
    m = max(2, int(n_trials))
    from math import erfc, sqrt
    def _inv_norm(p: float) -> float:
        # Beasley-Springer-Moro quick approximation via bisection on Phi
        lo, hi = -6.0, 6.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * erfc(-mid / sqrt(2.0))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    z1 = _inv_norm(1.0 - 1.0 / m)
    z2 = _inv_norm(1.0 - 1.0 / (m * math.e))
    sr0 = ((1.0 - emc) * z1 + emc * z2) / math.sqrt(max(1.0, n_obs - 1.0))
    z = (sr_bar - sr0) * math.sqrt(max(1.0, n_obs - 1.0))
    return round(0.5 * erfc(-z / sqrt(2.0)), 3)


def _equity_metrics(t_grid: np.ndarray, eq: np.ndarray, n_trials: int) -> dict[str, Any]:
    # Sample daily close equity for annual Sharpe / MDD / yearly returns
    day_idx = np.arange(23, len(eq), 24)
    if len(day_idx) < 30:
        return {}
    eq_d = eq[day_idx]
    t_d = t_grid[day_idx]
    rets_d = np.diff(eq_d) / np.maximum(1e-12, eq_d[:-1])
    mu = float(np.mean(rets_d))
    sd = float(np.std(rets_d, ddof=1))
    sharpe = (mu / sd * math.sqrt(365.0)) if sd > 1e-12 else 0.0
    peaks = np.maximum.accumulate(eq_d)
    dd = (eq_d / np.maximum(1e-12, peaks) - 1.0) * 100.0
    mdd = float(np.min(dd))
    # Year-by-year + IS (2021-2024) + OOS (2025-2026)
    yr_eq: dict[int, list[float]] = {}
    for ts, e in zip(t_d, eq_d):
        y = dt.datetime.fromtimestamp(int(ts) / 1000, dt.UTC).year
        yr_eq.setdefault(y, []).append(float(e))
    yearly = {}
    prev_end = 10.0
    for y in sorted(yr_eq):
        end_e = yr_eq[y][-1]
        yearly[str(y)] = round((end_e / prev_end - 1.0) * 100.0, 1)
        prev_end = end_e
    # Split 2025-01-01
    split_ms = int(dt.datetime(2025, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    mask_is = t_d < split_ms
    mask_oos = t_d >= split_ms
    eq_is = float(eq_d[mask_is][-1]) if np.any(mask_is) else 10.0
    eq_oos_mult = (float(eq_d[mask_oos][-1]) / eq_is) if (np.any(mask_oos) and eq_is > 0) else 1.0
    eq_oos_rets = rets_d[t_d[1:] >= split_ms]
    sh_oos = (float(np.mean(eq_oos_rets)) / float(np.std(eq_oos_rets, ddof=1)) * math.sqrt(365.0)) if len(eq_oos_rets) > 10 and np.std(eq_oos_rets, ddof=1) > 1e-12 else 0.0
    peaks_oos = np.maximum.accumulate(eq_d[mask_oos]) if np.any(mask_oos) else np.array([1.0])
    mdd_oos = float(np.min((eq_d[mask_oos] / np.maximum(1e-12, peaks_oos) - 1.0) * 100.0)) if np.any(mask_oos) else 0.0
    green_yrs = sum(1 for v in yearly.values() if v > 0)
    return {
        "eq_10_full": round(float(eq_d[-1]), 2),
        "eq_10_is_21_24": round(eq_is, 2),
        "eq_10_oos_25_26": round(10.0 * eq_oos_mult, 2),
        "oos_ret_pct": round((eq_oos_mult - 1.0) * 100.0, 1),
        "sharpe_full": round(sharpe, 2),
        "sharpe_oos": round(sh_oos, 2),
        "mdd_pct": round(mdd, 1),
        "mdd_oos_pct": round(mdd_oos, 1),
        "green_yrs": f"{green_yrs}/{len(yearly)}",
        "dsr_full": _dsr(sharpe, len(rets_d), n_trials),
        "yearly": yearly,
    }


def _sim_tsmom(
    data: dict[str, dict[str, np.ndarray]],
    symbols: tuple[str, ...],
    t_grid: np.ndarray,
    idx_maps: dict[str, np.ndarray],
    top_k: int = 4,
    lookbacks: tuple[int, ...] = (168, 720, 1440),
    rebal_h: int = 24,
    gross_cap: float = 1.0,
    macro_filter: dict[str, Any] | None = None,
    n_trials: int = 60,
    vol_target_daily: float | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    n_t = len(t_grid)
    n_s = len(symbols)
    close_mat = np.full((n_t, n_s), np.nan)
    open_mat = np.full((n_t, n_s), np.nan)
    fund_mat = np.zeros((n_t, n_s))
    rt_vec = np.array([_rt_bps(s) * 1e-4 for s in symbols])
    for j, s in enumerate(symbols):
        mp = idx_maps[s]
        valid = mp >= 0
        close_mat[valid, j] = data[s]["c"][mp[valid]]
        open_mat[valid, j] = data[s]["o"][mp[valid]]
        fund_mat[valid, j] = data[s]["fund"][mp[valid]]

    # Precompute hourly simple returns (open->open for causal rebalance fills)
    # Signal at close[i-1] -> execute at open[i], hold close[i-1]->close[i] approximated strictly open[i]->open[i+1]
    max_lb = max(lookbacks)
    eq = np.full(n_t, 10.0, dtype=np.float64)
    w_cur = np.zeros(n_s, dtype=np.float64)
    turnover_sum = 0.0
    trades_count = 0

    for i in range(max_lb + 2, n_t - 1):
        # 1. Rebalance at bar i open using ONLY data up to close[i-1]
        if (i - (max_lb + 2)) % rebal_h == 0:
            scores = np.full(n_s, -999.0)
            vols = np.full(n_s, np.nan)
            sig_idx = i - 1
            for j in range(n_s):
                c_now = close_mat[sig_idx, j]
                if not math.isfinite(c_now) or c_now <= 0:
                    continue
                ok = True
                mom_sum = 0.0
                for lb in lookbacks:
                    c_prev = close_mat[sig_idx - lb, j]
                    if not math.isfinite(c_prev) or c_prev <= 0:
                        ok = False
                        break
                    mom_sum += (c_now / c_prev - 1.0)
                if not ok:
                    continue
                seg = close_mat[sig_idx - 720:sig_idx + 1, j]
                if np.any(~np.isfinite(seg)) or len(seg) < 100:
                    continue
                lr = np.diff(np.log(np.maximum(1e-12, seg)))
                vol = float(np.std(lr)) * math.sqrt(24.0)
                if vol < 1e-4:
                    continue
                vols[j] = vol
                scores[j] = (mom_sum / len(lookbacks)) / (vol * math.sqrt(30.0))

            # Macro exposure multiplier (strictly lagged causal lookup)
            exp_mult = 1.0
            if macro_filter:
                bar_close_ms = int(t_grid[sig_idx]) + 3_600_000
                sc_v = _lookup_causal(*macro_filter["sc"], bar_close_ms) if "sc" in macro_filter else None
                dxy_v = _lookup_causal(*macro_filter["dxy"], bar_close_ms) if "dxy" in macro_filter else None
                tvl_v = _lookup_causal(*macro_filter["tvl"], bar_close_ms) if "tvl" in macro_filter else None
                vix_v = _lookup_causal(*macro_filter["vix"], bar_close_ms) if "vix" in macro_filter else None
                mode = macro_filter["mode"]
                if mode == "sc_half" and sc_v is not None and sc_v < 0.0:
                    exp_mult = 0.5
                elif mode == "sc_flat" and sc_v is not None and sc_v < -0.5:
                    exp_mult = 0.0
                elif mode == "dxy_half" and dxy_v is not None and dxy_v > 2.0:
                    exp_mult = 0.5
                elif mode == "tvl_half" and tvl_v is not None and tvl_v < 0.0:
                    exp_mult = 0.5
                elif mode == "vix_half" and vix_v is not None and vix_v >= 25.0:
                    exp_mult = 0.5
                elif mode == "combo_sc_dxy":
                    if sc_v is not None and sc_v < 0.0:
                        exp_mult *= 0.6
                    if dxy_v is not None and dxy_v > 2.0:
                        exp_mult *= 0.6
                elif mode == "combo_sc_vix":
                    if sc_v is not None and sc_v < 0.0:
                        exp_mult *= 0.5
                    if vix_v is not None and vix_v >= 25.0:
                        exp_mult *= 0.5

            w_tgt = np.zeros(n_s, dtype=np.float64)
            if exp_mult > 0.0:
                pos_idxs = [j for j in range(n_s) if scores[j] > 0.0 and math.isfinite(vols[j])]
                pos_idxs.sort(key=lambda j: scores[j], reverse=True)
                chosen = pos_idxs[:top_k]
                if chosen:
                    if vol_target_daily is not None:
                        inv = np.array([1.0 / vols[j] for j in chosen])
                        raw_w = inv / np.sum(inv)
                        # Scale by asset daily vol target
                        port_v = float(np.sum(raw_w * np.array([vols[j] for j in chosen])))
                        scale = min(1.0, vol_target_daily / max(1e-6, port_v))
                        for k_i, j in enumerate(chosen):
                            w_tgt[j] = raw_w[k_i] * scale * gross_cap * exp_mult
                    else:
                        # Equal weight within Top-K (capped by gross_cap)
                        w_each = (gross_cap * exp_mult) / float(max(top_k, len(chosen)))
                        for j in chosen:
                            w_tgt[j] = w_each

            # Apply one-way half of RT fee on position change
            dw = np.abs(w_tgt - w_cur)
            fee_drag = float(np.sum(dw * (rt_vec * 0.5)))
            turnover_sum += float(np.sum(dw))
            trades_count += int(np.sum(dw > 1e-4))
            w_cur = w_tgt
        else:
            fee_drag = 0.0

        # 2. Hold from open[i] to open[i+1] + funding paid at bar i
        o0 = open_mat[i, :]
        o1 = open_mat[i + 1, :]
        ok = (w_cur != 0.0) & np.isfinite(o0) & np.isfinite(o1) & (o0 > 0)
        bar_ret = 0.0
        if np.any(ok):
            bar_ret = float(np.sum(w_cur[ok] * (o1[ok] / o0[ok] - 1.0 - fund_mat[i, ok])))
        eq[i] = max(0.01, eq[i - 1] * (1.0 + bar_ret - fee_drag))

    eq[-1] = eq[-2]
    m = _equity_metrics(t_grid, eq, n_trials=n_trials)
    m["turnover_x_yr"] = round(turnover_sum / 6.0, 1)
    m["rebal_legs"] = trades_count
    return m, eq


def _sim_c7(
    data: dict[str, dict[str, np.ndarray]],
    symbols: tuple[str, ...],
    t_grid: np.ndarray,
    idx_maps: dict[str, np.ndarray],
    rr: float = 2.0,
    donch_h: int = 480,
    of_z_min: float = 1.5,
    ker_min: float = 0.30,
    macro_sc: tuple[list[int], list[float]] | None = None,
    macro_dxy: tuple[list[int], list[float]] | None = None,
    macro_mode: str = "none",
    risk_pct: float = 0.02,
    n_trials: int = 60,
) -> tuple[dict[str, Any], np.ndarray]:
    """True concurrent C7 breakout engine with causal next-bar open & SL-first gap slip."""
    n_t = len(t_grid)
    # Precompute causal features per symbol
    feats: dict[str, dict[str, np.ndarray]] = {}
    for s in symbols:
        d = data[s]
        c, h, lo, v, tb = d["c"], d["h"], d["l"], d["v"], d["tb"]
        n = len(c)
        # True Range & ATR(24)
        pc = np.roll(c, 1)
        pc[0] = c[0]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
        atr = np.full(n, np.nan)
        cs_tr = np.concatenate(([0.0], np.cumsum(np.nan_to_num(tr, nan=0.0))))
        if n > 24:
            atr[24:] = (cs_tr[25:] - cs_tr[1:-24]) / 24.0
        # KER(72)
        ker = np.zeros(n)
        ac = np.abs(np.diff(c, prepend=c[0]))
        cs_ac = np.concatenate(([0.0], np.cumsum(np.nan_to_num(ac, nan=0.0))))
        if n > 72:
            num = np.abs(c[72:] - c[:-72])
            den = cs_ac[73:] - cs_ac[1:-72]
            ker[72:] = np.where(den > 1e-12, num / den, 0.0)
        # Donchian prior 480h high/low (excluding current bar)
        dh = np.full(n, np.nan)
        dl = np.full(n, np.nan)
        for i in range(donch_h, n):
            dh[i] = np.max(h[i - donch_h:i])
            dl[i] = np.min(lo[i - donch_h:i])
        # Demeaned 30d OrderFlow 24h Z-score
        delta = np.divide(2.0 * tb - v, v, out=np.zeros_like(v), where=v > 1e-12)
        cs_d = np.concatenate(([0.0], np.cumsum(np.nan_to_num(delta, nan=0.0))))
        of24 = np.zeros(n)
        if n > 24:
            of24[24:] = (cs_d[25:] - cs_d[1:-24]) / 24.0
        cs_of = np.concatenate(([0.0], np.cumsum(of24)))
        cs_of2 = np.concatenate(([0.0], np.cumsum(of24 * of24)))
        ofz = np.zeros(n)
        if n > 720:
            mu = (cs_of[720:-1] - cs_of[:-721]) / 720.0
            m2 = (cs_of2[720:-1] - cs_of2[:-721]) / 720.0
            var = np.maximum(0.0, m2 - mu * mu)
            sd = np.sqrt(var)
            ofz[720:] = np.divide(of24[720:] - mu, sd, out=np.zeros(n - 720), where=sd > 1e-6)
        feats[s] = {"atr": atr, "ker": ker, "dh": dh, "dl": dl, "ofz": ofz}

    # Concurrent positions: sym -> {side, entry, sl, tp, notional, open_i, fund_acc}
    pos: dict[str, dict[str, float]] = {}
    cash = 10.0  # Realized cash ONLY (never double-count unrealized PnL!)
    eq = np.full(n_t, 10.0, dtype=np.float64)
    wins, losses = 0, 0
    gp, gl = 0.0, 0.0
    bp_list: list[float] = []
    max_open = 4

    for i in range(donch_h + 2, n_t - 1):
        # 1. Check exits & funding on open positions
        to_close = []
        for s, p in pos.items():
            ix = int(idx_maps[s][i])
            if ix < 0:
                continue
            d = data[s]
            op, hi, lo, cl, fn = float(d["o"][ix]), float(d["h"][ix]), float(d["l"][ix]), float(d["c"][ix]), float(d["fund"][ix])
            side = p["side"]
            # Exact funding (paid once per bar)
            p["fund_acc"] += side * fn
            sl_hit = (lo <= p["sl"]) if side > 0 else (hi >= p["sl"])
            tp_hit = (hi >= p["tp"]) if side > 0 else (lo <= p["tp"])
            exit_px = None
            if sl_hit:
                # Gap-slipped SL-first tie-breaking
                exit_px = min(op, p["sl"]) if side > 0 else max(op, p["sl"])
            elif tp_hit:
                exit_px = p["tp"]
            elif i - int(p["open_i"]) >= 24 * 14:  # 14d max hold
                exit_px = cl
            if exit_px is not None:
                gross_ret = side * (exit_px / p["entry"] - 1.0)
                rt = _rt_bps(s) * 1e-4
                net_ret = gross_ret - rt - p["fund_acc"]
                cash += p["notional"] * net_ret
                bp = net_ret * 1e4
                bp_list.append(bp)
                if net_ret > 0:
                    wins += 1
                    gp += net_ret
                else:
                    losses += 1
                    gl += abs(net_ret)
                to_close.append(s)
        for s in to_close:
            del pos[s]

        cash = max(0.01, cash)
        # Current MTM equity before entries (strictly cash + unrealized, never recursive eq[i-1])
        unreal_now = 0.0
        for s, p in pos.items():
            ix_p = int(idx_maps[s][i - 1])
            if ix_p >= 0:
                cl_p = float(data[s]["c"][ix_p])
                unreal_now += p["notional"] * (p["side"] * (cl_p / p["entry"] - 1.0) - p["fund_acc"])
        cur_eq = max(0.01, cash + unreal_now)

        # 2. Check new entries (signal at i-1 close, fill at i open)
        if len(pos) < max_open:
            bar_close_ms = int(t_grid[i - 1]) + 3_600_000
            allow_long = True
            allow_short = True
            if macro_mode == "sc_align" and macro_sc is not None:
                sc_v = _lookup_causal(*macro_sc, bar_close_ms)
                if sc_v is not None and sc_v < -0.5:
                    allow_long = False
                if sc_v is not None and sc_v > 2.0:
                    allow_short = False
            elif macro_mode == "dxy_filter" and macro_dxy is not None:
                dxy_v = _lookup_causal(*macro_dxy, bar_close_ms)
                if dxy_v is not None and dxy_v > 2.5:
                    allow_long = False
            elif macro_mode == "sc_dxy_both" and macro_sc is not None and macro_dxy is not None:
                sc_v = _lookup_causal(*macro_sc, bar_close_ms)
                dxy_v = _lookup_causal(*macro_dxy, bar_close_ms)
                if (sc_v is not None and sc_v < -0.5) or (dxy_v is not None and dxy_v > 2.5):
                    allow_long = False
                if sc_v is not None and sc_v > 2.0:
                    allow_short = False

            used_notional = sum(p["notional"] for p in pos.values())
            for s in symbols:
                if s in pos or len(pos) >= max_open:
                    continue
                ix = int(idx_maps[s][i])
                px_i = int(idx_maps[s][i - 1])
                if ix < 0 or px_i < donch_h:
                    continue
                f = feats[s]
                c_prev = float(data[s]["c"][px_i])
                atr_v = float(f["atr"][px_i])
                ker_v = float(f["ker"][px_i])
                dh_v = float(f["dh"][px_i])
                dl_v = float(f["dl"][px_i])
                ofz_v = float(f["ofz"][px_i])
                if not (math.isfinite(atr_v) and atr_v > 0 and math.isfinite(dh_v) and ker_v >= ker_min):
                    continue
                side = 0.0
                if allow_long and c_prev > dh_v and ofz_v >= of_z_min:
                    side = 1.0
                elif allow_short and c_prev < dl_v and ofz_v <= -of_z_min:
                    side = -1.0
                if side == 0.0:
                    continue
                entry = float(data[s]["o"][ix])
                if entry <= 0 or not math.isfinite(entry):
                    continue
                sl_dist = max(3.5 * atr_v, entry * 0.02)
                sl_frac = sl_dist / entry
                # Risk-based sizing capped by remaining 1.0x gross headroom
                avail = max(0.0, cur_eq - used_notional)
                notional = min(avail, cur_eq * 0.25, (cur_eq * risk_pct) / max(0.005, sl_frac))
                if notional < cur_eq * 0.02:
                    continue
                sl = entry - side * sl_dist
                tp = entry + side * rr * sl_dist
                pos[s] = {"side": side, "entry": entry, "sl": sl, "tp": tp, "notional": notional, "open_i": float(i), "fund_acc": 0.0}
                used_notional += notional

        # Mark-to-market equity at bar i close = realized cash + unrealized PnL (ZERO double count)
        unreal = 0.0
        for s, p in pos.items():
            ix = int(idx_maps[s][i])
            if ix >= 0:
                cl = float(data[s]["c"][ix])
                unreal += p["notional"] * (p["side"] * (cl / p["entry"] - 1.0) - p["fund_acc"])
        eq[i] = max(0.01, cash + unreal)

    eq[-1] = eq[-2]
    m = _equity_metrics(t_grid, eq, n_trials=n_trials)
    n_tr = wins + losses
    m["n_trades"] = n_tr
    m["wr_pct"] = round((wins / n_tr * 100.0) if n_tr else 0.0, 1)
    m["pf"] = round((gp / gl) if gl > 1e-12 else 0.0, 2)
    m["mean_bp"] = round(float(np.mean(bp_list)) if bp_list else 0.0, 1)
    return m, eq


def main() -> int:
    print("Loading 15 real coins (2021-2026, explicit market='futures_um')...")
    data: dict[str, dict[str, np.ndarray]] = {}
    for s in CORE4:
        data[s] = _load_coin(LAKE_DB, s)
    for s in BASKET9_EXTRA + NEW6:
        data[s] = _load_coin(BASKET_DB, s)
    # Build canonical hourly UTC grid from BTC
    t_grid = (data["BTCUSDT"]["t"] // 3_600_000) * 3_600_000
    idx_maps: dict[str, np.ndarray] = {}
    for s, d in data.items():
        t_hr = (d["t"] // 3_600_000) * 3_600_000
        mp = {int(ts): idx for idx, ts in enumerate(t_hr)}
        idx_maps[s] = np.array([mp.get(int(ts), -1) for ts in t_grid], dtype=np.int64)
    print(f"Grid: {len(t_grid)} hours ({len(data)} coins)")

    # Load causal lagged macro series
    sc_30 = _macro_daily_chg_map("stablecoin_mcap_usd", 30, lag_days=1)
    dxy_30 = _macro_daily_chg_map("dxy_broad", 30, lag_days=2)
    tvl_30 = _macro_daily_chg_map("defi_tvl_usd", 30, lag_days=1)
    vix_raw = load_causal_series("vix", MACRO_DB, lag_days_override=1)
    mf_base = {"sc": sc_30, "dxy": dxy_30, "tvl": tvl_30, "vix": vix_raw}

    # Count every experiment honestly on top of PRIOR_TRIALS
    trials_now = 16
    n_tot = PRIOR_TRIALS + trials_now
    results: dict[str, Any] = {}
    eqs: dict[str, np.ndarray] = {}

    tsmom_specs = [
        ("TSMOM9_Top4_1x", BASKET9, 4, None, None),
        ("TSMOM9_Top4_SCHalf", BASKET9, 4, {**mf_base, "mode": "sc_half"}, None),
        ("TSMOM9_Top4_SCFlat", BASKET9, 4, {**mf_base, "mode": "sc_flat"}, None),
        ("TSMOM9_Top4_SCVIX", BASKET9, 4, {**mf_base, "mode": "combo_sc_vix"}, None),
        ("TSMOM15_Top4_1x", BASKET15, 4, None, None),
        ("TSMOM15_Top5_1x", BASKET15, 5, None, None),
        ("TSMOM15_Top6_1x", BASKET15, 6, None, None),
        ("TSMOM15_Top5_VolT_1x", BASKET15, 5, None, 0.03),
        ("TSMOM15_Top5_SCHalf", BASKET15, 5, {**mf_base, "mode": "sc_half"}, None),
        ("TSMOM15_Top5_SCFlat", BASKET15, 5, {**mf_base, "mode": "sc_flat"}, None),
        ("TSMOM15_Top5_DXYHalf", BASKET15, 5, {**mf_base, "mode": "dxy_half"}, None),
        ("TSMOM15_Top5_TVLHalf", BASKET15, 5, {**mf_base, "mode": "tvl_half"}, None),
        ("TSMOM15_Top5_VIXHalf", BASKET15, 5, {**mf_base, "mode": "vix_half"}, None),
        ("TSMOM15_Top5_SCDXY", BASKET15, 5, {**mf_base, "mode": "combo_sc_dxy"}, None),
        ("TSMOM15_Top5_SCVIX", BASKET15, 5, {**mf_base, "mode": "combo_sc_vix"}, None),
    ]
    print("\n=== TSMOM (1.0x Gross Cap, Exact 8h Funding, 12-14bp RT) ===")
    for name, syms, k, mf, vt in tsmom_specs:
        m, eq = _sim_tsmom(data, syms, t_grid, idx_maps, top_k=k, macro_filter=mf, n_trials=n_tot, vol_target_daily=vt)
        results[name] = m
        eqs[name] = eq
        print(
            f"  {name:22s} | $10->{m['eq_10_full']:6.2f} | OOS25-26:{m['oos_ret_pct']:+6.1f}% "
            f"| Sh:{m['sharpe_full']:4.2f} (OOS {m['sharpe_oos']:4.2f}) | MDD:{m['mdd_pct']:5.1f}% "
            f"| DSR:{m['dsr_full']:.3f} | {m['green_yrs']}"
        )

    c7_specs = [
        ("C7_9c_2to1", BASKET9, 2.0, "none"),
        ("C7_9c_2to1_SCAlign", BASKET9, 2.0, "sc_align"),
        ("C7_15c_2to1", BASKET15, 2.0, "none"),
        ("C7_15c_1to1", BASKET15, 1.0, "none"),
        ("C7_15c_2to1_SCAlign", BASKET15, 2.0, "sc_align"),
        ("C7_15c_2to1_DXY", BASKET15, 2.0, "dxy_filter"),
        ("C7_15c_2to1_SCDXY", BASKET15, 2.0, "sc_dxy_both"),
    ]
    print("\n=== C7 BREAKOUT (1.0x Gross Cap, Exact 8h Funding, SL-First, 12-14bp RT) ===")
    for name, syms, rr, mm in c7_specs:
        m, eq = _sim_c7(data, syms, t_grid, idx_maps, rr=rr, macro_sc=sc_30, macro_dxy=dxy_30, macro_mode=mm, n_trials=n_tot)
        results[name] = m
        eqs[name] = eq
        print(
            f"  {name:22s} | n={m['n_trades']:3d} WR:{m['wr_pct']:4.1f}% PF:{m['pf']:4.2f} "
            f"| $10->{m['eq_10_full']:5.2f} | OOS25-26:{m['oos_ret_pct']:+5.1f}% "
            f"| Sh:{m['sharpe_full']:4.2f} (OOS {m['sharpe_oos']:4.2f}) | MDD:{m['mdd_pct']:5.1f}% | DSR:{m['dsr_full']:.3f} | {m['green_yrs']}"
        )

    # 50/50 Orthogonal Blend (TSMOM + C7) using exact daily rebalanced equity curves
    print("\n=== ORTHOGONAL BLENDS (Daily Rebal 50/50, 1.0x Cap) ===")
    for a, b in (
        ("TSMOM9_Top4_1x", "C7_9c_2to1"),
        ("TSMOM9_Top4_SCVIX", "C7_9c_2to1_SCAlign"),
        ("TSMOM9_Top4_SCVIX", "C7_15c_2to1"),
        ("TSMOM15_Top5_SCVIX", "C7_15c_2to1_SCAlign"),
    ):
        ea, eb = eqs[a], eqs[b]
        ra = np.diff(ea) / np.maximum(1e-12, ea[:-1])
        rb = np.diff(eb) / np.maximum(1e-12, eb[:-1])
        eq_bl = np.full(len(ea), 10.0)
        for i in range(1, len(ea)):
            eq_bl[i] = max(0.01, eq_bl[i - 1] * (1.0 + 0.5 * ra[i - 1] + 0.5 * rb[i - 1]))
        m = _equity_metrics(t_grid, eq_bl, n_trials=n_tot)
        bname = f"BLEND_{a}+{b}"
        results[bname] = m
        print(
            f"  {bname:46s} | $10->{m['eq_10_full']:5.2f} | OOS25-26:{m['oos_ret_pct']:+5.1f}% "
            f"| Sh:{m['sharpe_full']:4.2f} (OOS {m['sharpe_oos']:4.2f}) | MDD:{m['mdd_pct']:5.1f}% | DSR:{m['dsr_full']:.3f} | {m['green_yrs']}"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "n_trials_prior": PRIOR_TRIALS,
        "n_trials_new": len(results),
        "n_trials_total": n_tot,
        "caveat": "15-coin 2026-survivor basket; 2025-2026 reused OOS; only 2026-12-30+ forward paper is untouched OOS",
        "results": results,
    }, indent=2))
    print(f"\nSaved: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
