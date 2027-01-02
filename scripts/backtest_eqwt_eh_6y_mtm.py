#!/usr/bin/env python3
"""Phase 11B: True concurrent mark-to-market 6Y backtest of EQWT_4FAM+EH (1.0x gross cap).

Quant Honesty Guarantees:
  - True hourly mark-to-market equity across all 4 crypto perps simultaneously
  - Explicit gross leverage cap: max 1.0x total notional (0.25x per coin slot)
  - Causal fills: signal at bar close t -> enter at bar open t+1
  - Exact 8h historical funding P&L from lake.db (charged on held notional!)
  - Gap-slipped pessimistic SL-first intrabar tie-breaking
  - Side-by-side Maker 4 bp RT, Taker 12 bp RT, and Stressed 19 bp RT
  - Strict split: Design (IS) 2021-2024 vs Blind OOS 2025-2026
  - Compares Fixed-24h (no stop), ATR SL 1.5x, ATR SL 2.0x, ATR SL 2.5x, and ATR Trail 2.0x
  - Saves receipt to gitignored data/phase11b_eqwt_eh_mtm.json
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
EXT_DB = ROOT / "data" / "market_store" / "phase9_ext.db"
OUT_JSON = ROOT / "data" / "phase11b_eqwt_eh_mtm.json"

CORE_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
SLOT_W = 0.25  # 4 * 0.25 = 1.0x hard gross leverage cap
SPLIT_MS = 1735689600_000  # 2025-01-01 00:00:00 UTC


def _zscore_causal(arr: np.ndarray, win: int = 168) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float64)
    n = len(arr)
    csum = np.concatenate([[0.0], np.cumsum(arr)])
    csum2 = np.concatenate([[0.0], np.cumsum(arr * arr)])
    for i in range(win, n):
        mu = (csum[i] - csum[i - win]) / win
        var = max(0.0, (csum2[i] - csum2[i - win]) / win - mu * mu)
        sd = math.sqrt(var)
        if sd > 1e-12:
            out[i] = max(-3.0, min(3.0, (arr[i] - mu) / sd))
    return out


def _dsr(sharpe: float, n_obs: int, n_trials: int = 12) -> float:
    if n_obs < 30 or not math.isfinite(sharpe):
        return 0.0
    euler = 0.5772156649
    sr0 = math.sqrt(1.0 / max(n_obs, 1)) * (
        (1.0 - euler) * norm.ppf(1.0 - 1.0 / max(n_trials, 2))
        + euler * norm.ppf(1.0 - 1.0 / (max(n_trials, 2) * math.e))
    )
    se = math.sqrt(max(1e-9, (1.0 + 0.5 * sharpe * sharpe) / max(n_obs - 1, 1)))
    return float(norm.cdf((sharpe - sr0) / se))


def load_aligned_panel() -> dict[str, Any]:
    con = sqlite3.connect(str(LAKE_DB))
    econ = sqlite3.connect(str(EXT_DB))
    dvol_map: dict[str, dict[int, float]] = {}
    for cur in ("BTC", "ETH"):
        dvol_map[cur] = {
            int(t): float(c)
            for t, c in econ.execute("SELECT open_time_ms, close FROM deribit_dvol WHERE currency=?", (cur,))
        }
    econ.close()

    raw: dict[str, dict[int, tuple[float, ...]]] = {}
    fmaps: dict[str, dict[int, float]] = {}
    smaps: dict[str, dict[int, float]] = {}
    ts_sets: list[set[int]] = []
    for sym in CORE_SYMS:
        rows = con.execute(
            """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
               FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms ASC""",
            (sym,),
        ).fetchall()
        raw[sym] = {int(r[0]): tuple(float(x or 0.0) for x in r[1:]) for r in rows}
        ts_sets.append(set(raw[sym].keys()))
        fmaps[sym] = {
            int(t): float(r or 0.0)
            for t, r in con.execute(
                "SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um'",
                (sym,),
            )
        }
        smaps[sym] = {
            int(t): float(c)
            for t, c in con.execute(
                "SELECT open_time_ms, close FROM bars WHERE symbol=? AND market='spot' AND interval='1h'",
                (sym,),
            )
        }
    con.close()

    ts_grid = sorted(set.intersection(*ts_sets))
    n = len(ts_grid)
    panel: dict[str, dict[str, np.ndarray]] = {}
    for sym in CORE_SYMS:
        op = np.array([raw[sym][t][0] for t in ts_grid], dtype=np.float64)
        hi = np.array([raw[sym][t][1] for t in ts_grid], dtype=np.float64)
        lo = np.array([raw[sym][t][2] for t in ts_grid], dtype=np.float64)
        cl = np.array([raw[sym][t][3] for t in ts_grid], dtype=np.float64)
        vol = np.array([raw[sym][t][4] for t in ts_grid], dtype=np.float64)
        tb = np.array([raw[sym][t][5] for t in ts_grid], dtype=np.float64)
        f_arr = np.array([fmaps[sym].get(t, 0.0) for t in ts_grid], dtype=np.float64)
        s_arr = np.array([smaps[sym].get(t, 0.0) for t in ts_grid], dtype=np.float64)

        dcur = "ETH" if sym == "ETHUSDT" else "BTC"
        dv = np.zeros(n, dtype=np.float64)
        last_v = 0.0
        for i, t in enumerate(ts_grid):
            v = dvol_map[dcur].get(t, 0.0)
            if v > 0 and math.isfinite(v):
                last_v = v
            dv[i] = last_v
        dv_chg = np.zeros(n, dtype=np.float64)
        for i in range(24, n):
            if dv[i - 24] > 0:
                dv_chg[i] = (dv[i] - dv[i - 24]) / dv[i - 24]

        basis = np.where((s_arr > 0) & (cl > 0), (cl / np.maximum(s_arr, 1e-12) - 1.0) * 10_000.0, 0.0)
        basis_z = _zscore_causal(basis, 168)
        fund_7d = np.convolve(f_arr, np.ones(168) / 21.0, mode="full")[:n]
        fund_z = _zscore_causal(fund_7d, 720)
        imb = np.where(vol > 1e-9, (tb / np.maximum(vol, 1e-12)) - 0.5, 0.0)
        rets = np.zeros(n, dtype=np.float64)
        rets[1:] = np.diff(np.log(np.maximum(cl, 1e-12)))

        # Precompute ATR-24h and causal composite score
        prev_c = np.roll(cl, 1)
        prev_c[0] = cl[0]
        tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
        atr24 = np.convolve(tr, np.ones(24) / 24.0, mode="full")[:n]

        sig_eqwt = np.zeros(n, dtype=np.float64)
        sig_eh = np.zeros(n, dtype=np.float64)
        for i in range(740, n):
            s_dv = math.tanh(dv_chg[i] / 0.08)
            s_bs = -math.tanh(basis_z[i] / 2.0)
            xr = np.cumsum(rets[i - 23 : i + 1])
            xf = np.cumsum(imb[i - 23 : i + 1])
            levy = float(np.sum(xr[:-1] * np.diff(xf) - xf[:-1] * np.diff(xr)))
            s_lv = math.tanh(levy * 20.0)
            rr = float(np.abs(rets[i - 23 : i + 1]).mean())
            rf = float(np.abs(rets[i - 167 : i - 23]).mean()) + 1e-9
            s_w1 = -math.tanh((rr / rf - 1.0) * 1.5)
            comp = 0.25 * (s_dv + s_bs + s_lv + s_w1)
            sig_eqwt[i] = comp
            sig_eh[i] = 0.75 * comp + 0.25 * (-math.tanh(fund_z[i] / 2.0))

        panel[sym] = {
            "open": op, "high": hi, "low": lo, "close": cl,
            "fund": f_arr, "atr24": atr24, "sig_eqwt": sig_eqwt, "sig_eh": sig_eh,
        }
    return {"ts": ts_grid, "panel": panel}


def simulate_mtm(
    ts_grid: list[int],
    panel: dict[str, dict[str, np.ndarray]],
    *,
    sig_key: str,
    fee_rt_bp: float,
    sl_atr: float | None = None,
    trail_atr: float | None = None,
    thresh: float = 0.20,
    hold_h: int = 24,
    label: str = "",
) -> dict[str, Any]:
    """True hourly MTM simulation with hard 1.0x gross cap (0.25x slot per coin)."""
    n = len(ts_grid)
    half_fee = (fee_rt_bp / 2.0) / 10_000.0
    equity = 10.0
    eq_curve = np.full(n, equity, dtype=np.float64)
    # Active position per symbol: dict(side, qty_w, entry, last_px, age, stop_px, best_px)
    pos: dict[str, dict[str, float]] = {}
    trade_rets_is: list[float] = []
    trade_rets_oos: list[float] = []
    yr_start_eq: dict[int, float] = {}
    yr_end_eq: dict[int, float] = {}

    for i in range(741, n):
        t_ms = ts_grid[i]
        yr = dt.datetime.fromtimestamp(t_ms / 1000.0, dt.UTC).year
        if yr not in yr_start_eq:
            yr_start_eq[yr] = equity
        is_rebal = ((i - 741) % hold_h == 0)

        # Step 1: Close expired positions on rebal tick at open[i], or open new ones causally from sig[i-1]
        for sym in CORE_SYMS:
            p = panel[sym]
            op_i = float(p["open"][i])
            cl_i = float(p["close"][i])
            hi_i = float(p["high"][i])
            lo_i = float(p["low"][i])
            fn_i = float(p["fund"][i])

            # Process open position: check exit at open (rebal expiry)
            if sym in pos and is_rebal:
                st = pos.pop(sym)
                # Exit at open[i]
                pnl_frac = st["side"] * (op_i / st["last_px"] - 1.0) * st["slot"]
                fee_frac = half_fee * st["slot"]
                equity *= max(0.01, 1.0 + pnl_frac - fee_frac)
                tr_bp = (st["side"] * (op_i / st["entry"] - 1.0) - st["side"] * st["fund_sum"] - 2.0 * half_fee) * 10_000.0
                (trade_rets_is if st["entry_ms"] < SPLIT_MS else trade_rets_oos).append(tr_bp)

            # Open new position on rebal tick using causal signal at close[i-1]
            if sym not in pos and is_rebal:
                sc = float(p[sig_key][i - 1])
                if abs(sc) >= thresh and op_i > 0:
                    side = 1.0 if sc > 0 else -1.0
                    atr = max(float(p["atr24"][i - 1]), op_i * 0.004)
                    stop_px = (op_i - side * sl_atr * atr) if sl_atr is not None else 0.0
                    equity *= max(0.01, 1.0 - half_fee * SLOT_W)
                    pos[sym] = {
                        "side": side,
                        "slot": SLOT_W,
                        "entry": op_i,
                        "last_px": op_i,
                        "entry_ms": float(t_ms),
                        "stop_px": stop_px,
                        "best_px": op_i,
                        "atr": atr,
                        "fund_sum": 0.0,
                    }

            # Mark-to-market open position across bar i with exact funding & SL-first gap slip
            if sym in pos:
                st = pos[sym]
                # Funding charged at bar close if held
                f_cost = st["side"] * fn_i * st["slot"]
                st["fund_sum"] += fn_i
                equity *= max(0.01, 1.0 - f_cost)

                # Intrabar SL / trailing stop check (pessimistic gap-slipped!)
                stopped = False
                if st["stop_px"] > 0:
                    if st["side"] > 0 and lo_i <= st["stop_px"]:
                        exit_px = min(op_i, st["stop_px"])  # gap-slipped!
                        stopped = True
                    elif st["side"] < 0 and hi_i >= st["stop_px"]:
                        exit_px = max(op_i, st["stop_px"])
                        stopped = True
                if stopped:
                    pnl_frac = st["side"] * (exit_px / st["last_px"] - 1.0) * st["slot"]
                    equity *= max(0.01, 1.0 + pnl_frac - half_fee * st["slot"])
                    tr_bp = (st["side"] * (exit_px / st["entry"] - 1.0) - st["side"] * st["fund_sum"] - 2.0 * half_fee) * 10_000.0
                    (trade_rets_is if st["entry_ms"] < SPLIT_MS else trade_rets_oos).append(tr_bp)
                    pos.pop(sym)
                else:
                    pnl_frac = st["side"] * (cl_i / st["last_px"] - 1.0) * st["slot"]
                    equity *= max(0.01, 1.0 + pnl_frac)
                    st["last_px"] = cl_i
                    if trail_atr is not None:
                        if st["side"] > 0:
                            st["best_px"] = max(st["best_px"], hi_i)
                            cand = st["best_px"] - trail_atr * st["atr"]
                            st["stop_px"] = max(st["stop_px"], cand)
                        else:
                            st["best_px"] = min(st["best_px"], lo_i)
                            cand = st["best_px"] + trail_atr * st["atr"]
                            st["stop_px"] = cand if st["stop_px"] <= 0 else min(st["stop_px"], cand)

        eq_curve[i] = equity
        yr_end_eq[yr] = equity

    def slice_metrics(mask_start: int, mask_end: int, trs: list[float]) -> dict[str, Any]:
        sub = eq_curve[mask_start:mask_end]
        if len(sub) < 48 or sub[0] <= 0:
            return {}
        # Daily returns from hourly equity
        d_eq = sub[::24]
        d_ret = np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-12)
        sd = float(np.std(d_ret))
        sharpe = (float(np.mean(d_ret)) / sd * math.sqrt(365.0)) if sd > 1e-12 else 0.0
        peak = np.maximum.accumulate(sub)
        mdd = float(np.min((sub / np.maximum(peak, 1e-12) - 1.0) * 100.0))
        ret_pct = float((sub[-1] / sub[0] - 1.0) * 100.0)
        ta = np.asarray(trs, dtype=np.float64)
        gains = float(ta[ta > 0].sum()) if ta.size else 0.0
        losses = float(-ta[ta < 0].sum()) if ta.size else 0.0
        pf = gains / losses if losses > 1e-9 else 0.0
        wr = float((ta > 0).mean() * 100.0) if ta.size else 0.0
        return {
            "n_trades": int(ta.size),
            "wr_pct": round(wr, 2),
            "mean_bp": round(float(ta.mean()) if ta.size else 0.0, 2),
            "pf": round(pf, 3),
            "ret_pct": round(ret_pct, 2),
            "mdd_pct": round(mdd, 2),
            "sharpe": round(sharpe, 2),
            "dsr": round(_dsr(sharpe, len(d_ret)), 3),
            "eq10_mult": round(float(sub[-1] / sub[0]), 3),
        }

    split_idx = next((idx for idx, t in enumerate(ts_grid) if t >= SPLIT_MS), n)
    is_m = slice_metrics(741, split_idx, trade_rets_is)
    oos_m = slice_metrics(split_idx, n, trade_rets_oos)
    full_m = slice_metrics(741, n, trade_rets_is + trade_rets_oos)
    yr_rets = {
        str(y): round((yr_end_eq[y] / max(yr_start_eq[y], 1e-12) - 1.0) * 100.0, 2)
        for y in sorted(yr_start_eq)
    }
    return {
        "label": label,
        "fee_rt_bp": fee_rt_bp,
        "is_2021_24": is_m,
        "oos_2025_26": oos_m,
        "full_6y": full_m,
        "eq10_final": round(equity, 2),
        "yearly_ret_pct": yr_rets,
    }


def main() -> int:
    print("Loading aligned 6Y hourly panel (CORE4, Deribit DVOL, Spot-Perp basis, 8h funding)...", flush=True)
    d = load_aligned_panel()
    ts_grid, panel = d["ts"], d["panel"]
    print(f"Aligned {len(ts_grid)} hourly bars across {CORE_SYMS} (hard 1.0x gross cap, 0.25x/slot).", flush=True)

    configs = [
        ("EQWT_4FAM_H24_MKR4", "sig_eqwt", 4.0, None, None),
        ("EQWT+EH_H24_MKR4", "sig_eh", 4.0, None, None),
        ("EQWT+EH_H24_TKR12", "sig_eh", 12.0, None, None),
        ("EQWT+EH_H24_STR19", "sig_eh", 19.0, None, None),
        ("EQWT+EH_SL1.5_MKR4", "sig_eh", 4.0, 1.5, None),
        ("EQWT+EH_SL2.0_MKR4", "sig_eh", 4.0, 2.0, None),
        ("EQWT+EH_SL2.5_MKR4", "sig_eh", 4.0, 2.5, None),
        ("EQWT+EH_TRAIL2.0_MKR4", "sig_eh", 4.0, 2.5, 2.0),
        ("EQWT+EH_SL2.0_TKR12", "sig_eh", 12.0, 2.0, None),
    ]
    results = []
    for lbl, sk, fee, sl, tr in configs:
        r = simulate_mtm(ts_grid, panel, sig_key=sk, fee_rt_bp=fee, sl_atr=sl, trail_atr=tr, label=lbl)
        results.append(r)
        is_m, oos_m = r["is_2021_24"], r["oos_2025_26"]
        print(
            f"  {lbl:22s} | IS {is_m.get('ret_pct',0):+6.1f}% MDD {is_m.get('mdd_pct',0):5.1f}% Sh {is_m.get('sharpe',0):+.2f} | "
            f"OOS n={oos_m.get('n_trades',0):3d} WR {oos_m.get('wr_pct',0):4.1f}% PF {oos_m.get('pf',0):.2f} "
            f"{oos_m.get('ret_pct',0):+6.1f}% MDD {oos_m.get('mdd_pct',0):5.1f}% Sh {oos_m.get('sharpe',0):+.2f} DSR {oos_m.get('dsr',0):.2f} | "
            f"$10->${r['eq10_final']:.2f}",
            flush=True,
        )
    OUT_JSON.write_text(json.dumps({"gross_cap": 1.0, "slot_weight": SLOT_W, "results": results}, indent=2))
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
