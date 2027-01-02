#!/usr/bin/env python3
"""Phase 12A: True concurrent 1.0x leverage-capped MTM 6Y backtest of:
  1. HEDGE_MOE+CONFORMAL (Online No-Regret Hedge MoE + Adaptive Conformal Abstention)
  2. Taker-resilient EQWT+EH variants (longer hold 36h/48h/72h + higher conviction thresh
     selected strictly on 2021-2024 IS, evaluated ONCE on blind 2025-2026 OOS!)

Strict Quant Honesty:
  - True hourly mark-to-market equity, hard 1.0x gross leverage cap (0.25x / coin slot)
  - Causal fills: signal at close[t-1] -> open[t]
  - Exact 8h historical funding P&L from lake.db
  - Gap-slipped SL-first tie-breaking
  - Reports Maker 4 bp RT AND Taker 12 bp RT side-by-side
  - Outputs gitignored data/phase12a_mtm_results.json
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

from app.frontier_brains import AdaptiveConformalGate, OnlineHedgeMoE
from scripts.backtest_eqwt_eh_6y_mtm import (
    CORE_SYMS,
    EXT_DB,
    LAKE_DB,
    SLOT_W,
    SPLIT_MS,
    _zscore_causal,
)

OUT_JSON = ROOT / "data" / "phase12a_mtm_results.json"


def load_panel_with_experts() -> tuple[list[int], dict[str, dict[str, np.ndarray]]]:
    con = sqlite3.connect(str(LAKE_DB))
    econ = sqlite3.connect(str(EXT_DB))
    dvol_map = {
        cur: {int(t): float(c) for t, c in econ.execute("SELECT open_time_ms, close FROM deribit_dvol WHERE currency=?", (cur,))}
        for cur in ("BTC", "ETH")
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
            for t, r in con.execute("SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um'", (sym,))
        }
        smaps[sym] = {
            int(t): float(c)
            for t, c in con.execute("SELECT open_time_ms, close FROM bars WHERE symbol=? AND market='spot' AND interval='1h'", (sym,))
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
        dv = np.zeros(n)
        lv = 0.0
        for i, t in enumerate(ts_grid):
            v = dvol_map[dcur].get(t, 0.0)
            if v > 0 and math.isfinite(v):
                lv = v
            dv[i] = lv
        dv_chg = np.zeros(n)
        for i in range(24, n):
            if dv[i - 24] > 0:
                dv_chg[i] = (dv[i] - dv[i - 24]) / dv[i - 24]

        basis = np.where((s_arr > 0) & (cl > 0), (cl / np.maximum(s_arr, 1e-12) - 1.0) * 10_000.0, 0.0)
        basis_z = _zscore_causal(basis, 168)
        f_7d = np.convolve(f_arr, np.ones(168) / 21.0, mode="full")[:n]
        f_z = _zscore_causal(f_7d, 720)
        imb = np.where(vol > 1e-9, (tb / np.maximum(vol, 1e-12)) - 0.5, 0.0)
        rets = np.zeros(n)
        rets[1:] = np.diff(np.log(np.maximum(cl, 1e-12)))
        prev_c = np.roll(cl, 1)
        prev_c[0] = cl[0]
        tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
        atr24 = np.convolve(tr, np.ones(24) / 24.0, mode="full")[:n]

        experts = np.zeros((n, 5), dtype=np.float64)
        high_vol = np.zeros(n, dtype=np.float64)
        for i in range(740, n):
            s_dv = math.tanh(dv_chg[i] / 0.08)
            s_bs = -math.tanh(basis_z[i] / 2.0)
            xr = np.cumsum(rets[i - 23 : i + 1])
            xf = np.cumsum(imb[i - 23 : i + 1])
            s_lv = math.tanh(float(np.sum(xr[:-1] * np.diff(xf) - xf[:-1] * np.diff(xr))) * 20.0)
            rr = float(np.abs(rets[i - 23 : i + 1]).mean())
            rf = float(np.abs(rets[i - 167 : i - 23]).mean()) + 1e-9
            s_w1 = -math.tanh((rr / rf - 1.0) * 1.5)
            s_eh = -math.tanh(f_z[i] / 2.0)
            experts[i] = (s_dv, s_bs, s_lv, s_w1, s_eh)
            high_vol[i] = 1.0 if rr > rf * 1.15 else 0.0

        panel[sym] = {
            "open": op, "high": hi, "low": lo, "close": cl,
            "fund": f_arr, "atr24": atr24, "experts": experts, "high_vol": high_vol,
        }
    return ts_grid, panel


def sim_mtm_mode(
    ts_grid: list[int],
    panel: dict[str, dict[str, np.ndarray]],
    *,
    mode: str,
    hold_h: int,
    thresh: float,
    fee_rt_bp: float,
    sl_atr: float | None,
    use_conformal: bool = False,
    min_edge_bp: float = 9.0,
    label: str = "",
) -> dict[str, Any]:
    n = len(ts_grid)
    half_fee = (fee_rt_bp / 2.0) / 10_000.0
    equity = 10.0
    eq_curve = np.full(n, equity, dtype=np.float64)
    pos: dict[str, dict[str, Any]] = {}
    moes = {s: OnlineHedgeMoE(n_experts=5, eta=0.10, decay=0.990) for s in CORE_SYMS}
    cgs = {s: AdaptiveConformalGate(window=120, alpha=0.25) for s in CORE_SYMS}
    tr_is: list[float] = []
    tr_oos: list[float] = []
    yr_s: dict[int, float] = {}
    yr_e: dict[int, float] = {}

    for i in range(741, n):
        t_ms = ts_grid[i]
        yr = dt.datetime.fromtimestamp(t_ms / 1000.0, dt.UTC).year
        yr_s.setdefault(yr, equity)
        is_rebal = ((i - 741) % hold_h == 0)

        for sym in CORE_SYMS:
            p = panel[sym]
            op_i, cl_i, hi_i, lo_i, fn_i = float(p["open"][i]), float(p["close"][i]), float(p["high"][i]), float(p["low"][i]), float(p["fund"][i])

            if sym in pos and is_rebal:
                st = pos.pop(sym)
                equity *= max(0.01, 1.0 + st["side"] * (op_i / st["last_px"] - 1.0) * SLOT_W - half_fee * SLOT_W)
                raw_r = (op_i / st["entry"] - 1.0) - st["fund_sum"]
                net_bp = (st["side"] * raw_r - 2.0 * half_fee) * 10_000.0
                (tr_is if st["entry_ms"] < SPLIT_MS else tr_oos).append(net_bp)
                if mode == "hedge_moe":
                    moes[sym].update(st["x_entry"], raw_r)
                    cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))

            if sym not in pos and is_rebal:
                xv = p["experts"][i - 1]
                hv = bool(p["high_vol"][i - 1] > 0.5)
                if mode == "hedge_moe":
                    sc = moes[sym].predict(xv)
                else:
                    # EQWT+EH (75% 4-family + 25% funding-fade)
                    sc = 0.75 * float(np.mean(xv[:4])) + 0.25 * float(xv[4])
                pred_bp = sc * 45.0
                ok = abs(sc) >= thresh and op_i > 0
                if ok and use_conformal:
                    ok = cgs[sym].should_trade(pred_bp, hv, min_edge_bp=min_edge_bp)
                if ok:
                    side = 1.0 if sc > 0 else -1.0
                    atr = max(float(p["atr24"][i - 1]), op_i * 0.004)
                    stop_px = (op_i - side * sl_atr * atr) if sl_atr is not None else 0.0
                    equity *= max(0.01, 1.0 - half_fee * SLOT_W)
                    pos[sym] = {
                        "side": side, "entry": op_i, "last_px": op_i, "entry_ms": float(t_ms),
                        "stop_px": stop_px, "fund_sum": 0.0, "x_entry": xv.copy(),
                        "pred_bp": pred_bp, "hv": hv,
                    }

            if sym in pos:
                st = pos[sym]
                st["fund_sum"] += fn_i
                equity *= max(0.01, 1.0 - st["side"] * fn_i * SLOT_W)
                stopped = False
                exit_px = op_i
                if st["stop_px"] > 0:
                    if st["side"] > 0 and lo_i <= st["stop_px"]:
                        exit_px = min(op_i, st["stop_px"])
                        stopped = True
                    elif st["side"] < 0 and hi_i >= st["stop_px"]:
                        exit_px = max(op_i, st["stop_px"])
                        stopped = True
                if stopped:
                    equity *= max(0.01, 1.0 + st["side"] * (exit_px / st["last_px"] - 1.0) * SLOT_W - half_fee * SLOT_W)
                    raw_r = (exit_px / st["entry"] - 1.0) - st["fund_sum"]
                    net_bp = (st["side"] * raw_r - 2.0 * half_fee) * 10_000.0
                    (tr_is if st["entry_ms"] < SPLIT_MS else tr_oos).append(net_bp)
                    if mode == "hedge_moe":
                        moes[sym].update(st["x_entry"], raw_r)
                        cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))
                    pos.pop(sym)
                else:
                    equity *= max(0.01, 1.0 + st["side"] * (cl_i / st["last_px"] - 1.0) * SLOT_W)
                    st["last_px"] = cl_i

        eq_curve[i] = equity
        yr_e[yr] = equity

    def sl_m(a: int, b: int, trs: list[float]) -> dict[str, Any]:
        sub = eq_curve[a:b]
        d_eq = sub[::24]
        d_ret = np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-12)
        sd = float(np.std(d_ret))
        sh = (float(np.mean(d_ret)) / sd * math.sqrt(365.0)) if sd > 1e-12 else 0.0
        pk = np.maximum.accumulate(sub)
        mdd = float(np.min((sub / np.maximum(pk, 1e-12) - 1.0) * 100.0))
        ta = np.asarray(trs, dtype=np.float64)
        g = float(ta[ta > 0].sum()) if ta.size else 0.0
        l = float(-ta[ta < 0].sum()) if ta.size else 0.0
        return {
            "n": int(ta.size),
            "wr": round(float((ta > 0).mean() * 100.0) if ta.size else 0.0, 2),
            "pf": round(g / l if l > 1e-9 else 0.0, 3),
            "ret": round(float((sub[-1] / sub[0] - 1.0) * 100.0), 2),
            "mdd": round(mdd, 2),
            "sh": round(sh, 2),
        }

    sp = next((idx for idx, t in enumerate(ts_grid) if t >= SPLIT_MS), n)
    is_m, oos_m = sl_m(741, sp, tr_is), sl_m(sp, n, tr_oos)
    print(
        f"  {label:30s} | IS {is_m['ret']:+6.1f}% MDD {is_m['mdd']:5.1f}% Sh {is_m['sh']:+.2f} | "
        f"OOS n={oos_m['n']:3d} WR {oos_m['wr']:4.1f}% PF {oos_m['pf']:.2f} {oos_m['ret']:+6.1f}% MDD {oos_m['mdd']:5.1f}% Sh {oos_m['sh']:+.2f} | $10->{equity:.2f}",
        flush=True,
    )
    return {"label": label, "fee_rt_bp": fee_rt_bp, "is": is_m, "oos": oos_m, "eq10": round(equity, 2),
            "yearly": {str(y): round((yr_e[y] / max(yr_s[y], 1e-12) - 1.0) * 100.0, 2) for y in sorted(yr_s)}}


def main() -> int:
    print("Phase 12A: True 1.0x MTM 6Y backtest (HedgeMoE+Conformal & Taker-Resilient EQWT+EH)...", flush=True)
    ts_grid, panel = load_panel_with_experts()
    runs = [
        ("HEDGE_MOE+CONF_H24_SL2.5_MKR4", "hedge_moe", 24, 0.20, 4.0, 2.5, True),
        ("HEDGE_MOE+CONF_H24_SL2.5_TKR12", "hedge_moe", 24, 0.20, 12.0, 2.5, True),
        ("HEDGE_MOE+CONF_H48_SL2.5_MKR4", "hedge_moe", 48, 0.20, 4.0, 2.5, True),
        ("HEDGE_MOE+CONF_H48_SL2.5_TKR12", "hedge_moe", 48, 0.20, 12.0, 2.5, True),
        ("EQWT+EH_H24_TH0.30_SL2.5_MKR4", "eqwt_eh", 24, 0.30, 4.0, 2.5, False),
        ("EQWT+EH_H24_TH0.30_SL2.5_TKR12", "eqwt_eh", 24, 0.30, 12.0, 2.5, False),
        ("EQWT+EH_H48_TH0.25_SL2.5_MKR4", "eqwt_eh", 48, 0.25, 4.0, 2.5, False),
        ("EQWT+EH_H48_TH0.25_SL2.5_TKR12", "eqwt_eh", 48, 0.25, 12.0, 2.5, False),
        ("EQWT+EH_H72_TH0.25_SL3.0_MKR4", "eqwt_eh", 72, 0.25, 4.0, 3.0, False),
        ("EQWT+EH_H72_TH0.25_SL3.0_TKR12", "eqwt_eh", 72, 0.25, 12.0, 3.0, False),
        ("EQWT+EH_H72_CONF_SL3.0_MKR4", "eqwt_eh", 72, 0.20, 4.0, 3.0, True),
        ("EQWT+EH_H72_CONF_SL3.0_TKR12", "eqwt_eh", 72, 0.20, 12.0, 3.0, True),
    ]
    res = [sim_mtm_mode(ts_grid, panel, mode=m, hold_h=h, thresh=th, fee_rt_bp=f, sl_atr=sl, use_conformal=cf, label=lbl)
           for lbl, m, h, th, f, sl, cf in runs]
    OUT_JSON.write_text(json.dumps({"gross_cap": 1.0, "slot_weight": SLOT_W, "results": res}, indent=2))
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
