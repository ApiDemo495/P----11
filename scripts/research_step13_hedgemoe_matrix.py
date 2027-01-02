#!/usr/bin/env python3
"""Step 13 (A5.2 + A5.3 + A5.4): Comprehensive HEDGE_MOE+CONF stress suite:
  1. Full 9-coin basket (CORE4 + XRP/ADA/DOGE/AVAX/LINK from research_basket.db)
  2. Cross-venue fee sensitivity (binance_usdm MKR4/BNB9/TKR10, bybit_perp 11, okx_perp 10, custom_cfd 18+3bp/d)
  3. Maker limit-order entry (-3 bp / -5 bp strict low/high penetration) & TP/SL barrier exits (vs fixed 24h hold)
  4. Position sizing / Kelly / vol-targeting curves for $10 paper vs $100 / $250 / $500 live accounts
     respecting real Binance MIN_NOTIONAL and step sizes!

Outputs gitignored data/step13_hedgemoe_matrix.json.
"""
from __future__ import annotations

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

from app.exchange_filters import BUNDLED as EX_FILTERS
from app.frontier_brains import AdaptiveConformalGate, OnlineHedgeMoE
from scripts.backtest_eqwt_eh_6y_mtm import (
    CORE_SYMS,
    EXT_DB,
    SPLIT_MS,
    _zscore_causal,
)
from scripts.backtest_step12_mtm_6y import load_panel_with_experts

RB_DB = ROOT / "data" / "market_store" / "research_basket.db"
OUT_JSON = ROOT / "data" / "step13_hedgemoe_matrix.json"
EXTRA5 = ("XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT")


def load_9coin_panel() -> tuple[list[int], dict[str, dict[str, np.ndarray]]]:
    """Load CORE4 (with spot basis) + 5 liquid alts from research_basket.db (no spot basis -> 0.0)."""
    ts_grid, panel = load_panel_with_experts()
    if not RB_DB.is_file():
        return ts_grid, panel

    econ = sqlite3.connect(str(EXT_DB))
    btc_dvol = {int(t): float(c) for t, c in econ.execute("SELECT open_time_ms, close FROM deribit_dvol WHERE currency='BTC'")}
    econ.close()

    rcon = sqlite3.connect(str(RB_DB))
    raw: dict[str, dict[int, tuple[float, ...]]] = {}
    fmaps: dict[str, dict[int, float]] = {}
    common = set(ts_grid)
    for sym in EXTRA5:
        rows = rcon.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' ORDER BY open_time_ms ASC",
            (sym,),
        ).fetchall()
        raw[sym] = {int(r[0]): tuple(float(x or 0.0) for x in r[1:]) for r in rows}
        common &= set(raw[sym].keys())
        fmaps[sym] = {
            int(t): float(r or 0.0)
            for t, r in rcon.execute("SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um'", (sym,))
        }
    rcon.close()

    ts9 = sorted(common)
    idx_map = {t: idx for idx, t in enumerate(ts_grid)}
    keep_idx = np.array([idx_map[t] for t in ts9], dtype=np.int64)
    p9: dict[str, dict[str, np.ndarray]] = {}
    for sym in CORE_SYMS:
        p9[sym] = {k: v[keep_idx] for k, v in panel[sym].items()}

    n = len(ts9)
    dv = np.zeros(n)
    lv = 0.0
    for i, t in enumerate(ts9):
        v = btc_dvol.get(t, 0.0)
        if v > 0 and math.isfinite(v):
            lv = v
        dv[i] = lv
    dv_chg = np.zeros(n)
    for i in range(24, n):
        if dv[i - 24] > 0:
            dv_chg[i] = (dv[i] - dv[i - 24]) / dv[i - 24]

    for sym in EXTRA5:
        op = np.array([raw[sym][t][0] for t in ts9], dtype=np.float64)
        hi = np.array([raw[sym][t][1] for t in ts9], dtype=np.float64)
        lo = np.array([raw[sym][t][2] for t in ts9], dtype=np.float64)
        cl = np.array([raw[sym][t][3] for t in ts9], dtype=np.float64)
        vol = np.array([raw[sym][t][4] for t in ts9], dtype=np.float64)
        tb = np.array([raw[sym][t][5] for t in ts9], dtype=np.float64)
        f_arr = np.array([fmaps[sym].get(t, 0.0) for t in ts9], dtype=np.float64)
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
            s_bs = 0.0  # honestly zero (no spot history in research_basket.db)
            xr = np.cumsum(rets[i - 23 : i + 1])
            xf = np.cumsum(imb[i - 23 : i + 1])
            s_lv = math.tanh(float(np.sum(xr[:-1] * np.diff(xf) - xf[:-1] * np.diff(xr))) * 20.0)
            rr = float(np.abs(rets[i - 23 : i + 1]).mean())
            rf = float(np.abs(rets[i - 167 : i - 23]).mean()) + 1e-9
            s_w1 = -math.tanh((rr / rf - 1.0) * 1.5)
            s_eh = -math.tanh(f_z[i] / 2.0)
            experts[i] = (s_dv, s_bs, s_lv, s_w1, s_eh)
            high_vol[i] = 1.0 if rr > rf * 1.15 else 0.0
        p9[sym] = {
            "open": op, "high": hi, "low": lo, "close": cl,
            "fund": f_arr, "atr24": atr24, "experts": experts, "high_vol": high_vol,
        }
    return ts9, p9


def sim_portfolio(
    ts_grid: list[int],
    panel: dict[str, dict[str, np.ndarray]],
    syms: tuple[str, ...],
    *,
    fee_rt_bp: float,
    swap_bp_day: float = 0.0,
    hold_h: int = 24,
    sl_atr: float = 2.5,
    tp_atr: float | None = None,
    limit_offset_bp: float = 0.0,
    max_gross: float = 1.0,
    vol_target_pct: float | None = None,
    start_eq: float = 10.0,
    label: str = "",
) -> dict[str, Any]:
    n = len(ts_grid)
    half_fee = (fee_rt_bp / 2.0) / 10_000.0
    swap_hr = (swap_bp_day / 24.0) / 10_000.0
    base_slot = max_gross / float(len(syms))
    equity = float(start_eq)
    eq_curve = np.full(n, equity, dtype=np.float64)
    pos: dict[str, dict[str, Any]] = {}
    moes = {s: OnlineHedgeMoE(n_experts=5, eta=0.10, decay=0.990) for s in syms}
    cgs = {s: AdaptiveConformalGate(window=120, alpha=0.25) for s in syms}
    tr_is: list[float] = []
    tr_oos: list[float] = []
    missed_limits = 0

    for i in range(741, n):
        t_ms = ts_grid[i]
        is_rebal = ((i - 741) % hold_h == 0)
        for sym in syms:
            p = panel[sym]
            op_i, cl_i, hi_i, lo_i, fn_i = (
                float(p["open"][i]), float(p["close"][i]), float(p["high"][i]),
                float(p["low"][i]), float(p["fund"][i]),
            )
            if sym in pos and is_rebal:
                st = pos.pop(sym)
                w = st["w"]
                equity *= max(0.01, 1.0 + st["side"] * (op_i / st["last_px"] - 1.0) * w - half_fee * w)
                raw_r = (op_i / st["entry"] - 1.0) - st["fund_sum"]
                net_bp = (st["side"] * raw_r - 2.0 * half_fee - swap_hr * st["bars"] * st["side"] * 0.0) * 10_000.0 - st["swap_paid_bp"]
                (tr_is if st["entry_ms"] < SPLIT_MS else tr_oos).append(net_bp)
                moes[sym].update(st["x_entry"], raw_r)
                cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))

            if sym not in pos and is_rebal:
                xv = p["experts"][i - 1]
                hv = bool(p["high_vol"][i - 1] > 0.5)
                sc = float(moes[sym].predict(xv))
                pred_bp = sc * 45.0
                if abs(sc) >= 0.20 and cgs[sym].should_trade(pred_bp, hv, min_edge_bp=9.0) and op_i > 0:
                    side = 1.0 if sc > 0 else -1.0
                    entry_px = op_i
                    filled = True
                    if limit_offset_bp > 0:
                        lim = op_i * (1.0 - side * (limit_offset_bp / 10_000.0))
                        # Strict intrabar passive limit fill requirement
                        filled = (lo_i < lim) if side > 0 else (hi_i > lim)
                        entry_px = lim
                    if not filled:
                        missed_limits += 1
                    else:
                        atr = max(float(p["atr24"][i - 1]), entry_px * 0.004)
                        w = base_slot
                        if vol_target_pct is not None:
                            # Inverse-ATR daily vol sizing capped at base_slot * 1.5 and total max_gross
                            daily_vol = max(atr / entry_px, 0.008)
                            w = min(base_slot * 1.5, (vol_target_pct / 100.0) / daily_vol / len(syms))
                            used = sum(v["w"] for v in pos.values())
                            w = max(0.0, min(w, max_gross - used))
                        if w > 1e-4:
                            stop_px = entry_px - side * sl_atr * atr
                            tp_px = (entry_px + side * tp_atr * atr) if tp_atr is not None else 0.0
                            equity *= max(0.01, 1.0 - half_fee * w)
                            pos[sym] = {
                                "side": side, "entry": entry_px, "last_px": entry_px, "entry_ms": float(t_ms),
                                "stop_px": stop_px, "tp_px": tp_px, "fund_sum": 0.0, "x_entry": xv.copy(),
                                "pred_bp": pred_bp, "hv": hv, "w": w, "bars": 0, "swap_paid_bp": 0.0,
                            }

            if sym in pos:
                st = pos[sym]
                w = st["w"]
                st["bars"] += 1
                st["fund_sum"] += fn_i
                equity *= max(0.01, 1.0 - st["side"] * fn_i * w - swap_hr * w)
                st["swap_paid_bp"] += swap_hr * 10_000.0
                exited = False
                exit_px = op_i
                # Pessimistic SL-first tie-breaking!
                if st["side"] > 0 and lo_i <= st["stop_px"]:
                    exit_px = min(op_i, st["stop_px"])
                    exited = True
                elif st["side"] < 0 and hi_i >= st["stop_px"]:
                    exit_px = max(op_i, st["stop_px"])
                    exited = True
                elif st["tp_px"] > 0:
                    if st["side"] > 0 and hi_i >= st["tp_px"] or st["side"] < 0 and lo_i <= st["tp_px"]:
                        exit_px = st["tp_px"]
                        exited = True
                if exited:
                    equity *= max(0.01, 1.0 + st["side"] * (exit_px / st["last_px"] - 1.0) * w - half_fee * w)
                    raw_r = (exit_px / st["entry"] - 1.0) - st["fund_sum"]
                    net_bp = (st["side"] * raw_r - 2.0 * half_fee) * 10_000.0 - st["swap_paid_bp"]
                    (tr_is if st["entry_ms"] < SPLIT_MS else tr_oos).append(net_bp)
                    moes[sym].update(st["x_entry"], raw_r)
                    cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))
                    pos.pop(sym)
                else:
                    equity *= max(0.01, 1.0 + st["side"] * (cl_i / st["last_px"] - 1.0) * w)
                    st["last_px"] = cl_i
        eq_curve[i] = equity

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
        f"  {label:32s} | IS {is_m['ret']:+6.1f}% (Sh {is_m['sh']:+.2f}) | "
        f"OOS n={oos_m['n']:3d} WR {oos_m['wr']:4.1f}% PF {oos_m['pf']:.2f} {oos_m['ret']:+6.1f}% MDD {oos_m['mdd']:5.1f}% Sh {oos_m['sh']:+.2f} | ${start_eq:.0f}->${equity:.2f}",
        flush=True,
    )
    return {
        "label": label, "n_coins": len(syms), "fee_rt_bp": fee_rt_bp, "swap_bp_day": swap_bp_day,
        "missed_limits": missed_limits, "is": is_m, "oos": oos_m, "eq_end": round(equity, 2),
    }


def main() -> int:
    ts4, p4 = load_panel_with_experts()
    ts9, p9 = load_9coin_panel()
    all9 = CORE_SYMS + EXTRA5
    out: dict[str, Any] = {"basket": [], "venues": [], "maker_tpsl": [], "sizing": [], "capital_eligibility": []}

    print("=== 1. CORE4 vs EXTRA5 ALTS vs FULL 9-COIN BASKET (MKR4 / TKR10) ===", flush=True)
    for label, ts, p, syms, fee in [
        ("CORE4_MKR4", ts4, p4, CORE_SYMS, 4.0),
        ("CORE4_TKR10", ts4, p4, CORE_SYMS, 10.0),
        ("ALTS5_UNSEEN_MKR4", ts9, p9, EXTRA5, 4.0),
        ("ALTS5_UNSEEN_TKR10", ts9, p9, EXTRA5, 10.0),
        ("BASKET9_MKR4", ts9, p9, all9, 4.0),
        ("BASKET9_TKR10", ts9, p9, all9, 10.0),
    ]:
        out["basket"].append(sim_portfolio(ts, p, syms, fee_rt_bp=fee, label=label))

    print("\n=== 2. CROSS-VENUE FEE SENSITIVITY (CORE4, 1.0x cap) ===", flush=True)
    for label, fee, swp in [
        ("binance_usdm_maker_4bp", 4.0, 0.0),
        ("binance_usdm_bnb_taker_9bp", 9.0, 0.0),
        ("binance_usdm_taker_10bp", 10.0, 0.0),
        ("okx_perp_taker_10bp", 10.0, 0.0),
        ("bybit_perp_taker_11bp", 11.0, 0.0),
        ("custom_cfd_18bp_swap3bp", 18.0, 3.0),
    ]:
        out["venues"].append(sim_portfolio(ts4, p4, CORE_SYMS, fee_rt_bp=fee, swap_bp_day=swp, label=label))

    print("\n=== 3. MAKER LIMIT OFFSET & TP/SL BARRIERS (CORE4, 1.0x cap) ===", flush=True)
    for label, fee, lim, tp in [
        ("FIXED_24H_SL2.5_MKR4", 4.0, 0.0, None),
        ("LIMIT_3BP_SL2.5_MKR4", 4.0, 3.0, None),
        ("LIMIT_5BP_SL2.5_MKR4", 4.0, 5.0, None),
        ("TP2.0_SL2.5_MKR4", 4.0, 0.0, 2.0),
        ("TP3.0_SL2.5_MKR4", 4.0, 0.0, 3.0),
        ("TP4.0_SL2.5_MKR4", 4.0, 0.0, 4.0),
        ("LIMIT_3BP_TP3.0_SL2.5_MKR4", 4.0, 3.0, 3.0),
        ("LIMIT_3BP_SL2.5_TKR10", 10.0, 3.0, None),
    ]:
        out["maker_tpsl"].append(sim_portfolio(ts4, p4, CORE_SYMS, fee_rt_bp=fee, limit_offset_bp=lim, tp_atr=tp, label=label))

    print("\n=== 4. POSITION SIZING / VOL-TARGET / LEVERAGE (CORE4, TKR10) ===", flush=True)
    for label, mg, vt in [
        ("FLAT_0.5x_TKR10", 0.5, None),
        ("FLAT_1.0x_TKR10", 1.0, None),
        ("FLAT_1.5x_TKR10", 1.5, None),
        ("VOL_TGT_1.5%_MAX1.0x_TKR10", 1.0, 1.5),
        ("VOL_TGT_2.5%_MAX1.0x_TKR10", 1.0, 2.5),
        ("HALF_KELLY_APPROX_0.75x_TKR10", 0.75, None),
    ]:
        out["sizing"].append(sim_portfolio(ts4, p4, CORE_SYMS, fee_rt_bp=10.0, max_gross=mg, vol_target_pct=vt, label=label))

    print("\n=== 5. CAPITAL ELIGIBILITY TABLE ($10 paper vs $100/$250/$500 live Binance USD-M) ===", flush=True)
    last_px = {s: float(p4[s]["close"][-1]) for s in CORE_SYMS}
    for eq in (10, 100, 250, 500):
        slot = eq * 0.25
        row: dict[str, Any] = {"equity": eq, "slot_usdt": slot, "assets": {}}
        for s in CORE_SYMS:
            flt = EX_FILTERS.get(s)
            px = last_px[s]
            min_not = float(flt.min_notional) if flt else 5.0
            step = float(flt.step_size) if flt else 0.001
            min_step_not = step * px
            req_not = max(min_not, min_step_not)
            status = "EXECUTABLE" if slot >= req_not else f"NEEDS ${req_not*4:.0f}+ AT 1x"
            row["assets"][s] = {"min_notional": min_not, "min_lot_usdt": round(min_step_not, 2), "req_slot": round(req_not, 2), "status": status}
        out["capital_eligibility"].append(row)
        print(f"  ${eq:3d} (slot ${slot:6.2f}): " + " | ".join(f"{s[:3]}={row['assets'][s]['status']}" for s in CORE_SYMS))

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
