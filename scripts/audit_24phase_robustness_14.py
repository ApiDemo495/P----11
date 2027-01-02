#!/usr/bin/env python3
"""Step 14 CRITICAL HONESTY AUDIT: 24-phase rebalance offset sensitivity check!

Triggered when removing 785 bars in test_alts5_real_basis_14.py flipped CORE4 MKR4
from IS +54.4% / OOS +35.4% (n=303) to IS -23.5% / OOS +2.2% (n=79)!

Evaluates ALL 24 hourly rebalance phases (offset 0..23 UTC) on the exact same
CORE4 panel + ALTS5 real-basis panel for:
  - HEDGE_MOE+CONF (MKR4 & TKR10)
  - EQWT_5EXP_BASE (MKR4)
Reports min / median / mean / max / % positive across all 24 phases — zero cherry-picking!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.frontier_brains import AdaptiveConformalGate, OnlineHedgeMoE
from scripts.backtest_eqwt_eh_6y_mtm import CORE_SYMS, SLOT_W, SPLIT_MS
from scripts.backtest_step12_mtm_6y import load_panel_with_experts
from scripts.research_step13_hedgemoe_matrix import EXTRA5
from scripts.test_alts5_real_basis_14 import load_9coin_real_basis

OUT_JSON = ROOT / "data" / "step14_phase_robustness.json"


def _sim_phase(
    ts_grid: list[int],
    panel: dict[str, dict[str, np.ndarray]],
    syms: tuple[str, ...],
    *,
    phase: int,
    fee_rt_bp: float,
    use_moe: bool = True,
    use_conf: bool = True,
    hold_h: int = 24,
    sl_atr: float = 2.5,
) -> dict[str, float]:
    n = len(ts_grid)
    half_fee = (fee_rt_bp / 2.0) / 10_000.0
    slot_w = 1.0 / len(syms) if len(syms) != 4 else SLOT_W
    equity = 10.0
    eq_curve = np.full(n, equity, dtype=np.float64)
    pos: dict[str, dict[str, Any]] = {}
    moes = {s: OnlineHedgeMoE(n_experts=5, eta=0.10, decay=0.990) for s in syms}
    cgs = {s: AdaptiveConformalGate(window=120, alpha=0.25) for s in syms}
    tr_oos: list[float] = []

    for i in range(741, n):
        t_ms = ts_grid[i]
        is_rebal = (((i - 741) % hold_h) == phase)
        for sym in syms:
            p = panel[sym]
            op_i, cl_i, hi_i, lo_i, fn_i = (
                float(p["open"][i]), float(p["close"][i]), float(p["high"][i]),
                float(p["low"][i]), float(p["fund"][i]),
            )
            if sym in pos and is_rebal:
                st = pos.pop(sym)
                equity *= max(0.01, 1.0 + st["side"] * (op_i / st["last_px"] - 1.0) * slot_w - half_fee * slot_w)
                raw_r = (op_i / st["entry"] - 1.0) - st["fund_sum"]
                net_bp = (st["side"] * raw_r - 2.0 * half_fee) * 10_000.0
                if st["entry_ms"] >= SPLIT_MS:
                    tr_oos.append(net_bp)
                if use_moe:
                    moes[sym].update(st["x_entry"], raw_r)
                if use_conf:
                    cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))

            if sym not in pos and is_rebal:
                xv = p["experts"][i - 1]
                hv = bool(p["high_vol"][i - 1] > 0.5)
                sc = float(moes[sym].predict(xv)) if use_moe else float(0.75 * np.mean(xv[:4]) + 0.25 * xv[4])
                pred_bp = sc * 45.0
                ok = abs(sc) >= 0.20 and op_i > 0
                if ok and use_conf:
                    ok = cgs[sym].should_trade(pred_bp, hv, min_edge_bp=9.0)
                if ok:
                    side = 1.0 if sc > 0 else -1.0
                    atr = max(float(p["atr24"][i - 1]), op_i * 0.004)
                    stop_px = op_i - side * sl_atr * atr
                    equity *= max(0.01, 1.0 - half_fee * slot_w)
                    pos[sym] = {
                        "side": side, "entry": op_i, "last_px": op_i, "entry_ms": float(t_ms),
                        "stop_px": stop_px, "fund_sum": 0.0, "x_entry": xv.copy(),
                        "pred_bp": pred_bp, "hv": hv,
                    }

            if sym in pos:
                st = pos[sym]
                st["fund_sum"] += fn_i
                equity *= max(0.01, 1.0 - st["side"] * fn_i * slot_w)
                stopped = False
                exit_px = op_i
                if st["side"] > 0 and lo_i <= st["stop_px"]:
                    exit_px = min(op_i, st["stop_px"])
                    stopped = True
                elif st["side"] < 0 and hi_i >= st["stop_px"]:
                    exit_px = max(op_i, st["stop_px"])
                    stopped = True
                if stopped:
                    equity *= max(0.01, 1.0 + st["side"] * (exit_px / st["last_px"] - 1.0) * slot_w - half_fee * slot_w)
                    raw_r = (exit_px / st["entry"] - 1.0) - st["fund_sum"]
                    net_bp = (st["side"] * raw_r - 2.0 * half_fee) * 10_000.0
                    if st["entry_ms"] >= SPLIT_MS:
                        tr_oos.append(net_bp)
                    if use_moe:
                        moes[sym].update(st["x_entry"], raw_r)
                    if use_conf:
                        cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))
                    pos.pop(sym)
                else:
                    equity *= max(0.01, 1.0 + st["side"] * (cl_i / st["last_px"] - 1.0) * slot_w)
                    st["last_px"] = cl_i
        eq_curve[i] = equity

    sp = next((idx for idx, t in enumerate(ts_grid) if t >= SPLIT_MS), n)
    is_ret = float((eq_curve[sp - 1] / eq_curve[741] - 1.0) * 100.0)
    oos_sub = eq_curve[sp:]
    oos_ret = float((oos_sub[-1] / oos_sub[0] - 1.0) * 100.0)
    pk = np.maximum.accumulate(oos_sub)
    oos_mdd = float(np.min((oos_sub / np.maximum(pk, 1e-12) - 1.0) * 100.0))
    ta = np.asarray(tr_oos, dtype=np.float64)
    g = float(ta[ta > 0].sum()) if ta.size else 0.0
    l = float(-ta[ta < 0].sum()) if ta.size else 0.0
    pf = (g / l) if l > 1e-9 else 0.0
    return {
        "phase": phase, "is_ret": round(is_ret, 2), "oos_ret": round(oos_ret, 2),
        "oos_n": int(ta.size), "oos_pf": round(pf, 2), "oos_mdd": round(oos_mdd, 2),
        "eq10": round(float(equity), 2),
    }


def _summarize(name: str, rows: list[dict[str, float]]) -> dict[str, Any]:
    is_r = np.array([r["is_ret"] for r in rows])
    oos_r = np.array([r["oos_ret"] for r in rows])
    oos_pf = np.array([r["oos_pf"] for r in rows])
    oos_n = np.array([r["oos_n"] for r in rows])
    eqs = np.array([r["eq10"] for r in rows])
    pos_both = int(np.sum((is_r > 0) & (oos_r > 0)))
    print(
        f"{name:28s} | IS med {np.median(is_r):+5.1f}% [{np.min(is_r):+5.1f}..{np.max(is_r):+5.1f}] | "
        f"OOS med {np.median(oos_r):+5.1f}% [{np.min(oos_r):+5.1f}..{np.max(oos_r):+5.1f}] "
        f"PF med {np.median(oos_pf):.2f} n med {int(np.median(oos_n)):3d} | "
        f"eq10 med ${np.median(eqs):.2f} | POS both: {pos_both}/24 ({pos_both/24*100:.0f}%)",
        flush=True,
    )
    return {
        "name": name,
        "pos_is": int(np.sum(is_r > 0)),
        "pos_oos": int(np.sum(oos_r > 0)),
        "pos_both": pos_both,
        "is_median": round(float(np.median(is_r)), 2),
        "is_min": round(float(np.min(is_r)), 2),
        "is_max": round(float(np.max(is_r)), 2),
        "oos_median": round(float(np.median(oos_r)), 2),
        "oos_min": round(float(np.min(oos_r)), 2),
        "oos_max": round(float(np.max(oos_r)), 2),
        "oos_pf_median": round(float(np.median(oos_pf)), 2),
        "eq10_median": round(float(np.median(eqs)), 2),
        "phases": rows,
    }


def main() -> int:
    ts4, p4 = load_panel_with_experts()
    ts9, p9 = load_9coin_real_basis()
    summaries = []
    for name, ts, p, syms, fee, um, uc in [
        ("CORE4_HM+CONF_MKR4", ts4, p4, CORE_SYMS, 4.0, True, True),
        ("CORE4_HM+CONF_TKR10", ts4, p4, CORE_SYMS, 10.0, True, True),
        ("CORE4_HM_NOCONF_MKR4", ts4, p4, CORE_SYMS, 4.0, True, False),
        ("CORE4_EQWT_BASE_MKR4", ts4, p4, CORE_SYMS, 4.0, False, False),
        ("ALTS5_REALBASIS_HM+CONF_MKR4", ts9, p9, EXTRA5, 4.0, True, True),
        ("ALTS5_REALBASIS_EQWT_MKR4", ts9, p9, EXTRA5, 4.0, False, False),
    ]:
        rows = [_sim_phase(ts, p, syms, phase=ph, fee_rt_bp=fee, use_moe=um, use_conf=uc) for ph in range(24)]
        summaries.append(_summarize(name, rows))
    OUT_JSON.write_text(json.dumps({"summaries": summaries}, indent=2))
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
