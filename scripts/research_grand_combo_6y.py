#!/usr/bin/env python3
"""Verify Grand Ensemble (TSMOM Top-K + Turtle 55/20 + Hybrid BE) strictly causally.

Compares Core-4 (BTC/ETH/BNB/SOL) and Basket-9 (+XRP/DOGE/ADA/AVAX/LINK)
with true hourly concurrent portfolio leverage cap (1.0x unleveraged & 1.5x),
year-by-year returns, ex-2021 (2022-2026), Blind OOS (2025-2026), and 20 bp
fee stress — zero grid-search overfitting.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.research_high_wr_6y import (  # noqa: E402
    BASKET9,
    CORE4,
    EX2021_START_MS,
    IS_END_MS,
    OOS_START_MS,
    TAKER_SIDE_BPS,
    _hit_100_date,
    _metrics,
    align_panel,
    load_all,
    sim_sleeve_portfolio,
    sim_tsmom_portfolio,
)

OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "research_grand_combo_6y.json"


def sim_tsmom_equity_series(
    common: np.ndarray,
    panel: dict[str, dict],
    syms: tuple[str, ...],
    *,
    max_lev: float = 1.0,
    rebal_h: int = 24,
    deadband: float = 0.08,
    fee_side_bps: float = TAKER_SIDE_BPS,
    start_idx: int = 1440,
    top_k_only: int = 4,
    score_floor: float = 0.22,
    use_funding_guard: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    """Return hourly equity curve (starting $10) and trade list for TSMOM."""
    T = len(common)
    eq = 10.0
    eq_curve = np.full(T, eq, dtype=float)
    pos_qty = {s: 0.0 for s in syms}
    entry_px = {s: 0.0 for s in syms}
    entry_ts = {s: 0 for s in syms}
    trades: list[dict] = []

    for t in range(start_idx, T):
        for s in syms:
            q = pos_qty[s]
            if abs(q) < 1e-12:
                continue
            ps = panel[s]
            if not ps["valid"][t]:
                continue
            eq += q * (ps["c"][t] - ps["c"][t - 1])
            if ps["fund_h"][t] != 0.0:
                eq += -q * ps["c"][t] * ps["fund_h"][t]
        eq_curve[t] = max(0.01, eq)
        if eq <= 0.15:
            eq_curve[t:] = 0.01
            break
        if t % rebal_h != 0:
            continue
        p_t = t - 1
        scores, vols = {}, {}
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
            sc = (
                0.20 * math.tanh(r7 / (av * math.sqrt(7 / 365)))
                + 0.30 * math.tanh(r14 / (av * math.sqrt(14 / 365)))
                + 0.30 * math.tanh(r30 / (av * math.sqrt(30 / 365)))
                + 0.20 * math.tanh(r60 / (av * math.sqrt(60 / 365)))
            )
            if use_funding_guard:
                apr = float(ps["apr_168"][p_t])
                if (sc > 0 and apr > 50.0) or (sc < 0 and apr < -50.0):
                    sc *= 0.4  # de-weight overcrowded funding
            scores[s] = sc
            vols[s] = av
        if not scores:
            continue
        active = list(scores.keys())
        if top_k_only > 0:
            active = sorted(active, key=lambda x: abs(scores[x]), reverse=True)[:top_k_only]
        raw_w = {s: (scores[s] / vols[s] if (s in active and abs(scores[s]) >= score_floor) else 0.0) for s in syms}
        tot = sum(abs(v) for v in raw_w.values())
        if tot > max_lev:
            tgt_w = {s: raw_w[s] / tot * max_lev for s in syms}
        elif tot > 0:
            scale = min(max_lev / tot, 1.5)
            tgt_w = {s: raw_w[s] * scale for s in syms}
        else:
            tgt_w = {s: 0.0 for s in syms}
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
            if abs(pos_qty[s]) > 1e-12 and (abs(new_q) < 1e-12 or np.sign(new_q) != np.sign(pos_qty[s])):
                pnl = pos_qty[s] * (px - entry_px[s])
                trades.append({
                    "sym": s, "entry_ts": entry_ts[s], "exit_ts": int(common[t]),
                    "side": 1 if pos_qty[s] > 0 else -1, "pnl_usd": pnl,
                    "r_mult": pnl / max(abs(pos_qty[s] * entry_px[s]) * 0.05, 1e-9),
                })
                entry_px[s] = px if abs(new_q) > 1e-12 else 0.0
                entry_ts[s] = int(common[t])
            elif abs(pos_qty[s]) < 1e-12 and abs(new_q) > 1e-12:
                entry_px[s] = px
                entry_ts[s] = int(common[t])
            pos_qty[s] = new_q
    return eq_curve[start_idx:], trades


def sim_turtle_eq(common, panel, syms, **kw) -> tuple[np.ndarray, list[dict]]:
    # Small wrapper returning hourly equity by reusing same logic minimally
    T = len(common)
    start_idx = int(kw.get("start_idx", 1440))
    max_lev = float(kw.get("max_lev", 1.0))
    fee_side_bps = float(kw.get("fee_side_bps", TAKER_SIDE_BPS))
    partial_frac = float(kw.get("partial_frac", 0.0))
    partial_r = float(kw.get("partial_r", 1.2))
    be_after = bool(kw.get("be_after_partial", False))
    eq = 10.0
    eq_curve = np.full(T, eq, dtype=float)
    state: dict[str, dict | None] = {s: None for s in syms}
    trades: list[dict] = []
    slot_cap = max_lev / len(syms)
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
            if sl_hit:
                fp_px = min(o, p["sl"]) if side == 1 else max(o, p["sl"])
                fee = p["qty"] * fp_px * (fee_side_bps / 10_000.0)
                gross = side * (fp_px - p["entry"]) * p["qty"]
                eq += gross - fee
                tot = p["real"] + gross - fee + p["fund_pnl"] - p["fee_open"]
                trades.append({
                    "sym": s, "entry_ts": p["entry_ts"], "exit_ts": int(common[t]),
                    "side": side, "pnl_usd": tot, "r_mult": tot / max(p["init_qty"] * p["rdist"], 1e-9),
                })
                state[s] = None
                continue
            if partial_frac > 0 and not p["pdone"]:
                tp_px = p["entry"] + side * p["rdist"] * partial_r
                if (h >= tp_px) if side == 1 else (l <= tp_px):
                    sq = p["qty"] * partial_frac
                    fee = sq * tp_px * (2.0 / 10_000.0)
                    gross = side * (tp_px - p["entry"]) * sq
                    eq += gross - fee
                    p["real"] += gross - fee
                    p["qty"] -= sq
                    p["pdone"] = True
                    if be_after:
                        be_px = p["entry"] * (1.0 + side * (fee_side_bps * 2.2 / 10_000.0))
                        if (side == 1 and be_px > p["sl"]) or (side == -1 and be_px < p["sl"]):
                            p["sl"] = be_px
            tv = ps["ll20"][t] if side == 1 else ps["hh20"][t]
            if np.isfinite(tv):
                if side == 1 and tv > p["sl"]:
                    p["sl"] = float(tv)
                elif side == -1 and tv < p["sl"]:
                    p["sl"] = float(tv)
            gross_open += p["qty"] * c
            unreal += side * p["qty"] * (c - p["entry"])
        mtm = eq + unreal
        eq_curve[t] = max(0.01, mtm)
        if t < 1:
            continue
        p_t = t - 1
        for s in syms:
            if state[s] is not None:
                continue
            ps = panel[s]
            if not (ps["valid"][t] and ps["valid"][p_t]):
                continue
            c0, a0 = ps["c"][p_t], ps["a72"][p_t]
            hh, ll = ps["hh55"][p_t], ps["ll55"][p_t]
            if not (np.isfinite(c0) and np.isfinite(a0) and np.isfinite(hh) and a0 > 0):
                continue
            side = 1 if c0 > hh else (-1 if c0 < ll else 0)
            if side == 0:
                continue
            avail = max(0.0, mtm * max_lev - gross_open)
            notional = min(mtm * slot_cap, avail)
            if notional < 0.05:
                continue
            epx = ps["o"][t]
            rdist = max(2.0 * a0, epx * 0.006)
            qty = notional / epx
            fo = notional * (fee_side_bps / 10_000.0)
            eq -= fo
            state[s] = {
                "side": side, "entry": epx, "qty": qty, "init_qty": qty, "rdist": rdist,
                "sl": epx - side * rdist, "entry_ts": int(common[t]), "fee_open": fo,
                "real": 0.0, "fund_pnl": 0.0, "pdone": False,
            }
            gross_open += notional
    return eq_curve[start_idx:], trades


def _blend_stats(name: str, w1: float, e1: np.ndarray, t1: list[dict], e2: np.ndarray, t2: list[dict], ts: np.ndarray, lev: float) -> dict[str, Any]:
    # Hourly rebalanced sleeve blend
    r1 = np.diff(e1, prepend=e1[0]) / np.maximum(np.concatenate([[e1[0]], e1[:-1]]), 1e-9)
    r2 = np.diff(e2, prepend=e2[0]) / np.maximum(np.concatenate([[e2[0]], e2[:-1]]), 1e-9)
    rb = w1 * r1 + (1.0 - w1) * r2
    eb = 10.0 * np.cumprod(1.0 + rb)
    tr = t1 + t2
    return {
        "name": name,
        "max_lev": lev,
        "hit_100_utc": _hit_100_date(eb, ts),
        "is_2021_2024": _metrics(eb, ts, tr, int(ts[0]), IS_END_MS),
        "oos_2025_2026": _metrics(eb, ts, tr, OOS_START_MS, None),
        "ex2021_2022_2026": _metrics(eb, ts, tr, EX2021_START_MS, None),
        "full_6y": _metrics(eb, ts, tr, int(ts[0]), None),
    }


def main() -> None:
    t0 = time.time()
    data = load_all()
    c4, p4 = align_panel(data, CORE4)
    c9, p9 = align_panel(data, BASKET9)
    ts4, ts9 = c4[1440:], c9[1440:]

    runs = []
    # Standalone Core-4 & Basket-9 TSMOM (1x, 1.5x, 20bp stress, funding guard)
    c4_tsmom_1x, c4_tt = sim_tsmom_equity_series(c4, p4, CORE4, max_lev=1.0, top_k_only=2)
    c4_tsmom_4_1x, c4_tt4 = sim_tsmom_equity_series(c4, p4, CORE4, max_lev=1.0, top_k_only=0)
    b9_tsmom_4_1x, b9_tt4 = sim_tsmom_equity_series(c9, p9, BASKET9, max_lev=1.0, top_k_only=4)
    b9_tsmom_4_15x, b9_tt4_15 = sim_tsmom_equity_series(c9, p9, BASKET9, max_lev=1.5, top_k_only=4)
    b9_tsmom_4_fg, b9_tt4_fg = sim_tsmom_equity_series(c9, p9, BASKET9, max_lev=1.0, top_k_only=4, use_funding_guard=True)
    b9_tsmom_4_20bp, b9_tt4_20 = sim_tsmom_equity_series(c9, p9, BASKET9, max_lev=1.0, top_k_only=4, fee_side_bps=10.0)
    b9_tsmom_3_1x, b9_tt3 = sim_tsmom_equity_series(c9, p9, BASKET9, max_lev=1.0, top_k_only=3)
    b9_tsmom_5_1x, b9_tt5 = sim_tsmom_equity_series(c9, p9, BASKET9, max_lev=1.0, top_k_only=5)
    # Standalone Turtle 55/20
    c4_t55_1x, c4_tr55 = sim_turtle_eq(c4, p4, CORE4, max_lev=1.0)
    b9_t55_1x, b9_tr55 = sim_turtle_eq(c9, p9, BASKET9, max_lev=1.0)
    b9_t55_hyb, b9_tr55_h = sim_turtle_eq(c9, p9, BASKET9, max_lev=1.0, partial_frac=0.35, partial_r=1.2, be_after_partial=True)

    for nm, eq, tr, ts, lv in [
        ("C4_TSMOM_Top2_1x", c4_tsmom_1x, c4_tt, ts4, 1.0),
        ("C4_TSMOM_All4_1x", c4_tsmom_4_1x, c4_tt4, ts4, 1.0),
        ("B9_TSMOM_Top3_1x", b9_tsmom_3_1x, b9_tt3, ts9, 1.0),
        ("B9_TSMOM_Top4_1x", b9_tsmom_4_1x, b9_tt4, ts9, 1.0),
        ("B9_TSMOM_Top4_1.5x", b9_tsmom_4_15x, b9_tt4_15, ts9, 1.5),
        ("B9_TSMOM_Top4_FundGuard_1x", b9_tsmom_4_fg, b9_tt4_fg, ts9, 1.0),
        ("B9_TSMOM_Top4_20bpStress_1x", b9_tsmom_4_20bp, b9_tt4_20, ts9, 1.0),
        ("B9_TSMOM_Top5_1x", b9_tsmom_5_1x, b9_tt5, ts9, 1.0),
        ("C4_T55_20_1x", c4_t55_1x, c4_tr55, ts4, 1.0),
        ("B9_T55_20_1x", b9_t55_1x, b9_tr55, ts9, 1.0),
        ("B9_T55_20_HybBE_1x", b9_t55_hyb, b9_tr55_h, ts9, 1.0),
    ]:
        runs.append({
            "name": nm, "max_lev": lv, "hit_100_utc": _hit_100_date(eq, ts),
            "is_2021_2024": _metrics(eq, ts, tr, int(ts[0]), IS_END_MS),
            "oos_2025_2026": _metrics(eq, ts, tr, OOS_START_MS, None),
            "ex2021_2022_2026": _metrics(eq, ts, tr, EX2021_START_MS, None),
            "full_6y": _metrics(eq, ts, tr, int(ts[0]), None),
        })

    # Institutional Grand Blends (1.0x unleveraged!)
    runs.append(_blend_stats("C4_Blend_60TSMOM_40T55_1x", 0.60, c4_tsmom_1x, c4_tt, c4_t55_1x, c4_tr55, ts4, 1.0))
    runs.append(_blend_stats("B9_Blend_60TSMOM4_40T55_1x", 0.60, b9_tsmom_4_1x, b9_tt4, b9_t55_1x, b9_tr55, ts9, 1.0))
    runs.append(_blend_stats("B9_Blend_50TSMOM4_50T55_1x", 0.50, b9_tsmom_4_1x, b9_tt4, b9_t55_1x, b9_tr55, ts9, 1.0))
    runs.append(_blend_stats("B9_Blend_60TSMOM4FG_40T55H_1x", 0.60, b9_tsmom_4_fg, b9_tt4_fg, b9_t55_hyb, b9_tr55_h, ts9, 1.0))
    runs.append(_blend_stats("B9_Blend_70TSMOM4_30T55_1x", 0.70, b9_tsmom_4_1x, b9_tt4, b9_t55_1x, b9_tr55, ts9, 1.0))

    print(f"\n{'NAME':30s} | {'IS Eq':>7s} {'WR':>5s} {'PF':>4s} {'DD':>6s} | {'OOS Eq':>7s} {'WR':>5s} {'PF':>4s} {'DD':>6s} | {'ex21 Eq':>7s} | {'6Y Eq':>7s} {'WR':>5s} {'PF':>4s} {'Sh':>4s} {'DD':>6s} {'$100':>10s}")
    print("-" * 142)
    for r in runs:
        i, o, x, f = r["is_2021_2024"], r["oos_2025_2026"], r["ex2021_2022_2026"], r["full_6y"]
        print(
            f"{r['name']:30s} | ${i['final_eq']:6.2f} {i['wr']:4.1f}% {i['pf']:4.2f} {i['mdd_pct']:5.1f}% | "
            f"${o['final_eq']:6.2f} {o['wr']:4.1f}% {o['pf']:4.2f} {o['mdd_pct']:5.1f}% | "
            f"${x['final_eq']:6.2f} | ${f['final_eq']:6.2f} {f['wr']:4.1f}% {f['pf']:4.2f} {f['sharpe']:4.2f} {f['mdd_pct']:5.1f}% {str(r['hit_100_utc'] or '-'):>10s}"
        )
        print(f"    by_year: {f['by_year']}")
    OUT_JSON.write_text(json.dumps({"generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "elapsed_s": round(time.time() - t0, 1), "results": runs}, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
