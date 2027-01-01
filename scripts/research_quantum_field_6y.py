#!/usr/bin/env python3
"""Honest 6Y causal backtest for the unified Quantum Field (`QFIELD_Superposition_v1`).

Uses exact `cash + unreal` MTM equity, 1.0x gross cap, next-bar open fills,
SL-first gap-slipped exits, exact 8h historical funding (`market='futures_um'`),
per-asset RT fees (`app/cost_gate._venue_fee_bps`), and publication-lagged
DefiLlama stablecoin + FRED DXY/VIX series from `macro.db`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cost_gate import _venue_fee_bps
from app.macro_data import MACRO_DB, load_causal_series
from app.quantum_field import compute_superposition_state
from scripts.research_15coin_macro_6y import (
    BASKET9,
    BASKET15,
    BASKET_DB,
    CORE4,
    LAKE_DB,
    _equity_metrics,
    _load_coin,
    _lookup_causal,
    _macro_daily_chg_map,
)

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "research_quantum_field_6y.json"
PRIOR_TRIALS = 82


def _sim_qfield(
    data: dict[str, dict[str, np.ndarray]],
    symbols: tuple[str, ...],
    t_grid: np.ndarray,
    idx_maps: dict[str, np.ndarray],
    sc_30: tuple[list[int], list[float]],
    dxy_30: tuple[list[int], list[float]],
    vix_raw: tuple[list[int], list[float]],
    *,
    rr: float = 2.0,
    min_prob: float = 0.52,
    min_interf: float = 0.15,
    risk_pct: float = 0.02,
    n_trials: int = 86,
) -> dict[str, Any]:
    n_t = len(t_grid)
    feats: dict[str, dict[str, np.ndarray]] = {}
    for s in symbols:
        d = data[s]
        c, h, lo, v, tb, fn = d["c"], d["h"], d["l"], d["v"], d["tb"], d["fund"]
        n = len(c)
        pc = np.roll(c, 1)
        pc[0] = c[0]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
        atr = np.full(n, np.nan)
        cs_tr = np.concatenate(([0.0], np.cumsum(np.nan_to_num(tr, nan=0.0))))
        if n > 72:
            atr[72:] = (cs_tr[73:] - cs_tr[1:-72]) / 72.0
        ker = np.zeros(n)
        ac = np.abs(np.diff(c, prepend=c[0]))
        cs_ac = np.concatenate(([0.0], np.cumsum(np.nan_to_num(ac, nan=0.0))))
        if n > 72:
            ker[72:] = np.divide(np.abs(c[72:] - c[:-72]), cs_ac[73:] - cs_ac[1:-72], out=np.zeros(n - 72), where=(cs_ac[73:] - cs_ac[1:-72]) > 1e-12)
        dh = np.full(n, np.nan)
        dl = np.full(n, np.nan)
        for i in range(480, n):
            dh[i] = np.max(h[i - 480:i])
            dl[i] = np.min(lo[i - 480:i])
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
            sd = np.sqrt(np.maximum(0.0, m2 - mu * mu))
            ofz[720:] = np.divide(of24[720:] - mu, sd, out=np.zeros(n - 720), where=sd > 1e-6)
        # 30d rolling funding Z-score (strictly causal)
        cs_f = np.concatenate(([0.0], np.cumsum(fn)))
        cs_f2 = np.concatenate(([0.0], np.cumsum(fn * fn)))
        fz = np.zeros(n)
        if n > 720:
            fmu = (cs_f[720:-1] - cs_f[:-721]) / 720.0
            fm2 = (cs_f2[720:-1] - cs_f2[:-721]) / 720.0
            fsd = np.sqrt(np.maximum(0.0, fm2 - fmu * fmu))
            fz[720:] = np.divide(fn[720:] - fmu, fsd, out=np.zeros(n - 720), where=fsd > 1e-7)
        feats[s] = {"atr": atr, "ker": ker, "dh": dh, "dl": dl, "ofz": ofz, "fz": fz}

    pos: dict[str, dict[str, float]] = {}
    cash = 10.0
    eq = np.full(n_t, 10.0, dtype=np.float64)
    wins = losses = 0
    gp = gl = 0.0
    max_open = 4

    for i in range(725, n_t - 1):
        to_close = []
        for s, p in pos.items():
            ix = int(idx_maps[s][i])
            if ix < 0:
                continue
            d = data[s]
            op, hi, lo, cl, fn = float(d["o"][ix]), float(d["h"][ix]), float(d["l"][ix]), float(d["c"][ix]), float(d["fund"][ix])
            side = p["side"]
            p["fund_acc"] += side * fn
            sl_hit = (lo <= p["sl"]) if side > 0 else (hi >= p["sl"])
            tp_hit = (hi >= p["tp"]) if side > 0 else (lo <= p["tp"])
            exit_px = None
            if sl_hit:
                exit_px = min(op, p["sl"]) if side > 0 else max(op, p["sl"])
            elif tp_hit:
                exit_px = p["tp"]
            elif i - int(p["open_i"]) >= 24 * 14:
                exit_px = cl
            if exit_px is not None:
                net_ret = side * (exit_px / p["entry"] - 1.0) - float(_venue_fee_bps(s.replace("USDT", ""))) * 1e-4 - p["fund_acc"]
                cash += p["notional"] * net_ret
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
        unreal_now = sum(
            p["notional"] * (p["side"] * (float(data[s]["c"][int(idx_maps[s][i - 1])]) / p["entry"] - 1.0) - p["fund_acc"])
            for s, p in pos.items() if int(idx_maps[s][i - 1]) >= 0
        )
        cur_eq = max(0.01, cash + unreal_now)

        # Evaluate superposition collapse every 4 hours (reduces noise churn)
        if len(pos) < max_open and (i % 4 == 0):
            bar_close_ms = int(t_grid[i - 1]) + 3_600_000
            sc_v = _lookup_causal(*sc_30, bar_close_ms)
            dxy_v = _lookup_causal(*dxy_30, bar_close_ms)
            vix_v = _lookup_causal(*vix_raw, bar_close_ms)
            macro_liq = 0.0
            if sc_v is not None:
                macro_liq += max(-1.0, min(1.0, sc_v / 3.0))
            if dxy_v is not None:
                macro_liq -= 0.5 * max(-1.0, min(1.0, dxy_v / 3.0))
            if vix_v is not None and vix_v >= 25.0:
                macro_liq -= 0.35

            used = sum(p["notional"] for p in pos.values())
            for s in symbols:
                if s in pos or len(pos) >= max_open:
                    continue
                ix = int(idx_maps[s][i])
                pi = int(idx_maps[s][i - 1])
                if ix < 0 or pi < 720:
                    continue
                f = feats[s]
                c_p = float(data[s]["c"][pi])
                atr_v = float(f["atr"][pi])
                dh_v, dl_v = float(f["dh"][pi]), float(f["dl"][pi])
                if not (math.isfinite(atr_v) and atr_v > 0 and math.isfinite(dh_v)):
                    continue
                ker_v = float(f["ker"][pi])
                if ker_v < 0.28:
                    continue
                donch_pos = max(-1.5, min(1.5, 2.0 * (c_p - dl_v) / max(1e-12, dh_v - dl_v) - 1.0))
                ret7 = c_p / max(1e-12, float(data[s]["c"][pi - 168])) - 1.0
                trend_score = 0.60 * donch_pos + 0.40 * math.tanh(ret7 * 8.0)
                st = compute_superposition_state(
                    trend_score=trend_score,
                    of_z=float(f["ofz"][pi]),
                    funding_z=float(f["fz"][pi]),
                    ker72=ker_v,
                    macro_liq_score=macro_liq,
                )
                dom_p = st["p_bull"] if st["side"] > 0 else st["p_bear"]
                if st["side"] == 0 or st["interference"] < min_interf or dom_p < min_prob:
                    continue
                entry = float(data[s]["o"][ix])
                if entry <= 0:
                    continue
                sl_dist = max(3.5 * atr_v, entry * 0.02)
                avail = max(0.0, cur_eq - used)
                notional = min(avail, cur_eq * 0.25, (cur_eq * risk_pct) / max(0.005, sl_dist / entry))
                if notional < cur_eq * 0.02:
                    continue
                side = float(st["side"])
                pos[s] = {"side": side, "entry": entry, "sl": entry - side * sl_dist, "tp": entry + side * rr * sl_dist, "notional": notional, "open_i": float(i), "fund_acc": 0.0}
                used += notional

        unreal = sum(
            p["notional"] * (p["side"] * (float(data[s]["c"][int(idx_maps[s][i])]) / p["entry"] - 1.0) - p["fund_acc"])
            for s, p in pos.items() if int(idx_maps[s][i]) >= 0
        )
        eq[i] = max(0.01, cash + unreal)

    eq[-1] = eq[-2]
    m = _equity_metrics(t_grid, eq, n_trials=n_trials)
    n_tr = wins + losses
    m["n_trades"] = n_tr
    m["wr_pct"] = round((wins / n_tr * 100.0) if n_tr else 0.0, 1)
    m["pf"] = round((gp / gl) if gl > 1e-12 else 0.0, 2)
    m["net_6y_pct"] = round((m["eq_10_full"] / 10.0 - 1.0) * 100.0, 1)
    return m


def main() -> int:
    print("Loading 15 coins + lagged macro for QFIELD_Superposition_v1...")
    data = {s: _load_coin(LAKE_DB, s) for s in CORE4}
    for s in BASKET15[4:]:
        data[s] = _load_coin(BASKET_DB, s)
    t_grid = (data["BTCUSDT"]["t"] // 3_600_000) * 3_600_000
    idx_maps = {}
    for s, d in data.items():
        mp = {int(ts): i for i, ts in enumerate((d["t"] // 3_600_000) * 3_600_000)}
        idx_maps[s] = np.array([mp.get(int(ts), -1) for ts in t_grid], dtype=np.int64)
    sc_30 = _macro_daily_chg_map("stablecoin_mcap_usd", 30, lag_days=1)
    dxy_30 = _macro_daily_chg_map("dxy_broad", 30, lag_days=2)
    vix_raw = load_causal_series("vix", MACRO_DB, lag_days_override=1)

    n_tot = PRIOR_TRIALS + 4
    specs = [
        ("QFIELD_9c_2to1_P70", BASKET9, 2.0, 0.70, 0.30),
        ("QFIELD_9c_2to1_P80", BASKET9, 2.0, 0.80, 0.35),
        ("QFIELD_15c_2to1_P75", BASKET15, 2.0, 0.75, 0.30),
        ("QFIELD_9c_1to1_P75", BASKET9, 1.0, 0.75, 0.30),
    ]
    res = {}
    for name, syms, rr, mp, mi in specs:
        m = _sim_qfield(data, syms, t_grid, idx_maps, sc_30, dxy_30, vix_raw, rr=rr, min_prob=mp, min_interf=mi, n_trials=n_tot)
        res[name] = m
        print(
            f"  {name:22s} | n={m['n_trades']:3d} WR:{m['wr_pct']:4.1f}% PF:{m['pf']:4.2f} "
            f"| $10->{m['eq_10_full']:5.2f} ({m['net_6y_pct']:+5.1f}%) | OOS:{m['oos_ret_pct']:+5.1f}% "
            f"| Sh:{m['sharpe_full']:4.2f} (OOS {m['sharpe_oos']:4.2f}) | MDD:{m['mdd_pct']:6.1f}% | DSR:{m['dsr_full']:.3f} | {m['green_yrs']}"
        )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "n_trials_total": n_tot,
        "status_badge": "EXPERIMENTAL (FORWARD-TEST)",
        "results": res,
    }, indent=2))
    print(f"Saved: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
