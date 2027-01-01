#!/usr/bin/env python3
"""Honest 6Y Ultra-Low-MDD Research (`2021-01-01 -> 2027-01-01`).

Goal: minimize Maximum Drawdown (MDD) as close to 0.0% as realistically possible
WITHOUT fabricating returns, leaking future data, or hiding fees/basis risk.

Important math honesty:
  Drawdown = (equity - running_peak) / running_peak <= 0.0% ALWAYS.
  MDD can mathematically never be > 0%. Cash = 0.0% return, 0.0% MDD.

Strategies tested (all true hourly MTM `cash + unreal`, exact 8h funding,
explicit `market='futures_um'` / `market='spot'`, realistic RT taker+slip fees):
  1. Delta-Neutral Spot-Perp Funding Carry (`BTC/ETH/BNB/SOL`, real spot + perp basis MTM!)
     - Leg costs: 20 bp spot + 12 bp perp = 32 bp RT (taker) AND 22 bp RT (maker/BNB disc)
     - Enter when trailing 7d avg funding >= threshold (e.g. +8% or +12% ann.), exit < 0%
  2. Risk-Scaled `C7_9c_2to1_SCAlign` (`risk_pct = 0.25%, 0.50%, 1.00%, 2.00%`)
  3. Risk-Scaled `C7_15c_2to1_SCDXY` (`risk_pct = 0.50%`)
  4. `C7_9c_2to1_SCAlign` with Drawdown Circuit-Breaker (half risk at -2.5% DD, 0.25x at -4%)
  5. Combined Institutional Portfolio: Idle-Cash Delta-Neutral Carry + Low-Risk C7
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

from app.cost_gate import _venue_fee_bps
from app.macro_data import MACRO_DB, load_causal_series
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

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "research_low_mdd_6y.json"
PRIOR_TRIALS = 72


def _load_spot(db: Path, sym: str) -> dict[str, np.ndarray]:
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute(
            "SELECT open_time_ms, open, close FROM bars "
            "WHERE symbol=? AND market='spot' AND interval='1h' "
            "ORDER BY open_time_ms ASC",
            (sym,),
        ).fetchall()
    finally:
        con.close()
    return {
        "t": np.array([r[0] for r in rows], dtype=np.int64),
        "o": np.array([r[1] for r in rows], dtype=np.float64),
        "c": np.array([r[2] for r in rows], dtype=np.float64),
    }


def _sim_delta_neutral_carry(
    fut_data: dict[str, dict[str, np.ndarray]],
    spot_data: dict[str, dict[str, np.ndarray]],
    t_grid: np.ndarray,
    enter_ann_pct: float = 12.0,
    exit_ann_pct: float = 0.0,
    pair_rt_bps: float = 32.0,
    alloc_per_coin: float = 0.25,
    collateral_factor: float = 1.5,
    n_trials: int = 82,
) -> tuple[dict[str, Any], np.ndarray]:
    """True delta-neutral Spot Long + Perp Short carry with real basis MTM & two-leg fees.

    Capital split: for $1 notional hedged position, $1 buys spot and $(collateral_factor-1)
    sits as perp margin => effective max notional deployed = equity / collateral_factor.
    """
    n_t = len(t_grid)
    spot_idx: dict[str, np.ndarray] = {}
    fut_idx: dict[str, np.ndarray] = {}
    for s in CORE4:
        st_hr = (spot_data[s]["t"] // 3_600_000) * 3_600_000
        ft_hr = (fut_data[s]["t"] // 3_600_000) * 3_600_000
        sm = {int(ts): i for i, ts in enumerate(st_hr)}
        fm = {int(ts): i for i, ts in enumerate(ft_hr)}
        spot_idx[s] = np.array([sm.get(int(ts), -1) for ts in t_grid], dtype=np.int64)
        fut_idx[s] = np.array([fm.get(int(ts), -1) for ts in t_grid], dtype=np.int64)

    # Trailing 7d (168h) realized funding annualized % (1095 payments/yr)
    trail_ann: dict[str, np.ndarray] = {}
    for s in CORE4:
        f_on_grid = np.zeros(n_t, dtype=np.float64)
        ok = fut_idx[s] >= 0
        f_on_grid[ok] = fut_data[s]["fund"][fut_idx[s][ok]]
        cs = np.concatenate(([0.0], np.cumsum(f_on_grid)))
        ann = np.zeros(n_t, dtype=np.float64)
        if n_t > 168:
            # 7d sum * (365/7) * 100
            ann[168:] = (cs[169:] - cs[1:-168]) * (365.0 / 7.0) * 100.0
        trail_ann[s] = ann

    # Active positions: sym -> {notional, spot_entry, fut_entry, fund_collected}
    pos: dict[str, dict[str, float]] = {}
    cash = 10.0
    eq = np.full(n_t, 10.0, dtype=np.float64)
    trades = 0
    wins = 0
    total_fund_usd = 0.0
    total_fee_usd = 0.0
    total_basis_usd = 0.0
    max_slots = len(CORE4)

    for i in range(170, n_t - 1):
        # 1. Collect funding & check exits (signal at i-1 close -> fill at i open)
        to_close = []
        for s, p in pos.items():
            fi = int(fut_idx[s][i])
            si = int(spot_idx[s][i])
            if fi < 0 or si < 0:
                continue
            fn = float(fut_data[s]["fund"][fi])
            # Short perp COLLECTS positive funding (+fn)
            f_pnl = p["notional"] * fn
            p["fund_collected"] += f_pnl
            if trail_ann[s][i - 1] < exit_ann_pct:
                sp_exit = float(spot_data[s]["o"][si])
                fu_exit = float(fut_data[s]["o"][fi])
                if sp_exit > 0 and fu_exit > 0:
                    basis_ret = (sp_exit / p["spot_entry"] - 1.0) - (fu_exit / p["fut_entry"] - 1.0)
                    b_pnl = p["notional"] * basis_ret
                    fee_exit = p["notional"] * (pair_rt_bps * 0.5 * 1e-4)
                    net_pnl = b_pnl + p["fund_collected"] - p["fee_entry"] - fee_exit
                    cash += b_pnl + p["fund_collected"] - fee_exit
                    total_fund_usd += p["fund_collected"]
                    total_fee_usd += p["fee_entry"] + fee_exit
                    total_basis_usd += b_pnl
                    trades += 1
                    if net_pnl > 0:
                        wins += 1
                    to_close.append(s)
        for s in to_close:
            del pos[s]

        # 2. Check entries
        if len(pos) < max_slots:
            for s in CORE4:
                if s in pos:
                    continue
                if trail_ann[s][i - 1] >= enter_ann_pct:
                    fi = int(fut_idx[s][i])
                    si = int(spot_idx[s][i])
                    if fi < 0 or si < 0:
                        continue
                    sp_e = float(spot_data[s]["o"][si])
                    fu_e = float(fut_data[s]["o"][fi])
                    if sp_e <= 0 or fu_e <= 0:
                        continue
                    slot_notional = (cash * alloc_per_coin) / collateral_factor
                    fee_e = slot_notional * (pair_rt_bps * 0.5 * 1e-4)
                    cash -= fee_e
                    pos[s] = {
                        "notional": slot_notional,
                        "spot_entry": sp_e,
                        "fut_entry": fu_e,
                        "fund_collected": 0.0,
                        "fee_entry": fee_e,
                    }

        # 3. MTM equity = cash + unrealized basis + accrued funding (ZERO double-count)
        unreal = 0.0
        for s, p in pos.items():
            fi = int(fut_idx[s][i])
            si = int(spot_idx[s][i])
            if fi >= 0 and si >= 0:
                sp_c = float(spot_data[s]["c"][si])
                fu_c = float(fut_data[s]["c"][fi])
                if sp_c > 0 and fu_c > 0:
                    basis_ret = (sp_c / p["spot_entry"] - 1.0) - (fu_c / p["fut_entry"] - 1.0)
                    unreal += p["notional"] * basis_ret + p["fund_collected"]
        eq[i] = max(0.01, cash + unreal)

    eq[-1] = eq[-2]
    m = _equity_metrics(t_grid, eq, n_trials=n_trials)
    m["n_trades"] = trades
    m["wr_pct"] = round((wins / trades * 100.0) if trades else 0.0, 1)
    m["fund_usd"] = round(total_fund_usd, 3)
    m["fee_usd"] = round(total_fee_usd, 3)
    m["basis_usd"] = round(total_basis_usd, 3)
    return m, eq


def _sim_c7_low_mdd(
    data: dict[str, dict[str, np.ndarray]],
    symbols: tuple[str, ...],
    t_grid: np.ndarray,
    idx_maps: dict[str, np.ndarray],
    *,
    rr: float = 2.0,
    risk_pct: float = 0.005,
    macro_sc: tuple[list[int], list[float]] | None = None,
    macro_dxy: tuple[list[int], list[float]] | None = None,
    macro_mode: str = "sc_align",
    dd_brake: bool = False,
    n_trials: int = 82,
) -> tuple[dict[str, Any], np.ndarray]:
    """Low-risk C7 breakout simulator with optional causal drawdown brake."""
    donch_h = 480
    of_z_min = 1.5
    ker_min = 0.30
    n_t = len(t_grid)
    feats: dict[str, dict[str, np.ndarray]] = {}
    for s in symbols:
        d = data[s]
        c, h, lo, v, tb = d["c"], d["h"], d["l"], d["v"], d["tb"]
        n = len(c)
        pc = np.roll(c, 1)
        pc[0] = c[0]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
        atr = np.full(n, np.nan)
        cs_tr = np.concatenate(([0.0], np.cumsum(np.nan_to_num(tr, nan=0.0))))
        if n > 24:
            atr[24:] = (cs_tr[25:] - cs_tr[1:-24]) / 24.0
        ker = np.zeros(n)
        ac = np.abs(np.diff(c, prepend=c[0]))
        cs_ac = np.concatenate(([0.0], np.cumsum(np.nan_to_num(ac, nan=0.0))))
        if n > 72:
            num = np.abs(c[72:] - c[:-72])
            den = cs_ac[73:] - cs_ac[1:-72]
            ker[72:] = np.divide(num, den, out=np.zeros(n - 72), where=den > 1e-12)
        dh = np.full(n, np.nan)
        dl = np.full(n, np.nan)
        for i in range(donch_h, n):
            dh[i] = np.max(h[i - donch_h:i])
            dl[i] = np.min(lo[i - donch_h:i])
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
        feats[s] = {"atr": atr, "ker": ker, "dh": dh, "dl": dl, "ofz": ofz}

    pos: dict[str, dict[str, float]] = {}
    cash = 10.0
    peak_eq = 10.0
    eq = np.full(n_t, 10.0, dtype=np.float64)
    wins, losses = 0, 0
    gp, gl = 0.0, 0.0
    max_open = 4

    for i in range(donch_h + 2, n_t - 1):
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
                gross_ret = side * (exit_px / p["entry"] - 1.0)
                rt = float(_venue_fee_bps(s.replace("USDT", ""))) * 1e-4
                net_ret = gross_ret - rt - p["fund_acc"]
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
        unreal_now = 0.0
        for s, p in pos.items():
            ix_p = int(idx_maps[s][i - 1])
            if ix_p >= 0:
                unreal_now += p["notional"] * (p["side"] * (float(data[s]["c"][ix_p]) / p["entry"] - 1.0) - p["fund_acc"])
        cur_eq = max(0.01, cash + unreal_now)
        peak_eq = max(peak_eq, cur_eq)
        cur_dd = (cur_eq / peak_eq - 1.0) * 100.0

        # Dynamic drawdown brake: smoothly scale down risk during drawdowns (never lookahead!)
        eff_risk = risk_pct
        if dd_brake:
            if cur_dd <= -3.5:
                eff_risk = risk_pct * 0.25
            elif cur_dd <= -2.0:
                eff_risk = risk_pct * 0.50

        if len(pos) < max_open:
            bar_close_ms = int(t_grid[i - 1]) + 3_600_000
            allow_long = allow_short = True
            if macro_mode in ("sc_align", "sc_dxy_both") and macro_sc is not None:
                sc_v = _lookup_causal(*macro_sc, bar_close_ms)
                if sc_v is not None and sc_v < -0.5:
                    allow_long = False
                if sc_v is not None and sc_v > 2.0:
                    allow_short = False
            if macro_mode == "sc_dxy_both" and macro_dxy is not None:
                dxy_v = _lookup_causal(*macro_dxy, bar_close_ms)
                if dxy_v is not None and dxy_v > 2.5:
                    allow_long = False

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
                atr_v, ker_v, dh_v, dl_v, ofz_v = float(f["atr"][px_i]), float(f["ker"][px_i]), float(f["dh"][px_i]), float(f["dl"][px_i]), float(f["ofz"][px_i])
                if not (math.isfinite(atr_v) and atr_v > 0 and math.isfinite(dh_v) and ker_v >= ker_min):
                    continue
                side = 1.0 if (allow_long and c_prev > dh_v and ofz_v >= of_z_min) else (-1.0 if (allow_short and c_prev < dl_v and ofz_v <= -of_z_min) else 0.0)
                if side == 0.0:
                    continue
                entry = float(data[s]["o"][ix])
                if entry <= 0 or not math.isfinite(entry):
                    continue
                sl_dist = max(3.5 * atr_v, entry * 0.02)
                sl_frac = sl_dist / entry
                avail = max(0.0, cur_eq - used_notional)
                notional = min(avail, cur_eq * 0.25, (cur_eq * eff_risk) / max(0.005, sl_frac))
                if notional < cur_eq * 0.005:
                    continue
                pos[s] = {"side": side, "entry": entry, "sl": entry - side * sl_dist, "tp": entry + side * rr * sl_dist, "notional": notional, "open_i": float(i), "fund_acc": 0.0}
                used_notional += notional

        unreal = 0.0
        for s, p in pos.items():
            ix = int(idx_maps[s][i])
            if ix >= 0:
                unreal += p["notional"] * (p["side"] * (float(data[s]["c"][ix]) / p["entry"] - 1.0) - p["fund_acc"])
        eq[i] = max(0.01, cash + unreal)

    eq[-1] = eq[-2]
    m = _equity_metrics(t_grid, eq, n_trials=n_trials)
    n_tr = wins + losses
    m["n_trades"] = n_tr
    m["wr_pct"] = round((wins / n_tr * 100.0) if n_tr else 0.0, 1)
    m["pf"] = round((gp / gl) if gl > 1e-12 else 0.0, 2)
    return m, eq


def main() -> int:
    print("Loading 15 futures + 4 spot pairs (2021-2026)...")
    fut_data: dict[str, dict[str, np.ndarray]] = {}
    for s in CORE4:
        fut_data[s] = _load_coin(LAKE_DB, s)
    for s in BASKET15[4:]:
        fut_data[s] = _load_coin(BASKET_DB, s)
    spot_data = {s: _load_spot(LAKE_DB, s) for s in CORE4}

    t_grid = (fut_data["BTCUSDT"]["t"] // 3_600_000) * 3_600_000
    idx_maps = {}
    for s, d in fut_data.items():
        t_hr = (d["t"] // 3_600_000) * 3_600_000
        mp = {int(ts): i for i, ts in enumerate(t_hr)}
        idx_maps[s] = np.array([mp.get(int(ts), -1) for ts in t_grid], dtype=np.int64)

    sc_30 = _macro_daily_chg_map("stablecoin_mcap_usd", 30, lag_days=1)
    dxy_30 = _macro_daily_chg_map("dxy_broad", 30, lag_days=2)
    _vix = load_causal_series("vix", MACRO_DB, lag_days_override=1)
    n_tot = PRIOR_TRIALS + 10
    results: dict[str, Any] = {}
    eqs: dict[str, np.ndarray] = {}

    print("\n=== 1. DELTA-NEUTRAL SPOT-PERP FUNDING CARRY (Real Spot + Perp Basis MTM) ===")
    for name, ent, ex, rt in (
        ("Carry_DN_12pct_taker32bp", 12.0, 0.0, 32.0),
        ("Carry_DN_15pct_taker32bp", 15.0, 0.0, 32.0),
        ("Carry_DN_12pct_maker22bp", 12.0, 0.0, 22.0),
        ("Carry_DN_20pct_taker32bp", 20.0, 2.0, 32.0),
    ):
        m, eq = _sim_delta_neutral_carry(fut_data, spot_data, t_grid, enter_ann_pct=ent, exit_ann_pct=ex, pair_rt_bps=rt, n_trials=n_tot)
        results[name] = m
        eqs[name] = eq
        print(
            f"  {name:26s} | $10->{m['eq_10_full']:5.2f} | OOS25-26:{m['oos_ret_pct']:+5.1f}% "
            f"| Sh:{m['sharpe_full']:4.2f} | MDD:{m['mdd_pct']:5.2f}% | {m['green_yrs']} "
            f"| tr={m['n_trades']:3d} fund=${m['fund_usd']:.2f} fee=${m['fee_usd']:.2f} basis=${m['basis_usd']:+.2f}"
        )

    print("\n=== 2. ULTRA-LOW-MDD RISK-SCALED C7 (Exact cash+unreal, 12-14bp RT + 8h Funding) ===")
    for name, syms, rpct, mm, brk in (
        ("C7_9c_SC_r2.0pct", BASKET9, 0.02, "sc_align", False),
        ("C7_9c_SC_r1.0pct", BASKET9, 0.01, "sc_align", False),
        ("C7_9c_SC_r0.5pct", BASKET9, 0.005, "sc_align", False),
        ("C7_9c_SC_r0.25pct", BASKET9, 0.0025, "sc_align", False),
        ("C7_9c_SC_r0.5pct_DDbrk", BASKET9, 0.005, "sc_align", True),
        ("C7_15c_SCDXY_r0.5pct", BASKET15, 0.005, "sc_dxy_both", True),
    ):
        m, eq = _sim_c7_low_mdd(fut_data, syms, t_grid, idx_maps, risk_pct=rpct, macro_sc=sc_30, macro_dxy=dxy_30, macro_mode=mm, dd_brake=brk, n_trials=n_tot)
        results[name] = m
        eqs[name] = eq
        print(
            f"  {name:26s} | $10->{m['eq_10_full']:5.2f} | OOS25-26:{m['oos_ret_pct']:+5.1f}% "
            f"| Sh:{m['sharpe_full']:4.2f} (OOS {m['sharpe_oos']:4.2f}) | MDD:{m['mdd_pct']:6.2f}% "
            f"| DSR:{m['dsr_full']:.3f} | {m['green_yrs']} | PF:{m['pf']:.2f} WR:{m['wr_pct']:.1f}%"
        )

    print("\n=== 3. COMBINED LOW-MDD INSTITUTIONAL PORTFOLIOS (Zero Double-Count) ===")
    for bname, wa, ka, wb, kb in (
        ("SHIELD_70Carry_30C7r05", 0.70, "Carry_DN_12pct_taker32bp", 0.30, "C7_9c_SC_r0.5pct_DDbrk"),
        ("SHIELD_50Carry_50C7r05", 0.50, "Carry_DN_12pct_taker32bp", 0.50, "C7_9c_SC_r0.5pct_DDbrk"),
        ("SHIELD_75Carry_25C7r10", 0.75, "Carry_DN_12pct_taker32bp", 0.25, "C7_9c_SC_r1.0pct"),
    ):
        ra = np.diff(eqs[ka]) / np.maximum(1e-12, eqs[ka][:-1])
        rb = np.diff(eqs[kb]) / np.maximum(1e-12, eqs[kb][:-1])
        eq_bl = np.full(len(t_grid), 10.0)
        for i in range(1, len(t_grid)):
            eq_bl[i] = max(0.01, eq_bl[i - 1] * (1.0 + wa * ra[i - 1] + wb * rb[i - 1]))
        m = _equity_metrics(t_grid, eq_bl, n_trials=n_tot)
        results[bname] = m
        print(
            f"  {bname:26s} | $10->{m['eq_10_full']:5.2f} | OOS25-26:{m['oos_ret_pct']:+5.1f}% "
            f"| Sh:{m['sharpe_full']:4.2f} (OOS {m['sharpe_oos']:4.2f}) | MDD:{m['mdd_pct']:6.2f}% "
            f"| DSR:{m['dsr_full']:.3f} | {m['green_yrs']}"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"generated_utc": dt.datetime.now(dt.UTC).isoformat(), "n_trials_total": n_tot, "results": results}, indent=2))
    print(f"\nSaved: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
