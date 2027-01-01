"""SHIELD Ultra-Low-MDD Portfolio Sleeve (`75% Delta-Neutral Carry + 25% C7_SC`).

Math honesty note:
  Drawdown = (equity - running_peak) / running_peak <= 0.0% ALWAYS.
  MDD can mathematically never be positive (> 0%). The lowest-risk real
  strategy without sitting 100% in cash minimizes MDD toward 0% by pairing:
    - 75% Delta-Neutral Spot-Perp Funding Carry (`BTC/ETH/BNB/SOL`, enter
      when trailing 7d annualized funding >= +12.0%, exit < 0.0%, zero
      directional beta, real basis MTM + two-leg 32 bp taker RT fees)
    - 25% Macro-Gated `C7_9c_2to1_SCAlign` (`1.0%` risk/trade, gated by
      DefiLlama stablecoin supply d30d from `macro.db`)

6Y Real-Data Research (`scripts/research_low_mdd_6y.py`, `2021-01-01 -> 2027-01-01`,
`n_trials_total = 82`, exact `cash + unreal` MTM, zero double-count):
  - `SHIELD_75Carry_25C7r10` : $10 -> $14.98 (+49.8%), OOS 25-26 +5.6%,
                               MDD -2.40%, Sh 2.71 (OOS 1.27), 6/6 green yrs
  - `Carry_DN_12pct_taker32` : $10 -> $13.21 (+32.1%), OOS 25-26 +0.3%,
                               MDD -1.10%, Sh 3.59, 5/6 green yrs
  - `C7_9c_SC_r0.25pct`      : $10 -> $12.22 (+22.2%), OOS 25-26 +5.7%,
                               MDD -3.00%, Sh 1.30 (OOS 1.14), 6/6 green yrs
  - `C7_9c_SC_r0.5pct`       : $10 -> $14.87 (+48.7%), OOS 25-26 +11.6%,
                               MDD -5.90%, Sh 1.30 (OOS 1.14), 6/6 green yrs

Caveat: Delta-neutral carry requires two legs (spot + perp); on $10 accounts
it is strictly PAPER_ONLY because of exchange MIN_NOTIONAL filters.
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from pathlib import Path
from typing import Any

from . import macro_data
from .tsmom_engine import CORE4, LAKE_DB_DEFAULT

STRATEGY_ID = "SHIELD_75Carry_25C7r10"
STATUS_BADGE = "CANDIDATE (FORWARD-TEST · LOW-MDD)"
ENTER_ANN_PCT = 12.0
EXIT_ANN_PCT = 0.0
PAIR_TAKER_RT_BPS = 32.0
COLLATERAL_FACTOR = 1.5

LOW_MDD_SPECTRUM: list[dict[str, Any]] = [
    {"id": "C7_9c_2to1_SCAlign", "role": "Balanced best PF (9c + SC Δ30d)", "eq_10_6y": 27.99, "net_6y_pct": 179.9, "oos_25_26_pct": 27.8, "n_trades": 186, "wr_pct": 49.5, "pf": 1.97, "mdd_pct": -12.40, "sharpe": 1.42, "green_yrs": "6/6", "risk_band": "BALANCED"},
    {"id": "C7_9c_2to1", "role": "Higher return (9c breakout)", "eq_10_6y": 32.34, "net_6y_pct": 223.4, "oos_25_26_pct": 32.4, "n_trades": 258, "wr_pct": 48.1, "pf": 1.70, "mdd_pct": -13.40, "sharpe": 1.39, "green_yrs": "6/6", "risk_band": "BALANCED"},
    {"id": "C7_15c_2to1", "role": "Max C7 return (15c, 6 untouched)", "eq_10_6y": 32.92, "net_6y_pct": 229.2, "oos_25_26_pct": 36.5, "n_trades": 353, "wr_pct": 45.0, "pf": 1.44, "mdd_pct": -17.40, "sharpe": 1.14, "green_yrs": "6/6", "risk_band": "GROWTH"},
    {"id": "C7_15c_2to1_SCDXY", "role": "Best OOS 25–26 (15c + SC + DXY)", "eq_10_6y": 26.84, "net_6y_pct": 168.4, "oos_25_26_pct": 37.6, "n_trades": 244, "wr_pct": 46.7, "pf": 1.61, "mdd_pct": -14.70, "sharpe": 1.20, "green_yrs": "6/6", "risk_band": "BALANCED"},
    {"id": "C7_15c_1to1", "role": "Highest C7 WR (15c, 1:1 R:R)", "eq_10_6y": 24.80, "net_6y_pct": 148.0, "oos_25_26_pct": 16.3, "n_trades": 436, "wr_pct": 60.8, "pf": 1.37, "mdd_pct": -10.30, "sharpe": 1.10, "green_yrs": "6/6", "risk_band": "HIGH WR"},
    {"id": "C7_9c_SC_r0.5pct", "role": "Conservative C7 (0.5% risk)", "eq_10_6y": 14.87, "net_6y_pct": 48.7, "oos_25_26_pct": 11.6, "n_trades": 186, "wr_pct": 49.5, "pf": 1.97, "mdd_pct": -5.90, "sharpe": 1.30, "green_yrs": "6/6", "risk_band": "LOW"},
    {"id": "SHIELD_75Carry_25C7r10", "role": "Optional defense (75% Carry + 25% C7)", "eq_10_6y": 14.98, "net_6y_pct": 49.8, "oos_25_26_pct": 5.6, "n_trades": None, "wr_pct": None, "pf": None, "mdd_pct": -2.40, "sharpe": 2.71, "green_yrs": "6/6", "risk_band": "DEFENSIVE"},
    {"id": "Carry_DN_12pct_taker32bp", "role": "Delta-neutral funding (bull-skewed)", "eq_10_6y": 13.21, "net_6y_pct": 32.1, "oos_25_26_pct": 0.3, "n_trades": 29, "wr_pct": 86.2, "pf": None, "mdd_pct": -1.10, "sharpe": 3.59, "green_yrs": "5/6", "risk_band": "DEFENSIVE"},
    {"id": "TSMOM9_Top4_eqwt_1x", "role": "Unhedged alt trend (daily eq-wt)", "eq_10_6y": 70.96, "net_6y_pct": 609.6, "oos_25_26_pct": -15.4, "n_trades": None, "wr_pct": None, "pf": None, "mdd_pct": -67.50, "sharpe": 0.86, "green_yrs": "3/6", "risk_band": "HIGH MDD"},
]


def shield_snapshot(
    *,
    lake_db: Path = LAKE_DB_DEFAULT,
    macro_db: Path | None = None,
    equity_usdt: float = 10.0,
) -> dict[str, Any]:
    """Build live SHIELD low-MDD snapshot from real funding rows & macro.db."""
    eq = max(1.0, float(equity_usdt))
    carry_items: list[dict[str, Any]] = []
    active_carry = 0
    if lake_db.exists():
        con = sqlite3.connect(str(lake_db))
        try:
            for sym in CORE4:
                rows = con.execute(
                    "SELECT open_time_ms, funding_rate FROM funding "
                    "WHERE symbol=? AND market='futures_um' "
                    "ORDER BY open_time_ms DESC LIMIT 21",  # 21 * 8h = 7 days
                    (sym,),
                ).fetchall()
                if not rows:
                    continue
                rates = [float(r[1]) for r in rows if r[1] is not None and math.isfinite(float(r[1])) and abs(float(r[1])) < 0.05]
                if not rates:
                    continue
                # 7d avg rate * 3/day * 365 days * 100
                avg_8h = sum(rates) / len(rates)
                ann_pct = avg_8h * 1095.0 * 100.0
                latest_bps = rates[0] * 1e4
                ts_ms = int(rows[0][0])
                if ann_pct >= ENTER_ANN_PCT:
                    state = "ARM_CARRY"
                    active_carry += 1
                elif ann_pct < EXIT_ANN_PCT:
                    state = "EXIT_WAIT_CASH"
                else:
                    state = "WAIT_CASH"
                # Real two-leg carry requires >= ~$60-100 per slot on Binance spot+perp
                slot_capital = (eq * 0.75) / len(CORE4)
                notional = slot_capital / COLLATERAL_FACTOR
                fit = "PAPER_ONLY" if notional < 20.0 else "EXECUTABLE_2LEG"
                carry_items.append({
                    "symbol": sym,
                    "asset": sym.replace("USDT", ""),
                    "state": state,
                    "funding_7d_ann_pct": round(ann_pct, 2),
                    "latest_8h_bps": round(latest_bps, 2),
                    "asof_utc": dt.datetime.fromtimestamp(ts_ms / 1000.0, dt.UTC).strftime("%Y-%m-%d %H:%M"),
                    "slot_notional_usd": round(notional, 2),
                    "eligibility": fit,
                })
        finally:
            con.close()

    macro = macro_data.latest_macro_context(db_path=macro_db)
    sc_d30 = ((macro.get("series") or {}).get("stablecoin_mcap_usd") or {}).get("delta_30d")
    if sc_d30 is None:
        c7_gate = "UNKNOWN_MACRO (allow both cautiously)"
    elif sc_d30 < -0.5:
        c7_gate = f"SC d30d {sc_d30:+.1f}% < -0.5% -> LONGS BLOCKED (protect MDD)"
    elif sc_d30 > 2.0:
        c7_gate = f"SC d30d {sc_d30:+.1f}% > +2.0% -> SHORTS BLOCKED"
    else:
        c7_gate = f"SC d30d {sc_d30:+.1f}% -> BOTH SIDES OPEN"

    return {
        "ok": len(carry_items) > 0,
        "strategy": STRATEGY_ID,
        "status_badge": STATUS_BADGE,
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "mdd_math_note": "Drawdown = (equity - peak)/peak is mathematically <= 0.0% always. Goal is approaching 0% (cash), never positive.",
        "active_carry_legs": active_carry,
        "enter_ann_pct": ENTER_ANN_PCT,
        "pair_taker_rt_bps": PAIR_TAKER_RT_BPS,
        "c7_macro_gate": c7_gate,
        "stablecoin_d30d_pct": sc_d30,
        "n_trials_total": 82,
        "caveat": "Funding compressed in 2025-26 chop (carry-only OOS +0.3%); C7_9c_SC sleeve drove the +5.6% combined OOS. 2026-12-30+ forward paper is sole untouched OOS.",
        "carry_items": carry_items,
        "spectrum": LOW_MDD_SPECTRUM,
    }
