"""Dedicated ETAL (`etal`) mode for PAXG gold-only spot analysis (Step 10C).

Completely isolated from crypto perpetuals:
  - Asset   : PAXGUSDT ONLY (`market='spot'`, `venue='spot_generic'`)
  - Costs   : 22 bp round-trip (20 bp VIP0 spot taker + 2 bp slip), ZERO funding
  - Side    : Long-only (no spot shorting)
  - 8 TFs   :
      Intraday (3) : e_tf1=1h,  e_tf2=4h,  e_tf3=12h
      Swing    (4) : e_tf4=24h, e_tf5=72h, e_tf6=168h, e_tf7=336h
      Monthly  (1) : e_tf8=720h
  - Status  : EXPERIMENTAL (PAPER-ONLY) until fresh forward/OOS sample justifies promotion.

All calculations are strictly causal on `data/market_store/lake.db` (`market='spot'`).
Zero physics, zero crypto-beta peer mixing.
"""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .formula_tiers import classify_formula_tier, tier_badge
from .frontier_live import paxg_gold_live_state

LAKE_DB = Path("data/market_store/lake.db")
ETAL_FEE_RT_BP = 22.0  # 20 bp VIP 0 spot taker RT + 2 bp slippage (zero funding)
SPLIT_MS = 1735689600_000  # 2025-01-01 00:00:00 UTC

ETAL_TIMEFRAMES: tuple[dict[str, Any], ...] = (
    {"id": "e_tf1", "label": "1h", "hours": 1, "group": "intraday", "minutes": 60},
    {"id": "e_tf2", "label": "4h", "hours": 4, "group": "intraday", "minutes": 240},
    {"id": "e_tf3", "label": "12h", "hours": 12, "group": "intraday", "minutes": 720},
    {"id": "e_tf4", "label": "24h", "hours": 24, "group": "swing", "minutes": 1440},
    {"id": "e_tf5", "label": "72h", "hours": 72, "group": "swing", "minutes": 4320},
    {"id": "e_tf6", "label": "168h", "hours": 168, "group": "swing", "minutes": 10080},
    {"id": "e_tf7", "label": "336h", "hours": 336, "group": "swing", "minutes": 20160},
    {"id": "e_tf8", "label": "720h", "hours": 720, "group": "monthly", "minutes": 43200},
)


def _eval_slice(rets_bp: list[float], days: float) -> dict[str, Any]:
    if not rets_bp:
        return {"n": 0, "trades_per_day": 0.0, "wr_pct": 0.0, "net_bp": 0.0, "pf": 0.0, "eq10": 10.0}
    arr = np.asarray(rets_bp, dtype=np.float64)
    gains = float(arr[arr > 0].sum())
    losses = float(-arr[arr < 0].sum())
    pf = gains / losses if losses > 1e-9 else (9.99 if gains > 0 else 0.0)
    eq = 10.0
    for r in arr:
        eq *= max(0.01, 1.0 + float(r) / 10_000.0)
    return {
        "n": int(arr.size),
        "trades_per_day": round(float(arr.size) / max(days, 1.0), 3),
        "wr_pct": round(float((arr > 0).mean()) * 100.0, 2),
        "net_bp": round(float(arr.mean()), 2),
        "pf": round(pf, 3),
        "eq10": round(eq, 2),
    }


def compute_etal_8tf_backtest(lake_db: Path | None = None) -> dict[str, Any]:
    """Honest causal 6Y PAXG spot long-only TSMOM+regime test across all 8 ETAL timeframes.

    Intraday TFs (`e_tf1..e_tf3`) use a non-overlapping stride equal to horizon (and max 24h
    so frequency is reported truthfully against the 1+/day target). Swing/monthly TFs use
    exact non-overlapping horizon strides with 22 bp RT spot fee+slip and zero funding.
    """
    db = lake_db or LAKE_DB
    if not db.is_file():
        return {"ok": False, "mode": "etal", "reason": "lake.db unavailable", "timeframes": []}

    con = sqlite3.connect(str(db))
    try:
        rows = con.execute(
            """SELECT open_time_ms, open, close FROM bars
               WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h'
               ORDER BY open_time_ms ASC"""
        ).fetchall()
    finally:
        con.close()

    if len(rows) < 1600:
        return {"ok": False, "mode": "etal", "reason": f"need >=1600 PAXG spot 1h bars, got {len(rows)}", "timeframes": []}

    arr = np.asarray(rows, dtype=np.float64)
    ts = arr[:, 0]
    op = arr[:, 1]
    cl = arr[:, 2]
    n = len(arr)

    # Causal 30d/60d gold spot TSMOM regime (long-only when both trailing returns > 0)
    look_fast = 24 * 30
    look_slow = 24 * 60
    tf_out: list[dict[str, Any]] = []
    for tf in ETAL_TIMEFRAMES:
        h = int(tf["hours"])
        stride = h
        is_rets: list[float] = []
        oos_rets: list[float] = []
        for i in range(look_slow, n - h - 2, stride):
            c0 = float(cl[i])
            c_fast = float(cl[i - look_fast])
            c_slow = float(cl[i - look_slow])
            if not (c0 > 0 and c_fast > 0 and c_slow > 0):
                continue
            r30 = c0 / c_fast - 1.0
            r60 = c0 / c_slow - 1.0
            if not (r30 > 0.0 and r60 > 0.0):
                continue
            en = float(op[i + 1])
            ex = float(cl[i + h])
            if not (en > 0 and ex > 0 and math.isfinite(en) and math.isfinite(ex)):
                continue
            net_bp = (ex / en - 1.0) * 10_000.0 - ETAL_FEE_RT_BP
            if int(ts[i]) < SPLIT_MS:
                is_rets.append(net_bp)
            else:
                oos_rets.append(net_bp)
        is_days = max(1.0, (min(SPLIT_MS, int(ts[-1])) - int(ts[look_slow])) / 86_400_000.0)
        oos_days = max(1.0, (int(ts[-1]) - max(SPLIT_MS, int(ts[look_slow]))) / 86_400_000.0)
        is_s = _eval_slice(is_rets, is_days)
        oos_s = _eval_slice(oos_rets, oos_days)
        tier = classify_formula_tier(
            oos_net_bp=float(oos_s["net_bp"]),
            oos_pf=float(oos_s["pf"]),
            oos_wr_pct=float(oos_s["wr_pct"]),
            n_oos=int(oos_s["n"]),
        )
        tf_out.append({
            **tf,
            "is": is_s,
            "oos": oos_s,
            "tier": tier_badge(tier),
            "meets_1_per_day": bool(float(oos_s["trades_per_day"]) >= 1.0),
            "note": (
                "Intraday 22bp spot drag exceeds short-horizon move"
                if tf["group"] == "intraday" and float(oos_s["net_bp"]) <= 0
                else ("Long-only gold TSMOM 30/60d" if float(oos_s["net_bp"]) > 0 else "Negative OOS net")
            ),
        })

    return {
        "ok": True,
        "mode": "etal",
        "symbol": "PAXG",
        "venue": "spot_generic",
        "market": "spot",
        "fee_rt_bp": ETAL_FEE_RT_BP,
        "funding": "none (spot long-only)",
        "badge": "EXPERIMENTAL (PAPER-ONLY)",
        "split": "IS 2021-2024 vs Blind OOS 2025-2026",
        "timeframes": tf_out,
    }


def etal_state_payload(tf: str = "e_tf7") -> dict[str, Any]:
    """Combined live ETAL payload: PAXG gold-only signals + 8-TF definitions + causal 6Y table."""
    live = paxg_gold_live_state()
    bt = compute_etal_8tf_backtest()
    sel = next((x for x in ETAL_TIMEFRAMES if x["id"] == tf), ETAL_TIMEFRAMES[6])
    return {
        "ok": True,
        "mode": "etal",
        "mode_label": "ETAL (PAXG Gold-Only · Spot)",
        "active_tf": sel,
        "timeframes": list(ETAL_TIMEFRAMES),
        "live": live,
        "backtest_8tf": bt,
        "isolation_note": "Strictly isolated from crypto perpetuals — zero crypto-beta peer baskets, zero funding, 22 bp RT spot taker+slip.",
    }
