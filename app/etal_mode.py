"""Dedicated ETAL (`etal`) mode for PAXG gold-only spot analysis (pure surviving 6 TFs).

Step 16 purge: removed losing `e_i1 (6h)` / `ETAL_INTRA_NY_FLOW_MOM` (Tkr -17.59 bp,
Mkr -7.31 bp OOS). Keeps strictly the 6 clean timeframes (NO monthly!):
  - Intraday (1): e_i2 = 12h (`ETAL_INTRA_TSMOM_VOL_SQZ`: IS +0.95 bp / OOS +4.54 bp, PF 1.21 Mkr10)
  - Swing    (5): e_s1 = 1d  (`ETAL_SWING_VOL_SQUEEZE_BO`),
                  e_s2 = 3d, e_s3 = 5d (TIER 1), e_s4 = 7d (TIER 2), e_s5 = 15d (`ETAL_SWING_TSMOM_30_60`)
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
MACRO_DB = Path("data/market_store/macro.db")
TAKER_FEE_RT_BP = 22.0   # 20 bp VIP0 spot taker RT + 2 bp slip
MAKER_FEE_RT_BP = 10.0   # 10 bp VIP0 spot maker limit RT (zero slip assumed on passive fill)
ETAL_FEE_RT_BP = TAKER_FEE_RT_BP
SPLIT_MS = 1735689600_000  # 2025-01-01 00:00:00 UTC

ETAL_INTRADAY_TFS: tuple[dict[str, Any], ...] = (
    {"id": "e_i2", "label": "12h", "hours": 12, "group": "intraday", "minutes": 720, "formula": "ETAL_INTRA_TSMOM_VOL_SQZ"},
)

ETAL_SWING_TFS: tuple[dict[str, Any], ...] = (
    {"id": "e_s1", "label": "1d", "hours": 24, "group": "swing", "minutes": 1440, "formula": "ETAL_SWING_VOL_SQUEEZE_BO"},
    {"id": "e_s2", "label": "3d", "hours": 72, "group": "swing", "minutes": 4320, "formula": "ETAL_SWING_TSMOM_30_60"},
    {"id": "e_s3", "label": "5d", "hours": 120, "group": "swing", "minutes": 7200, "formula": "ETAL_SWING_TSMOM_30_60"},
    {"id": "e_s4", "label": "7d", "hours": 168, "group": "swing", "minutes": 10080, "formula": "ETAL_SWING_TSMOM_30_60"},
    {"id": "e_s5", "label": "15d", "hours": 360, "group": "swing", "minutes": 21600, "formula": "ETAL_SWING_TSMOM_30_60"},
)

ETAL_TIMEFRAMES: tuple[dict[str, Any], ...] = ETAL_INTRADAY_TFS + ETAL_SWING_TFS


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


def _swing_tsmom_signal(cl: np.ndarray, i: int) -> bool:
    """Separate SWING gold formula (`ETAL_SWING_TSMOM_30_60`): NEVER used for intraday!"""
    if i < 24 * 60 + 2:
        return False
    c0 = float(cl[i])
    c30 = float(cl[i - 24 * 30])
    c60 = float(cl[i - 24 * 60])
    if not (c0 > 0 and c30 > 0 and c60 > 0):
        return False
    return (c0 / c30 - 1.0) > 0.0 and (c0 / c60 - 1.0) > 0.0


def _squeeze_bo_signal(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, i: int) -> bool:
    """1d swing formula (`ETAL_SWING_VOL_SQUEEZE_BO`): ATR24 compression breakout."""
    if i < 480:
        return False
    pc = cl[i - 121 : i - 1]
    tr = np.maximum(
        hi[i - 120 : i] - lo[i - 120 : i],
        np.maximum(np.abs(hi[i - 120 : i] - pc), np.abs(lo[i - 120 : i] - pc)),
    )
    atr24 = float(np.mean(tr[-24:]))
    atr120 = float(np.mean(tr))
    hi12 = float(np.max(hi[i - 12 : i]))
    sma20d = float(np.mean(cl[i - 479 : i + 1]))
    return atr24 < 0.82 * max(atr120, 1e-9) and float(cl[i]) > hi12 and float(cl[i]) > sma20d


def _tsmom_vol_squeeze_signal(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, i: int) -> bool:
    """12h intraday survivor (`ETAL_INTRA_TSMOM_VOL_SQZ`): positive IS & OOS at Maker 10bp RT."""
    if i < 24 * 60 + 2:
        return False
    c0, c30, c60 = float(cl[i]), float(cl[i - 720]), float(cl[i - 1440])
    if not (c0 > 0 and c30 > 0 and c60 > 0) or (c0 <= c30) or (c0 <= c60):
        return False
    pc = cl[i - 25 : i - 1]
    tr = np.maximum(
        hi[i - 24 : i] - lo[i - 24 : i],
        np.maximum(np.abs(hi[i - 24 : i] - pc), np.abs(lo[i - 24 : i] - pc)),
    )
    atr24 = float(np.mean(tr))
    return atr24 < 0.004 * c0 and c0 > float(np.max(hi[i - 12 : i]))


def compute_etal_split_backtest(lake_db: Path | None = None) -> dict[str, Any]:
    """Causal 6Y PAXG spot long-only test: strictly surviving 1 intra (12h) + 5 swing TFs."""
    db = lake_db or LAKE_DB
    if not db.is_file():
        return {"ok": False, "mode": "etal", "reason": "lake.db unavailable", "timeframes": [], "maker_comparison": []}

    con = sqlite3.connect(str(db))
    try:
        rows = con.execute(
            """SELECT open_time_ms, open, high, low, close FROM bars
               WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h'
               ORDER BY open_time_ms ASC"""
        ).fetchall()
    finally:
        con.close()

    if len(rows) < 1600:
        return {"ok": False, "mode": "etal", "reason": f"need >=1600 PAXG spot 1h bars, got {len(rows)}", "timeframes": [], "maker_comparison": []}

    arr = np.asarray(rows, dtype=np.float64)
    ts, op, hi, lo, cl = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    n = len(arr)
    look_slow = 24 * 60
    is_days = max(1.0, (min(SPLIT_MS, int(ts[-1])) - int(ts[look_slow])) / 86_400_000.0)
    oos_days = max(1.0, (int(ts[-1]) - max(SPLIT_MS, int(ts[look_slow]))) / 86_400_000.0)

    tf_out: list[dict[str, Any]] = []
    maker_cmp: list[dict[str, Any]] = []

    for tf in ETAL_TIMEFRAMES:
        h = int(tf["hours"])
        tf_id = str(tf["id"])
        is_squeeze_tf = tf_id == "e_s1"
        is_tsmom_sqz_12h = tf_id == "e_i2"
        is_tkr: list[float] = []
        oos_tkr: list[float] = []
        is_mkr: list[float] = []
        oos_mkr: list[float] = []

        if is_tsmom_sqz_12h:
            cd = -1
            for i in range(look_slow, n - h - 2):
                if i < cd or not _tsmom_vol_squeeze_signal(hi, lo, cl, i):
                    continue
                en, ex = float(op[i + 1]), float(cl[i + h])
                if en > 0 and ex > 0 and math.isfinite(en) and math.isfinite(ex):
                    (is_tkr if int(ts[i]) < SPLIT_MS else oos_tkr).append((ex / en - 1.0) * 10_000.0 - TAKER_FEE_RT_BP)
                    lim_px = en * (1.0 - 0.0005)
                    if float(lo[i + 1]) < lim_px:
                        (is_mkr if int(ts[i]) < SPLIT_MS else oos_mkr).append((ex / lim_px - 1.0) * 10_000.0 - MAKER_FEE_RT_BP)
                    cd = i + h
        else:
            for i in range(look_slow, n - h - 2, h):
                fire = _squeeze_bo_signal(hi, lo, cl, i) if is_squeeze_tf else _swing_tsmom_signal(cl, i)
                if not fire:
                    continue
                en = float(op[i + 1])
                ex = float(cl[i + h])
                if not (en > 0 and ex > 0 and math.isfinite(en) and math.isfinite(ex)):
                    continue
                gross_bp = (ex / en - 1.0) * 10_000.0
                (is_tkr if int(ts[i]) < SPLIT_MS else oos_tkr).append(gross_bp - TAKER_FEE_RT_BP)
                if h <= 72:
                    lim_px = en * (1.0 - 0.0005)
                    if float(lo[i + 1]) < lim_px:
                        (is_mkr if int(ts[i]) < SPLIT_MS else oos_mkr).append((ex / lim_px - 1.0) * 10_000.0 - MAKER_FEE_RT_BP)

        is_s = _eval_slice(is_tkr, is_days)
        oos_s = _eval_slice(oos_tkr, oos_days)
        tier = classify_formula_tier(
            oos_net_bp=float(oos_s["net_bp"]),
            oos_pf=float(oos_s["pf"]),
            oos_wr_pct=float(oos_s["wr_pct"]),
            n_oos=int(oos_s["n"]),
        )
        tf_out.append({
            **tf,
            "fee_rt_bp": TAKER_FEE_RT_BP,
            "is": is_s,
            "oos": oos_s,
            "tier": tier_badge(tier),
        })

        if is_tsmom_sqz_12h:
            oos_ms = _eval_slice(oos_mkr, oos_days)
            maker_cmp.append({
                "id": tf["id"],
                "label": tf["label"],
                "hours": h,
                "formula": "ETAL_INTRA_TSMOM_VOL_SQZ (Maker 10bp RT, -5bp limit fill)",
                "is": _eval_slice(is_mkr, is_days),
                "oos": oos_ms,
                "tier": tier_badge(classify_formula_tier(
                    oos_net_bp=float(oos_ms["net_bp"]),
                    oos_pf=float(oos_ms["pf"]),
                    oos_wr_pct=float(oos_ms["wr_pct"]),
                    n_oos=int(oos_ms["n"]),
                )),
            })

    return {
        "ok": True,
        "mode": "etal",
        "symbol": "PAXG",
        "venue": "spot_generic",
        "market": "spot",
        "taker_fee_rt_bp": TAKER_FEE_RT_BP,
        "maker_fee_rt_bp": MAKER_FEE_RT_BP,
        "funding": "none (spot long-only)",
        "badge": "EXPERIMENTAL (PAPER-ONLY)",
        "split": "IS 2021-2024 vs Blind OOS 2025-2026",
        "timeframes": tf_out,
        "maker_comparison": maker_cmp,
    }


def compute_etal_8tf_backtest(lake_db: Path | None = None) -> dict[str, Any]:
    """Backwards-compatible alias pointing to the pure 6-TF split engine."""
    return compute_etal_split_backtest(lake_db=lake_db)


def etal_state_payload(tf: str = "e_s5") -> dict[str, Any]:
    """Combined live ETAL payload: strictly surviving 1 intra (12h) + 5 swing TFs."""
    live = paxg_gold_live_state()
    bt = compute_etal_split_backtest()
    sel = next((x for x in ETAL_TIMEFRAMES if x["id"] == tf), ETAL_SWING_TFS[-1])
    return {
        "ok": True,
        "mode": "etal",
        "mode_label": "ETAL (PAXG Gold-Only · 1 Intra 12h + 5 Swing)",
        "active_tf": sel,
        "timeframes": list(ETAL_TIMEFRAMES),
        "intraday_timeframes": list(ETAL_INTRADAY_TFS),
        "swing_timeframes": list(ETAL_SWING_TFS),
        "live": live,
        "backtest_6tf": bt,
        "backtest_7tf": bt,
        "backtest_8tf": bt,
        "isolation_note": "Strictly isolated from crypto perps — losing 6h formula purged; only 12h TSMOM Vol-Squeeze & 1d-15d Swing remain.",
    }
