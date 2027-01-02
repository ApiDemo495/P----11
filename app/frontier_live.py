"""Live state builders for Phase 9 non-physics frontier confluence & PAXG gold-only signals.

Reads strictly causal trailing bars from gitignored local databases:
  - data/market_store/lake.db (futures_um & spot 1h bars)
  - data/market_store/phase9_ext.db (Deribit DVOL 1h, Bybit linear perp 1h)
  - data/market_store/macro.db (lagged FRED DXY/US10Y/VIX/HY for PAXG only)

PAXG is strictly isolated to `paxg_gold_live_state()` (`market='spot'`,
`venue='spot_generic'`, long-only, badged EXPERIMENTAL PAPER-ONLY).
"""
from __future__ import annotations

import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .alpha_frontier import compute_frontier_bundle
from .gold_only_alpha import gold_macro_score, gold_technical_regime

LAKE_DB = Path("data/market_store/lake.db")
EXT_DB = Path("data/market_store/phase9_ext.db")
MACRO_DB = Path("data/market_store/macro.db")

#: Locked 2021-2024 IS signs for the 4-family orthogonal non-physics confluence
#: (EQWT_COMP_0.5: 2.42 trades/day, +9.41 bp Mkr / +1.41 bp Tkr blind 2025-26 OOS).
FRONTIER_EQWT_DIRS: dict[str, float] = {
    "dvol_chg_24h": 1.0,
    "basis_z": -1.0,
    "sig_levy_area": 1.0,
    "w1_shift": -1.0,
}


def frontier_live_state(symbol: str = "BTC") -> dict[str, Any]:
    """Compute live EQWT_COMP_0.5 reading for one crypto perp (excludes PAXG)."""
    base = symbol.upper().replace("USDT", "")
    if base == "PAXG":
        return {
            "ok": False,
            "symbol": "PAXG",
            "reason": "PAXG is spot_generic gold-only; use /api/paxg/gold-state",
        }
    pair = f"{base}USDT"
    if not LAKE_DB.is_file():
        return {"ok": False, "symbol": base, "reason": "lake.db unavailable"}

    conn = sqlite3.connect(LAKE_DB)
    try:
        rows = conn.execute(
            """SELECT open_time_ms, close, volume, trades, taker_buy_base
               FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 220""",
            (pair,),
        ).fetchall()
        srows = conn.execute(
            """SELECT open_time_ms, close FROM bars
               WHERE symbol=? AND market='spot' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 220""",
            (pair,),
        ).fetchall()
        brows = conn.execute(
            """SELECT open_time_ms, close FROM bars
               WHERE symbol='BTCUSDT' AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 220"""
        ).fetchall()
    finally:
        conn.close()

    if len(rows) < 180:
        return {"ok": False, "symbol": base, "reason": f"need >=180 1h bars, got {len(rows)}"}
    rows.reverse()
    arr = np.asarray(rows, dtype=np.float64)
    ts = arr[:, 0].astype(np.int64)
    cl, vol, tr, tb = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    rets = np.zeros_like(cl)
    rets[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))

    smap = {int(t0): float(c0) for t0, c0 in srows if c0}
    basis = np.array(
        [((cl[k] / smap[int(ts[k])]) - 1.0) * 10_000.0 if int(ts[k]) in smap else 0.0 for k in range(len(ts))],
        dtype=np.float64,
    )

    brows.reverse()
    bmap = {int(t0): float(c0) for t0, c0 in brows if c0}
    bcl = np.array([bmap.get(int(t0), cl[k]) for k, t0 in enumerate(ts)], dtype=np.float64)
    lead_rets = np.zeros_like(bcl)
    lead_rets[1:] = np.log(np.maximum(bcl[1:], 1e-12) / np.maximum(bcl[:-1], 1e-12))

    dvol_arr = None
    bybit_basis = None
    if EXT_DB.is_file():
        ec = sqlite3.connect(EXT_DB)
        try:
            dcur = "ETH" if base == "ETH" else "BTC"
            drows = ec.execute(
                "SELECT open_time_ms, close FROM deribit_dvol WHERE currency=? ORDER BY open_time_ms DESC LIMIT 220",
                (dcur,),
            ).fetchall()
            if len(drows) >= 25:
                dmap = {int(t0): float(v0) for t0, v0 in drows if v0}
                dvol_arr = np.array([dmap.get(int(t0), np.nan) for t0 in ts], dtype=np.float64)
                last = np.nan
                for k in range(len(dvol_arr)):
                    if math.isfinite(float(dvol_arr[k])):
                        last = float(dvol_arr[k])
                    else:
                        dvol_arr[k] = last
            xv_rows = ec.execute(
                "SELECT open_time_ms, close FROM bybit_bars WHERE symbol=? AND interval='60' ORDER BY open_time_ms DESC LIMIT 220",
                (pair,),
            ).fetchall()
            if len(xv_rows) >= 24:
                xmap = {int(t0): float(v0) for t0, v0 in xv_rows if v0}
                bybit_basis = np.array(
                    [((xmap[int(ts[k])] / cl[k]) - 1.0) * 10_000.0 if (int(ts[k]) in xmap and cl[k] > 0) else 0.0 for k in range(len(ts))],
                    dtype=np.float64,
                )
        finally:
            ec.close()

    bundle = compute_frontier_bundle(
        rets=rets,
        leader_rets=lead_rets,
        volumes=vol,
        trades=tr,
        taker_buy_base=tb,
        basis_bps=basis,
        dvol=dvol_arr,
        bybit_basis_bps=bybit_basis,
    )
    # Normalize all 4 orthogonal components to [-1, +1] before equal-weight averaging
    # (prevents raw basis_z z-scores from dominating tanh-bounded Levy/W1 and fractional dvol_chg).
    norm_vals = {
        "dvol_chg_24h": math.tanh(float(bundle["dvol_chg_24h"]) / 0.08),
        "basis_z": math.tanh(float(bundle["basis_z"]) / 2.0),
        "sig_levy_area": float(bundle["sig_levy_area"]),
        "w1_shift": float(bundle["w1_shift"]),
    }
    comp_parts = {
        k: round(sgn * norm_vals[k], 4)
        for k, sgn in FRONTIER_EQWT_DIRS.items()
    }
    comp_score = sum(comp_parts.values()) / len(comp_parts)
    action = "LONG" if comp_score >= 0.25 else ("SHORT" if comp_score <= -0.25 else "WAIT")
    return {
        "ok": True,
        "symbol": base,
        "strategy": "FRONTIER_EQWT_4FAM_24h",
        "status": "CANDIDATE (FORWARD-TEST)",
        "market": "futures_um",
        "as_of_ms": int(ts[-1]),
        "composite_score": round(comp_score, 4),
        "action": action,
        "components_signed": comp_parts,
        "features": bundle,
        "research_note": (
            "6Y CORE4 H=24h blind 2025-26 OOS (EQWT_COMP_0.5): 2.42 trades/d, "
            "WR 54.5%, Maker +9.41 bp, Taker +1.41 bp, PF 1.084, DSR 0.090"
        ),
    }


def _macro_pair(conn: sqlite3.Connection, series: str, lb: int) -> tuple[float | None, float | None]:
    rows = conn.execute(
        "SELECT value FROM series_daily WHERE series=? ORDER BY day_ms DESC LIMIT ?",
        (series, lb + 2),
    ).fetchall()
    if len(rows) < lb + 1:
        return (float(rows[0][0]) if rows else None), None
    v1 = float(rows[0][0])
    v0 = float(rows[lb][0])
    if v0 <= 0 or not math.isfinite(v0) or not math.isfinite(v1):
        return (v1 if math.isfinite(v1) else None), None
    return v1, (v1 / v0) - 1.0


def paxg_gold_live_state() -> dict[str, Any]:
    """Dedicated PAXG spot-only gold alpha (NEVER used for crypto perps)."""
    if not LAKE_DB.is_file():
        return {"ok": False, "symbol": "PAXG", "reason": "lake.db unavailable"}

    conn = sqlite3.connect(LAKE_DB)
    try:
        rows = conn.execute(
            """SELECT open_time_ms, high, low, close, volume FROM bars
               WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 1500"""
        ).fetchall()
    finally:
        conn.close()

    if len(rows) < 1450:
        return {"ok": False, "symbol": "PAXG", "reason": f"need >=1450 1h spot bars, got {len(rows)}"}
    rows.reverse()
    arr = np.asarray(rows, dtype=np.float64)
    ts_last = int(arr[-1, 0])
    utc_hr = datetime.fromtimestamp(ts_last / 1000.0, tz=UTC).hour
    tech = gold_technical_regime(arr[:, 3], arr[:, 1], arr[:, 2], arr[:, 4], utc_hour=utc_hr)

    macro: dict[str, Any] = {"available": False}
    if MACRO_DB.is_file():
        mc = sqlite3.connect(MACRO_DB)
        try:
            _dv, dc = _macro_pair(mc, "dxy_broad", 20)
            _yv, yc = _macro_pair(mc, "us10y_yield", 20)
            vv, vc = _macro_pair(mc, "vix", 5)
            _hv, hc = _macro_pair(mc, "hy_spread", 20)
            macro = {"available": True, **gold_macro_score(dxy_chg_20d=dc, us10y_chg_20d=yc, vix_level=vv, vix_chg_5d=vc, hy_chg_20d=hc)}
        finally:
            mc.close()

    ms = float(macro.get("gold_macro_score", 0.0)) if macro.get("available") else 0.0
    aligned = bool(
        tech.get("ready")
        and tech.get("ma_fast_gt_slow")
        and float(tech.get("r30d", 0.0)) + float(tech.get("r60d", 0.0)) > 0.0
        and float(tech.get("vol_ratio_7d_60d", 9.0)) < 1.8
        and ms > 0.10
    )
    return {
        "ok": True,
        "symbol": "PAXG",
        "strategy": "GOLD_ALL_ALIGNED_336h",
        "badge": "EXPERIMENTAL (PAPER-ONLY)",
        "market": "spot",
        "venue": "spot_generic",
        "long_only": True,
        "as_of_ms": ts_last,
        "action": "LONG_SPOT_CANDIDATE" if aligned else "WAIT_CASH",
        "macro": macro,
        "technical": tech,
        "research_note": (
            "22 bp RT spot, zero funding: GOLD_ALL_ALIGNED 336h IS +14.2 bp (n=27, PF 1.16) "
            "| blind 2025-26 OOS +207.5 bp (n=15, WR 60.0%, PF 3.86, MWR 60.0%). "
            "Small OOS n=15 -> EXPERIMENTAL (PAPER-ONLY)."
        ),
    }
