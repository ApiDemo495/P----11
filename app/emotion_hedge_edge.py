"""Verified Emotion + Hedge Edge Signals (opt-in pure module from 6Y audit `a27033e`).

Strictly surfaces ONLY the 3 channels that passed the bias-proof blind 2025-2026 OOS
gate (positive EV, PF > 1.05, beating BOTH ALWAYS_LONG and ALWAYS_SHORT):
  - E_EMOTION_CONT (24h, 2/d, 2.0R): ride panic/euphoria volume spikes (+21.9 bp Maker /
    +13.9 bp Taker OOS, PF 1.20 / 1.12, L=50.5%). Fading spikes lost -36.8 bp.
  - E_RETAIL_LS_FADE (168h, 7d, 3.0R): fade real Binance retail long/short ratio crowding
    (+42.8 bp Maker / +34.8 bp Taker OOS, PF 1.16 / 1.13, L=48.3%).
  - H_FUND_FADE_7D (72h-168h, 3.0R): 7-day funding crowding fade (+61.7 bp Maker /
    +53.7 bp Taker OOS at 168h, PF 1.28 / 1.24; caveat L=17.4% short-tilted).

Explicitly excludes PAXG (spot_generic long-only, no perp funding/LS) and queries
`market='futures_um'` / `market='spot'` explicitly on every SQL call.
"""
from __future__ import annotations

import datetime as dt
import logging
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .config_schema import is_spot_only
from .tsmom_engine import CORE4, LAKE_DB_DEFAULT

log = logging.getLogger(__name__)

VERIFIED_CHANNELS: tuple[str, ...] = ("E_EMOTION_CONT", "E_RETAIL_LS_FADE", "H_FUND_FADE_7D")


def compute_emotion_hedge_edge(
    symbol: str = "BTC",
    *,
    lake_db: Path = LAKE_DB_DEFAULT,
) -> dict[str, Any]:
    """Read live verified emotion + hedge signals for one CORE4 crypto perp."""
    asset = str(symbol or "BTC").upper().replace("USDT", "").strip()
    if is_spot_only(asset):
        return {
            "ok": False,
            "symbol": f"{asset}USDT",
            "asset": asset,
            "status": "excluded_spot_only",
            "reason": "PAXG is spot_generic long-only (no perp funding or retail L/S ratio).",
            "signals": {},
        }
    sym = f"{asset}USDT"
    if sym not in CORE4:
        return {
            "ok": False,
            "symbol": sym,
            "asset": asset,
            "status": "unsupported_asset",
            "reason": f"{sym} lacks full spot+perp+metrics_daily history in lake.db.",
            "signals": {},
        }
    if not lake_db.exists():
        return {
            "ok": False,
            "symbol": sym,
            "asset": asset,
            "status": "lake_missing",
            "reason": f"lake.db not found at {lake_db}",
            "signals": {},
        }
    try:
        con = sqlite3.connect(str(lake_db))
        try:
            f_rows = list(reversed(con.execute(
                "SELECT open_time_ms, close, volume FROM bars "
                "WHERE symbol=? AND market='futures_um' AND interval='1h' "
                "ORDER BY open_time_ms DESC LIMIT 200",
                (sym,),
            ).fetchall()))
            s_row = con.execute(
                "SELECT open_time_ms, close FROM bars "
                "WHERE symbol=? AND market='spot' AND interval='1h' "
                "ORDER BY open_time_ms DESC LIMIT 1",
                (sym,),
            ).fetchone()
            fn_rows = list(reversed(con.execute(
                "SELECT open_time_ms, funding_rate FROM funding "
                "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms DESC LIMIT 45",
                (sym,),
            ).fetchall()))
            m_rows = list(reversed(con.execute(
                "SELECT day_ms, oi_usd, long_short FROM metrics_daily "
                "WHERE symbol=? AND market='futures_um' ORDER BY day_ms DESC LIMIT 360",
                (sym,),
            ).fetchall()))
        finally:
            con.close()
    except (OSError, sqlite3.Error) as exc:
        log.warning("emotion_hedge_edge SQL failed for %s: %s", sym, exc)
        return {"ok": False, "symbol": sym, "asset": asset, "status": "sql_error", "reason": str(exc), "signals": {}}

    if len(f_rows) < 80:
        return {"ok": False, "symbol": sym, "asset": asset, "status": "insufficient_bars", "reason": f"only {len(f_rows)} bars", "signals": {}}

    c = np.array([max(float(r[1]), 1e-12) for r in f_rows], dtype=np.float64)
    v = np.array([max(float(r[2]), 0.0) for r in f_rows], dtype=np.float64)
    lr = np.diff(np.log(c))
    vol24 = max(1e-6, float(np.std(lr[-24:])))
    r24 = math.log(c[-1] / c[-25])
    v_mu72 = max(1e-9, float(np.mean(v[-72:])))
    v_ratio = float(v[-1] / v_mu72)

    # 1. E_EMOTION_CONT (24h): ride panic/euphoria volume spikes (do NOT fade!)
    thresh = 1.5 * vol24 * math.sqrt(24.0)
    if r24 < -thresh and v_ratio > 1.5:
        e_emotion_cont = -1.0
        em_label = "PANIC_SELL_CONTINUATION"
    elif r24 > thresh and v_ratio > 1.5:
        e_emotion_cont = 1.0
        em_label = "EUPHORIA_BUY_CONTINUATION"
    else:
        e_emotion_cont = 0.0
        em_label = "NEUTRAL"

    # 2. E_RETAIL_LS_FADE (168h): fade real retail long/short ratio z-score
    ls_vals = [float(r[2]) for r in m_rows if r[2] is not None and math.isfinite(float(r[2])) and float(r[2]) > 0]
    if len(ls_vals) >= 24:
        ls_sd = max(1e-6, float(np.std(ls_vals)))
        ls_z = (ls_vals[-1] - float(np.mean(ls_vals))) / ls_sd
        e_retail_ls_fade = round(max(-3.0, min(3.0, -ls_z)), 4)
        ls_last = round(ls_vals[-1], 4)
    else:
        e_retail_ls_fade = None
        ls_last = None

    # 3. H_FUND_FADE_7D (72h-168h): negated 7d average funding z-score
    fr_vals = [float(r[1]) for r in fn_rows if r[1] is not None and math.isfinite(float(r[1])) and abs(float(r[1])) < 0.05]
    if len(fr_vals) >= 21:
        f_sd = max(1e-7, float(np.std(fr_vals)))
        h_fund_fade_7d = round(max(-3.0, min(3.0, -float(np.mean(fr_vals[-21:])) / f_sd)), 4)
        fund_ann_pct = round(float(np.mean(fr_vals[-21:])) * 3.0 * 365.0 * 100.0, 2)
    else:
        h_fund_fade_7d = None
        fund_ann_pct = None

    # Display-only real spot-perp basis telemetry (bps)
    basis_bps = None
    if s_row and s_row[1] and float(s_row[1]) > 0:
        basis_bps = round((float(c[-1]) - float(s_row[1])) / float(s_row[1]) * 1e4, 2)

    return {
        "ok": True,
        "symbol": sym,
        "asset": asset,
        "status": "live",
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "signals": {
            "E_EMOTION_CONT": {"value": e_emotion_cont, "state": em_label, "horizon": "24h", "oos_maker_ev_bp": 21.9, "oos_pf": 1.20},
            "E_RETAIL_LS_FADE": {"value": e_retail_ls_fade, "ls_ratio": ls_last, "horizon": "168h", "oos_maker_ev_bp": 42.8, "oos_pf": 1.16},
            "H_FUND_FADE_7D": {"value": h_fund_fade_7d, "carry_7d_ann_pct": fund_ann_pct, "horizon": "72h-168h", "oos_maker_ev_bp": 61.7, "oos_pf": 1.28},
        },
        "telemetry": {
            "basis_bps": basis_bps,
            "volume_ratio_72h": round(v_ratio, 3),
            "r24_pct": round(r24 * 100.0, 2),
        },
        "caveat": "Opt-in research module (audit a27033e). H_FUND_FADE_7D is short-tilted (L=17.4%); E_EMOTION_CONT (L=50.5%) & E_RETAIL_LS_FADE (L=48.3%) are balanced.",
    }
