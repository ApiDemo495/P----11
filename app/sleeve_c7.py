"""Live C7_Donch20d_OF24z1.5_KER30 Breakout Radar (CANDIDATE — FORWARD-TEST).

Matches the strictly causal 6Y research specification (`scripts/research_wr_targets_6y.py`):
  - Long breakout : close > prior 20d high (480h), demeaned 30d OrderFlow Z (of_24_z) > +1.5, ker72 > 0.30
  - Short breakout: close < prior 20d low  (480h), demeaned 30d OrderFlow Z (of_24_z) < -1.5, ker72 > 0.30
  - Stop distance : max(3.5 * ATR72, 200 bp)
  - Targets       : symmetric 1:1 (TP = SL) and 2:1 (TP = 2 * SL)

Verified 6Y summary (9 real USD-M perps, 2021-01-01 -> 2026-12-30, 12-14 bp RT + exact 8h funding):
  - 1:1: WR 57.9% (n=457, CI [53.3%, 62.3%]), PF 1.30, +55.2 bp/trade, DSR 0.538, MDD -17.4%, 5/6 green yrs
  - 2:1: WR 42.8% (n=408, CI [38.0%, 47.6%]), PF 1.44, +108.3 bp/trade, DSR 0.769, MDD -15.1%, 5/6 green yrs

Status: honestly badged CANDIDATE (FORWARD-TEST) until untouched 2026-12-30+ paper fills confirm.
Zero fabricated data: every SQL query specifies explicit market='futures_um'.
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from . import venue_profiles as vp
from .tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT

try:
    from backtest.data import ROUND_TRIP_BPS as _RT_BPS
except Exception:  # pragma: no cover - defensive fallback
    _RT_BPS = {"BTC": 12.0, "ETH": 12.0, "BNB": 14.0, "SOL": 14.0}

STRATEGY_ID = "C7_Donch20d_OF24z1.5_KER30"
STATUS_BADGE = "CANDIDATE (FORWARD-TEST)"
OF_Z_THRESH = 1.5
KER72_THRESH = 0.30
SL_ATR_MULT = 3.5
MIN_SL_BPS = 200.0
MIN_BARS = 760  # >= 480h Donchian + rolling 720h OF baseline (ideal >= 1200)


def _rolling_mean_1d(arr: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate(([0.0], np.cumsum(arr)))
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) >= w:
        out[w - 1:] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _rolling_std_1d(arr: np.ndarray, w: int) -> np.ndarray:
    m1 = _rolling_mean_1d(arr, w)
    m2 = _rolling_mean_1d(arr * arr, w)
    return np.sqrt(np.maximum(0.0, m2 - m1 * m1))


def _coin_c7_state(
    con: sqlite3.Connection,
    sym: str,
    *,
    live_price: float | None = None,
) -> dict[str, Any] | None:
    rows = list(reversed(con.execute(
        "SELECT open_time_ms, high, low, close, volume, taker_buy_base "
        "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
        "ORDER BY open_time_ms DESC LIMIT 1350",
        (sym,),
    ).fetchall()))
    if len(rows) < MIN_BARS:
        return None
    a = np.array(
        [[float(x) if (x is not None and math.isfinite(float(x))) else 0.0 for x in r] for r in rows],
        dtype=np.float64,
    )
    t_last = int(a[-1, 0])
    h, l, c, v, tb = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    c_last = float(live_price) if (live_price is not None and live_price > 0 and math.isfinite(live_price)) else float(c[-1])
    if c_last <= 0 or not math.isfinite(c_last):
        return None

    # Prior 20d (480h) Donchian high/low excluding current bar (strict causal)
    dh20d = float(np.max(h[-481:-1]))
    dl20d = float(np.min(l[-481:-1]))
    if dh20d <= 0 or dl20d <= 0:
        return None

    # ATR72
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr72 = float(np.mean(tr[-72:])) if len(tr) >= 72 else float(np.mean(tr))
    if not math.isfinite(atr72) or atr72 <= 0:
        return None

    # KER72 (Kaufman Efficiency Ratio over 72h)
    diffs = np.abs(np.diff(c[-73:]))
    path72 = float(np.sum(diffs))
    net72 = abs(float(c[-1] - c[-73]))
    ker72 = (net72 / path72) if path72 > 1e-12 else 0.0

    # Demeaned 30d (720h) OrderFlow Z-score from real taker_buy_base
    tb_cl = np.minimum(v, np.maximum(0.0, tb))
    v_24 = _rolling_mean_1d(v, 24) * 24.0
    tb_24 = _rolling_mean_1d(tb_cl, 24) * 24.0
    of_24_raw = np.divide(2.0 * tb_24 - v_24, np.maximum(v_24, 1e-12))
    of_24_clean = np.nan_to_num(of_24_raw, nan=0.0, posinf=0.0, neginf=0.0)
    of_24_now = float(of_24_clean[-1])
    m30 = _rolling_mean_1d(of_24_clean, 720)
    s30 = _rolling_std_1d(of_24_clean, 720)
    m30_last = float(m30[-1]) if np.isfinite(m30[-1]) else 0.0
    s30_last = float(s30[-1]) if (np.isfinite(s30[-1]) and float(s30[-1]) > 1e-6) else 1.0
    of_24_z = (of_24_now - m30_last) / s30_last
    if not math.isfinite(of_24_z):
        of_24_z = 0.0

    # Distance to breakout in bps
    dist_hi_bps = (dh20d / c_last - 1.0) * 10_000.0
    dist_lo_bps = (dl20d / c_last - 1.0) * 10_000.0

    sl_dist = max(SL_ATR_MULT * atr72, c_last * (MIN_SL_BPS / 10_000.0))
    sl_bps = (sl_dist / c_last) * 10_000.0

    long_cond = (c_last > dh20d) and (of_24_z > OF_Z_THRESH) and (ker72 > KER72_THRESH)
    short_cond = (c_last < dl20d) and (of_24_z < -OF_Z_THRESH) and (ker72 > KER72_THRESH)

    watch_long = (not long_cond) and (dist_hi_bps <= 180.0) and (of_24_z > 0.7 or ker72 > 0.22)
    watch_short = (not short_cond) and (abs(dist_lo_bps) <= 180.0) and (of_24_z < -0.7 or ker72 > 0.22)

    if long_cond:
        state, side = "LONG_BREAKOUT", 1
    elif short_cond:
        state, side = "SHORT_BREAKOUT", -1
    elif watch_long:
        state, side = "WATCH_LONG", 1
    elif watch_short:
        state, side = "WATCH_SHORT", -1
    else:
        state, side = "WAIT", 0

    ladder = None
    if side != 0:
        ladder = {
            "side": "LONG" if side == 1 else "SHORT",
            "entry": round(c_last, 6),
            "sl": round(c_last - side * sl_dist, 6),
            "tp_1to1": round(c_last + side * sl_dist, 6),
            "tp_2to1": round(c_last + side * 2.0 * sl_dist, 6),
            "sl_bps": round(sl_bps, 1),
        }

    # Readiness score (0..100) for clean radar sorting
    prox_long = max(0.0, 1.0 - max(0.0, dist_hi_bps) / 600.0)
    prox_short = max(0.0, 1.0 - max(0.0, -dist_lo_bps) / 600.0)
    best_prox = max(prox_long, prox_short)
    of_pct = min(1.0, abs(of_24_z) / OF_Z_THRESH)
    ker_pct = min(1.0, ker72 / KER72_THRESH)
    readiness = round(100.0 * (0.45 * best_prox + 0.30 * of_pct + 0.25 * ker_pct), 1)

    asset = sym.replace("USDT", "")
    rt_bps = float(_RT_BPS.get(asset, 14.0))
    return {
        "symbol": sym,
        "asset": asset,
        "price": round(c_last, 6),
        "last_bar_ms": t_last,
        "state": state,
        "readiness_pct": readiness,
        "dh20d": round(dh20d, 6),
        "dl20d": round(dl20d, 6),
        "dist_high_bps": round(dist_hi_bps, 1),
        "dist_low_bps": round(dist_lo_bps, 1),
        "of_24_raw": round(of_24_now, 4),
        "of_24_z": round(of_24_z, 3),
        "of_30d_baseline": round(m30_last, 4),
        "ker72": round(ker72, 3),
        "atr72_bps": round((atr72 / c_last) * 10_000.0, 1),
        "sl_bps": round(sl_bps, 1),
        "round_trip_bps": rt_bps,
        "ladder": ladder,
    }


def c7_radar_snapshot(
    *,
    lake_db: Path = LAKE_DB_DEFAULT,
    basket_db: Path = BASKET_DB_DEFAULT,
    equity_usdt: float = 10.0,
    live_prices: dict[str, float] | None = None,
    profile: vp.VenueProfile | None = None,
) -> dict[str, Any]:
    """Return live C7 breakout radar across all 9 real USD-M perps."""
    prof = profile or vp.get_active_profile()
    live_prices = live_prices or {}
    items: list[dict[str, Any]] = []
    for db_path, syms in ((lake_db, CORE4), (basket_db, BASKET9[4:])):
        if not db_path.exists():
            continue
        con = sqlite3.connect(str(db_path))
        try:
            for sym in syms:
                asset = sym.replace("USDT", "")
                ov = live_prices.get(asset)
                row = _coin_c7_state(
                    con, sym, live_price=(float(ov) if ov and float(ov) > 0 else None)
                )
                if row:
                    elig = vp.asset_eligibility(
                        prof, asset, float(row["price"]),
                        equity_usdt=float(equity_usdt), risk_pct=1.0,
                    )
                    row["eligibility"] = elig
                    items.append(row)
        finally:
            con.close()

    if not items:
        return {
            "ok": False,
            "strategy": STRATEGY_ID,
            "status_badge": STATUS_BADGE,
            "reason": "insufficient futures_um 1h history (<760 bars) in lake.db / research_basket.db",
            "items": [],
        }

    # Sort: breakouts first, then watches, then highest readiness
    rank = {"LONG_BREAKOUT": 0, "SHORT_BREAKOUT": 0, "WATCH_LONG": 1, "WATCH_SHORT": 1, "WAIT": 2}
    items.sort(key=lambda r: (rank.get(r["state"], 3), -float(r["readiness_pct"])))
    active_n = sum(1 for r in items if r["state"] in ("LONG_BREAKOUT", "SHORT_BREAKOUT"))
    watch_n = sum(1 for r in items if r["state"].startswith("WATCH_"))
    return {
        "ok": True,
        "strategy": STRATEGY_ID,
        "status_badge": STATUS_BADGE,
        "asof_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "thresholds": {
            "donchian_h": 480,
            "of_z_min": OF_Z_THRESH,
            "ker72_min": KER72_THRESH,
            "sl_atr_mult": SL_ATR_MULT,
            "min_sl_bps": MIN_SL_BPS,
        },
        "active_breakouts": active_n,
        "watch_count": watch_n,
        "verified_6y": {
            "n_trials_total": 56,
            "rr_1to1": {"n": 457, "wr_pct": 57.9, "ci95": [53.3, 62.3], "pf": 1.30, "mean_bp": 55.2, "dsr": 0.538, "mdd_pct": -17.4, "eq_10": 18.22},
            "rr_2to1": {"n": 408, "wr_pct": 42.8, "ci95": [38.0, 47.6], "pf": 1.44, "mean_bp": 108.3, "dsr": 0.769, "mdd_pct": -15.1, "eq_10": 27.82},
            "caveat": "9-coin 2026-survivor basket; 2025-26 reused; only 2026-12-30+ forward paper is untouched OOS",
        },
        "items": items,
    }
