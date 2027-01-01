"""Live Intraday 2-4 Trades/Day Engine (`INTRADAY_NX_v1`).

Built from the 6-year (2021-2026) causal audit (`scripts/research_intraday_2to4_6y.py`,
digest `3a5d6846c8bfbe2e`, exact ascending `app.config.TF_MAX_DURATION_MIN` hard exits,
SL-first, exact 8h funding, Maker 4 bp RT vs Taker 12 bp RT honesty lenses).

ACTIVE_WEIGHTS (unchanged pending explicit weight-review approval; `TF5` = 12h target /
max `24h`, `2/d`, `R:R 2.0:1`, `n=4,338` Maker 4 bp RT):
  - NX_XS_LEADER_MOM (weight 0.40) : cross-sectional 24h leader vs laggard
      TF5 (max 24h, 2/d): WR 48.5%, PF 1.12, +15.7 bp (OOS +6.3), MonWR 54.2% (+9.47%/mo) KEEP
  - F_MOM_24H        (weight 0.25) : 24h vol-normalized momentum
      TF5 (max 24h, 2/d): WR 46.8%, PF 1.07, +10.9 bp (OOS +19.8), MonWR 52.8% (+6.58%/mo) KEEP
  - F_FUND_FADE      (weight 0.20) : 8h funding crowding fade
      TF5 (max 24h, 2/d): WR 47.6%, PF 1.01, +1.3 bp (OOS +12.0), MonWR 47.2% (+0.78%/mo) DISABLE*
  - F_OF_CONT        (weight 0.15) : real `taker_buy_base` delta continuation
      TF5 (max 24h, 2/d): WR 47.9%, PF 1.05, +7.9 bp (OOS +2.9), MonWR 61.1% (+4.76%/mo) KEEP
  - Combined `INTRADAY_NX_v1`: WR 46.6%, PF 1.06, +9.4 bp (OOS +17.3), MonWR 59.7% (+5.65%/mo) KEEP
  (*Flagged for review: stayed +11.7 bp in `reference_36h_legacy`, dipped to +1.3 bp at 24h.)

DISABLED (weight 0.00 — proven negative expectancy on daily & monthly horizons):
  - F_MR_24H_FADE, F_MR_6H_FADE, F_OF_FADE, F_VOL_SHOCK_FADE,
    NX_XS_LAGGARD_MR, COMBO_FADE_NEXUS

Honest execution note:
  - PAXG is strictly excluded from crypto-beta shorts/rankings (`spot_generic` long-only).
  - Under Taker 12 bp RT, `tf1`–`tf4` lose or barely break even; only `tf5` (24h) is
    marginally positive (+1.4 bp blend, PF 1.01). Use POST-ONLY MAKER LIMIT entries (4 bp RT).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    INTRADAY_MAX_TRADES_PER_DAY,
    INTRADAY_MIN_TRADES_PER_DAY,
    TF_MAX_DURATION_MIN,
    TF_MAX_DURATION_MULT,
    TIMEFRAMES,
)
from .tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT

ACTIVE_WEIGHTS: dict[str, float] = {
    "NX_XS_LEADER_MOM": 0.40,
    "F_MOM_24H":        0.25,
    "F_FUND_FADE":      0.20,
    "F_OF_CONT":        0.15,
}
DISABLED_COMPONENTS: tuple[str, ...] = (
    "F_MR_24H_FADE",
    "F_MR_6H_FADE",
    "F_OF_FADE",
    "F_VOL_SHOCK_FADE",
    "NX_XS_LAGGARD_MR",
    "COMBO_FADE_NEXUS",
)


def compute_intraday_rankings(
    *,
    tf: str = "tf5",
    lake_db: Path = LAKE_DB_DEFAULT,
    basket_db: Path = BASKET_DB_DEFAULT,
) -> dict[str, Any]:
    """Rank all 9 liquid USD-M perps using the 4 proven positive-expectancy intraday factors."""
    tf_k = str(tf or "tf5").strip().lower()
    if tf_k not in TIMEFRAMES:
        tf_k = "tf5"
    tf_min = int(TIMEFRAMES[tf_k]["minutes"])
    max_min = int(TF_MAX_DURATION_MIN[tf_k])
    max_mult = float(TF_MAX_DURATION_MULT[tf_k])
    max_h = max(1, max_min // 60)

    loaded: dict[str, dict[str, Any]] = {}
    for sym in BASKET9:
        db = lake_db if sym in CORE4 else basket_db
        if not db.exists():
            continue
        con = sqlite3.connect(str(db))
        try:
            rows = list(reversed(con.execute(
                "SELECT open_time_ms, high, low, close, volume, taker_buy_base "
                "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
                "ORDER BY open_time_ms DESC LIMIT 400",
                (sym,),
            ).fetchall()))
            frows = list(reversed(con.execute(
                "SELECT open_time_ms, funding_rate FROM funding "
                "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms DESC LIMIT 42",
                (sym,),
            ).fetchall()))
        finally:
            con.close()
        if len(rows) < 200:
            continue
        a = np.array([[float(x) if (x is not None and math.isfinite(float(x))) else 0.0 for x in r] for r in rows], dtype=np.float64)
        h, lo, c, v, tb = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
        if c[-1] <= 0:
            continue
        lr = np.diff(np.log(np.maximum(c, 1e-12)))
        vol24 = max(1e-5, float(np.std(lr[-24:]))) if len(lr) >= 24 else 0.01
        r24 = math.log(max(c[-1], 1e-12) / max(c[-25], 1e-12))
        prev_c = np.concatenate(([c[0]], c[:-1]))
        tr = np.maximum(h - lo, np.maximum(np.abs(h - prev_c), np.abs(lo - prev_c))) / np.maximum(prev_c, 1e-12)
        atr24 = max(1e-5, float(np.mean(tr[-24:])))

        delta = np.divide(2.0 * tb - v, v, out=np.zeros_like(v), where=v > 1e-12)
        cs_d = np.concatenate(([0.0], np.cumsum(np.nan_to_num(delta, nan=0.0))))
        of6_series = (cs_d[6:] - cs_d[:-6]) / 6.0
        of6_base = of6_series[-min(168, len(of6_series)):]
        of6_sd = max(1e-6, float(np.std(of6_base)))
        of_cont = (float(of6_series[-1]) - float(np.mean(of6_base))) / of6_sd

        fr = [float(r[1]) for r in frows if r[1] is not None and math.isfinite(float(r[1])) and abs(float(r[1])) < 0.05]
        if len(fr) >= 6:
            f_sd = max(1e-7, float(np.std(fr)))
            fund_fade = -float(np.mean(fr[-21:])) / f_sd
        else:
            fund_fade = 0.0

        loaded[sym] = {
            "asset": sym.replace("USDT", ""),
            "price": float(c[-1]),
            "r24": r24,
            "vol24": vol24,
            "atr24": atr24,
            "mom24": r24 / (vol24 * math.sqrt(24.0)),
            "of_cont": of_cont,
            "fund_fade": fund_fade,
        }

    if not loaded:
        return {"ok": False, "error": "no futures_um bars available", "picks": [], "items": []}

    mean_r24 = float(np.mean([d["r24"] for d in loaded.values()]))
    items: list[dict[str, Any]] = []
    for sym, d in loaded.items():
        xs_leader = (d["r24"] - mean_r24) / (d["vol24"] * math.sqrt(24.0))
        comp = (
            ACTIVE_WEIGHTS["NX_XS_LEADER_MOM"] * math.tanh(xs_leader * 0.65)
            + ACTIVE_WEIGHTS["F_MOM_24H"] * math.tanh(d["mom24"] * 0.60)
            + ACTIVE_WEIGHTS["F_FUND_FADE"] * math.tanh(d["fund_fade"] * 0.50)
            + ACTIVE_WEIGHTS["F_OF_CONT"] * math.tanh(d["of_cont"] * 0.60)
        )
        side = 1 if comp >= 0 else -1
        px = d["price"]
        sl_pct = max(0.006, min(0.06, d["atr24"] * math.sqrt(max_h) * 0.75))
        rr = 2.0 if tf_k in ("tf4", "tf5") else 1.5
        from .config_schema import route_venue_profile
        vp = route_venue_profile(sym)
        maker_rt_bps = float(vp.effective_maker_rt_bps())
        maker_leg_frac = (maker_rt_bps / 2.0) / 1e4
        # Post-only maker entry offset (one maker leg inside price)
        maker_entry = px * (1.0 - side * maker_leg_frac)
        sl_px = maker_entry * (1.0 - side * sl_pct)
        tp_px = maker_entry * (1.0 + side * rr * sl_pct)
        items.append({
            "symbol": sym,
            "asset": d["asset"],
            "price": round(px, 6),
            "side": "BUY" if side > 0 else "SELL",
            "score": round(comp, 4),
            "abs_score": round(abs(comp), 4),
            "order_type": f"LIMIT_MAKER (post-only, {maker_rt_bps:g} bp RT)",
            "venue_id": vp.id,
            "maker_rt_bps": maker_rt_bps,
            "entry": round(maker_entry, 6),
            "sl": round(sl_px, 6),
            "tp": round(tp_px, 6),
            "rr": rr,
            "sl_bps": round(sl_pct * 1e4, 1),
            "target_duration_min": tf_min,
            "max_duration_min": max_min,
            "max_duration_mult": max_mult,
            "factors": {
                "NX_XS_LEADER_MOM": round(xs_leader, 3),
                "F_MOM_24H": round(d["mom24"], 3),
                "F_FUND_FADE": round(d["fund_fade"], 3),
                "F_OF_CONT": round(d["of_cont"], 3),
            },
        })

    items.sort(key=lambda x: -x["abs_score"])
    picks = items[:INTRADAY_MAX_TRADES_PER_DAY]

    # Attach latest 6Y empirical audit JSON if present
    audit_path = Path(__file__).resolve().parents[1] / "backtest" / "out" / "hydrated" / "research_intraday_2to4_6y.json"
    audit = None
    if audit_path.exists():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            import logging
            logging.getLogger(__name__).warning("intraday audit load failed (%s): %s", audit_path, exc)
            audit = None

    return {
        "ok": True,
        "engine": "INTRADAY_NX_v1",
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "tf": tf_k,
        "target_duration_min": tf_min,
        "max_duration_mult": max_mult,
        "max_duration_min": max_min,
        "daily_quota": {"min": INTRADAY_MIN_TRADES_PER_DAY, "max": INTRADAY_MAX_TRADES_PER_DAY},
        "active_weights": ACTIVE_WEIGHTS,
        "disabled_components": list(DISABLED_COMPONENTS),
        "execution_note": "Maker post-only limit entries (4 bp RT) required for 2-4/day intraday edge; Taker 12 bp RT breaks even or loses.",
        "picks": picks,
        "items": items,
        "audit_6y": audit,
    }
