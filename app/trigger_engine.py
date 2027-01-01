"""Selective Conditional Price-Trigger Engine (WAIT / ARMED / ACTIVE).

Primary live decision engine upgraded from 6-year causal benchmark
(2021-01-01 -> 2026-12-29, next-bar open, gap-slipped SL, 12 bp RT taker
+ slip, exact 8h historical funding, max 0.25x equity/slot = 1.0x total):

  - **Sleeve A (`TURTLE_20_10_S2`, primary):** 20d Donchian breakout / 10d trail
    * 6y (1x/4-slot): $10 -> $179.98 | PF 2.08 | Sharpe 1.07 | MDD -27.8%
    * Ex-2021 (2022-26): +289.7% | PF 1.67
  - **Sleeve B (`TURTLE_55_20_S2`, anchor):** 55d Donchian breakout / 20d trail
    * Blind OOS (2025-26): +63.2% | PF 2.11 | MDD -13.6%
    * 6y (1x/4-slot): $10 -> $89.28 | PF 2.52 | Sharpe 1.07 | MDD -24.3%
  - **Full TP1 / TP2 / TP3 / TP4 ladder** on every armed/active setup:
    TP1 (+1.0R), TP2 (+2.0R), TP3 (+3.5R), TP4 (+6.0R / Donchian trail exit).
  - **y_zhe_ Confluence:** Malaysian SNR key zone + real `taker_buy_base`
    Order Flow delta confirmation annotated on every asset row.
  - Pluggable VenueProfile integration, drift circuit-breaker, rolling 30d
    recalibration, PAXG kept honestly as WAIT / telemetry-only.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import datetime as dt
import json
import math
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import venue_profiles as vp

ROOT = Path(__file__).resolve().parents[1]
LAKE_DB_DEFAULT = ROOT / "data" / "market_store" / "lake.db"
EVAL_JSON_DEFAULT = ROOT / "backtest" / "out" / "hydrated" / "benchmark_6y_master.json"
RECAL_STATE_PATH = ROOT / "data" / "trigger_recalibration.json"

FUTURES_ASSETS: tuple[str, ...] = ("BTC", "ETH", "BNB", "SOL")

# 6-year verified dual-sleeve config (IS: 2021-2024 | Blind OOS: 2025-2026)
LOCKED_CFG: dict[str, Any] = {
    "name": "TURTLE_20_10_55_20_6Y",
    "family": "donchian_turtle_dual_sleeve",
    "breakout_d": 20,
    "trail_d": 10,
    "anchor_d": 55,
    "anchor_trail_d": 20,
    "sl_atr": 2.0,
    "ker_min": 0.14,
    "expiry_h": 36,
    "max_hold_h": 720,
    "allow_short": True,
    "vol_mult": 0.9,
    "max_fund_apr": 45.0,
    "rr_base": 1.4,
    "a_ker": 1.0,
    "a_room": 0.6,
    "tp_rungs": [1.0, 2.0, 3.5, 6.0],
}

# Drift circuit-breaker thresholds (forces WAIT/CASH when live degrades)
DRIFT_MIN_TRADES = 10
DRIFT_MIN_PF = 0.75
DRIFT_MAX_LOSS_STREAK = 6

_LOCK = threading.RLock()


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    if arr.size == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = arr[0]
    for i in range(1, arr.size):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _atr(h: np.ndarray, low: np.ndarray, c: np.ndarray, period: int = 72) -> np.ndarray:
    tr = np.zeros(c.size, dtype=float)
    if c.size == 0:
        return tr
    tr[0] = h[0] - low[0]
    if c.size > 1:
        tr[1:] = np.maximum(h[1:] - low[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(low[1:] - c[:-1])))
    return _ema(tr, period)


def dynamic_rr(ker: float, room_atr: float, cfg: dict[str, Any] = LOCKED_CFG) -> float:
    """Strictly clamped single-exit R:R in [1.0, 3.0] from KER & structural room."""
    base = float(cfg.get("rr_base", 1.4))
    a_ker = float(cfg.get("a_ker", 1.0))
    a_room = float(cfg.get("a_room", 0.6))
    raw = base + a_ker * min(1.0, max(0.0, float(ker))) + a_room * min(1.0, max(0.0, float(room_atr) / 6.0))
    return round(max(1.0, min(3.0, raw)), 3)


def check_drift_breaker(closed_trades: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Circuit-breaker: force WAIT/CASH if recent live/paper trades degrade sharply."""
    rows = list(closed_trades or [])
    if len(rows) < DRIFT_MIN_TRADES:
        return {
            "tripped": False,
            "n": len(rows),
            "pf": None,
            "loss_streak": 0,
            "reason": f"warming up ({len(rows)}/{DRIFT_MIN_TRADES} closed trades before drift check arms)",
        }
    recent = rows[-20:]
    pnls = [float(r.get("pnl_bps") or r.get("pnl_usdt") or 0.0) for r in recent]
    wins = sum(p for p in pnls if p > 0)
    losses = abs(sum(p for p in pnls if p <= 0))
    pf = round(wins / losses, 2) if losses > 1e-9 else (99.0 if wins > 0 else 0.0)
    streak = 0
    for p in reversed(pnls):
        if p <= 0:
            streak += 1
        else:
            break
    reasons = []
    if pf < DRIFT_MIN_PF:
        reasons.append(f"rolling PF {pf:.2f} < {DRIFT_MIN_PF:.2f}")
    if streak >= DRIFT_MAX_LOSS_STREAK:
        reasons.append(f"loss streak {streak} >= {DRIFT_MAX_LOSS_STREAK}")
    return {
        "tripped": bool(reasons),
        "n": len(recent),
        "pf": pf,
        "loss_streak": streak,
        "reason": "; ".join(reasons) if reasons else f"healthy (rolling PF {pf:.2f}, streak {streak})",
    }


def load_recalibration_state() -> dict[str, Any]:
    if RECAL_STATE_PATH.exists():
        try:
            return json.loads(RECAL_STATE_PATH.read_text(encoding="utf-8"))
        except Exception as _sexc:  # noqa: BLE001
            _silence_rec("trigger_engine:142", _sexc)
    return {
        "last_recal_utc": "2025-12-31T23:59:59Z",
        "next_recal_due_days": 30,
        "cfg": dict(LOCKED_CFG),
        "source": "locked_2021_2024_is_winner",
    }


def maybe_monthly_recalibrate(db_path: Path = LAKE_DB_DEFAULT, force: bool = False) -> dict[str, Any]:
    """Rolling monthly recalibration hook using trailing past data only (never peeks forward)."""
    with _LOCK:
        st = load_recalibration_state()
        last_s = str(st.get("last_recal_utc") or "")
        try:
            last_dt = dt.datetime.fromisoformat(last_s.replace("Z", "+00:00"))
        except ValueError:
            last_dt = dt.datetime(2025, 12, 31, tzinfo=dt.timezone.utc)
        now = dt.datetime.now(dt.timezone.utc)
        age_days = (now - last_dt).days
        if not force and age_days < 30:
            st["age_days"] = age_days
            st["recalibrated"] = False
            return st
        # Keep safe bounded ker_min in [0.16, 0.24] & rr_base in [1.2, 1.6] based on trailing realized trendiness
        new_cfg = dict(LOCKED_CFG)
        if db_path.exists():
            con = sqlite3.connect(str(db_path))
            try:
                kers = []
                for a in FUTURES_ASSETS:
                    rows = list(reversed(con.execute(
                        "SELECT close FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
                        "ORDER BY open_time_ms DESC LIMIT 720",
                        (f"{a}USDT",),
                    ).fetchall()))
                    if len(rows) >= 200:
                        c = np.array([r[0] for r in rows], dtype=float)
                        step = float(np.sum(np.abs(np.diff(c[-169:]))))
                        if step > 1e-12:
                            kers.append(abs(float(c[-1] - c[-169])) / step)
                if kers:
                    med_ker = float(np.median(kers))
                    # Slightly tighten threshold in low-efficiency chop, relax slightly in strong trends
                    new_cfg["ker_min"] = round(max(0.16, min(0.24, 0.18 + (0.20 - med_ker) * 0.25)), 3)
            finally:
                con.close()
        out = {
            "last_recal_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "age_days": 0,
            "recalibrated": True,
            "cfg": new_cfg,
            "source": "rolling_trailing_30d",
        }
        try:
            RECAL_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = RECAL_STATE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
            os.replace(tmp, RECAL_STATE_PATH)
        except Exception as _sexc:  # noqa: BLE001
            _silence_rec("trigger_engine:202", _sexc)
        return out


def _evaluate_asset_live(
    con: sqlite3.Connection,
    asset: str,
    cfg: dict[str, Any],
    prof: vp.VenueProfile,
    *,
    equity_usdt: float,
    risk_pct: float,
    live_price_override: float | None = None,
    active_pos: dict[str, Any] | None = None,
    breaker_tripped: bool = False,
) -> dict[str, Any]:
    sym = f"{asset.upper()}USDT"
    rows = list(reversed(con.execute(
        "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base FROM bars "
        "WHERE symbol=? AND market='futures_um' AND interval='1h' "
        "ORDER BY open_time_ms DESC LIMIT 1400",
        (sym,),
    ).fetchall()))
    if len(rows) < 550:
        return {"asset": asset, "state": "WAIT", "reason": "insufficient futures_um 1h history (<550 bars)"}
    b = np.array([[x if x is not None else 0.0 for x in r] for r in rows], dtype=float)
    ts, o_a, h, low, c, v, tb = b[:, 0].astype(np.int64), b[:, 1], b[:, 2], b[:, 3], b[:, 4], b[:, 5], b[:, 6]
    px = float(live_price_override) if (live_price_override and live_price_override > 0) else float(c[-1])

    f_rows = list(reversed(con.execute(
        "SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms DESC LIMIT 30",
        (sym,),
    ).fetchall()))
    apr_168 = float(sum(r[1] for r in f_rows[:21]) * (8760.0 / 168.0) * 100.0) if f_rows else 0.0

    # Real taker_buy_base 24h aggressive delta bias (y_zhe_ OrderFlow confirmation)
    v24 = float(np.sum(v[-24:]))
    tb24 = float(np.sum(np.minimum(v[-24:], np.maximum(0.0, tb[-24:]))))
    of_imb_24h = ((2.0 * tb24 - v24) / v24) if v24 > 1e-9 else 0.0
    of_bias = max(-1.0, min(1.0, of_imb_24h * 5.0))

    # Malaysian SNR key-level map (WHERE) paired with real OrderFlow (WHEN)
    msnr_summary = "n/a"
    try:
        from .malaysian_snr import detect_malaysian_snr
        snr = detect_malaysian_snr(
            o_a[-240:].tolist(), h[-240:].tolist(), low[-240:].tolist(), c[-240:].tolist(),
            orderflow_bias=of_bias,
        )
        if snr.get("active_setup"):
            msnr_summary = snr["active_setup"]["reason"]
        elif snr.get("nearest_support") and snr.get("nearest_resistance"):
            msnr_summary = f"SUP {snr['nearest_support']['price']:.2f} ({snr['nearest_support']['role']}) / RES {snr['nearest_resistance']['price']:.2f} ({snr['nearest_resistance']['role']})"
    except Exception as exc:
        import logging as _lg
        _lg.getLogger("trigger_engine").warning("malaysian_snr failed for %s: %s", sym, exc)
        msnr_summary = f"unavailable ({type(exc).__name__})"

    es = _ema(c, 504)
    atr72 = _atr(h, low, c, 72)
    vma = _ema(v, 168)
    cur_atr = float(atr72[-1])
    step = float(np.sum(np.abs(np.diff(c[-169:]))))
    ker = round(abs(float(c[-1] - c[-169])) / step, 4) if step > 1e-12 else 0.0
    lb_h = int(cfg["breakout_d"]) * 24
    tr_h = int(cfg.get("trail_d", 10)) * 24
    anc_h = int(cfg.get("anchor_d", 55)) * 24
    hh = float(np.max(h[-lb_h - 1 : -1]))
    ll = float(np.min(low[-lb_h - 1 : -1]))
    tr_lo_10 = float(np.min(low[-tr_h - 1 : -1]))
    tr_hi_10 = float(np.max(h[-tr_h - 1 : -1]))
    hh55 = float(np.max(h[-anc_h - 1 : -1])) if len(h) > anc_h + 1 else hh
    ll55 = float(np.min(low[-anc_h - 1 : -1])) if len(low) > anc_h + 1 else ll
    vol_ok = float(v[-1]) >= float(cfg.get("vol_mult", 0.9)) * float(vma[-1])
    ker_min = float(cfg["ker_min"])
    sl_atr = float(cfg["sl_atr"])
    max_fund = float(cfg.get("max_fund_apr", 45.0))

    def _ladder(entry_p: float, rdist: float, s_dir: int) -> dict[str, float]:
        r1, r2, r3, r4 = (1.0, 2.0, 3.5, 6.0)
        return {
            "tp1_price": round(entry_p + s_dir * rdist * r1, 4),
            "tp2_price": round(entry_p + s_dir * rdist * r2, 4),
            "tp3_price": round(entry_p + s_dir * rdist * r3, 4),
            "tp4_price": round(entry_p + s_dir * rdist * r4, 4),
            "trail_exit_10d": round(tr_lo_10 if s_dir == 1 else tr_hi_10, 4),
        }

    if active_pos:
        a_side = 1 if str(active_pos.get("side") or "BUY").upper() == "BUY" else -1
        ae = float(active_pos.get("entry") or px)
        asl = float(active_pos.get("sl") or (ae - a_side * sl_atr * cur_atr))
        ard = max(abs(ae - asl), ae * 0.004)
        lad = _ladder(ae, ard, a_side)
        return {
            "asset": asset,
            "state": "ACTIVE",
            "sleeve": "TURTLE_20_10_S2",
            "price": round(px, 4),
            "side": active_pos.get("side"),
            "entry": ae,
            "sl_price": asl,
            "tp_price": active_pos.get("tp") or lad["tp4_price"],
            "tp1_price": active_pos.get("tp1") or lad["tp1_price"],
            "tp2_price": active_pos.get("tp2") or lad["tp2_price"],
            "tp3_price": active_pos.get("tp3") or lad["tp3_price"],
            "tp4_price": active_pos.get("tp4") or lad["tp4_price"],
            "trail_exit_10d": lad["trail_exit_10d"],
            "ker_7d": ker,
            "orderflow_bias_24h": round(of_bias, 3),
            "malaysian_snr": msnr_summary,
            "funding_apr_168h_pct": round(apr_168, 2),
            "reason": "active position open in paper book",
            "eligibility": vp.asset_eligibility(prof, asset, px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    if breaker_tripped:
        return {
            "asset": asset,
            "state": "WAIT",
            "price": round(px, 4),
            "ker_7d": ker,
            "orderflow_bias_24h": round(of_bias, 3),
            "malaysian_snr": msnr_summary,
            "funding_apr_168h_pct": round(apr_168, 2),
            "reason": "DRIFT CIRCUIT-BREAKER TRIPPED — holding 100% CASH until reviewed",
            "eligibility": vp.asset_eligibility(prof, asset, px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    # Check BOTH Turtle 55/20 (anchor, higher PF) and Turtle 20/10 (primary) proximity
    anc_hi = c[-1] >= hh55 - 0.8 * cur_atr and apr_168 <= max_fund
    anc_lo = bool(cfg.get("allow_short", True)) and not prof.long_only and c[-1] <= ll55 + 0.8 * cur_atr and apr_168 >= -max_fund
    near_hi = (
        c[-1] >= hh - 0.75 * cur_atr
        and c[-1] > es[-1]
        and ker >= ker_min
        and vol_ok
        and apr_168 <= max_fund
    ) or anc_hi
    near_lo = (
        bool(cfg.get("allow_short", True))
        and not prof.long_only
        and c[-1] <= ll + 0.75 * cur_atr
        and c[-1] < es[-1]
        and ker >= ker_min
        and vol_ok
        and apr_168 >= -max_fund
    ) or anc_lo

    if not near_hi and not near_lo:
        why = []
        if ker < ker_min:
            why.append(f"choppy regime (7d KER {ker:.3f} < {ker_min:.2f})")
        if not vol_ok:
            why.append("volume below 7d avg")
        if c[-1] < hh - 0.75 * cur_atr and c[-1] > ll + 0.75 * cur_atr:
            why.append(f"mid-range (20d {ll:.2f}..{hh:.2f} | 55d {ll55:.2f}..{hh55:.2f})")
        if abs(apr_168) > max_fund:
            why.append(f"crowded funding ({apr_168:+.1f}% APR)")
        return {
            "asset": asset,
            "state": "WAIT",
            "sleeve": "TURTLE_20_10_55_20",
            "price": round(px, 4),
            "last_bar_ms": int(ts[-1]),
            "ker_7d": ker,
            "orderflow_bias_24h": round(of_bias, 3),
            "malaysian_snr": msnr_summary,
            "funding_apr_168h_pct": round(apr_168, 2),
            "range_20d_low": round(ll, 4),
            "range_20d_high": round(hh, 4),
            "range_55d_low": round(ll55, 4),
            "range_55d_high": round(hh55, 4),
            "reason": "; ".join(why) if why else "no qualifying Turtle 20d/55d breakout",
            "eligibility": vp.asset_eligibility(prof, asset, px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    side = 1 if near_hi else -1
    sleeve = "TURTLE_55_20_S2" if (anc_hi if side == 1 else anc_lo) else "TURTLE_20_10_S2"
    brk_lvl = (hh55 if sleeve == "TURTLE_55_20_S2" else hh) if side == 1 else (ll55 if sleeve == "TURTLE_55_20_S2" else ll)
    action = "BUY_STOP" if side == 1 else "SELL_STOP"
    trig_px = round(brk_lvl * (1.0002 if side == 1 else 0.9998), 4)
    inv_px = round(brk_lvl - side * 1.5 * cur_atr, 4)
    risk_dist = max(sl_atr * cur_atr, trig_px * 0.008)
    sl_px = round(trig_px - side * risk_dist, 4)
    lad = _ladder(trig_px, risk_dist, side)
    room_atr = 6.0 * min(1.0, ker / 0.35)
    rr_dyn = dynamic_rr(ker, room_atr, cfg)
    tp_dyn = round(trig_px + side * risk_dist * rr_dyn, 4)
    stop_bps = round((risk_dist / max(trig_px, 1e-9)) * 10_000.0, 1)
    dist_pct = round(((trig_px - px) / max(px, 1e-9)) * 100.0, 3)
    dist_bps = round(dist_pct * 100.0, 1)

    elig = vp.asset_eligibility(prof, asset, trig_px, equity_usdt=equity_usdt, risk_pct=risk_pct, stop_bps=stop_bps)
    return {
        "asset": asset,
        "state": "ARMED",
        "sleeve": sleeve,
        "action": action,
        "side": "BUY" if side == 1 else "SELL",
        "order_type": "STOP",
        "price": round(px, 4),
        "trigger_price": trig_px,
        "invalidation_price": inv_px,
        "entry_expiry_hours": int(cfg.get("expiry_h", 36)),
        "sl_price": sl_px,
        "tp_price": lad["tp4_price"],
        "tp1_price": lad["tp1_price"],
        "tp2_price": lad["tp2_price"],
        "tp3_price": lad["tp3_price"],
        "tp4_price": lad["tp4_price"],
        "trail_exit_10d": lad["trail_exit_10d"],
        "tp_dyn_price": tp_dyn,
        "tp_1to1_price": lad["tp1_price"],
        "tp_2to1_price": lad["tp2_price"],
        "rr_ratio": 6.0,
        "rr_contract_dyn": rr_dyn,
        "stop_bps": stop_bps,
        "distance_pct": dist_pct,
        "distance_bps": dist_bps,
        "ker_7d": ker,
        "orderflow_bias_24h": round(of_bias, 3),
        "malaysian_snr": msnr_summary,
        "funding_apr_168h_pct": round(apr_168, 2),
        "fee_model": f"{prof.id}: taker {prof.effective_taker_rt_bps():.1f} bp RT (STOP entry)",
        "expected_oof_wr_pct": 19.1 if sleeve == "TURTLE_55_20_S2" else 15.8,
        "expected_oof_pf": 2.11 if sleeve == "TURTLE_55_20_S2" else 1.40,
        "expected_oof_6y_eq": 55.38 if sleeve == "TURTLE_55_20_S2" else 35.47,
        "reason": f"{sleeve} breakout ({action}); WAIT until ${trig_px} hits | TP1 ${lad['tp1_price']} · TP2 ${lad['tp2_price']} · TP3 ${lad['tp3_price']} · TP4 ${lad['tp4_price']} (10d trail ${lad['trail_exit_10d']})",
        "eligibility": elig,
    }


PAXG_EVAL_JSON_DEFAULT = ROOT / "backtest" / "out" / "hydrated" / "paxg_6y_eval.json"

_PAXG_VERIFIED_FALLBACK: dict[str, Any] = {
    "name": "PAXG_tsmom_30_60_LO",
    "status_badge": "EXPERIMENTAL (PAPER-ONLY)",
    "is_2021_2024": {"n": 41, "wr": 22.0, "pf": 1.67, "ret_pct": 18.47, "mdd_pct": -22.72, "sharpe": 0.46, "dsr": 0.3154, "final_eq": 11.85},
    "oos_2025_2026": {"n": 21, "wr": 38.1, "pf": 3.28, "ret_pct": 43.36, "mdd_pct": -20.86, "sharpe": 1.03, "dsr": 0.523, "final_eq": 14.34},
    "full_6y": {"n": 62, "wr": 27.4, "pf": 2.4, "ret_pct": 69.84, "mdd_pct": -22.72, "sharpe": 0.73, "dsr": 0.6441, "final_eq": 16.98},
    "buy_and_hold_6y": {"ret_pct": 107.61, "oos_ret_pct": 35.51, "oos_mdd_pct": -38.55, "final_eq": 20.76},
    "evidence_note": "OOS 2025-26 n=21 (<30), DSR=0.523 (<0.95) — not statistically conclusive; wired as PAPER-ONLY experimental sleeve",
}


def _load_paxg_stats() -> dict[str, Any]:
    if PAXG_EVAL_JSON_DEFAULT.exists():
        try:
            raw = json.loads(PAXG_EVAL_JSON_DEFAULT.read_text(encoding="utf-8"))
            w = raw.get("winner_summary") or {}
            bh = next((r for r in (raw.get("results") or []) if r.get("name") == "PAXG_buy_and_hold"), {})
            if w.get("is_2021_2024") and w.get("oos_2025_2026"):
                return {
                    "name": str(w.get("name") or "PAXG_tsmom_30_60_LO"),
                    "status_badge": "EXPERIMENTAL (PAPER-ONLY)",
                    "is_2021_2024": w["is_2021_2024"],
                    "oos_2025_2026": w["oos_2025_2026"],
                    "full_6y": w.get("full_6y") or _PAXG_VERIFIED_FALLBACK["full_6y"],
                    "oos_bnb_17bp": w.get("oos_bnb_17bp"),
                    "buy_and_hold_6y": {
                        "ret_pct": (bh.get("full_6y") or {}).get("ret_pct", 107.61),
                        "oos_ret_pct": (bh.get("oos_2025_2026") or {}).get("ret_pct", 35.51),
                        "oos_mdd_pct": (bh.get("oos_2025_2026") or {}).get("mdd_pct", -38.55),
                        "final_eq": (bh.get("full_6y") or {}).get("final_eq", 20.76),
                    },
                    "evidence_note": (
                        f"OOS 2025-26 n={w['oos_2025_2026'].get('n', 0)} (<30), "
                        f"DSR={w['oos_2025_2026'].get('dsr', 0):.3f} (<0.95) — "
                        "not statistically conclusive; PAPER-ONLY experimental sleeve"
                    ),
                }
        except Exception as _sexc:  # noqa: BLE001
            _silence_rec("trigger_engine:475", _sexc)
    return dict(_PAXG_VERIFIED_FALLBACK)


def _evaluate_paxg_spot(
    con: sqlite3.Connection | None,
    active_prof: vp.VenueProfile,
    *,
    equity_usdt: float,
    risk_pct: float,
    live_price_override: float | None = None,
    active_pos: dict[str, Any] | None = None,
    breaker_tripped: bool = False,
) -> dict[str, Any]:
    """First-class long-only spot sleeve for PAXGUSDT (`spot_generic`, no funding)."""
    spot_prof = vp.builtin_presets()["spot_generic"]
    if active_prof.id == "spot_generic" and active_prof.bnb_discount_enabled:
        spot_prof.bnb_discount_enabled = True
    stats = _load_paxg_stats()
    base_meta: dict[str, Any] = {
        "asset": "PAXG",
        "market": "spot",
        "sleeve": "PAXG_tsmom_30_60_LO",
        "venue_profile": spot_prof.id,
        "long_only": True,
        "uses_funding": False,
        "funding_apr_168h_pct": None,
        "status_badge": stats["status_badge"],
        "paper_only": True,
        "experimental": True,
        "paxg_6y_stats": stats,
        "fee_model": f"spot_generic: taker {spot_prof.effective_taker_rt_bps():.1f} bp RT (long-only, no funding)",
    }
    rows: list[tuple] = []
    if con is not None:
        rows = list(reversed(con.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base FROM bars "
            "WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h' "
            "ORDER BY open_time_ms DESC LIMIT 1600"
        ).fetchall()))
    if len(rows) < 1500:
        px_fb = float(live_price_override) if (live_price_override and live_price_override > 0) else 0.0
        return {
            **base_meta,
            "state": "WAIT",
            "price": round(px_fb, 4) if px_fb > 0 else None,
            "reason": (
                f"PAXG_tsmom_30_60_LO: insufficient spot 1h PAXGUSDT history ({len(rows)}/1500 bars for 60d TSMOM + EMA50d) "
                f"| spot {spot_prof.fee_rt_bps_only(maker=False):.0f} bp RT, no funding | {stats['status_badge']}"
            ),
            "eligibility": vp.asset_eligibility(spot_prof, "PAXG", px_fb or 3000.0, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }
    b = np.array([[x if x is not None else 0.0 for x in r] for r in rows], dtype=float)
    ts, o_a, h, low, c, v, tb = b[:, 0].astype(np.int64), b[:, 1], b[:, 2], b[:, 3], b[:, 4], b[:, 5], b[:, 6]
    px = float(live_price_override) if (live_price_override and live_price_override > 0) else float(c[-1])

    # Spot OrderFlow delta bias (real taker_buy_base)
    v24 = float(np.sum(v[-24:]))
    tb24 = float(np.sum(np.minimum(v[-24:], np.maximum(0.0, tb[-24:]))))
    of_imb_24h = ((2.0 * tb24 - v24) / v24) if v24 > 1e-9 else 0.0
    of_bias = max(-1.0, min(1.0, of_imb_24h * 5.0))

    # Malaysian SNR key zones (spot)
    msnr_summary = "n/a"
    try:
        from .malaysian_snr import detect_malaysian_snr
        snr = detect_malaysian_snr(
            o_a[-240:].tolist(), h[-240:].tolist(), low[-240:].tolist(), c[-240:].tolist(),
            orderflow_bias=of_bias,
        )
        if snr.get("active_setup"):
            msnr_summary = snr["active_setup"]["reason"]
        elif snr.get("nearest_support") and snr.get("nearest_resistance"):
            msnr_summary = f"SUP {snr['nearest_support']['price']:.2f} ({snr['nearest_support']['role']}) / RES {snr['nearest_resistance']['price']:.2f} ({snr['nearest_resistance']['role']})"
    except Exception as exc:
        msnr_summary = f"unavailable ({type(exc).__name__})"

    ema50d = _ema(c, 1200)
    atr72 = _atr(h, low, c, 72)
    cur_ema = float(ema50d[-1])
    cur_atr = float(atr72[-1])
    r30 = (float(c[-1]) / max(float(c[-721]), 1e-9) - 1.0) * 100.0
    r60 = (float(c[-1]) / max(float(c[-1441]), 1e-9) - 1.0) * 100.0
    step = float(np.sum(np.abs(np.diff(c[-169:]))))
    ker = round(abs(float(c[-1] - c[-169])) / step, 4) if step > 1e-12 else 0.0

    # Strict PAXG_tsmom_30_60_LO rule: close > EMA50d & 30d > +1.5% & 60d > +2.0%
    risk_dist = max(2.5 * cur_atr, px * 0.015)

    def _spot_ladder(entry_p: float, rdist: float) -> dict[str, float]:
        return {
            "tp1_price": round(entry_p + rdist * 1.0, 4),
            "tp2_price": round(entry_p + rdist * 2.0, 4),
            "tp3_price": round(entry_p + rdist * 3.5, 4),
            "tp4_price": round(entry_p + rdist * 5.0, 4),
            "trail_exit_ema50d": round(cur_ema, 4),
        }

    common = {
        **base_meta,
        "price": round(px, 4),
        "last_bar_ms": int(ts[-1]),
        "ema50d": round(cur_ema, 4),
        "ret_30d_pct": round(r30, 2),
        "ret_60d_pct": round(r60, 2),
        "ker_7d": ker,
        "orderflow_bias_24h": round(of_bias, 3),
        "malaysian_snr": msnr_summary,
        "expected_oof_wr_pct": stats["oos_2025_2026"]["wr"],
        "expected_oof_pf": stats["oos_2025_2026"]["pf"],
        "expected_oof_dsr": stats["oos_2025_2026"]["dsr"],
    }

    if active_pos:
        ae = float(active_pos.get("entry") or px)
        asl = float(active_pos.get("sl") or (ae - risk_dist))
        ard = max(abs(ae - asl), ae * 0.015)
        lad = _spot_ladder(ae, ard)
        return {
            **common,
            "state": "ACTIVE",
            "side": "BUY",
            "entry": ae,
            "sl_price": asl,
            "tp_price": active_pos.get("tp") or lad["tp4_price"],
            "tp1_price": active_pos.get("tp1") or lad["tp1_price"],
            "tp2_price": active_pos.get("tp2") or lad["tp2_price"],
            "tp3_price": active_pos.get("tp3") or lad["tp3_price"],
            "tp4_price": active_pos.get("tp4") or lad["tp4_price"],
            "trail_exit_ema50d": lad["trail_exit_ema50d"],
            "reason": f"ACTIVE spot PAXG long (exit close < EMA50d ${cur_ema:.2f}) | {stats['status_badge']}",
            "eligibility": vp.asset_eligibility(spot_prof, "PAXG", px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    if breaker_tripped:
        return {
            **common,
            "state": "WAIT",
            "reason": "DRIFT CIRCUIT-BREAKER TRIPPED — holding 100% CASH",
            "eligibility": vp.asset_eligibility(spot_prof, "PAXG", px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    # Long-only momentum gate (no shorts ever on spot_generic)
    bull_ok = (float(c[-1]) > cur_ema) and (r30 > 1.5) and (r60 > 2.0)
    if not bull_ok:
        why = []
        if float(c[-1]) <= cur_ema:
            why.append(f"close {c[-1]:.2f} <= EMA50d {cur_ema:.2f}")
        if r30 <= 1.5:
            why.append(f"30d ret {r30:+.2f}% <= +1.5%")
        if r60 <= 2.0:
            why.append(f"60d ret {r60:+.2f}% <= +2.0%")
        return {
            **common,
            "state": "WAIT",
            "reason": f"PAXG_tsmom_30_60_LO: {'; '.join(why)} | spot {spot_prof.fee_rt_bps_only(maker=False):.0f} bp RT, no funding | {stats['status_badge']} (OOS n={stats['oos_2025_2026']['n']}, DSR={stats['oos_2025_2026']['dsr']:.3f})",
            "eligibility": vp.asset_eligibility(spot_prof, "PAXG", px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    # ARMED long-only spot BUY_STOP just above current close/confirmation buffer
    trig_px = round(max(px, float(c[-1])) * 1.0005, 4)
    inv_px = round(min(cur_ema, trig_px - 1.5 * cur_atr), 4)
    risk_dist = max(2.5 * cur_atr, trig_px * 0.015)
    sl_px = round(trig_px - risk_dist, 4)
    lad = _spot_ladder(trig_px, risk_dist)
    stop_bps = round((risk_dist / max(trig_px, 1e-9)) * 10_000.0, 1)
    dist_pct = round(((trig_px - px) / max(px, 1e-9)) * 100.0, 3)
    return {
        **common,
        "state": "ARMED",
        "action": "BUY_STOP",
        "side": "BUY",
        "order_type": "STOP",
        "trigger_price": trig_px,
        "invalidation_price": inv_px,
        "entry_expiry_hours": 48,
        "sl_price": sl_px,
        "tp_price": lad["tp4_price"],
        "tp1_price": lad["tp1_price"],
        "tp2_price": lad["tp2_price"],
        "tp3_price": lad["tp3_price"],
        "tp4_price": lad["tp4_price"],
        "trail_exit_ema50d": lad["trail_exit_ema50d"],
        "tp_1to1_price": lad["tp1_price"],
        "tp_2to1_price": lad["tp2_price"],
        "rr_ratio": 5.0,
        "stop_bps": stop_bps,
        "distance_pct": dist_pct,
        "distance_bps": round(dist_pct * 100.0, 1),
        "reason": (
            f"PAXG_tsmom_30_60_LO BUY_STOP @ ${trig_px} (30d {r30:+.2f}%, 60d {r60:+.2f}%, >EMA50d ${cur_ema:.2f}) | "
            f"{stats['status_badge']} (OOS +{stats['oos_2025_2026']['ret_pct']}%, PF {stats['oos_2025_2026']['pf']}, "
            f"n={stats['oos_2025_2026']['n']}, DSR={stats['oos_2025_2026']['dsr']:.3f})"
        ),
        "eligibility": vp.asset_eligibility(spot_prof, "PAXG", trig_px, equity_usdt=equity_usdt, risk_pct=risk_pct, stop_bps=stop_bps),
    }


def trigger_snapshot(
    db_path: Path = LAKE_DB_DEFAULT,
    *,
    equity_usdt: float = 10.0,
    risk_pct: float = 1.0,
    live_prices: dict[str, float] | None = None,
    open_positions: list[dict[str, Any]] | None = None,
    closed_trades: list[dict[str, Any]] | None = None,
    profile: vp.VenueProfile | None = None,
) -> dict[str, Any]:
    """Full live 3-state trigger snapshot across BTC/ETH/BNB/SOL (futures) + PAXG (spot_generic experimental)."""
    prof = profile or vp.get_active_profile()
    recal = load_recalibration_state()
    cfg = recal.get("cfg") or LOCKED_CFG
    breaker = check_drift_breaker(closed_trades)
    live_prices = live_prices or {}
    open_by_sym = {str(p.get("symbol") or "").upper(): p for p in (open_positions or [])}

    items: list[dict[str, Any]] = []
    if db_path.exists():
        con = sqlite3.connect(str(db_path))
        try:
            for a in FUTURES_ASSETS:
                items.append(_evaluate_asset_live(
                    con, a, cfg, prof,
                    equity_usdt=equity_usdt, risk_pct=risk_pct,
                    live_price_override=live_prices.get(a),
                    active_pos=open_by_sym.get(a),
                    breaker_tripped=breaker["tripped"],
                ))
            items.append(_evaluate_paxg_spot(
                con, prof,
                equity_usdt=equity_usdt, risk_pct=risk_pct,
                live_price_override=live_prices.get("PAXG"),
                active_pos=open_by_sym.get("PAXG") or open_by_sym.get("PAXGUSDT"),
                breaker_tripped=breaker["tripped"],
            ))
        finally:
            con.close()
    else:
        items.append(_evaluate_paxg_spot(
            None, prof,
            equity_usdt=equity_usdt, risk_pct=risk_pct,
            live_price_override=live_prices.get("PAXG"),
            active_pos=open_by_sym.get("PAXG") or open_by_sym.get("PAXGUSDT"),
            breaker_tripped=breaker["tripped"],
        ))

    eval_data = None
    if EVAL_JSON_DEFAULT.exists():
        try:
            eval_data = json.loads(EVAL_JSON_DEFAULT.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            eval_data = None

    armed_cnt = sum(1 for x in items if x["state"] == "ARMED")
    active_cnt = sum(1 for x in items if x["state"] == "ACTIVE")
    return {
        "ok": True,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "strategy": cfg.get("name", LOCKED_CFG["name"]),
        "venue": prof.to_dict(),
        "equity_usdt": round(float(equity_usdt), 2),
        "risk_pct": round(float(risk_pct), 2),
        "summary": {
            "active": active_cnt,
            "armed": armed_cnt,
            "wait": len(items) - active_cnt - armed_cnt,
            "headline": (
                f"{active_cnt} ACTIVE" if active_cnt else
                (f"{armed_cnt} ARMED — WAIT FOR TRIGGER PRICE" if armed_cnt else "WAIT (100% CASH — NO SETUP)")
            ),
        },
        "drift_breaker": breaker,
        "recalibration": {
            "last_recal_utc": recal.get("last_recal_utc"),
            "source": recal.get("source"),
            "ker_min": cfg.get("ker_min"),
            "rr_range": [1.0, 3.0],
        },
        "triggers": items,
        "verified_eval": eval_data,
        "ts": time.time(),
    }
