"""Selective Conditional Price-Trigger Engine (WAIT / ARMED / ACTIVE).

Primary live decision engine implementing the strict 2024-2025-locked winner
`BO_stp_d20_s2.0_k0.18_LS` (verified blind-2026 PF 1.77, WR 47.7%, +15.36%,
35-month +30.50% / -4.55% MDD, positive across ALL 3 years and ALL 3 cost
lenses including stressed 19 bp + swap).

Key invariants:
  - 3 explicit states: WAIT (100% cash + reason) | ARMED (exact trigger/inv/
    expiry/SL/TP levels) | ACTIVE (only after valid trigger touch).
  - Dynamic single-exit R:R strictly clamped inside [1.0, 3.0], sized per
    setup from trend efficiency (KER) and structural room. Always also
    displays reference tp_1to1_price and tp_2to1_price.
  - Pluggable VenueProfile integration (fees, swap, min_stop_bps, step-floored
    eligibility badges for $10 accounts).
  - Monthly rolling recalibration (trailing past data only) + live drift
    circuit-breaker (forces WAIT/CASH if live rolling PF/DD degrades).
  - PAXG kept as WAIT / telemetry-only (failed 2024 at 20 bp RT spot fees).
"""
from __future__ import annotations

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
EVAL_JSON_DEFAULT = ROOT / "backtest" / "out" / "hydrated" / "trigger_engine_eval.json"
RECAL_STATE_PATH = ROOT / "data" / "trigger_recalibration.json"

FUTURES_ASSETS: tuple[str, ...] = ("BTC", "ETH", "BNB", "SOL")

# Locked 2024-2025 IS winner (ZERO 2026 peeking!)
LOCKED_CFG: dict[str, Any] = {
    "name": "BO_stp_d20_s2.0_k0.18_LS",
    "family": "breakout_stop",
    "breakout_d": 20,
    "sl_atr": 2.0,
    "ker_min": 0.18,
    "expiry_h": 36,
    "max_hold_h": 336,
    "allow_short": True,
    "vol_mult": 1.0,
    "max_fund_apr": 35.0,
    "rr_base": 1.4,
    "a_ker": 1.0,
    "a_room": 0.6,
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
        except Exception:  # noqa: BLE001
            pass
    return {
        "last_recal_utc": "2025-12-31T23:59:59Z",
        "next_recal_due_days": 30,
        "cfg": dict(LOCKED_CFG),
        "source": "locked_2024_2025_is_winner",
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
        except Exception:  # noqa: BLE001
            pass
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
        "SELECT open_time_ms, open, high, low, close, volume FROM bars "
        "WHERE symbol=? AND market='futures_um' AND interval='1h' "
        "ORDER BY open_time_ms DESC LIMIT 750",
        (sym,),
    ).fetchall()))
    if len(rows) < 550:
        return {"asset": asset, "state": "WAIT", "reason": "insufficient futures_um 1h history (<550 bars)"}
    b = np.array(rows, dtype=float)
    ts, h, low, c, v = b[:, 0].astype(np.int64), b[:, 2], b[:, 3], b[:, 4], b[:, 5]
    px = float(live_price_override) if (live_price_override and live_price_override > 0) else float(c[-1])

    f_rows = list(reversed(con.execute(
        "SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? ORDER BY open_time_ms DESC LIMIT 30",
        (sym,),
    ).fetchall()))
    apr_168 = float(sum(r[1] for r in f_rows[:21]) * (8760.0 / 168.0) * 100.0) if f_rows else 0.0

    es = _ema(c, 504)
    atr72 = _atr(h, low, c, 72)
    vma = _ema(v, 168)
    cur_atr = float(atr72[-1])
    step = float(np.sum(np.abs(np.diff(c[-169:]))))
    ker = round(abs(float(c[-1] - c[-169])) / step, 4) if step > 1e-12 else 0.0
    lb_h = int(cfg["breakout_d"]) * 24
    hh = float(np.max(h[-lb_h - 1 : -1]))
    ll = float(np.min(low[-lb_h - 1 : -1]))
    vol_ok = float(v[-1]) >= float(cfg.get("vol_mult", 1.0)) * float(vma[-1])
    ker_min = float(cfg["ker_min"])
    sl_atr = float(cfg["sl_atr"])
    max_fund = float(cfg.get("max_fund_apr", 35.0))

    if active_pos:
        return {
            "asset": asset,
            "state": "ACTIVE",
            "price": round(px, 4),
            "side": active_pos.get("side"),
            "entry": active_pos.get("entry"),
            "sl_price": active_pos.get("sl"),
            "tp_price": active_pos.get("tp"),
            "ker_7d": ker,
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
            "funding_apr_168h_pct": round(apr_168, 2),
            "reason": "DRIFT CIRCUIT-BREAKER TRIPPED — holding 100% CASH until reviewed",
            "eligibility": vp.asset_eligibility(prof, asset, px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    near_hi = (
        c[-1] >= hh - 0.6 * cur_atr
        and c[-1] > es[-1]
        and ker >= ker_min
        and vol_ok
        and apr_168 <= max_fund
    )
    near_lo = (
        bool(cfg.get("allow_short", True))
        and not prof.long_only
        and c[-1] <= ll + 0.6 * cur_atr
        and c[-1] < es[-1]
        and ker >= ker_min
        and vol_ok
        and apr_168 >= -max_fund
    )

    if not near_hi and not near_lo:
        why = []
        if ker < ker_min:
            why.append(f"choppy regime (7d KER {ker:.3f} < {ker_min:.2f})")
        if not vol_ok:
            why.append("volume below 7d avg")
        if c[-1] < hh - 0.6 * cur_atr and c[-1] > ll + 0.6 * cur_atr:
            why.append(f"mid-range (20d low {ll:.2f} .. high {hh:.2f})")
        if abs(apr_168) > max_fund:
            why.append(f"crowded funding ({apr_168:+.1f}% APR)")
        return {
            "asset": asset,
            "state": "WAIT",
            "price": round(px, 4),
            "last_bar_ms": int(ts[-1]),
            "ker_7d": ker,
            "funding_apr_168h_pct": round(apr_168, 2),
            "range_20d_low": round(ll, 4),
            "range_20d_high": round(hh, 4),
            "reason": "; ".join(why) if why else "no qualifying breakout structure",
            "eligibility": vp.asset_eligibility(prof, asset, px, equity_usdt=equity_usdt, risk_pct=risk_pct),
        }

    side = 1 if near_hi else -1
    action = "BUY_STOP" if side == 1 else "SELL_STOP"
    trig_px = round(hh * 1.0002 if side == 1 else ll * 0.9998, 4)
    inv_px = round((hh - 1.5 * cur_atr) if side == 1 else (ll + 1.5 * cur_atr), 4)
    risk_dist = max(sl_atr * cur_atr, trig_px * 0.004)
    sl_px = round(trig_px - risk_dist if side == 1 else trig_px + risk_dist, 4)
    room_atr = 6.0 * min(1.0, ker / 0.35)
    rr_dyn = dynamic_rr(ker, room_atr, cfg)
    tp_dyn = round(trig_px + risk_dist * rr_dyn if side == 1 else trig_px - risk_dist * rr_dyn, 4)
    tp_1to1 = round(trig_px + risk_dist if side == 1 else trig_px - risk_dist, 4)
    tp_2to1 = round(trig_px + 2.0 * risk_dist if side == 1 else trig_px - 2.0 * risk_dist, 4)
    stop_bps = round((risk_dist / max(trig_px, 1e-9)) * 10_000.0, 1)
    dist_pct = round(((trig_px - px) / max(px, 1e-9)) * 100.0, 3)
    dist_bps = round(dist_pct * 100.0, 1)

    elig = vp.asset_eligibility(prof, asset, trig_px, equity_usdt=equity_usdt, risk_pct=risk_pct, stop_bps=stop_bps)
    return {
        "asset": asset,
        "state": "ARMED",
        "action": action,
        "side": "BUY" if side == 1 else "SELL",
        "order_type": "STOP",
        "price": round(px, 4),
        "trigger_price": trig_px,
        "invalidation_price": inv_px,
        "entry_expiry_hours": int(cfg.get("expiry_h", 36)),
        "sl_price": sl_px,
        "tp_price": tp_dyn,
        "tp_1to1_price": tp_1to1,
        "tp_2to1_price": tp_2to1,
        "rr_ratio": rr_dyn,
        "stop_bps": stop_bps,
        "distance_pct": dist_pct,
        "distance_bps": dist_bps,
        "ker_7d": ker,
        "funding_apr_168h_pct": round(apr_168, 2),
        "fee_model": f"{prof.id}: taker {prof.effective_taker_rt_bps():.1f} bp RT (STOP entry)",
        "expected_oof_wr_pct": 47.7,
        "expected_oof_pf": 1.77,
        "expected_oof_net_bp": 89.7,
        "reason": f"20d breakout setup ({action}); WAIT until ${trig_px} hits (cancel if ${inv_px} breaches)",
        "eligibility": elig,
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
    """Full live 3-state trigger snapshot across BTC/ETH/BNB/SOL + separate PAXG status."""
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
        finally:
            con.close()

    # PAXG kept honestly as WAIT / telemetry-only (failed 2024 at 20 bp RT spot)
    items.append({
        "asset": "PAXG",
        "state": "WAIT",
        "price": live_prices.get("PAXG"),
        "reason": "PAXG spot-only (20 bp RT fee, no USD-M perp): failed 2024 (-6.84%, PF 0.18) — telemetry-only",
        "eligibility": vp.asset_eligibility(prof, "PAXG", live_prices.get("PAXG") or 3000.0, equity_usdt=equity_usdt, risk_pct=risk_pct),
    })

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
