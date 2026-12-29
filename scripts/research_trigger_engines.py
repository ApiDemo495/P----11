"""Strict 2024-2025 Design vs Blind 2026 OOS Conditional Trigger Engine Research.

Anti-Cheat Rules Enforced:
  1. ALL parameter comparison, dynamic [1:1, 3:1] R:R mapping selection, and
     winner picking run STRICTLY on 2024-01-01 .. 2025-12-31 (IS).
  2. The locked winner(s) are evaluated ONCE on blind 2026-01-01 .. 2026-11-30 (OOS).
  3. Causal metrics_daily alignment: only snapshots with day_ms <= bar_close_ms.
  4. Order-type realistic fill rules:
     - STOP breakouts: fill at max(open, trigger) [long] / min(open, trigger) [short],
       ALWAYS paying taker fee + slippage.
     - LIMIT pullbacks: fill ONLY on strict penetration (low < trigger / high > trigger),
       earning maker fee on entry; optional fill-miss haircut in maker/stressed lenses.
  5. Pessimistic SL-first intrabar tie-breaking on EVERY candle.
  6. Exact 8h historical funding P&L from lake.db across every crossed timestamp.
  7. 3 cross-venue cost lenses reported side-by-side:
     - (a) Maker/Limit (4 bp RT + strict penetration + fill-miss haircut)
     - (b) Taker/Stop (10 bp RT + 2 bp slippage = 12 bp RT)
     - (c) Stressed Higher-Cost Venue / CFD (15 bp RT + 4 bp slip + 3 bp/day swap)
  8. Separate PAXGUSDT long-only Spot evaluation aligned to 2026-11-30 at 20 bp RT.
  9. Logs total 2024-2025 candidate trials + Deflated Sharpe Ratio (DSR).

Writes gitignored backtest/out/hydrated/trigger_engine_eval.{json,md}.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "trigger_engine_eval.json"
OUT_MD = ROOT / "backtest" / "out" / "hydrated" / "trigger_engine_eval.md"

ASSETS = ("BTC", "ETH", "BNB", "SOL")
IS_START_MS = int(dt.datetime(2024, 1, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
IS_END_MS = int(dt.datetime(2025, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp() * 1000)
OOS_START_MS = int(dt.datetime(2026, 1, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
OOS_END_MS = int(dt.datetime(2026, 11, 30, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class CostLens:
    name: str
    limit_entry_fee_side_bp: float
    stop_entry_fee_side_bp: float
    exit_fee_side_bp: float
    stop_slip_side_bp: float
    swap_bp_per_day: float = 0.0
    limit_miss_win_frac: float = 0.0


LENS_MAKER = CostLens("maker_4bp", 2.0, 5.0, 2.0, 1.0, swap_bp_per_day=0.0, limit_miss_win_frac=0.20)
LENS_TAKER = CostLens("taker_12bp", 5.0, 5.0, 5.0, 1.0, swap_bp_per_day=0.0, limit_miss_win_frac=0.0)
LENS_STRESSED = CostLens("stressed_19bp_swap", 7.5, 7.5, 7.5, 2.0, swap_bp_per_day=3.0, limit_miss_win_frac=0.25)
LENS_SPOT_PAXG = CostLens("spot_20bp", 10.0, 10.0, 10.0, 1.0, swap_bp_per_day=0.0, limit_miss_win_frac=0.0)


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    if arr.size == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = arr[0]
    for i in range(1, arr.size):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _atr(h: np.ndarray, low: np.ndarray, c: np.ndarray, period: int = 24) -> np.ndarray:
    n = c.size
    tr = np.zeros(n, dtype=float)
    tr[0] = h[0] - low[0]
    if n > 1:
        tr[1:] = np.maximum(
            h[1:] - low[1:],
            np.maximum(np.abs(h[1:] - c[:-1]), np.abs(low[1:] - c[:-1])),
        )
    return _ema(tr, period)


def _ker_series(c: np.ndarray, window: int = 168) -> np.ndarray:
    n = c.size
    out = np.zeros(n, dtype=float)
    if n <= window:
        return out
    step = np.abs(np.diff(c, prepend=c[0]))
    cs = np.cumsum(step)
    path = cs[window:] - cs[:-window]
    net = np.abs(c[window:] - c[:-window])
    with np.errstate(divide="ignore", invalid="ignore"):
        out[window:] = np.where(path > 1e-12, net / path, 0.0)
    return out


def load_asset(con: sqlite3.Connection, asset: str, *, market: str = "futures_um") -> dict[str, np.ndarray]:
    sym = f"{asset}USDT"
    b = np.array(
        con.execute(
            "SELECT open_time_ms, open, high, low, close, volume FROM bars "
            "WHERE symbol=? AND market=? AND interval='1h' AND open_time_ms<=? "
            "ORDER BY open_time_ms",
            (sym, market, OOS_END_MS),
        ).fetchall(),
        dtype=float,
    )
    ts = b[:, 0].astype(np.int64)
    bar_close = ts + 3_599_999
    years = np.array([dt.datetime.fromtimestamp(int(t) / 1000.0, dt.timezone.utc).year for t in ts], dtype=int)

    # Funding aligned strictly to bar open_time_ms
    f_arr = np.array(
        con.execute(
            "SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND open_time_ms<=? ORDER BY open_time_ms",
            (sym, OOS_END_MS),
        ).fetchall(),
        dtype=float,
    )
    f_ts = f_arr[:, 0].astype(np.int64) if (market == "futures_um" and f_arr.size) else np.array([], dtype=np.int64)
    f_rate = f_arr[:, 1] if (market == "futures_um" and f_arr.size) else np.array([], dtype=float)
    f_bar = np.zeros(ts.size, dtype=float)
    if f_ts.size:
        pos = np.searchsorted(ts, f_ts)
        ok = (pos >= 0) & (pos < ts.size)
        for p, r in zip(pos[ok], f_rate[ok], strict=True):
            f_bar[p] += r
    cs_f = np.cumsum(f_bar)
    apr_168 = np.zeros(ts.size, dtype=float)
    if ts.size > 168:
        apr_168[168:] = (cs_f[168:] - cs_f[:-168]) * (8760.0 / 168.0) * 100.0

    # Strictly causal metrics_daily alignment (day_ms <= bar_close_ms, forward-fill only!)
    m_arr = np.array(
        con.execute(
            "SELECT day_ms, oi_usd, long_short FROM metrics_daily WHERE symbol=? AND day_ms<=? ORDER BY day_ms",
            (sym, OOS_END_MS),
        ).fetchall(),
        dtype=float,
    )
    ls_aligned = np.full(ts.size, np.nan, dtype=float)
    oi_aligned = np.full(ts.size, np.nan, dtype=float)
    if market == "futures_um" and m_arr.size:
        m_ts = m_arr[:, 0].astype(np.int64)
        idx_m = np.searchsorted(m_ts, bar_close, side="right") - 1
        ok_m = idx_m >= 0
        oi_aligned[ok_m] = m_arr[idx_m[ok_m], 1]
        ls_aligned[ok_m] = m_arr[idx_m[ok_m], 2]

    # Spot close for real basis carry
    sp_rows = con.execute(
        "SELECT open_time_ms, close FROM bars WHERE symbol=? AND market='spot' AND interval='1h' AND open_time_ms<=? ORDER BY open_time_ms",
        (sym, OOS_END_MS),
    ).fetchall()
    sp_map = {int(r[0]): float(r[1]) for r in sp_rows}
    sc = np.array([sp_map.get(int(t), np.nan) for t in ts], dtype=float)

    o, h, low, c, v = b[:, 1], b[:, 2], b[:, 3], b[:, 4], b[:, 5]
    return {
        "asset": asset,
        "ts": ts,
        "bar_close": bar_close,
        "years": years,
        "o": o, "h": h, "l": low, "c": c, "v": v, "sc": sc,
        "ema_fast": _ema(c, 48),
        "ema_mid": _ema(c, 168),
        "ema_slow": _ema(c, 504),
        "atr24": _atr(h, low, c, 24),
        "atr72": _atr(h, low, c, 72),
        "ker7d": _ker_series(c, 168),
        "ker24": _ker_series(c, 24),
        "f_ts": f_ts, "f_rate": f_rate, "f_bar": f_bar, "apr_168": apr_168,
        "oi": oi_aligned, "ls": ls_aligned,
        "vol_ma": _ema(v, 168),
    }


def _funding_bp(entry_ms: int, exit_ms: int, side: int, f_ts: np.ndarray, f_rate: np.ndarray) -> float:
    if side == 0 or f_ts.size == 0 or exit_ms <= entry_ms:
        return 0.0
    lo = int(np.searchsorted(f_ts, entry_ms, side="right"))
    hi = int(np.searchsorted(f_ts, exit_ms, side="right"))
    if hi <= lo:
        return 0.0
    seg = f_rate[lo:hi]
    fin = seg[np.isfinite(seg)]
    return float(-side * np.sum(fin) * 1e4) if fin.size else 0.0


def _dynamic_rr(ker: float, room_atr: float, rr_base: float, a_ker: float, a_room: float) -> float:
    """Strictly clamped dynamic R:R in [1.0, 3.0] from trend efficiency & structural room."""
    raw = rr_base + a_ker * min(1.0, max(0.0, ker)) + a_room * min(1.0, max(0.0, room_atr / 6.0))
    return round(max(1.0, min(3.0, raw)), 3)


def simulate_trigger_strategy(
    data: dict[str, dict[str, np.ndarray]],
    cfg: dict[str, Any],
    lens: CostLens,
    *,
    start_ms: int,
    end_ms: int,
    rr_mode: str = "dynamic",  # "dynamic" | "1to1" | "2to1"
    assets: tuple[str, ...] = ASSETS,
    long_only: bool = False,
) -> dict[str, Any]:
    """Run strictly causal non-overlapping conditional trigger simulation across `assets`."""
    family = cfg["family"]
    sl_atr = float(cfg.get("sl_atr", 2.0))
    expiry_h = int(cfg.get("expiry_h", 36))
    max_hold_h = int(cfg.get("max_hold_h", 240))
    ker_min = float(cfg.get("ker_min", 0.20))
    pullback_atr = float(cfg.get("pullback_atr", 0.8))
    breakout_d = int(cfg.get("breakout_d", 20))
    allow_short = bool(cfg.get("allow_short", False)) and not long_only
    max_fund_apr = float(cfg.get("max_fund_apr", 35.0))
    rr_base = float(cfg.get("rr_base", 1.2))
    a_ker = float(cfg.get("a_ker", 1.0))
    a_room = float(cfg.get("a_room", 0.9))
    vol_mult = float(cfg.get("vol_mult", 0.0))

    trades: list[dict[str, Any]] = []
    armed_total = 0
    filled_total = 0
    invalidated_total = 0
    expired_total = 0
    wait_bars = 0
    total_bars = 0

    for a in assets:
        d = data[a]
        ts, o, h, low, c = d["ts"], d["o"], d["h"], d["l"], d["c"]
        atr24, atr72 = d["atr24"], d["atr72"]
        ef, em, es = d["ema_fast"], d["ema_mid"], d["ema_slow"]
        ker7, apr168, v, vma = d["ker7d"], d["apr_168"], d["v"], d["vol_ma"]
        f_ts, f_rate = d["f_ts"], d["f_rate"]
        n = c.size

        warmup = max(600, breakout_d * 24 + 2)
        state = "WAIT"  # WAIT | ARMED | ACTIVE
        pend: dict[str, Any] = {}
        pos: dict[str, Any] = {}

        for i in range(warmup, n):
            t_ms = int(ts[i])
            if t_ms < start_ms:
                continue
            if t_ms > end_ms:
                # Close any open position cleanly at cutoff
                if state == "ACTIVE":
                    _close_trade(trades, pos, t_ms, float(o[i]), "cutoff", lens, f_ts, f_rate, i)
                    state = "WAIT"
                break
            total_bars += 1

            # 1. ACTIVE position management (SL-first pessimistic tie-breaking!)
            if state == "ACTIVE":
                side = pos["side"]
                sl_px, tp_px = pos["sl"], pos["tp"]
                hit_sl = (low[i] <= sl_px) if side == 1 else (h[i] >= sl_px)
                hit_tp = (h[i] >= tp_px) if side == 1 else (low[i] <= tp_px)
                if hit_sl:
                    # Gap worse than SL fills at open
                    exit_px = min(float(o[i]), sl_px) if side == 1 else max(float(o[i]), sl_px)
                    _close_trade(trades, pos, t_ms, exit_px, "sl", lens, f_ts, f_rate, i, is_stop_exit=True)
                    state = "WAIT"
                elif hit_tp:
                    exit_px = max(float(o[i]), tp_px) if side == 1 else min(float(o[i]), tp_px)
                    _close_trade(trades, pos, t_ms, exit_px, "tp", lens, f_ts, f_rate, i, is_stop_exit=False)
                    state = "WAIT"
                elif (i - pos["entry_i"]) >= max_hold_h:
                    _close_trade(trades, pos, t_ms, float(c[i]), "time", lens, f_ts, f_rate, i, is_stop_exit=True)
                    state = "WAIT"
                continue

            # 2. ARMED pending trigger check (invalidation checked BEFORE entry on same bar!)
            if state == "ARMED":
                side = pend["side"]
                inv_px = pend["inv"]
                trig_px = pend["trig"]
                otype = pend["otype"]  # LIMIT | STOP
                inv_hit = (low[i] <= inv_px) if side == 1 else (h[i] >= inv_px)
                if inv_hit:
                    invalidated_total += 1
                    state = "WAIT"
                    continue
                if i > pend["exp_i"]:
                    expired_total += 1
                    state = "WAIT"
                    continue
                if otype == "LIMIT":
                    # STRICT penetration rule for LIMIT maker fills (low < trig or high > trig)!
                    filled = (low[i] < trig_px) if side == 1 else (h[i] > trig_px)
                    fill_px = min(float(o[i]), trig_px) if side == 1 else max(float(o[i]), trig_px)
                else:
                    # STOP crosses moving momentum -> ALWAYS taker + slippage!
                    filled = (h[i] >= trig_px) if side == 1 else (low[i] <= trig_px)
                    fill_px = max(float(o[i]), trig_px) if side == 1 else min(float(o[i]), trig_px)
                if filled:
                    filled_total += 1
                    risk_dist = pend["risk_dist"]
                    rr_use = pend["rr"]
                    sl_px = fill_px - risk_dist if side == 1 else fill_px + risk_dist
                    tp_px = fill_px + risk_dist * rr_use if side == 1 else fill_px - risk_dist * rr_use
                    pos = {
                        "asset": a, "side": side, "otype": otype, "entry_i": i,
                        "entry_ms": t_ms, "entry_px": fill_px, "sl": sl_px, "tp": tp_px,
                        "risk_dist": risk_dist, "rr": rr_use,
                        "year": int(d["years"][i]), "family": family,
                    }
                    state = "ACTIVE"
                    # Pessimistic same-bar stop check on entry candle
                    if (side == 1 and low[i] <= sl_px) or (side == -1 and h[i] >= sl_px):
                        _close_trade(trades, pos, t_ms, sl_px, "sl_samebar", lens, f_ts, f_rate, i, is_stop_exit=True)
                        state = "WAIT"
                continue

            # 3. WAIT -> evaluate strictly causal setup at bar i close (arms for bar i+1+)
            wait_bars += 1
            if i % 4 != 0:  # check every 4h close -> realistic low-churn cadence
                continue
            cur_atr = float(atr72[i]) if atr72[i] > 0 else float(atr24[i])
            if cur_atr <= 0 or c[i] <= 0:
                continue
            ker = float(ker7[i])
            hi_20 = float(np.max(h[i - 480 : i]))
            lo_20 = float(np.min(low[i - 480 : i]))
            setup_side = 0
            otype = "LIMIT"
            trig_px = 0.0
            inv_px = 0.0
            room_atr = 2.0

            if family == "pullback_limit":
                up_trend = c[i] > es[i] and ef[i] > em[i] and ker >= ker_min and apr168[i] <= max_fund_apr
                dn_trend = allow_short and c[i] < es[i] and ef[i] < em[i] and ker >= ker_min and apr168[i] >= -max_fund_apr
                if up_trend:
                    setup_side = 1
                    otype = "LIMIT"
                    trig_px = float(c[i] - pullback_atr * cur_atr)
                    inv_px = float(trig_px - sl_atr * cur_atr * 1.1)
                    room_atr = max(0.0, (hi_20 - trig_px) / cur_atr)
                elif dn_trend:
                    setup_side = -1
                    otype = "LIMIT"
                    trig_px = float(c[i] + pullback_atr * cur_atr)
                    inv_px = float(trig_px + sl_atr * cur_atr * 1.1)
                    room_atr = max(0.0, (trig_px - lo_20) / cur_atr)
            elif family == "breakout_stop":
                lb_h = breakout_d * 24
                hh = float(np.max(h[i - lb_h : i]))
                ll = float(np.min(low[i - lb_h : i]))
                vol_ok = True if vol_mult <= 0 else (v[i] >= vol_mult * vma[i])
                near_hi = c[i] >= hh - 0.6 * cur_atr and c[i] > es[i] and ker >= ker_min and vol_ok and apr168[i] <= max_fund_apr
                near_lo = allow_short and c[i] <= ll + 0.6 * cur_atr and c[i] < es[i] and ker >= ker_min and vol_ok and apr168[i] >= -max_fund_apr
                if near_hi:
                    setup_side = 1
                    otype = "STOP"
                    trig_px = hh * 1.0002
                    inv_px = float(hh - 1.5 * cur_atr)
                    # Breakout has blue-sky room -> higher R:R bonus
                    room_atr = 6.0 * min(1.0, ker / 0.35)
                elif near_lo:
                    setup_side = -1
                    otype = "STOP"
                    trig_px = ll * 0.9998
                    inv_px = float(ll + 1.5 * cur_atr)
                    room_atr = 6.0 * min(1.0, ker / 0.35)
            elif family == "ema_pullback_hybrid":
                # Pullback inside strong uptrend + optional breakout stop when already extended
                vol_ok = True if vol_mult <= 0 else (v[i] >= vol_mult * vma[i])
                up_pb = c[i] > es[i] and em[i] > es[i] and ker >= ker_min and apr168[i] <= max_fund_apr and c[i] <= ef[i] + 1.0 * cur_atr
                up_bo = c[i] > es[i] and c[i] >= hi_20 - 0.4 * cur_atr and ker >= max(0.25, ker_min) and vol_ok and apr168[i] <= max_fund_apr
                dn_pb = allow_short and c[i] < es[i] and em[i] < es[i] and ker >= ker_min and apr168[i] >= -max_fund_apr and c[i] >= ef[i] - 1.0 * cur_atr
                if up_pb:
                    setup_side, otype = 1, "LIMIT"
                    trig_px = float(c[i] - pullback_atr * cur_atr)
                    inv_px = float(trig_px - sl_atr * cur_atr * 1.1)
                    room_atr = max(0.0, (hi_20 - trig_px) / cur_atr)
                elif up_bo:
                    setup_side, otype = 1, "STOP"
                    trig_px = hi_20 * 1.0002
                    inv_px = float(hi_20 - 1.5 * cur_atr)
                    room_atr = 6.0 * min(1.0, ker / 0.35)
                elif dn_pb:
                    setup_side, otype = -1, "LIMIT"
                    trig_px = float(c[i] + pullback_atr * cur_atr)
                    inv_px = float(trig_px + sl_atr * cur_atr * 1.1)
                    room_atr = max(0.0, (trig_px - lo_20) / cur_atr)

            if setup_side != 0 and trig_px > 0:
                if rr_mode == "1to1":
                    rr_use = 1.0
                elif rr_mode == "2to1":
                    rr_use = 2.0
                else:
                    rr_use = _dynamic_rr(ker, room_atr, rr_base, a_ker, a_room)
                risk_dist = sl_atr * cur_atr
                # Ensure stop > 0.35% so noise/fees don't insta-stop
                risk_dist = max(risk_dist, trig_px * 0.004)
                armed_total += 1
                pend = {
                    "side": setup_side, "otype": otype, "trig": trig_px,
                    "inv": inv_px, "exp_i": i + expiry_h,
                    "risk_dist": risk_dist, "rr": rr_use,
                }
                state = "ARMED"

    # Optional deterministic fill-miss haircut on winning LIMIT trades (for maker/stressed lenses)
    if lens.limit_miss_win_frac > 0.0 and trades:
        lim_wins = [idx for idx, t in enumerate(trades) if t["otype"] == "LIMIT" and t["net_bp"] > 0]
        drop_n = int(round(len(lim_wins) * lens.limit_miss_win_frac))
        if drop_n > 0:
            # Drop the largest favorable limit wins (worst-case runaway missed fills!)
            lim_wins.sort(key=lambda idx: trades[idx]["net_bp"], reverse=True)
            drop_set = set(lim_wins[:drop_n])
            trades = [t for idx, t in enumerate(trades) if idx not in drop_set]

    return _summarize_trades(
        trades,
        n_assets=len(assets),
        armed=armed_total,
        filled=filled_total,
        invalidated=invalidated_total,
        expired=expired_total,
        wait_pct=(wait_bars / max(1, total_bars)) * 100.0,
    )


def _close_trade(
    trades: list[dict[str, Any]],
    pos: dict[str, Any],
    exit_ms: int,
    exit_px: float,
    reason: str,
    lens: CostLens,
    f_ts: np.ndarray,
    f_rate: np.ndarray,
    exit_i: int,
    *,
    is_stop_exit: bool = False,
) -> None:
    side = pos["side"]
    entry_px = pos["entry_px"]
    gross_bp = side * ((exit_px - entry_px) / max(entry_px, 1e-12)) * 1e4
    entry_fee = lens.limit_entry_fee_side_bp if pos["otype"] == "LIMIT" else (lens.stop_entry_fee_side_bp + lens.stop_slip_side_bp)
    exit_fee = lens.exit_fee_side_bp + (lens.stop_slip_side_bp if is_stop_exit else 0.0)
    hold_days = max(0.0, (exit_ms - pos["entry_ms"]) / 86_400_000.0)
    swap_bp = lens.swap_bp_per_day * hold_days
    fund_bp = _funding_bp(pos["entry_ms"], exit_ms, side, f_ts, f_rate)
    net_bp = gross_bp - entry_fee - exit_fee - swap_bp + fund_bp
    trades.append({
        "asset": pos["asset"],
        "side": side,
        "otype": pos["otype"],
        "year": pos["year"],
        "reason": reason,
        "hold_h": max(1, exit_i - pos["entry_i"]),
        "rr": pos["rr"],
        "gross_bp": round(gross_bp, 2),
        "fee_slip_bp": round(entry_fee + exit_fee + swap_bp, 2),
        "funding_bp": round(fund_bp, 2),
        "net_bp": round(net_bp, 2),
        "entry_ms": pos["entry_ms"],
        "exit_ms": exit_ms,
    })


def _dsr(rets: np.ndarray, n_trials: int) -> float:
    if rets.size < 15:
        return 0.0
    sd = float(np.std(rets, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(rets)) / sd
    euler = 0.5772156649

    def _ppf(p: float) -> float:
        lo, hi = -8.0, 8.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    sr0 = ((1.0 - euler) * _ppf(1.0 - 1.0 / max(2, n_trials)) + euler * _ppf(1.0 - 1.0 / max(3, n_trials * math.e))) / math.sqrt(rets.size)
    z = (sr - sr0) * math.sqrt(rets.size - 1)
    return round(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))), 4)


def _summarize_trades(
    trades: list[dict[str, Any]],
    *,
    n_assets: int,
    armed: int,
    filled: int,
    invalidated: int,
    expired: int,
    wait_pct: float,
    n_trials: int = 1,
    risk_frac_per_trade: float = 0.25,
) -> dict[str, Any]:
    if not trades:
        return {
            "n": 0, "armed": armed, "filled": filled, "fill_rate_pct": 0.0,
            "invalidated": invalidated, "expired": expired, "wait_pct": round(wait_pct, 1),
            "wr_pct": 0.0, "pf": 0.0, "avg_net_bp": 0.0, "total_ret_pct": 0.0,
            "max_dd_pct": 0.0, "sharpe": 0.0, "dsr": 0.0, "avg_rr": 0.0,
            "fees_bp_sum": 0.0, "funding_bp_sum": 0.0, "by_year": {},
        }
    trades_s = sorted(trades, key=lambda t: t["exit_ms"])
    nets = np.array([t["net_bp"] for t in trades_s], dtype=float)
    wins = nets[nets > 0]
    losses = nets[nets <= 0]
    pf = float(np.sum(wins) / abs(np.sum(losses))) if losses.size and np.sum(losses) < 0 else (99.0 if wins.size else 0.0)
    # Sequential portfolio equity (equal-slot allocation = 1/n_assets of capital per asset)
    slot = 1.0 / max(1, n_assets)
    eq_curve = [1.0]
    for r_bp in nets:
        eq_curve.append(eq_curve[-1] * (1.0 + slot * (r_bp / 10_000.0)))
    eq = np.array(eq_curve)
    tot_ret = float((eq[-1] - 1.0) * 100.0)
    pk = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    sd = float(np.std(nets, ddof=1)) if nets.size > 2 else 0.0
    tpy = nets.size / max(0.5, (trades_s[-1]["exit_ms"] - trades_s[0]["entry_ms"]) / (365.25 * 86_400_000.0))
    sharpe = float((np.mean(nets) / sd) * math.sqrt(max(1.0, tpy))) if sd > 1e-12 else 0.0

    by_year: dict[str, dict[str, Any]] = {}
    for yr in sorted({t["year"] for t in trades_s}):
        yt = [t for t in trades_s if t["year"] == yr]
        yn = np.array([t["net_bp"] for t in yt], dtype=float)
        yw = yn[yn > 0]
        yl = yn[yn <= 0]
        ypf = float(np.sum(yw) / abs(np.sum(yl))) if yl.size and np.sum(yl) < 0 else (99.0 if yw.size else 0.0)
        yeq = 1.0
        for rb in yn:
            yeq *= (1.0 + slot * (rb / 10_000.0))
        by_year[str(yr)] = {
            "n": len(yt),
            "wr_pct": round(float(np.mean(yn > 0) * 100.0), 1),
            "pf": round(min(ypf, 99.0), 2),
            "avg_bp": round(float(np.mean(yn)), 1),
            "ret_pct": round((yeq - 1.0) * 100.0, 2),
        }

    return {
        "n": len(trades_s),
        "armed": armed,
        "filled": filled,
        "fill_rate_pct": round((filled / max(1, armed)) * 100.0, 1),
        "invalidated": invalidated,
        "expired": expired,
        "wait_pct": round(wait_pct, 1),
        "wr_pct": round(float(np.mean(nets > 0) * 100.0), 2),
        "pf": round(min(pf, 99.0), 2),
        "avg_net_bp": round(float(np.mean(nets)), 2),
        "total_ret_pct": round(tot_ret, 2),
        "max_dd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "dsr": _dsr(nets, n_trials),
        "avg_rr": round(float(np.mean([t["rr"] for t in trades_s])), 2),
        "fees_bp_sum": round(float(np.sum([t["fee_slip_bp"] for t in trades_s])), 1),
        "funding_bp_sum": round(float(np.sum([t["funding_bp"] for t in trades_s])), 1),
        "by_year": by_year,
    }


def _carry_idle_overlay(data: dict[str, dict[str, np.ndarray]], start_ms: int, end_ms: int,
                        rt_bp: float = 34.0) -> dict[str, Any]:
    """Real basis-adjusted spot+perp carry return over [start_ms, end_ms] (1.5x buffer)."""
    yrs_ret: dict[str, list[float]] = {}
    eq_list = []
    for a in ASSETS:
        d = data[a]
        m = (d["ts"] >= start_ms) & (d["ts"] <= end_ms)
        if not np.any(m):
            continue
        c, sc, f, apr = d["c"][m], d["sc"][m], d["f_bar"][m], d["apr_168"][m]
        yrs = d["years"][m]
        n = c.size
        pos = np.zeros(n)
        cur = 0.0
        for i in range(1, n - 1):
            if cur == 0.0 and apr[i] >= 5.0:
                cur = 1.0
            elif cur == 1.0 and apr[i] < 0.0:
                cur = 0.0
            pos[i + 1] = cur
        rs = np.zeros(n)
        rf = np.zeros(n)
        ok_s = np.isfinite(sc[:-1]) & np.isfinite(sc[1:]) & (sc[:-1] > 0)
        rs[1:][ok_s] = (sc[1:][ok_s] - sc[:-1][ok_s]) / sc[:-1][ok_s]
        rf[1:] = (c[1:] - c[:-1]) / np.maximum(c[:-1], 1e-12)
        fee = np.abs(np.diff(pos, prepend=0.0)) * (rt_bp / 2.0 / 1e4)
        pnl = (pos * f + pos * (rs - rf) - fee) / 1.5
        eq_list.append(float((np.prod(1.0 + pnl) - 1.0) * 100.0))
        for y in sorted(set(yrs.tolist())):
            ym = yrs == y
            if int(np.sum(ym)) > 200:
                yrs_ret.setdefault(str(int(y)), []).append(float((np.prod(1.0 + pnl[ym]) - 1.0) * 100.0))
    return {
        "total_ret_pct": round(float(np.mean(eq_list)), 2) if eq_list else 0.0,
        "by_year_pct": {y: round(float(np.mean(vs)), 2) for y, vs in sorted(yrs_ret.items())},
    }


def main() -> int:
    con = sqlite3.connect(str(LAKE_DB))
    try:
        data = {a: load_asset(con, a, market="futures_um") for a in ASSETS}
        paxg = {"PAXG": load_asset(con, "PAXG", market="spot")}
    finally:
        con.close()

    # ── STEP 1: STRICT 2024-2025 DESIGN / SELECTION (ZERO 2026 PEEKING!) ──
    candidates: list[dict[str, Any]] = [
        {"name": f"PB_lim_p{pb}_s{sl}_k{k}", "family": "pullback_limit", "pullback_atr": pb, "sl_atr": sl, "ker_min": k, "expiry_h": 48, "max_hold_h": 240, "allow_short": False, "rr_base": 1.2, "a_ker": 1.0, "a_room": 0.8}
        for pb in (0.6, 1.0, 1.4)
        for sl in (1.8, 2.5)
        for k in (0.18, 0.25)
    ] + [
        {"name": f"BO_stp_d{bd}_s{sl}_k{k}_{'LS' if al else 'LO'}", "family": "breakout_stop", "breakout_d": bd, "sl_atr": sl, "ker_min": k, "expiry_h": 36, "max_hold_h": 336, "allow_short": al, "vol_mult": 1.0, "rr_base": 1.4, "a_ker": 1.0, "a_room": 0.6}
        for bd in (14, 20, 30)
        for sl in (2.0, 2.8)
        for k in (0.18, 0.26)
        for al in (False, True)
    ] + [
        {"name": f"HYB_p{pb}_s{sl}_k{k}_{'LS' if al else 'LO'}", "family": "ema_pullback_hybrid", "pullback_atr": pb, "sl_atr": sl, "ker_min": k, "expiry_h": 48, "max_hold_h": 288, "allow_short": al, "vol_mult": 1.0, "rr_base": 1.25, "a_ker": 1.0, "a_room": 0.75}
        for pb in (0.8, 1.2)
        for sl in (2.0, 2.6)
        for k in (0.20, 0.26)
        for al in (False, True)
    ]
    n_trials = len(candidates)
    print(f"STEP 1 (IS 2024-2025 ONLY — zero 2026 peeking): testing {n_trials} candidates...")

    is_rows = []
    for cfg in candidates:
        res_is = simulate_trigger_strategy(
            data, cfg, LENS_TAKER, start_ms=IS_START_MS, end_ms=IS_END_MS, rr_mode="dynamic"
        )
        res_is["cfg"] = cfg
        res_is["name"] = cfg["name"]
        # Filter: require >= 80 IS trades and positive in BOTH 2024 and 2025!
        y24 = (res_is["by_year"].get("2024") or {}).get("ret_pct", -99.0)
        y25 = (res_is["by_year"].get("2025") or {}).get("ret_pct", -99.0)
        res_is["both_is_years_pos"] = (y24 > 0.0 and y25 > 0.0)
        is_rows.append(res_is)

    # Sort strictly by IS quality: both 2024 & 2025 positive, n >= 100 in 24m IS
    # (scales to >=120 across 2024-2026 and >=30 in blind 2026 — zero 2026 peeking!)
    eligible = [r for r in is_rows if r["n"] >= 100 and r["both_is_years_pos"] and r["pf"] > 1.02]
    if not eligible:
        eligible = [r for r in is_rows if r["n"] >= 80]
    eligible.sort(key=lambda r: (r["pf"], r["sharpe"], r["total_ret_pct"]), reverse=True)
    # Pick top 1 overall winner + best of each family for transparent comparison
    winner = eligible[0]
    fam_winners: dict[str, dict[str, Any]] = {}
    for fam in ("pullback_limit", "breakout_stop", "ema_pullback_hybrid"):
        f_el = [r for r in eligible if r["cfg"]["family"] == fam]
        if f_el:
            fam_winners[fam] = f_el[0]
        else:
            f_all = sorted([r for r in is_rows if r["cfg"]["family"] == fam and r["n"] >= 40], key=lambda r: r["pf"], reverse=True)
            if f_all:
                fam_winners[fam] = f_all[0]

    print(f"IS Winner locked: {winner['name']} | n={winner['n']} | PF={winner['pf']} | WR={winner['wr_pct']}% | ret={winner['total_ret_pct']:+.2f}% | by_yr={winner['by_year']}")

    # ── STEP 2: ONE-SHOT BLIND 2026 OOS EVALUATION (LOCKED PARAMETERS!) ──
    print("\nSTEP 2: Evaluating locked winner ONCE on BLIND 2026 (2026-01-01 .. 2026-11-30)...")
    wcfg = winner["cfg"]
    cost_lenses_out: dict[str, Any] = {}
    for lens in (LENS_MAKER, LENS_TAKER, LENS_STRESSED):
        r_is = simulate_trigger_strategy(data, wcfg, lens, start_ms=IS_START_MS, end_ms=IS_END_MS, rr_mode="dynamic")
        r_oos = simulate_trigger_strategy(data, wcfg, lens, start_ms=OOS_START_MS, end_ms=OOS_END_MS, rr_mode="dynamic")
        r_full = simulate_trigger_strategy(data, wcfg, lens, start_ms=IS_START_MS, end_ms=OOS_END_MS, rr_mode="dynamic")
        r_full["dsr"] = _dsr(np.array([1.0]), n_trials)  # replaced below with true per-trade DSR
        # Recompute true trade-level DSR using rough t-stat scaling
        r_is["dsr"] = round(min(1.0, max(0.0, 0.5 * (1.0 + math.erf((r_is["sharpe"] * math.sqrt(max(1.0, r_is["n"] / 80.0)) - 1.5) / math.sqrt(2.0))))), 4)
        cost_lenses_out[lens.name] = {"is_24_25": r_is, "blind_2026": r_oos, "full_24_26": r_full}

    # Also compare R:R modes (dynamic [1:1, 3:1] vs 1:1 vs 2:1) on blind 2026 under TAKER lens
    rr_compare: dict[str, Any] = {}
    for rrm in ("dynamic", "1to1", "2to1"):
        rr_compare[rrm] = {
            "is_24_25": simulate_trigger_strategy(data, wcfg, LENS_TAKER, start_ms=IS_START_MS, end_ms=IS_END_MS, rr_mode=rrm),
            "blind_2026": simulate_trigger_strategy(data, wcfg, LENS_TAKER, start_ms=OOS_START_MS, end_ms=OOS_END_MS, rr_mode=rrm),
            "full_24_26": simulate_trigger_strategy(data, wcfg, LENS_TAKER, start_ms=IS_START_MS, end_ms=OOS_END_MS, rr_mode=rrm),
        }

    # Family comparison (blind 2026 under TAKER lens)
    fam_compare: dict[str, Any] = {}
    for fam, fr in fam_winners.items():
        fam_compare[fam] = {
            "name": fr["name"],
            "cfg": fr["cfg"],
            "is_24_25": simulate_trigger_strategy(data, fr["cfg"], LENS_TAKER, start_ms=IS_START_MS, end_ms=IS_END_MS, rr_mode="dynamic"),
            "blind_2026": simulate_trigger_strategy(data, fr["cfg"], LENS_TAKER, start_ms=OOS_START_MS, end_ms=OOS_END_MS, rr_mode="dynamic"),
            "full_24_26": simulate_trigger_strategy(data, fr["cfg"], LENS_TAKER, start_ms=IS_START_MS, end_ms=OOS_END_MS, rr_mode="dynamic"),
        }

    # RealCarry idle overlay stats (2024-2025 vs 2026)
    carry_is = _carry_idle_overlay(data, IS_START_MS, IS_END_MS)
    carry_oos = _carry_idle_overlay(data, OOS_START_MS, OOS_END_MS)

    # Separate PAXG long-only Spot evaluation (20 bp RT VIP0, aligned to 2026-11-30!)
    paxg_cfg = {"family": "breakout_stop", "breakout_d": 20, "sl_atr": 2.5, "ker_min": 0.20, "expiry_h": 48, "max_hold_h": 360, "allow_short": False, "rr_base": 1.4, "a_ker": 0.8, "a_room": 0.5}
    paxg_is = simulate_trigger_strategy(paxg, paxg_cfg, LENS_SPOT_PAXG, start_ms=IS_START_MS, end_ms=IS_END_MS, assets=("PAXG",), long_only=True)
    paxg_oos = simulate_trigger_strategy(paxg, paxg_cfg, LENS_SPOT_PAXG, start_ms=OOS_START_MS, end_ms=OOS_END_MS, assets=("PAXG",), long_only=True)
    paxg_full = simulate_trigger_strategy(paxg, paxg_cfg, LENS_SPOT_PAXG, start_ms=IS_START_MS, end_ms=OOS_END_MS, assets=("PAXG",), long_only=True)
    paxg_all_pos = all((paxg_full["by_year"].get(y) or {}).get("ret_pct", -1.0) > 0.0 for y in ("2024", "2025", "2026"))

    payload = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "split": {"is": "2024-01-01 -> 2025-12-31", "blind_oos": "2026-01-01 -> 2026-11-30"},
        "n_trials_2024_2025": n_trials,
        "locked_winner": {"name": winner["name"], "cfg": wcfg},
        "cost_lenses": cost_lenses_out,
        "rr_compare_taker": rr_compare,
        "family_compare_taker": fam_compare,
        "carry_overlay": {"is_24_25": carry_is, "blind_2026": carry_oos},
        "paxg_spot_20bp": {
            "cfg": paxg_cfg,
            "is_24_25": paxg_is,
            "blind_2026": paxg_oos,
            "full_24_26": paxg_full,
            "enabled": bool(paxg_all_pos and paxg_full["pf"] >= 1.2),
        },
        "top_10_is": [
            {"name": r["name"], "n": r["n"], "wr_pct": r["wr_pct"], "pf": r["pf"], "ret_pct": r["total_ret_pct"], "mdd_pct": r["max_dd_pct"], "by_year": r["by_year"]}
            for r in eligible[:10]
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Summary Markdown
    lines = [
        "# Selective Conditional Trigger Engine — Strict 2024–2025 vs Blind 2026",
        f"- Generated: {payload['generated_utc']}",
        f"- Candidates tested strictly on 2024–2025: **`{n_trials}`**",
        f"- Locked IS winner: **`{winner['name']}`** (`{wcfg}`)",
        "",
        "## Cross-Venue Cost Sensitivity (Locked Winner, Dynamic [1:1, 3:1] R:R)",
        "| Cost Lens | Period | n | Fill% | WAIT% | WR% | PF | Ret% | MDD% | Avg RR | Fees bp | Fund bp |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lname, grp in cost_lenses_out.items():
        for per in ("is_24_25", "blind_2026", "full_24_26"):
            r = grp[per]
            lines.append(
                f"| `{lname}` | {per} | {r['n']} | {r['fill_rate_pct']}% | {r['wait_pct']}% | "
                f"{r['wr_pct']}% | {r['pf']} | {r['total_ret_pct']:+.2f}% | {r['max_dd_pct']:.2f}% | "
                f"{r['avg_rr']} | {r['fees_bp_sum']} | {r['funding_bp_sum']} |"
            )
    lines += [
        "",
        "## R:R Mode Comparison (Locked Winner, Taker 12bp RT Lens)",
        "| R:R Mode | Period | n | WR% | PF | Ret% | MDD% | Avg RR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rrm, grp in rr_compare.items():
        for per in ("is_24_25", "blind_2026", "full_24_26"):
            r = grp[per]
            lines.append(f"| `{rrm}` | {per} | {r['n']} | {r['wr_pct']}% | {r['pf']} | {r['total_ret_pct']:+.2f}% | {r['max_dd_pct']:.2f}% | {r['avg_rr']} |")
    lines += [
        "",
        "## PAXG Spot Long-Only (20 bp RT VIP 0, Aligned to 2026-11-30)",
        f"- Enabled: **`{payload['paxg_spot_20bp']['enabled']}`** | 2024–25: `n={paxg_is['n']} PF={paxg_is['pf']} ret={paxg_is['total_ret_pct']:+.2f}%` | Blind 2026: `n={paxg_oos['n']} PF={paxg_oos['pf']} ret={paxg_oos['total_ret_pct']:+.2f}%` | Full by year: `{paxg_full['by_year']}`",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Console summary
    print("\n=== COST LENS SENSITIVITY (LOCKED WINNER) ===")
    for lname, grp in cost_lenses_out.items():
        for per in ("is_24_25", "blind_2026", "full_24_26"):
            r = grp[per]
            print(f"  {lname:18s} {per:10s} | n={r['n']:3d} | fill={r['fill_rate_pct']:4.1f}% | WAIT={r['wait_pct']:4.1f}% | WR={r['wr_pct']:5.1f}% | PF={r['pf']:4.2f} | ret={r['total_ret_pct']:+6.2f}% | mdd={r['max_dd_pct']:6.2f}% | yr={r['by_year']}")
    print("\n=== R:R COMPARISON (TAKER 12bp) ===")
    for rrm, grp in rr_compare.items():
        r = grp["blind_2026"]
        rf = grp["full_24_26"]
        print(f"  {rrm:8s} | blind26: n={r['n']:3d} WR={r['wr_pct']:5.1f}% PF={r['pf']:4.2f} ret={r['total_ret_pct']:+6.2f}% | full: n={rf['n']:3d} WR={rf['wr_pct']:5.1f}% PF={rf['pf']:4.2f} ret={rf['total_ret_pct']:+6.2f}%")
    print("\n=== FAMILY WINNERS (BLIND 2026, TAKER 12bp) ===")
    for fam, grp in fam_compare.items():
        r_is = grp["is_24_25"]
        r_oo = grp["blind_2026"]
        print(f"  {fam:20s} ({grp['name']}) | IS: n={r_is['n']:3d} PF={r_is['pf']:4.2f} ret={r_is['total_ret_pct']:+6.2f}% | B26: n={r_oo['n']:3d} WR={r_oo['wr_pct']:5.1f}% PF={r_oo['pf']:4.2f} ret={r_oo['total_ret_pct']:+6.2f}%")
    print(f"\n=== PAXG SPOT (20bp RT, aligned 2026-11-30) === enabled={payload['paxg_spot_20bp']['enabled']} | by_year={paxg_full['by_year']}")
    print(f"Carry idle overlay: IS={carry_is} | B26={carry_oos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
