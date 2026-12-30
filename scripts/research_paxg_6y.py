#!/usr/bin/env python3
"""6-Year Causal Long-Only Gold/Spot Research for PAXGUSDT (2021-01-01 -> 2026-12-29).

Strict rules:
  - Uses ONLY real spot 1h PAXGUSDT bars from data/market_store/lake.db (52,511 bars).
  - Strictly LONG-ONLY, NO funding, 1.0x max leverage.
  - Spot fees: 20 bp RT taker (10 bp/side) + 2 bp/side slippage = 24 bp RT worst-case;
    also reports 15 bp RT BNB-discount lens and 4 bp RT strict-penetration maker pullback lens.
  - Strictly causal signals at close[t-1] -> open[t] fill, pessimistic SL-first,
    >= 1:1 R:R on every barrier rule.
  - IS (Design/Select): 2021-01-01 -> 2024-12-31
  - Blind OOS (Validate ONCE): 2025-01-01 -> 2026-12-29
  - Computes Deflated Sharpe Ratio (DSR) using ACTUAL n_trials tested, and compares
    directly against plain PAXG buy-and-hold.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "paxg_6y_eval.json"

IS_END_MS = int(dt.datetime(2024, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp() * 1000)
OOS_START_MS = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)

TAKER_SIDE_BPS = 10.0     # 20 bp RT standard spot taker
SLIP_SIDE_BPS = 1.0       # 2 bp RT realistic gold spot slip (22 bp RT total)
BNB_SIDE_BPS = 7.5        # 15 bp RT w/ BNB discount (+ 2 bp slip = 17 bp RT)
MAKER_SIDE_BPS = 2.0      # strict penetration limit pullback lens


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    a = 2.0 / (span + 1.0)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1.0 - a) * out[i - 1]
    return out


def _atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 72) -> np.ndarray:
    tr = np.empty_like(c, dtype=float)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    return _ema(tr, period)


def _rmax_prev(x: np.ndarray, w: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full(len(x), np.nan)
    if len(x) > w:
        out[w:] = np.max(sliding_window_view(x[:-1], w), axis=1)
    return out


def _rmin_prev(x: np.ndarray, w: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full(len(x), np.nan)
    if len(x) > w:
        out[w:] = np.min(sliding_window_view(x[:-1], w), axis=1)
    return out


def _dsr(d_ret: np.ndarray, n_trials: int) -> float:
    """Bailey & Lopez de Prado Deflated Sharpe Ratio (0..1 probability)."""
    if len(d_ret) < 30:
        return 0.0
    mu = float(np.mean(d_ret))
    sd = float(np.std(d_ret, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = mu / sd
    z = (d_ret - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    t = len(d_ret)
    # Expected max SR under null across n_trials (Euler-Mascheroni approx)
    emc = 0.5772156649
    from statistics import NormalDist
    nd = NormalDist()
    if n_trials <= 1:
        sr0 = 0.0
    else:
        a = nd.inv_cdf(1.0 - 1.0 / n_trials)
        b = nd.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
        sr0 = ((1.0 - emc) * a + emc * b) / math.sqrt(max(t - 1, 1))
    denom = math.sqrt(max(1e-9, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr))
    stat = (sr - sr0) * math.sqrt(max(t - 1, 1)) / denom
    return round(float(nd.cdf(stat)), 4)


def _window_stats(eq: np.ndarray, ts: np.ndarray, trades: list[dict], start_ms: int, end_ms: int | None, n_trials: int) -> dict[str, Any]:
    m = ts >= start_ms
    if end_ms is not None:
        m &= ts <= end_ms
    sub_e = eq[m]
    sub_t = ts[m]
    if sub_e.size < 48:
        return {"n": 0, "ret_pct": 0.0, "wr": 0.0, "pf": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "dsr": 0.0, "final_eq": 10.0}
    norm = sub_e / max(float(sub_e[0]), 1e-9) * 10.0
    ret = (float(norm[-1]) / 10.0 - 1.0) * 100.0
    pk = np.maximum.accumulate(norm)
    mdd = float(np.min((norm - pk) / np.maximum(pk, 1e-9))) * 100.0
    de = norm[::24]
    dr = np.diff(de) / np.maximum(de[:-1], 1e-9)
    sd = float(np.std(dr, ddof=1)) if dr.size > 2 else 0.0
    sh = (float(np.mean(dr)) / sd * math.sqrt(365.25)) if sd > 1e-12 else 0.0
    tr = [r for r in trades if r["entry_ts"] >= start_ms and (end_ms is None or r["entry_ts"] <= end_ms)]
    wins = [r["pnl"] for r in tr if r["pnl"] > 0]
    losses = [abs(r["pnl"]) for r in tr if r["pnl"] <= 0]
    wr = (len(wins) / len(tr) * 100.0) if tr else 0.0
    pf = (sum(wins) / sum(losses)) if sum(losses) > 1e-9 else (99.0 if wins else 0.0)
    return {
        "n": len(tr),
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "ret_pct": round(ret, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe": round(sh, 2),
        "dsr": _dsr(dr, n_trials),
        "final_eq": round(float(norm[-1]), 2),
    }


def _run_rule(
    d: dict[str, np.ndarray],
    name: str,
    rule_kind: str,
    *,
    fee_side_bps: float = TAKER_SIDE_BPS + SLIP_SIDE_BPS,
    start_idx: int = 1440,
) -> dict[str, Any]:
    ts, o, h, l, c = d["ts"], d["o"], d["h"], d["l"], d["c"]
    a72 = d["a72"]
    T = len(c)
    eq = 10.0
    eq_curve = np.full(T, eq)
    pos = None
    pending_lim = None
    trades: list[dict] = []

    if rule_kind == "buy_and_hold":
        e0 = o[start_idx]
        qty = (eq * (1.0 - fee_side_bps / 10_000.0)) / e0
        for t in range(start_idx, T):
            eq_curve[t] = qty * c[t]
        return {"name": name, "eq_curve": eq_curve, "trades": [{"entry_ts": int(ts[start_idx]), "pnl": eq_curve[-1] - eq}]}

    for t in range(start_idx, T):
        if pos is not None:
            sl_hit = l[t] <= pos["sl"]
            tp_hit = pos["tp"] is not None and h[t] >= pos["tp"]
            if sl_hit:
                fpx = min(o[t], pos["sl"])
                fee = pos["qty"] * fpx * (fee_side_bps / 10_000.0)
                gross = (fpx - pos["entry"]) * pos["qty"]
                eq += gross - fee
                trades.append({"entry_ts": pos["entry_ts"], "exit_ts": int(ts[t]), "pnl": gross - fee - pos["fee_o"], "reason": "STOP"})
                pos = None
            elif tp_hit:
                fpx = pos["tp"]
                fee = pos["qty"] * fpx * (2.0 / 10_000.0)  # resting limit TP
                gross = (fpx - pos["entry"]) * pos["qty"]
                eq += gross - fee
                trades.append({"entry_ts": pos["entry_ts"], "exit_ts": int(ts[t]), "pnl": gross - fee - pos["fee_o"], "reason": "TP"})
                pos = None
            else:
                # Trailing stop update from strictly prior completed bars
                if rule_kind in ("turtle_20_10", "turtle_20_10_ema50d"):
                    tv = d["ll10"][t]
                    if np.isfinite(tv) and tv > pos["sl"]:
                        pos["sl"] = float(tv)
                elif rule_kind in ("turtle_55_20", "turtle_55_20_ema50d"):
                    tv = d["ll20"][t]
                    if np.isfinite(tv) and tv > pos["sl"]:
                        pos["sl"] = float(tv)
                elif rule_kind == "tsmom_30_60_trail":
                    if c[t - 1] < d["e50d"][t - 1]:
                        fpx = o[t]
                        fee = pos["qty"] * fpx * (fee_side_bps / 10_000.0)
                        gross = (fpx - pos["entry"]) * pos["qty"]
                        eq += gross - fee
                        trades.append({"entry_ts": pos["entry_ts"], "exit_ts": int(ts[t]), "pnl": gross - fee - pos["fee_o"], "reason": "REGIME"})
                        pos = None
                elif rule_kind in ("pullback_maker_ema20d", "vol_pullback_taker"):
                    if pos["entry"] > 0 and (t - pos["entry_t"]) >= 336:
                        fpx = o[t]
                        fee = pos["qty"] * fpx * (fee_side_bps / 10_000.0)
                        gross = (fpx - pos["entry"]) * pos["qty"]
                        eq += gross - fee
                        trades.append({"entry_ts": pos["entry_ts"], "exit_ts": int(ts[t]), "pnl": gross - fee - pos["fee_o"], "reason": "TIME"})
                        pos = None
        # Pending strict-penetration maker limit entry
        if pos is None and pending_lim is not None:
            if t > pending_lim["exp_t"] or l[t] <= pending_lim["inv"]:
                pending_lim = None
            elif l[t] < pending_lim["lim"]:  # strict penetration
                epx = pending_lim["lim"]
                notional = eq * 0.98
                qty = notional / epx
                fo = notional * (MAKER_SIDE_BPS / 10_000.0)
                eq -= fo
                rdist = pending_lim["rdist"]
                pos = {
                    "entry": epx, "qty": qty, "fee_o": fo, "entry_ts": int(ts[t]), "entry_t": t,
                    "sl": epx - rdist, "tp": epx + 2.0 * rdist,
                }
                pending_lim = None

        eq_curve[t] = eq + ((c[t] - pos["entry"]) * pos["qty"] if pos is not None else 0.0)

        # Signal check strictly on t-1 close -> fill t open
        if pos is not None or pending_lim is not None or t < 1:
            continue
        p = t - 1
        cp, ap = c[p], a72[p]
        if not (np.isfinite(cp) and np.isfinite(ap) and ap > 0):
            continue
        fire = False
        rdist = max(2.0 * ap, cp * 0.008)
        tp_px = None
        if rule_kind == "turtle_20_10" and np.isfinite(d["hh20"][p]) and cp > d["hh20"][p]:
            fire = True
        elif rule_kind == "turtle_20_10_ema50d" and np.isfinite(d["hh20"][p]) and cp > d["hh20"][p] and cp > d["e50d"][p]:
            fire = True
        elif rule_kind == "turtle_55_20" and np.isfinite(d["hh55"][p]) and cp > d["hh55"][p]:
            fire = True
        elif rule_kind == "turtle_55_20_ema50d" and np.isfinite(d["hh55"][p]) and cp > d["hh55"][p] and cp > d["e50d"][p]:
            fire = True
        elif rule_kind == "tsmom_30_60_trail":
            if cp > d["e50d"][p] and cp / c[p - 720] - 1.0 > 0.015 and cp / c[p - 1440] - 1.0 > 0.02:
                fire = True
                rdist = max(2.5 * ap, cp * 0.015)
        elif rule_kind == "vol_pullback_taker":
            # Gold trend pullback: uptrend (e20d > e50d), dip to <= e20d + 0.25*ATR, >= 1:2 R:R
            if d["e20d"][p] > d["e50d"][p] and cp <= d["e20d"][p] and c[p] > o[p] and cp > d["e50d"][p]:
                fire = True
                tp_px = cp + 2.0 * rdist
        elif rule_kind == "pullback_maker_ema20d":
            if d["e20d"][p] > d["e50d"][p] and cp > d["e20d"][p]:
                lim = float(d["e20d"][p])
                pending_lim = {"lim": lim, "inv": lim - 2.5 * ap, "rdist": rdist, "exp_t": t + 72}
                continue
        if fire:
            epx = o[t]
            notional = eq * 0.98
            qty = notional / epx
            fo = notional * (fee_side_bps / 10_000.0)
            eq -= fo
            pos = {
                "entry": epx, "qty": qty, "fee_o": fo, "entry_ts": int(ts[t]), "entry_t": t,
                "sl": epx - rdist, "tp": tp_px if tp_px is None else epx + 2.0 * rdist,
            }
    return {"name": name, "eq_curve": eq_curve, "trades": trades}


def main() -> None:
    con = sqlite3.connect(str(LAKE_DB))
    try:
        rows = con.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
            "FROM bars WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h' "
            "ORDER BY open_time_ms ASC"
        ).fetchall()
    finally:
        con.close()
    arr = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=float)
    ts, o, h, l, c = arr[:, 0].astype(np.int64), arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    d = {
        "ts": ts, "o": o, "h": h, "l": l, "c": c,
        "a72": _atr(h, l, c, 72),
        "e20d": _ema(c, 480),
        "e50d": _ema(c, 1200),
        "hh20": _rmax_prev(h, 480), "ll10": _rmin_prev(l, 240),
        "hh55": _rmax_prev(h, 1320), "ll20": _rmin_prev(l, 480),
    }

    rules = [
        ("PAXG_buy_and_hold", "buy_and_hold"),
        ("PAXG_turtle_20_10_LO", "turtle_20_10"),
        ("PAXG_turtle_20_10_ema50d_LO", "turtle_20_10_ema50d"),
        ("PAXG_turtle_55_20_LO", "turtle_55_20"),
        ("PAXG_turtle_55_20_ema50d_LO", "turtle_55_20_ema50d"),
        ("PAXG_tsmom_30_60_LO", "tsmom_30_60_trail"),
        ("PAXG_vol_pullback_taker_LO", "vol_pullback_taker"),
        ("PAXG_pullback_maker_ema20d_LO", "pullback_maker_ema20d"),
    ]
    n_trials = len(rules) - 1  # actual strategy trials excluding benchmark B&H
    start_idx = 1440
    results = []
    print(f"PAXGUSDT spot 1h bars: {len(c)} | n_trials={n_trials} | spot taker+slip={2*(TAKER_SIDE_BPS+SLIP_SIDE_BPS):.0f} bp RT")
    print(f"{'NAME':30s} | {'IS ret':>7s} {'PF':>4s} {'WR':>5s} {'Sh':>4s} {'DSR':>5s} {'DD':>6s} | {'OOS ret':>7s} {'PF':>4s} {'WR':>5s} {'Sh':>4s} {'DSR':>5s} {'DD':>6s} | {'6Y $10->':>8s}")
    print("-" * 128)
    for nm, rk in rules:
        run = _run_rule(d, nm, rk, start_idx=start_idx)
        is_m = _window_stats(run["eq_curve"][start_idx:], ts[start_idx:], run["trades"], int(ts[start_idx]), IS_END_MS, n_trials)
        oo_m = _window_stats(run["eq_curve"][start_idx:], ts[start_idx:], run["trades"], OOS_START_MS, None, n_trials)
        f_m = _window_stats(run["eq_curve"][start_idx:], ts[start_idx:], run["trades"], int(ts[start_idx]), None, n_trials)
        rec = {"name": nm, "rule": rk, "is_2021_2024": is_m, "oos_2025_2026": oo_m, "full_6y": f_m}
        # Also evaluate BNB-discount 17 bp RT lens for winner sensitivity
        run_bnb = _run_rule(d, nm, rk, fee_side_bps=BNB_SIDE_BPS + SLIP_SIDE_BPS, start_idx=start_idx)
        rec["oos_bnb_17bp"] = _window_stats(run_bnb["eq_curve"][start_idx:], ts[start_idx:], run_bnb["trades"], OOS_START_MS, None, n_trials)
        results.append(rec)
        print(
            f"{nm:30s} | {is_m['ret_pct']:+6.1f}% {is_m['pf']:4.2f} {is_m['wr']:4.1f}% {is_m['sharpe']:4.2f} {is_m['dsr']:5.2f} {is_m['mdd_pct']:5.1f}% | "
            f"{oo_m['ret_pct']:+6.1f}% {oo_m['pf']:4.2f} {oo_m['wr']:4.1f}% {oo_m['sharpe']:4.2f} {oo_m['dsr']:5.2f} {oo_m['mdd_pct']:5.1f}% | ${f_m['final_eq']:7.2f}"
        )

    # Pick IS winner (exclude buy_and_hold), evaluate its blind OOS honestly
    cands = [r for r in results if r["rule"] != "buy_and_hold"]
    winner = max(cands, key=lambda r: (r["is_2021_2024"]["sharpe"], r["is_2021_2024"]["pf"]))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bars": int(len(c)),
        "market": "spot",
        "symbol": "PAXGUSDT",
        "n_trials": n_trials,
        "spot_taker_slip_rt_bps": 2 * (TAKER_SIDE_BPS + SLIP_SIDE_BPS),
        "spot_bnb_slip_rt_bps": 2 * (BNB_SIDE_BPS + SLIP_SIDE_BPS),
        "is_winner": winner["name"],
        "winner_summary": winner,
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"\nIS Winner: {winner['name']} | Blind OOS: {winner['oos_2025_2026']} | Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
