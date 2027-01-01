#!/usr/bin/env python3
"""Dedicated 6-Year PAXG Spot Long-Only Strategy Upgrade (`market='spot'`, 22 bp RT).

Zero lookahead, zero funding, causal `macro.db` (`dxy_broad` lag=2d, `us10y_yield` lag=2d,
`vix` lag=1d, `stablecoin_mcap_usd` lag=1d). Tests 10 clean economically motivated gold
strategies targeting blind 2025-2026 OOS: **Monthly WR > 55% AND PF > 1.10**.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.khot_operator import MACRO_DB_DEFAULT  # noqa: E402
from app.tsmom_engine import LAKE_DB_DEFAULT  # noqa: E402

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "paxg_upgrade_6y.json"
FEE_RT = 0.0022  # 20 bp VIP0 spot taker RT + 2 bp slippage


def _load_macro_series(t_grid: np.ndarray, series: str) -> np.ndarray:
    con = sqlite3.connect(str(MACRO_DB_DEFAULT))
    try:
        rows = con.execute(
            "SELECT day_ms, value, lag_days FROM series_daily WHERE series=? ORDER BY day_ms ASC",
            (series,),
        ).fetchall()
    finally:
        con.close()
    avail = [(int(r[0]) + int(r[2]) * 86_400_000, float(r[1])) for r in rows if r[1] is not None and math.isfinite(float(r[1]))]
    out = np.zeros(len(t_grid), dtype=np.float64)
    ai = 0
    cur = 0.0
    for idx, t_ms in enumerate(t_grid):
        while ai < len(avail) and avail[ai][0] <= int(t_ms):
            cur = avail[ai][1]
            ai += 1
        out[idx] = cur
    return out


def _eval_long_only(t_grid: np.ndarray, o: np.ndarray, c: np.ndarray, signal: np.ndarray, *, hold_h: int) -> dict[str, Any]:
    ts_2025 = int(dt.datetime(2025, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    ts_2026 = int(dt.datetime(2026, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    # Non-overlapping sequential positions (strictly causal)
    full_b: list[float] = []
    oos_b: list[float] = []
    b25: list[float] = []
    b26: list[float] = []
    mon_full: dict[str, float] = {}
    mon_oos: dict[str, float] = {}
    i = 1500
    while i < len(c) - hold_h - 1:
        if signal[i - 1]:
            ret_net = (c[i + hold_h - 1] / o[i]) - 1.0 - FEE_RT
            bp = ret_net * 1e4
            full_b.append(bp)
            d_obj = dt.datetime.fromtimestamp(int(t_grid[i]) / 1000.0, tz=dt.UTC)
            mk = d_obj.strftime("%Y-%m")
            mon_full[mk] = mon_full.get(mk, 0.0) + bp
            if t_grid[i] >= ts_2025:
                oos_b.append(bp)
                mon_oos[mk] = mon_oos.get(mk, 0.0) + bp
                (b25 if t_grid[i] < ts_2026 else b26).append(bp)
            i += hold_h
        else:
            i += 24  # daily re-check when flat

    def _stats(arr_l: list[float], mons: dict[str, float]) -> dict[str, Any]:
        if not arr_l:
            return {"n": 0, "wr_pct": 0.0, "pf": 0.0, "ev_bp": 0.0, "mon_wr_pct": 0.0, "mdd_pct": 0.0}
        a = np.asarray(arr_l, dtype=np.float64)
        gw, gl = float(np.sum(a[a > 0])), -float(np.sum(a[a < 0]))
        pf = (gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
        eq = np.cumprod(1.0 + np.clip(a / 1e4, -0.9, 2.0))
        pk = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
        mdd = float(np.min(eq / pk - 1.0) * 100.0)
        mv = list(mons.values())
        mwr = (sum(1 for x in mv if x > 0) / len(mv) * 100.0) if mv else 0.0
        return {
            "n": int(len(a)),
            "wr_pct": round(float(np.mean(a > 0)) * 100.0, 1),
            "pf": round(pf, 2),
            "ev_bp": round(float(np.mean(a)), 1),
            "mon_wr_pct": round(mwr, 1),
            "mdd_pct": round(mdd, 1),
        }

    fs = _stats(full_b, mon_full)
    os_ = _stats(oos_b, mon_oos)
    ev25 = round(float(np.mean(b25)), 1) if b25 else 0.0
    ev26 = round(float(np.mean(b26)), 1) if b26 else 0.0
    target_hit = bool(os_["mon_wr_pct"] > 55.0 and os_["pf"] > 1.10 and os_["n"] >= 15 and ev25 > 0 and ev26 > 0)
    return {"full": fs, "oos": os_, "ev_2025": ev25, "ev_2026": ev26, "target_hit": target_hit}


def main() -> None:
    con = sqlite3.connect(str(LAKE_DB_DEFAULT))
    try:
        rows = con.execute(
            "SELECT open_time_ms, open, high, low, close, volume FROM bars "
            "WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h' ORDER BY open_time_ms ASC"
        ).fetchall()
    finally:
        con.close()
    a = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=np.float64)
    t, o, h, l, c, v = a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]

    def _ret(lag: int) -> np.ndarray:
        r = np.zeros_like(c)
        r[lag:] = np.log(np.maximum(c[lag:], 1e-12) / np.maximum(c[:-lag], 1e-12))
        return r

    def _sma(x: np.ndarray, w: int) -> np.ndarray:
        cs = np.concatenate(([0.0], np.cumsum(x)))
        out = np.copy(x)
        out[w - 1 :] = (cs[w:] - cs[:-w]) / float(w)
        return out

    def _roll_max(x: np.ndarray, w: int) -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view
        out = np.copy(x)
        out[w - 1 :] = np.max(sliding_window_view(x, w), axis=1)
        return out

    r24, r168, r336, r720, r1440 = _ret(24), _ret(168), _ret(336), _ret(720), _ret(1440)
    sma200d = _sma(c, 200 * 24)
    sma50d = _sma(c, 50 * 24)
    sma20d = _sma(c, 20 * 24)
    hi20d = _roll_max(h, 20 * 24)
    dxy = _load_macro_series(t, "dxy_broad")
    us10y = _load_macro_series(t, "us10y_yield")
    vix = _load_macro_series(t, "vix")
    dxy_d30 = np.zeros_like(dxy)
    dxy_d30[720:] = (dxy[720:] - dxy[:-720]) / np.maximum(dxy[:-720], 1e-6)
    y10_d30 = np.zeros_like(us10y)
    y10_d30[720:] = us10y[720:] - us10y[:-720]

    # Rolling 14d z-score pullback inside uptrend
    sd20 = np.maximum(1e-6, np.sqrt(np.maximum(0.0, _sma(c * c, 20 * 24) - sma20d * sma20d)))
    z20 = (c - sma20d) / sd20

    strats: list[tuple[str, np.ndarray, int]] = [
        ("BUY_AND_HOLD_168h", np.ones(len(c), dtype=bool), 168),
        ("TSMOM_30_60_168h", (r720 > 0) & (r1440 > 0), 168),
        ("TSMOM_14_30_168h", (r336 > 0) & (r720 > 0), 168),
        ("TSMOM_7_30_168h", (r168 > 0) & (r720 > 0), 168),
        ("EMA_50_200_GOLD_168h", (sma50d > sma200d) & (c > sma50d), 168),
        ("DONCHIAN_20d_BO_168h", c >= np.roll(hi20d, 1) * 0.999, 168),
        ("TREND_PULLBACK_Z_168h", (c > sma200d) & (z20 < -0.5), 168),
        ("MACRO_DXY_INV_168h", (dxy_d30 <= 0.0) & (c > sma200d), 168),
        ("MACRO_Y10_VIX_SH_168h", ((y10_d30 <= 0.05) | (vix >= 20.0)) & (r720 > 0), 168),
        ("GOLD_REGIME_CORE_336h", (c > sma200d) & (r720 > 0) & (dxy_d30 <= 0.015), 336),
        ("GOLD_MULTI_VOTE_168h", (((r720 > 0).astype(int) + (c > sma200d).astype(int) + (dxy_d30 <= 0.005).astype(int) + (y10_d30 <= 0.1).astype(int)) >= 3), 168),
    ]

    results = []
    print(f"=== PAXG SPOT LONG-ONLY (n_trials={len(strats)}, 22 bp RT, zero funding, macro causal lag) ===")
    print(f"{'STRATEGY':24s} {'fN':>3s} {'fEV':>6s} {'fPF':>5s} {'fMWR':>6s} | {'oN':>3s} {'oEV':>6s} {'oPF':>5s} {'oMWR':>6s} {'25':>6s} {'26':>6s} {'GATE':>4s}")
    print("-" * 102)
    for name, sig, hh in strats:
        r = _eval_long_only(t, o, c, sig, hold_h=hh)
        r["strategy"] = name
        r["hold_h"] = hh
        results.append(r)
        fs, os_ = r["full"], r["oos"]
        print(f"{name:24s} {fs['n']:3d} {fs['ev_bp']:+6.1f} {fs['pf']:5.2f} {fs['mon_wr_pct']:5.1f}% | {os_['n']:3d} {os_['ev_bp']:+6.1f} {os_['pf']:5.2f} {os_['mon_wr_pct']:5.1f}% {r['ev_2025']:+6.1f} {r['ev_2026']:+6.1f} {'PASS' if r['target_hit'] else '----':>4s}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"n_trials_total": len(strats), "fee_rt_bps": 22.0, "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
