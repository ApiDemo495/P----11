#!/usr/bin/env python3
"""Phase 12B: Replace losing ETAL intraday mean-reversion with 6 literature-grounded
gold/XAUUSD intraday breakout/momentum/macro strategies on 6Y PAXGUSDT spot (1h).

Strict anti-overfitting split:
  - DESIGN (IS): 2021-01-01 .. 2024-12-31
  - BLIND OOS:   2025-01-01 .. latest
Evaluates H=6h, H=12h, and H=24h (1d) side-by-side under BOTH:
  - Taker 22 bp RT (20 bp VIP0 spot + 2 bp slip)
  - Maker 10 bp RT (passive -5 bp limit fill strictly requiring low[i+1] < limit)
Long-only, zero funding, market='spot'. Outputs gitignored data/phase12b_etal_intraday.json.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
MACRO_DB = ROOT / "data" / "market_store" / "macro.db"
OUT_JSON = ROOT / "data" / "phase12b_etal_intraday.json"
SPLIT_MS = 1735689600_000  # 2025-01-01 00:00:00 UTC


def _load_macro_causal(ts_grid: np.ndarray, series: str) -> np.ndarray:
    if not MACRO_DB.is_file():
        return np.zeros(len(ts_grid), dtype=np.float64)
    con = sqlite3.connect(str(MACRO_DB))
    rows = con.execute(
        "SELECT day_ms, value, lag_days FROM series_daily WHERE series=? ORDER BY day_ms ASC",
        (series,),
    ).fetchall()
    con.close()
    avail = [(int(r[0]) + int(r[2]) * 86_400_000, float(r[1])) for r in rows if r[1] is not None and math.isfinite(float(r[1]))]
    out = np.zeros(len(ts_grid), dtype=np.float64)
    ai = 0
    cur = 0.0
    for idx, t in enumerate(ts_grid):
        ti = int(t)
        while ai < len(avail) and avail[ai][0] <= ti:
            cur = avail[ai][1]
            ai += 1
        out[idx] = cur
    return out


def _metrics(rets: list[float], days: float) -> dict[str, Any]:
    if not rets:
        return {"n": 0, "per_d": 0.0, "wr": 0.0, "bp": 0.0, "pf": 0.0}
    a = np.asarray(rets, dtype=np.float64)
    g = float(a[a > 0].sum())
    l = float(-a[a < 0].sum())
    return {
        "n": int(a.size),
        "per_d": round(float(a.size) / max(days, 1.0), 2),
        "wr": round(float((a > 0).mean() * 100.0), 1),
        "bp": round(float(a.mean()), 2),
        "pf": round(g / l if l > 1e-9 else (9.99 if g > 0 else 0.0), 2),
    }


def main() -> int:
    con = sqlite3.connect(str(LAKE_DB))
    rows = con.execute(
        """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
           FROM bars WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h'
           ORDER BY open_time_ms ASC"""
    ).fetchall()
    con.close()
    arr = np.asarray(rows, dtype=np.float64)
    ts, op, hi, lo, cl, vol, tb = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    n = len(arr)

    dxy = _load_macro_causal(ts, "dxy_broad")
    vix = _load_macro_causal(ts, "vix")
    dxy_chg5 = np.zeros(n)
    for i in range(120, n):
        if dxy[i - 120] > 0:
            dxy_chg5[i] = dxy[i] / dxy[i - 120] - 1.0

    # Precompute daily Asian range (00-06 UTC), Prev-Day High, ATR-24h, 20d SMA, Taker imb
    prev_c = np.roll(cl, 1)
    prev_c[0] = cl[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    atr24 = np.convolve(tr, np.ones(24) / 24.0, mode="full")[:n]
    atr120 = np.convolve(tr, np.ones(120) / 120.0, mode="full")[:n]
    sma20d = np.convolve(cl, np.ones(480) / 480.0, mode="full")[:n]
    imb = np.where(vol > 1e-9, (tb / np.maximum(vol, 1e-12)) - 0.5, 0.0)
    utc_h = ((ts.astype(np.int64) // 3_600_000) % 24)
    day_id = (ts.astype(np.int64) // 86_400_000)

    asian_hi: dict[int, float] = {}
    day_hi: dict[int, float] = {}
    for i in range(n):
        d = int(day_id[i])
        day_hi[d] = max(day_hi.get(d, -1e18), float(hi[i]))
        if int(utc_h[i]) <= 6:
            asian_hi[d] = max(asian_hi.get(d, -1e18), float(hi[i]))

    is_days = max(1.0, (min(SPLIT_MS, int(ts[-1])) - int(ts[500])) / 86_400_000.0)
    oos_days = max(1.0, (int(ts[-1]) - max(SPLIT_MS, int(ts[500]))) / 86_400_000.0)

    def sig_asian_bo(i: int) -> bool:
        d = int(day_id[i])
        ah = asian_hi.get(d, 0.0)
        return (7 <= int(utc_h[i]) <= 16) and ah > 0 and cl[i] > ah and cl[i - 1] <= ah and cl[i] > sma20d[i]

    def sig_london_orb(i: int) -> bool:
        # 07:00 UTC open bar + 0.5 * ATR24 volatility-adjusted threshold breakout
        return (8 <= int(utc_h[i]) <= 14) and cl[i] > cl[i - 1] + 0.5 * atr24[i - 1] and cl[i] > sma20d[i]

    def sig_pdh_bo(i: int) -> bool:
        pdh = day_hi.get(int(day_id[i]) - 1, 0.0)
        return (7 <= int(utc_h[i]) <= 18) and pdh > 0 and cl[i] > pdh and cl[i - 1] <= pdh and cl[i] > sma20d[i]

    def sig_squeeze_bo(i: int) -> bool:
        # Volatility squeeze release upward (ATR24 < 0.80 * ATR120 -> break 12h high)
        hi12 = float(np.max(hi[i - 12 : i]))
        return atr24[i - 1] < 0.82 * max(atr120[i - 1], 1e-9) and cl[i] > hi12 and cl[i] > sma20d[i]

    def sig_macro_dxy(i: int) -> bool:
        return (7 <= int(utc_h[i]) <= 17) and dxy_chg5[i] < -0.003 and vix[i] >= 16.0 and cl[i] > sma20d[i] and (cl[i] / cl[i - 6] - 1.0) > 0.001

    def sig_flow_mom(i: int) -> bool:
        return (12 <= int(utc_h[i]) <= 17) and float(np.mean(imb[i - 3 : i + 1])) > 0.08 and (cl[i] / cl[i - 6] - 1.0) > 0.002 and cl[i] > sma20d[i]

    strats = [
        ("ASIAN_RANGE_BO", sig_asian_bo),
        ("LONDON_ORB_ATR", sig_london_orb),
        ("PREV_DAY_HIGH_BO", sig_pdh_bo),
        ("VOL_SQUEEZE_BO", sig_squeeze_bo),
        ("MACRO_DXY_VIX_TREND", sig_macro_dxy),
        ("NY_FLOW_MOMENTUM", sig_flow_mom),
    ]

    all_out: list[dict[str, Any]] = []
    for h in (6, 12, 24):
        print(f"\n=== H={h}h (PAXGUSDT spot, long-only, zero funding) ===", flush=True)
        for name, fn in strats:
            is_tkr, oos_tkr, is_mkr, oos_mkr = [], [], [], []
            cooldown = -1
            for i in range(500, n - h - 2):
                if i < cooldown:
                    continue
                if not fn(i):
                    continue
                en = float(op[i + 1])
                ex = float(cl[i + h])
                if not (en > 0 and ex > 0):
                    continue
                b_list = is_tkr if int(ts[i]) < SPLIT_MS else oos_tkr
                b_list.append((ex / en - 1.0) * 10_000.0 - 22.0)
                # Maker limit -5 bp strictly filled if low[i+1] < lim
                lim = en * (1.0 - 0.0005)
                if float(lo[i + 1]) < lim:
                    m_list = is_mkr if int(ts[i]) < SPLIT_MS else oos_mkr
                    m_list.append((ex / lim - 1.0) * 10_000.0 - 10.0)
                cooldown = i + h  # strictly non-overlapping trades!
            row = {
                "h": h, "name": name,
                "tkr_is": _metrics(is_tkr, is_days), "tkr_oos": _metrics(oos_tkr, oos_days),
                "mkr_is": _metrics(is_mkr, is_days), "mkr_oos": _metrics(oos_mkr, oos_days),
            }
            all_out.append(row)
            ti, to, mi, mo = row["tkr_is"], row["tkr_oos"], row["mkr_is"], row["mkr_oos"]
            print(
                f"  {name:20s} | TKR IS {ti['bp']:+6.1f} (n={ti['n']:3d}) OOS {to['bp']:+6.1f} (n={to['n']:3d} WR {to['wr']:4.1f}% PF {to['pf']:.2f}) | "
                f"MKR10 IS {mi['bp']:+6.1f} (PF {mi['pf']:.2f}) OOS {mo['bp']:+6.1f} (n={mo['n']:3d} WR {mo['wr']:4.1f}% PF {mo['pf']:.2f})",
                flush=True,
            )

    OUT_JSON.write_text(json.dumps({"results": all_out}, indent=2))
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
