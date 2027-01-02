#!/usr/bin/env python3
"""Step 13 (A3): Test new external macro / gold order-flow features on ETAL 6h & 12h intraday.

Fetches FREE public Yahoo Finance daily/hourly gold-ecosystem proxies (gracefully skipping
if rate-limited or unreachable):
  - GC=F (COMEX Gold Futures 1h/daily)
  - SI=F (Silver Futures — gold/silver ratio risk impulse!)
  - GLD  (SPDR Gold Trust ETF — institutional volume & gap proxy!)
  - ^GVZ (CBOE Gold Volatility Index!)
Combined with already-cached `macro.db` (dxy_broad, us10y_yield, vix, hy_spread) and
Binance `PAXGUSDT` spot order-flow (taker_buy_base, quote_volume, trade count, LBMA fixes).

Strictly anti-overfitting: 2021-2024 IS -> Blind 2025-2026 OOS, long-only spot, zero funding.
Reports BOTH Taker 22 bp RT AND Maker 10 bp RT (-5 bp passive limit).
Outputs gitignored data/step13_etal_intraday_ext.json.
"""
from __future__ import annotations

import json
import math
import sqlite3
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
MACRO_DB = ROOT / "data" / "market_store" / "macro.db"
OUT_JSON = ROOT / "data" / "step13_etal_intraday_ext.json"
SPLIT_MS = 1735689600_000  # 2025-01-01


def _fetch_yf_daily(ticker: str, range_s: str = "6y") -> list[tuple[int, float, float]]:
    """Return list of (day_close_ms, close, volume) from public Yahoo chart API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(ticker)}?interval=1d&range={range_s}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 P11-Research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        res = (data.get("chart") or {}).get("result") or []
        if not res:
            return []
        ts_list = res[0].get("timestamp") or []
        q = ((res[0].get("indicators") or {}).get("quote") or [{}])[0]
        closes = q.get("close") or []
        vols = q.get("volume") or []
        out = []
        for t, c, v in zip(ts_list, closes, vols):
            if c is None or not math.isfinite(float(c)):
                continue
            # Strictly lag daily close by +1 full day (86400s) to prevent any intraday lookahead!
            out.append((int(t) * 1000 + 86_400_000, float(c), float(v or 0.0)))
        return out
    except Exception as exc:
        print(f"  YF {ticker} skipped: {type(exc).__name__}: {exc}", flush=True)
        return []


def _ffill_causal(ts_grid: np.ndarray, pts: list[tuple[int, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    c_out = np.zeros(len(ts_grid), dtype=np.float64)
    v_out = np.zeros(len(ts_grid), dtype=np.float64)
    idx = 0
    cc, vv = 0.0, 0.0
    for i, t in enumerate(ts_grid):
        ti = int(t)
        while idx < len(pts) and pts[idx][0] <= ti:
            cc, vv = pts[idx][1], pts[idx][2]
            idx += 1
        c_out[i], v_out[i] = cc, vv
    return c_out, v_out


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
    print("Fetching external gold-ecosystem proxies (strict +24h causal lag)...", flush=True)
    ext_raw: dict[str, list[tuple[int, float, float]]] = {}
    for tk in ("GC=F", "SI=F", "GLD", "^GVZ"):
        pts = _fetch_yf_daily(tk, "6y")
        ext_raw[tk] = pts
        print(f"  {tk:6s}: {len(pts)} daily rows", flush=True)

    con = sqlite3.connect(str(LAKE_DB))
    rows = con.execute(
        """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base, trades
           FROM bars WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h'
           ORDER BY open_time_ms ASC"""
    ).fetchall()
    brows = con.execute(
        "SELECT open_time_ms, close FROM bars WHERE symbol='BTCUSDT' AND market='spot' AND interval='1h' ORDER BY open_time_ms ASC"
    ).fetchall()
    con.close()

    arr = np.asarray(rows, dtype=np.float64)
    ts, op, _hi, lo, cl, vol, tb, trd = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 7]
    n = len(arr)
    bmap = {int(t): float(c) for t, c in brows if c}
    btc_cl = np.array([bmap.get(int(t), 0.0) for t in ts], dtype=np.float64)

    gc_c, _ = _ffill_causal(ts, ext_raw.get("GC=F", []))
    si_c, _ = _ffill_causal(ts, ext_raw.get("SI=F", []))
    gld_c, gld_v = _ffill_causal(ts, ext_raw.get("GLD", []))
    gvz_c, _ = _ffill_causal(ts, ext_raw.get("^GVZ", []))

    # Macro DB causal
    mcon = sqlite3.connect(str(MACRO_DB))
    def _mload(ser: str) -> np.ndarray:
        mr = mcon.execute("SELECT day_ms, value, lag_days FROM series_daily WHERE series=? ORDER BY day_ms ASC", (ser,)).fetchall()
        pts = [(int(d) + int(lg) * 86_400_000, float(v), 0.0) for d, v, lg in mr if v is not None and math.isfinite(float(v))]
        c, _ = _ffill_causal(ts, pts)
        return c
    dxy = _mload("dxy_broad")
    us10y = _mload("us10y_yield")
    vix = _mload("vix")
    mcon.close()

    # Derived causal features
    sma20d = np.convolve(cl, np.ones(480) / 480.0, mode="full")[:n]
    imb = np.where(vol > 1e-9, (tb / np.maximum(vol, 1e-12)) - 0.5, 0.0)
    utc_h = (ts.astype(np.int64) // 3_600_000) % 24
    # COMEX premium / discount: GC=F lagged vs PAXG current (big discount = PAXG lagged or weekend drift!)
    gc_prem_bp = np.where((gc_c > 0) & (cl > 0), (gc_c / np.maximum(cl, 1e-12) - 1.0) * 10_000.0, 0.0)
    # Gold/Silver ratio 5d change (falling ratio = precious metals risk-on tailwind!)
    gsr = np.where((si_c > 0) & (gc_c > 0), gc_c / np.maximum(si_c, 1e-9), 0.0)
    gsr_chg5 = np.zeros(n)
    dxy_chg5 = np.zeros(n)
    y10_chg5 = np.zeros(n)
    btc_r12 = np.zeros(n)
    paxg_r12 = np.zeros(n)
    gld_v_ma = np.convolve(gld_v, np.ones(480) / 480.0, mode="full")[:n]
    for i in range(120, n):
        if gsr[i - 120] > 0:
            gsr_chg5[i] = gsr[i] / gsr[i - 120] - 1.0
        if dxy[i - 120] > 0:
            dxy_chg5[i] = dxy[i] / dxy[i - 120] - 1.0
        y10_chg5[i] = us10y[i] - us10y[i - 120]
        if btc_cl[i - 12] > 0 and btc_cl[i] > 0:
            btc_r12[i] = btc_cl[i] / btc_cl[i - 12] - 1.0
        if cl[i - 12] > 0:
            paxg_r12[i] = cl[i] / cl[i - 12] - 1.0

    # 1. COMEX basis catch-up (GC=F > PAXG +25bp, trend up)
    def s_comex_catchup(i: int) -> bool:
        return gc_c[i] > 0 and gc_prem_bp[i] > 25.0 and cl[i] > sma20d[i]

    # 2. Gold/Silver ratio breakout tailwind (Silver outperforming gold = reflation impulse)
    def s_gsr_reflation(i: int) -> bool:
        return gsr[i] > 0 and gsr_chg5[i] < -0.015 and cl[i] > sma20d[i] and (11 <= int(utc_h[i]) <= 18)

    # 3. Real-yield + DXY double tailwind
    def s_yield_dxy(i: int) -> bool:
        return dxy_chg5[i] < -0.004 and y10_chg5[i] < -0.08 and cl[i] > sma20d[i]

    # 4. Low GVZ calm trend + high GLD institutional volume
    def s_gvz_gld_flow(i: int) -> bool:
        return (gvz_c[i] > 0 and gvz_c[i] < 19.0 and gld_v[i] > 1.2 * max(gld_v_ma[i], 1e-9) and cl[i] > sma20d[i] and (12 <= int(utc_h[i]) <= 17))

    # 5. Gold-vs-BTC safe-haven decoupling (BTC dumping < -2%, PAXG flat/up > +10bp)
    def s_safe_haven_decouple(i: int) -> bool:
        return btc_r12[i] < -0.02 and paxg_r12[i] > 0.001 and cl[i] > sma20d[i]

    # 6. LBMA PM Fix window (14-16 UTC) + positive order-flow + trend
    def s_lbma_pm_fix(i: int) -> bool:
        return (14 <= int(utc_h[i]) <= 16) and float(np.mean(imb[i - 2 : i + 1])) > 0.08 and trd[i] > 0 and cl[i] > sma20d[i] and vix[i] >= 14.0

    # 7. Combined external gold macro confluence (any 2 of: DXY down, Y10 down, GSR down, GC prem > 15bp)
    def s_ext_confluence(i: int) -> bool:
        pts = (
            int(dxy_chg5[i] < -0.003)
            + int(y10_chg5[i] < -0.05)
            + int(gsr_chg5[i] < -0.01)
            + int(gc_prem_bp[i] > 15.0)
        )
        return pts >= 2 and cl[i] > sma20d[i] and (11 <= int(utc_h[i]) <= 18)

    strats = [
        ("COMEX_GC_CATCHUP", s_comex_catchup),
        ("GSR_SILVER_REFLATION", s_gsr_reflation),
        ("DXY_US10Y_TAILWIND", s_yield_dxy),
        ("GVZ_LOW_GLD_VOL", s_gvz_gld_flow),
        ("BTC_CRASH_SAFE_HAVEN", s_safe_haven_decouple),
        ("LBMA_PM_FIX_FLOW", s_lbma_pm_fix),
        ("EXT_MACRO_CONFL_2OF4", s_ext_confluence),
    ]

    is_days = max(1.0, (min(SPLIT_MS, int(ts[-1])) - int(ts[500])) / 86_400_000.0)
    oos_days = max(1.0, (int(ts[-1]) - max(SPLIT_MS, int(ts[500]))) / 86_400_000.0)
    results = []
    for h in (6, 12, 24):
        print(f"\n=== H={h}h EXTERNAL GOLD/MACRO TEST (PAXGUSDT spot, long-only) ===", flush=True)
        for name, fn in strats:
            is_tkr, oos_tkr, is_mkr, oos_mkr = [], [], [], []
            cd = -1
            for i in range(500, n - h - 2):
                if i < cd or not fn(i):
                    continue
                en, ex = float(op[i + 1]), float(cl[i + h])
                if not (en > 0 and ex > 0):
                    continue
                (is_tkr if int(ts[i]) < SPLIT_MS else oos_tkr).append((ex / en - 1.0) * 10_000.0 - 22.0)
                lim = en * (1.0 - 0.0005)
                if float(lo[i + 1]) < lim:
                    (is_mkr if int(ts[i]) < SPLIT_MS else oos_mkr).append((ex / lim - 1.0) * 10_000.0 - 10.0)
                cd = i + h
            ti, to, mi, mo = _metrics(is_tkr, is_days), _metrics(oos_tkr, oos_days), _metrics(is_mkr, is_days), _metrics(oos_mkr, oos_days)
            results.append({"h": h, "name": name, "tkr_is": ti, "tkr_oos": to, "mkr_is": mi, "mkr_oos": mo})
            print(
                f"  {name:22s} | TKR IS {ti['bp']:+6.1f} (n={ti['n']:3d}) OOS {to['bp']:+6.1f} (n={to['n']:3d} WR {to['wr']:4.1f}% PF {to['pf']:.2f}) | "
                f"MKR10 IS {mi['bp']:+6.1f} OOS {mo['bp']:+6.1f} (n={mo['n']:3d} WR {mo['wr']:4.1f}% PF {mo['pf']:.2f})",
                flush=True,
            )

    OUT_JSON.write_text(json.dumps({"proxies": {k: len(v) for k, v in ext_raw.items()}, "results": results}, indent=2))
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
