#!/usr/bin/env python3
"""Step 14 (A2): Deep research on ETAL PAXGUSDT 6h & 12h intraday profitability.

User mandate: "don't want break even i want profitability" — tests 10 distinct
quantitative gold/PAXG hypotheses using BOTH:
  - 6Y PAXGUSDT spot 1h (`lake.db`, 2021-2024 IS -> Blind 2025-2026 OOS)
  - Real Yahoo Finance INTRADAY 1h `GC=F`, `SI=F`, `DX-Y.NYB`, `GLD` (max 730d = 2025-2026,
    strictly causal lagged bar [t-1] — honestly labelled 2Y walk-forward split 2025 IS / 2026 OOS!)
  - Multi-fee reality check:
      * Binance Spot Taker 22 bp RT (20 + 2 slip)
      * Binance Spot Maker 10 bp RT (-5 bp passive limit)
      * BNB-Discount Spot Maker 7.5 bp RT (-3 bp passive limit)
      * Low-fee Gold Perp/CFD 5 bp RT (PAXGUSDT perp / tight XAUUSD ECN reference)

Outputs gitignored data/step14_etal_6h_12h_deep.json.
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
OUT_JSON = ROOT / "data" / "step14_etal_6h_12h_deep.json"
SPLIT_6Y_MS = 1735689600_000  # 2025-01-01
SPLIT_2Y_MS = 1767225600_000  # 2026-01-01


def _fetch_yf_1h(ticker: str) -> list[tuple[int, float, float]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(ticker)}?interval=1h&range=730d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 P11-Research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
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
            # Strictly shift bar OPEN -> CLOSE (+3600s) so bar is complete before reading!
            out.append((int(t) * 1000 + 3_600_000, float(c), float(v or 0.0)))
        return out
    except Exception as exc:
        print(f"  YF 1h {ticker} skipped: {type(exc).__name__}: {exc}", flush=True)
        return []


def _ffill_1h(ts_grid: np.ndarray, pts: list[tuple[int, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    co = np.zeros(len(ts_grid), dtype=np.float64)
    vo = np.zeros(len(ts_grid), dtype=np.float64)
    idx = 0
    cc, vv = 0.0, 0.0
    for i, t in enumerate(ts_grid):
        ti = int(t)
        while idx < len(pts) and pts[idx][0] <= ti:
            cc, vv = pts[idx][1], pts[idx][2]
            idx += 1
        co[i], vo[i] = cc, vv
    return co, vo


def _metrics(rets: list[float]) -> dict[str, Any]:
    if not rets:
        return {"n": 0, "wr": 0.0, "bp": 0.0, "pf": 0.0}
    a = np.asarray(rets, dtype=np.float64)
    g = float(a[a > 0].sum())
    l = float(-a[a < 0].sum())
    return {
        "n": int(a.size),
        "wr": round(float((a > 0).mean() * 100.0), 1),
        "bp": round(float(a.mean()), 2),
        "pf": round(g / l if l > 1e-9 else (9.99 if g > 0 else 0.0), 2),
    }


def _eval_strat(
    ts: np.ndarray, op: np.ndarray, lo: np.ndarray, cl: np.ndarray,
    fn: Any, h: int, start_i: int, split_ms: int,
) -> dict[str, Any]:
    n = len(ts)
    is_t22, oos_t22 = [], []
    is_m10, oos_m10 = [], []
    is_m75, oos_m75 = [], []
    is_p5, oos_p5 = [], []
    cd = -1
    for i in range(start_i, n - h - 2):
        if i < cd or not fn(i):
            continue
        en, ex = float(op[i + 1]), float(cl[i + h])
        if not (en > 0 and ex > 0):
            continue
        gross = (ex / en - 1.0) * 10_000.0
        is_b = int(ts[i]) < split_ms
        (is_t22 if is_b else oos_t22).append(gross - 22.0)
        (is_p5 if is_b else oos_p5).append(gross - 5.0)
        lim5 = en * (1.0 - 0.0005)
        if float(lo[i + 1]) < lim5:
            (is_m10 if is_b else oos_m10).append((ex / lim5 - 1.0) * 10_000.0 - 10.0)
        lim3 = en * (1.0 - 0.0003)
        if float(lo[i + 1]) < lim3:
            (is_m75 if is_b else oos_m75).append((ex / lim3 - 1.0) * 10_000.0 - 7.5)
        cd = i + h
    return {
        "tkr22_is": _metrics(is_t22), "tkr22_oos": _metrics(oos_t22),
        "mkr10_is": _metrics(is_m10), "mkr10_oos": _metrics(oos_m10),
        "mkr75_is": _metrics(is_m75), "mkr75_oos": _metrics(oos_m75),
        "ecn5_is": _metrics(is_p5), "ecn5_oos": _metrics(oos_p5),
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
    utc_h = (ts.astype(np.int64) // 3_600_000) % 24
    dow = ((ts.astype(np.int64) // 86_400_000) + 4) % 7  # 0=Mon..6=Sun

    rets = np.zeros(n)
    rets[1:] = np.diff(np.log(np.maximum(cl, 1e-12)))
    sma20d = np.convolve(cl, np.ones(480) / 480.0, mode="full")[:n]
    sma7d = np.convolve(cl, np.ones(168) / 168.0, mode="full")[:n]
    imb = np.where(vol > 1e-9, (tb / np.maximum(vol, 1e-12)) - 0.5, 0.0)
    prev_c = np.roll(cl, 1)
    prev_c[0] = cl[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    atr24 = np.convolve(tr, np.ones(24) / 24.0, mode="full")[:n]
    # Causal 1h return z-score (rolling 168h std)
    r_std = np.array([float(np.std(rets[max(0, i - 168) : i + 1])) + 1e-9 if i >= 24 else 1e-3 for i in range(n)])
    # Causal 24h mean-rev RSI-like z
    r12 = np.zeros(n)
    r6 = np.zeros(n)
    r30d = np.zeros(n)
    r60d = np.zeros(n)
    for i in range(1440, n):
        r6[i] = cl[i] / cl[i - 6] - 1.0
        r12[i] = cl[i] / cl[i - 12] - 1.0
        r30d[i] = cl[i] / cl[i - 720] - 1.0
        r60d[i] = cl[i] / cl[i - 1440] - 1.0

    # --- PART A: 6Y PURE PAXGUSDT SPOT (2021-24 IS -> Blind 2025-26 OOS) ---
    # Learn top 4 positive UTC hours strictly on IS (2021-2024)
    hr_means = {}
    for hh in range(24):
        mask = (ts < SPLIT_6Y_MS) & (utc_h == hh)
        if np.sum(mask) > 50:
            vals = []
            for idx in np.flatnonzero(mask):
                if idx + 12 < n:
                    vals.append((cl[idx + 12] / op[idx + 1] - 1.0) * 10_000.0)
            hr_means[hh] = float(np.mean(vals)) if vals else -999.0
    best_hrs = {k for k, _ in sorted(hr_means.items(), key=lambda kv: -kv[1])[:4]}
    print(f"IS-learned top 4 UTC entry hours (12h hold): {sorted(best_hrs)} -> {[round(hr_means[k], 2) for k in sorted(best_hrs)]}", flush=True)

    strats_6y = [
        ("TSMOM_DIP_BUY_R6", lambda i: r30d[i] > 0 and r60d[i] > 0 and r6[i] < -0.0035 and imb[i] > -0.02),
        ("TSMOM_DEEP_DIP_R12", lambda i: r30d[i] > 0 and r60d[i] > 0 and r12[i] < -0.006),
        ("TSMOM_PANIC_WICK", lambda i: r30d[i] > 0 and r60d[i] > 0 and (rets[i] / r_std[i]) < -2.2 and (cl[i] - lo[i]) > 0.4 * max(hi[i] - lo[i], 1e-9)),
        ("TSMOM_VOL_SQUEEZE", lambda i: r30d[i] > 0 and r60d[i] > 0 and atr24[i] < 0.004 * cl[i] and cl[i] > float(np.max(hi[i - 12 : i]))),
        ("DIURNAL_IS_BEST_HRS", lambda i: int(utc_h[i]) in best_hrs and r30d[i] > 0 and r60d[i] > 0),
        ("ASIAN_TO_LONDON_DRIFT", lambda i: (6 <= int(utc_h[i]) <= 8) and r30d[i] > 0 and cl[i] > sma7d[i] and r6[i] > 0.0005),
        ("SUNDAY_OPEN_DIP", lambda i: dow[i] == 6 and (18 <= int(utc_h[i]) <= 23) and r30d[i] > 0 and cl[i] > sma20d[i]),
        ("BIG_RED_ABSORB", lambda i: (rets[i] / r_std[i]) < -2.5 and imb[i] > 0.05 and cl[i] > sma20d[i]),
    ]

    all_6y = []
    for h in (6, 12):
        print(f"\n=== PART A: 6Y PAXGUSDT SPOT H={h}h (IS 2021-24 -> Blind 2025-26) ===", flush=True)
        for nm, fn in strats_6y:
            res = _eval_strat(ts, op, lo, cl, fn, h, 1441, SPLIT_6Y_MS)
            all_6y.append({"h": h, "name": nm, **res})
            print(
                f"  {nm:22s} | MKR10 IS {res['mkr10_is']['bp']:+5.1f} OOS {res['mkr10_oos']['bp']:+5.1f} (n={res['mkr10_oos']['n']:3d} PF {res['mkr10_oos']['pf']:.2f}) | "
                f"MKR7.5 OOS {res['mkr75_oos']['bp']:+5.1f} (PF {res['mkr75_oos']['pf']:.2f}) | "
                f"ECN5 OOS {res['ecn5_oos']['bp']:+5.1f} (PF {res['ecn5_oos']['pf']:.2f}) | TKR22 OOS {res['tkr22_oos']['bp']:+5.1f}",
                flush=True,
            )

    # --- PART B: 2Y REAL INTRADAY 1H EXTERNAL (GC=F, SI=F, DX-Y.NYB, GLD) ---
    print("\nFetching real Yahoo Finance 1h intraday (730d = 2025 IS -> 2026 OOS)...", flush=True)
    ext1h = {}
    for tk in ("GC=F", "SI=F", "DX-Y.NYB", "GLD"):
        pts = _fetch_yf_1h(tk)
        ext1h[tk] = pts
        print(f"  1h {tk:8s}: {len(pts)} bars", flush=True)

    start_2y = int(np.searchsorted(ts, 1735689600_000))  # 2025-01-01
    gc_c, _ = _ffill_1h(ts, ext1h["GC=F"])
    si_c, _ = _ffill_1h(ts, ext1h["SI=F"])
    dx_c, _ = _ffill_1h(ts, ext1h["DX-Y.NYB"])
    gld_c, gld_v = _ffill_1h(ts, ext1h["GLD"])

    # Causal 1h lead-lag changes
    gc_r3 = np.where(np.roll(gc_c, 3) > 0, gc_c / np.maximum(np.roll(gc_c, 3), 1e-12) - 1.0, 0.0)
    dx_r3 = np.where(np.roll(dx_c, 3) > 0, dx_c / np.maximum(np.roll(dx_c, 3), 1e-12) - 1.0, 0.0)
    si_r3 = np.where(np.roll(si_c, 3) > 0, si_c / np.maximum(np.roll(si_c, 3), 1e-12) - 1.0, 0.0)
    px_r3 = np.where(np.roll(cl, 3) > 0, cl / np.maximum(np.roll(cl, 3), 1e-12) - 1.0, 0.0)
    gc_lead_gap = gc_r3 - px_r3  # >0 means COMEX jumped ahead of PAXG in last 3h!
    gc_disc_bp = np.where((gc_c > 0) & (cl > 0), (gc_c / np.maximum(cl, 1e-12) - 1.0) * 10_000.0, 0.0)
    gld_v_ma = np.convolve(gld_v, np.ones(120) / 120.0, mode="full")[:n]

    strats_2y = [
        ("COMEX_1H_LEAD_CATCHUP", lambda i: gc_c[i] > 0 and gc_lead_gap[i] > 0.0020 and r30d[i] > 0),
        ("COMEX_1H_DISCOUNT_20BP", lambda i: gc_c[i] > 0 and gc_disc_bp[i] > 20.0 and dow[i] in (5, 6)),
        ("DXY_1H_DROP_GOLD_UP", lambda i: dx_c[i] > 0 and dx_r3[i] < -0.0020 and r30d[i] > 0),
        ("SILVER_1H_LEAD_GOLD", lambda i: si_c[i] > 0 and si_r3[i] > 0.0060 and px_r3[i] < 0.0030 and r30d[i] > 0),
        ("COMEX_LEAD+DXY_DROP", lambda i: gc_c[i] > 0 and dx_c[i] > 0 and gc_lead_gap[i] > 0.0012 and dx_r3[i] < -0.0010),
        ("GLD_1H_VOL_SPIKE_MOM", lambda i: gld_c[i] > 0 and gld_v[i] > 2.0 * max(gld_v_ma[i], 1e-9) and px_r3[i] > 0.0015 and r30d[i] > 0),
    ]
    all_2y = []
    for h in (6, 12):
        print(f"\n=== PART B: 2Y REAL 1H EXTERNAL H={h}h (2025 IS -> 2026 OOS) ===", flush=True)
        for nm, fn in strats_2y:
            res = _eval_strat(ts, op, lo, cl, fn, h, max(1441, start_2y), SPLIT_2Y_MS)
            all_2y.append({"h": h, "name": nm, **res})
            print(
                f"  {nm:22s} | MKR10 IS {res['mkr10_is']['bp']:+5.1f} (n={res['mkr10_is']['n']:3d}) OOS {res['mkr10_oos']['bp']:+5.1f} (n={res['mkr10_oos']['n']:3d} PF {res['mkr10_oos']['pf']:.2f}) | "
                f"MKR7.5 OOS {res['mkr75_oos']['bp']:+5.1f} (PF {res['mkr75_oos']['pf']:.2f}) | "
                f"ECN5 OOS {res['ecn5_oos']['bp']:+5.1f} (PF {res['ecn5_oos']['pf']:.2f}) | TKR22 OOS {res['tkr22_oos']['bp']:+5.1f}",
                flush=True,
            )

    OUT_JSON.write_text(json.dumps({"best_hrs_is": sorted(best_hrs), "part_a_6y": all_6y, "part_b_2y_1h_ext": all_2y}, indent=2))
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
