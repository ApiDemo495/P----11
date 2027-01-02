"""Dedicated PAXG gold-only 6Y benchmark (spot_generic, long-only, 22 bp RT, zero funding).

Strictly isolated to PAXGUSDT — NONE of these signals are used for crypto perps.
Tests:
  - DXY dollar-channel inverse trend (FRED DTWEXBGS, 2d lag)
  - US10Y real-yield inverse impulse (FRED DGS10, 2d lag)
  - VIX safe-haven regime (VIXCLS, 1d lag)
  - HY credit stress (BAMLH0A0HYM2, 2d lag)
  - Gold-only TSMOM 30/60d + MA20/60d vol-regime filter
  - Combined GOLD_MACRO_TREND_LO
  - Real 2Y 15m PAXG London-NY LBMA session seasonality (phase9_ext.db)
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.gold_only_alpha import gold_macro_score

LAKE_DB = Path("data/market_store/lake.db")
MACRO_DB = Path("data/market_store/macro.db")
EXT_DB = Path("data/market_store/phase9_ext.db")
OUT_JSON = Path("data/phase9_paxg_gold_only.json")
SPLIT_MS = 1735689600_000  # 2025-01-01 UTC
SPOT_RT_BP = 22.0  # 20 bp taker + 2 bp slip (spot_generic)


def _eval_lo(ts: np.ndarray, ret_bp: np.ndarray, active: np.ndarray) -> dict[str, Any]:
    n = int(active.sum())
    if n < 10:
        return {"n": n, "wr": 0.0, "net_bp": 0.0, "pf": 0.0, "mwr": 0.0}
    pnl = ret_bp[active] - SPOT_RT_BP
    g = float(pnl[pnl > 0].sum())
    l = float(-pnl[pnl < 0].sum())
    pf = round(g / l, 3) if l > 1e-9 else (9.99 if g > 0 else 0.0)
    by_m: dict[str, float] = defaultdict(float)
    for t0, v in zip(ts[active], pnl, strict=False):
        mk = datetime.fromtimestamp(int(t0) / 1000.0, tz=UTC).strftime("%Y-%m")
        by_m[mk] += float(v)
    mwr = round(100.0 * sum(1 for v in by_m.values() if v > 0) / max(1, len(by_m)), 1)
    return {
        "n": n,
        "wr": round(float((pnl > 0).mean()) * 100.0, 2),
        "net_bp": round(float(pnl.mean()), 2),
        "pf": pf,
        "mwr": mwr,
    }


def _load_macro_series() -> dict[str, np.ndarray]:
    mc = sqlite3.connect(MACRO_DB)
    out: dict[str, np.ndarray] = {}
    for s in ("dxy_broad", "us10y_yield", "vix", "hy_spread"):
        rows = mc.execute(
            "SELECT day_ms + lag_days * 86400000 AS avail_ms, value FROM series_daily WHERE series=? ORDER BY avail_ms ASC",
            (s,),
        ).fetchall()
        if rows:
            out[s] = np.asarray(rows, dtype=np.float64)
    mc.close()
    return out


def _val_and_chg(mac: dict[str, np.ndarray], key: str, t_ms: int, lb: int) -> tuple[float | None, float | None]:
    arr = mac.get(key)
    if arr is None or len(arr) < lb + 2:
        return None, None
    idx = int(np.searchsorted(arr[:, 0], t_ms, side="right")) - 1
    if idx < lb:
        return None, None
    v0, v1 = float(arr[idx - lb, 1]), float(arr[idx, 1])
    if v0 <= 0 or not math.isfinite(v0) or not math.isfinite(v1):
        return v1 if math.isfinite(v1) else None, None
    return v1, (v1 / v0) - 1.0


def main() -> None:
    lake = sqlite3.connect(LAKE_DB)
    rows = lake.execute(
        """SELECT open_time_ms, open, high, low, close, volume FROM bars
           WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h' ORDER BY open_time_ms ASC"""
    ).fetchall()
    lake.close()
    arr = np.asarray(rows, dtype=np.float64)
    ts, op, cl = arr[:, 0].astype(np.int64), arr[:, 1], arr[:, 4]
    mac = _load_macro_series()

    results: dict[str, Any] = {"spot_168h_336h": {}, "session_15m": {}}

    # Non-overlapping weekly (168h) & biweekly (336h) evaluations
    for h in (168, 336):
        idxs = list(range(1450, len(ts) - h - 2, h))
        t_eval = np.array([int(ts[i]) for i in idxs], dtype=np.int64)
        ret_bp = np.array([(cl[i + h] / max(op[i + 1], 1e-12) - 1.0) * 10_000.0 for i in idxs], dtype=np.float64)
        is_m = t_eval < SPLIT_MS
        oos_m = ~is_m

        # Feature vectors strictly causal
        m_score = np.zeros(len(idxs))
        d_sig = np.zeros(len(idxs))
        y_sig = np.zeros(len(idxs))
        v_sig = np.zeros(len(idxs))
        tsmom = np.zeros(len(idxs))
        ema_ok = np.zeros(len(idxs), dtype=bool)
        vol_ok = np.zeros(len(idxs), dtype=bool)

        lr = np.zeros_like(cl)
        lr[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))

        for k, i in enumerate(idxs):
            t_ms = int(ts[i])
            _dv, dc = _val_and_chg(mac, "dxy_broad", t_ms, 20)
            _yv, yc = _val_and_chg(mac, "us10y_yield", t_ms, 20)
            vv, vc = _val_and_chg(mac, "vix", t_ms, 5)
            _hv, hc = _val_and_chg(mac, "hy_spread", t_ms, 20)
            gm = gold_macro_score(dxy_chg_20d=dc, us10y_chg_20d=yc, vix_level=vv, vix_chg_5d=vc, hy_chg_20d=hc)
            m_score[k] = float(gm["gold_macro_score"])
            d_sig[k] = float(gm["dollar_channel"])
            y_sig[k] = float(gm["real_yield_channel"])
            v_sig[k] = float(gm["safe_haven_vix"])

            r30 = cl[i] / max(cl[i - 720], 1e-12) - 1.0
            r60 = cl[i] / max(cl[i - 1440], 1e-12) - 1.0
            tsmom[k] = 0.5 * r30 + 0.5 * r60
            ema_ok[k] = float(np.mean(cl[i - 479 : i + 1])) > float(np.mean(cl[i - 1439 : i + 1]))
            rv7 = float(np.std(lr[i - 167 : i + 1]))
            rv60 = float(np.std(lr[i - 1439 : i + 1]))
            vol_ok[k] = (rv7 / max(rv60, 1e-12)) < 1.8

        strats = {
            "ALWAYS_LONG_PAXG": np.ones(len(idxs), dtype=bool),
            "GOLD_DXY_INV": d_sig > 0.1,
            "GOLD_US10Y_INV": y_sig > 0.1,
            "GOLD_VIX_HAVEN": v_sig > 0.15,
            "GOLD_TSMOM_30_60": tsmom > 0.0,
            "GOLD_MA20_60_VOL": ema_ok & vol_ok,
            "GOLD_MACRO_CORE": (m_score > 0.05) & (tsmom > 0.0),
            "GOLD_MACRO_MA_VOL": (m_score > -0.10) & ema_ok & vol_ok,
            "GOLD_ALL_ALIGNED": (m_score > 0.10) & ema_ok & (tsmom > 0.0) & vol_ok,
        }
        print(f"\n=== PAXG GOLD-ONLY SPOT (H={h}h, 22 bp RT, long-only, zero funding) ===")
        print(f"{'Strategy':<20} {'IS_n':>4} {'IS_Net':>7} {'IS_PF':>6} {'OOS_n':>5} {'OOS_WR':>6} {'OOS_Net':>8} {'OOS_PF':>6} {'OOS_MWR':>7}")
        h_out = {}
        for name, mask in strats.items():
            ris = _eval_lo(t_eval[is_m], ret_bp[is_m], mask[is_m])
            roo = _eval_lo(t_eval[oos_m], ret_bp[oos_m], mask[oos_m])
            h_out[name] = {"is": ris, "oos": roo}
            print(
                f"{name:<20} {ris['n']:4d} {ris['net_bp']:+7.1f} {ris['pf']:6.2f} "
                f"{roo['n']:5d} {roo['wr']:5.1f}% {roo['net_bp']:+8.1f} {roo['pf']:6.2f} {roo['mwr']:6.1f}%"
            )
        results["spot_168h_336h"][f"H{h}h"] = h_out

    # Real 2Y 15m PAXG LBMA / London-NY session profile
    if EXT_DB.exists():
        ext = sqlite3.connect(EXT_DB)
        srows = ext.execute(
            "SELECT open_time_ms, open, close FROM binance_15m WHERE symbol='PAXGUSDT' AND market='spot' ORDER BY open_time_ms ASC"
        ).fetchall()
        ext.close()
        sa = np.asarray(srows, dtype=np.float64)
        sts, sop, scl = sa[:, 0].astype(np.int64), sa[:, 1], sa[:, 2]
        # 4h (16 bars) forward return by UTC session
        by_sess: dict[str, list[float]] = defaultdict(list)
        for i in range(0, len(sts) - 18, 16):
            hr = datetime.fromtimestamp(int(sts[i]) / 1000.0, tz=UTC).hour
            sess = "ASIA_00_07" if hr < 7 else ("LONDON_07_12" if hr < 12 else ("LDN_NY_12_17" if hr < 17 else "NY_LATE_17_24"))
            by_sess[sess].append((scl[i + 16] / max(sop[i + 1], 1e-12) - 1.0) * 10_000.0)
        print("\n=== PAXG 2Y 15m SESSION PROFILE (gross 4h fwd bp before 22 bp RT) ===")
        for k, vals in sorted(by_sess.items()):
            va = np.asarray(vals)
            results["session_15m"][k] = {"n": int(va.size), "gross_4h_bp": round(float(va.mean()), 2), "wr_gross": round(float((va > 0).mean()) * 100.0, 2)}
            print(f"  {k:<14}: n={va.size:4d} gross_4h={va.mean():+6.2f} bp | gross_WR={(va>0).mean()*100:.1f}%")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
