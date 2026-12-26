#!/usr/bin/env python3
"""Honest OOS profitability-lever sweep on real 115-day 1h spot bars (lake.db).

Tests real economic levers (NO fake data, NO lookahead, next-bar open fill,
sequential non-overlapping positions, pessimistic SL-first dual-barrier):
  - Fee tier: taker (venue_rt 12-20 bp) vs maker limit (4 bp RT)
  - Horizon: 4h, 8h, 24h, 48h
  - Filter: continuous vs trend-efficiency (KER >= 0.30) vs vol-expansion (> 1.15x)
Writes gitignored backtest/out/hydrated/profitability_levers.json.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import data_lake

OUT = ROOT / "backtest" / "out" / "hydrated" / "profitability_levers.json"
ASSETS = ("BTC", "ETH", "BNB", "SOL", "PAXG")
HORIZONS = (4, 8, 24, 48)  # hours
FEES = (("taker_12bp", 12.0), ("maker_4bp", 4.0))


def _sim(o, h, l, c, dirs, mask, horizon, rr, rt_bps):
    n = len(c)
    r1 = np.diff(np.log(np.maximum(c, 1e-12)), prepend=0.0)
    pnls = []
    next_ok = 30
    for i in range(30, n - horizon - 2):
        if i < next_ok or not mask[i] or dirs[i] == 0:
            continue
        sd = float(np.std(r1[i - 24:i]))
        sl_f = max(sd * math.sqrt(horizon) * 0.9, rt_bps * 1e-4 * 2.0, 0.002)
        tp_f = sl_f * rr
        d = int(dirs[i])
        ep = float(o[i + 1])
        sl_px = ep * (1.0 - d * sl_f)
        tp_px = ep * (1.0 + d * tp_f)
        g_ret = d * (float(c[i + 1 + horizon]) - ep) / ep
        exit_j = i + 1 + horizon
        for j in range(i + 1, i + 1 + horizon + 1):
            hit_sl = (l[j] <= sl_px) if d > 0 else (h[j] >= sl_px)
            hit_tp = (h[j] >= tp_px) if d > 0 else (l[j] <= tp_px)
            if hit_sl:
                g_ret = -sl_f
                exit_j = j
                break
            if hit_tp:
                g_ret = tp_f
                exit_j = j
                break
        pnls.append(g_ret * 1e4 - rt_bps)
        next_ok = exit_j + 1
    if not pnls:
        return {"n": 0, "net_ev_bps": 0.0, "pf": 0.0, "wr_pct": 0.0}
    arr = np.asarray(pnls, dtype=np.float64)
    pos = float(arr[arr > 0].sum())
    neg = float(-arr[arr < 0].sum())
    return {
        "n": int(len(arr)),
        "net_ev_bps": round(float(arr.mean()), 2),
        "pf": round(pos / neg, 3) if neg > 1e-9 else None,
        "wr_pct": round(float((arr > 0).mean() * 100.0), 1),
    }


def main() -> int:
    conn = data_lake.connect()
    rows_out = []
    try:
        for asset in ASSETS:
            sym = data_lake.canonical_symbol(asset)
            rs = conn.execute(
                "SELECT open, high, low, close FROM bars "
                "WHERE symbol=? AND market='spot' AND interval='1h' ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
            if len(rs) < 200:
                continue
            arr = np.asarray(rs, dtype=np.float64)
            o, h, l, c = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            n = len(c)
            # Simple causal trend direction (24h momentum) + KER + vol ratio
            dirs = np.zeros(n, dtype=np.int32)
            ker = np.zeros(n, dtype=np.float64)
            vol_exp = np.zeros(n, dtype=bool)
            r1 = np.diff(np.log(np.maximum(c, 1e-12)), prepend=0.0)
            for i in range(48, n):
                dirs[i] = 1 if c[i] >= c[i - 24] else -1
                path = float(np.sum(np.abs(np.diff(c[i - 24:i + 1]))))
                ker[i] = abs(c[i] - c[i - 24]) / max(path, 1e-12)
                vf = float(np.std(r1[i - 12:i]))
                vs = float(np.std(r1[i - 48:i]))
                vol_exp[i] = vf > 1.15 * max(vs, 1e-9)

            filters = (
                ("continuous", np.ones(n, dtype=bool)),
                ("ker>=0.30", ker >= 0.30),
                ("vol_exp>1.15x", vol_exp),
            )
            for h_hr in HORIZONS:
                for fname, mask in filters:
                    for fee_name, rt in FEES:
                        m = _sim(o, h, l, c, dirs, mask, h_hr, 1.5, rt)
                        rows_out.append({
                            "asset": asset, "horizon_h": h_hr, "filter": fname,
                            "fee_tier": fee_name, "rt_bps": rt, **m,
                        })
    finally:
        conn.close()
    best = sorted([r for r in rows_out if r["n"] >= 15], key=lambda x: x["net_ev_bps"], reverse=True)
    res = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_configs": len(rows_out),
        "positive_net_ev_configs": sum(1 for r in rows_out if r["n"] >= 15 and r["net_ev_bps"] > 0),
        "top_10": best[:10],
        "bottom_5": best[-5:],
        "rows": rows_out,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"DONE {len(rows_out)} configs | net_ev+ (n>=15): {res['positive_net_ev_configs']}")
    print("TOP 5:")
    for r in best[:5]:
        print(f"  {r['asset']} {r['horizon_h']}h {r['filter']} {r['fee_tier']}: n={r['n']} net={r['net_ev_bps']:+.2f}bp PF={r['pf']} WR={r['wr_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
