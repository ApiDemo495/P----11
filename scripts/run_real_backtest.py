#!/usr/bin/env python3
"""Real post-fix walk-forward backtest runner reading data/market_store/lake.db.

Writes outputs strictly to gitignored ``backtest/out/hydrated/`` (never
silently overwriting committed ``backtest/results/`` artifacts).
Grades all 10 advanced.py modules + F1-F44 + Genesis on real resampled
horizons (40 / 60 / 130 / 247 / 360m) with zero fake data.
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import data_lake as dl
from app.advanced import advanced_block
from app.config import SYMBOL_ORDER, TIMEFRAMES
from app.formulas import compute_all
from app.genesis import GenesisLayer
from app.history import HistoryStore
from app.models import FormulaContext

OUT_DIR = os.path.join(ROOT, "backtest", "out", "hydrated")


def run_backtest(stride: int = 30, max_bars: int = 10_000) -> dict:
    os.makedirs(OUT_DIR, exist_ok=True)
    conn = dl.connect()
    try:
        min_bars = dl.min_1m_bars_per_symbol(conn)
        if min_bars < 500:
            res = {"ok": False, "reason": f"lake.db has only {min_bars} 1m bars/symbol (need >= 500; run scripts/ingest_massive_history.py first)"}
            out_path = os.path.join(OUT_DIR, "real_backtest_summary.json")
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=2)
            return res

        tapes = {}
        for sym in SYMBOL_ORDER:
            bars = dl.load_resampled_bars(conn, symbol=sym, interval="1m", limit=max_bars)
            if bars:
                tapes[sym] = bars
    finally:
        conn.close()

    adv_scores: dict[str, dict[str, int]] = {}
    formula_scores: dict[int, dict[str, int]] = {}
    t0 = time.time()
    windows = 0

    for sym, bars in tapes.items():
        cs = [b["c"] for b in bars]
        vs = [b["v"] for b in bars]
        ts = [b["t"] for b in bars]
        os_ = [b["o"] for b in bars]
        hs_ = [b["h"] for b in bars]
        ls_ = [b["l"] for b in bars]
        hist = HistoryStore()
        for tf, spec in TIMEFRAMES.items():
            w = int(spec["minutes"])
            ctx_len = max(w, 60)
            for i in range(ctx_len, len(bars) - w - 1, stride):
                fwd = cs[i + w] - cs[i]
                if fwd == 0:
                    continue
                y = 1 if fwd > 0 else -1
                sl = slice(i - ctx_len, i + 1)
                ctx = FormulaContext(
                    symbol=sym, tf=tf, W=w, P=cs[sl], V=vs[sl], T=ts[sl],
                    hist=hist, others={}, O=os_[sl], H=hs_[sl], L=ls_[sl])
                fv = compute_all(ctx, record=False)
                for fid, val in fv.items():
                    if val == 0:
                        continue
                    rec = formula_scores.setdefault(fid, {"w": 0, "n": 0})
                    rec["n"] += 1
                    if (1 if val > 0 else -1) == y:
                        rec["w"] += 1
                adv = advanced_block(sym, tf, ctx, full_closes=cs[:i + 1], minutes=w)
                for mname, mdata in (adv.get("modules") or {}).items():
                    mv = float(mdata.get("vote") or 0.0) if isinstance(mdata, dict) else 0.0
                    if mv == 0:
                        continue
                    rec = adv_scores.setdefault(mname, {"w": 0, "n": 0})
                    rec["n"] += 1
                    if (1 if mv > 0 else -1) == y:
                        rec["w"] += 1
                windows += 1

    # Also evaluate Genesis walkforward on first symbol with enough bars
    gen_rep = {}
    if tapes:
        first_sym = next(iter(tapes))
        g = GenesisLayer()
        gen_rep = g.evaluate_pool_walkforward(tapes[first_sym][-2000:], horizon=40)

    summary = {
        "ok": True,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "windows": windows,
        "elapsed_s": round(time.time() - t0, 2),
        "advanced_scoreboard": {
            k: {"n": v["n"], "wins": v["w"], "hit_rate": round(v["w"] / v["n"], 4) if v["n"] else None}
            for k, v in sorted(adv_scores.items())
        },
        "formula_scoreboard": {
            f"F{fid}": {"n": v["n"], "wins": v["w"], "hit_rate": round(v["w"] / v["n"], 4) if v["n"] else None}
            for fid, v in sorted(formula_scores.items())
        },
        "genesis_walkforward": {
            "ok": gen_rep.get("ok"),
            "scored": gen_rep.get("scored"),
            "promoted": gen_rep.get("promoted"),
            "retired": gen_rep.get("retired"),
        },
    }
    out_path = os.path.join(OUT_DIR, "real_backtest_summary.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    rep = run_backtest()
    print(json.dumps({"ok": rep.get("ok"), "windows": rep.get("windows"), "reason": rep.get("reason")}, indent=2))
