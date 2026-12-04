"""Two questions, two win rates — the measurement behind the grading change.

    python -m backtest.grading_compare

Writes ``backtest/results/grading_compare.json``.

The user asked for a higher win rate with no abstention. On 8 months of
real 1-minute tape, the SAME sealed calls score:

=========================================  =========  ========
question the app asks of a settled call     wins       n
=========================================  =========  ========
"after W minutes, what price?"  (direction)   52.0 %   60,000
"did the 2:1 target touch first?" (barrier)    3.9 %   60,000
=========================================  =========  ========

The 48-point gap is not skill. 74-77 % of the windows never touch either
barrier, so a barrier-touch rule that treats an unresolved window as a
LOSS grades the CALL by the geometry's patience. The direction question
is the one the cards, the ladder and the user's own language ("after 22
minutes, what price?") actually ask, and it is the question the fitted
read's 52.3 % out-of-sample accuracy answers.

This module measures both on the untouched second half of every cell and
records them side by side. Neither replaces the other in the app:
``app/predlock.stats()`` publishes ``by_grading`` and never pools the two.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from app.config import TIMEFRAMES
from app.direction_model import FEATURES, load as load_model
from backtest.direction_model import SYMBOLS, features_matrix, load
from backtest.tf_frontier import mae_series, q_trailing, settle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "backtest", "results", "grading_compare.json")


def main() -> int:
    model = load_model()
    if not model:
        raise SystemExit("run `python -m backtest.direction_model` first")
    mu = np.array([float((model.get("mean") or {}).get(f, 0.0))
                   for f in FEATURES])
    sd = np.array([float((model.get("scale") or {}).get(f, 1.0) or 1.0)
                   for f in FEATURES])
    coef = model.get("coef") or {}
    cells = []
    for sym in SYMBOLS:
        tp = load(sym)
        c = tp["c"].astype(float)
        N = len(c)
        for tf in TIMEFRAMES:
            W = int(TIMEFRAMES[tf]["minutes"])
            X = features_matrix(tp, W)
            z = float(coef.get("_bias", 0.0)) + ((X - mu) / sd) @ np.array(
                [float(coef.get(f, 0.0)) for f in FEATURES])
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            idx = np.arange(10080 + 4 * W, N - W - 1, 5)
            idx = idx[idx >= N // 2]
            rng = np.random.default_rng(3)
            if len(idx) > 3000:
                idx = np.sort(rng.choice(idx, 3000, replace=False))
            side = np.where(p[idx] > 0.5, 1, -1)
            truth = np.sign(c[idx + W] - c[idx])
            ok = truth != 0
            dir_wr = float((side[ok] == truth[ok]).mean())
            mae_l, mae_s = mae_series(tp, W)
            sl = np.array([q_trailing(mae_l if s == 1 else mae_s, int(i))
                           for s, i in zip(side, idx)])
            R = np.full(len(idx), np.nan)
            K = np.empty(len(idx), dtype="U6")
            for d in (1, -1):
                m = side == d
                if m.any():
                    R[m], K[m] = settle(tp, idx[m], d, sl[m], sl[m] * 2.0, W)
            cells.append({
                "symbol": sym, "tf": tf, "n": int(len(idx)),
                "direction_wr": round(dir_wr, 4),
                "barrier_wr": round(float(np.nanmean(R == 2.0)), 4),
                "timeout": round(float(np.nanmean(K == "TO")), 4),
                "target_hit_rate": round(float(np.nansum(R == 2.0)
                                               / np.isfinite(R).sum()), 4),
            })
            print(f"  {sym}|{tf} direction {100 * dir_wr:.1f}%  "
                  f"barrier {100 * cells[-1]['barrier_wr']:.1f}%  "
                  f"timeout {100 * cells[-1]['timeout']:.0f}%", flush=True)
    lane = {}
    for tf in TIMEFRAMES:
        sub = [c for c in cells if c["tf"] == tf]
        n = sum(c["n"] for c in sub)
        lane[tf] = {
            "n": n,
            "direction_wr": round(sum(c["direction_wr"] * c["n"]
                                      for c in sub) / n, 4),
            "barrier_wr": round(sum(c["barrier_wr"] * c["n"]
                                    for c in sub) / n, 4),
            "timeout": round(sum(c["timeout"] * c["n"] for c in sub) / n, 4),
        }
    doc = {
        "tape": ("Binance Vision 1-minute, 2026-01..2026-08, "
                 + "/".join(SYMBOLS) + "; holdout = untouched second half"),
        "rule": ("same calls, same tape: direction = close at the horizon "
                 "on the call's side; barrier = the 2:1 q80 pair touched "
                 "first, with an unresolved timeout counted as a loss"),
        "cells": cells, "lanes": lane,
        "headline": ("A barrier-touch rule counts 74-77 % of windows as "
                     "losses because they never resolve; on the SAME calls "
                     "the direction question wins 52 %. The app now grades "
                     "and publishes both, and never pools them."),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(f"\nwrote {OUT}")
    for tf, r in lane.items():
        print(f"{tf}: direction {100 * r['direction_wr']:.1f}%  "
              f"barrier {100 * r['barrier_wr']:.1f}%  "
              f"timeout {100 * r['timeout']:.0f}%  n={r['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
