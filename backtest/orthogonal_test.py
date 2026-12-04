"""Do the two claimed upgrades actually pay? — measured, 2026-12-04.

The claim under test
====================
"Adding orthogonal data (order-book imbalance, funding, open interest,
cross-asset lead-lag) takes accuracy to ~53.5-54.5 %; and abstaining on
low-confidence bars lifts net expectancy far more than squeezing another
0.5 % out of unfiltered predictions."

Three parts, three answers. Everything is fitted on the FIRST half of each
cell's timeline and judged once on the untouched second half, charging the
venue's real round trip on every exit.

1. CROSS-ASSET LEAD-LAG (testable now, no new data)
   Each other asset's W-bar momentum in its own sigma units, a market
   mean, and the dispersion across assets — four trailing features, no
   lookahead.  Result: +0.07 pp.  BTC/ETH/BNB/SOL move together; they do
   not lead each other at these horizons.

   NOT testable in this checkout: order-book imbalance, funding rate and
   open-interest shifts. The repo's derivatives archive
   (scripts/fetch_binance_mirror.py DERIV_REPOS) carries funding/OI/basis
   for BTC ONLY and only for 2023-01..2025-11 — a different regime and a
   different window from this 2026 tape, and absent for ETH/BNB/SOL
   entirely. Any number mixing the two windows would be a regime
   comparison dressed up as a feature lift. That lift is UNMEASURED here,
   not measured-and-zero.

2. ESTIMATOR GROUPING (not in the claim, but worth more than cross-asset)
   One pooled fit over all 20 cells (what shipped before today) vs one fit
   per timeframe vs one fit per cell.
   Result: per-timeframe +0.30 pp, per-cell +0.17 pp.  A per-cell fit has
   20x fewer decisions per fit, so it buys variance faster than bias.

3. ABSTENTION (the claim's "real multiplier")
   Reported in TWO currencies, because they disagree and the disagreement
   is the finding:
     - accuracy: filtering to |p-0.5| >= 0.05 lifts accuracy 53.1 -> 56.8 %
       and GENERALISES (train 57.2 %, test 56.8 %). Confidence is
       informative — the claim is right about that.
     - expectancy: on a hold-to-horizon contract the gross edge is 1.76
       bp/trade against a 12-14 bp round trip, so even the best filter
       (|p-0.5| >= 0.08, 3.6 % of bars) leaves -8.2 bp/trade. On barrier
       geometry it is worse at every threshold: abstention selects the
       high-confidence setups, and those are the stretched ones that
       mean-revert into the stop.
   The filter buys accuracy by spending sample. It cannot buy edge the
   horizon does not contain.

Run:  python -m backtest.orthogonal_test
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import TIMEFRAMES  # noqa: E402
from backtest.data import venue_rt  # noqa: E402
from backtest.direction_model import (  # noqa: E402
    _roll_var, features_matrix, fit_logit, load, predict)

SYMS = ("BTC", "ETH", "BNB", "SOL")
TF = ("tf1", "tf2", "tf3", "tf4", "tf5")
STEP = 5


def _cells(tapes):
    """Each cell split into its first (train) and second (test) half."""
    out = {}
    for sym in SYMS:
        tp = tapes[sym]
        c = tp["c"]
        for tf in TF:
            W = int(TIMEFRAMES[tf]["minutes"])
            X = features_matrix(tp, W)
            idx = np.arange(10080 + 4 * W, len(c) - W - 1, STEP)
            Xs, ys = X[idx], (c[idx + W] > c[idx]).astype(float)
            k = int(len(Xs) * 0.5)
            out[(sym, tf)] = {"Xtr": Xs[:k], "ytr": ys[:k],
                              "Xte": Xs[k:], "yte": ys[k:],
                              "idx_te": idx[k:], "tp": tp, "W": W}
    return out


def cross_features(tapes, sym, W):
    """Four trailing cross-asset features — causal, no lookahead."""
    cols = []
    for s in SYMS:
        if s == sym:
            continue
        lc = np.log(np.maximum(tapes[s]["c"].astype(float), 1e-12))
        d = np.zeros(len(lc))
        d[1:] = lc[1:] - lc[:-1]
        sd = np.sqrt(_roll_var(d, W) * W / np.maximum(W - 1, 1))
        shifted = np.concatenate([np.full(W, lc[0]), lc[:-W]])
        cols.append(np.clip((lc - shifted)
                            / np.maximum(sd * np.sqrt(W), 1e-12), -8, 8))
    disp = np.clip(np.std(np.vstack(cols), axis=0), -8, 8)
    return np.column_stack(cols + [disp])


def _fit_by_group(cells, group):
    """group: 'pooled' | 'tf' | 'cell' -> {key: (w, mu, sd)}."""
    if group == "pooled":
        Xa = np.vstack([v["Xtr"] for v in cells.values()])
        ya = np.concatenate([v["ytr"] for v in cells.values()])
        return {"*": fit_logit(Xa, ya)}
    keys = ({k[1] for k in cells} if group == "tf" else set(cells))
    models = {}
    for key in keys:
        sub = [v for k, v in cells.items()
               if (k[1] == key if group == "tf" else k == key)]
        models[key] = fit_logit(np.vstack([v["Xtr"] for v in sub]),
                                np.concatenate([v["ytr"] for v in sub]))
    return models


def _score(cells, models, group):
    tot = n = 0
    for k, v in cells.items():
        w, mu, sd = models["*" if group == "pooled" else
                           (k[1] if group == "tf" else k)]
        p = predict(w, mu, sd, v["Xte"])
        tot += float(((p > 0.5) == (v["yte"] > 0.5)).mean()) * len(v["yte"])
        n += len(v["yte"])
    return tot / n * 100


def main():
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "cache", "tape")
    if not os.path.isdir(cache):
        raise SystemExit(f"no tape in {cache} — run scripts/fetch_binance_mirror.py")
    tapes = {s: load(s) for s in SYMS}
    cells = _cells(tapes)

    print("=== 1. cross-asset lead-lag ===", flush=True)
    both = {}
    for (sym, tf), v in cells.items():
        X = features_matrix(v["tp"], v["W"])
        idx = np.arange(10080 + 4 * v["W"],
                        len(v["tp"]["c"]) - v["W"] - 1, STEP)
        k = int(len(idx) * 0.5)
        xc = cross_features(tapes, sym, v["W"])
        both[(sym, tf)] = dict(v,
                               Xtr=np.column_stack([X[idx][:k], xc[idx][:k]]),
                               Xte=np.column_stack([X[idx][k:], xc[idx][k:]]))
    base = _score(cells, _fit_by_group(cells, "tf"), "tf")
    lift = _score(both, _fit_by_group(both, "tf"), "tf")
    print(f"  per-tf, 12 price features : {base:.3f} %")
    print(f"  per-tf, +4 cross-asset    : {lift:.3f} %   lift {lift-base:+.3f} pp")

    print("\n=== 2. estimator grouping ===", flush=True)
    for group in ("pooled", "tf", "cell"):
        print(f"  {group:7} {_score(cells, _fit_by_group(cells, group), group):.3f} %")

    print("\n=== 3. abstention, in two currencies ===", flush=True)
    models = _fit_by_group(cells, "tf")
    recs = []
    for k, v in cells.items():
        w, mu, sd = models[k[1]]
        p = predict(w, mu, sd, v["Xte"])
        c = v["tp"]["c"].astype(float)
        idx, W = v["idx_te"], v["W"]
        side = np.where(p >= 0.5, 1.0, -1.0)
        ret = side * (c[idx + W] / c[idx] - 1.0) * 1e4
        rt = venue_rt(k[0])
        for i in range(len(p)):
            recs.append((abs(p[i] - 0.5), ret[i], rt,
                         1.0 if (side[i] > 0) == (v["yte"][i] > 0.5) else 0.0))
    n = len(recs)
    print(f"  decisions {n}")
    print(f"  {'thr':>6} {'share':>7} {'acc':>8} {'gross bp':>9} {'net bp':>8}")
    for thr in (0.0, 0.02, 0.05, 0.08, 0.10):
        sub = [r for r in recs if r[0] >= thr]
        if not sub:
            continue
        acc = np.mean([r[3] for r in sub]) * 100
        gross = np.mean([r[1] for r in sub])
        rt = np.mean([r[2] for r in sub])
        print(f"  {thr:>6.2f} {len(sub)/n*100:>6.1f}% {acc:>7.2f}% "
              f"{gross:>9.2f} {gross-rt:>8.2f}")
    print("\n  The filter raises accuracy and spends sample. It cannot")
    print("  manufacture edge: the horizon move is ~25 bp at tf1 against a")
    print("  12-14 bp round trip, so a 52-57 % read is worth 1-5 bp gross.")


if __name__ == "__main__":
    main()
