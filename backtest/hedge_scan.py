"""Measure the hedge estimators on real tape — the artifact behind the
hedge upgrade.

    python -m backtest.hedge_scan

``app/hedgefund.measured_hedge_block`` adds three bounded estimators —
Kyle λ (HF4), Amihud illiquidity (HF5) and VPIN (HF6). Shipping them
without a measurement would be exactly the "advanced-looking number with
no record" the repo keeps auditing away. This scan answers, on 8 months
of 1-minute tape, per asset and lane:

1. **Sign accuracy.** When the leg's bounded value points a direction,
   how often does the next window close on that side? Reported with n,
   the read's prevalence, and its accuracy against the base rate.
2. **Magnitude conditioning.** Does the leg's *level* separate the
   magnitude of the next window's move (quintile table of |move|)?
   A leg that is directionally useless can still be informative for
   risk sizing; the artifact says which it is.
3. **Cost linkage.** The mean |move| in the leg's top quintile vs the
   venue round trip — the "does this reading pay" line.

Writes ``backtest/results/hedge_scan.json``. ``app/hedgefund`` reads it
to label the legs with their measured record; nothing in the execution
path depends on it being present.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from app.config import TIMEFRAMES, TF_ORDER
from backtest.data import venue_rt
from backtest.direction_model import SYMBOLS, load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "backtest", "results", "hedge_scan.json")
STEP = 5
MIN_SAMPLES = 500


def kyle_matrix(tp: dict) -> np.ndarray:
    """HF4, vector form: tanh(expected impact / typical impact), signed."""
    c = tp["c"].astype(float)
    v = tp["v"].astype(float)
    r = np.zeros(len(c)); r[1:] = (c[1:] - c[:-1]) / c[:-1]
    flow = np.sign(r) * v
    n = 1440

    def build() -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view
        # the LAG-ONE flow: the print whose impact is being predicted is
        # the NEXT bar's, so λ t uses flow up to t-1 (the live function
        # uses the last completed bar, same convention)
        lag_flow = np.concatenate([[0.0], flow[:-1]])
        fr = sliding_window_view(np.concatenate([np.full(n, np.nan), flow]), n)
        rr = sliding_window_view(np.concatenate([np.full(n, np.nan), r * 1e4]), n)
        out = np.zeros(len(c))
        for lo in range(0, len(c), 20000):
            hi = min(lo + 20000, len(c))
            a, b = fr[lo:hi], rr[lo:hi]
            with np.errstate(invalid="ignore"):
                mf = np.nanmean(a, axis=1); mr = np.nanmean(b, axis=1)
                varf = np.nanmean((a - mf[:, None]) ** 2, axis=1)
                cov = np.nanmean((a - mf[:, None]) * (b - mr[:, None]), axis=1)
            lam = np.where(np.isfinite(varf) & (varf > 0),
                           cov / np.maximum(varf, 1e-18), 0.0)
            exp_bps = lam * lag_flow[lo:hi]
            scale = np.maximum(np.abs(lam) * np.sqrt(
                np.maximum(varf, 1e-18)), 1e-9)
            out[lo:hi] = np.nan_to_num(np.tanh(exp_bps / scale))
        return np.clip(out, -1.0, 1.0)
    return build()


def amihud_matrix(tp: dict) -> np.ndarray:
    """HF5, vector form: log ratio of recent to baseline illiquidity."""
    c = tp["c"].astype(float)
    v = tp["v"].astype(float)
    r = np.zeros(len(c)); r[1:] = np.abs((c[1:] - c[:-1]) / c[:-1])
    ill = np.where(c * v > 0, r / np.maximum(c * v, 1e-12), 0.0)
    from numpy.lib.stride_tricks import sliding_window_view
    a = sliding_window_view(np.concatenate([np.zeros(14), ill]),
                            15).mean(axis=1)        # length N
    b = sliding_window_view(np.concatenate([np.zeros(1439), ill]),
                            1440).mean(axis=1)      # length N
    return np.tanh(np.nan_to_num(np.log(np.maximum(a, 1e-18)
                                        / np.maximum(b, 1e-18))))


def vpin_matrix(tp: dict) -> np.ndarray:
    """HF6, vector form: signed tanh of the trailing-day order imbalance."""
    c = tp["c"].astype(float)
    h = tp["h"].astype(float)
    l = tp["l"].astype(float)
    v = tp["v"].astype(float)
    rng = h - l
    frac = np.clip(np.where(rng > 0, (c - l) / np.maximum(rng, 1e-12), 0.5),
                   0.0, 1.0)
    net = v * frac - v * (1.0 - frac)
    gross = v
    n = 1440
    from numpy.lib.stride_tricks import sliding_window_view
    nb = sliding_window_view(np.concatenate([np.zeros(n - 1), net]),
                             n).sum(axis=1)
    gb = sliding_window_view(np.concatenate([np.zeros(n - 1), gross]),
                             n).sum(axis=1)
    imb = np.where(gb > 0, np.abs(nb) / np.maximum(gb, 1e-12), 0.0)
    return np.tanh(3.0 * imb) * np.where(nb >= 0, 1.0, -1.0)


_CACHE: dict[str, tuple] = {}


def _legs(symbol: str) -> tuple:
    """Compute the three leg series once per symbol (they are lane-free)."""
    if symbol not in _CACHE:
        tp = load(symbol)
        _CACHE[symbol] = (tp, kyle_matrix(tp), amihud_matrix(tp),
                          vpin_matrix(tp))
    return _CACHE[symbol]


def scan(symbol: str, tf: str) -> dict:
    W = int(TIMEFRAMES[tf]["minutes"])
    tp, KL, AM, VP = _legs(symbol)
    c = tp["c"].astype(float)
    N = len(c)
    idx = np.arange(1440 + 4 * W, N - W - 1, STEP)
    move = (c[idx + W] / c[idx] - 1.0) * 1e4
    out = {"symbol": symbol, "tf": tf, "rt_bps": round(venue_rt(symbol), 2),
           "legs": {}}
    for name, series in (("kyle_lambda", KL), ("amihud", AM), ("vpin", VP)):
        leg = series[idx]
        ok = np.isfinite(leg) & (np.abs(leg) > 0.05)
        n = int(ok.sum())
        if n < MIN_SAMPLES:
            out["legs"][name] = {"n": n, "state": "insufficient reads"}
            continue
        agree = (np.sign(leg[ok]) == np.sign(move[ok]))
        acc = float(agree.mean())
        base_up = float((move > 0).mean())
        qs = np.quantile(np.abs(leg), [0.2, 0.4, 0.6, 0.8])
        quint = []
        for lo, hi in zip([0] + list(qs), list(qs) + [np.inf]):
            m = (np.abs(leg) >= lo) & (np.abs(leg) < hi)
            if m.sum():
                quint.append({"n": int(m.sum()),
                              "mean_abs_move_bps": round(
                                  float(np.abs(move[m]).mean()), 2)})
        top = np.abs(leg) >= qs[-1]
        out["legs"][name] = {
            "n": n,
            "prevalence": round(float(n / len(idx)), 4),
            "sign_accuracy": round(acc, 4),
            "base_rate": round(base_up, 4),
            "edge_pp": round(100 * (acc - 0.5) * 2, 3),
            "abs_move_top_quintile_bps": round(
                float(np.abs(move[top]).mean()), 2),
            "abs_move_all_bps": round(float(np.abs(move).mean()), 2),
            "quintiles": quint,
            "state": ("informative" if acc >= 0.52 else
                      "risk-only" if acc >= 0.50 else "adverse"),
        }
    return out


def main() -> int:
    cells = [scan(s, tf) for s in SYMBOLS for tf in TF_ORDER]
    pooled: dict[str, dict] = {}
    for cell in cells:
        for leg, rec in cell["legs"].items():
            if "n" not in rec:
                continue
            p = pooled.setdefault(leg, {"n": 0, "agree": 0.0, "moments": 0.0})
            p["n"] += rec["n"]
            p["agree"] += rec["sign_accuracy"] * rec["n"]
    for leg, p in pooled.items():
        p["sign_accuracy"] = round(p.pop("agree") / max(p["n"], 1), 4)
        p["state"] = ("informative" if p["sign_accuracy"] >= 0.52 else
                      "risk-only" if p["sign_accuracy"] >= 0.50 else "adverse")
    doc = {"tape": ("Binance Vision 1-minute, 2026-01..2026-08, "
                    + "/".join(SYMBOLS)),
           "rule": ("leg = bounded estimator computed on the trailing tape; "
                    "judged on the sign of the NEXT lane window's move; "
                    "one row per cell, pooled row at the end"),
           "pooled": pooled, "cells": cells}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(f"wrote {OUT}\n")
    print(f"{'leg':<14}{'n':>8}{'sign acc':>10}{'state':>14}")
    for leg, p in pooled.items():
        print(f"{leg:<14}{p['n']:>8}{p['sign_accuracy']:>10.4f}"
              f"{p['state']:>14}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
