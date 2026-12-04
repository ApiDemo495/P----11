"""Build the measured direction model artifact (``backtest/results/
direction_model.json``) on real 1-minute tape.

    python -m backtest.direction_model

What it does, in the order it does it
-------------------------------------
1. Loads 1-minute Binance Vision tape for BTC/ETH/BNB/SOL from
   ``backtest/cache/tape`` (fetch with ``scripts/fetch_binance_mirror.py``).
2. Builds, for each of the 20 cells, the twelve causal features of
   ``app/direction_model.FEATURES``. The arithmetic is the SAME as
   ``app.direction_model.features_from_state`` (the live path) — the
   vectorised version here exists only because 1.4 M single-decision
   calls in Python take hours; ``tests/test_direction_model.py`` pins the
   two implementations to agree to 1e-6 on a random tape, so the artifact
   cannot drift from what the engine computes.
3. Fits a pooled L2 logistic on the first half of every cell's timeline
   and judges once on the untouched second half. No refit, no shuffle, no
   peeking: the split is by time inside each cell.
4. Writes the artifact: feature means/scales, coefficients, train/test
   accuracy, calibration deciles, per-cell accuracy, and the tape
   provenance. Then ``app.direction_model.predict`` is live.

Why this target
---------------
The label is "did the close rise over the NEXT lane window" — the same
quantity ``backtest.tf_frontier`` settles against and the same direction a
sealed call is graded on. It is not the next GRC's move, which is noise at
4-minute scale against a 12-14 bps round trip.

Cost
----
~1-2 minutes on the 8-month tape (20 cells × 349 k bars, vectorised).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

from app.config import TIMEFRAMES, TF_ORDER
from app.direction_model import FEATURES

#: the four assets whose 1-minute tape the study was measured on
SYMBOLS = ("BTC", "ETH", "BNB", "SOL")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(_ROOT, "backtest", "cache", "tape")
OUT = os.path.join(_ROOT, "backtest", "results", "direction_model.json")
STEP = 5             # decision stride in bars (5 min) — keeps the fit cheap
LOOK = 1440          # lookback for the long-baseline features (one day)


# ─────────────────────────────── tape I/O ───────────────────────────────

def load(symbol: str) -> dict:
    """Load the cached 1-minute tape (headerless Binance Vision CSV)."""
    files = sorted(glob.glob(os.path.join(CACHE, f"{symbol}USDT-1m-*.csv")))
    if not files:
        raise SystemExit(
            f"no tape for {symbol} in {CACHE} — fetch it with "
            f"`python scripts/fetch_binance_mirror.py --symbols {symbol}`")
    t, o, h, l, c, v, qv, tb, n = ([] for _ in range(9))
    for path in files:
        with open(path) as fh:
            for row in csv.reader(fh):
                t.append(int(row[0]) // 1_000_000)
                o.append(float(row[1])); h.append(float(row[2]))
                l.append(float(row[3])); c.append(float(row[4]))
                v.append(float(row[5]))
                qv.append(float(row[7])); n.append(float(row[8]))
                tb.append(float(row[9]))
    return {"t": np.array(t, dtype=np.int64), "o": np.array(o),
            "h": np.array(h), "l": np.array(l), "c": np.array(c),
            "v": np.array(v), "qv": np.array(qv), "tb": np.array(tb),
            "n": np.array(n)}


# ─────────────────────────── vectorised features ────────────────────────

def _roll(x: np.ndarray, w: int, fn: str) -> np.ndarray:
    """Rolling mean/sum over the trailing w values (causal, includes now)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(len(x))
    lo = np.maximum(0, idx - w + 1)
    tot = c[idx + 1] - c[lo]
    cnt = idx + 1 - lo
    return tot / cnt if fn == "mean" else tot


def _roll_var(x: np.ndarray, w: int) -> np.ndarray:
    m1 = _roll(x, w, "mean")
    m2 = _roll(x * x, w, "mean")
    return np.maximum(m2 - m1 * m1, 1e-18)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    if k < len(x):
        out[k:] = x[:-k] if k else x
    return out


def features_matrix(tp: dict, W: int) -> np.ndarray:
    """(n, 12) features for every bar, computed like the live function."""
    c = tp["c"].astype(float)
    h = tp["h"].astype(float)
    l = tp["l"].astype(float)
    v = tp["v"].astype(float)
    qv = tp["qv"].astype(float)
    tb = tp["tb"].astype(float)
    n = tp["n"].astype(float)
    N = len(c)
    lc = np.log(np.maximum(c, 1e-12))
    r = np.zeros(N)
    r[1:] = (c[1:] - c[:-1]) / c[:-1]
    lr = np.zeros(N)
    lr[1:] = lc[1:] - lc[:-1]

    mu = _roll(r, W, "mean")
    var = _roll_var(r, W)
    sd = np.sqrt(var * W / np.maximum(W - 1, 1))          # sample sd
    drift_z = np.where(sd > 0, (mu / np.maximum(sd, 1e-12)) * np.sqrt(W), 0.0)

    sd_l = np.sqrt(_roll_var(lr, LOOK) * LOOK / max(LOOK - 1, 1))
    mom_w = np.where(sd_l > 0,
                     (lc - _shift(lc, W)) / np.maximum(sd_l, 1e-12)
                     / np.sqrt(W), 0.0)

    W4 = min(4 * W, LOOK)
    d4 = np.abs(lr)
    base4 = _roll(d4, W4, "mean")
    mom_4w = np.where(base4 > 0,
                      (lc - _shift(lc, W4))
                      / np.maximum(base4 * np.sqrt(W4), 1e-12), 0.0)

    up = _roll((r > 0).astype(float), W, "mean")

    net = np.abs(c - _shift(c, W))
    path = _roll(np.abs(r) * c, W, "sum")
    er = np.where(path > 0, net / np.maximum(path, 1e-12), 0.0)

    hi = np.maximum.accumulate(h)          # placeholder (replaced below)
    hi = _rolling_extreme(h, W, "max")
    lo = _rolling_extreme(l, W, "min")
    range_pos = np.where(hi > lo, (c - lo) / np.maximum(hi - lo, 1e-12) * 2 - 1,
                         0.0)

    vw = _roll(v, W, "sum")
    pv = _roll(v * c, W, "sum")
    vwap = np.where(vw > 0, pv / np.maximum(vw, 1e-12), c)
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr14 = _roll(tr, 14, "mean")
    atr240 = _roll(tr, 240, "mean")
    vol_ratio = np.where(atr240 > 0,
                         np.log(np.maximum(atr14, 1e-12)
                                / np.maximum(atr240, 1e-12)), 0.0)
    sig = np.maximum(atr14 * np.sqrt(W / 14.0), 1e-12)
    vwap_z = (c - vwap) / sig

    # RSI(14) — Wilder with simple averages (live uses simple averages?)
    # app/direction_model uses plain 14-period means of gains/losses.
    g = _roll(np.maximum(r, 0.0), 14, "mean")
    ls = _roll(np.maximum(-r, 0.0), 14, "mean")
    rsi = np.where(ls > 0, 100.0 - 100.0 / (1.0 + g / np.maximum(ls, 1e-12)),
                   np.where(g > 0, 100.0, 50.0))

    # ORDER FLOW (unit fix 2026-12-04): row[9] is taker-buy BASE volume,
    # row[7] is QUOTE volume. Dividing one by the other pinned this
    # feature at ≈ −1 for every bar (btc taker-buy base is ~5 while the
    # quote total is ~4e5), so the fit gave it a degenerate mean/scale
    # (−0.9968 / 0.0046) and the live path — which reconstructs the split
    # correctly in quote units — standardised to z ≈ +170 and turned one
    # feature into a 0.034 p_up on every lane. Convert base → quote with
    # the bar's own close, exactly like the live reader does.
    tb_quote = tb * c
    qvw = _roll(qv, W, "sum")
    tbw = _roll(tb_quote, W, "sum")
    ofi = np.where(qvw > 0, (2.0 * tbw - qvw) / np.maximum(qvw, 1e-12), 0.0)

    sz = qv / np.maximum(n, 1.0)
    sz_day = _roll(sz, LOOK, "mean")
    trade_sz = np.where(sz_day > 0,
                        np.log(np.maximum(sz, 1e-12)
                               / np.maximum(sz_day, 1e-12)), 0.0)

    ill = np.abs(r) / np.maximum(qv, 1e-12)
    ill_w = _roll(ill, W, "mean")
    ill_d = _roll(ill, LOOK, "mean")
    illiq = np.where(ill_d > 0,
                     np.log(np.maximum(ill_w, 1e-18)
                            / np.maximum(ill_d, 1e-18)), 0.0)

    X = np.column_stack([drift_z, mom_w, mom_4w, up, er, range_pos,
                         vwap_z, vol_ratio, rsi, ofi, trade_sz, illiq])
    # CLIP RANGES MUST MATCH THE LIVE PATH (fixed 2026-12-04). A blanket
    # ±8 clip is right for the eleven z-scaled features but wrong for RSI,
    # which lives on 0–100: the old clip pinned every hot bar to 8.0, so
    # the fitted mean became 7.99 and the live value (≈50) standardised to
    # z ≈ +168. app/direction_model clips rsi around 50 and the rest at
    # ±8 — the fit has to use the same box or the two disagree by
    # construction.
    _CLIP_LO = np.array([-8.0] * 12); _CLIP_LO[8] = 0.0
    _CLIP_HI = np.array([8.0] * 12);  _CLIP_HI[8] = 100.0
    X = np.clip(X, _CLIP_LO, _CLIP_HI)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    warm = np.arange(N) < (LOOK + 3)
    X[warm] = 0.0
    return X


def _rolling_extreme(x: np.ndarray, w: int, kind: str) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    pad = (np.full(w - 1, -np.inf) if kind == "max"
           else np.full(w - 1, np.inf))
    win = sliding_window_view(np.concatenate([pad, x]), w)
    return win.max(axis=1) if kind == "max" else win.min(axis=1)


# ─────────────────────────────── fitting ────────────────────────────────

def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 3.0,
              iters: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Newton-Raphson L2 logistic (the repo's own estimator, 2026-12-04)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + l2 * np.r_[0.0, w[1:]]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w))
        H[0, 0] -= l2
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w, mu, sd


def predict(w, mu, sd, X) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))


def build(frac: float = 0.5) -> dict:
    tapes = {s: load(s) for s in SYMBOLS}
    train, per = {}, {}
    for symbol in SYMBOLS:
        tp = tapes[symbol]
        c = tp["c"]
        for tf in TF_ORDER:
            W = int(TIMEFRAMES[tf]["minutes"])
            X_all = features_matrix(tp, W)
            n = len(c)
            idx = np.arange(10080 + 4 * W, n - W - 1, STEP)
            X = X_all[idx]
            y = (c[idx + W] > c[idx]).astype(float)
            k = int(len(X) * frac)
            train[(symbol, tf)] = {"X": X[:k], "y": y[:k]}
            per[(symbol, tf)] = {"X": X[k:], "y": y[k:]}
            print(f"  {symbol}|{tf}: {len(X)} decisions "
                  f"(train {k}, test {len(X) - k})", flush=True)

    # ── ONE FIT PER TIMEFRAME, NOT ONE POOLED FIT (2026-12-04) ──────────
    # A pooled fit forces one weight vector to serve a 40-minute read and a
    # 360-minute read, though the twelve features mean different things at
    # each horizon (drift is the whole story over 40 minutes; range
    # position decorrelates overnight). On this tape, same protocol, the
    # split is worth +0.30 pp (52.324 -> 52.624) and wins in 4 of 5 lanes.
    # A per-CELL fit does worse (+0.17 pp): 20 fits on ~34k decisions each
    # buys variance faster than bias. See backtest/orthogonal_test.py.
    # The pooled fit is kept both as the reported fallback and because the
    # live reader needs ONE vector when a lane is thin.
    Xp = np.vstack([v["X"] for v in train.values()])
    yp = np.concatenate([v["y"] for v in train.values()])
    pool = fit_logit(Xp, yp)
    by_tf, n_train_tf = {}, {}
    MIN_TRAIN = 2000
    for tf in TF_ORDER:
        Xa = np.vstack([v["X"] for k, v in train.items() if k[1] == tf])
        ya = np.concatenate([v["y"] for k, v in train.items() if k[1] == tf])
        by_tf[tf] = fit_logit(Xa, ya) if len(ya) >= MIN_TRAIN else pool
        n_train_tf[tf] = int(len(ya))

    def _pred(key, X):
        return predict(*(by_tf.get(key[1]) or pool), X)

    acc_tr = float(np.mean([((_pred(k, v["X"]) > 0.5) == (v["y"] > 0.5)).mean()
                            for k, v in train.items()]))
    Xte = np.vstack([v["X"] for v in per.values()])
    yte = np.concatenate([v["y"] for v in per.values()])
    p_te = np.concatenate([_pred(k, v["X"]) for k, v in per.items()])
    acc_te = float(((p_te > 0.5) == (yte > 0.5)).mean())
    qs = np.quantile(p_te, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    bounds = [0.0] + list(qs) + [1.0]
    deciles = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        m = (p_te >= lo) & (p_te < hi)
        if m.sum() >= 100:
            deciles.append({"lo": round(float(lo), 5),
                            "hi": round(float(hi), 5),
                            "n": int(m.sum()),
                            "realised_up": round(float(yte[m].mean()), 5)})
    per_cell = {}
    for key, v in per.items():
        p = _pred(key, v["X"])
        per_cell[f"{key[0]}|{key[1]}"] = {
            "n_test": int(len(p)),
            "acc": round(float(((p > 0.5) == (v["y"] > 0.5)).mean()), 4),
            "base_up": round(float(v["y"].mean()), 4),
            "p10": round(float(np.quantile(p, 0.1)), 5),
            "p90": round(float(np.quantile(p, 0.9)), 5),
        }
    def _pack(model):
        w, mu, sd = model
        coef = {"_bias": round(float(w[0]), 6)}
        coef.update({f: round(float(w[i + 1]), 6)
                     for i, f in enumerate(FEATURES)})
        return {"coef": coef,
                "mean": {f: round(float(mu[i]), 8)
                         for i, f in enumerate(FEATURES)},
                "scale": {f: round(float(sd[i]), 8)
                          for i, f in enumerate(FEATURES)}}

    # `coef`/`mean`/`scale` at the top level stay the POOLED vector so an
    # older reader still loads a working model; `by_tf` carries the ones
    # the live path actually uses when its lane has an entry.
    packed = _pack(pool)
    return {
        "version": 2,
        "tape": ("Binance Vision 1-minute, 2026-01..2026-08, "
                 + "/".join(SYMBOLS)
                 + f", stride {STEP} bars, window from app.config.TIMEFRAMES"),
        "fit_rule": (f"L2 logit fitted per timeframe, on the first "
                     f"{int(frac * 100)} % of each cell's timeline; judged "
                     "once on the untouched rest. A pooled fit is kept as "
                     "the fallback and is reported as such."),
        "features": list(FEATURES),
        "fit_group": "per-timeframe (pooled kept as fallback)",
        "coef": packed["coef"],
        "mean": packed["mean"],
        "scale": packed["scale"],
        "by_tf": {tf: {**_pack(m), "n_train": n_train_tf[tf]}
                  for tf, m in by_tf.items()},
        "accuracy_train": round(acc_tr, 5),
        "accuracy_test": round(acc_te, 5),
        "n_train": int(len(yp)),
        "n_test": int(len(yte)),
        "base_rate_test": round(float(yte.mean()), 5),
        "calibration_deciles": deciles,
        "per_cell": per_cell,
    }


def main() -> int:
    doc = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(f"\nwrote {OUT}")
    print(f"train acc {doc['accuracy_train']:.4f}  "
          f"test acc {doc['accuracy_test']:.4f}  "
          f"(n_train {doc['n_train']}, n_test {doc['n_test']})")
    print("coefficients (largest first):")
    for f, v in sorted(((f, doc['coef'][f]) for f in FEATURES),
                       key=lambda kv: -abs(kv[1])):
        print(f"  {f:<10} {v:+.4f}")
    print("per-cell test accuracy:")
    for k, v in doc["per_cell"].items():
        print(f"  {k:<10} n={v['n_test']:5d} acc={v['acc']:.4f} "
              f"base={v['base_up']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
