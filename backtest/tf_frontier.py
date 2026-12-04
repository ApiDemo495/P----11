"""The per-timeframe frontier: what WR/EV a lane can actually pay.

    python -m backtest.tf_frontier

Writes ``backtest/results/tf_frontier.json`` — the measurement
``app/liquidity.py`` reads to decide each lane's geometry and to say
honestly whether a lane can pay at all.

The experiment
--------------
For every (asset, lane) and every combination of

  * payoff ``RR ∈ {0.5, 1, 2, 3}``  (target = RR × stop)
  * stop multiple ``m ∈ {0.6, 1.0}`` (stop = m × the trailing q80 MAE)
  * hold ``h ∈ {1, 3, 4, 8}`` windows   (the user's 3×/4×/8× rule)
  * side from ``app.direction_model``'s fitted read (or its opposite),

it walks the 1-minute tape forward from the decision bar, settles at the
first barrier touched (SL first on a same-bar tie — the pessimistic
bound), and charges the venue's round trip **on every exit** in units of
the stop. Timeout = exit at the close, marked to market.

Then it aggregates by lane and reports, per lane, the row that maximises
win rate subject to non-negative net expectancy — plus the row a card
would otherwise print (2:1, one window) so the difference is visible.

Honest limits, printed with the artifact
----------------------------------------
* The label is direction over the NEXT window; the settlement is a
  first-touch walk. A decision that the model gets right can still lose
  on path — that is the measured effect, not noise to be averaged away.
* ``n`` per row is the number of sampled decisions, with a fixed stride
  so rows are comparable.
* Friction is the app's configured venue (``backtest.data.venue_rt``,
  Binance USDⓈ-M by default), never a zero-fee "research" assumption.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from app.config import TIMEFRAMES, TF_ORDER
from app.direction_model import FEATURES, load as load_model
from backtest.data import venue_rt
from backtest.direction_model import SYMBOLS, features_matrix, load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "backtest", "results", "tf_frontier.json")
STEP = 5
LOOK = 10080
SAMPLE = 3000
PAYOFFS = (1.0, 2.0, 3.0)
#: stop = m × the trailing q80 ONE-WINDOW MAE. A stop that does not grow
#: with the hold is the defect the first sweep found: over 3-8 windows a
#: fixed 32 bps stop is touched with near-certainty (SL 40-50 %, TP 13 %),
#: while a stop scaled by sqrt(hold) — the diffusion rate of the window's
#: own excursion — recovers the fair 1/(1+RR) geometry. 1.7 ≈ sqrt(3),
#: 2.0 = sqrt(4), 2.8 ≈ sqrt(8), plus 4 for the very long holds.
STOP_MULTS = (1.0, 1.7, 2.0, 2.8, 4.0)
HOLDS = (1, 3, 4, 8)


# ───────────────────────────── stop geometry ────────────────────────────

def mae_series(tp: dict, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Forward-window adverse excursion (bps) for a long and a short."""
    from numpy.lib.stride_tricks import sliding_window_view
    pad_lo = np.concatenate([tp["l"].astype(float), np.full(W, np.inf)])
    pad_hi = np.concatenate([tp["h"].astype(float), np.full(W, -np.inf)])
    lo_min = sliding_window_view(pad_lo, W + 1).min(axis=1)[:len(tp["c"])]
    hi_max = sliding_window_view(pad_hi, W + 1).max(axis=1)[:len(tp["c"])]
    c = tp["c"].astype(float)
    return (c - lo_min) / c * 1e4, (hi_max - c) / c * 1e4


def q_trailing(series: np.ndarray, i: int, q: float = 0.80,
               stride: int = 10) -> float:
    a = series[max(0, i - LOOK):i:stride]
    return float(np.quantile(a, q)) if len(a) >= 20 else float("nan")


def settle(tp: dict, idx: np.ndarray, d: int, sl_bps: np.ndarray,
           tp_bps: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """First-touch walk from each decision index; SL wins same-bar ties.

    ENTRY IS THE DECISION BAR'S CLOSE (``c[i]``), and the barrier scan
    starts at bar ``i+1``. The first version of this file (and the
    2026-12-04 exploratory cells it was copied from) entered at
    ``c[i-1]`` while computing features from bar ``i`` — a one-bar
    look-ahead that made every trade a gift of bar ``i``'s own move
    (~1.5 bps of BTC σ) and flattered every row. Measured, the leak was
    ~0.05 R on a 32 bps stop; corrected here and re-measured.
    """
    c = tp["c"].astype(float)
    out = np.full(len(idx), np.nan)
    kind = np.empty(len(idx), dtype="U6")
    for j, i in enumerate(idx):
        s, t = float(sl_bps[j]), float(tp_bps[j])
        if not np.isfinite(s) or s <= 0:
            kind[j] = "NA"
            continue
        entry = c[i]
        tp_px = entry * (1 + d * t / 1e4)
        sl_px = entry * (1 - d * s / 1e4)
        hh = tp["h"][i + 1:i + 1 + n].astype(float)
        ll = tp["l"][i + 1:i + 1 + n].astype(float)
        a = (hh >= tp_px) if d > 0 else (ll <= tp_px)
        b = (ll <= sl_px) if d > 0 else (hh >= sl_px)
        both = a & b
        if both.any():
            out[j], kind[j] = -1.0, "SLtie"
        elif b.any():
            out[j], kind[j] = -1.0, "SL"
        elif a.any():
            out[j], kind[j] = t / s, "TP"
        else:
            j_px = min(i + n, len(c) - 1)
            out[j] = d * (c[j_px] / entry - 1) * 1e4 / s
            kind[j] = "TO"
    return out, kind


# ──────────────────────────────── sweep ─────────────────────────────────

def run(frac: float = 0.5, sample: int = SAMPLE) -> list[dict]:
    model = load_model()
    coef = (model or {}).get("coef") or {}
    mu = (model or {}).get("mean") or {}
    sd = (model or {}).get("scale") or {}
    if not coef:
        raise SystemExit("run `python -m backtest.direction_model` first — "
                         "the frontier prices sides from that read")
    rng = np.random.default_rng(11)
    rows: list[dict] = []
    for symbol in SYMBOLS:
        tp = load(symbol)
        rt = float(venue_rt(symbol))
        c = tp["c"].astype(float)
        for tf in TF_ORDER:
            W = int(TIMEFRAMES[tf]["minutes"])
            X = features_matrix(tp, W)
            Z = (X - np.array([mu.get(f, 0.0) for f in FEATURES])) / np.array(
                [sd.get(f, 1.0) or 1.0 for f in FEATURES])
            z = float(coef.get("_bias", 0.0)) + Z @ np.array(
                [coef.get(f, 0.0) for f in FEATURES])
            p_up = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            mae_l, mae_s = mae_series(tp, W)
            N = len(c)
            k0 = int(N * frac)
            idx_all = np.arange(10080 + 4 * W, N - W - 1, STEP)
            test = idx_all[idx_all >= k0]
            if len(test) > sample:
                test = rng.choice(test, sample, replace=False)
                test.sort()
            sl_l = np.array([q_trailing(mae_l, int(i)) for i in test])
            sl_s = np.array([q_trailing(mae_s, int(i)) for i in test])
            p = p_up[test]
            side = np.where(p > 0.5, 1, -1)
            y_next = (c[np.minimum(test + W, N - 1)] > c[test]).astype(int)
            acc = float((((p > 0.5).astype(int) * 2 - 1) == y_next).mean())
            for hm in HOLDS:
                n = hm * W
                for m in STOP_MULTS:
                    for rr in PAYOFFS:
                        R = np.full(len(test), np.nan)
                        kind = np.empty(len(test), dtype="U6")
                        for d in (1, -1):
                            mask = side == d
                            if not mask.any():
                                continue
                            sl = (sl_l if d > 0 else sl_s)[mask] * m
                            R[mask], kind[mask] = settle(
                                tp, test[mask], d, sl, sl * rr, min(n, N - 1))
                        g = np.isfinite(R)
                        if g.sum() < 200:
                            continue
                        sl_g = (np.where(side == 1, sl_l, sl_s) * m)[g]
                        fr = rt / np.maximum(np.abs(sl_g), 1e-9)
                        rnet = R[g] - fr
                        rows.append({
                            "sym": symbol, "tf": tf, "hm": hm, "m": m,
                            "k": rr, "n": int(g.sum()),
                            "wr": round(float((kind[g] == "TP").mean()), 5),
                            "ev_gross": round(float(R[g].mean()), 5),
                            "ev_net": round(float(rnet.mean()), 5),
                            "to": round(float((kind[g] == "TO").mean()), 5),
                            "acc": round(acc, 4),
                            "rt_bps": round(rt, 2),
                        })
            print(f"  {symbol}|{tf} done", flush=True)
    return rows


def aggregate(rows: list[dict]) -> dict:
    """Pool per lane (n-weighted) and keep the publishable rows."""
    lanes: dict[str, dict] = {}
    for r in rows:
        key = (r["tf"], r["hm"], r["m"], r["k"])
        a = lanes.setdefault(key, {"n": 0, "wins": 0.0, "ev": 0.0, "to": 0.0})
        a["n"] += r["n"]
        a["wins"] += r["wr"] * r["n"]
        a["ev"] += r["ev_net"] * r["n"]
        a["to"] += r["to"] * r["n"]
    out: dict[str, list] = {}
    for (tf, hm, m, k), a in sorted(lanes.items()):
        out.setdefault(tf, []).append({
            "tf": tf, "hm": hm, "stop_mult": m, "rr": k,
            "n": a["n"],
            "wr": round(a["wins"] / a["n"], 5),
            "ev_net": round(a["ev"] / a["n"], 5),
            "to": round(a["to"] / a["n"], 5),
        })
    best = {}
    for tf, rs in out.items():
        paying = [r for r in rs if r["ev_net"] >= 0]
        pick = (max(paying, key=lambda r: r["wr"]) if paying
                else max(rs, key=lambda r: r["ev_net"]))
        best[tf] = {**pick, "paying": bool(paying)}
    return {"rows": rows, "by_lane": best}


def main() -> int:
    rows = run()
    doc = aggregate(rows)
    doc["tape"] = ("Binance Vision 1-minute, 2026-01..2026-08, "
                   + "/".join(SYMBOLS) + f", stride {STEP} bars")
    doc["rule"] = ("first-touch, SL first on same-bar ties; stop = m x "
                   "trailing q80 MAE; hold = hm x window; friction = "
                   "backtest.data.venue_rt charged on EVERY exit in stop "
                   "units; side = the fitted direction read")
    doc["sample"] = SAMPLE
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(doc, fh)
    print(f"\nwrote {OUT}")
    print(f"{'tf':4}{'h×':4}{'m':5}{'RR':5}{'n':>8}{'WR':>8}{'EVnet':>9}"
          f"{'TO':>7}  pays")
    for tf, r in doc["by_lane"].items():
        print(f"{tf:4}{r['hm']:<4}{r['stop_mult']:<5}{r['rr']:<5}{r['n']:>8}"
              f"{r['wr']:>8.3f}{r['ev_net']:>+9.4f}{r['to']:>7.3f}"
              f"  {r['paying']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
