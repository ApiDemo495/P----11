"""Physics-block scan — measured BEFORE it may speak.

Walks the real Binance 1h mirror (2024-01 → 2026-09, five assets),
computes every app/physics.py block at entry bar t, and grades the
vote against the realised direction at t + W (the cell window). Time
split: first 60% of each pair's tape is train, last 40% test — the
weights and the margin gate are fitted on TRAIN ONLY.

Writes backtest/results/physics_search.json (the artifact the chain's
physics tier loads) + physics_search.md (the honest report).

  .venv/bin/python -m backtest.physics_search

HONESTY: 1h bars are a stand-in for the live 1m feed; votes predict
direction over W bars of this tape; friction is NOT charged here (the
continuous harness charges the full round trip when it trades calls).
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import physics as PH
from backtest.per_tf_real import bars_for, load_bars

PAIRS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
         "SOL": "SOLUSDT", "PAXG": "PAXGUSDT"}
WINDOWS = (40, 60, 130, 247, 360)
STRIDE = 5
MIN_TRAIN = 500            # per-block minimum settled train votes
ROOT = os.environ.get("CRYPTO_DATA") or "/tmp/cryptomirror"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "results", "physics_search.json")
OUT_MD = OUT.replace(".json", ".md")


def scan() -> dict:
    t0 = time.time()
    # votes[(block)] = list of (side, outcome, strength, w, is_train)
    votes = {b: [] for b in PH.BLOCKS}
    for sym, pair in PAIRS.items():
        bars = load_bars(ROOT, pair)
        closes = [b.c for b in bars]
        vols = [b.v for b in bars]
        n = len(closes)
        split = int(n * 0.6)
        for W in WINDOWS:
            # HORIZON FIX: WINDOWS are minutes; the tape is hourly.  The
            # old label graded t + W *hours* ahead (3600 min = 15 days!).
            # The context window handed to PH.blocks stays W samples.
            w_bars = bars_for(W, 3600)
            for t in range(800, n - w_bars, STRIDE):
                out = 1 if closes[t + w_bars] > closes[t] else (
                    -1 if closes[t + w_bars] < closes[t] else 0)
                if out == 0:
                    continue
                reads = PH.blocks(closes[:t + 1], None, None, vols[:t + 1], W)
                is_train = t < split
                for b, r in reads.items():
                    s = int(r.get("side") or 0)
                    if s == 0:
                        continue
                    votes[b].append((s, out, float(r.get("strength") or 0.0),
                                     W, is_train))
        print(f"  {sym}: {n} bars done ({time.time() - t0:.0f}s)", flush=True)

    def _wr(rows):
        if not rows:
            return 0.0, 0
        w = sum(1 for s, o, *_ in rows if s == o)
        return w / len(rows), len(rows)

    stats = {}
    weights = {}
    for b, rows in votes.items():
        tr = [r for r in rows if r[4]]
        te = [r for r in rows if not r[4]]
        wr_tr, n_tr = _wr(tr)
        wr_te, n_te = _wr(te)
        stats[b] = {"wr_train": round(wr_tr, 4), "n_train": n_tr,
                    "wr_test": round(wr_te, 4), "n_test": n_te,
                    "per_W": {str(W): {"n": sum(1 for r in rows if r[3] == W),
                                       "wr": round(_wr([r for r in rows
                                                        if r[3] == W])[0], 4)}
                              for W in WINDOWS}}
        # weight in units of 0.5 percentage POINTS of train edge
        weights[b] = round(min(1.0, max(0.0, wr_tr - 0.5) * 20.0), 4)
    print("per-block:", json.dumps({b: (s["wr_train"], s["wr_test"])
                                    for b, s in stats.items()}, indent=1))

    # consensus margin per vote, weights from TRAIN only
    # recompute consensus rows: need per-t alignment -> rescan cheaply? No:
    # votes lists are aligned per block only when side != 0. Redo the walk
    # storing margins directly with fitted weights.
    cons_tr, cons_te = [], []
    for sym, pair in PAIRS.items():
        bars = load_bars(ROOT, pair)
        closes = [b.c for b in bars]
        vols = [b.v for b in bars]
        n = len(closes)
        split = int(n * 0.6)
        for W in WINDOWS:
            w_bars = bars_for(W, 3600)   # HORIZON FIX (minutes -> bars)
            for t in range(800, n - w_bars, STRIDE):
                out = 1 if closes[t + w_bars] > closes[t] else (
                    -1 if closes[t + w_bars] < closes[t] else 0)
                if out == 0:
                    continue
                reads = PH.blocks(closes[:t + 1], None, None, vols[:t + 1], W)
                margin = 0.0
                for b, r in reads.items():
                    margin += (weights.get(b, 0.0)
                               * int(r.get("side") or 0)
                               * float(r.get("strength") or 0.0))
                row = (margin, out)
                if t < split:
                    cons_tr.append(row)
                else:
                    cons_te.append(row)

    # gate on TRAIN: smallest gate with train WR >= 0.52 (n >= MIN_TRAIN)
    gate = PH.DEFAULT_MARGIN
    best = (-1.0, gate)
    for g in [i * 0.025 for i in range(1, 41)]:
        rows = [r for r in cons_tr if abs(r[0]) >= g]
        if len(rows) < MIN_TRAIN:
            continue
        wr = _wr([(1 if m > 0 else -1, o) for m, o in rows])[0]
        if wr >= 0.52 and wr > best[0]:
            best = (wr, g)
    if best[1] > 0:
        gate = best[1]

    def _cons(rows, g):
        sel = [(1 if m > 0 else -1, o) for m, o in rows if abs(m) >= g]
        wr, n = _wr(sel)
        return wr, n

    wr_ctr, n_ctr = _cons(cons_tr, gate)
    wr_cte, n_cte = _cons(cons_te, gate)

    art = {
        "meta": {
            "tape": "Binance Vision 1h mirror 2024-01→2026-09 (stand-in for live 1m)",
            "assets": list(PAIRS), "windows": list(WINDOWS),
            "stride": STRIDE, "split": "first 60% train / last 40% test by time",
            "fit": "weights=max(0, WR_train-0.5) capped 0.2; margin gate on train only",
            "costs": "none here — directional prediction only",
        },
        "weights": weights,
        "margin_gate": gate,
        "blocks": stats,
        "consensus": {
            "wr_train": round(wr_ctr, 4), "n_train": n_ctr,
            "wr_test": round(wr_cte, 4), "n_test": n_cte,
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(art, fh, indent=1)

    lines = ["# Physics-block scan — measured before it may speak",
             "", art["meta"]["tape"], "",
             "| block | WR train | n | WR test | n | weight |",
             "|---|---|---|---|---|---|"]
    for b in PH.BLOCKS:
        s = stats[b]
        lines.append(f"| {b} | {s['wr_train']:.1%} | {s['n_train']} | "
                     f"{s['wr_test']:.1%} | {s['n_test']} | {weights[b]:.3f} |")
    lines += ["", f"Consensus (margin gate {gate:.2f}): "
              f"train {wr_ctr:.1%} (n={n_ctr}), test {wr_cte:.1%} (n={n_cte})",
              "", "Honesty: 1h stand-in for live 1m; no friction in this "
              "measurement; votes predict direction over the cell window W."]
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")
    return art


if __name__ == "__main__":
    scan()
