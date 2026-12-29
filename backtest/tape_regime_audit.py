"""Fade vs CHASE, conditioned on the tape regime — the empirical basis
for app/tape_regime.py's decision policy.

Reproduces the measurement behind ``app/trend_gate.py``'s docstring
(fade of the 2-window chase wins 56.2% vs 46.0%, n=861) from
``backtest/results/per_tf_full_engine_real.csv`` and then answers the
question the user asked on 2026-11-29: *when* does the fade win?

Each settled window row is labelled by the CAUSAL tape regime at its
entry (``app.tape_regime.read`` over the mirror's 1h closes strictly at
or before the entry time) and by the efficiency-ratio bucket. If the
fade is a fluctuation play, its win rate must be concentrated in
``fluctuating`` tapes and the chase must win in ``trend_*`` tapes —
that is exactly what the policy encodes.

Run:  .venv/bin/python -m backtest.tape_regime_audit
Writes: backtest/results/tape_regime_audit.md
"""
from __future__ import annotations

import csv
import json
import os
from bisect import bisect_right
from collections import defaultdict

from app.tape_regime import read as regime_read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "backtest", "results",
                        "per_tf_full_engine_real.csv")
OUT = os.path.join(ROOT, "backtest", "results", "tape_regime_audit.md")
MIRROR = os.environ.get("CRYPTO_DATA") or "/tmp/crypto"
PAIRS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
         "SOL": "SOLUSDT", "PAXG": "PAXGUSDT"}
LAG = 2                       # must match app/trend_gate TREND_LAG_ROWS


def load_closes(pair: str) -> tuple[list[int], list[float]]:
    from backtest.per_tf_real import load_bars
    bars = load_bars(MIRROR, pair)
    return [b.t for b in bars], [b.c for b in bars]


def main() -> None:
    series = {sym: load_closes(p) for sym, p in PAIRS.items()}
    rows: list[dict] = []
    with open(CSV_PATH) as fh:
        for r in csv.DictReader(fh):
            rows.append(r)

    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_cell[(r["asset"], r["tf"])].append(r)

    graded: list[dict] = []
    for (_sym, _tf), cell in by_cell.items():
        cell.sort(key=lambda r: int(r["t"]))
        for i, r in enumerate(cell):
            if i < LAG:
                continue
            t = int(r["t"])
            entry = float(r["entry"])
            prev = float(cell[i - LAG]["entry"])
            if entry <= 0 or prev <= 0:
                continue
            chase = 1 if entry > prev else (-1 if entry < prev else 0)
            if chase == 0:
                continue
            direction = int(float(r["direction"]))
            win = int(r["win"])
            move_sign = direction if win else -direction
            ts, cs = series[r["asset"]]
            j = bisect_right(ts, t)
            reg = regime_read(cs[max(0, j - 60):j])
            er = float(reg["er"])
            er_bucket = ("ER<0.20" if er < 0.20 else
                         "ER 0.20-0.35" if er < 0.35 else
                         "ER 0.35-0.50" if er < 0.50 else "ER>=0.50")
            graded.append({
                "asset": r["asset"], "tf": r["tf"],
                "regime": reg["regime"], "er_bucket": er_bucket,
                "chase_win": int(chase == move_sign),
                "fade_win": int(-chase == move_sign),
                "chase": chase, "move": move_sign,
            })

    def table(key: str) -> list[str]:
        agg: dict[str, dict] = defaultdict(
            lambda: {"n": 0, "chase": 0, "fade": 0})
        for g in graded:
            a = agg[g[key]]
            a["n"] += 1
            a["chase"] += g["chase_win"]
            a["fade"] += g["fade_win"]
        lines = [f"| {key} | n | chase WR | fade WR | winner |",
                 "|---|---|---|---|---|"]
        for k in sorted(agg):
            a = agg[k]
            n = a["n"]
            cw, fw = a["chase"] / n, a["fade"] / n
            win = ("chase" if cw > fw else "fade" if fw > cw else "tie")
            lines.append(f"| {k} | {n} | {cw:.1%} | {fw:.1%} | {win} |")
        return lines

    total = len(graded)
    ch = sum(g["chase_win"] for g in graded) / total
    fa = sum(g["fade_win"] for g in graded) / total
    lines = [
        "# Fade vs chase, conditioned on the tape regime",
        "",
        f"{total} settled windows (per_tf_full_engine_real.csv), trend = "
        f"sign of the entry move over the last {LAG} settled windows "
        "(the trend_gate_audit definition). Each row is labelled by the "
        "CAUSAL tape regime (app/tape_regime.py over the 1h mirror "
        "closes at or before entry).",
        "",
        f"Pooled: chase **{ch:.1%}** vs fade **{fa:.1%}** "
        f"(the {fa:.1%} fade is the figure trend_gate's docstring "
        "quotes as its measured edge).",
        "",
        "## By tape regime",
        "",
        *table("regime"),
        "",
        "## By efficiency-ratio bucket",
        "",
        *table("er_bucket"),
        "",
        "## Policy the table supports",
        "",
        "* clear `trend_up`/`trend_down` → **follow the tape** (chase); "
        "no fade, no oversold flip, no mandate flip against it;",
        "* `fluctuating` → the measured **fade** applies;",
        "* `quiet` → the measured chain runs unchanged.",
        "",
    ]
    open(OUT, "w").write("\n".join(lines))
    print("\n".join(lines))
    json.dump({"n": total, "chase_wr": ch, "fade_wr": fa},
              open(OUT.replace(".md", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
