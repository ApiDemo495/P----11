"""Policy sweep on the captured decision points — pick the change that
raises WIN RATE before paying 26 minutes for a continuous re-run.

User (2026-11-29, twice): "i want more higher winrate possible", "try
to increase more i am on loosing streak". The continuous tape named the
bleed precisely: the score family's SHORTS won 38-43% while its longs
won 53-57% (backtest/results/wr_continuous.json). This sweep replays
the SHIPPED resolver over wr_matrix_capture.json (real decision points,
evidence extracted straight from the engine) under candidate policies
and scores them on the TRAIN slice exactly like wr_matrix chooses
per-cell chains — the TEST slice is only ever read OUT of sample.

Variants:
  sell:x      SCORE_SELL_MULT = x (asymmetric evidence bar for SELL)
  demote-Y    "current"/"rescue_first"/... chain orders move the score
              tier below Y (fade / lean / brain)

Usage:  .venv/bin/python -m backtest.wr_sweep
Writes: backtest/results/wr_sweep.md
"""
from __future__ import annotations

import json
import os

from app import sidechain
from .data import Bar
from .wr_matrix import RATIOS, TRAIN_FRAC, settle
from .wr_noflat import replay

CAPTURE = os.path.join(os.path.dirname(__file__), "results",
                       "wr_matrix_capture.json")
OUT = os.path.join(os.path.dirname(__file__), "results", "wr_sweep.md")


def score(rows: list[dict], label: str) -> dict:
    trades, _sk = replay(rows)
    # train/test label per cell (the matrix's rule)
    by_cell: dict[tuple, list] = {}
    for r in rows:
        by_cell.setdefault((r["sym"], r["tf"]), []).append(r)
    cut_t = {}
    for key, cell_rows in by_cell.items():
        cell_rows.sort(key=lambda r: r["t"])
        cut_t[key] = {r["t"] for r in
                      cell_rows[:int(len(cell_rows) * TRAIN_FRAC)]}
    out = {}
    for R in RATIOS:
        agg = {"tr": [0, 0, 0.0], "te": [0, 0, 0.0]}
        for tr in trades:
            entry, side = tr["entry"], tr["side"]
            win, bps = settle(entry, side, tr["sl_dist"], R, tr["path"])
            key = ("tr" if tr["t"] in cut_t[(tr["sym"], tr["tf"])] else "te")
            agg[key][0] += 1
            agg[key][1] += win
            agg[key][2] += bps
        out[R] = {k: {"n": v[0], "wr": (v[1] / v[0] if v[0] else 0.0),
                      "bps": v[2]} for k, v in agg.items()}
    out["_label"] = label
    return out


def main() -> None:
    rows = json.load(open(CAPTURE))
    saved_orders = {k: tuple(v) for k, v in sidechain.CHAIN_ORDERS.items()}
    saved_mult = sidechain.SELL_EVIDENCE_MULT
    results = []

    def run(label, mult, order_patch=None):
        sidechain.SELL_EVIDENCE_MULT = float(mult)
        if order_patch:
            for k, v in order_patch.items():
                sidechain.CHAIN_ORDERS[k] = v
        results.append((label, score(rows, label)))
        sidechain.CHAIN_ORDERS.clear()
        sidechain.CHAIN_ORDERS.update(saved_orders)

    # A: the asymmetric SELL bar
    for x in (1.0, 1.2, 1.5, 2.0):
        run(f"sell:{x}", x)

    # B: at each promising bar, move "score" below a measured tier in
    #    the two most-used orders (current + rescue_first)
    def demote(order, tier):
        o = list(order)
        o.remove("score")
        o.insert(o.index(tier) + 1, "score")
        return tuple(o)

    for x in (1.0, 1.5):
        for tier in ("trend_fade", "brain", "lean"):
            patch = {}
            for name in ("current", "rescue_first", "record_first",
                         "edge_first", "fade_first", "lean_up"):
                if tier in saved_orders[name] and "score" in saved_orders[name]:
                    patch[name] = demote(saved_orders[name], tier)
            run(f"sell:{x}+score-below-{tier}", x, patch)

    sidechain.SELL_EVIDENCE_MULT = saved_mult
    sidechain.CHAIN_ORDERS.clear()
    sidechain.CHAIN_ORDERS.update(saved_orders)

    lines = ["# Policy sweep (wr_matrix_capture decision points)", "",
             "Selection rule: best pooled **train** WR at 2:1, tie-break "
             "1:1. Test numbers are OUT OF SAMPLE and only read after "
             "the choice. Settlement: first-touch 1:1 / 1.5:1 / 2:1, "
             "SL wins same-bar ties.", "",
             "| variant | train WR 2:1 | train bps 2:1 | train WR 1:1 "
             "| test WR 2:1 | test bps 2:1 | test WR 1:1 |",
             "|---|---|---|---|---|---|---|"]
    ranked = sorted(results,
                    key=lambda kv: (-(kv[1][2.0]["tr"]["wr"]),
                                    -(kv[1][1.0]["tr"]["wr"])))
    for label, s in ranked:
        lines.append(
            f"| {label} | {s[2.0]['tr']['wr']:.1%} "
            f"| {s[2.0]['tr']['bps']:+.0f} | {s[1.0]['tr']['wr']:.1%} "
            f"| {s[2.0]['te']['wr']:.1%} | {s[2.0]['te']['bps']:+.0f} "
            f"| {s[1.0]['te']['wr']:.1%} |")
    best = ranked[0][0]
    lines += ["", f"**Selected by the rule: `{best}`**", ""]
    open(OUT, "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
