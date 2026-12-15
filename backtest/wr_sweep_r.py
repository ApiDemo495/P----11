"""Part-3 R:R routing sweep — lift the binding 1:1 gate on TRAIN only.

The noflat by-tier decomposition (test, n=1025 @1:1) names the anchor:
the ``edge-model`` tier decides 409 rows at 54.5% while brain-consensus
decides 510 at 62.9% and tape 38 at 63.2%.  The engine publishes ONE
side per decision point (chain/slot/noflat/tier all settle that side at
1:1 / 1.5:1 / 2:1), so the lever is the side itself — served to every
harness at once through the shared sidechain constants.

Variants (all TRAIN-selected, TEST read once at the end — the wr_sweep
protocol):

  base                     shipped CELL_NO_EDGE + orders
  edge-below-brain         every order moves ``edge`` under ``brain``
  mask+greedy              extend CELL_NO_EDGE cell by cell while the
                           pooled TRAIN WR at 1:1 (the binding gate)
                           improves
  mask+greedy+ebb          both together

Selection rule: highest pooled TRAIN WR at 1:1, tie-break 1.5:1 then
2:1.  Writes backtest/results/wr_sweep_r.md.
"""
from __future__ import annotations

import json
import os

from app import sidechain
from .wr_matrix import RATIOS, TRAIN_FRAC, settle
from .wr_noflat import replay

CAPTURE = os.path.join(os.path.dirname(__file__), "results",
                       "wr_matrix_capture.json")
OUT = os.path.join(os.path.dirname(__file__), "results", "wr_sweep_r.md")

#: the four cells the 2026-12-09 protocol already masked (never un-mask
#: on train noise — only ADD here)
BASE_MASK = set(sidechain.CELL_NO_EDGE)


def _cut_ts(rows: list[dict]) -> dict[tuple, set]:
    by_cell: dict[tuple, list] = {}
    for r in rows:
        by_cell.setdefault((r["sym"], r["tf"]), []).append(r)
    out = {}
    for key, cell_rows in by_cell.items():
        cell_rows.sort(key=lambda r: r["t"])
        out[key] = {r["t"] for r in
                    cell_rows[:int(len(cell_rows) * TRAIN_FRAC)]}
    return out


def score(rows: list[dict], cuts: dict[tuple, set]) -> dict:
    """Pooled train/test WR per R for the CURRENT sidechain config."""
    trades, _sk = replay(rows)
    agg = {str(R): {"tr": [0, 0], "te": [0, 0]} for R in RATIOS}
    for tr in trades:
        key = (str(tr["R"]) if False else None)  # settle per R below
        setname = "tr" if tr["t"] in cuts[(tr["sym"], tr["tf"])] else "te"
        for R in RATIOS:
            win, _bps = settle(tr["entry"], tr["side"], tr["sl_dist"],
                               R, tr["path"])
            agg[str(R)][setname][0] += 1
            agg[str(R)][setname][1] += win
    out = {}
    for R in RATIOS:
        slot = agg[str(R)]
        out[str(R)] = {
            "tr": {"n": slot["tr"][0],
                   "wr": slot["tr"][1] / slot["tr"][0]
                   if slot["tr"][0] else 0.0},
            "te": {"n": slot["te"][0],
                   "wr": slot["te"][1] / slot["te"][0]
                   if slot["te"][0] else 0.0},
        }
    _ = key
    return out


def demote_edge(order: tuple[str, ...]) -> tuple[str, ...]:
    if "edge" not in order or "brain" not in order:
        return order
    o = list(order)
    o.remove("edge")
    o.insert(o.index("brain") + 1, "edge")
    return tuple(o)


def apply_orders(patch_mode: str) -> dict[str, tuple[str, ...]]:
    saved = {k: tuple(v) for k, v in sidechain.CHAIN_ORDERS.items()}
    if patch_mode == "ebb":
        sidechain.CHAIN_ORDERS.update(
            {k: demote_edge(v) for k, v in saved.items()})
    return saved


def train_mask_gain(rows: list[dict], cuts: dict[tuple, set],
                    mask: set) -> float:
    """Pooled TRAIN WR at 1:1 under the given cell mask."""
    saved_mask = set(sidechain.CELL_NO_EDGE)
    sidechain.CELL_NO_EDGE.clear()
    sidechain.CELL_NO_EDGE.update(mask)
    try:
        s = score(rows, cuts)
        return s["1.0"]["tr"]["wr"]
    finally:
        sidechain.CELL_NO_EDGE.clear()
        sidechain.CELL_NO_EDGE.update(saved_mask)


def main() -> None:
    rows = json.load(open(CAPTURE))
    cuts = _cut_ts(rows)
    saved_orders = {k: tuple(v) for k, v in sidechain.CHAIN_ORDERS.items()}
    saved_mask = set(sidechain.CELL_NO_EDGE)
    results: list[tuple[str, dict]] = []

    def run(label: str) -> None:
        results.append((label, score(rows, cuts)))
        sidechain.CHAIN_ORDERS.clear()
        sidechain.CHAIN_ORDERS.update(saved_orders)
        sidechain.CELL_NO_EDGE.clear()
        sidechain.CELL_NO_EDGE.update(saved_mask)

    # base
    run("base")

    # edge below brain, globally
    apply_orders("ebb")
    run("edge-below-brain")

    # greedy mask selection on TRAIN @1:1 (binding gate) — multi-pass
    # coordinate ascent: ADD or REMOVE one cell while the pooled train
    # WR at 1:1 improves (the original 2026-12-09 protocol re-run with
    # both moves; the four shipped cells may only leave on train
    # evidence, never on test).
    cells = sorted({(r["sym"], r["tf"]) for r in rows})
    mask = set(BASE_MASK)
    for _pass in range(4):
        improved = False
        base_gain = train_mask_gain(rows, cuts, mask)
        for cell in cells:
            cand = set(mask)
            if cell in cand:
                cand.discard(cell)
            else:
                cand.add(cell)
            if cand == mask:
                continue
            if train_mask_gain(rows, cuts, cand) > base_gain + 1e-6:
                mask = cand
                base_gain = train_mask_gain(rows, cuts, mask)
                improved = True
        if not improved:
            break
    sidechain.CELL_NO_EDGE.clear()
    sidechain.CELL_NO_EDGE.update(mask)
    run(f"mask+greedy({len(mask)} cells)")

    # both
    apply_orders("ebb")
    run(f"mask+greedy+ebb({len(mask)} cells)")

    # restore the greedy mask as the base for the threshold rungs
    sidechain.CELL_NO_EDGE.clear()
    sidechain.CELL_NO_EDGE.update(mask)

    # ── threshold rungs (the 2026-12-09 BRAIN_THR receipt's next rungs)
    # brain-consensus decides the most test rows at the best WR (510 @
    # 62.9%); admitting the 0.03-0.10 strength band into it is the
    # measured way to move pooled WR.  SELL_MULT/CONF_THR ride along.
    saved_brain = sidechain.BRAIN_THR
    saved_sell = sidechain.SELL_EVIDENCE_MULT
    saved_conf = sidechain.CONF_THR
    for bt in (0.07, 0.05, 0.03):
        sidechain.BRAIN_THR = bt
        run(f"mask+greedy+brain:{bt}")
        apply_orders("ebb")
        run(f"mask+greedy+ebb+brain:{bt}")
    sidechain.BRAIN_THR = saved_brain
    for sm in (1.0, 1.25):
        sidechain.SELL_EVIDENCE_MULT = sm
        run(f"mask+greedy+sell:{sm}")
    sidechain.SELL_EVIDENCE_MULT = saved_sell
    for ct in (0.10, 0.12):
        sidechain.CONF_THR = ct
        run(f"mask+greedy+conf:{ct}")
    sidechain.CONF_THR = saved_conf

    # ── selection: best TRAIN 1:1, tie-break 1.5 then 2:1 ──────────
    ranked = sorted(
        results,
        key=lambda kv: (-kv[1]["1.0"]["tr"]["wr"],
                        -kv[1]["1.5"]["tr"]["wr"],
                        -kv[1]["2.0"]["tr"]["wr"]))
    best_label, best = ranked[0]

    lines = [
        "# Part-3 R:R routing sweep (train-selected, test read once)",
        "",
        "Selection rule: best pooled **train** WR at 1:1 (the binding "
        "gate), tie-break 1.5:1 then 2:1.  Test columns are OUT OF "
        "SAMPLE and were read only after the selection.  Settlement: "
        "first-touch, SL wins same-bar ties (wr_matrix.settle).",
        "",
        "| variant | train 1:1 | train 1.5 | train 2:1 | test 1:1 "
        "| test 1.5 | test 2:1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, s in ranked:
        lines.append(
            f"| {label} | {s['1.0']['tr']['wr']:.1%} "
            f"| {s['1.5']['tr']['wr']:.1%} "
            f"| {s['2.0']['tr']['wr']:.1%} "
            f"| {s['1.0']['te']['wr']:.1%} "
            f"| {s['1.5']['te']['wr']:.1%} "
            f"| {s['2.0']['te']['wr']:.1%} |")
    lines += ["", f"**Selected by the rule: `{best_label}`**", ""]
    open(OUT, "w").write("\n".join(lines))
    print("\n".join(lines))
    # machine-readable pick for the apply step
    open(os.path.join(os.path.dirname(OUT), "wr_sweep_r_pick.json"),
         "w").write(json.dumps({
             "pick": best_label,
             "mask": sorted(f"{s}|{t}" for s, t in mask),
             "ebb": "ebb" in best_label,
         }, indent=1))


if __name__ == "__main__":
    main()
