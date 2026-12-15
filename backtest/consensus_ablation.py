"""Part-2 — Mean/Median/Mode consensus ablation (walk-forward, OOS).

The engine's shipped direction is the tier ladder (`sidechain.resolve`).
This harness asks a different question: if the SAME evidence fields were
combined by a *statistic* instead of a ladder, which statistic wins?

Evidence vector at each decision point (7 signals, signed, in [-1, 1]):
    score   = resolve's trapezoid fused score / gate
    lean    = lean sign  x min(1, |lean| / 0.65)
    brain   = brain_side x min(1, brain_str / 0.60)
    fwd     = fwd_side   x min(1, |fwd_edge| / 0.40)
    imp     = imp_side   x min(1, imp_conf / 0.80)
    trend   = trend_sign x trend_str
    tape    = tape_side  (constant +/-1 evidence)

Weights are ROLLING OOS-IC: expanding-window Pearson correlation between
each signal's value and the WINNER side of every previously settled row
(zero lookahead — row k only sees rows < k; a 30-row burn-in uses
uniform weights).  Variants:

    mean    trimmed (10%) precision-weighted mean of the signals
    median  weighted median of the signals
    kde     non-neutral Gaussian-KDE mode of the signals
    mean+median, mean+median+kde  the shipped-combination candidates

Every variant's direction is settled at 1:1 / 1.5:1 / 2:1 with the
capture's measured stop; TRAIN selects (1:1 primary, tie 1.5 then 2:1),
TEST is read once.  The winner is locked as
`sidechain.CONSENSUS_STAT` and `sidechain.consensus_direction()`.
The shipped ladder (`resolve`) is reported as the reference row.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from app import sidechain
from .data import Bar
from .wr_matrix import RATIOS, TRAIN_FRAC, settle
from .wr_noflat import replay

OUT_DIR = Path("backtest/results")
BURN = 30            # rows before OOS-IC weights are trusted
TRIM = 0.10          # 10% trimmed mean (each tail) — sidechain default
NEUTRAL = 0.05       # |signal| < this = neutral (excluded from KDE/IC)


def _load() -> tuple[list[dict], dict[tuple, list]]:
    rows = json.loads((OUT_DIR / "wr_matrix_capture.json").read_text())
    by_cell: dict[tuple, list] = {}
    for r in rows:
        by_cell.setdefault((r["sym"], r["tf"]), []).append(r)
    for cell_rows in by_cell.values():
        cell_rows.sort(key=lambda x: x["t"])
    return rows, by_cell


def _signals(e: dict) -> list[tuple[str, float]]:
    gate = float(e.get("gate") or 1.0) or 1.0
    score = float(e.get("score") or 0.0)
    lean = float(e.get("lean") or 0.0)
    bside = int(e.get("brain_side") or 0)
    bstr = float(e.get("brain_str") or 0.0)
    fside = int(e.get("fwd_side") or 0)
    fedge = float(e.get("fwd_edge") or 0.0)
    iside = int(e.get("imp_side") or 0)
    iconf = float(e.get("imp_conf") or 0.0)
    tsign = int(e.get("trend_sign") or 0)
    tstr = float(e.get("trend_str") or 0.0)
    tside = int(e.get("tape_side") or 0)
    return [
        ("score", max(-1.0, min(1.0, score / gate))),
        ("lean", max(-1.0, min(1.0, lean / 0.65))),
        ("brain", bside * max(-1.0, min(1.0, bstr / 0.60))),
        ("fwd", fside * max(-1.0, min(1.0, abs(fedge) / 0.40))),
        ("imp", iside * max(-1.0, min(1.0, iconf / 0.80))),
        ("trend", tsign * max(-1.0, min(1.0, tstr))),
        ("tape", float(tside)),
    ]


class _IC:
    """Expanding-window OOS-IC per signal (Pearson vs winner side)."""

    def __init__(self, n_sig: int) -> None:
        self.n = [0] * n_sig
        self.sx = [0.0] * n_sig
        self.sy = [0.0] * n_sig
        self.sxx = [0.0] * n_sig
        self.syy = [0.0] * n_sig
        self.sxy = [0.0] * n_sig

    def weight(self, i: int) -> float:
        n = self.n[i]
        if n < BURN:
            return 1.0
        cov = self.sxy[i] - self.sx[i] * self.sy[i] / n
        vx = self.sxx[i] - self.sx[i] ** 2 / n
        vy = self.syy[i] - self.sy[i] ** 2 / n
        if vx <= 1e-12 or vy <= 1e-12:
            return 0.05
        ic = cov / math.sqrt(vx * vy)
        return max(0.05, min(1.0, ic))

    def update(self, sigs: list[float], winner: float) -> None:
        for i, x in enumerate(sigs):
            if abs(x) < NEUTRAL:
                continue
            self.n[i] += 1
            self.sx[i] += x
            self.sy[i] += winner
            self.sxx[i] += x * x
            self.syy[i] += winner * winner
            self.sxy[i] += x * winner


def _combo(stat: str, vals: list[float], wts: list[float]) -> int:
    """The shipped Part-2 helper — the ablation evaluates the EXACT
    function that gets locked into sidechain (no parallel copy)."""
    return sidechain.consensus_direction(vals, wts, stat=stat)


STATS = ("mean", "median", "kde", "mean+median", "mean+median+kde")


def main() -> None:
    rows, by_cell = _load()
    # shipped baseline sides (the ladder) — same replay noflat uses
    base_trades, _ = replay(rows)
    base_by = {(t["sym"], t["tf"], t["t"]): t for t in base_trades}
    cuts: dict[tuple, set] = {}
    for cell, cell_rows in by_cell.items():
        cut = int(len(cell_rows) * TRAIN_FRAC)
        cuts[cell] = {r["t"] for r in cell_rows[:cut]}

    # walk-forward: chronological across the whole tape
    ordered = sorted(rows, key=lambda r: (r["t"], r["sym"], r["tf"]))
    ic = _IC(7)
    # variant state: settled rows so far -> (train_w/test handled later)
    records: dict[str, list[dict]] = {s: [] for s in STATS}
    ref_records: list[dict] = []

    for e in ordered:
        cell = (e["sym"], e["tf"])
        if "sl_d" not in e or not e.get("sl_d"):
            continue
        sig_t = _signals(e)
        vals = [v for _, v in sig_t]
        wts = [ic.weight(i) for i in range(7)]
        path = [Bar(t=0, o=e["entry"], h=p[0], l=p[1], c=p[2])
                for p in e["path"]]
        for stat in STATS:
            side = _combo(stat, vals, wts)
            # side-specific measured stop: sl_d = {"1": .., "-1": ..}
            sl = float((e.get("sl_d") or {}).get(str(side)) or 0.0)
            rec = {"t": e["t"], "sym": e["sym"], "tf": e["tf"],
                   "side": side, "entry": e["entry"],
                   "sl_d": sl, "path": path,
                   "set": "train" if e["t"] in cuts[cell] else "test"}
            records[stat].append(rec)
        # reference: the shipped ladder side for this row
        b = base_by.get((e["sym"], e["tf"], e["t"]))
        if b is not None:
            ref_records.append({"t": e["t"], "sym": e["sym"], "tf": e["tf"],
                                "side": int(b["side"]),
                                "entry": b["entry"], "sl_d": b["sl_dist"],
                                "path": b["path"],
                                "set": rec["set"]})
        # update rolling state with the WINNER under the shipped side
        # (the row's own realized winner — walk-forward, row k sees <k)
        if b is not None:
            w0, _ = settle(b["entry"], int(b["side"]), b["sl_dist"], 2.0,
                           b["path"])
            winner = float(b["side"]) if w0 else float(-b["side"])
            ic.update(vals, winner)

    def _score(recs: list[dict], split: str) -> dict[str, tuple[float, int]]:
        out = {}
        use = [r for r in recs if r["set"] == split]
        for R in RATIOS:
            w = n = 0
            for r in use:
                if r["side"] == 0 or r["sl_d"] <= 0:
                    continue   # neutral combo = no edge; counted out
                win, _ = settle(r["entry"], r["side"], r["sl_d"], R,
                                r["path"])
                w += win
                n += 1
            out[str(R)] = (w / n if n else 0.0, n)
        return out

    table = {}
    for stat in STATS:
        table[stat] = {"train": _score(records[stat], "train"),
                       "test": _score(records[stat], "test")}
    table["shipped-ladder"] = {"train": _score(ref_records, "train"),
                               "test": _score(ref_records, "test")}

    # selection: best TRAIN at 1:1 (tie 1.5 then 2:1) among STATS
    def key(s: str) -> tuple:
        tr = table[s]["train"]
        return (tr["1.0"][0], tr["1.5"][0], tr["2.0"][0])
    winner = max(STATS, key=key)

    # lock the winner as the shipped default combination
    sidechain.CONSENSUS_STAT = winner

    lines = [
        "# Part-2 consensus ablation — Mean / Median / KDE Mode",
        "",
        ("Walk-forward: rolling OOS-IC weights (expanding, burn-in "
         f"{BURN}), 10% trimmed mean, weighted median, non-neutral KDE "
         "mode; every direction settled at 1:1 / 1.5:1 / 2:1 with the "
         "capture's measured stop.  TRAIN selects (1:1 primary, tie "
         "1.5 then 2:1); TEST read once.  Neutral combos (|d| = 0) are "
         "not trades (never-flat applies to the ladder reference)."),
        "",
        "| combination | train 1:1 | train 1.5 | train 2:1 | "
        "test 1:1 | test 1.5 | test 2:1 | test n (1:1) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for stat in list(STATS) + ["shipped-ladder"]:
        tr, te = table[stat]["train"], table[stat]["test"]
        mark = " **← locked**" if stat == winner else ""
        lines.append(
            f"| {stat}{mark} | {tr['1.0'][0] * 100:.1f} | "
            f"{tr['1.5'][0] * 100:.1f} | {tr['2.0'][0] * 100:.1f} | "
            f"{te['1.0'][0] * 100:.1f} | {te['1.5'][0] * 100:.1f} | "
            f"{te['2.0'][0] * 100:.1f} | {te['1.0'][1]} |")
    lines += [
        "",
        f"**Locked default: `sidechain.CONSENSUS_STAT = {winner!r}`** — "
        "wired as `sidechain.consensus_direction(signals, weights)` "
        "(the default combination for any caller that needs a "
        "statistic-based side; the tier ladder stays the engine's "
        "resolver).",
    ]
    (OUT_DIR / "consensus_ablation.md").write_text("\n".join(lines) + "\n")
    payload = {"meta": {"burn": BURN, "trim": TRIM, "stats": list(STATS),
                        "winner": winner, "selection": "train@1:1"},
               "table": table}
    (OUT_DIR / "consensus_ablation.json").write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print((OUT_DIR / "consensus_ablation.md").read_text())
    print(f"locked: {winner}")


if __name__ == "__main__":
    main()
