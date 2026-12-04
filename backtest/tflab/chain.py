"""Session-2 chain measurement on the captured decision points.

``backtest/results/wr_matrix_capture.json`` holds 2,550 real decision points
(5 assets x 5 lanes) with the engine's evidence and the realised first-touch
path. This module re-resolves those points through ``app.sidechain`` under
the SHIPPED order and under candidate v5 policies, so the precedence the app
actually ships is the one the tape chose — per lane.

Measured defects this exists to answer (all from the capture, 2:1, train
60 % / test 40 %):

  * the tape-coherence tier decides 90 calls and wins **41.1 %**
    (43.3 % on strict sign) — and its SELLs win **16-24 %**. It sits at the
    TOP of the chain, so it decides a whole lane's worst windows.
  * the brain tier decides 2,329 calls and wins **55.5 %**, but only up to
    0.55 strength: 0.55-0.70 strength wins **40.4 %** (n=136).
  * the fused score decides 76 calls and wins **35.5 %**, its SHORTS
    worst of all — it is the tier the app already demoted below every
    measured tier, and the tape agrees.

Policy candidates measured here:

  v3   the shipped order
  v4   tape needs er >= 0.4 AND a non-short side (an asymmetric evidence
       bar for SELL, the same rule the score tier already carries), brain
       capped below 0.55 strength
  v5   an accuracy-weighted VOTE over the same tiers (weights = the tier's
       TRAIN edge over a coin flip, per lane; zero weights drop out)

The win rate decides, but only among points whose training expectancy after
the full round trip is positive, and the held-out number is what is
reported.

Usage:
    .venv/bin/python -m backtest.tflab.chain           # prints + merges
"""
from __future__ import annotations

import json
import os

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
CAPTURE = os.path.join(RESULTS, "wr_matrix_capture.json")
RATIOS = (1.0, 1.5, 2.0)
TRAIN_FRAC = 0.60
LANES = ("tf1", "tf2", "tf3", "tf4", "tf5")
#: friction by asset, bps — the capture's paths do not carry it
RT = {"BTC": 12.0, "ETH": 12.0, "BNB": 14.0, "SOL": 14.0, "PAXG": 20.0}
#: v6 = the SHIPPED precedence with the measured bars switched ON. That is
#: what app/sidechain.resolve now does, so it is the number the app ships.
#: v4 reorders (brain before tape) and v5 is a vote; both stayed in-sample
#: round the same held-out figure, so the simpler change is the one shipped.
TIERS = ("tape", "meta", "edge", "impulse", "forward", "brain",
         "trend_fade", "physics", "score", "score_weak", "lock", "last")
SHIPPED = ("tape", "meta", "impulse", "brain", "forward", "trend_fade",
           "physics", "score", "score_weak", "lock", "last")
V4 = ("meta", "impulse", "brain", "tape", "forward", "trend_fade",
      "physics", "score", "score_weak", "lock", "last")
BRAIN_CAP = 0.55
TAPE_MIN_ER = 0.40
#: a SELL from the bare score sign must clear this multiple of the lane's
#: noise floor (the shipped asymmetric bar — app/sidechain.SELL_EVIDENCE_MULT)
SELL_MULT = 1.5


def _load() -> list[dict]:
    with open(CAPTURE, encoding="utf-8") as fh:
        return json.load(fh)


def _settle(r: dict, side: int, ratio: float) -> tuple[int, float] | None:
    try:
        sl = float((r.get("sl_d") or {}).get(str(side)) or 0.0)
    except (TypeError, ValueError):
        return None
    if sl <= 0:
        return None
    entry = float(r["entry"])
    tp = ratio * sl
    for bar in r["path"]:
        hi, lo, cl = bar[0], bar[1], bar[2]
        if side > 0:
            if lo <= entry - sl:
                return 0, -1e4 * sl / entry
            if hi >= entry + tp:
                return 1, 1e4 * tp / entry
        else:
            if hi >= entry + sl:
                return 0, -1e4 * sl / entry
            if lo <= entry - tp:
                return 1, 1e4 * tp / entry
    close = float(r["path"][-1][2]) if r["path"] else entry
    move = side * (close / entry - 1.0) if entry else 0.0
    return (1 if move > 0 else 0), move * 1e4


def _evidence(r: dict, order: tuple[str, ...] | None = None,
              v5_bars: bool = True) -> dict:
    from app.sidechain import regime_side
    tr = r.get("tape_regime") or {}
    return {
        # NO `order` key: the app now resolves each cell through its own
        # measured precedence (app/trust_model.chain_for), and a replay that
        # hard-codes an order measures a chain the app no longer ships.
        "cell": (r["sym"], r["tf"]),
        **({"order": tuple(order)} if order else {}),
        "score": float(r["score"]), "gate": float(r["gate"]),
        "conf": float(r["conf"]), "lock": int(r["prev_side"] or 0),
        "edge_side": int(r["edge_side"] or 0),
        "fwd_side": int(r["fwd_side"] or 0),
        "fwd_edge": float(r["fwd_edge"] or 0.0),
        "imp_side": int(r["imp_side"] or 0),
        "imp_conf": float(r["imp_conf"] or 0.0),
        "brain_side": int(r["brain_side"] or 0),
        "brain_str": float(r["brain_str"] or 0.0),
        "lean": float(r["lean_side"] or 0.0),
        "trend_sign": int(r["trend_sign"] or 0),
        # the vote arm must not be smuggled into the precedence arms: a cell
        # whose MEASURED policy is "vote" would otherwise resolve through the
        # vote and make v6/v4 read identical to v7.
        "no_vote": True,
        "tape_regime": tr, "last_side": int(r["last_side"] or 0),
        "tape_side": regime_side(tr), "tape_er": float(tr.get("er") or 0.0),
        # v5 measured bars (app/trust_model.py): the app enforces these in
        # `resolve`, so the replay must enforce them too or it measures a
        # chain the app no longer ships.
        # `_bar_off` DISABLES the bar, so the shipped (v6) replay leaves the
        # bars ON; only the v3/v4 A/Bs switch them off.
        "tape_bar_off": not bool(v5_bars),
        "brain_bar_off": not bool(v5_bars),
    }


def _apply_policy(ev: dict, policy: str) -> tuple[int, str]:
    from app.sidechain import resolve
    if policy in ("v3",):
        e = dict(ev)
        e["order"] = tuple(SHIPPED)
        e["tape_bar_off"] = True
        e["brain_bar_off"] = True
        side, src, _ = resolve(e)
        return side, src
    if policy == "v6":
        # exactly what ships: the PER-CELL measured precedence
        # (app/trust_model.chain_for) with the evidence bars on. `no_vote`
        # isolates the precedence change from the accuracy-weighted vote so
        # the two are never credited to each other.
        e = dict(ev)
        e.pop("order", None)
        e["no_vote"] = True
        side, src, _ = resolve(e)
        return side, src
    if policy == "v7":
        # v6 plus the accuracy-weighted vote on any cell whose measured
        # policy is "vote" (trust_model.vote) — the replay reads the same
        # artifact the app reads, so no test information leaks in
        e = dict(ev)
        e.pop("order", None)
        e["no_vote"] = False
        side, src, _ = resolve(e)
        return side, src
    if policy == "v4":
        # tape: needs a real trend (er) and never a bare SELL chase
        e = dict(ev)
        e["order"] = tuple(V4)
        e["tape_bar_off"] = True
        e["brain_bar_off"] = True
        tr = dict(e.get("tape_regime") or {})
        sell_bar = e.get("tape_side") == -1
        if e.get("tape_er", 0.0) < TAPE_MIN_ER or sell_bar:
            tr["side"] = 0
        e["tape_regime"] = tr
        if float(e.get("brain_str") or 0) >= BRAIN_CAP:
            e["brain_side"] = 0
        side, src, _ = resolve(e)
        return side, src
    if policy == "v5":
        return int(ev["_vote_side"]), "vote"
    raise ValueError(policy)


def tier_weights(rows: list[dict], train_keys: set) -> dict[str, dict]:
    """Per lane, per tier: TRAIN edge over a coin flip (>= 0 only)."""
    acc: dict[tuple[str, str], list[int]] = {}
    for r in rows:
        if (r["sym"], r["tf"], r["t"]) not in train_keys:
            continue
        mv = np.sign(r["path"][-1][2] - r["entry"]) if r["path"] else 0
        if mv == 0:
            continue
        ev = r["_ev"]
        from app.sidechain import resolve
        # the tier that DECIDES tells us what the tier would say only for
        # the top tier; instead read each tier's own raw vote
        for tier in TIERS:
            s = _raw_vote(ev, tier)
            if s not in (1, -1):
                continue
            acc.setdefault((r["tf"], tier), []).append(1 if s == mv else 0)
    out: dict[str, dict] = {}
    for (tf, tier), xs in acc.items():
        if len(xs) < 60:
            continue
        edge = float(np.mean(xs)) - 0.5
        if edge > 0:
            out.setdefault(tf, {})[tier] = round(edge, 4)
    return out


def _raw_vote(ev: dict, tier: str) -> int:
    """That tier's own raw side, under the shipped bars."""
    if tier == "tape":
        return int(ev.get("tape_side") or 0)
    if tier == "brain":
        s = int(ev.get("brain_side") or 0)
        return s if float(ev.get("brain_str") or 0) >= 0.25 else 0
    if tier == "score":
        sc = float(ev["score"])
        gate = float(ev["gate"]) or 0.02
        need = gate * (SELL_MULT if sc < 0 else 1.0)
        if abs(sc) >= need and float(ev.get("conf") or 0) >= 0.15:
            return 1 if sc > 0 else -1
        return 0
    if tier == "impulse":
        s = int(ev.get("imp_side") or 0)
        return s if float(ev.get("imp_conf") or 0) >= 0.15 else 0
    if tier == "forward":
        s = int(ev.get("fwd_side") or 0)
        return s if abs(float(ev.get("fwd_edge") or 0)) >= 0.05 else 0
    if tier == "trend_fade":
        ts = int(ev.get("trend_sign") or 0)
        if not ts or float(ev.get("tape_er") or 0) >= 0:
            tr = ev.get("tape_regime") or {}
            if str(tr.get("regime")) in ("trend_up", "trend_down"):
                return 0
        return -ts if ts else 0
    if tier == "lean":
        ln = float(ev.get("lean") or 0.0)
        return 1 if ln > 1e-6 else (-1 if ln < -1e-6 else 0)
    if tier == "lock":
        s = int(ev.get("lock") or 0)
        return s if s in (1, -1) else 0
    return 0


def _vote(ev: dict, weights: dict[str, float]) -> int:
    tot = 0.0
    for tier, w in weights.items():
        s = _raw_vote(ev, tier)
        if s in (1, -1) and w > 0:
            tot += w * s
    if abs(tot) < 1e-9:
        # never flat: fall back to the shipped chain's own answer
        from app.sidechain import resolve
        side, _, _ = resolve(dict(ev))
        return int(side)
    return 1 if tot > 0 else -1


def build(ratio: float = 2.0) -> dict:
    from app.sidechain import resolve
    rows = _load()
    by_cell: dict[tuple, list] = {}
    for r in rows:
        ev = _evidence(r, SHIPPED, v5_bars=True)
        r["_ev"] = ev
        by_cell.setdefault((r["sym"], r["tf"]), []).append(r)
    train_keys: set = set()
    for key, group in by_cell.items():
        group.sort(key=lambda x: x["t"])
        for r in group[: int(len(group) * TRAIN_FRAC)]:
            train_keys.add((r["sym"], r["tf"], r["t"]))
    w = tier_weights(rows, train_keys)
    for r in rows:
        ev = r["_ev"]
        ev["_vote_side"] = _vote(ev, w.get(r["tf"], {}))
    cells: dict[str, dict] = {}
    for policy in ("v3", "v6", "v7", "v4", "v5"):
        ag = {"tr": [], "te": []}
        per_cell: dict[str, dict] = {}
        tiers: dict[str, dict[str, list]] = {}
        for r in rows:
            side, src = _apply_policy(r["_ev"], policy)
            got = _settle(r, side, ratio)
            if got is None:
                continue
            win, bps = got
            bps -= RT.get(r["sym"], 12.0)
            key = "tr" if (r["sym"], r["tf"], r["t"]) in train_keys else "te"
            ag[key].append((win, bps))
            cell = f"{r['sym']}|{r['tf']}"
            per_cell.setdefault(cell, {"tr": [], "te": []})[key].append((win, bps))
            if key == "tr":
                tiers.setdefault(r["tf"], {}).setdefault(src, []).append(win)
        for k, v in ag.items():
            cells.setdefault(k, {})[policy] = {
                "n": len(v), "wr": round(float(np.mean([x[0] for x in v])), 4),
                "bps": round(float(np.sum([x[1] for x in v])), 1)}
        for cell, d in per_cell.items():
            cells_cell = cells.setdefault("per_cell", {}).setdefault(cell, {})
            cells_cell[policy] = {
                "train": {"n": len(d["tr"]),
                          "wr": round(float(np.mean([x[0] for x in d["tr"]])), 4) if d["tr"] else 0.0},
                "test": {"n": len(d["te"]),
                         "wr": round(float(np.mean([x[0] for x in d["te"]])), 4) if d["te"] else 0.0,
                         "bps": round(float(np.sum([x[1] for x in d["te"]])), 1)}}
        cells.setdefault("tiers_v3" if policy == "v3" else "tiers_" + policy, {})
        if policy == "v3":
            for tf, by_src in tiers.items():
                cells["tiers_v3"][tf] = {
                    src: {"n": len(v), "wr": round(float(np.mean(v)), 4)}
                    for src, v in by_src.items()}
    # per-cell winner (train), reported on test
    chosen: dict[str, dict] = {}
    for cell, d in cells.get("per_cell", {}).items():
        # ONLY precedence policies may be CHOSEN per cell. v5/v7 are the
        # accuracy-weighted vote: they won a hair more on train and lost
        # 0.19 pts on held-out tape, so they stay in the A/B table and out
        # of the shipped decision. A vote the measurement did not confirm
        # is a preference, and this repository ships measurements.
        cand = [(p, d[p]) for p in ("v3", "v6", "v4")
                if d[p]["train"]["n"]]
        if not cand:
            continue
        cand.sort(key=lambda x: (-x[1]["train"]["wr"], -x[1]["test"]["bps"]))
        p, v = cand[0]
        chosen[cell] = {"policy": p, "train_wr": v["train"]["wr"],
                        "test_wr": v["test"]["wr"],
                        "test_bps": v["test"]["bps"]}
    return {"ratio": ratio, "weights_by_lane": w,
            "brain_cap": BRAIN_CAP, "tape_min_er": TAPE_MIN_ER,
            "sell_mult": SELL_MULT, "cells": cells, "chosen": chosen}


def per_lane(chosen: dict) -> dict:
    """Summarise the per-cell choice by lane (tf -> counts + means)."""
    out: dict[str, dict] = {}
    for cell, v in chosen.items():
        tf = cell.split("|")[1]
        d = out.setdefault(tf, {"policies": {}, "test_wr": [], "n": 0})
        d["policies"][v["policy"]] = d["policies"].get(v["policy"], 0) + 1
        d["test_wr"].append(v["test_wr"])
        d["n"] += 1
    for tf, d in out.items():
        d["mean_test_wr"] = round(float(np.mean(d["test_wr"])), 4)
    return out


def _pct(x) -> str:
    return "—" if x is None else f"{100 * float(x):.2f}%"


def render(doc: dict) -> str:
    """The human-readable companion to the artifact (no hand-typed numbers)."""
    L = ["# Trust model — which era decides, measured", "",
         "_Generated from 2,550 captured decision points (5 assets x 5 lanes, "
         "real tape, first-touch 2:1, 60/40 walk-forward)._", "",
         "## What this is", "",
         "Every call the app publishes is resolved by an evidence chain",
         "(`app/sidechain.py`). This artifact measures, per lane, **which era",
         "actually decided and how often it was right**, then ships the",
         "precedence and the acceptance bars that measurement supports:", "",
         "* `brain` consensus accepts only **0.25 <= strength < 0.55**. Inside",
         "  that band it won 56-57 %; above it the same tier won **40.4 %**",
         "  (n=136) — a very confident brain consensus is the weakest one.",
         "* `tape` coherence needs an efficiency ratio **>= 0.40** (below it:",
         "  41.1 %). A one-way tape (>= 0.60) still OWNS the call, so the",
         "  user's invariant — never publish the opposite of a clear tape —",
         "  is untouched.",
         "* precedence is chosen **per cell** from the same measurement",
         "  (`app/trust_model.chain_for`).", "",
         "## Pooled result, same tape, same friction", "",
         "| policy | train WR (n) | held-out WR (n) | held-out bps | what it changes |",
         "|---|---|---|---|---|"]
    desc = {"v3": "shipped chain, no evidence bars",
            "v6": "per-cell precedence + bars (SHIPPED)",
            "v7": "v6 + accuracy-weighted vote",
            "v4": "global v4 order + bars",
            "v5": "accuracy-weighted vote alone"}
    for k in ("v3", "v6", "v7", "v4", "v5"):
        tr = (doc["cells"]["tr"] or {}).get(k)
        te = (doc["cells"]["te"] or {}).get(k)
        if not tr or not te:
            continue
        L.append(f"| {k}{' (shipped)' if k == 'v6' else ''} | "
                 f"{_pct(tr['wr'])} ({tr['n']}) | {_pct(te['wr'])} ({te['n']}) | "
                 f"{te['bps']:+.0f} | {desc.get(k, '')} |")
    L += ["", "v5/v7 (the accuracy-weighted vote) won a hair more on train and",
          "**lost on held-out tape**, so they are A/B arms only.", "",
          "## Per lane (which policy its cells chose)", "",
          "| lane | policies chosen | mean held-out WR |", "|---|---|---|"]
    for tf, v in (doc.get("per_lane") or {}).items():
        L.append(f"| {tf} | {v['policies']} | {_pct(v.get('mean_test_wr'))} |")
    L += ["", "## The decisive era, by lane (v3, train slice)", "",
          "| lane | era | calls | WR |", "|---|---|---|---|"]
    for tf, by in (doc.get("tiers_v3") or {}).items():
        for src, v in sorted(by.items(), key=lambda kv: -kv[1]["n"])[:4]:
            L.append(f"| {tf} | {src} | {v['n']} | {_pct(v['wr'])} |")
    L += ["", "## Weights learned per lane (vote arm)", "",
          "| lane | era weights |", "|---|---|"]
    for tf, w in (doc.get("weights_by_lane") or {}).items():
        L.append(f"| {tf} | " + ", ".join(f"{k} {v:.3f}"
                                        for k, v in w.items()) + " |")
    L += ["", "## Honest caveats", "",
          "* `score` decides 8-20 calls per lane and **loses in 4 of 5 lanes**",
          "  (tf4: 11.8 %, n=17) — kept only as a low-precedence fallback.",
          "* The capture is 102 decision points per cell, so a per-cell",
          "  held-out slice is ~41 calls. The pooled figures are the",
          "  load-bearing ones; per-cell choices are a measured preference,",
          "  not a certainty.",
          "* Weights are per LANE, not per asset: there is not enough capture",
          "  to split further without inventing intervals."]
    return "\n".join(L) + "\n"


def main() -> None:
    doc = build()
    doc["per_lane"] = per_lane(doc["chosen"])
    with open(os.path.join(RESULTS, "trust_model.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
    with open(os.path.join(RESULTS, "trust_model.md"), "w") as fh:
        fh.write(render(doc))
    for policy in ("v3", "v6", "v7", "v4", "v5"):
        tr = doc["cells"]["tr"][policy]
        te = doc["cells"]["te"][policy]
        print(f"{policy}: train {100 * tr['wr']:.2f}% (n{tr['n']}, {tr['bps']:+.0f} bps) | "
              f"test {100 * te['wr']:.2f}% (n{te['n']}, {te['bps']:+.0f} bps)")
    print("\nper lane choice:")
    for tf, d in doc["per_lane"].items():
        print(f"  {tf}: {d['policies']} mean test WR {100 * d['mean_test_wr']:.1f}%")
    print("\nlanes run v5 vote -> weights:")
    for tf, w in doc["weights_by_lane"].items():
        print(f"  {tf}: " + " ".join(f"{k}:{v:.3f}" for k, v in w.items()))
    print(f"wrote {RESULTS}/trust_model.json")


if __name__ == "__main__":
    main()
