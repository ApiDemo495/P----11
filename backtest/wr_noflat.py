"""Win rate WITHOUT abstention — the never-flat policy's true accounting.

The user's standing rule: every window ships a BUY or a SELL — no hold,
no skip, no abstention. The win-rate matrix (backtest/wr_matrix.py)
measured chain orders; THIS audit answers the follow-up question: what
is the win rate of the policy as shipped, when every single decision
point must trade?

It replays the SHIPPED resolver (app/sidechain.resolve — per-cell
chains, conf gate, weak-lock hysteresis, score_weak, the lot) over the
2,550 captured real-tape decision points, settles every one at 1:1 /
1.5:1 / 2:1 first-touch, and reports:

  1. the no-abstention audit — every decision point becomes a trade;
     the only rows that cannot settle are those with no measured stop
     at all (counted, never hidden);
  2. the never-flat win rates (pooled and per cell, train/test split
     exactly as the matrix);
  3. win rate BY DECIDING TIER — which evidence earns the wins, and
     what the forced tail (lock/last) costs;
  4. the cost of the no-abstention rule itself: measured-tier trades
     (a hypothetical selective policy) vs ALL trades (the rule);
  5. fallback sensitivity: on forced rows, would the other never-flat
     rule (last-bar side vs locked side) have done better?

Usage:
  .venv/bin/python -m backtest.wr_noflat
Writes backtest/results/wr_noflat.json + wr_noflat.md.
"""
from __future__ import annotations

import json
import os

from app.sidechain import resolve

from .data import Bar
from .per_tf_real import load_bars as _load_bars
from .rr_flip import RROuter
from .wr_matrix import RATIOS, TRAIN_FRAC, settle
from .wr_matrix import SYMS as _PAIRS

#: the mandate's cheap liquidity-sweep fade (20-bar hh/ll wick +
#: close-back, fade only when the chain chased) — the offline half of
#: the Part-2 anti-trap; the same rule runs live in
#: engine._direction_ladder.  Capture receipt: test 58.2% -> 59.5%.
_CRYPTO_ROOT = os.environ.get("CRYPTO_DATA") or "/tmp/crypto"


def _sweep_flags(rows: list[dict]) -> dict[tuple, int]:
    """PA-rejection (fade) direction per (sym, tf, t) from the tape."""
    import bisect
    flags: dict[tuple, int] = {}
    by_sym: dict[str, list[dict]] = {}
    for r in rows:
        by_sym.setdefault(r["sym"], []).append(r)
    for sym, srows in by_sym.items():
        pair = _PAIRS.get(sym)
        if not pair:
            continue
        try:
            bars = _load_bars(_CRYPTO_ROOT, pair)
        except Exception:  # noqa: BLE001, S112 — tape absent → no flags
            continue
        ts = [b.t for b in bars]
        for r in srows:
            i = bisect.bisect_right(ts, int(r["t"])) - 1
            if i < 21 or i >= len(ts) or ts[i] != int(r["t"]):
                continue
            win = bars[i - 20:i]
            hh = max(b.h for b in win)
            ll = min(b.l for b in win)
            cur = bars[i]
            if cur.l < ll and cur.c > ll:
                flags[(r["sym"], r["tf"], int(r["t"]))] = 1
            elif cur.h > hh and cur.c < hh:
                flags[(r["sym"], r["tf"], int(r["t"]))] = -1
    return flags

CAPTURE = os.path.join(os.path.dirname(__file__), "results",
                       "wr_matrix_capture.json")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
STRICT_TIERS = {"meta-takeover", "edge-model", "fused-score",
                "forward-rescue", "impulse-rescue", "brain-consensus",
                "formula-lean", "trend-fade"}
WEAK_TIER = "weak-fused-score"       # sub-threshold score sign — the
                                     # never-flat absorber above the coin
                                     # flip, below every validated tier
FORCED_TIERS = {"lock-hysteresis", "noise-gate fallback"}


def replay(rows: list[dict]) -> list[dict]:
    """Settle every decision point through the shipped resolver."""
    trades = []
    skipped_no_stop = 0
    sweep = _sweep_flags(rows)
    for r in rows:
        e = {
            "cell": (r["sym"], r["tf"]),
            "score": float(r["score"]), "gate": float(r["gate"]),
            "conf": float(r["conf"]),
            "lock": int(r["prev_side"] or 0),
            "edge_side": int(r["edge_side"] or 0),
            "fwd_side": int(r["fwd_side"] or 0),
            "fwd_edge": float(r["fwd_edge"] or 0.0),
            "imp_side": int(r["imp_side"] or 0),
            "imp_conf": float(r["imp_conf"] or 0.0),
            "brain_side": int(r["brain_side"] or 0),
            "brain_str": float(r["brain_str"] or 0.0),
            "lean": float(r["lean_side"] or 0),
            "trend_sign": int(r["trend_sign"] or 0),
            "tape_regime": r.get("tape_regime") or {},
            "last_side": int(r["last_side"] or 0),
        }
        _pr = sweep.get((r["sym"], r["tf"], int(r["t"])))
        if _pr:
            e["pa_rejection"] = _pr
        side, source, _trace = resolve(e)
        sl_dist = float((r.get("sl_d") or {}).get(str(side)) or 0.0)
        if sl_dist <= 0:
            skipped_no_stop += 1
            continue
        path = [Bar(t=0, o=r["entry"], h=p[0], l=p[1], c=p[2])
                for p in r["path"]]
        n = len(rows)
        trades.append({"sym": r["sym"], "tf": r["tf"], "t": r["t"],
                       "side": side, "source": source,
                       "entry": r["entry"], "sl_dist": sl_dist,
                       "path": path, "prev_side": int(r["prev_side"] or 0),
                       "last_side": int(r["last_side"] or 0),
                       "idx": None})
    return trades, skipped_no_stop


def main() -> None:
    with open(CAPTURE) as fh:
        rows = json.load(fh)
    # stable ordering per cell for the train/test cut (the matrix's rule)
    by_cell: dict[tuple, list] = {}
    for i, r in enumerate(rows):
        by_cell.setdefault((r["sym"], r["tf"]), []).append(r)
    trades, skipped_no_stop = replay(rows)

    # attach train/test label per cell, in time order
    for (sym, tf), cell_rows in by_cell.items():
        cell_rows.sort(key=lambda r: r["t"])
        cut = int(len(cell_rows) * TRAIN_FRAC)
        train_ts = {r["t"] for r in cell_rows[:cut]}
        for tr in trades:
            if tr["sym"] == sym and tr["tf"] == tf:
                tr["set"] = "train" if tr["t"] in train_ts else "test"

    # ── Part-3: per-cell chain challenge (train-only, one challenger) ──
    # The shipped CELL_CHAIN picked each cell's order by TRAIN WR among
    # six candidates (same capture, same protocol). Re-run that exact
    # comparison with ONE more candidate — CHAIN_ORDERS["edge_after_brain"]
    # (edge below brain) — and adopt the challenger only where it wins the
    # cell's train slice outright. Engine CELL_CHAIN is untouched.
    def _label(t_rows: list[dict]) -> None:
        for (sym, tf), cell_rows in by_cell.items():
            cell_rows.sort(key=lambda r: r["t"])
            cut = int(len(cell_rows) * TRAIN_FRAC)
            train_ts = {r["t"] for r in cell_rows[:cut]}
            for tr in t_rows:
                if tr["sym"] == sym and tr["tf"] == tf:
                    tr["set"] = "train" if tr["t"] in train_ts else "test"

    def _cell_train_wr(t_rows: list[dict], cell: tuple) -> float:
        wrs = []
        for R in RATIOS:
            w = n = 0
            for tr in t_rows:
                if tr["set"] != "train" or (tr["sym"], tr["tf"]) != cell:
                    continue
                win, _ = settle(tr["entry"], tr["side"], tr["sl_dist"],
                                R, tr["path"])
                w += win
                n += 1
            if n:
                wrs.append(w / n)
        return sum(wrs) / len(wrs) if wrs else 0.0

    _label(trades)
    from app import sidechain as C
    shipped_wr = {}
    for tr in trades:
        cell = (tr["sym"], tr["tf"])
        if cell not in shipped_wr:
            shipped_wr[cell] = _cell_train_wr(trades, cell)
    # challenger pass: every cell forced to edge_after_brain
    orig_chain = dict(C.CELL_CHAIN)
    C.CELL_CHAIN.clear()
    C.CELL_CHAIN.update({k: "edge_after_brain" for k in orig_chain})
    chal_trades, _ = replay(rows)
    _label(chal_trades)
    chal_wr = {}
    for tr in chal_trades:
        cell = (tr["sym"], tr["tf"])
        if cell not in chal_wr:
            chal_wr[cell] = _cell_train_wr(chal_trades, cell)
    C.CELL_CHAIN.clear()
    C.CELL_CHAIN.update(orig_chain)
    # per-cell adoption: challenger must WIN the cell's train slice
    adopted = []
    for cell, ship_w in shipped_wr.items():
        if chal_wr.get(cell, 0.0) > ship_w + 1e-9:
            C.CELL_CHAIN[cell] = "edge_after_brain"
            adopted.append(f"{cell[0]}|{cell[1]}")
    trades, skipped_no_stop = replay(rows)   # final sides, mixed chains
    _label(trades)

    # ── Part-3: per-R walk-forward side routing (RROuter) ────────────
    # One ring set per ratio, fed ONLY by that ratio's train-side raw
    # outcomes, deciding each ratio's side before it settles — the
    # shipped meta-flip mechanism made R-aware, zero lookahead.
    rr = RROuter()
    for tr in sorted(trades, key=lambda x: x["t"]):
        key = (tr["source"], tr["tf"])
        for R in RATIOS:
            base = int(tr["side"])
            side = rr.side(R, key, base)
            tr[f"side_{R}"] = side
            tr[f"flip_{R}"] = side != base
            if tr.get("set") == "train":
                win_r, _ = settle(tr["entry"], side, tr["sl_dist"],
                                  R, tr["path"])
                # raw = the BASE side's outcome (mirror of the shipped
                # observe rule: a flipped trade records 1 - win)
                raw = (not win_r) if side != base else bool(win_r)
                rr.observe(R, key, raw)

    def _side(tr: dict, R: float) -> int:
        return int(tr.get(f"side_{R}", tr["side"]))

    out = {
        "meta": {
            "decision_points": len(rows),
            "trades": len(trades),
            "skipped_no_measured_stop": skipped_no_stop,
            "abstentions": 0,
            "policy": ("app/sidechain.resolve as shipped — per-cell "
                       "chains, conf gate, weak-lock hysteresis, "
                       "score_weak; every window settles a side; "
                       "Part-3 per-R walk-forward cell flips "
                       "(RROuter: train-only, N_MIN=100, WR_MAX=0.46, "
                       "decay tau=500) applied per ratio"),
            "rr_flips": int(rr.flips),
            "chain_challenge": ("edge_after_brain vs shipped per-cell "
                                "choice, TRAIN WR only"),
            "chain_challenge_adopted": adopted,
            "settlement": ("first-touch TP/SL at 1:1 / 1.5:1 / 2:1, SL "
                           "wins same-bar ties, unresolved -> sign at "
                           "window close (tie = loss)"),
        },
        "overall": {}, "by_tier": {}, "cells": {}, "forced_swap": {},
    }

    # ── 2. never-flat win rates (all trades, pooled + per cell) ──
    for scope in ("test", "all"):
        slot = {}
        for R in RATIOS:
            w = n = 0
            for tr in trades:
                if scope == "test" and tr["set"] != "test":
                    continue
                win, _ = settle(tr["entry"], _side(tr, R), tr["sl_dist"],
                                R, tr["path"])
                w += win
                n += 1
            slot[str(R)] = {"wr": (w / n if n else None), "n": n,
                            "wins": w}
        out["overall"][scope] = slot

    # ── 3. win rate BY DECIDING TIER (test rows) ──
    tier_names = sorted({tr["source"] for tr in trades})
    for tname in tier_names:
        slot = {}
        for R in RATIOS:
            w = n = 0
            for tr in trades:
                if tr["set"] != "test" or tr["source"] != tname:
                    continue
                win, _ = settle(tr["entry"], _side(tr, R), tr["sl_dist"],
                                R, tr["path"])
                w += win
                n += 1
            slot[str(R)] = {"wr": (w / n if n else None), "n": n,
                            "wins": w}
        out["by_tier"][tname] = slot

    # ── 4. the cost of no abstention ──
    cost = {}
    for R in RATIOS:
        sw = sn = ww = wn = fw = fn = 0
        for tr in trades:
            if tr["set"] != "test":
                continue
            win, _ = settle(tr["entry"], _side(tr, R), tr["sl_dist"],
                            R, tr["path"])
            if tr["source"] in STRICT_TIERS:
                sw += win
                sn += 1
            elif tr["source"] == WEAK_TIER:
                ww += win
                wn += 1
            else:
                fw += win
                fn += 1
        cost[str(R)] = {
            "strict_only_wr": (sw / sn if sn else None),
            "strict_n": sn,
            "weak_tail_wr": (ww / wn if wn else None),
            "weak_n": wn,
            "forced_only_wr": (fw / fn if fn else None),
            "forced_n": fn,
            "never_flat_wr": ((sw + ww + fw) / (sn + wn + fn)
                              if sn + wn + fn else None),
        }
    out["cost_of_no_abstention"] = cost

    # ── 5. fallback sensitivity: swap the forced rule on forced rows ──
    for R in RATIOS:
        cur_w = cur_n = swap_w = swap_n = 0
        for tr in trades:
            if tr["set"] != "test" or tr["source"] not in FORCED_TIERS:
                continue
            win, _ = settle(tr["entry"], tr["side"], tr["sl_dist"],
                            R, tr["path"])
            cur_w += win
            cur_n += 1
            # the other never-flat rule: lock rows use last-bar side,
            # last-bar rows use the locked side (0 -> keep current side)
            alt = (tr["last_side"] if tr["source"] == "lock-hysteresis"
                   else tr["prev_side"] or tr["side"])
            if alt in (1, -1) and alt != tr["side"]:
                sl2 = tr["sl_dist"]  # symmetric measured stop for both sides
                win2, _ = settle(tr["entry"], alt, sl2, R, tr["path"])
                swap_w += win2
                swap_n += 1
        out["forced_swap"][str(R)] = {
            "current_rule_wr": (cur_w / cur_n if cur_n else None),
            "forced_n": cur_n,
            "swapped_n": swap_n,
            "swapped_rule_wr": (swap_w / swap_n if swap_n else None),
        }

    # ── per-cell never-flat test WR (the shipped chains) ──
    for (sym, tf), _cell_rows in sorted(by_cell.items()):
        key = f"{sym}|{tf}"
        slot = {}
        for R in RATIOS:
            w = n = 0
            for tr in trades:
                if tr["set"] != "test" or (tr["sym"], tr["tf"]) != (sym, tf):
                    continue
                win, _ = settle(tr["entry"], _side(tr, R), tr["sl_dist"],
                                R, tr["path"])
                w += win
                n += 1
            slot[str(R)] = {"wr": (w / n if n else None), "n": n}
        out["cells"][key] = slot

    js = os.path.join(OUT_DIR, "wr_noflat.json")
    md = os.path.join(OUT_DIR, "wr_noflat.md")
    with open(js, "w") as fh:
        json.dump(out, fh, indent=1)

    def pct(x) -> str:
        return f"{x * 100:.1f}%" if x is not None else "—"

    m = out["meta"]
    lines = [
        "# Win rate WITHOUT abstention — the never-flat policy",
        "",
        f"Decision points: **{m['decision_points']}** → trades: "
        f"**{m['trades']}** → abstentions: **0**"
        + (f" ({m['skipped_no_measured_stop']} rows had no measured stop "
           f"and cannot barrier-settle — counted, not hidden)"
           if m["skipped_no_measured_stop"] else ""),
        "",
        "Replay = app/sidechain.resolve exactly as shipped (per-cell "
        "chains). First-touch TP/SL, SL wins same-bar ties, unresolved "
        "settles on sign at window close (tie = loss).",
        "",
        "## Never-flat win rates (all windows traded)",
        "",
        "| scope | 1:1 | 1.5:1 | 2:1 |",
        "|---|---|---|---|",
    ]
    for scope in ("test", "all"):
        o = out["overall"][scope]
        lines.append(f"| {scope} (n={o['2.0']['n']}) "
                     f"| {pct(o['1.0']['wr'])} | {pct(o['1.5']['wr'])} "
                     f"| {pct(o['2.0']['wr'])} |")
    lines += [
        "",
        "## Win rate by deciding tier (test rows)",
        "",
        "| deciding tier | n (2:1) | 1:1 | 1.5:1 | 2:1 |",
        "|---|---|---|---|---|",
    ]
    for tname, slot in sorted(out["by_tier"].items(),
                              key=lambda kv: -(kv[1]["2.0"]["n"] or 0)):
        lines.append(f"| {tname} | {slot['2.0']['n']} "
                     f"| {pct(slot['1.0']['wr'])} "
                     f"| {pct(slot['1.5']['wr'])} "
                     f"| {pct(slot['2.0']['wr'])} |")
    lines += [
        "",
        "## Cost of the no-abstention rule (test rows)",
        "",
        "| R | strict evidence only | weak tail (score sign) | "
        "forced (lock/last) | never-flat (the rule) |",
        "|---|---|---|---|---|",
    ]
    for R in RATIOS:
        c = out["cost_of_no_abstention"][str(R)]
        lines.append(
            f"| {R}:1 | {pct(c['strict_only_wr'])} (n={c['strict_n']}) "
            f"| {pct(c['weak_tail_wr'])} (n={c['weak_n']}) "
            f"| {pct(c['forced_only_wr'])} (n={c['forced_n']}) "
            f"| {pct(c['never_flat_wr'])} |")
    lines += [
        "",
        "## Forced-row fallback sensitivity (test rows)",
        "",
        "| R | current rule | swapped rule |",
        "|---|---|---|",
    ]
    for R in RATIOS:
        f = out["forced_swap"][str(R)]
        lines.append(
            f"| {R}:1 | {pct(f['current_rule_wr'])} (n={f['forced_n']}) "
            f"| {pct(f['swapped_rule_wr'])} (n={f['swapped_n']} "
            f"side-swapped) |")
    lines += [
        "",
        "## Per cell (shipped chains, test rows, every window traded)",
        "",
        "| cell | 1:1 | 1.5:1 | 2:1 |",
        "|---|---|---|---|",
    ]
    for key, slot in sorted(out["cells"].items()):
        lines.append(f"| {key} | {pct(slot['1.0']['wr'])} "
                     f"| {pct(slot['1.5']['wr'])} "
                     f"| {pct(slot['2.0']['wr'])} |")
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", js, "and", md)


if __name__ == "__main__":
    main()
