"""[AUDIT PURGE LEDGER — NOT LIVE TRADE LEDGER] Canonical live ledger lives in `app/ledger.py`.
Retained for `backtest/audit/run_all.py` Step 1B feature-ablation ledger.

Step 1B — purge ledger.

Combines the shipped-formula ablation (``ablation.json``) and the upgraded
estimator ablation (``estimators.json``) and applies the contract's
deletion rules to every candidate:

1. ``OOS_EV <= 0`` (pooled across all 20 cells, n-weighted)  -> DELETE
2. ``|corr| > 0.70`` with a stronger candidate (traded directions,
   pooled across cells) -> DELETE the weaker one (lower pooled OOS EV)
3. lagging behaviour: OOS direction IC with the FUTURE horizon return
   is negative while the IC with the ALREADY-observed past return of the
   same length is positive -> the signal only chases completed moves
   -> DELETE

Survivors are written to ``results/ledger.json`` under
``retained`` (module -> names) for the engine, together with the pooled
OOS EV of every candidate so GATE 2 can be re-checked independently.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .tape import AUDIT_TFS, SYMBOLS, TF_MINUTES, load_execution_tape

RESULTS = os.path.join(os.path.dirname(__file__), "results")

MOD_PREFIX = {"math": "MATH", "emotion": "EMO", "physics": "PHYS",
              "hedge": "HEDGE", "est": "EST"}
PREFIX_MOD = {v: k for k, v in MOD_PREFIX.items()}


def _load_cells(path: str) -> list[dict]:
    cells = []
    if not os.path.exists(path):
        return cells
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                cells.append(json.loads(line))
            except Exception:
                pass
    return cells


def _fixed_decisions(n: int, spacing: int, warmup: int, target: int
                     ) -> np.ndarray:
    lo, hi = warmup, n - 2
    if hi <= lo:
        return np.empty(0, dtype=np.int64)
    grid = np.arange(lo, hi, spacing, dtype=np.int64)
    if target and grid.size > target:
        stride = max(1, grid.size // target)
        grid = grid[::stride]
    return grid


def _metrics(a: np.ndarray) -> dict:
    if a.size == 0:
        return {"n": 0, "ev": 0.0, "wr": 0.0, "pf": 0.0, "t": 0.0}
    wins, losses = a[a > 0], -a[a < 0]
    ev = float(a.mean())
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return {
        "n": int(a.size), "ev": ev, "wr": float((a > 0).mean()),
        "pf": float(wins.sum() / losses.sum()) if losses.sum() > 0 else 0.0,
        "t": ev / (sd / math.sqrt(a.size)) if sd > 0 else 0.0,
    }


def main() -> int:
    shipped = _load_cells(os.path.join(RESULTS, "ablation.json.cells.jsonl"))
    ests = _load_cells(os.path.join(RESULTS, "estimators.json.cells.jsonl"))
    if not shipped:
        raise SystemExit("missing ablation.json.cells.jsonl — run Step 1A")
    if not ests:
        raise SystemExit("missing estimators.json.cells.jsonl — run the "
                         "estimator ablation first")
    cells = shipped + ests

    # ---- pooled per-candidate stats + direction/return ICs -------------
    pooled: dict[str, dict] = {}
    dirs_all: dict[str, list[np.ndarray]] = {}
    fwd_ic_sum: dict[str, float] = {}
    fwd_ic_n: dict[str, int] = {}
    past_ic_sum: dict[str, float] = {}
    past_ic_n: dict[str, int] = {}

    for cell in cells:
        symbol, tf = cell["asset"], cell["tf"]
        tape = load_execution_tape(symbol)
        n = len(tape.c)
        cut = int(cell["cut"])
        spacing = int(cell["spacing_bars"])
        warmup = int(cell.get("warmup_bars", 600))
        # reconstruct the decision grid exactly as run_cell did
        # (run_cell used TARGET_DECISIONS sampling — recover stride from
        # the stored decision count)
        grid_full = _fixed_decisions(n, spacing, warmup, 0)
        ndec = int(cell["decisions"])
        if grid_full.size > ndec and ndec > 0:
            stride = max(1, grid_full.size // ndec)
            decisions = grid_full[::stride][:ndec]
        else:
            decisions = grid_full[:ndec] if ndec else grid_full
        lane = max(2, int(round(TF_MINUTES[tf] /
                                (tape.bar_minutes or 1.0))))
        c = tape.c
        fwd = np.full(decisions.size, np.nan)
        past = np.full(decisions.size, np.nan)
        ok = decisions + lane < n
        ok &= decisions >= lane
        fwd[ok] = (c[decisions[ok] + lane] / np.maximum(c[decisions[ok]],
                                                        1e-12) - 1.0)
        past[ok] = (c[decisions[ok]] / np.maximum(c[decisions[ok] - lane],
                                                  1e-12) - 1.0)

        for key, f in cell["formulas"].items():
            p = pooled.setdefault(key, {
                "module": f["module"], "is_n": 0, "oos_n": 0,
                "is_ev_sum": 0.0, "oos_ev_sum": 0.0, "cells_pos": 0,
                "cells": 0, "silent": f["silent"]})
            p["is_n"] += f["is"]["n"]
            p["oos_n"] += f["oos"]["n"]
            p["is_ev_sum"] += f["is"]["ev"] * f["is"]["n"]
            p["oos_ev_sum"] += f["oos"]["ev"] * f["oos"]["n"]
            p["cells"] += 1
            if f["oos"]["ev"] > 0:
                p["cells_pos"] += 1

            dlist = np.asarray(cell["_dirs"].get(key, []), dtype=np.int8)
            if dlist.size == decisions.size:
                dirs_all.setdefault(key, []).append(dlist)
                m = np.isfinite(fwd) & np.isfinite(past)
                if m.sum() >= 30 and dlist[m].std() > 0:
                    r_f = float(np.corrcoef(dlist[m], fwd[m])[0, 1])
                    r_p = float(np.corrcoef(dlist[m], past[m])[0, 1])
                    if math.isfinite(r_f):
                        fwd_ic_sum[key] = fwd_ic_sum.get(key, 0.0) + r_f
                        fwd_ic_n[key] = fwd_ic_n.get(key, 0) + 1
                    if math.isfinite(r_p):
                        past_ic_sum[key] = past_ic_sum.get(key, 0.0) + r_p
                        past_ic_n[key] = past_ic_n.get(key, 0) + 1

    for key, p in pooled.items():
        p["is_ev"] = (p["is_ev_sum"] / p["is_n"]) if p["is_n"] else 0.0
        p["oos_ev"] = (p["oos_ev_sum"] / p["oos_n"]) if p["oos_n"] else 0.0
        p["fwd_ic"] = (fwd_ic_sum.get(key, 0.0) / fwd_ic_n[key]
                       if fwd_ic_n.get(key) else 0.0)
        p["past_ic"] = (past_ic_sum.get(key, 0.0) / past_ic_n[key]
                        if past_ic_n.get(key) else 0.0)
        for k in ("is_ev_sum", "oos_ev_sum"):
            del p[k]

    # ---- rule 1 + 3: OOS EV / lagging ---------------------------------
    deleted: dict[str, str] = {}
    for key, p in pooled.items():
        if p["silent"]:
            deleted[key] = "silent (never varies — no information)"
            continue
        if p["oos_ev"] <= 0.0:
            deleted[key] = (f"OOS_EV<=0 (pooled {p['oos_ev']:+.5f} over "
                            f"{p['oos_n']} trades, "
                            f"{p['cells_pos']}/{p['cells']} cells positive)")
            continue
        if p["fwd_ic"] < 0.0 and p["past_ic"] > 0.0:
            deleted[key] = (f"lagging (fwd IC {p['fwd_ic']:+.4f} < 0 while "
                            f"past IC {p['past_ic']:+.4f} > 0)")
            continue

    # ---- rule 2: collinearity of traded directions ---------------------
    pooled_dirs: dict[str, np.ndarray] = {}
    for key, chunks in dirs_all.items():
        pooled_dirs[key] = np.concatenate(chunks)
    survivors = [k for k in pooled if k not in deleted]
    collinear: list[dict] = []
    for i in range(len(survivors)):
        for j in range(i + 1, len(survivors)):
            a, b = survivors[i], survivors[j]
            da, db = pooled_dirs.get(a), pooled_dirs.get(b)
            if da is None or db is None or da.size != db.size or da.size < 30:
                continue
            if da.std() == 0 or db.std() == 0:
                continue
            r = float(np.corrcoef(da, db)[0, 1])
            if math.isfinite(r) and abs(r) > 0.70:
                collinear.append({"a": a, "b": b, "r": round(r, 4)})
                # delete the weaker (lower pooled OOS EV)
                weaker = a if pooled[a]["oos_ev"] <= pooled[b]["oos_ev"] else b
                stronger = b if weaker == a else a
                deleted[weaker] = (f"collinear with {stronger} "
                                   f"(r={r:+.3f} > 0.70 in magnitude; "
                                   f"weaker OOS EV)")

    # ---- survivors ------------------------------------------------------
    retained: dict[str, list[str]] = {}
    for key in pooled:
        if key in deleted:
            continue
        prefix, name = key.split(":", 1)
        mod = PREFIX_MOD.get(prefix, prefix.lower())
        retained.setdefault(mod, []).append(name)
    for mod in retained:
        retained[mod] = sorted(retained[mod])

    # ---- disclosed fallback when the absolute rule empties the set -----
    # The contract's retention rule is absolute (OOS_EV > 0).  When it
    # deletes EVERY candidate the engine would have no features at all,
    # so we fall back to the upgraded ESTIMATORS ranked by pooled IS EV
    # (never by OOS — OOS must not select anything), with the same
    # |corr| > 0.70 purge.  GATE 2 is reported against the ABSOLUTE rule
    # and fails for these members; the fallback only exists so GATE 3
    # (the engine-level gate) can be measured honestly.
    fallback: dict[str, list[str]] = {}
    fallback_reason = ""
    if not retained:
        # the absolute rule deleted everything — that is WHY we are here;
        # rank ALL upgraded estimators by pooled IS EV (OOS never used)
        # and apply only the correlation purge.
        est_keys = [k for k in pooled if k.startswith("EST:")]
        est_keys.sort(key=lambda k: -pooled[k]["is_ev"])
        kept_keys: list[str] = []
        for key in est_keys:
            conflict = False
            for other in kept_keys:
                da, db = pooled_dirs.get(key), pooled_dirs.get(other)
                if da is None or db is None or da.size != db.size:
                    continue
                if da.std() == 0 or db.std() == 0:
                    continue
                r = float(np.corrcoef(da, db)[0, 1])
                if math.isfinite(r) and abs(r) > 0.70:
                    conflict = True
                    break
            if not conflict:
                kept_keys.append(key)
            if len(kept_keys) >= 8:
                break
        for key in kept_keys:
            prefix, name = key.split(":", 1)
            mod = PREFIX_MOD.get(prefix, prefix.lower())
            fallback.setdefault(mod, []).append(name)
        for mod in fallback:
            fallback[mod] = sorted(fallback[mod])
        fallback_reason = (
            "absolute rule (OOS_EV>0) deleted all "
            f"{len(pooled)} candidates; fallback = top-{len(kept_keys)} "
            "upgraded estimators by pooled IS EV (OOS never used to "
            "select), |corr|>0.70 purged — GATE 2 still evaluated "
            "against the absolute rule and FAILS for these members")

    ledger = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "protocol": "rules: OOS_EV<=0 | collinear |r|>0.70 | lagging",
        "n_candidates": len(pooled),
        "n_retained": sum(len(v) for v in retained.values()),
        "n_deleted": len(deleted),
        "retained": retained,
        "fallback_retained": fallback,
        "fallback_reason": fallback_reason,
        "deleted": deleted,
        "pooled_oos_ev": {k: round(p["oos_ev"], 5)
                          for k, p in pooled.items()},
        "pooled_is_ev": {k: round(p["is_ev"], 5)
                         for k, p in pooled.items()},
        "pooled_detail": {k: {kk: (round(vv, 5) if isinstance(vv, float)
                                   else vv)
                              for kk, vv in p.items()}
                          for k, p in pooled.items()},
        "collinear_pairs": collinear,
    }
    out = os.path.join(RESULTS, "ledger.json")
    with open(out, "w") as fh:
        json.dump(ledger, fh, indent=1)

    print(f"candidates {len(pooled)} | retained {ledger['n_retained']} | "
          f"deleted {ledger['n_deleted']}")
    for mod, names in retained.items():
        print(f"  KEEP {mod}: {names}")
    print(f"collinear pairs: {len(collinear)}")
    for cp in collinear[:20]:
        print(f"  {cp['a']} ~ {cp['b']} r={cp['r']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
