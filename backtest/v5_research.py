"""v5 research loop: IS grid -> lock top-3 -> ONE clean OOS walk.

Firewall protocol (pre-declared, mandate §2):

  1. ``--is`` runs the IS grid (see ``grid_configs``) on the IS split
     ONLY (day 0 .. cut) and writes ``results/v5_locked.json`` with the
     top-3 configs chosen by the fixed selection rule below.
     It REFUSES to run if ``results/v5_book.json`` already exists —
     once OOS has been seen the lock is frozen (no re-locking, no
     cherry-picking).
  2. ``--oos`` reads the lock and walks each locked config over the
     OOS split exactly once, then evaluates the pre-declared promotion
     gates against the v4/v3 benchmarks (read-only from
     ``results/profit_book.json``) and writes ``results/v5_book.json``.

Selection rule (code, fixed before any IS result was seen):
  hard filters — IS maxdd >= -60%, realized payoff >= 1.0,
                  IS trades >= 60 (anti-luck sample floor);
  rank        — feasible first, then period_hit desc, sharpe desc,
                cagr desc, total_x desc.

Promotion gates (all must pass on the ONE OOS walk):
  OOS net >= 1.8552  AND  OOS CAGR >= 0.214  AND  month-hit >= 46.2
  AND  trade payoff >= 1.0  AND  OOS trades >= 40
  AND  locked #1 is NOT the v4-parity config (material change — an
  exact v4 clone clearing the gates would be vacuous).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from itertools import product

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest.profit_book import TRAIN_FRAC, month_ends  # noqa: E402
from backtest.v5_book import (  # noqa: E402
    _signals,
    build_universe_v5,
    precompute_physics,
    run_v5,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
IS_BOARD = os.path.join(RESULTS, "v5_is_leaderboard.json")
LOCK_PATH = os.path.join(RESULTS, "v5_locked.json")
BOOK_PATH = os.path.join(RESULTS, "v5_book.json")
PROFIT_BOOK = os.path.join(RESULTS, "profit_book.json")

LOCK_TOP = 3
IS_GATES = {"maxdd": -0.60, "payoff": 1.0, "trades": 60}
PROMO_GATES = {"oos_x": 1.8552, "oos_cagr": 0.214, "oos_hit": 46.2,
               "payoff": 1.0, "trades": 40}
V4_PARITY = {"gate": "none", "consensus": False, "mtf": False,
             "router_mode": "off", "weighting": "topk", "vt": 0.4,
             "k": 1}   # exact v4 mechanics in the v5 engine


def grid_configs():
    """512 configs — IS-only exploration space.

    Iteration 2 (documented in §38): router split into
    off/cash/full/overlay after iteration 1 showed the composite
    router's abstention and MR sleeve move hit and net in opposite
    directions; consensus/mtf kept as documented negative hypotheses.
    """
    for gate, cons, mtf, router_mode, weighting, vt, k in product(
            ("none", "breadth", "conv", "strict"),   # track 1 gates
            (False, True),                            # track 4 consensus
            (False, True),                            # track 2 MTF
            ("off", "cash", "full", "overlay"),       # track 3 router
            ("eq", "topk"),
            (None, 0.4),
            (1, 3),                                   # v4 confirm_k parity
    ):
        yield {"gate": gate, "consensus": cons, "mtf": mtf,
               "router_mode": router_mode, "weighting": weighting,
               "vt": vt, "k": k}


def _rank_key(r: dict):
    st = r["trade_stats"]
    feasible = (r["maxdd"] >= IS_GATES["maxdd"]
                and (st.get("payoff") or 0.0) >= IS_GATES["payoff"]
                and (st.get("n") or 0) >= IS_GATES["trades"])
    return (1 if feasible else 0,
            r["hits"]["period_hit_pct"],
            r["sharpe"],
            r["cagr"] if r["cagr"] is not None else -9.0,
            r["total_x"])


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def _jsonable(o):
    """numpy scalars -> Python (np.bool_/np.float64 break json.dump)."""
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _cut(grid):
    me = month_ends(grid)
    return int(me[__import__("numpy").searchsorted(
        me, int(len(grid) * TRAIN_FRAC))])


def cmd_is() -> int:
    if os.path.exists(BOOK_PATH):
        print("REFUSED: v5_book.json exists — OOS already walked. "
              "The lock is frozen; re-locking after seeing OOS would be "
              "cherry-picking.", file=sys.stderr)
        return 2
    t0 = time.time()
    names, grid, close, high, low, listed = build_universe_v5()
    phys = precompute_physics(names, grid, close, listed)
    sig = _signals(names, grid, close, high, low, listed)
    cut = _cut(grid)
    n_cfg = len(list(grid_configs()))
    print(f"IS grid: {n_cfg} configs, IS 0..{cut} "
          f"(OOS {cut}..{len(grid)} never touched)", flush=True)
    rows = []
    for n_, cfg in enumerate(grid_configs(), 1):
        r = run_v5(names, grid, close, high, low, listed, sig, phys,
                   cfg, 0, cut)
        rows.append({"cfg": cfg, **_slim(r)})
        if n_ % 128 == 0:
            print(f"  {n_}/{n_cfg} ... {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=_rank_key, reverse=True)
    feasible = [r for r in rows if _rank_key(r)[0] == 1]
    board = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "IS only (0..cut); selection rule fixed in code; "
                    "OOS untouched",
        "n_configs": len(rows),
        "n_feasible": len(feasible),
        "is_gates": IS_GATES,
        "top": [{k: r[k] for k in
                 ("cfg", "total_x", "cagr", "sharpe", "maxdd", "trades",
                  "months_active_pct", "hits", "trade_stats")}
                for r in rows[:40]],
        "all": [{k: r[k] for k in
                 ("cfg", "total_x", "sharpe", "maxdd", "trades",
                  "trade_stats", "hits")} for r in rows],
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(IS_BOARD, "w") as f:
        json.dump(board, f, indent=1)
    lock = {
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "rule": "hard filters (maxdd>=-60%, payoff>=1.0, trades>=60); "
                "rank period_hit -> sharpe -> cagr -> total_x",
        "is_gates": IS_GATES,
        "n_configs": len(rows),
        "top": [{k: r[k] for k in
                 ("cfg", "total_x", "cagr", "sharpe", "maxdd", "trades",
                  "months_active_pct", "hits", "trade_stats")}
                for r in rows[:LOCK_TOP]],
    }
    with open(LOCK_PATH, "w") as f:
        json.dump(lock, f, indent=1)
    print(f"\n{'rank':<5}{'net':>8}{'cagr':>8}{'sharpe':>8}{'maxdd':>8}"
          f"{'hit%':>7}{'n':>5}  cfg")
    for i, r in enumerate(rows[:10], 1):
        st = r["trade_stats"]
        print(f"{i:<5}{r['total_x']:>8.3f}{r['cagr']:>8.3f}"
              f"{r['sharpe']:>8.2f}{r['maxdd']:>8.3f}"
              f"{r['hits']['period_hit_pct']:>7.1f}{st.get('n') or 0:>5}  "
              f"{r['cfg']}")
    print(f"\nlocked top-{LOCK_TOP} -> {LOCK_PATH}  "
          f"({time.time() - t0:.0f}s, feasible {len(feasible)}/{len(rows)})")
    return 0


def _benchmarks() -> dict:
    with open(PROFIT_BOOK) as f:
        pb = json.load(f)
    out = {}
    # NOTE: pb["selected"] is the CONFIG dict; the v4 OOS metrics live
    # in pb["oos"] (v3 in reference_v3_oos, EW in oos_ew_benchmark).
    for tag, src in (("v4", pb["oos"]), ("v3", pb["reference_v3_oos"]),
                     ("ew", pb["oos_ew_benchmark"])):
        out[tag] = {k: src.get(k) for k in
                    ("total_x", "cagr", "sharpe", "maxdd", "trades",
                     "hits", "trade_stats", "fee_rt_bps")}
    return out


def cmd_oos() -> int:
    if not os.path.exists(LOCK_PATH):
        print("REFUSED: no lock. Run --is first (lock before OOS).",
              file=sys.stderr)
        return 2
    with open(LOCK_PATH) as f:
        lock = json.load(f)
    t0 = time.time()
    names, grid, close, high, low, listed = build_universe_v5()
    phys = precompute_physics(names, grid, close, listed)
    sig = _signals(names, grid, close, high, low, listed)
    cut = _cut(grid)
    print(f"OOS walk: {len(lock['top'])} locked configs, "
          f"OOS {cut}..{len(grid)} — ONE pass each", flush=True)
    rows = []
    for i, entry in enumerate(lock["top"], 1):
        r = run_v5(names, grid, close, high, low, listed, sig, phys,
                   entry["cfg"], cut, len(grid))
        rows.append({"tag": f"v5-{i}", "role": "candidate",
                     "cfg": entry["cfg"], **_slim(r)})
        st = r["trade_stats"]
        print(f"  v5-{i}: net {r['total_x']:.3f}  cagr {r['cagr']:.3f}  "
              f"hit {r['hits']['period_hit_pct']:.1f}  "
              f"WR {st.get('win_rate')}%  payoff {st.get('payoff')}  "
              f"n {st.get('n')}  ({time.time() - t0:.0f}s)")
    bench = _benchmarks()
    for tag in ("v4", "v3", "ew"):
        rows.append({"tag": tag, "role": "benchmark", "cfg": None,
                     **bench[tag]})
    # promotion: best candidate (ranked by the SAME IS rule order ->
    # v5-1) must clear every gate; all reported regardless
    c1 = rows[0]
    st1 = c1["trade_stats"]
    checks = {
        "oos_x": bool(c1["total_x"] >= PROMO_GATES["oos_x"]),
        "oos_cagr": bool((c1["cagr"] or 0) >= PROMO_GATES["oos_cagr"]),
        "oos_hit": bool(c1["hits"]["period_hit_pct"]
                        >= PROMO_GATES["oos_hit"]),
        "payoff": bool((st1.get("payoff") or 0) >= PROMO_GATES["payoff"]),
        "trades": bool((st1.get("n") or 0) >= PROMO_GATES["trades"]),
        "material": bool(c1["cfg"] != V4_PARITY),
    }
    promoted = all(checks.values())
    book = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "top-3 locked on IS before this walk; single OOS "
                    "pass; benchmarks read-only from profit_book.json",
        "locked": lock,
        "promotion_gates": PROMO_GATES,
        "checks": checks,
        "promoted": promoted,
        "winner": "v5-1" if promoted else "v4",
        "rows": rows,
        "disclosures": [
            "IS-only exploration (grid in v5_research.grid_configs), "
            "lock written before OOS",
            "costs: 30 bps round trip + 31.2% VDA tax, average cost, "
            "no loss offset, fees not deductible (identical to v4)",
            "physics router: app/advanced.ou_hurst_block on daily closes "
            "(DFA Hurst + OU half-life), causal 520-day tail",
            "mandate minute lanes 40/60/130/247 map to daily fast/slow/"
            "macro legs; the audited intraday ladder was negative-EV",
        ],
    }
    with open(BOOK_PATH, "w") as f:
        json.dump(_jsonable(book), f, indent=1)
    # console table
    print(f"\n{'tag':<7}{'net':>8}{'cagr':>8}{'hit%':>7}{'WR%':>7}"
          f"{'payoff':>8}{'n':>5}  role")
    for r in rows:
        st = r.get("trade_stats") or {}
        hit = (r.get("hits") or {}).get("period_hit_pct")
        print(f"{r['tag']:<7}{r.get('total_x') or 0:>8.3f}"
              f"{(r.get('cagr') or 0):>8.3f}"
              f"{(hit or 0):>7.1f}{(st.get('win_rate') or 0):>7.1f}"
              f"{(st.get('payoff') or 0):>8.3f}{(st.get('n') or 0):>5}  "
              f"{r['role']}")
    print(f"\npromotion checks: {checks}")
    print(f"VERDICT: {'V5 DEPLOYED (v5-1)' if promoted else 'V4 STAYS'}"
          f"  -> {BOOK_PATH}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("is", "oos"))
    a = ap.parse_args()
    return cmd_is() if a.mode == "is" else cmd_oos()


if __name__ == "__main__":
    raise SystemExit(main())
