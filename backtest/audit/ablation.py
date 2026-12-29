"""Step 1A — standalone ablation of EVERY formula in the four modules.

For each (asset, timeframe) cell the harness walks a fixed, non-overlapping
decision grid on the REAL tape, evaluates the shipped modules chronologically
(history rings accumulate forward — strictly causal), then settles each
formula's forced direction (sign of its value; abstention is forbidden)
through the SAME pessimistic triple-barrier executor the engine uses.

Reported per formula per cell, on IS (first 70 %) and OOS (last 30 %):

    Win Rate, Net EV (margin), Profit Factor, t-statistic

plus pooled OOS EV and the pairwise |corr| of traded directions used by
the collinearity purge (|corr| > 0.70 -> delete the weaker formula).

Anti-cheat: only real tapes from ``backtest.cache``; decision k reads
bars <= k; entry at Open[k+1]; nothing here can see the future.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from .app_bridge import (build_ctx, collect_physics, hedge_values,
                         math_values, tracer_value)
from .barriers import (TFConfig, atr_percentile_series, atr_series,
                       execute_trade, expanding_mean, segment_ids)
from .tape import (AUDIT_TFS, SYMBOLS, TF_MINUTES, load_execution_tape,
                   split_indices, validate_tape)

# Reference geometry for the ablation (identical for every formula, so
# the comparison is fair): canonical 2:1, lane-scaled ATR x1.5 stop,
# IS-estimated noise floor, 3x horizon cap.  The engine's dynamic R:R
# map is calibrated later on IS; the ablation needs ONE frozen protocol.
ABLATION_RR = 2.0
ABLATION_ATR_MULT = 1.5
ABLATION_CAP_MULT = 3
TARGET_DECISIONS = 4000        # per cell (sampled from the fixed grid)
WARMUP_BARS = 600
#: Physics refresh cadence in decisions — the live engine recomputes the
#: physics layer at GRC cadence, not on every bar; values are
#: forward-filled (element j uses the last refresh at index <= j).
PHYS_CADENCE = 4

# Formula inventory — what is and is not a DIRECTIONAL claim.
MATH_DIRECTIONAL = (
    list(range(1, 20))          # F1..F19 direct signals
    + list(range(22, 28))       # F22..F27 direct signals
    + [31]                      # F31 CLRE
    + list(range(36, 45))       # F36..F44 diagnosis block
)
MATH_EXCLUDED = {
    20: "confidence multiplier (not a directional claim)",
    21: "the CCI aggregator itself (not a component claim)",
    28: "ARC risk-layer price level (not a directional claim)",
    29: "DLP risk-layer price level (not a directional claim)",
    30: "PCV post-CCI validator (consumes the CCI, not a signal)",
    32: "DBI live order-book depth (needs live book — ungradeable on klines)",
    33: "MPD live micro-price (needs live book — ungradeable on klines)",
    34: "CWA cancel elasticity (needs live book — ungradeable on klines)",
    35: "LNP liquidation pressure (needs live book — ungradeable on klines)",
    41: "FND funding archive (no funding tape on klines — ungradeable)",
}
EMOTION_CHANNELS = list(range(1, 22))          # E1..E21
PHYSICS_P = list(range(1, 22))                 # P1..P21

# ---- upgraded causal estimators (Step 1B replacement candidates) -------
def _sgn(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 1)


#: Direction rule per estimator (0-value ties forced +1, same as formulas).
EST_DIR_RULES = {
    "mom": _sgn,            # trailing momentum
    "ffd": _sgn,            # fractional difference (long memory)
    "ou_z": lambda x: -_sgn(x),   # OU deviation: mean-reversion direction
    "kalman": _sgn,         # filtered velocity
    "obi": _sgn,            # signed taker order-flow imbalance
    "wick": _sgn,           # liquidity-sweep rejection (fade the raid)
    "vpd": _sgn,            # volume-price divergence position
    "resmom": _sgn,         # beta-adjusted residual momentum
    "fpd": _sgn,            # Fokker-Planck drift term
    # batch-2: breakout / reversal / lead-lag / calendar
    "donchian": _sgn,       # N-bar channel breakout
    "rsi": _sgn,            # RSI reversal (value already inverted)
    "vwap_dev": _sgn,       # price vs trailing VWAP
    "streak": _sgn,         # signed bar streak
    "tod": _sgn,            # hour-of-day IS drift map
    "lead": _sgn,           # BTC lead-lag momentum
}
#: Regime-only estimators — never forced into a standalone direction
#: (they are filters / R:R regime keys in the engine, like ATR percentile).
EST_EXCLUDED = {
    "hurst": "trend-strength regime key (no standalone direction)",
    "entropy": "Brownian-chop filter mandated for tf1/tf2 (no direction)",
    "kurt": "tail-risk regime key (no standalone direction)",
    "corr_break": "cross-asset coupling regime key (no direction)",
    "kinetic": "market-temperature magnitude (no standalone direction)",
}
NEUTRAL = {1: 0.0, 2: 0.5, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.5, 7: 0.5, 8: 0.5,
           9: 0.5, 10: 0.5, 11: 0.5, 12: 0.0, 13: 0.0, 14: 0.5, 15: 0.0,
           16: 0.0, 17: 0.5, 18: 0.5, 19: 0.5, 20: 0.0, 21: 0.0}


@dataclass
class FormulaResult:
    key: str
    module: str
    is_ev: float = 0.0
    is_wr: float = 0.0
    is_pf: float = 0.0
    is_t: float = 0.0
    is_n: int = 0
    oos_ev: float = 0.0
    oos_wr: float = 0.0
    oos_pf: float = 0.0
    oos_t: float = 0.0
    oos_n: int = 0
    silent: bool = False
    dirs: list = field(default_factory=list)   # direction per decision (for corr)


def _metrics(nets: list[float]) -> tuple[float, float, float, float, int]:
    if not nets:
        return 0.0, 0.0, 0.0, 0.0, 0
    a = np.asarray(nets, dtype=float)
    n = a.size
    wins = a[a > 0]
    losses = -a[a < 0]
    wr = float((a > 0).mean())
    ev = float(a.mean())
    pf = float(wins.sum() / losses.sum()) if losses.sum() > 0 else (
        float("inf") if wins.sum() > 0 else 0.0)
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    t = ev / (sd / math.sqrt(n)) if sd > 0 else 0.0
    return wr, ev, pf, t, int(n)


def fixed_decisions(n: int, spacing: int, warmup: int,
                    target: int) -> np.ndarray:
    """Fixed non-overlapping decision grid, uniformly sampled to ``target``."""
    start = warmup
    if start % spacing:
        start += spacing - (start % spacing)
    grid = np.arange(start, n - 2, spacing, dtype=np.int64)
    if grid.size > target:
        step = int(math.ceil(grid.size / target))
        grid = grid[::step]
    return grid


def noise_floor_from_is(c: np.ndarray, cut: int, atr: np.ndarray) -> float:
    """IS-estimated wick/noise floor: 2 x median(ATR14)/close over IS."""
    seg = slice(max(1, cut // 2), cut)
    med_atr = float(np.nanmedian(atr[seg])) if cut > 4 else 0.0
    med_c = float(np.median(c[seg])) if cut > 4 else 1.0
    floor = 2.0 * med_atr / max(med_c, 1e-12)
    return max(floor, 1e-6)


def run_cell(symbol: str, tf: str, target: int = TARGET_DECISIONS,
             modules: tuple[str, ...] = ("shipped",)) -> dict:
    t_cell = time.time()
    tf_minutes = TF_MINUTES[tf]
    tape = load_execution_tape(symbol)
    info = validate_tape(tape)
    t, o, h, l, c, v = (tape.t, tape.o, tape.h, tape.l, tape.c, tape.v)
    tb = tape.tb if tape.tb is not None else v
    n = len(tape)
    bar_minutes = tape.bar_minutes
    cut, _ = split_indices(n)

    atr14 = atr_series(h, l, c, 14)                    # wick/vol level
    lane_bars = max(2, int(round(tf_minutes / bar_minutes)))
    atr = atr_series(h, l, c, lane_bars)               # lane-scaled stop ATR
    atr_pct = atr / np.maximum(c, 1e-12)
    pctl = atr_percentile_series(atr, window=5000, coarse=100)
    ema = expanding_mean(atr)
    vol_scale = np.nan_to_num(
        np.clip(atr14 / np.maximum(ema, 1e-12), 0.5, 3.0), nan=1.0)
    noise_floor = noise_floor_from_is(c, cut, atr14)
    seg = segment_ids(t, bar_minutes)
    # exclusive segment end per bar
    seg_end = np.empty(n, dtype=np.int64)
    bounds = []
    ends = np.flatnonzero(np.diff(seg)) + 1
    prev = 0
    for e in list(ends) + [n]:
        bounds.append((prev, int(e)))
        prev = int(e)
    for s0, s1 in bounds:
        seg_end[s0:s1] = s1

    spacing = max(1, int(math.floor(8.0 * tf_minutes / bar_minutes)))
    decisions = fixed_decisions(n, spacing, WARMUP_BARS, target)

    # cross-asset reference series (light views: t/c/v only)
    from .tape import load_light
    others_tapes = {}
    for s2 in SYMBOLS:
        if s2 == symbol:
            continue
        try:
            others_tapes[s2] = load_light(s2)
        except FileNotFoundError:
            pass

    from app.history import HistoryStore
    hist = HistoryStore()
    from app.emotion import EmotionSystem
    emotions = EmotionSystem()
    emotions.initialize()
    from app.physics import PhysicsSystem, _NON_DIRECTIONAL
    physics = PhysicsSystem()          # fresh: default alphas, no disk state

    do_shipped = "shipped" in modules
    do_est = "estimators" in modules
    est: dict[str, np.ndarray] | None = None
    if do_est:
        from .estimators import build_series
        ref_close = None
        if symbol == "BTC":
            ref_close = c
        elif "BTC" in others_tapes:
            btc = others_tapes["BTC"]
            idx = np.clip(np.searchsorted(btc.t, t, side="right") - 1, 0,
                          btc.c.size - 1)
            ref_close = btc.c[idx]
        est = build_series(tape, tf_minutes, frac_d=0.5, ref_close=ref_close)

    cfg = TFConfig(tf=tf, tf_minutes=tf_minutes, atr_mult=ABLATION_ATR_MULT,
                   noise_floor_pct=noise_floor, cap_mult=ABLATION_CAP_MULT,
                   warmup_bars=WARMUP_BARS)

    # ---- per-formula accumulators ------------------------------------
    keys: list[str] = []
    module_of: dict[str, str] = {}
    values: dict[str, list[float]] = {}
    dirs: dict[str, list[int]] = {}
    is_flags: list[bool] = []

    def put(key: str, module: str, val: float, d: int):
        if key not in values:
            keys.append(key)
            module_of[key] = module
            values[key] = []
            dirs[key] = []
        values[key].append(float(val))
        dirs[key].append(int(d))

    prev_cerc: float | None = None
    last_pres: dict[str, float] = {}
    W = max(int(tf_minutes), 30)      # live engine window (minutes as samples)
    for j, d in enumerate(decisions):
        d = int(d)
        if do_shipped:
            ctx = build_ctx(symbol, tf, tape, d, W=W, hist=hist,
                            others_tapes=others_tapes)
            raws = math_values(ctx)                 # compute_all(record=True)
        else:
            ctx, raws = None, {}
        # ---- Upgraded causal estimators (Step 1B candidates) -----------
        if est is not None:
            for name in EST_DIR_RULES:
                val = float(est[name][d])
                if not np.isfinite(val):
                    val = 0.0
                dd = EST_DIR_RULES[name](val)
                put(f"EST:{name}", "est", val, dd)
        if not do_shipped:
            is_flags.append(d < cut)
            if (j + 1) % 1000 == 0:
                print(f"    [{symbol} {tf}] {j+1}/{len(decisions)} "
                      f"({time.time()-t_cell:.0f}s)", flush=True)
            continue
        for fid, val in raws.items():
            if fid in MATH_EXCLUDED:
                continue
            if fid not in MATH_DIRECTIONAL:
                continue
            dd = 1 if val > 0 else (-1 if val < 0 else 1)   # forced tie +1
            put(f"MATH:F{fid}", "math", val, dd)
        # ---- Emotion ---------------------------------------------------
        mc = list(c[max(0, d - 600):d + 1])
        market = {
            "closes": mc,
            "volumes": list(v[max(0, d - 600):d + 1]),
            "times": list(t[max(0, d - 600):d + 1]),
            "live": float(c[d]),
            "ohlc": {"highs": list(h[max(0, d - 600):d + 1]),
                     "lows": list(l[max(0, d - 600):d + 1])},
        }
        st = emotions.compute(ctx, market, {"hormones_avg": {}}, {},
                              prev_cerc)
        prev_cerc = float(st.get("cerc") or 0.0)
        emos = st.get("emotions") or {}
        edirs = st.get("directions") or {}
        for eid in EMOTION_CHANNELS:
            if eid not in emos:
                continue
            val = float(emos[eid])
            neutral = NEUTRAL[eid]
            dev = val - neutral
            lean = int(edirs.get(eid) or 0)
            if lean == 0:
                lean = 1 if dev > 0 else (-1 if dev < 0 else 1)
            dd = 1 if dev * lean > 0 else (-1 if dev * lean < 0 else 1)
            put(f"EMO:E{eid}", "emotion", val, dd)
        # ---- Hedge -----------------------------------------------------
        hv = hedge_values(ctx)
        for k2, val in hv.items():
            dd = 1 if val > 0 else (-1 if val < 0 else 1)
            put(f"HEDGE:{k2}", "hedge", val, dd)
        tv = tracer_value(tape, others_tapes, d)
        if tv is not None:
            dd = 1 if tv > 0 else (-1 if tv < 0 else 1)
            put("HEDGE:TRACER", "hedge", tv, dd)
        # ---- Physics (GRC cadence: every PHYS_CADENCE-th decision,
        #      forward-filled — exactly how the live engine refreshes it) -
        if j % PHYS_CADENCE == 0:
            cci_ref = (float(np.mean([val for val in raws.values()]))
                       if raws else 0.0)
            long_closes = {symbol: list(c[max(0, d - 1440):d + 1])}
            for s2, ot in others_tapes.items():
                idx = int(np.searchsorted(ot.t, t[d], side="right")) - 1
                if idx >= 1440:
                    long_closes[s2] = list(ot.c[max(0, idx - 1440):idx + 1])
            try:
                pres = collect_physics(
                    physics, symbol, tf, ctx,
                    atr=float(atr[d]) if np.isfinite(atr[d]) else 1.0,
                    raws=raws, cci_ref=cci_ref,
                    long_closes=long_closes, hist=hist)
            except Exception as exc:
                print(f"    physics failed at decision {d}: {exc!r}",
                      flush=True)
                pres = last_pres
            last_pres = pres
        else:
            pres = last_pres
        for k2, val in pres.items():
            if k2.startswith("P"):
                pid = int(k2[1:])
                if pid in _NON_DIRECTIONAL:
                    adj = 2.0 * val - 1.0
                else:
                    adj = val
            else:
                adj = val
            dd = 1 if adj > 0 else (-1 if adj < 0 else 1)
            put(f"PHYS:{k2}", "physics", val, dd)
        is_flags.append(d < cut)
        if (j + 1) % 500 == 0:
            print(f"    [{symbol} {tf}] {j+1}/{len(decisions)} "
                  f"({time.time()-t_cell:.0f}s)", flush=True)

    # ---- settle every formula's forced direction ----------------------
    results: dict[str, FormulaResult] = {}
    n_dec = len(decisions)
    for key in keys:
        res = FormulaResult(key=key, module=module_of[key])
        nets_is: list[float] = []
        nets_oos: list[float] = []
        dlist = dirs[key]
        for jj, d in enumerate(decisions):
            d = int(d)
            side = dlist[jj]
            try:
                tr = execute_trade(
                    t, o, h, l, c, d, side,
                    asset=symbol, tf=tf, tf_minutes=tf_minutes,
                    bar_minutes=bar_minutes, atr_pct=atr_pct,
                    atr_pctile=pctl, vol_scale=vol_scale,
                    rr=ABLATION_RR, cfg=cfg, seg_end=int(seg_end[d]),
                )
            except AssertionError:
                continue
            (nets_is if is_flags[jj] else nets_oos).append(tr.margin_net)
        wr, ev, pf, tt, nn = _metrics(nets_is)
        res.is_wr, res.is_ev, res.is_pf, res.is_t, res.is_n = wr, ev, pf, tt, nn
        wr, ev, pf, tt, nn = _metrics(nets_oos)
        res.oos_wr, res.oos_ev, res.oos_pf, res.oos_t, res.oos_n = (
            wr, ev, pf, tt, nn)
        res.dirs = dlist
        res.silent = all(abs(x) < 1e-12 for x in values[key])
        results[key] = res

    return {
        "asset": symbol, "tf": tf, "bars": n, "cut": int(cut),
        "decisions": int(n_dec), "is_decisions": int(sum(is_flags)),
        "oos_decisions": int(n_dec - sum(is_flags)),
        "noise_floor_pct": noise_floor, "spacing_bars": spacing,
        "bar_minutes": bar_minutes, "tf_minutes": tf_minutes,
        "elapsed_s": round(time.time() - t_cell, 1),
        "formulas": {
            k: {
                "module": r.module, "silent": r.silent,
                "is": {"wr": round(r.is_wr, 4), "ev": round(r.is_ev, 5),
                       "pf": round(r.is_pf, 4) if math.isfinite(r.is_pf) else None,
                       "t": round(r.is_t, 3), "n": r.is_n},
                "oos": {"wr": round(r.oos_wr, 4), "ev": round(r.oos_ev, 5),
                        "pf": round(r.oos_pf, 4) if math.isfinite(r.oos_pf) else None,
                        "t": round(r.oos_t, 3), "n": r.oos_n},
            } for k, r in results.items()
        },
        "_dirs": {k: r.dirs for k, r in results.items()},
        "_is": is_flags,
    }


def collinearity(cells: list[dict]) -> list[dict]:
    """Mean |phi| correlation of traded directions across cells."""
    keys = sorted({k for cell in cells for k in cell["_dirs"]})
    # pool direction vectors per key (concatenate across cells)
    vec = {k: np.concatenate([np.asarray(cell["_dirs"][k], dtype=float)
                              for cell in cells if k in cell["_dirs"]])
           for k in keys}
    pairs = []
    for i, a in enumerate(keys):
        xa = vec[a]
        ma, sa = xa.mean(), xa.std()
        if sa < 1e-12:
            continue
        for b in keys[i + 1:]:
            xb = vec[b]
            if xb.size != xa.size:
                continue
            mb, sb = xb.mean(), xb.std()
            if sb < 1e-12:
                continue
            r = float(((xa - ma) * (xb - mb)).mean() / (sa * sb))
            if abs(r) >= 0.70:
                pairs.append({"a": a, "b": b, "corr": round(r, 3)})
    pairs.sort(key=lambda p: -abs(p["corr"]))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", nargs="*", default=list(SYMBOLS))
    ap.add_argument("--tfs", nargs="*", default=list(AUDIT_TFS))
    ap.add_argument("--target", type=int, default=TARGET_DECISIONS)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(__file__), "results", "ablation.json"))
    ap.add_argument("--cells", default="",
                    help="comma list of asset:tf to (re)run; empty = all")
    ap.add_argument("--estimators", action="store_true",
                    help="ablate only the upgraded causal estimators "
                         "(Step 1B replacement candidates)")
    args = ap.parse_args()
    modules = ("estimators",) if args.estimators else ("shipped",)
    if args.estimators and args.out == os.path.join(
            os.path.dirname(__file__), "results", "ablation.json"):
        args.out = os.path.join(os.path.dirname(__file__), "results",
                                "estimators.json")

    todo = []
    for a in args.assets:
        for tf in args.tfs:
            todo.append((a, tf))
    if args.cells:
        want = {tuple(x.split(":")) for x in args.cells.split(",") if x}
        todo = [x for x in todo if x in want]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cache_path = args.out + ".cells.jsonl"
    done: dict[tuple, dict] = {}
    if os.path.exists(cache_path):
        with open(cache_path) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    done[(rec["asset"], rec["tf"])] = rec
                except Exception:
                    pass

    for asset, tf in todo:
        if (asset, tf) in done:
            print(f"skip {asset}:{tf} (cached)", flush=True)
            continue
        print(f"=== {asset} {tf} ===", flush=True)
        cell = run_cell(asset, tf, target=args.target, modules=modules)
        with open(cache_path, "a") as fh:
            fh.write(json.dumps(cell) + "\n")
        done[(asset, tf)] = cell
        print(f"  done in {cell['elapsed_s']}s, "
              f"{len(cell['formulas'])} formulas", flush=True)

    cells = list(done.values())
    # ---- pooled table -------------------------------------------------
    pooled: dict[str, dict] = {}
    for cell in cells:
        for key, f in cell["formulas"].items():
            p = pooled.setdefault(key, {"module": f["module"],
                                        "is_n": 0, "oos_n": 0,
                                        "is_ev_sum": 0.0, "oos_ev_sum": 0.0,
                                        "cells_pos_oos": 0, "cells": 0,
                                        "silent": f["silent"]})
            p["is_n"] += f["is"]["n"]
            p["oos_n"] += f["oos"]["n"]
            p["is_ev_sum"] += f["is"]["ev"] * f["is"]["n"]
            p["oos_ev_sum"] += f["oos"]["ev"] * f["oos"]["n"]
            p["cells"] += 1
            if f["oos"]["ev"] > 0:
                p["cells_pos_oos"] += 1
    for key, p in pooled.items():
        p["is_ev"] = round(p["is_ev_sum"] / p["is_n"], 5) if p["is_n"] else 0.0
        p["oos_ev"] = round(p["oos_ev_sum"] / p["oos_n"], 5) if p["oos_n"] else 0.0
        del p["is_ev_sum"], p["oos_ev_sum"]

    dup = collinearity(cells)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC",
                                      time.gmtime()),
        "protocol": {
            "rr": ABLATION_RR, "cap_mult": ABLATION_CAP_MULT,
            "atr_mult": ABLATION_ATR_MULT,
            "atr_window": "lane-scaled (tf_duration in bars)",
            "warmup_bars": WARMUP_BARS, "target_decisions": args.target,
            "split": "70% IS / 30% OOS chronological per asset",
            "fill": "entry Open[t+1], pessimistic SL-first intrabar, "
                    "round-trip venue friction + vol-scaled slippage",
        },
        "excluded_math": {str(k): v for k, v in MATH_EXCLUDED.items()},
        "excluded_est": dict(EST_EXCLUDED),
        "pooled": pooled,
        "collinear_pairs": dup,
        # per-cell records (incl. every formula's raw rows) live in
        # args.out + ".cells.jsonl" — the canonical store this script
        # appends to; repeating them here duplicated ~36k lines
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {args.out}", flush=True)

    # ---- console summary ---------------------------------------------
    print(f"\n{'formula':16s} {'mod':8s} {'IS ev':>9s} {'OOS ev':>9s} "
          f"{'OOS n':>6s} {'pos cells':>9s} verdict")
    for key in sorted(pooled):
        p = pooled[key]
        verdict = "KEEP" if (p["oos_ev"] > 0 and not p["silent"]) else (
            "SILENT" if p["silent"] else "PURGE")
        print(f"{key:16s} {p['module']:8s} {p['is_ev']:+9.4f} "
              f"{p['oos_ev']:+9.4f} {p['oos_n']:6d} "
              f"{p['cells_pos_oos']:3d}/{p['cells']:3d} {verdict}")
    if dup:
        print(f"\ncollinear pairs (|r|>=0.70): {len(dup)}")
        for d in dup[:20]:
            print(f"  {d['a']} ~ {d['b']}  r={d['corr']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
