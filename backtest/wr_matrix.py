"""REAL per-asset x per-TF x per-payoff WIN-RATE MATRIX of the app's side
logic — and the maximum win rate each declared resolution chain can reach.

THE QUESTION (user, 2026-11-29): "test on real backtest for each asset and
get maximum win rate possible for 1:1 and above 1:1 and 2:1 for each tf".

WHAT IS MEASURED
  - Data: Binance Vision 1h klines mirrored on GitHub
    (KevinSherry2016/Crypto, marketData/unzipped) — real market tape,
    2024-01 -> 2026-10, all five tracked assets.
  - One walk of the app's own PredictionEngine.compute_asset per asset
    (the exact code that issues live calls) captures, at every decision
    point, the INDEPENDENT vote of every evidence tier: fused score and
    its noise floor, the edge model, the formula lean, the forward-bucket
    record, the impulse state, the brain consensus, the trend sign, and
    the locked/previous side. Barriers (measured q80-MAE stop) and both
    side settlement paths are captured with them.
  - Declared resolution chains — each a strict TOTAL ORDER over the
    tiers, i.e. contradiction-free by construction (the first tier with
    a vote decides; lower tiers never re-flip) — are replayed offline on
    the identical evidence and settled at payoffs R in {1:1, 1.5:1, 2:1}.

SETTLEMENT (the app's ledger rules)
  - TP/SL first touch inside the window; a same-bar double touch is an
    SL (the app marks these ambiguous, never guessed); if neither
    barrier is touched, the window settles on strict sign at its close
    (tie = loss). Friction is charged on the bps column.
  - win-rate columns are barrier wins / n at payoff R (a TP win pays R,
    an SL loss pays -1; the bps column carries the honest EV).

UNITS (the same caveat every kline backtest carries)
  - The tape is HOURLY; the app's tape is 1-minute. The TF logic
    (window lengths in bars, formulas, fusion) is identical and the
    window is the TF's own bar count (tf1 = 40 bars, ..., tf5 = 360),
    so this measures the app's bar-scale dynamics with 1h bars standing
    in for 1m bars. Microstructure effects of the true 1m tape are not
    representable from klines and this file does not pretend otherwise.

TRAIN / TEST
  - Chains are selected per (asset, tf) on the FIRST 60 % of decision
    points and the reported win rates come from the LAST 40 % — the
    table is out-of-sample for the CHOICE. An in-sample-oracle column
    (best chain ever, on test) is printed separately and labelled.

Usage:
  .venv/bin/python -m backtest.wr_matrix --data-root /tmp/crypto
Writes backtest/results/wr_matrix.json + wr_matrix.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable

from .data import Bar, ROUND_TRIP_BPS
from .per_tf_real import load_bars

SYMS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
        "SOL": "SOLUSDT", "PAXG": "PAXGUSDT"}
# TF window in BARS — the app's own window length (config.TIMEFRAMES
# minutes read as bars, exactly as the live engine's tape relationship).
TF_W = {"tf1": 40, "tf2": 60, "tf3": 130, "tf4": 247, "tf5": 360}
RATIOS = (1.0, 1.5, 2.0)
KEEP_BARS = 4200          # context + evaluation tape
EVAL_BARS = 2600          # decision points live in this tail
STEP = 22                 # one decision every 22 bars
TRAIN_FRAC = 0.6


# ───────────────────────────── settlement ──────────────────────────────
def settle(entry: float, side: int, sl_dist: float, R: float,
           path: list[Bar]) -> tuple[int, float]:
    """First-touch TP/SL over ``path``; returns (win, bps_net_gross).

    SL wins same-bar ties (the app's rule). Neither barrier touched by
    the window close -> strict sign at close, tie = loss.
    """
    tp_dist = R * sl_dist
    for fb in path:
        if side > 0:
            hit_sl = fb.l <= entry - sl_dist
            hit_tp = fb.h >= entry + tp_dist
        else:
            hit_sl = fb.h >= entry + sl_dist
            hit_tp = fb.l <= entry - tp_dist
        if hit_sl:
            return 0, -1e4 * sl_dist / entry
        if hit_tp:
            return 1, 1e4 * tp_dist / entry
    close = path[-1].c if path else entry
    move = side * (close / entry - 1.0) if entry else 0.0
    return (1 if move > 0 else 0), move * 1e4


# ─────────────────────────── chain replay ──────────────────────────────
# Each chain is a strict total order over tiers. A tier returns the side
# it votes for, or 0 when it holds no evidence. The first non-zero vote
# decides — no later tier may re-flip it (that IS the contradiction
# cleanup: chains are total orders, the current code was not).
Chain = Callable[[dict], tuple[int, str]]


def _tier_score(e: dict) -> int:
    return 1 if e["score"] > 0 else -1 if e["score"] < 0 else 0


def _session_tier(e: dict) -> int:
    """PART-1 SESSION WEIGHTS: UTC 07:00-16:00 (London/NY opens) votes
    momentum — score beyond its gate, else the settled forward record,
    else the brain. Outside that window (Asia chop) the tier votes the
    fade of the chase. Declared, then selected on train like every other
    variant — never forced into a cell."""
    h = time.gmtime(int(e.get("t") or 0)).tm_hour
    if 7 <= h < 16:
        if abs(e["score"]) >= e["gate"]:
            return _tier_score(e)
        if abs(e["fwd_edge"]) >= e.get("fwd_thr", 0.05):
            return e["fwd_side"]
        return e["brain_side"] if e["brain_str"] >= 0.25 else 0
    return -e["trend_sign"] if e["trend_sign"] else 0


def _trap_tier(e: dict) -> int:
    """PART-1 ANTI-TRAP FADE: on a chop tape (regime/fluctuating or ER
    below 0.05) a chasing trend sign is the trap — fade it; on a clear
    tape the tier holds (0) and momentum tiers decide."""
    tr = e.get("tape_regime") or {}
    regime = str(tr.get("regime") or "")
    er = float(tr.get("er") or 0.0)
    if regime in ("fluctuating", "chop", "MEAN_REVERTING_RANGE") or er < 0.05:
        return -e["trend_sign"] if e["trend_sign"] else 0
    return 0


def _chain_from(order: list[str]) -> Chain:
    tiers: dict[str, Callable[[dict], int]] = {
        # fused score beyond its measured noise floor
        "score": lambda e: (_tier_score(e)
                            if abs(e["score"]) >= e["gate"] else 0),
        # walk-forward-validated edge model (p >= 0.5 is a side)
        "edge": lambda e: e["edge_side"],
        # settled forward-bucket record (MIN_N_USE-gated)
        "forward": lambda e: (e["fwd_side"]
                              if abs(e["fwd_edge"]) >= e["fwd_thr"] else 0),
        # measured impulse regime state
        "impulse": lambda e: (e["imp_side"]
                              if e["imp_conf"] >= e["imp_thr"] else 0),
        # the 4-brain consensus
        "brain": lambda e: (e["brain_side"]
                            if e["brain_str"] >= 0.25 else 0),
        # window-formula lean (non-directional components excluded)
        "lean": lambda e: e["lean_side"],
        # the measured fade of the chase (56.2 % vs 46.0 %)
        "trend_fade": lambda e: -e["trend_sign"],
        # PART-1: session-conditioned momentum/fade vote
        "session": _session_tier,
        # PART-1: BTC's own most recent certified side (lead-lag; the
        # timeline is injected per row by evaluate())
        "btc_lead": lambda e: int(e.get("btc_lead") or 0),
        # PART-1: anti-trap fade, only on a measured chop tape
        "trap": _trap_tier,
        # window continuity
        "prev": lambda e: e["prev_side"],
        # the tape's own last bar — UNINFORMATIVE, labelled
        "last": lambda e: e["last_side"],
    }

    def chain(e: dict) -> tuple[int, str]:
        for name in order:
            s = tiers[name](e)
            if s in (1, -1):
                return s, name
        return 1, "forced"

    return chain


CHAINS: dict[str, Chain] = {
    # what the code effectively does TODAY: the _direction_ladder
    # overwrites the inline chain, and its order is
    # meta -> edge -> score -> lean -> forward -> brain -> prev -> BUY
    "current": _chain_from(
        ["edge", "score", "lean", "forward", "brain", "prev", "last"]),
    # rescue-first: measured states before tables before fades
    "rescue_first": _chain_from(
        ["score", "impulse", "forward", "brain", "trend_fade", "prev", "last"]),
    # settled record first among the weak-side tiers
    "record_first": _chain_from(
        ["score", "edge", "forward", "impulse", "brain", "trend_fade",
         "prev", "last"]),
    # edge model first, then states, then record
    "edge_first": _chain_from(
        ["edge", "score", "impulse", "forward", "brain", "trend_fade",
         "prev", "last"]),
    # fade the chase before the state tiers (aggressive fade)
    "fade_first": _chain_from(
        ["score", "trend_fade", "impulse", "forward", "brain", "prev", "last"]),
    # lean with the score family (formulas agree -> stronger)
    "lean_up": _chain_from(
        ["score", "lean", "impulse", "forward", "brain", "trend_fade",
         "prev", "last"]),
    # PART-1 tuning knobs (declared, selected on train like the rest):
    # session weights — London/NY momentum vs Asia-chop fade
    "session_weights": _chain_from(
        ["score", "session", "forward", "brain", "trend_fade",
         "prev", "last"]),
    # BTC -> alt lead-lag: the leader's certified side before the locals
    "btc_lead": _chain_from(
        ["score", "btc_lead", "impulse", "forward", "brain", "trend_fade",
         "prev", "last"]),
    # anti-trap fade: the chase fades only on a measured chop tape
    "trap_fade": _chain_from(
        ["score", "trap", "lean", "forward", "brain", "prev", "last"]),
}
# threshold sub-variants (declared, not searched): the forward tier's
# edge bar and the impulse tier's confidence bar
THRESHOLDS = [
    {"fwd_thr": 0.05, "imp_thr": 0.15},
    {"fwd_thr": 0.10, "imp_thr": 0.15},
    {"fwd_thr": 0.10, "imp_thr": 0.30},
]


# ───────────────────────── evidence capture ────────────────────────────
def capture(data_root: str) -> list[dict]:
    """Walk the real tape once; record every tier's independent vote."""
    os.environ.setdefault("BACKTEST_TF", "1m")   # bars ARE app-bars
    from backtest.predictor import AppPredictor

    series = {}
    for sym, pair in SYMS.items():
        bars = load_bars(data_root, pair)[-KEEP_BARS:]
        series[sym] = bars
        print(f"{sym}: {len(bars)} bars "
              f"{time.strftime('%Y-%m-%d', time.gmtime(bars[0].t))} -> "
              f"{time.strftime('%Y-%m-%d', time.gmtime(bars[-1].t))}",
              flush=True)

    pred = AppPredictor()
    pred.boot()
    eng = pred.engine
    print("engine booted", flush=True)

    def set_state(sym2: str, bars2: list[Bar]) -> None:
        st = pred.feed.state(sym2)
        st.times = [b.t for b in bars2]
        st.opens = [b.o for b in bars2]
        st.highs = [b.h for b in bars2]
        st.lows = [b.l for b in bars2]
        st.closes = [b.c for b in bars2]
        st.volumes = [b.v for b in bars2]
        st.sources = ["backtest"] * len(bars2)
        st.live_price = bars2[-1].c
        st.live_open, st.live_high = bars2[-1].o, bars2[-1].h
        st.live_low = bars2[-1].l
        st.day_open = bars2[0].o

    rows: list[dict] = []
    from backtest.slice import DataSlice
    # incremental save so a killed run keeps its work
    cap_out = os.environ.get("WR_MATRIX_CAPTURE") or os.path.join(
        os.path.dirname(__file__), "results", "wr_matrix_capture.json")
    for sym, bars in series.items():
        ds = DataSlice(bars)
        t = len(bars) - EVAL_BARS
        npts = 0
        t0 = time.time()
        while t + max(TF_W.values()) + 1 < len(bars):
            for s2, b2 in series.items():
                set_state(s2, b2[:t + 1])
            pack = pred.pack(ds.at(t), sym)
            entry = bars[t].c
            closes = [b.c for b in bars[:t + 1]]
            for tf, W in TF_W.items():
                res = pack.get(tf) or {}
                if t + W + 1 >= len(bars):
                    continue
                path = bars[t + 1:t + W + 1]
                # every tier's independent vote, from the engine's own
                # evidence — nothing invented here
                score = float(res.get("cci_adjusted") or 0.0)
                gate = float((res.get("ladder") or {}).get("noise_floor")
                             or res.get("noise_floor_s") or 0.02)
                comps = ((res.get("breakdown") or {}).get("components")
                         or [])
                raws_l = {}
                for c in comps:
                    try:
                        raws_l[int(c.get("id"))] = float(c.get("value") or 0.0)
                    except (TypeError, ValueError):
                        continue
                lean = 0.0
                try:
                    _w_l = eng.cci.get_weights(sym, tf) or {}
                except Exception:
                    _w_l = {}
                for fid, v in raws_l.items():
                    if fid in (20, 97, 98, 99, 100, 101):
                        continue  # non-directional subsystems
                    try:
                        lean += float(_w_l.get(fid, 0.0)) * float(v)
                    except (TypeError, ValueError):
                        continue
                fwd_side, fwd_edge, fwd_n = 0, 0.0, 0
                try:
                    from app.engine import _forward_pick
                    fw = _forward_pick(eng, sym, tf, raws_l)
                    fwd_side = int(fw.get("side") or 0)
                    fwd_edge = float(fw.get("edge") or 0.0)
                    fwd_n = int(fw.get("n") or 0)
                except Exception:
                    pass
                # SILENT-TIER FIX (2026-11-29): the v2 capture recorded
                # imp_side=0 in ALL 2,550 rows and trend_sign=0 in all —
                # the payload keys this read were absent/raising and the
                # excepts swallowed it. Ask the engine directly.
                imp = res.get("impulse_state") or res.get("regime") or {}
                if not imp.get("state"):
                    try:
                        imp = eng.current_market_regime(sym) or {}
                    except Exception:
                        imp = {}
                imp_state = str(imp.get("state") or "")
                imp_side = (1 if imp_state.endswith("BULL")
                            else -1 if imp_state.endswith("BEAR") else 0)
                imp_conf = float(imp.get("confidence") or 0.0)
                brain_side, brain_str = 0, 0.0
                try:
                    _brr = res.get("brain") or {}
                    brain_side = int(_brr.get("polarity") or 0)
                    brain_str = float(_brr.get("strength") or 0.0)
                except Exception:
                    pass
                edge_side = 0
                try:
                    from app import edge_model as _em
                    if _em.available():
                        _st = pred.feed.state(sym)
                        _pe = _em.predict(list(_st.closes),
                                          list(_st.highs or _st.closes),
                                          list(_st.lows or _st.closes),
                                          list(_st.volumes or _st.closes),
                                          list(_st.times or _st.closes))
                        if _pe:
                            edge_side = int(_pe.get("side") or 0)
                except Exception:
                    pass
                trend_sign = 0
                try:
                    from app.trend_gate import trend as _tg
                    _tv = _tg(sym, tf)
                    trend_sign = int(_tv if isinstance(_tv, (int, float))
                                     else 0)
                except Exception:
                    pass
                prev_side = int(res.get("locked_direction") or 0)
                last_side = (1 if closes[-1] >= closes[-2] else -1) \
                    if len(closes) >= 2 else 1
                # measured stop for BOTH sides (q80-MAE risk block)
                from app.moves_risk import risk_block
                sl_d = {}
                for s_ in (1, -1):
                    blk = risk_block(entry, s_, W,
                                     float(res.get("confidence") or 0.0),
                                     closes,
                                     [b.h for b in bars[:t + 1]],
                                     [b.l for b in bars[:t + 1]],
                                     atr=float(res.get("atr") or 0.0),
                                     bar_minutes=1.0)
                    if blk.get("sl") is not None:
                        sl_d[s_] = abs(entry - float(blk["sl"]))
                rows.append({
                    "sym": sym, "tf": tf, "t": bars[t].t, "entry": entry,
                    "score": score, "gate": gate,
                    "lean_side": (1 if lean > 1e-6 else -1 if lean < -1e-6
                                  else 0),
                    "edge_side": edge_side,
                    "fwd_side": fwd_side, "fwd_edge": fwd_edge,
                    "fwd_n": fwd_n,
                    "imp_side": imp_side, "imp_conf": imp_conf,
                    "brain_side": brain_side, "brain_str": brain_str,
                    "trend_sign": trend_sign,
                    "tape_regime": res.get("tape_regime") or {},
                    "prev_side": prev_side, "last_side": last_side,
                    "conf": float(res.get("confidence") or 0.0),
                    "sl_d": {str(k): v for k, v in sl_d.items()},
                    "path": [[b.h, b.l, b.c] for b in path],
                })
            npts += 1
            t += STEP
            if npts % 12 == 0:
                with open(cap_out, "w") as fh:
                    json.dump(rows, fh)
        with open(cap_out, "w") as fh:
            json.dump(rows, fh)
        print(f"{sym}: {npts} decision points in "
              f"{round(time.time() - t0, 1)}s", flush=True)
    return rows


# ──────────────────────────── evaluation ───────────────────────────────
# The wider payoff ladder the per-cell R:R tuner searches (Part-1
# spec: cell R:R 1:1 - 4:1); the table still REPORTS 1:1 / 1.5:1 / 2:1.
TUNE_R = (1.0, 1.5, 2.0, 3.0, 4.0)


def _max_losing_streak(seq: list[dict]) -> int:
    """Longest consecutive loss run in settlement order (t ascending)."""
    best = cur = 0
    for s in seq:
        if s["win"]:
            cur = 0
        else:
            cur += 1
            best = max(best, cur)
    return best


def _profit_factor(seq: list[dict]) -> float | None:
    """Gross won bps / gross lost bps on the settled test slice."""
    w = sum(s["bps"] for s in seq if s["win"] and s["bps"] > 0)
    l = -sum(s["bps"] for s in seq if not s["win"] and s["bps"] < 0)
    if l <= 0:
        return None if w <= 0 else 999.0
    return round(w / l, 2)


def evaluate(rows: list[dict]) -> dict:
    """Walk-forward per (asset, tf): chains + thresholds + cell R:R are
    chosen on the FIRST 60 % of the cell's decision points; every number
    in the table comes from the LAST 40 % (out-of-sample for the choice).

    Abstention is OFF by construction — every chain ends in a `forced`
    tier, so a cell can never skip a slot; `abst` counts the only skips
    that exist (a row with no measured stop for the chosen side).
    """
    out: dict = {"meta": {
        "ratios": list(RATIOS), "tune_r": list(TUNE_R),
        "train_frac": TRAIN_FRAC,
        "abstention": "OFF — non-abstaining (forced tier decides; "
                      "0 skips by construction)",
        "decision_points": len(rows),
        "settlement": ("first-touch TP/SL, SL wins same-bar ties, "
                       "unresolved settles on sign at window close "
                       "(tie = loss); friction charged on bps"),
        "units": ("1h klines standing in for the app's 1m tape; window = "
                  "TF bar count; formulas/fusion identical"),
        "chains": list(CHAINS), "thresholds": THRESHOLDS,
        "tuning": ("per-cell R:R over 1:1-4:1, session weights "
                   "(UTC 07-16 momentum / Asia-chop fade), BTC->alt "
                   "lead-lag (score-tier leader, 48 h freshness), "
                   "anti-trap fades (chop-regime conditioned) — all "
                   "declared variants, selected on train only"),
    }, "cells": {}, "matrix": {}}

    # BTC -> alt lead-lag timeline: the leader's score-tier vote per
    # capture row, injected into every row as `btc_lead` (alt cells only).
    btc_tl: list[tuple[float, int]] = []
    for r in sorted((x for x in rows if x["sym"] == "BTC"),
                    key=lambda x: x["t"]):
        g = float(r.get("gate") or 0.02)
        s = 1 if r["score"] > g else (-1 if r["score"] < -g else 0)
        btc_tl.append((float(r["t"]), s))

    def _lead(t: float) -> int:
        lo, hi = 0, len(btc_tl)
        while lo < hi:
            mid = (lo + hi) // 2
            if btc_tl[mid][0] <= t:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return 0
        tt, s = btc_tl[lo - 1]
        return s if (t - tt) <= 48 * 3600 else 0

    by_cell: dict[tuple, list] = {}
    for r in rows:
        by_cell.setdefault((r["sym"], r["tf"]), []).append(r)

    for (sym, tf), cell in sorted(by_cell.items()):
        cell.sort(key=lambda r: r["t"])
        for r in cell:
            r["btc_lead"] = 0 if sym == "BTC" else _lead(float(r["t"]))
        n = len(cell)
        cut = int(n * TRAIN_FRAC)
        key = f"{sym}|{tf}"
        entry_out = {"n": n, "train_n": cut, "variants": {},
                     "chosen": {}, "abst": 0}
        scores: dict[str, dict] = {}
        skipped = 0
        for cname, chain in CHAINS.items():
            for th in THRESHOLDS:
                vkey = f"{cname}@f{th['fwd_thr']:.2f}/i{th['imp_thr']:.2f}"
                agg = {R: {"tr_win": 0, "tr_n": 0, "te_win": 0, "te_n": 0,
                           "tr_bps": 0.0, "te_bps": 0.0,
                           "tr_seq": [], "te_seq": []}
                       for R in TUNE_R}
                for i, r in enumerate(cell):
                    e = dict(r)
                    e["fwd_thr"] = th["fwd_thr"]
                    e["imp_thr"] = th["imp_thr"]
                    side, tier = chain(e)
                    sl_dist = float(r["sl_d"].get(str(side)) or 0.0)
                    if sl_dist <= 0:
                        skipped += 1
                        continue
                    path = [Bar(t=0, o=r["entry"], h=p[0], l=p[1], c=p[2])
                            for p in r["path"]]
                    is_train = i < cut
                    risk_bps = 1e4 * sl_dist / r["entry"] if r["entry"] else 0.0
                    for R in TUNE_R:
                        win, bps = settle(r["entry"], side, sl_dist, R, path)
                        bps -= ROUND_TRIP_BPS[r["sym"]]  # full round trip
                        slot = "tr" if is_train else "te"
                        a = agg[R]
                        a[f"{slot}_win"] += win
                        a[f"{slot}_n"] += 1
                        a[f"{slot}_bps"] += bps
                        a[f"{slot}_seq"].append(
                            {"win": win, "bps": bps, "risk": risk_bps})
                scores[vkey] = agg
        # a slot with no measured stop for the chosen side is the ONLY
        # skip that exists; non-abstaining chains never hold a side back
        entry_out["abst"] = skipped // (len(CHAINS) * len(THRESHOLDS))
        # choose per reported payoff R the variant with the best TRAIN
        # barrier win rate (>= 20 train samples); report its TEST numbers
        for R in RATIOS:
            best_key, best_wr = None, -1.0
            for vkey, agg in scores.items():
                ntr = agg[R]["tr_n"]
                if ntr < 20:
                    continue
                wr = agg[R]["tr_win"] / ntr
                if wr > best_wr:
                    best_key, best_wr = vkey, wr
            oracle_key, oracle_wr = None, -1.0
            for vkey, agg in scores.items():
                nte = agg[R]["te_n"]
                if nte < 20:
                    continue
                wr = agg[R]["te_win"] / nte
                if wr > oracle_wr:
                    oracle_key, oracle_wr = vkey, wr
            cur = scores.get("current@f0.05/i0.15") \
                or scores.get(list(scores)[0])
            row = {
                "current_wr": (cur[R]["te_win"] / cur[R]["te_n"]
                               if cur[R]["te_n"] else None),
                "current_bps": (cur[R]["te_bps"] / cur[R]["te_n"]
                                if cur[R]["te_n"] else None),
                "chosen_variant": best_key,
                "chosen_train_wr": best_wr if best_key else None,
                "chosen_test_wr": (scores[best_key][R]["te_win"]
                                   / scores[best_key][R]["te_n"])
                if best_key and scores[best_key][R]["te_n"] else None,
                "chosen_test_bps": (scores[best_key][R]["te_bps"]
                                    / scores[best_key][R]["te_n"])
                if best_key and scores[best_key][R]["te_n"] else None,
                "oracle_variant": oracle_key,
                "oracle_test_wr": oracle_wr if oracle_key else None,
                "test_n": (scores[best_key][R]["te_n"]
                           if best_key else 0),
            }
            entry_out["chosen"][str(R)] = row
        # PART-1 CELL R:R TUNING — the canonical variant (the one the
        # 2:1 selection chose) searches R in 1:1..4:1 on TRAIN net bps;
        # PF, max losing streak and R/trade are reported on TEST at R*.
        canon = (entry_out["chosen"].get("2.0") or {}).get("chosen_variant")
        rstar_row = {"rstar": 2.0, "pf": None, "streak": 0,
                     "r_per_trade": None, "net_bps": None, "wr": None}
        if canon and canon in scores:
            best_R, best_net = 2.0, None
            for R in TUNE_R:
                a = scores[canon][R]
                if a["tr_n"] < 20:
                    continue
                net = a["tr_bps"] / a["tr_n"]
                if best_net is None or net > best_net:
                    best_R, best_net = R, net
            a = scores[canon][best_R]
            seq = a["te_seq"]
            nte = a["te_n"]
            rstar_row = {
                "rstar": best_R,
                "pf": _profit_factor(seq),
                "streak": _max_losing_streak(seq),
                "r_per_trade": (round(a["te_bps"] / max(1, nte)
                                      / (sum(s["risk"] for s in seq)
                                         / max(1, len(seq))), 3)
                                if seq and nte else None),
                "net_bps": (round(a["te_bps"] / nte, 1) if nte else None),
                "wr": (a["te_win"] / nte if nte else None),
                "variant": canon,
            }
        entry_out["rstar"] = rstar_row
        entry_out["variants"] = {
            vkey: {str(R): {"tr_wr": (a[R]["tr_win"] / a[R]["tr_n"]
                                      if a[R]["tr_n"] else None),
                            "te_wr": (a[R]["te_win"] / a[R]["te_n"]
                                      if a[R]["te_n"] else None),
                            "te_bps": (a[R]["te_bps"] / a[R]["te_n"]
                                       if a[R]["te_n"] else None),
                            "te_n": a[R]["te_n"]}
                   for R in RATIOS}
            for vkey, a in scores.items()}
        out["cells"][key] = entry_out

    # ── the 25-row matrix the gate asks for ──────────────────────────
    mrows = []
    for key in sorted(out["cells"]):
        c = out["cells"][key]
        sym, tf = key.split("|")
        r1 = c["chosen"].get("1.0") or {}
        r15 = c["chosen"].get("1.5") or {}
        r2 = c["chosen"].get("2.0") or {}
        rs = c.get("rstar") or {}
        mrows.append({
            "asset": sym, "tf": tf,
            "slots": r1.get("test_n") or r2.get("test_n") or 0,
            "abst": c.get("abst", 0),
            "wr1": r1.get("chosen_test_wr"),
            "wr15": r15.get("chosen_test_wr"),
            "wr2": r2.get("chosen_test_wr"),
            "net1": r1.get("chosen_test_bps"),
            "net15": r15.get("chosen_test_bps"),
            "net2": r2.get("chosen_test_bps"),
            "rstar": rs.get("rstar"),
            "net_rstar": rs.get("net_bps"),
            "r_per_trade": rs.get("r_per_trade"),
            "pf": rs.get("pf"),
            "streak": rs.get("streak"),
            "variant": rs.get("variant"),
        })
    assets = sorted({r["asset"] for r in mrows})
    tfs = [f"tf{i}" for i in range(1, 6)]

    def _avg(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    row_avgs = {}
    for a in assets:
        rs = [r for r in mrows if r["asset"] == a]
        row_avgs[a] = {"wr1": _avg([r["wr1"] for r in rs]),
                       "wr15": _avg([r["wr15"] for r in rs]),
                       "wr2": _avg([r["wr2"] for r in rs]),
                       "net1": _avg([r["net1"] for r in rs]),
                       "net15": _avg([r["net15"] for r in rs]),
                       "net2": _avg([r["net2"] for r in rs]),
                       "slots": sum(r["slots"] for r in rs),
                       "abst": sum(r["abst"] for r in rs)}
    col_avgs = {}
    for t in tfs:
        rs = [r for r in mrows if r["tf"] == t]
        col_avgs[t] = {"wr1": _avg([r["wr1"] for r in rs]),
                       "wr15": _avg([r["wr15"] for r in rs]),
                       "wr2": _avg([r["wr2"] for r in rs]),
                       "net1": _avg([r["net1"] for r in rs]),
                       "net15": _avg([r["net15"] for r in rs]),
                       "net2": _avg([r["net2"] for r in rs]),
                       "slots": sum(r["slots"] for r in rs),
                       "abst": sum(r["abst"] for r in rs)}
    # pooled ALL25 (equal per-cell n -> equals the mean, printed both ways)
    _tot_n = sum(r["slots"] for r in mrows) or 1
    all25 = {
        "wr1": _avg([r["wr1"] for r in mrows]),
        "wr15": _avg([r["wr15"] for r in mrows]),
        "wr2": _avg([r["wr2"] for r in mrows]),
        "net1": _avg([r["net1"] for r in mrows]),
        "net15": _avg([r["net15"] for r in mrows]),
        "net2": _avg([r["net2"] for r in mrows]),
        "slots": _tot_n,
        "abst": sum(r["abst"] for r in mrows),
    }
    out["matrix"] = {"rows": mrows, "row_avgs": row_avgs,
                     "col_avgs": col_avgs, "all25": all25,
                     "assets": assets, "tfs": tfs,
                     "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC",
                                                    time.gmtime())}
    return out


def write_report(out: dict, out_dir: str) -> None:
    js = os.path.join(out_dir, "wr_matrix.json")
    md = os.path.join(out_dir, "wr_matrix.md")
    m = out.get("matrix") or {}
    rows = m.get("rows") or []
    assets = m.get("assets") or []
    tfs = m.get("tfs") or [f"tf{i}" for i in range(1, 6)]
    row_avgs = m.get("row_avgs") or {}
    col_avgs = m.get("col_avgs") or {}
    all25 = m.get("all25") or {}

    def pct(x) -> str:
        return f"{x * 100:.1f}%" if x is not None else "—"

    def bp(x) -> str:
        return f"{x:+.1f}" if x is not None else "—"

    lines = [
        "# Win-rate matrix — 25-cell continuous, non-abstaining (Part 1)",
        "",
        "Walk-forward OOS per (asset, tf): chains, thresholds and the",
        "cell's own R:R (1:1–4:1) are chosen on the first 60 % of the",
        "cell's decision points; every number below is from the last",
        "40 %. **Abstention OFF** — the forced tier decides, so slots",
        "are never skipped (Abst = 0 by construction; it counts only",
        "rows with no measured stop for the chosen side). Fees = the",
        "asset's measured round-trip cost, charged on every bps column.",
        "",
        ("| Asset | TF | Slots | Abst | WR @1:1 | WR @1.5:1 | WR @2:1 "
         "| NetEV bp @1/1.5/2 | R* | NetEV bp @R* | R/trade | PF "
         "| MaxLosingStreak |"),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['asset']} | {r['tf']} | {r['slots']} | {r['abst']} "
            f"| {pct(r['wr1'])} | {pct(r['wr15'])} | {pct(r['wr2'])} "
            f"| {bp(r['net1'])} / {bp(r['net15'])} / {bp(r['net2'])} "
            f"| {r['rstar'] if r['rstar'] is not None else '—'}:1 "
            f"| {bp(r['net_rstar'])} | {r['r_per_trade'] if r['r_per_trade'] is not None else '—'} "
            f"| {r['pf'] if r['pf'] is not None else '—'} "
            f"| {r['streak']} |")
    lines += ["", "### Row averages (per asset)", "",
              ("| Asset | WR @1:1 | WR @1.5:1 | WR @2:1 "
               "| NetEV bp @1/1.5/2 | Slots | Abst |"),
              "|---|---|---|---|---|---|---|"]
    for a in assets:
        v = row_avgs.get(a) or {}
        lines.append(
            f"| {a} | {pct(v.get('wr1'))} | {pct(v.get('wr15'))} "
            f"| {pct(v.get('wr2'))} "
            f"| {bp(v.get('net1'))} / {bp(v.get('net15'))} / {bp(v.get('net2'))} "
            f"| {v.get('slots', 0)} | {v.get('abst', 0)} |")
    lines += ["", "### Column averages (per TF) + ALL25", "",
              ("| TF | WR @1:1 | WR @1.5:1 | WR @2:1 "
               "| NetEV bp @1/1.5/2 | Slots | Abst |"),
              "|---|---|---|---|---|---|---|"]
    for t in tfs:
        v = col_avgs.get(t) or {}
        lines.append(
            f"| {t} | {pct(v.get('wr1'))} | {pct(v.get('wr15'))} "
            f"| {pct(v.get('wr2'))} "
            f"| {bp(v.get('net1'))} / {bp(v.get('net15'))} / {bp(v.get('net2'))} "
            f"| {v.get('slots', 0)} | {v.get('abst', 0)} |")
    lines.append(
        f"| **ALL25** | {pct(all25.get('wr1'))} | {pct(all25.get('wr15'))} "
        f"| {pct(all25.get('wr2'))} "
        f"| {bp(all25.get('net1'))} / {bp(all25.get('net15'))} "
        f"/ {bp(all25.get('net2'))} "
        f"| {all25.get('slots', 0)} | {all25.get('abst', 0)} |")

    # ── heatmap tables (verbatim source for #cm-dash / #cm-hist) ────
    def _cell(rw, metric, fmt):
        v = rw.get(metric)
        return fmt(v) if v is not None else "—"

    lookup = {(r["asset"], r["tf"]): r for r in rows}
    lines += ["", "<a id=\"cm-dash\"></a>", "",
              "### #cm-dash — Dashboard heatmap (WR%)", "",
              "| Asset | " + " | ".join(tfs) + " | avg |",
              "|---|" + "---|" * (len(tfs) + 1)]
    for a in assets:
        cells = [_cell(lookup.get((a, t)) or {}, "wr1", pct) for t in tfs]
        lines.append(f"| {a} | " + " | ".join(cells)
                     + f" | {pct((row_avgs.get(a) or {}).get('wr1'))} |")
    lines.append("| avg | " + " | ".join(
        pct((col_avgs.get(t) or {}).get("wr1")) for t in tfs)
        + f" | {pct(all25.get('wr1'))} |")

    lines += ["", "<a id=\"cm-hist\"></a>", "",
              "### #cm-hist — History heatmaps (W/L · Net bp · Streak)", ""]
    for metric, fmt, title in (
            ("wr1", pct, "W/L (WR @1:1)"),
            ("net1", bp, "Net bp @1:1 after fees"),
            ("streak", lambda x: str(int(x)), "Max losing streak @R*")):
        lines += [f"**{title}**", "",
                  "| Asset | " + " | ".join(tfs) + " |",
                  "|---|" + "---|" * len(tfs)]
        for a in assets:
            cells = [_cell(lookup.get((a, t)) or {}, metric, fmt)
                     for t in tfs]
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += [
        (f"Generated {m.get('generated_at', '')} · settlement: first-touch "
         "TP/SL, SL wins same-bar ties, unresolved settles on strict sign "
         "at window close (tie = loss) · units: 1h klines standing in for "
         "the app's 1m tape (window = TF bar count)."),
        "",
        ("Per-variant train/test detail: `wr_matrix.json` "
         "(`cells[key].variants`, `chosen`, `rstar`)."),
    ]
    with open(js, "w") as fh:
        json.dump(out, fh, indent=1)
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", js, "and", md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/tmp/crypto")
    # hydrated wr_matrix artifacts live under backtest/out/hydrated/ —
    # gitignored, and NEVER in the committed backtest/results/ tree
    ap.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(__file__), "out", "hydrated"))
    ap.add_argument("--capture-out", default=os.path.join(
        os.path.dirname(__file__), "out", "hydrated",
        "wr_matrix_capture.json"))
    ap.add_argument("--reuse-capture", action="store_true")
    args = ap.parse_args()
    os.environ["WR_MATRIX_CAPTURE"] = args.capture_out
    if args.reuse_capture and os.path.exists(args.capture_out):
        with open(args.capture_out) as fh:
            rows = json.load(fh)
        print(f"reused {len(rows)} captured decision points")
    else:
        rows = capture(args.data_root)
        os.makedirs(os.path.dirname(args.capture_out), exist_ok=True)
        with open(args.capture_out, "w") as fh:
            json.dump(rows, fh)
        print(f"captured {len(rows)} decision points -> {args.capture_out}")
    out = evaluate(rows)
    write_report(out, args.out_dir)


if __name__ == "__main__":
    main()
