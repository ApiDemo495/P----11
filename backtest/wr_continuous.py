"""Continuous trading — trade after trade after trade, never out.

The user's rule, stated plainly: "you trade continuously — as time ends
you place another trade, then another, then another." Not a grid of
overlapping paper windows: a SEQUENCE of real trades. This backtest
walks the real Binance tape and plays exactly that, two entry models:

  chain  (strict continuous — never out of the market)
         a trade enters at bar t, runs until first-touch TP/SL or the
         tf window close (whichever comes first), and the NEXT trade
         enters at the very next bar. No gaps, ever.

  slot   (one trade per window, back to back)
         trades occupy consecutive tf-window slots; when a slot's time
         ends the next trade is placed immediately. (A trade closed
         early by TP/SL sits flat until the next slot — the conservative
         reading of "as time ends".)

The side of every trade is the app's PUBLISHED call at that bar —
`res["direction"]` from the shipped engine, mandate mask included —
NOT a re-derivation. Settlement: first-touch TP/SL at 1:1 / 1.5:1 /
2:1, SL wins same-bar ties, unresolved settles on sign at window close
(tie = loss). Friction charged per trade (backtest.data.FRICTION_BPS).

Reported per asset x tf: trade count, win rate at each payoff, and the
cumulative account (bps + equity multiple) of trading the chain end to
end. Train/test: trades entering in the first/last 60/40 of the
evaluation tape.

Usage:
  .venv/bin/python -m backtest.wr_continuous
Writes backtest/results/wr_continuous.json + wr_continuous.md.
"""
from __future__ import annotations

import heapq
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .data import ROUND_TRIP_BPS

SYMS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
        "SOL": "SOLUSDT", "PAXG": "PAXGUSDT"}
TF_W = {"tf1": 40, "tf2": 60, "tf3": 130, "tf4": 247, "tf5": 360}
RATIOS = (1.0, 1.5, 2.0)
MODELS = ("chain", "slot")
KEEP_BARS = 4200
EVAL_BARS = 2600
TRAIN_FRAC = 0.6
FALLBACK_SL_FRAC = 0.005   # only when the risk block returns no stop

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
# Kline interval of the tape. The mirror ships 1h; the app itself is a
# 1m-candle system (app/feed.py: REST interval=1m + @kline_1m), so 1h is
# a STAND-IN: each app-bar here is one hour and the TF windows below
# stretch from 40-360 minutes (live) to 40-360 hours (this tape).
# WR_INTERVAL=1m re-runs the same harness on real 1m files when they
# exist. Provenance is printed into the report either way.
INTERVAL = os.environ.get("WR_INTERVAL", "1h")


# ─────────────────────────── settlement ───────────────────────────────
def settle(entry: float, side: int, sl_dist: float, R: float,
           path: list) -> tuple[int, float, int]:
    """First-touch TP/SL; returns (win, bps, exit_index_in_path)."""
    tp_dist = R * sl_dist
    for i, fb in enumerate(path):
        if side > 0:
            hit_sl = fb[1] <= entry - sl_dist
            hit_tp = fb[0] >= entry + tp_dist
        else:
            hit_sl = fb[0] >= entry + sl_dist
            hit_tp = fb[1] <= entry - tp_dist
        if hit_sl:
            return 0, -1e4 * sl_dist / entry, i
        if hit_tp:
            return 1, 1e4 * tp_dist / entry, i
    close = path[-1][2] if path else entry
    move = side * (close / entry - 1.0) if entry else 0.0
    return (1 if move > 0 else 0), move * 1e4, len(path) - 1


# ───────────────────────── per-asset worker ───────────────────────────
def run_asset(sym: str, data_root: str) -> list[dict]:
    os.environ.setdefault("BACKTEST_TF", "1m")   # bars ARE app-bars
    from backtest.per_tf_real import load_bars
    from backtest.slice import DataSlice
    from backtest.predictor import AppPredictor

    series = {}
    for s2, pair in SYMS.items():
        series[s2] = load_bars(data_root, pair, INTERVAL)[-KEEP_BARS:]
    bars = series[sym]
    t0 = len(bars) - EVAL_BARS
    ds = DataSlice(bars)

    pred = AppPredictor()
    # Deterministic boot: the 60s feed wait otherwise lets blocked-
    # network timing seed engine state (binance partial ticks race
    # emotions/learning during boot -> walk divergence).  The walk
    # overwrites feed state with the tape anyway (set_state below).
    try:
        pred.feed.ready.set()
    except Exception:  # noqa: BLE001, S110
        pass
    pred.boot()
    eng = pred.engine
    # Part 4 determinism: the connectome normally loads on a
    # background thread — the first packs then race its readiness and
    # the walk's n drifts run-to-run (receipt: chain-R1 test n 385 →
    # 390).  Load it synchronously before any decision.
    try:
        eng.brains.fw.ensure()
    except Exception:  # noqa: BLE001, S110
        pass
    # ISOLATION + determinism: the news seed carries wall-clock
    # timestamps (time.time() at boot) — live news is leakage for a
    # tape walk and its age features made the walk non-reproducible
    # (chain-R1 gate drifted 237 -> 233 across identical runs).
    eng.news.items = []
    # ...and learning's deep-cycle windows are wall-clock deadlines
    # (app/learning.py:919 time.time() + PERIOD) — the walk's
    # decisions then depended on real-time pacing (machine load moved
    # the gate 233 -> 236 across identical runs).  Freeze the clock
    # for the walk: every deadline is set and read at the same frozen
    # instant, so the walk is reproducible.  Boot is done — nothing
    # after this point needs a moving clock (saves are isolated to
    # tmp stores anyway).
    import time as _time_mod
    _frozen_now = _time_mod.time()
    _time_mod.time = lambda: _frozen_now

    def set_state(sym2: str, bars2) -> None:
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

    from app.moves_risk import risk_block

    # per-t (per-tf) published-call cache — one pack serves all chains
    call_cache: dict[tuple, dict] = {}

    def published_call(t: int, tf: str) -> dict:
        key = (t, tf)
        if key in call_cache:
            return call_cache[key]
        if (t, "*") not in call_cache:
            for s2, b2 in series.items():
                set_state(s2, b2[:t + 1])
            pack = pred.pack(ds.at(t), sym)
            for tf2 in TF_W:
                r = pack.get(tf2) or {}
                call_cache[(t, tf2)] = {
                    "direction": int(r.get("direction") or 0),
                    "source": str(r.get("direction_source") or "?"),
                    "conf": float(r.get("confidence") or 0.0),
                    "atr": float(r.get("atr") or 0.0),
                    "meta_flip": bool(r.get("meta_flip")),
                    # Part 4 capture (additive): the card's own
                    # calibrated P(win) — the primary signal the
                    # meta-label stack needs
                    "p_correct": (float(r.get("p_correct"))
                                  if r.get("p_correct") is not None
                                  else None),
                }
            call_cache[(t, "*")] = {"ok": True}
        return call_cache[key]

    trades: list[dict] = []
    # event heap: (next_entry_t, model, R, tf)
    heap: list[tuple] = []
    for model in MODELS:
        for R in RATIOS:
            for tf in TF_W:
                heapq.heappush(heap, (t0, model, R, tf))

    t_start = time.time()
    while heap:
        t, model, R, tf = heapq.heappop(heap)
        W = TF_W[tf]
        if t + W + 1 >= len(bars):
            continue                       # not enough tape for a window
        call = published_call(t, tf)
        side = call["direction"]
        if side not in (1, -1):
            side = 1 if call["conf"] >= 0 else -1   # never flat (cannot
            # happen — the engine is never-flat — but the chain must be too)
        entry = bars[t].c
        sl_d = 0.0
        try:
            blk = risk_block(entry, side, W, call["conf"],
                             [b.c for b in bars[:t + 1]],
                             [b.h for b in bars[:t + 1]],
                             [b.l for b in bars[:t + 1]],
                             atr=call["atr"], bar_minutes=1.0)
            if blk.get("sl") is not None:
                sl_d = abs(entry - float(blk["sl"]))
        except Exception:
            sl_d = 0.0
        used_fallback = sl_d <= 0
        if used_fallback:
            sl_d = FALLBACK_SL_FRAC * entry
        path = [(b.h, b.l, b.c) for b in bars[t + 1:t + W + 1]]
        win, bps, exit_i = settle(entry, side, sl_d, R, path)
        # Part 4: feed the source-cell router the RAW published-side
        # outcome (a meta flip inverts it).  TRAIN-ONLY evidence — a
        # test-fed ring crosses N_MIN mid-test and flips winners
        # (receipt: tape-coherence n=84 train → crossed at test #16).
        _train_row = t < t0 + int(EVAL_BARS * TRAIN_FRAC)
        if _train_row:
            # observe_source_outcome never raises (meta_label guards)
            _raw = (not win) if call.get("meta_flip") else bool(win)
            eng.observe_source_outcome(call.get("source") or "", tf, _raw)
        # FULL round trip (fee + slippage both legs). Until 2026-11-29
        # this charged FRICTION_BPS once — half a round trip per
        # completed trade — flattering every equity number (see
        # backtest/wr_costs.py for the re-priced audit).
        bps -= ROUND_TRIP_BPS[sym]
        exit_bar = t + 1 + exit_i
        trades.append({
            "sym": sym, "tf": tf, "model": model, "R": R,
            "t_in": bars[t].t, "t_out": bars[exit_bar].t,
            "bar_in": t, "bar_out": exit_bar,
            "side": side, "source": call["source"],
            "entry": entry, "win": win, "bps": bps,
            "dur_bars": exit_bar - t, "fallback_sl": used_fallback,
            "train": t < t0 + int(EVAL_BARS * TRAIN_FRAC),
            # Part 4 capture (additive — no lever touched)
            "conf": call["conf"],
            "p_correct": call.get("p_correct"),
            "meta_flip": bool(call.get("meta_flip")),
        })
        if model == "chain":
            nxt = exit_bar + 1               # never out of the market
        else:
            nxt = t + W                      # next window slot
        heapq.heappush(heap, (nxt, model, R, tf))
    print(f"{sym}: {len(trades)} trades, "
          f"{len(call_cache) // 2} engine calls in "
          f"{round(time.time() - t_start, 1)}s", flush=True)
    return trades


# ─────────────────────────── aggregation ──────────────────────────────
def agg(trades: list[dict]) -> dict:
    out: dict = {"pooled": {}, "by_tier": {}, "cells": {}}
    for model in MODELS:
        out["pooled"][model] = {}
        for R in RATIOS:
            for scope in ("train", "test", "all"):
                sel = [t for t in trades
                       if t["model"] == model and t["R"] == R
                       and (scope == "all" or
                            (t["train"] if scope == "train"
                             else not t["train"]))]
                n = len(sel)
                w = sum(t["win"] for t in sel)
                bps = sum(t["bps"] for t in sel)
                eq = 1.0
                for t in sel:
                    eq *= (1.0 + t["bps"] / 1e4)
                out["pooled"][model][f"{R}|{scope}"] = {
                    "n": n, "wr": (w / n if n else None),
                    "cum_bps": bps, "equity_x": eq}
    # by published source (test trades, chain model at 2:1 as the spine)
    for t in trades:
        if t["model"] != "chain" or t["R"] != 2.0 or t["train"]:
            continue
        slot = out["by_tier"].setdefault(
            t["source"], {"n": 0, "wins": 0, "bps": 0.0})
        slot["n"] += 1
        slot["wins"] += t["win"]
        slot["bps"] += t["bps"]
    for key, slot in out["by_tier"].items():
        slot["wr"] = slot["wins"] / slot["n"] if slot["n"] else None
    # per cell
    for sym in SYMS:
        for tf in TF_W:
            cell = f"{sym}|{tf}"
            out["cells"][cell] = {}
            for model in MODELS:
                for R in RATIOS:
                    sel = [t for t in trades
                           if t["sym"] == sym and t["tf"] == tf
                           and t["model"] == model and t["R"] == R
                           and not t["train"]]
                    n = len(sel)
                    w = sum(t["win"] for t in sel)
                    bps = sum(t["bps"] for t in sel)
                    eq = 1.0
                    for t in sel:
                        eq *= (1.0 + t["bps"] / 1e4)
                    out["cells"][cell][f"{model}|{R}"] = {
                        "n": n, "wr": (w / n if n else None),
                        "cum_bps": bps, "equity_x": eq}
    return out


def write_report(out: dict, trades: list[dict]) -> None:
    js = os.path.join(OUT_DIR, "wr_continuous.json")
    md = os.path.join(OUT_DIR, "wr_continuous.md")
    with open(js, "w") as fh:
        json.dump({"meta": out["meta"], "agg": out,
                   "trades": trades}, fh)

    def pct(x) -> str:
        return f"{x * 100:.1f}%" if x is not None else "—"

    m = out["meta"]
    lines = [
        "# Continuous trading — trade after trade after trade",
        "",
        f"{m['trades']} trades over the real tape — **no abstention**: "
        "every window that ends is followed by another trade.",
        "",
        "* **chain** = strict continuous: a trade runs until TP/SL or its "
        "window close, and the next trade enters the very next bar — "
        "never out of the market.",
        "* **slot** = one trade per window slot, back to back (a trade "
        "closed early sits flat until the next slot).",
        "",
        "Sides are the app's PUBLISHED calls (`res[\"direction\"]`, "
        "mandate mask included) at each entry bar. First-touch TP/SL, "
        "SL wins same-bar ties, unresolved -> sign at window close "
        "(tie = loss).",
        "",
        "## Data & cost model — read before quoting an equity number",
        "",
        f"* **Bars**: real Binance Vision **{INTERVAL}** klines (the "
        "KevinSherry2016/Crypto mirror) — an HOURLY stand-in for the "
        "app's native **1m** candles (`app/feed.py`: REST interval=1m "
        "+ `@kline_1m`). One bar = one hour, so the TF windows below "
        "are W bars = 40/60/130/247/360 HOURS here vs 40-360 MINUTES "
        "live. Not yet verified on 1m candles: set `WR_INTERVAL=1m` "
        "once 1m klines are in the mirror to run the same harness at "
        "live cadence.",
        "* **Settlement**: first-touch inside each bar's high/low; if "
        "both TP and SL fit inside the same bar the SL is assumed "
        "first (conservative).",
        "* **Friction**: FULL round trip per trade (taker fee + "
        "measured slippage, both legs) = 12/12/14/14/20 bps of entry "
        "for BTC/ETH/BNB/SOL/PAXG on the app's real order path "
        "(Binance USDⓈ-M MARKET, `/fapi/v1/order`). Runs before "
        "2026-11-29 charged half a round trip; `backtest/wr_costs.py` "
        "re-prices those under honest 1m-execution costs.",
        "",
        "## Pooled win rate (break-even: 50% at 1:1, 40% at 1.5:1, "
        "33.3% at 2:1)",
        "",
        "| model | scope | R | trades | WR | cumulative bps | equity x |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        for scope in ("all", "test"):
            for R in RATIOS:
                s = out["pooled"][model][f"{R}|{scope}"]
                lines.append(
                    f"| {model} | {scope} | {R}:1 | {s['n']} "
                    f"| {pct(s['wr'])} | {s['cum_bps']:+.0f} "
                    f"| {s['equity_x']:.3f}x |")
    lines += [
        "",
        "## Per asset x tf — chain model (strict continuous), test trades",
        "",
        "| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 "
        "| equity x @2:1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for cell, slot in sorted(out["cells"].items()):
        a, b, c = (slot[f"chain|{r}"] for r in RATIOS)
        lines.append(
            f"| {cell} | {c['n']} | {pct(a['wr'])} | {pct(b['wr'])} "
            f"| {pct(c['wr'])} | {c['cum_bps']:+.0f} "
            f"| {c['equity_x']:.3f}x |")
    lines += [
        "",
        "## Per asset x tf — slot model (one per window), test trades",
        "",
        "| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 "
        "| equity x @2:1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for cell, slot in sorted(out["cells"].items()):
        a, b, c = (slot[f"slot|{r}"] for r in RATIOS)
        lines.append(
            f"| {cell} | {c['n']} | {pct(a['wr'])} | {pct(b['wr'])} "
            f"| {pct(c['wr'])} | {c['cum_bps']:+.0f} "
            f"| {c['equity_x']:.3f}x |")
    lines += [
        "",
        "## By published source — chain model, 2:1, test trades",
        "",
        "| source | n | WR | cum bps |",
        "|---|---|---|---|",
    ]
    for key, slot in sorted(out["by_tier"].items(),
                            key=lambda kv: -kv[1]["n"]):
        lines.append(f"| {key} | {slot['n']} | {pct(slot['wr'])} "
                     f"| {slot['bps']:+.0f} |")
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", js, "and", md)


def main() -> None:
    data_root = os.environ.get("CRYPTO_DATA") or "/tmp/crypto"
    all_trades: list[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WR_WORKERS") or len(SYMS))) as ex:
        futs = {ex.submit(run_asset, sym, data_root): sym for sym in SYMS}
        for fut in as_completed(futs):
            all_trades.extend(fut.result())
    out = agg(all_trades)
    out["meta"] = {
        "trades": len(all_trades),
        "friction_charged": "full_round_trip",
        "friction_note": ("ROUND_TRIP_BPS per trade = taker fee + "
                          "slippage both legs (backtest/data.py §18.1)"),
        "engine_calls_note": ("each trade's side is the shipped engine's "
                              "published call at that bar (mandate mask "
                              "included) — no re-derivation"),
        "train_frac": TRAIN_FRAC,
        "fallback_sl_trades": sum(1 for t in all_trades if t["fallback_sl"]),
        "wall_s": round(time.time() - t0, 1),
    }
    write_report(out, all_trades)


if __name__ == "__main__":
    main()
