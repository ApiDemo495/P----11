"""Cost audit for the continuous-trading backtest (backtest/wr_continuous).

Why this exists (2026-11-29, user: "7.18x compounding can shrink quickly
once real 1m bid-ask spreads and taker fees hit"):

1. The harness charged ``FRICTION_BPS`` — a PER-SIDE amount — once per
   COMPLETED trade, i.e. half the round trip the order path actually
   pays (``backtest/data.py`` §18.1: "charged once per side ... 2x this
   per era = the full round trip"). A trade is one full round trip.
2. The tape is HOURLY klines (``per_tf_real.load_bars``, ``-1h-`` files;
   entry timestamps 3,600 s apart) standing in for the app's native
   **1m** candles (``app/feed.py``: REST ``interval=1m`` backfill +
   ``@kline_1m`` websocket). Real 1m execution crosses a wider effective
   spread than the slippage table measured on 1h bars.

Friction is outcome-independent and additive in bps, so adjusting the
stored trades is EXACT — no engine rerun needed to price the cost model.
This script re-prices every trade in ``wr_continuous.json`` under four
round-trip cost scenarios and prints/writes pooled and per-cell equity.

Scenarios (round-trip cost, bps of entry, per asset BTC/ETH/BNB/SOL/PAXG):

  as-charged   half a round trip — what wr_continuous.md showed before
               this audit (under-charged): 6/6/7/7/10
  fut_full_rt  the app's real order path (``app/trading.py`` posts MARKET
               to /fapi/v1/order): Binance USD-M taker/taker 10 bps +
               measured slippage both legs = 12/12/14/14/20  ← the honest
               headline
  spot_rt      Binance SPOT taker/taker + measured slippage =
               22/22/24/24/30
  1m_stress    spot taker + DOUBLED measured slippage (1m market orders
               cross a wider spread than 1h bars imply) = 24/24/28/28/40

Usage:  .venv/bin/python -m backtest.wr_costs
Writes: backtest/results/wr_costs.md
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

from .data import FRICTION_BPS, ROUND_TRIP_BPS, SLIPPAGE_BPS

SRC = os.path.join(os.path.dirname(__file__), "results",
                   "wr_continuous.json")
OUT = os.path.join(os.path.dirname(__file__), "results", "wr_costs.md")

#: round-trip cost in bps of entry per scenario and symbol.
#: "as-charged" is an IDENTITY: whatever the run already deducted
#: (filled from the json meta at runtime) — so its table row reproduces
#: the run's own numbers exactly.
SCENARIOS: dict[str, dict[str, float]] = {
    "fut_full_rt": {s: ROUND_TRIP_BPS[s] for s in SLIPPAGE_BPS},
    "spot_rt": {s: 20.0 + 2.0 * SLIPPAGE_BPS[s] for s in SLIPPAGE_BPS},
    "1m_stress": {s: 20.0 + 4.0 * SLIPPAGE_BPS[s] for s in SLIPPAGE_BPS},
}
ORDER = ("as-charged", "fut_full_rt", "spot_rt", "1m_stress")



#: what the run that produced the stored trades charged per trade.
#: Runs before 2026-11-29 charged FRICTION_BPS (half a round trip);
#: since then wr_continuous/wr_matrix charge ROUND_TRIP_BPS and the
#: json meta says so ("friction_charged").
def charged_per_trade(meta: dict) -> dict[str, float]:
    if str((meta or {}).get("friction_charged") or "") == "full_round_trip":
        return {s: ROUND_TRIP_BPS[s] for s in SLIPPAGE_BPS}
    return {s: FRICTION_BPS[s] for s in SLIPPAGE_BPS}


def price(trades: list[dict], cost: dict[str, float],
          charged: dict[str, float]) -> list[dict]:
    """Return the trades re-priced at `cost` (exact additive adjustment).

    Stored bps already had `charged` deducted; add it back and deduct
    the scenario's cost instead.
    """
    out = []
    for t in trades:
        sym = t["sym"]
        bps = t["bps"] + charged[sym] - cost[sym]
        out.append({**t, "bps": bps,
                    "win": t["win"]})          # win is cost-independent
    return out


def pooled(trades: list[dict], model: str, scope: str, R: float) -> dict:
    sel = [t for t in trades if t["model"] == model and t["R"] == R
           and (scope == "all" or not t["train"])]
    sel.sort(key=lambda t: t["t_in"])
    if not sel:
        return {"n": 0, "wr": 0.0, "bps": 0.0, "eq": 1.0}
    eq = 1.0
    for t in sel:
        eq *= (1.0 + t["bps"] / 1e4)
    return {"n": len(sel),
            "wr": sum(t["win"] for t in sel) / len(sel),
            "bps": sum(t["bps"] for t in sel), "eq": eq}


def cells(trades: list[dict], R: float) -> dict:
    agg = defaultdict(lambda: {"n": 0, "wins": 0, "eq": 1.0, "trades": []})
    for t in trades:
        if t["model"] != "chain" or t["R"] != R or t["train"]:
            continue
        c = agg[(t["sym"], t["tf"])]
        c["trades"].append(t)
    for c in agg.values():
        c["trades"].sort(key=lambda t: t["t_in"])
        for t in c["trades"]:
            c["n"] += 1
            c["wins"] += t["win"]
            c["eq"] *= (1.0 + t["bps"] / 1e4)
    return agg


def main() -> None:
    raw = json.load(open(SRC))
    trades = raw["trades"] if isinstance(raw, dict) else raw
    meta = (raw.get("meta") or {}) if isinstance(raw, dict) else {}
    charged = charged_per_trade(meta)
    SCENARIOS["as-charged"] = dict(charged)
    lines = ["# Cost audit — continuous trading (backtest/wr_costs)",
             "",
             "Re-prices every trade in `wr_continuous.json` under four "
             "round-trip cost scenarios. The adjustment is exact (friction "
             "is additive and outcome-independent). WR is cost-independent "
             "and identical across scenarios.",
             "",
             "The harness before 2026-11-29 charged **half a round trip** "
             "per completed trade (`as-charged`); `fut_full_rt` is the "
             "honest cost of the app's real order path (Binance USDⓈ-M "
             "MARKET taker, `/fapi/v1/order`). `1m_stress` answers the "
             "user's 1-minute question: spot taker plus double the "
             "slippage measured on 1h bars.",
             "",
             "Per-trade round-trip cost (bps) per scenario — "
             "BTC/ETH/BNB/SOL/PAXG:",
             ""]
    for name in ORDER:
        c = SCENARIOS[name]
        lines.append(f"* **{name}**: "
                     + "/".join(f"{c[s]:g}" for s in ("BTC", "ETH", "BNB",
                                                      "SOL", "PAXG")))
    lines += ["", "## Pooled equity by scenario",
              "",
              "| scenario | model | scope | R | trades | WR | cum bps | equity x |",
              "|---|---|---|---|---|---|---|---|"]
    for name in ORDER:
        t2 = price(trades, SCENARIOS[name], charged)
        for model in ("chain", "slot"):
            for scope in ("all", "test"):
                for R in (1.0, 1.5, 2.0):
                    p = pooled(t2, model, scope, R)
                    if not p["n"]:
                        continue
                    lines.append(
                        f"| {name} | {model} | {scope} | {R}:1 | {p['n']} "
                        f"| {p['wr']:.1%} | {p['bps']:+.0f} | {p['eq']:.3f}x |")
    lines += ["", "## Chain model per cell (test trades, 2:1) — "
              "`fut_full_rt` vs `1m_stress`",
              "",
              "| cell | n | WR 2:1 | eq fut_full_rt | eq 1m_stress |",
              "|---|---|---|---|---|"]
    tfut = price(trades, SCENARIOS["fut_full_rt"], charged)
    tstr = price(trades, SCENARIOS["1m_stress"], charged)
    cf = cells(tfut, 2.0)
    cs = cells(tstr, 2.0)
    for key in sorted(cf):
        f, s = cf[key], cs[key]
        lines.append(f"| {key[0]}|{key[1]} | {f['n']} "
                     f"| {f['wins'] / f['n']:.1%} | {f['eq']:.3f}x "
                     f"| {s['eq']:.3f}x |")
    lines += ["", "Read `as-charged` as the flattering number a run "
              "before 2026-11-29 printed; `fut_full_rt` is the number to "
              "quote; `1m_stress` is the 1-minute-execution downside. "
              "WRs were measured on 1h bars — a true 1m-candle replay "
              "also changes the TRADES (windows are 40–360 minutes live, "
              "40–360 hours on this tape), not just the costs.", ""]
    open(OUT, "w").write("\n".join(lines))
    print("\n".join(lines[:60]))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
