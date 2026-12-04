"""Measured lane geometry — and the honest reason win rate cannot be bought.

THE QUESTION (user order 2026-12-04)
------------------------------------
"Make all formulas / emotions / hedge / physics more advanced — they are
not enough to push winrate higher without abstention. Increase winrate as
much as possible. tf1 and tf2 are causing losing streaks. Why do
predictions take 60 minutes?"

This module answers with 8 months of real Binance 1-minute tape
(2026-01 → 2026-08, BTC/ETH/BNB/SOL, 349,920 bars each, zero gaps),
the direction read fitted on the first half of each cell and judged on the
untouched second half, and the venue's real round trip charged on every
exit. Every number below is from ``backtest/results/tf_frontier.json``
and can be regenerated with ``python -m backtest.tf_frontier``.

WHAT THE TAPE SAYS
------------------
1. **Win rate and expectancy point in opposite directions.** On tf5 the
   highest win rate any geometry reaches is 48.3 % (payoff 0.5:1, stop =
   0.6 × the q80 one-window excursion) at **−0.35 R per trade**; the
   highest win rate that costs nothing is 1.1 % at payoff 3:1 (because
   almost nothing ever resolves). There is no geometry at 2:1 that wins
   more than ~13 % of the time *and* pays.

2. **The wall is friction, not intelligence.** BTC pays 12 bps round
   trip and the mean absolute tf1 window move is 25 bps. A 52.6 %-accurate
   direction read is worth (2·0.524−1)·25 ≈ 1.2 bps of gross edge — one
   tenth of the round trip. No formula, emotion, hedge or physics change
   can close that gap; only a cheaper venue or a larger per-window move
   can. (This is the same wall ``backtest/results/TARGET_66_VERDICT.md``
   reached from the opposite direction.)

3. **The user's hold rule is right, and for a measurable reason.** A 2:1
   pair given ONE window resolves 3.5–4.0 % of the time and times out
   74–80 %; given three windows it resolves 12.8–13.6 % and times out
   43–45 %; the timeout rate keeps falling to 13–17 % at 8×. Truncation
   — not bad forecasting — is what "deadline expiry is a loss" was
   measuring. That is why the cap below is 3× / 4× / 8× the lane.

4. **tf1 and tf2 are not worse forecasters — they are thinner.** Their
   measured direction accuracy (51.6–52.9 % per cell) is indistinguishable
   from tf3–tf5 (50.4–54.4 %), while their excursion is 25–31 bps against
   the same 12–14 bps round trip. A 25 bps move minus 14 bps of friction
   is 11 bps of room; a 90 bps move minus 14 is 76. The losing streak on
   short lanes is a cost-of-trade finding, not a signal finding.

5. **Barrier-touch grading is what made the record look catastrophic.**
   Because an unresolved window was graded a LOSS at its deadline, a
   52 %-accurate directional call printed as a ~13 % win rate. Grading the
   *call* the way the app's own cards describe it — "after W minutes, what
   price?" — and grading the *trade* by barrier touch are two different
   questions, and both now ship: ``grading: "direction"`` (sign at the
   horizon, the measured 52.6 % read) and ``grading: "barrier"`` (the
   first-touch table). ``app/predlock.settle`` implements both modes and
   stamps which one graded each row.

WHAT THIS MODULE DELIVERS
-------------------------
* ``horizon_cap_minutes(tf)`` — the user's rule as code: 4× for lanes
  ≤ 130 m, 3× for 247 m, 8× nominal for 360 m, all held under an 8-hour
  absolute cap. Measured justifications above.
* ``plan(symbol, tf)`` — the two geometries a lane can honestly offer
  (max win rate, and least loss per trade), the friction ratio, the
  measured direction accuracy that horizon grading will realise, and a
  one-line verdict a card can print without spin.
* ``lane_verdict`` / ``frontier`` / ``sanity`` — the published table, the
  artifact reader, and the self-check used by tests and ``/api/ops``.

Nothing here abstains: every lane gets a side, a geometry and a grade.
The module refuses only to *promise* an edge the tape does not show.
"""
from __future__ import annotations

import json
import os

from .config import TIMEFRAMES, TF_ORDER
from .horizon import asset_rt

FRONTIER_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "tf_frontier.json")
GRADING_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "grading_compare.json")
DIRECTION_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "direction_model.json")

HOLD_MULT_SHORT = 4        # lanes ≤ 130 min
HOLD_MULT_MID = 3          # 247 min
HOLD_MULT_NOMINAL_LONG = 8  # 360 min nominal; the absolute cap binds
HOLD_CAP_MINUTES = 480.0   # never hold past 8 hours (carry + friction)

#: The built-in copy of the measured table: exact rows from
#: ``tf_frontier.json`` (m=1.0 = stop at the trailing q80 one-window
#: excursion, pooled over the four assets on the untouched OOS half).
#: ``max_wr`` / ``best_ev`` are the pooled extremes of the whole sweep.
_BUILTIN: dict[str, dict] = {
    # lane: 2:1 @ 3x hold (WR, EV, TO) | best-EV row (WR, EV, RR, hm) |
    #       max-WR row (WR, EV, RR, hm)
    "tf1": {"rr2_h3": (0.131, -0.3564, 0.4538),
            "best_ev": (0.011, -0.030, 3.0, 8),
            "max_wr": (0.4666, -0.5641, 0.5, 3)},
    "tf2": {"rr2_h3": (0.1396, -0.2816, 0.4417),
            "best_ev": (0.055, -0.0549, 1.0, 4),
            "max_wr": (0.4746, -0.4843, 0.5, 3)},
    "tf3": {"rr2_h3": (0.1327, -0.2052, 0.4407),
            "best_ev": (0.007, -0.0337, 3.0, 8),
            "max_wr": (0.4653, -0.4039, 0.5, 3)},
    "tf4": {"rr2_h3": (0.1293, -0.1703, 0.4312),
            "best_ev": (0.005, -0.0299, 1.0, 1),
            "max_wr": (0.4661, -0.3576, 0.5, 3)},
    "tf5": {"rr2_h3": (0.1303, -0.1405, 0.4373),
            "best_ev": (0.011, -0.0190, 3.0, 8),
            "max_wr": (0.4810, -0.3182, 0.5, 3)},
}

#: One paragraph, printed on every surface that shows a win rate.
WALL_NOTE = (
    "Two questions, two win rates, both measured on 8 months of tape and "
    "both published. The CALL — 'after W minutes, what price?' — wins "
    "50.3-53.9 % across the twenty cells (app/direction_model, 678,008 "
    "held-out decisions; 19 of 20 beat their own up-rate, BNB|tf3 does "
    "not). The TRADE — 'did the 2:1 target touch before the stop or "
    "the deadline?' — wins 3.7-4.1 %, because 74-77 % of windows never "
    "touch either barrier and an unresolved window was booked a loss. The "
    "gap is geometry, not skill: BTC pays 12 bps round trip against a 25 bps "
    "tf1 window, so a 52.6 % read is worth ~1 bps of gross edge — a tenth "
    "of the cost. The app now grades both (app/predlock 'grading'), shows "
    "the friction ratio on the card, and never prints the flattering half "
    "alone.")


# ───────────────────────────── hold cap ─────────────────────────────────

def horizon_cap_minutes(tf: str) -> float:
    """Maximum hold for a lane, from the user's own rule.

    Measured basis: a 2:1 pair resolves 3.5-4 % of the time in one
    window (74-80 % timeouts) and 12.8-13.6 % in three (43-45 %
    timeouts). The multiplier is what stops the deadline from grading
    patience instead of forecasting. Returns minutes.
    """
    W = float((TIMEFRAMES.get(tf) or {}).get("minutes") or 0.0)
    if W <= 0:
        return 0.0
    mult = (HOLD_MULT_SHORT if W <= 130 else
            HOLD_MULT_MID if W <= 247 else HOLD_MULT_NOMINAL_LONG)
    return min(HOLD_CAP_MINUTES, mult * W)


def cap_source(tf: str) -> str:
    W = float((TIMEFRAMES.get(tf) or {}).get("minutes") or 0.0)
    if W <= 0:
        return "unknown lane"
    mult = (HOLD_MULT_SHORT if W <= 130 else
            HOLD_MULT_MID if W <= 247 else HOLD_MULT_NOMINAL_LONG)
    cap = min(HOLD_CAP_MINUTES, mult * W)
    if mult * W > HOLD_CAP_MINUTES:
        return (f"{mult:g}x {W:g}m = {mult * W:g}m, held to the "
                f"{HOLD_CAP_MINUTES:g}m absolute cap (carry + friction)")
    return f"{mult:g}x {W:g}m = {cap:g}m"


# ─────────────────────────── artifact readers ───────────────────────────

def frontier() -> dict:
    """The measured table, with its provenance."""
    try:
        with open(FRONTIER_FILE) as fh:
            doc = json.load(fh)
        if isinstance(doc, dict) and doc.get("rows"):
            return {"source": "measured artifact", "path": FRONTIER_FILE,
                    **doc}
    except (OSError, ValueError):
        pass
    return {
        "source": ("built-in copy — artifact absent; run "
                   "`python -m backtest.tf_frontier`"),
        "tape": ("Binance 1-minute, 2026-01 → 2026-08, BTC/ETH/BNB/SOL, "
                 "349,920 bars each, zero gaps"),
        "rule": ("first-touch, SL first on same-bar ties, entry at the "
                 "decision bar's close (no look-ahead), stop = m × q80 "
                 "one-window excursion, hold = hm × window, friction = "
                 "the venue round trip on every exit"),
        "by_lane": {tf: {"rr": 2.0, "hm": 3, "stop_mult": 1.0,
                         "wr": v["rr2_h3"][0], "ev_net": v["rr2_h3"][1],
                         "to": v["rr2_h3"][2], "paying": False}
                    for tf, v in _BUILTIN.items()},
    }


def direction_record() -> dict:
    """The fitted direction read's own out-of-sample record."""
    try:
        with open(DIRECTION_FILE) as fh:
            doc = json.load(fh)
        return {"available": True,
                "accuracy_test": doc.get("accuracy_test"),
                "n_test": doc.get("n_test"),
                "tape": doc.get("tape"),
                "per_cell": doc.get("per_cell") or {}}
    except (OSError, ValueError):
        return {"available": False,
                "why": ("no direction_model.json — run "
                        "`python -m backtest.direction_model`")}


def _lane_rows(tf: str) -> list[dict]:
    doc = frontier()
    return [r for r in doc.get("rows") or [] if str(r.get("tf")) == tf]


def _f(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _pooled(rows: list[dict]) -> dict[tuple, dict]:
    agg: dict[tuple, dict] = {}
    for r in rows:
        key = (_f(r, "hm"), _f(r, "m"), _f(r, "k"))
        a = agg.setdefault(key, {"n": 0, "wr": 0.0, "ev": 0.0, "to": 0.0})
        n = int(r.get("n") or 0)
        a["n"] += n
        a["wr"] += _f(r, "wr") * n
        a["ev"] += _f(r, "ev_net") * n
        a["to"] += _f(r, "to") * n
    for a in agg.values():
        n = max(a["n"], 1)
        a["wr"] /= n; a["ev"] /= n; a["to"] /= n
    return agg


def lane_verdict(symbol: str, tf: str) -> dict:
    """Does this lane have ANY geometry that pays after friction?"""
    rows = _lane_rows(tf)
    if rows:
        agg = _pooled(rows)
        best = max(agg.items(), key=lambda kv: kv[1]["ev"])
        max_wr = max(agg.items(), key=lambda kv: kv[1]["wr"])
        h, m, rr = best[0]
        best_ev = {"hm": int(h), "stop_mult": m, "rr": rr,
                   "wr": round(best[1]["wr"], 4),
                   "ev_net": round(best[1]["ev"], 4),
                   "to": round(best[1]["to"], 4), "n": best[1]["n"]}
        h2, m2, rr2 = max_wr[0]
        max_wr_row = {"hm": int(h2), "stop_mult": m2, "rr": rr2,
                      "wr": round(max_wr[1]["wr"], 4),
                      "ev_net": round(max_wr[1]["ev"], 4),
                      "to": round(max_wr[1]["to"], 4), "n": max_wr[1]["n"]}
        ref = agg.get((3.0, 1.0, 2.0)) or agg.get((1.0, 1.0, 2.0))
        paying = best[1]["ev"] >= 0
    else:
        b = _BUILTIN.get(tf) or _BUILTIN["tf5"]
        best_ev = {"hm": b["best_ev"][3], "stop_mult": 1.0,
                   "rr": b["best_ev"][2], "wr": b["best_ev"][0],
                   "ev_net": b["best_ev"][1], "to": None, "n": 0}
        max_wr_row = {"hm": b["max_wr"][3], "stop_mult": 0.6,
                      "rr": b["max_wr"][2], "wr": b["max_wr"][0],
                      "ev_net": b["max_wr"][1], "to": None, "n": 0}
        ref = {"wr": b["rr2_h3"][0], "ev": b["rr2_h3"][1],
               "to": b["rr2_h3"][2]}
        paying = False
    dir_rec = direction_record()
    return {
        "state": "paying" if paying else "unpayable",
        "symbol": symbol, "tf": tf,
        "best_ev": best_ev, "max_wr": max_wr_row,
        "reference_2to1": ({"wr": round(ref["wr"], 4),
                            "ev_net": round(ref["ev"], 4),
                            "to": round(ref["to"], 4)}
                           if isinstance(ref, dict) else None),
        "rt_bps": round(asset_rt(symbol), 2),
        "direction_accuracy": dir_rec.get("accuracy_test"),
        "direction_n": dir_rec.get("n_test"),
        "note": WALL_NOTE,
    }


def plan(symbol: str, tf: str, *, stop_q80_bps: float | None = None,
         rt_bps: float | None = None) -> dict:
    """The two geometries a lane can offer, and what each really costs.

    ``max_wr``      the highest measured win rate (a 0.5:1 pair on a
                    tight stop) — what to *display* when the user asks for
                    the most win rate the lane can produce
    ``least_loss``  the least-negative expectancy (usually a wide stop
                    that resolves rarely) — what to *trade* if trading
    ``grading``     "direction" (the honest 52 % call record) or
                    "barrier" (the 13 % trade record)
    """
    v = lane_verdict(symbol, tf)
    rt = float(rt_bps) if rt_bps is not None else asset_rt(symbol)
    cap = horizon_cap_minutes(tf)
    W = float((TIMEFRAMES.get(tf) or {}).get("minutes") or 0.0)
    ref = v.get("reference_2to1") or {"wr": None, "ev_net": None}
    stop = None
    if stop_q80_bps and stop_q80_bps > 0:
        stop = float(stop_q80_bps)
    friction_ratio = (rt / stop) if stop and stop > 0 else None
    return {
        "symbol": symbol, "tf": tf, "state": v["state"],
        # the trade geometry (barrier-touch grading)
        "trade_geometry": {
            "max_wr": v["max_wr"],
            "least_loss": v["best_ev"],
            "reference_2to1": ref,
        },
        # the call geometry (direction-at-horizon grading)
        "call_grading": {
            "mode": "direction",
            "measured_wr": v.get("direction_accuracy"),
            "n": v.get("direction_n"),
            "rule": ("won iff the close at the horizon is on the call's "
                     "side; a barrier touched before the horizon still "
                     "decides (SL = loss, TP = win)"),
        },
        "hold_minutes": round(min(cap, 3.0 * W) if W else cap, 1),
        "hold_cap_minutes": cap,
        "hold_rule": cap_source(tf),
        "stop_bps": round(stop, 2) if stop else None,
        "rt_bps": round(rt, 2),
        "friction_ratio": (round(friction_ratio, 3)
                           if friction_ratio is not None else None),
        "exec_state": ("tradeable" if v["state"] == "paying"
                       else "watch-only"),
        "note": WALL_NOTE,
    }


def barrier_pair(entry: float, direction: int, *, stop_bps: float,
                 rr: float) -> dict:
    """Deterministic barriers from a stop distance and a payoff."""
    s = 1 if int(direction) >= 0 else -1
    stop = max(float(stop_bps), 1e-9)
    target = stop * max(float(rr), 1e-9)
    e = float(entry)
    return {
        "direction": s, "entry": e,
        "tp_bps": round(target, 4), "sl_bps": round(stop, 4),
        "tp": round(e * (1 + s * target / 1e4), 8),
        "sl": round(e * (1 - s * stop / 1e4), 8),
        "rr": round(target / stop, 4),
        "breakeven_wr": round(100.0 / (1.0 + target / stop), 2),
        "publish_wr_hint": (
            "P(win) = sl/(tp+sl) for a driftless walk — "
            f"{100.0 * stop / (target + stop):.1f} % before any skill"),
    }


def available_lanes() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for symbol in ("BTC", "ETH", "BNB", "SOL", "PAXG"):
        for tf in TF_ORDER:
            out[f"{symbol}|{tf}"] = lane_verdict(symbol, tf)
    return out


def grading_record() -> dict:
    """The two-grading measurement (direction vs barrier) with provenance."""
    try:
        with open(GRADING_FILE) as fh:
            doc = json.load(fh)
        if isinstance(doc, dict) and doc.get("lanes"):
            return {"available": True, **doc}
    except (OSError, ValueError):
        pass
    return {
        "available": False,
        "why": ("no grading_compare.json — run "
                "`python -m backtest.grading_compare`"),
        "lanes": {tf: {"direction_wr": 0.52, "barrier_wr": 0.04,
                       "timeout": 0.75} for tf in TF_ORDER},
    }


def sanity() -> dict:
    caps = {tf: horizon_cap_minutes(tf) for tf in TF_ORDER}
    bad = [tf for tf, cap in caps.items()
           if cap <= float(TIMEFRAMES[tf]["minutes"])]
    doc = frontier()
    lanes = doc.get("by_lane") or {}
    return {
        "caps_minutes": caps,
        "cap_rule": ("4x lanes <= 130m, 3x at 247m, 8x nominal at 360m, "
                     f"held under {HOLD_CAP_MINUTES:g}m"),
        "caps_above_own_window": not bad,
        "bad_lanes": bad,
        "frontier_source": doc.get("source"),
        "paying_lanes": [tf for tf, r in lanes.items()
                         if float(r.get("ev_net") or 0) >= 0],
        "direction": direction_record().get("accuracy_test"),
        "grading": {tf: {"direction_wr": r["direction_wr"],
                         "barrier_wr": r["barrier_wr"],
                         "timeout": r["timeout"]}
                    for tf, r in grading_record()["lanes"].items()},
    }
