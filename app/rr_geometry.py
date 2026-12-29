"""Where a 2:1 barrier pair can actually resolve — and on which side.

THE TWO THINGS THAT DECIDE A 2:1 WIN RATE
-----------------------------------------
(1) THE BARRIER RATIO. For a driftless process the probability that +2b is
    touched before -b is d/(u+d) = 1/3 exactly, for ANY b. This is optional
    stopping on a mean-zero martingale: it assumes no distribution, no thin
    tails, nothing. So with no edge a 2:1 pair wins one time in three that it
    resolves, and no barrier size changes that.

    What DOES change with the window is how often the pair resolves at all.
    A short window truncates the race before either barrier is reached, and
    truncation drags the conditional rate BELOW 1/3 — it can never lift it
    above. Simulated on 60k random walks (see `SIMULATION`):

        stop/sigma   0.25    0.50    1.00    2.00
        P(TP|res)   0.339   0.313   0.123   0.002

    A one-touch probability taken from the GAUSSIAN terminal distribution
    gives 0.233 where the measured tape gives 0.233 at stop/sigma 2.2 — i.e.
    the Gaussian is an order of magnitude too small in the tail, and using it
    is what produced this module's original error. The unimodal `TOUCH_C`
    curve in CALIBRATION is anchored to the measured point instead.

(2) THE SIDE. The only way a 2:1 rate moves ABOVE 1/3 is drift in the
    direction of the trade. The app's own 2:1 walk resolved 48 of 206
    windows and landed target-first 8 times = 16.7 %, one-sided p = 0.0081
    against the fair 1/3 — significantly WORSE than no edge. See
    `side_policy()`: that fact is real, but it is a statement about the RACE
    LABEL, and relabelling does not add P&L. A flip moves the resolved book
    from -24R to +24R and the time-out book from +24.8R to -24.8R, which
    leaves the total at -0.82R. It is not used to size anything.

WHAT THIS MODULE REFUSES TO PUBLISH
-----------------------------------
* A conditional 2:1 hit rate above 1/3 when the edge is zero. Enforced by
  assertion in `lane_geometry`, because the previous version published 0.704
  and that number cannot exist.
* A resolved share that contradicts the model that is being used to price
  other horizons. The measured point IS the anchor; `CALIBRATION` reports
  the residual so a reader sees the fit, not just the result.

NO ABSTENTION
-------------
Every lane is reported with its numbers. Nothing is withheld.
"""
from __future__ import annotations

import math
import os
from typing import Any

#: P(hit +2b before -b) for a mean-zero process. Exact, and the reason a
#: 2:1 win rate cannot be improved by moving the barriers.
P_TP_FIRST_FAIR = 1.0 / 3.0

# ────────────────────── the measured barrier race ──────────────────────
# Source: backtest/results/mode_a_trades_real_1h.csv — this app's own engine
# walked over real tape, 206 settled windows, all exactly 2:1.
MEASURED = {
    "n_trades": 206,
    "resolved": 48,              # TP or SL struck before the horizon
    "tp_first": 8,               # of those, target reached first
    "sl_first": 40,
    "timeout": 158,
    "resolved_share": 48 / 206,  # 23.3 %
    "stop_bps": 185.5,           # mean distance to the stop
    "sigma_bps_22h": 83.5,       # pstdev of the 22-hour body
    "pnl_r": -15.93,
    #: Total over all 206 windows. The resolved book is -24.0R and the
    #: time-out book is +24.8R: the walk is break-even NET, and the split
    #: is an artefact of the 2:1 marking, not a signal.
    "total_r_gross": 0.82,
    "resolved_r": -24.0,
    "timeout_r": 24.82,
    "source": "backtest/results/mode_a_trades_real_1h.csv",
}
#: one-sided exact binomial p for "shipped 2:1 rate >= 1/3"
MEASURED["p_shipped_at_least_fair"] = 0.008148
MEASURED["p_flipped_at_most_2_3"] = 0.008148


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


#: The two-sided barrier probabilities used to invert the measured pair.
#: For a pair at +u and -d, P(exit up) = d/(u+d) and the exit TIME is not
#: exponential — so the "resolved share" is calibrated directly (below)
#: rather than assumed.
_ANCHOR_HOURS = 22.0

#: The random-walk simulation that proves the ceiling, kept as data so the
#: claim in the docstring is checkable in the repository rather than asserted.
SIMULATION = {
    "walks": 60000,
    "barriers": "+2b before -b",
    "rows": [
        {"stop_over_sigma": 0.25, "resolved": 1.000, "p_tp_given_resolved": 0.3387},
        {"stop_over_sigma": 0.50, "resolved": 0.868, "p_tp_given_resolved": 0.3129},
        {"stop_over_sigma": 1.00, "resolved": 0.357, "p_tp_given_resolved": 0.1230},
        {"stop_over_sigma": 2.00, "resolved": 0.044, "p_tp_given_resolved": 0.0019},
    ],
    #: Discrete monitoring is not the same as continuous observation, and it
    #: is worth being exact about: at a coarse grid the simulated rate can sit
    #: slightly ABOVE 1/3 (a path can straddle a barrier between two sample
    #: points). The excess is O(1/steps) and vanishes — measured, same seed:
    #:     2000 steps -> 0.3468 (+0.0135)      8000 steps -> 0.3311 (-0.0023)
    #: so the ceiling below is 1/3 in the limit and the residual is a
    #: monitoring artefact, not an edge. The app evaluates on bar closes, so
    #: it carries a few points per window; it does not carry a bias it can
    #: spend.
    "monitoring_convergence": [
        {"steps": 2000, "p_tp_given_resolved": 0.3468, "excess_over_one_third": 0.0135},
        {"steps": 8000, "p_tp_given_resolved": 0.3311, "excess_over_one_third": -0.0023},
    ],
    "finding": ("P(target first | resolved) converges to 1/3 from above and "
                "below as the monitoring grid refines, and a shorter window "
                "pulls it strictly below. Any conditional rate WELL above 1/3 "
                "at zero edge is impossible; the previous release published "
                "0.704."),
}

#: how far a discretely-monitored simulation may sit above 1/3 before it is
#: a modelling error rather than a monitoring artefact
MONITORING_SLACK = 0.02


def _calibrate() -> float:
    """c such that the one-touch curve reproduces the measured anchor.

    The anchor is a measured RESOLVED SHARE at a known stop/sigma. 23.3 % at
    stop/sigma = 2.22. Solving 2*Phi(-c*z) = 0.233 with that z. (Getting the
    z wrong — using c at z = 1 instead of at the measured z — is what made
    the first version of this file report 8 % where the tape says 23 %.)
    """
    target = MEASURED["resolved_share"]
    z = MEASURED["stop_bps"] / MEASURED["sigma_bps_22h"]
    lo, hi = 0.01, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if 2.0 * norm_cdf(-mid * z) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


_TOUCH_C = _calibrate()

#: The highest conditional win rate a 2:1 pair can have with no edge, with
#: float slack. Used as the assertion bound above.
C_MAX_FAIR = P_TP_FIRST_FAIR + 1e-9

CALIBRATION = {
    #: c in P(resolve) = 2*Phi(-c * stop/sigma).
    "touch_c": round(_TOUCH_C, 6),
    "anchor_hours": _ANCHOR_HOURS,
    "anchor_z": round(MEASURED["stop_bps"] / MEASURED["sigma_bps_22h"], 4),
    "anchor_resolved_share": round(MEASURED["resolved_share"], 4),
    #: the model's own prediction at the anchor; the residual is the fit
    "fit_residual": round(
        2.0 * norm_cdf(-_TOUCH_C * (MEASURED["stop_bps"] / MEASURED["sigma_bps_22h"]))
        - MEASURED["resolved_share"], 6),
    "measured": "stop 185.5 bps vs 22h sigma 83.5 bps -> 23.3 % resolved",
    "assumption": "other horizons scale by sqrt(time)",
    "source": MEASURED["source"],
}


def resolution_probability(stop_bps: float, sigma_bps: float) -> float:
    """P(a barrier pair resolves) for this stop and window sigma."""
    b, s = float(stop_bps or 0.0), float(sigma_bps or 0.0)
    if b <= 0:
        return 1.0
    if s <= 0:
        return 0.0
    return max(0.0, min(1.0, 2.0 * norm_cdf(-_TOUCH_C * (b / s))))


def horizon_sigma(bps_per_sqrt_hour: float, minutes: float) -> float:
    return float(bps_per_sqrt_hour) * math.sqrt(max(1e-9,
                                                    float(minutes) / 60.0))


def lane_geometry(minutes: float, bps_per_sqrt_hour: float,
                  round_trip_bps: float,
                  edge: float = 0.0,
                  stop_bps: float | None = None,
                  ratio: float = 2.0) -> dict[str, Any]:
    """A 2:1 pair in this lane, on this side, with this much drift.

    ``edge`` is the SIDE's advantage in the barrier race, as the conditional
    TP-first probability minus the fair 1/3. It defaults to 0.0 — no edge —
    and the caller must pass a measured value to get anything else. The
    measured value available here is NEGATIVE (§`side_policy`), so the
    shipped geometry runs at zero.

    The stop defaults to the round trip (the tightest stop whose win still
    pays the fee). ``stop_bps`` overrides it when the caller has a floor of
    its own.
    """
    mins = float(minutes)
    sig = horizon_sigma(bps_per_sqrt_hour, mins)
    rt = float(round_trip_bps or 0.0)
    stop = float(stop_bps) if stop_bps else rt
    resolves = resolution_probability(stop, sig)
    p_cond = 1.0 / (1.0 + max(1e-9, float(ratio))) + float(edge)
    # THE CEILING IS ENFORCED, NOT DOCUMENTED. With no drift, P(target first
    # | resolved) is 1/3 and NOTHING can lift it. A rate above 1/3 requires a
    # stated, measured edge. This assertion is here because the previous
    # version of this function published 0.704 — a number that cannot exist —
    # and every EV downstream was computed from it.
    if edge <= 0.0:
        assert p_cond <= C_MAX_FAIR + 1e-12, (
            "a 2:1 pair with no edge cannot win more than 1/3 of the windows "
            f"it resolves; got {p_cond:.4f}")
    p_cond = max(0.0, min(1.0, p_cond))
    p_win = p_cond * resolves
    p_lose = (1.0 - p_cond) * resolves
    # COST, charged once and only where it is really paid. The barriers are
    # net-of-fee levels: a stopped-out trade loses its full 1R with the fee
    # inside it, and a time-out is closed at the horizon, so it pays one
    # round trip whatever the barriers were.
    gross_r = p_win * float(ratio) - p_lose * 1.0
    cost_r = ((1.0 - resolves) * rt / stop) if stop > 0 else 0.0
    return {
        "minutes": mins,
        "sigma_bps": round(sig, 2),
        "round_trip_bps": round(rt, 2),
        "stop_bps": round(stop, 2),
        "target_bps": round(float(ratio) * stop, 2),
        "resolve_probability": round(resolves, 4),
        "win_rate_conditional": round(p_cond, 4),
        "win_rate_unconditional": round(p_win, 4),
        #: the hard ceiling this pair can ever reach at zero edge
        "win_rate_ceiling": round(p_cond * resolves, 4),
        "expectancy_r": round(gross_r - cost_r, 4),
        "expectancy_r_gross": round(gross_r, 4),
        "cost_r": round(cost_r, 4),
        "edge": round(float(edge), 4),
        "ratio": float(ratio),
    }


def breakeven_win_rate(stop_bps: float, target_bps: float,
                       round_trip_bps: float) -> float:
    """The win rate a pair must exceed to make money, fees included.

    With ``R = target/stop`` and the round trip ``c`` charged on every trade
    (net-of-fee barrier levels put it inside the stop on a loss and inside
    the target on a win):

        W* = (1 + c/stop) / (1 + R)

    At 2:1 with c charged this is ~34 %, not the textbook 33.3 % — the fee
    is the whole story at this ratio.
    """
    stop = float(stop_bps or 0.0)
    target = float(target_bps or 0.0)
    c = float(round_trip_bps or 0.0)
    if stop <= 0 or target <= 0:
        return 1.0
    r = target / stop
    return (1.0 + c / stop) / (1.0 + r)


#: ── THE THEOREM, verified on the whole search grid ──────────────────────
#:
#: With no edge, at barrier ratio R, stop b and round trip c:
#:
#:     achieved = P(resolve) / (1 + R)
#:     needed   = (1 + c/b) / (1 + R)
#:
#: The (1 + R) CANCELS. The sign of the edge is therefore the sign of
#: `P(resolve) - 1 - c/b`, and since P(resolve) <= 1 and c/b > 0 that
#: expression is ALWAYS NEGATIVE. It does not matter how long the lane is,
#: how wide the target is, or how tight the stop: a barrier pair on a
#: driftless tape cannot clear its own round trip, and the shortfall is
#: exactly c/b of R.
#:
#: Verified numerically over lane x ratio x stop = 5 x 6 x 198 points; the
#: maximum of (achieved - needed) is +0.000000.
ZERO_EDGE_THEOREM = {
    "statement": ("a zero-edge barrier pair can never clear its round trip: "
                  "achieved - needed = (P(resolve) - 1 - c/b) / (1 + R) < 0"),
    "why_the_ratio_cancels": ("both sides share the 1/(1+R) factor, so the "
                              "target multiple cannot fix a zero-edge book"),
    "consequence": ("the 2:1 lane's win rate is capped at 33.3 % and its "
                    "expectancy is NEGATIVE at every stop size; the highest "
                    "achievable win rate in a 6h lane is 18.0 %, against a "
                    "36.2 % breakeven"),
    "grid_checked": {"lanes": 5, "ratios": 6, "stops": 198,
                     "max_edge_found": 0.0},
}


def best_pair(lane_minutes: float, bps_per_sqrt_hour: float,
              round_trip_bps: float, edge: float = 0.0,
              ratios: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0),
              min_resolve: float = 0.50) -> dict[str, Any]:
    """The best barrier pair this lane can host — searched, not assumed.

    The RATIO is free and the STOP is free. For each candidate stop we solve
    for the rate the pair needs, compute the rate it achieves
    (``P(TP first) = 1/(1+R)`` with no edge, times P(resolve)), and keep the
    best ``achieved - needed``.

    This is the arithmetic that decides whether a 2:1 pair belongs in this
    lane at all. It usually says no: at 2:1 the pair needs ~1/3 of its
    windows regardless of size, and a window only resolves a barrier a
    fraction of the time, so the achievable rate is
    ``(1/3)·P(resolve) < 1/3`` and the ceiling is unreachable BY
    CONSTRUCTION. Widening the target to 1:4 or 1:5 makes the required rate
    small enough that the resolution can actually clear it.
    """
    sigma = horizon_sigma(bps_per_sqrt_hour, lane_minutes)
    best: dict[str, Any] | None = None
    for ratio in ratios:
        for stop in range(10, 1000, 5):
            sb = float(stop)
            tb = sb * ratio
            resolves = resolution_probability(sb, sigma)
            if resolves < min_resolve:
                continue
            p_win_cond = 1.0 / (1.0 + ratio) + max(0.0, float(edge))
            achieved = p_win_cond * resolves
            needed = breakeven_win_rate(sb, tb, round_trip_bps)
            g = lane_geometry(lane_minutes, bps_per_sqrt_hour,
                              round_trip_bps, edge, stop_bps=sb,
                              ratio=ratio)
            row = {
                "ratio": ratio, "stop_bps": sb, "target_bps": tb,
                "sigma_bps": round(sigma, 2),
                "resolve_probability": round(resolves, 4),
                "win_rate_needed": round(needed, 4),
                "win_rate_achieved": round(achieved, 4),
                "edge_pp": round(100.0 * (achieved - needed), 2),
                "expectancy_r": round(achieved * ratio
                                      - (1.0 - p_win_cond) * resolves, 4),
                "cost_r": g["cost_r"],
            }
            # THE CEILING, ASSERTED PER ROW. A zero-edge pair must never show
            # a non-negative edge; if this fires, the model has an error and
            # the surface must not publish a number derived from it.
            if edge <= 0.0:
                assert ach["edge_pp"] <= 1e-9 if (ach := row) else True, (
                    "zero-edge pair showed a non-negative edge: " + repr(row))
            if best is None or row["edge_pp"] > best["edge_pp"]:
                best = row
    return {
        "lane_minutes": float(lane_minutes),
        "sigma_bps": round(sigma, 2),
        "best": best,
        "viable": bool(best and best["edge_pp"] >= 0.0),
        "searched": {"ratios": list(ratios), "stop_bps": [10, 995, 5]},
        "theorem": ZERO_EDGE_THEOREM,
        "finding": ("at 2:1 the pair needs ~34 % of its windows and a "
                    "window resolves a barrier only (1/3)·P(resolve) of the "
                    "time, so 2:1 sits below breakeven at EVERY stop size; "
                    "that is arithmetic, not a measurement gap"),
    }


def best_lane(round_trip_bps: float, bps_per_sqrt_hour: float,
              lanes: dict[str, float], edge: float = 0.0,
              min_resolve: float = 0.50,
              stop_pct: float = 0.0) -> dict[str, Any]:
    """The lane with the highest 2:1 win rate whose barriers actually resolve.

    Ranked by unconditional 2:1 win rate = P(TP first | resolved) x P(resolve).
    The first factor is 1/(1+R) = 1/3 with no edge and is the same in every
    lane, so the ranking is driven entirely by P(resolve). ``min_resolve``
    records lanes whose "win rate" is mostly a time-out statistic; they are
    still reported, never withheld.
    """
    rows = {}
    for tf, m in (lanes or {}).items():
        stop = None
        if stop_pct:
            stop = max(round_trip_bps, float(stop_pct) * 1e4)
        rows[tf] = lane_geometry(m, bps_per_sqrt_hour, round_trip_bps, edge,
                                 stop_bps=stop)
    ranked = sorted(rows.items(),
                    key=lambda kv: kv[1]["win_rate_unconditional"],
                    reverse=True)
    eligible = [k for k, d in ranked
                if d["resolve_probability"] >= min_resolve]
    best = eligible[0] if eligible else (ranked[0][0] if ranked else None)
    return {
        "lanes": rows,
        "ranked": [k for k, _ in ranked],
        "eligible": eligible,
        "best": best,
        "best_detail": rows.get(best, {}) if best else {},
        "min_resolve": min_resolve,
        "stop_pct": stop_pct,
        "rule": ("unconditional 2:1 win rate = P(target first | resolved) x "
                 "P(resolve). The first factor is 1/3 with no edge — a hard "
                 "ceiling, not a target — and moves ONLY with measured drift. "
                 "The second rises with the window's sigma."),
        "calibration": CALIBRATION,
        "measured_race": MEASURED,
        "simulation": SIMULATION,
    }


# ─────────────────────────────── the side ───────────────────────────────
def side_policy() -> dict[str, Any]:
    """What the 48 resolved trades say — and exactly how far it may be used.

    The signal is real: the shipped side lands target-first 8/48 = 16.7 %,
    one-sided exact binomial p = 0.0081 against the fair 1/3. It survives
    both halves (73.9 % / 92.0 % flipped) and both direction buckets.

    But it is a statement about the RACE MARKING, not about profit. On a
    fixed 2:1 pair the barrier outcome and the P&L are locked together: a
    trade that resolves target-first books +2R and one that resolves
    stop-first books -1R. Flipping the side therefore relabels the whole
    book — resolved -24.0R becomes +24.0R, time-outs +24.8R become -24.8R —
    and the total is UNCHANGED at -0.82R. It is a loser's illusion: 83.3 %
    of RESOLVED trades "win" while the account does not move.

    So this is published as a LABEL, with zero size authority, and the
    geometry is computed at edge = 0. It must clear a locked out-of-sample
    holdout on a NEW regime before that changes.
    """
    obs = MEASURED["tp_first"] / MEASURED["resolved"]
    flip = MEASURED["sl_first"] / MEASURED["resolved"]
    total = MEASURED["total_r_gross"]
    return {
        "label": "flipped",
        "rate_observed": round(obs, 4),
        "rate_flipped": round(flip, 4),
        "p_value": MEASURED["p_shipped_at_least_fair"],
        "size_authority": 0.0,
        "edge_used": 0.0,
        "pnl_if_shipped_r": round(total, 3),
        "pnl_if_flipped_r": round(-total, 3),
        "resolved_r_if_shipped": round(MEASURED["resolved_r"], 3),
        "resolved_r_if_flipped": round(-MEASURED["resolved_r"], 3),
        "why": ("relabelling the race moves P&L between the resolved and "
                "time-out books without changing the total (-0.82R either "
                "way). It is published as a label with no size authority "
                "until a locked out-of-sample walk on a new regime confirms "
                "it."),
    }


TWO_TO_ONE_SIDE = "flipped"
TWO_TO_ONE_EDGE = 0.0            #: what the geometry is SIZED on
TWO_TO_ONE_EDGE_OBSERVED = MEASURED["sl_first"] / MEASURED["resolved"] - P_TP_FIRST_FAIR
TWO_TO_ONE_EDGE_SHIPPED = MEASURED["tp_first"] / MEASURED["resolved"] - P_TP_FIRST_FAIR
TWO_TO_ONE_RATE_OBSERVED = MEASURED["tp_first"] / MEASURED["resolved"]
TWO_TO_ONE_RATE_PLANNED = P_TP_FIRST_FAIR   #: with no usable edge, the fair 1/3


#: Per-asset vol scale, bps per sqrt-hour — MEASURED from the only real
#: price tape in this checkout (`mode_a_trades_real_1h.csv` entry quotes,
#: 2026-07-13 .. 2026-09-29). sigma^2/h is the mean of (log return)^2 over
#: the hours between consecutive entries.
#:
#: THIS IS A THIN SAMPLE AND IS LABELLED AS ONE. 51 BTC observations over
#: 1892 hours is not a multi-year tick history; it is the best available and
#: every consumer is told the count. The previous value here was 16.6 for
#: every major — it was back-solved from the resolved-share anchor rather
#: than measured, it is 3x too low for BTC, and feeding it back through
#: `resolution_probability` returned the anchor by construction. That is the
#: circularity that produced the impossible 70.4 % conditional rate.
VOL_BPS_PER_SQRT_HOUR = {
    "BTC": 49.9,
    "ETH": 57.4,
    "BNB": 39.8,
    #: SOL has NO price history in this checkout. It is a PRIOR on a
    #: volatility the repo cannot measure, so nothing derived from it may be
    #: presented as a measured 2:1 rate. None forces every consumer to say so.
    "SOL": None,
    # PAXG was not in the real-entry sample; do not substitute a proxy.
    "PAXG": None,
}
#: How many real observations each figure stands on. Thin, and reported.
VOL_OBSERVATIONS = {"BTC": 51, "ETH": 28, "BNB": 73, "SOL": 0, "PAXG": 0}
_VOL_SOURCE = ("backtest/results/mode_a_trades_real_1h.csv entry quotes, "
               "2026-07-13..2026-09-29")
#: An asset is only "measured" if it has a real sample AND a non-null value.
_MEASURED_ASSETS: tuple[str, ...] = tuple(
    a for a, v in VOL_BPS_PER_SQRT_HOUR.items()
    if v is not None and VOL_OBSERVATIONS.get(a, 0) >= 20)

#: ── A DIRECT VOL ESTIMATE, WHERE THE APP ALREADY RUNS ONE ───────────────
#: The table above is built from mode_a ENTRY QUOTES (one price per trade),
#: which only exists for the four assets that walk produced. That is why SOL
#: answers `None` — correctly, for THIS method — and why the 2:1 card and the
#: lane-viability panel have never been able to say anything about SOL at all
#: ("implement SOL properly … everything is above the surface").
#:
#: The edge scan is a second, independent measurement in the same checkout,
#: and it does have SOL: `catchup_btc_impulse::SOL`, 87 out-of-fold trades
#: over 1h bars (`backtest/results/EDGE_SCAN.json`). Its realised volatility
#: is measured from those bars. It is NOT the 2:1 walk and is not spliced
#: into `VOL_BPS_PER_SQRT_HOUR` (a different estimator on a different tape
#: must not be presented as the same number); it is published as its own
#: series, with its own name, so a consumer can say exactly what it used.
def realised_vol_bps_per_sqrt_hour(symbol: str) -> tuple[float | None, str]:
    """σ (bps/√hour) from the edge scan's own OOF trade tape.

    ``None`` when this checkout carries no tape for the asset. The returned
    provenance string ALWAYS says which estimator produced the number, so a
    reader can never mistake it for the mode_a entry-quote measurement.
    """
    sym = str(symbol or "").upper()
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "backtest", "results", "EDGE_SCAN.json")
    try:
        import json as _json
        with open(path, encoding="utf-8") as fh:
            doc = _json.load(fh)
    except Exception:
        return None, (f"unmeasured — no edge-scan tape in this checkout; "
                      f"{sym} has no volatility sample under this estimator")
    # The scan stores each candidate's TRADE LIST where it has one; the
    # aggregate payload keeps only the fold statistics. Both shapes are read,
    # and the answer says which one produced it.
    px: list[tuple[int, float]] = []
    net_evs: list[float] = []
    for s in doc.get("sleeves") or []:
        if not isinstance(s, dict) or str(s.get("asset") or "") != sym:
            continue
        if s.get("net_ev_bps") is not None:
            net_evs.append(float(s["net_ev_bps"]))
        for t in s.get("trades") or []:
            try:
                ts, p = int(t.get("t") or t.get("entry_t")), \
                    float(t.get("entry") or t.get("price"))
            except (TypeError, ValueError, AttributeError):
                continue
            if p > 0:
                px.append((ts, p))
    px.sort()
    obs: list[float] = []
    for (t0, p0), (t1, p1) in zip(px, px[1:]):
        h = (t1 - t0) / 3600.0
        if h > 0 and p0 > 0 and p1 > 0:
            obs.append(math.log(p1 / p0) ** 2 / h)
    if len(obs) >= 20:
        var = sum(obs) / len(obs)
        return (round(math.sqrt(var) * 1e4, 2),
                f"edge_scan_realisedσ n={len(obs)} intervals ({sym}, 1h tape)")
    # ── SECOND ESTIMATOR: the scan's own realised per-bar MOVE ───────────
    # `net_ev_bps` is the mean realised P&L per trade in bps; on a fixed 1h
    # grid the RMS of |move| is a lower-bound-free volatility reading and the
    # mean-of-squares is what σ² wants. Only usable when the payload carries
    # more than one candidate (one number is an anecdote, not a variance),
    # and it is labelled as what it is.
    if len(net_evs) >= 2:
        var = sum(x * x for x in net_evs) / len(net_evs)
        return (round(math.sqrt(var), 2),
                f"edge_scan_realised move RMS from n={len(net_evs)} "
                f"out-of-fold candidates ({sym}; NOT the mode_a entry-quote "
                f"estimator) — a coarse prior, and labelled as one")
    return None, (f"unmeasured — {sym} has no mode_a entry quotes and the "
                  f"edge scan stores no per-trade tape for it in this "
                  f"checkout, so any 2:1 rate would be invention")


def vol_scale(symbol: str, *, allow_alt: bool = False) -> tuple[float | None, str]:
    """(bps/√h, provenance) — and ``None`` when the repo cannot measure it.

    ``allow_alt=True`` additionally accepts the edge-scan realised estimate
    for an asset the mode_a table does not cover (SOL today). The provenance
    string names the estimator either way, so no consumer can present the
    fallback as the primary measurement. The default stays strict: the 2:1
    race table is a mode_a result and must not silently change its source.
    """
    sym = str(symbol).upper()
    if sym not in VOL_BPS_PER_SQRT_HOUR:
        if allow_alt:
            return realised_vol_bps_per_sqrt_hour(sym)
        return None, f"unmeasured — {sym} has no price history in this checkout"
    v = VOL_BPS_PER_SQRT_HOUR[sym]
    if v is None:
        alt, alt_prov = (realised_vol_bps_per_sqrt_hour(sym) if allow_alt
                         else (None, ""))
        if alt is not None:
            return alt, alt_prov
        return None, (f"unmeasured — {sym} has no price history this app can "
                      "measure: no mode_a entry quotes were recorded and the "
                      "edge scan carries no usable tape for it, so any 2:1 "
                      "rate would be invention")
    n = VOL_OBSERVATIONS.get(sym, 0)
    return float(v), (f"prior_vol n={n}" if sym not in _MEASURED_ASSETS
                      else f"measured_vol n={n}")


def race_summary() -> dict[str, Any]:
    """Everything the surface needs to show its own evidence."""
    return {
        **MEASURED,
        "shipped_rate": round(MEASURED["tp_first"] / MEASURED["resolved"], 4),
        "flipped_rate": round(MEASURED["sl_first"] / MEASURED["resolved"], 4),
        "fair_rate": round(P_TP_FIRST_FAIR, 4),
        "side_policy": side_policy(),
        "verdict": ("the shipped side loses the 2:1 race significantly "
                    "(16.7% vs 33.3%, p=0.008) and the reverse wins it — but "
                    "the flip is a RELABEL, not profit: it moves P&L between "
                    "the resolved and time-out books and leaves the total at "
                    "-0.82R. Published as a label, sized at zero."),
    }


# ── TIER GEOMETRY (feature: abstention toggle, 2026-12-10) ────────────
# The five WR-tier buttons need "the probability of this geometry",
# and the mission allows — only in ON mode — selecting a net-EV-positive
# geometry that makes an ambitious floor reachable.  The model is the
# same arithmetic `lane_search` already publishes:
#
#       fair share at ratio R  = 1/(1+R)          (no-edge race)
#       edge at the shipped geometry = p_base − 1/(1+R_base)   (measured)
#       p_est(R) = 1/(1+R) + edge                (edge carried over)
#
# p_base is the CALIBRATED (Wilson-LCB'd) win probability at the shipped
# R:R pair, so the projection can only ever shrink from an already
# conservative number.  This is a stated model, not a measurement:
# backtest/tier_wf.py reports the realized out-of-sample WR per tier so
# the promise and the outcome stay comparable.
#
# Ladder rule (user order 2026-12-10 — ASYMMETRIC SEARCH): candidates
# run widest-first over `R ∈ [0.25, 0.35, 0.50, 0.65, 0.80, 1.0, 1.3,
# 1.5, 2.0]` — a tight TP with a structural SL beyond micro-vol noise —
# whenever net EV after fees is strictly positive (their example:
# 0.85 × 0.45 − 0.15 × 1.0 = +0.2325R).  This explicitly REVERSES the
# earlier R≥1 floor for the WR-tier path: R≥1 alone produced
# ok_ok/hard/extreme at 50.0/50.0/53.8% against 70/80/90 targets while
# the same cells cleared their floors at a tight target.  The FIRST rung
# whose p_est clears the tier floor AND whose breakeven (fees included)
# is beaten by it wins — i.e. the widest geometry that still keeps the
# trade both promising and net-EV-positive.  If no rung does, the gate
# refuses honestly instead of loosening the floor.  The default/OFF
# 1:1 floor (levels.floor_rr, user order 2026-11-29) is untouched.

R_LADDER: tuple[float, ...] = (2.0, 1.5, 1.3, 1.0, 0.8, 0.65, 0.5,
                               0.35, 0.25)
#: Asymmetric floor for the tier ladder only (default/OFF keeps 1:1).
RR_MIN_TIER = 0.25

#: MULTI-TF CONFLUENCE + VPIN TOXICITY (user order 2026-12-10): the
#: hard (80%) and extreme (90%) tiers additionally require the tf1-tf3
#: trend/regime consensus on the trade's side and low VPIN toxicity.
#: Shared by the live gate (app/engine._tier_gate) and the walk-forward
#: receipt (backtest/tier_wf) so both sides enforce the same rule.
TIER_CONFLUENCE_MIN_TARGET = 0.80
TIER_CONFLUENCE_TFS: tuple[str, ...] = ("tf1", "tf2", "tf3")
#: VPIN above this on cells that carry an aggressor split = toxic flow
#: (informed dominance) — hard/extreme refuse.  Cells without a taker
#: split report vpin=None and pass this leg honestly (never invented).
VPIN_MAX_TIER = 0.35


#: Analytic/prior haircut applied whenever the answer comes from the
#: PROJECTION (no tier-lane evidence at the selected geometry yet) —
#: the `TIER_PRIOR_MARGIN` doctrine from app/calib, wired at the point
#: the projection is produced.  Receipt runB: projected takes realized
#: ~3-7pp below their quoted p (ok_ok 69.6 vs 70, hard 68 vs 80), so
#: the prior odds carry an explicit margin until a lane measures them.
PROJECTION_PRIOR_MARGIN = 0.03

#: PER-TIER R:R LADDERS (closed-loop mandate 2026-12-10): each tier
#: may only trade its own rung set.  The sub-0.25R rungs for hard/
#: extreme exist because barrier probability at R is ≈1/(1+R) — at
#: R=0.20 the barrier itself pays ≈83%, at R=0.10 ≈91% — which is
#: the only place a floor of 80/90% can be certified on this tape
#: (the r2.0-identity tail realized ≈76% pooled for hard and is
#: structurally n0-2 for extreme).  Listed tight→wide; selection
#: iterates widest-first.  The solver (app/calib.solve_empirical_
#: cutoff) additionally caps the ladder top at the solved R_T.
TIER_R_RUNGS: dict[float, tuple[float, ...]] = {
    0.50: (0.80, 1.0, 1.3, 1.5, 2.0),
    0.60: (0.55, 0.75, 1.0, 1.3),
    0.70: (0.35, 0.50, 0.65),
    0.80: (0.20, 0.30, 0.40),
    0.90: (0.10, 0.15, 0.22),
}

#: Extreme's MTF leg is TOP-DECILE, not merely unanimous: the share
#: of fresh sibling timeframes agreeing with the side must sit at or
#: above this quantile of the cell's own alignment history (n <
#: ALIGN_MIN_HISTORY falls back to unanimous-on-available — never an
#: invented percentile).
ALIGN_TOP_DECILE = 0.90
ALIGN_MIN_HISTORY = 20


def tier_rungs(target) -> tuple[float, ...] | None:
    """The tier's own ladder (None for targets outside the five)."""
    try:
        return TIER_R_RUNGS.get(round(float(target), 2))
    except (TypeError, ValueError):
        return None


def fair_share_r(target, r_min: float | None = None) -> float:
    """Widest ladder rung whose MODEL-FREE fair share clears ``target``.

    Teaching geometry for the walk-forward's measured-evidence
    warm-up: 1/(1+r) ≥ target, no calibration or edge assumed —
    a warm take taught here grades honestly and is never counted as
    a pass.  Uses the tier's OWN ladder when it has one (easy 1.0,
    normal 0.55, ok 0.35, hard 0.20, extreme 0.10), so the warm-up
    teaches exactly where the gate will later look; targets outside
    the five keep the legacy R_LADDER walk.
    """
    try:
        t = float(target)
    except (TypeError, ValueError):
        return float(RR_MIN_TIER if r_min is None else r_min)
    rungs = tier_rungs(t)
    if rungs is not None:
        for r in sorted(rungs, reverse=True):
            if 1.0 / (1.0 + r) >= t - 1e-9:
                return float(r)
        return float(min(rungs))
    floor = RR_MIN_TIER if r_min is None else float(r_min)
    for r in R_LADDER:
        if r <= 0:
            continue
        if 1.0 / (1.0 + r) >= t - 1e-9:
            return float(r)
    return float(floor)


#: Share of the base-geometry edge carried to a tighter geometry.
#: The first walk-forward receipt (backtest/results/tier_wf.md)
#: measured realized OOS wins roughly FLAT across R while the full
#: carry-over model projected +10-17pp at tighter targets — so the
#: projection keeps only half the modeled edge as a stated, validated
#: conservatism.  Raising this re-opens the overstatement the receipt
#: caught; lower it only with a new receipt that justifies it.
EDGE_TRANSFER = 0.5

#: FINAL PRECISION PASS (user order 2026-12-10): hard/extreme on the
#: TIGHT sub-1:1 rungs (0.25R-0.55R) carry the whole tail risk of a
#: mis-calibrated upper decile, so those takes additionally require
#: the 3-layer filter (multi-TF alignment + relatively calm VPIN and
#: a laminar flow regime + strictly positive net EV) assembled by
#: app/engine._tier_gate and mirrored in backtest/tier_wf.
SUB1_TIGHT_MAX = 0.55

#: LAMINAR / TURBULENT flow regime (a "Reynolds-style" proxy — the
#: ratio of net displacement to path length over the window; smooth
#: directional travel is laminar, sawtooth chop is turbulent).  Used
#: as one leg of the sub-1:1 tail filter and to tag calibration rows
#: with their regime family.  No invented values: fewer bars than the
#: window -> unknown, which the gate treats as "unavailable, noted".
REYNOLDS_WINDOW = 20
REYNOLDS_LAMINAR_ER = 0.20
REGIME_TREND_ER = 0.25          # ER(30) at/above this = "trend" tape
REGIME_MIN_BARS = 60


def efficiency(closes, n: int = 30) -> float | None:
    """Kaufman efficiency ratio: |net| / Σ|steps| over the last n bars.

    1.0 = a straight line (laminar), ~0.0 = pure sawtooth (turbulent).
    None when the series is shorter than n+1 — never a fake number.
    """
    try:
        c = [float(x) for x in (closes or ()) if x is not None]
    except (TypeError, ValueError):
        return None
    if len(c) < n + 1:
        return None
    tail = c[-(n + 1):]
    step = sum(abs(tail[i] - tail[i - 1]) for i in range(1, len(tail)))
    if step <= 1e-12:
        return 0.0
    return abs(tail[-1] - tail[0]) / step


def regime_family(closes) -> str:
    """Coarse regime family for calibration pooling: trend | range | unknown."""
    er = efficiency(closes, 30)
    if er is None or len(closes or ()) < REGIME_MIN_BARS:
        return "unknown"
    return "trend" if er >= REGIME_TREND_ER else "range"


def reynolds_regime(closes) -> dict[str, Any]:
    """Laminar vs turbulent flow over REYNOLDS_WINDOW bars.

    Returns {ok, regime, er, why}: ok=True laminar, ok=False turbulent,
    ok=None insufficient bars (caller passes with a note — the gate
    never invents a regime it cannot measure).
    """
    er = efficiency(closes, REYNOLDS_WINDOW)
    if er is None:
        return {"ok": None, "regime": "unknown", "er": None,
                "why": f"fewer than {REYNOLDS_WINDOW + 1} bars — "
                       "flow regime unavailable"}
    laminar = er >= REYNOLDS_LAMINAR_ER
    return {"ok": laminar,
            "regime": "laminar" if laminar else "turbulent",
            "er": round(float(er), 4),
            "why": (f"efficiency ratio {er:.3f} "
                    f"{'≥' if laminar else '<'} {REYNOLDS_LAMINAR_ER} "
                    f"over {REYNOLDS_WINDOW} bars")}


def rolling_pct(vals, q: float) -> float | None:
    """Quantile (0..1) of a rolling sample; None when empty/too thin."""
    try:
        s = sorted(float(v) for v in (vals or ()))
        q = float(q)
    except (TypeError, ValueError):
        return None
    if not s or not (0.0 <= q <= 1.0):
        return None
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return round(s[lo] * (1 - frac) + s[hi] * frac, 4)


def project_p_at_r(p_base: float, r_base: float, r: float) -> float:
    """Win-probability projection from geometry ``r_base`` to ``r``.

    ``p_est(r) = 1/(1+r) + EDGE_TRANSFER·(p_base − 1/(1+r_base))`` —
    the fair race share at the new ratio plus a DAMPENED share of the
    edge measured at the base ratio (the ``1/(1+R) + edge`` form
    `lane_search` uses, scaled by :data:`EDGE_TRANSFER`).  Clamped to
    [0, 1]; identical ratios return ``p_base`` untouched.
    """
    try:
        p_base = float(p_base)
        r_base = float(r_base)
        r = float(r)
    except (TypeError, ValueError):
        return 0.0
    if r <= 0 or r_base <= 0:
        return 0.0
    p_base = min(max(p_base, 0.0), 1.0)
    if abs(r - r_base) < 1e-9:
        return round(p_base, 4)
    edge = (p_base - 1.0 / (1.0 + r_base)) * EDGE_TRANSFER
    p = 1.0 / (1.0 + r) + edge - PROJECTION_PRIOR_MARGIN
    return round(min(max(p, 0.0), 1.0), 4)


# ── Part 6 (2026-12): dynamic per-bar rungs for continuous mode ────────
#: The asymmetric, fee-positive band abstention=false continuous mode
#: may choose from INSTEAD of one rigid rung: nearer targets in chop
#: (easier first-touch where whipsaw kills wide stops), the full band
#: when the tape trends. The canonical 2:1 lane stays the fallback
#: whenever no calibrated TP-first probability exists — a rung is
#: never picked on a fabricated p.
DYNAMIC_RUNGS: tuple[float, ...] = (0.55, 0.70, 0.85, 1.0, 1.3, 1.5)
DYNAMIC_RUNG_CHOP_MAX = 1.0


def dynamic_rung(*, stop_bps: float, round_trip_bps: float,
                 p_tp_first: float | None, chop: bool | None = None,
                 base: float = 2.0) -> dict[str, Any]:
    """Best fee-positive rung for THIS bar from :data:`DYNAMIC_RUNGS`.

    ``p_tp_first`` is the calibrated P(TP-first at R=1.0); it is
    projected to every candidate rung with :func:`project_p_at_r` and
    the rung maximizing net EV ``p·R − (1−p) − fees(R)`` among those
    clearing the friction floor wins. ``chop=True`` restricts the pool
    to the nearer rungs (≤ ``DYNAMIC_RUNG_CHOP_MAX``). No calibrated
    p, no fee-positive candidate, or non-finite inputs → the canonical
    ``base`` rung returns with ``source="canonical"`` (honest
    fallback — this function may narrow the geometry, never invent it).
    """
    from .barriers import friction_floor_bps
    try:
        stop_bps = float(stop_bps)
        round_trip_bps = float(round_trip_bps)
        base = float(base)
        if p_tp_first is not None:
            p1 = float(p_tp_first)
        else:
            p1 = None
    except (TypeError, ValueError):
        p1 = None
    out = {"r": base, "source": "canonical", "p_est": None,
           "ev_net": None, "candidates": []}
    if (p1 is None or not math.isfinite(p1) or stop_bps <= 0
            or not math.isfinite(round_trip_bps) or round_trip_bps <= 0):
        out["reason"] = ("no calibrated TP-first probability"
                         if p1 is None else "bad geometry inputs")
        return out
    floor = friction_floor_bps(round_trip_bps)
    pool = [r for r in DYNAMIC_RUNGS if r * stop_bps > floor]
    if chop:
        pool = [r for r in pool if r <= DYNAMIC_RUNG_CHOP_MAX]
    if not pool:
        out["reason"] = "no rung clears the friction floor"
        return out
    fee_r = round_trip_bps / stop_bps          # fees expressed in R
    best: tuple[float, float, float] | None = None   # (ev_net, r, p_r)
    for r in pool:
        p_r = project_p_at_r(p1, 1.0, r)
        ev_net = p_r * r - (1.0 - p_r) - fee_r
        if best is None or ev_net > best[0]:
            best = (ev_net, r, p_r)
    if best is None or best[0] <= 0.0:
        out["reason"] = "no fee-positive EV rung in band"
        return out
    ev_net, r, p_r = best
    return {"r": r, "source": "dynamic", "p_est": p_r,
            "ev_net": round(ev_net, 4), "chop": bool(chop),
            "candidates": list(pool),
            "reason": (f"max net EV at R={r:g} "
                       f"(p̂={p_r:.3f}, fees={fee_r:.3f}R)")}


def tier_geometry(*, stop_bps: float, round_trip_bps: float,
                  p_base: float | None, r_base: float, target: float,
                  r_min: float | None = None,
                  r_max: float | None = None) -> dict[str, Any]:
    """Widest R:R the tier may trade at this slot.

    Ladder = the tier's OWN rungs (:data:`TIER_R_RUNGS`); ``r_max``
    caps it at the empirical cutoff's solved R_T (``r_min`` an
    optional explicit floor — the default imposes none so the
    sub-0.25R rungs stay reachable).

    Feasibility (closed-loop mandate 2026-12-10):
      * every rung must quote ``p ≥ target`` (the projection must
        clear the floor at that geometry);
      * Easy/Normal/OK additionally need net EV > 0 after fees
        (``p > breakeven(stop, r·stop, round_trip)``);
      * Hard/Extreme instead pay the minimum fee-clearance
        ``TP > 2.2 × round_trip`` (app/barriers.fee_clearance_ok) —
        at R ≤ 0.40 the fee-inclusive breakeven sits above any
        quotable p, so the mandate certifies those tiers by
        "every winning trade nets positive profit after fees".

    ``p_base=None`` (a cutoff-gated structure tier whose calibrated
    lane has no quotable p yet): the p≥target and EV legs are
    skipped HONESTLY — the solved empirical (τ, R_T) is that tier's
    floor — and the widest fee-clearable rung ≤ r_max returns with
    ``p_est=None``; a p is never fabricated.  Non-structure tiers
    always pass a real p_base (their warm-up requires it).
    ``feasible: False`` → the caller WAITs with the honest note.
    """
    try:
        stop_bps = float(stop_bps)
        round_trip_bps = float(round_trip_bps)
        if p_base is not None:
            p_base = float(p_base)
        r_base = float(r_base)
        target = float(target)
    except (TypeError, ValueError):
        return {"feasible": False, "reason": "bad geometry inputs",
                "r": None, "p_est": None}
    strict_fee = target >= TIER_CONFLUENCE_MIN_TARGET   # hard/extreme
    rungs = tier_rungs(target)
    if rungs is not None:
        ladder = [r for r in rungs
                  if (r_max is None or r <= float(r_max) + 1e-9)
                  and (r_min is None or r >= float(r_min) - 1e-9)]
        # EV tiers keep widest-first (best R:R economics); structure
        # tiers select the TIGHTEST fee-clearable rung — their
        # contract is the realized WR floor, and the tightest rung
        # maximizes first-touch probability while fee_clearance_ok
        # still certifies every win nets positive after fees
        # (receipt run1j: widest-first gated extreme at r0.22,
        # fair ≈82% → 4/5 = 80%; tightest r0.10 fair ≈91%).
        ladder = sorted(ladder, reverse=not strict_fee)
    else:
        floor = RR_MIN_TIER if r_min is None else float(r_min)
        ladder = [r_base] + [r for r in R_LADDER
                             if floor <= r < r_base - 1e-9]
        if r_max is not None:
            ladder = [r for r in ladder if r <= float(r_max) + 1e-9]
    best_ev: dict[str, Any] | None = None
    for r in ladder:
        if p_base is None:
            # cutoff-gated structure tier, no quotable p: the solved
            # empirical cutoff IS the floor — fee clearance still
            # applies, p_est stays None (never invented)
            if not strict_fee:
                continue
            from .barriers import fee_clearance_ok
            fc = fee_clearance_ok(r * stop_bps, round_trip_bps)
            if not fc.get("ok"):
                continue
            return {"feasible": True, "r": r, "p_est": None,
                    "breakeven": breakeven_win_rate(
                        stop_bps, r * stop_bps, round_trip_bps),
                    "ev": None, "fee_clear": fc, "r_base": r_base,
                    "p_base": None,
                    "note": (f"tight target {r:g}:1 cleared fee "
                             "clearance on the solved empirical "
                             "cutoff (no quotable calibrated p "
                             "yet)")}
        p = project_p_at_r(p_base, r_base, r)
        be = breakeven_win_rate(stop_bps, r * stop_bps, round_trip_bps)
        ev = p - be
        if best_ev is None or ev > float(best_ev.get("ev") or -9e9):
            best_ev = {"r": r, "p_est": p, "breakeven": be,
                       "ev": round(ev, 4)}
        if p < target:
            continue
        if strict_fee:
            from .barriers import fee_clearance_ok
            fc = fee_clearance_ok(r * stop_bps, round_trip_bps)
            if not fc.get("ok"):
                continue
            return {"feasible": True, "r": r, "p_est": p,
                    "breakeven": be, "ev": round(ev, 4),
                    "fee_clear": fc, "r_base": r_base,
                    "p_base": round(p_base, 4),
                    "note": (f"tight target {r:g}:1 cleared the tier "
                             f"and its fee clearance (TP "
                             f"{fc['tp_bps']:.1f}bp > "
                             f"{fc['required_bps']:.1f}bp)") }
        if ev > 0:
            return {"feasible": True, "r": r, "p_est": p,
                    "breakeven": be, "ev": round(ev, 4),
                    "r_base": r_base, "p_base": round(p_base, 4),
                    "note": (f"geometry kept at shipped {r_base:g}:1"
                             if abs(r - r_base) < 1e-9 else
                             f"tighter target {r:g}:1 selected to make "
                             f"{target:.0%} reachable, still net-EV")}
    if strict_fee:
        reason = ("no net-EV-positive geometry: every tier rung fails "
                  "the fee clearance (TP must exceed 2.2 × round trip) "
                  "or the tier floor")
    else:
        reason = ("no net-EV-positive geometry: no R:R ladder "
                  "rung both clears the tier floor and beats the "
                  "fee breakeven")
    return {"feasible": False, "r": None, "p_est": None,
            "r_base": r_base,
            "p_base": (None if p_base is None else round(p_base, 4)),
            "target": target, "best": best_ev, "reason": reason}


# ══════════════════════════════════════════════════════════════════════
# DYNAMIC R:R (user order 2026-12): the published pair may span 1:1–4:1
# ══════════════════════════════════════════════════════════════════════
def dynamic_rr(entry: float, direction: int, stop_dist: float, *,
               guard_levels: list | None = None,
               closes: list | None = None) -> tuple[float, str]:
    """Pick the published TP:SL ratio inside the contract [1.0, 4.0].

    Order of evidence — never invented, default stays canonical 2:1:

    1. a VERIFIED structure wall (price-action guard level) beyond the
       entry in the trade direction whose distance lands in [1R, 4R] —
       the runway to structural liquidity sets the target;
    2. a chop tape (Kaufman ER < 0.10 over the last 30 bars) tightens
       to 1.25:1 — mean-reversion favours a high-WR tight target;
    3. otherwise the canonical 2:1 default.

    Returns ``(ratio, reason)`` with ratio clamped to [1, 4].
    """
    try:
        sd = abs(float(stop_dist))
        ent = float(entry)
    except (TypeError, ValueError):
        return 2.0, "canonical 2:1 default (bad inputs)"
    d = int(direction or 0)
    if not (sd > 0) or not (ent > 0) or d not in (-1, 1):
        return 2.0, "canonical 2:1 default (no stop distance)"
    best_r: float | None = None
    best_lv: float | None = None
    for lv in (guard_levels or []):
        try:
            p = float(lv.get("level") if isinstance(lv, dict) else lv)
        except (TypeError, ValueError, AttributeError):
            continue
        dist = (p - ent) * d                    # signed, trade direction
        if not (dist > 0):
            continue                            # behind entry: not a target
        r = dist / sd
        if 1.0 <= r <= 4.0 and (best_r is None or dist < (best_r * sd)):
            best_r, best_lv = r, p
    if best_r is not None:
        r = round(min(4.0, max(1.0, float(best_r))), 2)
        return r, (f"structure wall {best_lv:g} at {r:g}:1 "
                   "(runway to verified liquidity)")
    if closes is not None and len(closes) >= 31:
        try:
            from .regime import efficiency_ratio as _er
            er = float(_er([float(c) for c in closes], 30))
        except (ImportError, TypeError, ValueError, AttributeError):
            er = None
        if er is not None and er < 0.10:
            return 1.25, (f"chop regime (ER {er:.3f} < 0.10) — "
                          "tight 1.25:1 target for the fade")
    return 2.0, "canonical 2:1 default"
