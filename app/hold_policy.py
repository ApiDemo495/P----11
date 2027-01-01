"""Certified hold policy — the live wiring of the BOTH-targets system.

Loads ``backtest/results/hold_wr.json`` (produced by ``backtest.hold``)
and exposes, per (asset, timeframe) cell:

  * the exact certified side rule (``mom525600``/``mom259200``/…, ``down``),
  * the decoupled TP/SL geometries — tight ROW geometry for the
    every-window first-touch grade and wide ERA geometry for the
    held position,
  * real per-side friction — §18.1 full Binance stack (commission 10
    + slippage + half-Roll spread per side → 28.9 / 29.8 / 31.0 /
    37.4 bps round trip; the artifact carries the exact numbers),
  * honest tier labels: ``HOLD-OUT VERIFIED`` (count from the shipped
    artifact),
    ``HOLDOUT ROWS · ERA n<3`` (BTC 247min, rows verified but a single
    holdout era), ``IN-SAMPLE SHADOW`` (BNB, single-year) / its
    ``HOLDOUT MISS`` variant, ``UNGRADEABLE / WARMUP``
    (1 h bars cannot resolve sub-hour windows),
  * measured win rate + Wilson interval (confidence source of truth).

Side semantics are byte-identical to ``backtest.hold.build_sides`` for
every non-logistic candidate (the certified selection never picked an
``lr_*`` composite) — ``tests/test_hold_live.py`` enforces ZERO parity
mismatches against ``backtest.hold`` on shared bar arrays, including the
era simulation and row settlement rules.

Every window is analysed (full coverage, no abstention): partial
history falls back to ``up`` exactly like the benchmark's documented
warmup rule, reported through ``meta["warmup"]`` so the UI can say so.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import json
import math
import os
import threading
import time
from bisect import bisect_left
from typing import Any

import numpy as np

from .config import TIMEFRAMES

DEFAULT_HOLD_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "hold_wr.json")

TF_BY_MIN = {v["minutes"]: k for k, v in TIMEFRAMES.items()}
TF_MINUTES = {k: int(v["minutes"]) for k, v in TIMEFRAMES.items()}
# sides certified by the selection (hold.py MOM_GRID ∪ LONG_MOM_MIN etc.)
_MOM_MINUTES = tuple(range(15, 45 * 60 + 1, 15)) + (
    7200, 10080, 14400, 43200, 129600, 259200, 525600)

#: The graded barrier distances (median stop / target per cell). The
#: certified hold_wr.json carries k, m and the win rates but NOT the
#: barrier bps, so asking it "does this target pay for the round trip"
#: can only ever answer "unknown".
REREG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "wr_rereg_5m.json")

_lock = threading.RLock()
_DOC: dict[str, dict] = {}
_PATH = ""
_REREG: dict[str, dict] | None = None


def _load_doc(path: str | None = None) -> dict[str, dict]:
    global _DOC, _PATH
    with _lock:
        p = path or os.environ.get("HOLD_WR_PATH") or DEFAULT_HOLD_PATH
        if _DOC and p == _PATH:
            return _DOC
        try:
            with open(p, encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            # record absent/unreadable → the legacy mandate fallback
            # owns the cells (tests pin this path too)
            doc = {}
        _DOC = {k: v for k, v in doc.items() if isinstance(v, dict)}
        _PATH = p
        return _DOC


def reload(path: str | None = None) -> dict[str, dict]:
    """Drop the cache and re-read (tests use this with HOLD_WR_PATH)."""
    global _DOC, _PATH
    with _lock:
        _DOC, _PATH = {}, ""
    return _load_doc(path)


def cell(symbol: str, tf: str) -> dict | None:
    """Raw hold_wr cell record for (asset, tf), or None if unknown."""
    if tf not in TF_MINUTES:
        return None
    doc = _load_doc()
    return doc.get(f"{symbol}|{TF_MINUTES[tf]}")


def known_cells() -> list[tuple[str, str]]:
    from .config import SYMBOL_ORDER, TF_ORDER
    # Derived from the ONE asset/lane definition, so removing an asset can
    # never leave a phantom cell behind here (it previously listed six
    # assets by hand).
    return [(s, t) for s in SYMBOL_ORDER for t in TF_ORDER]


def nearest_measured(symbol: str, tf: str) -> dict | None:
    """The closest walked lane for this asset, and why it is NOT borrowed.

    On 2026-11-28 the board grouped most of its cells as "UNGRADEABLE /
    WARMUP" and left it there. The tier was honest but the reason attached
    only to the cell detail, not to the gap: the ARTIFACT does hold a walk
    for this asset at a NEIGHBOURING duration (22 / 44 / 130 / 247 minutes),
    and for SOL it holds nothing at all because the walk was run when the
    fourth asset was PAXG. Either way a reader is owed the difference
    between "never walked" and "walked next door, and not reused".

    Returns ``{asset, tf_min, tf, win_rate, same_asset, note}`` or None when
    this asset has no walked lane whatsoever.
    """
    doc = _load_doc()
    want = TF_MINUTES.get(tf)
    if not want or not doc:
        return None
    best = None
    for key, rec in doc.items():
        try:
            sym, mins = key.split("|")
            mins = int(mins)
        except (ValueError, AttributeError):
            continue
        if sym != symbol:
            continue
        d = abs(mins - want)
        if best is None or d < best[0]:
            best = (d, mins, rec)
    if best is None:
        return {"asset": symbol, "tf_min": None, "same_asset": False,
                "win_rate": None,
                "note": (f"the certified artifact carries NO row for {symbol} "
                         f"at any duration — it was walked when this slot "
                         f"held a different asset, and no numbers from the "
                         f"removed asset are borrowed here")}
    _d, mins, rec = best
    try:
        _wr = ((rec.get("targets") or {}).get("holdout") or {}).get("row_wr")
    except AttributeError:
        _wr = None
    return {"asset": symbol, "tf_min": mins,
            "tf": next((t for t, m in TF_MINUTES.items() if m == mins), None),
            "same_asset": True, "win_rate": _wr,
            "note": (f"the artifact DOES hold a {mins}-minute walk for "
                     f"{symbol} (hold-out row WR "
                     f"{(100 * _wr):.1f} %) — it is not borrowed for this "
                     f"{want}-minute window, because a hit rate measured on "
                     f"one window is not a hit rate for another: the "
                     f"resolution frequency, the cost per trade and the "
                     f"stop in σ units all differ"
                     if _wr is not None else
                     f"the artifact holds a {mins}-minute walk for {symbol}, "
                     f"not a {want}-minute one")}


def tier_counts() -> dict[str, int]:
    out: dict[str, int] = {}
    for symbol, tf in known_cells():
        t = tier(symbol, tf)
        out[t] = out.get(t, 0) + 1
    return out


# ─────────────────────────────── tiers ───────────────────────────────
TIER_HOLDOUT = "HOLD-OUT VERIFIED"
TIER_ROWS_ONLY = "HOLDOUT ROWS · ERA n<3"
TIER_INSAMPLE = "IN-SAMPLE SHADOW"
TIER_MISS = "IN-SAMPLE SHADOW · HOLDOUT MISS"
TIER_WARMUP = "UNGRADEABLE / WARMUP"
# A cell whose available geometry cannot pay the round trip is NOT
# tradeable, however good its gross hit rate looks.
TIER_UNECONOMIC = "UNECONOMIC · BELOW ROUND TRIP"
# Rows held up out-of-fold, but the artifact the cell came from has
# NOT passed its own ship gates (gate (ii): no REAL post-cost win rate
# recorded, so it cannot beat the v8 reference).  Honest intermediate:
# the measurement is real, the ship claim is not earned.
TIER_SHIPGATE = "ROWS VERIFIED · SHIP GATE FAIL"
# Some historical certified row geometries paid less than they risked.
# Their hit rates describe those old rows only, not the active 2:1 contract.
# The historical row geometry was below 1:1, but the active prediction
# contract now keeps its measured stop and derives TP at 2:1. The archived
# row win rate does not certify the active 2:1 payoff.
TIER_SUB1 = "LEGACY GEOMETRY <1:1 · LIVE 2:1 UNMEASURED"
# The engine's own direction carries no edge on this cell, measured GROSS of
# fees. No target geometry can repair that: a signal whose expected move is
# zero before costs has negative expectancy after any cost, at every ratio.
# This is a different failure from "below 1:1" and gets its own label.
TIER_NO_EDGE = "NO MEASURED EDGE · PATTERN NOT TRADEABLE"

# ─────────── measured GROSS edge per (asset, timeframe) ───────────
# Source: backtest/results/per_tf_full_engine_real.csv — the app's own
# engine walked over real tape, 893 settled windows, every row carrying
# realised bps_gross and bps_net. Regenerate the numbers with
# `python -m backtest.trend_gate_audit`.
#
# WHY GROSS AND NOT NET: net depends on the venue's fee stack, so a
# threshold on net silently encodes today's fees. The gross column is the
# signal's own expectation — if it is not positive, the pattern does not
# predict anything and no fee assumption can rescue it.
#
# Measured mean gross bps per cell (n in brackets):
#
#   BNB  tf1  +10.6 (62)   tf2  +58.8 (65)   tf3 +144.5 (69)   tf4 +205.1 (67)
#   BTC  tf1  +28.7 (59)   tf2  +45.6 (59)   tf3 +151.3 (62)   tf4 +235.6 (58)
#   ETH  tf1  +40.6 (45)   tf2  +87.6 (45)   tf3 +290.5 (47)   tf4 +594.4 (46)
#   (PAXG's earlier 22/44/130/247-minute measurements are archived below;
#    the restored 40/60/130/247/360-minute lanes are not certified by them.)
#
# Every BTC/ETH/BNB cell is gross-positive at EVERY confidence band
# (+29.9 / +218.2 / +267.0 / +148.2 bps across the four bands).
#
# PAXG has sparse, mixed legacy results: it was the only asset that flipped
# sign between confidence bands (-9.5 / -35.9 / +60.0 / -28.9), and its
# per-cell means were -16.1 / -0.7 / -0.3 / +0.2 bps. These observations
# motivate caution but do not support deleting the restored asset or claiming
# an edge. Legacy durations do not certify today's 40m/60m/360m lanes.
# Source measurement windows for CELL_GROSS_BPS; timeframe keys alone are
# insufficient after retiming. Only exact duration matches may be displayed.
CELL_GROSS_WINDOWS: dict[str, int] = {
    "tf1": 22, "tf2": 44, "tf3": 130, "tf4": 247,
}
CELL_GROSS_BPS: dict[tuple[str, str], dict[str, float]] = {
    ("BTC", "tf1"): {"gross": 28.7, "n": 59},
    ("BTC", "tf2"): {"gross": 45.6, "n": 59},
    ("BTC", "tf3"): {"gross": 151.3, "n": 62},
    ("BTC", "tf4"): {"gross": 235.6, "n": 58},
    ("ETH", "tf1"): {"gross": 40.6, "n": 45},
    ("ETH", "tf2"): {"gross": 87.6, "n": 45},
    ("ETH", "tf3"): {"gross": 290.5, "n": 47},
    ("ETH", "tf4"): {"gross": 594.4, "n": 46},
    ("BNB", "tf1"): {"gross": 10.6, "n": 62},
    ("BNB", "tf2"): {"gross": 58.8, "n": 65},
    ("BNB", "tf3"): {"gross": 144.5, "n": 69},
    ("BNB", "tf4"): {"gross": 205.1, "n": 67},
}
# ── ARCHIVED PAXG measurements ──
# These four observations came from older durations and remain for audit only.
# They are not pooled into active results or used to certify a current lane;
# PAXG is live again, with current-horizon performance explicitly unmeasured.
ARCHIVED_CELL_GROSS_BPS: dict[tuple[str, str], dict[str, float]] = {
    ("PAXG", "tf1"): {"gross": -16.1, "n": 45},
    ("PAXG", "tf2"): {"gross": -0.7, "n": 50},
    ("PAXG", "tf3"): {"gross": -0.3, "n": 56},
    ("PAXG", "tf4"): {"gross": 0.2, "n": 58},
}
# Archived PAXG samples are not merged into active cell statistics: the
# current lane durations differ, so they cannot certify today's predictions.

# SOL and active-duration PAXG are deliberately absent from CELL_GROSS_BPS.
# The table above is a measurement: 893 settled windows of this engine's own
# walk over real tape. There is no equivalent current-duration walk for SOL or
# PAXG in this repo (backtest/cache/ is empty, so it cannot be re-derived
# here). Inventing a number would put a fabricated win rate on a live card.
# With no matching row, gross_edge() returns None and these cells report the honest
# UNGRADEABLE / WARMUP tier — the same state BTC/ETH/BNB were in before their
# walk ran. Their cells, weights and learning state are all independent and
# real; only the evidence is still pending.
#: A cell needs this much measured gross edge to be called tradeable. Above
#: zero but inside the noise of its own sample is not evidence, so the bar is
#: "clears zero by more than a token margin".
MIN_GROSS_EDGE_BPS = 1.0


def gross_edge(symbol: str, tf: str) -> float | None:
    """Measured mean gross bps this cell's signal produced. None = unmeasured."""
    key = str(tf).lower()
    from .config import TIMEFRAMES
    current_minutes = int((TIMEFRAMES.get(key) or {}).get("minutes") or 0)
    if current_minutes != CELL_GROSS_WINDOWS.get(key):
        return None
    row = CELL_GROSS_BPS.get((str(symbol).upper(), key))
    if not row:
        return None
    try:
        return float(row["gross"])
    except (TypeError, ValueError, KeyError):
        return None


def has_gross_edge(symbol: str, tf: str) -> bool | None:
    """Does this cell's signal predict anything BEFORE costs?

    ``None`` when the cell was never measured — never guessed, and never
    silently treated as tradeable.
    """
    g = gross_edge(symbol, tf)
    if g is None:
        return None
    return g >= MIN_GROSS_EDGE_BPS

# ────────────── cost-aware "is a win actually a win?" ────────────────
# The certified artifact's headline number is the GROSS row win rate
# (first touch of a k=0.15 x SL take-profit wins ~73-85 % of windows).
# That number says nothing about money: the target it measures sits
# INSIDE the Binance round trip, so the app can book an 85 % "win rate"
# while every winning window loses money.  THE rule enforced here:
#
#     a win must pay more than the cost of getting in and out.
#
# MIN_TP_OVER_RT is that floor (target distance >= 1.5x the full round
# trip, i.e. a win nets at least a third of the gross move).  It is a
# cost floor, not a fitted parameter: it holds for any tape, and it is
# what makes a reported win rate comparable to money.
MIN_TP_OVER_RT = 1.5


def breakeven_tp_bps(win_rate: float, rt_bps: float,
                     reward_risk: float) -> float | None:
    """The target a cell must ACTUALLY reach to net zero, given its own
    hit rate and payoff.  ``None`` when the geometry cannot pay at all.

    Bug fixed 2026-11-26: the dashboard printed "net needs target >= 43bp"
    for an ETH cell at 72.9 % gross and 1.10 reward:risk with a 28.98 bp
    round trip. 43 bp is just MIN_TP_OVER_RT (1.5x) x RT — a fee-multiple
    rule, not a break-even calculation. It answers "does a win keep a
    third of its gross move", which is a margin convention; it does not
    ask what THIS cell's hit rate and payoff imply. A payoff of 1.10 needs
    a wider target than a payoff of 1.0 does, and that cell's own 72.9 %
    is a gross first-touch rate, not a cash rate.

    With target T, stop S = T/rr, the net per trade is
        p*T - (1-p)*S - RT   (p = the CASH win rate)
    so the break-even target solves to
        T* = RT / (p - (1-p)/rr)
    At the panel's own numbers that is 60.0 bp, not 43. Following the 43 bp
    floor still loses 8.2 bp per trade. A floor that is 28 % too low is a
    floor that quietly funds the exchange.

    ``win_rate`` here must be the probed CASH win rate for the widened
    target (widening a target lowers the hit rate), so callers that only
    hold the gross first-touch rate should pass an explicit ``None`` rather
    than let this function pretend.
    """
    try:
        p = float(win_rate)
        rr = float(reward_risk)
        rt = float(rt_bps)
    except (TypeError, ValueError):
        return None
    if not (0.0 < p < 1.0) or rr <= 0.0 or rt <= 0.0:
        return None
    edge = p - (1.0 - p) / rr
    if edge <= 1e-9:
        return None                 # no target can pay at this hit rate
    return round(rt / edge, 3)

#: A geometry whose target is a smaller fraction of its stop than this is a
#: lottery ticket: it wins often and loses the account. Measured on 3 years
#: of tape, every >=66 % win-rate geometry had reward:risk below 0.2.
MIN_REWARD_RISK = 0.25


def round_trip_bps(symbol: str) -> float:
    """Full-stack round trip (both sides) in bps for one asset."""
    try:
        from backtest.data import FRICTION_BPS
        return 2.0 * float(FRICTION_BPS.get(symbol, 12.0))
    except Exception:                                   # pragma: no cover
        return 24.0


def tp_pays_rt(symbol: str, tp_bps: float | None) -> bool | None:
    """Does a target ``tp_bps`` away clear the round trip?

    ``None`` when the distance is unknown — never guessed true.
    """
    if tp_bps is None:
        return None
    rt = round_trip_bps(symbol)
    if rt <= 0:
        return None
    return bool(float(tp_bps) >= MIN_TP_OVER_RT * rt)


_SHIP_CACHE: dict[str, Any] | None = None


def artifact_ship_verdict() -> dict[str, Any]:
    """Did the shipped artifact pass its own pre-registered ship gates?

    The pre-registered bar was gate (i) row+era viability, gate (ii)
    mean REAL win rate beating the v8 reference, gate (iii) >= 4
    holdout-verified cells.  The v8 reference artifact and its runner
    (``backtest/gates18.py``) were purged in the 2026-12-13 Part-1
    rebuild as rejected-experiment dumps, so gate (ii) now honestly
    reports ``v8_reference: None`` and never certifies.  The tiers
    below used to be granted from the per-cell ``targets`` flags
    alone, which let a FAILING artifact keep handing out
    ``HOLD-OUT VERIFIED`` badges.  Cached: the artifact is a file
    on disk, read once per process.
    """
    global _SHIP_CACHE
    with _lock:
        if _SHIP_CACHE is not None:
            return _SHIP_CACHE
        doc = _load_doc()
        out: dict[str, Any] = {"checked": False}
        if doc:
            # gate (ii): mean recorded REAL win rate vs the v8 reference
            nets = [float((c.get("selected") or {}).get("full", {})
                          .get("row_wr_net"))
                    for c in doc.values()
                    if isinstance(c, dict)
                    and (c.get("selected") or {}).get("full", {})
                    .get("row_wr_net") is not None]
            # v8 reference artifact purged (2026-13 Part-1 rebuild: rejected
            # experiment dump) — gate (ii) can no longer certify, honestly.
            ref = None
            mean_net = (sum(nets) / len(nets)) if nets else None
            out = {
                "checked": True,
                "mean_row_wr_net": (round(mean_net, 6)
                                    if mean_net is not None else None),
                "v8_reference": ref,
                "gate_ii_pass": (bool(nets) and ref is not None
                                 and mean_net > ref),
                "note": ("artifact does not carry a REAL (post-cost) win "
                         "rate for any cell, so gate (ii) fails and no "
                         "higher real win rate is certified by this file"
                         if not nets else
                         ("artifact carries REAL win rates, but v8_reference is purged/missing so gate (ii) is unverified"
                          if ref is None else "artifact carries REAL win rates")),
            }
        _SHIP_CACHE = out
        return out


def tier(symbol: str, tf: str) -> str:
    # NO SIGNAL, NO TRADE — checked FIRST, ahead of the history gate.
    #
    # A cell whose own signal has no measured gross edge cannot be rescued
    # by geometry: if the expected move is zero before costs it is negative
    # after any cost, at every target ratio. A perfect 2:1 target aimed by
    # a coin flip still loses.
    #
    # This outranks "ungradeable": PAXG tf1-tf3 used to report WARMUP ("60m
    # bars cannot resolve a 22-min window"), which described a limitation of
    # the HISTORY rather than a property of the SIGNAL. The gross-edge
    # measurement is taken on the engine's own walk at every timeframe and
    # is a fact about the pattern, so it is the more fundamental answer and
    # the one the card should lead with.
    if has_gross_edge(symbol, tf) is False:
        return TIER_NO_EDGE
    c = cell(symbol, tf)
    if c is None:
        return TIER_WARMUP
    if c.get("status") != "ok":
        return TIER_WARMUP
    t = c.get("targets") or {}
    # A geometry that pays less than it risks can never be traded, so no
    # row or ship gate can make the cell tradeable.  Checked FIRST, before
    # any gate that could otherwise return a green-ish badge.
    _g = sub_1_to_1_geometry(symbol, tf)
    if _g is not None and not _g["feasible"]:
        return TIER_SUB1
    if c.get("single_year"):
        return TIER_INSAMPLE
    # A cell may only wear HOLD-OUT VERIFIED while the artifact it came
    # from still passes its own ship gates.  On a failing artifact the
    # rows are honest measurements but the ship claim is not earned.
    ship = artifact_ship_verdict()
    rows_ok = (t.get("holdout_row_wr_ge_66")
               and t.get("holdout_row_wilson_lo_ge_66")
               and t.get("holdout_era_ev_net_gt_0"))
    if rows_ok and (not ship.get("checked") or ship.get("gate_ii_pass")):
        return TIER_HOLDOUT
    if rows_ok and not ship.get("gate_ii_pass"):
        return TIER_SHIPGATE
    if t.get("holdout_row_wr_ge_66") and t.get("full_era_ev_net_gt_0"):
        # rows verified out-of-fold but the holdout has < 3 eras to
        # judge system EV (BTC 247min: n=1) — say exactly that
        if t.get("holdout_era_ev_net_gt_0") is None and \
                t.get("holdout_era_n") is not None:
            return TIER_ROWS_ONLY
    return TIER_MISS


def tier_reason(symbol: str, tf: str) -> str:
    """WHY this cell wears the tier it wears — in one readable sentence.

    The user's report: "why hold policy have those yellow boxes of gate fail,
    warmup and other any issues behind them". The badge named the verdict and
    never the evidence, so a failed gate looked like a defect in the app
    rather than a measurement result. Every tier now carries the number that
    produced it, taken from the same artifact the badge is derived from.
    """
    c = cell(symbol, tf)
    t = tier(symbol, tf)
    # the signal verdict outranks the history verdict — see tier()
    if t == TIER_NO_EDGE:
        _ge = gross_edge(symbol, tf)
        _n = (CELL_GROSS_BPS.get((symbol, tf)) or {}).get("n")
        return (f"the engine's side has no measured edge on this cell: its "
                f"mean GROSS move is {_ge:+.1f} bps over {int(_n)} settled "
                f"windows, before any fee. A signal that predicts nothing "
                f"cannot be repaired by geometry — every target ratio "
                f"multiplies a zero expectancy — so this pattern is not "
                f"tradeable at any 1:1+ setting. The tape keeps computing and "
                f"every other cell is unaffected."
                if _ge is not None else
                "this cell has no measured gross edge")
    if c is None:
        # Say WHY it is missing, not just that it is. The artifact is keyed by
        # LANE DURATION, so a lane whose window changed is not certified
        # merely because its key has a historical row: tf1 is now 40m (the
        # source walk used 22m), tf2 is now 60m (the walk used 44m), and tf5
        # has no matching six-hour row. Those durations have not been walked.
        _m = TF_MINUTES.get(tf)
        return (f"no certified hold-policy row exists for a {_m}-minute "
                f"window on {symbol}: the artifact is keyed by lane duration "
                f"and this duration has not been walked. The cell still "
                f"computes and still issues — it simply has no certified "
                f"hit rate to quote yet, and quoting one would be invention.")
    if c.get("status") != "ok":
        why = str(c.get("why") or "").strip()
        return ("no configuration survives the cost floor on this cell's "
                "history, so no win rate can be certified"
                + (f" — {why}" if why else "")
                + " · live tape keeps computing, nothing is certified")
    sel = c.get("selected") or {}
    hold = sel.get("holdout") or {}
    tg = c.get("targets") or {}
    if t == TIER_SUB1:
        g = sub_1_to_1_geometry(symbol, tf) or {}
        _live = live_rr(symbol, tf)
        return (f"the historical certified row geometry paid {g.get('rr')}x "
                "what it risked, below the live 1:1 minimum. The active lock "
                f"preserves the measured stop and derives TP at {_live:.2f}:1; "
                "the archived row win rate does not certify that 2:1 payoff. "
                "The current geometry is disclosed, not forbidden, and its "
                "realized win rate remains unmeasured.")
    if t == TIER_HOLDOUT:
        return ("rows AND eras cleared out-of-fold, and the artifact passes "
                "its own ship gates")
    if t == TIER_SHIPGATE:
        ship = artifact_ship_verdict()
        _wil = (hold.get("row_wilson") or [None])[0]
        _v8r = ship.get("v8_reference")
        _v8_txt = (f"{float(_v8r) * 100:.2f} %" if _v8r is not None
                   else "unavailable (purged/missing)")
        return ("the rows held up out-of-fold (hold-out row WR "
                f"{(hold.get('row_wr') or 0) * 100:.1f} %"
                + (f", Wilson lo {_wil * 100:.1f} %" if _wil is not None else "")
                + f", holdout era net EV {(hold.get('era_ev_net') or 0) * 1e4:+.1f} bp"
                "), but the artifact that produced them fails its own pre-"
                "registered ship gate (ii): it carries no REAL post-cost win "
                "rate for any cell, so its mean net WR cannot beat the v8 "
                f"reference {_v8_txt}. "
                "The measurement is real; the ship claim is not earned")
    if t == TIER_ROWS_ONLY:
        return ("rows cleared out-of-fold but the hold-out has fewer than 3 "
                f"eras (n={tg.get('holdout_era_n')}), so system EV cannot be "
                "judged")
    if t == TIER_INSAMPLE:
        return ("this cell's artifact is a SINGLE-YEAR fit: every number is "
                "in-sample, so it is shown as a shadow, never as a "
                "certified edge")
    # TIER_MISS and anything else
    misses = []
    _wil = (hold.get("row_wilson") or [None])[0]
    if not tg.get("holdout_row_wr_ge_66"):
        misses.append(f"hold-out row WR {(hold.get('row_wr') or 0) * 100:.1f} % "
                      "is below the 66 % bar")
    elif not tg.get("holdout_row_wilson_lo_ge_66"):
        misses.append("its Wilson lower bound "
                      + (f"({_wil * 100:.1f} %)" if _wil is not None else "")
                      + " is below the 66 % bar")
    if tg.get("holdout_era_ev_net_gt_0") is False:
        misses.append("hold-out era net EV is "
                      f"{(hold.get('era_ev_net') or 0) * 1e4:+.1f} bp after "
                      "friction (needs > 0)")
    if not tg.get("full_era_ev_net_gt_0"):
        misses.append("the full-era net EV does not clear zero")
    return ("missing the hold-out bar — " + "; ".join(misses)
            if misses else "in-sample only — the hold-out never confirmed it")


def is_hold_cell(symbol: str, tf: str) -> bool:
    """True when this cell is governed by the certified hold policy
    (gradeable cells) — warmup cells keep the policy's badges but the
    benchmark never measured a side on them."""
    c = cell(symbol, tf)
    return bool(c and c.get("status") == "ok")

# [removed 2026-11-23] is_warmup_cell — dead code: zero references anywhere


def managed(symbol: str, tf: str) -> bool:
    """True when hold policy owns the cell at all (all 25 configured cells)."""
    return cell(symbol, tf) is not None


# ───────────────────────── summary for UI / engine ───────────────────
def summary(symbol: str, tf: str) -> dict[str, Any]:
    """Everything the live cell panel needs, honestly labelled."""
    c = cell(symbol, tf)
    t = tier(symbol, tf)
    base: dict[str, Any] = {
        "symbol": symbol, "tf": tf, "minutes": TF_MINUTES.get(tf),
        "tier": t, "managed": c is not None,
        "certified": is_hold_cell(symbol, tf),
        "live_rr": live_rr(symbol, tf),
        # WHY the badge says what it says — carried on the payload so the
        # card can explain itself instead of showing a bare coloured label.
        "tier_reason": tier_reason(symbol, tf),
    }
    if c is None:
        # "unknown", NOT "ungradeable" — two different facts, and the card
        # must not merge them. The artifact is keyed by lane DURATION and
        # this duration has never been walked, so nothing has been measured
        # here at all; "ungradeable" would say a measurement exists and
        # failed, which is false and is the more damaging claim. tf1 became a
        # 24-hour lane in this release and SOL arrived with it, so neither
        # has a row yet. The BADGE says UNGRADEABLE / WARMUP, meaning "no
        # verdict is available" — the payload says WHY that is, and quotes no
        # rate in either case.
        base.update(status="unknown", side=None, win_rate=None,
                    confidence=None,
                    why=("no win rate: no certified hold-policy row exists "
                         "yet for a "
                         f"{TF_MINUTES.get(tf, '?')}-minute window"
                         + (f" on {symbol}" if symbol else "")
                         + " — this duration has never been walked, so there "
                           "is nothing measured to quote"))
        return base
    if c.get("status") != "ok":
        base.update(status="ungradeable", side=None, win_rate=None,
                    confidence=None, why=c.get("why"),
                    note=("UNGRADEABLE on 1 h history — live WARMUP until "
                          "enough sub-hour tape exists; no certified win "
                          "rate is claimed for this cell"))
        return base
    sel = c.get("selected") or {}
    full = sel.get("full") or {}
    hold = sel.get("holdout") or {}
    wil = full.get("row_wilson") or [None, None]
    base.update(
        status="ok",
        side=sel.get("side"),
        row_k=sel.get("row_k"), row_m=sel.get("row_m"),
        era_k=sel.get("era_k"), era_m=sel.get("era_m"),
        ride=bool(float(sel.get("era_m") or 0) >= 999.0),
        win_rate=full.get("row_wr"),
        # reward:risk of the certified row geometry (target / stop). Needed by
        # breakeven_tp_bps below — without it the panel can only show the
        # fee-multiple floor, which is wrong whenever rr != 1.0.
        reward_risk=(round(float(sel["row_k"]), 4)
                     if sel.get("row_k") is not None else None),
        win_rate_label=("gross first-touch hit rate (does NOT include "
                        "costs)"),
        win_rate_wilson=wil,
        confidence=wil[0],                    # Wilson lower bound
        # §18 REAL win rate: share of windows still winners after the
        # full Binance round trip (the honest "win rate on real
        # conditions"); informational — the trade itself is the era.
        win_rate_net=full.get("row_wr_net"),
        win_rate_net_wilson=full.get("row_wr_net_wilson"),
        holdout_win_rate=(hold.get("row_wr")
                          if hold.get("row_n") else None),
        holdout_win_rate_net=hold.get("row_wr_net"),
        n_windows=c.get("n_windows"),
        era_ev_net=full.get("era_ev_net"),
        era_ev_holdout=hold.get("era_ev_net"),
        era_ev_total=full.get("era_ev_total_net"),
        era_wr=full.get("era_wr"), era_n=full.get("era_n"),
        friction_bps_per_side=round(round_trip_bps(symbol) / 2.0, 3),
        # overwritten below by the authoritative round trip; this line only
        # has to not raise for a cell with no artifact constant
        round_trip_bps=round(round_trip_bps(symbol), 3),
        flip_rate=sel.get("flip_rate"),
        single_year=bool(c.get("single_year")),
        selection=sel.get("selection"),
        targets=c.get("targets"),
    )
    # COST VERDICT — the honest pairing for the number above.  The
    # headline win_rate is a gross first-touch hit rate; if the target
    # the certified geometry aims at sits inside the round trip, that
    # hit rate cannot be booked as profit.
    #
    # The round trip used here is the AUTHORITATIVE full-stack figure,
    # derived from the venue the order path really executes on
    # (backtest.data.round_trip -> VENUE_RT_BPS).
    #
    # This used to be max(artifact, authoritative) under the reasoning
    # "max can only be conservative, never flattering".  That reasoning
    # backfired: the shipped artifacts never stopped carrying the OLD
    # 12 bps/side spot constant, so max() always picked the stale, 2x
    # too-expensive number and the panel advertised a cost the order
    # path does not pay.  Conservative is not the same as correct.
    # The authoritative figure wins; a disagreeing artifact is reported
    # beside it instead of silently overriding it.
    rt = round_trip_bps(symbol)
    _artifact_rt = 2.0 * float(c.get("friction_bps_per_side") or 0.0)
    base["round_trip_bps"] = round(rt, 3)
    if _artifact_rt and abs(_artifact_rt - rt) > 1e-6:
        base["round_trip_stale_artifact_bps"] = round(_artifact_rt, 3)
    # the fee-multiple floor AND the honest break-even for this cell's own
    # gross rate and payoff. The panel shows both; they differ whenever
    # reward:risk is not 1.0, and the break-even is the one that pays.
    _fee_floor = round(MIN_TP_OVER_RT * rt, 3)
    base["min_tp_bps"] = _fee_floor
    _wr = base.get("win_rate")
    _rr = base.get("reward_risk")
    _be = (breakeven_tp_bps(_wr, rt, _rr)
           if _wr is not None and _rr is not None else None)
    base["breakeven_tp_bps"] = _be
    base["win_rate_is_money"] = None
    # Historical row payoff and canonical live payoff are separate fields.
    _live = live_rr(symbol, tf)
    _geo = sub_1_to_1_geometry(symbol, tf, base.get("row_k"), base.get("row_m"))
    if _geo is not None:
        base["geometry_rr"] = _geo["rr"]
        base["geometry_feasible"] = _geo["feasible"]
        base["geometry_win_rate_needed"] = _geo["win_rate_needed"]
        base["geometry_note"] = (
            "certified geometry pays "
            f"{_geo['rr']}x what it risks"
            + ("" if _geo["feasible"] else
               f" — below the live 1:1 minimum. The sealed lock uses "
               f"{_live:g}:1 at the preserved measured stop; this historical "
               "win rate does NOT certify that payoff"))
    # Publish the canonical ratio beside any legacy row geometry.
    if _live is not None:
        base["live_rr"] = _live
    base["min_tp_note"] = (
        f"{MIN_TP_OVER_RT}x round trip (fee-multiple convention)"
        + (f"; this cell's own break-even is {_be} bp at "
           f"{round(float(_wr) * 100, 1)}% and rr {_rr}"
           if _be is not None else
           "; no break-even exists at this hit rate and payoff"))
    # The floor that is actually enforced must be the break-even, never the
    # fee multiple: 43 bp does not pay a 1.10 payoff. When NO break-even
    # exists the honest answer is None ("no target pays"), not a fallback to
    # the fee floor — every shipped cell carries row_k = 0.15, i.e. a target
    # one-seventh of its stop, which needs an 87 % hit rate to break even.
    # Printing 43 bp there is a floor that funds the exchange.
    _fee_mult = ((_wr + (1.0 - float(_wr)) / float(_rr))
                 if (_wr is not None and _rr) else None)
    base["tp_multiple_of_rt_needed"] = (round(_fee_mult, 3)
                                        if _fee_mult is not None else None)
    base["historical_breakeven_tp_bps"] = _be
    base["enforced_tp_bps"] = None  # no historical cost target overrides live 2:1
    base["cannot_pay_at_any_target"] = bool(
        _wr is not None and _rr is not None and _be is None)
    #: NO target can satisfy the 1.5x fee rule, because the ROUND TRIP ALONE
    #: moves the stop by more than 1.5x the target. That is a stronger and
    #: much rarer failure than the one below, and it must not be conflated
    #: with it (it fired on all 12 graded cells before this split).
    _stop_bps = base.get("stop_bps")
    base["cost_infeasible"] = bool(
        _be is None and rt > 0 and _rr
        and _stop_bps is not None and float(_stop_bps) > 0
        and rt > 1.5 * float(_stop_bps) * float(_rr))
    if base["cannot_pay_at_any_target"]:
        _need = round(100.0 / (1.0 + float(_rr)), 1)
        base["cost_note"] = (
            "at the historical certified geometry the target was "
            f"{float(_rr):g}x the stop, so a first-touch rate above {_need}% "
            f"is needed before the {rt:.1f} bps round trip is covered, and "
            f"the certified gross rate is {round(float(_wr) * 100, 1)}%")
        base["cost_what_would_pay"] = (
            "the certified win rate needs a target of at least "
            f"{_fee_mult:.2f}x the round trip ({round(_fee_mult * rt, 1)} bps)"
            if _fee_mult is not None else None)
        base["target_verdict"] = base["cost_note"]
    elif _be is not None and _fee_floor > _be:
        # The distance is the honest one (the stop is where the measurement
        # put it), but no target that is 1.5x the round trip can also be the
        # break-even. Say that precisely instead of "cannot pay".
        base["cost_note"] = (
            f"historical break-even at this hit rate and payoff was {_be:.1f} bps, "
            f"which is wider than the {_fee_floor:.1f} bps the cost rule "
            "allows — the target cannot satisfy both")
    else:
        base["cost_note"] = (
            "this is the historical gross first-touch rate and row geometry; "
            f"its target needed >= {MIN_TP_OVER_RT}x the {rt:.1f} bps round trip. "
            "The live lock uses the separate canonical 2:1 contract.")
    return base


def _rereg_row(symbol: str, tf: str) -> dict | None:
    """The graded row record for this cell from wr_rereg_5m.json.

    This is the ONLY shipped artifact that records the median stop and
    target the certified geometry actually used.  hold_wr.json carries
    k/m and the win rates but no barrier distances at all.
    """
    global _REREG
    try:
        if _REREG is None:
            with open(REREG_PATH, encoding="utf-8") as fh:
                _REREG = {r.get("cell"): r for r in json.load(fh)
                          if isinstance(r, dict)}
    except (OSError, ValueError):
        _REREG = {}
    mins = TF_MINUTES.get(tf)
    return _REREG.get(f"{symbol}|{mins}")


def geometry_cost_check(symbol: str, tf: str) -> dict[str, Any]:
    """Does the certified target for this cell clear the round trip?

    Two things used to be wrong here and both made the answer look good:

    1. It read ``full["row_sl_bps_median"]`` from hold_wr.json, a key that
       artifact has never contained, so every cell returned
       ``pays_round_trip=None`` — "artifact carries no median stop
       distance".  A permanent unknown, presented as a lack of evidence
       rather than a lookup against the wrong file.  The graded medians
       live in wr_rereg_5m.json and are read from there now.
    2. It charged the artifact's own ``friction_bps_per_side`` (12/side
       spot) instead of the venue the order path executes on (5/side
       futures).  The graded cost is still reported, as
       ``graded_rt_bps``, so the difference stays visible.
    """
    c = cell(symbol, tf)
    if not c or c.get("status") != "ok":
        return {"pays_round_trip": None, "why": "no certified cell"}
    sel = c.get("selected") or {}
    row = _rereg_row(symbol, tf) or {}
    k = sel.get("row_k")
    sl_bps = row.get("row_sl_bps_median")
    tp_bps = row.get("row_tp_bps_median")
    if tp_bps is None and sl_bps is not None and k is not None:
        tp_bps = float(sl_bps) * float(k)
    rt = round_trip_bps(symbol)
    _graded_rt = 2.0 * float(c.get("friction_bps_per_side") or 0.0)
    floor = MIN_TP_OVER_RT * rt
    pays = (None if tp_bps is None else bool(float(tp_bps) >= floor))
    return {
        "rt_bps": round(rt, 3),
        "graded_rt_bps": (round(_graded_rt, 3) if _graded_rt else None),
        "min_tp_bps": round(floor, 3),
        "tp_bps": (round(float(tp_bps), 3) if tp_bps is not None else None),
        "sl_bps": (round(float(sl_bps), 3) if sl_bps is not None else None),
        "pays_round_trip": pays,
        "why": ("target inside the round trip — every 'win' still loses "
                "money" if pays is False
                else "target clears the round trip" if pays
                else "no graded barrier distance for this cell"),
    }


def friction_bps(symbol: str) -> float:
    """Per-side real friction (one round trip = 2× this)."""
    from backtest.data import FRICTION_BPS
    return float(FRICTION_BPS.get(symbol, 12.0))


# §18: an era ride is a POSITION, not a window — the maximum hold is
# a safety net (the normal exit is TP, SL or the certified side
# flipping), never the routine settlement horizon.
ERA_MAX_HOLD_S = 7 * 24 * 3600.0


def row_geometry(symbol: str, tf: str) -> tuple[float, float] | None:
    c = cell(symbol, tf)
    if not c or c.get("status") != "ok":
        return None
    sel = c["selected"]
    return float(sel["row_k"]), float(sel["row_m"])


def sub_1_to_1_geometry(symbol: str, tf: str, k: float | None = None,
                        m: float | None = None) -> dict[str, Any] | None:
    """The certified target as a multiple of the certified stop — and the
    exchange fee the target must clear, if the geometry is unsettleable.

    ``None`` when the cell is not graded. Otherwise a dict carrying
    ``rr`` (target / stop), ``feasible`` (False when the ratio is under
    1:1) and, for an infeasible cell, the certified win rate next to the
    first-touch rate the geometry would actually need.
    """
    if k is None or m is None:
        g = row_geometry(symbol, tf)
        if g is None:
            return None
        k, m = g
    k, m = float(k), float(m)
    if k <= 0 or m <= 0:
        return None
    c = cell(symbol, tf) or {}
    wr = ((c.get("selected") or {}).get("full") or {}).get("row_wr")
    return {
        "rr": round(k / m, 4),
        "k": k, "m": m,
        "feasible": bool(k / m >= RR_LIVE_MIN - 1e-9),
        "certified_win_rate": wr,
        "win_rate_needed": round(100.0 / (1.0 + k / m), 2),
    }


def live_rr(symbol: str, tf: str, probes: int = 6) -> float | None:
    """Canonical target/stop ratio for any configured live prediction cell.

    The live engine seals a target at RR_TARGET times the measured stop. This
    is a contract value, not a measured win rate; the historical row geometry
    remains separately available through ``sub_1_to_1_geometry``.
    ``probes`` is accepted for call-site compatibility and intentionally has
    no effect on the canonical ratio.
    """
    from .config import SYMBOL_ORDER, TF_ORDER
    if symbol not in SYMBOL_ORDER or tf not in TF_ORDER:
        return None
    from .moves_risk import RR_TARGET
    return float(RR_TARGET)


def era_geometry(symbol: str, tf: str) -> tuple[float, float] | None:
    c = cell(symbol, tf)
    if not c or c.get("status") != "ok":
        return None
    sel = c["selected"]
    return float(sel["era_k"]), float(sel["era_m"])


def era_gate(symbol: str, tf: str) -> int:
    """§20 TSMOM absolute-momentum gate lookback in minutes; 0 = off.

    Read from the certified artifact's ``selected.era_gate_l`` (written
    by ``backtest.hold.grade_cell``).  v8-era artifacts predate the
    field → 0 → live behaviour is byte-identical to before.
    """
    c = cell(symbol, tf)
    if not c or c.get("status") != "ok":
        return 0
    return int((c.get("selected") or {}).get("era_gate_l") or 0)


# ─────────────────────────── side semantics ──────────────────────────
def side_value(side_name: str, closes: np.ndarray, i_entry: int,
               step_s: int) -> int:
    """One window's side — exactly ``backtest.build_sides`` semantics.

    ``closes[i_entry]`` is the entry (last bar strictly before the
    window); lookback is measured in BARS for the given step so a
    5-minute replay and a 1-minute live tape express the same
    ``L``-minute momentum.  Partial history → ``up`` (the documented
    full-coverage warmup fallback), never a skip.
    """
    if side_name == "up":
        return 1
    if side_name == "down":
        return -1
    if side_name.startswith("mom") and side_name[3:].isdigit():
        L = int(side_name[3:])
        step_min = max(step_s, 1) / 60.0
        lb = max(1, int(round(L / step_min)))
        if i_entry < lb:
            return 1                     # warmup fallback (hold rule)
        r = float(closes[i_entry]) / float(closes[i_entry - lb]) - 1.0
        if r > 0:
            return 1
        if r < 0:
            return -1
        return 1                         # flat → up (hold rule)
    if side_name == "momMaj":
        from backtest.hold import LONG_MOM_MIN as _LMM
        votes = []
        for L in _LMM:
            lb = max(1, int(round(L / (max(step_s, 1) / 60.0))))
            if i_entry < lb:
                votes.append(1)          # warmup leg → +1 (hold rule)
                continue
            r = float(closes[i_entry]) / float(closes[i_entry - lb]) - 1.0
            votes.append(1 if r > 0 else (-1 if r < 0 else 1))
        tot = sum(votes)
        return 1 if tot >= 0 else -1
    if side_name == "momMean":
        from backtest.hold import LONG_MOM_MIN as _LMM
        lb_max = max(1, int(round(max(_LMM) / (max(step_s, 1) / 60.0))))
        if i_entry < lb_max:
            return 1                      # warmup → +1 (hold rule)
        acc = 0.0
        for L in _LMM:
            lb = max(1, int(round(L / (max(step_s, 1) / 60.0))))
            if i_entry >= lb:
                acc += float(closes[i_entry]) / float(closes[i_entry - lb]) - 1.0
        acc /= float(len(_LMM))
        if acc > 0:
            return 1
        if acc < 0:
            return -1
        return 1
    if side_name in ("revW", "revW3", "revW5") or side_name.startswith("revWh"):
        # needs absolute timestamps (which window is being faded) —
        # the feed path uses ``_revw_live``; series use ``_series_for``
        raise ValueError(f"{side_name} requires timestamps — use _series_for "
                         f"or _revw_live")
    if side_name == "lr_revW":
        raise ValueError("lr_revW needs the full OOF tape — use _series_for")
    if side_name == "mom44h":
        # needs absolute timestamps — the feed path uses
        # ``_mom44h_live``; series paths use ``_series_for``
        raise ValueError("mom44h requires timestamps — use _series_for "
                         "or _mom44h_live")
    raise ValueError(f"unknown certified side {side_name!r}")


def side_series(symbol: str, tf: str, bars: tuple) -> np.ndarray | None:
    """Vectorized certified side over a bar array — parity twin of
    ``backtest.hold.build_sides`` for this cell's selected side."""
    c = cell(symbol, tf)
    if not c or c.get("status") != "ok":
        return None
    return _series_for(str((c.get("selected") or {}).get("side")), bars,
                       TF_MINUTES[tf])


def _series_for(side_name: str, bars: tuple, w_min: int) -> np.ndarray:
    """Vectorized replica of hold.build_sides for ONE side name.

    Uses the identical formulas (mom ratio with warmup=+1, constant
    sides, hourly 44 h difference) so parity tests can compare
    element-wise against ``build_sides(...)[side_name]``.
    """
    t, o, h, l, cl, v, step = bars
    t = np.asarray(t)
    cl = np.asarray(cl, dtype=float)
    step_s = int(step)
    step_min = step_s / 60.0
    W = w_min * 60
    # epoch-aligned windows exactly like hold.grade_cell:
    # starts = ceil(t0 / W) * W … ≤ t1 − W
    t0 = int(math.ceil(int(t[0]) / W) * W)
    t1 = int(t[-1]) + step_s
    starts = np.arange(t0, t1 - W + 1, W, dtype=np.int64)
    if starts.size == 0:
        return np.zeros(0, dtype=int)
    step_s_i = step_s
    i_entry = np.searchsorted(t, starts - step_s_i, side="right") - 1
    i_exit = np.searchsorted(t, starts + W - step_s_i, side="right") - 1
    ok = (i_entry >= 0) & (i_exit > i_entry) & (i_exit < len(t))
    starts, i_entry = starts[ok], i_entry[ok]
    n = len(starts)
    if side_name == "up":
        return np.ones(n, dtype=int)
    if side_name == "down":
        return -np.ones(n, dtype=int)
    if side_name.startswith("mom") and side_name[3:].isdigit():
        L = int(side_name[3:])
        lb = max(1, int(round(L / step_min)))
        s = np.ones(n, dtype=int)
        # i_entry is ALREADY ok-filtered above; masking with the
        # pre-filter `ok` crashed whenever any window was invalid
        # (real BTC 5m tape: 171 such windows) — latent until cache
        # present made the parity test actually reach this branch
        good = i_entry >= lb
        r = np.zeros(n)
        idx = np.clip(i_entry, 0, None)
        r[good] = cl[idx[good]] / cl[np.maximum(idx[good] - lb, 0)] - 1.0
        s[good] = np.where(r[good] > 0, 1, np.where(r[good] < 0, -1, 1))
        return s
    if side_name == "momMaj":
        from backtest.hold import LONG_MOM_MIN as _LMM
        stack = np.zeros((len(_LMM), n))
        for _i, L in enumerate(_LMM):
            lb = max(1, int(round(L / step_min)))
            good = i_entry >= lb
            rr = np.zeros(n)
            idx = np.clip(i_entry, 0, None)
            rr[good] = cl[idx[good]] / cl[np.maximum(idx[good] - lb, 0)] - 1.0
            stack[_i] = np.where(rr > 0, 1, np.where(rr < 0, -1, 1))
        tot = stack.sum(axis=0)
        return np.where(tot >= 0, 1, -1).astype(int)
    if side_name == "momMean":
        from backtest.hold import LONG_MOM_MIN as _LMM
        lb_max = max(1, int(round(max(_LMM) / step_min)))
        good = i_entry >= lb_max
        rbar = np.zeros(n)
        idx = np.clip(i_entry, 0, None)
        for L in _LMM:
            lb = max(1, int(round(L / step_min)))
            okL = i_entry >= lb
            rr = np.zeros(n)
            rr[okL] = cl[idx[okL]] / cl[np.maximum(idx[okL] - lb, 0)] - 1.0
            rbar += rr
        rbar /= float(len(_LMM))
        out = np.ones(n, dtype=int)
        out[good] = np.where(rbar[good] > 0, 1, np.where(rbar[good] < 0, -1, 1))
        return out
    if side_name in ("revW", "revW3", "revW5") or side_name.startswith("revWh"):
        lag_windows = {"revW": 1, "revW3": 3, "revW5": 5}.get(side_name)
        base = np.searchsorted(
            t, starts - (lag_windows * W if lag_windows else W),
            side="right") - 1
        if lag_windows is None:            # revWh* hysteresis state machine
            from backtest.hold import _scale_at as _h_scale
            tau = float(side_name[5:])
            sc0 = _h_scale(t, cl, starts - step_s,
                           max(2, int(round(w_min / (step_s / 60.0)))))
            med = float(np.nanmedian(sc0)) if np.isfinite(sc0).any() else 0.0
            sc_f = np.where(np.isfinite(sc0) & (sc0 > 0), sc0, med)
            ip = np.searchsorted(t, starts - W, side="right") - 1
            st_ = 0
            out = np.ones(n, dtype=int)
            for i in range(n):
                b = int(ip[i])
                ref = 0 if b < 0 else b
                mv = cl[i_entry[i]] - cl[ref]
                prop = -1 if mv > 0 else (1 if mv < 0 else 0)
                if st_ == 0:
                    st_ = prop if prop else 1
                elif prop and abs(mv) > tau * sc_f[i] and prop != st_:
                    st_ = prop
                out[i] = st_
            return out
        out = np.ones(n, dtype=int)        # plain fades
        for i in range(n):
            b = int(base[i])
            if b < 0:
                b0 = int(i_entry[i]) - 1
                if b0 < 0:
                    continue                # first window → +1 (hold rule)
                ref = 0
            else:
                ref = b
            mv = cl[i_entry[i]] - cl[ref]
            if mv > 0:
                out[i] = -1
            elif mv < 0:
                out[i] = 1
        return out
    if side_name in ("lr_revW", "lrE_revW"):
        # composite: OOF logistic where it opines, revW fallback —
        # shares the BENCHMARK's lr_sides_oof/composite_sides (they ARE
        # the spec; build_sides itself never contains these keys — the
        # composite is applied AFTER build in grade_cell)
        from backtest.hold import (lr_sides_oof as _lr_oof,
                                   composite_sides as _comp)
        i_exit = np.searchsorted(t, starts + W - step_s, side="right") - 1
        try:
            moves = cl[i_exit] - cl[i_entry]
            lr_s, lr_sc = _lr_oof(t, o, h, l, cl, v, step_s,
                                  starts, i_entry, moves, w_min)
        except Exception:
            lr_s, lr_sc = None, None
        base_rev = _series_for("revW", bars, w_min)
        comp = _comp({"revW": base_rev}, lr_s, lr_sc)
        return comp[side_name] if side_name in comp else base_rev
    if side_name == "mom44h":
        # hold.py rule: hourly resample, d44 = c[i_entry] − h_c[j−44]
        from backtest.continuous import _hourly_final
        h_ts, h_c = _hourly_final(t, cl)
        hb = (t[np.clip(i_entry, 0, None)] // 3600) * 3600
        j = np.searchsorted(h_ts, hb, side="right") - 1
        mom = np.ones(n, dtype=int)
        with np.errstate(divide="ignore", invalid="ignore"):
            d44 = cl[np.clip(i_entry, 0, None)] - h_c[np.clip(j - 44, 0, None)]
        valid = (i_entry >= 0) & (j >= 44) & np.isfinite(d44)
        mom[valid] = np.where(d44[valid] > 0, 1,
                              np.where(d44[valid] < 0, -1, 1))
        return mom
    raise ValueError(f"unknown certified side {side_name!r}")


def window_entry_index(times, tf: str, now: float | None = None) -> int:
    """Index of the bar strictly before the CURRENT epoch window (live
    analogue of hold.py's ``i_entry``)."""
    W = TF_MINUTES[tf] * 60
    anchor = int(now if now is not None else (times[-1] if times else 0))
    s = anchor // W * W
    return bisect_left(times, s) - 1


def side_at_feed(feed, symbol: str, tf: str, now: float | None = None
                 ) -> tuple[int, dict[str, Any]]:
    """Live certified side for (asset, tf) with honest metadata.

    Reads the feed's CLOSED minute tape only (causal): entry = last bar
    strictly before the current epoch window, exactly the benchmark's
    anchor.  ``meta.warmup`` is True while the lookback history is
    shorter than L (side falls back to ``up`` per the certified rule —
    full coverage, never a skip, never silent).
    """
    pol = summary(symbol, tf)
    if not pol.get("managed"):
        return 0, {"reason": "cell not managed by the hold policy"}
    side_name = pol.get("side")
    meta: dict[str, Any] = {
        "policy_side": side_name, "tier": pol.get("tier"),
        "certified": pol.get("certified"), "warmup": False,
    }
    try:
        st = feed.state(symbol)
        times = list(st.times)
        closes = list(st.closes)
    except Exception:
        return 0, {**meta, "reason": "no tape"}
    if not times or len(times) != len(closes):
        return 0, {**meta, "reason": "empty tape"}
    if not pol.get("certified"):
        # UNGRADEABLE / WARMUP cell: no certified side exists — the
        # live call falls back to the engine raw ladder (side 0 here,
        # caller keeps its own side) and the UI shows the warmup badge
        return 0, {**meta, "warmup": True,
                   "reason": "no certified measurement on 1 h history"}
    if len(times) > 1:
        _diffs = sorted(float(times[k] - times[k - 1])
                        for k in range(1, min(len(times), 22))
                        if times[k] > times[k - 1])
        step_s = max(1, int(round(_diffs[len(_diffs) // 2]))) if _diffs else 60
    else:
        step_s = 60
    i_entry = window_entry_index(times, tf, now)
    if i_entry < 0:
        return 1, {**meta, "warmup": True, "reason": "window start has "
                                                     "no prior bar"}
    import numpy as _np
    closes_a = _np.asarray(closes, dtype=float)
    if side_name == "mom44h":
        # pointwise hourly path needs timestamps; bucket math below
        side = _mom44h_live(times, closes_a, i_entry, side_name)
    else:
        side = side_value(str(side_name), closes_a, i_entry, step_s)
    L = None
    if side_name and side_name.startswith("mom") and side_name[3:].isdigit():
        L = int(side_name[3:])
        step_min = step_s / 60.0
        lb = max(1, int(round(L / step_min)))
        if i_entry < lb:
            meta["warmup"] = True
            meta["lookback_bars"] = lb
            meta["have_bars"] = int(i_entry) + 1
            meta["reason"] = (f"warmup: {i_entry + 1}/{lb} bars of "
                              f"{side_name} history — certified fallback "
                              f"side +1 (hold.py full-coverage rule)")
    return int(side), meta


def _mom44h_live(times, closes, i_entry: int, side_name: str) -> int:
    """44 h hourly-difference rule on the live tape."""
    s = int(times[i_entry])
    target_h = s // 3600 - 44
    target_ts = target_h * 3600
    j = bisect_left(times, target_ts) - 1
    if j < 0:
        return 1
    d44 = float(closes[i_entry]) - float(closes[j])
    if d44 > 0:
        return 1
    if d44 < 0:
        return -1
    return 1


# ─────────────────── row settlement (hold rules) ─────────────────────
def row_settle_rules(symbol: str, tf: str) -> dict[str, Any]:
    """Historical row evidence plus the live prediction deadline contract.

    Same-bar TP/SL ambiguity remains explicitly ungraded. At the configured
    window deadline, however, an unresolved prediction is a loss; its bps
    use the actual deadline mark and later price action is ignored.
    """
    if not is_hold_cell(symbol, tf):
        return {"hold_rules": False}
    g = row_geometry(symbol, tf)
    return {
        "hold_rules": True,
        "row_k": g[0] if g else None,
        "row_m": g[1] if g else None,
        "tie_rule": ("live: both barriers in one closed OHLC bar = "
                     "ambiguous, no W/L; backtest SL-first is pessimistic bound"),
        "deadline_minutes": TF_MINUTES.get(tf),
        "flat_rule": ("unresolved at the configured window deadline = loss; "
                      "bps use the deadline mark and later moves are ignored"),
        "friction": ("charged once per era round trip by the era "
                     "accountant — rows carry none"),
    }


def barrier_payability(tp_bps: float, sl_bps: float, rt_bps: float) -> dict:
    """Is this barrier geometry structurally payable? (P26, in plain terms)

    The 3-year grading found the decisive defect: the certified geometry
    aimed a target (~23 bps on BTC tf1) INSIDE the round trip (~29 bps),
    so 86 % of windows "won" and the book still lost ~29 bps per trade.

    ``payable`` is False when the target cannot clear the round trip at
    all, or when the reward:risk is lottery-shaped (a 1:40 geometry wins
    often and loses the account).  The caller must treat False as a
    refusal to issue the lock, not as a warning.
    """
    tp = float(tp_bps or 0.0)
    sl = float(sl_bps or 0.0)
    rt = float(rt_bps or 0.0)
    if tp <= 0 or sl <= 0:
        return {"payable": False, "reason": "degenerate barrier",
                "tp_bps": tp, "sl_bps": sl, "rt_bps": rt}
    efficiency = (tp - rt) / tp            # share of the target after cost
    rr = tp / sl
    # the two refusals, stated as numbers rather than adjectives
    below_cost = tp < MIN_TP_OVER_RT * rt
    lottery = rr < MIN_REWARD_RISK
    return {
        "payable": not (below_cost or lottery),
        "below_cost": bool(below_cost),
        "lottery_shape": bool(lottery),
        "tp_bps": round(tp, 2), "sl_bps": round(sl, 2), "rt_bps": round(rt, 2),
        "efficiency": round(efficiency, 4),
        "reward_risk": round(rr, 4),
        "min_tp_bps": round(MIN_TP_OVER_RT * rt, 2),
        "min_reward_risk": MIN_REWARD_RISK,
        "reason": ("target sits inside the round trip" if below_cost else
                   "reward:risk below the lottery floor" if lottery else
                   "payable geometry"),
    }


#: USER RULE (absolute): a trade may never pay less than it risks.
RR_LIVE_MIN = 1.0


def _cost_aware(symbol: str, entry: float, side: int, scale_px: float,
                k: float, m: float) -> tuple[float, float, dict[str, Any]]:
    """(tp_px, sl_px, meta) with the round-trip floor enforced.

    The certified gross geometry (k=0.15, m≈0.55) deliberately aims the
    target at a fraction of the measured window move, because a tight
    target maximises the FIRST-TOUCH hit rate.  That is a hit-rate
    metric, not a money metric: on BTC tf1 the target is ~23 bps while
    the Binance round trip is ~29 bps, so 86 % of windows "win" and the
    book still bleeds ~29 bps per trade (measured 2024-2026, see
    ``backtest/results/wr_audit_independent.json``).

    The floor: a target closer than ``MIN_TP_OVER_RT`` x round trip is
    widened to exactly that floor, keeping the stop where the certified
    rule put it.  Widening a target can only LOWER the hit rate, never
    raise it — so the reported win rate becomes attainable rather than
    decorative.
    """
    # CERTIFIED GEOMETRY: stop = m x scale, target = k x stop, both kept
    # inside the price (a fat warmup ATR proxy must never push a SELL's TP
    # below zero — the seal refuses that).
    sl_px = min(m * float(scale_px), entry * 0.9)
    tp_px = min(k * sl_px, entry * 0.9)
    rt_bps = round_trip_bps(symbol)
    tp_bps = (tp_px / entry * 1e4) if entry > 0 else 0.0
    floor_bps = MIN_TP_OVER_RT * rt_bps
    widened = bool(tp_bps > 0 and floor_bps > 0 and tp_bps < floor_bps
                   and entry > 0)
    if widened:
        # floor the TARGET; the certified stop is left untouched
        tp_px = floor_bps * 1e-4 * entry

    # ── REWARD:RISK FLOOR (user rule, absolute) ───────────────────────
    # Found 2026-11-27. The cost floor above treated "pays the round trip"
    # as sufficient, but on the certified k=0.15 geometry the target is
    # 0.15x the stop: widening it to 1.5x RT (44.7 bps on ETH) against a
    # 55 bps stop still ships 0.81:1 — a target that cannot pay for its
    # own stop no matter how often it is touched. That is a rule
    # violation in the LIVE geometry, not a display bug: every sealed
    # hold lock was built from it.
    #
    # The repair direction is fixed by the user: a floor may WIDEN THE
    # TARGET and may never NARROW THE STOP. Only when the target cannot
    # legally widen any further (the 0.9x price cap) does the stop give
    # way — and it gives way by getting WIDER, never tighter.
    rr_before = (tp_px / sl_px) if sl_px > 0 else None
    tp_widened_for_rr = False
    if sl_px > 0 and tp_px < RR_LIVE_MIN * sl_px:
        # The stop is already capped at 0.9 x price, so the target can
        # always be widened to pay it — this cap is what makes the floor
        # reachable without ever touching the stop. (No stop-narrowing
        # branch exists here on purpose: a tighter stop raises the loss
        # frequency to buy a prettier ratio, which is the opposite of the
        # user's rule.)
        tp_px = min(RR_LIVE_MIN * sl_px, entry * 0.9)
        tp_widened_for_rr = True
    tp_px = min(tp_px, entry * 0.9) if entry > 0 else tp_px
    ratio = (tp_px / sl_px) if sl_px > 0 else None
    # The floor is structural, not aspirational: the stop can never exceed
    # the shared 0.9 x price cap, so a target at the same cap always pays
    # it. Anything else is a bug and must not reach a seal.
    if ratio is not None and ratio < RR_LIVE_MIN - 1e-9:
        raise AssertionError(
            f"reward:risk {ratio:.4f} below the {RR_LIVE_MIN:g}:1 floor "
            f"({symbol} entry={entry} scale={scale_px} k={k} m={m})")
    meta = {
        "rt_bps": round(rt_bps, 3),
        "tp_bps_certified": round(tp_bps, 3),
        "tp_bps_used": (round(min(tp_px / entry, 0.9) * 1e4, 3)
                        if entry else 0.0),
        "min_tp_bps": round(floor_bps, 3),
        "tp_widened_for_cost": widened,
        "tp_pays_round_trip": bool(tp_bps >= floor_bps) if tp_bps else None,
        #: reward:risk the LIVE lock is actually built on, and the
        #: certified one it started from — both published so no surface
        #: has to infer a ratio from prices it was handed.
        "rr_certified": (round(rr_before, 4) if rr_before else None),
        "rr_live": (round(ratio, 4) if ratio else None),
        "rr_floor": RR_LIVE_MIN,
        "tp_widened_for_rr": tp_widened_for_rr,
        "note": "; ".join(filter(None, [
            ("certified target sits inside the round trip — widened to "
             f"{MIN_TP_OVER_RT}x RT so a win actually pays"
             if widened else "certified target clears the round trip"),
            (f"target widened to the {RR_LIVE_MIN:g}:1 reward:risk floor"
             if tp_widened_for_rr else ""),
        ])),
    }
    return entry + tp_px * side, entry - sl_px * side, meta


def build_row_bars(symbol: str, tf: str, entry: float, side: int,
                   scale_px: float) -> tuple[float, float] | None:
    """(tp_px, sl_px) for an EVERY-WINDOW row lock from the certified
    decoupled row geometry.  ``scale_px`` = q80 window-move scale at the
    entry (``_scale_at`` semantics, price units).  Cost-aware: see
    ``_cost_aware``."""
    g = row_geometry(symbol, tf)
    if g is None or entry <= 0 or scale_px <= 0 or not side:
        return None
    k, m = g
    tp, sl, _meta = _cost_aware(symbol, entry, side, scale_px, k, m)
    return tp, sl


def build_era_bars(symbol: str, tf: str, entry: float, side: int,
                   scale_px: float) -> tuple[float, float] | None:
    """(tp_px, sl_px) for an **era-ride** lock (§18): SL = m_era·scale
    (guaranteed stop, m ≤ 3), TP = k_era·SL.  The ride itself exits at
    TP, SL, the certified side flipping, or the maximum hold — never at
    the window boundary (a window-end settle is the −RT trade the §18
    probes measured).  Cost-aware: see ``_cost_aware``."""
    g = era_geometry(symbol, tf)
    if g is None or entry <= 0 or scale_px <= 0 or not side:
        return None
    k, m = g
    tp, sl, _meta = _cost_aware(symbol, entry, side, scale_px, k, m)
    return tp, sl

# [removed 2026-11-23] geometry_for_live — dead code: zero references anywhere


def scale_at_bars(bars: tuple, at_ts, tf: str) -> np.ndarray:
    """Certified barrier scale (q80 of trailing W-length moves) — the
    same call hold.grade_cell makes, imported for parity."""
    from backtest.continuous import _scale_at
    t, o, h, l, c, v, step = bars
    W = TF_MINUTES[tf] * 60
    lb = max(2, int(round(W / (int(step) / 60.0))))
    return _scale_at(np.asarray(t), np.asarray(c, dtype=float),
                     np.asarray(at_ts), lb)


def scale_at_feed(feed, symbol: str, tf: str,
                  now: float | None = None) -> float | None:
    """Live pointwise q80 scale on the feed tape (price units) —
    identical estimator to ``scale_at_bars`` at one boundary."""
    try:
        st = feed.state(symbol)
        times = list(st.times)
        closes = list(st.closes)
    except Exception:
        return None
    if len(times) < 16:
        return None
    W = TF_MINUTES[tf] * 60
    if len(times) > 1:
        _diffs = sorted(float(times[k] - times[k - 1])
                        for k in range(1, min(len(times), 22))
                        if times[k] > times[k - 1])
        step_s = max(1, int(round(_diffs[len(_diffs) // 2]))) if _diffs else 60
    else:
        step_s = 60
    lb = max(2, int(round(W / (step_s / 60.0))))
    anchor = int(now if now is not None else times[-1])
    s = anchor // W * W
    i = bisect_left(times, s) - 1
    if i < lb * 2:
        return None
    lo = max(lb, i - 100 * lb)
    js = list(range(lo, i + 1, lb))
    if len(js) < 8:
        return None
    moves = [abs(closes[j] - closes[j - lb]) for j in js]
    return float(np.quantile(np.asarray(moves, dtype=float), 0.80))


# ───────────────────── per-cell ANALYSE timer lock ───────────────────
class CellLockBook:
    """One ANALYSE click → the cell sleeps for its full TF window.

    While ``(asset, tf)`` is locked the app refuses new predictions for
    THAT cell only; every other cell (and the same asset on other TFs)
    stays free.  4 assets × 4 TFs = 16 independent timers.
    """

    def __init__(self, path: str | None = None) -> None:
        self.path = path or os.environ.get(
            "CELL_LOCKS_PATH", os.path.join("data", "cell_locks.json"))
        self._locks: dict[str, float] = {}
        self._load()

    def _key(self, symbol: str, tf: str) -> str:
        return f"{symbol}|{tf}"

    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                raw = json.load(fh)
            self._locks = {k: float(v) for k, v in
                           (raw.get("locks") or {}).items()}
        except (OSError, ValueError, FileNotFoundError):
            self._locks = {}

    def _save(self) -> None:
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"version": 1, "locks": self._locks}, fh)
            os.replace(tmp, self.path)
        except OSError as _sexc:
            _silence_rec("hold_policy:1530", _sexc)

    def enabled(self) -> bool:
        """HOLD_CELL_LOCKS=1 forces on (tests), =0 forces off.

        The DEFAULT is config.HOLD_CELL_LOCKS_DEFAULT — hardcoded 0 in
        version control (Part 6 permanence): continuous mode must never
        stall behind a per-cell timer — ``/api/analyse`` only ever
        refuses when the operator explicitly opted in with
        ``HOLD_CELL_LOCKS=1``.  Legacy suites keep working either way;
        the lock tests force it on with =1."""
        from .config import HOLD_CELL_LOCKS_DEFAULT
        v = os.environ.get("HOLD_CELL_LOCKS")
        if v == "1":
            return True
        if v == "0":
            return False
        return HOLD_CELL_LOCKS_DEFAULT == 1

    def sweep(self, now: float | None = None) -> list[str]:
        """Drop expired (uncleared) locks and corrupt future anchors.

        A lock's lifetime is exactly one bar of its timeframe (armed at
        click, ``until = armed + TF minutes``), so ``until <= now`` IS
        the one-bar-interval age test — an entry that outlived its
        window without being cleared can never refuse a fresh cycle.
        An ``until`` sitting in the future by MORE than one bar is a
        corrupt anchor from a stale run and is dropped the same way.
        Returns the keys removed so the watchdog can log the expiry and
        force a fresh evaluation cycle.
        """
        now = float(now if now is not None else time.time())
        removed: list[str] = []
        for key, until in list(self._locks.items()):
            tf = key.split("|", 1)[-1]
            bar_s = float(TF_MINUTES.get(tf, 22)) * 60.0
            if until <= now or until - now > bar_s + 1.0:
                self._locks.pop(key, None)
                removed.append(key)
        if removed:
            self._save()
        return removed

    def remaining(self, symbol: str, tf: str,
                  now: float | None = None) -> float:
        if not self.enabled():
            return 0.0
        now = float(now if now is not None else time.time())
        until = float(self._locks.get(self._key(symbol, tf), 0.0))
        return max(0.0, until - now)

    def locked(self, symbol: str, tf: str,
               now: float | None = None) -> bool:
        return self.remaining(symbol, tf, now) > 0

    def until(self, symbol: str, tf: str) -> float:
        return float(self._locks.get(self._key(symbol, tf), 0.0))

    def start(self, symbol: str, tf: str, *, now: float | None = None,
              minutes: int | None = None) -> dict[str, Any]:
        """Arm the timer for this cell (called at ANALYSE click)."""
        now = float(now if now is not None else time.time())
        mins = int(minutes if minutes is not None
                   else TF_MINUTES.get(tf, 22))
        until = now + mins * 60.0
        self._locks[self._key(symbol, tf)] = until
        self._save()
        return {"symbol": symbol, "tf": tf, "locked_until": until,
                "minutes": mins, "remaining_s": round(until - now, 1)}

    def clear(self, symbol: str, tf: str) -> None:
        self._locks.pop(self._key(symbol, tf), None)
        self._save()

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        now = float(now if now is not None else time.time())
        out: dict[str, Any] = {}
        for symbol, tf in known_cells():
            rem = self.remaining(symbol, tf, now)
            out[f"{symbol}|{tf}"] = {
                "locked": rem > 0,
                "remaining_s": round(rem, 1),
                "locked_until": self.until(symbol, tf),
                "minutes": TF_MINUTES[tf],
                "can_analyse": rem <= 0,
            }
        return out


CELL_LOCKS: CellLockBook | None = None


def cell_locks() -> CellLockBook:
    global CELL_LOCKS
    with _lock:
        if CELL_LOCKS is None:
            CELL_LOCKS = CellLockBook()
        return CELL_LOCKS
