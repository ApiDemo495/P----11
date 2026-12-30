"""Cost gate — the only honest reason to issue a directional call.

(Merged from the f07a39b8 line, where this module lived at
``app/edge_gate.py``; renamed because the 605bdcca line carries a different
statistical sleeve-certification module under that name. Its report is
``backtest/results/DERIVS_SCAN.md`` and its contract suite is
``tests/test_cost_gate.py``.)

Background
==========
The 2026-11 falsification programme (see `backtest/results/DERIVS_SCAN.md`)
settled every candidate per-bar structure on a *sequential, single-position*
book with taker fills at the next bar open, stop-wins-ties, and per-fold
purged out-of-fold evaluation.  The result is uniform on those lanes:
**gross** expectancy is between -3 and +8 bp per round trip, while friction
is 12-24 bp.  Net expectancy is therefore negative on every measured
per-bar lane, and the deficit is structural (fee / sigma), not a tuning
problem.  (Two fourth-pass event sleeves once read positive and now sit in
``SLEEVES`` as ``rejected``: their numbers did not reproduce from a
from-scratch rebuild — see ``docs/ALPHA_RESEARCH.md`` §0.  Certified event
sleeves live in ``app/edge_gate.py``, not here.)

This module turns that measurement into a product decision.  A card may
still show a direction — the model is a forecast, and forecasts are allowed
to be uncertain — but the *tradeability* verdict comes from here:

    expected_net_bp = measured_gross_bp - friction_bp

with `measured_gross_bp` read from an explicit registry of out-of-fold
measurements (never from the live fit, which would be circular) and
`friction_bp` from the live microstructure cost model.  When the margin is
not there, the state is `blocked` and the note says by how much.

That is deliberately unflattering: a system that says "no edge at this
cost" is worth more than one that predicts 51 % and loses 12 bp a trade.
"""

from __future__ import annotations

# Minimum expected net edge (bp per round trip) we require before calling a
# lane tradable.  Half of one tick of slippage, so a lane cannot pass on
# rounding noise.
MIN_MARGIN_BP = 2.0
# Part-4 mandate — the order-level Net-Fee Clearance Floor: an OFF-mode
# published TP must gross at least 2.5x the round trip (e.g. 0.6 bp vs
# 12.0 bp NEVER publishes raw). This is the ORDER floor; the ON-mode
# certified clearance (barriers.FEE_CLEAR_MULT = 2.2 at every rung
# geometry) is deliberately untouched — raising it would shrink ON
# rungs and break the published tier floors.
FEE_FLOOR_MULT = 2.5

#: ONE cost source for every gate in this module: reads the active
#: `VenueProfile` per asset (`spot_generic` strictly for PAXG, active
#: profile for crypto perps) including slippage (`effective_taker_rt_bps`).
#: Falls back to `backtest.data.venue_rt` only if `venue_profiles` fails.
def _venue_fee_bps(asset: str = "BTC") -> float:
    sym = str(asset or "BTC").upper().replace("USDT", "").strip()
    try:
        from . import venue_profiles as _vp
        act = _vp.get_active_profile()
        if sym.startswith("PAXG"):
            sp = _vp.builtin_presets()["spot_generic"]
            if act.id == "spot_generic" and act.bnb_discount_enabled:
                sp.bnb_discount_enabled = True
            return float(sp.effective_taker_rt_bps())
        base_rt = float(act.effective_taker_rt_bps())
        try:
            from backtest.data import SLIPPAGE_BPS as _SLIP
            asset_slip = float(_SLIP.get(sym, act.slippage_bps))
            extra_slip = max(0.0, asset_slip - float(act.slippage_bps))
            return base_rt + 2.0 * extra_slip
        except Exception:                               # noqa: BLE001
            return base_rt
    except Exception:                                   # noqa: BLE001
        try:
            from backtest.data import venue_rt
            return float(venue_rt(sym))
        except Exception:                               # noqa: BLE001
            return 22.0 if sym.startswith("PAXG") else 12.0


DEFAULT_FEE_BP = _venue_fee_bps("BTC")

# Horizon buckets in minutes -> the lane a measurement belongs to.
_BUCKETS = ((0, 90, "intraday"), (90, 720, "session"),
            (720, 2880, "swing"), (2880, 10 ** 9, "position"))

# Out-of-fold gross expectancy per round trip, sequential book, taker fills.
# n / t_stat are carried so the note can never overstate the evidence.
#
# PAXGUSDT (spot-only, long-only, no funding, 20 bp RT taker / 15 bp w/ BNB)
# is restored as an active asset with real 6y measurements from
# `scripts/research_paxg_6y.py` (`PAXG_tsmom_30_60_LO`, blind OOS 2025-2026:
# n=21, +43.36%, PF 3.28, DSR 0.523 — intentionally marked insufficient /
# experimental because n<100 and DSR<0.95). SOL has no legacy per-bar row so
# it honestly falls through to _UNMEASURED.
MEASURED: dict[tuple[str, str], dict] = {
    ("BTC", "intraday"): {"gross_bp": 0.6, "n": 15664, "t_stat": 3.0,
                          "source": "ensemble 1m h=60, 5 folds"},
    ("ETH", "intraday"): {"gross_bp": -1.0, "n": 858, "t_stat": -3.0,
                          "source": "ensemble 1h h=12, 5 folds"},
    ("BNB", "intraday"): {"gross_bp": 3.0, "n": 899, "t_stat": 2.4,
                          "source": "ensemble 1h h=12, 5 folds"},
    ("BTC", "session"): {"gross_bp": 5.4, "n": 261, "t_stat": 1.3,
                         "source": "ensemble 1h pt3/sl1.5, 5 folds"},
    ("ETH", "session"): {"gross_bp": 7.7, "n": 241, "t_stat": 0.6,
                         "source": "ensemble 1h pt3/sl1.5, 5 folds"},
    ("BNB", "session"): {"gross_bp": 7.0, "n": 254, "t_stat": 0.9,
                         "source": "ensemble 1h pt3/sl1.5, 5 folds"},
    ("BTC", "swing"): {"gross_bp": 3.6, "n": 194, "t_stat": 1.6,
                       "source": "cascade fade k15 z4, 5 folds"},
    ("ETH", "swing"): {"gross_bp": -2.4, "n": 237, "t_stat": -2.2,
                       "source": "cascade fade k15 z4, 5 folds"},
    ("BNB", "swing"): {"gross_bp": 1.3, "n": 196, "t_stat": 2.1,
                       "source": "cascade fade k15 z4, 5 folds"},
    ("PAXG", "position"): {"gross_bp": 207.05, "n": 21, "t_stat": 1.8,
                           "source": "PAXG_tsmom_30_60_LO spot 1h blind OOS 2025-26 (IS n=41 +67.9bp; DSR=0.523 experimental)"},
}

_UNMEASURED = {"gross_bp": 0.0, "n": 0, "t_stat": 0.0,
               "source": "no out-of-fold measurement"}

# ─────────────────────── event sleeves (third pass) ───────────────────────
# Measured with `backtest.derivs_scan --only events` on the multi-year archive
# (spot 1h 2024-01 -> 2026-09, BTC USD-M perp 1h + funding/basis 2023-01 ->
# 2025-11), five purged folds, asymmetric convex exits, maker-pullback entry
# filled one bar later (adverse selection).  `status` is the verdict, not a
# hope: "rejected" means it was tried and did not clear the fee.
SLEEVES: dict[str, dict] = {
    "paxg_tsmom_spot": {
        "asset": "PAXG", "tf": "position", "status": "unproven",
        "trigger": "spot 1h close > EMA50d, 30d ret > +1.5%, 60d ret > +2.0% (long-only)",
        "execution": "spot_generic taker 20 bp RT (15 bp BNB) + 2 bp slip, no funding, "
                     "SL max(2.5*ATR72, 1.5%), exit close < EMA50d",
        "period": "2021-01-01 -> 2026-12-29 (IS 2021-24 | OOS 2025-26)", "n": 21,
        "gross_bp": 207.05, "fee_bp": 22.0, "net_bp": 185.05,
        "profit_factor": 3.28, "boot_t": 1.80, "folds": "OOS 2025-26",
        "qualifies": False,
        "note": "EXPERIMENTAL PAPER-ONLY: real 6y PAXG spot 1h OOS +43.36% (PF 3.28, DD -20.86% "
                "vs B&H +35.51% / DD -38.55%), IS +18.47% (PF 1.67, n=41), full 6y $10->$16.98 "
                "(vs B&H $20.76). DSR=0.523 (<0.95) and OOS n=21 (<30), not statistically conclusive.",
    },
    "eth_catchup": {
        "asset": "ETH", "tf": "session", "status": "rejected",
        "trigger": "BTC 3h impulse >= 0.5σ while ETH has priced < 30 % of it",
        "execution": "maker pullback 0.25σ, next-bar fill, stop 1.0σ, "
                     "trail 3.0σ, 48h horizon",
        "period": "2024-01-01 -> 2026-09-30", "n": 180,
        "gross_bp": 25.0, "fee_bp": 8.0, "net_bp": 17.0,
        "profit_factor": 1.31, "boot_t": 1.26, "folds": "4/5",
        "qualifies": False,
        # RETRACTED (docs/ALPHA_RESEARCH.md §0): the +17 bp / PF 1.31
        # reading did not reproduce from a from-scratch rebuild —
        # overlapping trades counted as independent, friction charged per
        # episode in places, best-of-535 selection. The numbers stay on the
        # record so nobody re-discovers them as new; the verdict is
        # rejected, never shown as live evidence. The certified successor
        # is catchup_subhour_spot_15m::ETH in app/edge_gate.py.
        "note": "RETRACTED per ALPHA_RESEARCH §0 (not reproducible: "
                "overlapping trades, per-episode friction, best-of-535 "
                "selection) — kept on record, never live evidence",
    },
    "btc_squeeze": {
        "asset": "BTC", "tf": "swing", "status": "rejected",
        "trigger": "vol compression + funding crowding + breakout with "
                   "volume surge",
        "execution": "same convex plan", "period": "2023-01 -> 2025-11",
        "n": 172, "gross_bp": 14.4, "fee_bp": 8.0, "net_bp": 6.4,
        "profit_factor": 1.24, "boot_t": 1.02, "folds": "4/5",
        "note": "RETRACTED per ALPHA_RESEARCH §0 (vol_z::BTC scores -24.3 "
                "bp OOF on rebuild) — kept on record, never live evidence",
    },
    "btc_basis_fade": {
        "asset": "BTC", "tf": "swing", "status": "rejected",
        "trigger": "|funding z| >= 1.5 with basis dislocation, volume "
                   "climax and a rejection wick",
        "execution": "same convex plan", "period": "2023-01 -> 2025-11",
        "n": 3, "gross_bp": -33.0, "fee_bp": 8.0, "net_bp": -41.0,
        "profit_factor": 0.0, "boot_t": 0.0, "folds": "0/5",
        "note": "too few exhaustion events to power a test, and negative",
    },
    "bnb_catchup": {
        "asset": "BNB", "tf": "session", "status": "rejected",
        "trigger": "as eth_catchup", "execution": "as eth_catchup",
        "period": "2024-01 -> 2026-09", "n": 352, "gross_bp": 1.1,
        "fee_bp": 8.0, "net_bp": -6.9, "profit_factor": 0.83,
        "boot_t": -1.23, "folds": "1/5",
        "note": "BNB does not catch up to BTC impulses in this sample",
    },
}


def bucket(minutes: float) -> str:
    """Map a holding horizon in minutes to its measurement bucket."""
    m = float(max(0.0, minutes))
    for lo, hi, name in _BUCKETS:
        if lo <= m < hi:
            return name
    return "position"


def sleeve_gate(name: str, friction_bps: float | None = None) -> dict:
    """Verdict for one event sleeve at its own execution cost."""
    s = SLEEVES.get(name)
    if not s:
        return {"state": "unknown", "name": name,
                "note": "no such sleeve"}
    if friction_bps is None:
        friction_bps = _venue_fee_bps(s.get("asset", "BTC"))
    net = float(s["gross_bp"]) - float(friction_bps)
    t = abs(float(s["boot_t"]))
    pf = float(s.get("profit_factor", 0.0))
    # the acceptance bar the brief set: net > 0, |t| > 2, PF > 1.25
    qualifies = bool(s["status"] != "rejected" and net > 0 and
                     t >= 2.0 and pf > 1.25)
    if s["status"] == "rejected" or net <= 0:
        state = "blocked"
    elif qualifies:
        state = "open"
    else:
        state = "unproven"
    return {"state": state, "name": name, "asset": s["asset"], "tf": s["tf"],
            "gross_bp": s["gross_bp"], "fee_bp": float(friction_bps),
            "expected_net_bp": round(net, 2),
            "profit_factor": pf, "qualifies": qualifies, "n": s["n"],
            "boot_t": s["boot_t"], "folds": s["folds"],
            "trigger": s["trigger"], "execution": s["execution"],
            "note": s["note"]}


def gates_for(asset: str, friction_bps: float | None = None) -> list[dict]:
    """Every measured sleeve that trades this asset (verdicts included)."""
    want = str(asset).upper()
    if friction_bps is None:
        friction_bps = _venue_fee_bps(want or "BTC")
    return [sleeve_gate(k, friction_bps) for k, v in SLEEVES.items()
            if str(v.get("asset", "")).upper() == want]


def measured(asset: str, tf: str) -> dict:
    """Measured gross expectancy for one lane (never a live fit)."""
    return dict(MEASURED.get((str(asset).upper(), tf), _UNMEASURED))


def required_accuracy(friction_bps: float, sigma_bps: float,
                      k: float = 2.0) -> float:
    """Directional hit rate needed to break even with ±kσ barriers.

    Symmetric barriers of width `k·σ` pay `(2p-1)·k·σ` gross, so the break
    even hit rate is `0.5 + friction / (2·k·σ)`.  This is the number the
    lab should be judged against instead of an absolute accuracy target: at
    1 h on BTC (σ≈40 bp) a 12 bp round trip demands 57.5 % accuracy with
    ±2σ barriers, while at a 5-day hold (σ≈440 bp) it demands 50.7 % — the
    same edge, a totally different requirement.
    """
    s = float(sigma_bps)
    if s <= 0:
        return 1.0
    return 0.5 + float(friction_bps) / (2.0 * float(k) * s)


def breakeven_cost_bps(gross_bp: float) -> float:
    """Round-trip friction at which the measured edge produces zero net."""
    return round(float(gross_bp), 2)


def required_gross_bp(friction_bps: float, margin_bp: float = MIN_MARGIN_BP) -> float:
    """Gross expectancy a lane must show before it may be called tradable."""
    return round(float(friction_bps) + float(margin_bp), 2)


def gate(asset: str, tf: str, friction_bps: float,
         margin_bp: float = MIN_MARGIN_BP) -> dict:
    """Tradeability verdict for one lane at the live cost level.

    state
      open       measured net expectancy clears the margin *and* the evidence
                 is strong (|t| >= 2)
      thin       positive net, inside the margin
      unproven   positive net but |t| < 2 — a hypothesis, not an edge
      blocked    measured net is negative — the fee is not covered
      unmeasured nothing measured yet (n == 0) — the gate cannot answer, and
                 must never render as "fee not covered"
    """
    m = measured(asset, tf)
    gross = float(m["gross_bp"])
    # evidence strength is separate from the cost verdict: a positive but
    # tiny out-of-fold number (|t| < 2 or n < 100 rounds) is a hypothesis,
    # not a measurement, and the note must say so.
    evidence = ("insufficient"
                if (m["n"] < 100 or abs(float(m["t_stat"])) < 2.0)
                else "supported")
    net = gross - float(friction_bps)
    # NO MEASUREMENT IS NOT A FAILED MEASUREMENT.
    #
    # Bug fixed 2026-11-26: with n == 0 the gross is assumed 0, so net comes
    # out negative and the lane was reported as `blocked` — the UI renders
    # that as "COST GATE: FEE NOT COVERED", which asserts the fee has been
    # measured against a real edge and lost. On a cold start nothing has been
    # measured at all, and users saw that "fee not covered" banner on every
    # open. Reporting an unmeasured lane as a failed lane is a false
    # statement about evidence the app does not have.
    if m["n"] == 0:
        return {
            "state": "unmeasured",
            "asset": str(asset).upper(),
            "tf": tf,
            "gross_bp": 0.0,
            "fee_bp": float(friction_bps),
            "friction_bps": round(float(friction_bps), 2),
            "expected_net_bp": None,
            "margin_bp": float(margin_bp),
            "required_gross_bp": required_gross_bp(friction_bps, margin_bp),
            "evidence": "none",
            "note": (f"no out-of-fold measurement for {asset} {tf} yet — "
                     f"the cost gate cannot say whether the "
                     f"{friction_bps:.1f}bp fee is covered. "
                     f"Needs {required_gross_bp(friction_bps, margin_bp):+.1f}bp "
                     f"gross over n>=100 rounds to answer."),
        }
    if net >= margin_bp:
        state = "open"
    elif net > 0:
        state = "thin"
    else:
        state = "blocked"
    if state in ("open", "thin") and evidence == "insufficient":
        state = "unproven"
    need = required_gross_bp(friction_bps, margin_bp)
    note = (f"OOF gross {gross:+.1f}bp (n={m['n']}, t={m['t_stat']:+.1f}, "
            f"evidence {evidence}) vs {friction_bps:.1f}bp friction — "
            f"needs {need:+.1f}bp")
    return {
        "state": state,
        "asset": str(asset).upper(),
        "tf": tf,
        "gross_bp": round(gross, 2),
        "friction_bps": round(float(friction_bps), 2),
        "expected_net_bp": round(net, 2),
        "required_gross_bp": need,
        "breakeven_cost_bps": breakeven_cost_bps(gross),
        "evidence": evidence,
        "n": int(m["n"]),
        "t_stat": float(m["t_stat"]),
        "source": m["source"],
        "note": note,
    }


# ── Part-4: order-level 2.5x fee floor + 25-cell net-EV router ────────

def fee_floor(tp_bps: float, round_trip_bps: float,
              mult: float = FEE_FLOOR_MULT) -> dict:
    """2.5x Net-Fee Clearance Floor for one published order.

    gross TP distance (bp, from entry) must clear ``mult`` x the round
    trip BEFORE the slot is published. Below the floor the card is
    widened to the tightest clearing rung first; if no rung can clear
    it the slot is routed by :func:`best_net_ev_cell` — it is NEVER
    published as a raw negative-EV order.
    """
    need = float(round_trip_bps) * mult
    ok = bool(tp_bps > 0 and round_trip_bps >= 0 and tp_bps >= need)
    return {"ok": ok, "tp_bps": float(tp_bps),
            "required_bps": need, "round_trip_bps": float(round_trip_bps),
            "mult": float(mult),
            "note": (f"gross {tp_bps:g}bp >= {need:g}bp floor"
                     if ok else
                     f"gross {tp_bps:g}bp < {need:g}bp — widen or route")}


def best_net_ev_cell(friction_bps_by_asset: dict | None = None) -> dict | None:
    """Route an unwidenable OFF slot to the best net-EV cell of the
    25 (symbol, tf) matrix — BTC, ETH, BNB, PAXG, SOL x tf1..tf5.

    Net cell = the cell's MEASURED gross expectancy (the OOF number
    that IS the cost gate, binned to its horizon lane) minus the round
    trip friction at that asset. Positive cells only; assets/lanes
    without a measurement are skipped — honest offline fallback, never
    a fabricated pick. Returns None when nothing positive/known.
    """
    from .config import TIMEFRAMES
    best: dict | None = None
    for asset in ("BTC", "ETH", "BNB", "PAXG", "SOL"):
        for tf in ("tf1", "tf2", "tf3", "tf4", "tf5"):
            mins = float((TIMEFRAMES.get(tf) or {}).get("minutes") or 0)
            if not mins:
                continue
            lane = next((name for lo, hi, name in _BUCKETS
                         if lo <= mins < hi), None)
            cell = MEASURED.get((asset, lane)) if lane else None
            if not cell:
                continue
            g = cell.get("gross_bp")
            if not isinstance(g, (int, float)) or not g:
                continue
            rt = _venue_fee_bps(asset)
            if friction_bps_by_asset:
                rt = float(friction_bps_by_asset.get(asset, rt) or rt)
            net = float(g) - rt
            if best is None or net > best.get("net_bp", float("-inf")):
                best = {"symbol": asset, "tf": tf, "lane": lane,
                        "gross_bp": float(g), "round_trip_bps": rt,
                        "net_bp": net}
    if best is None or best["net_bp"] <= 0:
        return None
    return best
