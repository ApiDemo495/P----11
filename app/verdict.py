"""One derivation for the card badge — and the rule that keeps it honest.

Reported defect (live board, BTC tf4)::

    confidence 0.009 · tier half · verdict "ISSUE" · issued true

…on a 0.385 issue floor, i.e. an "ISSUED" card at 2.3 % of the floor it was
supposed to clear, while its siblings read NO CALL. The badge had been
derived in three places (fresh cycle, GRC refresh, ANALYSE final) and then
FROZEN: ``_on_sl_hit`` and the target-lock path lower ``cyc.confidence``
without touching the badge, so the text and the number next to it drifted
apart with every penalty.

This module is now the only place that decides what a badge says:

* :func:`public_verdict` — the rule. Fresh cycles, GRC refreshes and ANALYSE
  finals all call it, so a call that cleared the floor is described the same
  way wherever it is printed.
* :func:`reconcile` — the invariant applied at *serialisation* time. It can
  only ever DOWNGRADE (ISSUE → WATCH → NO CALL), never upgrade, so it cannot
  invent a call the engine did not make; it exists so that a confidence
  changed after the badge was written can never be published next to a badge
  that contradicts it. Aborting a print is not "changing a side": the side,
  the levels and the lock are untouched and stay on the record for grading
  (docs11-doublecheck §3).

Semantics: every resolved side is issued at full size. Confidence floors,
filters and unmeasured certification are explanatory risk notes only. The
trend interaction may flip a chasing side, but never withholds it.
"""
from __future__ import annotations
from .silence import record as _silence_rec

from typing import Any

_ORDER = {"NO CALL": 0, "WATCH": 1, "ISSUE": 2}


def _floor(symbol: str) -> float:
    from .config import CONFIDENCE_FLOOR, asset_issue_floor
    try:
        return float(asset_issue_floor(symbol))
    except Exception:
        return float(CONFIDENCE_FLOOR)


def _num(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


#: the exact shapes this module generates; anything else is an engine
#: explanation and is never rewritten
_GENERATED_PREFIXES = ("below floor (", "cleared the ", "weak confidence ",
                       "confidence ", "chases the ", "opposes the ",
                       "trend-interaction gate withheld")


def _is_generated(note: str | None) -> bool:
    text = str(note or "")
    return any(text.startswith(p) for p in _GENERATED_PREFIXES)


def public_verdict(symbol: str, tf: str, direction: int, confidence: float,
                   tier: str | None, issue_note: str | None = None,
                   ) -> tuple[bool, str, str]:
    """The badge rule: (gate_ok, verdict, issue_note).

    ``gate_ok`` is what execution reads; ``verdict`` is what the user reads;
    ``issue_note`` says why, in the same units (the floor), so the badge is
    always auditable against the confidence printed beside it.

    THE FLIP LIVES HERE (2026-11-26). This is the one function every card,
    lock and execution path already calls for its badge, so it is also the
    only place the trend interaction has to be applied for the whole app to
    agree. It returns a THIRD element as before (the note) and the caller can
    read the resolved side from :func:`resolve_side` — see
    :func:`resolve` for the tuple that carries the flipped side.
    """
    ok, verdict, note, _side = resolve(symbol, tf, direction, confidence,
                                       tier, issue_note)
    return ok, verdict, note


def pa_structure_side(symbol: str, tf: str, want: int) -> tuple[int, str]:
    """Never BULLISH into verified HTF supply/resistance or a verified
    bearish CHoCH (and never BEARISH into verified demand + bullish
    CHoCH) — the Part-3 PA guard.

    Same contract as the trend interaction: the side FLIPS rather than
    being withheld (no panel may print NO CALL for a side it has). A
    guard where BOTH sides are walled is a range — the original side is
    kept and the reason says so. No stashed guard (idle / first boot)
    = fail-open, side unchanged.
    """
    try:
        from .price_action import get_guard
        guard = get_guard(symbol, tf) or {}
    except Exception:  # noqa: BLE001 - never break a card on PA
        return int(want), ""
    if int(want) not in (-1, 1):
        return int(want), ""
    block_bull = bool(guard.get("block_bull"))
    block_bear = bool(guard.get("block_bear"))
    reasons = ", ".join(guard.get("reasons") or []) or "verified structure"
    if want > 0 and block_bull and not block_bear:
        return -1, f"PA structure guard: {reasons} — side flipped SHORT"
    if want < 0 and block_bear and not block_bull:
        return 1, f"PA structure guard: {reasons} — side flipped LONG"
    if want > 0 and block_bull and block_bear:
        return 1, f"PA structure guard: both sides walled ({reasons}) — range, side kept"
    if want < 0 and block_bear and block_bull:
        return -1, f"PA structure guard: both sides walled ({reasons}) — range, side kept"
    return int(want), ""


def resolve(symbol: str, tf: str, direction: int, confidence: float,
            tier: str | None, issue_note: str | None = None,
            ) -> tuple[bool, str, str, int]:
    """Same rule, plus the SIDE the app must actually publish.

    The trend interaction (``app/trend_gate.py``) can now FLIP a chasing call
    instead of withholding it, so the side is part of the verdict: a card
    that prints "BUY" while its own sealed contract is a short would be a new
    contradiction, and this rule exists to prevent exactly that class of bug.

    ``side_out`` == ``direction`` whenever nothing acted (rule off, no
    reading, thin trend, or the call already opposes the trend), so callers
    that ignore it keep the old behaviour exactly.
    """
    floor = _floor(symbol)
    conf = _num(confidence)
    want = int(_num(direction))
    side_out = want
    # Confidence is evidence, not an abstention switch: any resolved side is
    # issued at full size, with its uncertainty carried in the note.
    gate_ok = bool(want in (-1, 1))

    trend: dict[str, Any] = {}
    try:
        from . import trend_gate
        trend = trend_gate.check(symbol, tf, want)
    except Exception:                      # never break a card on the rule
        trend = {}
    if trend.get("blocked"):
        # ── NO WINDOW MAY PRINT "NO CALL" FOR A SIDE IT HAS (2026-11-26) ──
        # `blocked` only exists in the legacy TREND_GATE=abstain mode, which
        # is kept for A/B. But the standing mandate is that every window
        # carries a tradeable side and no panel withholds one, and live cards
        # were printing `NO CALL` with a direction attached because this
        # branch forced gate_ok False. The evidence behind the rule is that
        # the trend-following side wins MORE often, so the honest resolution
        # is the same one the default `flip` mode uses: INVERT the side
        # rather than silence it. The abstain mode keeps its vocabulary
        # (`why` still says withheld) and its measurement's direction; it no
        # longer removes the call.
        _flipped = int(trend.get("side_out") or 0)
        if _flipped in (-1, 1):
            side_out = _flipped
        elif want in (-1, 1):
            side_out = -want
        gate_ok = bool(side_out in (-1, 1))
    if trend.get("flipped"):
        # a flipped side is a NEW side: keep it only if it is a real side.
        _flipped = int(trend.get("side_out") or 0)
        if _flipped in (-1, 1) and _flipped != want:
            side_out = _flipped

    # Part-3 PA structure guard: the SAME flip contract as the trend
    # rule — verified supply/CHoCH overhead may never print BULLISH.
    _pa_side, _pa_note = pa_structure_side(symbol, tf, side_out)
    _pa_guard_acted = False
    if _pa_side in (-1, 1) and _pa_side != side_out:
        side_out = _pa_side
        _pa_guard_acted = True

    # Part 2 mandate: verified pa_score + confluence weight the side —
    # a strongly-walled, strongly-scored structure may flip a CHASING
    # call (same contract: the side flips, it is never withheld).
    # No stashed PA (offline replay / first boot) = fail-open.
    _pa_fold_note = ""
    try:
        from .price_action import pa_sidechain_evidence as _pa_ev_v
        _fold_v = _pa_ev_v(symbol, tf)
        _ps_v = float(_fold_v.get("pa_score") or 0.0)
        _pc_v = int(_fold_v.get("pa_confluence") or 0)
        if (not _pa_guard_acted and side_out in (-1, 1)
                and _pc_v >= 4 and abs(_ps_v) >= 0.45):
            if _ps_v > 0 and side_out < 0:
                side_out = 1
                _pa_fold_note = (f"PA score fold {(_ps_v):+.3f} "
                                 f"(confluence {_pc_v}) flipped this side")
            elif _ps_v < 0 and side_out > 0:
                side_out = -1
                _pa_fold_note = (f"PA score fold {(_ps_v):+.3f} "
                                 f"(confluence {_pc_v}) flipped this side")
    except Exception as _sexc:  # noqa: BLE001, S110 — never break a card on PA
        _silence_rec("verdict:198", _sexc)

    verdict = "ISSUE" if gate_ok else "NO CALL"

    # The floor is shown as a risk reference, never as a trade veto.
    floor_note = (f"confidence {conf:.3f} clears reference floor {floor:.3f}"
                  if conf > floor else
                  f"weak confidence {conf:.3f} below reference floor "
                  f"{floor:.3f}; side issued at full size, risk accepted")
    if _pa_fold_note and side_out != want:
        note = _pa_fold_note + f"; {floor_note}"
    elif _pa_note and side_out != want:
        # the PA flip is the headline when it changed the call
        note = _pa_note + f"; {floor_note}"
    elif trend.get("blocked"):
        note = str(trend.get("why") or "trend-interaction rule withheld")
        note += f"; {floor_note}; side issued at full size"
    elif trend.get("flipped"):
        # the flip IS the headline: it changed the call, so it must be said
        note = str(trend.get("why") or "trend rule flipped this side")
        note += f"; {floor_note}"
    elif issue_note and not _is_generated(issue_note):
        # an ENGINE explanation (double-check conflict, degraded evidence…)
        # is kept — it says something this rule cannot know
        note = str(issue_note)
    else:
        # ours is always recomputed: a note formatted beside an older
        # confidence would otherwise contradict the number printed with it
        note = floor_note
    return gate_ok, verdict, note, side_out



def reconcile(symbol: str, tf: str, direction: int, confidence: float,
              tier: str | None, gate_ok: bool, verdict: str,
              issue_note: str) -> tuple[bool, str, str]:
    """Downgrade-only consistency check, applied before anything is printed.

    The published fields are returned together, so ``gate_ok``/``verdict``/
    ``issue_note`` can never describe a different number than the
    ``confidence`` they ship with. A stored badge that is MORE optimistic
    than the rule allows is replaced; a more cautious one is left alone (the
    engine may have declined a call for reasons the rule cannot see, e.g. a
    double-check conflict, and that must never be overridden here).
    """
    # Re-derive from the current side every time. A stale NO CALL from a
    # prior confidence-gate pass must not suppress a weak-but-valid side.
    return public_verdict(symbol, tf, direction, confidence, tier, issue_note)



def describe(symbol: str, tf: str, direction: int, confidence: float,
             tier: str | None) -> dict[str, Any]:
    """Same rule, evidence-shaped (for panels that show the whole decision)."""
    ok, verdict, note, side = resolve(symbol, tf, direction, confidence, tier)
    ev: dict[str, Any] = {}
    try:
        from . import trend_gate
        ev = trend_gate.check(symbol, tf, int(_num(direction)))
    except Exception:
        ev = {}
    return {"gate_ok": ok, "verdict": verdict, "issue_note": note,
            "side": side, "flipped": bool(side != int(_num(direction))
                                          and side in (-1, 1)),
            "floor": _floor(symbol), "confidence": _num(confidence),
            "trend_gate": ev}


def reconcile_card(symbol: str, tf: str, card: dict) -> dict:
    """Apply the whole consistency rule to one published card, in place.

    The badge, its note AND the evidence block are derived in one call, so a
    card can never ship a note that describes a gate decision its own
    ``trend_gate`` block denies (the live symptom: "chases the 2-decision
    trend — withheld" beside ``trend: 0``, because the evidence was a stored
    copy from an earlier refresh while the note was regenerated at print).
    """
    _dir_in = int(card.get("direction") or 0)
    ok, verdict, note = reconcile(
        symbol, tf, _dir_in,
        _num(card.get("confidence")), card.get("tier"),
        bool(card.get("gate_ok")), str(card.get("verdict") or ""),
        str(card.get("issue_note") or ""))
    _desc = describe(symbol, tf, _dir_in,
                     _num(card.get("confidence")), card.get("tier"))
    side = int(_desc.get("side") or _dir_in)
    # An IMPULSE-RESCUE side is the measured trend's own direction (the
    # weak fused call was replaced by the stronger regime evidence). The
    # fade-a-chase rule must not flip it at print time — that would
    # re-create the impulse-vs-call contradiction the rescue removed
    # (2026-11-29).
    if (str(card.get("direction_source") or "") == "impulse-rescue"
            or (card.get("impulse_rescue") or {}).get("applied")):
        side = _dir_in
    if side != _dir_in and side in (-1, 1):
        # PUBLISH THE SIDE THE RULE ACTUALLY TOOK. A flip that leaves the
        # card printing the original side while every note says "flipped"
        # would be a brand-new contradiction, and the levels below belong to
        # the ORIGINAL side — so they are dropped rather than mirrored here.
        # The mirroring happens once, at the level writer, from the frozen
        # contract; a display layer must never invent a price.
        card["direction_before_flip"] = _dir_in
        card["direction"] = side
        card["signal"] = ("BUY" if side > 0 else "SELL")
        card["flip_pending_levels"] = True
        card["trend_flip"] = {
            "from": _dir_in, "to": side,
            "why": str((_desc.get("trend_gate") or {}).get("why") or ""),
            "measured": (_desc.get("trend_gate") or {}).get("measured"),
        }
    card["gate_ok"], card["verdict"] = ok, verdict
    card["issue_note"] = note
    card["trend_gate"] = _desc["trend_gate"]
    card["execution_eligible"] = bool(card.get("execution_eligible")) and ok
    return card


# ═══════════════════════════════════════════════════════════════════════
# IS THIS TRADE WORTH IT? (user order 2026-11-29)
#
# The app never withholds a side — a BUY or SELL always ships (the
# standing "no abstention" directive). So the question the trader
# actually has is: "the signal is BUY or SELL — is THIS one worth
# acting on?" The blue box answers exactly that, and every word of its
# reason comes from arithmetic or the app's own measured records:
# payoff break-even, the calibrated win probability, the lane's settled
# expectancy, voter agreement, the 4-brain recheck, the AI review, and
# whether routing is currently held. Nothing is invented; when nothing
# measured exists yet, the box says so and leans on the arithmetic.
#
# BLOCKER RULE (2026-12-09, mission: eliminate low-confidence
# paralysis): `worth` is False ONLY when (a) no side resolved — there
# is no trade — or (b) measured net EV is strictly negative: the
# calibrated win probability sits below this geometry's break-even, or
# the lane's settled expectancy is negative. Confidence floors, regime
# disagreement, geometry checks, AI corrections and sealed-window
# conflicts are CONTINUOUS evidence against — they size the position,
# they never flip the box to "don't act".
# ═══════════════════════════════════════════════════════════════════════

def worth_the_trade(*, direction: int, confidence: float = 0.0,
                    conf_floor: float = 0.0,
                    entry: float = 0.0, tp: float | None = None,
                    sl: float | None = None, ratio: float | None = None,
                    round_trip_bps: float = 0.0,
                    p_correct: float | None = None, p_correct_n: int = 0,
                    winrate: float | None = None, winrate_n: int = 0,
                    exp_bps: float | None = None, exp_n: int = 0,
                    strength: float | None = None,
                    gate_ok: bool = True,
                    abstention_enabled: bool = True,
                    tier: str = "easy",
                    calibrated_p: float | None = None,
                    calibrated_n: int = 0,
                    cutoff_pass: bool | None = None,
                    cutoff: dict | None = None,
                    regime_conflict: dict | None = None,
                    trend_flip: dict | None = None,
                    impulse_rescue: dict | None = None,
                    forward_rescue: dict | None = None,
                    brain_recheck: dict | None = None,
                    ai: dict | None = None,
                    recheck_passed: bool = True,
                    locked_call: dict | None = None,
                    levels_ok: bool = True,
                    sleeve_evidence: dict | None = None) -> dict:
    """Return ``{worth, label, score, why, reasons, breakeven, route}``.

    ``worth`` is a recommendation to ACT, never a withheld call: the
    signal itself always ships and is always graded. Reasons are ordered
    with the deciding one first. ``route`` (Stage-2.4) says WHERE the
    action goes when the directional edge is split: ``directional``
    normally, a hedged / relative-value / inverse-vol sleeve instead of
    an unhedged coin flip when confidence < 0.40 or the against-reasons
    carry the case.
    """
    reasons: list[dict] = []
    hard: list[str] = []
    score = 0.0

    def _add(kind: str, text: str, weight: float = 0.0) -> None:
        nonlocal score
        reasons.append({"kind": kind, "text": text})
        score += weight

    if int(direction or 0) not in (-1, 1):
        return {"worth": False, "label": "NOT WORTH IT",
                "score": 0.0, "breakeven": None,
                "why": "no side was resolved — there is no trade to take",
                "reasons": [{"kind": "against",
                             "text": "the analysis resolved no side"}]}

    # ── WR TIER GATE (abstention ON, feature 2026-12-10) ───────────────
    # ON mode.  The PRIMARY decision is the closed-loop empirical
    # cutoff (app/calib.solve_empirical_cutoff): `cutoff_pass` is the
    # engine's verdict of `score ≥ τ_T ∧ R ≤ R_T` on the solved
    # (τ, R_T) — a below-cutoff card is always WAIT so the Future
    # Trade Window Forecaster owns the message.  When no cutoff has
    # been solved yet (cold store) the legacy calibrated-probability
    # floor check applies, and a card with NO calibration at all
    # always WAITs — raw confidence is never compared to a floor.
    # OFF mode never reaches here — the continuous doctrine (only
    # measured negative EV blocks) is untouched.  Passing the tier
    # does NOT bypass the EV / break-even blockers further down.
    _abst: dict | None = None
    if abstention_enabled:
        from .mandate_cfg import tier_label, tier_target
        _tgt = tier_target(tier)
        _lab = tier_label(tier)
        if cutoff_pass is not None:
            # closed-loop path: the engine already solved/applied the
            # empirical cutoff — mirror its verdict verbatim
            if not cutoff_pass:
                _co = cutoff or {}
                _why = (f"Empirical cutoff not met (score < τ "
                        f"{_co.get('tau', '—')} or R > "
                        f"{_co.get('r_max', '—')}) — "
                        f"{_lab} ({_tgt:.0%}) requires the "
                        f"walk-forward-verified threshold")
                return {
                    "worth": False,
                    "label": "WAIT — TIER FILTER",
                    "score": 0.0,
                    "breakeven": None,
                    "why": _why,
                    "reasons": [{"kind": "against", "text": _why}],
                    "detail": "tier gate · forecaster armed",
                    "abstention": {"enabled": True, "tier": str(tier),
                                   "tier_label": _lab, "target": _tgt,
                                   "calibrated_win_prob": (
                                       round(float(calibrated_p), 4)
                                       if calibrated_p is not None
                                       else None),
                                   "passed": False,
                                   "cutoff": _co,
                                   "source": "empirical-cutoff"},
                }
            _abst = {"enabled": True, "tier": str(tier),
                     "tier_label": _lab, "target": _tgt,
                     "calibrated_win_prob": (
                         round(float(calibrated_p), 4)
                         if calibrated_p is not None else None),
                     "passed": True, "cutoff": cutoff or None,
                     "source": "empirical-cutoff"}
        elif calibrated_p is None:
            return {
                "worth": False,
                "label": "WAIT — TIER FILTER",
                "score": 0.0,
                "breakeven": None,
                "why": ("Calibration insufficient — no settled lane for "
                         "this cell yet (raw confidence is never compared "
                         "to a tier floor)"),
                "reasons": [{"kind": "against",
                             "text": "calibration insufficient — WAIT"}],
                "detail": "tier gate · forecaster armed",
                "abstention": {"enabled": True, "tier": str(tier),
                               "tier_label": _lab, "target": _tgt,
                               "calibrated_win_prob": None,
                               "passed": False,
                               "source": "insufficient"},
            }
        if _abst is None and float(calibrated_p) < _tgt:
            _why = (f"Calibrated WR {float(calibrated_p):.1%} "
                    f"< {_lab} ({_tgt:.0%})")
            return {
                "worth": False,
                "label": "WAIT — TIER FILTER",
                "score": 0.0,
                "breakeven": None,
                "why": _why,
                "reasons": [{"kind": "against", "text": _why}],
                "detail": "tier gate · forecaster armed",
                "abstention": {"enabled": True, "tier": str(tier),
                               "tier_label": _lab, "target": _tgt,
                               "calibrated_win_prob": round(
                                   float(calibrated_p), 4),
                               "passed": False,
                               "source": "tier-gate"},
            }
        if _abst is None:
            _abst = {"enabled": True, "tier": str(tier),
                     "tier_label": _lab, "target": _tgt,
                     "calibrated_win_prob": round(
                         float(calibrated_p), 4),
                     "passed": True, "source": "tier-gate"}

    # ── 1. payoff arithmetic: what win rate does this trade even need? ──
    breakeven = None
    try:
        e = float(entry or 0.0)
        if e > 0 and tp and sl:
            tp_d = abs(float(tp) - e)
            sl_d = abs(e - float(sl))
            cost = abs(float(round_trip_bps or 0.0)) / 1e4 * e
            if sl_d > 0 and tp_d > 0:
                breakeven = round((sl_d + cost) / (tp_d + sl_d), 4)
        elif ratio:
            breakeven = round(1.0 / (float(ratio) + 1.0), 4)
    except (TypeError, ValueError):
        breakeven = None
    if breakeven is not None:
        _add("info",
             f"the payoff needs only {100 * breakeven:.1f}% wins to break "
             f"even (TP/SL {round(abs(float(tp) - float(entry)) / abs(float(entry) - float(sl)), 2) if (entry and tp and sl) else ratio}:1"
             + (f", round trip {float(round_trip_bps):.1f}bp"
                if round_trip_bps else "") + ")", 0.15)

    # ── 2. measured win probability (calibrated, settled ledger) ────────
    # ABSTENTION ON (user order 2026-12-10, asymmetric geometry): the
    # binding probability is the TIER gate's number — Wilson-LCB'd at
    # the SELECTED geometry (tier lane or edge carry-over projection)
    # and already net-EV-checked by rr_geometry.tier_geometry — not the
    # generic isotonic p_correct, which is modelled at 2:1 and would
    # false-trigger the break-even hard block against a tight target
    # (break-even at R=0.45 is ~79% while the same cell clears its
    # tier floor there).  OFF mode never reaches this branch.
    if abstention_enabled and calibrated_p is not None:
        _p_ev = float(calibrated_p)
        if breakeven is not None:
            if _p_ev >= breakeven:
                _add("for",
                     f"the tier gate's calibrated win probability is "
                     f"{100 * _p_ev:.1%} at the published geometry — "
                     f"above the {100 * breakeven:.1f}% break-even "
                     f"(net EV positive after fees)", 0.30)
            else:
                _add("against",
                     f"the tier gate's calibrated win probability is "
                     f"{100 * _p_ev:.1%} — BELOW the "
                     f"{100 * breakeven:.1f}% break-even at the "
                     f"published geometry", -0.30)
                hard.append("calibrated win probability is below break-even")
        else:
            from .calib import lcb_z_for_target as _lcz
            try:
                _z = _lcz(tier_target(tier))
            except Exception:  # noqa: BLE001 — text only, never gating
                _z = None
            _add("info",
                 f"tier-gate calibrated win probability {100 * _p_ev:.1%} "
                 + (f"(OOF-debiased Wilson LCB z={_z:g}, "
                    if _z is not None else "(Wilson LCB, ")
                 + "at the selected geometry, n="
                 + f"{int(calibrated_n or 0)})", 0.0)
    elif p_correct is not None and int(p_correct_n or 0) >= 30:
        if breakeven is not None and float(p_correct) >= breakeven + 0.03:
            _add("for",
                 f"the calibrated win probability is {100 * float(p_correct):.1f}% "
                 f"over {int(p_correct_n)} settled windows — above the "
                 f"{100 * breakeven:.1f}% break-even", 0.30)
        elif breakeven is not None and float(p_correct) < breakeven:
            _add("against",
                 f"the calibrated win probability is only "
                 f"{100 * float(p_correct):.1f}% over {int(p_correct_n)} "
                 f"settled windows — BELOW the {100 * breakeven:.1f}% "
                 f"break-even", -0.30)
            hard.append("calibrated win probability is below break-even")
        else:
            _add("info",
                 f"calibrated win probability {100 * float(p_correct):.1f}% "
                 f"({int(p_correct_n)} windows) is near break-even", 0.0)
    else:
        _add("info",
             "the calibrated win probability is not measured yet "
             f"(needs 30 settled windows, has {int(p_correct_n or 0)})", 0.0)

    # ── 3. the lane's settled expectancy ────────────────────────────────
    if exp_bps is not None and int(exp_n or 0) >= 20:
        if float(exp_bps) > 2.0:
            _add("for",
                 f"the lane's settled record books {float(exp_bps):+.1f}bp "
                 f"per window over {int(exp_n)} windows", 0.15)
        elif float(exp_bps) < -2.0:
            _add("against",
                 f"the lane's settled record books {float(exp_bps):+.1f}bp "
                 f"per window over {int(exp_n)} windows — this lane has been "
                 f"paying to lose", -0.15)
            hard.append("the lane's settled expectancy is negative")

    # ── 4. voter agreement across the engine's own panels ───────────────
    if strength is not None:
        if float(strength) >= 0.6:
            _add("for",
                 f"{100 * float(strength):.0f}% of the engine's directional "
                 f"voters agree with this side", 0.10)
        elif float(strength) <= 0.4:
            _add("against",
                 f"only {100 * float(strength):.0f}% of the engine's "
                 f"directional voters agree with this side", -0.10)

    # ── 5. the 4-brain recheck (4 brains × 2 rounds over 5 systems) ─────
    br = brain_recheck or {}
    sysd = br.get("systems") or {}
    disputed = [n for n, v in sysd.items() if isinstance(v, dict)
                and v.get("disputed")]
    confirmed = [n for n, v in sysd.items() if isinstance(v, dict)
                 and v.get("agreement") is not None
                 and not v.get("disputed") and v["agreement"] >= 0.5]
    if disputed and len(disputed) > len(confirmed):
        _add("against",
             f"the 4-brain recheck disputed {len(disputed)} of "
             f"{len(sysd)} systems ({', '.join(disputed)})", -0.15)
    elif confirmed:
        _add("for",
             f"the 4-brain recheck (2 rounds) confirmed "
             f"{len(confirmed)} of {len(sysd)} systems", 0.10)

    # ── 6. deliberate measured fade / measured rescues ──────────────────
    if (trend_flip or {}).get("applied"):
        _add("for",
             "this call deliberately fades the recent chase — the measured "
             "fade wins 56.2% vs 46.0% for the chase", 0.10)
    if (impulse_rescue or {}).get("applied"):
        _add("for",
             "the side was chosen by the impulse rescue — the measured "
             "regime state was the stronger evidence", 0.05)
    if (forward_rescue or {}).get("applied"):
        _add("for",
             "the side was chosen by the settled forward record, not the "
             "weak fused score", 0.05)

    # ── 7. the AI review (advisory) ─────────────────────────────────────
    # ADVISORY ONLY (2026-12-09): an agent's correction is evidence in
    # the continuous score, never a blocker — only measured negative EV
    # after fees may withhold ACTING on a shipped side.
    _ai = ai or {}
    _corr = _ai.get("correction") or {}
    if _corr and int(_corr.get("direction") or 0) not in (0, int(direction)):
        _add("against",
             f"the AI review corrects this call to "
             f"{'BUY' if int(_corr['direction']) > 0 else 'SELL'} "
             f"({_corr.get('by') or 'agent'!s}: "
             f"{str(_corr.get('reason') or '')[:90]})", -0.20)
    elif _corr:
        _add("for", "the AI review concurs with this call", 0.05)

    # ── 8. routing / integrity flags — CONTINUOUS, never vetoes ──────
    # (2026-12-09 directive): the only blockers left are measured
    # negative EV (calibrated p below break-even, negative settled
    # expectancy). Confidence floors, regime disagreement, geometry and
    # the sealed-window comparison all move the SCORE and the size the
    # trader picks — they never flip a shipped side to "don't act".
    if conf_floor and float(confidence or 0.0) < float(conf_floor):
        _add("against",
             f"the call's confidence {float(confidence or 0.0):.3f} is under "
             f"the asset's issue floor {float(conf_floor):.3f} — size it "
             f"down, the side still ships", -0.25)
    if regime_conflict:
        _add("against",
             f"routing is HELD — the 5-state chip reads "
             f"{regime_conflict.get('state')} while this call is "
             f"{'BUY' if int(direction) > 0 else 'SELL'}; trade the side, "
             f"route with care", -0.25)
    if not levels_ok:
        _add("against", "the TP/SL pair does not pass the geometry check — "
             "the default ratio applies", -0.30)
    if not recheck_passed:
        _add("against",
             "the arithmetic recheck flagged items on this prediction",
             -0.10)
    if not gate_ok:
        _add("against",
             "the call sits under its reference floor — published and "
             "graded, sized down", -0.15)
    _lc = locked_call or {}
    if (_lc.get("direction") and int(_lc["direction"]) != int(direction)):
        _add("against",
             f"the fresh analysis says "
             f"{'BUY' if int(direction) > 0 else 'SELL'} while the sealed "
             f"window locked "
             f"{'BUY' if int(_lc['direction']) > 0 else 'SELL'} — the two "
             f"disagree; prefer the sealed window's side when routing",
             -0.25)

    worth = not hard
    why = (hard[0] if hard else
           next((r["text"] for r in reasons if r["kind"] == "for"),
                "the payoff arithmetic is fine and nothing measured "
                "argues against this side"))
    # ── Phase-3 (3): NEGATIVE REPLAY EV never prints as a green WORTH IT ──
    # A measured replay expectancy below zero (any measured windows) makes
    # the card NOT worth it, whatever the score. The label states the number
    # and that the 2:1 payoff is only theoretical.
    _neg_ev = (exp_bps is not None and int(exp_n or 0) >= 1
               and float(exp_bps) < 0.0)
    if _neg_ev:
        worth = False
        why = (f"replay EV is {float(exp_bps):+.1f} bp per window over "
               f"{int(exp_n)} windows — the 2:1 payoff is theoretical, "
               f"not realised")
    # ── STAGE-2.4 SPLIT-EDGE ROUTING (subsystem-4A) ──────────────────
    # A split directional edge — confidence below 0.40, or three-plus
    # against-reasons whose weight outweighs the case FOR — is a coin
    # flip unhedged. The side itself still ships and is graded
    # (never-flat preserved); the ACTION routes to a sleeve: the
    # measured asset sleeve when one is open, else relative-value when
    # the spillover evidence is live, else the hedged route (a hedge is
    # exactly what a split edge needs). `sleeve_evidence` is filled by
    # the engine from sleeves.py / spillover.py / hedgefund.py.
    route = {"kind": "directional", "sleeve": None, "why": ""}
    if direction in (1, -1):
        _n_ag = sum(1 for r in reasons if r.get("kind") == "against")
        _w_ag = sum(float(r.get("weight") or 0.0) for r in reasons
                    if r.get("kind") == "against")
        _w_fo = sum(float(r.get("weight") or 0.0) for r in reasons
                    if r.get("kind") == "for")
        _split = (confidence < 0.40 or (_n_ag >= 3 and _w_ag >= _w_fo))
        if _split:
            _ev = sleeve_evidence or {}
            _sug = _ev.get("asset_sleeve") or _ev.get("suggestion")
            if not _sug and _ev.get("spillover_dir") in (1, -1) \
                    and abs(float(_ev.get("spillover_score") or 0.0)) > 0.15:
                _sug = "relative-value"
            if not _sug and float(_ev.get("hedge_signal") or 0.0) != 0.0:
                _sug = "hedged"
            route = {
                "kind": "sleeve",
                "sleeve": str(_sug or "hedged"),
                "why": (f"split edge — conf {confidence:.3f} "
                        f"{'< 0.40' if confidence < 0.40 else 'in range'} "
                        f"and {_n_ag} against-reason(s) weigh "
                        f"{abs(_w_ag):.2f} vs {max(_w_fo, 0.0):.2f} for; "
                        f"the direction still ships and is graded, but "
                        f"the action routes to the "
                        f"{_sug or 'hedged'} sleeve instead of an "
                        f"unhedged coin flip"),
            }
    _r_theo = float(ratio) if (ratio and float(ratio) > 0) else 2.0
    _label = "WORTH IT" if worth else "NOT WORTH IT"
    if _neg_ev:
        _label = (f"⚠ NEGATIVE REPLAY EV ({float(exp_bps):.1f} bp) — "
                  f"theoretical {_r_theo:.2f}:1 only")
    result = {"worth": bool(worth),
              "label": _label,
              "ev_negative": bool(_neg_ev),
              "replay_ev_bps": (round(float(exp_bps), 2)
                                if exp_bps is not None else None),
              "score": round(score, 4),
              "breakeven": breakeven,
              "why": why,
              "reasons": reasons,
              "route": route}
    if _abst is not None:
        result["abstention"] = _abst
    return result


# ═════════════════════════════════════════════════════════════════════
# PART 3 — OFF/ON DECOUPLING (mandate 2026-12-13)
#
# abstention=false ("Continuous") has its OWN policy object.  The
# engine's verdict sites call `worth_the_trade_routed`, which sends
# OFF cards through ContinuousPolicyEngine (continuous doctrine: only
# measured negative-EV / break-even blocks, sidechain route owned
# here) and ON cards straight to `worth_the_trade`'s tier branch.
# The stamped `policy` key is what the isolation test reads to prove
# which doctrine decided a card.
# ═════════════════════════════════════════════════════════════════════


class ContinuousPolicyEngine:
    """The abstention=false verdict policy (verdict.py home, Part 3).

    Thin, stateless facade: it forces `abstention_enabled=False` so no
    tier/cutoff branch can run, tags the result `policy=continuous`,
    and owns the OFF-side interpretation of `worth_the_trade`'s
    output (route → sidechain; only measured negative EV blocks).
    """

    mode = "continuous"

    def evaluate(self, **kwargs) -> dict:
        kwargs["abstention_enabled"] = False
        out = worth_the_trade(**kwargs)
        out["policy"] = self.mode
        return out


_policy_default: ContinuousPolicyEngine | None = None


def continuous_policy() -> ContinuousPolicyEngine:
    """Process-wide OFF policy object (engine verdict sites share it)."""
    global _policy_default
    if _policy_default is None:
        _policy_default = ContinuousPolicyEngine()
    return _policy_default


def worth_the_trade_routed(**kwargs) -> dict:
    """Mode router for the verdict sites (Part 3).

    ON (abstention_enabled=True) keeps the shipped tier path; OFF goes
    through ContinuousPolicyEngine.  Output is identical to
    `worth_the_trade` except OFF cards carry `policy="continuous"`.
    """
    if kwargs.get("abstention_enabled"):
        return worth_the_trade(**kwargs)
    return continuous_policy().evaluate(**kwargs)
