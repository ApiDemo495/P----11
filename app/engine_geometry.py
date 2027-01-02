"""Pure recheck, verdict, and published-geometry helpers (extracted from app/engine.py)."""
from __future__ import annotations

import asyncio
import logging
import os

from .config import RECHECK_CONF_REACH, RECHECK_PASS_SCORE, TF_ORDER
from .silence import record as _silence_rec

log = logging.getLogger("engine.geometry")

def _recheck_prediction(*, direction: int, conf: float, floor: float,
                        feed_age_s, voters: dict, levels_ok: bool,
                        ratio, lock_dir: int, tfs_computed: int,
                        exp_bps=None, exp_n: int = 0,
                        exp_bps_all=None, exp_n_all: int = 0,
                        exp_sd=None, pa_conflict: bool = False,
                        asymmetric_ok: bool = False) -> dict:
    """The analysis RECHECK — correctness is hard, opinion is graded.

    It used to be a flat AND of seven checks, so a single soft
    disagreement ("only 2 of 5 voters agreed", "confidence 0.34 vs floor
    0.35") printed NO TRADE even for a perfectly serviceable call. Markets
    are never unanimous and the old gate demanded unanimity, so it never
    fired: the "always says no trade / pessimistic" report.

    Hard checks cover runtime correctness and the user's geometry contract:
      * fresh tape and all configured timeframe inputs are available;
      * valid preview levels exist; sealing raises only sub-1:1 targets to 1:1.
      * a newly computed side does not contradict an already sealed window.

    Consensus, confidence, price-action disagreement, and measured expectancy
    are reported as evidence, never issuance vetoes. The score is descriptive
    only. Every check is included so weakness is named beside the full-size
    side rather than converted into a silent NO TRADE.
    """
    checks: list[dict] = []
    hard_failed: list[str] = []

    def add(name: str, ok: bool, detail: str, weight: float,
            hard: bool = False, credit: float | None = None) -> None:
        c = {"name": name, "ok": bool(ok), "detail": detail,
             "weight": float(weight), "hard": bool(hard)}
        if credit is not None:
            c["credit"] = round(max(0.0, min(1.0, float(credit))), 4)
        checks.append(c)
        if hard and not ok:
            hard_failed.append(name)

    live_ok = feed_age_s is not None and feed_age_s <= 20
    add("live data", live_ok,
        (f"feed age {feed_age_s:.1f}s" if feed_age_s is not None
         else "no ticks yet"), 0.0, hard=True)
    add("all timeframes computed", tfs_computed >= len(TF_ORDER),
        f"{tfs_computed}/{len(TF_ORDER)} timeframes in this run", 0.0, hard=True)

    agreeing = [k for k, v in voters.items()
                if v and direction and (v > 0) == (direction > 0)]
    disagreeing = [k for k, v in voters.items()
                   if v and direction and (v > 0) != (direction > 0)]
    n_agree = len(agreeing)
    add("subsystem consensus", direction != 0 and n_agree >= 3,
        (f"{n_agree} of {len(voters)} independent formula subsystems side "
         f"with this {'BUY' if direction > 0 else 'SELL'}"
         + (f" — for: {', '.join(agreeing)}" if agreeing else "")
         + (f"; against: {', '.join(disagreeing)}" if disagreeing else "")
         + f" (a head-count of {len(voters)} subsystem votes; "
           f"{3} or more agreeing = agreement; it is not a price target)")
        if direction else "no direction to agree with",
        0.45, credit=(min(1.0, n_agree / 4.0) if direction else 0.0))
    add("strong opposing price action", not pa_conflict,
        ("closed-bar structure + level + trigger oppose the proposed side; "
         "risk disclosed, side retained" if pa_conflict else
         "no strong context-gated conflict"), 0.0, hard=False)

    # ASYMMETRIC TIER GEOMETRY (user order 2026-12-10): when the
    # abstention gate selected a sub-1:1 rung (tight TP / structural
    # SL, net-EV positive), the recheck accepts R in [0.25, 1.0) for
    # THIS card.  OFF/default keeps the strict 1:1–4:1 contract.
    _ratio_min = 0.25 if (asymmetric_ok and float(ratio or 0.0) < 1.0) \
        else 1.0
    ratio_ok = bool(levels_ok and ratio is not None
                    and _ratio_min <= float(ratio) <= 4.0)
    add("preview levels valid", ratio_ok,
        (f"input TP:SL ratio {ratio}; "
         + ("asymmetric tier geometry (>= 0.25:1, net-EV checked)"
            if _ratio_min < 1.0 else
            "minimum is 1:1 and compliant geometry is preserved")
         if ratio is not None else "no levels"), 0.0, hard=True)

    conf_credit = (min(1.0, max(0.0, conf) / floor) if floor > 0 else 0.0)
    above_floor = direction != 0 and conf > floor
    # A failed confidence check must NAME the numbers, not just the check:
    # "confidence above floor" alone sent users hunting for which number
    # missed (68bbb922 regression pin).
    _conf_detail = (f"conf {conf:.3f} vs floor {floor:.3f}" if above_floor
                    else f"confidence below floor ({conf:.3f} ≤ {floor:.3f})"
                         f" — gap {floor - conf:.3f}")
    add("confidence above floor", above_floor, _conf_detail,
        0.30, hard=False,
        credit=conf_credit if direction != 0 else 0.0)
    reachable = direction != 0 and conf >= RECHECK_CONF_REACH * floor
    add("conviction within reach of the floor", reachable,
        f"conf {conf:.3f} vs minimum {RECHECK_CONF_REACH * floor:.3f} "
        "reference (weak confidence is not a veto)", 0.0, hard=False)

    if exp_bps is not None and exp_n >= 20:
        # Keep the measured mean, sample count and t-stat as evidence. Even
        # strong negative expectancy remains a risk disclosure, not a gate.
        import math as _m
        _t = None
        if exp_sd and exp_n > 1:
            _t = exp_bps / (float(exp_sd) / _m.sqrt(exp_n))
        _all = (f" · all-time {exp_bps_all:+.1f} bp/window over n={exp_n_all}"
                if exp_bps_all is not None and exp_n_all else "")
        add("measured expectancy (settled ledger)", exp_bps > 0,
            f"recent {exp_bps:+.1f} bp/window over n={exp_n} settled"
            + (f" (t={_t:.2f}" + (", significant" if _t <= -2.0 else
                                  ", not significant") + ")"
               if _t is not None else "")
            + _all, 0.20, hard=False,
            credit=(1.0 if exp_bps > 0 else
                    max(0.0, min(1.0, 0.5 + 0.25 * (_t or -2.0)))))
    if lock_dir:
        agrees = direction == lock_dir
        # SUPERSEDES, NOT A VETO (user order 2026-12): a fresh
        # user-triggered ANALYSE may legitimately flip the side — the
        # seal supersedes the open lock (predlock.supersede) and the
        # pair is re-aligned to the new side. Reporting the mismatch
        # stays (it must be visible), but as INFORMATIONAL evidence:
        # blocking here was what made RECHECK fail 100 % on a side
        # change ("AGREES WITH LOCKED CALL" hard rule).
        add("agrees with locked call", agrees,
            ("locked " + ("BUY" if lock_dir > 0 else "SELL")
             + " vs analysis " + ("BUY" if direction > 0 else
                                  "SELL" if direction < 0 else "FLAT")
             + ("" if agrees else
                " · supersedes_prior_lock (informational — the fresh "
                "ANALYSE replaces the open side; ladder re-aligned)")),
            0.0, hard=False)

    graded = [c for c in checks if c["weight"] > 0]
    total_w = sum(c["weight"] for c in graded) or 1.0
    score = sum(c["weight"] * (c.get("credit", 1.0 if c["ok"] else 0.0))
                for c in graded) / total_w
    failed = [c["name"] for c in checks if not c["ok"]]
    passed = (not hard_failed) and direction in (-1, 1)
    if hard_failed:
        _det = {c["name"]: c["detail"] for c in checks if c["hard"]}
        verdict = ("WATCH ONLY — hard rule failed: " + "; ".join(
            f"{n} ({_det.get(n, '')})" for n in hard_failed))
    elif direction == 0:
        verdict = "NO CALL — no direction to issue"
    elif passed:
        verdict = (f"SIGNAL ISSUED — graded evidence score {score:.2f} "
                   f"(reference {RECHECK_PASS_SCORE:.2f}; score is not a veto)"
                   + (f"; risks disclosed: {', '.join(failed)}" if failed
                      else "; all measured checks green"))
    else:
        verdict = (f"WATCH ONLY — graded score {score:.2f} < "
                   f"{RECHECK_PASS_SCORE:.2f}; weakest: "
                   + ", ".join(c["name"] for c in graded if not c["ok"]))
    return {"passed": bool(passed), "checks": checks, "failed": failed,
            "hard_failed": hard_failed, "score": round(score, 4),
            "threshold": RECHECK_PASS_SCORE,
            "note": ("correctness and user rules are hard; consensus and "
                     "confidence are graded — the market is never unanimous"),
            "verdict": verdict}


from .engine_shared import _calibration_delta as _calibration_delta


def _locks_path() -> str:
    """Where the Signal Lock Protocol persists frozen contracts.

    PRED_LOCKS_PATH lets the test suite keep its manufactured locks out of
    the running app's file: engines in one pytest session used to inherit a
    lock written by an earlier test (old price, old levels), and the fresh
    cycle then found TP1 already satisfied — a failure with no code change
    and no relation to the test's subject.
    """
    return os.environ.get("PRED_LOCKS_PATH") or "data/locks.json"


def _lock_emotion_text(dom) -> str:
    """Human text for the LOCKED banner's emotion field.

    `dominant` is a dict (deviation ranking carries the name, the channel
    id, the citation and the tie count). Handing that dict to an f-string
    leaked a raw Python repr into the banner; this is the one place that
    turns it into words, and it never prints a dict.
    """
    if isinstance(dom, dict):
        name = (dom.get("name") or (f"E{dom['id']}" if dom.get("id")
                                    else "unknown emotion"))
        inten = float(dom.get("intensity") or 0.0)
        return f"{name} · {inten:.0%} intensity"
    return str(dom or "")


# ── heavy-pass executor ────────────────────────────────────────────────
# A SEPARATE, small pool for the CPU-bound passes (GRC, analyse, readiness
# dry-run, snapshot build). The first attempt used asyncio.to_thread, which
# runs on the SAME default executor FastAPI uses for every sync route — so
# "off the loop" work simply moved the stall into the request pool: with the
# analytics queue saturated, /api/health and /api/snapshot queued behind it
# (measured: 3.1 s round-trip, lag 6.6 s on a 2-core box). Bounded to the
# core count so jobs cannot pile up either.
import concurrent.futures as _fut
import functools as _ft

_PASS_WORKERS = max(2, min(4, (os.cpu_count() or 2)))
_pass_pool = _fut.ThreadPoolExecutor(max_workers=_PASS_WORKERS,
                                    thread_name_prefix="engine-pass")


async def run_pass(fn, /, *args, **kwargs):
    """Run a CPU-bound pass on the engine's own pool (never the loop)."""
    loop = asyncio.get_running_loop()
    call = _ft.partial(fn, *args, **kwargs)
    return await loop.run_in_executor(_pass_pool, call)


def _sync_block() -> dict:
    """§1.4 snapshot clock: one shared snapshot_ts + the 5 countdowns."""
    try:
        from .sync_clock import CLOCK
        return CLOCK.countdowns()
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as _exc:
        _silence_rec("engine_geometry:block", _exc)
        return {}


def _metacog_block() -> dict:
    """§4 metacognition telemetry: per-cell status + Exp3 weights."""
    try:
        from .metacognition import CELL_IDS, MC
        return {
            "statuses": {f"{s}|{t}": MC.status(s, t) for s, t in CELL_IDS},
            "weights": MC.cell_weights(),
        }
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as _exc:
        _silence_rec("engine_geometry:block", _exc)
        return {}


def _verdict_rule(*a, **k):
    from .verdict import public_verdict as _pv
    return _pv(*a, **k)


def _committee_block() -> dict:
    """§5 four-agent committee: the last vote each prediction cast."""
    try:
        from .agent_committee import COMMITTEE
        last = COMMITTEE.last
        return {"vote_count": COMMITTEE.vote_count,
                "last": last.as_dict() if last else None}
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as _exc:
        _silence_rec("engine_geometry:committee", _exc)
        return {"vote_count": 0, "last": None}


def public_verdict(symbol: str, tf: str, direction: int, confidence: float,
                   tier: str | None, issue_note: str | None = None,
                   ) -> tuple[bool, str, str]:
    """Backwards-compatible re-export — the rule lives in app/verdict.py."""
    return _verdict_rule(symbol, tf, direction, confidence, tier, issue_note)


def resolve_verdict(symbol: str, tf: str, direction: int, confidence: float,
                    tier: str | None, issue_note: str | None = None,
                    ) -> tuple[bool, str, str, int]:
    """Same rule, plus the SIDE it resolved to (the trend flip lives there)."""
    from .verdict import resolve as _res
    return _res(symbol, tf, direction, confidence, tier, issue_note)


def calib_should_record(done: dict, key: tuple[str, str], move: float) -> bool:
    """True once per settled window, whichever grading path asks first.

    Two paths grade the same window at the same boundary (the paired
    ``calib_p``/``calib_h`` rings and the lock-learning pass), and both used
    to append — so every window was counted twice in the calibration panel
    and in its Brier score. The wake is identified by the realised move,
    which is frozen for a settled window.
    """
    prev = done.get(key)
    if prev is not None and abs(float(prev) - float(move)) < 1e-12:
        return False
    done[key] = float(move)
    return True


def _trend_evidence(symbol: str, tf: str, side: int) -> dict:
    """The trend gate's own reading, for the card's evidence block."""
    try:
        from . import trend_gate
        return trend_gate.check(symbol, tf, side)
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as _exc:
        _silence_rec("engine_geometry:block", _exc)
        return {}


def _reside_published_geometry(card: dict, side: int, *,
                               allow_asymmetric: bool = False) -> dict:
    """Mirror a card's frozen geometry onto the side it is ABOUT to print.

    THE LAST LINK IN THE WRONG-SIDE TP CHAIN (2026-11-29). ``reconcile_card``
    can FLIP the published side at print time (the trend rule fades a chase),
    and the old contract said the flipped card keeps the ORIGINAL side's
    levels with ``flip_pending_levels = True`` — which nothing ever resolved.
    The live board then printed ``▼ BEARISH`` above a TARGET LADDER whose
    every rung sat ABOVE the entry: "why is TP above entry in a sell?".

    A flip is a NEW call on the SAME frozen measurement: reflect the pair
    about the entry (distances preserved — app/levels.mirror), rebuild the
    canonical ladder on the new side, and re-side every tracked rung. The
    stored cycle itself is never mutated: this is the published VIEW, and
    the sealed record stays as it was graded. The repair is disclosed in
    ``levels_note`` — a silent correction can never look like a measurement.
    """
    try:
        side = int(side)
    except (TypeError, ValueError):
        side = 0
    if not isinstance(card, dict) or side not in (-1, 1):
        return card
    entry = None
    for cand in (card.get("entry"), (card.get("level_contract") or {}).get("entry"),
                 (card.get("canonical") or {}).get("entry")):
        try:
            f = float(cand)
        except (TypeError, ValueError):
            continue
        if f > 0:
            entry = f
            break
    if entry is None:
        return card
    from .levels import mirror as _mirror

    def _fix_pair(tp, sl, src_side):
        if not tp or not sl:
            return tp, sl
        tp, sl = float(tp), float(sl)
        # read the pair's OWN side off its geometry — never trust a label
        pair_side = 1 if tp > entry else -1
        if pair_side == side:
            return tp, sl
        fixed = _mirror({"entry": entry, "tp": tp, "sl": sl,
                         "direction": pair_side}, side)
        if fixed:
            return float(fixed["tp"]), float(fixed["sl"])
        tp_d, sl_d = abs(tp - entry), abs(entry - sl)
        return entry + side * tp_d, entry - side * sl_d

    notes = []
    src_side = -side   # a pending flip means the stored pair is the other side
    # 1) the plain pair fields
    ntp, nsl = _fix_pair(card.get("tp"), card.get("sl"), src_side)
    if ntp and nsl:
        if (float(card.get("tp") or 0) != ntp
                or float(card.get("sl") or 0) != nsl):
            notes.append("entry/TP/SL mirrored onto the published side "
                         "(frozen distances preserved)")
        card["tp"], card["sl"] = round(ntp, 8), round(nsl, 8)
        card["tp_dist"] = round(abs(ntp - entry), 8)
        card["sl_dist"] = round(abs(entry - nsl), 8)
        if card.get("sl_dist"):
            card["ratio"] = round(card["tp_dist"] / card["sl_dist"], 6)
    # 2) the locked contract (the "LOCKED CONTRACT TP … (WRONG SIDE)" line)
    lc = card.get("level_contract")
    if isinstance(lc, dict) and lc.get("tp"):
        lct, lcs = _fix_pair(lc.get("tp"), lc.get("sl"), lc.get("side") or src_side)
        if lct and lcs and (float(lc.get("tp") or 0) != lct
                            or float(lc.get("sl") or 0) != lcs):
            lc = dict(lc)
            lc["tp"], lc["sl"] = round(lct, 8), round(lcs, 8)
            lc["side"] = side
            lc["direction"] = side
            lc["tp_dist"] = round(abs(lct - entry), 8)
            lc["sl_dist"] = round(abs(entry - lcs), 8)
            if lc["sl_dist"]:
                lc["ratio"] = round(lc["tp_dist"] / lc["sl_dist"], 6)
            lc["display_mirrored"] = True
            lc["display_mirror_of"] = lc.get("id")
            card["level_contract"] = lc
            notes.append("locked-contract TP/SL mirrored onto the published side")
        elif lct and lcs:
            # the pair is already on the published side — but a stale
            # side/direction LABEL ("side: LONG" over a sell contract) is
            # the same report in words. Re-label it to match the geometry.
            _want_lbl = "LONG" if side > 0 else "SHORT"
            if (str(lc.get("side") or "").upper() not in (_want_lbl,)
                    or int(lc.get("direction") or 0) != side):
                lc = dict(lc)
                lc["side"] = _want_lbl
                lc["direction"] = side
                card["level_contract"] = lc
                notes.append("locked-contract side label re-sided onto the "
                             "published side")
    # 3) the canonical ladder (TARGET LADDER / chart rungs)
    can = card.get("canonical")
    if isinstance(can, dict) and can.get("horizon_tp"):
        from .contracts import build_contract as _build_canon
        cntp, cnsl = _fix_pair(can.get("horizon_tp"), can.get("sl"),
                               can.get("direction") or src_side)
        mins = [int(r.get("minutes") or 0)
                for r in (can.get("rungs") or []) if r.get("minutes")]
        fresh = _build_canon(
            symbol=str(can.get("symbol") or card.get("symbol") or ""),
            timeframe=str(can.get("timeframe") or card.get("tf") or ""),
            direction=side, entry=entry,
            horizon_tp=float(cntp), sl=float(cnsl),
            minutes=mins or [1], atr=float(can.get("atr") or 0.0),
            base_confidence=float(can.get("base_confidence") or 0.0),
            final_confidence=float(can.get("final_confidence") or 0.0),
            cci_adjusted=float(can.get("cci_adjusted") or 0.0),
            cycle_id=can.get("cycle_id"),
            source=str(can.get("source") or "measured-moves")
            + "+display-mirror",
        )
        if fresh:
            fresh["display_mirrored"] = True
            if (float(can.get("horizon_tp") or 0) != float(cntp or 0)
                    or float(can.get("sl") or 0) != float(cnsl or 0)
                    or int(can.get("direction") or 0) != side):
                notes.append("target ladder re-sided onto the published side")
            card["canonical"] = fresh
    # 4) the tracked rungs (TP1..TP4 rows incl. sub-timeframes)
    fixed_targets = []
    for t in (card.get("targets") or []):
        t = dict(t) if isinstance(t, dict) else dict(t)
        lvl = t.get("level")
        if lvl:
            try:
                lvf = float(lvl)
                if lvf > 0 and entry > 0:
                    t["level"] = round(entry + side * abs(lvf - entry), 8)
            except (TypeError, ValueError) as _sexc:
                _silence_rec("engine:605", _sexc)
        t["direction"] = side
        fixed_targets.append(t)
    if fixed_targets:
        card["targets"] = fixed_targets
    # ── STRICT 1:1 MINIMUM (user order 2026-11-29: "never ever give me
    # any predictions below 1:1 tp sl ratio — it can give above but not
    # below"). No published pair, contract or canonical horizon may sit
    # below 1:1 reward:risk. The measured stop is preserved; only a
    # sub-1:1 target moves out to exactly 1:1, disclosed like every other
    # display repair.
    try:
        from .levels import floor_rr as _frr
        if allow_asymmetric:
            # ASYMMETRIC TIER GEOMETRY (user order 2026-12-10): the
            # abstention gate selected a sub-1:1 rung for this cell —
            # the 1:1 display floor must not raise it back (OFF mode
            # never sets the flag, so the default path is untouched).
            _frr = lambda *_a, **_k: None
        _flo = _frr({"entry": entry, "tp": card.get("tp"),
                     "sl": card.get("sl"), "direction": side}, side)
        if _flo and _flo.get("rr_normalized_from") is not None:
            card["tp"] = _flo["tp"]
            card["tp_dist"] = _flo.get("tp_dist")
            card["ratio"] = _flo.get("ratio")
            notes.append("target raised to the 1:1 minimum (never below)")
        lc = card.get("level_contract")
        if isinstance(lc, dict) and lc.get("tp"):
            _flc = _frr(dict(lc), side)
            if _flc and _flc.get("rr_normalized_from") is not None:
                lc = dict(lc)
                for _k in ("tp", "tp_dist", "sl_dist", "ratio"):
                    if _k in _flc:
                        lc[_k] = _flc[_k]
                lc["rr_normalized_from"] = _flc["rr_normalized_from"]
                card["level_contract"] = lc
                notes.append("locked-contract target raised to the 1:1 "
                             "minimum (never below)")
        can = card.get("canonical")
        if isinstance(can, dict) and can.get("horizon_tp") and can.get("sl"):
            _ce = float(can.get("entry") or entry)
            _ch = float(can.get("horizon_tp"))
            _cs = float(can.get("sl"))
            if (not allow_asymmetric) and _ce > 0 \
                    and abs(_ce - _cs) > 0 \
                    and abs(_ch - _ce) < abs(_ce - _cs):
                can = dict(can)
                can["horizon_tp"] = round(_ce + side * abs(_ce - _cs), 8)
                can["rr_normalized_from"] = round(
                    abs(_ch - _ce) / abs(_ce - _cs), 4)
                card["canonical"] = can
                notes.append("canonical horizon raised to the 1:1 minimum "
                             "(never below)")
    except Exception:
        log.exception("1:1 floor failed for %s/%s",
                      card.get("symbol"), card.get("tf"))
    # disclosed only when something actually moved — a silent correction can
    # never look like a measurement, and a no-op must never look like one
    card["levels_mirrored"] = bool(notes)
    if notes:
        card["levels_note"] = "; ".join(notes)
    card["flip_pending_levels"] = False
    return card


def _forward_pick(eng, symbol: str, tf: str, raws: dict) -> dict:
    """Measured forward-bucket evidence for a SIDE (win-rate tables).

    WIN-RATE LEVER (user order 2026-11-29: "increase win rate without
    abstention, whatever possible"): once a bucket has settled outcomes,
    its empirical P(up) is a MEASURED probability — strictly better
    evidence than the coin-flip last-bar fallback. This aggregates the
    |raw|-weighted P(up) across the formula tables and returns the side
    the settled record supports, with its sample size. It never invents a
    reading: with no settled bucket it reports ``used: False`` and the
    callers fall through to their existing chain.
    """
    out = {"side": 0, "edge": 0.0, "n": 0, "tables": 0, "used": False,
           "note": "no forward bucket has enough settled readings yet"}
    num = den = 0.0
    n_min = 10 ** 9
    for fid, v in (raws or {}).items():
        try:
            w = abs(float(v))
            p, n = eng.forward.p_up(int(fid), symbol, tf, float(v))
        except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, RuntimeError) as _exc:
            _silence_rec("engine_geometry:forward_pick", _exc)
            continue
        if p is None or w <= 0:
            continue
        num += w * (float(p) - 0.5)
        den += w
        n_min = min(n_min, int(n))
        out["tables"] += 1
    if den <= 0 or not out["tables"]:
        return out
    edge = num / den
    out.update({
        "side": 1 if edge > 0.0 else (-1 if edge < 0.0 else 0),
        "edge": round(edge, 4),
        "n": int(0 if n_min >= 10 ** 9 else n_min),
        "used": True,
        "note": (f"forward-bucket P(up) {50.0 + 50.0 * edge:.1f}% across "
                 f"{out['tables']} formula table(s) (min bucket "
                 f"n={out['n']}) — the settled record, not a guess"),
    })
    return out
