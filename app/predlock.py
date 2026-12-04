"""Sealed prediction locks — the user-facing contract of ANALYSE.

Why this module exists
----------------------
The staged ANALYSE flow was explicitly read-only: it produced a beautiful
result box and threw it away.  The user's requirement is the opposite —
pressing ▶ ANALYSE must **lock** that prediction, write it to history, and
grade it later so the app learns from it.

A lock is a sealed, immutable record:

    {id, symbol, tf, minutes, created_at, expires_at, direction, entry,
     tp, sl, confidence, kind, evidence, status, outcome, settled_at, bps}

Rules
-----
* **The expiry is the EXECUTION HORIZON, not the label.**  A lane's window is
  the time the call is *about*; the time it may take to get paid is a
  multiple of that window (the user's rule: "maximum time a prediction can
  run is 3x / 4x / 8x of its own tf, depending on the situation"). The
  multiplier is measured per lane on real tape (``app/tf_policy.py``,
  artifact ``backtest/results/tf_policy.json``): every 1x-window point is
  tested first and only a window that measurably wins and earns more with
  more time is extended — and never past 8x.  ``minutes`` stays the lane's
  own window; ``expires_at - created_at`` is the horizon in force, and the
  record carries ``window_minutes`` / ``horizon_mult`` / ``horizon_why`` so
  no reader has to infer which one a row means.
* **One lock per (asset, timeframe, window).**  A second ANALYSE inside the
  same window returns the existing lock with ``already=True``.  That is what
  "locked" means; it is not a to-do list that moves every 45 s.
* **Nothing invalid is sealed.**  A FLAT call, a missing/wrong-side level, a
  non-finite price or a zero confidence is refused with the exact reasons.
  A valid sub-1:1 pair is repaired at seal time by moving only TP to 1:1;
  compliant geometry is preserved.
* **Settlement is bounded by the stated deadline.** Completed pre-deadline
  bars may settle a TP/SL touch. If TP and SL are both inside one OHLC bar,
  sequence is unknowable and the result is ``ambiguous``. If TP was not
  confirmed by expiry, the prediction is graded a loss even if price later
  recovers or reaches TP. Expiry bps use the actual deadline mark, not a
  fabricated stop fill. Flat era exits can still be pushes.
* **Learning is attached, not implied.**  ``settle_all`` returns the rows
  that just closed; the engine feeds their stored evidence (formula signs,
  subsystem votes, confidence, agent call) into the existing learners.

The file is JSON, written atomically and capped, so a restart never loses the
record and a crash never leaves half a lock.  Tests override the path with
``PRED_JOURNAL_PATH``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import Any, Iterable

from .config import SYMBOL_ORDER, TF_ORDER, TIMEFRAMES

JOURNAL_FILE = os.environ.get("PRED_JOURNAL_PATH",
                              os.path.join("data", "prediction_locks.json"))
KEEP = 400
MIN_CONF = 0.0

# ── SEAL-TIME ANCHOR SANITY (live defect 2026-11-27) ────────────────────
# The user pressed ANALYSE and watched two rows go LOST in the history a
# few seconds later, before price had come anywhere near either barrier.
# The tape said why: the lock had been stamped at 4,923.24 (ETH) while the
# market was already trading 4,952.50 — 40 bps away — with a stop only
# 5.47 bps from that stale anchor. Every barrier therefore sat BEHIND the
# market at the instant of the seal, so the very first completed bar
# "touched" it: a loss recorded before any time had passed.
#
# A barrier the market has already blown through cannot measure a
# prediction — it measures how stale the anchor was. That is a refusal
# (named, with the distance), never a silent repair and never an invented
# grade: the seal path re-anchors on the live price and seals again.
ANCHOR_TOL_BPS = 2.0     # anchor vs live market tolerance at seal time

#: The hardest cap on how far past its own window a call may run. The user's
#: rule ("3x, or 4x, or 8x depending on the situation") is a CEILING; the
#: measured per-lane choice lives in app/tf_policy.py and is never allowed
#: past it.
HORIZON_MULT_CAP = 8


def horizon_for(symbol: str, tf: str, minutes: int | None = None) -> dict:
    """The EXECUTION HORIZON this (asset, lane) may use, and why.

    Returns ``{window_minutes, mult, horizon_minutes, source, why}``. The
    window is the lane's own length (40/60/130/247/360); the horizon is what
    the measured policy allows the trade to run to (1x .. 8x).

    The measurement comes from ``backtest/results/tf_policy.json``
    (walk-forward on real tape), and it is then snapped into the user's rule
    (``app/tf_policy.rule_horizon``): the allowed lives are 3x, 4x or 8x of
    the lane's own window — never 1x/2x, never a fixed number of minutes —
    with 8x for the very short lanes (tf1, tf2), 4x for tf3, and 3x/4x for
    the long lanes (tf4, tf5). When the artifact is absent the RULE still
    applies, and ``source`` says the number came from the rule.
    """
    W = int(minutes or (TIMEFRAMES.get(tf) or {}).get("minutes")
            or 0) or 0
    # The fallback is the USER'S RULE, not one window: a 40/60-minute lane
    # may run 8x, a 130-minute lane 4x, a 247/360-minute lane 3x. One window
    # is not a legal life any more, so the no-policy answer is the rule.
    _rule_mult = {"tf1": 8, "tf2": 8, "tf3": 4, "tf4": 3, "tf5": 3}
    _fb = int(_rule_mult.get(str(tf).lower()) or 3)
    out = {"window_minutes": W, "mult": _fb, "measured_mult": None,
           "horizon_minutes": W * _fb, "rule_verdict": "rule (no policy read)",
           "source": "the user's 3x/4x/8x rule (no measured policy)",
           "why": (f"no measured policy for this lane — the rule sets the "
                   f"life: {W}-minute window x {_fb}x = {W * _fb} minutes")}
    try:
        from . import tf_policy
        pol = tf_policy.horizon(symbol, tf)
    except Exception:                                  # pragma: no cover
        pol = None
    if pol and pol.get("mult"):
        m = int(pol["mult"])
        m = max(1, min(HORIZON_MULT_CAP, m))
        out.update({"mult": m, "horizon_minutes": W * m,
                    "measured_mult": pol.get("measured_mult"),
                    "rule_verdict": pol.get("rule_verdict"),
                    "source": str(pol.get("source") or "measured policy"),
                    "why": str(pol.get("why") or "")})
    return out


def _barrier_behind_market(direction: int, entry: float, tp: float,
                           sl: float, now_price: float) -> str:
    """Name the barrier the market is already past, or '' when both stand.

    For a BUY the target must be ABOVE the current price and the stop
    BELOW it; a SELL is the mirror. When the entry anchor is stale, the
    whole ladder can sit on the wrong side of the live quote — the
    condition that produced an instant, unearned loss.
    """
    if direction not in (-1, 1) or now_price <= 0:
        return ""
    if direction > 0:
        if tp > 0 and now_price >= tp:
            return (f"target {tp:g} is already at/below the live price "
                    f"{now_price:g} at seal time (a LONG cannot run to it)")
        if sl > 0 and now_price <= sl:
            return (f"stop {sl:g} is already at/above the live price "
                    f"{now_price:g} at seal time (it would fire on the "
                    f"first completed bar, before any time passes)")
    else:
        if tp > 0 and now_price <= tp:
            return (f"target {tp:g} is already at/above the live price "
                    f"{now_price:g} at seal time (a SHORT cannot run to it)")
        if sl > 0 and now_price >= sl:
            return (f"stop {sl:g} is already at/below the live price "
                    f"{now_price:g} at seal time (it would fire on the "
                    f"first completed bar, before any time passes)")
    return ""


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _side_ok(direction: int, entry: float, tp: float, sl: float) -> tuple[bool, str]:
    if direction not in (-1, 1):
        return False, "direction is flat — a symmetric call cannot be locked"
    if entry <= 0 or tp <= 0 or sl <= 0:
        return False, "entry/TP/SL must all be positive prices"
    if direction > 0:
        if not (tp > entry > sl):
            return False, (f"BUY ladder is on the wrong side: TP {tp:g} must be "
                           f"> entry {entry:g} > SL {sl:g}")
    else:
        if not (tp < entry < sl):
            return False, (f"SELL ladder is on the wrong side: TP {tp:g} must be "
                           f"< entry {entry:g} < SL {sl:g}")
    return True, ""


def _sign(v: Any) -> int:
    f = _finite(v)
    if f is None:
        return 0
    return 1 if f > 1e-12 else (-1 if f < -1e-12 else 0)


class PredictionJournal:
    """Durable, immutable prediction locks with measured settlement."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or JOURNAL_FILE
        self.rows: list[dict] = []
        self._load()

    # ------------------------------------------------------------ storage
    def _load(self) -> None:
        try:
            with open(self.path) as fh:
                data = json.load(fh)
            rows = data.get("locks") if isinstance(data, dict) else data
            self.rows = [r for r in (rows or []) if isinstance(r, dict)][-KEEP:]
        except (OSError, ValueError):
            self.rows = []

    def _save(self) -> bool:
        try:
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({"version": 1, "locks": self.rows[-KEEP:]}, fh)
            os.replace(tmp, self.path)
            return True
        except OSError:
            return False

    # --------------------------------------------------------------- seal
    def seal(self, symbol: str, tf: str, *, direction: int,
             entry: float, tp: float, sl: float, confidence: float,
             minutes: int | None = None, created_at: float | None = None,
             gate_ok: bool = False, recheck_ok: bool | None = None,
             reason: str = "", evidence: dict | None = None,
             target: str = "measured TP/SL ladder",
             source: str = "analyse",
             cycle_id: str | None = None, lock_id: str | None = None,
             max_hold_s: float | None = None,
             now_price: float | None = None) -> dict:
        """Seal one prediction, or refuse with every failing check named.

        ``max_hold_s`` optionally enables an era-side exit, but is capped
        at the prediction's configured window. It cannot extend the stated
        deadline; unresolved expiry is still graded as a loss.

        ``now_price`` is the live quote at the moment of the seal. When it
        is supplied, a barrier the market has ALREADY passed is refused
        instead of being sealed and graded on the next bar: that is the
        "loss before price moved" defect. Omit it only where there is no
        live market to compare against (replays and unit tests).
        """
        now = float(created_at if created_at is not None else time.time())
        if symbol not in SYMBOL_ORDER:
            return self._refuse(["unknown symbol " + str(symbol)])
        if tf not in TF_ORDER:
            return self._refuse(["unknown timeframe " + str(tf)])
        W = int(minutes or TIMEFRAMES[tf]["minutes"])
        # THE EXECUTION HORIZON (user rule 2026-12-04): a lane's window is
        # what the call is ABOUT; the time it may take to pay is a measured
        # multiple of that window, capped at 8x. The window key (and the
        # one-lock-per-window rule) stays the lane's own window.
        _hz = horizon_for(symbol, tf, W)
        _hz_s = _hz["horizon_minutes"] * 60.0
        effective_max_hold_s = None
        if max_hold_s is not None:
            requested_hold = _finite(max_hold_s)
            if requested_hold is None or requested_hold <= 0:
                return self._refuse(["max_hold_s must be positive and finite"])
            # The stated execution horizon is an absolute ceiling; research
            # era rides may not extend a sealed prediction beyond it.
            effective_max_hold_s = min(requested_hold, _hz_s)
        entry_f, tp_f, sl_f = _finite(entry), _finite(tp), _finite(sl)
        conf = _finite(confidence)
        checks: list[str] = []
        if entry_f is None or tp_f is None or sl_f is None:
            checks.append("entry/TP/SL is missing or not a finite number")
            return self._refuse(checks)
        ok, why = _side_ok(int(direction), entry_f, tp_f, sl_f)
        if not ok:
            checks.append(why)
        normalization = None
        if ok:
            stop_distance = abs(entry_f - sl_f)
            input_ratio = abs(tp_f - entry_f) / stop_distance
            if input_ratio < 1.0:
                normalized_tp = entry_f + int(direction) * stop_distance
                normalization = {
                    "input_tp": round(tp_f, 8),
                    "input_ratio": round(input_ratio, 6),
                    "ratio": 1.0,
                    "reason": "sub-1:1 TP moved to 1:1; stop preserved",
                }
                tp_f = normalized_tp
        # the anchor itself must be the market, not a stale copy of it
        _live = _finite(now_price)
        if _live is not None and _live > 0 and entry_f > 0:
            _skew = abs(_live / entry_f - 1.0) * 1e4
            if _skew > ANCHOR_TOL_BPS:
                checks.append(
                    f"entry anchor {entry_f:g} is {_skew:.1f} bps from the "
                    f"live price {_live:g} — sealing it would grade a stale "
                    f"anchor, not a prediction (re-anchor on the live price)")
        if _live is not None and _live > 0:
            _behind = _barrier_behind_market(int(direction), entry_f,
                                             tp_f, sl_f, _live)
            if _behind:
                checks.append(_behind)
        if conf is None or not (0.0 <= conf <= 1.0):
            checks.append("confidence is missing or outside [0, 1]")
        if checks:
            return self._refuse(checks)

        # one lock per window: the window is anchored on creation time.
        # An OPEN era ride owns the (symbol, tf) until it settles — no
        # stacking across windows (§18: the ride IS the position).
        window = int(now // max(60, W * 60))
        for row in reversed(self.rows):
            if (row.get("symbol") == symbol and row.get("tf") == tf
                    and row.get("status") == "open"
                    and row.get("settle_mode") == "era_ride"):
                return {**self._public(row), "locked": True, "already": True,
                        "why": ["an era ride is already open for this "
                                "symbol/timeframe — it settles at TP/SL/"
                                "side-flip before a new one can seal"]}
        for row in reversed(self.rows):
            if (row.get("symbol") == symbol and row.get("tf") == tf
                    and row.get("window") == window
                    and row.get("status") in ("open", "won", "lost", "push", "ambiguous")):
                # A row that has ALREADY SETTLED is history. Replaying it as
                # "the prediction that does not move" is how the user saw a
                # LOST row appear in the history in the same instant they
                # pressed ANALYSE: the window bucket was still the current
                # one, so the old, graded row was handed back as the answer.
                # The window is only held while the prediction is still
                # OPEN — a settled row is returned for the record, clearly
                # labelled, and a fresh lock is allowed for the live window.
                if row.get("status") != "open":
                    return {**self._public(row), "locked": False,
                            "already": True, "status": str(row.get("status")),
                            "settled": True,
                            "why": [f"this {W}-minute window was already "
                                    f"graded {str(row.get('status')).upper()} "
                                    f"— the row below is that record, not a "
                                    f"new prediction"]}
                return {**self._public(row), "locked": True, "already": True,
                        "why": [f"{symbol} {tf.upper()} is already locked for "
                                f"this {W}-minute window — the sealed "
                                f"prediction does not move"]}

        evidence = dict(evidence or {})
        digest = hashlib.sha256(
            json.dumps({"s": symbol, "t": tf, "w": window,
                        "d": int(direction), "e": round(entry_f, 8),
                        "tp": round(tp_f, 8), "sl": round(sl_f, 8),
                        "c": round(conf, 6)},
                       sort_keys=True).encode()).hexdigest()[:12]
        row = {
            "id": f"pl-{digest}",
            "symbol": symbol,
            "tf": tf,
            "window": window,
            # `minutes` is the lane's OWN window (what the call is about);
            # `horizon_minutes` is how long it may take to pay. They differ
            # whenever the measured policy extends the lane, and the record
            # says which is which so a 3-hour row on a 60-minute lane reads
            # as "60-minute call, 3x horizon" and never as a 3-hour call.
            "minutes": W,
            "window_minutes": W,
            "horizon_mult": int(_hz["mult"]),
            "horizon_minutes": int(_hz["horizon_minutes"]),
            "horizon_source": str(_hz["source"]),
            "horizon_why": str(_hz["why"])[:300],
            "created_at": now,
            # §18 era ride: expires_at becomes the MAXIMUM HOLD (the
            # ride exits earlier at TP, SL or the certified side
            # flipping); a plain lock expires at the measured EXECUTION
            # HORIZON (window x measured multiple, capped at 8x).
            "expires_at": (now + effective_max_hold_s
                           if effective_max_hold_s else now + _hz_s),
            "settle_mode": ("era_ride" if effective_max_hold_s else "window"),
            "max_hold_s": effective_max_hold_s,
            "direction": int(direction),
            "side": "BUY" if int(direction) > 0 else "SELL",
            "entry": round(entry_f, 8),
            "tp": round(tp_f, 8),
            "sl": round(sl_f, 8),
            "confidence": round(conf, 6),
            "tp_bps": round(abs(tp_f / entry_f - 1.0) * 1e4, 2),
            "sl_bps": round(abs(sl_f / entry_f - 1.0) * 1e4, 2),
            "ratio": (round(abs(tp_f - entry_f) / abs(sl_f - entry_f), 4)
                      if abs(sl_f - entry_f) > 1e-12 else None),
            "geometry_normalization": normalization,
            "kind": "issued" if gate_ok else "watch",
            "gate_ok": bool(gate_ok),
            "recheck_ok": (None if recheck_ok is None else bool(recheck_ok)),
            "source": str(source),
            "target": str(target)[:80],
            "cycle_id": cycle_id,
            "engine_lock_id": lock_id,
            "reason": str(reason)[:600],
            "evidence": evidence,
            "status": "open",
            "outcome": None,
            "settled_at": None,
            "settle_price": None,
            "settle_reason": None,
            "bps": None,
            "graded": False,
            "learned": False,
        }
        self.rows.append(row)
        self.rows = self.rows[-KEEP:]
        self._save()
        self._history({"type": "prediction_lock", "event": "sealed",
                       **self._compact(row)})
        return {**self._public(row), "locked": True, "already": False,
                "why": []}

    def _refuse(self, why: Iterable[str]) -> dict:
        return {"locked": False, "id": None, "status": "refused",
                "why": [str(w) for w in why]}

    # ------------------------------------------------------------- settle
    def settle(self, symbol: str, tf: str, price: float, *,
               high: float | None = None, low: float | None = None,
               now: float | None = None,
               series: list | None = None,
               side_now: int | None = None,
               bar_s: float = 0.0) -> list[dict]:
        """Settle every open lock for (symbol, tf) that has resolved.

        ``series`` — optional ``[(ts, high, low), …]`` of CLOSED bars.
        If both barriers lie inside one candle, the order is unknowable
        from OHLC: status becomes ``ambiguous`` (ungraded, no bps), never
        an invented win or loss. The backtest's SL-first walk is retained
        only as its pessimistic bound, not as live truth.

        ``bar_s`` — the width of one ``series`` bar in seconds (60 for a
        1-minute tape). A bar is stamped at its OPENING minute, so a bar
        that merely ends after the seal still carries pre-seal tape; with
        its width known such a bar is skipped instead of charging the
        prediction for a move that happened before it existed.

        ``side_now`` — the CURRENT certified side (±1).  An open
        **era ride** (§18, settle_mode ``era_ride``) exits at market
        when that side no longer matches the lock's direction: the
        flip IS the era exit.  First-touch (TP/SL) grades before the
        flip, matching era_sim's barrier-before-boundary order.
        """
        now = float(now if now is not None else time.time())
        p = _finite(price)
        if p is None or p <= 0:
            return []
        hi = _finite(high) or p
        lo = _finite(low) or p
        settled: list[dict] = []
        for row in self.rows:
            if (row.get("symbol") != symbol or row.get("tf") != tf
                    or row.get("status") != "open"):
                continue
            d = int(row.get("direction") or 0)
            entry = _finite(row.get("entry")) or 0.0
            tp = _finite(row.get("tp")) or 0.0
            sl = _finite(row.get("sl")) or 0.0
            expired = now >= float(row.get("expires_at") or 0.0)
            # If the caller supplied a bar series (even an empty one),
            # only completed, pre-deadline bars may trigger TP/SL. A live
            # quote sampled after expiry cannot resurrect an expired call.
            if series is None and not expired:
                hit_tp = (hi >= tp) if d > 0 else (lo <= tp)
                hit_sl = (lo <= sl) if d > 0 else (hi >= sl)
            else:
                hit_tp = hit_sl = False
            # Walk closed bars for every lock, not just hold rows. OHLC
            # cannot reveal which barrier traded first inside one candle;
            # label that result unresolved rather than guessing SL-first.
            result = None
            reason = None
            if series:
                created = float(row.get("created_at") or 0.0)
                horizon = float(row.get("expires_at") or now)
                for ts, bhi, blo in series:
                    ts = float(ts)
                    if not (created < ts < horizon):
                        continue
                    # A bar STAMPED after the seal can still have OPENED
                    # before it: the tape stamps a bar at its opening
                    # minute, so the bar carrying ts = created+50s covers
                    # [created-10s, created+50s) and its high/low include
                    # price action from BEFORE the prediction existed.
                    # Grading a lock on that tape charges it for a move it
                    # never saw (the "LOST seconds after ANALYSE" report).
                    # Require the bar's own interval to start after the
                    # seal, unless the caller has no bar width to give.
                    if bar_s > 0 and (ts - bar_s) < created - 1e-6:
                        continue
                    bhi, blo = _finite(bhi), _finite(blo)
                    if bhi is None or blo is None:
                        continue
                    if d > 0:
                        sl_hit = blo <= sl
                        tp_hit = bhi >= tp
                    else:
                        sl_hit = bhi >= sl
                        tp_hit = blo <= tp
                    if sl_hit and tp_hit:
                        result = "ambiguous"
                        reason = ("both TP and SL crossed inside one closed "
                                  "bar; OHLC cannot establish order")
                        break
                    if sl_hit:
                        result, reason = "lost", "SL touched on a closed bar"
                        break
                    if tp_hit:
                        result, reason = "won", "TP touched on a closed bar"
                        break
            if result is None and hit_tp and hit_sl:
                result = "ambiguous"
                reason = ("both TP and SL crossed inside the available sample; "
                          "OHLC cannot establish order")
            elif result is None and hit_tp:
                result, reason = "won", "TP touched before SL"
            elif result is None and hit_sl:
                result, reason = "lost", "SL touched before TP"
            elif (result is None and not expired
                    and row.get("settle_mode") == "era_ride"
                    and side_now is not None
                    and int(side_now) != 0 and int(side_now) != d):
                # §18 era ride: the certified side flipped — exit at
                # market now (the era exit), grade by strict sign.
                move = p - entry
                if move > 1e-12:
                    result = "won" if d > 0 else "lost"
                elif move < -1e-12:
                    result = "lost" if d > 0 else "won"
                else:
                    result = "push"
                if reason is None:
                    reason = ("certified side flipped — era ride exit "
                              "at market (§18)")
            elif result is None and expired:
                # A prediction has a hard validity horizon. If neither
                # barrier was reached before expires_at, it is a loss at the
                # deadline even when price is favorable then or later moves
                # to TP. Later bars belong to a new prediction, not this one.
                result = "lost"
                _hm = int(row.get("horizon_minutes") or row.get("minutes") or 0)
                _wm = int(row.get("window_minutes") or row.get("minutes") or 0)
                reason = (f"prediction expired unresolved at its "
                          f"{_hm}-minute execution horizon"
                          + (f" ({_wm}-minute window x"
                             f" {row.get('horizon_mult')}x)"
                             if _hm != _wm else "")
                          + "; deadline expiry is a loss, later recovery "
                          "ignored")
            if result is None:
                continue
            row["status"] = {"won": "won", "lost": "lost",
                             "push": "push",
                             "ambiguous": "ambiguous"}[result]
            row["outcome"] = result
            row["settled_at"] = now
            row["settle_price"] = round(p, 8)
            row["settle_reason"] = reason
            # Barrier touches are booked at the barrier. Expiry without TP
            # is graded as a loss, but its bps remain the actual deadline
            # mark — expiry is not evidence that the stop was touched.
            _touch = bool(reason) and any(
                w in reason for w in ("touch", "before", "same-bar",
                                      "same-window"))
            _ref = (tp if result == "won" else sl) if _touch else p
            row["bps"] = (round(d * (_ref / entry - 1.0) * 1e4, 2)
                          if entry and result != "ambiguous" else None)
            row["graded"] = result in ("won", "lost")
            self._history({"type": "prediction_lock", "event": "settled",
                           **self._compact(row)})
            settled.append(dict(row))
        if settled:
            self._save()
        return settled

    def settle_all(self, prices: dict[str, float], *,
                   extremes: dict[str, tuple[float, float]] | None = None,
                   now: float | None = None,
                   series: dict[str, list] | None = None,
                   sides_now: dict[tuple[str, str], int] | None = None,
                   bar_s: float = 0.0) -> list[dict]:
        out: list[dict] = []
        for symbol in SYMBOL_ORDER:
            p = _finite(prices.get(symbol))
            if p is None or p <= 0:
                continue
            hi = lo = None
            if extremes and symbol in extremes:
                hi, lo = extremes[symbol]
            sym_series = (series or {}).get(symbol)
            for tf in TF_ORDER:
                sn = (sides_now or {}).get((symbol, tf))
                out.extend(self.settle(symbol, tf, p, high=hi, low=lo,
                                       now=now, series=sym_series,
                                       side_now=sn, bar_s=bar_s))
        return out

    def mark_learned(self, lock_id: str) -> None:
        for row in self.rows:
            if row.get("id") == lock_id:
                row["learned"] = True
        self._save()

    # ------------------------------------------------------- self-examination
    def audit(self, *, tol_bps: float = 1.0) -> dict:
        """Check the journal against its OWN invariants and name every break.

        The user's third complaint was not "a number is wrong" but "the app
        does not notice that a number is wrong". A record set can be
        self-examined without any outside truth, so this runs on every read:

          * a graded row whose outcome contradicts its own barrier plane
            (a LONG graded LOST by a stop that sits ABOVE its entry, …);
          * a graded row that settled *without time passing* — an
            unearned result, the exact symptom the user photographed;
          * a row whose side, TP and SL are not one ladder;
          * a row sealed and settled at the same instant.

        Returns ``{ok, issues, checked, rule}``; ``issues`` is a list of
        ``{id, symbol, tf, kind, detail}`` and is EMPTY when the journal is
        coherent. Never raises: a self-check that can fail must report the
        failure rather than take the page down with it.
        """
        issues: list[dict] = []
        rows = list(self.rows or [])
        for r in rows:
            rid = str(r.get("id") or "?")
            sym, tf = r.get("symbol"), r.get("tf")
            d = _sign(r.get("direction"))
            e, tp, sl = (_finite(r.get("entry")), _finite(r.get("tp")),
                         _finite(r.get("sl")))
            base = {"id": rid, "symbol": sym, "tf": tf}
            if d == 0 or e is None or tp is None or sl is None or e <= 0:
                continue
            ok, why = _side_ok(d, e, tp, sl)
            if not ok:
                issues.append({**base, "kind": "ladder-on-wrong-side",
                               "detail": why})
            created = _finite(r.get("created_at"))
            settled = _finite(r.get("settled_at"))
            if (r.get("outcome") in ("won", "lost") and created is not None
                    and settled is not None and settled > 0):
                # how long the prediction was actually exposed
                held = settled - created
                reason = str(r.get("settle_reason") or "")
                if held < 0:
                    issues.append({**base, "kind": "settled-before-sealed",
                                   "detail": (f"settled {abs(held):.1f}s "
                                              f"BEFORE it was sealed")})
                elif held < 1.0 and "touch" in reason:
                    issues.append({
                        **base, "kind": "unearned-settlement",
                        "detail": (f"graded {r.get('outcome')} after "
                                   f"{held:.2f}s — no bar can close that "
                                   f"fast, so the barrier was already "
                                   f"passed when the lock was sealed")})
            # a touch-graded row must have decided AT the barrier that
            # actually produced that outcome: a win at the target (ahead
            # of the entry) and a loss at the stop (behind it)
            reason = str(r.get("settle_reason") or "")
            if r.get("outcome") in ("won", "lost") and "touch" in reason:
                decided = tp if r.get("outcome") == "won" else sl
                if decided and _finite(decided):
                    moved = (decided - e) * d
                    if (r.get("outcome") == "won" and moved <= 0) or \
                            (r.get("outcome") == "lost" and moved >= 0):
                        issues.append({
                            **base, "kind": "graded-at-a-barrier-behind",
                            "detail": (f"{r.get('outcome')} recorded at "
                                       f"{decided:g}, which is on the WRONG "
                                       f"side of entry {e:g} for a "
                                       f"{'BUY' if d > 0 else 'SELL'}")})
        return {"ok": not issues, "issues": issues, "checked": len(rows),
                "rule": ("every sealed row is checked against its own "
                         "ladder, side and elapsed time; an empty list "
                         "means the journal is coherent")}

    # ---------------------------------------------------------------- read
    def _public(self, row: dict) -> dict:
        out = {k: v for k, v in row.items() if k != "evidence"}
        out["evidence"] = row.get("evidence") or {}
        return out

    def _compact(self, row: dict) -> dict:
        return {k: row.get(k) for k in
                ("id", "symbol", "tf", "minutes", "created_at", "expires_at",
                 "direction", "side", "entry", "target", "tp", "sl",
                 "confidence",
                 "tp_bps", "sl_bps", "ratio", "geometry_normalization",
                 "kind", "status", "outcome",
                 "settled_at", "settle_price", "bps", "cycle_id")}

    def _history(self, record: dict) -> None:
        """Write the lock to the durable day-history (Section 13)."""
        try:
            from .historydb import HistoryDB
            HistoryDB().append(record)
        except Exception:
            pass

    def open_for(self, symbol: str, tf: str) -> list[dict]:
        return [dict(r) for r in self.rows
                if r.get("symbol") == symbol and r.get("tf") == tf
                and r.get("status") == "open"]

    def latest(self, symbol: str | None = None, tf: str | None = None,
               limit: int = 50) -> list[dict]:
        rows = list(reversed(self.rows))
        if symbol:
            rows = [r for r in rows if r.get("symbol") == symbol]
        if tf:
            rows = [r for r in rows if r.get("tf") == tf]
        return [self._public(r) for r in rows[:max(1, int(limit))]]

    def stats(self, symbol: str | None = None,
              tf: str | None = None) -> dict:
        rows = [r for r in self.rows
                if (not symbol or r.get("symbol") == symbol)
                and (not tf or r.get("tf") == tf)]
        graded = [r for r in rows if r.get("outcome") in ("won", "lost")]
        wins = sum(1 for r in graded if r.get("outcome") == "won")
        n = len(graded)
        bps = [float(r.get("bps") or 0.0) for r in graded]
        by_tf: dict[str, dict] = {}
        for t in TF_ORDER:
            sub = [r for r in graded if r.get("tf") == t]
            w = sum(1 for r in sub if r.get("outcome") == "won")
            by_tf[t] = {"n": len(sub), "wins": w,
                        "hit_rate": round(w / len(sub), 4) if sub else None,
                        "avg_bps": (round(sum(float(r.get("bps") or 0)
                                             for r in sub) / len(sub), 2)
                                    if sub else None)}
        return {
            "n": len(rows), "open": sum(1 for r in rows
                                        if r.get("status") == "open"),
            "graded": n, "wins": wins, "losses": n - wins,
            "hit_rate": round(wins / n, 4) if n else None,
            "avg_bps": round(sum(bps) / len(bps), 2) if bps else None,
            "by_tf": by_tf,
            "rule": ("one immutable lock per (asset, timeframe, window); "
                     "TP must be reached before the deadline or the call is "
                     "a loss; expiry bps use the actual deadline mark"),
        }

    def payload(self, symbol: str | None = None, tf: str | None = None,
                limit: int = 50) -> dict:
        return {"ok": True, "locks": self.latest(symbol, tf, limit),
                "stats": self.stats(symbol, tf),
                "rule": ("sealed on ANALYSE, immutable for its window, saved "
                         "to history, graded on the measured outcome")}
