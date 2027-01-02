"""PredictionEngine lock contract, sealing, risk & GRC rules mixin."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import tempfile
import time
from collections.abc import Awaitable, Callable
from typing import Any

from . import loadgov as _gov
from .config import (
    EXTREME_OVERRIDE_CCI,
    EXTREME_OVERRIDE_NEWS,
    HIST_STD_R,
    LOCK_SHIFT_ADJUST,
    MIN_BARS_COMPUTE,
    MIN_BARS_FULL_WINDOW,
    SYMBOL_ORDER,
    TARGET_SCALE,
    TF_ORDER,
    TIMEFRAMES,
    TWO_TO_ONE_LANE,  # noqa: F401 (mirror-injected into engine_* satellites)
)
from .contracts import clamp_rung, rung_level  # canonical rung prices
from .silence import record as _silence_rec

# §2.10 non-directional components: never a direction vote (confidence /
# regime routing only). 97-101 are the brain/emotion/physics/news/hedge
# subsystem inputs to the CCI; 20 is DRHE the regime gauge.
NON_VOTING_IDS = frozenset({20, 97, 98, 99, 100, 101})
# NEW-mode target: signal-tilled multiple of the measured stop (tail
# units). Tuned on the 2y real-data mandate (backtest/mandate.py) —
# candidates {1.2, 1.6, 2.0}, selected on train, validated on holdout.
EMERGENCY_RELOCK_COOLDOWN_S = 900.0
EMERGENCY_RELOCK_MIN_MOVE_ATR = 3.0
#: WINDOW FREEZE (audit §1.3). A locked contract is immutable for the
#: duration of its window. The old gate (≥0.5 ATR, 60 s cooldown) fired
#: every 10–30 s — the UI's own ">1/HOUR = BUG (N=8)" banner was right.
#: Only a structural invalidation (>3 ATR away from the locked entry AND
#: at least 15 minutes since the lock) may re-anchor the contract.
RELOCK_MIN_MOVE_ATR = 3.0
RELOCK_MIN_AGE_S = 15 * 60.0
#: Lower bound on the advanced layer's confidence multiplier (soft_gate ×
#: RQA). Both are calibration factors with a documented band; multiplying
#: them unchecked produced a ×0.34 collapse on live tapes (gate 0.45 ×
#: RQA 0.75) AFTER the calibrated confidence had already cleared the floor —
#: every lane printed 0.009 against a 0.366 bar and nothing could issue.
#: 0.70 is deliberately wider than either factor's own lower bound would
#: produce on a normal tape, so the layer still damps a genuinely bad window
#: without being able to silence the board.
_ADV_CONF_FLOOR = 0.60


def np_var(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


AGENT_DEADLINE_S = 20.0        # agent budget is independent of lane expiry
from . import hedgefund, orderflow  # noqa: F401 (mirror-injected into engine_* satellites)
from . import levels as _levels
from .formulas._helpers import mean as _mean
from .formulas._helpers import sign as _sign
from .formulas.f01_f10 import abs_changes as _abs_changes  # noqa: F401 (mirror-injected)
from .formulas.f22_f31 import fractal_boundary_levels
from .historydb import HistoryDB, empty_record  # noqa: F401 (mirror-injected into engine_* satellites)
from .models import TFCycle
from .risk import arc_ratio, dynamic_level_placement

log = logging.getLogger("engine")

AlertEmitter = Callable[[dict[str, Any]], Awaitable[None]]

# Brain-3 dominant market state -> directional bias of the CCI component
STATE_DIRECTIONS = {
    "accumulation": 1,
    "markup": 1,
    "distribution": -1,
    "markdown": -1,
    "ranging": 0,
}


from .engine_geometry import (
    _committee_block as _committee_block,
)
from .engine_geometry import (
    _forward_pick as _forward_pick,
)
from .engine_geometry import (
    _lock_emotion_text as _lock_emotion_text,
)
from .engine_geometry import (
    _locks_path as _locks_path,
)
from .engine_geometry import (
    _metacog_block as _metacog_block,
)
from .engine_geometry import (
    _recheck_prediction as _recheck_prediction,
)
from .engine_geometry import (
    _reside_published_geometry as _reside_published_geometry,
)
from .engine_geometry import (
    _sync_block as _sync_block,
)
from .engine_geometry import (
    _trend_evidence as _trend_evidence,
)
from .engine_geometry import (
    _verdict_rule as _verdict_rule,
)
from .engine_geometry import (
    calib_should_record as calib_should_record,
)
from .engine_geometry import (
    public_verdict as public_verdict,
)
from .engine_geometry import (
    resolve_verdict as resolve_verdict,
)
from .engine_geometry import (
    run_pass as run_pass,
)
from .engine_shared import _calibration_delta as _calibration_delta


class EngineLocksMixin:
    THOUGHT_FILE = os.path.join("data", "thoughts.json")
    THOUGHT_KEEP = 400            # per (symbol, tf)

    def emergency_relock(self, symbol: str, tf: str = "tf1",
                         reason: str = "", *, automatic: bool = False) -> dict:
        """Re-anchor an existing lock after a structural invalidation.

        WINDOW FREEZE (audit §1.3): an active lock is immutable until
        **both** (a) the move from its entry exceeds ``RELOCK_MIN_MOVE_ATR``
        (3.0 ATR) and (b) ``RELOCK_MIN_AGE_S`` (15 min) have elapsed since
        the lock. On top of the freeze, every re-anchor of an active lock
        observes a 15-minute lock-age cooldown. Both manual and automatic
        re-locks require a measurable ATR and a move STRICTLY greater than
        3 ATR. Manual drills with no open entry (audit-row only) keep
        their explicit behaviour. All paths share the six-per-hour N-8 cap
        and the 30 s new-lock halt.
        """
        now = time.time()
        hour = [r for r in self.news.emergency_history
                if r.get("asset") == symbol and now - r.get("ts", 0.0) < 3600.0]
        if len(hour) >= 6:
            self.news.stats_bugs.append({
                "at": now, "code": "N-8",
                "detail": f">6 emergency re-locks in 1 h for {symbol} — BUG"})
            return {"ok": False,
                    "error": "N-8: >6 emergency re-locks in one hour — bug, not a signal"}
        try:
            _last_emergency = float(self.news.last_emergency.get(symbol) or 0.0)
        except (TypeError, ValueError, OverflowError):
            _last_emergency = 0.0
        _cooldown_left = (EMERGENCY_RELOCK_COOLDOWN_S
                          - (now - _last_emergency))
        if _cooldown_left > 0.0:
            return {"ok": False, "cooldown": True,
                    "cooldown_s": round(_cooldown_left, 1),
                    "error": "emergency re-lock cooldown active"}
        price = float(self.feed.prices().get(symbol) or 0.0)
        if price <= 0:
            st0 = self.feed.state(symbol)
            price = float(st0.closes[-1] if st0.closes else 0.0)
        lock = self.locks.get((symbol, tf))
        _old_entry = float((lock or {}).get("price") or 0.0)
        if price <= 0 and _old_entry > 0:
            # never overwrite a REAL entry with0 (it would force a skip)
            return {"ok": False,
                    "error": "no price yet — emergency re-lock refused"}
        # ── WINDOW FREEZE (audit §1.3) ──────────────────────────────────
        # Any re-anchor of an ACTIVE lock must clear both bars: a genuine
        # structural invalidation (>3 ATR away from the locked entry) AND
        # 15 minutes of window elapsed. Without this the news trigger
        # re-locked every 10–30 s, moving the entry while the ladder
        # stayed behind — four entries, four ladders, one window.
        if lock is not None and _old_entry > 0 and price > 0:
            try:
                _atr_freeze = float(self._atr(self.build_ctx(symbol, tf)))
            except Exception:
                _atr_freeze = 0.0
            try:
                _locked_ts = float(lock.get("locked_at") or 0.0)
            except (TypeError, ValueError, OverflowError):
                _locked_ts = 0.0
            _age_s = (now - _locked_ts) if _locked_ts > 0 else 0.0
            _atr_known = math.isfinite(_atr_freeze) and _atr_freeze > 0
            _move_atr = (abs(price - _old_entry) / _atr_freeze
                         if _atr_known else 0.0)
            if _atr_known and _move_atr <= RELOCK_MIN_MOVE_ATR:
                return {"ok": False, "frozen": True, "skipped": True,
                        "move_atr": round(_move_atr, 3),
                        "required_move_atr": RELOCK_MIN_MOVE_ATR,
                        "error": f"window frozen — move {_move_atr:.2f} ATR "
                                 f"must exceed {RELOCK_MIN_MOVE_ATR:.1f} ATR"}
            if _age_s < RELOCK_MIN_AGE_S:
                return {"ok": False, "frozen": True, "skipped": True,
                        # the age bar IS a cooldown: surfaced as one so
                        # callers (and the 68bbb922 pin) can read it as such
                        "cooldown": True,
                        "cooldown_s": round(RELOCK_MIN_AGE_S - _age_s, 1),
                        "move_atr": round(_move_atr, 3),
                        "age_s": round(_age_s, 1),
                        "required_age_s": RELOCK_MIN_AGE_S,
                        "error": f"window frozen — {int(_age_s)}s of "
                                 f"{int(RELOCK_MIN_AGE_S)}s elapsed; a locked "
                                 "contract is immutable for its window"}
        if automatic and lock is None:
            return {"ok": False, "skipped": True,
                    "error": "automatic emergency requires an active lock"}
        if lock is not None:
            try:
                locked_at = float(lock.get("locked_at") or 0.0)
            except (TypeError, ValueError, OverflowError):
                locked_at = 0.0
            if not math.isfinite(locked_at) or locked_at <= 0:
                return {"ok": False, "skipped": True,
                        "error": "emergency gated: lock time unavailable"}
            remaining = EMERGENCY_RELOCK_COOLDOWN_S - (now - locked_at)
            if remaining > 0:
                return {"ok": False, "cooldown": True,
                        "cooldown_s": round(remaining, 1),
                        "error": "emergency gated: lock younger than 15 minutes"}
            if (not math.isfinite(price) or price <= 0 or
                    not math.isfinite(_old_entry) or _old_entry <= 0):
                return {"ok": False, "skipped": True,
                        "error": "emergency needs a valid entry and price"}
            # _atr_known is computed by the freeze guard above. Missing ATR
            # must not let manual re-locks bypass the structural condition.
            if not _atr_known:
                return {"ok": False, "frozen": True, "skipped": True,
                        "error": "emergency gated: ATR unavailable"}
        halt = getattr(self, "_halt_until", None)
        if halt is None:
            halt = self._halt_until = {}
        halt[symbol] = now + 30.0
        if lock is None:
            # drill with no open entry: audit row only, still counts the hour
            lock_id = f"emg-{int(now)}"
            row = self.news.record_emergency(symbol, lock_id, reason,
                                             price, price, ok=True)
            return {"ok": True, "drill": True, "lock_id": lock_id,
                    "original_id": None, "new_entry": price,
                    "halt_s": 30, "row": row}
        old_entry = float(lock.get("price") or price)
        lock["relocks"] = int(lock.get("relocks") or 0) + 1
        lock["relock_at"] = now
        lock["original_price"] = old_entry
        lock["original_id"] = lock.get("lock_id") or (
            f"{symbol}-{tf}-{int(lock.get('locked_at') or 0)}")
        lock["price"] = price
        lock["locked_at"] = now
        lock["lock_id"] = _levels.make_lock_id(lock) or f"emg-{int(now)}"
        lock["reason"] = (f"NEWS_EMERGENCY re-lock: {(reason or 'news event')[:140]}"
                          f" | original entry {old_entry:.6f}")
        lock["emergency"] = True
        # re-anchor the CYCLE's levels at the new entry with the SAME
        # measured bps distances — the old code moved only the lock's
        # entry, leaving TP/SL frozen at the old price (a BUY whose
        # TP sat BELOW its entry, the user's "TP/SL in air")
        _cyc = self.cycles.get((symbol, tf))
        if _cyc is not None and _cyc.risk:
            from .moves_risk import reanchor as _reanchor
            _cyc.risk = _reanchor(_cyc.risk, price)
            _dir = int(_cyc.risk.get("direction") or _cyc.direction or 1)
            for _t in _cyc.targets:
                if _t.status in ("locked", "hit"):
                    _tb = _t.minutes
                    _bps = (float(_cyc.risk["tp_bps"])
                            * math.sqrt(max(1, _tb)
                                        / max(1, int(_cyc.risk["minutes"]))))
                    _t.level = round(price * (1 + _dir * _bps / 1e4), 6)
                    _t.status = "locked"
                    _t.locked_at = now
            _cyc.tp = _cyc.risk["tp"]
            _cyc.sl = _cyc.risk["sl"]
            _cyc.events.append({"ts": now, "type": "relock_reanchor",
                                "new_entry": price})
            self._install_cycle_contract(_cyc, now, reason="emergency_relock")
            self._save_cycle_lock_state(_cyc)
        row = self.news.record_emergency(symbol, lock["lock_id"],
                                         reason or "news emergency",
                                         old_entry, price, ok=True)
        try:
            self._save_locks()
        except Exception as _sexc:
            _silence_rec("engine:3913", _sexc)
        try:
            import asyncio as _a
            if self.emit is not None:
                _a.get_event_loop().create_task(self.emit({
                    "type": "news_emergency", "asset": symbol, "tf": tf,
                    "lock_id": lock["lock_id"],
                    "original_id": lock["original_id"],
                    "reason": reason, "old_entry": round(old_entry, 4),
                    "new_entry": round(price, 4), "at": now, "halt_s": 30}))
        except Exception as _sexc:
            _silence_rec("engine:3924", _sexc)
        return {"ok": True, "drill": False, "lock_id": lock["lock_id"],
                "original_id": lock["original_id"], "old_entry": old_entry,
                "new_entry": price, "halt_s": 30, "row": row}

    def _record_adverse_tape_risk(self, symbol: str, res_pack: dict[str, dict]) -> None:
        """Record adverse tape risk without vetoing or resizing a side."""
        price = self.feed.prices().get(symbol, 0.0)
        if price <= 0:
            return
        for tf in TF_ORDER:
            res = res_pack.get(tf)
            if not res or not res.get("issued") or not res.get("direction"):
                continue
            closes = self.feed.state(symbol).closes[-3:]
            if len(closes) < 3:
                continue
            move = closes[-1] - closes[0]
            opposes = ((move > 0 and res["direction"] < 0)
                       or (move < 0 and res["direction"] > 0))
            if not opposes:
                res["tape_z"] = 0.0
                continue
            _ring = self.hist.ring(self.hist.tf_key(symbol, tf, "std_r"),
                                   HIST_STD_R)
            _sig = float(_ring.mean()) if len(_ring) else 0.0
            _need_bps = max(4e-4, 2.0 * _sig * (3.0 ** 0.5)) if _sig else 4e-4
            ratio = abs(move) / price / _need_bps
            res["tape_z"] = round(ratio, 3)
            res["tape_need_bps"] = round(_need_bps * 1e4, 2)
            conf = float(res.get("confidence") or 0.0)
            if conf >= 0.62 or ratio < 0.6:
                continue
            note = (f"ADVERSE TAPE {ratio:.2f}× noise ({abs(move) / price * 1e4:.1f} bps "
                    f"over 3 bars vs {_need_bps * 1e4:.1f} bps reference) against "
                    f"the call at confidence {conf:.2f}; full size retained, risk accepted")
            res["tape_risk_alert"] = True
            res["issue_note"] = (str(res.get("issue_note") or "") + "; " + note).strip("; ")
            disp = self.display_systems.get((symbol, tf))
            if disp is not None:
                disp["tier"] = "full"
                disp["issue_note"] = res["issue_note"]
                disp["tape_risk_alert"] = True
                disp["tape_z"] = res["tape_z"]
                disp["tape_need_bps"] = res["tape_need_bps"]

    def _sync_display(self, symbol: str, res_pack: dict[str, dict],
                      now: float | None = None) -> None:
        """Mirror the final per-pass result onto the dashboard snapshot.

        Called after the lock rules so the card and the record cannot
        disagree; the panel is display-only state, never a decision input.
        """
        for tf, res in (res_pack or {}).items():
            disp = self.display_systems.get((symbol, tf))
            if disp is None or not isinstance(res, dict):
                continue
            try:
                if res.get("confidence") is not None:
                    disp["confidence"] = round(float(res["confidence"]), 4)
                if res.get("direction") is not None:
                    disp["direction"] = res["direction"]
                disp["issued"] = bool(res.get("issued"))
                disp["cci_adjusted"] = res.get("cci_adjusted")
                if res.get("double_check"):
                    disp["double_check"] = res["double_check"]
                # the LANE's cycle is the settled value: the SAFE protocol and
                # the last-gate verdict both write there, after _apply_agents
                # already mirrored the pre-lock number onto the card
                cyc = self.cycles.get((symbol, tf))
                if cyc is not None and bool(getattr(cyc, "issued", False)):
                    disp["confidence"] = round(float(cyc.confidence or 0.0), 4)
                    disp["direction"] = int(cyc.direction or 0)
                    disp["issued"] = bool(cyc.issued)
                    _tier_before = getattr(cyc, "tier", disp.get("tier"))
                    disp["tier"] = _tier_before
                    # ── THE TIER AGES WITH THE CONFIDENCE (2026-11-26) ────
                    # This mirror copies the cycle's tier AFTER the SAFE
                    # protocol and the last-gate verdict have moved the
                    # confidence, and it never re-derived it. Live result:
                    # `BNB tf3 · conf 0.019 · tier full · NO CALL` — a card
                    # advertising FULL SIZE on a window 19x below its own
                    # issue floor, while the same rule inside _tier_for had
                    # already decided to cap it. It is the exact drift this
                    # module's own docstrings describe for the BADGE (a
                    # number changed after its label was written), just on
                    # the size hint. Re-derive here, on the same numbers the
                    # card is about to print.
                    try:
                        from .config import asset_issue_floor as _aif_d
                        _dfloor = float(_aif_d(symbol))
                        _dconf = float(cyc.confidence or 0.0)
                        if _dconf <= _dfloor:
                            _risk_note = (f"weak confidence {_dconf:.3f} below "
                                          f"reference floor {_dfloor:.3f}; "
                                          "full size retained, risk accepted")
                            disp["tier"] = "full"
                            disp["tier_rule"] = _risk_note
                            disp["issue_note"] = _risk_note
                            if cyc is not None:
                                cyc.tier = "full"
                                cyc.issue_note = _risk_note
                    except Exception:
                        log.exception("tier re-derivation failed for %s/%s",
                                      symbol, tf)
                    if getattr(cyc, "verdict", ""):
                        disp["verdict"] = cyc.verdict
            except Exception:                     # display must never break a pass
                log.exception("display sync failed for %s/%s", symbol, tf)

    def _project_level(
        self, price: float, direction: int, confidence: float, atr: float, minutes: int
    ) -> float:
        """Provisional sub-target projection — seam for part 2's exact form."""
        if atr <= 0:
            atr = price * 1e-4
        return price + direction * abs(confidence) * atr * math.sqrt(minutes) * TARGET_SCALE

    def _risk_pack(
        self, symbol: str, tf: str, cyc: TFCycle, res: dict
    ) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        """Formula 28 (ARC) + Formula 29 (DLP) for the active sub-target."""
        price = self.feed.prices().get(symbol, 0.0)
        if not cyc.issued or cyc.active_k is None or price <= 0:
            return None, None, None, None, None
        # F28: ratio band from the ARC computed during the pipeline pass
        arc_info = res.get("arc") or {}
        ratio = arc_info.get("ratio")
        if ratio is None:
            # defensive fallback when a hand-built result lacks arc data
            _, ratio = arc_ratio(
                res.get("cci_adjusted", 0.0),
                res.get("sigma_cur", 0.0) or 1.0,
                res.get("sigma_base", 0.0) or 1.0,
                (res.get("brain") or {}).get("strength", 0.0),
                confidence=cyc.confidence,
            )
        if ratio is None:
            return None, None, None, None, None

        # F29: fractal boundaries (shared with F24 FBPS) + seams
        ctx = self.build_ctx(symbol, tf)
        boundaries = fractal_boundary_levels(ctx)
        dlp_details: dict = {}
        tp, sl, tp_dist, sl_dist = dynamic_level_placement(
            price=price,
            direction=cyc.direction,
            ratio=ratio,
            atr=res["atr"],
            boundaries=boundaries,
            drhe=res.get("drhe", 1.0),
            ofti_value=self._build_market(symbol).get("ofti", 0.0),
            tighten=cyc.sl_tighten,
            details=dlp_details,
        )
        # visualization: phi multipliers + F29 sparkline (GRC cadence)
        dsys = self.display_systems.get((symbol, tf))
        if dsys is not None and dlp_details:
            dsys["dlp"] = dict(dlp_details)
            self.hist.ring(
                self.hist.tf_key(symbol, tf, "fspark29"), 100
            ).append(dlp_details.get("phi_tp", 1.0))
        return tp, sl, tp_dist, sl_dist, ratio

    def _apply_risk(self, symbol: str, tf: str, cyc: TFCycle, res: dict) -> None:
        # The measured block is frozen at lock time. GRC refreshes may update
        # diagnostics and measured rungs, but never replace the contract pair.
        frozen = cyc.risk or {}
        if _levels.valid({"entry": frozen.get("entry"), "tp": frozen.get("tp"),
                          "sl": frozen.get("sl"), "direction": frozen.get("direction") or cyc.direction}):
            # Keep F28/F29's current-risk read alive as a separate projection;
            # it is diagnostic/sizing input only and cannot mutate the contract.
            try:
                projection = self._risk_pack(symbol, tf, cyc, res)
                if projection and projection[4] is not None:
                    frozen["live_projection"] = {
                        "tp": projection[0], "sl": projection[1],
                        "tp_dist": projection[2], "sl_dist": projection[3],
                        "ratio": projection[4], "as_of": time.time(),
                        "executable": False,
                    }
            except Exception:
                log.exception("live risk projection failed for %s/%s", symbol, tf)
            cyc.tp, cyc.sl = frozen["tp"], frozen["sl"]
            cyc.tp_dist = float(frozen.get("tp_dist") or abs(cyc.tp - frozen["entry"]))
            cyc.sl_dist = float(frozen.get("sl_dist") or abs(frozen["entry"] - cyc.sl))
            cyc.ratio = round(cyc.tp_dist / cyc.sl_dist, 6) if cyc.sl_dist else None
            return
        if cyc.level_contract:
            contract = _levels.validate_cycle_contract(cyc)
            if contract:
                cyc.tp, cyc.sl = contract["tp"], contract["sl"]
                cyc.tp_dist, cyc.sl_dist = contract["tp_dist"], contract["sl_dist"]
                cyc.ratio = contract["ratio"]
            else:
                cyc.execution_eligible = False
            return
        if not cyc.issued:
            return
        tp, sl, tp_dist, sl_dist, ratio = self._risk_pack(symbol, tf, cyc, res)
        if ratio is None and cyc.issued and cyc.active_k is None:
            return
        cyc.tp, cyc.sl = tp, sl
        cyc.tp_dist, cyc.sl_dist = tp_dist, sl_dist
        cyc.ratio = ratio

    def _install_cycle_contract(self, cyc: TFCycle, now: float,
                                reason: str = "") -> dict | None:
        """Freeze, persist and validate this cycle's exact entry/TP/SL pair."""
        lock_row = self.locks.get((cyc.symbol, cyc.tf))
        if not isinstance(lock_row, dict):
            cyc.execution_eligible = False
            return None
        risk = cyc.risk or {}
        entry = _levels._number(risk.get("entry")) or _levels._number(lock_row.get("price"))
        side = int(cyc.direction or 0)
        if entry is None or entry <= 0 or side not in (-1, 1):
            cyc.level_contract = _levels.unavailable_contract(
                symbol=cyc.symbol, timeframe=cyc.tf, cycle=cyc.cycle_id,
                reason="locked entry or direction unavailable")
            cyc.execution_eligible = False
            return None

        # A restart restores any valid frozen geometry under the current
        # minimum 1:1 contract; it must not re-normalize compliant ratios.
        saved = lock_row.get("level_contract")
        #: the side the stored pair was sealed for — read from the row itself,
        #: never inferred from the pair (a pair cannot say which way it was
        #: meant to be traded)
        saved_dir = int((lock_row.get("contract_direction")
                         or lock_row.get("direction")
                         or (saved or {}).get("side")
                         or (saved or {}).get("direction") or 0) or 0)
        saved_lock = lock_row.get("contract_lock")
        saved_cycle = lock_row.get("contract_cycle_id")
        saved_revision = int(lock_row.get("level_revision") or 0)
        saved_end = float(lock_row.get("contract_cycle_end") or 0.0)
        if (reason == "initial_lock" and isinstance(saved_lock, dict)
                and _levels.lock_id_valid(saved_lock)
                and _levels.contract_valid(
                    saved, symbol=cyc.symbol, timeframe=cyc.tf,
                    cycle=saved_cycle, side=side, revision=saved_revision,
                    lock_id=saved_lock.get("lock_id"), entry=entry)
                and float((saved or {}).get("ratio") or 0.0) >= 1.0 - 1e-6
                and saved_end > now):
            cyc.cycle_id = saved_cycle
            cyc.lock_id = saved_lock["lock_id"]
            cyc.level_revision = saved_revision
            cyc.contract_lock = dict(saved_lock)
            cyc.level_contract = dict(saved)
            cyc.cycle_start = float(lock_row.get("contract_cycle_start") or cyc.cycle_start)
            cyc.cycle_end = saved_end
            cyc.contract_tp_hit = bool(lock_row.get("contract_tp_hit"))
            cyc.sl_observed = bool(lock_row.get("sl_observed"))
            cyc.pending_reset = bool(lock_row.get("contract_pending_reset"))
            if "contract_active_k" in lock_row:
                cyc.active_k = lock_row.get("contract_active_k")
            cyc.safe_events = int(lock_row.get("contract_safe_events") or cyc.safe_events)
            cyc.sl_tighten = float(lock_row.get("contract_sl_tighten") or cyc.sl_tighten)
            cyc.issued = bool(lock_row.get("contract_issued", cyc.issued))
            if lock_row.get("contract_tier"):
                cyc.tier = "full"
            if lock_row.get("contract_confidence") is not None:
                # ── A RESTORED CONFIDENCE MAY NOT INFLATE (2026-11-26) ──
                # The tier three lines up is already protected ("a restored
                # tier is accepted only when its own band agrees with this
                # window's measured score/floor ratio") but the CONFIDENCE
                # was adopted unconditionally. Live: BNB tf1 published
                # 0.853 with its own regenerated chain reading 0.116 —
                # a stored `contract_confidence` from an earlier window
                # overwriting this window's measurement, and every panel
                # reading the inflated one. Same rule as the tier, and the
                # same asymmetry as the card badge: a restore may LOWER a
                # confidence (a saved judgement of a worse setup is
                # information) but may never RAISE it above the measured
                # chain, because that is not a restore, it is a different
                # window's number wearing this one's card.
                _restored = float(lock_row["contract_confidence"])
                _fresh_conf = float(getattr(cyc, "confidence", 0.0) or 0.0)
                if _fresh_conf > 0 and _restored > _fresh_conf + 0.10:
                    # `_install_cycle_contract` does not take a symbol/tf —
                    # naming them here raised NameError on EVERY initial
                    # lock, which the caller caught and logged as "initial
                    # lock failed", so no cycle was ever installed and the
                    # board fell back to preview ladders. Read them off the
                    # cycle instead of inventing a scope.
                    log.info("restored confidence refused %s/%s: stored "
                             "%.3f would inflate this window's measured "
                             "%.3f — keeping the measurement",
                             getattr(cyc, "symbol", "?"),
                             getattr(cyc, "tf", "?"), _restored, _fresh_conf)
                    cyc.restore_note = (
                        f"stored confidence {_restored:.3f} refused; this "
                        f"window measured {_fresh_conf:.3f}")
                else:
                    cyc.confidence = _restored
            saved_targets = lock_row.get("contract_targets")
            if isinstance(saved_targets, list) and len(saved_targets) == len(cyc.targets):
                for target, saved_target in zip(cyc.targets, saved_targets):
                    if not isinstance(saved_target, dict):
                        continue
                    if saved_target.get("status") in {"pending", "locked", "hit", "invalidated"}:
                        target.status = saved_target["status"]
                    level = _levels._number(saved_target.get("level"))
                    target.level = level if level and level > 0 else None
                    target.direction = int(saved_target.get("direction") or 0)
                    target.locked_at = saved_target.get("locked_at")
                    target.hit_ts = saved_target.get("hit_ts")
                    target.locked_cci = saved_target.get("locked_cci")
            if isinstance(lock_row.get("contract_risk"), dict):
                cyc.risk = dict(lock_row["contract_risk"])
            if lock_row.get("contract_direction_source"):
                cyc.direction_source = str(lock_row["contract_direction_source"])
            if lock_row.get("contract_direction_fallback"):
                cyc.direction_fallback = str(lock_row["contract_direction_fallback"])
            # ── A RESTORED CONTRACT MAY NOT RE-ARM ITSELF (2026-11-28) ──
            # `saved` is this window's frozen pair and it is adopted whole —
            # INCLUDING when the stored row was written for a side the tape
            # has since left behind. On the live board that is exactly what
            # happened: BTC tf1 printed `▼ BEARISH` with its stop at 62,292
            # while the market traded 68,337, i.e. a stop 875 bp BELOW a
            # rising tape. The row was legal when it was written and inert
            # now, but `execution_eligible` is re-derived two lines down from
            # "is a side issued", not from "does this side still describe
            # anything".
            #
            # A restored contract keeps its LEVELS (they are the frozen
            # evidence and the grading anchor) but it may never be
            # EXECUTION-ELIGIBLE against a direction the live analysis no
            # longer holds. The direction itself is NOT rewritten: relabelling
            # a stored pair would invent a trade nobody took.
            _live_dir = int(getattr(cyc, "direction", 0) or 0)
            _saved_dir = int((saved or {}).get("side") or saved_dir or 0)
            _dir_mismatch = bool(_live_dir and _saved_dir
                                 and _live_dir != _saved_dir)
            if _dir_mismatch:
                cyc.restore_note = (
                    f"stored contract was sealed for side {_saved_dir:+d}; "
                    f"this window's analysis reads {_live_dir:+d} — the "
                    "levels are kept as the frozen record and are NOT a "
                    "live order")
            cyc.tp, cyc.sl = saved["tp"], saved["sl"]
            cyc.tp_dist, cyc.sl_dist, cyc.ratio = saved["tp_dist"], saved["sl_dist"], saved["ratio"]
            if cyc.targets:
                cyc.target(len(cyc.targets)).level = cyc.tp
            # Part-4 (1): same order-floor rule as the restore path —
            # cost-gate BLOCKED or fee-floor failed => never eligible.
            _cost_ok2 = True
            try:
                from .config import TIMEFRAMES as _TFc2
                from .cost_gate import _venue_fee_bps as _vfc2
                from .cost_gate import bucket as _cbk2
                from .cost_gate import gate as _cgk2
                _mc2 = float((_TFc2.get(cyc.tf) or {}).get("minutes")
                             or 0.0)
                _cost_ok2 = _cgk2(cyc.symbol, _cbk2(_mc2),
                                  _vfc2(cyc.symbol)).get(
                                      "state") != "blocked"
            except Exception:
                _cost_ok2 = True
            cyc.execution_eligible = bool(
                cyc.issued and cyc.tier != "watch-only"
                and not cyc.direction_fallback
                and (cyc.market_regime or {}).get("state") != "MEAN_REVERTING_RANGE"
                and not saved.get("below_floor") and not cyc.contract_tp_hit
                and not cyc.sl_observed and not cyc.pending_reset
                and not _dir_mismatch
                and getattr(self.feed, "mode", None) == "binance"
                and _cost_ok2
                and getattr(cyc, "fee_floor_ok", True))
            return cyc.level_contract

        tp, sl = _levels._number(cyc.tp), _levels._number(cyc.sl)
        lv = {"entry": entry, "tp": tp, "sl": sl, "direction": side}
        if not _levels.valid(lv):
            cyc.level_contract = _levels.unavailable_contract(
                symbol=cyc.symbol, timeframe=cyc.tf, cycle=cyc.cycle_id,
                reason="measured TP/SL failed locked-entry side validation",
                side=side)
            cyc.execution_eligible = False
            return None
        sl_dist = abs(entry - sl)
        if sl_dist <= 0:
            cyc.execution_eligible = False
            return None
        old_tp_dist = abs(tp - entry)
        old_ratio = old_tp_dist / sl_dist
        # Enforce a 1:1 minimum, not a fixed ratio: preserve the measured
        # stop, move only a sub-floor target, and leave every compliant TP
        # exactly where it was sealed.
        risk.setdefault("raw_tp_bps", risk.get("tp_bps"))
        risk.setdefault("raw_ratio", old_ratio)
        if old_ratio < 1.0:
            tp_dist = sl_dist
            tp = entry + side * tp_dist
            cyc.tp = round(tp, 8)
            if cyc.targets:
                cyc.target(len(cyc.targets)).level = cyc.tp
            risk.update({"tp": cyc.tp, "tp_dist": tp_dist,
                         "tp_bps": tp_dist / entry * 1e4,
                         "rr": 1.0, "ratio": 1.0,
                         "below_floor": False,
                         "rr_floor_applied": True})
            if not any(e.get("type") == "rr_floor_applied" for e in cyc.events):
                cyc.events.append({"ts": now, "type": "rr_floor_applied",
                                   "from": round(old_ratio, 6), "to": 1.0})
        else:
            tp_dist = old_tp_dist
        cyc.tp_dist, cyc.sl_dist = tp_dist, sl_dist
        cyc.ratio = tp_dist / sl_dist

        # Give each issuance/relock a fresh lock fingerprint, distinct from
        # the settlement-window row's mutable metadata.
        contract_lock = {
            "symbol": cyc.symbol, "tf": cyc.tf, "side": side,
            "price": entry, "locked_at": float(now),
            "window_start": float(cyc.cycle_start or now),
            "window_end": float(cyc.cycle_end or now),
            "relocks": int(lock_row.get("relocks") or 0),
        }
        contract_lock["lock_id"] = _levels.make_lock_id(contract_lock)
        revision = max(1, int(lock_row.get("level_revision") or 0) + 1)
        cycle_id = f"{cyc.symbol}:{cyc.tf}:{int(float(cyc.cycle_start or now) * 1000)}"
        frozen = {"entry": entry, "tp": tp, "sl": sl, "direction": side}
        source = "measured-moves"
        contract = _levels.make_contract(
            frozen, symbol=cyc.symbol, timeframe=cyc.tf, cycle=cycle_id,
            side=side, revision=revision, lock_id=contract_lock["lock_id"],
            source=source)
        cyc.cycle_id, cyc.lock_id = cycle_id, contract_lock["lock_id"]
        cyc.level_revision, cyc.contract_lock = revision, contract_lock
        cyc.level_contract = contract or _levels.unavailable_contract(
            symbol=cyc.symbol, timeframe=cyc.tf, cycle=cycle_id,
            reason="contract construction failed", lock_id=contract_lock["lock_id"],
            side=side, revision=revision)
        # NEW LOCK = NEW CONTRACT. Hit bookkeeping from an earlier window (or
        # an earlier process, after a restart) used to survive into the new
        # lock: a stale `hit_ts` from 07:53 made `contract_tp_hit` True for
        # the 07:56 window, so a `full` tier reported paper_eligible False
        # and the card read like another "no trade". Only crossings at or
        # after this lock's entry can close THIS contract.
        _prev_lock_id = ((lock_row.get("contract_lock") or {}).get("lock_id"))
        if _prev_lock_id != contract_lock["lock_id"]:
            cyc.contract_tp_hit = False
            cyc.sl_observed = False
            for _t in (cyc.targets or []):
                _hit = getattr(_t, "hit_ts", None)
                if _hit and float(_hit) < float(now):
                    _t.hit_ts = None
                    _t.status = "locked"
                    if getattr(_t, "locked_at", None):
                        pass
        if contract:
            cyc.tp, cyc.sl = contract["tp"], contract["sl"]
            cyc.tp_dist, cyc.sl_dist, cyc.ratio = (
                contract["tp_dist"], contract["sl_dist"], contract["ratio"])
            if cyc.targets:
                cyc.target(len(cyc.targets)).level = cyc.tp
        # Part-4 (1): the cost gate can never be overridden into a
        # live order — a BLOCKED gate (net EV negative at the measured
        # gross) or a failed 2.5x fee-floor stamp kills eligibility.
        _cost_ok1 = True
        try:
            from .config import TIMEFRAMES as _TFc1
            from .cost_gate import _venue_fee_bps as _vfc1
            from .cost_gate import bucket as _cbk1
            from .cost_gate import gate as _cgk1
            _mc1 = float((_TFc1.get(cyc.tf) or {}).get("minutes")
                         or 0.0)
            _cost_ok1 = _cgk1(cyc.symbol, _cbk1(_mc1),
                              _vfc1(cyc.symbol)).get(
                                  "state") != "blocked"
        except Exception:
            _cost_ok1 = True
        cyc.execution_eligible = bool(
            contract and cyc.issued and cyc.tier != "watch-only"
            and not cyc.direction_fallback
            and (cyc.market_regime or {}).get("state") != "MEAN_REVERTING_RANGE"
            and not contract.get("below_floor") and not cyc.contract_tp_hit
            and not cyc.sl_observed and not cyc.pending_reset
            and getattr(self.feed, "mode", None) == "binance"
            and _cost_ok1
            and getattr(cyc, "fee_floor_ok", True))
        lock_row.update({
            "level_contract": dict(cyc.level_contract),
            "contract_lock": dict(contract_lock),
            "contract_cycle_id": cycle_id,
            "contract_cycle_start": cyc.cycle_start,
            "contract_cycle_end": cyc.cycle_end,
            "contract_risk": dict(cyc.risk or {}),
            "contract_targets": [target.to_dict() for target in cyc.targets],
            "contract_tier": cyc.tier,
            "contract_confidence": cyc.confidence,
            "contract_active_k": cyc.active_k,
            "contract_safe_events": cyc.safe_events,
            "contract_sl_tighten": cyc.sl_tighten,
            "contract_tp_hit": bool(cyc.contract_tp_hit),
            "sl_observed": bool(cyc.sl_observed),
            "contract_pending_reset": bool(cyc.pending_reset),
            "contract_issued": bool(cyc.issued),
            "contract_direction_source": cyc.direction_source,
            "contract_direction_fallback": cyc.direction_fallback,
            "level_revision": revision,
        })
        self._save_locks()
        return contract

    def _save_cycle_lock_state(self, cyc: TFCycle) -> bool:
        """Persist only a self-consistent locked contract and barrier state."""
        contract = _levels.validate_cycle_contract(cyc)
        if not contract:
            cyc.execution_eligible = False
            return False
        row = self.locks.get((cyc.symbol, cyc.tf))
        if not isinstance(row, dict):
            return False
        row.update({"level_contract": dict(contract),
                    "contract_lock": dict(cyc.contract_lock),
                    "contract_cycle_id": cyc.cycle_id,
                    "contract_cycle_start": cyc.cycle_start,
                    "contract_cycle_end": cyc.cycle_end,
                    "contract_risk": dict(cyc.risk or {}),
                    "contract_targets": [target.to_dict() for target in cyc.targets],
                    "contract_tier": cyc.tier,
                    "contract_confidence": cyc.confidence,
                    "contract_active_k": cyc.active_k,
                    "contract_safe_events": cyc.safe_events,
                    "contract_sl_tighten": cyc.sl_tighten,
                    "level_revision": cyc.level_revision,
                    "sl_observed": bool(cyc.sl_observed),
                    "contract_tp_hit": bool(cyc.contract_tp_hit),
                    "contract_pending_reset": bool(cyc.pending_reset),
                    "contract_issued": bool(cyc.issued)})
        self._save_locks()
        return True

    def _load_locks(self) -> None:
        try:
            with open(_locks_path(), encoding="utf-8") as fh:
                data = json.load(fh)
            self.locks = {(d["symbol"], d["tf"]): d for d in data.get("locks", [])}
        except (OSError, ValueError, KeyError):
            self.locks = {}

    def _save_locks(self) -> bool:
        path = _locks_path()
        tmp = None
        try:
            directory = os.path.dirname(path) or "."
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"locks": list(self.locks.values())}, fh,
                          allow_nan=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
            return True
        except (OSError, TypeError, ValueError):
            if tmp:
                try:
                    os.remove(tmp)
                except OSError as _sexc:
                    _silence_rec("engine:4688", _sexc)
            return False

    def _load_prob_audit(self) -> None:
        try:
            with open("data/prob_audit.json", encoding="utf-8") as fh:
                self._prob_audit = {**self._prob_audit, **json.load(fh)}
        except (OSError, ValueError) as _sexc:
            _silence_rec("engine:4697", _sexc)

    def _save_prob_audit(self) -> None:
        try:
            import os as _os
            _os.makedirs("data", exist_ok=True)
            with open("data/prob_audit.json", "w", encoding="utf-8") as fh:
                json.dump(self._prob_audit, fh)
        except OSError as _sexc:
            _silence_rec("engine:4706", _sexc)

    def _calib_for(self, symbol: str, tf: str):
        """Part 3: which isotonic calibrator this cell reads.

        abstention=true keeps the shipped `calib` (ON store, receipt
        state); abstention=false reads `continuous_calib` — the OFF
        learns and the OFF reads are the same instance, so a
        Continuous cell never scores against ON-owned rows.
        """
        try:
            on = bool(self._tier_ctx(symbol, tf)[0])
        except Exception:
            on = True
        if on:
            return self.calib
        return getattr(self, "continuous_calib", self.calib)

    def calibration_delta(self) -> float:
        return _calibration_delta(self._prob_audit)

    def _funding_series(self, symbol: str) -> list[float] | None:
        """Recent settled funding rates for ``symbol``, newest last.

        ``app/derivs.py`` has been in the tree (and tested) since the
        derivatives work, but nothing in the runtime ever called it, so
        the formula that consumes carry (F41 FND) always saw ``None`` and
        always voted zero. This is the wiring that makes that block real.

        Returns ``None`` — not an empty list — when the archive is absent,
        which is the honest signal F41 distinguishes from "carry is flat".
        Loaded once per symbol and cached, because the archive is on disk
        and funding only settles three times a day.
        """
        cache = getattr(self, "_funding_cache", None)
        if cache is None:
            cache = self._funding_cache = {}
        # live fapi ring first (2026-12: premiumIndex poll in feed.py) —
        # it refreshes every FAPI_POLL_S, so it outranks any cached value
        try:
            live = (self.feed.funding_rates(symbol)
                    if hasattr(self.feed, "funding_rates") else None)
        except Exception:
            live = None
        if live:
            cache[symbol] = list(live)
            return list(live)
        if symbol in cache:
            return cache[symbol]
        series: list[float] | None = None
        try:
            from . import derivs as _derivs
            loaded = _derivs.load(symbol)
            fund = (loaded or {}).get("funding") or {}
            vals = fund.get("funding_rate")
            if vals is not None and len(vals):
                arr = [float(v) for v in list(vals)[-8:]
                       if not math.isnan(v)]                      # drop NaN
                series = arr or None
        except Exception:                              # optional module
            series = None
        cache[symbol] = series
        return series

    @staticmethod
    def _grid_window(tf: str, now: float) -> tuple[float, float]:
        """Epoch-aligned window (advice 0.1): start = floor(now/W)*W."""
        ws = TIMEFRAMES[tf]["minutes"] * 60
        start = math.floor(now / ws) * ws
        return float(start), float(start + ws)

    def _load_thoughts(self) -> None:
        try:
            with open(self.THOUGHT_FILE) as fh:
                d = json.load(fh)
            self._thoughts = {k: list(v)[-self.THOUGHT_KEEP:]
                              for k, v in (d or {}).items()
                              if isinstance(v, list)}
        except (OSError, ValueError):
            self._thoughts = {}

    def _save_thoughts(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.THOUGHT_FILE), exist_ok=True)
            tmp = self.THOUGHT_FILE + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self._thoughts, fh)
            os.replace(tmp, self.THOUGHT_FILE)
        except OSError as _sexc:
            _silence_rec("engine:4801", _sexc)

    def _graded_rows(self, symbol: str, tf: str) -> list[dict]:
        """Every settled outcome for this window — the evidence for competence.

        The ledger only settles positions it opened; a watch-only call still
        proves (or disproves) the app's confidence, and the sealed prediction
        journal records those. Merging both is what makes metacognition warm
        up at all on a keyless/simulated host.
        """
        rows: list[dict] = []
        try:
            rows += [{"confidence": (r.get("confidence") if r.get("confidence") is not None else r.get("conf")),
                      "result": r.get("result"),
                      "ts": r.get("ts") or 0.0}
                     for r in (self.ledger.rows.get(f"{symbol}|{tf}") or [])
                     if r.get("result") in ("win", "loss")]
        except Exception as _sexc:
            _silence_rec("engine:4819", _sexc)
        try:
            for r in self.predlocks.rows:
                if r.get("symbol") != symbol or r.get("tf") != tf:
                    continue
                if r.get("outcome") not in ("won", "lost"):
                    continue
                rows.append({"confidence": r.get("confidence"),
                             "result": ("win" if r["outcome"] == "won"
                                        else "loss"),
                             "ts": r.get("settled_at") or 0.0})
        except Exception as _sexc:
            _silence_rec("engine:4831", _sexc)
        rows.sort(key=lambda r: float(r.get("ts") or 0.0))
        return rows[-400:]

    def _seal_analysis_lock(self, symbol: str, tf: str, final: dict,
                            store: dict, res: dict, cyc,
                            signature: str | None = None,
                            target: str = "measured TP/SL ladder") -> dict:
        """Seal the ANALYSE result as an immutable, graded prediction.

        The evidence saved here is exactly what the decision used: formula
        signs, subsystem votes, brain signals, the AI reply and the weightage.
        Settlement later feeds those numbers back into the same learners that
        grade every other window, so the lock teaches the app rather than
        merely decorating the page.
        """
        raws = (store.get("raws") or {}).get(tf) or {}
        formula_signs = {str(k): _sign(v) for k, v in raws.items()
                         if abs(float(v or 0.0)) > 1e-9}
        brain_sigs = [float(inst.get("h_signal", 0.0))
                      for inst in (res.get("brain") or {}).get("instances", [])]
        tps = final.get("tps") or []
        # The explicit canonical pair used by recheck/display takes priority
        # over legacy ladder fields; a stale sub-target must not seal a
        # different RR from the one the user saw.
        tp = final.get("tp") or final.get("contract_tp")
        if tp is None and tps:
            tp = tps[-1].get("level")
        if tp is None:
            tp = final.get("prediction", {}).get("tp")
        sl = final.get("sl") or final.get("contract_sl")
        # The sealed target is the canonical measured 2:1 ladder.
        from . import mandate_cfg as _mcfg_s
        # CERTIFIED HOLD POLICY — the sealed prediction carries the
        # cell's decoupled ROW geometry (TP = k_row·m_row·q80-scale,
        # SL = m_row·q80-scale) and the hold settlement rules.  The
        # entry stays whatever the lock already froze; the scale is the
        # benchmark's q80 window-move estimator on the live tape, with
        # the engine ATR labelled as the warmup proxy when the tape is
        # too thin to estimate q80 yet.
        hold_block = None
        try:
            from . import hold_policy as _hp_s
            if _hp_s.is_hold_cell(symbol, tf):
                entry_hold = float((getattr(cyc, "level_contract", {})
                                    or {}).get("entry")
                                   or final.get("entry") or 0.0)
                _scale = _hp_s.scale_at_feed(self.feed, symbol, tf)
                _scale_src = "q80 window-move scale (hold.py _scale_at)"
                if not _scale or _scale <= 0:
                    _scale = float(final.get("atr") or 0.0)
                    _scale_src = "engine ATR warmup proxy (q80 not yet estimable)"
                # Every sealed hold lock follows a bounded trade lifecycle.
                # Use guarded-era geometry when certified; the v8 m=999
                # cells use the measured row ladder but still have a
                # maximum hold and TP/SL/side-flip settlement.
                _sum = _hp_s.summary(symbol, tf)
                _era_m = float(_sum.get("era_m") or 0.0)
                _use_era_geometry = bool(_scale and _scale > 0 and _era_m
                                         and 0 < _era_m < 999.0)
                _bars_pair = (
                    _hp_s.build_era_bars(
                        symbol, tf, entry_hold,
                        int(final.get("direction") or 0), _scale)
                    if _use_era_geometry else
                    (_hp_s.build_row_bars(
                        symbol, tf, entry_hold,
                        int(final.get("direction") or 0), _scale)
                     if _scale else None))
                # COST FLOOR: a "win" must pay more than the round trip.
                # The certified gross geometry targets k=0.15 x SL, which
                # on the short timeframes lands INSIDE the Binance round
                # trip — an ~85 % hit rate that still loses money per
                # trade. _cost_aware widens such a target to the floor
                # (see app/hold_policy.MIN_TP_OVER_RT); the verdict is
                # recorded on the seal so it is never silent.
                _cost_meta = None
                try:
                    _g = (_hp_s.era_geometry(symbol, tf)
                          if _use_era_geometry else _hp_s.row_geometry(
                              symbol, tf))
                    if _g and _scale and _scale > 0:
                        _cost_meta = _hp_s._cost_aware(
                            symbol, entry_hold,
                            int(final.get("direction") or 0),
                            _scale, float(_g[0]), float(_g[1]))[2]
                except Exception:
                    log.exception("cost-floor check failed for %s|%s",
                                  symbol, tf)
                # The hold-policy pair is retained as a research reference
                # only. The live lock continues using the canonical 2:1 pair.
                hold_block = {
                    **_sum,
                    "hold_rules": True,
                    "scale": _scale,
                    "scale_source": _scale_src,
                    "reference_row_tp": (float(_bars_pair[0]) if _bars_pair else None),
                    "reference_row_sl": (float(_bars_pair[1]) if _bars_pair else None),
                    "live_geometry": "canonical 2:1 measured ladder",
                    # the ratio and the floors this lock was BUILT on, so
                    # no surface has to derive a payoff from the two prices
                    # and guess which geometry it belongs to
                    "row_rr": (_cost_meta or {}).get("rr_live"),
                    "row_rr_certified": (_cost_meta or {}).get("rr_certified"),
                    "rr_floor": (_cost_meta or {}).get("rr_floor"),
                    "cost_floor": _cost_meta,
                    "era_ride": False,
                    "geometry": "guarded_era" if _use_era_geometry else "row",
                    "max_hold_s": TIMEFRAMES[tf]["minutes"] * 60,
                    "settle_rules": _hp_s.row_settle_rules(symbol, tf),
                    "era_geometry": {"k": _sum.get("era_k"),
                                     "m": _sum.get("era_m"),
                                     "ride": _sum.get("ride")},
                    "round_trip_friction_bps": _sum.get("round_trip_bps"),
                    "rule": _mcfg_s.direction_rule(symbol, tf),
                }
        except Exception:
            log.exception("hold-policy seal overlay failed for %s|%s",
                          symbol, tf)
        evidence = {
            "formula_signs": formula_signs,
            "subsystems": {k: _sign(v) if k != "final" else int(v or 0)
                           for k, v in (final.get("voters") or {}).items()},
            "brain_signals": brain_sigs,
            "voters": final.get("voters"),
            "price_action": final.get("price_action"),
            "weightage": final.get("weightage"),
            "ai": {k: v for k, v in (final.get("ai") or {}).items()
                   if k in ("source", "backend", "direction", "confidence",
                            "insight", "available", "note", "model")},
            "levels_source": final.get("levels_source"),
            "recheck": {"passed": (final.get("recheck") or {}).get("passed"),
                        "score": (final.get("recheck") or {}).get("score"),
                        "verdict": (final.get("recheck") or {}).get("verdict")},
            "signature": (signature
                          or (final.get("thinking") or {}).get("signature")),
        }
        if hold_block:
            # Backtest row rules retain a pessimistic SL-first bound;
            # live OHLC ties are unresolvable and are never learned as loss.
            evidence["hold_policy"] = hold_block
        # THE LIVE PRICE AND THE ANCHOR MUST BE THE SAME MARKET. The seal
        # used to accept whatever the level contract remembered, so a
        # restart (or a contract frozen before the last move) stamped a
        # prediction at an anchor tens of bps away from the live quote —
        # with a stop inside that gap, every barrier was already behind
        # the market and the lock graded on the first closed bar. Handing
        # the live quote to the journal lets it refuse that seal by name
        # instead of writing an unearned loss to history.
        try:
            _live_seal = float(self.feed.prices().get(symbol, 0.0) or 0.0)
        except Exception:
            _live_seal = 0.0
        _sealed = self.predlocks.seal(
            symbol, tf,
            direction=int(final.get("direction") or 0),
            # the entry is the FROZEN contract anchor when one exists —
            # otherwise the lock would be stamped at a price the level
            # contract never traded at
            entry=float((getattr(cyc, "level_contract", {}) or {}).get("entry")
                        or final.get("entry") or 0.0),
            tp=float(tp or 0.0),
            sl=float(sl or 0.0),
            now_price=(_live_seal or None),
            # a fresh user ANALYSE may flip the side: the open lock is
            # superseded (retired ungraded) instead of mixing a SELL
            # headline with a BUY ladder (user order 2026-12)
            supersede=True,
            confidence=float(final.get("confidence") or 0.0),
            minutes=int(TIMEFRAMES[tf]["minutes"]),
            gate_ok=bool(final.get("gate_ok") and
                         (final.get("recheck") or {}).get("passed")),
            recheck_ok=(final.get("recheck") or {}).get("passed"),
            reason=(f"{final.get('verdict')} · conf {final.get('confidence')}"
                    f" · {(final.get('recheck') or {}).get('verdict') or ''}"),
            evidence=evidence,
            target=target,
            source=str((self.analyse_job or {}).get("source") or "analyse"),
            cycle_id=(getattr(cyc, "cycle_id", None) if cyc else None),
            lock_id=(getattr(cyc, "lock_id", None) if cyc else None),
            # §18 era ride: the lock outlives the window (TP, SL or
            # the certified side flipping settle it first)
            max_hold_s=None,
        )
        # Part 3: stash this window's feature readings so the live
        # online network can train on the real settle (never on a
        # re-read of the latest pass — the seal's own evidence).
        try:
            self._nn_seal_note(symbol, tf, final, _sealed)
        except Exception as _sexc:
            _silence_rec("engine:5021", _sexc)
        return _sealed

    def _nn_seal_note(self, symbol: str, tf: str, final: dict,
                      sealed: dict) -> None:
        """Stash the 24-dim live reading sequence for the online NN.

        16 tape slots come straight from the feed (price_reading) and
        8 engine slots from this pass's own readings — any missing
        subsystem reads an honest 0.0, never an invented value.  The
        stash is consumed once at settlement (note_settlement).
        """
        if not isinstance(sealed, dict):
            return
        if not (sealed.get("id") or sealed.get("locked")
                or sealed.get("status") == "open"):
            return
        from . import edge_model as em

        def _f01(x) -> float:
            try:
                return float(min(1.0, max(0.0, float(x or 0.0))))
            except (TypeError, ValueError):
                return 0.0

        def _s1(x) -> float:
            try:
                return float(max(-1.0, min(1.0, float(x or 0.0))))
            except (TypeError, ValueError):
                return 0.0

        st = self.feed.state(symbol)
        price16 = em.price_reading(list(getattr(st, "closes", []) or []),
                                   list(getattr(st, "volumes", []) or [])
                                   or None,
                                   list(getattr(st, "times", []) or []) or None,
                                   highs=list(getattr(st, "highs", []) or [])
                                   or None,
                                   lows=list(getattr(st, "lows", []) or [])
                                   or None)
        pa = final.get("price_action") or {}
        if not isinstance(pa, dict):
            pa = {"direction": pa}
        disp = (self.display_systems or {}).get((symbol, tf)) or {}
        ph = disp.get("physics") or {}
        ufp = ph.get("ufp") if isinstance(ph, dict) else ph
        emo = disp.get("emotion") or {}
        brain = disp.get("brain") or {}
        bgn = disp.get("bgn") or {}
        engine8 = [
            _f01(final.get("confidence")),
            _s1((getattr(self, "_tier_s", None) or {}).get((symbol, tf))),
            # Part 5: prefer the full-structure pa_score when the
            # price-action engine produced one this tick
            _s1(pa.get("pa_score", pa.get("score", pa.get("direction")))),
            _s1(emo.get("aggregate")),
            _s1(ufp.get("value") if isinstance(ufp, dict) else ufp),
            _s1(brain.get("polarity")),
            _f01(bgn.get("coherence") if isinstance(bgn, dict) else None),
            _f01(final.get("hold_wr")),
        ]
        reading = em.make_reading(price16, engine8)
        hist = getattr(self, "_nn_hist", None)
        if hist is None:
            hist = self._nn_hist = {}
        dq = hist.get((symbol, tf))
        if dq is None:
            dq = hist[(symbol, tf)] = []
        dq.append(reading)
        del dq[:-em.SEQ_LEN]
        stash = getattr(self, "_nn_stash", None)
        if stash is None:
            stash = self._nn_stash = {}
        stash[(symbol, tf)] = list(dq)

    @staticmethod
    def _nn_rung_idx(lock: dict) -> int | None:
        """Nearest candidate rung index for a sealed TP/SL ladder."""
        try:
            e = float(lock.get("entry") or 0.0)
            tp = float(lock.get("tp") or 0.0)
            sl = float(lock.get("sl") or 0.0)
            stop = abs(e - sl)
            if stop <= 0 or tp <= 0 or e <= 0:
                return None
            r = abs(tp - e) / stop
            from .edge_model import RUNGS
            return min(range(len(RUNGS)),
                       key=lambda i: abs(RUNGS[i] - r))
        except Exception:
            return None

    def _save_cycles_state(self) -> None:
        """Persist display retargets only if the lock/cycle writer supports it.

        Called from the system switch: a persistence failure must never make
        the switch look broken, so it is deliberately best-effort.
        """
        try:
            self._save_locks()
        except Exception as _sexc:
            _silence_rec("engine:5122", _sexc)

    def _update_readiness(self) -> None:
        bars_ok = all(
            len(self.feed.state(s).closes) >= MIN_BARS_FULL_WINDOW
            for s in SYMBOL_ORDER
        )
        enough_any = all(
            len(self.feed.state(s).closes) >= MIN_BARS_COMPUTE
            for s in SYMBOL_ORDER
        )
        self.readiness["bars"] = bars_ok
        self._enough_any = enough_any
        self.readiness["brains"] = self.brains.ready
        self.readiness["emotions"] = self.emotions.ready
        self.readiness["news"] = self.news.ready
        # Phase-2b: "agents" = the agent layer is constructed (answers honestly
        # even with no key/model). It was never set, so the chip stayed grey.
        self.readiness["agents"] = getattr(self, "agents", None) is not None
        if enough_any and not self.readiness["formulas"]:
            # Dry-run the whole pipeline ONCE to let every subsystem report
            # readiness. It must not repeat every GRC: this dry-run costs the
            # same as a full pass (seconds of CPU × 6 assets), and the old
            # code re-ran it on EVERY GRC until physics warmed up — ~10 s of
            # blocking work every 4 minutes, i.e. the "ENGINE BUSY" banner
            # coming back over and over. Attempts now back off exponentially
            # (1st GRC, then ×2 up to 10 min) and the number of attempts plus
            # the last error are reported, so a stuck dry-run is visible in
            # /api/health rather than silently burning the box.
            try:
                attempt = int(self._readiness_tries) + 1
            except AttributeError:
                attempt = 1
            now = time.time()
            due = getattr(self, "_readiness_next_at", 0.0) or 0.0
            if now >= due:
                self._readiness_tries = attempt
                try:
                    for symbol in SYMBOL_ORDER:
                        self.compute_asset(symbol, record=False, display=False)
                    self.readiness["formulas"] = True
                    self.readiness["weights"] = True
                    self._readiness_error = ""
                except Exception as exc:
                    self._readiness_error = repr(exc)[:200]
                    log.exception("analysis dry-run failed")
                backoff = min(600.0, 30.0 * (2 ** max(0, attempt - 1)))
                self._readiness_next_at = time.time() + backoff

    async def _lock_initial(self, warning: bool) -> None:
        if self.locked:
            return                      # claim immediately (analysis loop and
                                        # a GRC during phase may race here)
        self.locked = True
        now = time.time()
        for symbol in SYMBOL_ORDER:
            try:
                # the initial lock computes all six assets; inline it stalled
                # the loop right at the moment the UI expects its first frame
                res_pack = await run_pass(
                    self.compute_asset, symbol, record=True, display=True)
            except Exception:
                log.exception("initial compute failed for %s", symbol)
                res_pack = self.last_result
            for tf in TF_ORDER:
                res = res_pack.get(tf)
                if not res:
                    continue
                self.last_result[(symbol, tf)] = res
                try:
                    self.fresh_cycle(symbol, tf, now, res,
                                     reason="initial_lock", warning=warning)
                except Exception as exc:
                    # One failing lane used to abort the WHOLE initial lock:
                    # phase never reached "live", _tick_loop never ran and no
                    # TF ever got a contract (the "waiting for the first
                    # lock…" dead end). Log, record and keep going.
                    log.exception("initial lock failed for %s/%s", symbol, tf)
                    errs = getattr(self, "cycle_errors", None)
                    if errs is None:
                        errs = self.cycle_errors = {}
                    errs[f"{symbol}:{tf}"] = repr(exc)[:200]
        self.phase = "live"
        await self.emit({
            "type": "phase",
            "phase": "live",
            "remaining_s": 0,
            "readiness": dict(self.readiness),
            "warning": warning,
            "message": (
                "Initial analysis expired — locked best available prediction"
                if warning else "Initial analysis complete — prediction locked"
            ),
        })
        await self._broadcast_full("initial_lock")

    async def on_grc(self, ts: float) -> None:
        async with self._busy:
            self.grc_started_at = time.time()
            _prof: dict[str, float] = {}
            self.grc_profile = _prof

            def _t(label, since):
                _prof[label] = round((time.time() - since) * 1000, 1)
                return time.time()
            now = time.time()
            self.last_grc = ts
            self.grc_count += 1

            if self.phase == "analysis":
                # non-recording pass: the ONE official recording pass for the
                # initial lock happens in _lock_initial (never double-append
                # GRC baselines within a single cycle)
                for symbol in SYMBOL_ORDER:
                    try:
                        # OFF THE EVENT LOOP. compute_asset is seconds of pure
                        # CPU per asset; run inline in this async def it froze
                        # /api/health and the websocket for the whole pass,
                        # which the client saw as "ENGINE BUSY" and which made
                        # the brain chip fall back to its offline text.
                        res_pack = await run_pass(
                            self.compute_asset, symbol,
                            record=False, display=False)
                        for tf in TF_ORDER:
                            self.last_result[(symbol, tf)] = res_pack[tf]
                    except Exception:
                        log.exception("analysis GRC compute failed")
                _t("analysis_compute", now)
                await run_pass(self._update_readiness)
                _t("analysis_readiness", now)
                if all(self.readiness.values()):
                    await self._lock_initial(warning=False)
                return

            if not self.locked:
                return

            _done = 0
            for symbol in SYMBOL_ORDER:
                try:
                    # yield to the loop between assets when it is starved
                    # (the pass is a burst; the board must stay responsive)
                    await asyncio.sleep(0)
                    _gov.cooperate()
                    # same reason as above: keep the loop answering while the
                    # heavy per-asset pipeline runs on a worker thread
                    res_pack = await run_pass(
                        self.compute_asset, symbol, record=True, display=True)
                except Exception:
                    log.exception("GRC compute failed for %s", symbol)
                    continue
                # one progress frame per finished asset: the client's silence
                # detector stays fed even though the work is off-loop now
                _done += 1
                await self.emit({"type": "grc_progress",
                                 "done": _done, "of": len(SYMBOL_ORDER),
                                 "symbol": symbol, "ts": time.time()})
                # Section 11 agent signal + multiplier, Section 16 double-check
                try:
                    await self._apply_agents(symbol, res_pack)
                except Exception:
                    log.exception("agent pass failed for %s", symbol)
                for tf in TF_ORDER:
                    res = res_pack[tf]
                    self.last_result[(symbol, tf)] = res
                    # lock rules are per-lane bookkeeping (measured 154 ms);
                    # they mutate this lane's cycle only, so they stay in
                    # order but off the loop
                    await run_pass(self._apply_grc_lock_rules,
                                   symbol, tf, now, res)
                # Sections 10/13 learning + history bookkeeping (263 ms of
                # rings/scorecards per asset — the second biggest loop-bound
                # cost in the pass after compute_asset)
                try:
                    await run_pass(self._record_learning, symbol, res_pack, now)
                except Exception:
                    log.exception("learning bookkeeping failed for %s", symbol)
                # The display snapshot is synced inside _apply_agents, which
                # runs BEFORE the lock rules — so any lock event that moves
                # the number (an SL SAFE penalty, a confidence refresh, a
                # direction override) left the card showing the pre-lock
                # value while the graded record carried the new one. Re-sync
                # once the per-asset pass is complete.
                self._sync_display(symbol, res_pack)
            _t("compute+agents+locks+learning", now)
            _mark = time.time()
            # Section 10 macro (every 15 GRCs) + deep (every 247 min)
            try:
                await run_pass(self.learning.maybe_macro, self.grc_count, self)
                await run_pass(self.learning.maybe_deep, self)
                await run_pass(self.learning.save, self)
            except Exception:
                log.exception("macro/deep learning cycle failed")
            await run_pass(self.cci.save)
            _t("learning_saves", _mark)
            _mark = time.time()
            await self._broadcast_full("grc")
            _t("broadcast", _mark)
            # what the pass ACTUALLY cost, once it is fully done — the clock's
            # handler_ms only covers the coroutine, which now hands its CPU to
            # worker threads; without this the health panel under-reported.
            self.grc_ms = round((time.time() - self.grc_started_at) * 1000, 1)

    def _apply_grc_lock_rules(
        self, symbol: str, tf: str, now: float, res: dict
    ) -> None:
        cyc = self.cycles.get((symbol, tf))
        price = self.feed.prices().get(symbol, 0.0)

        if cyc is None:
            self.fresh_cycle(symbol, tf, now, res, reason="grc_first")
            return

        if cyc.pending_reset:
            # CLOSE POSITION branch: the cycle resets with a NEW prediction
            # after the next GRC (this is that GRC)
            self.fresh_cycle(symbol, tf, now, res, reason="post_close_reset")
            return

        # --- Extreme Override Conditions (ALL THREE must be simultaneously true).
        # Evaluated BEFORE the NO-TRADE gate: condition 1 is precisely the
        # confidence collapsing below 0.25.
        t4 = cyc.target(4)
        if t4.status == "locked":
            t4_dir = t4.direction or cyc.direction
            cond_conf = res["confidence"] < EXTREME_OVERRIDE_CCI
            cond_brain = (
                res["brain"]["polarity"] != 0
                and res["brain"]["polarity"] != t4_dir
            )
            cond_news = (
                self.news.impact_against(symbol, t4_dir) > EXTREME_OVERRIDE_NEWS
            )
            if cond_conf and cond_brain and cond_news:
                # Tp4 (macro thesis) changes ONLY here
                t4.direction = res["direction"] or t4_dir
                t4.level = self._project_level(
                    price, int(cyc.direction or t4.direction or 0),
                    res["confidence"], res["atr"], t4.minutes
                )
                t4.locked_at = now
                t4.locked_cci = res["cci_adjusted"]
                cyc.events.append({"ts": now, "type": "extreme_override",
                                   "contract_changed": False,
                                   "candidate_direction": t4.direction})

        if not res["issued"]:
            # NO TRADE — insufficient confidence. Levels are NEVER nulled
            # or re-derived from spot here (that nulling + snapshot
            # re-seeding is what put a BUY stop above its entry).
            # A flipped/flat call re-predicts FROM NOW with a fresh
            # frozen block; same side keeps its frozen lock levels.
            new_dir = int(res.get("direction") or 0)
            if new_dir == 0 or new_dir != int(cyc.direction or 0):
                self.fresh_cycle(symbol, tf, now, res,
                                 reason="retake_direction")
                return
            cyc.issued = False
            cyc.confidence = res["confidence"]
            cyc.cci = res["cci_adjusted"]
            cyc.drhe = res["drhe"]
            cyc.active_k = None
            cyc.refreshed_at = now
            # BADGE + CONFIDENCE ARE ONE NUMBER. This branch refreshed the
            # confidence every GRC but never re-derived the badge, so a card
            # could read "ISSUED / cleared the floor" while its own number was
            # 0.009 against a 0.385 floor (the reported mismatch error).
            cyc.gate_ok, cyc.verdict, cyc.issue_note = public_verdict(
                symbol, tf, int(cyc.direction or 0), cyc.confidence, cyc.tier,
                None)
            cyc.trend_gate = _trend_evidence(symbol, tf,
                                             int(cyc.direction or 0))
            cyc.regime_conflict = self.regime_conflict(
                symbol, int(cyc.direction or 0))
            self._save_cycle_lock_state(cyc)
            return

        if not cyc.issued or cyc.direction == 0:
            # confidence recovered (or first live GRC) -> fresh lock
            self.fresh_cycle(symbol, tf, now, res, reason="confidence_recovered")
            return

        new_cci = res["cci_adjusted"]

        # --- Tp1: lowest lock strength — adjusts at every GRC before being hit
        #
        # SIDE IS FROZEN. This used to project rung 1 on
        # `res["direction"] or t1.direction` — the LIVE lean — and then write
        # that lean back onto the rung. On a live SHORT the tape leaned long,
        # so rung 1 was rebuilt ABOVE the entry (BNB|tf1: short at 439.47 with
        # TP1 at 439.64), i.e. a target on the losing side of its own trade,
        # and every later rung inherited the flipped side. A cycle's side is
        # the locked prediction (§3): rungs may move in PRICE, never in SIDE.
        t1 = cyc.target(1)
        if t1.status == "locked":
            _side1 = int(cyc.direction or t1.direction or 0)
            # Rung 1 stays free to adjust (lowest lock strength, by design)
            # but is CLAMPED into the trade's own region. The old write was
            # unconstrained and produced targets on the LOSING side of their
            # own trade — 11 of 16 lanes in data/locks.json (BNB tf4: short at
            # 443.06, rung 1 at 493.50, stop at 466.46).
            _rc = cyc.level_contract or {}
            _e1 = float(_rc.get("entry") or (cyc.risk or {}).get("entry")
                        or price)
            _tp1 = float(_rc.get("tp") or cyc.tp or 0.0)
            _sl1 = float(_rc.get("sl") or cyc.sl or 0.0) or None
            _m1 = [t.minutes for t in cyc.targets]
            _fall1 = rung_level(_e1, _side1, _tp1, _m1,
                                (_m1[-1] if _m1 else None), 1, _sl1)
            t1.level = clamp_rung(
                self._project_level(
                    price, _side1, res["confidence"], res["atr"], t1.minutes),
                _e1, _side1, _sl1, fallback=_fall1, fallback_sl=_sl1,
            ) or t1.level
            t1.direction = _side1
            t1.locked_at = now
            t1.locked_cci = new_cci
            # The measured rung may be refreshed; the cycle side and its
            # frozen contract remain the original locked prediction.

        # --- Tp2: medium lock strength — only if CCI shift > 0.3
        t2 = cyc.target(2)
        if t2.status == "locked" and LOCK_SHIFT_ADJUST["tp2"] is not None:
            if abs(new_cci - (t2.locked_cci or 0.0)) > LOCK_SHIFT_ADJUST["tp2"]:
                t2.level = self._project_level(
                    price, cyc.direction, res["confidence"], res["atr"], t2.minutes
                )
                t2.direction = cyc.direction
                t2.locked_at = now
                t2.locked_cci = new_cci

        # --- Tp3: high lock strength — only if CCI shift > 0.5
        t3 = cyc.target(3)
        if t3.status == "locked" and LOCK_SHIFT_ADJUST["tp3"] is not None:
            if abs(new_cci - (t3.locked_cci or 0.0)) > LOCK_SHIFT_ADJUST["tp3"]:
                t3.level = self._project_level(
                    price, cyc.direction, res["confidence"], res["atr"], t3.minutes
                )
                t3.direction = cyc.direction
                t3.locked_at = now
                t3.locked_cci = new_cci

        cyc.confidence = res["confidence"]
        cyc.cci = new_cci
        cyc.drhe = res["drhe"]
        cyc.issued = True
        cyc.refreshed_at = now
        # The badge is re-derived from the number it sits next to — it used to
        # be skipped whenever a cycle stayed open, so a card kept the badge
        # from its FIRST analysis forever ("ISSUED" at conf 0.009).
        #
        # NOTE: the trend gate is deliberately NOT fed here. A GRC repeats the
        # SAME price for an open window, and its ring only holds three
        # samples, so observing per GRC filled it with [p, p, p] — the trend
        # became 0 on every cell within minutes and the gate silently stopped
        # withholding anything (caught on the live board: 16/16 cells
        # "trend 0"). The gate's sampled series is one entry per SETTLED
        # window (see _settle_and_lock) plus the warm replay, and nothing else.
        cyc.gate_ok, cyc.verdict, cyc.issue_note = public_verdict(
            symbol, tf, int(cyc.direction or 0), cyc.confidence, cyc.tier,
            res.get("issue_note"))
        cyc.trend_gate = _trend_evidence(symbol, tf, int(cyc.direction or 0))
        # The chip and the badge are compared on EVERY card write, not only
        # inside ANALYSE. This is the path a GRC takes, and it is the one
        # that produced the screenshot: a ▲ BULLISH* headline beside a
        # 📉 impulse bear chip, with no disagreement banner in sight.
        cyc.market_regime = self.current_market_regime(symbol)
        if ((cyc.market_regime or {}).get("state")
                == "MEAN_REVERTING_RANGE"):
            cyc.execution_eligible = False
        cyc.regime_conflict = self.regime_conflict(
            symbol, int(cyc.direction or 0))
        if cyc.regime_conflict:
            cyc.execution_eligible = False
        self._apply_risk(symbol, tf, cyc, res)
        self._save_cycle_lock_state(cyc)

