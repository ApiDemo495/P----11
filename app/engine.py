"""PredictionEngine — orchestrates the entire application.

Responsibilities
  * Initial Analysis Phase (max 4 min countdown, early lock on convergence,
    warning flag on expiry)
  * GRC orchestration: full recalculation of every formula, brain state,
    emotion calculation, news impact, weightage and prediction across all
    all configured timeframes and assets, exactly at :00 :04 ... :56
  * Prediction lock rules (sequential Tp1->Tp2->Tp3, stable Tp4, lock
    strengths 0.3 / 0.5, Extreme Override conditions)
  * Sub-target hit detection (event-driven locks between GRCs), countdown
    rollovers, manual override
  * SL Hit Protocol: Full Recalculation Event with SAFE / CLOSE branches
  * TP/SL placement through Formula 28/29 call sites
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from .config import (
    TWO_TO_ONE_LANE,  # noqa: F401 (mirror-injected into engine_* satellites)
    )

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
from .formulas._helpers import mean as _mean
from .formulas.f01_f10 import abs_changes as _abs_changes  # noqa: F401 (mirror-injected)
from .historydb import HistoryDB, empty_record  # noqa: F401 (mirror-injected into engine_* satellites)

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


from .engine_core import EngineCoreMixin
from .engine_cycle import EngineCycleMixin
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
from .engine_locks import EngineLocksMixin
from .engine_settle import EngineSettleMixin
from .engine_shared import _calibration_delta as _calibration_delta


class PredictionEngine(
    EngineCoreMixin,
    EngineCycleMixin,
    EngineLocksMixin,
    EngineSettleMixin,
):
    """Unified PredictionEngine composed from 4 focused mixins."""


# ── Part-1 modularisation: re-attach extracted methods ────────────
# Extracted modules never import this module at their top (that would
# cycle); after the class and every module-level helper exist, mirror
# this module's globals into each extracted module (late binding) and
# attach its methods onto PredictionEngine.
from . import engine_analyse as _ea
from . import engine_continuous as _ec
from . import engine_features as _ef
from . import engine_serialize as _es
from . import engine_tiers as _et

_ENGINE_MIRROR = {k: v for k, v in globals().items()
                  if not k.startswith("__")}
_EA_METHODS = ("_start_queued_analyse", "_emit_stage", "_run_analyse",
               "_journal_analyse", "_analyse_body", "_analyse_ai_review",
               "_parse_ai_review", "start_analyse",
               "_stage8_compose", "_stage8_local_bg")
_EF_METHODS = ("build_ctx", "_attach_flow", "_atr", "_build_market",
               "_thing2", "_spillover_for", "_apply_brain4")
_ET_METHODS = ("_tier_for", "_direction_ladder", "_mass_for_against",
               "_tier_ctx", "_tier_win_record", "_tier_gate",
               "_tier_confluence", "_tier_align_topdec", "_tier_forecast")
_ES_METHODS = ("ops_status", "degrade_status", "formula_traces_payload",
               "_flat_payload", "formula_history", "brain_wiring",
               "brain_geometry", "brain_activations", "_weight_profile",
               "_dc_display", "prob_audit_summary", "thought_stats",
               "cognitive")
_EC_METHODS = ("_record_learning", "learn_from_prediction_lock",
               "note_settlement", "_reentry_after_settle",
               "settle_prediction_locks", "_committee_contribution",
               "_hold_tick", "hold_cells_block", "live_matrix_block")
for _mod in (_ef, _et, _ea, _es, _ec):
    _mod.__dict__.update(_ENGINE_MIRROR)
for _mod, _names in ((_ef, _EF_METHODS), (_et, _ET_METHODS),
                     (_ea, _EA_METHODS), (_es, _ES_METHODS),
                     (_ec, _EC_METHODS)):
    for _n in _names:
        setattr(PredictionEngine, _n, getattr(_mod, _n))

# ── LockSnapshot ≡ analyse-lock identity (Phase-3 "ONE snapshot") ─────
# The card's LockSnapshot and the four WHY views must print the SAME
# (lock_id, side, entry, tp, sl, ratio). The views read the newest
# journal row via _explain_lock_overlay ("levels as sealed" whatever the
# row's status); before this hook the card snapshot was built from the
# press's own levels and locked_call.lock_id (always None), so a re-press
# inside an already-locked window showed a second, unsealed pair beside
# the panels' sealed one. Reconcile the snapshot at the single "final"
# stage choke point — after every seal/re-seal path has run — from the
# SAME overlay the panels read. A refused seal with no journal row keeps
# the call's own snapshot (the panels then label it "periodic preview").
_emit_stage_locked = PredictionEngine._emit_stage


async def _emit_stage_snap(self, job: dict, stage: str, status: str,
                           t0: float, t1: float, summary: str,
                           data: dict | None = None) -> None:
    if stage == "final" and isinstance(data, dict) \
            and data.get("lock_snapshot") is not None:
        try:
            _ov = self._explain_lock_overlay(str(job.get("symbol") or ""),
                                             str(job.get("tf")
                                                 or job.get("timeframe") or ""))
            if _ov.get("source") == "analyse lock" and _ov.get("entry"):
                from .lock_snapshot import LockSnapshot as _LSnapR
                _snap_r = _LSnapR.build(
                    lock_id=_ov.get("lock_id"), side=_ov.get("signal"),
                    entry=_ov.get("entry"), tp=_ov.get("tp"),
                    sl=_ov.get("sl"))
                if _snap_r is not None:
                    _prev = data.get("lock_snapshot") or {}
                    data["lock_snapshot"] = _snap_r.to_dict(
                        spot=_prev.get("spot"))
        except Exception:
            log.exception("lock snapshot reconcile failed for %s",
                          job.get("symbol"))
    await _emit_stage_locked(self, job, stage, status, t0, t1, summary, data)

PredictionEngine._emit_stage = _emit_stage_snap
# class-body constants that sat inside an extracted range (they were
# dedented into the module — put them back on the class)
PredictionEngine.ANALYSE_STAGES = _et.ANALYSE_STAGES
del _mod, _n, _names
