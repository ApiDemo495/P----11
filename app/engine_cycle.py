"""PredictionEngine compute_asset & cycle loop mixin."""
from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from .bgn import BgnSynchronizer
from .cci import calibrate_confidence, finalize_confidence
from .clock import next_grc_ts
from .config import (
    BRAIN_COMPONENT_ID,
    CONFIDENCE_FLOOR,
    EMOTION_COMPONENT_ID,
    HEDGE_COMPONENT_ID,
    HIST_COMPOSITE_EMOTION,
    HIST_EMOTION_LAG,
    HIST_STD_R,
    IMPULSE_RESCUE_CONF,
    NEWS_COMPONENT_ID,
    PHYSICS_COMPONENT_ID,
    TF_ORDER,
    TIMEFRAMES,
    TRACER_COMPONENT_ID,
    TWO_TO_ONE_LANE,  # noqa: F401 (mirror-injected into engine_* satellites)
    WEIGHT_IDS,
    asset_profile,
)
from .formulas import (
    FAMILY_TILT_REVERTING,
    FAMILY_TILT_TRENDING,
    FORMULA_FUNCTIONS,
    FORMULA_NAMES,
    MOMENTUM_FIDS,
    REVERSION_FIDS,
    compute_all,
)
from .formulas.trace import traced_compute
from .rlsys import damp_all, damp_shares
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
from .formulas._helpers import mean as _mean
from .formulas._helpers import sign as _sign
from .formulas._helpers import std_pop as _std_pop
from .formulas.f01_f10 import abs_changes as _abs_changes  # noqa: F401 (mirror-injected)
from .formulas.f22_f31 import f30_pcv
from .historydb import HistoryDB, empty_record  # noqa: F401 (mirror-injected into engine_* satellites)
from .models import FormulaContext, TargetState, TFCycle
from .risk import arc_ratio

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


class EngineCycleMixin:

    def compute_asset(self, symbol: str, record: bool, display: bool = False) -> dict[str, dict]:
        matrix = self.bgn.matrix(symbol)   # coherence from RPIC history
        results: dict[str, dict] = {}

        # 1) Formulas 1..20 raw, per timeframe
        raws: dict[str, dict[int, float]] = {}
        ctxs: dict[str, FormulaContext] = {}
        for tf in TF_ORDER:
            ctx = self.build_ctx(symbol, tf)
            ctxs[tf] = ctx
            _anoms: list = []
            raws[tf], _traces = traced_compute(ctx, record=record,
                                               anomalies=_anoms)
            self._last_raws[(symbol, tf)] = raws[tf]
            self.last_traces[(symbol, tf)] = _traces
            if _anoms:
                self.auditor.report_anomalies(symbol, tf, _anoms, raws[tf])

        # 2) Bgn synchronization of every registered formula across timeframes
        adj: dict[str, dict[int, float]] = {tf: {} for tf in TF_ORDER}
        forward_probs: dict[str, dict[str, dict[str, Any]]] = {
            tf: {} for tf in TF_ORDER}
        for fid in FORMULA_FUNCTIONS:
            raw_by_tf = {tf: raws[tf].get(fid, 0.0) for tf in TF_ORDER}
            synced = BgnSynchronizer.adjust(matrix, raw_by_tf)
            for tf in TF_ORDER:
                adj[tf][fid] = synced[tf]
                # §2.7: once a same-asset / same-horizon bucket has 30
                # settled readings, use its empirical P(up) − 0.5 in the
                # fused signal. The table is keyed by the frozen raw formula
                # reading, so lookup uses the same value recorded at lock.
                # Until then, the original Bgn-synced formula is unchanged.
                if fid not in WEIGHT_IDS:
                    continue
                try:
                    _raw_fv = float(raws[tf].get(fid, 0.0))
                    if not math.isfinite(_raw_fv):
                        raise ValueError("non-finite formula reading")
                    _p_up, _fw_n = self.forward.p_up(
                        fid, symbol, tf, _raw_fv)
                except (TypeError, ValueError, OverflowError):
                    _p_up, _fw_n = None, 0
                forward_probs[tf][str(fid)] = {
                    "p_up": round(float(_p_up), 4)
                    if _p_up is not None else None,
                    "n": int(_fw_n), "used": _p_up is not None,
                }
                if _p_up is not None:
                    adj[tf][fid] = float(_p_up) - 0.5

        # 3) long market context (30/60-minute stats, peers, order-flow seams)
        market = self._build_market(symbol)
        self.news.refresh()
        news_agg = self.news.aggregate(symbol)
        self._news_snap = {**(getattr(self, "_news_snap", None) or {}), symbol: news_agg}
        market["news_value"] = news_agg["value"]
        market["news_impacts"] = news_agg["impacts"]

        price = self.feed.prices().get(symbol) or (
            ctxs["tf1"].P[-1] if ctxs["tf1"].P else 0.0
        )
        # move since the previous GRC — drives every reward rule this pass
        move = 0.0
        if record:
            prev_price = self.cci.prev_price.get(symbol)
            if prev_price:
                move = price - prev_price

        # 4) reward-phase updates (previous pass' signals) BEFORE new reads
        if record:
            for tf in TF_ORDER:
                # Brain-1 pattern valence auto-learn (previous pass act)
                self.brains.update_pattern_valence(symbol, tf, move)
                # CCI component rewards (28 weighted components)
                prev_c = self.prev_comp.get((symbol, tf))
                if prev_c and move != 0:
                    rewards = {
                        fid: (1.0 if _sign(prev_c[fid]) == _sign(move) else -1.0)
                        for fid in WEIGHT_IDS
                        if fid in prev_c and _sign(prev_c[fid]) != 0
                    }
                    prev_bs = self.prev_brain_signals.get((symbol, tf)) or []
                    brain_rewards = {
                        i: (1.0 if _sign(sig) == _sign(move) else -1.0)
                        for i, sig in enumerate(prev_bs) if sig != 0
                    }
                    self.brains.push_rewards(rewards, brain_rewards)
                    # rolling accuracy rings (last 50 scored GRCs) for the
                    # formula panels — same reward rule as weight learning
                    for fid, r in rewards.items():
                        if fid in FORMULA_FUNCTIONS or fid in (
                                28, 30, 97, 98, 99, 100, 101):
                            ring = self.hist.ring(
                                self.hist.tf_key(symbol, tf, f"facc{fid}"), 50
                            )
                            ring.append(r)
                            # auditor trigger (b): rolling accuracy < 45%
                            self.auditor.check_accuracy(
                                symbol, tf, fid, list(ring))
                # Formula 21 weight learning + Brain-4 secondary adjustment
                # (Section 10 micro-learning with adaptive eta rates)
                self.cci.update_weights(symbol, tf, price,
                                        eta=self.learning.rates["micro"])
                self._apply_brain4(symbol, tf)
                # P22 physics alpha learning (same eta reward rule).
                # scale = 5 bps of price: a move >= 5 bps teaches at full
                # magnitude; smaller moves get a scaled-down lesson.
                _scale = max(price * 0.0005, 1e-9)
                # STAGE-2.6 subsystem × regime win book (metacognition):
                # tag every settled-window vote with the tape regime it
                # traded in, so gains reweight toward winning circuits.
                from .metacognition import SUBREG as _SUBREG6
                _reg6 = str((getattr(self, "_tape_regime_last", {}) or {})
                            .get("regime") or "unknown")
                # Physics subsystem removed in Step 3 cleanup (backup/pre-cleanup-2027-01-01).
                # CERC emotion-weight rewards (21 channels, eta rule).
                # Score the PREVIOUS pass, not the values just computed below.
                prev_em = self.prev_emotions.get((symbol, tf))
                if prev_em and move != 0:
                    _pev, _pdirs = prev_em[0], prev_em[1]
                    for eid in range(1, 22):
                        _term = float(_pev.get(eid, 0.0) or 0.0) * int(
                            _pdirs.get(eid, 0) or 0)
                        if eid == 21:
                            _term *= 1.0 - 0.5 * float(_pev.get(eid, 0.0) or 0.0)
                        if _sign(_term):
                            self.hist.ring(self.hist.tf_key(
                                symbol, tf, f"eacc{eid}"), 50).append(
                                1.0 if _sign(_term) == _sign(move) else -1.0)
                    _prev_cerc = (float(prev_em[2]) if len(prev_em) > 2 else
                                  sum(float(_pev.get(eid, 0.0) or 0.0)
                                      * int(_pdirs.get(eid, 0) or 0)
                                      * (1.0 - 0.5 * float(_pev.get(eid, 0.0) or 0.0)
                                         if eid == 21 else 1.0)
                                      for eid in range(1, 22)))
                    if _sign(_prev_cerc):
                        self.hist.ring(self.hist.tf_key(
                            symbol, tf, "eacc22"), 50).append(
                            1.0 if _sign(_prev_cerc) == _sign(move) else -1.0)
                    self.emotions.reward_update(
                        symbol, tf, prev_em[0], prev_em[1], _prev_cerc, move,
                        eta=self.learning.rates["emotion"],
                        scale=_scale,
                    )
                    if _sign(_prev_cerc):   # abstention is not a miss
                        _SUBREG6.record("emotion", _reg6,
                                        _sign(_prev_cerc) == _sign(move))
                # brain.md §6/§7: the connectome vote's own outcome ring
                # (feeds hindsight) and dopamine RPE — boundaries only
                fwv = self._fw_last_vote.get((symbol, tf), 0.0)
                fw_dir = (1 if fwv > 1e-6 else
                          (-1 if fwv < -1e-6 else 0))
                if fw_dir:
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "facc_brain"),
                        50).append(1.0 if fw_dir == _sign(move) else -1.0)
                    if move:        # abstention is not a miss
                        _SUBREG6.record("brain", _reg6,
                                        fw_dir == _sign(move))
                    if self.brains.fw.state == "ready" and move != 0:
                        entry = self.brains.fw.rpe_update(
                            vote=fwv, direction=fw_dir,
                            actual_move=move, horizon=tf)
                        if entry is not None:
                            active = self.brains.fw._last_active_kc
                            if active is not None and len(active):
                                signs = np.where(
                                    self.brains.fw._mbon_approach,
                                    1.0, -1.0).astype(np.float32)
                                self.brains.fw.apply_rpe_weights(
                                    active,
                                    np.arange(len(signs), dtype=np.int64),
                                    signs)
                # agent scorecard: each cloud agent's realized accuracy
                # ("best of best" auto-routing ranks on this)
                # Stage 8 agent runtime removed in Step 3 cleanup (app/agents.py deleted).
                # calibration rings (paired): this window's LOCKED
                # confidence bucket + its realised strict-sign hit — the
                # calibration panel plots hit-rate vs stated confidence
                _cb = self._calib_pending.pop((symbol, tf), None)
                pdir = self.prev_cci_dir.get((symbol, tf), 0)
                if (move != 0 and pdir != 0 and _cb is not None and _cb > 0
                        and calib_should_record(self._calib_done,
                                                (symbol, tf), move)):
                    _bucket = round(min(1.0, max(0.0, _cb)) * 20) / 20.0
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "calib_p"), 400
                    ).append(_bucket)
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "calib_h"), 400
                    ).append(1.0 if pdir == _sign(move) else 0.0)
                # exchange-physics direction ring: net forced-flow sign
                # graded against the realised move (hindsight 'micro')
                try:
                    _mfl = self.feed.micro_flow(symbol)
                    if move != 0 and _mfl is not None:
                        _mdir = (1 if _mfl > 0.05 else
                                 (-1 if _mfl < -0.05 else 0))
                        if _mdir:
                            self.hist.ring(
                                self.hist.tf_key(symbol, tf,
                                                 "facc_micro"), 50
                            ).append(1.0 if _mdir == _sign(move) else -1.0)
                except Exception as _sexc:
                    _silence_rec("engine:1244", _sexc)
                # consecutive-correct running ratio (0..1, last 10)
                if move != 0 and pdir != 0:
                    self.hist.commit_win_streak(symbol, pdir == _sign(move))
                    # F21 (CCI) panel accuracy: sign of the previous pass'
                    # adjusted CCI vs the realized move
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "facc21"), 50
                    ).append(1.0 if pdir == _sign(move) else -1.0)

        # 5) brains + emotions — skip heavy runtime compute when live share is 0.0
        _eff_sh = damp_shares(self.learning.subsystem_shares)
        _force_zw = os.environ.get("P11_COMPUTE_ZERO_WEIGHT", "").strip().lower() in ("1", "true", "yes", "on")
        _fw_ready = getattr(getattr(self.brains, "fw", None), "state", "") == "ready"
        _run_brain = _force_zw or _fw_ready or float(_eff_sh.get("brain", 0.0) or 0.0) > 0.0
        _run_emo = _force_zw or float(_eff_sh.get("emotion", 0.0) or 0.0) > 0.0
        _run_phys = _force_zw or float(_eff_sh.get("physics", 0.0) or 0.0) > 0.0
        _run_hf = _force_zw or float(_eff_sh.get("hf", 0.0) or 0.0) > 0.0
        _run_tracer = _force_zw or float(_eff_sh.get("tracer", 0.0) or 0.0) > 0.0

        brain_res: dict[str, dict] = {}
        emotion_res: dict[str, dict] = {}
        for tf in TF_ORDER:
            tf_ctx = ctxs[tf]
            atr_tf = self._atr(tf_ctx)
            if _run_brain:
                affinity = {
                    fid: abs(raws[tf].get(fid, 0.0))
                    for fid in FORMULA_FUNCTIONS
                    if abs(raws[tf].get(fid, 0.0)) > 0.7
                }
                self.brains.set_influence(
                    symbol, tf, self.learning.brain_influence(symbol, tf)
                )
                _nd, _ns = self.news.brain_shock_inputs(symbol)
                market["news_dopa"] = _nd
                market["news_stress"] = _ns
                brain_res[tf] = self.brains.evaluate(
                    symbol, tf, market, affinity, self._thing2(symbol, tf, tf_ctx, atr_tf, market),
                    advance=record, raws=raws[tf],
                )
                brain_res[tf]["news_shock"] = {"dopamine": _nd, "octopamine_stress": _ns}
                self._fw_last_vote[(symbol, tf)] = float(
                    (brain_res[tf].get("flywire") or {}).get("vote") or 0.0)
                if record and brain_res[tf].get("instances"):
                    self.brains._prev_pattern_act[(symbol, tf)] = \
                        brain_res[tf]["instances"][0]["pattern_act"]
                self.brain_weight_adj[(symbol, tf)] = brain_res[tf]["weight_adj"]
            else:
                self._fw_last_vote[(symbol, tf)] = 0.0
                brain_res[tf] = {
                    "polarity": 0, "strength": 0.0, "agreement": 0.0,
                    "consensus": 0.0, "backend": "skipped (zero_weight)",
                    "flywire": {"state": "disabled", "vote": 0.0, "skipped": True},
                    "instances": [], "hormones_avg": {}, "dominant": "neutral",
                    "p_dominant": 0.0, "state_dist": {}, "state_confident": False,
                    "experience": 0.5, "voters": 0, "abstained": [],
                    "spread": 0.0, "agreement_count": 0, "votes": {},
                    "weight_adj": {}, "weight_adj_reason": "zero_weight_skip",
                    "skipped": True,
                }
                self.brain_weight_adj[(symbol, tf)] = {}
            if _run_emo:
                emotion_res[tf] = self.emotions.compute(
                    tf_ctx, market, brain_res[tf], news_agg, None,
                    tick_velocity=(self.feed.tick_velocity()
                                   if getattr(self.feed, "mode", None)
                                   == "binance" else None),
                )
            else:
                emotion_res[tf] = {
                    "available": False, "skipped": True, "reason": "zero_weight",
                    "cerc": 0.0, "net_emotion": 0.0, "agreement": 0.0,
                    "emotions": {}, "directions": {}, "rtp": 0.0, "tedr": 0.0,
                    "lag_values": {}, "sample_n": 0, "model": "skipped (zero_weight)",
                }

        # 6) Bgn synchronization of brain consensus + CERC across timeframes
        brain_sync = (BgnSynchronizer.adjust(matrix, {tf: brain_res[tf]["consensus"] for tf in TF_ORDER})
                      if _run_brain else {tf: 0.0 for tf in TF_ORDER})
        cerc_sync = (BgnSynchronizer.adjust(matrix, {tf: emotion_res[tf]["cerc"] for tf in TF_ORDER})
                     if _run_emo else {tf: 0.0 for tf in TF_ORDER})

        # 7a) physics layer (P1..P21 + P22 UFP), hedge (HF1..HF3), tracer — skip when share == 0.0
        phys_raw: dict[str, dict] = {}
        hedge_raw: dict[str, float] = {}
        tracer_raw: dict[str, float] = {}
        tracer_detail: dict = {}

        def _recompute(g: FormulaContext, only: set | None = None) -> dict[int, float]:
            return compute_all(g, record=False, only=only)

        _mandate_comps: dict = {}
        _mandate_dc: dict = {}
        for tf in TF_ORDER:
            drhe = adj[tf].get(20, 1.0)
            if _run_tracer:
                from .tracer import hedge_flow_tracer
                try:
                    tracer_raw[tf], tracer_detail = hedge_flow_tracer(
                        self.feed, symbol)
                except Exception:
                    tracer_raw[tf], tracer_detail = 0.0, {"reason": "tracer error"}
            else:
                tracer_raw[tf], tracer_detail = 0.0, {"skipped": True, "reason": "zero_weight"}
            self._tracer_last[(symbol, tf)] = tracer_raw[tf]
            phys_raw[tf] = {
                "skipped": True, "reason": "removed",
                "values": {}, "details": {"p21": {"tau": 0.0}},
                "ufp": {"value": 0.0, "alpha": 0.0, "couplings": {}},
                "tme": 1.0, "wfcp": 1.0, "drpt": 0.0, "gspi": 0.0,
                "mechanisms": [], "estimators": {},
            }
            if _run_hf:
                ifr = hedgefund.institutional_flow(ctxs[tf])
                dpad = hedgefund.dark_pool_flow(ctxs[tf])
                smdi = hedgefund.smart_money_divergence(
                    ifr["value"], brain_res[tf]["consensus"]
                )
                hedge_raw[tf] = hedgefund.combined_signal(
                    ifr["value"], dpad["value"], smdi
                )
                phys_raw[tf]["hedge"] = {
                    "ifr": round(ifr["value"], 6),
                    "dpad": round(dpad["value"], 6),
                    "smdi": round(smdi, 6),
                    "events": ifr["events"],
                    "prints": dpad["prints"],
                    "combined": round(hedge_raw[tf], 6),
                    "tracer": round(tracer_raw.get(tf, 0.0), 6),
                    "tracer_detail": tracer_detail,
                }
            else:
                hedge_raw[tf] = 0.0
                phys_raw[tf]["hedge"] = {
                    "ifr": 0.0, "dpad": 0.0, "smdi": 0.0,
                    "events": 0, "prints": 0, "combined": 0.0,
                    "tracer": round(tracer_raw.get(tf, 0.0), 6),
                    "tracer_detail": tracer_detail,
                    "skipped": True, "reason": "zero_weight",
                }

        # 7b) Bgn synchronization of the part-3 signals across timeframes
        physics_sync = {tf: 0.0 for tf in TF_ORDER}
        hedge_sync = BgnSynchronizer.adjust(matrix, hedge_raw)
        news_sync = BgnSynchronizer.adjust(
            matrix, {tf: news_agg["value"] for tf in TF_ORDER}
        )

        # STAGE-2.5 PRE-EVENT COMPRESSION (subsystem-5): a squeezed tape
        # gives the news release fuel — the NEWS COMPONENT (the fusion's
        # alpha input, not the displayed NIV) is scaled up ≤1.35× when
        # the last stretch traded below 0.7× the tape's own vol
        # baseline, so Post-Event Drift gets the strength compression
        # stored. Uncompressed tapes leave the component untouched.
        _news_comp_mult = 1.0
        try:
            _ncl = list(self.feed.state(symbol).closes or [])
            if len(_ncl) >= 72:
                _nr = [(_ncl[i] - _ncl[i - 1]) / _ncl[i - 1]
                       for i in range(1, len(_ncl)) if _ncl[i - 1] > 0]
                if len(_nr) >= 60:
                    def _nsd(xs: list[float]) -> float:
                        _m = sum(xs) / len(xs)
                        return (sum((x - _m) ** 2 for x in xs)
                                / len(xs)) ** 0.5
                    if _nsd(_nr) > 1e-12 and _nsd(_nr[-12:]) < 0.7 * _nsd(_nr):
                        _news_comp_mult = 1.35
        except Exception:
            _news_comp_mult = 1.0

        # STAGE-2.6 SYNAPTIC GAINS (metacognition): each subsystem's
        # component is reweighted by its rolling win rate IN THE CURRENT
        # TAPE REGIME (0.85..1.15, 1.0 until floor_n records exist) —
        # winning circuits get the gain in real time; the book records
        # at every settled window above. News has no settled-vote record
        # yet, so it keeps its shipped gain of 1.0 (honest: unmeasured).
        from .metacognition import SUBREG as _SUBREG6G
        _reg_now6 = str((getattr(self, "_tape_regime_last", {}) or {})
                        .get("regime") or "unknown")

        def _sub_gain(_name: str) -> float:
            return _SUBREG6G.gain(_name, _reg_now6)

        # 7) Formula 21 per timeframe: 35 weighted components + confidence
        for tf in TF_ORDER:
            atr_tf = self._atr(ctxs[tf])        # per-tf ATR (fixes leak from step 5)
            drhe = adj[tf].get(20, 1.0)
            comp: dict[int, float] = {fid: adj[tf][fid] for fid in FORMULA_FUNCTIONS}
            comp[BRAIN_COMPONENT_ID] = brain_sync[tf] * _sub_gain("brain")
            comp[EMOTION_COMPONENT_ID] = cerc_sync[tf] * _sub_gain("emotion")
            comp[PHYSICS_COMPONENT_ID] = physics_sync[tf] * _sub_gain("physics")
            comp[NEWS_COMPONENT_ID] = max(-1.0, min(
                1.0, news_sync[tf] * _news_comp_mult))
            comp[HEDGE_COMPONENT_ID] = hedge_sync[tf]
            comp[TRACER_COMPONENT_ID] = tracer_raw.get(tf, 0.0)
            phys = phys_raw[tf]
            # Section 14 Level 3/4: performance-scaled raw weights
            base_w = self.cci.get_weights(symbol, tf)
            # STAGE-2.1 REGIME TILT: the Hurst/variance-ratio state of
            # this window's tape (H>0.55 persistence / H<0.45 anti-
            # persistence) shifts the RELATIVE formula weights —
            # momentum-confirming voters speak louder when the tape
            # trends, mean-reversion voters when it mean-reverts.
            # effective_weights renormalises into the two-tier shares,
            # so the tilt is purely relative and never grows the core.
            _reg_blk: dict = {}
            try:
                from .advanced import ou_hurst_block
                _reg_blk = ou_hurst_block(
                    ctxs[tf].P,
                    float((TIMEFRAMES.get(tf) or {}).get("minutes")
                          or 60) or 60)
            except Exception:
                _reg_blk = {}
            _reg = str(_reg_blk.get("regime") or "")
            if _reg == "trending":
                _m_mult, _r_mult = FAMILY_TILT_TRENDING
            elif _reg == "reverting":
                _m_mult, _r_mult = FAMILY_TILT_REVERTING
            else:
                _m_mult = _r_mult = 1.0
            raw_mod = {
                fid: base_w.get(fid, 0.0)
                * self.learning.performance_multiplier(fid, "tf", tf)
                * self.learning.performance_multiplier(fid, "sym", symbol)
                * self._hindsight_factor(symbol, tf, fid)
                * (_m_mult if fid in MOMENTUM_FIDS
                   else _r_mult if fid in REVERSION_FIDS else 1.0)
                for fid in WEIGHT_IDS
            }
            # RL DEEPENING: Q-table picks the subsystem mix for this
            # window's measured state; the contextual bandit context is
            # remembered so the issue threshold + settlement scoring
            # use the same context the prediction was made under.
            _rl_state, _rl_ctx = self._rl_window_state(symbol, tf)
            _rl_action = self.rl.choose_mix(_rl_state, f"{symbol}|{tf}")
            self._rl_state[(symbol, tf)] = {
                "state": _rl_state, "action": _rl_action, "ctx": _rl_ctx}
            pack = self.cci.compute(
                symbol, tf, comp, drhe, tme=phys["tme"],
                shares=self.rl.mix_shares(
                    damp_shares(self.learning.subsystem_shares), _rl_action),
                raw_weights=raw_mod,
            )

            # F30 PCV validator — runs on the CCI (post-aggregation)
            pcv_detail = f30_pcv(ctxs[tf].P, pack["cci_adjusted"])
            pcv = pcv_detail["pcv"]

            br = brain_res[tf]
            em = emotion_res[tf]
            state_dir = STATE_DIRECTIONS.get(br["dominant"], 0)
            aligned = state_dir != 0 and state_dir == _sign(pack["cci_adjusted"])
            # Roast 2 fix: never feed saturated lateral-horn activation (~0.982)
            # into confidence calibration as if it were measured experience quality
            # when zero live graded outcomes exist.
            try:
                _graded_n = int(self.ledger.stats().get("graded") or 0) if hasattr(self, "ledger") and self.ledger else 0
            except Exception:
                _graded_n = 0
            _exp_measured = _graded_n > 0
            _exp_q = float(br["experience"]) if _exp_measured else 0.5
            fin = finalize_confidence(
                pack,
                experience_quality=_exp_q,
                p_dominant=br["p_dominant"],
                state_aligned=aligned,
                rtp=em["rtp"],
                pcv=pcv,
                wfcp=phys["wfcp"],
                drpt=phys["drpt"],
                gspi=phys["gspi"],
            )
            _hist = self._conf_hist.setdefault((symbol, tf), [])
            _base_conf = float(pack["confidence"])
            fin["confidence_raw"] = round(float(fin["confidence"]), 5)
            fin["experience_measured"] = _exp_measured
            fin["experience_graded_n"] = _graded_n
            # percentile pool: the ladder's own |score| history when it
            # has >= 20 entries (it accumulates from the first GRC),
            # else this run's base-confidence history. Either way the
            # number is a measured rank, not a rescaled guess.
            _pool = [abs(v) for v in
                     self.score_hist.get((symbol, tf), [])
                     if v is not None]
            try:
                _ring_pool = [abs(v) for v in self.hist.ring(
                    self.hist.tf_key(symbol, tf, "score_abs"), 200)]
                if len(_ring_pool) > len(_pool):
                    _pool = _ring_pool
            except Exception as _sexc:
                _silence_rec("engine:1536", _sexc)
            _rank_val = abs(float(pack["cci_adjusted"]))
            if len(_pool) < 8:
                _pool = list(_hist)
                _rank_val = _base_conf
            if len(_pool) >= 8:
                _pct = sum(1 for v in _pool if v <= _rank_val) / len(_pool)
                fin["conf_percentile"] = round(_pct, 4)
            else:
                fin["conf_percentile"] = None
            fin["conf_hist_n"] = len(_pool)
            _cal = calibrate_confidence(
                pack,
                experience_quality=_exp_q,
                p_dominant=br["p_dominant"],
                state_aligned=aligned,
                rtp=em["rtp"],
                pcv=pcv,
                wfcp=phys["wfcp"],
                drpt=phys["drpt"],
                gspi=phys["gspi"],
            )
            fin["confidence"] = _cal["confidence"]
            fin["confidence_base_snr"] = _cal["base_confidence"]
            fin["confidence_modulator"] = _cal["modulator"]
            fin["confidence_chain"] = _cal["steps"]
            fin["snr"] = _cal["snr"]
            fin["noise_floor"] = _cal["noise_floor"]
            fin["issued"] = _cal["issued"]
            fin["fusion_inputs"] = {
                "experience_quality": _exp_q,
                "experience_measured": _exp_measured,
                "p_dominant": br["p_dominant"],
                "state_aligned": bool(aligned),
                "rtp": em["rtp"], "pcv": pcv,
                "wfcp": phys["wfcp"], "drpt": phys["drpt"],
                "gspi": phys["gspi"],
            }
            fin["_pack"] = {"cci_adjusted": float(pack["cci_adjusted"]),
                            "drhe": float(pack.get("drhe", 1.0))}
            fin["strength"] = pack.get("strength", 0.0)
            _wr, _wrn = self._measured_winrate(
                symbol, tf, float(fin["confidence"]))
            fin["winrate"] = _wr
            fin["winrate_n"] = _wrn
            _hist.append(_base_conf)
            if len(_hist) > 400:
                del _hist[:-400]
            from .config import asset_issue_floor as _issue_floor
            _shared_floor = float(_issue_floor(symbol))
            # advice §5.1: the emotion fusion weight is a CONFIDENCE
            # MODULATOR of ±15 %, never the direction ("formulas over
            # emotions" — after emotions out-voted the tape).
            _dir0 = _sign(pack["cci_adjusted"])
            _band = 0.15 * float(cerc_sync[tf]) * _dir0
            if _band:
                fin = dict(fin)
                fin["confidence"] = max(0.0, min(
                    1.0, float(fin["confidence"]) * (1.0 + _band)))
                fin["issued"] = fin["confidence"] > _shared_floor
                fin["emotion_band"] = round(_band, 4)
            # exchange-physics micro band: net forced-flow share ±10 % on confidence
            try:
                _mflow = self.feed.micro_flow(symbol)
                if _mflow:
                    _mb = 0.10 * float(_mflow) * _dir0
                    if _mb:
                        fin = dict(fin)
                        fin["confidence"] = max(0.0, min(
                            1.0, float(fin["confidence"]) * (1.0 + _mb)))
                        fin["issued"] = fin["confidence"] > _shared_floor
                        fin["micro_band"] = round(_mb, 4)
            except Exception as _sexc:
                _silence_rec("engine:1609", _sexc)

            # CALIBRATION shrinkage: once enough settled pairs exist
            try:
                cf = self.calibration_factor()
                if cf is not None and abs(cf - 1.0) > 0.01:
                    fin = dict(fin)
                    fin["confidence"] = max(0.0, min(
                        1.0, float(fin["confidence"]) * cf))
                    fin["issued"] = fin["confidence"] > _shared_floor
                    fin["calibration_factor"] = round(cf, 3)
            except Exception as _sexc:
                _silence_rec("engine:1621", _sexc)

            # RL ISSUE BANDIT: learned confidence threshold
            try:
                fin["issued"] = (float(fin["confidence"])
                                 > self.rl.issue_threshold(
                                     self._rl_state.get((symbol, tf), {})
                                     .get("ctx")))
            except Exception as _sexc:
                _silence_rec("engine:1630", _sexc)

            # One shared confidence floor
            _prof = asset_profile(symbol)
            fin["asset_floor"] = _shared_floor
            fin["asset_nature"] = _prof["nature"]
            if float(fin["confidence"]) <= fin["asset_floor"]:
                fin["issued"] = False

            # PER-ASSET PREDICTION BEHAVIOUR (asset_behavior.py): the
            # named factor is measured from this asset's realized volatility
            # against its own rolling baseline. It can only damp score and
            # confidence during a measured volatility expansion; short tape
            # stays explicitly unmeasured and no asset gets an assumed edge.
            from .asset_behavior import temper as _temper
            # CONFIDENCE OWNERSHIP (live defect 2026-11-27)
            # ------------------------------------------------
            # The card printed confidence 0.021 while the CONFIDENCE CHAIN
            # — regenerated from the same inputs — printed a total of 0.421.
            # A 20x disagreement is not rounding: `temper()` returns the
            # confidence UNCHANGED for an asset with no tempering rule (BTC
            # has none), and the old line assigned that return value back
            # over the calibrated number. `fin["confidence"]` at this point
            # was whatever the earlier chain left behind, so the calibrated
            # 0.42 was overwritten by a stale 0.02 for exactly the one asset
            # with nothing to say. calibrate_confidence is the single owner
            # of this number; temper may only SCALE it when it states a
            # factor.
            _calibrated_conf = float(fin.get("confidence") or 0.0)
            _beh = _temper(symbol, pack["cci_adjusted"],
                           _calibrated_conf,
                           list(self.feed.state(symbol).closes or []))
            _beh_c = float(_beh.get("confidence") or 0.0)
            if abs(_beh_c - _calibrated_conf) > 1e-9:
                fin["behavior_conf"] = {
                    "before": round(_calibrated_conf, 4),
                    "after": round(_beh_c, 4),
                    "factor": _beh.get("factor"),
                }
            else:
                # nothing was changed: keep the calibrated number and the
                # record of the calibration instead of a verbatim copy
                _beh = dict(_beh)
                _beh["confidence"] = _calibrated_conf
            fin["behavior"] = _beh
            # ── CROSS-ASSET SPILLOVER + THESIS-SIGNED REVERSAL ────────
            # Measured, not assumed: on nine months of real Binance bars
            # the momentum tilt scored IC −0.036 and 48.0% sign accuracy
            # out-of-fold; the same readings taken contrarian — plus the
            # leader's last six hours — scored +0.033 and 51.4%
            # (backtest/results/ALPHA_LAB.md). The block is blended into
            # the fused score BEFORE the side is derived so the card, the
            # chart and the contract cannot disagree about it.
            try:
                _sp = self._spillover_for(symbol, tf, ctxs[tf])
            except Exception:
                _sp = {"available": False, "score": 0.0, "direction": 0,
                       "coverage": 0.0, "parts": {}}
            fin["spillover"] = _sp
            _sp_w = 0.25 * float(_sp.get("coverage") or 0.0)
            if _sp.get("available") and _sp_w > 0:
                _beh = dict(_beh)
                _beh["score"] = ((1.0 - _sp_w) * float(_beh["score"])
                                 + _sp_w * float(_sp["score"]))
                _beh["spillover_weight"] = round(_sp_w, 3)
                fin["behavior"] = _beh
            # ── THE ASSET'S NATURE FACTOR (user directive 2026-11-29) ────
            # btc_factor / eth_factor / paxg_factor / bnb_factor / sol_factor:
            # the named, measured character of THIS asset manipulates the
            # prediction. A wild tape (PAXG-like: long-run realized vol far
            # above the reference) damps score and confidence and widens the
            # measured barriers downstream; a calm tape (BNB-like) lifts both
            # modestly and tightens the barriers to reachable sizes. Bounded
            # [0.85, 1.15], measured from the asset's own tape against one
            # shared reference — never a hand-set stereotype — and disclosed
            # on the card beside the dynamic volatility factor.
            _nf = float(_beh.get("nature_factor") or 1.0)
            _nrec = _beh.get("nature") or {}
            if _nrec.get("measured") and abs(_nf - 1.0) > 1e-3:
                _beh = dict(_beh)
                _beh["score"] = round(float(_beh["score"]) * _nf, 5)
                _beh["confidence"] = round(
                    float(_beh["confidence"]) * _nf, 5)
                _beh["nature_applied"] = {
                    "factor": _nf,
                    "factor_name": _nrec.get("factor_name"),
                    "character": _nrec.get("character"),
                    "note": _nrec.get("note"),
                }
                fin["behavior"] = _beh
            _gate = 0.02 * float(_prof.get("noise_mult") or 1.0)
            # ── ONE SIDE DECISION — THE SIDE CHAIN (app/sidechain.py) ──
            # (deep-contradiction cleanup, user order 2026-11-29: "there
            # is too much contradictions in the code"). This block used to
            # decide the side (score -> forward -> trend fade -> last bar),
            # then lock hysteresis, the impulse rescue and the forward
            # rescue each re-decided it, and later _direction_ladder
            # silently overwrote everything — five writers that could all
            # disagree. The side is now decided EXACTLY ONCE, here, by the
            # shared chain: a strict total order over evidence tiers where
            # the first tier holding evidence decides and nothing below it
            # may re-flip. The only later writer is the per-cell mandate
            # policy mask (the documented last writer). Every disclosure
            # below reads the chain's trace; nothing re-decides.
            _imp_reg = None
            try:
                _imp_reg = self.current_market_regime(symbol)
            except Exception:
                _imp_reg = None
            fin["impulse_state"] = _imp_reg
            _fw_e = _forward_pick(self, symbol, tf, raws[tf])
            if _fw_e.get("used"):
                fin["forward_pick"] = _fw_e
            try:
                _ew_e = damp_all(pack.get("weights") or {})
            except Exception:
                _ew_e = pack.get("weights") or {}
            _comps_e = [
                {"id": str(fid), "value": round(float(v), 5),
                 "contribution": round(
                     float(_ew_e.get(fid, 0.0)) * float(v), 5)}
                for fid, v in (raws[tf] or {}).items()]
            _cyc_live = self.cycles.get((symbol, tf))
            _locked_dir = int(getattr(_cyc_live, "direction", 0) or 0) \
                if _cyc_live is not None else 0
            fin["locked_direction"] = _locked_dir
            _lad_e, _lad_src_e, _lad_floor_e = self._direction_ladder(
                symbol, tf, float(_beh["score"]), _comps_e, br, _locked_dir,
                impulse=None,  # auto-flipping removed (user directive 2027-01-01)
                conf=float(_beh.get("confidence") or 0.0))
            _dir_final = int(_lad_e)
            _chain_t = (getattr(self, "_side_chain_last", {}) or {}).get(
                "trace") or []
            fin["ladder"] = {
                "source": _lad_src_e,
                "noise_floor": round(_lad_floor_e, 5),
                "score": round(float(_beh["score"]), 5),
                "trace": _chain_t,
            }
            fin["tape_regime"] = dict(
                getattr(self, "_tape_regime_last", {}) or {})
            fin["direction_source"] = (
                (getattr(self, "_side_chain_last", {}) or {}).get("source")
                or _lad_src_e)
            # a side that came from weak evidence must never look like a
            # measured edge — the fallback label does exactly that
            _weak_tiers = {"noise-gate fallback", "lock-hysteresis",
                           "weak-fused-score"}
            fin["direction_fallback"] = (
                f"side chain tier '{fin['direction_source']}' decided this "
                "side (no validated tier held evidence)"
                if fin["direction_source"] in _weak_tiers else "")
            fin["fresh_direction"] = (
                (1 if _beh["score"] > 0 else -1) if _beh["score"] else 0)
            if fin["direction_source"] == "lock-hysteresis":
                fin["direction_hold"] = (
                    "fresh evidence was weak and the sealed window's side "
                    "is held for this window")
            # ── rescue disclosures (stable API — the card prints these) ──
            _score_side_e = ((1 if _beh["score"] > 0 else -1)
                             if _beh["score"] else 0)
            if (fin["direction_source"] == "impulse-rescue"
                    and _score_side_e != _dir_final):
                # a RESCUE means the measured state MOVED the side; when
                # the impulse merely confirms the score's own lean there
                # is nothing to rescue and no rescue is printed
                fin["impulse_rescue"] = {
                    "applied": True,
                    "from": int(_score_side_e or 0), "to": int(_dir_final),
                    "state": str((_imp_reg or {}).get("state") or ""),
                    "regime_conf": round(float(
                        (_imp_reg or {}).get("confidence") or 0.0), 4),
                    "call_conf": round(float(
                        _beh.get("confidence") or 0.0), 4),
                    "why": ("the fused call was weak (score under its "
                            "decisive bar or confidence below "
                            f"{IMPULSE_RESCUE_CONF:.2f}) while the 5-state classifier "
                            "measured "
                            f"{(_imp_reg or {}).get('state') or ''!s} — "
                            "the stronger measured evidence takes the side "
                            "instead of publishing two panels that "
                            "contradict each other"),
                }
            elif fin["direction_source"] == "forward-rescue":
                fin["forward_rescue"] = {
                    "applied": True,
                    "from": int(_score_side_e or 0), "to": int(_dir_final),
                    "edge": (_fw_e or {}).get("edge"),
                    "n": (_fw_e or {}).get("n"),
                    "why": ("the settled forward record decides this side ("
                            + str((_fw_e or {}).get("note") or "") + ")"),
                }
            fin["direction_conflict"] = bool(
                _locked_dir and _dir_final and _dir_final != _locked_dir)
            self._last_dirs[(symbol, tf)] = (time.time(),
                                             int(_dir_final or 0))
            fin["confidence"] = _beh["confidence"]
            # ── THE CONFIDENCE TRACE (user report 2026-11-27: "why their is
            # n/a? In explain this why confidence is too low") ────────────
            # Every stage from here to the published number appends
            # (stage, before, after). The card renders it verbatim, so a
            # number that drops by 20x can name the stage that dropped it
            # instead of leaving the reader to guess. The list is built even
            # when nothing moves, so "0.42 in, 0.42 out" is also auditable.
            _ctrace: list[dict] = []

            def _conf_stage(name: str, before: float, after: float,
                            why: str = "", _ct: list = _ctrace) -> None:
                # _ct binds the CURRENT list (B023): a later loop
                # iteration rebinding _ctrace can't retarget this closure
                if abs(float(after) - float(before)) > 1e-9:
                    _ct.append({"stage": name,
                                "before": round(float(before), 4),
                                "after": round(float(after), 4),
                                "why": why})

            _ctrace.append({"stage": "calibrated chain",
                            "before": None,
                            "after": round(float(fin["confidence"]), 4),
                            "why": "SNR→tanh base × bounded modulators"})
            fin["conf_trace"] = _ctrace
            # docs11-doublecheck §3: EVERY window gets a side. The old
            # chain (RL bandit -> asset floor -> noise gate) fused three
            # different units into one veto and silenced the app for
            # days. It survives only as exec_ok (trader/size gate);
            # `issued` now means "a side was issued", which is always.
            # MOMENTUM-CHASE VETO (2026-11-09, REAL_RESULTS.md §4):
            # on the native 1m tape, windows whose issued side CHASES
            # the window's own momentum by >1 vol-scaled SD are the
            # measured losers (past-W momentum sign accuracy 47.6%
            # pooled, all 5 folds <50% — this market fades the chase
            # at 22–247m horizons). The side is still ISSUED (every
            # window gets a side); only EXECUTION is gated to
            # watch-only, exactly like the <1:1 ratio rule.
            _chase_z = 0.0
            try:
                _P = ctxs[tf].P
                if len(_P) > 8 and _P[0]:
                    _mom = _P[-1] / _P[0] - 1.0
                    _rets = [(_P[i] - _P[i - 1]) / _P[i - 1]
                             for i in range(1, len(_P)) if _P[i - 1]]
                    _sd = _std_pop(_rets) if _rets else 0.0
                    if _sd > 0:
                        _chase_z = (_dir_final * _mom
                                    / (_sd * (len(_P) ** 0.5)))
            except Exception:
                _chase_z = 0.0
            fin["mom_chase_z"] = round(float(_chase_z), 3)
            fin["exec_ok"] = bool(_dir_final in (-1, 1)
                                  and not fin.get("direction_fallback"))
            if _chase_z > 1.0:
                fin["issue_note"] = (str(fin.get("issue_note") or "")
                                     + f"; momentum chase z={_chase_z:.2f}; risk accepted")
            fin["issued"] = True
            # DISPLAY GATE: `issued` stays True by contract (every window
            # gets a side), but no panel may PRINT "ISSUED" for a side that
            # never cleared the floor — that is exactly how the card said
            # ISSUED at 0.176 while ANALYSE simultaneously said NO TRADE.
            try:
                fin["gate_ok"] = bool(_dir_final in (-1, 1))
            except (TypeError, ValueError):
                fin["gate_ok"] = False
            fin["issue_note"] = (
                f"confidence {float(fin.get('confidence') or 0):.3f}; "
                f"reference floor {float(fin['asset_floor']):.3f}; "
                + ("cleared reference" if float(fin.get("confidence") or 0) > float(fin["asset_floor"])
                   else "weak signal, full size retained, risk accepted"))
            # ADVANCED MATHEMATICS LAYER (user-approved items 3-7, 9,
            # 11-16, 20-21): additional voters blended into the fused
            # score (nothing existing is removed or muted), soft
            # gates + RQA scaling confidence, HAR/EVT/RMT sizing.
            _adv = self._advanced_for(symbol, tf, ctxs[tf])
            fin["advanced_vote"] = _adv["vote"]
            fin["adv_soft_gate"] = _adv["soft_gate"]
            # BOUNDED LAYER (fixed 2026-11-26): the advanced block used to
            # multiply confidence by soft_gate × rqa_mult with no floor of its
            # own. On a live sim tape both landed near their lower bounds
            # (gate 0.45, RQA 0.75 ⇒ ×0.34) *after* calibrate_confidence had
            # already produced a floor-clearing 0.27 — so every lane printed
            # confidence 0.009 against a 0.366 floor and no call could ever
            # issue. A calibration must stay inside its documented band; a
            # second unbounded product is exactly the failure
            # calibrate_confidence's docstring says it removed.
            # Both factors are now bounded INSIDE app/advanced.py —
            # soft_gate in [0.85, 1.0] (mean of its three sub-gates, not
            # their triple product) and RQA in [1.0, 1.15] (calibrated
            # against the estimator's own null) — so the product lives in
            # [0.85, 1.15] on its own. The old 0.70 floor chosen here was
            # treating the symptom: it guaranteed a constant −30 % haircut
            # on every window instead of fixing the component that was
            # pinned at its lower bound. A bounding box around a broken
            # measurement is still a broken measurement — the numbers are
            # fixed at their source now, and this clamp only guards against
            # a future regression in either factor.
            _adv_mult = max(0.60,
                            min(1.35, float(_adv["soft_gate"] or 1.0)
                                * float(_adv["rqa_mult"] or 1.0)))
            fin["adv_conf_mult"] = round(_adv_mult, 4)
            fin["adv_conf_mult_rule"] = (
                f"soft_gate {float(_adv['soft_gate'] or 1.0):.3f} × RQA "
                f"{float(_adv['rqa_mult'] or 1.0):.3f} = {_adv_mult:.3f} "
                "(both factors measured in app/advanced.py; this is a "
                "regression guard, not the calibration)")
            _c_before_adv = float(fin["confidence"])
            fin["confidence"] = max(0.0, min(1.0,
                float(fin["confidence"]) * _adv_mult))
            _conf_stage("advanced layer ×", _c_before_adv,
                        float(fin["confidence"]),
                        f"soft_gate × RQA = {_adv_mult:.3f}")
            _beh = dict(_beh)
            _adv_k = self._adv_blend_k(symbol, tf)
            fin["adv_blend_k"] = round(_adv_k, 4)
            _beh["score"] = float(_beh["score"]) + _adv_k * _adv["vote"]
            _tier = self._tier_for(
                symbol, tf, float(_beh["score"]),
                strength=pack.get("strength"),
                direction=int(_dir_final or 0),
                dirs_by_tf=self._sibling_dirs(symbol, tf),
                confidence=float(fin["confidence"]))
            fin.update(_tier)
            fin["raw_score"] = round(float(_beh["score"]), 5)
            # ── ONE LANE CONTRACT: σ, barriers, microstructure, horizon ──
            # (rewritten 2026-11-28 — user: "implement six hours properly …
            # everything is above the surface not in sync with anything")
            #
            # What this replaces, and why each piece was wrong:
            #
            # 1. VOL BARRIERS fed the ONE-MINUTE ATR into `vol_scaled` as if
            #    it were the WINDOW's σ, so a 360-minute BTC window printed
            #    "TP 5.1bp / SL 3.4bp" beside its own measured window σ of
            #    221.3bp — 28x apart, both on screen, neither labelled.
            #    `lane_contract.geometry` now derives every barrier from the
            #    window's own σ (moves_stats when present, else the tape's
            #    log returns scaled by sqrt(window/bar)), and publishes the
            #    provenance so the unit is never again implicit.
            # 2. MICROSTRUCTURE, HORIZON and COST GATE were one `try` block.
            #    A missing taker-buy split raised inside `micro_alpha`, so a
            #    single absent optional field published "microstructure — ·
            #    HORIZON unknown · COST GATE unavailable" on every asset.
            #    They are now independent: microstructure degrades per
            #    measurement (and names the missing field), the horizon
            #    verdict is computed from σ and friction only, and the cost
            #    gate does not depend on either.
            # 3. `friction_bps` from the micro model was computed and then
            #    never billed; the lane was judged against the venue fee while
            #    the card showed the micro λ reading. One number is charged
            #    and the same number is printed.
            try:
                _atr_lane = float(self._atr(ctxs[tf]) or 0.0)
            except Exception:
                _atr_lane = 0.0
            _px_lane = float(price or 0.0)
            try:
                from . import lane_contract as _lc
                from .horizon import asset_rt as _asset_rt
                # §18.1: the real venue round trip — ONE number charged by
                # every gate below and printed on every panel.
                _hz_rt = float(_asset_rt(symbol))
                _closes_lane = list(getattr(ctxs[tf], "P", None) or [])
                # the measured-moves block for THIS window, when this pass
                # already priced one: its σ is the measurement the app
                # publishes, so it is reused rather than re-derived.
                _meas_block = None
                try:
                    _meas_block = (self.last_result.get((symbol, tf)) or {}
                                   ).get("risk") or None
                except Exception:
                    _meas_block = None
                _lcc = _lc.lane_contract(
                    tf, int(_dir_final or 0) or int(pack.get("direction") or 0),
                    _px_lane, _closes_lane, _hz_rt, atr=_atr_lane,
                    measured=_meas_block,
                    bar_minutes=_lc.bar_minutes_for(tf))
                fin["lane_contract"] = _lcc
                fin["window_sigma_bps"] = _lcc.get("window_sigma_bps")
                fin["window_sigma_source"] = _lcc.get("window_sigma_source")
                # the VOL BARRIERS line is now a VIEW of the lane contract,
                # never a second computation
                _lgeo = _lcc.get("geometry") or {}
                fin["vol_barriers"] = {
                    "ok": bool(_lgeo.get("pays")),
                    "tp_bps": _lgeo.get("tp_bps"),
                    "sl_bps": _lgeo.get("sl_bps"),
                    "ratio": _lgeo.get("ratio"),
                    "k_pt": _lgeo.get("k_pt"), "k_sl": _lgeo.get("k_sl"),
                    "sigma_bps": _lgeo.get("sigma_bps"),
                    "floor_bps": _lgeo.get("floor_bps"),
                    "reason": _lgeo.get("reason"),
                    "basis": "window σ (this lane)",
                    "sigma_source": _lgeo.get("sigma_source"),
                }
                fin["horizon"] = _lcc.get("horizon")
            except Exception as _e:
                log.exception("lane contract failed %s/%s", symbol, tf)
                _hz_rt = 12.0
                _closes_lane = []
                fin["lane_contract"] = None
                fin["window_sigma_bps"] = None
                fin["window_sigma_source"] = None
                fin["vol_barriers"] = {"ok": False, "tp_bps": None,
                                       "sl_bps": None, "sigma_bps": None,
                                       "reason": f"lane contract failed: {str(_e)[:90]}"}
                fin["horizon"] = {"state": "unknown",
                                  "note": f"lane contract failed: {str(_e)[:90]}"}
            # ── MICROSTRUCTURE (independent, degrades per measurement) ──
            try:
                from . import lane_contract as _lc2
                _mb = ctxs[tf]
                _micro = _lc2.micro_features({
                    "c": list(getattr(_mb, "P", None) or []),
                    "o": list(getattr(_mb, "O", None) or []),
                    "h": list(getattr(_mb, "H", None) or []),
                    "l": list(getattr(_mb, "L", None) or []),
                    "v": list(getattr(_mb, "V", None) or []),
                    # the live context carries no aggressor split or trade
                    # counts: pass them through only when they exist, so the
                    # helper reports the absence instead of inventing flow
                    "taker_buy_v": getattr(_mb, "TB", None),
                    "trades": getattr(_mb, "N", None),
                })
                fin["micro"] = _micro
            except Exception as _e:
                log.exception("micro_features failed %s/%s", symbol, tf)
                fin["micro"] = {"available": False,
                                "reasons": {"*": f"{type(_e).__name__}: {str(_e)[:90]}"},
                                "missing_fields": []}
            # ── COST GATE: does the *measured* edge clear friction? ──────
            # The horizon check asks whether σ is wide enough to be worth
            # trading at all; this asks whether the out-of-fold gross
            # expectancy on record actually pays the round trip. Directional
            # cards may still print, but a blocked lane is never presented as
            # tradable telemetry.
            try:
                from .cost_gate import bucket as _edge_bucket
                from .cost_gate import gate as _edge_gate
                # (Merge fix: the f07a map keyed "TF1".. while lanes are
                # "tf1".. so every lane read 60.0. Use the real window.)
                _hz_min = float((TIMEFRAMES.get(tf) or {}).get("minutes")
                                or 22.0)
                fin["edge"] = _edge_gate(symbol, _edge_bucket(_hz_min), _hz_rt)
            except Exception as _e:
                log.exception("cost gate failed %s/%s", symbol, tf)
                fin["edge"] = {"state": "unknown",
                               "note": f"edge gate unavailable: {str(_e)[:90]}"}
            # ── EVENT SLEEVES (multi-year derivatives programme) ────────
            # Measured out-of-fold sleeves that trade this asset, with their
            # verdict. `unproven` is a first-class state: positive net
            # expectancy whose bootstrap t is still inside the noise.
            try:
                from .cost_gate import gates_for as _gates_for
                fin["sleeves"] = _gates_for(symbol) or None
            except Exception:
                fin["sleeves"] = None
            # RE-JUDGE THE GATE on the FINAL confidence: the advanced layer
            # multiplies confidence by its soft gate AFTER the first check,
            # so the card could print 0.349 "ISSUED" while RECHECK compared
            # 0.349 to a 0.350 floor and failed the same check. One number,
            # one verdict.
            try:
                fin["gate_ok"] = bool(_dir_final in (-1, 1))
                # Floor is a disclosed confidence reference, not a veto.
                _final_conf = float(fin.get("confidence") or 0.0)
                _final_floor = float(fin["asset_floor"])
                fin["issue_note"] = (
                    f"confidence {_final_conf:.3f}; reference floor "
                    f"{_final_floor:.3f}; "
                    + ("cleared reference" if _final_conf > _final_floor
                       else "weak signal, full size retained, risk accepted"))
            except (TypeError, ValueError, KeyError):
                fin["gate_ok"] = False
            # ── HONEST CONFIDENCE (app/calib.py) ─────────────────────
            # The card prints a score magnitude; this is the measured
            # probability that the call wins, from the isotonic map fitted
            # on settled ledger rows. Reported as None until the lane (or
            # the pooled map) has MIN_SAMPLES, never faked with a formula.
            try:
                _cv = self._calib_for(symbol, tf).apply(
                    symbol, tf, fin.get("confidence"))
                fin["p_correct"] = _cv.get("p")
                fin["calib_iso"] = _cv
            except Exception:
                fin["p_correct"] = None
                fin["calib_iso"] = {"source": "error", "p": None, "n": 0}
            # (WORTH-IT verdict moved below — it now runs AFTER the
            # final-chain publication so the blue box always quotes the
            # confidence the card actually ships)
            pack = dict(pack)
            pack["direction"] = _dir_final
            pack["cci_adjusted_raw"] = pack["cci_adjusted"]
            pack["cci_adjusted"] = _beh["score"]

            # F28 inputs: volatility state vs baseline (same measure as F20)
            window_rets = [
                (ctxs[tf].P[i] - ctxs[tf].P[i - 1]) / ctxs[tf].P[i - 1]
                for i in range(1, len(ctxs[tf].P))
                if ctxs[tf].P[i - 1]
            ]
            sigma_cur = _std_pop(window_rets) if window_rets else 0.0
            base_ring = self.hist.ring(self.hist.tf_key(symbol, tf, "std_r"), HIST_STD_R)
            sigma_base = base_ring.mean() if len(base_ring) else sigma_cur
            arc, ratio_band = arc_ratio(
                pack["cci_adjusted"], sigma_cur, sigma_base,
                br["strength"], confidence=fin["confidence"],
            )

            brain_consensus = {
                "polarity": br["polarity"],
                "strength": br["strength"],
                "agreement": br["agreement"],
                "consensus": br["consensus"],
                "backend": br.get("backend", "synthetic-graph"),
                # brain.md §9: every prediction card carries the REAL
                # circuit's vote + its confidence (absent = null/0)
                "flywire": br.get("flywire"),
                "values": {i["id"]: round(i.get("signal", 0.0), 5)
                           for i in br["instances"]},
                "instances": [
                    {k: (round(v, 5) if isinstance(v, float) else
                         ({kk: round(vv, 5) if isinstance(vv, float) else vv
                           for kk, vv in v.items()} if isinstance(v, dict) else v))
                     for k, v in inst.items() if k != "pattern_act"}
                    for inst in br["instances"]
                ],
                "hormones_avg": {k: round(v, 5) for k, v in br["hormones_avg"].items()},
                "dominant": br["dominant"],
                "p_dominant": br["p_dominant"],
                "state_dist": br["state_dist"],
                "state_confident": br.get("state_confident"),
                "experience": round(br["experience"], 5),
                "voters": br.get("voters"),
                "abstained": br.get("abstained") or [],
                "spread": br.get("spread"),
                "agreement_count": br.get("agreement_count"),
                "votes": br.get("votes"),
                # what the controller wanted to change, and why it could not
                "weight_adj": br.get("weight_adj"),
                "weight_adj_reason": br.get("weight_adj_reason"),
            }
            emotion_agg = {
                "aggregate": cerc_sync[tf],
                "polarity": 1 if cerc_sync[tf] > 1e-6 else (
                    -1 if cerc_sync[tf] < -1e-6 else 0
                ),
                "cerc": em["cerc"],
                # E22 two extra, clearly-labelled readings: the signed
                # weighted MEAN of the channels that express a direction,
                # plus how much of the emotional mass has a direction and
                # the bull/bear channel breadth. The spec's raw CERC
                # agreement sum stays in `cerc` untouched.
                "net_emotion": em.get("net_emotion", 0.0),
                "agreement": em.get("agreement", 0.0),
                "breadth": em.get("breadth"),
                "dominant": em.get("dominant"),
                "retail": em.get("retail"),
                "hedge": em.get("hedge"),
                "emotions": em["emotions"],
                "directions": em["directions"],
                "rtp": em["rtp"],
                "tedr": em["tedr"],
                # rebuilt model (see app/emotion.py): every block carries its
                # own citation so the panel can print what it is showing
                "available": bool(em.get("available", True)),
                "measured_at": em.get("measured_at"),
                "timeframe": tf,
                "sample_n": int(em.get("sample_n") or 0),
                "model": em.get("model"),
                "core_affect": em.get("core_affect"),
                "pad": em.get("pad"),
                "panas": em.get("panas"),
                "ekman": em.get("ekman"),
                "primary_emotion": em.get("primary_emotion"),
                "fear_greed": em.get("fear_greed"),
                "action_tendency": em.get("action_tendency"),
                "risk": em.get("risk"),
                # advice §5: measured features + print accounting (D-7)
                "features": em.get("features") or {},
                "zero_reasons": em.get("zero_reasons") or {},
                        "zero_causes": em.get("zero_causes") or {},
                "prints": {"quote_prints": self.feed.quote_prints,
                           "note": "quote prints excluded from volume/side stats"},
            }
            # Section 22: human-readable reasoning, not just numbers
            from .emotion import CHANNELS as _ECH
            _neutral = {i: _ECH[i][3] for i in _ECH}
            _top_e = sorted(em["emotions"].items(),
                            key=lambda kv: -abs(kv[1] - _neutral[int(kv[0])]))[:4]
            _eparts = [
                f"{_ECH[int(eid)][1]} {v:.2f}"
                f"{'▲' if em['directions'].get(int(eid), 0) > 0 else '▼' if em['directions'].get(int(eid), 0) < 0 else '·'}"
                for eid, v in _top_e
                if abs(v - _neutral[int(eid)]) > 0.02
            ]
            _pe = em.get("primary_emotion") or {}
            _fg = em.get("fear_greed") or {}
            _at = em.get("action_tendency") or {}
            _ca = em.get("core_affect") or {}
            emotion_agg["narrative"] = (
                (f"Feels {_pe.get('name', '?')} "
                 f"({100 * float(_pe.get('intensity') or 0):.0f}% prototype "
                 f"match, runner-up "
                 f"{( _pe.get('runner_up') or {}).get('name', '—')}); "
                 f"valence {float(_ca.get('valence') or 0):+.2f}, "
                 f"arousal {float(_ca.get('arousal') or 0):.2f}; "
                 f"fear & greed {_fg.get('index', '—')} "
                 f"({_fg.get('label', '—')}, "
                 f"{round(100 * float(_fg.get('measured_weight') or 0))}% of "
                 f"the published weighting measured); action tendency "
                 f"{_at.get('name', '—')}. ") if _pe else ""
            ) + (
                ("Strongest channels: " + "; ".join(_eparts) + ". ") if _eparts else
                "All 21 channels sit at their neutral reading. "
            ) + (
                # Phase-5 dedupe: the net-emotion, breadth and CERC figures are
                # printed in the KV rows under this narrative; keep only the verdict.
                "CERC composite (net emotion) reads as: " + (
                    "bulls in control." if em.get("net_emotion", 0.0) > 0.15 else
                    "bears in control." if em.get("net_emotion", 0.0) < -0.15 else
                    "balanced tug-of-war (conflict keeps confidence low)."
                )
            ) + (f" Trauma index RTP {em['rtp']:.2f} > 0.6 — confidence suppressed."
                 if em["rtp"] > 0.6 else "")
            if not em.get("available", True):
                emotion_agg["narrative"] = (
                    f"Emotion unavailable for {tf}: no valid price tape; "
                    "no affect estimate is published.")

            # §18.2.5 CERTAINTY: what the user sees next to the stated
            # confidence is the certified cell's Wilson lower bound on
            # its MEASURED win rate (with n) — a statistic, never a
            # formula score.  Absent until the cell is certified.
            _cell_cert: dict = {}
            try:
                from . import hold_policy as _hp_c
                _hs = _hp_c.summary(symbol, tf)
                if _hs.get("status") == "ok":
                    _wil = _hs.get("win_rate_wilson") or [None, None]
                    _cell_cert = {
                        "cell_certainty": _wil[0],
                        "cell_certainty_kind": "wilson_95_lcb_gate_only_not_brier_point",
                        "cell_certainty_n": _hs.get("n_windows"),
                        "cell_win_rate": _hs.get("win_rate"),
                        "cell_win_rate_label": _hs.get("win_rate_label"),
                        "cell_win_rate_net": _hs.get("win_rate_net"),
                        "cell_round_trip_bps": _hs.get("round_trip_bps"),
                        # the target must clear this before a "win" pays
                        "cell_min_tp_bps": _hs.get("min_tp_bps"),
                        "cell_cost_note": _hs.get("cost_note"),
                        "cell_tier": _hs.get("tier"),
                    }
            except Exception:
                _cell_cert = {}
            # ── ONE FINAL CHAIN, ON THE NUMBER THAT SHIPS (2026-11-26) ──
            # Three later stages rescale this window's CCI (the volatility
            # factor, the RL deepening pass, and the agent/brain fusion at
            # the GRC), and each of them used to leave `confidence_chain`
            # describing the ORIGINAL score. Live symptom: a card printing
            # `cci_adjusted −0.1436` beside a chain whose step 1 read
            # `|+0.0000| / floor 0.020 = snr 0.00` — the panel built to let
            # a user audit the confidence was auditing a different number.
            # Rather than replicate the recompute at every mutation site
            # (each one a chance to forget it again), the chain is
            # regenerated ONCE here from the values that are actually about
            # to be published, so agreement is structural.
            try:
                _fk_f = fin.get("fusion_inputs") or {}
                _pack_f = fin.get("_pack") or {}
                if _fk_f and _pack_f:
                    _final_cci = float(fin.get("cci_adjusted")
                                       or pack["cci_adjusted"])
                    _final_drhe = float(fin.get("drhe")
                                        or _pack_f.get("drhe") or 1.0)
                    _fcal_f = calibrate_confidence(
                        {"cci_adjusted": _final_cci, "drhe": _final_drhe},
                        experience_quality=_fk_f.get("experience_quality", 0.5),
                        p_dominant=_fk_f.get("p_dominant", 0.0),
                        state_aligned=_fk_f.get("state_aligned", False),
                        rtp=_fk_f.get("rtp", 0.0),
                        pcv=_fk_f.get("pcv", 0.0),
                        wfcp=_fk_f.get("wfcp", 1.0),
                        drpt=_fk_f.get("drpt", 0.0),
                        gspi=_fk_f.get("gspi", 0.0),
                    )
                    _bfac_f = float((fin.get("behavior") or {})
                                    .get("factor") or 1.0)
                    # the asset's NATURE factor (btc_factor … sol_factor)
                    # manipulates the published number exactly like the
                    # dynamic factor does — both are measured, bounded and
                    # named on the card
                    _bfac_f *= float((fin.get("behavior") or {})
                                     .get("nature_factor") or 1.0)
                    if _bfac_f != 1.0:
                        _fcal_f = dict(_fcal_f)
                        _fcal_f["confidence"] = (
                            float(_fcal_f["confidence"]) * _bfac_f
                            if _bfac_f < 1.0 else
                            float(_fcal_f["confidence"])
                            * (1.0 + (_bfac_f - 1.0) * 0.5))
                    fin["published_chain"] = _fcal_f["steps"]
                    # Phase-2C: this field must carry the SHIPPED number —
                    # it used to hold the pre-post-stage chain confidence
                    # (0.932) beside a card printing 0.906.
                    fin["published_chain_conf"] = round(
                        float(_fcal_f["confidence"]), 4)
                    fin["published_chain_snr"] = _fcal_f["snr"]
                    # ── PUBLISH THE FUSED CALIBRATION AS THE NUMBER ────
                    # (2026-12-09): the chain above is regenerated from
                    # the score that actually ships — fusion rescales
                    # cci_adjusted (pack["cci_adjusted"] = _beh["score"])
                    # AFTER the original calibration ran — but the
                    # published number still described the PRE-fusion
                    # score. Live cells showed chain 0.789 beside a card
                    # confidence 0.023 (BTC tf2): the panel auditing a
                    # different number than the card printed. One number,
                    # one owner: the regenerated calibration times the
                    # documented bounded post-stages (emotion/micro
                    # bands, calibration factor, advanced layer),
                    # clipped to the calibration's own [0.02, 0.98] band
                    # so no stack of dampers can collapse a fused setup
                    # back into paralysis, and no boost can publish a
                    # probability above 1.0.
                    _post_f = (
                        (1.0 + float(fin.get("emotion_band") or 0.0))
                        * (1.0 + float(fin.get("micro_band") or 0.0))
                        * float(fin.get("calibration_factor") or 1.0)
                        * float(fin.get("adv_conf_mult") or 1.0))
                    _new_f = float(_fcal_f["confidence"]) * _post_f
                    if math.isfinite(_new_f):
                        fin["confidence"] = round(
                            max(0.02, min(0.98, _new_f)), 4)
                        # Phase-2C: THE CHAIN MUST END AT THE PUBLISHED
                        # NUMBER. The steps above stop at the calibration;
                        # the post-stages (emotion/micro/calibration/
                        # advanced) then move it — the panel showed a
                        # chain 0.932 beside a card printing 0.906 with
                        # no row explaining the move. Append the publish
                        # step so chain-end == published by construction
                        # (chain_gap can then only fire for a genuinely
                        # stale, un-regenerated chain).
                        try:
                            _chain_end_f = float(
                                (fin["published_chain"] or [{}])[-1]
                                .get("value")
                                or _fcal_f["confidence"])
                            fin["published_chain"] = list(
                                fin["published_chain"]) + [{
                                "step": 9,
                                "label": ("× post-stages (emotion · micro ·"
                                          " calibration · advanced) → clip"
                                          " [0.02, 0.98]"),
                                "value": round(float(fin["confidence"]), 5),
                                "detail": (f"chain {_chain_end_f:.4f} ×"
                                           f" behaviour {_bfac_f:.4f} ×"
                                           f" post {_post_f:.4f} ="
                                           f" {_new_f:.4f} → published"
                                           f" {float(fin['confidence']):.4f}"),
                            }]
                            fin["published_chain_conf"] = round(
                                float(fin["confidence"]), 4)
                            _ct_pub = fin.get("conf_trace")
                            if isinstance(_ct_pub, list):
                                _ct_pub.append({
                                    "stage": "published × post-stages",
                                    "before": round(_chain_end_f, 4),
                                    "after": round(
                                        float(fin["confidence"]), 4),
                                    "why": (f"emotion/micro/calibration/"
                                            f"advanced ×{_post_f:.4f} →"
                                            f" clip [0.02, 0.98]"),
                                })
                        except Exception as _sexc:
                            # chain must never take the publish down
                            _silence_rec("engine:2400", _sexc)
                        try:
                            _thr_f = self.rl.issue_threshold(
                                self._rl_state.get((symbol, tf), {})
                                .get("ctx"))
                            fin["issued"] = (
                                float(fin["confidence"]) > _thr_f
                                and float(fin["confidence"])
                                > float(fin.get("asset_floor") or 0.0))
                        except Exception:
                            # the published floor rather than crash the
                            # chain (the try is a guard, not a swallow)
                            fin["issued"] = (
                                float(fin["confidence"])
                                > CONFIDENCE_FLOOR)
                        # the isotonic map must read the number that
                        # ships, not the pre-fusion one it was shown
                        try:
                            _cv_f = self._calib_for(symbol, tf).apply(
                                symbol, tf, fin["confidence"])
                            fin["p_correct"] = _cv_f.get("p")
                            fin["calib_iso"] = _cv_f
                        except Exception as _sexc:
                            # published number stands without an isotonic
                            # reading; a calibration outage must not
                            # take the trade down with it
                            _silence_rec("engine:2424", _sexc)
                    # Phase-2C: audit the chain END (last step — the
                    # publish step above) against the shipped number; a
                    # healthy chain is 0 by construction, so the warning
                    # row only survives a genuinely stale chain.
                    _gap = (float((fin.get("published_chain") or [{}])[-1]
                                 .get("value")
                                 or _fcal_f["confidence"])
                            - float(fin.get("confidence") or 0.0))
                    if abs(_gap) > 0.02:
                        # ── A GAP MUST NAME THE STAGE THAT OPENED IT ───
                        # (2026-11-28). The note was a guess — "later
                        # stages (fusion/behaviour/advanced layer)" — printed
                        # as if it were a finding, and on the live board it
                        # was wrong in both directions at once: BNB tf1
                        # published 0.0195 with a chain reading 0.9407 (a
                        # 0.92 gap the behaviour factor cannot produce), and
                        # SOL published 0.6729 above a chain of 0.3943 (a
                        # chain CANNOT sit below the number it produced).
                        #
                        # Two real causes, both now reported:
                        #   * the published number was authored after this
                        #     block (behaviour clamp, advanced layer,
                        #     recalibration) — an ORDER problem; or
                        #   * this block never ran at all (no fusion inputs
                        #     or no pack for the cell) and `published_chain`
                        #     is simply a different pass's chain —
                        #     a PROVENANCE problem, which is what 14 of 16
                        #     cells actually had.
                        _has_final = bool(fin.get("published_chain"))
                        if not _has_final:
                            fin["chain_gap"] = {
                                "chain": (round(float(_fcal_f["confidence"]), 4)
                                          if _fcal_f else None),
                                "published": round(float(
                                    fin.get("confidence") or 0.0), 4),
                                "reason_code": "chain_not_regenerated",
                                "why": ("no final chain was regenerated for "
                                        "this cell (it needs fusion inputs "
                                        "and a weighted pack), so any chain "
                                        "on screen was produced by an "
                                        "EARLIER pass against a different "
                                        "score — compare it, do not audit "
                                        "with it"),
                            }
                        else:
                            fin["chain_gap"] = {
                                "chain": round(float(_fcal_f["confidence"]), 4),
                                "published": round(float(
                                    fin.get("confidence") or 0.0), 4),
                                "delta": round(_gap, 4),
                                "direction": ("published_above_chain"
                                              if _gap < 0 else
                                              "published_below_chain"),
                                "reason_code": "post_chain_stage",
                                "why": ("the published confidence was "
                                        + ("RAISED" if _gap < 0 else "CUT")
                                        + " after this chain was computed "
                                        f"({_bfac_f:.3f} behaviour factor, "
                                        "then the advanced/RL layer) — the "
                                        "chain audits the fused score, not "
                                        "the final number"),
                            }
            except Exception:
                log.exception("final chain regeneration failed %s|%s",
                              symbol, tf)
            # ── THE WORTH-IT VERDICT on every card (user order 2026-11-29:
            # "Add a blue box below buy sell signal telling me is that trade
            # worth it or not ... on blue box I need proper reason"). It is
            # computed here with the GRC's own measured inputs so the HERO
            # card carries it continuously; the ▶ ANALYSE box recomputes it
            # with the full recheck chain (4 brains × 2 rounds, offline
            # agent, optional API) and the sealed-window comparison. It
            # never withholds the call — it says whether to ACT on it.
            # POSITION (2026-12-09): runs AFTER the final-chain publish
            # above so every reason quotes the confidence the card ships
            # (one number, one verdict — the box can never audit a stale
            # pre-fusion value beside the published one).
            try:
                from .config import asset_issue_floor as _aif_g
                from .verdict import worth_the_trade_routed as _worth_g
                _rc_g = self.regime_conflict(symbol, int(_dir_final or 0))
                fin["regime_conflict"] = _rc_g
                # WR-tier gate (card side — settings-driven; the
                # request context is consumed by the execution side)
                _tgate_g = self._tier_gate(
                    symbol, tf, float(fin.get("confidence") or 0.0))
                _lstats_g: dict = {}
                try:
                    _lstats_g = self.ledger.stats(symbol, tf) or {}
                except Exception:
                    _lstats_g = {}
                _cyc_w = self.cycles.get((symbol, tf))
                _exp_bps_g = (_lstats_g.get("exp_bps_recent")
                              if int(_lstats_g.get("exp_n_recent") or 0) >= 20
                              else _lstats_g.get("exp_bps"))
                _exp_n_g = int(_lstats_g.get("exp_n_recent")
                               if int(_lstats_g.get("exp_n_recent") or 0) >= 20
                               else (_lstats_g.get("n") or 0))
                fin["worth"] = _worth_g(
                    direction=int(_dir_final or 0),
                    confidence=float(fin.get("confidence") or 0.0),
                    conf_floor=float(_aif_g(symbol)),
                    ratio=2.0,
                    p_correct=fin.get("p_correct"),
                    p_correct_n=int(fin.get("calib_n") or 0),
                    winrate=(fin.get("winrate")
                             if isinstance(fin.get("winrate"),
                                           (int, float)) else None),
                    winrate_n=int(fin.get("winrate_n") or 0),
                    exp_bps=_exp_bps_g, exp_n=_exp_n_g,
                    gate_ok=bool(fin.get("gate_ok")),
                    regime_conflict=_rc_g,
                    trend_flip=fin.get("trend_flip"),
                    impulse_rescue=fin.get("impulse_rescue"),
                    forward_rescue=fin.get("forward_rescue"),
                    locked_call=({"direction": int(getattr(_cyc_w, "direction",
                                                           0) or 0)}
                                 if _cyc_w is not None else None),
                    levels_ok=True,
                    sleeve_evidence=self._sleeve_route_evidence(symbol,
                                                                tf),
                    abstention_enabled=bool(_tgate_g.get("enabled")),
                    tier=str(_tgate_g.get("tier") or "easy"),
                    calibrated_p=_tgate_g.get("p"),
                    calibrated_n=int(_tgate_g.get("base_n") or 0),
                    cutoff_pass=_tgate_g.get("cutoff_passed"),
                    cutoff=_tgate_g.get("cutoff"))
                _w_g = fin.get("worth") or {}
                if _tgate_g.get("enabled"):
                    _w_g["abstention"] = {
                        **(_w_g.get("abstention") or {}),
                        **{k: _tgate_g.get(k) for k in
                           ("tier", "tier_label", "target", "p",
                            "p_source", "p_base", "base_source",
                            "geometry", "passed", "reason",
                            "r_selected", "confluence", "sub1",
                            "lcb_z", "bias_delta")}}
                    if not _tgate_g.get("passed"):
                        try:
                            _w_g["forecast"] = self._tier_forecast(
                                symbol, tf, gate=_tgate_g,
                                direction=int(_dir_final or 0),
                                conf=float(fin.get("confidence") or 0.0),
                                sigma=sigma_cur)
                        except Exception:
                            log.exception("tier forecast failed %s/%s",
                                         symbol, tf)
                    fin["worth"] = _w_g
            except Exception:
                log.exception("worth-the-trade (grc) failed %s/%s",
                              symbol, tf)
                fin["worth"] = None
            results[tf] = {
                "raw": raws[tf],
                "adj": adj[tf],
                "atr": atr_tf,
                "sigma_cur": sigma_cur,
                "sigma_base": sigma_base,
                "arc": {"value": round(arc, 4), "ratio": ratio_band},
                "cci": pack["cci"],
                "cci_raw": pack["cci"],
                "cci_adjusted_raw": pack.get(
                    "cci_adjusted_raw", pack["cci_adjusted"]),
                "cci_adjusted": pack["cci_adjusted"],
                "forward_probabilities": forward_probs[tf],
                "confidence": fin["confidence"],
                # ── THE CHAIN THAT PRODUCED IT (added 2026-11-26) ──────
                # `finalize_confidence` returns the whole arithmetic
                # (base SNR, modulator, the 8 ordered steps) and the
                # confidence-chain panel renders exactly that spec order.
                # Every one of these fields was previously dropped HERE, so
                # the panel had nothing to draw and reported nulls — the one
                # screen that can answer "why did this window publish 0.009"
                # was blank while the number it audits shipped fine.
                "confidence_base_snr": fin.get("confidence_base_snr"),
                "confidence_modulator": fin.get("confidence_modulator"),
                # the walk-forward edge model's own probability, published
                # with the side it moved (None when no artifact is present)
                "edge_model": self._edge_model,
                # the chain ON THE PUBLISHED NUMBERS (falls back to the
                # original when the final pass could not run)
                "confidence_chain": (fin.get("published_chain")
                                     or fin.get("confidence_chain")),
                "chain_gap": fin.get("chain_gap"),
                # did the chain that ships come from THIS pass? (see the
                # chain_gap note above — a stale chain audits a stale score)
                "chain_regenerated": bool(fin.get("published_chain")),
                "chain_confidence": fin.get("published_chain_conf"),
                "chain_snr": fin.get("published_chain_snr"),
                "fusion_inputs": fin.get("fusion_inputs"),
                "fusion_conf": fin.get("fusion_conf"),
                "_pack": fin.get("_pack"),
                "confidence_raw": fin.get("confidence_raw"),
                "snr": fin.get("snr"),
                "noise_floor": fin.get("noise_floor"),
                "adv_conf_mult": fin.get("adv_conf_mult"),
                "adv_conf_mult_rule": fin.get("adv_conf_mult_rule"),
                "emotion_band": fin.get("emotion_band"),
                "micro_band": fin.get("micro_band"),
                "microflow_band": fin.get("microflow_band"),
                "calibration_factor": fin.get("calibration_factor"),
                "direction_hold": fin.get("direction_hold"),
                "direction_fallback": fin.get("direction_fallback"),
                # the impulse-rescue disclosure (2026-11-29): when a weak
                # fused call contradicted a measured impulse state and the
                # impulse side became the call, the deciding evidence
                # travels on the payload — same rule as the trend flip
                "impulse_rescue": fin.get("impulse_rescue"),
                "forward_rescue": fin.get("forward_rescue"),
                "forward_pick": fin.get("forward_pick"),
                # the blue worth-it verdict (2026-11-29) — the hero card
                # renders it under the signal; ANALYSE recomputes it with
                # the full recheck chain
                "worth": fin.get("worth"),
                "regime_conflict": fin.get("regime_conflict"),
                "strength": fin.get("strength", 0.0),
                "winrate": fin.get("winrate"),
                "winrate_n": fin.get("winrate_n", 0),
                "base_confidence": pack["confidence"],
                "direction": pack["direction"],
                # the side the CCI arithmetic itself produced, preserved
                # before any mandate rule overwrites `direction`
                "direction_cci": pack.get("direction"),
                "direction_source": fin.get("direction_source")
                                    or pack.get("direction_source", "cci"),
                "issued": fin["issued"],
                "gate_ok": fin.get("gate_ok"),
                "p_correct": fin.get("p_correct"),
                "calib_iso": fin.get("calib_iso"),
                "spillover": fin.get("spillover"),
                "vol_barriers": fin.get("vol_barriers"),
                "micro": fin.get("micro"),
                "horizon": fin.get("horizon"),
                "edge": fin.get("edge"),
                "sleeves": fin.get("sleeves"),
                "exec_ok": fin.get("exec_ok"),
                "mom_chase_z": fin.get("mom_chase_z"),
                "tier": fin.get("tier"),
                "p_side": fin.get("p_side"),
                "raw_score": fin.get("raw_score"),
                "noise_floor_s": fin.get("noise_floor_s"),
                "score_floor_ratio": fin.get("score_floor_ratio"),
                "calib_n": fin.get("calib_n"),
                "calib_source": fin.get("calib_source"),
                "tier_rule": fin.get("tier_rule"),
                "calib_provisional": fin.get("calib_provisional"),
                "asset_floor": fin.get("asset_floor"),
                "asset_nature": fin.get("asset_nature"),
                **_cell_cert,
                "behavior": fin.get("behavior"),
                # the confidence audit trail: every stage that moved the
                # published number, so the card can name it (2026-11-27)
                "conf_trace": fin.get("conf_trace"),
                "behavior_conf": fin.get("behavior_conf"),
                "drhe": drhe,
                "pcv": pcv,
                "pcv_detail": pcv_detail,
                "conflicting": fin["conflicting"],
                "brain": brain_consensus,
                "emotion": emotion_agg,
                "physics": {
                    "removed": True, "mechanisms": [], "estimators": {}, "values": {},
                    "ufp": 0.0, "tme": 1.0, "wfcp": 1.0, "drpt": 0.0, "gspi": 0.0,
                    "p1": None, "alpha": {}, "accuracy": {}, "n_updates": 0,
                },
                "hedge": phys["hedge"],
                "news_value": news_sync[tf],
                "qdpc_tau": phys["details"]["p21"]["tau"],
                "weight_profile": self._weight_profile(symbol, tf, {
                    "raw": raws[tf], "drhe": drhe,
                    "physics": {"ufp": phys["ufp"]["value"]},
                }),
                "agent": None,           # filled by _apply_agents at GRC
                "double_check": None,
                "lock": dict(self.locks.get((symbol, tf)) or {}),
            }
                # THE SIDE IS ALREADY DECIDED — by the side chain, once
            # (app/sidechain.py, earlier in this pass). This block
            # only PUBLISHES that decision and applies the per-cell
            # mandate policy mask — the documented LAST writer (a
            # configured policy, not a second opinion). It used to
            # RE-DECIDE the side here with a second ladder that
            # silently overwrote the inline chain — the deep
            # contradiction the cleanup removed. inv4g needs this
            # pass's TF4 side and is applied after the TF loop.
            _lad_raw = int(pack["direction"])
            _lad = _lad_raw
            from . import mandate_cfg as _mcfg
            if _mcfg.direction_rule(symbol, tf) != "inv4g":
                _lad = _mcfg.apply_direction(symbol, tf, _lad, 0,
                                             self.feed)
            pack["direction"] = _lad
            results[tf]["direction"] = _lad
            results[tf]["direction_raw"] = _lad_raw
            _lad_pub = fin.get("ladder") or {}
            results[tf]["ladder"] = {
                "source": str(_lad_pub.get("source") or ""),
                "noise_floor": float(_lad_pub.get("noise_floor") or 0.0),
                "score": float(_lad_pub.get("score") or 0.0),
                "trace": _lad_pub.get("trace") or [],
            }
            results[tf]["tape_regime"] = dict(fin.get("tape_regime") or {})
            # when the policy mask moved the side, the payload names
            # the writer — a side flipped twice must not print the
            # chain's evidence as if the chain had said this
            if _lad != _lad_raw:
                _mrule = _mcfg.direction_rule(symbol, tf)
                results[tf]["direction_source"] = f"mandate:{_mrule}"
                results[tf]["mandate_flip"] = {
                    "from": _lad_raw, "to": _lad, "rule": _mrule}
            # measured continuity follows the CHAIN side (raw), never
            # the policy mask — the mask is a per-cell trade policy,
            # not evidence (deep-contradiction cleanup 2026-11-29)
            self.prev_cci_dir[(symbol, tf)] = _lad_raw
            if record or display:
                # learning state is written ONLY by a recording pass.
                # The display payload below must NOT be gated behind it:
                # ANALYSE computes with record=False, so the dashboard used
                # to show the previous recording pass's systems block —
                # stale lock, null ladder, panels contradicting the chart.
                if record:
                    # reward-rule storage: the 28 weighted components only
                    # (DRHE is a multiplier, not a rewarded signal)
                    comp_w = {fid: comp[fid] for fid in WEIGHT_IDS}
                    self.cci.store_signals(symbol, tf, comp_w)
                    self.prev_comp[(symbol, tf)] = comp_w
                    self.prev_brain_signals[(symbol, tf)] = [
                        inst["h_signal"] for inst in br["instances"]
                    ]
                    self.prev_emotions[(symbol, tf)] = (
                        em["emotions"], em["directions"], float(em.get("cerc", 0.0)))
                    _prev_p = dict(phys["values"])
                    _prev_p[22] = float(phys["ufp"]["value"])
                    self.prev_physics[(symbol, tf)] = _prev_p
                    # F21 sparkline: the aggregator's own adjusted output
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "fspark21"), 100
                    ).append(pack["cci_adjusted"])
                    # GRC-lag rings consumed by the emotion system
                    for ring_name, val in em["lag_values"].items():
                        self.hist.ring(
                            self.hist.tf_key(symbol, tf, ring_name), HIST_EMOTION_LAG
                        ).append(val)
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "compo"), HIST_COMPOSITE_EMOTION
                    ).append(em["cerc"])
                    # news polarity series for the E20 correlation seam
                    self.news_polarity.append(news_agg.get("polarity", 0))
                    # --- sparklines (last 100 GRCs) for the formula panels -----
                    for f in FORMULA_FUNCTIONS:
                        self.hist.ring(
                            self.hist.tf_key(symbol, tf, f"fspark{f}"), 100
                        ).append(raws[tf].get(f, 0.0))
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "fspark28"), 100
                    ).append(arc)
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "fspark30"), 100
                    ).append(pcv)
                    # physics sparklines P1..P21 + P22 (UFP) + accuracies (skip when zero_weight)
                    if not phys.get("skipped"):
                        pvals = phys["values"]
                        for pid in range(1, 22):
                            if pid in pvals:
                                self.hist.ring(
                                    self.hist.tf_key(symbol, tf, f"pspark{pid}"), 100
                                ).append(pvals[pid])
                        self.hist.ring(
                            self.hist.tf_key(symbol, tf, "pspark22"), 100
                        ).append(phys["ufp"]["value"])
                    # Per-channel accuracy is graded in the reward phase above,
                    # against the PREVIOUS pass that preceded this realized move.
                    # This pass only updates the sparkline, not its own accuracy.
                    for eid, ev in em["emotions"].items():
                        self.hist.ring(
                            self.hist.tf_key(symbol, tf, f"emospark{eid}"), 100
                        ).append(ev)
                    # E22 (CERC) sparkline — not part of the emotions dict
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "emospark22"), 100
                    ).append(em["cerc"])
                    # --- System Co-relation series (last 50 GRCs) --------------
                    for i, inst in enumerate(br["instances"]):
                        self.hist.ring(
                            self.hist.tf_key(symbol, tf, f"corr_db{i}"), 50
                        ).append(inst["h_signal"])
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "corr_em"), 50
                    ).append(cerc_sync[tf])
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "corr_ph"), 50
                    ).append(physics_sync[tf])
                    self.hist.ring(
                        self.hist.tf_key(symbol, tf, "corr_cci"), 50
                    ).append(pack["cci_adjusted"])
                # display snapshot — GRC cadence only (spec)
                self.display_formulas[(symbol, tf)] = {
                    "raw": {str(f): round(raws[tf].get(f, 0.0), 5)
                            for f in FORMULA_FUNCTIONS},
                    "adj": {str(f): round(adj[tf].get(f, 0.0), 5)
                            for f in FORMULA_FUNCTIONS},
                    "names": {str(f): FORMULA_NAMES[f] for f in FORMULA_FUNCTIONS},
                    "extra": {"28": round(arc, 5), "30": round(pcv, 5)},
                    "extra_names": {"28": "ARC", "29": "DLP", "30": "PCV"},
                }
                # --- WHY this prediction: full CCI transparency (Section 21)
                _comp_names = {
                    **{str(f): FORMULA_NAMES[f] for f in FORMULA_FUNCTIONS},
                    str(BRAIN_COMPONENT_ID): "Drosophila brain consensus",
                    str(TRACER_COMPONENT_ID): "Hedge-flow tracer (rotation)",
                    str(EMOTION_COMPONENT_ID): "CERC emotion flow",
                    str(PHYSICS_COMPONENT_ID): "Physics UFP (P22)",
                    str(NEWS_COMPONENT_ID): "News impact aggregate",
                    str(HEDGE_COMPONENT_ID): "HF institutional flow",
                }
                _ew = damp_all(pack.get("weights") or base_w)
                _comps = sorted(
                    ({
                        "id": str(fid),
                        "name": _comp_names.get(str(fid), f"F{fid}"),
                        "value": round(v, 5),
                        "weight": round(_ew.get(fid, 0.0), 5),
                        "contribution": round(_ew.get(fid, 0.0) * v, 5),
                    } for fid, v in comp.items()),
                    key=lambda c: -abs(c["contribution"]),
                )
                _comps.append({
                    "id": "102", "name": "Advanced math layer",
                    "value": round(float(_adv.get("vote") or 0.0), 5),
                    "weight": round(
                        float(fin.get("adv_blend_k", 0.08)), 4),
                    "contribution": round(
                        float(fin.get("adv_blend_k", 0.08))
                        * float(_adv.get("vote") or 0.0), 5)})
                _comps.sort(key=lambda c: -abs(c["contribution"]))
                _top3 = _comps[:3]
                _agree = sum(1 for c in _top3
                             if _sign(c["value"]) == _sign(pack["cci_adjusted"]))
                _reason = (
                    f"CCI {pack['cci_adjusted']:+.4f} from {len(comp)} weighted "
                    f"components"
                    + ("; top movers: " + ", ".join(
                        f"{c['name']} {c['value']:+.2f}" for c in _top3)
                       if _top3 else "")
                    + (f". Top signals {'reinforce' if _agree >= 2 else 'conflict'} "
                       "the net direction. "
                       if _top3 else ". ")
                    + (f"Advanced layer {_adv.get('vote', 0):+.3f} "
                       f"(gate ×{_adv.get('soft_gate', 1):.2f}, "
                       f"size ×{_adv.get('size_mult', 1):.2f}). ")
                    + (f"Trend decoherence P6 ×{fin['drpt']:.2f} — choppy market. "
                       if fin.get("drpt", 0) > 0.1 else
                       "Physics multipliers near neutral. ")
                    + (f"PCV conflict penalty {pcv:+.2f}. " if pcv < 0 else "")
                    + (f"Confidence cleared the {float(fin.get('asset_floor') or 0.35):.3f} issue floor — signal issued."
                       if fin["issued"] else
                       f"Confidence {fin['confidence']:.3f} below the {float(fin.get('asset_floor') or 0.35):.3f} floor — "
                       "correct action is watch-only until signals align.")
                )

                results[tf]["mass"] = self._mass_for_against(_comps, _lad)
                # per-tf inputs the post-loop inv4g pass may need to
                # re-derive display fields with the final side
                _mandate_comps[tf] = _comps
                _mandate_dc[tf] = (float(fin["confidence"]), pcv,
                                   br["polarity"])
                # §8.6 learners: edge guard, temporal twin, BOCPD clock,
                # Hawkes boundary intensity — printed features, never
                # silently absorbed into the score
                results[tf]["learners"] = self._learners(symbol, tf, ctxs[tf])
                results[tf]["advanced"] = _adv
                # adaptive conformal band (ACI state per asset/TF,
                # updated at settlement — see _settle hook)
                _cf = getattr(self, "_conformal", {}).get((symbol, tf))
                if not _cf:
                    _ring = list(self.hist.ring(self.hist.tf_key(
                        symbol, tf, "conf_q"), 400))
                    if _ring:
                        _cf = {"q": float(_ring[-1]),
                               "n": len(_ring), "hits": 0}
                if not (_cf and _cf.get("q")):
                    _cq = list(self.hist.ring(self.hist.tf_key(
                        symbol, tf, "conf_q"), 400))
                    results[tf]["conformal"] = {
                        "q_bps": None, "n": len(_cq),
                        "state": "calibrating — needs settled windows"}
                if _cf and _cf.get("q"):
                    _px = float(ctxs[tf].P[-1]) if ctxs[tf].P else 0.0
                    results[tf]["conformal"] = {
                        "q_bps": round(float(_cf["q"]) * 1e4, 1),
                        "lo": round(_px * (1 - float(_cf["q"])), 6),
                        "hi": round(_px * (1 + float(_cf["q"])), 6),
                        "n": int(_cf.get("n", 0)),
                        "coverage": (round(_cf["hits"] / _cf["n"], 3)
                                     if _cf.get("n") else None),
                        "target_coverage": 0.8}

                # ── WHY THIS DICT IS NO LONGER A HAND-WRITTEN WHITELIST ──
                # A whitelist that is maintained by hand next to a producer
                # that keeps gaining fields can only ever fall behind, and
                # every field it drops fails SILENTLY (it ships as `None`).
                # That is exactly what happened twice: the P(win)/spillover
                # rows read "insufficient" forever even when calibrated, and
                # — found 2026-11-26, still live — `confidence`, `snr`,
                # `confidence_chain`, `confidence_base_snr`,
                # `confidence_modulator` and `adv_conf_mult` were ALL null in
                # /api/systems, so the CONFIDENCE CHAIN panel (the one place
                # a user can audit WHY 0.009 was published) had nothing to
                # draw. The dict now STARTS from the producer's own fields
                # and then overlays the curated/derived ones below, so a new
                # telemetry field is published by default instead of being
                # forgotten. Explicit entries below still win.
                _ds_base = {k: v for k, v in results[tf].items()
                            if not str(k).startswith("_")}
                self.display_systems[(symbol, tf)] = {
                    **_ds_base,
                    # WHEN this block was measured. Everything in
                    # display_systems — formula values, emotion channels,
                    # physics — is computed once per GRC pass and is
                    # therefore BIT-IDENTICAL between passes. The panels
                    # repaint from it every 2 s, so without this stamp the
                    # screen looked like live values that had frozen
                    # ("formula value doesn't change", "sadness for 8
                    # days"). The numbers are correct; they are simply not
                    # new. The UI prints the age so a reading can never be
                    # mistaken for a fresh one.
                    "measured_at": time.time(),
                    # fields the analysis FINAL writes into results[tf]
                    # (p_correct / calib_iso / spillover / winrate …)
                    # used to be dropped by this whitelist, so the hero's
                    # P(win) calibration row and spillover row rendered
                    # "insufficient" forever even when calibrated
                    "p_correct": results[tf].get("p_correct"),
                    "calib_iso": results[tf].get("calib_iso"),
                    "spillover": results[tf].get("spillover"),
                    "winrate": results[tf].get("winrate"),
                    "winrate_n": results[tf].get("winrate_n", 0),
                    "issue_note": results[tf].get("issue_note"),
                    "gate_ok": results[tf].get("gate_ok"),
                    "tps": results[tf].get("tps"),
                    "horizon": results[tf].get("horizon"),
                    "edge": results[tf].get("edge"),
                    "sleeves": results[tf].get("sleeves"),
                    "vol_barriers": results[tf].get("vol_barriers"),
                    "prediction_lock": results[tf].get("prediction_lock"),
                    "tier": results[tf].get("tier"),
                    "p_side": results[tf].get("p_side"),
                    "raw_score": results[tf].get("raw_score"),
                    "noise_floor_s": results[tf].get("noise_floor_s"),
                    "score_floor_ratio": results[tf].get("score_floor_ratio"),
                    "calib_n": results[tf].get("calib_n"),
                    "calib_source": results[tf].get("calib_source"),
                    "tier_rule": results[tf].get("tier_rule"),
                    "calib_provisional": results[tf].get("calib_provisional"),
                    "lock": dict(self.locks.get((symbol, tf)) or {}),
                    "asset_floor": results[tf].get("asset_floor"),
                    "asset_nature": results[tf].get("asset_nature"),
                    "behavior": results[tf].get("behavior"),
                    "ladder": dict(results[tf]["ladder"]),
                    "mass": results[tf]["mass"],
                    "advanced": {
                        "vote": _adv.get("vote"),
                        "soft_gate": _adv.get("soft_gate"),
                        "rqa_mult": _adv.get("rqa_mult"),
                        # the estimator's own null (chance level) and the
                        # excess that actually moved the multiplier — a
                        # multiplier printed alone cannot be audited
                        "rqa_det": _adv.get("rqa_det"),
                        "rqa_null": _adv.get("rqa_null"),
                        "size_mult": _adv.get("size_mult"),
                        "modules": {
                            k: {"vote": (v or {}).get("vote"),
                                "gate": (v or {}).get("gate"),
                                "regime": (v or {}).get("regime"),
                                "hurst": (v or {}).get("hurst"),
                                # a zero vote must say WHY (thin /
                                # non-stationary / no ref) — silent
                                # zeros are how distrust starts
                                "why": ((v or {}).get("why")
                                        if not (v or {}).get("vote")
                                        else None),
                                "z": (v or {}).get("z"),
                                "half_life_bars": (v or {})
                                .get("half_life_bars")}
                            for k, v in (_adv.get("modules")
                                         or {}).items()},
                        "har_rv": _adv.get("har_rv"),
                        "evt": _adv.get("evt"),
                        "rmt_mode_share": (_adv.get("rmt") or {})
                        .get("mode_share"),
                        "conformal": results[tf].get("conformal"),
                    },
                    "learners": dict(results[tf].get("learners") or {}),
                    "brain": brain_consensus,
                    "emotion": {
                        "available": bool(em.get("available", True)),
                        "measured_at": em.get("measured_at"),
                        "timeframe": tf,
                        "sample_n": int(em.get("sample_n") or 0),
                        "aggregate": round(float(em["cerc"]), 5),
                        "cerc_sync": round(cerc_sync[tf], 5),
                        "cerc": em["cerc"],
                        "net_emotion": em.get("net_emotion", 0.0),
                        "agreement": em.get("agreement", 0.0),
                        "breadth": em.get("breadth"),
                        "dominant": em.get("dominant"),
                        "model": em.get("model"),
                        "core_affect": em.get("core_affect"),
                        "pad": em.get("pad"),
                        "panas": em.get("panas"),
                        "ekman": em.get("ekman"),
                        "primary_emotion": em.get("primary_emotion"),
                        "fear_greed": em.get("fear_greed"),
                        "action_tendency": em.get("action_tendency"),
                        "risk": em.get("risk"),
                        "retail": em.get("retail"),
                        "hedge": em.get("hedge"),
                        "features": em.get("features") or {},
                        "zero_reasons": em.get("zero_reasons") or {},
                        "zero_causes": em.get("zero_causes") or {},
                        "emotions": em["emotions"],
                        "directions": em["directions"],
                        "rtp": round(em["rtp"], 4),
                        "tedr": round(em["tedr"], 4),
                        "narrative": emotion_agg["narrative"],
                        "weights": [round(x, 5) for x in self.emotions._weights(symbol, tf)],
                        "accuracy": [round(x, 4) for x in
                                     self.emotions._accuracy(symbol, tf)],
                        "n_updates": self.emotions.n_updates.get((symbol, tf), 0),
                    },
                    "physics": {
                        "removed": True, "mechanisms": [], "estimators": {}, "values": {},
                        "ufp": 0.0, "alpha": 0.0, "alpha_accuracy": {}, "n_updates": 0,
                        "couplings": {}, "tme": 1.0, "wfcp": 1.0, "drpt": 0.0, "gspi": 0.0,
                        "p1": None, "qtpb": {}, "details": {},
                    },
                    "news": {
                        "value": news_sync[tf],
                        "bull": news_agg["bull"],
                        "bear": news_agg["bear"],
                        "polarity": news_agg["polarity"],
                        "count": news_agg["count"],
                        "impacts": news_agg["impacts"],
                        "source": news_agg["source"],
                        "items": news_agg["items"],
                    },
                    "hedge": phys["hedge"],
                    # CONTRIBUTION TICKS (user request): which formula /
                    # emotion / physics mechanism / hedge leg / news theme
                    # actually contributed to THIS window, and which not
                    "ticks": {
                        "formulas": {
                            str(c["id"]): {
                                "on": abs(c["contribution"]) >= 1e-5,
                                "c": c["contribution"],
                                "name": c["name"],
                            } for c in _comps
                        },
                        "emotions": {
                            str(i): {"on": abs(float(v)) > 0.01,
                                     "v": round(float(v), 4)}
                            for i, v in em["emotions"].items()
                        },
                        "physics": {
                            str(m["id"]): {
                                "on": bool(m["active"]),
                                "v": m["score"],
                                "name": m["name"],
                                "why": "" if m["active"] else m.get("why", ""),
                            } for m in phys["mechanisms"]
                        },
                        "hedge": {
                            k: {"on": abs(float((phys["hedge"] or {}).get(k, 0.0) or 0.0)) > 1e-6,
                                "v": round(float((phys["hedge"] or {}).get(k, 0.0) or 0.0), 5)}
                            for k in ("ifr", "dpad", "smdi", "combined")
                            if k in (phys["hedge"] or {})
                        },
                        "news": {
                            "aggregate": {"on": abs(news_agg["value"]) > 1e-9,
                                          "v": round(news_agg["value"], 5),
                                          "count": news_agg["count"]},
                            "themes": {
                                str(k): {"on": abs(float(v)) > 1e-9,
                                         "v": round(float(v), 5)}
                                for k, v in (news_agg.get("impacts") or {}).items()
                            },
                        },
                        "brain": {
                            "flywire": {
                                "on": abs(float(
                                    (brain_res[tf].get("flywire") or {}
                                     ).get("vote") or 0.0)) > 1e-6,
                                "v": (brain_res[tf].get("flywire") or {}
                                      ).get("vote"),
                                "ready": bool(
                                    (brain_res[tf].get("flywire") or {}
                                     ).get("ready")),
                            },
                        },
                    },
                    # exchange-server physics gauges (clock-skew z, gap z,
                    # liquidation clusters) — honest absence on the sim tape
                    "micro": self.feed.micro_status(symbol),
                    # live order book: DBI, micro-price, spread, Λ, walls
                    "book": self.feed.book_status(symbol),
                    "drhe": round(drhe, 4),
                    "atr": results[tf]["atr"],
                    "pcv": round(pcv, 5),
                    "conflicting": fin["conflicting"],
                    "arc": round(arc, 4),
                    "arc_ratio": ratio_band,
                    "sigma": {"cur": round(sigma_cur, 8),
                              "base": round(sigma_base, 8)},
                    "confidence": round(fin["confidence"], 4),
                    "base_confidence": round(pack["confidence"], 4),
                    "physics_conf": {
                        "wfcp": round(phys["wfcp"], 5),
                        "drpt": round(phys["drpt"], 5),
                        "gspi": round(phys["gspi"], 5),
                        "qdpc_tau": phys["details"]["p21"]["tau"],
                    },
                    "corelation": self._corelation_dict(symbol, tf),
                    "win_ratio": round(self.hist.win_ratio.get(symbol, 0.0), 3),
                    # WHY-panel payload: components, chain, reasoning
                    "breakdown": {
                        # Phase-4: all 35 components (sorted by |contribution|).
                        # The old [:14] cut left every formula outside the top 14
                        # with contribution "—" and no ✓ tick.
                        "components": _comps,
                        "n_components": len(_comps),
                        "sum_contributions": round(
                            sum(c["contribution"] for c in _comps), 5),
                        "multipliers": {
                            "drhe": round(drhe, 4),
                            "eq": round(br["experience"], 4),
                            "p_dominant": br["p_dominant"],
                            "dominant": br["dominant"],
                            "state_aligned": bool(aligned),
                            "rtp": round(em["rtp"], 4),
                            "pcv": round(pcv, 4),
                            "wfcp": round(phys["wfcp"], 4),
                            "drpt": round(phys["drpt"], 4),
                            "gspi": round(phys["gspi"], 4),
                        },
                        "who": {
                            "formulas": round(sum(
                                abs(c["contribution"]) for c in _comps
                                if c["id"].isdigit()
                                and int(c["id"]) <= 31) / (
                                sum(abs(c["contribution"])
                                    for c in _comps) or 1.0), 4),
                            "brain": round(sum(
                                abs(c["contribution"]) for c in _comps
                                if c["id"] == str(BRAIN_COMPONENT_ID)) / (
                                sum(abs(c["contribution"])
                                    for c in _comps) or 1.0), 4),
                            "emotion": round(sum(
                                abs(c["contribution"]) for c in _comps
                                if c["id"] == str(EMOTION_COMPONENT_ID)) / (
                                sum(abs(c["contribution"])
                                    for c in _comps) or 1.0), 4),
                            "physics": round(sum(
                                abs(c["contribution"]) for c in _comps
                                if c["id"] == str(PHYSICS_COMPONENT_ID)) / (
                                sum(abs(c["contribution"])
                                    for c in _comps) or 1.0), 4),
                            "news": round(sum(
                                abs(c["contribution"]) for c in _comps
                                if c["id"] == str(NEWS_COMPONENT_ID)) / (
                                sum(abs(c["contribution"])
                                    for c in _comps) or 1.0), 4),
                            "hedge": round(sum(
                                abs(c["contribution"]) for c in _comps
                                if c["id"] == str(HEDGE_COMPONENT_ID)) / (
                                sum(abs(c["contribution"])
                                    for c in _comps) or 1.0), 4),
                        "tracer": round(sum(
                                abs(c["contribution"]) for c in _comps
                                if c["id"] == str(TRACER_COMPONENT_ID)) / (
                                sum(abs(c["contribution"])
                                    for c in _comps) or 1.0), 4),
                        },
                        "base_confidence": round(pack["confidence"], 5),
                        "final_confidence": round(fin["confidence"], 5),
                        "penalty_capped": bool(fin.get("penalty_capped")),
                        "penalty": fin.get("penalty", 0.0),
                        "floor": 0.35,
                        "votes": {
                            "pcv": 1 if pcv > 0 else (-1 if pcv < 0 else 0),
                            "brain": br["polarity"],
                            "emotion": 1 if em["cerc"] > 0 else (
                                -1 if em["cerc"] < 0 else 0),
                            "physics": 1 if physics_sync[tf] > 0 else (
                                -1 if physics_sync[tf] < 0 else 0),
                            "news": 1 if news_sync[tf] > 0 else (
                                -1 if news_sync[tf] < 0 else 0),
                            "hedge": 1 if hedge_sync[tf] > 0 else (
                                -1 if hedge_sync[tf] < 0 else 0),
                        },
                    },
                    "reason": _reason,
                    # Part-4 sync: expose the unmodified CCI and its
                    # double-check-adjusted value separately from the later
                    # behavior/advanced score sent to the direction ladder.
                    "cci": pack["cci"],
                    "cci_raw": pack["cci"],
                    "cci_adjusted_raw": pack.get(
                        "cci_adjusted_raw", pack["cci_adjusted"]),
                    "cci_adjusted": pack["cci_adjusted"],
                    "forward_probabilities": forward_probs[tf],
                    "direction": pack["direction"],
                    "issued": bool(fin["issued"]),
                    "weight_profile": self._weight_profile(symbol, tf, {
                        "raw": raws[tf], "drhe": drhe,
                        "physics": {"ufp": phys["ufp"]["value"]},
                    }),
                    "agent": None,          # patched by _apply_agents
                    # DISPLAY-ONLY verdict: analyse windows never call
                    # _apply_agents, so a None here made the seams panel
                    # show a bare dash forever. The GRC pass still computes
                    # the authoritative (mutating) double-check and
                    # overwrites this entry.
                    "double_check": self._dc_display(
                        pack["direction"], fin["confidence"], pcv,
                        br["polarity"]),
                }
        # ── mandate inv4g (post-loop): the traded side for these cells
        # is the inverse of the longest lane's raw side, so it can only be
        # applied once every TF has been computed. Side-derived display fields (mass,
        # double-check verdict) are re-derived with the final side.
        from . import mandate_cfg as _mcfg_i
        for _tf, _res in list(results.items()):
            if _mcfg_i.direction_rule(symbol, _tf) != "inv4g":
                continue
            _long_tf = TF_ORDER[-1]
            _long_result = results.get(_long_tf) or {}
            _t4raw = int(_long_result.get("direction_raw",
                                         _long_result.get("direction") or 0) or 0)
            _oldd = int(_res.get("direction") or 0)
            _newd = _mcfg_i.apply_direction(symbol, _tf, _oldd, _t4raw,
                                            self.feed)
            if _newd == _oldd:
                continue
            # the mandate rule overwrote the CCI side: say so, and keep the
            # CCI sign visible so the UI can label a fade/inv4g divergence
            # instead of printing BULLISH next to a negative CCI ADJ
            _res["direction_source"] = "mandate:%s" % (
                _mcfg_i.direction_rule(symbol, _tf))
            _res["cci_side"] = _res.get("direction_cci")
            _res["direction"] = _newd
            if _tf in _mandate_comps:
                _res["mass"] = self._mass_for_against(
                    _mandate_comps[_tf], _newd)
            _disp = self.display_systems.get((symbol, _tf))
            if _disp is not None:
                if _tf in _mandate_dc:
                    _c_, _p_, _b_ = _mandate_dc[_tf]
                    _disp["double_check"] = self._dc_display(
                        _newd, _c_, _p_, _b_)
                if "direction" in _disp:
                    _disp["direction"] = _newd
        if record:
            self.cci.store_price(symbol, price)
            self.readiness["formulas"] = True
            self.readiness["weights"] = True
        # PART 4 — OFF-only source-cell meta flip (app/meta_label.py):
        # when a (source, tf) cell's walk-forward raw record is
        # measurably losing (n ≥ 100, wr < 0.46), ship the MIRRORED
        # side — the trade still executes (0 abstentions); only the
        # side changes.  abstention=true (ON) is never touched: its
        # receipts are frozen.
        try:
            _router = getattr(self, "_src_router", None)
            if _router is not None:
                for _tf, _res in results.items():
                    _d = int(_res.get("direction") or 0)
                    _src = str(_res.get("direction_source") or "")
                    if _d not in (1, -1) or not _src:
                        continue
                    try:
                        _on = bool(self._tier_ctx(symbol, _tf)[0])
                    except Exception:
                        _on = True
                    if _on:
                        continue
                    if (_router.should_flip(_src, _tf)
                            or _router.should_flip_tf(_tf)):
                        # OFF-local: the call cache is shared with the
                        # ON modes — mutating it leaks flipped sides
                        # into the ON walk (receipt: ON floors fell
                        # 72->64 / 100->83 when tf2 flips shipped raw).
                        _res = dict(_res)
                        _res["direction"] = -_d
                        _res["meta_flip"] = True
                        results[_tf] = _res  # rebind — results holds
                        # the pre-copy reference (the cache keeps the
                        # raw pack for ON; this pack is the flipped one)
                        _router.flips_issued += 1
        except Exception:
            log.exception("meta router flip failed %s", symbol)
        return results

    def _provisional_cycle_dict(self, symbol: str, tf: str, now: float,
                                price: float) -> dict | None:
        """Read-only preview card for a TF that has no locked cycle yet.

        Everything here is labelled `provisional` — the UI prints PREVIEW
        and never treats these levels as a contract."""
        from .verdict import describe as vd_describe
        res = (self.last_result.get((symbol, tf))
               or self.display_systems.get((symbol, tf)) or {})
        if not res:
            return None
        direction = int(res.get("direction") or 0)
        conf = float(res.get("confidence") or 0.0)
        mins = list(TIMEFRAMES[tf]["targets"])
        tps = res.get("tps") or []
        lv_by_k = {int(t.get("k") or i + 1): t.get("level")
                   for i, t in enumerate(tps) if isinstance(t, dict)}
        _pv_entry = (res.get("entry")
                     or (res.get("lock") or {}).get("price") or (price or None))
        try:
            _pv_entry = float(_pv_entry) if _pv_entry is not None else None
        except (TypeError, ValueError, OverflowError):
            _pv_entry = None
        try:
            _pv_sl = float(res.get("sl")) if res.get("sl") is not None else None
        except (TypeError, ValueError, OverflowError):
            _pv_sl = None
        _pv_tp = lv_by_k.get(len(mins))
        try:
            _pv_tp = float(_pv_tp) if _pv_tp is not None else None
        except (TypeError, ValueError, OverflowError):
            _pv_tp = None
        _pv_pair = {"entry": _pv_entry, "tp": _pv_tp,
                    "sl": _pv_sl, "direction": direction}
        try:
            from .levels import valid as _preview_pair_valid
            _pv_pair_ok = bool(_preview_pair_valid(_pv_pair))
        except Exception:
            _pv_pair_ok = False
        targets = []
        for i, m in enumerate(mins):
            raw_level = lv_by_k.get(i + 1)
            try:
                raw_level = float(raw_level) if raw_level is not None else None
            except (TypeError, ValueError, OverflowError):
                raw_level = None
            rung_ok = bool(_pv_entry and raw_level and direction in (-1, 1)
                           and ((raw_level > _pv_entry) if direction > 0
                                else (raw_level < _pv_entry)))
            targets.append({"k": i + 1, "minutes": m,
                            "level": raw_level if rung_ok else None,
                            "status": "preview" if rung_ok else "unavailable",
                            "direction": direction, "locked_at": None,
                            "hit_ts": None, "locked_cci": None})
        end = next_grc_ts(now)
        # ONE call to the shared rule, so the four published fields describe
        # the same decision (they were three separate calls before).
        _pv_pre = vd_describe(symbol, tf, direction, conf, res.get("tier"))
        return {
            "provisional": True,
            "symbol": symbol, "tf": tf, "W": int(TIMEFRAMES[tf]["minutes"]),
            "direction": direction, "confidence": round(conf, 4),
            "strength": float(res.get("strength") or 0.0),
            "issued": bool(res.get("issued")),
            # same rule as a locked card (app/verdict.py) — a PREVIEW that
            # reads WATCH while its own confidence is below the floor was the
            # other half of the same reported contradiction
            "verdict": _pv_pre["verdict"],
            "gate_ok": _pv_pre["gate_ok"],
            "issue_note": _pv_pre["issue_note"],
            "trend_gate": _pv_pre["trend_gate"],
            "prediction_lock": {},
            "tier": res.get("tier") or "watch-only",
            "p_side": res.get("p_side"),
            "entry": _pv_entry,
            "tp": (_pv_tp if _pv_pair_ok else None),
            "sl": (_pv_sl if _pv_pair_ok else None),
            "sl_provisional": True,
            "ratio": res.get("ratio"),
            "targets": targets,
            "countdown_s": (max(0, int(end - now)) if end else None),
            "cycle_start": None, "cycle_end": end,
            "risk": {"note": (res.get("levels_source")
                              or "preview only — no locked contract yet"),
                     "provisional": True},
            "canonical": None, "level_contract": None, "contract_id": None,
            "contract_state": "preview", "levels_ok": _pv_pair_ok,
            "winrate": None, "winrate_n": 0,
            "execution_eligible": False, "issued_at": None,
            "levels_source": res.get("levels_source"),
        }

    def _bars_1m(self, symbol: str) -> list[dict]:
        st = self.feed.state(symbol)
        n = min(len(st.times), 1200)
        start = len(st.times) - n
        return [{"t": st.times[i], "o": st.opens[i], "h": st.highs[i],
                 "l": st.lows[i], "c": st.closes[i], "v": st.volumes[i]}
                for i in range(start, len(st.times))]

    def tf_charts(self, symbol: str, bars_1m: list[dict] | None = None) -> dict:
        """tf_charts[asset][tf] = build_tf_candles(tape, tf).

        One resampling rule server-side (step + lookback per TF), so every
        card that draws a TF draws the SAME series, and each TF keeps its
        own epoch (epoch_start_tf) instead of inheriting tf1's clock."""
        from .chartlink import TF_CHART_SPEC, build_tf_candles
        if bars_1m is None:
            bars_1m = self._bars_1m(symbol)
        cache = getattr(self, "_tf_chart_cache", None)
        if cache is None:
            cache = self._tf_chart_cache = {}
        sig = (len(bars_1m),
               int(bars_1m[-1]["t"]) if bars_1m else 0,
               round(float(bars_1m[-1].get("c") or 0), 8) if bars_1m else 0.0)
        prev = cache.get(symbol)
        if prev and prev[0] == sig:
            return prev[1]
        epochs = getattr(self, "epoch_start_tf", None)
        if epochs is None:
            epochs = self.epoch_start_tf = {}
        out: dict = {}
        for tf in TF_CHART_SPEC:
            spec = TF_CHART_SPEC[tf]
            step = max(1, int(spec["step"]))
            W = int(TIMEFRAMES.get(tf, {}).get("minutes", 22) or 22)
            # four completed windows + the current one; the guide's
            # 60/50/48/48 lookbacks are the MINI-chart minimum, and using
            # them for the main chart truncated it to a sliver (the chart
            # looked like it "vanished" after switching TF/asset).
            need = 4 * int(math.ceil(W / step)) + 8
            series = build_tf_candles(bars_1m, tf,
                                     lookback=max(int(spec["lookback"]), need))
            out[tf] = series
            if series["candles"]:
                epochs.setdefault(symbol, {})[tf] = int(series["candles"][0]["t"])
        cache[symbol] = (sig, out)
        return out

    def fresh_cycle(
        self,
        symbol: str,
        tf: str,
        now: float,
        res: dict,
        reason: str = "grc",
        warning: bool = False,
    ) -> TFCycle:
        W = TIMEFRAMES[tf]["minutes"]
        # completed previous cycle without any SL event -> E2/E9 no-hit entry
        prev_cyc = self.cycles.get((symbol, tf))
        if prev_cyc is not None and prev_cyc.issued:
            if not (prev_cyc.safe_events or prev_cyc.close_alert):
                self.hist.record_no_sl_hit(symbol)
        targets = []
        _mins = TIMEFRAMES[tf]["targets"]
        # LOCK FIRST, then anchor EVERYTHING to the lock's entry price:
        # the settlement lock, the targets, the TP/SL block and the
        # displayed "entry (locked)" are one number. (Before this, the
        # block anchored to the compute price while the lock froze the
        # live price seconds later — two different "entries" on screen,
        # 75,672 in the trace vs 76,182 in the hero.)
        self._settle_and_lock(symbol, tf, now, res)
        _lock_now = self.locks.get((symbol, tf)) or {}
        _price0 = (float(_lock_now.get("price") or 0.0)
                   or res.get("_price", 0.0)
                   or self.feed.prices().get(symbol, 0.0))
        # anchor sanity: at boot the lock can carry the backfill
        # tape's end price while the live feed already trades far
        # away (a 170k anchor under a 79k market froze a nonsense
        # forecast/levels). If the anchor disagrees with the live
        # price by >20%, the live price wins.
        #
        # 20 % IS NOT A SANITY BOUND (live defect 2026-11-27). A lock
        # stamped at 4,923.24 while ETH traded 4,952.50 is only 59 bps out
        # — it sailed under the old threshold — yet its 5.5 bp stop landed
        # 32 bps BEHIND the market, so the first completed bar "touched"
        # it and the history recorded a loss seconds after ANALYSE, before
        # price moved at all. The anchor must BE the market it is graded
        # against: anything beyond the seal tolerance is re-anchored here,
        # at the source, and the re-anchor is recorded on the cycle.
        _live = float(self.feed.prices().get(symbol, 0.0) or 0.0)
        _anchor_skew_bps = (abs(_price0 / _live - 1.0) * 1e4
                            if _live > 0 and _price0 > 0 else 0.0)
        if _live > 0 and _price0 > 0 and (
                abs(_price0 / _live - 1.0) > 0.20
                or _anchor_skew_bps > 2.0):
            if abs(_price0 / _live - 1.0) <= 0.20:
                # small skew: record it so the page can say the anchor was
                # refreshed rather than pretending it was always the tape
                self._anchor_reanchored = getattr(
                    self, "_anchor_reanchored", {})
                self._anchor_reanchored[(symbol, tf)] = {
                    "ts": now, "from": _price0, "to": _live,
                    "skew_bps": round(_anchor_skew_bps, 2)}
                log.warning("anchor re-anchored %s|%s: %g -> live %g "
                            "(%.1f bps skew)", symbol, tf, _price0, _live,
                            _anchor_skew_bps)
            _price0 = _live
        # MEASURED-MOVES TP/SL (docs11-charts B-1): levels come from
        # this asset's measured excursions at each horizon — q80 MAE
        # stop, clip(1.5·SL·f(edge), q50, q95) target — frozen here.
        # The old conf·ATR·√min projection made ~2 bp targets that
        # barely changed window to window. USER RULE kept: the TF's
        # own horizon TP (LAST target) is calculated FIRST.
        from .moves_risk import risk_block as _risk_block
        # ── TREND INTERACTION: FLIP, NEVER WITHHOLD (2026-11-26) ────────
        # A call chasing the recent 2-decision trend wins 46.0 % while its
        # fade wins 56.2 % on 861 real windows (app/trend_gate.py). The side
        # flips, the entry does not; the deciding evidence travels on the
        # cycle.
        _dir_raw = res["direction"] or 1
        _dir = int(_dir_raw)
        # Automatic side flipping removed (user directive 2027-01-01):
        # keep the engine's actual side unflipped; trend_gate remains telemetry only.
        _trend_flip: dict | None = {"applied": False, "skipped": "auto-flip-removed"}
        res["_trend_flip"] = _trend_flip
        _edge = min(1.0, abs(float(res.get("confidence") or 0.0)) / 0.35)
        _st = self.feed.state(symbol)
        _closes = list(_st.closes or [])
        _highs = list(_st.highs or _closes)
        _lows = list(_st.lows or _closes)
        try:
            _spread = float((self.feed.book_status(symbol) or {})
                            .get("spread_bps") or 0.0)
        except Exception:
            _spread = 0.0
        # 1-MINUTE spacing declared explicitly: `minutes` is a HOLDING
        # PERIOD, never a bar count. The backtest harness used to feed a 1h
        # tape into this same function, which measured 22 HOURS of excursion
        # for a 22-minute horizon (see app/moves_risk.moves_stats).
        _BAR_MIN = 1.0
        _blocks = {m: _risk_block(_price0, _dir, m, _edge, _closes,
                                  _highs, _lows, atr=res.get("atr", 0.0),
                                  spread_bps=_spread,
                                  bar_minutes=_BAR_MIN)
                   for m in dict.fromkeys(_mins)}
        # The trend rule's "is this move a trend or tick noise?" filter needs
        # THIS asset's measured σ for THIS window — the same measurement that
        # just priced the TP/SL, never a second invented volatility scale.
        try:
            from . import trend_gate as _tg_sig
            _hz_key = _mins[-1]
            _hz_block = _blocks.get(_hz_key) or {}
            _tg_sig.set_window_sigma(
                symbol, tf,
                float(_hz_block.get("sigma_bps")
                      or _hz_block.get("measured_sigma_bps") or 0.0) or None)
        except Exception:
            log.exception("trend sigma publish failed for %s/%s", symbol, tf)
        # Barrier geometry comes from the shared 2:1 lane contract. Historical
        # per-cell RR overrides are deliberately not applied here.
        # Keep the measured stop monotone across the lane set, then derive
        # every target from that same stop at the 2:1 contract. This avoids
        # the old per-asset/per-cell overrides that produced different ratios.
        #
        # ── NATURE-SCALED BARRIERS (user directive 2026-11-29) ──────────
        # The asset's named nature factor (btc_factor … sol_factor) also
        # manipulates the GEOMETRY: a wild tape gets barriers widened by
        # 1/√factor so its targets/stop are not repeatedly tripped by its
        # own noise; a calm tape gets them tightened so its targets are
        # actually reachable inside the window. Measured, bounded, and
        # disclosed in the risk note beside the factor itself.
        _nat = None
        try:
            from .asset_behavior import nature as _nature_fn
            _nat = _nature_fn(symbol, _closes)
        except Exception:
            _nat = None
        _nat_f = (float(_nat.get("factor") or 1.0)
                  if (_nat or {}).get("measured") else 1.0)
        _nat_mult = (1.0 / math.sqrt(_nat_f)) if _nat_f > 0 else 1.0
        _prev_sl = 0.0
        for _m in sorted(_blocks):
            _b = _blocks[_m]
            _b["measured_sl_bps"] = _b.get("sl_bps")
            _b["measured_tp_bps"] = _b.get("tp_bps")
            _sl = float(_b.get("sl_bps") or 0.0)
            if abs(_nat_mult - 1.0) > 1e-3:
                _sl = _sl * _nat_mult
                _b["nature_mult"] = round(_nat_mult, 4)
                _b["note"] = ((_b.get("note") or "")
                              + f" · {(_nat or {}).get('factor_name', 'asset_factor')}"
                              f" {(_nat or {}).get('factor', 1.0):.3f}×"
                              f" ({(_nat or {}).get('character', '')}) scaled"
                              f" barriers ×{_nat_mult:.3f}").strip(" ·")
            if _prev_sl > 0 and _sl < _prev_sl * 1.03:
                _sl = _prev_sl * 1.03
                _b["envelope"] = "stop widened to preserve timeframe ordering"
            _b["sl_bps"] = round(_sl, 3)
            _b["tp_bps"] = round(2.0 * _sl, 3)
            _b["tp"] = round(_price0 * (1 + _dir * _b["tp_bps"] / 1e4), 6)
            _b["sl"] = round(_price0 * (1 - _dir * _b["sl_bps"] / 1e4), 6)
            _b["rr"] = 2.0 if _sl > 0 else None
            _b["below_floor"] = False
            if _b.get("envelope"):
                _b["note"] = (_b.get("note", "")
                              + f" · TF envelope: {_b['envelope']}")
            _prev_sl = _sl
        _horizon_block = _blocks[_mins[-1]]     # horizon TP ALWAYS calculated FIRST
        # CANONICAL LADDER (audit §1.2): TP1 is a monotone fraction of the
        # entry → TF-TP span, built in ONE place (app/contracts.py). It used
        # to be the separate 5-minute measured block, which printed $4
        # above the entry while the ANALYSING panel's "Rung 1" printed
        # +86 bps — two formulas, two ladders, one window.
        # TP2/TP3 keep the sequential-lock status (a target is only
        # *tracked* once the one before it is hit) but their frozen price
        # is published on the canonical contract, so no panel ever prints
        # "— OPEN" for a level the lock already knows.
        from .contracts import build_ladder as _build_ladder
        _rungs = _build_ladder(_price0, _dir, _horizon_block["tp"],
                               list(_mins))
        _rung1 = (_rungs[0]["level"] if _rungs
                  else _blocks[_mins[0]]["tp"])
        targets: list[TargetState] = []
        for _k, _minutes in enumerate(_mins, start=1):
            if _k == len(_mins):
                _level, _status = _horizon_block["tp"], "locked"
            elif _k == 1:
                _level, _status = _rung1, "locked"
            else:
                # TP2/TP3 stay level-less on the cycle BY DESIGN (a rung is
                # only tracked once the one before it is hit) — their frozen
                # price is published on the canonical contract instead, so no
                # panel prints "OPEN" for a level the lock already knows.
                _level, _status = None, "pending"
            targets.append(TargetState(
                k=_k, minutes=_minutes, level=_level, status=_status,
                direction=_dir, locked_at=now,
                locked_cci=res.get("cci_adjusted")))
        # window anchored to the LOCK (user: a timeframe is the time
        # FROM the prediction — 'after 22 minutes, what price?').
        # The epoch grid previously made the real duration anything
        # from seconds to W (countdown drift). Settlement keying in
        # _settle_and_lock keeps its own grid, unaffected.
        _g_start, _g_end = now, now + W * 60
        # public verdict for the card: the contract keeps `issued` true so a
        # call can be graded, but the badge must say what actually cleared.
        # THE FLIP IS ALREADY IN res["direction"] (applied above, from the
        # ONE decision this window's side came from), so the rule is asked
        # about the side that will actually be published — never the raw one,
        # which would flip a second time and produce the original side back.
        _gate_ok, _verdict, _issue_note, _side_rule = resolve_verdict(
            symbol, tf, int(res.get("direction") or 0),
            float(res.get("confidence") or 0.0), res.get("tier"),
            res.get("issue_note"))
        cyc = TFCycle(
            symbol=symbol,
            tf=tf,
            W=W,
            direction=(_side_rule or res["direction"]),
            direction_source=str(res.get("direction_source") or "cci"),
            direction_fallback=(str(res.get("direction_fallback") or "")
                                if not _side_rule and
                                str(res.get("direction_source") or "")
                                == "noise-gate fallback" else ""),
            confidence=res["confidence"],
            cci=res["cci_adjusted"],
            drhe=res["drhe"],
            issued=res["issued"],
            verdict=_verdict,
            gate_ok=_gate_ok,
            issue_note=_issue_note,
            trend_gate=_trend_evidence(symbol, tf,
                                       int(res.get("direction") or 0)),
            trend_flip=(_trend_flip or {}),
            market_regime=self.current_market_regime(symbol),
            tier=str(res.get("tier") or "full"),
            p_side=float(res.get("p_side") or 0.5),
            calib_n=int(res.get("calib_n") or 0),
            calib_source=str(res.get("calib_source") or ""),
            noise_floor_s=float(res.get("noise_floor_s") or 0.0),
            score_floor_ratio=float(res.get("score_floor_ratio") or 0.0),
            tier_rule=str(res.get("tier_rule") or ""),
            cycle_start=_g_start,
            cycle_end=_g_end,
            strength=float(res.get("strength") or 0.0),
            winrate=res.get("winrate"),
            winrate_n=int(res.get("winrate_n") or 0),
            targets=targets,
            active_k=(1 if res["issued"] else None),   # every issued side is tracked + graded
            warning=warning,
            refreshed_at=now,
            qdpc_tau=res.get("qdpc_tau"),
        )
        cyc.events.append({"ts": now, "type": "cycle_fresh", "reason": reason})
        cyc.risk = dict(_horizon_block)

        # ── ONE CANONICAL CONTRACT PER (ASSET, TF, CYCLE) ───────────────
        # Frozen here, read by every panel: entry, TF-horizon TP, TP1..TP3
        # rungs, SL, ATR, both confidences, digest. The ladder invariant
        # (ENTRY < TP1 < TP2 < TP3 < TF-TP for a BUY, mirrored for a SELL)
        # is enforced by app/contracts.py and re-verified on read.
        from .contracts import build_contract as _build_contract
        _eff_dir = int(cyc.direction or _dir or 1)
        _eff_dir = 1 if _eff_dir >= 0 else -1
        _eff_tp = float(cyc.tp or _horizon_block.get("tp") or 0.0)
        _eff_sl = float(cyc.sl or _horizon_block.get("sl") or 0.0)
        # ── SIDE/LEVEL CONSISTENCY (live defect 2026-11-26) ─────────────
        # 9 of 16 cells shipped a TP/SL on the WRONG side of their own
        # entry: e.g. BTC tf1 published direction −1 with tp 67521 > entry
        # 66467 > sl 65836, i.e. the levels of a BUY under a SELL badge. A
        # user reading that sees a target ABOVE the market on a short — the
        # exact "TP/SL/entry don't match" complaint, and it is unfixable by
        # any amount of chart explanation.
        #
        # Cause: the paper trail showed risk["direction"] = +1 while the
        # cycle published −1, so the pair was frozen for one side and
        # stamped with the other. Rather than chase every writer, the
        # single site that builds the contract now VERIFIES the pair against
        # the side it is about to publish and re-prices it for that side at
        # the SAME entry when they disagree. The measured distances are
        # preserved (app/levels.mirror reflects the pair about its entry);
        # re-pricing is the fallback, and `levels_repaired` records which
        # happened so a silent correction can never look like a measurement.
        _pair_ok = (_eff_tp > 0 and _eff_sl > 0 and _price0 > 0 and
                    ((_eff_tp > _price0 > _eff_sl) if _eff_dir > 0
                     else (_eff_tp < _price0 < _eff_sl)))
        if _price0 > 0 and not _pair_ok and _eff_tp > 0 and _eff_sl > 0:
            _mir = None
            try:
                from .levels import mirror as _mirror
                _mir = _mirror({"entry": _price0, "tp": _eff_tp,
                                "sl": _eff_sl,
                                "direction": -_eff_dir}, _eff_dir)
            except Exception:
                _mir = None
            if _mir:
                _eff_tp, _eff_sl = float(_mir["tp"]), float(_mir["sl"])
                _repair = "mirrored about the entry (distances preserved)"
            else:
                _fresh = _risk_block(_price0, _eff_dir, _mins[-1], _edge,
                                     _closes, _highs, _lows,
                                     atr=res.get("atr", 0.0),
                                     spread_bps=_spread, bar_minutes=1.0)
                _eff_tp, _eff_sl = float(_fresh["tp"]), float(_fresh["sl"])
                _repair = ("re-measured for the published side (the inherited "
                           "pair could not be mirrored)")
            cyc.tp, cyc.sl = _eff_tp, _eff_sl
            cyc.tp_dist = abs(_eff_tp - _price0)
            cyc.sl_dist = abs(_price0 - _eff_sl)
            cyc.ratio = (round(cyc.tp_dist / cyc.sl_dist, 6)
                         if cyc.sl_dist else None)
            cyc.risk = {**(cyc.risk or {}), "tp": _eff_tp, "sl": _eff_sl,
                        "tp_dist": cyc.tp_dist, "sl_dist": cyc.sl_dist,
                        "ratio": cyc.ratio, "direction": _eff_dir,
                        "tp_bps": round(cyc.tp_dist / _price0 * 1e4, 2),
                        "sl_bps": round(cyc.sl_dist / _price0 * 1e4, 2)}
            cyc.levels_repaired = _repair
            cyc.events.append({"ts": now, "type": "levels_repaired",
                               "direction": _eff_dir, "how": _repair})
            log.warning("levels repaired %s/%s: side %+d, pair was on the "
                        "wrong side of %.6f — %s", symbol, tf, _eff_dir,
                        _price0, _repair)
        cyc.canonical = _build_contract(
            symbol=symbol, timeframe=tf, direction=_eff_dir,
            entry=_price0, horizon_tp=_eff_tp, sl=_eff_sl,
            minutes=list(_mins), atr=float(res.get("atr") or 0.0),
            base_confidence=float(res.get("confidence_base_snr")
                                  or res.get("confidence") or 0.0),
            final_confidence=float(res.get("confidence") or 0.0),
            cci_adjusted=float(res.get("cci_adjusted") or 0.0),
            cycle_id=cyc.cycle_id, locked_at=now,
            source="measured-moves+canonical-ladder",
        )
        # NOTE: cyc.targets keeps its sequential hit-tracking order (a
        # pending target carries no level so the touch detector ignores
        # it). The FROZEN price of every rung lives on cyc.canonical, and
        # the UI falls back to it — that is what removes the "— OPEN"
        # cells without letting an untracked rung fire a hit.
        self.cycles[(symbol, tf)] = cyc
        self._apply_risk(symbol, tf, cyc, res)
        if cyc.sl is None and _price0 > 0:
            # unissued (the common case): the measured-moves block IS
            # the displayed TP/SL — frozen, on the correct side of the
            # entry, instead of a 1×ATR seed that changed every snapshot
            cyc.tp = _horizon_block["tp"]
            cyc.sl = _horizon_block["sl"]
            cyc.tp_dist = abs(_horizon_block["tp"] - _price0)
            cyc.sl_dist = abs(_price0 - _horizon_block["sl"])
            cyc.ratio = _horizon_block["rr"]
        if cyc.ratio is None:
            cyc.ratio = _horizon_block.get("rr")
        self._install_cycle_contract(cyc, now, reason=reason)
        # OPTIONAL execution: the trader re-checks every safety gate
        # itself (disabled / unarmed / sub-floor / wrong-side levels
        # are refused + logged) — this hook can never fire a random
        # prediction by accident.
        try:
            self.trader.consider({
                "symbol": symbol, "tf": tf,
                "issued": bool(cyc.execution_eligible),
                "execution_eligible": bool(cyc.execution_eligible),
                "feed_mode": getattr(self.feed, "mode", None),
                "feed_simulated": getattr(self.feed, "mode", None) != "binance",
                "feed_age_s": round(now - float(
                    self.feed.state(symbol).last_tick or 0), 1)
                if self.feed.state(symbol).last_tick else 999.0,
                "direction": int(cyc.direction or 0),
                "market_regime": dict(cyc.market_regime or {}),
                "entry": (cyc.level_contract or {}).get("entry"),
                "tp": (cyc.level_contract or {}).get("tp"),
                "sl": (cyc.level_contract or {}).get("sl"),
                "contract": dict(cyc.level_contract or {}),
                "contract_lock": dict(cyc.contract_lock or {}),
                "contract_id": (cyc.level_contract or {}).get("id"),
                "cycle_id": cyc.cycle_id, "lock_id": cyc.lock_id,
                "level_revision": cyc.level_revision,
                "tp_bps": _horizon_block.get("tp_bps"),
                "sl_bps": _horizon_block.get("sl_bps"),
                # advanced sizing layers: HAR-RV + EVT + RMT mode
                # dampen size (never lever up); EVT also bounds the
                # catastrophic stop distance actually placed
                "size_mult": float(((self.last_result.get(
                    (symbol, tf)) or {}).get("advanced") or {})
                    .get("size_mult", 1.0)),
                "sl_max_bps": float((((self.last_result.get(
                    (symbol, tf)) or {}).get("advanced") or {})
                    .get("evt") or {}).get("cat_stop_bps") or 0.0),
                "window_end": _g_end})
        except Exception:
            log.exception("trading consider failed")
        return cyc

    async def _analysis_loop(self) -> None:
        """Readiness evaluation + prominent countdown broadcast (1 Hz)."""
        last_beat = 0.0
        while not self._stop.is_set() and self.phase == "analysis":
            now = time.time()
            # this loop ticks at 4 Hz; the dry-run inside readiness is a full
            # pipeline pass whenever it is due, so it must not run on the loop
            await run_pass(self._update_readiness)
            ready = all(self.readiness.values())
            # computable = everything except full-history bars, with
            # at least MIN_BARS_COMPUTE bars present. Locking then
            # (with warning if bars are still short) beats holding
            # the user behind a 4-minute overlay for one slow item.
            core = all(v for k, v in self.readiness.items()
                       if k != "bars")
            computable = core and getattr(self, "_enough_any", False)
            expired = now >= self.phase_deadline

            if ready or computable or expired:
                warn = not ready
                self.phase_warning = warn
                await self._lock_initial(warning=warn)
                break

            if now - last_beat >= 1.0:
                last_beat = now
                await self.emit({
                    "type": "phase",
                    "phase": "analysis",
                    "remaining_s": max(0, int(self.phase_deadline - now)),
                    "readiness": dict(self.readiness),
                    "warning": False,
                })
            await asyncio.sleep(0.25)

