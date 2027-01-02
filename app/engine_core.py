"""PredictionEngine core lifecycle, init, learners, brain & snapshot mixin."""
from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from .bgn import BgnSynchronizer
from .brain import BrainSystem
from .cci import CCIEngine
from .config import (
    INITIAL_ANALYSIS_MAX_SECONDS,
    SYMBOL_ORDER,
    TF_ORDER,
    TIMEFRAMES,
    TWO_TO_ONE_LANE,  # noqa: F401 (mirror-injected into engine_* satellites)
    )
from .emotion import EmotionSystem
from .feed import MarketFeed
from .formulas import (
    compute_all,
)
from .forward import ForwardTables
from .meta import MetaCombiner
from .portfolio_live import LivePortfolio
from .predlock import PredictionJournal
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
from .formulas._helpers import pearson as _pearson
from .formulas.f01_f10 import abs_changes as _abs_changes  # noqa: F401 (mirror-injected)
from .history import HistoryStore
from .historydb import HistoryDB, empty_record  # noqa: F401 (mirror-injected into engine_* satellites)
from .learning import LearningSystem
from .models import TFCycle
from .news import NewsSystem
from .settings_store import SettingsStore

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


class EngineCoreMixin:

    def __init__(
        self,
        feed: MarketFeed,
        emit: AlertEmitter,
    ) -> None:
        self.feed = feed
        self.emit = emit
        self.hist = HistoryStore()
        self.bgn = BgnSynchronizer(self.hist)
        self.cci = CCIEngine()
        self.brains = BrainSystem()
        self.emotions = EmotionSystem()
        self.news = NewsSystem()

        # --- session phase -------------------------------------------------
        self.phase = "analysis"                       # analysis -> live
        # certified-sleeve snapshot cache: (timestamp, payload) or (0, None)
        self._sleeve_cache: tuple[float, dict[str, Any] | None] = (0.0, None)
        # live paper portfolio: concurrent certified sleeves + risk caps
        self.portfolio = LivePortfolio()
        self._portfolio_bar: int = 0
        self.phase_start = time.time()
        self.phase_deadline = self.phase_start + INITIAL_ANALYSIS_MAX_SECONDS
        self.phase_warning = False
        self.locked = False
        # last traced formula pass per (symbol, tf) — advice §2.1 traces
        self.last_traces: dict[tuple[str, str], dict] = {}
        # forward expectancy tables + flat watch (advice §2.7 / §2.9)
        self.forward = ForwardTables()
        self.meta = MetaCombiner()          # §8.4 meta-combiner + §8.5 ledger
        # §11.2 agent call discipline: one call per window + hard deadline
        # (lead ≈ agent_timeout + 1.5s + formula pass, ≤2% of W → 20s at 22m)
        self._agent_cache: dict = {}
        self.agent_deadline_misses = 0     # §12 agents: deadline misses
        self.analyse_job: dict | None = None   # staged ANALYSE flow
        self._last_auto_analyse: float = 0.0   # AUTO-PREDICT cadence
        self._analyse_task: asyncio.Task | None = None
        # A manual ▶ ANALYSE must never be refused because the 45-second
        # auto pass happens to be running. A different scope is queued and
        # started the moment the running job finishes.
        self._analyse_queue: list[tuple[str, str]] = []
        # §1.1 latest-wins request ids per (symbol, tf)
        self._analyse_reqids: dict[tuple[str, str], str] = {}
        # §1.1 monotonic state version for atomic client-side discard
        self._state_version: int = 0
        # win-rate search confluence: latest finalized direction per
        # (symbol, tf) with its timestamp — the agree gate reads the
        # OTHER timeframes from the most recent completed pass
        self._last_dirs: dict[tuple[str, str], tuple[float, int]] = {}
        # HOLD POLICY: per-cell cursor for the era accountant (window
        # boundary + closed-bar index) — 16 independent (asset, tf)
        # cells, each holding one position per side-era
        self._hold_cursor: dict[tuple[str, str], dict] = {}
        self.started_at = time.time()      # §12 ops: uptime
        self.vault_last_write = 0.0        # §12 ops: vault last write
        self.build_id = ""                 # §12 ops: build id vs remote
        # hourly/daily hindsight reviews (advice §8.3)
        self.hindsight_mult: dict[tuple[str, str, int], float] = {}
        self.hindsight_changes: list[dict] = []
        # §1.1 composite keys: per (symbol, tf) — a tf-only key let
        # BTC's review stamp every asset's cadence, so ETH/BNB
        # skipped their own re-grade (the BTC-22m bleed root cause)
        self._hindsight_last: dict[tuple[str, str], float] = {}
        self._hindsight_reviewed_n: dict[tuple[str, str], int] = {}
        # fused-score history for the noise floor (advice §8.2 step 1)
        from collections import deque as _dq2
        self.score_hist: dict[tuple[str, str], _dq2] = {}
        from collections import deque as _dq
        self.flat: dict[tuple[str, str, int], _dq] = {}
        self.readiness: dict[str, bool] = {
            "bars": False,
            "formulas": False,
            "brains": False,
            "emotions": False,
            "news": False,
            "weights": False,
            "agents": True,        # optional subsystem — never blocks analysis
        }

        # --- cycles --------------------------------------------------------
        self.cycles: dict[tuple[str, str], TFCycle] = {}
        self.last_result: dict[tuple[str, str], dict[str, Any]] = {}
        # last walk-forward edge-model vote (app/edge_model.py); None when no
        # artifact is present, which keeps behaviour byte-identical
        self._edge_model: dict[str, Any] | None = None
        # display snapshots — updated ONLY at GRC cadence (spec)
        self.display_formulas: dict[tuple[str, str], dict[str, Any]] = {}
        self.display_systems: dict[tuple[str, str], dict[str, Any]] = {}
        self.last_snapshot: dict[str, Any] = {}
        self.last_grc: float = 0.0
        self.grc_count: int = 0

        # --- Part-2 cross-GRC state (rewards/learning inputs) --------------
        self.prev_comp: dict[tuple[str, str], dict[int, float]] = {}
        self.prev_brain_signals: dict[tuple[str, str], list[float]] = {}
        self.prev_emotions: dict[tuple[str, str], tuple[dict, dict, float]] = {}
        self.prev_cci_dir: dict[tuple[str, str], int] = {}
        self.prev_physics: dict[tuple[str, str], dict[int, float]] = {}
        self.brain_weight_adj: dict[tuple[str, str], dict[int, float]] = {}
        # brain.md §6: brain vote fusion weight = 0.25 × hindsight
        # multiplier clip(1 + 0.25·z, 0.25, 1.5); 0 when absent
        self._fw_hindsight: dict[tuple[str, str], float] = {}
        self._fw_last_vote: dict[tuple[str, str], float] = {}
        self._last_raws: dict[tuple[str, str], dict] = {}
        self._calib_pending: dict[tuple[str, str], float] = {}
        # PART 4 (2026-12-13) — adaptive source-cell direction router
        # (app/meta_label.py): OFF-only side flips, never a drop
        from .meta_label import source_router
        self._src_router = source_router()
        # last realised move already counted in the calibration rings, so the
        # two grading paths cannot book the same window twice
        self._calib_done: dict[tuple[str, str], float] = {}
        # RL controllers (error-finder + issue bandit) + tracer last value
        from .rlsys import get_rl
        self.rl = get_rl()
        self._tracer_last: dict[tuple[str, str], float] = {}
        # RL deepening: per-(asset,tf) window state / chosen Q-mix /
        # bandit context from the latest compute, frozen into the lock
        self._rl_state: dict[tuple[str, str], dict[str, str]] = {}
        self.news_polarity: deque[float] = deque(maxlen=30)
        self._market_cache: dict[str, dict] = {}
        self._market_cache_ts: float = 0.0

        # --- Part-4 learning / agents / history ---------------------------
        self.learning = LearningSystem()
        self.agents = SettingsStore()
        from .auditor import FormulaAuditor
        self.auditor = FormulaAuditor()
        from .ledger import SettlementLedger
        self.ledger = SettlementLedger()
        # SEALED PREDICTIONS: ANALYSE writes one immutable lock per window,
        # the tick loop grades it, and the settlement feeds the learners.
        # This is the user-visible "prediction lock" (app/predlock.py).
        self.predlocks = PredictionJournal()
        self._last_lock_settle = 0.0
        self._thoughts: dict[str, list[dict]] = {}
        self._load_thoughts()
        # honest confidence: isotonic map confidence → P(win), fed by the
        # ledger's own settled rows (app/calib.py)
        from .calib import calibrator
        self.calib = calibrator()
        # WR-TIER GATE (abstention feature 2026-12-10): the R:R-
        # conditioned calibrator the tier buttons read, the per-cell
        # context stashed by start_analyse, and the geometry each cell's
        # last passed gate selected (so settlement observes the SAME
        # ratio the trade ran at).  OFF by default — continuous mode.
        from .calib import continuous_calibrator, tier_calibrator
        self.tier_calib = tier_calibrator()
        # PART 3 (2026-12-13) — OFF/ON decoupling: abstention=false
        # settles observe THIS calibrator (own store), never calib /
        # tier_calib, so an OFF-floor run cannot move the ON receipt
        # (tests/test_part3_decouple.py pins the md5s).
        self.continuous_calib = continuous_calibrator()
        # which modes have written state this process (stop() routes
        # the persistence files by these flags)
        self._mode_seen = {"on": False, "off": False}
        self._analyse_ctx: dict = {}
        self._tier_rr: dict = {}
        # composite edge score S of the last passed tier gate per
        # (symbol, tf) — carried to settlement so the empirical
        # cutoff's walk rows store the same score the gate ranked on
        self._tier_s: dict = {}
        # optional Binance execution (disabled unless the user enables
        # + arms it in Settings — see app/trading.py safety doctrine)
        from .trading import Trader
        self.trader = Trader()
        # probability-forecast audit: every window's predicted
        # P(target-before-stop) is remembered and graded against the
        # realised first touch at settlement — the probability system
        # itself gets an accuracy score, not just the direction.
        self._conf_hist: dict = {}
        self._prob_pred: dict = {}
        self._prob_audit = {"n": 0, "sum_pred": 0.0, "tp_first": 0,
                            "brier_sum": 0.0,
                            # Stage-1 post-fix rows (nearest graded
                            # barrier, P(target|touch)) — see the v2
                            # counters in the settle audit below
                            "n_v2": 0, "sum_pred_v2": 0.0,
                            "tp_first_v2": 0, "brier_sum_v2": 0.0}
        self._load_prob_audit()
        self.locks: dict[tuple[str, str], dict] = {}   # frozen signals
        self._load_locks()
        self.last_window_ts = time.time()              # watchdog anchor
        self.historydb = HistoryDB()
        self.last_agent_signal: dict[str, Any] = {}
        self.last_grc_signals: dict[tuple[str, str], dict] = {}

        self._tasks: list[asyncio.Task] = []
        self._busy = asyncio.Lock()
        # readiness dry-run bookkeeping (see _update_readiness): attempt count,
        # next allowed attempt, and the last measured failure
        self._readiness_tries = 0
        self._readiness_next_at = 0.0
        self._readiness_error = ""
        self.grc_started_at = 0.0
        self.grc_ms: float | None = None
        self.grc_profile: dict[str, float] = {}
        # Probability-Branches replay cache: the empirical first-touch scan
        # is O(history x window) and was 32% of every snapshot build (the
        # single biggest reason /api/snapshot took ~2 s). Keyed on the
        # window's own signature, so a new cycle/bar/price move recomputes.
        self._branch_cache: dict[tuple, tuple] = {}
        self._stop = asyncio.Event()

    async def start(self) -> None:
        self.cci.load()
        # brain.md B-11 / Audit A1: FlyWire connectome restore/load/download is
        # gated behind explicit opt-in (P11_ENABLE_FLYWIRE=1) so cold boot stays
        # fast and zero-weighted subsystems do not stall startup.
        from .flywire import flywire_enabled as _fw_on
        if _fw_on():
            try:
                import asyncio as _aio
                _aio.get_running_loop().create_task(
                    _aio.to_thread(self.brains.fw.ensure))
            except Exception:
                log.exception("flywire ensure failed")
        else:
            log.info("flywire disabled (pytest default or P11_ENABLE_FLYWIRE=0)")
        # Section 10: learned weights/brain state resume from the JSON file
        self.learning.load_state(engine=self, brains=self.brains)
        try:
            self.historydb.compress_old()
        except Exception:
            log.exception("history retention pass failed")
        await self._initialize_subsystems()
        self._tasks.append(asyncio.create_task(self._analysis_loop()))
        self._tasks.append(asyncio.create_task(self._tick_loop()))

    async def stop(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        # PART 3 persistence routing: ON writes the shipped state
        # files; a pure-OFF process must not touch them (the OFF
        # calibrator/brain save themselves at their own observe/save
        # sites — cci gets the OFF path only, physics/learning state
        # is ON-scoring state and stays unwritten in a pure-OFF run).
        _seen = getattr(self, "_mode_seen", None) or {"on": True}
        if _seen.get("on", True):
            self.cci.save()
            self.learning.save(self)
        if _seen.get("off"):
            self.cci.save(path=os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "data", "cci_state_continuous.json"))

    async def _initialize_subsystems(self) -> None:
        # wait for the feed to deliver history
        try:
            await asyncio.wait_for(self.feed.ready.wait(), timeout=60)
        except TimeoutError:
            log.warning("feed not ready within 60s; computing with what exists")
        self.brains.initialize()
        self.emotions.initialize()
        self.news.initialize()
        self.readiness["brains"] = self.brains.ready
        self.readiness["emotions"] = self.emotions.ready
        self.readiness["news"] = self.news.ready
        # bootstrap warm-up: replay the real backfill through the record
        # path so every baseline ring (sigma/tau/SS/R, emotion lag rings)
        # has its first samples IMMEDIATELY — otherwise the first ~5 GRCs
        # (hours at tf3/tf4) show 0.00 for every gated formula (the user's
        # 'most formulas are 0' report). Same tape, no invented data; the
        # reward path is inert (move == 0), so accuracy rings stay clean.
        await asyncio.get_event_loop().run_in_executor(
            None, self._warmup_baselines)

    def _warmup_baselines(self, passes: int = 6) -> None:
        """Replay SLIDING windows of the real backfill through the record
        path so baseline rings hold VARIETY (a static tape gives std≈0,
        which gated F6/F7/F9/F31 to 0.00 even with 'enough' samples)."""
        from .models import FormulaContext
        for symbol in SYMBOL_ORDER:
            st = self.feed.state(symbol)
            closes, times = list(st.closes), list(st.times)
            opens = list(st.opens) if st.opens else list(closes)
            highs = list(st.highs) if st.highs else list(closes)
            lows = list(st.lows) if st.lows else list(closes)
            volumes = list(st.volumes)
            if len(closes) < 30:
                continue
            for tf in TF_ORDER:
                W = TIMEFRAMES[tf]["minutes"]
                for i in range(passes):
                    end = len(closes) - 1 - i * max(1, W // 4)
                    start = end - W
                    if start < 1:
                        break
                    try:
                        ctx = FormulaContext(
                            symbol=symbol, tf=tf, W=W,
                            P=closes[start:end + 1],
                            V=volumes[start:end + 1],
                            T=times[start:end + 1],
                            hist=self.hist,
                            O=opens[start:end + 1],
                            H=highs[start:end + 1],
                            L=lows[start:end + 1],
                        )
                        self._attach_flow(ctx)
                        compute_all(ctx, record=True)
                    except Exception:
                        log.exception("warm-up %s/%s pass %d failed",
                                      symbol, tf, i)
            # emotion lag rings (pidx/octo/dpi/nsp) are written by the
            # compute_asset record path — two passes so E18's lag comparator
            # exists from the first render instead of returning 0.00
            for _ in range(2):
                try:
                    self.compute_asset(symbol, record=True)
                except Exception:
                    log.exception("warm-up compute failed for %s", symbol)

    def observe_source_outcome(self, source: str, tf: str,
                               raw_win: bool) -> None:
        """Part 4 seam: report a settled trade's RAW published-side
        outcome to the source-cell router (harnesses after their own
        settle; live from note_settlement).  `raw_win` must be the
        un-flipped call's outcome — if the shipped side was the
        router's flip, pass the inverse of the settle result."""
        r = getattr(self, "_src_router", None)
        if r is not None:
            r.observe(source, tf, bool(raw_win))

    def _corelation_dict(self, symbol: str, tf: str) -> dict:
        """System Co-relation network: shared Pearson + Spearman matrix across
        subsystem series. Uses live 50-GRC rings once populated (>=3 samples),
        warm-seeded from real lake.db 1h bars when cold so edges never render 0."""
        def _rank(vs: list[float]) -> list[float]:
            order = sorted(range(len(vs)), key=lambda i: vs[i])
            rk = [0.0] * len(vs)
            for pos, idx in enumerate(order):
                rk[idx] = float(pos)
            return rk

        def _spearman(xs: list[float], ys: list[float]) -> float:
            if len(xs) < 3 or len(ys) < 3:
                return 0.0
            return _pearson(_rank(xs), _rank(ys))

        def series(name: str) -> list[float]:
            return list(self.hist.ring(self.hist.tf_key(symbol, tf, name), 50))

        local = {
            "DB-1": series("corr_db0"), "DB-2": series("corr_db1"),
            "DB-3": series("corr_db2"), "DB-4": series("corr_db3"),
            "EMOTION": series("corr_em"), "PHYSICS": series("corr_ph"),
            "CORE": series("corr_cci"),
        }
        source = "live_50grc"
        n_live = max((len(v) for v in local.values()), default=0)
        if n_live < 3:
            # Warm-seed causal proxy series from real lake.db 1h OHLCV (never fake)
            try:
                import sqlite3 as _sq
                from pathlib import Path as _P
                _db = _P(__file__).resolve().parents[1] / "data" / "market_store" / "lake.db"
                _sym_pair = f"{symbol.upper()}USDT"
                _mkt = "spot" if symbol.upper() == "PAXG" else "futures_um"
                if _db.exists():
                    _con = _sq.connect(str(_db))
                    try:
                        _rows = list(reversed(_con.execute(
                            "SELECT close, high, low, volume, taker_buy_base FROM bars "
                            "WHERE symbol=? AND market=? AND interval='1h' "
                            "ORDER BY open_time_ms DESC LIMIT 90",
                            (_sym_pair, _mkt),
                        ).fetchall()))
                    finally:
                        _con.close()
                    if len(_rows) >= 60:
                        _c = [float(r[0]) for r in _rows]
                        _h = [float(r[1]) for r in _rows]
                        _l = [float(r[2]) for r in _rows]
                        _v = [float(r[3]) for r in _rows]
                        _tb = [float(r[4] or 0.0) for r in _rows]
                        _ret = [(_c[i] / _c[i - 1] - 1.0) if _c[i - 1] > 0 else 0.0 for i in range(1, len(_c))]
                        _m5 = [(_c[i] / _c[i - 5] - 1.0) if _c[i - 5] > 0 else 0.0 for i in range(5, len(_c))]
                        _m12 = [(_c[i] / _c[i - 12] - 1.0) if _c[i - 12] > 0 else 0.0 for i in range(12, len(_c))]
                        _rng = [(_h[i] - _l[i]) / _c[i] if _c[i] > 0 else 0.0 for i in range(1, len(_c))]
                        _ofi = [((2.0 * _tb[i] - _v[i]) / _v[i]) if _v[i] > 0 else 0.0 for i in range(1, len(_c))]
                        _vol = [_v[i] / max(1e-9, sum(_v[max(0, i - 12):i]) / max(1, min(12, i))) for i in range(1, len(_c))]
                        _k = 50
                        local = {
                            "DB-1": _ret[-_k:],
                            "DB-2": _m5[-_k:],
                            "DB-3": _m12[-_k:],
                            "DB-4": _ofi[-_k:],
                            "EMOTION": _rng[-_k:],
                            "PHYSICS": _vol[-_k:],
                            "CORE": [(_m5[-_k + i] + _ofi[-_k + i]) * 0.5 for i in range(_k)],
                        }
                        source = "lake_warm_seed"
            except Exception as _sexc:
                _silence_rec("engine:3414", _sexc)
        edges: list[dict] = []
        redundant: list[dict] = []
        keys = list(local)
        max_n = 0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                xs, ys = local[a], local[b]
                n = min(len(xs), len(ys))
                if n >= 3:
                    max_n = max(max_n, n)
                    corr = _pearson(xs[-n:], ys[-n:])
                    sp = _spearman(xs[-n:], ys[-n:])
                    edges.append({"a": a, "b": b, "corr": round(corr, 4), "spearman": round(sp, 4), "n": n})
                    if abs(corr) >= 0.70:
                        redundant.append({"a": a, "b": b, "rho": round(corr, 4)})
        return {
            "source": source,
            "n": max_n,
            "redundant_pairs": redundant,
            "nodes": [
                {"id": "DB-1", "kind": "brain"}, {"id": "DB-2", "kind": "brain"},
                {"id": "DB-3", "kind": "brain"}, {"id": "DB-4", "kind": "brain"},
                {"id": "EMOTION", "kind": "emotion"},
                {"id": "PHYSICS", "kind": "physics"},
                {"id": "CORE", "kind": "core"},
                {"id": "AGENT-G", "kind": "agent", "ready": False},
                {"id": "AGENT-L", "kind": "agent", "ready": False},
            ],
            "edges": edges,
        }

    def _sibling_dirs(self, symbol: str, exclude_tf: str) -> dict:
        """Other timeframes' latest directions for the agree gate
        (stale entries >30 min ignored — a silent sibling never vetoes)."""
        now = time.time()
        out = {}
        for (s, t), (ts, d) in list(
                (getattr(self, "_last_dirs", None) or {}).items()):
            if s == symbol and t != exclude_tf and now - ts <= 1800:
                out[t] = int(d)
        return out

    def _sig_weight(self) -> float:
        """Signature voter weight: STRICT floor 0.15 until >=500
        walk-forward graded samples prove accuracy > 52% (user
        directive) — then it may earn 0.6, never more."""
        try:
            n = hits = 0
            for s in SYMBOL_ORDER:
                for t in TF_ORDER:
                    ring = list(self.hist.ring(
                        self.hist.tf_key(s, t, "adv_sig"), 600))
                    n += len(ring)
                    hits += sum(ring)
            if n >= 500 and hits / n > 0.52:
                return 0.6
        except Exception as _sexc:
            _silence_rec("engine:3473", _sexc)
        return 0.15

    def _adv_weight_scales(self, symbol: str, tf: str) -> dict:
        """SIGNED per-module scales from each module's own
        walk-forward accuracy ring for THIS asset+TF — the same
        rule for every asset, timeframe and module (nothing is
        special, nothing is hard-coded):
          acc 65% -> +1.5x, acc 50% -> +0.5x (neutral floor),
          acc 35% -> -1.5x (anti-predictive: votes flipped).
        s = clamp((acc - 0.5) * 6, -1.5, 1.5), magnitude floored
        at 0.5 so every voter keeps voting; arms at n>=40 graded
        samples, before that the module votes raw at scale +1.
        Signature joins the same rule once the engine-wide
        adv_sig count reaches the user-mandated 500 graded
        samples; until then it stays at its floor weight, raw."""
        scales: dict[str, float] = {}
        try:
            sig_ready = False
            try:
                _sn = sum(len(list(self.hist.ring(self.hist.tf_key(
                    s2, t2, "adv_sig"), 600)))
                    for s2 in SYMBOL_ORDER for t2 in TF_ORDER)
                sig_ready = _sn >= 500
            except Exception:
                sig_ready = False
            for mod in ("kalman", "fracdiff", "bocpd", "entropy",
                        "ou_hurst", "jumps", "pairs_ou", "wavelet",
                        "rmt_residual", "signature"):
                if mod == "signature" and not sig_ready:
                    continue
                ring = list(self.hist.ring(
                    self.hist.tf_key(symbol, tf, f"adv_{mod}"), 600))
                if len(ring) >= 40:
                    acc = sum(ring) / len(ring)
                    # deadband 47-53%: inside it the estimate is
                    # within noise of a coin flip — keep the raw
                    # sign at floor weight instead of flipping on
                    # noise. Outside it, scale/flip by evidence.
                    if acc < 0.47:
                        scales[mod] = -max(0.5, min(
                            1.5, abs((acc - 0.5) * 6.0)))
                    elif acc > 0.53:
                        scales[mod] = max(0.5, min(
                            1.5, (acc - 0.5) * 6.0))
                    else:
                        scales[mod] = 0.5
        except Exception as _sexc:
            _silence_rec("engine:3521", _sexc)
        return scales

    def _adv_blend_k(self, symbol: str, tf: str) -> float:
        """Scale-matched blend coefficient for the advanced vote:
        0.6 * median|score| of the last 60 windows, bounded
        [0.04, 0.15] (0.08 before any history) — the vote spans
        +/-1 while CCI scores live in +/-0.1..0.3, so a flat
        coefficient would let one layer outweigh the whole score."""
        hist = [abs(v) for v in
                (self.score_hist.get((symbol, tf), []) or [])
                if v is not None]
        if len(hist) >= 10:
            ordered = sorted(hist)
            med = ordered[len(ordered) // 2]
            return max(0.04, min(0.15, 0.6 * med))
        return 0.08

    def _advanced_for(self, symbol: str, tf: str, ctx) -> dict:
        """Advanced mathematics layer (app/advanced.py) — computed
        once per (asset, TF, bar); failures degrade to a neutral
        block, never to a crashed prediction."""
        try:
            cache = getattr(self, "_adv_cache", None)
            if cache is None:
                cache = self._adv_cache = {}
            st = self.feed.state(symbol)
            key = (symbol, tf, len(st.closes or []),
                   (st.times or [0])[-1] if st.times else 0)
            if key in cache:
                return cache[key]
            from .advanced import advanced_block, rmt_block
            others = {}
            series = {}
            for s2 in SYMBOL_ORDER:
                st2 = self.feed.state(s2)
                closes = list(st2.closes or [])
                series[s2] = closes
                if s2 != symbol:
                    others[s2] = closes
            rmt_cache = getattr(self, "_rmt_cache", None)
            if rmt_cache is None:
                rmt_cache = self._rmt_cache = {}
            rkey = int(time.time() // 60)
            if rkey not in rmt_cache:
                rmt_cache.clear()
                rmt_cache[rkey] = rmt_block(series)
            blk = advanced_block(
                symbol, tf, ctx, others=others,
                full_closes=series.get(symbol) or list(ctx.P or []),
                sig_weight=self._sig_weight(), rmt=rmt_cache[rkey],
                weight_scales=self._adv_weight_scales(symbol, tf),
                minutes=int(TIMEFRAMES[tf]["minutes"]))
            cache.clear()
            cache[key] = blk
            last = getattr(self, "_adv_last", None)
            if last is None:
                last = self._adv_last = {}
            last[(symbol, tf)] = blk
            return blk
        except Exception:
            log.exception("advanced block failed %s/%s", symbol, tf)
            return {"vote": 0.0, "signs": {}, "modules": {},
                    "soft_gate": 1.0, "rqa_mult": 1.0, "har_rv": {},
                    "evt": {}, "rmt": None, "size_mult": 1.0,
                    "weights": {}}

    def advanced_history(self, symbol: str, tf: str) -> dict:
        """Per-module walk-forward accuracy (adv_* rings) — the
        honest scoreboard for the advanced layer: every module
        report its settled sample count and hit rate, and the
        adaptive weight scale the engine currently applies."""
        mods = {}
        try:
            scales = self._adv_weight_scales(symbol, tf)
            for mod in ("kalman", "fracdiff", "bocpd", "entropy",
                        "ou_hurst", "jumps", "pairs_ou", "wavelet",
                        "rmt_residual", "signature"):
                ring = list(self.hist.ring(self.hist.tf_key(
                    symbol, tf, f"adv_{mod}"), 600))
                n = len(ring)
                mods[mod] = {
                    "n": n,
                    "acc": (round(sum(ring) / n, 4) if n else None),
                    "scale": round(scales.get(mod, 1.0), 3)}
            sig_n = len(list(self.hist.ring(self.hist.tf_key(
                symbol, tf, "adv_sig"), 600)))
            cq = list(self.hist.ring(self.hist.tf_key(
                symbol, tf, "conf_q"), 400))
            return {"symbol": symbol, "tf": tf, "modules": mods,
                    "signature_samples": sig_n,
                    "signature_floor": sig_n < 500,
                    "conformal": {"q_bps": (round(cq[-1] * 1e4, 1)
                                            if cq else None),
                                  "n": len(cq)}}
        except Exception:
            log.exception("advanced_history failed")
            return {"symbol": symbol, "tf": tf, "modules": {},
                    "signature_samples": 0, "signature_floor": True,
                    "conformal": {"q_bps": None, "n": 0}}

    def _learners(self, symbol: str, tf: str, ctx) -> dict:
        """§8.6: edge guard (flat windows), temporal twin (segmented vs
        single-leg variance), BOCPD run-length clock (hazard 1/14), Hawkes
        boundary intensity of lock flips/vetoes."""
        P = list(ctx.P)
        out: dict[str, Any] = {}
        # edge guard: price sitting at one point
        if len(P) >= 10:
            rng = (max(P[-10:]) - min(P[-10:])) / (abs(P[-1]) + 1e-12)
            out["edge_guard"] = {
                "flat": bool(rng < 0.0004),
                "range_bps": round(rng * 1e4, 2),
                "reason": ("flat window — price sitting at one point; "
                           "the contest is a coin flip with costs"
                           if rng < 0.0004 else
                           f"range {rng * 1e4:.1f} bps over last 10 bars"),
            }
        # temporal twin: one W-leg vs split A+B with the covariance term
        if len(P) >= 12:
            r = [(P[i] - P[i - 1]) / P[i - 1] for i in range(1, len(P))]
            half = max(3, len(r) // 2)
            ra, rb = r[:half], r[half:]
            var_a = float(np_var(ra))
            var_b = float(np_var(rb))
            sa, sb = var_a ** 0.5, var_b ** 0.5
            rho = _pearson(ra, rb) if len(ra) == len(rb) and len(ra) > 2 else 0.0
            var_seg = var_a + var_b + 2 * rho * sa * sb
            var_whole = float(np_var(r))
            out["temporal_twin"] = {
                "var_single_leg": round(var_whole, 10),
                "var_segmented": round(var_seg, 10),
                "rho": round(rho, 4),
                "decay_spread": round(var_whole - var_seg, 10),
                "note": ("var_W = var_A + var_B + 2ρσ_Aσ_B — the spread is "
                         "the volatility-decay signal; only the real "
                         "contest leg ever settles"),
            }
        # BOCPD run-length clock, hazard 1/14 windows
        ring = list(self.hist.ring(self.hist.tf_key(symbol, tf, "bocpd_r"), 64))
        last_move = (P[-1] - P[-2]) / P[-2] if len(P) >= 2 and P[-2] else 0.0
        # hazard h = 1/14: posterior run length updates on surprise
        h = 1.0 / 14.0
        surprise = abs(last_move) / (float(np_var([ (P[i]-P[i-1])/P[i-1] for i in range(1, len(P)) ])) ** 0.5 + 1e-12) if len(P) > 3 else 0.0
        rl = (ring[-1] if ring else 0.0)
        if surprise > 2.5:
            rl = 0.0                      # change point
        else:
            rl = min(64.0, rl + 1.0)
        r2 = self.hist.ring(self.hist.tf_key(symbol, tf, "bocpd_r"), 64)
        r2.append(rl)
        out["bocpd"] = {"run_length_windows": int(rl),
                        "hazard": round(h, 4),
                        "surprise_z": round(surprise, 3),
                        "note": "hazard 1/14 — a jump > 2.5σ resets the clock"}
        # Hawkes boundary intensity of recent lock flips/vetoes
        # (in-memory event list — the hist Ring only appends)
        evs = getattr(self, "_hawkes_events", None)
        if evs is None:
            evs = self._hawkes_events = {}
        key = (symbol, tf)
        now = time.time()
        evs.setdefault(key, []).append(now)
        evs[key] = [t for t in evs[key] if now - t < 3600][-32:]
        tau = 600.0
        lam = sum(math.exp(-(now - t) / tau) for t in evs[key]) / tau
        out["hawkes"] = {"intensity": round(lam, 6),
                         "events_1h": len(evs[key]),
                         "note": "Σ exp(−Δt/τ)/τ over boundary events, τ=600s"}
        return out

    async def _apply_agents(self, symbol: str, res_pack: dict[str, dict]) -> None:
        """Stage 8 LLM agent runtime removed in Step 3 cleanup (app/agents.py deleted).

        Runs the mandatory Section-16 double-check and display sync with a neutral
        agent signal so `res["double_check"]` and `display_systems` stay in lockstep.
        """
        sig = {"direction": 0, "confidence": 0.0, "weight": 0.0, "source": "removed", "insight": ""}
        self.last_agent_signal = sig
        gd = float(sig.get("confidence") or 0.0)
        g_dir = int(sig.get("direction") or 0)
        gw = float(sig.get("weight") or 0.0)
        for tf in TF_ORDER:
            res = res_pack.get(tf)
            if not res:
                continue
            from . import mandate_cfg as _mcfg_g
            _md_lock = (_mcfg_g.cfg(symbol) is not None and _mcfg_g.allows(symbol, tf))
            fv = self._fw_last_vote.get((symbol, tf), 0.0)
            res["agent"] = {
                "direction": g_dir, "confidence": round(gd, 4),
                "weight": round(gw, 5), "source": "removed",
                "insight": "", "warning": "",
            }
            votes = {
                "pcv": 1 if res.get("pcv", 0.0) > 0 else (-1 if res.get("pcv", 0.0) < 0 else 0),
                "agent": 0,
                "brain": (int(np.sign(fv)) if fv else int(res.get("brain", {}).get("polarity", 0))),
            }
            dc = self.cci.double_check(res["direction"], res["confidence"], votes)
            if dc["label"] == "mixed":
                dc["message"] = "MIXED SIGNALS"
            res["double_check"] = dc
            if not dc["issued"]:
                res["tier"] = "full"
                res["degraded_evidence"] = True
                res["issue_note"] = str(res.get("issue_note") or "") + "; mixed votes; risk accepted"
            _dc_before = float(res.get("confidence") or 0.0)
            res["confidence"] = dc["confidence"]
            if abs(float(dc["confidence"]) - _dc_before) > 1e-9:
                res.setdefault("conf_trace", []).append({
                    "stage": "4-vote double-check",
                    "before": round(_dc_before, 4),
                    "after": round(float(dc["confidence"]), 4),
                    "why": str(dc.get("label") or ""),
                })
            if dc["label"] == "overridden" and not _md_lock:
                res["direction"] = dc["direction"]
            if not _md_lock:
                self.prev_cci_dir[(symbol, tf)] = int(res.get("direction") or 0)
            self.last_result[(symbol, tf)] = res
            disp = self.display_systems.get((symbol, tf))
            if disp is not None:
                disp["agent"] = res.get("agent")
                disp["direction"] = res["direction"]
                disp["confidence"] = round(float(res["confidence"]), 4)
                disp["issued"] = bool(res.get("issued"))
                disp["double_check"] = dc
                if res.get("ladder"):
                    disp["ladder"] = dict(res["ladder"])
                disp["lock"] = dict(self.locks.get((symbol, tf)) or {})
        return

    async def override(self, symbol: str, tf: str) -> bool:
        if symbol not in SYMBOL_ORDER or tf not in TF_ORDER:
            return False
        if self.phase != "live":
            return False
        async with self._busy:
            now = time.time()
            res = self._event_result(symbol, tf)
            self.last_result[(symbol, tf)] = res
            self.fresh_cycle(symbol, tf, now, res, reason="manual_override")
            await self.emit({
                "type": "event",
                "kind": "override",
                "symbol": symbol,
                "tf": tf,
                "cycle_end": self.cycles[(symbol, tf)].cycle_end,
                "ts": now,
            })
            await self._broadcast_full("override")
        return True

    def _brain_live(self) -> dict:
        """One source of truth for the brain chip, read live every snapshot.

        `state` is the component's own state machine (absent | building |
        ready); the per-(asset,tf) display copy can lag by a GRC, so a chip
        driven from it reports "offline" over a loaded connectome. The chip
        text always comes from the component (`fw.chip()`), and the grace
        fields let the UI hold a green chip through a rebuild rather than
        flashing red.
        """
        fw = getattr(getattr(self, "brains", None), "fw", None)
        if fw is None:
            return {"state": "absent", "ready": False,
                    "chip": {"kind": "absent", "text": "brain — not wired"},
                    "pass_age_s": None, "load_ms": None}
        age = (round(time.time() - fw.last_pass_at, 1)
               if getattr(fw, "last_pass_at", 0) else None)
        return {
            "state": fw.state,
            "ready": fw.state == "ready",
            "chip": fw.chip(),
            "pass_age_s": age,
            "pass_ms": getattr(fw, "last_pass_ms", None),
            "load_ms": getattr(fw, "load_ms", None),
            "neurons": (fw.meta or {}).get("neurons"),
            "last_error": (fw.last_error or "")[:200] if fw.last_error else "",
        }

    def heal(self) -> dict:
        """Repair the parts that used to need a manual restart.

        * flywire state == absent  -> re-run ensure() on a worker thread
          (the load itself is 8.5 s of CPU: doing it on the event loop used
          to freeze the whole app, which is what the UI reported as
          "engine offline").
        * brain pass stalled       -> tell the pass thread to re-arm.

        Returns a small report so /api/health can show what was done.
        """
        out: dict[str, Any] = {"at": time.time()}
        from .flywire import flywire_enabled as _fw_on
        if not _fw_on():
            fw_opt = getattr(getattr(self, "brains", None), "fw", None)
            out["brain_state"] = getattr(fw_opt, "state", "absent") if fw_opt is not None else "absent"
            out["action"] = "flywire-disabled"
            return out
        fw = getattr(getattr(self, "brains", None), "fw", None)
        if fw is not None:
            out["brain_state"] = fw.state
            out["pass_age_s"] = (round(time.time() - fw.last_pass_at, 1)
                                 if getattr(fw, "last_pass_at", 0) else None)
            th = getattr(self, "_fw_heal_thread", None)
            # "building" is not a healthy state — it is an UNPROVEN one. Ask
            # the component whether the attempt is still alive; this is what
            # turns a silent, killed or wedged build into an automatic retry
            # instead of an indefinite "brain offline — vote withheld".
            if fw.state == "building":
                try:
                    sup = fw.supervise()
                    out["supervise"] = sup
                    out["action"] = ("flywire-build-" + str(sup.get("action")))
                except Exception as exc:      # pragma: no cover - defensive
                    out["supervise"] = {"error": repr(exc)[:200]}
                    out["action"] = "supervise-failed"
            elif fw.state == "absent" and (th is None or not th.is_alive()):
                def _load() -> None:
                    try:
                        fw.ensure()
                    except Exception:
                        log.exception("flywire self-heal failed")
                self._fw_heal_thread = threading.Thread(
                    target=_load, name="flywire-heal", daemon=True)
                self._fw_heal_thread.start()
                out["action"] = "flywire-ensure-thread-started"
            elif (fw.state == "ready" and out["pass_age_s"] is not None
                  and out["pass_age_s"] > 120):
                try:
                    fw._start_pass_thread()
                    out["action"] = "brain-pass-rearmed"
                except Exception as exc:      # pragma: no cover - defensive
                    out["action"] = f"pass-rearm failed: {exc!r}"
            else:
                out.setdefault("action", "none")
        return out

    def _refresh_flywire_display(self) -> None:
        """Display must never LIE about the brain: the connectome can
        hot-swap in BETWEEN GRC passes, and the user saw 'brain absent'
        on the dashboard while the brain tab showed ready. On every
        snapshot read, any display entry whose flywire state disagrees
        with the live component is re-evaluated (a vote costs ~5 ms)."""
        fw = self.brains.fw
        ready_now = fw.state == "ready"
        for (sym, tf), disp in self.display_systems.items():
            brain = disp.get("brain")
            if brain is None:
                continue
            f = brain.get("flywire")
            cur = bool(f and f.get("ready"))
            if cur == ready_now:
                continue
            fresh = self.brains._flywire_eval(
                sym, tf, self._last_raws.get((sym, tf)))
            brain["flywire"] = fresh
            self._fw_last_vote[(sym, tf)] = float(fresh.get("vote") or 0.0)
            tk = (disp.get("ticks") or {}).get("brain")
            if tk is not None:
                tk["flywire"] = {
                    "on": abs(float(fresh.get("vote") or 0.0)) > 1e-6,
                    "v": fresh.get("vote"),
                    "ready": bool(fresh.get("ready")),
                }

    def _sleeve_route_evidence(self, symbol: str, tf: str) -> dict:
        """Stage-2.4 split-edge routing evidence (subsystem-4A).

        The three measured inputs worth_the_trade uses to pick the
        sleeve route: the best OPEN certified sleeve for this asset
        (sleeves.py registry), the spillover composite (spillover.py),
        and the institutional + dark-pool combined signal
        (hedgefund.py). Every section is optional and self-guarded —
        missing evidence narrows the route, never fails the card.
        """
        ev: dict = {}
        try:
            from .sleeves import load_registry as _lsr
            _best = None
            for _s in (_lsr() or {}).get("sleeves") or []:
                if _s.get("asset") != symbol or _s.get("status") != "open":
                    continue
                if (_best is None or
                        float(_s.get("net_ev_bps") or 0.0) >
                        float(_best.get("net_ev_bps") or 0.0)):
                    _best = _s
            if _best:
                _fam = str(_best.get("family") or "")
                ev["asset_sleeve"] = (
                    "relative-value" if any(
                        _k in _fam for _k in
                        ("ratio", "relstrength", "basket", "spillover"))
                    else "hedged")
                ev["sleeve_id"] = _best.get("sleeve_id")
        except Exception as _sexc:
            _silence_rec("engine:8015", _sexc)
        try:
            from .spillover import score as _spill
            _st = self.feed.state(symbol)
            _so = _spill(list(_st.closes or []),
                         list(_st.highs or _st.closes or []),
                         list(_st.lows or _st.closes or []),
                         list(_st.volumes or []),
                         bar_minutes=1.0)
            if _so.get("available"):
                ev["spillover_dir"] = int(_so.get("direction") or 0)
                ev["spillover_score"] = float(_so.get("score") or 0.0)
        except Exception as _sexc:
            _silence_rec("engine:8028", _sexc)
        try:
            from .hedgefund import combined_signal as _hf_comb
            from .hedgefund import dark_pool_flow as _hf_dp
            from .hedgefund import institutional_flow as _hf_if
            _hf_ctx = self.build_ctx(symbol, tf)
            _ifr = float((_hf_if(_hf_ctx) or {}).get("value") or 0.0)
            _dpad = float((_hf_dp(_hf_ctx) or {}).get("value") or 0.0)
            ev["hedge_signal"] = float(_hf_comb(_ifr, _dpad, 0.0))
        except Exception as _sexc:
            _silence_rec("engine:8038", _sexc)
        return ev

    def sleeve_block(self, now: float | None = None) -> dict:
        from .engine_snapshot import sleeve_block as _sleeve_block
        return _sleeve_block(self, now)

    def current_market_regime(self, symbol: str) -> dict | None:
        """Classify one asset's latest tape; flat/range is never an entry cue."""
        try:
            from .regime import classify_tape
            st = self.feed.state(symbol)
            return classify_tape(
                list(st.closes or []),
                highs=list(st.highs or []) or None,
                lows=list(st.lows or []) or None,
                volumes=list(getattr(st, "volumes", None) or []) or None)
        except Exception:
            log.exception("market regime classification failed for %s", symbol)
            return None

    def regime_conflict(self, symbol: str, direction: int) -> dict | None:
        r"""The 5-state regime read on THIS asset's tape vs a certified side.

        One definition, used by BOTH writers of a card (ANALYSE and the GRC
        refresh). It used to exist only inside the analyse path, so every
        card produced by a GRC refresh carried the chip and no conflict
        record — which is exactly the screenshot the user sent: a headline
        **▲ BULLISH\*** beside a chip reading **📉 impulse bear · conf 0.20**,
        with no disagreement banner anywhere on the card. The chip and the
        badge disagreed because only one of the two paths compared them.

        Returns ``None`` when the tape is not in an impulse state, when the
        side is flat, or when they AGREE. Never raises: a failed
        classification is the absence of a conflict claim, not a silent
        "disagrees".
        """
        try:
            if int(direction) not in (-1, 1):
                return None
            from .regime import classify_tape as _ctape
            st = self.feed.state(symbol)
            rq = _ctape(list(st.closes or []),
                        highs=list(st.highs or []) or None,
                        lows=list(st.lows or []) or None,
                        volumes=list(getattr(st, "volumes", None)
                                     or []) or None)
            want = {"IMPULSE_BULL": 1, "IMPULSE_BEAR": -1}.get(
                str(rq.get("state") or ""), 0)
            if not want or want == int(direction):
                return None
            return {"state": str(rq.get("state")),
                    "label": str(rq.get("label") or ""),
                    "regime_conf": rq.get("confidence"),
                    "regime_wants": want,
                    "certified_side": int(direction)}
        except Exception:
            log.exception("regime classification failed for %s", symbol)
            return None

    def _step_portfolio(self, block: dict[str, Any]) -> dict[str, Any]:
        """Expose the existing paper book without fabricating live fills.

        The old integration filled at the latest one-minute *close* while
        claiming a next-15-minute-bar open, and also consumed simulated tape.
        Freeze entries, exits and marks until the execution adapter can prove
        source, timing and OHLC parity with the research fill contract. The
        existing ledger is preserved; it is not evidence of verified fills.
        """
        # VERIFIED EXECUTION (2026-11-27). The book was frozen because the
        # two things a paper fill must prove — a NEXT-BAR OPEN and REAL-TAPE
        # provenance — were not implemented. They are now (app/exec_live.py),
        # so the freeze is lifted exactly as far as the tape supports it:
        # real Binance tape fills; simulated or gapped tape reports the
        # precise rule that blocks it, per asset. The book is never paused
        # without naming the fact that paused it.
        try:
            from . import exec_live as _xl
            return _xl.step_live_book(self, block)
        except Exception:
            log.exception("verified paper execution failed")
            snap = self.portfolio.snapshot()
            snap["execution_status"] = "paused"
            snap["execution_reason"] = (
                "Paper execution paused: the verified-fill driver raised — "
                "see the server log for the traceback.")
            snap["entered_this_bar"] = []
            return snap

    def _current_meta_inputs(self) -> dict:
        """Latest frozen subsystem readings, for the meta gauge."""
        for (sym, tf) in (("BTC", "tf1"),) + tuple(self.locks.keys()):
            lock = self.locks.get((sym, tf))
            if lock and lock.get("inputs"):
                return dict(lock["inputs"])
        sysd = self.display_systems.get(("BTC", "tf1")) or {}
        ph = sysd.get("physics") or {}
        ufp = ph.get("ufp") if isinstance(ph, dict) else None
        return {
            "score": float(sysd.get("cci_adjusted") or 0.0),
            "brain": int(((sysd.get("brain") or {}).get("polarity")) or 0),
            "physics": float((ufp or {}).get("value") if isinstance(ufp, dict)
                             else (ufp or 0.0)),
            "emotion": float(((sysd.get("emotion") or {}).get("aggregate"))
                             or 0.0),
            "news": float((sysd.get("news_value")) or 0.0),
            "agent": int(((sysd.get("agent") or {}).get("direction")) or 0),
        }

    def build_snapshot(self) -> dict:
        from .engine_snapshot import build_snapshot as _build_snapshot
        return _build_snapshot(self)

    async def _broadcast_full(self, reason: str) -> None:
        # assembling the snapshot is hundreds of ms of CPU; awaiting an
        # asyncio.Event around a synchronous build (the old shape) still
        # blocked every other coroutine, including /api/health
        snap = await run_pass(self.build_snapshot)
        snap["reason"] = reason
        # state_version/snapshot_ts are stamped inside build_snapshot —
        # the UI drops any out-of-order snapshot (§1.1 atomic discard)
        self.last_snapshot = snap
        # HAND THE SAME PAYLOAD TO THE REST CACHE. Without this, every GRC
        # built the snapshot twice: once here, then again on the next
        # /api/snapshot poll ~1 s later (the broadcast never populated the
        # cache). Under the old 0.75 s TTL those two builds plus a poll could
        # chain together and hold the CPU. The snapshot is the authoritative
        # representation of this moment, so the poll can serve it verbatim.
        try:
            from . import main as _m
            _m.prime_snapshot_cache(snap)
        except Exception as _sexc:
            _silence_rec("engine:8956", _sexc)
        await self.emit(snap)

