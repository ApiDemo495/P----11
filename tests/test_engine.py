"""Prediction engine behaviour: phase lock, GRC cadence, sequential targets,
lock strengths, SL protocol branches, Extreme Override gating."""
import asyncio
import time

import pytest

from app.clock import next_grc_ts, seconds_to_next_grc, grc_id
from app.config import (
    GRC_INTERVAL_SECONDS,
    LOCK_SHIFT_ADJUST,
    SYMBOL_ORDER,
    TF_ORDER,
    TIMEFRAMES,
)
from app.engine import PredictionEngine
from app.feed import MarketFeed


# ---------------------------------------------------------------- clock
def test_grc_boundaries_on_the_four_minute_grid():
    import datetime as dt
    for minute in range(60):
        t = dt.datetime(2026, 10, 29, 12, minute, 17, tzinfo=dt.timezone.utc).timestamp()
        nxt = next_grc_ts(t)
        assert nxt > t
        assert (int(nxt) % GRC_INTERVAL_SECONDS) == 0
        assert 0 <= seconds_to_next_grc(t) <= GRC_INTERVAL_SECONDS
        assert (int(nxt) // 60) % 4 == 0    # fires at :00 :04 ... :56


def test_grc_id_monotonic():
    assert grc_id(240.0) == grc_id(479.9)          # same GRC interval
    assert grc_id(480.0) == grc_id(240.0) + 1      # next boundary increments
    assert grc_id(241.0) > grc_id(239.9)


# ---------------------------------------------------------------- engine harness
class DummyFeed(MarketFeed):
    """Feed without network/sleep — synthetic but realistic BTC-like history."""

    async def start(self) -> None:
        import math
        import random
        rng = random.Random(99)
        now = int(time.time())
        # seed enough one-minute bars to fill the LONGEST lane (tf1 = 24h),
        # which is now the warmup gate. Production backfills 10080.
        from app.config import MIN_BARS_FULL_WINDOW
        _n = max(1010, MIN_BARS_FULL_WINDOW + 40)
        start = now - _n * 60
        # Test market seeds are representative only, not performance data.
        from app.config import SYMBOL_ORDER
        _BASE = {"BTC": 68000.0, "SOL": 150.0, "ETH": 3500.0,
                 "BNB": 600.0, "PAXG": 3000.0}
        for sym in SYMBOL_ORDER:
            base = _BASE[sym]
            st = self.states[sym]
            p = base
            for i in range(_n):
                # persistent trend with moderate noise so formulas align and
                # Confidence_final can clear the 0.35 issuance floor
                p *= math.exp(rng.gauss(0.0009, 0.00035))
                st.push_bar(start + i * 60, p, 100.0 + rng.random() * 30)
            st.live_price = p
            st.day_open = st.closes[0]
            self._sim_price[sym] = p
        self._rng = rng
        self.ready.set()

    def tick(self, steps: int = 1) -> None:
        """Advance live prices deterministically between simulated GRCs."""
        import math as _m
        rng = self._rng
        for sym in SYMBOL_ORDER:
            st = self.states[sym]
            for _ in range(steps):
                st.live_price *= _m.exp(rng.gauss(0.0009, 0.00035))
            self._sim_price[sym] = st.live_price

    async def _start_sim(self) -> None:  # pragma: no cover - unused
        pass


def make_engine():
    emitted: list[dict] = []

    async def emit(msg):
        emitted.append(msg)

    feed = DummyFeed()
    engine = PredictionEngine(feed, emit)
    return engine, feed, emitted


def run(coro):
    from conftest import run_sync
    return run_sync(coro)


@pytest.fixture()
def live_engine():
    # function-scoped on purpose: tests manufacture cycle state
    # (issued=True, target hits, active_k advances) — sharing one
    # engine across tests made failures order-dependent
    engine, feed, emitted = make_engine()

    class H:
        pass
    h = H()
    h.engine = engine
    h.feed = feed
    h.emitted = emitted

    # FLAKE FIX (test_tp4_locked_and_tp23_pending_at_lock, 10× proof):
    # the boot used to run with the REAL wall clock and the task freeze ran
    # in a SECOND event-loop turn — so a run straddling a 4-minute GRC edge
    # (or a phase-deadline edge under full-suite load) could let a live
    # settle/GRC pass manufacture target state before the cancel landed.
    # (a) freeze time.time across the boot so the seeded tape, GRC-grid
    #     alignment and deadline math are bit-identical every run;
    # (b) cancel the engine tasks in the SAME coroutine, before its first
    #     await after the lock — the 1 Hz tick loop can never interleave
    #     between "phase=live" and the cancel.
    import time as _time
    _real_time = _time.time
    _frozen = _real_time()
    _time.time = lambda: _frozen

    async def _boot_freeze():
        try:
            await _boot(engine)
        finally:
            _time.time = _real_time
        for t in engine._tasks:
            t.cancel()
        await asyncio.gather(*engine._tasks, return_exceptions=True)
        engine._tasks.clear()

    run(_boot_freeze())
    yield h
    run(engine.stop())


async def _boot(engine=None):
    engine = engine or make_engine()[0]
    await engine.feed.start()          # production main.py does this at startup
    await engine.start()
    # The first lock walks all 4 lanes on all 4 assets, and the tf1 lane is a
    # 24-hour window (1441 one-minute bars per asset) — a legitimately bigger
    # pass than the old 22-minute window. Budget ~120 s; it converges in
    # well under half of that on the synthetic tape.
    for _ in range(2400):
        if engine.phase == "live":
            break
        await asyncio.sleep(0.05)
    assert engine.phase == "live", "engine failed to leave the analysis phase"
    return engine


# ---------------------------------------------------------------- phase
def test_initial_analysis_locks_early_with_all_cycles(live_engine):
    engine = live_engine.engine
    assert engine.locked
    assert engine.phase == "live"
    assert engine.phase_warning is False       # converged before 4 minutes
    for sym in ["BTC", "SOL", "ETH", "BNB"]:
        for tf in TF_ORDER:
            cyc = engine.cycles[(sym, tf)]
            assert cyc.cycle_end - cyc.cycle_start == TIMEFRAMES[tf]["minutes"] * 60


def test_forward_bucket_probability_is_used_and_raw_cci_is_exposed(live_engine):
    from app.forward import BUCKETS

    engine = live_engine.engine
    # A mature bucket must replace only the fused component value with the
    # empirical P(up)-0.5 estimate; its raw CCI remains separately exposed.
    for bucket in BUCKETS:
        engine.forward.rows[(1, "BTC", "tf1", bucket)] = {"up": 27, "n": 30}
    result = engine.compute_asset("BTC", record=False)["tf1"]
    forward = result["forward_probabilities"]["1"]
    assert forward == {"p_up": 0.9, "n": 30, "used": True}
    assert result["cci_raw"] == result["cci"]
    assert "cci_adjusted_raw" in result


def test_post_grc_direction_does_not_rewrite_frozen_lock(live_engine):
    engine = live_engine.engine
    frozen = {"symbol": "ETH", "tf": "tf1", "side": 1,
              "confidence": 0.8, "reason": "locked call"}
    engine.locks[("ETH", "tf3")] = dict(frozen)

    async def no_groq(symbol, res_pack):
        return None

    engine._apply_groq_synthesis = no_groq
    engine._record_adverse_tape_risk = lambda symbol, res_pack: None
    result = {
        "direction": -1, "confidence": 0.75, "base_confidence": 0.5,
        "cci_adjusted": -0.03, "pcv": 0.0, "brain": {"polarity": 0},
        "issued": True, "tier": "half", "reason": "new live score",
        "breakdown": {"components": []},
    }
    asyncio.run(engine._apply_agents("ETH", {"tf3": result}))
    assert engine.locks[("ETH", "tf3")] == frozen
    # HOLD-FIRST MANDATE: the live score direction is owned by the
    # certified hold cell (ETH tf3 = mom525600 → long), so prev_cci_dir
    # records the hold side — the old pin (-1, the raw GRC score)
    # predated the hold policy wiring.
    assert engine.prev_cci_dir[("ETH", "tf3")] == 1


def test_every_asset_timeframe_uses_the_same_valid_frozen_contract(live_engine):
    from app.levels import validate_cycle_contract
    engine, feed = live_engine.engine, live_engine.feed
    snapshot = engine.build_snapshot()
    ids = set()
    for symbol in SYMBOL_ORDER:
        for tf in TF_ORDER:
            cycle = engine.cycles[(symbol, tf)]
            contract = validate_cycle_contract(cycle)
            view = snapshot["assets"][symbol]["tfs"][tf]
            assert contract is not None, (symbol, tf, cycle.level_contract)
            assert view["levels_ok"] is True
            assert view["contract_id"] == contract["id"]
            assert view["entry"] == contract["entry"]
            assert view["tp"] == contract["tp"]
            assert view["sl"] == contract["sl"]
            assert contract["ratio"] == pytest.approx(2.0, abs=1e-3)
            assert view["execution_eligible"] is False  # harness uses simulated tape
            ids.add(contract["id"])
    assert len(ids) == len(SYMBOL_ORDER) * len(TF_ORDER)
    assert feed.mode == "sim"


def test_cycle_sealer_floors_only_sub_one_to_one_and_preserves_above():
    from types import SimpleNamespace
    from app.engine import PredictionEngine
    from app.models import TFCycle

    def seal(ratio):
        engine = PredictionEngine.__new__(PredictionEngine)
        engine.locks = {("BTC", "tf1"): {"price": 100.0,
                                           "level_revision": 0,
                                           "relocks": 0}}
        engine.feed = SimpleNamespace(mode="binance")
        engine._save_locks = lambda: None
        cycle = TFCycle(symbol="BTC", tf="tf1", W=22, direction=1,
                        cycle_start=1000.0, cycle_end=2000.0,
                        issued=True, tier="full")
        cycle.risk = {"entry": 100.0}
        cycle.tp, cycle.sl = 100.0 + ratio, 99.0
        contract = engine._install_cycle_contract(cycle, 1100.0, "test")
        return cycle, contract

    below, repaired = seal(0.5)
    assert repaired["tp"] == below.tp == 101.0
    assert repaired["sl"] == below.sl == 99.0
    assert repaired["ratio"] == 1.0
    assert below.risk["rr_floor_applied"] is True
    assert below.risk["below_floor"] is False

    above, unchanged = seal(1.5)
    assert unchanged["tp"] == above.tp == 101.5
    assert unchanged["sl"] == above.sl == 99.0
    assert unchanged["ratio"] == pytest.approx(1.5)
    assert "rr_floor_applied" not in above.risk


def test_tp4_locked_and_tp23_pending_at_lock(live_engine):
    engine = live_engine.engine
    cyc = engine.cycles[("BTC", "tf1")]
    t1, t2, t3, t4 = cyc.targets
    assert t1.status == "locked" and t1.level is not None
    assert t4.status == "locked" and t4.level is not None   # macro thesis locked
    assert t2.status == "pending" and t2.level is None      # NOT calculated yet
    assert t3.status == "pending" and t3.level is None
    assert cyc.active_k == (1 if cyc.issued else None)


# ---------------------------------------------------------------- sequential locks
def test_sequential_tp2_lock_only_on_tp1_hit(live_engine):
    engine = live_engine.engine
    sym, tf = "BTC", "tf1"
    cyc = engine.cycles[(sym, tf)]
    cyc.issued = True                          # unit-level state manufacturing
    cyc.direction = cyc.direction or 1
    # before hit: Tp2 pending
    assert cyc.target(2).status == "pending"
    t1 = cyc.target(1)
    # simulate price reaching Tp1 exactly
    run(engine._on_target_hit(sym, tf, 1, time.time()))
    cyc = engine.cycles[(sym, tf)]
    t2 = cyc.target(2)
    assert t1.status == "hit"
    assert t2.status == "locked" and t2.level is not None   # locked on hit
    assert cyc.active_k == 2
    assert t2.locked_cci is not None
    # Tp3 still pending
    assert cyc.target(3).status == "pending"
    # now hit Tp2
    run(engine._on_target_hit(sym, tf, 2, time.time()))
    cyc = engine.cycles[(sym, tf)]
    assert cyc.target(3).status == "locked" and cyc.target(3).level is not None
    assert cyc.active_k == 3
    run(engine._on_target_hit(sym, tf, 3, time.time()))
    assert engine.cycles[(sym, tf)].active_k is None


# ---------------------------------------------------------------- lock strengths
def test_tp1_adjusts_every_grc_tp2_requires_shift_over_0_3(live_engine):
    engine = live_engine.engine
    sym, tf = "SOL", "tf1"
    cyc = engine.cycles[(sym, tf)]
    cyc.issued = True                          # unit-level state manufacturing
    cyc.direction = cyc.direction or 1
    res = dict(engine.last_result[(sym, tf)])

    # --- Phase A: Tp1 still pending hit -> adjusts at EVERY GRC, Tp2 untouched
    t1 = cyc.target(1)
    t1_level_before = t1.level
    res_a = dict(res)
    res_a["issued"] = True
    res_a["confidence"] = max(cyc.confidence + 0.05, 0.30)
    res_a["cci_adjusted"] = cyc.cci + 0.1
    engine._apply_grc_lock_rules(sym, tf, time.time(), res_a)
    cyc = engine.cycles[(sym, tf)]
    assert cyc.target(1).level != t1_level_before, "Tp1 failed to adjust at GRC"
    assert cyc.target(2).status == "pending", "Tp2 must not exist before Tp1 hit"

    # --- Tp1 hit -> Tp2 locked with all current data
    run(engine._on_target_hit(sym, tf, 1, time.time()))
    cyc = engine.cycles[(sym, tf)]
    cyc.issued = True
    t2 = cyc.target(2)
    assert t2.status == "locked"
    t2_level_before = t2.level

    # --- Phase B: CCI shift < 0.3 -> Tp2 must NOT move (medium lock strength)
    res_b = dict(res)
    res_b["issued"] = True
    res_b["confidence"] = cyc.confidence
    res_b["cci_adjusted"] = t2.locked_cci + 0.1      # shift 0.1 < 0.3
    engine._apply_grc_lock_rules(sym, tf, time.time(), res_b)
    cyc = engine.cycles[(sym, tf)]
    assert cyc.target(2).level == t2_level_before, "Tp2 adjusted despite shift < 0.3"

    # --- Phase C: CCI shift > 0.3 -> Tp2 re-locks (re-level + fresh reference)
    res_c = dict(res)
    res_c["issued"] = True
    res_c["confidence"] = cyc.confidence
    res_c["cci_adjusted"] = cyc.target(2).locked_cci + 0.4   # shift 0.4 > 0.3
    engine._apply_grc_lock_rules(sym, tf, time.time(), res_c)
    cyc = engine.cycles[(sym, tf)]
    assert cyc.target(2).locked_cci == res_c["cci_adjusted"]


def test_tp3_lock_threshold_is_0_5(live_engine):
    engine = live_engine.engine
    sym, tf = "ETH", "tf1"
    cyc = engine.cycles[(sym, tf)]
    cyc.issued = True                          # unit-level state manufacturing
    cyc.direction = cyc.direction or 1
    if cyc.target(3).status != "locked":
        # sequential: Tp1 hit -> Tp2 locks; Tp2 hit -> Tp3 locks
        run(engine._on_target_hit(sym, tf, 1, time.time()))
        run(engine._on_target_hit(sym, tf, 2, time.time()))
        cyc = engine.cycles[(sym, tf)]
        cyc.issued = True
    t3 = cyc.target(3)
    assert t3.status == "locked"
    assert LOCK_SHIFT_ADJUST["tp3"] == 0.5
    t3.locked_cci = cyc.cci - 0.4        # shift 0.4 < 0.5 -> no adjust
    res = dict(engine.last_result[(sym, tf)])
    res["cci_adjusted"] = cyc.cci
    res["issued"] = True
    level_before = t3.level
    engine._apply_grc_lock_rules(sym, tf, time.time(), res)
    assert engine.cycles[(sym, tf)].target(3).level == level_before
    # shift > 0.5 -> adjust
    engine.cycles[(sym, tf)].target(3).locked_cci = cyc.cci - 0.6
    engine._apply_grc_lock_rules(sym, tf, time.time(), res)
    assert engine.cycles[(sym, tf)].target(3).locked_cci == res["cci_adjusted"]


# ---------------------------------------------------------------- SL protocol
def test_sl_safe_branch_preserves_frozen_levels_and_cuts_confidence(live_engine):
    engine, emitted = live_engine.engine, live_engine.emitted
    sym, tf = "BNB", "tf1"
    cyc = engine.cycles[(sym, tf)]
    if cyc.active_k is None:
        # force an active sub-target state
        cyc.issued = True
        cyc.active_k = 1
        cyc.target(1).status = "locked"
        cyc.direction = 1
    cyc.issued = True
    cyc.confidence = 0.7
    sl_before = cyc.sl
    tp_before = cyc.tp
    conf_before = cyc.confidence
    # The SAFE branch reports caution but must preserve the already sealed
    # level contract; only the live confidence context is updated.
    # Driving cyc.direction from a real _event_result made the assertion
    # depend on the fused score: any honest change to one formula's scale
    # could flip the sign and send the branch to CLOSE instead of SAFE.
    # Pin the recalc to "no reversal", exactly as the sibling test pins it
    # to a reversal.
    cyc.direction = 1
    real = engine._event_result
    engine._event_result = lambda s, t: {**real(s, t), "direction": 1}
    emitted.clear()
    _safe_before = cyc.safe_events
    try:
        run(engine._on_sl_hit(sym, tf, time.time()))
    finally:
        engine._event_result = real
    cyc = engine.cycles[(sym, tf)]
    assert cyc.safe_events == _safe_before + 1
    assert cyc.sl == sl_before
    assert cyc.tp == tp_before
    assert cyc.sl_tighten == 1.0
    assert cyc.confidence == pytest.approx(conf_before - 0.15)
    kinds = [m.get("kind") for m in emitted if m.get("type") == "sl_event"]
    assert "safe" in kinds


def test_sl_close_branch_invalidates_and_waits_for_grc(live_engine):
    engine, emitted = live_engine.engine, live_engine.emitted
    sym, tf = "BTC", "tf3"
    cyc = engine.cycles[(sym, tf)]
    cyc.issued = True
    cyc.pending_reset = False
    cyc.active_k = cyc.active_k or 1
    if cyc.target(cyc.active_k).status != "locked":
        cyc.target(cyc.active_k).status = "locked"
    # manufacture contradiction: force new direction opposite to original
    cyc.direction = 1
    # monkeypatch event result to opposite direction
    real = engine._event_result

    def flipped(s, t):
        r = dict(real(s, t))
        r["direction"] = -cyc.direction
        # a STRONG opposite recalc (above the noise floor) — a sub-floor
        # flip is a weak lean and takes the SAFE branch by design
        r["cci_adjusted"] = -cyc.direction * 0.5
        return r
    engine._event_result = flipped
    emitted.clear()
    try:
        run(engine._on_sl_hit(sym, tf, time.time()))
    finally:
        engine._event_result = real
    cyc = engine.cycles[(sym, tf)]
    assert cyc.pending_reset is True
    assert cyc.issued is True and cyc.tier == "watch-only"
    assert all(t.status in ("invalidated", "hit") for t in cyc.targets)
    kinds = [m.get("kind") for m in emitted if m.get("type") == "sl_event"]
    assert "close" in kinds
    # next GRC resets with a fresh prediction
    engine._apply_grc_lock_rules(sym, tf, time.time(),
                                 dict(engine.last_result[(sym, tf)]))
    cyc = engine.cycles[(sym, tf)]
    assert cyc.pending_reset is False
    assert cyc.cycle_start > 0


# ---------------------------------------------------------------- Extreme Override
def test_extreme_override_needs_all_three_conditions(live_engine):
    engine = live_engine.engine
    sym, tf = "SOL", "tf4"
    cyc = engine.cycles[(sym, tf)]
    cyc.issued = True                          # unit-level state manufacturing
    cyc.direction = cyc.direction or 1
    res = dict(engine.last_result[(sym, tf)])
    res["issued"] = True

    # only two conditions true -> no override
    res["confidence"] = 0.10                 # condition 1 (drop below 0.25)
    t4_dir = cyc.direction or 1
    cyc.target(4).status = "locked"
    cyc.target(4).direction = t4_dir
    cyc.pending_reset = False   # live cycles may carry a boot-time reset
    # condition 3: fake opposing news — four full-weight regulatory items
    # (0.25 * 1 * 1 * 1 each) push the clamped aggregate past -/+0.8
    engine.news.items = []
    _distinct = [
        ("SEC files emergency lawsuit freezing major Solana exchange desks", "reuters"),
        ("Treasury announces comprehensive sanctions on crypto mixers overnight", "bloomberg"),
        ("DOJ indicts custodial validator operator over wire fraud charges", "wsj"),
        ("CFTC halts unregistered Solana perpetual futures trading nationwide", "coindesk"),
    ]
    for _hl, _src in _distinct:
        engine.news._append({
            "headline": _hl,
            "category": "regulatory",
            "sentiment": -1.0 if t4_dir > 0 else 1.0,
            "reliability": 1.0,
            "source": _src,
            "symbols": [sym],
            "ts": time.time(),
        })
    # brain consensus NOT flipped (condition 2 false)
    res["brain"] = dict(res["brain"])
    res["brain"]["polarity"] = t4_dir
    level_before = cyc.target(4).level
    engine._apply_grc_lock_rules(sym, tf, time.time(), res)
    cyc = engine.cycles[(sym, tf)]
    assert cyc.target(4).level == level_before, "Tp4 changed with incomplete conditions"

    # all three conditions true -> override allowed
    res2 = dict(res)
    res2["brain"] = dict(res["brain"])
    res2["brain"]["polarity"] = -t4_dir      # consensus flipped polarity
    engine._apply_grc_lock_rules(sym, tf, time.time(), res2)
    cyc = engine.cycles[(sym, tf)]
    events = [e["type"] for e in cyc.events]
    assert "extreme_override" in events
    engine.news._seed()                      # restore seed


# ---------------------------------------------------------------- cadence
def test_grc_is_the_only_scheduled_mutation(live_engine):
    """Between GRCs, prediction values (confidence, cci, levels) do not change
    from mere ticking — only events mutate them."""
    engine = live_engine.engine
    cyc = engine.cycles[("BTC", "tf2")]
    snap = cyc.to_dict(time.time())
    time.sleep(1.1)
    cyc2 = engine.cycles[("BTC", "tf2")]
    # countdown shrinks but the prediction's own fields are untouched
    assert cyc2.refreshed_at == cyc.refreshed_at
    assert cyc2.cycle_end == snap["cycle_end"]
    assert cyc2.confidence == pytest.approx(snap["confidence"], abs=1e-3)


def test_timeframe_window_constants_match_spec():
    assert TIMEFRAMES == {
        "tf1": {"minutes": 60,  "targets": [15, 30, 45, 60],     "hard_expiry": True, "max_duration_mult": 3.0, "max_duration_min": 180},
        "tf2": {"minutes": 130, "targets": [30, 60, 90, 130],    "hard_expiry": True, "max_duration_mult": 3.0, "max_duration_min": 390},
        "tf3": {"minutes": 247, "targets": [60, 120, 180, 247],  "hard_expiry": True, "max_duration_mult": 2.5, "max_duration_min": 618},
        "tf4": {"minutes": 360, "targets": [90, 180, 270, 360],  "hard_expiry": True, "max_duration_mult": 2.0, "max_duration_min": 720},
        "tf5": {"minutes": 720, "targets": [180, 360, 540, 720], "hard_expiry": True, "max_duration_mult": 2.0, "max_duration_min": 1440},
    }
    from app.config import TWO_TO_ONE_LANE
    assert TWO_TO_ONE_LANE == "tf5"


# ── Part-4 cross-part sync (Part 1–4 wiring) ───────────────────────────
def test_display_systems_cross_keys_and_agents_readiness(tmp_path, monkeypatch):
    """display_systems carries every key the dashboard quadrants read, the
    post-agent mutation (confidence/agent/double_check/…) is patched back
    into the display, and readiness exposes the agents key (overlay)."""
    monkeypatch.delenv("PREDICT_SKIP_AUTO_START", raising=False)
    monkeypatch.setenv("P11_COMPUTE_ZERO_WEIGHT", "1")
    engine, _feed, _emitted = make_engine()
    run(_boot(engine))
    run(engine.on_grc(time.time()))  # full cycle: analysis → agents → snapshot
    sym = "BTC"
    res = engine.last_result[(sym, "tf1")]
    disp = engine.display_systems[(sym, "tf1")]
    for k in ("cci_adjusted", "direction", "issued", "agent", "double_check", "weight_profile"):
        assert k in disp, f"display_systems missing {k} (quadrants read it)"
    # post-agent sync: display matches the final result values
    assert disp["direction"] == res["direction"]
    assert disp["confidence"] == round(res["confidence"], 4)
    assert disp["issued"] == bool(res.get("issued"))
    assert disp["double_check"]["label"] == res["double_check"]["label"]
    # physics details now expose every formula (Term Breakdown)
    det = disp["physics"]["details"]
    assert "p1" in det or "p2" in det  # at least the base formulas present
    assert any(k.startswith("p") for k in det)
    # readiness carries agents so the overlay checklist can turn green
    assert "agents" in engine.readiness
    snap = engine.build_snapshot()
    assert "agents" in snap["analysis"]["readiness"]
    assert snap["bgn"] and len(snap["bgn"]) == len(TF_ORDER)
