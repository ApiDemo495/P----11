"""MANUAL mode contract (bug task): AUTO-PREDICT off means the engine
issues NOTHING on its own, and a scoped (single-TF) analysis computes
only that lane — widening honestly when the cross-TF cache is cold."""
import asyncio

from app.engine import _recheck_prediction
from tests.test_engine import make_engine

GOOD = {"direction": 1, "conf": 0.42, "floor": 0.35, "feed_age_s": 2.0,
        "voters": {"fused": 1, "emotion": 1, "physics": 1, "news": -1,
                   "hedge": 1},
        "levels_ok": True, "ratio": 2.0, "lock_dir": 1, "tfs_computed": 5}


async def _wait_live(eng, timeout_s=60.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while eng.phase != "live":
        if loop.time() > deadline:
            raise AssertionError("engine never reached live phase")
        await asyncio.sleep(0.05)


def test_auto_off_boot_issues_no_cycles():
    """AUTO off (the shipped default): boot goes IDLE/READY — no initial
    lock, no cycle, no pre-issued prediction on any cell — while
    readiness still warms the compute cache for the first ANALYSE."""
    async def go():
        eng, _feed, _emitted = make_engine()
        eng.agents.settings["auto_predict"] = False
        try:
            await eng.feed.start()
            await eng.start()
            await _wait_live(eng)
            assert eng.phase == "live"
            # let several tick-loop iterations pass: the self-heal path
            # (every missing lane, first tick) and the rollover are the
            # writers that must stay silent with AUTO off
            await asyncio.sleep(3.0)
            assert dict(eng.cycles) == {}, (
                "AUTO off must not lock a cycle at boot "
                f"(got {sorted(eng.cycles)})")
            assert dict(eng.last_result) == {}, (
                "AUTO off must not publish cell results either "
                f"(got {sorted(eng.last_result)})")
            # the warm-up record passes must not leave a published display
            # cell behind (a display entry renders as a provisional card)
            assert dict(eng.display_systems) == {}, (
                "AUTO off must not publish display cells at boot "
                f"(got {sorted(eng.display_systems)})")
            # the readiness dry-run still ran: the first ▶ ANALYSE has a
            # warm cross-TF cache to scope against
            assert eng.readiness.get("formulas") is True
        finally:
            await eng.stop()
    asyncio.run(go())


def test_recheck_tfs_required_matches_this_run():
    """The hard 'all timeframes' check must compare against the scope of
    the pass that produced it (1 lane for a manual analyse), not the
    fixed board size."""
    # full-board default unchanged
    assert _recheck_prediction(**GOOD)["passed"]
    # a scoped run with its one lane computed passes the same check
    scoped = _recheck_prediction(**{**GOOD, "tfs_computed": 1},
                                 tfs_required=1)
    assert scoped["passed"], scoped.get("failed")
    # a scoped run that computed nothing fails honestly
    empty = _recheck_prediction(**{**GOOD, "tfs_computed": 0},
                                tfs_required=1)
    assert not empty["passed"]
    assert any("timeframes" in f for f in empty["failed"])


def test_scoped_compute_narrows_and_widens():
    """compute_asset(tfs=...) computes ONLY those lanes once the cross-TF
    cache is warm, and widens to the full board when it is cold — a
    scoped pass can never synchronise against invented zeros."""
    async def go():
        eng, _feed, _emitted = make_engine()
        loop = asyncio.get_running_loop()
        try:
            # COLD cache (no warm-up): the scope widens to the full board
            cold = await loop.run_in_executor(
                None, lambda: eng.compute_asset("BTC", record=False,
                                                tfs=("tf1",)))
            assert len(cold) == 5, (
                f"cold cache must widen to all lanes, got {sorted(cold)}")
            # WARM cache: only the requested lane is computed
            warm = await loop.run_in_executor(
                None, lambda: eng.compute_asset("BTC", record=False,
                                                tfs=("tf1",)))
            assert list(warm.keys()) == ["tf1"], sorted(warm)
        finally:
            await eng.stop()
    asyncio.run(go())
