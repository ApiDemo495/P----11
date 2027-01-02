"""Phase-2 contract: real-time tick auto-settler, live brain mutation
persistence, standby hero, and the DB-brain all-zero column rule.

These pin the shipped wiring (not the numbers): every incoming feed tick
settles sealed predictions BEFORE the 1 Hz broadcast; the mutator/NN
counters persist across restarts; with AUTO:OFF and no fresh analysis
the hero says STANDBY instead of an unverified side; and the DB-brain
heatmap hides neuropil columns whose summed |W| is 0 (CX/AN).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests._src import read_engine as _read_eng
from tests._src import read_main as _read_main

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ── 1. per-tick auto-settler wiring ────────────────────────────────────

def test_every_feed_tick_settles_before_the_1hz_broadcast() -> None:
    src = _read_main()
    i = src.index("async def _on_feed_tick")
    body = src[i:i + 1600]
    settle = body.index("await engine.tick_settle(now)")
    gate = body.index("_last_tick_broadcast < 1.0")
    assert settle < gate, (
        "tick settlement must run BEFORE the 1 Hz broadcast gate — "
        "sealed predictions settle the moment price touches a barrier")
    assert "feed.on_tick = _on_feed_tick" in src, "on_tick not wired"


def test_tick_settle_is_reentrancy_guarded_and_feeds_the_learners() -> None:
    eng = _read_eng()
    i = eng.index("async def tick_settle")
    body = eng[i:i + 6000]
    assert "_tick_settle_lock" in body, "no re-entrancy guard"
    assert "settle_prediction_locks" in body
    # settled outcomes route into the online NN / brain / calibration
    cont = _read("app/engine_continuous.py")
    assert "mutate_on_settle" in cont
    learn = _read("app/learning.py")
    assert "on_settle" in learn


def test_tick_settle_rejects_non_live_phases() -> None:
    eng = _read_eng()
    i = eng.index("async def tick_settle")
    body = eng[i:i + 900]
    assert 'self.phase != "live"' in body or "self.phase != 'live'" in body


# ── 2. live brain mutation counters persist across restarts ────────────

def test_mutator_counters_are_loaded_from_disk_on_boot() -> None:
    brain = _read("app/brain.py")
    assert 'int(d.get("mutations_applied") or 0)' in brain, (
        "mutations_applied must be restored from the persisted state")
    assert '"mutations_applied": int(self.mutations_applied)' in brain
    assert "mutation_rollback" in brain, "dual-timescale rollback missing"


def test_brain_generation_and_mutations_surface_in_the_ui() -> None:
    js = _read("static/app.js")
    assert "mut.brain_generation ?? 0" in js
    assert "mut.mutations_applied ?? 0" in js


# ── 3. standby hero — no unverified side before ▶ ANALYSE ─────────────

def test_hero_reads_standby_when_auto_off_and_no_fresh_analysis() -> None:
    js = _read("static/app.js")
    i = js.index("PART-4 STANDBY")
    body = js[i:i + 3000]
    assert "!S.autoPredict && !_la" in body, "standby gate missing"
    assert "STANDBY — CLICK ▶ ANALYSE" in body
    # the standby branch may never print an unverified side
    side = body[body.index("_sideTxt"):body.index("_sideTxt") + 400]
    assert "STANDBY — CLICK ▶ ANALYSE ${S.symbol}" in side
    assert "standby — no verified call yet" in js, (
        "the call row must also stay neutral in standby")


def test_tp_sl_side_invariance_is_enforced_in_the_contract() -> None:
    # BUY: SL < Entry < TP · SELL: TP < Entry < SL — the published
    # ladder is re-aligned onto the FINAL side after any flip.
    eng = _read("app/engine_analyse.py")
    assert "_realign_after_flips" in eng
    test = _read("tests/test_side_invariant.py")
    assert "test_realign_flips_a_buy_contract_onto_a_sell_final_side" in test


# ── 4. DB BRAIN heatmap: all-zero neuropil columns are hidden ──────────

def _node(script: str) -> str:
    proc = subprocess.run(["node", "-e", script], capture_output=True,
                          text=True, timeout=60, cwd=str(ROOT),
                          check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def _extract_db_matrix_keep() -> str:
    src = _read("static/app.js")
    i = src.index("function dbMatrixKeep")
    j = src.index("*/", src.index("dbMatrixKeep:END")) + 2
    return src[i:j]


@pytest.mark.skipif(subprocess.run(["which", "node"], capture_output=True,
                                   check=False).returncode != 0,
                    reason="node required")
def test_db_matrix_keep_hides_all_zero_neuropil_columns() -> None:
    fn = _extract_db_matrix_keep()
    script = fn + r"""
const out1 = dbMatrixKeep(["CX", "AN", "ME", "LO"],
                          { CX: 0, AN: 0, ME: 12.5, LO: 3.1 }, 10);
console.log(JSON.stringify(out1));
// sparse bundle: candidates ordered by census, zeros dropped, capped
const out2 = dbMatrixKeep(["CX", "AN", "MBON", "Kenyon_Cell"],
                          { CX: 0, AN: 0, MBON: 88, "Kenyon_Cell": 12 }, 1);
console.log(JSON.stringify(out2));
// every column zero: keep the honest all-zero shape
const out3 = dbMatrixKeep(["CX", "AN"], { CX: 0, AN: 0 }, 2);
console.log(JSON.stringify(out3));
"""
    lines = _node(script).splitlines()
    assert lines[0] == '["ME","LO"]', (
        f"all-zero CX/AN columns must be hidden, got {lines[0]}")
    assert lines[1] == '["MBON"]', lines[1]
    assert lines[2] == '["CX","AN"]', lines[2]


def test_both_db_brain_heatmaps_route_through_db_matrix_keep() -> None:
    js = _read("static/app.js")
    assert js.count("dbMatrixKeep(") >= 3, (
        "helper definition + block matrix + channel matrix call sites")
    # block matrix: totals over the summed-|W| block matrix
    i = js.index("const bTotals = {};")
    assert "bmatrix.forEach" in js[i:i + 400]
    # channel matrix: totals over the |drive| matrix
    k = js.index("const driveTot = {};")
    assert "cm.matrix.forEach" in js[k:k + 300]
