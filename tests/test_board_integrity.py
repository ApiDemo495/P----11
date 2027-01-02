"""Board integrity — the three defects the user photographed (2026-11-27).

Each test pins one half of the user's report against the mechanism that
produced it, so the same page can never be shipped again:

1. a BEARISH card whose target sits ABOVE its own entry (the "big BEARISH
   sign when the analysed prediction is BUY" card, TP 3,649 over entry
   3,632 on a short);
2. a prediction recorded LOST in history the moment ANALYSE was pressed,
   before price had gone anywhere near the stop;
3. an app that does not notice — or report — either of the above.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from app.predlock import PredictionJournal
from tests._src import read_main as _read_main

STATIC = Path(__file__).resolve().parent.parent / "static"
APP_JS = (STATIC / "app.js").read_text()
MAIN_PY = (Path(__file__).resolve().parent.parent / "app" / "main.py").read_text()


def _j(tmp_path) -> PredictionJournal:
    return PredictionJournal(str(tmp_path / "locks.json"))


# ── 1. the wrong-side target on the hero card ──────────────────────────
def _engine_src() -> str:
    """app/engine.py plus the Part-1 extracted modules.

    Source pins read the WHOLE engine: methods moved into
    engine_features/tiers/analyse/serialize/continuous still carry
    the exact code these tests assert on.
    """
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "app"
    return "".join((root / p).read_text() for p in (
        "engine.py", "engine_core.py", "engine_cycle.py", "engine_locks.py", "engine_settle.py", "engine_features.py", "engine_tiers.py",
        "engine_analyse.py", "engine_serialize.py",
        "engine_continuous.py"))


def test_hero_target_is_chosen_from_the_calls_own_side():
    """The hero's candidate targets must all be from the measured system."""
    start = APP_JS.index("const _cands = [")
    end = APP_JS.index("const _pick =", start)
    candidates = APP_JS[start:end]
    assert '["cycle target", cyc?.tp]' in candidates
    assert '["contract TP", res.contract_tp]' in candidates
    assert '["locked contract TP", (cyc?.level_contract || {}).tp]' in candidates
    assert "forecast" not in candidates and "NEW" not in candidates
    block = APP_JS[start:APP_JS.index("// TP ladder", start)]
    assert "_ahead" in block
    assert "_cands.find(([, v]) => _ahead(v))" in block
    assert "NO TARGET ON THE" in block



def test_wrong_side_targets_are_named_when_ignored():
    """An ignored target is visible on the card, not silently dropped."""
    start = APP_JS.index("const _cands = [")
    end = APP_JS.index("// TP ladder", start)
    block = APP_JS[start:end]
    assert "ignored ${_wrong" in block and "wrong side" in block



# ── 2. no loss before the market can move ──────────────────────────────
def test_seal_refuses_an_anchor_that_is_not_the_live_market(tmp_path):
    """A stale anchor is refused by name — the instant-loss root cause.

    The live board sealed ETH at 4,923.24 while the market traded 4,952.50
    (59 bps away) with a 5.5 bp stop: every barrier was already behind the
    market, so the first completed bar graded a loss seconds after the
    press.
    """
    j = _j(tmp_path)
    out = j.seal("ETH", "tf1", direction=1, entry=4923.241665,
                 tp=4945.25446313, sl=4920.548755, confidence=0.7,
                 created_at=time.time(), now_price=4952.501167)
    assert out["locked"] is False and out["status"] == "refused"
    joined = " ".join(out["why"])
    assert "entry anchor" in joined and "59.4 bps" in joined
    assert "target" in joined and "already" in joined
    assert j.rows == [], "a refused seal writes no history row"


def test_seal_accepts_a_barrier_that_still_stands(tmp_path):
    """The same call with honest levels seals normally."""
    j = _j(tmp_path)
    out = j.seal("ETH", "tf1", direction=1, entry=1000.0, tp=1010.0,
                 sl=990.0, confidence=0.7, created_at=time.time(),
                 now_price=1000.05)        # 0.5 bps: the same market
    assert out["locked"] is True
    # a 4 bps quote move is NOT the same market — it must be re-anchored,
    # not silently sealed (the seal tolerance is 2 bps)
    moved = j.seal("ETH", "tf2", direction=1, entry=1000.0, tp=1010.0,
                   sl=990.0, confidence=0.7, created_at=time.time(),
                   now_price=1000.4)
    assert moved["locked"] is False and "anchor" in " ".join(moved["why"])


def test_bar_that_opened_before_the_seal_cannot_grade_it(tmp_path):
    """A bar stamped after the seal but OPENED before it is pre-seal tape.

    The tape stamps a bar at its opening minute, so the bar carrying
    ts = created+50s still contains 50 s of tape from before the prediction
    existed. Grading on it charges the lock for a move it never saw.
    """
    j = _j(tmp_path)
    created = 1_700_000_000.0 + 50.0         # 50 s into a minute
    minute = (int(created) // 60) * 60
    j.seal("ETH", "tf1", direction=1, entry=1743.0, tp=1744.0, sl=1742.34,
           confidence=0.7, created_at=created)
    # this bar ends after the seal but its low is 50 s of PRE-seal tape
    straddling = [(minute + 60, 1743.2, 1742.20)]
    got = j.settle_all({"ETH": 1743.0}, series={"ETH": straddling},
                       now=created + 15, bar_s=60.0)
    assert got == [], "a straddling bar must not decide the lock"
    # the same excursion on a FULLY post-seal bar does grade it
    later = [(minute + 120, 1743.2, 1742.20)]
    got2 = j.settle_all({"ETH": 1743.0}, series={"ETH": later},
                        now=created + 75, bar_s=60.0)
    assert len(got2) == 1 and got2[0]["status"] == "lost"


def test_a_settled_window_is_not_replayed_as_the_new_prediction(tmp_path):
    """Pressing ANALYSE again must not hand back a graded row as "today".

    The second press inside the same wall-clock window used to return the
    OPEN-OR-SETTLED row with `already: True`, so a LOST row appeared in the
    history in the same instant the user pressed the button.
    """
    j = _j(tmp_path)
    j.seal("ETH", "tf1", direction=1, entry=100.0, tp=102.0, sl=99.0,
           confidence=0.7, created_at=10_000)
    j.settle_all({"ETH": 100.0}, series={"ETH": [(10_060, 100.5, 98.5)]},
                 now=10_120, bar_s=60.0)
    again = j.seal("ETH", "tf1", direction=1, entry=101.0, tp=103.0,
                   sl=100.0, confidence=0.8, created_at=10_200)
    assert again["locked"] is False
    assert again.get("settled") is True
    assert "already graded LOST" in " ".join(again["why"])


def test_an_open_window_still_holds_its_lock(tmp_path):
    """The immutability rule itself is unchanged for a live prediction."""
    j = _j(tmp_path)
    a = j.seal("BTC", "tf2", direction=1, entry=100.0, tp=104.0, sl=99.0,
               confidence=0.4, minutes=44, created_at=10_000)
    b = j.seal("BTC", "tf2", direction=-1, entry=300.0, tp=200.0, sl=400.0,
               confidence=0.4, minutes=44, created_at=10_100)
    assert a["locked"] and not a["already"]
    assert b["locked"] and b["already"] and b["id"] == a["id"]


def test_refusal_message_has_no_unformatted_placeholder(tmp_path):
    """The old text shipped a literal `{W}`; a refusal must read as English."""
    j = _j(tmp_path)
    j.seal("BTC", "tf1", direction=1, entry=100.0, tp=101.0, sl=99.0,
           confidence=0.4, created_at=10_000)
    again = j.seal("BTC", "tf1", direction=1, entry=100.0, tp=101.0,
                   sl=99.0, confidence=0.4, created_at=10_010)
    why = " ".join(again["why"])
    # the window length must be INTERPOLATED, never a literal placeholder,
    # and it must be THIS lane's real duration (tf1 = 1440 min since the
    # 2026-11-27 swap; it was 22 minutes before that).
    from app.config import TIMEFRAMES
    mins = TIMEFRAMES["tf1"]["minutes"]
    assert "{W}" not in why
    assert f"{mins}-minute window" in why


# ── 3. the app detects and reports its own inconsistencies ──────────────
def test_audit_is_clean_on_a_coherent_journal(tmp_path):
    j = _j(tmp_path)
    j.seal("ETH", "tf1", direction=1, entry=100.0, tp=102.0, sl=99.0,
           confidence=0.7, created_at=10_000)
    j.settle_all({"ETH": 100.0}, series={"ETH": [(10_060, 102.5, 99.5)]},
                 now=10_120, bar_s=60.0)
    rep = j.audit()
    assert rep["ok"] is True and rep["issues"] == [] and rep["checked"] == 1


def test_audit_catches_an_unearned_settlement(tmp_path):
    """A row graded in under a bar is the defect, and it must be found."""
    j = _j(tmp_path)
    j.seal("ETH", "tf1", direction=1, entry=100.0, tp=102.0, sl=99.0,
           confidence=0.7, created_at=10_000)
    j.rows[-1].update({"settled_at": 10_000.4, "outcome": "lost",
                       "status": "lost", "bps": -100.0,
                       "settle_reason": "SL touched on a closed bar"})
    rep = j.audit()
    assert rep["ok"] is False
    kinds = {i["kind"] for i in rep["issues"]}
    assert "unearned-settlement" in kinds
    detail = " ".join(i["detail"] for i in rep["issues"])
    assert "0.40s" in detail


def test_audit_catches_a_ladder_on_the_wrong_side(tmp_path):
    j = _j(tmp_path)
    j.seal("ETH", "tf1", direction=1, entry=100.0, tp=102.0, sl=99.0,
           confidence=0.7, created_at=10_000)
    # corrupt the stored row exactly as the live board did: a SELL badge
    # with a target above its own entry
    j.rows[-1].update({"direction": -1, "side": "SELL", "tp": 3649.0,
                       "sl": 3651.0, "entry": 3632.0})
    rep = j.audit()
    assert rep["ok"] is False
    assert "ladder-on-wrong-side" in {i["kind"] for i in rep["issues"]}


def test_audit_never_raises_on_a_corrupt_row(tmp_path):
    """A self-check that dies is worse than no self-check."""
    j = _j(tmp_path)
    j.seal("ETH", "tf1", direction=1, entry=100.0, tp=102.0, sl=99.0,
           confidence=0.7, created_at=10_000)
    j.rows[-1].update({"entry": "not a number", "settled_at": "nope",
                       "direction": None})
    rep = j.audit()
    assert isinstance(rep, dict) and "issues" in rep


def test_the_audit_is_published_on_the_api_and_the_snapshot():
    """The result must reach the page, not just the log."""
    from tests._src import read_engine as _read_eng
    main_py = _read_main()
    assert '@app.get("/api/predictions/audit")' in main_py
    assert "engine.predlocks.audit()" in main_py
    engine_py = _read_eng()
    assert '"prediction_audit": engine._prediction_audit_cached()' in engine_py
    assert "def _prediction_audit_cached" in engine_py


def test_engine_hands_the_live_price_to_the_seal():
    """The engine must give the journal the market it is sealing against."""
    engine_py = _engine_src()
    assert "now_price=(_live_seal or None)" in engine_py
    # and it re-anchors instead of leaving the window unsealed
    assert "_reanchored" in engine_py and "re-anchored on the live price" in engine_py
    # the settlement walk knows the bar width
    assert "bar_s=60.0" in engine_py
    # the 20 %-only anchor guard is gone: a 59 bps skew is re-anchored
    assert "_anchor_skew_bps > 2.0" in engine_py


def test_audit_payload_is_json_serialisable(tmp_path):
    j = _j(tmp_path)
    j.seal("ETH", "tf1", direction=1, entry=100.0, tp=102.0, sl=99.0,
           confidence=0.7, created_at=10_000)
    json.dumps(j.audit())          # the API must be able to serve it


def test_the_history_page_renders_the_self_audit():
    """Bug 3 is only fixed if the user can SEE the app flag itself."""
    index_html = (STATIC / "index.html").read_text()
    assert 'id="pred-audit"' in index_html
    assert "async function fetchPredictionAudit()" in APP_JS
    assert 'api("/api/predictions/audit")' in APP_JS
    # a clean journal is quiet, a broken one is loud, and a failed check is
    # itself reported (never rendered as silence)
    assert "SELF-AUDIT FOUND" in APP_JS
    assert "SELF-AUDIT FAILED" in APP_JS
    assert "no wrong-side ladder" in APP_JS


def test_browser_surfaces_contract_mismatch_without_repairing_levels():
    """The server owns the 1:1 floor; UI must never mutate its pair."""
    start = APP_JS.index("// This panel is read-only.")
    end = APP_JS.index("// The displayed ratio is derived", start)
    block = APP_JS[start:end]
    assert "const tgt = tgt0;" in block
    assert "supported TP:SL range is 1:1–4:1" in block
    assert "const rr = Math.abs(tgt - heroEntry) / risk;" in block
    assert "heroEntry + _side * risk" not in block
