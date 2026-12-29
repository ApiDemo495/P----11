"""WHY panels must read the ACTIVE analyse lock, not the periodic card.

User report (2026-12): lock `pl-50dd1099eab4` was SELL (entry 59453.28,
SL 60277.13, TP 57805.58, ratio 2.0) while the four WHY — TP/SL MATH blocks
still showed BUY (entry 59446.76, SL 59410.35, ratio 0.56) from the periodic
display card.
"""
from __future__ import annotations

import re

from app.predlock import PredictionJournal
from tests.test_engine import make_engine

VIEWS = ("formulas", "emotion", "news", "physics")


def _engine_with(lock_rows: list[dict], tmp_path):
    engine, _feed, _e = make_engine()
    engine.predlocks = PredictionJournal(path=str(tmp_path / "pl.json"))
    engine.predlocks.rows = [dict(r) for r in lock_rows]
    # periodic display card: BUY, the stale side the user saw
    engine.last_result[("BTC", "tf2")] = {
        "direction": 1, "entry": 59446.76, "sl": 59410.35, "tp": 59930.0,
        "atr": 36.0, "confidence": 0.55,
        "tps": [{"k": 1, "minutes": 60, "level": 59930.0}],
    }
    return engine


SELL_LOCK = {
    "id": "pl-50dd1099eab4", "symbol": "BTC", "tf": "tf2", "minutes": 60,
    "direction": -1, "entry": 59453.28105, "sl": 60277.130726,
    "tp": 57805.581699, "confidence": 0.7248, "status": "open",
    "created_at": 1797682474.9,
}


def _block(text: str) -> str:
    return text.split("TP/SL MATH", 1)[1] if "TP/SL MATH" in text else ""


def test_lock_overrides_periodic_card_in_all_four_why_blocks(tmp_path):
    from app.explainer import fallback

    engine = _engine_with([SELL_LOCK], tmp_path)
    for view in VIEWS:
        ctx = engine.explain_ctx(view, "BTC", "tf2")
        assert ctx["source"] == "analyse lock"
        assert ctx["lock_id"] == "pl-50dd1099eab4"
        assert ctx["direction"] == -1 and ctx["direction_label"] == "SELL"
        text = fallback(view, "BTC", "tf2", ctx)
        block = _block(text)
        assert block, f"{view}: no TP/SL MATH block"
        assert "short (sell)" in block, view
        assert "pl-50dd1099eab4" in block, view
        assert "59453.28" in block, view          # entry
        assert "60277.13" in block, view          # SL
        assert "57805.58" in block, view          # TP
        assert "59446.76" not in block, view      # periodic entry gone
        assert "59410.35" not in block, view      # periodic SL gone
        m = re.search(r"CONTRACT ratio TP4 \((\d+)m\):SL = ([\d.]+)", block)
        assert m and abs(float(m.group(2)) - 2.0) < 0.01, view
        assert int(m.group(1)) in (40, 60, 130, 247, 360), view   # real horizon
        assert re.search(r"TP1 \(\d+m\) interim R = -?[\d.]+", block), view


def test_no_open_lock_falls_back_to_labelled_periodic_card(tmp_path):
    from app.explainer import fallback

    engine = _engine_with([], tmp_path)
    ctx = engine.explain_ctx("formulas", "BTC", "tf2")
    assert ctx["source"] == "periodic preview — no lock"
    text = fallback("formulas", "BTC", "tf2", ctx)
    assert "periodic preview — no lock" in text
    assert "59446.76" in text                    # periodic entry still shown


def test_subsystem_why_uses_same_published_pass_as_its_card(tmp_path):
    """A newer preview must not contradict the timestamped subsystem card."""
    engine = _engine_with([], tmp_path)
    engine.display_systems[("BTC", "tf2")] = {
        "direction": -1, "entry": 60000.0, "sl": 60100.0, "tp": 59800.0,
        "atr": 100.0, "confidence": 0.71, "cci_raw": -0.22,
        "cci_adjusted": -0.18, "tps": [], "breakdown": {},
    }
    # _engine_with() left a contradictory BUY preview in last_result.
    ctx = engine.explain_ctx("formulas", "BTC", "tf2")
    assert ctx["direction"] == -1 and ctx["direction_label"] == "SELL"
    assert ctx["cci_adjusted"] == -0.18
    assert ctx["confidence"] == 0.71
    assert ctx["entry"] == 60000.0


def test_settled_lock_still_drives_the_panels_with_its_status(tmp_path):
    """A lock already lost inside its window is the analyse result's lock:
    the panels must show it (labelled with its status), not the card."""
    from app.explainer import fallback

    lost = dict(SELL_LOCK, status="lost")
    engine = _engine_with([lost], tmp_path)
    ctx = engine.explain_ctx("formulas", "BTC", "tf2")
    assert ctx["source"] == "analyse lock"
    assert ctx["lock_status"] == "lost"
    block = _block(fallback("formulas", "BTC", "tf2", ctx))
    assert "(lost)" in block and "59453.28" in block


def test_newest_lock_wins_whatever_its_status(tmp_path):
    older = dict(SELL_LOCK, id="pl-old", created_at=100.0, direction=1,
                 entry=59000.0, tp=59500.0, sl=58500.0, status="open")
    engine = _engine_with([older, dict(SELL_LOCK, status="lost")], tmp_path)
    ctx = engine.explain_ctx("formulas", "BTC", "tf2")
    assert ctx["lock_id"] == "pl-50dd1099eab4"
