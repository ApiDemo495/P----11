"""Unit & integration tests for verified emotion+hedge edge module."""
from __future__ import annotations

from pathlib import Path

from app.emotion_hedge_edge import VERIFIED_CHANNELS, compute_emotion_hedge_edge

ROOT = Path(__file__).resolve().parents[1]


def test_emotion_hedge_excludes_paxg_and_missing_lake():
    p = compute_emotion_hedge_edge("PAXG")
    assert p["ok"] is False
    assert p["status"] == "excluded_spot_only"
    assert p["signals"] == {}

    m = compute_emotion_hedge_edge("BTC", lake_db=ROOT / "data/missing_lake.db")
    assert m["ok"] is False
    assert m["status"] == "lake_missing"
    assert VERIFIED_CHANNELS == ("E_EMOTION_CONT", "E_RETAIL_LS_FADE", "H_FUND_FADE_7D")
