"""Lean tests for app/chartlink.py tape integrity helpers (no deleted app.engine)."""
from __future__ import annotations

import time

from app import chartlink


def test_candle_tape_integrity_accepts_clean_series() -> None:
    now = time.time()
    candles = [
        {"t": now - (10 - i) * 3600, "o": 100.0 + i * 0.1, "h": 100.5 + i * 0.1, "l": 99.8 + i * 0.1, "c": 100.2 + i * 0.1}
        for i in range(10)
    ]
    res = chartlink.candle_tape_integrity(candles, live_price=101.1, family="binance", now=now, bucket_minutes=60)
    assert isinstance(res, dict)
    assert res.get("ok") is True


def test_candle_tape_integrity_flags_desync() -> None:
    now = time.time()
    candles = [
        {"t": now - (10 - i) * 3600, "o": 100.0, "h": 100.5, "l": 99.5, "c": 100.0}
        for i in range(10)
    ]
    res = chartlink.candle_tape_integrity(candles, live_price=120.0, family="binance-vision", now=now, bucket_minutes=60)
    assert res.get("ok") is False


def test_cross_venue_delta_handles_zero_guard() -> None:
    assert chartlink.cross_venue_delta_bps(0.0, 100.0) is None
    assert chartlink.cross_venue_delta_bps(100.0, 100.0) == 0.0
