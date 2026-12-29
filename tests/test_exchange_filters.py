"""Pure unit tests for app/exchange_filters.py."""
from __future__ import annotations

from app import exchange_filters as ef


def test_bundled_filters_cover_futures_assets() -> None:
    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"):
        f = ef.BUNDLED[sym]
        assert f.step_size > 0
        assert f.tick_size > 0
        assert f.min_notional > 0


def test_legal_order_and_min_order_usdt() -> None:
    res = ef.legal_order("BTCUSDT", 100_000.0, 0.002, 1, transport=lambda *a, **k: None)
    assert isinstance(res, dict)
    mo = ef.min_order_usdt("BTCUSDT", 100_000.0, transport=lambda *a, **k: None)
    assert mo >= ef.DEFAULT_MIN_NOTIONAL
