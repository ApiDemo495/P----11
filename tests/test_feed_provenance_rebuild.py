"""End-to-end mocked integration tests for the rebuilt feed/provenance pipeline."""
from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

import httpx
import pytest

from app import chartlink
from app import feed as feed_module
from app.feed import (
    BINANCE_REST_LADDER,
    BINANCE_REST_VISION,
    BINANCE_WS_VISION,
    BOOT_BACKFILL_BARS,
    SYMBOL_ORDER,
    MarketFeed,
)

ROOT = Path(__file__).resolve().parent.parent


def _run(coro):
    return asyncio.run(coro)


def _minute_bars(n: int = 40, base: float = 70000.0, src: str = "binance-rest"):
    end = (int(time.time()) // 60) * 60 - 60
    return [
        (end - (n - 1 - i) * 60, base, base + 10.0, base - 10.0, base + 2.0, 12.0, src)
        for i in range(n)
    ]


def test_vision_rest_host_is_data_api_and_ws_is_data_stream():
    assert BINANCE_REST_VISION == "https://data-api.binance.vision"
    assert BINANCE_REST_LADDER[0] == "https://data-api.binance.vision"
    assert "data-stream.binance.vision" not in BINANCE_REST_LADDER
    assert BINANCE_WS_VISION.startswith("wss://data-stream.binance.vision")
    assert 60 <= BOOT_BACKFILL_BARS <= 5000


def test_ws_blocked_rest_200_yields_live_rest_and_provenance_ok(monkeypatch):
    """WS silent/blocked + REST data-api.binance.vision 200 -> LIVE_REST."""
    monkeypatch.delenv("P11_ALLOW_SIM", raising=False)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")
    f = MarketFeed()

    async def _fake_klines(client, base, ex_symbol, *, end_ms=None, count=None):
        assert base == "https://data-api.binance.vision"
        return _minute_bars(40, 70000.0, "binance-rest")

    async def _noop_loop(self=None):
        await asyncio.sleep(0.05)

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"openPrice": "69900", "lastPrice": "70002"}

    async def _fake_get(self, url, params=None, **kw):
        return _FakeResp()

    monkeypatch.setattr(f, "_fetch_symbol_klines", _fake_klines)
    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    monkeypatch.setattr(f, "_binance_ws_loop", _noop_loop)
    monkeypatch.setattr(f, "_binance_rest_poll_loop", _noop_loop)
    monkeypatch.setattr(f, "_forceorder_loop", _noop_loop)
    monkeypatch.setattr(f, "_fapi_loop", _noop_loop)

    try:
        out = _run(f.connect_real())
        assert out["ok"] is True
        st = f.stats()
        assert st["data_mode"] == "LIVE_REST"
        assert st["transport"] == "rest"
        assert st["active_venue"] == "binance"
        assert st["active_source"] == "binance-rest"
        assert st["provenance_ok"] is True
        assert st["provenance_reason"] is None
        assert st["bar_count"] == 40 * len(SYMBOL_ORDER)
        assert f.states["BTC"].live_price > 0
        rep = chartlink.link_report(f, "BTC")
        assert rep["ok"] is True
        assert rep["delta_bps"] is not None and math.isfinite(rep["delta_bps"])
        assert rep["data_mode"] == "LIVE_REST"
    finally:
        _run(f.stop())


def test_ws_reconnect_upgrades_live_rest_to_live_ws_without_losing_bars(monkeypatch):
    monkeypatch.delenv("P11_ALLOW_SIM", raising=False)
    f = MarketFeed()
    f.mode = "binance"
    f.provider = "binance"
    f._apply_backfill_rows({s: _minute_bars(40, 70000.0, "binance-rest") for s in SYMBOL_ORDER})
    now = time.time()
    f.last_real_delivery = now
    f.last_rest_delivery = now
    f.source = "binance-rest"
    st1 = f.stats()
    assert st1["data_mode"] == "LIVE_REST"
    bars_before = len(f.states["BTC"].times)

    # Simulate 2 valid WS kline ticks arriving
    f.last_ws_delivery = now
    f._ws_ok_streak = 2
    f.note("binance-ws")
    f.states["BTC"].push_bar(
        f.states["BTC"].times[-1] + 60, 70010.0, 5.0,
        70002.0, 70015.0, 70000.0, source="binance-ws")
    f._symbol_sources["BTC"] = "binance-ws"
    st2 = f.stats()
    assert st2["data_mode"] == "LIVE_WS"
    assert st2["transport"] == "ws"
    assert st2["active_source"] == "binance-ws"
    assert st2["provenance_ok"] is True
    assert len(f.states["BTC"].times) == bars_before + 1
    assert st2["switches"] == 0  # same real writer family


def test_partial_venue_kraken_fills_missing_bnb_from_secondary(monkeypatch):
    f = MarketFeed()
    now_ms = (int(time.time()) // 60) * 60_000 - 60_000
    now_s = now_ms // 1000
    prev_s = now_s - 60
    k_prev = [prev_s, "69990", "70005", "69985", "70000", "69995", "1.2", 8]
    k_row = [now_s, "70000", "70010", "69990", "70005", "70000", "1.5", 10]
    cb_row = [prev_s, 599.0, 601.0, 600.0, 600.5, 10.0]

    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    async def _fake_get(self, url, params=None, **kw):
        if "kraken.com" in url and "OHLC" in url:
            return _Resp({"error": [], "result": {"XXBTZUSD": [k_prev, k_row], "last": prev_s}})
        if "exchange.coinbase.com" in url and "candles" in url:
            return _Resp([cb_row])
        if "kraken.com" in url and "Ticker" in url:
            return _Resp({"error": [], "result": {"XXBTZUSD": {"c": ["70005.0", "1"]}}})
        return _Resp({})

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    pushed = _run(f._fetch_backfill_provider("kraken"))
    assert pushed > 0
    assert f.states["BNB"].closes, "BNB missing on Kraken must be filled from secondary venue"
    assert f._symbol_sources["BNB"] == "coinbase-rest"


def test_chartlink_never_emits_infinity_or_nan_on_zero_quote():
    rep = chartlink.candle_tape_integrity([], live_price=0.0, family="unknown", foreign_bars=0)
    assert rep["ok"] is False
    assert rep["delta_bps"] is None
    assert "live-quote-unavailable" in rep["reasons"]
    assert "no-active-candles" in rep["reasons"]
    assert "Infinity" not in str(rep) and "NaN" not in str(rep)

    rep2 = chartlink.candle_tape_integrity(
        [{"t": int(time.time()) - 60, "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.0}],
        live_price=0.0, family="archive", foreign_bars=0)
    assert rep2["delta_bps"] is None
    assert "stale-candles" not in rep2["reasons"]


def test_all_venues_blocked_yields_honest_offline_zero_fake_prices(monkeypatch):
    monkeypatch.delenv("P11_ALLOW_SIM", raising=False)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")
    f = MarketFeed()

    async def _empty_arch():
        return False

    async def _dead_backfill():
        raise ConnectionError("000 ConnectError (test)")

    monkeypatch.setattr(f, "_load_disk_archive", _empty_arch)
    monkeypatch.setattr(f, "_fetch_backfill", _dead_backfill)
    try:
        out = _run(f.connect_real())
        assert out["ok"] is False
        st = f.stats()
        assert st["simulated"] is False or st["data_mode"] == "OFFLINE"
        assert st["data_mode"] == "OFFLINE"
        assert st["provenance_ok"] is False
        assert "ConnectError" in (st["last_error"] or "")
        assert all(f.states[s].live_price == 0.0 for s in SYMBOL_ORDER)
    finally:
        _run(f.stop())


def test_js_single_source_of_truth_and_no_infinity_desync():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "function canonicalFeedState(" in js
    assert js.count("setInterval(") == 1
    assert "Math.abs(Number(tapeLast.close) - _liveN) / _liveN : null;" in js
    assert "family === \"archive\"" in js
    assert 'S.snap?.chips?.local_model === "on"' in js
    import re as _re
    assert _re.search(r'app\.js\?v=r(?:5[1-9]|[6-9]\d|\d{3,})', (ROOT / "static" / "index.html").read_text(encoding="utf-8"))
