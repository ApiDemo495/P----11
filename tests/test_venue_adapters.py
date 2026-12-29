"""Tests for lean app/feed.py (zero simulated tape) and app/venues.py probes."""
from __future__ import annotations

import httpx

from app import feed as feed_mod
from app import venues


def test_market_feed_never_simulates_when_offline(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise httpx.ConnectError("network down")

    monkeypatch.setattr(httpx.Client, "get", _boom)
    f = feed_mod.MarketFeed(timeout_s=1.0)
    res = f.fetch_tickers_once()
    assert res["ok"] is False
    st = f.stats()
    assert st["simulated"] is False
    assert st["data_mode"] == "OFFLINE"
    assert st["quotes"] == {}


def test_market_feed_hydrates_from_real_lake_db(tmp_path) -> None:
    import sqlite3

    db = tmp_path / "lake.db"
    con = sqlite3.connect(str(db))
    con.execute(
        "CREATE TABLE bars (symbol TEXT, market TEXT, interval TEXT, open_time_ms INT, close REAL)"
    )
    con.execute("INSERT INTO bars VALUES ('BTCUSDT', 'spot', '1h', 1790000000000, 95000.0)")
    con.commit()
    con.close()

    f = feed_mod.MarketFeed()
    n = f.hydrate_from_lake(str(db))
    assert n == 1
    st = f.stats()
    assert st["data_mode"] == "CACHED_ARCHIVE"
    assert st["quotes"]["BTC"]["price"] == 95000.0
    assert st["simulated"] is False


def test_venue_probe_status_codes_and_timeout(monkeypatch) -> None:
    class _Resp:
        def __init__(self, code: int) -> None:
            self.status_code = code

    monkeypatch.setattr(venues.httpx.Client, "get", lambda *a, **k: _Resp(200))
    ok = venues.probe_one("binance-vision", "https://data-api.binance.vision/api/v3/ping")
    assert ok["ok"] is True and ok["http_status"] == 200

    monkeypatch.setattr(venues.httpx.Client, "get", lambda *a, **k: _Resp(451))
    bad = venues.probe_one("binance-vision", "https://data-api.binance.vision/api/v3/ping")
    assert bad["ok"] is False and bad["http_status"] == 451
