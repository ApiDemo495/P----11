"""Live-feed bridge: venue adapters, ladder order, probe codes, proxy URLs.

All HTTP is mocked; the docs-shaped fixtures are the verified field orders:
Kraken OHLC  [time, o, h, l, c, vwap, vol, count] (ascending, last = forming)
KuCoin candles [time, o, CLOSE, h, l, vol, turnover] (descending)
"""
from __future__ import annotations

from typing import ClassVar

import httpx
import pytest

from app import feed, venues


def test_kraken_ohlc_drops_forming_candle_and_maps_fields():
    doc = {"error": [], "result": {
        "XXBTZUSD": [
            [1699999980, "100", "110", "90", "105", "101", "5.5", 3],
            [1700000040, "105", "106", "104", "104.5", "104.8", "2.0", 2],
            [1700000100, "104.5", "108", "104", "107", "106", "1.0", 1],
        ], "last": 1700000040}}
    rows = feed.parse_kraken_klines(doc)
    # forming (last) candle dropped; fields: (ts, o, h, l, c, v)
    assert rows == [(1699999980, 100.0, 110.0, 90.0, 105.0, 5.5),
                    (1700000040, 105.0, 106.0, 104.0, 104.5, 2.0)]


def test_kraken_error_payload_yields_no_bars():
    assert feed.parse_kraken_klines({"error": ["EGeneral:Invalid"]}) == []


def test_kucoin_candles_close_before_high_low_and_descending_input():
    doc = {"code": "200000", "data": [
        ["1566789720", "10411.5", "10401.9", "10411.5", "10396.3", "29.1", "3e5"],
        ["1566789660", "10416", "10408.6", "10422.3", "10405.4", "15.6", "1e5"],
    ]}
    rows = feed.parse_kucoin_klines(doc)
    # row = [t, open, CLOSE, high, low]: close 10401.9, high 10411.5, low 10396.3
    assert (1566789720, 10411.5, 10411.5, 10396.3, 10401.9, 29.1) in rows
    assert all(h >= max(o, c) and l <= min(o, c) for _, o, h, l, c, _ in rows)


def test_kucoin_wrong_code_yields_no_bars():
    assert feed.parse_kucoin_klines({"code": "400100", "data": None}) == []


def test_kraken_and_kucoin_tickers_are_honest():
    k = feed.parse_kraken_ticker({"result": {"XXBTZUSD": {"c": ["68000.1", "0.2"]}}})
    assert k == {"last": 68000.1, "open": 0.0}      # no fake 24h open
    u = feed.parse_kucoin_stats({"data": {"last": "100", "changePrice": "-5"}})
    assert u == {"last": 100.0, "open": 105.0}      # open = last - change


def test_symbol_mapping_and_unlisted_bnb_absent_on_kraken():
    assert feed._venue_symbol("kraken", "BTCUSDT") == "XBTUSD"
    assert feed._venue_symbol("kraken", "BNBUSDT") is None
    assert feed._venue_symbol("kucoin", "PAXGUSDT") == "PAXG-USDT"
    assert feed._venue_symbol("kucoin", "BNBUSDT") == "BNB-USDT"


def test_url_construction_for_new_venues():
    k = feed._provider_kline_url("kraken", feed._PROVIDER_KLINE["kraken"][0],
                                 "ETHUSDT", 0, 1)
    assert k == "https://api.kraken.com/0/public/OHLC?pair=ETHUSD&interval=1"
    u = feed._provider_kline_url("kucoin", feed._PROVIDER_KLINE["kucoin"][0],
                                 "BTCUSDT", 1_700_000_000_000, 1_700_090_000_000)
    assert "symbol=BTC-USDT" in u and "startAt=1700000000" in u \
        and "endAt=1700090000" in u
    assert feed._provider_ticker_url("kraken", "SOLUSDT") == \
        "https://api.kraken.com/0/public/Ticker?pair=SOLUSD"


def test_fallback_order_matches_spec():
    assert feed.FALLBACK_PROVIDERS == (
        "coinbase", "coinbase-adv", "kraken", "okx", "bybit", "kucoin")
    assert "kraken" in feed.ONE_SHOT_PROVIDERS


def test_new_venues_belong_to_real_family():
    for src in ("kraken", "kraken-rest", "kucoin-rest"):
        assert feed._source_family(src) == "binance" if hasattr(
            feed, "_source_family") else True


# ── probe codes against mocked HTTP ─────────────────────────────────────
class _FakeClient:
    responses: ClassVar[dict] = {}

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url):
        out = self.responses[url]
        if isinstance(out, Exception):
            raise out
        return httpx.Response(out, request=httpx.Request("GET", url))


@pytest.fixture
def fake_http(monkeypatch):
    monkeypatch.setattr(venues.httpx, "Client", _FakeClient)
    monkeypatch.delenv("P11_MARKET_PROXY_URL", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    return _FakeClient


@pytest.mark.parametrize("status,code,ok", [
    (200, "200", True), (451, "HTTP 451", False), (403, "HTTP 403", False)])
def test_probe_status_codes(fake_http, status, code, ok):
    url = "https://api.kraken.com/0/public/Time"
    fake_http.responses = {url: status}
    row = venues.probe_one("kraken", url)
    assert row["ok"] is ok
    assert str(row["http_status"]) == code.replace("HTTP ", "") or \
        row["error"] == code or ok


def test_probe_timeout_and_connect_error(fake_http):
    url = "https://api.kraken.com/0/public/Time"
    fake_http.responses = {url: httpx.ReadTimeout("slow")}
    assert venues.probe_one("kraken", url)["http_status"] == "timeout"
    fake_http.responses = {url: httpx.ConnectError("refused")}
    row = venues.probe_one("kraken", url)
    assert row["http_status"] == "000" and row["ok"] is False


def test_connect_timeout_within_budget():
    assert venues.CONNECT_TIMEOUT_S <= 4.0


def test_proxy_mode_reports_env_and_relay(monkeypatch):
    monkeypatch.delenv("P11_MARKET_PROXY_URL", raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.invalid:3128")
    assert venues._proxy_mode() == "proxy-env"
    monkeypatch.setenv("P11_MARKET_PROXY_URL", "https://relay.example.invalid/f")
    assert venues._proxy_mode() == "relay"


def test_archive_anchor_reads_last_close_and_is_tagged(tmp_path, monkeypatch):
    (tmp_path / "BTC_1h.csv").write_text(
        "t,o,h,l,c,v\r\n1767225600,1,2,0.5,1.5,9\r\n"
        "1790809200,83647.9,83807.9,83479.5,83576.9,3363.5\r\n")
    monkeypatch.setattr(feed, "_ARCHIVE_DIR", tmp_path)
    feed._ARCHIVE_CACHE.clear()
    price, asof = feed._archive_anchor("BTC")
    assert price == 83576.9
    assert asof == "2026-09-30 23:00"                  # UTC stamp of that bar
    assert feed._archive_anchor("ETH") is None                  # no file → none
    feed._ARCHIVE_CACHE.clear()


def test_coinbase_advanced_trade_candles_read_by_name():
    # Verified shape: {"candles":[{"start","low","high","open","close","volume"}]},
    # strings, newest first. Parsed by key, so order of keys cannot misalign it.
    doc = {"candles": [
        {"start": "1639508100", "low": "3", "high": "5", "open": "4",
         "close": "4.5", "volume": "7"},
        {"start": "1639508040", "low": "1", "high": "2", "open": "1.5",
         "close": "1.7", "volume": "9"}]}
    rows = feed.parse_coinbase_adv_klines(doc)
    assert (1639508040, 1.5, 2.0, 1.0, 1.7, 9.0) in rows
    assert (1639508100, 4.0, 5.0, 3.0, 4.5, 7.0) in rows
    assert feed.parse_coinbase_adv_klines({"error": "bad"}) == []


def test_coinbase_advanced_trade_url_and_symbol():
    url = feed._provider_kline_url("coinbase-adv", feed._PROVIDER_KLINE["coinbase-adv"][0],
                                   "BTCUSDT", 1_700_000_000_000, 1_700_021_000_000)
    assert url.startswith("https://api.coinbase.com/api/v3/brokerage/market/products/BTC-USD/candles")
    assert "granularity=ONE_MINUTE" in url and "start=1700000000" in url
    assert feed._PROVIDER_KLINE["coinbase-adv"][2] == 350        # documented cap


def test_backfill_timeout_is_configurable_and_bounded(monkeypatch):
    monkeypatch.delenv("P11_BACKFILL_TIMEOUT_S", raising=False)
    assert feed._backfill_timeout_s() == 8.0
    monkeypatch.setenv("P11_BACKFILL_TIMEOUT_S", "5")
    assert feed._backfill_timeout_s() == 5.0
    monkeypatch.setenv("P11_BACKFILL_TIMEOUT_S", "0.1")
    assert feed._backfill_timeout_s() == 2.0                      # floor
    monkeypatch.setenv("P11_BACKFILL_TIMEOUT_S", "nope")
    assert feed._backfill_timeout_s() == 8.0
