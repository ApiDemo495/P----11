"""The CONNECT BINANCE button must DO something, and say what happened.

Live report: "i don't want simulation fake data i want everything real" —
while the header offered a CONNECT BINANCE button that only opened execution
settings, and `PUT /api/settings` silently dropped `feed_mode`. There was no
path from "the chip says SIMULATED" to "the tape is real" except restarting
with FEED_MODE=binance.

`MarketFeed.connect_real()` is that path. These tests pin the two outcomes
that matter: it adopts the real tape when the exchange answers, and it reports
the real error (and keeps the simulator) when it does not — never a silent
fallback, never a false "connected".
"""
from __future__ import annotations

import asyncio

import pytest


def _mkfeed(monkeypatch, tmp_path, *, works: bool):
    """A MarketFeed whose exchange either answers or is unreachable."""
    import app.feed as F

    def _state(sym):
        # the REAL SymbolState: a hand-written stub drifts from __slots__ and
        # fails on the first attribute the production code touches
        st = F.SymbolState(sym)
        st.closes = [68000.0, 68010.0, 68020.0] * 20
        st.times = list(range(60, 60 * 60, 60))
        st.volumes = [1.0] * 60
        st.opens = [68000.0] * 60
        st.highs = [68030.0] * 60
        st.lows = [67990.0] * 60
        st.sources = ["sim"] * 60
        return st

    feed = F.MarketFeed.__new__(F.MarketFeed)       # no I/O in __init__
    feed.mode = "sim"
    feed.source = "sim"
    feed.states = {s: _state(s) for s in F.SYMBOL_ORDER}
    feed._probing = False
    feed._sim_tasks = []
    feed._tasks = []
    feed._real_error = ""
    feed._real_attempts = 0
    feed.last_real_delivery = 0.0
    feed.rejected = feed.updates = feed.switches = feed.quote_prints = 0
    feed.last_delivery = 0.0
    feed._recent = []
    feed._sim_price = dict(F.SIM_BASE_PRICES)

    async def ok_start():
        for st in feed.states.values():
            st.last_tick = 1.0            # a real print landed
        if not works:
            raise ConnectionError("TLS/SSL connection has been closed (EOF)")

    def noop(*a, **k):     # note() is synchronous
        return None

    object.__setattr__(feed, "_start_binance", ok_start)
    feed.note = noop
    return feed, F


def test_connect_real_adopts_the_tape_when_the_exchange_answers(monkeypatch, tmp_path):
    feed, F = _mkfeed(monkeypatch, tmp_path, works=True)
    out = asyncio.run(feed.connect_real())
    assert out["ok"] is True, out
    assert feed.mode == "binance", "the tape family must actually switch"
    assert out["mode"] == "binance"
    assert feed._real_error == ""


def test_connect_real_reports_the_error_and_keeps_the_simulator(monkeypatch, tmp_path):
    feed, F = _mkfeed(monkeypatch, tmp_path, works=False)
    out = asyncio.run(feed.connect_real())
    assert out["ok"] is False
    assert "TLS/SSL" in out["error"]
    assert feed.mode == "sim", "a failed connect must not pretend to be live"
    # and the failure is recorded for the chip, not swallowed
    assert feed._real_attempts == 1
    stats_src = (F.__file__)
    with open(stats_src) as _fh:
        assert "real_reason" in _fh.read()


def test_connect_real_is_idempotent_and_reports_already_connected():
    feed, F = _mkfeed(None, None, works=True)
    feed.mode = "binance"
    out = asyncio.run(feed.connect_real())
    assert out["ok"] is True and out.get("already") is True


def test_settings_has_no_model_selector_and_names_unapplied_keys():
    """There is one measured system; unknown settings stay visibly ignored."""
    with open("app/main.py") as _fh:
        src = _fh.read()
    i = src.index('@app.put("/api/settings")')
    j = src.index("@app.get(", i)
    block = src[i:j]
    assert '"ignored"' in block
    assert 'if k == "system_mode"' not in block
    assert '@app.post("/api/system/mode")' not in src
    with open("static/index.html") as _fh:
        html = _fh.read()
    with open("static/app.js") as _fh:
        js = _fh.read()
    assert 'id="btn-system"' not in html
    assert "/api/system/mode" not in js



def test_connect_route_exists():
    with open("app/main.py") as _fh:
        src = _fh.read()
    assert '@app.post("/api/feeds/connect")' in src
    with open("static/app.js") as _fh:
        js = _fh.read()
    assert 'api("/api/feeds/connect"' in js, "the button must hit the route"


# ─────────────── 2026-12: live fapi rings for E10 / F41 ───────────────
# The fetcher's whole network boundary is httpx.AsyncClient — mocked
# here. Every path fails OPEN: blocked fapi keeps the offline
# zero_reason / derivs archive, never a fabricated input.

def test_trade_sizes_prefers_live_ring_then_fapi_seed_then_empty():
    from collections import deque

    import app.feed as F
    feed = F.MarketFeed()
    assert feed.trade_sizes("BTC") == []          # honest empty
    feed._fapi_qty["BTC"] = deque([0.5] * 30)     # fapi aggTrades seed
    got = feed.trade_sizes("BTC")
    assert len(got) == 30 and got[0] == 0.5
    feed.micro._qty["BTC"] = deque([2.0] * 25)    # live WS ring wins
    got = feed.trade_sizes("BTC")
    assert len(got) == 25 and got[0] == 2.0
    feed.micro._qty["BTC"] = deque([2.0] * 5)     # thin live ring
    got = feed.trade_sizes("BTC")
    assert len(got) == 35                          # seed + live tail


def test_funding_rates_ring_bounds():
    from collections import deque

    import app.feed as F
    feed = F.MarketFeed()
    assert feed.funding_rates("BTC") is None      # before the first poll
    feed._fapi_funding["BTC"] = deque(
        [0.0001 * i for i in range(12)])
    got = feed.funding_rates("BTC")
    assert got is not None and len(got) == 8       # F41 reads the last 8
    assert got[-1] == pytest.approx(0.0001 * 11)   # newest last


class _Resp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _Client:
    """Mocked httpx.AsyncClient — first matching URL fragment wins."""

    def __init__(self, routes):
        self.routes = routes

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url, params=None):
        for key, resp in self.routes.items():
            if key in url:
                return resp
        return _Resp(404, None)


def test_fapi_once_populates_rings_from_mocked_fapi(monkeypatch):
    import app.feed as F
    feed = F.MarketFeed()
    prem = _Resp(200, [{"symbol": "BTCUSDT", "lastFundingRate": "0.0001"},
                       {"symbol": "ETHUSDT", "lastFundingRate": "-0.0002"}])
    # fundingRate history is newest-first (Binance reverse chronology)
    fund = _Resp(200, [{"fundingRate": f"0.000{7 - i}"} for i in range(8)])
    agg = _Resp(200, [{"q": str(0.1 * (i + 1))} for i in range(30)])
    routes = {"premiumIndex": prem,
              "fapi/v1/fundingRate": fund,
              "aggTrades": agg}
    monkeypatch.setattr(F.httpx, "AsyncClient", lambda **kw: _Client(routes))
    asyncio.run(feed._fapi_once())
    got = feed.funding_rates("BTC")
    assert got is not None and len(got) == 8
    assert got[-1] == pytest.approx(0.0007)        # newest last
    assert feed.funding_rates("ETH") is not None
    sizes = feed.trade_sizes("BTC")
    assert len(sizes) >= 20                        # E10 measurable now
    assert sizes[-1] == pytest.approx(3.0)
    # a second pass must not double-seed history
    asyncio.run(feed._fapi_once())
    assert len(feed._fapi_funding["BTC"]) <= 64


def test_fapi_loop_fails_open_when_fapi_is_blocked(monkeypatch):
    import app.feed as F
    feed = F.MarketFeed()

    class _Boom:
        async def __aenter__(self):
            raise ConnectionError("blocked region")

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(F.httpx, "AsyncClient", lambda **kw: _Boom())

    async def _run():
        task = asyncio.create_task(feed._fapi_loop())
        await asyncio.sleep(0.05)
        alive = not task.done()                   # still polling, not dead
        feed._stop.set()
        await asyncio.wait_for(task, timeout=2)
        return alive

    assert asyncio.run(_run()), (
        "a blocked fapi must never kill the poll loop")


def test_funding_series_prefers_live_feed_ring():
    from types import SimpleNamespace

    from app.engine import PredictionEngine
    eng = PredictionEngine.__new__(PredictionEngine)
    eng._funding_cache = {}
    eng.feed = SimpleNamespace(funding_rates=lambda s: [0.0009, 0.0008])
    assert PredictionEngine._funding_series(eng, "BTC") == [0.0009, 0.0008]
    # live gone → the cached/offline path, honestly None without archive
    eng.feed = SimpleNamespace(funding_rates=lambda s: None)
    assert PredictionEngine._funding_series(eng, "BTC") == [0.0009, 0.0008]
    eng2 = PredictionEngine.__new__(PredictionEngine)
    eng2._funding_cache = {}
    eng2.feed = SimpleNamespace()                 # no fapi accessor at all
    assert PredictionEngine._funding_series(eng2, "ETH") is None
