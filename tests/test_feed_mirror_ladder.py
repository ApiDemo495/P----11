"""Phase-1 (2026-12-19) bug-hunt receipts: the real-feed ladder.

Covers, without a network:
- provider sources join the REAL single-writer family;
- the Binance mirror ladder + Bybit/OKX/Coinbase fallbacks and the
  revive ping that reaches past a dead Binance;
- pure venue parsers (payload shapes) and ticker day_open;
- the SIM ±15 % anchor clamp that stopped the runaway tape
  (BTC 278,745 on screen vs a ~47k real market);
- SOURCE Δ: a sim tape is labelled N/A (SIM), never a fake bps delta;
- the Phase-1.2/1.3 pins: calculation_period rebuilt after the final
  stage, TP1 rounded in the stage line, toast cap, ISSUED level guard,
  boot-pill watchdog.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from conftest import run_sync

from app import feed as feed_module
from app.feed import (
    BINANCE_REST_LADDER,
    FALLBACK_PROVIDERS,
    SIM_ANCHOR_BAND,
    MarketFeed,
    _family,
    parse_bybit_klines,
    parse_bybit_ticker,
    parse_coinbase_klines,
    parse_coinbase_stats,
    parse_okx_klines,
    parse_okx_ticker,
)


# ── family + ladder ──────────────────────────────────────────────────────
def test_fallback_venue_sources_share_the_real_family():
    """Bybit/OKX/Coinbase writers are REAL — the single-writer rule
    separates real from sim, not one venue from another."""
    for src in ("bybit-rest", "bybit-ws", "okx-rest", "okx-ws",
                "coinbase-rest", "coinbase-ws"):
        assert _family(src) == "binance", src
    assert _family("sim") == "sim"
    assert _family("binance-ws-pretend") == "unknown"


def test_ladder_has_binance_mirrors_and_three_fallbacks():
    assert len(BINANCE_REST_LADDER) >= 3
    assert any("vision" in base for base in BINANCE_REST_LADDER)
    assert FALLBACK_PROVIDERS == ("coinbase", "coinbase-adv", "kraken", "okx", "bybit", "kucoin")


# ── pure venue parsers ───────────────────────────────────────────────────
def test_bybit_kline_parser_is_newest_first_and_minute_floored():
    doc = {"result": {"list": [
        ["1700000060000", "1", "2", "0.5", "1.5", "7", "9"],
        ["1700000000000", "1", "2", "0.5", "1.4", "6", "8"],
        ["garbage"],
    ]}}
    rows = parse_bybit_klines(doc)
    # venue order preserved (newest first), minute floored, junk dropped —
    # the window merge sorts ascending later
    assert rows == [(1700000040, 1.0, 2.0, 0.5, 1.5, 7.0),
                    (1699999980, 1.0, 2.0, 0.5, 1.4, 6.0)]


def test_okx_and_coinbase_kline_parsers():
    okx = {"data": [["1700000060000", "1", "2", "0.5", "1.5", "7",
                     "0", "0", "1"]]}
    assert parse_okx_klines(okx) == [(1700000040, 1.0, 2.0, 0.5, 1.5, 7.0)]
    cb = [[1700000060, "0.5", "2", "1", "1.5", "7"], "junk", [None]]
    assert parse_coinbase_klines(cb) == [
        (1700000040, 1.0, 2.0, 0.5, 1.5, 7.0)]


def test_ticker_parsers_feed_day_open():
    bybit = {"result": {"list": [{"lastPrice": "68000",
                                  "price24hPcnt": "0.02"}]}}
    pb = parse_bybit_ticker(bybit)
    assert pb["last"] == 68000.0
    assert abs(pb["open"] - 68000.0 / 1.02) < 0.01
    okx = {"data": [{"last": "68001", "open24h": "67000"}]}
    assert parse_okx_ticker(okx) == {"last": 68001.0, "open": 67000.0}
    cb = {"last": "68002", "open": "67100"}
    assert parse_coinbase_stats(cb) == {"last": 68002.0, "open": 67100.0}


# ── ladder control flow ──────────────────────────────────────────────────
def test_backfill_falls_through_to_first_working_rung(monkeypatch):
    feed = MarketFeed()
    tried: list[str] = []

    async def dead_binance(base: str) -> int:
        tried.append(base)
        raise RuntimeError("geo-refused")

    async def live_bybit(provider: str) -> int:
        tried.append(provider)
        return 7

    monkeypatch.setattr(feed, "_fetch_backfill_binance", dead_binance)
    monkeypatch.setattr(feed, "_fetch_backfill_provider", live_bybit)
    assert run_sync(feed._fetch_backfill()) == 7
    assert feed.provider == "coinbase"              # first fallback rung
    assert tried == [BINANCE_REST_LADDER[0], "coinbase"]


def test_backfill_raises_when_every_rung_is_down(monkeypatch):
    feed = MarketFeed()

    async def boom(*_a, **_k) -> int:
        raise RuntimeError("all venues down")

    monkeypatch.setattr(feed, "_fetch_backfill_binance", boom)
    monkeypatch.setattr(feed, "_fetch_backfill_provider", boom)
    with pytest.raises(RuntimeError, match="all venues down"):
        run_sync(feed._fetch_backfill())


def test_revive_probe_reaches_past_a_dead_binance(monkeypatch):
    """The old revive pinged ONLY api.binance.com — with Binance
    geo-blocked the simulator could never come back. The ladder must
    walk on to Bybit."""
    feed = MarketFeed()
    seen: list[str] = []

    class Resp:
        status_code = 200

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def get(self, url: str):
            seen.append(url)
            if "bybit" in url:
                return Resp()
            raise RuntimeError("blocked")

    monkeypatch.setattr(feed_module.httpx, "AsyncClient", Client)
    assert run_sync(feed._probe_real()) is True
    assert seen[0].startswith("https://data-stream.binance.vision")
    assert any("api.binance.com" in u for u in seen)
    assert any("api.bybit.com" in u for u in seen)


# ── SIM anchoring (the runaway-tape fix) ─────────────────────────────────
def test_sim_clamp_caps_at_15_percent_and_pulls_home():
    feed = MarketFeed()
    feed._sim_anchor["BTC"] = 100.0
    hi = 100.0 * (1.0 + SIM_ANCHOR_BAND)
    lo = 100.0 * (1.0 - SIM_ANCHOR_BAND)
    capped_hi = feed._sim_clamp("BTC", 500.0)
    capped_lo = feed._sim_clamp("BTC", 1.0)
    assert capped_hi <= hi and capped_hi > hi - 0.5     # capped, then pulled
    assert capped_lo >= lo and capped_lo < lo + 0.5
    # no anchor yet → price untouched (fail-open)
    assert feed._sim_clamp("ETH", 4242.0) == 4242.0


def test_bootstrap_walk_never_leaves_the_anchor_band(monkeypatch):
    """90 days of regime-switching pre-history used to drift BTC to
    +311 % (278,745 on screen). Every seeded bar must sit inside the
    ±15 % band around the last-known real spot."""
    feed = MarketFeed()
    feed._sim_anchor["BTC"] = 47_000.0
    monkeypatch.setattr(
        feed_module, "secondary_klines",
        lambda _sym, ttl=0.0, opener=None: {"ok": False})   # offline fail-open
    try:
        run_sync(feed._start_sim())
        st = feed.state("BTC")
        lo = 47_000.0 * (1.0 - SIM_ANCHOR_BAND)
        hi = 47_000.0 * (1.0 + SIM_ANCHOR_BAND)
        assert len(st.closes) > 100_000                    # full pre-history
        assert all(lo - 1e-6 <= c <= hi + 1e-6 for c in st.closes)
        # day_open is the bar from ~24h ago, not the oldest bar (that
        # printed +311 % "today" moves on screen)
        assert st.day_open == st.closes[-1440]
    finally:
        for t in list(feed._sim_tasks):
            t.cancel()


def test_anchor_refresh_prefers_a_real_quote_over_the_base(monkeypatch):
    feed = MarketFeed()
    monkeypatch.setattr(
        feed_module, "secondary_klines",
        lambda sym, ttl=0.0, opener=None: {"ok": True, "close": 47_000.0}
        if sym == "BTC" else {"ok": False})
    run_sync(feed._refresh_sim_anchors())
    assert feed._sim_anchor["BTC"] == 47_000.0
    # others fail-open to the historical base (never 0, never a crash)
    assert feed._sim_anchor["ETH"] > 0


# ── SOURCE Δ honesty ─────────────────────────────────────────────────────
def test_source_delta_is_na_sim_for_a_simulated_tape():
    from app.price_action import analyze

    bars = []
    base = 1700000000000
    for i in range(400):
        c = 47_000.0 + i * 0.5
        bars.append({"t": base + i * 60000, "o": c - 0.4, "h": c + 1.2,
                     "l": c - 1.1, "c": c, "v": 4.0})
    r = analyze("BTC", "tf1", bars_1m=bars, price=bars[-1]["c"],
                tf_minutes=40, daily=[],
                now=bars[-1]["t"] / 1000.0 + 600.0,
                second_basis={"ok": False, "sim": True})
    assert r["source_delta_bps"] is None
    assert r["sources"]["second_source_kind"].startswith("N/A (SIM)")


# ── Phase-1.2 / 1.3 pins (source-order, no server) ──────────────────────
def test_calculation_period_is_rebuilt_after_the_final_stage():
    src = Path("app/engine_analyse.py").read_text(encoding="utf-8")
    i_final = src.index('job, "final", "done"')
    i_rebuild = src.index('final["calculation_period"] = {')
    assert i_rebuild > i_final, "footer snapshot must postdate Stage 10"
    assert '"stage": e["stage"]' in src[i_rebuild:i_rebuild + 400]


def test_stage_line_rounds_tp1_and_sl():
    src = Path("app/engine_analyse.py").read_text(encoding="utf-8")
    assert "TP1 {float(tps[0]['level']):.2f}" in src
    assert "SL {float(final['sl']):.2f}" in src


def test_toast_stack_is_capped_at_three():
    js = Path("static/app.js").read_text(encoding="utf-8")
    assert "wrap.children.length > 3" in js


def test_issued_toast_omits_missing_levels():
    js = Path("static/app.js").read_text(encoding="utf-8")
    assert "Number(c.tp) > 0 ? `TP ${px(c.tp)}` : null" in js
    assert "Number(c.sl) > 0 ? `SL ${px(c.sl)}` : null" in js


def test_boot_pill_watchdog_hides_on_stale_snapshots():
    js = Path("static/app.js").read_text(encoding="utf-8")
    assert "S._lastSnapAt = Date.now()" in js
    assert "Date.now() - S._lastSnapAt > 15000" in js
    assert 'S._lastSnapAt > 15000) {\n    $("#boot-chip")' in js


def test_sim_route_never_fetches_a_real_quote_for_the_delta():
    """main.py: family == sim → the basis is a SIM marker, so
    secondary_klines (and its fake 8318 bps) never runs on the loop."""
    src = Path("app/main.py").read_text(encoding="utf-8")
    assert 'basis = {"ok": False, "sim": True}' in src
    i_branch = src.index('if family == "sim":')
    i_fetch = src.index("_feed_mod.secondary_basis(symbol)")
    assert i_branch < i_fetch


# ── Phase-2A: WHY TP/SL MATH from the active call's own tuple ────────────
def test_tp_sl_block_buy_invariant_prints_contract_ratio():
    from app.explainer import _tp_sl_block

    block = _tp_sl_block({
        "direction": 1, "entry": 100.0, "price": 100.0, "atr": 2.0,
        "confidence": 0.5,
        "tps": [{"k": 1, "minutes": 10, "level": 105.0},
                {"k": 2, "minutes": 20, "level": 107.0},
                {"k": 3, "minutes": 30, "level": 109.0},
                {"k": 4, "minutes": 40, "level": 110.0}],
        "sl": 95.0, "ratio": 2.0,
    })
    # (110-100)/(100-95) = 2.00 — computed from the sealed pair, not the
    # claimed 2.0; named for the contract's horizon rung (TP4 · 40m)
    assert "CONTRACT ratio TP4 (40m):SL = 2.00" in block
    assert "claimed number" in block
    # interim R at the first tracked rung: (105-100)/(100-95) = 1.00
    assert "TP1 (10m) interim R = 1.00" in block
    assert "ACTUAL ratio" not in block


def test_tp_sl_block_sell_invariant():
    from app.explainer import _tp_sl_block

    block = _tp_sl_block({
        "direction": -1, "entry": 100.0, "price": 100.0, "atr": 2.0,
        "confidence": 0.5,
        "tps": [{"k": 1, "minutes": 10, "level": 95.0},
                {"k": 2, "minutes": 20, "level": 93.0},
                {"k": 3, "minutes": 30, "level": 91.0},
                {"k": 4, "minutes": 40, "level": 90.0}],
        "sl": 105.0,
    })
    assert "CONTRACT ratio TP4 (40m):SL = 2.00" in block   # 10 / 5
    assert "TP1 (10m) interim R = 1.00" in block


def test_tp_sl_block_refuses_a_pair_that_does_not_bracket_entry():
    """The screenshot bug: SL 284272.32 on side long + claimed ratio 2.0."""
    from app.explainer import _tp_sl_block

    block = _tp_sl_block({
        "direction": 1, "entry": 68_000.0, "price": 68_000.0, "atr": 500.0,
        "confidence": 0.6,
        "tps": [{"k": 1, "minutes": 10, "level": 68_200.0},
                {"k": 2, "minutes": 20, "level": 68_300.0},
                {"k": 3, "minutes": 30, "level": 68_350.0},
                {"k": 4, "minutes": 40, "level": 68_400.0}],
        "sl": 284_272.32,
    })
    assert "no ratio printed" in block
    assert "do not bracket entry" in block
    assert "CONTRACT ratio" not in block
    assert "interim R" not in block


def test_explain_ctx_uses_one_tuple_from_the_active_call():
    from tests.test_engine import make_engine

    engine, _feed, _e = make_engine()
    engine.last_result[("BTC", "tf1")] = {
        "direction": 1, "entry": 100.0, "sl": 95.0, "tp": 110.0,
        "atr": 2.0, "confidence": 0.5,
        "tps": [{"k": 1, "minutes": 5, "level": 110.0}],
    }
    ctx = engine.explain_ctx("dashboard", "BTC", "tf1")
    assert ctx["entry"] == 100.0
    assert ctx["sl"] == 95.0                      # the call's own SL
    assert ctx["tps"][0]["level"] == 110.0        # the call's own ladder
    assert "ratio" not in ctx                     # no claimed ratio key
