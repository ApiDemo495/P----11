"""Block 1 — SIM→LIVE auto-switch race, data_mode machine, backoff ladder.

The user's Codespace run at bcf9f9e showed the tape stuck on the simulator
(source/mode "sim", simulated True, provider None, quote_prints 0,
bars_sim 648125, switches 1, real_attempts 0, real_error "", real_reason
"real feed connected", stale sim_anchor BTC 43963.9) while /api/health
reported venues 9/9 OK. Root causes, all fixed in app/feed.py + app.js:

* `real_reason` printed "real feed connected" on ANY non-live mode when
  `_real_error == ""` — true at boot with zero attempts: a lie;
* `real_attempts` counted failure paths only (and `connect_real` even reset
  it to 0 on success), so "0" could not distinguish "never tried" from
  "tried, connected, then lost the stream";
* `switches` counted every source-label flicker (binance-rest → binance-ws)
  and missed family flips depending on which note() won the boot race;
* sim writes (bootstrap / 1 Hz loop / gap repair) bypassed the single-writer
  `_ingest_ok` gate, so a sim coroutine could stitch bars onto a live tape
  during handover, and the demote path re-bootstrapped 648k sim bars;
* sim anchors refreshed only under FEED_MODE=sim, freezing the "LIVE · REST
  snapshot" label at a stale quote.

These tests pin the fixes: the 5-state data_mode machine (LIVE /
CONNECTING / CACHED_ARCHIVE / SIM_OPT_IN / OFFLINE) with LIVE claimed only
for fresh real ticks from a named venue, the 10 → 30 → 60 → 120 s backoff
ladder, per-asset venue failover, the manual ● LIVE FEED retry (real
backfill + stream), atomic bars_sim wipes (never stitched), and the
single-writer latch in both directions. The test fixture (conftest) sets
P11_ALLOW_SIM=1 — SIM is opt-in, never the silent default.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from conftest import run_sync

from app import feed as feed_module
from app.feed import (
    DATA_MODES,
    RECOVERY_BACKOFF_S,
    MarketFeed,
    recovery_backoff_s,
)

ROOT = Path(__file__).resolve().parent.parent

# 9 public venues — the /api/health "9/9 probes OK" table the user saw.
VENUES_9 = ("binance-rest", "binance-vision", "data-api", "bybit", "okx",
            "coinbase", "coinbase-adv", "kraken", "kucoin")


def _bars(n=40, price=40000.0, src="binance-rest"):
    """Synthetic OHLCV rows in push_bar/replace_history shape (ts seconds)."""
    t0 = (int(time.time()) // 60) * 60 - n * 60
    return [(t0 + i * 60, price, price * 1.001, price * 0.999,
             price + i * 0.25, 1.5, src) for i in range(n)]


def _quiet(feed, monkeypatch):
    """Silence every network edge; keep the tape machinery real."""
    async def _no_anchors():
        return None

    async def _idle():
        try:
            while not feed._stop.is_set():
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            raise

    async def _no_auto_try():
        return None

    monkeypatch.setattr(feed, "_refresh_sim_anchors", _no_anchors)
    monkeypatch.setattr(feed, "_fapi_loop", _idle)
    monkeypatch.setattr(feed, "_forceorder_loop", _idle)
    monkeypatch.setattr(feed, "_binance_ws_loop", _idle)
    monkeypatch.setattr(feed, "_binance_rest_poll_loop", _idle)
    monkeypatch.setattr(feed_module, "BACKFILL_BARS", 60)   # fast bootstrap
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")
    # start() spawns a background _try_binance_once — park it so tests can
    # drive the handover EXPLICITLY (feed._try_real) without a race.
    feed._try_real = feed._try_binance_once
    monkeypatch.setattr(feed, "_try_binance_once", _no_auto_try)


def _wire_fake_venue(feed, monkeypatch, *, probes=None, stream=None):
    """9/9-probe table + real backfill + a mockable WS stream."""
    if probes is None:
        probes = {}
    if stream is None:
        stream = {}
    probe_results = {v: (True, None) for v in VENUES_9}   # 9/9 OK

    async def _probe():
        ok = sum(1 for _v, (good, _e) in probe_results.items() if good)
        probes["ok"] = ok
        probes["calls"] = probes.get("calls", 0) + 1
        return ok > 0

    async def _fake_backfill(base):
        rows = {s: _bars(40, 40000.0) for s in feed_module.SYMBOL_ORDER}
        return feed._apply_backfill_rows(rows)

    async def _fake_ws():
        stream["started"] = True
        try:
            while not feed._stop.is_set() and not stream.get("kill"):
                feed.last_real_delivery = time.time()
                feed.states["BTC"].last_tick = time.time()
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            raise

    monkeypatch.setattr(feed, "_probe_real", _probe)
    monkeypatch.setattr(feed, "_fetch_backfill_binance", _fake_backfill)
    monkeypatch.setattr(feed, "_binance_ws_loop", _fake_ws)
    return probe_results, probes, stream


def _src_families(feed):
    return [feed_module._family(src)
            for st in feed.states.values() for src in st.sources]


# ──────────────────────────────────────────────────────────────────────
# 1. sim → LIVE → (one dropped stream) → sim → LIVE recovery
# ──────────────────────────────────────────────────────────────────────
def test_sim_to_live_switch_one_drop_recovery_no_stale_connected_reason(
        monkeypatch):
    feed = MarketFeed()
    _quiet(feed, monkeypatch)
    _probe_results, probes, stream = _wire_fake_venue(feed, monkeypatch)
    try:
        # boot: SIM is opted in (fixture) → simulated tape, honestly labelled
        run_sync(feed.start())
        assert feed.mode == "sim"
        st0 = feed.stats()
        assert st0["data_mode"] == "SIM_OPT_IN"
        assert st0["simulated"] is True
        # ROOT-CAUSE KILL: with zero attempts the old stats printed
        # "real feed connected" exactly here.
        assert "real feed connected" not in (st0["real_reason"] or "")
        assert "real feed connected" not in st0["data_mode_reason"]
        assert feed._real_attempts == 0
        assert st0["bars_sim"] > 0

        # first handover: backfill lands REAL bars (the boot adopt path
        # fetches directly; the 9/9 probe table drives the revive path)
        run_sync(feed._try_real())
        assert feed.mode == "binance"
        st1 = feed.stats()
        assert st1["data_mode"] in ("LIVE_WS", "LIVE_REST"), st1["data_mode_reason"]
        assert st1["provider"] is not None
        assert st1["real_attempts"] >= 1, "successes count as attempts too"
        assert st1["real_attempts_ok"] >= 1
        assert st1["real_reason"] is None
        assert "real feed connected" in st1["data_mode_reason"]
        assert st1["bars_sim"] == 0, "SIM bars must be wiped ATOMICALLY"
        assert set(_src_families(feed)) == {"binance"}, "never stitched"

        # the stream DROPS (once): deliveries stop, freshness expires
        stream["kill"] = True
        feed.last_real_delivery = time.time() - (feed_module.REAL_STALE_S + 30)
        feed._next_revive = time.time() + 1000   # backoff not yet due
        run_sync(feed._reconcile_pass())
        st2 = feed.stats()
        assert feed.mode == "sim", "dropped live stream demotes (sim opt-in)"
        assert st2["data_mode"] == "SIM_OPT_IN"
        # the stale reason is cleared/replaced — never a bare connected claim
        assert st2["real_reason"] != "real feed connected"
        assert "real feed connected" not in st2["real_reason"]
        assert "SIMULATOR OPT-IN" in st2["data_mode_reason"]
        assert st2["real_attempts"] >= 1, "attempts survive the drop"
        assert feed.switches == 2, (
            "family switches: adopt(1) + demote(2) — labels never flicker")

        # recovery: backoff ladder probe + real backfill + stream adopt
        stream["kill"] = False
        stream["started"] = False
        feed._next_revive = 0.0
        run_sync(feed._reconcile_pass())
        st3 = feed.stats()
        assert probes["ok"] == 9, "the venue table must read 9/9 OK"
        assert feed.mode == "binance" and st3["data_mode"] in ("LIVE_WS", "LIVE_REST")
        assert stream["started"] is True, "recovery restarts the stream"
        assert st3["bars_sim"] == 0, "recovery wipe is atomic too"
        assert st3["real_reason"] is None
        assert "real feed connected" in st3["data_mode_reason"]
        assert set(_src_families(feed)) == {"binance"}
        assert feed.switches == 3, "adopt(1) + demote(2) + re-adopt(3)"
    finally:
        run_sync(feed.stop())


# ──────────────────────────────────────────────────────────────────────
# 2. the canonical data_mode transitions + the LIVE invariant
# ──────────────────────────────────────────────────────────────────────
def test_data_mode_five_transitions_and_live_invariant(monkeypatch):
    assert set(DATA_MODES) == {"LIVE_WS", "LIVE_REST", "CONNECTING",
                               "CACHED_ARCHIVE", "SIM_OPT_IN", "OFFLINE"}
    feed = MarketFeed()

    # LIVE — fresh real ticks AND a named venue
    feed.mode = "binance"
    feed.provider = "binance"
    feed.source = "binance-rest"
    feed.last_real_delivery = time.time()
    feed.last_rest_delivery = feed.last_real_delivery
    dm = feed.data_mode_state()
    assert dm["mode"] == "LIVE_REST" and dm["venue"] == "binance"
    assert "real feed connected" in dm["reason"]

    # CONNECTING — adopted but the ticks are stale (a ping may never be LIVE)
    feed.last_real_delivery = time.time() - 500
    dm = feed.data_mode_state()
    assert dm["mode"] == "CONNECTING"
    assert "real feed connected" not in dm["reason"]

    # CONNECTING — mode binance without a recorded venue: still not LIVE
    feed.provider = ""
    dm = feed.data_mode_state()
    assert dm["mode"] == "CONNECTING" and dm["venue"] is None
    assert "real feed connected" not in dm["reason"]

    # CACHED_ARCHIVE — real historical bars, never claimed live
    feed.mode = "archive"
    feed._archive_src = "backtest-cache"
    feed._archive_granularity = "1h"
    feed._archive_last_bar_utc = "2026-12-19T00:00:00Z"
    dm = feed.data_mode_state()
    assert dm["mode"] == "CACHED_ARCHIVE" and dm["venue"] == "backtest-cache"
    assert "2026-12-19T00:00:00Z UTC" in dm["reason"]
    assert "real feed connected" not in dm["reason"]

    # SIM_OPT_IN — opt-in flag set (conftest fixture)
    feed.mode = "sim"
    dm = feed.data_mode_state()
    assert dm["mode"] == "SIM_OPT_IN" and dm["label"] == "SIMULATED TAPE"
    assert "real feed connected" not in dm["reason"]
    assert "SIMULATED" in dm["reason"]

    # OFFLINE — no opt-in, no venue: cross-source agreement disabled
    monkeypatch.delenv("P11_ALLOW_SIM", raising=False)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")
    dm = feed.data_mode_state()
    assert dm["mode"] == "OFFLINE"
    assert "NO LIVE VENUE" in dm["reason"]
    assert "real feed connected" not in dm["reason"]

    # the LIVE invariant holds across every state: "real feed connected"
    # appears ONLY in a LIVE reason (the old stats printed it whenever
    # `_real_error == ""`, including at boot with real_attempts == 0).
    for mode_attr, provider, age in (
            ("binance", "binance", time.time()),
            ("binance", "binance", time.time() - 500),
            ("archive", "", 0), ("sim", "", 0), ("offline", "", 0)):
        feed.mode = mode_attr
        feed.provider = provider
        feed.last_real_delivery = age
        dm = feed.data_mode_state()
        if dm["mode"] in ("LIVE_WS", "LIVE_REST"):
            assert "real feed connected" in dm["reason"]
            assert dm["venue"] and age > 0
        else:
            assert "real feed connected" not in dm["reason"]

    # stats carries the authoritative fields for every consumer
    monkeypatch.setenv("P11_ALLOW_SIM", "1")   # fixture opt-in, restored
    feed.mode = "sim"
    st = feed.stats()
    assert st["data_mode"] == "SIM_OPT_IN"
    assert st["data_mode_reason"] and "active_venue" in st


# ──────────────────────────────────────────────────────────────────────
# 3. backoff ladder 10 → 30 → 60 → 120 s
# ──────────────────────────────────────────────────────────────────────
def test_recovery_backoff_sequence_10_30_60_120(monkeypatch):
    assert RECOVERY_BACKOFF_S == (10.0, 30.0, 60.0, 120.0)
    assert [recovery_backoff_s(i) for i in (1, 2, 3, 4)] == \
        [10.0, 30.0, 60.0, 120.0]
    assert recovery_backoff_s(5) == 120.0, "ladder caps at 120 s"

    feed = MarketFeed()
    _quiet(feed, monkeypatch)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")

    async def _dead_probe():
        return False

    monkeypatch.setattr(feed, "_probe_real", _dead_probe)
    feed.mode = "sim"
    try:
        scheduled = []
        for _ in range(5):
            feed._next_revive = 0.0
            now = time.time()
            run_sync(feed._reconcile_pass())
            scheduled.append(round(feed._next_revive - now, 1))
        assert scheduled == [10.0, 30.0, 60.0, 120.0, 120.0], scheduled
        assert feed._backoff_step == 5
        # every failure is recorded with its cause for data_mode_reason
        assert feed._real_attempts >= 5
        assert feed._real_error
        st = feed.stats()
        assert st["data_mode_reason"] and "attempt" in st["data_mode_reason"]
        assert st["real_attempts_log"], "the log keeps failing URLs verbatim"
        assert any(entry["detail"] for entry in st["real_attempts_log"])

        # success resets the ladder
        feed._record_real_attempt(True, venue="binance", detail="ok (test)")
        assert feed._backoff_step == 0 and feed._real_error == ""
    finally:
        run_sync(feed.stop())


# ──────────────────────────────────────────────────────────────────────
# 4. per-asset failover — one dead symbol never blocks the others
# ──────────────────────────────────────────────────────────────────────
def test_per_asset_failover_one_dead_symbol_never_blocks_the_others(
        monkeypatch):
    feed = MarketFeed()
    _quiet(feed, monkeypatch)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")
    seen: list[str] = []

    async def _klines(client, base, ex_symbol, *, end_ms=None, count=None):
        seen.append(ex_symbol)
        if ex_symbol == "PAXGUSDT":
            raise ConnectionError("geo-refused (test)")
        return _bars(20)

    monkeypatch.setattr(feed, "_fetch_symbol_klines", _klines)
    try:
        pushed = run_sync(feed._fetch_backfill_binance(
            "https://data-stream.binance.vision"))
        assert pushed >= 20 * (len(feed_module.SYMBOL_ORDER) - 1), (
            "the dead asset must not block the other symbols' backfill")
        assert seen, "every symbol was attempted"
        assert "PAXG" in feed._asset_fail
        assert "geo-refused" in feed._asset_fail["PAXG"]
        st = feed.stats()
        assert st["asset_fail"].get("PAXG"), "failures surface in stats"
        assert all(feed.states[s].closes for s in feed_module.SYMBOL_ORDER
                   if s != "PAXG"), "healthy symbols loaded real bars"

        # a SECOND dead symbol on a retry leaves the others intact
        async def _klines2(client, base, ex_symbol, *, end_ms=None,
                           count=None):
            if ex_symbol == "ETHUSDT":
                raise TimeoutError("venue timeout (test)")
            return _bars(20)

        monkeypatch.setattr(feed, "_fetch_symbol_klines", _klines2)
        run_sync(feed._fetch_backfill_binance("https://data-stream"))
        assert "PAXG" not in feed._asset_fail, (
            "a recovered symbol is cleared from the fail map")
        assert "ETH" in feed._asset_fail
        assert "timeout" in feed._asset_fail["ETH"]

        # every asset failing kills ONLY that rung (the ladder walks on)
        async def _all_dead(client, base, ex_symbol, *, end_ms=None,
                            count=None):
            raise ConnectionError("all venues down (test)")

        monkeypatch.setattr(feed, "_fetch_symbol_klines", _all_dead)
        with pytest.raises(RuntimeError, match="all assets failed"):
            run_sync(feed._fetch_backfill_binance("https://data-stream"))
    finally:
        run_sync(feed.stop())


# ──────────────────────────────────────────────────────────────────────
# 5. manual ● LIVE FEED retry — real backfill + stream, backoff reset
# ──────────────────────────────────────────────────────────────────────
def test_manual_retry_button_backfills_streams_and_resets_backoff(
        monkeypatch):
    # UI wiring: the button must hit the route, the route must call
    # connect_real (real backfill + stream), never a silent state change.
    js = (ROOT / "static" / "app.js").read_text()
    html = (ROOT / "static" / "index.html").read_text()
    main_src = (ROOT / "app" / "main.py").read_text()
    assert 'id="btn-binance"' in html, "the header keeps the LIVE FEED button"
    assert 'api("/api/feeds/connect"' in js, "the button must hit the route"
    assert '@app.post("/api/feeds/connect")' in main_src
    assert "engine.feed.connect_real()" in main_src
    assert "data_mode" in js, "the pill reads the authoritative data_mode"

    feed = MarketFeed()
    _quiet(feed, monkeypatch)
    _wire_fake_venue(feed, monkeypatch)
    feed.mode = "sim"
    feed._backoff_step = 3          # mid-ladder when pressed
    try:
        out = run_sync(feed.connect_real())
        assert out["ok"] is True, out
        assert feed.mode == "binance"
        st = feed.stats()
        assert st["data_mode"] in ("LIVE_WS", "LIVE_REST")
        assert st["bars_sim"] == 0
        assert feed._backoff_step == 0, "manual retry resets the ladder"
        assert feed._real_attempts >= 1 and feed._real_attempts_ok >= 1
        assert st["real_reason"] is None

        # a failing retry reports the error VERBATIM and counts the attempt
        async def _dead(base):
            raise ConnectionError("TLS/SSL connection has been closed (test)")

        async def _dead_probe():
            return False

        monkeypatch.setattr(feed, "_fetch_backfill_binance", _dead)
        monkeypatch.setattr(feed, "_fetch_backfill_provider", _dead)
        monkeypatch.setattr(feed, "_probe_real", _dead_probe)
        feed.mode = "sim"
        before = feed._real_attempts
        out2 = run_sync(feed.connect_real())
        assert out2["ok"] is False
        assert "TLS/SSL" in out2.get("error", "")
        assert feed._real_attempts > before
        assert feed.mode == "sim", "a failed retry never pretends to be live"
    finally:
        run_sync(feed.stop())


# ──────────────────────────────────────────────────────────────────────
# 6. single-writer latch — cross-family writes are rejected both ways
# ──────────────────────────────────────────────────────────────────────
def test_single_writer_latch_blocks_cross_family_writes_both_ways(
        monkeypatch):
    feed = MarketFeed()
    _quiet(feed, monkeypatch)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")
    monkeypatch.setattr(feed, "_refresh_sim_anchors",
                        lambda: asyncio.sleep(0))
    try:
        run_sync(feed._start_sim())
        assert feed.mode == "sim"

        # LIVE writers are REJECTED while the tape is sim (counted, honest)
        assert feed._ingest_ok("binance-ws") is False
        assert feed.rejected >= 1

        # switch to live: real bars land, then SIM writes are rejected
        feed._apply_backfill_rows(
            {s: _bars(30) for s in feed_module.SYMBOL_ORDER})
        feed._switch_tape("binance", "binance-rest")
        before = {s: len(feed.states[s].sources)
                  for s in feed_module.SYMBOL_ORDER}
        assert feed._ingest_ok("sim") is False

        # run the sim tick loop 2.2 s: it must not append a single sim bar
        async def _sim_loop_briefly():
            try:
                await asyncio.wait_for(feed._sim_tick_loop(), timeout=2.2)
            except (asyncio.TimeoutError, TimeoutError):
                pass

        run_sync(_sim_loop_briefly())
        after = {s: len(feed.states[s].sources)
                 for s in feed_module.SYMBOL_ORDER}
        assert after == before, "sim loop must be silent while live owns the tape"

        # switches count FAMILY changes only — label flicker is not a switch
        base = feed.switches
        feed.note("binance-rest")
        feed.note("binance-ws")
        assert feed.switches == base, "binance-rest→binance-ws is no switch"
        feed.note("sim")
        assert feed.switches == base + 1, "sim↔live IS a switch"
    finally:
        run_sync(feed.stop())


# ──────────────────────────────────────────────────────────────────────
# 7. no silent default simulation
# ──────────────────────────────────────────────────────────────────────
def test_no_silent_sim_default_offline_without_opt_in(monkeypatch):
    monkeypatch.delenv("P11_ALLOW_SIM", raising=False)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")

    feed = MarketFeed()
    _quiet(feed, monkeypatch)

    async def _no_archive():
        return False

    monkeypatch.setattr(feed, "_load_disk_archive", _no_archive)
    try:
        run_sync(feed.start())
        assert feed.mode == "offline", "boot never fabricates a sim tape"
        assert not feed._sim_tasks, "no simulator task may be running"
        st = feed.stats()
        assert st["data_mode"] == "OFFLINE"
        assert st["bars_sim"] == 0 and st["simulated"] is False
        assert "NO LIVE VENUE" in st["data_mode_reason"]
        assert "no simulator is running" in st["data_mode_reason"]
        assert "real feed connected" not in (st["real_reason"] or "")

        # the explicit toggle opts the simulator IN — labelled, never silent
        out = run_sync(feed.set_feed_mode("sim"))
        assert out["ok"] is True and feed.mode == "sim"
        st2 = feed.stats()
        assert st2["data_mode"] == "SIM_OPT_IN"
        assert "UI toggle" in st2["data_mode_reason"]
        assert "SIMULATED" in st2["data_mode_reason"]

        # "auto" clears the toggle back to the honest ladder
        out2 = run_sync(feed.set_feed_mode("auto"))
        assert out2["ok"] is True
        assert feed._sim_toggle is None
    finally:
        run_sync(feed.stop())


# ──────────────────────────────────────────────────────────────────────
# 8. CACHED_ARCHIVE boot → LIVE handover wipes bars atomically
# ──────────────────────────────────────────────────────────────────────
def test_cached_archive_boot_then_live_handover_wipes_bars_atomically(
        monkeypatch):
    monkeypatch.delenv("P11_ALLOW_SIM", raising=False)
    monkeypatch.setattr(feed_module, "FEED_MODE", "auto")
    feed = MarketFeed()
    _quiet(feed, monkeypatch)
    _wire_fake_venue(feed, monkeypatch)

    async def _fake_archive():
        rows = {s: _bars(50, 30000.0, src="archive-disk")
                for s in feed_module.SYMBOL_ORDER}
        feed._apply_backfill_rows(rows)
        feed._archive_src = "backtest-cache"
        feed._archive_granularity = "1h"
        feed._archive_last_bar_utc = "2026-12-19T00:00:00Z"
        feed._archive_bars = 50 * len(feed_module.SYMBOL_ORDER)
        return True

    monkeypatch.setattr(feed, "_load_disk_archive", _fake_archive)
    try:
        run_sync(feed.start())
        assert feed.mode == "archive"
        st = feed.stats()
        assert st["data_mode"] == "CACHED_ARCHIVE"
        assert st["simulated"] is False, "archive bars are real, not fabricated"
        assert st["bars_sim"] == 0
        assert "2026-12-19T00:00:00Z UTC" in st["data_mode_reason"]
        assert set(_src_families(feed)) == {"archive"}

        # handover to LIVE: wipe is atomic, never stitched
        run_sync(feed._try_real())
        st2 = feed.stats()
        assert feed.mode == "binance" and st2["data_mode"] in ("LIVE_WS", "LIVE_REST")
        assert st2["bars_sim"] == 0
        assert set(_src_families(feed)) == {"binance"}, (
            "archive bars are dropped, real bars replace them atomically")
        assert feed.switches == 1, "archive→live is one family switch"
    finally:
        run_sync(feed.stop())


# ──────────────────────────────────────────────────────────────────────
# 9. UI pills: ▲ SIM FEED and ◆ LLM … are separate domains (app.js:7050)
# ──────────────────────────────────────────────────────────────────────
def test_local_error_pill_separated_from_sim_feed_pill():
    js = (ROOT / "static" / "app.js").read_text()
    # the tape pill carries the data_mode, incl. the task's ▲ SIM FEED glyph
    assert "▲ SIM FEED" in js
    assert "● LIVE FEED" in js
    assert "CACHED ARCHIVE" in js and "OFFLINE — NO LIVE VENUE" in js
    # the model pill is explicitly the LLM domain …
    assert "◆ LLM local error" in js
    assert "◆ LLM local ON" in js
    # … with tooltips that name the difference (no more confusable blob)
    assert "NOT the market tape" in js
    assert "independent of the market tape" in js
    # the bare ambiguous chip label is gone
    assert 'c.local_model === "error" ? "local error"' not in js
    # pills read the authoritative data_mode + reason, not booleans
    assert "data_mode_reason" in js
    assert "data_mode" in js and "f.data_mode" in js
