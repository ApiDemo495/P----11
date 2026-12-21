"""Block 2 — WS freshness: per-symbol sequencing + aggregate state.

Pins app/engine_ws.py (the Block-2 layer) and its wiring into
MarketFeed.stats() + the static/app.js header pill:

* per-symbol DYNAMIC sequence (a counter per symbol channel — never a
  per-message global counter): gaps are holes in one symbol's sequence;
* dedup: a duplicate/reordered sequence is ignored and counted;
* gap_count / gap_fill_min accumulate on WS breaks (holes AND the
  disconnect silence — minutes of data needed to fill);
* ping → pong liveness < 60 s: a silent connection must be reconnected;
* the rolling 24 h window: a reconnect inside it preserves continuity,
  a reconnect after it ends breaks the 24 h claim;
* aggregate stale_mark on a brief outage → continuous on resume;
* ≤5 msgs/sec/conn control throttle with 429 backoff + retry.

Every clock is injected (`now=`) — no sleeps, fully deterministic.
"""
from __future__ import annotations

from pathlib import Path

from app.engine_ws import (
    CONTINUOUS_WINDOW_S,
    MAX_MSGS_PER_SEC,
    PONG_TIMEOUT_S,
    STALE_AFTER_S,
    SymbolChannel,
    WsFreshness,
)
from app.feed import MarketFeed

ROOT = Path(__file__).resolve().parent.parent


def _wf(symbols=("BTC", "ETH")):
    wf = WsFreshness(list(symbols))
    wf.note_connect(now=1000.0)
    return wf


# ──────────────────────────────────────────────────────────────────────
# 1. dynamic per-symbol sequences — gaps detected per symbol
# ──────────────────────────────────────────────────────────────────────
def test_per_symbol_seq_detects_gaps():
    wf = _wf()
    assert wf.handle_message("BTC", 1, now=1000.0) == "accepted"
    assert wf.handle_message("BTC", 2, now=1001.0) == "accepted"
    assert wf.handle_message("BTC", 3, now=1002.0) == "accepted"
    # ETH carries ITS OWN dynamic sequence — not the global counter
    assert wf.handle_message("ETH", 1, now=1003.0) == "accepted"
    # a hole in BTC's sequence is a gap; ETH is untouched
    assert wf.handle_message("BTC", 7, now=1004.0) == "accepted"
    assert wf.channels["BTC"].seq == 7
    assert wf.channels["ETH"].seq == 1, "sequences are per-symbol, dynamic"
    assert wf.channels["BTC"].gap_count == 1
    assert wf.channels["BTC"].gap_fill_min == 3.0   # seq 4,5,6 missing
    assert wf.channels["ETH"].gap_count == 0
    # the aggregate tracks the union
    snap = wf.snapshot(now=1005.0)
    assert snap["gap_count"] == 1 and snap["gap_fill_min"] == 3.0
    assert snap["per_symbol"]["BTC"]["seq"] == 7
    assert snap["per_symbol"]["ETH"]["seq"] == 1


# ──────────────────────────────────────────────────────────────────────
# 2. duplicates are ignored (dedup) and counted
# ──────────────────────────────────────────────────────────────────────
def test_duplicate_sequence_ignored():
    wf = _wf()
    assert wf.handle_message("BTC", 5, now=1000.0) == "accepted"
    assert wf.handle_message("BTC", 5, now=1001.0) == "duplicate"
    assert wf.handle_message("BTC", 4, now=1002.0) == "duplicate"  # reorder
    ch = wf.channels["BTC"]
    assert ch.accepted == 1 and ch.dupes == 2, "dupes are ignored + counted"
    assert ch.seq == 5, "a duplicate never advances the sequence"
    assert ch.gap_count == 0, "a duplicate never fabricates a gap"
    # intra-minute kline refreshes are 'update' — allowed but not a new seq
    assert wf.handle_message("BTC", 5, now=1003.0,
                             allow_update=True) == "update"
    assert wf.channels["BTC"].accepted == 1


# ──────────────────────────────────────────────────────────────────────
# 3. gap_count + gap_fill_min on holes AND WS breaks
# ──────────────────────────────────────────────────────────────────────
def test_gap_count_and_gap_fill_min_recorded():
    wf = _wf()
    wf.handle_message("BTC", 1, now=1000.0)
    wf.handle_message("BTC", 4, now=1001.0)      # hole: seq 2,3 → 2 min
    wf.handle_message("ETH", 1, now=1001.0)
    wf.handle_message("ETH", 6, now=1002.0)      # hole: seq 2..5 → 4 min
    assert wf.channels["BTC"].gap_count == 1
    assert wf.channels["BTC"].gap_fill_min == 2.0
    assert wf.channels["ETH"].gap_fill_min == 4.0
    # a WS break: the silence itself is minutes to fill
    wf.note_disconnect(now=1062.0, reason="ConnectionClosed: keepalive")
    assert wf.channels["BTC"].gap_count == 2     # 1 hole + 1 break
    assert wf.channels["BTC"].gap_fill_min == 2.0 + 61.0 / 60.0
    assert wf.channels["ETH"].gap_count == 2
    snap = wf.snapshot(now=1063.0)
    assert snap["gap_count"] == 4 and snap["gap_fill_min"] > 6.0
    assert "ConnectionClosed" in snap["reason"]


# ──────────────────────────────────────────────────────────────────────
# 4. ping → pong < 60 s: a silent connection must reconnect
# ──────────────────────────────────────────────────────────────────────
def test_pong_timeout_triggers_reconnect():
    assert PONG_TIMEOUT_S == 60.0
    wf = _wf()
    wf.note_ping(now=1000.0)
    wf.note_pong(now=1000.0)
    assert wf.should_reconnect(now=1030.0) is False   # pong fresh enough
    assert wf.should_reconnect(now=1061.0) is True    # >60 s without liveness
    # any live message counts as liveness too
    wf2 = _wf()
    wf2.handle_message("BTC", 1, now=1000.0)
    assert wf2.should_reconnect(now=1059.0) is False
    assert wf2.should_reconnect(now=1061.0) is True
    # a disconnected stream always wants a reconnect
    wf2.note_disconnect(now=1100.0, reason="keepalive timeout")
    assert wf2.should_reconnect(now=1100.1) is True


# ──────────────────────────────────────────────────────────────────────
# 5. reconnects within the rolling 24 h window
# ──────────────────────────────────────────────────────────────────────
def test_reconnects_within_24h_window():
    assert CONTINUOUS_WINDOW_S == 24 * 3600
    wf = _wf()
    assert wf.can_reconnect(now=2000.0) is True
    wf.note_disconnect(now=1010.0, reason="drop")
    assert wf.reconnect(now=1015.0) is True, "reconnect inside 24h window"
    assert wf.reconnects == 1 and wf.continuous_24h is True
    assert wf.connected is True
    # after the 24 h window expires, continuity is broken (honestly)
    wf.note_disconnect(now=1015.0 + 3600.0, reason="drop 2")
    assert wf.reconnect(now=1000.0 + 24 * 3600 + 5.0) is False
    assert wf.continuous_24h is False, "an unbroken 24h can no longer be claimed"
    assert wf.reconnects == 2
    snap = wf.snapshot(now=1000.0 + 24 * 3600 + 6.0)
    assert snap["continuous_24h"] is False
    assert snap["window_remaining_s"] is None


# ──────────────────────────────────────────────────────────────────────
# 6. aggregate stale_mark on a brief outage
# ──────────────────────────────────────────────────────────────────────
def test_aggregated_stream_stale_mark():
    assert STALE_AFTER_S == 30.0
    wf = _wf()
    wf.handle_message("BTC", 1, now=1000.0)
    wf.handle_message("ETH", 1, now=1000.0)
    assert wf.state(now=1005.0) == "live"
    assert wf.snapshot(now=1005.0)["stale_mark"] is False
    # one quiet symbol does not stale the AGGREGATE while another ticks
    wf.handle_message("BTC", 2, now=1025.0)
    assert wf.state(now=1029.0) == "live"
    # ALL symbols quiet past the threshold → aggregate stale_mark
    assert wf.state(now=1056.0) == "stale"
    assert wf.snapshot(now=1056.0)["stale_mark"] is True


# ──────────────────────────────────────────────────────────────────────
# 7. ≤5 msgs/sec/conn throttle + 429 backoff + retry
# ──────────────────────────────────────────────────────────────────────
def test_rate_limit_backoff_and_retry():
    assert MAX_MSGS_PER_SEC == 5
    wf = _wf()
    # 5 control frames in one second pass; the 6th is rejected
    for i in range(MAX_MSGS_PER_SEC):
        assert wf.admit(now=1000.0 + i * 0.05) is True
    assert wf.admit(now=1000.25) is False
    assert wf.throttle_rejects == 1
    # a new second admits again
    assert wf.admit(now=1001.1) is True
    # server 429 → exponential backoff, retry after the wait
    wait1 = wf.on_429(now=1010.0)
    assert wait1 == 1.0 and wf.throttle_429 == 1
    assert wf.retry(now=1010.5) is False, "retry blocked before backoff elapses"
    assert wf.retry(now=1011.0) is True, "retry after the backoff"
    assert wf.backoff_step == 0
    wait2 = wf.on_429(now=1020.0)
    wait3 = wf.on_429(now=1021.0)
    assert (wait2, wait3) == (1.0, 2.0), "backoff doubles 1 → 2 → 4 …"
    assert wf.retry(now=1022.5) is False
    assert wf.retry(now=1023.0) is True
    snap = wf.snapshot(now=1030.0)
    assert snap["throttle_rejects"] == 1 and snap["throttle_429"] == 3
    assert snap["backoff_s"] == 0.0


# ──────────────────────────────────────────────────────────────────────
# 8. stale → live recovery: the stream goes continuous again
# ──────────────────────────────────────────────────────────────────────
def test_stale_then_live_recover():
    wf = _wf()
    wf.handle_message("BTC", 1, now=1000.0)
    assert wf.state(now=1001.0) == "live"
    # a brief outage marks the AGGREGATE stale (header pill: ⏱ WS stale)
    assert wf.state(now=1045.0) == "stale"
    wf.note_disconnect(now=1045.0, reason="brief outage")   # WS break
    assert wf.state(now=1046.0) == "stale"
    assert wf.reconnect(now=1049.0) is True, "resume keeps 24h continuity"
    # resume: continuous again, the recovery is counted
    assert wf.handle_message("BTC", 2, now=1050.0) == "accepted"
    assert wf.state(now=1051.0) == "live"
    assert wf.recoveries == 1
    snap = wf.snapshot(now=1051.0)
    assert snap["stale_mark"] is False and snap["state"] == "live"
    assert snap["continuous_24h"] is True
    assert snap["reason"].startswith("ws live")
    # the outage minutes are on the fill tab (WS break gap)
    assert wf.channels["BTC"].gap_fill_min > 0.5


# ──────────────────────────────────────────────────────────────────────
# 9. wiring: stats() exposes ws_freshness; app.js shows the pill
# ──────────────────────────────────────────────────────────────────────
def test_ws_freshness_wired_to_stats_and_header_pill():
    feed = MarketFeed()
    st = feed.stats()
    wsf = st.get("ws_freshness")
    assert isinstance(wsf, dict) and wsf.get("state") in ("live", "stale", "arch")
    assert "gap_count" in wsf and "continuous_24h" in wsf
    # drive the machine and watch it flow through stats()
    feed.ws_fresh.note_connect(now=1000.0)
    feed.ws_fresh.handle_message("BTC", 1, now=1000.0)
    import time as _t
    # state() without an injected now uses time.time() — bind the clock
    feed.ws_fresh.last_msg_at = _t.time()
    feed.ws_fresh.last_pong_at = _t.time()
    assert feed.stats()["ws_freshness"]["state"] == "live"
    # the header pill reads the authoritative ws_freshness.state
    js = (ROOT / "static" / "app.js").read_text()
    assert "ws_freshness" in js
    assert "▶ WS live" in js and "⏱ WS stale" in js and "▤ WS arch" in js
    assert "24h continuity" in js, "the pill tooltip states 24h continuity"
    assert "gap" in js and "dupes" in js
    # the WS pill renders on the TAPE side — before the │ domain separator
    ws_pos = js.index("chip(wsPill[0], wsPill[1], wsTip)")
    sep_pos = js.index("sep +")
    assert ws_pos < sep_pos
