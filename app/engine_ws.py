"""Block 2 — live WS channel: per-symbol sequencing + aggregate freshness.

Architecture (engine-locked surfaces stay read-only; this module is the
NEW per-symbol channel layer the feed annotates and app.js reads):

* ``SymbolChannel`` — ONE live channel per symbol with a DYNAMIC
  per-symbol sequence number (the tape's minute index, or the venue's
  per-symbol trade id — NEVER a per-message global counter). Strict
  dedup: a seq <= the channel's seq is a duplicate and is ignored
  (``allow_update=True`` permits intra-minute kline refreshes). Gaps are
  holes in the per-symbol sequence: ``gap_count`` counts them,
  ``gap_fill_min`` totals the minutes of data needed to fill them. A WS
  break (disconnect silence) is itself a gap to fill.
* ``WsFreshness`` — the aggregate: connect/disconnect, ping → pong
  liveness (< 60 s or the connection must be re-established), the
  aggregate ``stale_mark`` on a brief outage (→ continuous on resume),
  the rolling 24 h continuity window, and the ≤5 msgs/sec/conn control
  throttle with 429 backoff + retry (data frames carry the tape and are
  paced by the venue; the throttle guards OUR control traffic: pings,
  retries, reconnect attempts).

Every clock is injected (``now``), so tests drive the machine without
sleeps. ``MarketFeed`` annotates the real Binance loops with these
events and ``stats()`` exposes ``ws_freshness`` for the app.js header
pill (live / arch / stale).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque

log = logging.getLogger(__name__)

PONG_TIMEOUT_S = 60.0            # ping → pong must answer within 60 s
STALE_AFTER_S = 30.0             # aggregate stale_mark threshold
CONTINUOUS_WINDOW_S = 24 * 3600  # rolling 24 h continuity window
MAX_MSGS_PER_SEC = 5             # ≤5 control msgs/sec/conn
RATE_WINDOW_S = 1.0
BACKOFF_MAX_S = 60.0


class SymbolChannel:
    """One symbol's live stream: dynamic seq, dedup, gap accounting."""

    __slots__ = ("symbol", "seq", "accepted", "dupes", "gap_count",
                 "gap_fill_min", "last_msg_at")

    def __init__(self, symbol: str) -> None:
        self.symbol = str(symbol)
        self.seq = 0                 # dynamic per-symbol sequence
        self.accepted = 0
        self.dupes = 0               # duplicate sequences ignored
        self.gap_count = 0           # breaks + holes
        self.gap_fill_min = 0.0      # minutes of data needed to fill
        self.last_msg_at = 0.0

    def push(self, seq, *, now: float | None = None,
             allow_update: bool = False) -> str:
        """Feed one message carrying this symbol's own sequence.

        Returns ``"accepted"``, ``"update"`` (intra-seq refresh) or
        ``"duplicate"`` (ignored — dedup). Sequence HOLES record
        gap_count + gap_fill_min (1 message ≈ 1 one-minute bar).
        """
        now = time.time() if now is None else float(now)
        seq = int(seq)
        if seq < self.seq or (seq == self.seq and not allow_update):
            self.dupes += 1
            return "duplicate"
        if seq == self.seq:                      # allow_update refresh
            self.last_msg_at = now
            return "update"
        if self.seq and seq > self.seq + 1:
            missing = seq - self.seq - 1
            self.gap_count += 1
            self.gap_fill_min += float(missing)
        self.seq = seq
        self.accepted += 1
        self.last_msg_at = now
        return "accepted"

    def note_break(self, now: float) -> None:
        """A WS break: the silence itself is a gap to fill."""
        now = float(now)
        if self.last_msg_at and now > self.last_msg_at:
            self.gap_count += 1
            self.gap_fill_min += (now - self.last_msg_at) / 60.0

    def snapshot(self, now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        return {
            "symbol": self.symbol,
            "seq": self.seq,
            "accepted": self.accepted,
            "dupes": self.dupes,
            "gap_count": self.gap_count,
            "gap_fill_min": round(self.gap_fill_min, 3),
            "last_msg_age_s": (round(now - self.last_msg_at, 2)
                               if self.last_msg_at else None),
        }


class WsFreshness:
    """Aggregate freshness for the live WS: states live / stale / arch."""

    def __init__(self, symbols, *, now: float | None = None,
                 pong_timeout_s: float = PONG_TIMEOUT_S,
                 stale_after_s: float = STALE_AFTER_S,
                 continuous_window_s: float = CONTINUOUS_WINDOW_S,
                 max_msgs_per_sec: int = MAX_MSGS_PER_SEC) -> None:
        self.channels = {str(s): SymbolChannel(str(s)) for s in symbols}
        self.pong_timeout_s = float(pong_timeout_s)
        self.stale_after_s = float(stale_after_s)
        self.continuous_window_s = float(continuous_window_s)
        self.max_msgs_per_sec = int(max_msgs_per_sec)
        self.connected = False
        self.last_msg_at = 0.0
        self.last_ping_at = 0.0
        self.last_pong_at = 0.0
        self.window_start = 0.0       # rolling 24 h anchor (first connect)
        self.disconnected_at = 0.0
        self.disconnect_reason = ""
        self.reconnects = 0
        self.recoveries = 0           # stale → live recoveries
        self.throttle_rejects = 0     # ≤5 msgs/sec gate refusals
        self.throttle_429 = 0         # server 429s seen
        self.backoff_step = 0
        self.retry_at = 0.0
        self._broken_24h = False
        self._msg_times: list[float] = []
        self._stale_mark = False

    # ── transport events ────────────────────────────────────────────
    def note_connect(self, now: float | None = None) -> None:
        now = time.time() if now is None else float(now)
        self.connected = True
        self.disconnected_at = 0.0
        self.disconnect_reason = ""
        if not self.window_start:
            self.window_start = now
        self.last_pong_at = now       # a fresh connection answers pings

    def note_disconnect(self, now: float | None = None,
                        reason: str = "") -> None:
        now = time.time() if now is None else float(now)
        self.connected = False
        self.disconnected_at = now
        self.disconnect_reason = str(reason)
        self._stale_mark = True       # an outage is an aggregate stale mark
        for ch in self.channels.values():
            ch.note_break(now)

    def handle_message(self, symbol, seq, *, now: float | None = None,
                       allow_update: bool = False) -> str:
        """Route one message to its symbol channel (dedup / gaps)."""
        now = time.time() if now is None else float(now)
        ch = self.channels.get(str(symbol))
        if ch is None:
            ch = self.channels[str(symbol)] = SymbolChannel(str(symbol))
        result = ch.push(seq, now=now, allow_update=allow_update)
        if result in ("accepted", "update"):
            # stale → live recovery: the stream was silent past the stale
            # threshold (or the stale latch was set by a disconnect) before
            # this packet — counted ONCE per outage (the latch clears).
            was_stale = bool(
                self._stale_mark
                or (self.last_msg_at
                    and (now - self.last_msg_at) > self.stale_after_s))
            self.last_msg_at = now
            if was_stale:
                self._stale_mark = False
                self.recoveries += 1    # stale → live recovery
        return result

    def note_ping(self, now: float | None = None) -> None:
        self.last_ping_at = time.time() if now is None else float(now)

    def note_pong(self, now: float | None = None) -> None:
        self.last_pong_at = time.time() if now is None else float(now)

    # ── control throttle (≤5 msgs/sec/conn) + 429 backoff ──────────
    def admit(self, now: float | None = None) -> bool:
        """Gate OUR control traffic (pings/retries/reconnects) at
        ≤5 msgs/sec/conn. Data frames are paced by the venue."""
        now = time.time() if now is None else float(now)
        window = [t for t in self._msg_times if now - t < RATE_WINDOW_S]
        window.append(now)
        self._msg_times = window
        if len(window) > self.max_msgs_per_sec:
            self.throttle_rejects += 1
            return False
        return True

    def on_429(self, now: float | None = None) -> float:
        """Server said 429: exponential backoff, returns the wait in s."""
        now = time.time() if now is None else float(now)
        self.throttle_429 += 1
        self.backoff_step += 1
        wait = min(2.0 ** (self.backoff_step - 1), BACKOFF_MAX_S)
        self.retry_at = now + wait
        return wait

    def retry(self, now: float | None = None) -> bool:
        """Retry allowed once the backoff has elapsed."""
        now = time.time() if now is None else float(now)
        if now >= self.retry_at:
            self.backoff_step = 0
            return True
        return False

    # ── state machine ───────────────────────────────────────────────
    def should_reconnect(self, now: float | None = None) -> bool:
        """ping → pong < 60 s: a silent/dead connection must reconnect."""
        now = time.time() if now is None else float(now)
        if not self.connected:
            return self._stale_mark or bool(self.last_msg_at)
        last_liveness = max(self.last_pong_at, self.last_msg_at)
        return (now - last_liveness) > self.pong_timeout_s

    def can_reconnect(self, now: float | None = None) -> bool:
        """The rolling 24 h window still admits a continuity-preserving
        reconnect (outage ended inside it)."""
        now = time.time() if now is None else float(now)
        if not self.window_start:
            return True
        return (now - self.window_start) <= self.continuous_window_s

    def reconnect(self, now: float | None = None) -> bool:
        """Register a reconnect. Returns True when 24 h continuity is
        preserved; False when the window expired (continuity broken)."""
        now = time.time() if now is None else float(now)
        ok = self.can_reconnect(now)
        if not ok:
            self._broken_24h = True
        self.reconnects += 1
        self.note_connect(now)
        return ok

    @property
    def continuous_24h(self) -> bool:
        return bool(self.window_start) and not self._broken_24h

    def state(self, now: float | None = None) -> str:
        """Aggregate pill: live / stale / arch."""
        now = time.time() if now is None else float(now)
        if self.connected and self.last_msg_at \
                and (now - self.last_msg_at) <= self.stale_after_s:
            return "live"
        if self.last_msg_at or self.connected:
            return "stale"
        return "arch"

    def snapshot(self, now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        state = self.state(now)
        self._stale_mark = (state == "stale")
        gap_count = sum(ch.gap_count for ch in self.channels.values())
        gap_fill = sum(ch.gap_fill_min for ch in self.channels.values())
        dupes = sum(ch.dupes for ch in self.channels.values())
        return {
            "state": state,
            "stale_mark": self._stale_mark,
            "continuous_24h": self.continuous_24h,
            "connected": self.connected,
            "reconnects": self.reconnects,
            "recoveries": self.recoveries,
            "gap_count": gap_count,
            "gap_fill_min": round(gap_fill, 3),
            "dupes": dupes,
            "throttle_rejects": self.throttle_rejects,
            "throttle_429": self.throttle_429,
            "backoff_s": (round(max(0.0, self.retry_at - now), 2)
                          if self.retry_at > now else 0.0),
            "pong_age_s": (round(now - self.last_pong_at, 2)
                           if self.last_pong_at else None),
            "last_msg_age_s": (round(now - self.last_msg_at, 2)
                               if self.last_msg_at else None),
            "window_remaining_s": (
                round(self.continuous_window_s - (now - self.window_start), 1)
                if self.window_start and self.continuous_24h else None),
            "reason": self._reason(now),
            "per_symbol": {s: ch.snapshot(now)
                           for s, ch in self.channels.items()},
        }

    def _reason(self, now: float) -> str:
        state = self.state(now)
        if state == "live":
            return (f"ws live · {len(self.channels)} symbol channels · "
                    f"pong {round(now - self.last_pong_at, 1)}s ago")
        if state == "stale":
            age = (round(now - self.last_msg_at, 1)
                   if self.last_msg_at else "∞")
            return (f"ws stale_mark · no live packet for {age}s "
                    f"(stale after {self.stale_after_s:.0f}s)"
                    + (f" · disconnected: {self.disconnect_reason}"
                       if self.disconnect_reason else ""))
        return "no live ws — archive/static tape (stale_mark on outage)"



# ---------------------------------------------------------------------
# data-lake bridge (2026-12 mandate): closed 1m bars -> batched async
# SQLite writes (app/data_lake.py); aggTrade size rings -> real E10
# whale-vs-retail skew when LIVE. Offline honesty: with no live events
# the rings stay EMPTY and E10 reports its honest zero — never a
# fabricated skew.
# ---------------------------------------------------------------------


class AggTradeRing:
    """Bounded per-symbol ring of live aggTrade sizes (base qty).

    The ring is E10's evidence trail: >= 20 samples let the emotion
    engine measure whale-vs-retail skew; fewer is an honest zero.
    """

    def __init__(self, maxlen: int = 500) -> None:
        self.maxlen = maxlen
        self._q: dict[str, deque[float]] = {}
        self._totals: dict[str, list[float]] = {}   # [n, sum, max]

    def add(self, symbol: str, size: float) -> None:
        try:
            s = float(size)
        except (TypeError, ValueError):
            return
        if not (s > 0):
            return
        q = self._q.setdefault(symbol, deque(maxlen=self.maxlen))
        q.append(s)
        t = self._totals.setdefault(symbol, [0.0, 0.0, 0.0])
        t[0] += 1
        t[1] += s
        t[2] = max(t[2], s)

    def trade_sizes(self, symbol: str) -> list[float]:
        return list(self._q.get(symbol) or [])

    def totals(self, symbol: str) -> dict:
        t = self._totals.get(symbol) or [0.0, 0.0, 0.0]
        return {"n": int(t[0]), "sum": t[1], "max": t[2]}

    def snapshot(self) -> dict:
        return {sym: {"n": len(q), "totals": self.totals(sym)}
                for sym, q in self._q.items()}


class BarSink:
    """Batched async writer: closed 1m bars -> the data lake.

    Events enqueue; a daemon worker flushes in batches (INSERT OR
    IGNORE — idempotent) and persists the aggTrade size buckets on the
    same cadence. Fail-open: a lake error drops the batch with one log
    line and NEVER touches the live feed path.
    """

    FLUSH_ROWS = 200
    FLUSH_S = 5.0

    def __init__(self) -> None:
        self._q: deque[tuple] = deque(maxlen=20000)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._conn = None
        self.written = 0
        self.dropped = 0
        self.last_error = ""
        self.enabled = os.environ.get("P11_LAKE_WRITES", "1") != "0"

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run, name="lake-bar-sink", daemon=True)
        self._thread.start()

    def note_bar(self, row: tuple) -> None:
        """row = (symbol, market, interval, open_ms, o, h, l, c, v,
        close_ms, quote_v, trades, tbb, tbq)."""
        if not self.enabled:
            return
        with self._lock:
            if len(self._q) >= self._q.maxlen:
                self.dropped += 1
                return
            self._q.append(row)
        self._ensure_thread()
        if len(self._q) >= self.FLUSH_ROWS:
            self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.FLUSH_S)
            self._wake.clear()
            self.flush()
            self.persist_trade_buckets()

    def flush(self) -> int:
        with self._lock:
            batch = [self._q.popleft()
                     for _ in range(min(len(self._q), self.FLUSH_ROWS * 4))]
        if not batch:
            return 0
        try:
            from . import data_lake
            if self._conn is None:
                self._conn = data_lake.connect()
            n = data_lake.write_bar_batch(self._conn, batch)
            self.written += n
            return n
        except Exception as exc:               # noqa: BLE001 — fail-open
            self.dropped += len(batch)
            self.last_error = f"{type(exc).__name__}: {str(exc)[:80]}"
            log.warning("lake bar sink batch dropped: %s", self.last_error)
            return 0

    def persist_trade_buckets(self) -> None:
        """Persist each symbol's aggTrade size totals once per flush
        (E10's whale-vs-retail evidence survives restarts)."""
        try:
            from . import data_lake
            if self._conn is None:
                self._conn = data_lake.connect()
            bucket = int(time.time() // 60) * 60_000
            for sym, t in _TRADE_RINGS.snapshot().items():
                tot = t["totals"]
                if int(tot["n"]) > 0:
                    data_lake.record_trade_bucket(
                        self._conn, symbol=sym, market="futures_um",
                        bucket_ms=bucket, n_trades=int(tot["n"]),
                        sum_size=float(tot["sum"]),
                        max_size=float(tot["max"]))
        except Exception as exc:               # noqa: BLE001 — fail-open
            self.last_error = f"buckets {type(exc).__name__}"

    def stats(self) -> dict:
        return {"queued": len(self._q), "written": self.written,
                "dropped": self.dropped, "enabled": self.enabled,
                "last_error": self.last_error}


_BAR_SINK = BarSink()
_TRADE_RINGS = AggTradeRing()


def note_closed_bar(symbol: str, market: str, interval: str,
                    open_ms: int, o: float, h: float, l: float,
                    c: float, v: float, close_ms: int = 0,
                    quote_v: float = 0.0, trades: int = 0,
                    tbb: float = 0.0, tbq: float = 0.0) -> None:
    """feed hook: ONE closed 1m bar (fail-open, never raises)."""
    import contextlib
    with contextlib.suppress(Exception):
        from .data_lake import canonical_symbol
        sym = canonical_symbol(symbol)
        _BAR_SINK.note_bar((sym, market, interval, int(open_ms),
                            float(o), float(h), float(l), float(c),
                            float(v), int(close_ms), float(quote_v),
                            int(trades), float(tbb), float(tbq)))


def note_aggtrade(symbol: str, size: float) -> None:
    """feed hook: ONE live aggTrade base size (fail-open).

    Only the in-memory ring is touched here — persistence rides the
    BarSink flush cadence (``persist_trade_buckets``), never a
    per-trade database call.
    """
    import contextlib
    with contextlib.suppress(Exception):
        _TRADE_RINGS.add(symbol, size)


def trade_sizes(symbol: str) -> list[float]:
    """E10 input: the live aggTrade size ring (empty offline — the
    emotion engine turns that into its honest zero)."""
    return _TRADE_RINGS.trade_sizes(symbol)


def lake_bridge_stats() -> dict:
    return {"bars": _BAR_SINK.stats(), "aggtrades": _TRADE_RINGS.snapshot()}
