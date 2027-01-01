"""Real-time market data feed.

Modes (config FEED_MODE):
  auto    -> try Binance (REST 1m backfill + kline WebSocket), fall back to
             the built-in simulator when the exchange is unreachable.
  binance -> Binance only.
  sim     -> deterministic-quality simulator (regime-switching GBM, aligned
             1-minute bars, 1-second ticks) — also used for offline tests.

The feed maintains, per asset:
  * a minute bar series (times, closes, volumes) for the formula windows
  * a live 1-second tick stream (price + partial-minute volume) that keeps
    flowing between GRCs for the UI and hit/SL detection
"""
from __future__ import annotations
from .silence import record as _silence_rec

import asyncio
import itertools
import json
import logging
import math
import os
import random
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import httpx

from . import engine_ws as _ews
from .config import (
    BACKFILL_BARS,
    BINANCE_REST,
    BINANCE_WS,
    FEED_MODE,
    SYMBOL_ORDER,
    SYMBOLS,
)

log = logging.getLogger("feed")

# D-3: Binance refuses some Codespaces regions -> data-api.binance.vision is
# the public REST mirror (data-stream.binance.vision is WebSocket-ONLY!).
BINANCE_REST_VISION = "https://data-api.binance.vision"
BINANCE_WS_VISION = "wss://data-stream.binance.vision:443/stream"
# ── Phase-1 real-feed ladder (2026-12-19) ───────────────────────────────
# Codespaces/Azure ranges are refused by api.binance.com in some regions;
# data-api.binance.vision mirrors the exact Binance REST API shape, and
# when the whole Binance family is blocked the public Coinbase / Kraken /
# OKX / Bybit / KuCoin REST venues below take over.
BINANCE_REST_LADDER: tuple[str, ...] = (
    BINANCE_REST_VISION, BINANCE_REST, "https://api-gcp.binance.com")
FALLBACK_PROVIDERS: tuple[str, ...] = (
    "coinbase", "coinbase-adv", "kraken", "okx", "bybit", "kucoin")


def _boot_backfill_bars() -> int:
    """Fast initial REST backfill batch (default 1000 = 1 request/symbol)."""
    try:
        v = int(os.environ.get("P11_BOOT_BACKFILL_BARS", "1000"))
    except ValueError:
        v = 1000
    return min(max(v, 60), min(5000, BACKFILL_BARS))


BOOT_BACKFILL_BARS = _boot_backfill_bars()


# Per-request client timeout for backfill (was a hard-coded 20 s). A blocked
# venue usually fails at connect in ~0.1 s; a stalled one should not hold the
# ladder for 20 s per rung. Override with P11_BACKFILL_TIMEOUT_S.
def _backfill_timeout_s() -> float:
    try:
        v = float(os.environ.get("P11_BACKFILL_TIMEOUT_S", "8"))
    except ValueError:
        v = 8.0
    return min(max(v, 2.0), 60.0)


def _relay_url(url: str) -> str:
    """Honor user-owned P11_MARKET_PROXY_URL relay via app.venues."""
    try:
        from .venues import relay_url
        return relay_url(url)
    except Exception:
        return url


def _make_http_client(timeout_s: float = 10.0, *,
                      connect_s: float = 5.0) -> httpx.AsyncClient:
    """Shared-profile pooled httpx AsyncClient with proxy env support."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s, connect=min(connect_s, timeout_s)),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        trust_env=True,
        follow_redirects=False,
    )


def _jitter_backoff_s(streak: int) -> float:
    """Jittered exponential backoff: 1 -> 2 -> 5 -> 10 -> 30s cap."""
    steps = (1.0, 2.0, 5.0, 10.0, 30.0)
    base = steps[min(max(0, int(streak) - 1), len(steps) - 1)]
    return round(base * (0.85 + 0.30 * random.random()), 2)


# Venues whose REST endpoint ignores ``since``/window params and returns a
# fixed recent tape (Kraken: last 720 minutes). Requested once, not per window.
ONE_SHOT_PROVIDERS: frozenset = frozenset({"kraken"})
# Kraken pair names (XBT, not BTC) for the symbols we track. BNB is not
# requested from Kraken: no verified pair, so its bars stay absent.
KRAKEN_PAIR: dict[str, str] = {
    "BTCUSDT": "XBTUSD", "ETHUSDT": "ETHUSD",
    "SOLUSDT": "SOLUSD", "PAXGUSDT": "PAXGUSD"}
# SIM anchoring: the simulator may wander, but never more than ±15 % from
# the last-known real spot (a real delivery, else the tape's last close,
# else the historical base). A gentle pull keeps it from riding the cap.
SIM_ANCHOR_BAND = 0.15
SIM_ANCHOR_PULL = 0.0005        # per-tick share of the deviation returned
# §0.1: a real feed gets a grace period before the simulator may start
# (advice: 2–3 min at 22–247 min horizons), and the simulator is cancelled
# the instant a real feed is healthy again (D-1).
FEED_GRACE_S = 120.0
REAL_STALE_S = 120.0          # binance silent this long -> demote to sim
# ── Authoritative data-mode state machine ───────────────────────────────
# One canonical label per tape state, computed in ONE place (data_mode_state)
# and exported verbatim by /api/health, /api/snapshot, /api/candles,
# /api/data/status, and WS frames.
DATA_MODES = ("LIVE_WS", "LIVE_REST", "CACHED_ARCHIVE",
              "CONNECTING", "OFFLINE", "SIM_OPT_IN")
LIVE_DATA_MODES = frozenset({"LIVE_WS", "LIVE_REST", "LIVE"})
LIVE_FRESH_S = 60.0           # real delivery younger than this may say LIVE
WS_SILENT_POLL_S = 10.0       # wake REST live poller if WS silent >10s
WS_WATCHDOG_S = 15.0          # recycle WS if no frame received in 15s
REST_TICKER_POLL_S = 3.0      # lightweight live REST ticker cadence
REST_KLINE_POLL_S = 15.0      # lightweight live REST 1m kline refresh cadence
# Background reconcile revive backoff ladder (10 -> 30 -> 60 -> 120 s).
# Per-venue HTTP/WS loops use _jitter_backoff_s (1 -> 2 -> 5 -> 10 -> 30 s).
RECOVERY_BACKOFF_S: tuple[float, ...] = (10.0, 30.0, 60.0, 120.0)


def recovery_backoff_s(step: int) -> float:
    idx = max(0, int(step) - 1)
    return RECOVERY_BACKOFF_S[min(idx, len(RECOVERY_BACKOFF_S) - 1)]


def sim_opt_in_env() -> bool:
    """SIM is never the silent default: opt-in via P11_ALLOW_SIM=1 or an
    explicit FEED_MODE=sim (tests set the flag via fixture/conftest)."""
    return (os.environ.get("P11_ALLOW_SIM", "").strip().lower()
            in ("1", "true", "yes", "on"))
# 2026-12 upgrade: live derivatives + trade-size REST for E10/F41.
# fapi carries funding (F41 carry) and aggTrades size rings (E10 whale
# skew) when the WS micro ring is cold. Every call FAILS OPEN: a blocked
# region (or an absent PAXG perp) keeps the offline path — zero_reason
# / derivs.py — instead of raising into the feed.
FAPI_REST = "https://fapi.binance.com"
FAPI_POLL_S = 90.0            # funding refresh cadence (settles 3×/day)
FAPI_TIMEOUT_S = 4.0          # fail-open fast; the tape never waits
FAPI_QTY_SEED = 500           # aggTrades rows pulled per symbol at seed
FAPI_QTY_MIN = 20             # E10 needs this many sizes to measure
# SOL ~$150 as of the 2026-11-27 swap for PAXG. Reference price only:
# the sim feed is a fallback, never a quote.
SIM_BASE_PRICES = {"BTC": 68000.0, "SOL": 150.0, "ETH": 3500.0, "BNB": 600.0, "PAXG": 3000.0}
SIM_PER_MIN_VOL = {"BTC": 120.0, "SOL": 900.0, "ETH": 1500.0, "BNB": 4200.0, "PAXG": 250.0}
# Per-MINUTE return standard deviation of the simulator (matches the
# backfill's `base_vol`): 7 bps for BTC, 2.1 bps for gold, 9 for ETH, 8 for
# BNB. The live 1 Hz tick loop MUST divide these by sqrt(60) and every drift
# by 60 — using the per-minute numbers per SECOND made the live tape ~60x
# drifter than its own history (2.7%/min trends), which whipped the
# indicators into cancellation ("always NO TRADE"), hit TP/SL within
# seconds ("trades changing mid-window") and outran every chart refresh
# ("chart price and analysis price don't match").
SIM_BASE_VOL_MIN = {"BTC": 0.0007, "SOL": 0.0013, "ETH": 0.0009, "BNB": 0.0008, "PAXG": 0.0005}
SIM_DRIFT_CHOICES = (-0.00045, -0.0002, 0.0, 0.0002, 0.00045)   # per MINUTE
SIM_REGIME_MIN = (30, 240)          # regime length range, minutes


@lru_cache(maxsize=2048)
def _family(source: str) -> str:
    """Return a verified writer family; unknown lookalikes fail closed.

    Part-5 perf: called once per bar in coverage/index walks (129 600
    bars × 5 assets on a 90-day tape) — memoised, the mapping is
    pure so the cache can never go stale.
    """
    name = str(source or "").lower()
    if name in {"binance", "binance-rest", "binance-ws"}:
        return "binance"
    # Phase-1 (2026-12-19): the single-writer rule separates REAL market
    # data from the simulator, not one real venue from another. Bybit /
    # OKX / Coinbase fallback writers share the real family (legacy name
    # "binance"); `stats()["provider"]` carries which venue is truthful.
    if name in {"bybit", "bybit-rest", "bybit-ws",
                "okx", "okx-rest", "okx-ws",
                "coinbase", "coinbase-rest", "coinbase-ws",
                "kraken", "kraken-rest", "kraken-ws",
                "kucoin", "kucoin-rest", "kucoin-ws",
                "coinbase-adv", "coinbase-adv-rest"}:
        return "binance"
    if name == "sim":
        return "sim"
    # Block 1 (2026-12-20): a third writer family for REAL historical bars
    # loaded from the on-disk archive (data lake / backtest cache). Archive
    # bars are real market data with real timestamps — never synthesised —
    # but they are not LIVE, so they must never share the live family.
    if name in ("archive", "archive-disk", "cached-archive", "market-store"):
        return "archive"
    return "unknown"


def _valid_ohlcv(ts, open_, high, low, close, volume, *,
                 require_minute_boundary: bool = True) -> bool:
    """Validate one OHLCV row; exchange-family bars are epoch-minute aligned."""
    try:
        raw_ts = float(ts)
        stamp = int(raw_ts)
        values = tuple(float(value) for value in
                       (open_, high, low, close, volume))
    except (TypeError, ValueError, OverflowError):
        return False
    o, h, lo, c, v = values
    return (math.isfinite(raw_ts) and raw_ts == stamp and stamp > 0
            and (not require_minute_boundary or stamp % 60 == 0)
            and all(math.isfinite(value) for value in values)
            and min(o, h, lo, c) > 0 and v >= 0
            and h >= max(o, lo, c) and lo <= min(o, h, c))


class SymbolState:
    # Part-5 perf slots (RUF023 sorted, `_` first): `pure_family` is
    # the O(1) answer to "is every stored bar in ONE family", `tape_gen`
    # bumps on structural changes, `_cov_full` caches the coverage dict.
    __slots__ = (
        "_cov_full",
        "closes",
        "day_open",
        "highs",
        "last_tick",
        "live_high",
        "live_low",
        "live_open",
        "live_price",
        "live_volume",
        "lows",
        "opens",
        "pure_family",
        "sources",
        "symbol",
        "tape_gen",
        "times",
        "volumes",
    )

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.times: list[int] = []
        self.closes: list[float] = []
        self.volumes: list[float] = []
        self.opens: list[float] = []
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.sources: list[str] = []   # which source wrote each bar (D-1)
        # Part-5: incremental purity + generation for O(1) fast paths.
        self.pure_family: str | None = None   # None = mixed/unknown
        self.tape_gen: int = 0
        self._cov_full: tuple | None = None
        self.live_price: float = 0.0
        self.live_volume: float = 0.0     # current partial minute volume
        self.live_open: float = 0.0       # current partial minute OHLC
        self.live_high: float = 0.0
        self.live_low: float = 0.0
        self.day_open: float = 0.0
        self.last_tick: float = 0.0   # wall time of last live update

    @property
    def last_bar_time(self) -> int:
        return self.times[-1] if self.times else 0

    def push_bar(
        self,
        ts: int,
        close: float,
        volume: float,
        open_: float | None = None,
        high: float | None = None,
        low: float | None = None,
        source: str = "unknown",
    ) -> None:
        # derive missing OHLC from the close and the previous bar
        if open_ is None:
            open_ = self.closes[-1] if self.closes else close
        if high is None:
            high = max(open_, close)
        if low is None:
            low = min(open_, close)
        if not _valid_ohlcv(
                ts, open_, high, low, close, volume,
                require_minute_boundary=_family(source) != "unknown"):
            return
        ts = int(float(ts))
        open_, high, low, close, volume = map(
            float, (open_, high, low, close, volume))
        # replace a partially-recorded bar with the same timestamp, else append
        if self.times and self.times[-1] == ts:
            self.closes[-1] = close
            self.volumes[-1] = volume
            self.opens[-1] = open_
            self.highs[-1] = high
            self.lows[-1] = low
            if self.sources:
                self.sources[-1] = source
        elif self.times and ts < self.times[-1]:
            return
        else:
            self.times.append(ts)
            self.closes.append(close)
            self.volumes.append(volume)
            self.opens.append(open_)
            self.highs.append(high)
            self.lows.append(low)
            self.sources.append(source)
        # Part-5: maintain the O(1) fast paths — purity only ever
        # DROPS (mixed never re-purifies by appending), every change
        # bumps the generation and invalidates the coverage cache.
        _nf = _family(source)
        if len(self.sources) == 1:
            self.pure_family = _nf
        elif self.pure_family is not None and self.pure_family != _nf:
            self.pure_family = None
        self.tape_gen += 1
        self._cov_full = None

    def flush_foreign(self, family: str) -> int:
        """Drop every bar whose writer is not in `family` (D-1: any source
        change flushes the tape so two feeds can never alternate in one)."""
        keep = [i for i, src in enumerate(self.sources[:len(self.times)])
                if _family(src) == family]
        dropped = len(self.times) - len(keep)
        self.times = [self.times[i] for i in keep]
        self.closes = [self.closes[i] for i in keep]
        self.volumes = [self.volumes[i] for i in keep]
        self.opens = [self.opens[i] for i in keep]
        self.highs = [self.highs[i] for i in keep]
        self.lows = [self.lows[i] for i in keep]
        self.sources = [self.sources[i] for i in keep]
        # Part-5: everything kept is in `family` by construction.
        self.pure_family = family if self.times else None
        self.tape_gen += 1
        self._cov_full = None
        return dropped

    def indices_for_family(self, family: str) -> list[int]:
        """Indices with explicit provenance; missing/unknown tags fail closed."""
        if family not in ("binance", "sim", "archive"):
            return []
        # Part-5 O(1) pure fast path: a tape whose every bar is in one
        # family answers without walking 129 600 sources (the LinkWatch
        # watchdog polls this every 5 s).
        if self.pure_family == family:
            return list(range(len(self.times)))
        return [i for i, source in enumerate(self.sources[:len(self.times)])
                if _family(source) == family]

    def replace_history(
        self, bars: list[tuple[int, float, float, float, float, float, str]],
    ) -> None:
        """Atomically replace the tape with a sorted, deduplicated OHLC set.

        Used when REST backfill arrives after a simulator has already built a
        newer tape. `push_bar` is intentionally append/last-bucket oriented and
        must not be used to insert an old backfill behind that tape.
        """
        by_time: dict[int, tuple[float, float, float, float, float, str]] = {}
        duplicate_times: set[int] = set()
        for ts, open_, high, low, close, volume, source in bars:
            if not _valid_ohlcv(ts, open_, high, low, close, volume):
                continue
            stamp = int(float(ts))
            if stamp in by_time:
                duplicate_times.add(stamp)
                continue
            by_time[stamp] = (float(open_), float(high), float(low),
                              float(close), float(volume), str(source))
        ordered = sorted((ts, bar) for ts, bar in by_time.items()
                         if ts not in duplicate_times)
        self.times = [ts for ts, _ in ordered]
        self.opens = [bar[0] for _, bar in ordered]
        self.highs = [bar[1] for _, bar in ordered]
        self.lows = [bar[2] for _, bar in ordered]
        self.closes = [bar[3] for _, bar in ordered]
        self.volumes = [bar[4] for _, bar in ordered]
        self.sources = [bar[5] for _, bar in ordered]
        # Part-5: recompute purity once (this path is the rare backfill,
        # an O(n) pass here is fine) and invalidate the caches.
        _f0 = _family(self.sources[0]) if self.sources else None
        self.pure_family = (_f0 if _f0 is not None
                            and all(_family(s) == _f0
                                    for s in self.sources) else None)
        self.tape_gen += 1
        self._cov_full = None

    def aligned(self) -> dict[int, tuple[float, float]]:
        return dict(zip(self.times, zip(self.closes, self.volumes)))


class MarketFeed:
    def __init__(self) -> None:
        # honesty counters (advice D: never a bare "online")
        self.source = "boot"
        self.last_delivery = 0.0
        self.updates = 0
        self.rejected = 0
        self.quote_prints = 0            # volume<=0 prints (excluded from vol stats)
        self.last_real_delivery = 0.0    # last binance-path write (adopt/demote)
        self.last_ws_delivery = 0.0      # last verified WS kline/tick write
        self.last_rest_delivery = 0.0    # last verified REST ticker/kline write
        self._ws_ok_streak = 0           # consecutive WS valid ticks (>=2 upgrades LIVE_REST->LIVE_WS)
        self._symbol_sources: dict[str, str] = {}
        self._failover_history: deque[dict] = deque(maxlen=32)
        self._venue_circuit: dict[str, dict] = {}
        self._rest_poll_task: asyncio.Task | None = None
        # why the tape is simulated — recorded, never guessed
        self._real_error: str = ""
        self._real_attempts: int = 0
        # Block 1: attempts counts EVERY real-feed try (success AND failure);
        # the log keeps the failing URL / HTTP status / timeout / exception
        # class verbatim so "unreachable" is always explainable.
        self._real_attempts_ok: int = 0
        self._real_attempts_log: list[dict] = []
        self._backoff_step: int = 0
        self._asset_fail: dict[str, str] = {}
        # explicit SIM opt-in toggle (None = not set; env/FEED_MODE may also
        # opt in). AUTO boot without opt-in never starts the simulator.
        self._sim_toggle: bool | None = None
        # CACHED_ARCHIVE provenance (Block 1): what disk archive is loaded
        # and how fresh its newest real bar is (UTC stamp, granularity).
        self._archive_src: str = ""
        self._archive_last_bar_utc: str = ""
        self._archive_granularity: str = ""
        self._archive_bars: int = 0
        self._reconcile_task: asyncio.Task | None = None
        self._sim_tasks: list[asyncio.Task] = []
        self._next_revive = 0.0
        self._probing = False
        self._tick_times: list[float] = []
        self.switches = 0
        self.mode = "sim"
        self.states: dict[str, SymbolState] = {s: SymbolState(s) for s in SYMBOL_ORDER}
        self.on_tick = None            # async callback(symbol, price, volume)
        self._tasks: list[asyncio.Task] = []
        self._stop = asyncio.Event()
        self.ready = asyncio.Event()
        self._sim_rng = random.Random(495)
        # simulator internal price memory for continuity across minute bars
        self._sim_price = dict(SIM_BASE_PRICES)
        self._sim_regime: dict[str, dict] = {}   # live drift regimes (sim)
        # Phase-1: last-known REAL spot per symbol (updated on every real
        # delivery) — the sim tape is capped ±SIM_ANCHOR_BAND around it.
        self._sim_anchor: dict[str, float] = {}
        # which rung seeded each SIM anchor — shown verbatim in the UI
        self._sim_anchor_src: dict[str, str] = {}
        self.provider = ""        # active real venue: binance|bybit|okx|coinbase
        self._poll_task: asyncio.Task | None = None
        # exchange-server physics telemetry (Chrono-Sieve-inspired gauges)
        from .book import DepthBook
        from .micro import MicroPhysics
        self.micro = MicroPhysics()
        self.book = DepthBook()                    # live top-20 L2 book
        # Block 2: per-symbol WS freshness (seq/dedup/gap/stale/24h/429).
        from app.engine_ws import WsFreshness
        self.ws_fresh = WsFreshness(list(SYMBOLS))
        self._fo_task: asyncio.Task | None = None   # forceOrder listener
        # live fapi rings (2026-12): funding rates + aggTrades sizes
        self._fapi_funding: dict[str, deque] = {}
        self._fapi_qty: dict[str, deque] = {}
        self._fapi_task: asyncio.Task | None = None
        self._fapi_seeded: set[str] = set()
        self._fapi_last_ok = 0.0

    # ------------------------------------------------------------------ API
    def state(self, symbol: str) -> SymbolState:
        return self.states[symbol]

    def note(self, source: str) -> None:
        """Single-writer honesty: record which source is delivering NOW."""
        now = time.time()
        if source != self.source:
            # Block 1: a "switch" counts a WRITER-FAMILY change (sim ↔ live ↔
            # archive), not a label flicker inside one family (binance-rest →
            # binance-ws during handover used to be counted as a tape switch).
            if (self.source not in ("boot",)
                    and _family(source) != _family(self.source)):
                self.switches += 1
            self.source = source
        self.last_delivery = now
        self.updates += 1
        self._tick_times.append(now)
        del self._tick_times[:-2000]     # depth@100ms alone is ~40 msg/s

    COVERAGE_TTL_S = 2.0

    def history_coverage(self, now: float | None = None) -> dict[str, dict]:
        """Measure active-family closed 1m candles; never infer missing bars.

        Part-5 perf (90-day tape): outer 2 s memo kept; per symbol a
        `(current, n, times[-1], sources[-1], tape_gen)` memo of the
        FULL dict; the 24h window is a BACKWARD tail scan (O(1440), not
        O(129 600)); a `pure_family` tape answers bars/from/to in O(1).
        Mixed tapes (feed transitions only) keep the full honest scan.
        """
        now = time.time() if now is None else float(now)
        _ck = (int(now // 60), len(self.states[SYMBOL_ORDER[0]].times)
               if SYMBOL_ORDER else 0, self.mode)
        _hit = getattr(self, "_cov_cache", None)
        if _hit is not None and _hit[0] == _ck and now - _hit[1] < self.COVERAGE_TTL_S:
            return _hit[2]
        current = int(now // 60) * 60
        cutoff = current - 1440 * 60
        family = _family(self.mode)
        out = {}
        for symbol, state in self.states.items():
            times = state.times
            sources = state.sources
            _n = len(times)
            _key = (current, _n,
                    times[-1] if times else 0,
                    sources[-1] if sources else "",
                    state.tape_gen)
            _fh = state._cov_full
            if _fh is not None and _fh[0] == _key:
                out[symbol] = dict(_fh[1])
                continue
            if state.pure_family == family and times:
                # O(1) bars/from/to: every stored bar passed
                # _valid_ohlcv at write time and is in this family.
                _closed_n = _n
                if times[-1] >= current:
                    _closed_n -= 1
                ordered0 = times[:_closed_n]
                # backward tail scan for the 24h stats
                recent = []
                for i in range(len(times) - 1, -1, -1):
                    ts = times[i]
                    if ts < cutoff:
                        break
                    if ts < current:
                        recent.append(ts)
                recent.reverse()
                gaps = [b - a for a, b in itertools.pairwise(recent)
                        if b - a != 60]
                complete = (len(recent) == 1440 and recent[0] == cutoff
                            and recent[-1] == current - 60 and not gaps)
                row = {
                    "family": family, "bars": len(ordered0),
                    "last_24h_bars": len(recent),
                    "expected_24h_bars": 1440,
                    "continuous_24h": complete,
                    "from": ordered0[0] if ordered0 else None,
                    "to": ordered0[-1] if ordered0 else None,
                    "gaps_24h": len(gaps),
                    "largest_gap_minutes": max(gaps, default=0) // 60,
                    **({} if ordered0 else
                       {"why": "no active-family source candles"}),
                }
            else:
                # mixed/empty tape — the full honest scan (transition
                # periods only; never the steady state).
                stamps = set()
                for ts, source in zip(times, sources):
                    try:
                        raw = float(ts)
                        stamp = int(raw)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if (_family(source) == family and math.isfinite(raw)
                            and raw == stamp and stamp > 0 and stamp % 60 == 0
                            and stamp < current):
                        stamps.add(stamp)
                ordered = sorted(stamps)
                recent = [ts for ts in ordered if cutoff <= ts < current]
                gaps = [b - a for a, b in itertools.pairwise(recent)
                        if b - a != 60]
                complete = (len(recent) == 1440 and recent[0] == cutoff
                            and recent[-1] == current - 60 and not gaps)
                row = {
                    "family": family, "bars": len(ordered),
                    "last_24h_bars": len(recent),
                    "expected_24h_bars": 1440,
                    "continuous_24h": complete,
                    "from": ordered[0] if ordered else None,
                    "to": ordered[-1] if ordered else None,
                    "gaps_24h": len(gaps),
                    "largest_gap_minutes": max(gaps, default=0) // 60,
                    **({} if ordered else
                       {"why": "no active-family source candles"}),
                }
            state._cov_full = (_key, row)
            out[symbol] = row
        self._cov_cache = (_ck, now, out)
        return out

    def tick_velocity(self) -> float | None:
        """Live tick velocity for the Arousal channel (2026-12 order).

        log-ratio of the last-10s tick rate against the retained-tape
        baseline (last 10 min): 0 = at baseline, >0 = accelerating,
        <0 = quieting. None when there is no baseline to compare to —
        the caller then keeps the vol-only arousal (never a fake 0).
        """
        now = time.time()
        recent = sum(1 for t in self._tick_times if now - t <= 10.0) / 10.0
        base = sum(1 for t in self._tick_times if now - t <= 600.0) / 600.0
        if base <= 0.0 or recent <= 0.0:
            return None
        return math.log(recent / base)

    def _record_failover(self, frm: str, to: str, reason: str = "") -> None:
        if not hasattr(self, "_failover_history"):
            self._failover_history = deque(maxlen=32)
        if frm == to and not reason:
            return
        self._failover_history.append({
            "ts": round(time.time(), 1),
            "from": str(frm or ""),
            "to": str(to or ""),
            "reason": str(reason or "")[:160],
        })

    def _circuit_open(self, venue: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        c = getattr(self, "_venue_circuit", {}).get(venue)
        return bool(c and now < float(c.get("open_until", 0.0)))

    def _circuit_note(self, venue: str, ok: bool, error: str = "") -> None:
        if not hasattr(self, "_venue_circuit"):
            self._venue_circuit = {}
        c = self._venue_circuit.setdefault(
            venue, {"streak": 0, "open_until": 0.0, "last_error": ""})
        if ok:
            c["streak"] = 0
            c["open_until"] = 0.0
            c["last_error"] = ""
        else:
            c["streak"] = int(c.get("streak", 0)) + 1
            delay = _jitter_backoff_s(c["streak"])
            c["open_until"] = time.time() + delay
            c["last_error"] = str(error or "")[:160]

    def _clear_circuits(self) -> None:
        if hasattr(self, "_venue_circuit"):
            self._venue_circuit.clear()

    def stats(self) -> dict:
        """Feed state with canonical provenance contract and measured coverage."""
        now = time.time()
        recent = [t for t in self._tick_times if now - t <= 10.0]
        tps = len(recent) / 10.0
        age = round(now - self.last_delivery, 1) if self.last_delivery else None
        stale = (age is None) or age > 30.0
        history = self.history_coverage(now)
        dm = self.data_mode_state()
        bar_count = sum(len(st.times) for st in self.states.values())
        quote_ts = max((float(st.last_tick or 0.0)
                        for st in self.states.values()), default=0.0) or None
        last_candle_ts = max((int(st.times[-1])
                              for st in self.states.values() if st.times),
                             default=0) or None
        active_source = dm.get("active_source") or (
            self.source if self.source not in ("", "boot") else None)
        prov_ok = bool(
            dm["mode"] in ("LIVE_WS", "LIVE_REST", "CACHED_ARCHIVE", "SIM_OPT_IN")
            and active_source and active_source not in ("unknown", "boot")
            and bar_count > 0
        )
        prov_reason = None if prov_ok else (
            dm["reason"] if dm["mode"] == "OFFLINE"
            else ("no active-source candles" if bar_count == 0
                  else "active_source unavailable"))
        age_s = (round(now - self.last_real_delivery, 1)
                 if dm["mode"] in LIVE_DATA_MODES and self.last_real_delivery
                 else (round(now - quote_ts, 1) if quote_ts else age))
        venue_rows: dict[str, dict] = {}
        for k, v in getattr(self, "_venue_circuit", {}).items():
            venue_rows[k] = {
                "streak": int(v.get("streak", 0)),
                "cooldown_s": round(max(0.0, float(v.get("open_until", 0.0)) - now), 1),
                "last_error": v.get("last_error", ""),
            }
        is_live = dm["mode"] in LIVE_DATA_MODES
        return {
            # Legacy compatibility keys
            "source": self.source,
            "mode": self.mode,
            "simulated": self.mode == "sim",
            "last_delivery_age_s": age,
            "ticks_per_s": round(tps, 2),
            "updates": self.updates,
            "switches": self.switches,
            "rejected": self.rejected,
            "quote_prints": self.quote_prints,
            "provider": self.provider or None,
            "sim_anchor": dict(self._sim_anchor),
            "sim_anchor_src": dict(getattr(self, "_sim_anchor_src", {})),
            "real_age_s": (round(now - self.last_real_delivery, 1)
                           if self.last_real_delivery else None),
            "bars": bar_count,
            "bootstrap_span_min": max(
                (st.times[-1] - st.times[0]) / 60.0
                for st in self.states.values() if st.times) if any(
                st.times for st in self.states.values()) else 0.0,
            "bars_sim": sum(1 for st in self.states.values()
                            for src in st.sources if _family(src) == "sim"),
            "history_24h": history,
            "sim_refill": getattr(self, "sim_refill", None),
            "history_complete_24h": bool(history) and all(
                row.get("continuous_24h") for row in history.values()),
            "stale": stale,
            # ── Canonical unified provenance contract ──────────────────
            "data_mode": dm["mode"],
            "data_mode_reason": dm["reason"],
            "active_venue": dm.get("venue") or None,
            "active_source": active_source,
            "transport": dm.get("transport", "none"),
            "quote_ts": quote_ts,
            "last_candle_ts": last_candle_ts,
            "age_s": age_s,
            "bar_count": bar_count,
            "provenance_ok": prov_ok,
            "provenance_reason": prov_reason,
            "venues": venue_rows,
            "last_error": self._real_error or None,
            "failover_history": list(getattr(self, "_failover_history", ()))[-16:],
            "symbol_sources": dict(getattr(self, "_symbol_sources", {})),
            # Error / recovery diagnostics
            "real_error": self._real_error,
            "real_attempts": int(getattr(self, "_real_attempts", 0)),
            "real_attempts_ok": int(getattr(self, "_real_attempts_ok", 0)),
            "real_attempts_log": list(
                getattr(self, "_real_attempts_log", []))[-8:],
            "asset_fail": dict(getattr(self, "_asset_fail", {})),
            "recovery_backoff_s": (recovery_backoff_s(
                getattr(self, "_backoff_step", 0))
                if not is_live else 0.0),
            "real_reason": (None if is_live else dm["reason"]),
            "ws_freshness": (
                self.ws_fresh.snapshot()
                if getattr(self, "ws_fresh", None) is not None else
                {"state": "arch", "stale_mark": False,
                 "reason": "ws tracker not attached"}),
            "label": dm["label"],
            **dm["extra"],
        }

    # ------------------------------------------------- data-mode machine
    def data_mode_state(self) -> dict:
        """The authoritative tape state: LIVE_WS / LIVE_REST / CONNECTING /
        CACHED_ARCHIVE / SIM_OPT_IN / OFFLINE, with reason, venue & transport.

        Invariant: ``LIVE_WS`` / ``LIVE_REST`` and ``real feed connected`` are
        printed ONLY when real ticks are fresh AND a venue is recorded.
        """
        now = time.time()
        extra: dict = {}
        real_age = (round(now - self.last_real_delivery, 1)
                    if self.last_real_delivery else None)
        ws_age = (round(now - getattr(self, "last_ws_delivery", 0.0), 1)
                  if getattr(self, "last_ws_delivery", 0.0) else None)
        rest_age = (round(now - getattr(self, "last_rest_delivery", 0.0), 1)
                    if getattr(self, "last_rest_delivery", 0.0) else None)
        if self.mode == "binance":
            provider = getattr(self, "provider", "") or ""
            if not provider:
                return {
                    "mode": "CONNECTING", "venue": None, "ok": False,
                    "active_source": None, "transport": "none",
                    "reason": ("live tape adopted but no venue is recorded "
                               "yet — connecting"),
                    "label": f"connecting · {self.source}",
                    "extra": extra,
                }
            if real_age is not None and real_age <= LIVE_FRESH_S:
                # Choose WS vs REST truthfully based on actual fresh delivery.
                ws_streak = int(getattr(self, "_ws_ok_streak", 0))
                use_ws = (
                    (ws_age is not None and ws_age <= WS_WATCHDOG_S and ws_streak >= 1)
                    or (self.source.endswith("-ws") and (ws_age is None or ws_age <= LIVE_FRESH_S))
                )
                dmode = "LIVE_WS" if use_ws else "LIVE_REST"
                transport = "ws" if use_ws else "rest"
                act_src = f"{provider}-{transport}"
                age_disp = ws_age if (use_ws and ws_age is not None) else (
                    rest_age if (not use_ws and rest_age is not None) else real_age)
                return {
                    "mode": dmode, "venue": provider, "ok": True,
                    "active_source": act_src, "transport": transport,
                    "reason": (f"real feed connected · {act_src} · "
                               f"{provider} ({transport.upper()}) · "
                               f"last real tick {age_disp}s ago"),
                    "label": f"live {transport} · {provider} · {self.ticks_per_s_label()}",
                    "extra": extra,
                }
            waited = (real_age if real_age is not None else
                      round(now - self.last_delivery, 1))
            return {
                "mode": "CONNECTING", "venue": provider, "ok": False,
                "active_source": self.source if self.source not in ("", "boot") else provider,
                "transport": "none",
                "reason": (f"live tape adopted ({provider}) but no real ticks "
                           f"for {waited}s — reconnecting"),
                "label": f"connecting · {provider}",
                "extra": extra,
            }
        if self.mode == "archive":
            arch_src = getattr(self, "_archive_src", "") or "disk-archive"
            return {
                "mode": "CACHED_ARCHIVE",
                "venue": arch_src,
                "active_source": arch_src,
                "transport": "archive",
                "ok": False,
                "reason": (f"real feed unreachable — showing CACHED ARCHIVE "
                           f"bars ({getattr(self, '_archive_granularity', '')}"
                           f" · last bar {getattr(self, '_archive_last_bar_utc', '?')} UTC)"
                           " — real historical data, NOT live prices"),
                "label": (f"CACHED ARCHIVE · "
                          f"{getattr(self, '_archive_last_bar_utc', '?')} UTC"),
                "extra": extra,
            }
        attempts = int(getattr(self, "_real_attempts", 0))
        errs = getattr(self, "_real_attempts_log", []) or []
        last = errs[-1] if errs else {}
        nxt = max(0.0, getattr(self, "_next_revive", 0.0) - now)
        if attempts:
            why = (f"real feed unreachable after {attempts} attempt(s): "
                   f"{self._real_error or 'no venue answered'}"
                   + (f" [last: {last.get('url', '')} "
                      f"{last.get('detail', '')}]" if last else "")
                   + (f" — next retry in {nxt:.0f}s (backoff "
                      f"{recovery_backoff_s(getattr(self, '_backoff_step', 0)):.0f}s)"
                      if getattr(self, "_next_revive", 0.0) > now
                      else " — retrying"))
        else:
            why = ("no real-feed attempt has been made yet in this process "
                   "(simulator tape)")
        if self.mode == "sim" and self.sim_opt_in():
            extra["sim_anchor_stale"] = self._stale_anchor_labels()
            return {
                "mode": "SIM_OPT_IN", "venue": None, "ok": False,
                "active_source": "sim", "transport": "sim",
                "reason": (f"SIMULATOR OPT-IN ({self._sim_opt_in_why()}) — "
                           f"{why}. Prices on screen are SIMULATED, "
                           "not market prices"),
                "label": "SIMULATED TAPE",
                "extra": extra,
            }
        if self.mode == "sim":
            return {
                "mode": "OFFLINE", "venue": None, "ok": False,
                "active_source": "sim", "transport": "sim",
                "reason": (f"OFFLINE — NO LIVE VENUE "
                           f"({self._venues_failed_label()}) · {why}. "
                           "WARNING: a synthetic simulator tape is loaded "
                           "WITHOUT opt-in — every price on screen is "
                           "SIMULATED, not market data (P11_ALLOW_SIM=1 "
                           "labels it SIM_OPT_IN)."),
                "label": "OFFLINE — NO LIVE VENUE",
                "extra": extra,
            }
        return {
            "mode": "OFFLINE", "venue": None, "ok": False,
            "active_source": None, "transport": "none",
            "reason": (f"OFFLINE — NO LIVE VENUE "
                       f"({self._venues_failed_label()}) · {why}. "
                       "Internal cross-source agreement disabled; no "
                       "simulator is running (P11_ALLOW_SIM=1 opts in)."),
            "label": "OFFLINE — NO LIVE VENUE",
            "extra": extra,
        }

    def ticks_per_s_label(self) -> str:
        now = time.time()
        recent = [t for t in self._tick_times if now - t <= 10.0]
        return f"{len(recent) / 10.0:.1f} ticks/s"

    def sim_opt_in(self) -> bool:
        if getattr(self, "_sim_toggle", None) is not None:
            return bool(self._sim_toggle)
        return sim_opt_in_env() or FEED_MODE == "sim"

    async def set_feed_mode(self, mode: str) -> dict:
        """Explicit tape selector (settings PUT ``feed_mode`` / UI toggle).

        ``sim``  — opt the simulator IN (SIM_OPT_IN; never silent);
        ``live``/``binance`` — opt the simulator OUT and try the real feed
        NOW (real backfill + stream, backoff reset);
        ``auto`` — clear the toggle (default ladder: live → archive →
        offline, simulator only via P11_ALLOW_SIM=1 / FEED_MODE=sim).
        """
        m = str(mode or "").strip().lower()
        if m == "sim":
            self._sim_toggle = True
            if self.mode != "sim":
                for t in list(self._sim_tasks):
                    t.cancel()
                self._sim_tasks.clear()
                # family flips FIRST (single-writer latch): the bootstrap
                # then writes sim bars into a SIM-owned tape.
                self._switch_tape("sim", "sim")
                await self._start_sim()
            return {"ok": True, "mode": "sim",
                    "detail": "simulator OPTED IN — prices are SIMULATED"}
        if m in ("live", "binance", "real"):
            self._sim_toggle = False
            out = await self.connect_real()
            out["mode"] = self.mode
            return out
        if m in ("auto", ""):
            self._sim_toggle = None
            return {"ok": True, "mode": "auto",
                    "detail": "default ladder (live → archive → offline)"}
        return {"ok": False, "error": f"unknown feed_mode: {mode}"}

    def _sim_opt_in_why(self) -> str:
        if getattr(self, "_sim_toggle", None) is True:
            return "UI toggle"
        if FEED_MODE == "sim":
            return "FEED_MODE=sim"
        return "P11_ALLOW_SIM=1"

    def _venues_failed_label(self) -> str:
        n = len(getattr(self, "_real_attempts_log", []) or [])
        if not n:
            return "0 venues tried yet"
        return f"{n} venue attempt(s) failed"

    def _stale_anchor_labels(self) -> list[str]:
        """Anchor labels whose cached quote has aged past the TTL."""
        out = []
        for sym, label in dict(getattr(self, "_sim_anchor_src", {})).items():
            out.append(f"{sym}: {label}")
        return out

    def _record_real_attempt(self, ok: bool, *, venue: str = "",
                             url: str = "", detail: str = "") -> None:
        """Count EVERY real-feed attempt (success AND failure) and keep the
        failing URL / HTTP status / timeout / exception class verbatim — the
        user is entitled to see WHICH venue failed and HOW."""
        self._real_attempts = int(getattr(self, "_real_attempts", 0)) + 1
        if ok:
            self._real_attempts_ok = \
                int(getattr(self, "_real_attempts_ok", 0)) + 1
            self._backoff_step = 0
            self._real_error = ""
        else:
            self._backoff_step = int(getattr(self, "_backoff_step", 0)) + 1
            self._real_error = (f"{venue or 'venue'}: {detail}" if venue
                                else detail)[:200]
        log_entry = {
            "ts": round(time.time(), 1), "ok": bool(ok),
            "venue": str(venue or "")[:40], "url": str(url or "")[:160],
            "detail": str(detail or "")[:160],
        }
        if not hasattr(self, "_real_attempts_log"):
            self._real_attempts_log = []
        self._real_attempts_log.append(log_entry)
        del self._real_attempts_log[:-32]

    def prices(self) -> dict[str, float]:
        return {s: self.states[s].live_price for s in SYMBOL_ORDER}

    def others_aligned(self, symbol: str) -> dict[str, tuple[list[int], list[float]]]:
        """Minute-epoch -> price series of the *other* assets (F19 input)."""
        out: dict[str, tuple[list[int], list[float]]] = {}
        for s, st in self.states.items():
            if s != symbol:
                out[s] = (list(st.times), list(st.closes))
        return out

    def _ingest_ok(self, source: str) -> bool:
        """D-1 single writer: only the active family may write the tape;
        foreign writes are rejected and COUNTED (shown in /api/feeds/diagnose)."""
        if _family(source) == _family(self.mode):
            return True
        self.rejected += 1
        return False

    def _switch_tape(self, new_mode: str, source: str) -> None:
        """Switch writer families without ever mixing their candle history.

        Thin live history is an empty/short live tape, not permission to label
        simulator candles as Binance. Likewise, on demotion only simulator
        candles remain visible. Missing live prices are cleared until the new
        writer supplies a print. Block 1: the wipe is ATOMIC — sim bars are
        dropped the moment live/archive takes over (never stitched), and a
        SIM/ARCHIVE → LIVE handover leaves bars_sim == 0 by construction.
        """
        if new_mode == self.mode:
            return
        if new_mode not in ("binance", "sim", "archive", "offline"):
            raise ValueError(f"unknown feed mode: {new_mode}")
        for st in self.states.values():
            st.flush_foreign(new_mode)
            if new_mode == "binance":
                st.last_tick = 0.0
                if st.times:
                    st.live_price = st.closes[-1]
                    st.live_volume = st.volumes[-1]
                    st.live_open = st.opens[-1]
                    st.live_high = st.highs[-1]
                    st.live_low = st.lows[-1]
                else:
                    st.live_price = st.live_volume = 0.0
                    st.live_open = st.live_high = st.live_low = 0.0
                    st.day_open = 0.0
            elif st.times and not st.live_price:
                st.live_price = st.closes[-1]
        self.mode = new_mode
        self.note(source)               # counts switches in stats()

    async def _reconcile_loop(self) -> None:
        """§1.1 source order: adopt a delivering real feed (D-2) even when
        the state machine says sim; demote ONLY on explicit sim opt-in (Block
        1: no silent default simulation); revive attempts run under an
        exponential backoff ladder (10 → 30 → 60 → 120 s)."""
        while not self._stop.is_set():
            await asyncio.sleep(10.0)
            await self._reconcile_pass()

    async def _reconcile_pass(self, now: float | None = None) -> None:
        """ONE reconcile pass (extracted for deterministic tests)."""
        now = time.time() if now is None else float(now)
        # Block 1: sim anchors must stay fresh under AUTO too (the old
        # refresh ran only when FEED_MODE == "sim", so an auto-mode sim
        # tape kept its boot anchors for hours while still labelled
        # "LIVE · REST snapshot").
        if self.mode == "sim":
            if now - getattr(self, "_anchor_at", 0.0) > 300.0:
                self._anchor_at = now
                try:
                    await self._refresh_sim_anchors()
                except Exception as _sexc:  # noqa: BLE001, S110 — fail-open
                    _silence_rec("feed:1043", _sexc)
            if FEED_MODE == "sim":
                return          # explicit FEED_MODE=sim: no revive ever
        delivering = (self.last_real_delivery > 0
                      and now - self.last_real_delivery < 30.0)
        if self.mode in ("sim", "archive", "offline") and delivering:
            log.info("feed: real feed delivering -> adopt (D-2)")
            for t in list(self._sim_tasks):
                t.cancel()
            self._sim_tasks.clear()
            self._switch_tape(
                "binance",
                "binance-ws" if self.provider in ("", "binance")
                else f"{self.provider}-rest")
            self._next_revive = 0.0
        elif (self.mode == "binance" and FEED_MODE == "auto"
                and now - self.last_real_delivery > REAL_STALE_S):
            log.warning("feed: real feed silent %.0fs -> %s",
                        now - self.last_real_delivery,
                        "simulator (opt-in)" if self.sim_opt_in()
                        else "reconnect ladder (no silent sim)")
            # Block 1: NO silent default simulation. The simulator is
            # started on silence ONLY when explicitly opted in
            # (P11_ALLOW_SIM=1 / FEED_MODE=sim / UI toggle). Otherwise
            # the stale REAL tape stays (data_mode: CONNECTING) and the
            # backoff ladder reconnects — data_mode never silently
            # becomes simulated prices. The family flips FIRST so the
            # re-bootstrap writes into a SIM-owned tape (single-writer
            # latch) and its 90-day history is legal from bar one.
            if self.sim_opt_in():
                self._switch_tape("sim", "sim")
                if not self._sim_tasks:
                    for sym, st in self.states.items():
                        if st.live_price:
                            self._sim_price[sym] = st.live_price
                            # Phase-1: the real print is the freshest
                            # anchor — the sim band re-centres on it.
                            self._sim_anchor[sym] = float(st.live_price)
                    await self._start_sim()
        # backfill retry: adopted but klines came up short (or the
        # first fetch was geo-refused) — keep pulling until every
        # symbol has at least BOOT_BACKFILL_BARS (never re-spamming 650
        # sequential calls for 129,600 bars every 30s on boot!).
        if (self.mode == "binance"
                and (any(len(st.indices_for_family("binance")) < BOOT_BACKFILL_BARS
                         for st in self.states.values())
                     or any(not st.closes for st in self.states.values()))
                and now >= getattr(self, "_next_backfill", 0.0)):
            self._next_backfill = now + 30.0
            try:
                await self._fetch_backfill()
                log.info("feed: backfill retry delivered %s",
                         {k: len(v.closes)
                          for k, v in self.states.items()})
            except Exception as exc:
                log.info("feed: backfill retry failed (%s)", exc)
        # revive: while NOT live under auto, keep probing the Phase-1
        # ladder (Binance Vision → Coinbase → Kraken → OKX → Bybit → KuCoin → Binance)
        stale_live = (self.mode == "binance"
                      and now - self.last_real_delivery > REAL_STALE_S)
        if ((self.mode in ("sim", "archive", "offline") or stale_live)
                and FEED_MODE == "auto"
                and now >= getattr(self, "_next_revive", 0.0)
                and not self._probing):
            self._next_revive = now + recovery_backoff_s(
                int(getattr(self, "_backoff_step", 0)) + 1)
            self._probing = True
            try:
                if not await self._probe_real():
                    raise RuntimeError(
                        "no real venue answers (binance-vision, coinbase, "
                        "kraken, okx, bybit, kucoin, binance)")
                prev_mode = self.mode
                await self._start_binance()   # fast backfill + ws + rest poller
                now2 = time.time()
                self.last_real_delivery = now2
                self.last_rest_delivery = now2
                for t in list(self._sim_tasks):
                    t.cancel()
                self._sim_tasks.clear()
                _prov = getattr(self, "provider", "") or "binance"
                self._switch_tape(
                    "binance",
                    "binance-rest" if _prov == "binance" else f"{_prov}-rest")
                self._record_failover(prev_mode, _prov, "auto revive ok")
                self._next_revive = 0.0
            except Exception as exc:
                self._record_real_attempt(
                    False, venue="revive",
                    detail=f"{type(exc).__name__}: {str(exc)[:120]}")
            finally:
                self._probing = False

    async def _probe_real(self) -> bool:
        """Phase-1 ladder ping: ANY reachable real venue answers."""
        urls = [f"{base}/api/v3/ping" for base in BINANCE_REST_LADDER] + [
            "https://api.exchange.coinbase.com/time",
            "https://api.kraken.com/0/public/Time",
            "https://www.okx.com/api/v5/public/time",
            "https://api.bybit.com/v5/market/time",
            "https://api.kucoin.com/api/v1/timestamp",
        ]
        async with _make_http_client(4.0, connect_s=3.0) as c:
            for url in urls:
                try:
                    r = await c.get(_relay_url(url))
                    if r.status_code < 500:
                        return True
                except Exception:  # noqa: BLE001, S112 — next rung
                    continue
        return False

    async def _provider_poll_loop(self, provider: str) -> None:
        """Phase-1 live delivery for REST-only venues (Coinbase/Kraken/OKX/Bybit/KuCoin).

        ~3 s public-ticker polls carry the live quote; the minute roll
        pushes a closed 1m bar stamped ``{provider}-rest`` (family
        "binance"). Missing venue pairs (e.g., Kraken BNB) are filled from
        the next healthy fallback venue cleanly.
        """
        last_minute = int(time.time()) // 60
        ticker_open: dict[str, float] = {s: 0.0 for s in SYMBOL_ORDER}
        source = f"{provider}-rest"
        async with _make_http_client(6.0, connect_s=4.0) as client:
            while not self._stop.is_set():
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=REST_TICKER_POLL_S)
                    break
                except TimeoutError as _sexc:
                    _silence_rec("feed:1172", _sexc)
                if self.mode != "binance" or self.provider != provider:
                    break
                now = time.time()
                minute = int(now) // 60
                if minute != last_minute:
                    for sym in SYMBOL_ORDER:
                        st = self.states[sym]
                        sym_src = getattr(self, "_symbol_sources", {}).get(sym, source)
                        if st.live_price and st.live_open:
                            st.push_bar(last_minute * 60, st.live_price,
                                        0.0, st.live_open,
                                        st.live_high or st.live_price,
                                        st.live_low or st.live_price,
                                        source=sym_src)
                            if ticker_open.get(sym):
                                st.day_open = ticker_open[sym]
                            elif len(st.closes) >= 1440:
                                st.day_open = st.closes[-1440]
                    last_minute = minute
                try:
                    for sym, ex in SYMBOLS.items():
                        if self._stop.is_set() or self.mode != "binance":
                            break
                        use_prov = provider
                        if _venue_symbol(use_prov, ex) is None:
                            # Partial venue coverage (e.g. Kraken lacks BNB):
                            # poll the first secondary venue that lists this pair.
                            use_prov = next(
                                (p for p in FALLBACK_PROVIDERS
                                 if p != provider and _venue_symbol(p, ex) is not None),
                                "")
                            if not use_prov:
                                continue
                        url = _relay_url(_provider_ticker_url(use_prov, ex))
                        r = await client.get(url)
                        r.raise_for_status()
                        parsed = _PROVIDER_TICKER[use_prov](r.json())
                        last_px = float(parsed.get("last") or 0.0)
                        op = float(parsed.get("open") or 0.0)
                        if not (last_px > 0 and math.isfinite(last_px)):
                            continue
                        if op > 0 and math.isfinite(op):
                            ticker_open[sym] = op
                            self.states[sym].day_open = op
                        st = self.states[sym]
                        st.live_price = last_px
                        st.live_volume = 0.0
                        st.live_high = max(st.live_high or last_px, last_px)
                        st.live_low = min(st.live_low or last_px, last_px)
                        st.last_tick = now
                        sym_src = f"{use_prov}-rest"
                        if hasattr(self, "_symbol_sources"):
                            self._symbol_sources[sym] = sym_src
                        self.last_real_delivery = now
                        self.last_rest_delivery = now
                        self.note(source)
                    self._circuit_note(provider, True)
                except Exception as exc:  # noqa: BLE001 — next tick retries
                    self._circuit_note(provider, False, str(exc))
                    self._record_real_attempt(
                        False, venue=provider, url=_provider_ticker_url(
                            provider, next(iter(SYMBOLS.values()))),
                        detail=f"{type(exc).__name__}: {str(exc)[:80]}")
                    await asyncio.sleep(_jitter_backoff_s(
                        int(getattr(self, "_venue_circuit", {}).get(provider, {}).get("streak", 1))))

    # ------------------------------------------------- CACHED ARCHIVE boot
    async def _load_disk_archive(self) -> bool:
        """Load REAL historical bars from the on-disk cache (Block 1).

        Ladder: ``data/market_store`` 1m bars (Block-2 data lake, when
        present) → ``backtest/cache/{SYM}_1m.csv`` → ``{SYM}_1h.csv``.
        Every bar keeps its REAL timestamp and the tape is stamped with the
        true granularity + the newest bar's UTC time — never relabelled as
        live, never synthesised. Returns True when at least one symbol got
        a usable tape.
        """
        import csv as _csv

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cache = os.path.join(root, "backtest", "cache")
        store = os.path.join(root, "data", "market_store")
        loaded_any = False
        newest_t = 0
        gran_used: set[str] = set()
        for sym in SYMBOL_ORDER:
            bars: list[tuple] = []
            # 1) the Block-2 data lake (SQLite hot window: 10k-20k 1m
            #    bars, 2026-12 mandate), 2) market_store CSV,
            #    3) repo cache 1m, 4) cache 1h
            try:
                from . import data_lake as _dl
                _conn = _dl.connect()
                try:
                    hot = _dl.hot_window(
                        _conn, symbol=SYMBOLS.get(sym, sym),
                        interval="1m", n=20000)
                finally:
                    _conn.close()
                if hot:
                    out_hot = [(int(t) // 1000, o, h, l, c, v,
                                "market-store")
                               for (t, o, h, l, c, v) in hot]
                    out_hot = [row for row in out_hot if _valid_ohlcv(
                        row[0], row[1], row[2], row[3], row[4], row[5],
                        require_minute_boundary=False)]
                    if out_hot:
                        out_hot.sort()
                        bars = out_hot[-BACKFILL_BARS:]
                        gran_used.add("1m")
            except Exception as exc:       # noqa: BLE001 — lake is optional
                log.debug("lake hot-window unavailable for %s: %s", sym, exc)
            lake = os.path.join(store, f"{sym}_1m.csv")
            cand = [(lake, "1m", "market-store")]
            for interval, gran_lbl in (("1m", "1m"), ("1h", "1h")):
                cand.append((os.path.join(
                    cache, f"{SYMBOLS.get(sym, sym)}_{interval}.csv"),
                    gran_lbl, "backtest-cache"))
                cand.append((os.path.join(cache, f"{sym}_{interval}.csv"),
                             gran_lbl, "backtest-cache"))
            for path, gran_lbl, src_tag in (cand if not bars else ()):
                if not os.path.isfile(path):
                    continue
                try:
                    with open(path, encoding="utf-8") as fh:
                        reader = _csv.reader(fh)
                        rows_raw = list(reader)
                except OSError:
                    continue
                out: list[tuple] = []
                for row in rows_raw:
                    if not row or not row[0] or row[0] in ("t", "timestamp"):
                        continue
                    try:
                        t = int(float(row[0]))
                        o, h, l, c, v = (float(row[1]), float(row[2]),
                                         float(row[3]), float(row[4]),
                                         float(row[5]))
                    except (IndexError, TypeError, ValueError):
                        continue
                    if t > 10**11:          # ms → s
                        t //= 1000
                    if not _valid_ohlcv(t, o, h, l, c, v,
                                        require_minute_boundary=False):
                        continue
                    out.append((t, o, h, l, c, v, "archive-disk"))
                if not out:
                    continue
                out.sort()
                bars = out[-BACKFILL_BARS:]
                gran_used.add(gran_lbl)
                break
            if not bars:
                self._asset_fail[sym] = self._asset_fail.get(
                    sym, "no cached archive bars on disk")
                continue
            st = self.states[sym]
            st.replace_history(bars)
            st.live_price = st.closes[-1]
            st.live_volume = st.volumes[-1]
            st.live_open, st.live_high, st.live_low = (
                st.opens[-1], st.highs[-1], st.lows[-1])
            st.day_open = (st.closes[-1440] if len(st.closes) >= 1440
                           else st.closes[0])
            st.last_tick = 0.0          # archive bars are not live ticks
            if hasattr(self, "_symbol_sources"):
                self._symbol_sources[sym] = (
                    str(bars[-1][6]) if len(bars[-1]) > 6 else "market-store")
            newest_t = max(newest_t, st.times[-1])
            loaded_any = True
        if not loaded_any:
            return False
        sym_srcs = set(getattr(self, "_symbol_sources", {}).values())
        self._archive_src = (
            "market-store" if "market-store" in sym_srcs else "backtest-cache")
        self._archive_granularity = "+".join(sorted(gran_used))
        self._archive_bars = sum(len(st.times) for st in self.states.values())
        self._archive_last_bar_utc = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(newest_t))
        self.last_delivery = time.time()
        self.ready.set()
        return True

    async def start(self) -> None:
        mode = FEED_MODE
        if mode == "binance":
            # strict: the real feed or nothing (retries under the grace)
            deadline = time.time() + FEED_GRACE_S
            while True:
                try:
                    await self._start_binance()
                    self.mode = "binance"
                    log.info("feed: Binance mode active")
                    break
                except Exception:  # pragma: no cover - network dependent
                    if time.time() >= deadline:
                        raise
                    await asyncio.sleep(5.0)
        else:
            # Block 1: NO silent default simulation. The boot ladder is
            #   1) explicit sim opt-in (P11_ALLOW_SIM=1 / FEED_MODE=sim /
            #      UI toggle) → SIM_OPT_IN tape (old behavior, labelled);
            #   2) else a real cached archive on disk → CACHED_ARCHIVE
            #      (real historical bars, stamped with the last bar UTC);
            #   3) else OFFLINE — NO LIVE VENUE (empty tape, honest state,
            #      internal cross-source agreement disabled).
            # The real-feed probe runs in the background either way and the
            # tape adopts LIVE the moment it delivers (atomic sim wipe).
            if self.sim_opt_in():
                await self._start_sim()
                self.mode = "sim"
                log.info("feed: SIM_OPT_IN tape (%s)", self._sim_opt_in_why())
            elif await self._load_disk_archive():
                self._switch_tape("archive", "archive-disk")
                log.info("feed: CACHED_ARCHIVE tape (%s bars, last %s UTC)",
                         self._archive_bars, self._archive_last_bar_utc)
            else:
                log.warning("feed: no live venue and no disk archive — "
                            "OFFLINE (no silent simulator; P11_ALLOW_SIM=1 "
                            "opts in)")
                # an EMPTY tape owns the "offline" mode — it must never
                # masquerade as a sim tape (single-writer latch: no writer
                # family is active, so every ingest is rejected).
                self._switch_tape("offline", "offline")
                self.ready.set()    # boot settled: OFFLINE is a terminal
                                    # state, not a tape still loading
            self._tasks.append(asyncio.create_task(self._try_binance_once()))
        self._reconcile_task = asyncio.create_task(self._reconcile_loop())
        self._tasks.append(self._reconcile_task)

    async def _try_binance_once(self) -> None:
        """Background probe: adopt real venue as soon as it answers — never
        blocking the tape the UI and formulas already depend on."""
        await asyncio.sleep(1.0)
        if FEED_MODE != "auto" or self.mode == "binance":
            return
        if self._probing:
            return
        self._probing = True
        try:
            prev_mode = self.mode
            await self._start_binance()
            now = time.time()
            self.last_real_delivery = now
            self.last_rest_delivery = now
            for t in list(self._sim_tasks):
                t.cancel()
            self._sim_tasks.clear()
            prov = getattr(self, "provider", "") or "binance"
            self._switch_tape(
                "binance", "binance-rest" if prov == "binance" else f"{prov}-rest")
            self._record_failover(prev_mode, prov, "boot probe ok")
            log.info("feed: real feed adopted (%s)", prov)
        except Exception as exc:
            self._record_real_attempt(
                False, venue="boot-probe",
                detail=f"{type(exc).__name__}: {str(exc)[:120]}")
            log.info("feed: real feed not available yet (%s) — "
                     "keeping the tape; retrying under backoff", exc)
        finally:
            self._probing = False

    async def connect_real(self) -> dict:
        """Force immediate venue probe + fast REST backfill + WS/REST loops."""
        real_age = (time.time() - self.last_real_delivery
                    if self.last_real_delivery else None)
        if (self.mode == "binance"
                and (real_age is None or real_age <= LIVE_FRESH_S)):
            return {"ok": True, "mode": self.mode, "source": self.source,
                    "already": True, "detail": "real feed already active"}
        if self._probing:
            return {"ok": False, "mode": self.mode,
                    "detail": "a real-feed attempt is already in flight"}
        self._probing = True
        try:
            self._clear_circuits()
            self._backoff_step = 0
            self._next_revive = 0.0
            self._next_backfill = 0.0
            prev_mode = self.mode
            await self._start_binance()
            now = time.time()
            self.last_real_delivery = now
            self.last_rest_delivery = now
            # A real print/bar is already populated by backfill; wait briefly
            # for a live tick if none yet.
            deadline = time.time() + 4.0
            while time.time() < deadline:
                if any(st.last_tick for st in self.states.values()):
                    break
                await asyncio.sleep(0.25)
            for t in list(self._sim_tasks):
                t.cancel()
            self._sim_tasks.clear()
            prov = getattr(self, "provider", "") or "binance"
            src = "binance-rest" if prov == "binance" else f"{prov}-rest"
            self._switch_tape("binance", src)
            self._record_failover(prev_mode, prov, "manual connect ok")
            self._record_real_attempt(
                True, venue=prov,
                detail=f"manual connect ok · {len(self.states)} assets")
            self._next_revive = 0.0
            log.info("feed: real feed connected on request (%s)", prov)
            return {"ok": True, "mode": self.mode, "source": self.source,
                    "detail": (f"real tape adopted · {self.source} · "
                               f"{len(self.states)} assets")}
        except Exception as exc:
            self._record_real_attempt(
                False, venue="connect",
                detail=f"{type(exc).__name__}: {str(exc)[:160]}")
            log.info("feed: on-demand real feed failed (%s)", exc)
            return {"ok": False, "mode": self.mode,
                    "error": self._real_error,
                    "detail": ("no real venue answers from this host "
                               "(tried Binance Vision, Coinbase, Kraken, OKX, "
                               "Bybit, KuCoin, Binance)")}
        finally:
            self._probing = False

    async def stop(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    # ------------------------------------------------------------- Binance
    async def _fetch_symbol_klines(self, client, base: str, exchange_symbol: str,
                                    *, end_ms: int | None = None,
                                    count: int | None = None) -> list[tuple]:
        """Paginate verified 1m klines; absent provider minutes stay absent."""
        wanted = max(0, int(BOOT_BACKFILL_BARS if count is None else count))
        if not wanted:
            return []
        if end_ms is None:
            current_ms = int(time.time() // 60) * 60_000
            end_ms = current_ms - 1            # closed candles only
        end_ms = int(end_ms)
        end_bucket = end_ms // 60_000 * 60_000
        cursor = max(0, end_bucket - (wanted - 1) * 60_000)
        accepted: dict[int, tuple] = {}
        while cursor <= end_ms and len(accepted) < wanted:
            limit = min(1000, wanted - len(accepted))
            url = _relay_url(f"{base}/api/v3/klines")
            response = await client.get(
                url,
                params={"symbol": exchange_symbol, "interval": "1m",
                        "startTime": cursor, "endTime": end_ms,
                        "limit": limit})
            if getattr(response, "status_code", None) == 429:
                retry_s = 1.0
                try:
                    retry_s = min(10.0, max(0.5, float(response.headers.get("Retry-After", "1"))))
                except (TypeError, ValueError) as _sexc:
                    _silence_rec("feed:1526", _sexc)
                await asyncio.sleep(retry_s)
                response = await client.get(
                    url,
                    params={"symbol": exchange_symbol, "interval": "1m",
                            "startTime": cursor, "endTime": end_ms,
                            "limit": limit})
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list) or not rows:
                break
            max_stamp = None
            added = 0
            for row in rows:
                try:
                    raw_ms = float(row[0])
                    stamp_ms = int(raw_ms)
                    stamp = stamp_ms // 1000
                    o, high, low, close, volume = (float(row[i])
                                                   for i in (1, 2, 3, 4, 5))
                except (IndexError, TypeError, ValueError, OverflowError):
                    continue
                max_stamp = max(max_stamp or stamp_ms, stamp_ms)
                if (not math.isfinite(raw_ms) or raw_ms != stamp_ms
                        or stamp_ms % 60_000 or stamp_ms < cursor
                        or stamp_ms > end_ms or stamp in accepted
                        or not _valid_ohlcv(stamp, o, high, low, close, volume)):
                    continue
                accepted[stamp] = (stamp, o, high, low, close, volume,
                                   "binance-rest")
                added += 1
            if max_stamp is None or max_stamp < cursor:
                break
            next_cursor = max_stamp + 60_000
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if added == 0 and max_stamp < end_ms - 60_000:
                break
        return [accepted[ts] for ts in sorted(accepted)][-wanted:]

    async def _fetch_backfill(self) -> int:
        """Fast real 1m history across the ordered venue ladder with circuit breakers.

        Order: BINANCE_REST_VISION (data-api.binance.vision) ->
        FALLBACK_PROVIDERS (coinbase, coinbase-adv, kraken, okx, bybit, kucoin) ->
        api.binance.com.
        """
        last_exc: Exception | None = None
        vision = BINANCE_REST_LADDER[0]
        rest_bases = [b for b in BINANCE_REST_LADDER[1:] if b != vision]
        rungs: list[tuple[str, str]] = [("binance", vision)]
        for p in FALLBACK_PROVIDERS:
            rungs.append((p, p))
        for base in rest_bases:
            rungs.append(("binance", base))
        for name, target in rungs:
            if self._circuit_open(target):
                continue
            try:
                if name == "binance":
                    pushed = await self._fetch_backfill_binance(target)
                    self.provider = "binance"
                    self._circuit_note(target, True)
                    self._record_real_attempt(True, venue="binance", url=target,
                                              detail=f"backfill {pushed} bars")
                    return pushed
                pushed = await self._fetch_backfill_provider(name)
                self.provider = name
                self._circuit_note(target, True)
                self._record_real_attempt(True, venue=name,
                                          detail=f"backfill {pushed} bars")
                return pushed
            except Exception as exc:  # noqa: BLE001 — next rung
                last_exc = exc
                self._circuit_note(target, False, str(exc))
                self._record_failover(name, "next-rung", f"{type(exc).__name__}: {str(exc)[:80]}")
                self._record_real_attempt(
                    False, venue=name,
                    url=f"{target}/api/v3/klines" if name == "binance" else f"{name} klines",
                    detail=f"{type(exc).__name__}: {str(exc)[:120]}")
        # If every rung was skipped only due to open circuit breakers, clear and retry once.
        if last_exc is None and any(self._circuit_open(t) for _, t in rungs):
            self._clear_circuits()
            pushed = await self._fetch_backfill_binance(vision)
            self.provider = "binance"
            self._record_real_attempt(True, venue="binance", url=vision,
                                      detail=f"backfill {pushed} bars")
            return pushed
        if last_exc is not None:
            raise last_exc
        return 0

    async def _fetch_backfill_binance(self, base: str) -> int:
        """One Binance-family base: fast BOOT_BACKFILL_BARS 1m klines + 24h ticker."""
        end_ms = int(time.time() // 60) * 60_000 - 1
        timeout_s = _backfill_timeout_s()
        async with _make_http_client(timeout_s, connect_s=5.0) as client:
            candidate: dict[str, list[tuple]] = {}
            fails: dict[str, str] = {}

            async def _pull(sym: str, ex_symbol: str) -> None:
                try:
                    candidate[sym] = await self._fetch_symbol_klines(
                        client, base, ex_symbol, end_ms=end_ms,
                        count=BOOT_BACKFILL_BARS)
                    self._asset_fail.pop(sym, None)
                except Exception as exc:  # noqa: BLE001 — asset-level
                    fails[sym] = f"{type(exc).__name__}: {str(exc)[:90]}"
                    self._asset_fail[sym] = fails[sym]
                    candidate[sym] = []

            await asyncio.gather(*(_pull(sym, ex) for sym, ex in SYMBOLS.items()))
            if fails and all(not v for v in candidate.values()):
                first = next(iter(fails))
                raise RuntimeError(
                    f"{base}: all assets failed ({first}: {fails[first]})")
            pushed = self._apply_backfill_rows(candidate)
            # Binance's 24h ticker is the authoritative daily anchor when available.
            try:
                async def _pull_tkr(sym: str, ex_symbol: str) -> None:
                    response = await client.get(
                        _relay_url(f"{base}/api/v3/ticker/24hr"),
                        params={"symbol": ex_symbol})
                    response.raise_for_status()
                    doc = response.json()
                    open_price = float(doc.get("openPrice") or 0)
                    last_price = float(doc.get("lastPrice") or 0)
                    if math.isfinite(open_price) and open_price > 0:
                        self.states[sym].day_open = open_price
                    if math.isfinite(last_price) and last_price > 0:
                        self.states[sym].live_price = last_price
                        self.states[sym].last_tick = time.time()
                await asyncio.gather(*(_pull_tkr(s, ex) for s, ex in SYMBOLS.items()),
                                     return_exceptions=True)
            except Exception as _sexc:
                _silence_rec("feed:1662", _sexc)
        return pushed

    def _apply_backfill_rows(self, rows_by_sym: dict[str, list[tuple]]) -> int:
        """Write fetched rows into the states (WS-newer merge + live fields)."""
        pushed = 0
        for sym, rest_bars in rows_by_sym.items():
            st = self.states[sym]
            pushed += len(rest_bars)
            rest_latest = max((bar[0] for bar in rest_bars), default=None)
            by_time = {bar[0]: bar for bar in rest_bars}
            # Retain verified WS candles newer than the REST snapshot,
            # and let a WS update own the overlapping final minute.
            for i, ts in enumerate(st.times[:len(st.sources)]):
                src = st.sources[i]
                if (_family(src) == "binance" and
                        (rest_latest is None or ts > rest_latest or
                         (ts == rest_latest and src == "binance-ws"))):
                    row = (ts, st.opens[i], st.highs[i], st.lows[i],
                           st.closes[i], st.volumes[i], src)
                    if _valid_ohlcv(ts, *row[1:6]):
                        by_time[ts] = row
            st.replace_history(list(by_time.values()))
            if st.closes:
                st.live_price = st.closes[-1]
                st.live_volume = st.volumes[-1]
                st.live_open, st.live_high, st.live_low = (
                    st.opens[-1], st.highs[-1], st.lows[-1])
                st.day_open = (st.closes[-1440] if len(st.closes) >= 1440
                               else st.closes[0])
                if hasattr(self, "_symbol_sources") and st.sources:
                    self._symbol_sources[sym] = st.sources[-1]
            else:
                st.live_price = st.live_volume = st.day_open = 0.0
                st.live_open = st.live_high = st.live_low = 0.0
        return pushed

    async def _fetch_backfill_provider(self, provider: str) -> int:
        """Phase-1: fast 1m tape from a public fallback venue.

        Uses BOOT_BACKFILL_BARS so boot stays fast (~1–3s). If a venue omits
        a symbol (e.g. Kraken lacks BNB), fills the missing symbol from the
        next healthy fallback venue transparently and records symbol_sources.
        """
        path_fmt, parser, window_min = _PROVIDER_KLINE[provider]
        end_ms = int(time.time() // 60) * 60_000 - 1
        start_ms = end_ms - (BOOT_BACKFILL_BARS - 1) * 60_000
        windows: list[tuple[int, int]] = []
        w_end = end_ms + 1                      # half-open [w0, w1)
        while w_end > start_ms:
            w0 = max(start_ms, w_end - window_min * 60_000)
            windows.append((w0, w_end))
            w_end = w0
        if provider in ONE_SHOT_PROVIDERS:      # fixed recent tape, one call
            windows = [(start_ms, end_ms + 1)]
        venue_syms = {s: v for s, ex in SYMBOLS.items()
                      if (v := _venue_symbol(provider, ex)) is not None}
        sem = asyncio.Semaphore(6)
        accepted: dict[str, dict[int, tuple]] = {s: {} for s in SYMBOL_ORDER}
        source = f"{provider}-rest"

        def _absorb_bars(rows, have, w0, w1, src):
            out = []
            for stamp, o, h, l, c, v in rows:
                ms = stamp * 1000
                if (w0 <= ms < w1 and stamp not in have
                        and _valid_ohlcv(stamp, o, h, l, c, v)):
                    out.append((stamp, o, h, l, c, v, src))
            return out

        async with _make_http_client(_backfill_timeout_s(), connect_s=5.0) as client:

            async def one(sym: str, ex: str, w0: int, w1: int) -> None:
                url = _relay_url(_provider_kline_url(provider, path_fmt, ex, w0, w1))
                last: Exception | None = None
                for attempt in (0, 1):
                    try:
                        async with sem:
                            r = await client.get(url)
                        r.raise_for_status()
                        data = r.json()
                        rows = await asyncio.to_thread(parser, data)
                        last = None
                        break
                    except Exception as exc:  # noqa: BLE001 — venue/429
                        last = exc
                        await asyncio.sleep(0.5 * (attempt + 1))
                if last is not None:
                    raise last
                fresh = await asyncio.to_thread(
                    _absorb_bars, rows, accepted[sym], w0, w1, source)
                for row in fresh:
                    accepted[sym][row[0]] = row

            results = await asyncio.gather(*(
                one(sym, ex, w0, w1)
                for w0, w1 in windows
                for sym, ex in venue_syms.items()), return_exceptions=True)

            # Partial-venue fill: if this venue omitted a symbol (e.g. Kraken
            # omits BNB), try secondary fallback venues for just the missing pair.
            missing = [s for s in SYMBOL_ORDER if not accepted.get(s)]
            if missing and any(accepted.values()):
                for sym in missing:
                    ex = SYMBOLS[sym]
                    for sec in FALLBACK_PROVIDERS:
                        if sec == provider or _venue_symbol(sec, ex) is None:
                            continue
                        try:
                            sp_fmt, sp_parser, sp_win = _PROVIDER_KLINE[sec]
                            sw0 = max(start_ms, end_ms + 1 - sp_win * 60_000)
                            surl = _relay_url(_provider_kline_url(sec, sp_fmt, ex, sw0, end_ms + 1))
                            sr = await client.get(surl)
                            sr.raise_for_status()
                            srows = await asyncio.to_thread(sp_parser, sr.json())
                            sfresh = await asyncio.to_thread(
                                _absorb_bars, srows, accepted[sym], sw0, end_ms + 1, f"{sec}-rest")
                            for row in sfresh:
                                accepted[sym][row[0]] = row
                            if accepted[sym]:
                                self._asset_fail.pop(sym, None)
                                break
                        except Exception:
                            continue

            hard = [r for r in results if isinstance(r, Exception)]
            if hard and not any(accepted.values()):
                raise hard[0]
            rows_by_sym = {s: [d[t] for t in sorted(d)]
                           for s, d in accepted.items()}
            if not any(rows_by_sym.values()):
                raise RuntimeError(f"{provider}: no klines parsed")
            for sym in SYMBOL_ORDER:
                if rows_by_sym.get(sym):
                    self._asset_fail.pop(sym, None)
                elif sym in venue_syms:
                    self._asset_fail[sym] = (
                        self._asset_fail.get(sym)
                        or f"{provider}: no klines for {sym} (absent or refused)")
            pushed = self._apply_backfill_rows(rows_by_sym)
            try:
                for sym, ex in venue_syms.items():
                    r = await client.get(_relay_url(_provider_ticker_url(provider, ex)))
                    r.raise_for_status()
                    parsed_t = _PROVIDER_TICKER[provider](r.json())
                    op = float(parsed_t.get("open") or 0.0)
                    lp = float(parsed_t.get("last") or 0.0)
                    if op and math.isfinite(op) and op > 0:
                        self.states[sym].day_open = op
                    if lp and math.isfinite(lp) and lp > 0:
                        self.states[sym].live_price = lp
                        self.states[sym].last_tick = time.time()
            except Exception as _sexc:  # noqa: BLE001, S110 — fail-open
                _silence_rec("feed:1815", _sexc)
        return pushed

    async def _start_binance(self) -> None:
        # Fast initial 1m kline backfill (BOOT_BACKFILL_BARS, 1 req/symbol)
        # so charts and tickers populate in ~1-3s instead of blocking boot.
        await self._fetch_backfill()
        now = time.time()
        self.last_real_delivery = now
        self.last_rest_delivery = now
        if any(len(self.states[s].closes) >= 30 for s in SYMBOL_ORDER):
            self.ready.set()

        if self.provider and self.provider != "binance":
            if self._poll_task is None or self._poll_task.done():
                self._poll_task = asyncio.create_task(
                    self._provider_poll_loop(self.provider))
                self._tasks.append(self._poll_task)
            return
        self._tasks.append(asyncio.create_task(self._binance_ws_loop()))
        # Automatic HTTP REST live poller: runs whenever WS is connecting,
        # blocked by Codespaces/proxy firewalls, or silent > WS_SILENT_POLL_S.
        if self._rest_poll_task is None or self._rest_poll_task.done():
            self._rest_poll_task = asyncio.create_task(
                self._binance_rest_poll_loop())
            self._tasks.append(self._rest_poll_task)
        if self._fo_task is None or self._fo_task.done():
            self._fo_task = asyncio.create_task(self._forceorder_loop())
            self._tasks.append(self._fo_task)
        if self._fapi_task is None or self._fapi_task.done():
            self._fapi_task = asyncio.create_task(self._fapi_loop())
            self._tasks.append(self._fapi_task)

    async def _binance_rest_poll_loop(self) -> None:  # pragma: no cover - network
        """Automatic REST live ticker (3s) + 1m kline (15s) fallback poller.

        Yields cleanly while WS is delivering fresh ticks (<= WS_SILENT_POLL_S
        and >= 2 consecutive valid WS ticks). Wakes immediately whenever WS
        is connecting, blocked, or silent, keeping LIVE_REST flowing.
        """
        last_kline_at = 0.0
        streak = 0
        async with _make_http_client(8.0, connect_s=4.0) as client:
            while not self._stop.is_set():
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=REST_TICKER_POLL_S)
                    break
                except TimeoutError as _sexc:
                    _silence_rec("feed:1863", _sexc)
                if self.mode != "binance" or self.provider not in ("", "binance"):
                    continue
                now = time.time()
                ws_age = (now - getattr(self, "last_ws_delivery", 0.0)
                          if getattr(self, "last_ws_delivery", 0.0) else 1e9)
                if ws_age <= WS_SILENT_POLL_S and int(getattr(self, "_ws_ok_streak", 0)) >= 2:
                    continue  # WS is healthy and owns live delivery
                want_klines = (now - last_kline_at) >= REST_KLINE_POLL_S
                ok_any = False
                for base in BINANCE_REST_LADDER:
                    if self._circuit_open(base, now):
                        continue
                    try:
                        async def _poll_one(sym: str, ex: str) -> bool:
                            r = await client.get(
                                _relay_url(f"{base}/api/v3/ticker/24hr"),
                                params={"symbol": ex})
                            r.raise_for_status()
                            doc = r.json()
                            px = float(doc.get("lastPrice") or 0.0)
                            op = float(doc.get("openPrice") or 0.0)
                            if not (px > 0 and math.isfinite(px)):
                                return False
                            st = self.states[sym]
                            tnow = time.time()
                            st.live_price = px
                            st.last_tick = tnow
                            if op > 0 and math.isfinite(op):
                                st.day_open = op
                            if want_klines:
                                kr = await client.get(
                                    _relay_url(f"{base}/api/v3/klines"),
                                    params={"symbol": ex, "interval": "1m", "limit": 5})
                                kr.raise_for_status()
                                krows = kr.json()
                                if isinstance(krows, list):
                                    for row in krows:
                                        try:
                                            ts = int(float(row[0])) // 1000
                                            o, h, l, c, v = (float(row[i]) for i in (1, 2, 3, 4, 5))
                                        except (IndexError, TypeError, ValueError):
                                            continue
                                        if _valid_ohlcv(ts, o, h, l, c, v):
                                            st.push_bar(ts, c, v, o, h, l, source="binance-rest")
                            elif st.times:
                                # Keep the active partial minute candle synced to the live quote
                                bkt = int(tnow // 60) * 60
                                if st.times[-1] == bkt:
                                    st.push_bar(
                                        bkt, px, st.live_volume,
                                        st.opens[-1], max(st.highs[-1], px),
                                        min(st.lows[-1], px), source="binance-rest")
                            if hasattr(self, "_symbol_sources"):
                                self._symbol_sources[sym] = "binance-rest"
                            return True

                        res = await asyncio.gather(
                            *(_poll_one(s, ex) for s, ex in SYMBOLS.items()),
                            return_exceptions=True)
                        if any(r is True for r in res):
                            ok_any = True
                            tnow = time.time()
                            self.last_real_delivery = tnow
                            self.last_rest_delivery = tnow
                            self.note("binance-rest")
                            self._circuit_note(base, True)
                            if want_klines:
                                last_kline_at = tnow
                            streak = 0
                            break
                    except Exception as exc:  # noqa: BLE001 — try next mirror
                        self._circuit_note(base, False, str(exc))
                        self._record_real_attempt(
                            False, venue="binance-rest", url=base,
                            detail=f"{type(exc).__name__}: {str(exc)[:100]}")
                if not ok_any:
                    streak += 1
                    await asyncio.sleep(_jitter_backoff_s(streak))

    async def _binance_ws_loop(self) -> None:  # pragma: no cover - network
        # kline (tape) + aggTrade (micro telemetry: T/E clocks + trade-id
        # gaps) + depth20@100ms. Public Vision WS is tried FIRST.
        streams = "/".join(
            f"{ex.lower()}@kline_1m/{ex.lower()}@aggTrade"
            f"/{ex.lower()}@depth20@100ms"
            for ex in SYMBOLS.values())
        urls = [f"{BINANCE_WS_VISION}?streams={streams}",
                f"{BINANCE_WS}?streams={streams}"]
        import websockets

        reverse = {v.lower(): k for k, v in SYMBOLS.items()}
        url_i = 0
        ws_fail_streak = 0
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    urls[url_i], ping_interval=20, open_timeout=8.0,
                    close_timeout=5.0,
                ) as ws:
                    ws_fail_streak = 0
                    _wsf = getattr(self, "ws_fresh", None)
                    if _wsf is not None:
                        _wsf.note_connect()
                    while not self._stop.is_set():
                        raw = await asyncio.wait_for(ws.recv(), timeout=WS_WATCHDOG_S)
                        msg = json.loads(raw)
                        data = msg.get("data", msg)
                        ev = data.get("e")
                        if self.mode == "binance":
                            self.note("binance-ws")
                        # Partial-book depth20 sends "bids"/"asks" (full
                        # top-20 replacement each 100 ms); diff-depth
                        # sends "b"/"a". The old handler only accepted
                        # b/a, so the LIVE book never populated and
                        # F32-F35 read 0.000 on every live tape.
                        _bb = data.get("bids", data.get("b"))
                        _aa = data.get("asks", data.get("a"))
                        if isinstance(_bb, list) and isinstance(_aa, list):
                            # partial-book payloads carry NO "s" field —
                            # the symbol lives in the combined-stream
                            # name ("btcusdt@depth20@100ms")
                            _sym_raw = str(data.get("s") or "").lower() or \
                                str(msg.get("stream") or "").split("@")[0]
                            _bs = reverse.get(_sym_raw)
                            if _bs:
                                try:
                                    self.book.on_depth(
                                        _bs, _bb or [], _aa or [],
                                        int(data.get("E") or 0))
                                    from . import orderflow_engine as _ofe
                                    _ofe.record_depth_snapshot(
                                        _bs, _bb or [], _aa or [],
                                        src="ws_depth20")
                                except Exception as _sexc:
                                    _silence_rec("feed:1998", _sexc)
                            continue
                        if ev == "aggTrade":
                            # exchange physics: T (engine) vs E (gateway)
                            _sym = reverse.get(str(data.get("s") or "").lower())
                            if _sym:
                                try:
                                    self.micro.on_aggtrade(
                                        _sym,
                                        int(data.get("T") or 0),
                                        int(data.get("E") or 0),
                                        int(data.get("a") or 0),
                                        float(data.get("p") or 0),
                                        float(data.get("q") or 0))
                                    self.book.on_aggtrade(
                                        _sym,
                                        int(data.get("T") or 0),
                                        float(data.get("q") or 0),
                                        bool(data.get("m")))
                                    from . import orderflow_engine as _ofe
                                    _ofe.record_aggtrade(
                                        _sym,
                                        int(data.get("T") or 0),
                                        float(data.get("p") or 0),
                                        float(data.get("q") or 0),
                                        bool(data.get("m")))
                                    # data-lake bridge (engine_ws): the
                                    # E10 whale-vs-retail size ring —
                                    # real when LIVE, honest empty offline
                                    _ews.note_aggtrade(
                                        _sym, float(data.get("q") or 0))
                                except Exception as _sexc:
                                    _silence_rec("feed:2030", _sexc)
                                # Block 2: the venue's per-symbol trade id
                                # is the channel's dynamic sequence — gaps
                                # here are REAL dropped prints.
                                if _wsf is not None:
                                    _wsf.handle_message(_sym, int(data.get("a") or 0))
                            continue
                        if ev != "kline":
                            continue
                        k = data["k"]
                        ex = k["s"].lower()
                        sym = reverse.get(ex)
                        if not sym:
                            continue
                        # Block 2: per-symbol minute-seq (dynamic, not a
                        # global counter) — intra-minute updates allowed.
                        if _wsf is not None:
                            _wsf.handle_message(
                                sym, int(k["t"]) // 60000, allow_update=True)
                        price = float(k["c"])
                        if not (price > 0 and math.isfinite(price)):
                            continue
                        tnow = time.time()
                        self.last_real_delivery = tnow
                        self.last_ws_delivery = tnow
                        self._ws_ok_streak = int(getattr(self, "_ws_ok_streak", 0)) + 1
                        if not self._ingest_ok("binance-ws"):
                            continue          # D-1: foreign writer rejected
                        st = self.states[sym]
                        st.live_price = price
                        st.last_tick = tnow
                        st.live_volume = float(k["v"])
                        st.live_open = float(k["o"])
                        st.live_high = float(k["h"])
                        st.live_low = float(k["l"])
                        ts = int(k["t"]) // 1000
                        st.push_bar(
                            ts, price, float(k["v"]),
                            float(k["o"]), float(k["h"]), float(k["l"]),
                            source="binance-ws",
                        )
                        if hasattr(self, "_symbol_sources"):
                            self._symbol_sources[sym] = "binance-ws"
                        if k.get("x"):
                            _ews.note_closed_bar(
                                sym, "spot", "1m", int(k["t"]),
                                float(k["o"]), float(k["h"]), float(k["l"]),
                                float(k["c"]), float(k["v"]),
                                int(k.get("T") or 0),
                                float(k.get("q") or 0), int(k.get("n") or 0),
                                float(k.get("V") or 0), float(k.get("Q") or 0))
                        await self._emit_tick(sym, price, float(k["v"]),
                                              source="binance-ws")
            except asyncio.CancelledError:
                raise
            except Exception as exc:                        # reconnect + rotate
                self._ws_ok_streak = 0
                ws_fail_streak += 1
                log.warning("feed: ws reconnect (%s)", exc)
                _wsf = getattr(self, "ws_fresh", None)
                if _wsf is not None:
                    _wsf.note_disconnect(reason=f"{type(exc).__name__}: "
                                                f"{str(exc)[:80]}")
                self._record_failover("binance-ws", "binance-rest",
                                      f"{type(exc).__name__}: {str(exc)[:80]}")
                url_i = (url_i + 1) % len(urls) if FEED_MODE == "auto" else url_i
                await asyncio.sleep(_jitter_backoff_s(ws_fail_streak))

    async def _forceorder_loop(self) -> None:  # pragma: no cover - network
        """Public USDⓈ-M futures liquidation prints (@forceOrder) —
        telemetry only: never touches the tape or its honesty gates."""
        import websockets
        url = ("wss://fstream.binance.com/stream"
               "?streams=!forceOrder@arr")
        reverse = {v.lower(): k for k, v in SYMBOLS.items()}
        while not self._stop.is_set():
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    async for raw in ws:
                        msg = json.loads(raw)
                        data = msg.get("data", msg)
                        if data.get("e") != "forceOrder":
                            continue
                        o = data.get("o") or {}
                        sym = reverse.get(str(o.get("s") or "").lower())
                        if not sym:
                            continue
                        px = float(o.get("ap") or o.get("p") or 0)
                        qty = float(o.get("q") or 0)
                        self.micro.on_forceorder(sym, str(o.get("S") or ""),
                                                 px, qty)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("feed: forceOrder stream reconnect (%s)", exc)
                await asyncio.sleep(10.0)

    def micro_status(self, symbol: str) -> dict:
        """Clock-skew / gap / liquidation gauges for one asset — honest
        absence when the tape has no live exchange packets (sim)."""
        try:
            out = self.micro.status(symbol,
                                    self.prices().get(symbol, 0.0))
            if not out.get("agg_count") and not out.get("liq_count"):
                sim = self.mode == "sim" or not str(self.source).startswith(
                    "binance")
                out.update({
                    "available": False,
                    "reason": ("sim tape — exchange microstructure "
                               "(clock-skew, forceOrder) does not exist "
                               "in the simulator" if sim else
                               "waiting for the first live micro packet "
                               "(aggTrade / forceOrder)"),
                    "mode": self.mode,
                })
            else:
                out.update({"available": True, "reason": "",
                            "mode": self.mode})
            return out
        except Exception as exc:
            return {"available": False, "reason": f"error: {exc}",
                    "mode": self.mode}

    def book_status(self, symbol: str) -> dict:
        """Live depth physics for the systems payload (honest cold state)."""
        try:
            return self.book.status(symbol,
                                    self.prices().get(symbol, 0.0))
        except Exception as exc:
            return {"book": False, "reason": f"error: {exc}"}

    def book_view(self, symbol: str) -> dict:
        """Rings handed to FormulaContext (F32/F33/F35 read these)."""
        try:
            return self.book.view(symbol)
        except Exception:
            return {"dbi_ring": [], "dev_ring": [], "lambda_ring": [],
                    "latest": {"book": False}}

    def micro_flow(self, symbol: str) -> float | None:
        """Net forced-flow share in [-1,1] or None (no data) — feeds the
        confidence micro-band; never sets a direction on its own."""
        if not self.micro.agg_count and not self.micro.liq_count:
            return None
        return self.micro.flow(symbol)

    # ------------------------------------------- live fapi (E10 / F41)
    def trade_sizes(self, symbol: str) -> list[float]:
        """Per-trade size ring for E10 whale-vs-retail skew.

        Live WS ``aggTrade`` ring first (the real-time tape); the fapi
        REST ``aggTrades`` seed ring next (populated at boot + on poll
        when the WS micro ring is cold); ``[]`` when neither reached —
        the honest zero_reason, never a fabricated size.
        """
        try:
            live = list(self.micro._qty.get(symbol) or [])
        except (AttributeError, TypeError):
            live = []
        if len(live) >= FAPI_QTY_MIN:
            return live
        seeded = list(self._fapi_qty.get(symbol) or [])
        if len(seeded) >= FAPI_QTY_MIN:
            return seeded + live
        return []

    def funding_rates(self, symbol: str) -> list[float] | None:
        """Recent funding rates (newest last, ≤8) from the live fapi
        poll — None before the first successful poll, so callers fall
        back to the offline derivs archive (or their honest zero)."""
        ring = self._fapi_funding.get(symbol)
        if not ring:
            return None
        vals = [float(v) for v in list(ring)[-8:]]
        return vals or None

    async def _fapi_loop(self) -> None:  # pragma: no cover - network
        """Poll fapi for funding + aggTrades seeds; fail open forever."""
        while not self._stop.is_set():
            try:
                await self._fapi_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - fail open by design
                log.debug("fapi poll failed (fail open): %s", exc)
            try:
                await asyncio.wait_for(self._stop.wait(),
                                       timeout=FAPI_POLL_S)
            except TimeoutError as _sexc:
                _silence_rec("feed:2219", _sexc)

    async def _fapi_once(self) -> None:
        """One fapi pass: all-symbol premiumIndex + per-symbol funding
        history seed + aggTrades size seed. Raises only upward to the
        loop, which swallows — a partial pass keeps whatever landed."""
        rev = {v: k for k, v in SYMBOLS.items()}
        async with httpx.AsyncClient(timeout=FAPI_TIMEOUT_S) as client:
            r = await client.get(f"{FAPI_REST}/fapi/v1/premiumIndex")
            if r.status_code == 200:
                rows = r.json()
                if isinstance(rows, dict):
                    rows = [rows]
                for row in rows:
                    eng = rev.get(str(row.get("symbol") or ""))
                    if eng is None:
                        continue
                    try:
                        rate = float(row.get("lastFundingRate"))
                    except (TypeError, ValueError):
                        continue
                    if not math.isnan(rate):
                        ring = self._fapi_funding.setdefault(eng, deque())
                        ring.append(rate)
                        while len(ring) > 64:
                            ring.popleft()
                self._fapi_last_ok = time.time()
            for eng, ex in SYMBOLS.items():
                # funding history seed: F41 averages the last 8 rates
                if eng not in self._fapi_seeded:
                    fr = await client.get(
                        f"{FAPI_REST}/fapi/v1/fundingRate",
                        params={"symbol": ex, "limit": 8})
                    if fr.status_code == 200 and isinstance(fr.json(), list):
                        ring = self._fapi_funding.setdefault(eng, deque())
                        for row in reversed(fr.json()):
                            try:
                                rate = float(row.get("fundingRate"))
                            except (TypeError, ValueError):
                                continue
                            if not math.isnan(rate):
                                ring.append(rate)
                        while len(ring) > 64:
                            ring.popleft()
                # aggTrades size seed for E10 (WS ring stays authoritative)
                if len(self._fapi_qty.get(eng) or ()) < FAPI_QTY_MIN:
                    ar = await client.get(
                        f"{FAPI_REST}/fapi/v1/aggTrades",
                        params={"symbol": ex, "limit": FAPI_QTY_SEED})
                    if ar.status_code == 200 and isinstance(ar.json(), list):
                        ring = self._fapi_qty.setdefault(eng, deque())
                        for tr in ar.json():
                            try:
                                q = float(tr.get("q"))
                            except (TypeError, ValueError):
                                continue
                            if q > 0:
                                ring.append(q)
                        while len(ring) > FAPI_QTY_SEED:
                            ring.popleft()
                if eng in self._fapi_funding and eng in self._fapi_qty:
                    self._fapi_seeded.add(eng)

    # ---------------------------------------------------------- Simulator
    async def _refresh_sim_anchors(self) -> None:
        """Resolve each symbol's last-known REAL spot (Phase-1 anchor).

        Priority: the fresh public cross-venue quote (Bybit/OKX/Coinbase
        ``secondary_klines`` — reachable even when Binance is geo-blocked)
        → a real price this process already delivered → the tape's last
        real close → the historical base. Fail-open on every venue being
        down: the previous/base anchor stands, never a crash.
        """
        import asyncio as _aio
        quotes: dict[str, float] = {}
        quotes_meta: dict[str, str] = {}
        try:
            results = await _aio.gather(*(
                _aio.to_thread(secondary_klines, sym, ttl=300.0)
                for sym in SYMBOL_ORDER), return_exceptions=True)
            for sym, res in zip(SYMBOL_ORDER, results):
                if isinstance(res, dict) and res.get("ok"):
                    try:
                        q = float(res.get("close") or 0.0)
                    except (TypeError, ValueError):
                        q = 0.0
                    if q > 0 and math.isfinite(q):
                        quotes[sym] = q
                        # Block 1: anchor labels carry the venue AND the
                        # quote age — "LIVE · REST snapshot" printed even
                        # for a cached 300 s-old quote was a half-truth.
                        try:
                            age = max(0.0, time.time()
                                      - float(res.get("fetched_at") or 0))
                        except (TypeError, ValueError):
                            age = 0.0
                        quotes_meta[sym] = (
                            f"{res.get('venue') or 'venue'} REST snapshot "
                            f"{age:.0f}s ago")
        except Exception as _sexc:  # noqa: BLE001, S110 — fail-open, base/previous stands
            _silence_rec("feed:2319", _sexc)
        for sym in SYMBOL_ORDER:
            st = self.states[sym]
            tape_close = (float(st.closes[-1])
                          if st.closes and _family(st.sources[-1]) == "binance"
                          else 0.0)
            delivered = (float(st.live_price or 0.0)
                        if _family(self.source) == "binance" else 0.0)
            arch = None if (quotes.get(sym) or delivered
                            or self._sim_anchor.get(sym) or tape_close) \
                else _archive_anchor(sym)
            anchor = (quotes.get(sym) or delivered
                      or self._sim_anchor.get(sym) or tape_close
                      or (arch[0] if arch else None)
                      or SIM_BASE_PRICES[sym])
            self._sim_anchor[sym] = anchor
            prev_src = self._sim_anchor_src.get(sym)
            if quotes.get(sym):
                self._sim_anchor_src[sym] = (quotes_meta.get(sym)
                                             or "REST snapshot (age unknown)")
            elif delivered:
                self._sim_anchor_src[sym] = "last real tape (live)"
            elif self._sim_anchor.get(sym) and prev_src:
                pass                       # carried anchor keeps its own label
            elif tape_close:
                self._sim_anchor_src[sym] = "last real tape"
            elif arch:
                self._sim_anchor_src[sym] = (
                    f"ARCHIVE-ANCHORED SIM (close {arch[1]} UTC)")
            else:
                self._sim_anchor_src[sym] = "SIM · fallback (static base)"

    def _sim_clamp(self, sym: str, price: float) -> float:
        """Hard ±15 % cap vs the anchor plus a gentle pull back inside it."""
        anchor = self._sim_anchor.get(sym)
        if not anchor or not math.isfinite(price) or price <= 0:
            return price
        lo = anchor * (1.0 - SIM_ANCHOR_BAND)
        hi = anchor * (1.0 + SIM_ANCHOR_BAND)
        if price < lo:
            price = lo
        elif price > hi:
            price = hi
        return price + (anchor - price) * SIM_ANCHOR_PULL

    async def _start_sim(self) -> None:
        rng = self._sim_rng
        # Align synthetic bars to the same epoch-minute buckets as Binance.
        # Without this, the final sim bar could be :47, so Binance's :00 bar
        # was rejected as out-of-order during handover.
        now_minute = int(time.time() // 60) * 60
        start_ts = now_minute - (BACKFILL_BARS + 5) * 60
        # Phase-1 (2026-12-19): the pre-history walk used to start at
        # SIM_BASE and drift without limit — 90 days of persistent regimes
        # carried BTC to +311 % (278k on a screen where real is ~47k).
        # Resolve the real-spot anchor FIRST, then every walk (bootstrap,
        # gap-repair, 1 Hz ticks) stays inside ±SIM_ANCHOR_BAND of it.
        await self._refresh_sim_anchors()

        # regime-switching pre-history so baselines/regimes start populated
        for sym in SYMBOL_ORDER:
            st = self.states[sym]
            anchor = self._sim_anchor.get(sym) or SIM_BASE_PRICES[sym]
            price = anchor * (1.0 + rng.gauss(0, 0.01))
            base_vol = SIM_BASE_VOL_MIN[sym]
            drift = 0.0
            regime_left = 0
            vol_mult = 1.0
            for i in range(BACKFILL_BARS + 5):
                if regime_left <= 0:
                    regime_left = rng.randint(30, 240)
                    vol_mult = rng.choice([0.7, 1.0, 1.6, 2.4])
                    # directional drift regimes so trending windows occur and
                    # the confidence floor is organically reachable
                    drift = rng.choice([-0.00045, -0.0002, 0.0, 0.0002, 0.00045])
                regime_left -= 1
                prev = price
                ret = rng.gauss(drift, base_vol * vol_mult)
                # SOL is high-beta: give it a mild trend-persistence term
                # rather than the gold peg's pull-to-anchor (PAXG removed
                # 2026-11-27). This only shapes the SIMULATION so simulated
                # windows resemble SOL's tape; it is not a claim about SOL.
                if sym == "SOL":
                    ret = ret + 0.03 * math.tanh(ret * 40.0)
                price *= math.exp(ret)
                price = self._sim_clamp(sym, price)   # ±15 % vs real spot
                volume = SIM_PER_MIN_VOL[sym] * rng.lognormvariate(0, 0.5) * vol_mult
                # candle OHLC: open at previous close, wick proportional to vol
                wick = abs(rng.gauss(0, 1.0)) * base_vol * (0.6 + 0.5 * vol_mult)
                o = prev
                h = max(o, price) * (1.0 + wick)
                l = min(o, price) * (1.0 - wick)
                ts = start_ts + i * 60
                # never overwrite bars a real feed already wrote (D-1);
                # Block 1 latch: sim bars are legal ONLY on a sim-owned tape
                if (self.mode == "sim"
                        and not (st.times and ts <= st.times[-1])):
                    st.push_bar(ts, price, volume, o, h, l, source="sim")
            st.live_price = price
            st.last_tick = time.time()
            st.live_open = st.opens[-1]
            st.live_high = st.highs[-1]
            st.live_low = st.lows[-1]
            self._sim_price[sym] = price
            # day_open for percent display: bar from ~24h ago if available.
            # Phase-1 fix: closes[0] is the OLDEST bootstrap bar (90 days
            # back), which printed +311 % "today" moves on screen.
            st.day_open = (st.closes[-1440] if len(st.closes) >= 1440
                           else (st.closes[0] if st.closes else price))
            # live-regime seed: the tick loop CONTINUES these regimes (the old
            # driftless loop flattened every trend right after backfill, which
            # collapsed CCI/confidence to ~0 forever)
            self._sim_regime[sym] = {
                "drift": drift,
                # MINUTES — the live 1 Hz loop decrements this by 1/60 per
                # second, so a 30–240 minute regime survives the handover
                "left": rng.randint(*SIM_REGIME_MIN),
                "vol_mult": vol_mult,
            }

        self.ready.set()
        t = asyncio.create_task(self._sim_tick_loop())
        self._sim_tasks.append(t)
        self._tasks.append(t)

    # -- simulator gap repair ------------------------------------------
    async def _sim_backfill(self, first_min: int, last_min: int) -> int:
        """Synthesise the minutes the simulator *missed while it was asleep*.

        A suspended host (VM freeze, laptop lid, Codespace pause) stops the
        1-minute sim rolls; on resume the tape has a hole and the honest
        `continuous_24h` check reports e.g. 642/1440 bars with one 799-minute
        gap — which reads as "the engine was offline for hours". The
        simulator is synthetic by definition, so it fast-forwards the same
        regime-switching process across the hole instead of leaving it.
        Every bar is still written with ``source="sim"``, and the refill is
        recorded in ``stats()["sim_refill"]`` so nothing claims to be real
        tape. At most 3 days are replayed; older holes stay visible.
        """
        total = last_min - first_min + 1
        if total <= 0:
            return 0
        cap = 1440 * 3
        skipped = 0
        if total > cap:
            skipped = total - cap
            first_min = last_min - cap + 1
            total = cap
        rng = self._sim_rng
        per_min = dict(SIM_PER_MIN_VOL)
        for m in range(first_min, last_min + 1):
            if (m - first_min) % 240 == 0:
                await asyncio.sleep(0)      # never hog the loop while repairing
            for sym in SYMBOL_ORDER:
                # Block 1 single-writer latch (the sleep(0) above can let a
                # handover flip mode mid-repair).
                if self.mode != "sim":
                    return total
                st = self.states[sym]
                reg = self._sim_regime.setdefault(
                    sym, {"drift": 0.0, "left": float(SIM_REGIME_MIN[0]),
                          "vol_mult": 1.0})
                reg["left"] -= 1.0
                if reg["left"] <= 0:
                    reg["left"] = rng.randint(*SIM_REGIME_MIN)
                    reg["drift"] = rng.choice(SIM_DRIFT_CHOICES)
                    if sym == "SOL":
                        reg["drift"] *= 1.6      # high beta amplifies drift
                    reg["vol_mult"] = rng.choice([0.7, 1.0, 1.6, 2.4])
                price = self._sim_price[sym]
                swing = SIM_BASE_VOL_MIN[sym] * reg["vol_mult"]
                close = self._sim_clamp(
                    sym, price * math.exp(rng.gauss(reg["drift"], swing)))
                wick = abs(close - price) * 0.5 + price * swing * 0.8
                high = max(price, close) + wick * abs(rng.gauss(0.0, 1.0)) * 0.5
                low = min(price, close) - wick * abs(rng.gauss(0.0, 1.0)) * 0.5
                self._sim_price[sym] = close
                st.live_price = close
                st.push_bar(m * 60, close,
                            per_min[sym] * rng.lognormvariate(0, 0.3),
                            price, high, low, source="sim")
                st.live_open = close
                st.live_high = close
                st.live_low = close
                st.live_volume = 0.0
        self.sim_refill = {"minutes": total, "skipped_minutes": skipped,
                           "from": first_min * 60, "to": last_min * 60,
                           "at": time.time()}
        log.warning("sim tape: clock jumped — synthesised %s minute bars "
                    "(skipped %s older ones); all bars source=sim",
                    total, skipped)
        return total

    async def _sim_tick_loop(self) -> None:
        rng = self._sim_rng
        per_sec_vol = {s: SIM_PER_MIN_VOL[s] / 60.0 for s in SYMBOL_ORDER}
        last_minute = int(time.time() // 60)
        # seed live candle fields from each symbol's last state
        for sym in SYMBOL_ORDER:
            st = self.states[sym]
            st.live_open = st.live_price or (st.closes[-1] if st.closes else 0.0)
            st.live_high = st.live_open
            st.live_low = st.live_open
        while not self._stop.is_set():
            await asyncio.sleep(1.0)
            if self.mode != "sim":
                continue               # real family owns the tape now (D-1)
            now = time.time()
            minute = int(now // 60)
            if minute - last_minute > 1:
                # the host slept/suspended: repair the hole in the sim tape
                # before rolling the current minute (never in real mode)
                try:
                    await self._sim_backfill(last_minute + 1, minute - 1)
                except Exception:
                    log.exception("sim tape gap repair failed")
            rolled = minute != last_minute
            for sym in SYMBOL_ORDER:
                # Block 1 single-writer latch: `_emit_tick` awaits, so a
                # SIM→LIVE handover can flip `mode` mid-loop — re-check per
                # symbol and STOP the instant the real family owns the tape
                # (no await between this check and the pushes below).
                if self.mode != "sim":
                    break
                st = self.states[sym]
                price = self._sim_price[sym]
                # ONE SECOND of a process calibrated per MINUTE:
                #   drift_1s = drift_min / 60
                #   sigma_1s = sigma_min / sqrt(60)
                # (regimes below are stored in MINUTES and converted here)
                sigma_1s = SIM_BASE_VOL_MIN[sym] / math.sqrt(60.0)
                reg = self._sim_regime[sym]
                reg["left"] -= 1.0 / 60.0         # seconds -> regime minutes
                if reg["left"] <= 0:
                    reg["left"] = rng.randint(*SIM_REGIME_MIN)
                    reg["drift"] = rng.choice(SIM_DRIFT_CHOICES)
                    if sym == "SOL":
                        reg["drift"] *= 1.6       # high beta amplifies drift
                    reg["vol_mult"] = rng.choice([0.7, 1.0, 1.6, 2.4])
                price *= math.exp(rng.gauss(reg["drift"] / 60.0,
                                            sigma_1s * reg["vol_mult"]))
                # (no peg pull: PAXG was the only pegged asset — Phase-1
                # instead caps every tick ±15 % around the real-spot anchor)
                price = self._sim_clamp(sym, price)
                self._sim_price[sym] = price
                st.live_price = price
                st.last_tick = time.time()
                vol = per_sec_vol[sym] * rng.lognormvariate(0, 0.6)
                if rolled:
                    # close out the minute that just ended with its OHLC
                    st.push_bar(
                        last_minute * 60, price, st.live_volume,
                        st.live_open or price,
                        max(st.live_high or price, price),
                        min(st.live_low or price, price),
                        source="sim",
                    )
                    # roll the display baseline with the tape (24h ago)
                    if len(st.closes) >= 1440:
                        st.day_open = st.closes[-1440]
                    st.live_volume = 0.0
                    st.live_open = price
                    st.live_high = price
                    st.live_low = price
                else:
                    st.live_volume += vol
                    st.live_high = max(st.live_high or price, price)
                    st.live_low = min(st.live_low or price, price) if st.live_low else price
                # the partial minute lives ON the tape, continuously —
                # same semantics as the Binance kline handler (the sim
                # used to hide it until the roll, so every consumer of
                # closes[-1] lagged the live price by up to a minute)
                st.push_bar(
                    minute * 60, price, st.live_volume,
                    st.live_open or price, st.live_high or price,
                    st.live_low or price, source="sim",
                )
                await self._emit_tick(sym, price, vol, source="sim")
            last_minute = minute

    async def _emit_tick(self, symbol: str, price: float, volume: float,
                         *, source: str = "") -> None:
        if volume <= 0:
            self.quote_prints += 1      # D-7: quote print, excluded from vol stats
        # Block 1: callers pass the TRUE delivery source. Deriving it from
        # `self.mode` (the old heuristic) mislabelled real ticks as "sim"
        # during the adoption race and inflated `switches`.
        self.note(source or ("binance-ws" if self.mode == "binance"
                             else "sim"))
        if self.on_tick is not None:
            try:
                result = self.on_tick(symbol, price, volume)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                log.exception("feed: tick callback failed")


# ═══════════════════ Part 2: independent second-exchange basis ═══════
# The Price Action panel's SOURCE Δ must be a REAL cross-exchange
# delta (primary Binance OHLCV vs an independent venue's public
# klines) — never a same-origin self-compare that always prints 0.
# Every path FAILS OPEN: an unreachable venue returns None and the
# caller reports "SINGLE-SOURCE (OFFLINE)".

SECONDARY_TIMEOUT_S = 1.5     # fail-open fast; the panel never waits
SECONDARY_TTL_S = 90.0        # per-symbol cross-quote cache
_SECONDARY_CACHE: dict[str, dict] = {}

# venue label -> (template URL, row parser). Parsers take the decoded
# JSON payload and return the newest close (float) or None.
_SECONDARY_VENUES: tuple[tuple[str, str, object], ...] = (
    ("bybit",
     "https://api.bybit.com/v5/market/kline?category=linear"
     "&symbol={sym}USDT&interval=1&limit=60",
     lambda d: float(d["result"]["list"][0][4])
     if d.get("result", {}).get("list") else None),
    ("okx",
     "https://www.okx.com/api/v5/market/candles?instId={sym}-USDT"
     "&bar=1m&limit=60",
     lambda d: float(d["data"][0][4]) if d.get("data") else None),
    ("coinbase",
     "https://api.exchange.coinbase.com/products/{sym}-USD"
     "/candles?granularity=60",
     lambda d: max((float(r[4]) for r in d if isinstance(r, list)
                    and len(r) >= 5 and float(r[4]) > 0),
                   default=None) if isinstance(d, list) else None),
)


def _default_opener(url: str, timeout: float):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "p11/1.0"})
    return urllib.request.urlopen(req, timeout=timeout)


def secondary_klines(symbol: str, *, opener=None, ttl: float = SECONDARY_TTL_S,
                     venues=None) -> dict | None:
    """Newest klines from an INDEPENDENT venue (Bybit → OKX → Coinbase).

    Returns ``{"venue", "close", "rows", "fetched_at"}`` or None when
    every venue is unreachable (sandbox allowlist / offline replay).
    ``opener(url, timeout) -> response-with-.read()`` is injectable so
    tests never touch the network.
    """
    sym = str(symbol or "").upper()
    if not sym:
        return None
    now = time.time()
    hit = _SECONDARY_CACHE.get(sym)
    if hit and now - float(hit.get("fetched_at") or 0) < ttl:
        return hit
    opener = opener or _default_opener
    for venue, tmpl, parse in (venues or _SECONDARY_VENUES):
        try:
            url = tmpl.format(sym=sym)
            resp = opener(url, SECONDARY_TIMEOUT_S)
            raw = resp.read() if hasattr(resp, "read") else resp
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8", "replace")
            data = json.loads(raw)
            close = float(parse(data) or 0.0)
            if close <= 0:
                continue
            out = {"venue": venue, "close": close, "ok": True,
                   "fetched_at": now}
            _SECONDARY_CACHE[sym] = out
            return out
        except Exception:  # noqa: BLE001 — every venue fails open
            continue
    _SECONDARY_CACHE.pop(sym, None)
    return None


def secondary_basis(symbol: str, *, opener=None,
                    ttl: float = SECONDARY_TTL_S) -> dict | None:
    """Cross-exchange price basis for SOURCE Δ (Part 2 mandate)."""
    return secondary_klines(symbol, opener=opener, ttl=ttl)


# ═══════ Phase-1 fallback venues (2026-12-19) ═══════════════════════════
# Public REST adapters for the non-Binance ladder rungs. Parsers are
# pure (documented payload shapes, no I/O) so tests can pin them without
# a network; URLs build each venue's documented public endpoints.

def _okx_symbol(ex: str) -> str:          # BTCUSDT -> BTC-USDT
    return f"{ex[:-4]}-{ex[-4:]}" if len(ex) > 4 else ex


def _coinbase_symbol(ex: str) -> str:     # BTCUSDT -> BTC-USD
    return f"{ex[:-4]}-USD" if len(ex) > 4 else ex


def _iso_utc(ms: int) -> str:             # epoch ms -> ISO8601 UTC
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000.0))


def parse_bybit_klines(doc) -> list[tuple]:
    """Bybit v5 kline rows: newest-first [ts_ms, o, h, l, c, vol, turnover]."""
    out: list[tuple] = []
    for row in ((doc or {}).get("result") or {}).get("list") or []:
        try:
            stamp = int(row[0]) // 60000 * 60
            o, h, l, c, v = (float(row[1]), float(row[2]), float(row[3]),
                             float(row[4]), float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, o, h, l, c, v))
    return out


def parse_okx_klines(doc) -> list[tuple]:
    """OKX candles: newest-first [ts_ms, o, h, l, c, vol, ...]."""
    out: list[tuple] = []
    for row in (doc or {}).get("data") or []:
        try:
            stamp = int(row[0]) // 60000 * 60
            o, h, l, c, v = (float(row[1]), float(row[2]), float(row[3]),
                             float(row[4]), float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, o, h, l, c, v))
    return out


def parse_coinbase_klines(doc) -> list[tuple]:
    """Exchange candles: [time_s, low, high, open, close, volume]."""
    out: list[tuple] = []
    for row in doc if isinstance(doc, list) else []:
        try:
            stamp = int(row[0]) // 60 * 60
            low, high, op, close, vol = (float(row[1]), float(row[2]),
                                         float(row[3]), float(row[4]),
                                         float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_bybit_ticker(doc) -> dict:
    rows = ((doc or {}).get("result") or {}).get("list") or []
    row = rows[0] if rows else {}
    try:
        last = float(row.get("lastPrice") or 0)
    except (TypeError, ValueError):
        last = 0.0
    try:
        op = float(row.get("openPrice24h") or 0)
    except (TypeError, ValueError):
        op = 0.0
    if op <= 0 and last > 0:               # derive from the percent field
        try:
            op = last / (1.0 + float(row.get("price24hPcnt") or 0.0))
        except (TypeError, ValueError, ZeroDivisionError):
            op = 0.0
    return {"last": last, "open": op}


def parse_okx_ticker(doc) -> dict:
    rows = (doc or {}).get("data") or []
    row = rows[0] if rows else {}
    try:
        last = float(row.get("last") or 0)
    except (TypeError, ValueError):
        last = 0.0
    try:
        op = float(row.get("open24h") or 0)
    except (TypeError, ValueError):
        op = 0.0
    return {"last": last, "open": op}


def parse_coinbase_stats(doc) -> dict:
    doc = doc or {}
    try:
        last = float(doc.get("last") or 0)
    except (TypeError, ValueError):
        last = 0.0
    try:
        op = float(doc.get("open") or 0)
    except (TypeError, ValueError):
        op = 0.0
    return {"last": last, "open": op}


def parse_kraken_klines(doc) -> list[tuple]:
    """Kraken /0/public/OHLC: ``[time_s, o, h, l, c, vwap, vol, count]``.

    Verified against docs.kraken.com: strings for prices, time in seconds,
    ascending. The LAST entry is always the still-forming candle, so it is
    dropped — only completed minutes are emitted.
    """
    if not isinstance(doc, dict) or doc.get("error"):
        return []
    res = doc.get("result") or {}
    rows = next((v for k, v in res.items()
                 if k != "last" and isinstance(v, list)), [])
    out: list[tuple] = []
    for row in rows[:-1]:
        try:
            stamp = int(float(row[0])) // 60 * 60
            op, high, low, close, vol = (float(row[1]), float(row[2]),
                                         float(row[3]), float(row[4]),
                                         float(row[6]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_coinbase_adv_klines(doc) -> list[tuple]:
    """Coinbase Advanced Trade public candles (api.coinbase.com/api/v3/brokerage
    /market/products/{id}/candles): ``{"candles":[{"start","low","high","open",
    "close","volume"}]}``. Fields are read BY NAME (the API returns objects, not
    positional arrays); strings; ``start`` in seconds; newest first (re-sorted by
    the caller). At most 350 buckets per call."""
    rows = (doc or {}).get("candles") if isinstance(doc, dict) else None
    out: list[tuple] = []
    for row in rows if isinstance(rows, list) else []:
        try:
            stamp = int(float(row["start"])) // 60 * 60
            low, high = float(row["low"]), float(row["high"])
            op, close = float(row["open"]), float(row["close"])
            vol = float(row["volume"])
        except (KeyError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_kucoin_klines(doc) -> list[tuple]:
    """KuCoin /api/v1/market/candles: ``[time_s, open, CLOSE, high, low,
    volume, turnover]`` — close precedes high/low (docs.kucoin.com), strings,
    time in seconds, newest first. Re-sorted by the caller."""
    if not isinstance(doc, dict) or doc.get("code") != "200000":
        return []
    out: list[tuple] = []
    for row in doc.get("data") or []:
        try:
            stamp = int(float(row[0])) // 60 * 60
            op, close, high, low, vol = (float(row[1]), float(row[2]),
                                         float(row[3]), float(row[4]),
                                         float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_kraken_ticker(doc) -> dict:
    """Kraken /0/public/Ticker: ``c[0]`` is the last trade. Kraken's ``o``
    is the UTC-day open, not a 24h open, so ``open`` stays 0 (absent)."""
    res = (doc or {}).get("result") or {}
    row = next(iter(res.values()), {}) if isinstance(res, dict) else {}
    try:
        last = float((row.get("c") or [0])[0])
    except (TypeError, ValueError, IndexError):
        last = 0.0
    return {"last": last, "open": 0.0}


def parse_kucoin_stats(doc) -> dict:
    """KuCoin /api/v1/market/stats: ``last`` and ``changePrice`` (24h change
    amount). 24h open is derived as last − changePrice."""
    data = (doc or {}).get("data") or {}
    try:
        last = float(data.get("last") or 0)
        chg = float(data.get("changePrice") or 0)
    except (TypeError, ValueError):
        return {"last": 0.0, "open": 0.0}
    return {"last": last, "open": (last - chg) if last > 0 else 0.0}


_ARCHIVE_DIR = Path(__file__).resolve().parent.parent / "backtest" / "cache"
_ARCHIVE_CACHE: dict[str, tuple | None] = {}


def _archive_anchor(sym: str) -> tuple[float, str] | None:
    """Last 1h close of the hydrated archive, as (price, 'YYYY-MM-DD HH:MM').

    Source: the git-ignored ``backtest/cache/{SYM}_1h.csv`` written by the
    hydrate step from data.binance.vision. It is stale by design and is only
    ever used to seed the SIM band — always labelled ARCHIVE-ANCHORED SIM.
    """
    if sym in _ARCHIVE_CACHE:
        return _ARCHIVE_CACHE[sym]
    out = None
    try:
        last = ""
        with open(_ARCHIVE_DIR / f"{sym}_1h.csv", encoding="utf-8") as fh:
            for line in fh:
                if line[:1].isdigit():
                    last = line
        parts = last.strip().split(",")
        close = float(parts[4])
        if close > 0 and math.isfinite(close):
            ts = time.strftime("%Y-%m-%d %H:%M",
                               time.gmtime(int(float(parts[0]))))
            out = (close, ts)
    except (OSError, IndexError, ValueError):
        out = None
    _ARCHIVE_CACHE[sym] = out
    return out


def _venue_symbol(provider: str, ex: str) -> str | None:
    """Binance-style symbol -> the venue's own symbol, or None if unlisted."""
    if provider == "kraken":
        return KRAKEN_PAIR.get(ex)
    if provider == "kucoin":
        return f"{ex[:-4]}-USDT" if len(ex) > 4 else None
    if provider == "coinbase-adv":
        return _coinbase_symbol(ex)
    return ex


# provider -> (url template, parser, window minutes per single request)
_PROVIDER_KLINE: dict[str, tuple] = {
    "coinbase-adv": (("https://api.coinbase.com/api/v3/brokerage/market/products/"
                      "{ex}/candles?granularity=ONE_MINUTE&start={w0s}&end={w1s}"),
                     parse_coinbase_adv_klines, 350),
    "kraken": ("https://api.kraken.com/0/public/OHLC?pair={ex}&interval=1",
               parse_kraken_klines, 720),
    "kucoin": (("https://api.kucoin.com/api/v1/market/candles?type=1min"
                "&symbol={ex}&startAt={w0s}&endAt={w1s}"),
               parse_kucoin_klines, 1500),
    "bybit": (("https://api.bybit.com/v5/market/kline?category=linear"
               "&symbol={ex}&interval=1&limit=1000&end={w1}"),
              parse_bybit_klines, 1000),
    "okx": (("https://www.okx.com/api/v5/market/candles?instId={ex}"
             "&bar=1m&limit=300&after={w1}"),
            parse_okx_klines, 300),
    "coinbase": (("https://api.exchange.coinbase.com/products/{ex}/candles"
                  "?granularity=60&start={w0iso}&end={w1iso}"),
                 parse_coinbase_klines, 300),
}

_PROVIDER_TICKER = {"bybit": parse_bybit_ticker,
                    "okx": parse_okx_ticker,
                    "coinbase": parse_coinbase_stats,
                    "coinbase-adv": parse_coinbase_stats,
                    "kraken": parse_kraken_ticker,
                    "kucoin": parse_kucoin_stats}


def _provider_kline_url(provider: str, path_fmt: str, ex: str,
                        w0_ms: int, w1_ms: int) -> str:
    venue_ex = _venue_symbol(provider, ex) or ex
    if provider == "okx":
        venue_ex = _okx_symbol(ex)
    elif provider in ("coinbase", "coinbase-adv"):
        venue_ex = _coinbase_symbol(ex)
    return path_fmt.format(ex=venue_ex, w0=w0_ms, w1=w1_ms,
                           w0s=w0_ms // 1000, w1s=w1_ms // 1000,
                           w0iso=_iso_utc(w0_ms), w1iso=_iso_utc(w1_ms))


def _provider_ticker_url(provider: str, ex: str) -> str:
    if provider == "bybit":
        return ("https://api.bybit.com/v5/market/tickers"
                f"?category=linear&symbol={ex}")
    if provider == "okx":
        return f"https://www.okx.com/api/v5/market/ticker?instId={_okx_symbol(ex)}"
    if provider == "kraken":
        return f"https://api.kraken.com/0/public/Ticker?pair={_venue_symbol(provider, ex)}"
    if provider == "kucoin":
        return ("https://api.kucoin.com/api/v1/market/stats?symbol="
                f"{_venue_symbol(provider, ex)}")
    return (f"https://api.exchange.coinbase.com/products/"
            f"{_coinbase_symbol(ex)}/stats")
