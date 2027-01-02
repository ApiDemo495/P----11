"""Per-symbol bar ring buffer and OHLCV validation (extracted from app/feed.py)."""
from __future__ import annotations

import math
from functools import lru_cache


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
