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

import asyncio
import json
import logging
import math
import random
import time

import httpx

from .config import (
    BACKFILL_BARS,
    BINANCE_REST,
    BINANCE_WS,
    FEED_MODE,
    SYMBOLS,
    SYMBOL_ORDER,
)

log = logging.getLogger("feed")

# D-3: Binance refuses some Codespaces regions -> data-stream.binance.vision
# mirrors (same API shape) are the documented rotation target.
BINANCE_REST_VISION = "https://data-stream.binance.vision"
BINANCE_WS_VISION = "wss://data-stream.binance.vision"
# §0.1: a real feed gets a grace period before the simulator may start
# (advice: 2–3 min at 22–247 min horizons), and the simulator is cancelled
# the instant a real feed is healthy again (D-1).
FEED_GRACE_S = 120.0
REAL_STALE_S = 120.0          # binance silent this long -> demote to sim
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


def _family(source: str) -> str:
    """Return a verified writer family; unknown lookalikes fail closed."""
    name = str(source or "").lower()
    if name in {"binance", "binance-rest", "binance-ws"}:
        return "binance"
    if name == "sim":
        return "sim"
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
    __slots__ = (
        "symbol", "times", "closes", "volumes",
        "opens", "highs", "lows", "sources",
        # TAKER FLOW (2026-12-04): Binance kline row[9] is the taker-buy
        # base volume — the signed aggressor split. The feed used to keep
        # columns 1-5 and THROW THAT AWAY, which left every order-flow
        # formula (F24 OFI, F32 price-impact, HF1/HF4/HF6) reading a
        # reconstruction from candles. It is kept now, 0.0 where the
        # source does not carry it (the sim, and any non-Binance mirror),
        # with `taker_source` naming which.
        "taker_buy", "taker_src",
        # QUOTE VOLUME + TRADE COUNT (2026-12-04): Binance kline row[7] is
        # quote volume and row[8] is the trade count. The direction model's
        # three live-only features (ofi, trade_sz, illiq) are defined in
        # quote units and per-trade terms, so without these columns they can
        # only ever read "absent" — which is exactly what happened before
        # this was threaded through. Kept per bar, 0.0 where the source does
        # not carry them, with `qvol_src` naming which.
        "quote_vol", "trade_n", "qvol_src",
        "live_price", "live_volume", "live_open", "live_high", "live_low",
        "day_open", "last_tick",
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
        self.taker_buy: list[float] = []   # taker-buy base volume per bar
        self.taker_src: list[str] = []     # "binance" | "absent" per bar
        self.quote_vol: list[float] = []   # quote volume per bar (row[7])
        self.trade_n: list[float] = []     # trade count per bar (row[8])
        self.qvol_src: list[str] = []      # "binance" | "absent" per bar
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
        taker_buy: float | None = None,
        quote_vol: float | None = None,
        trade_n: float | None = None,
    ) -> None:
        # TAKER FLOW: None means "this source does not carry the split"
        # (the sim), which is recorded as absent rather than as 0.0 —
        # a zero aggressor volume would read as a perfectly balanced
        # tape and is a different claim.
        _tb = float(taker_buy) if taker_buy is not None else 0.0
        _tbs = "binance" if taker_buy is not None else "absent"
        if not math.isfinite(_tb) or _tb < 0 or _tb > float(volume or 0.0) + 1e-9:
            _tb, _tbs = 0.0, "absent"
        # QUOTE VOLUME / TRADE COUNT: same absent-vs-zero discipline as the
        # taker split. A quote volume must at least cover the bar's own
        # base volume at its own low (otherwise it is not a quote volume —
        # the sim cannot fabricate one); anything else is recorded absent
        # rather than trusted.
        _qv, _qn, _qvs = 0.0, 0.0, "absent"
        try:
            if quote_vol is not None:
                _q = float(quote_vol)
                _floor = float(volume or 0.0) * float(low or 0.0)
                if (math.isfinite(_q) and _q >= 0.0
                        and _q + 1e-9 >= _floor):
                    _qv, _qvs = _q, "binance"
            if trade_n is not None:
                _c = float(trade_n)
                if math.isfinite(_c) and _c >= 0.0:
                    _qn = _c
        except (TypeError, ValueError):
            _qv, _qn, _qvs = 0.0, 0.0, "absent"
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
            self.taker_buy[-1] = _tb
            self.taker_src[-1] = _tbs
            self.quote_vol[-1] = _qv
            self.trade_n[-1] = _qn
            self.qvol_src[-1] = _qvs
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
            self.taker_buy.append(_tb)
            self.taker_src.append(_tbs)
            self.quote_vol.append(_qv)
            self.trade_n.append(_qn)
            self.qvol_src.append(_qvs)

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
        self.taker_buy = [self.taker_buy[i] for i in keep][:len(self.times)]
        self.taker_src = [self.taker_src[i] for i in keep][:len(self.times)]
        self.quote_vol = [self.quote_vol[i] for i in keep][:len(self.times)]
        self.trade_n = [self.trade_n[i] for i in keep][:len(self.times)]
        self.qvol_src = [self.qvol_src[i] for i in keep][:len(self.times)]
        return dropped

    def indices_for_family(self, family: str) -> list[int]:
        """Indices with explicit provenance; missing/unknown tags fail closed."""
        if family not in ("binance", "sim"):
            return []
        return [i for i, source in enumerate(self.sources[:len(self.times)])
                if _family(source) == family]

    def replace_history(
        self,
        bars: list[tuple],
        taker: list[float] | None = None,
        quote_vol: list[float] | None = None,
        trade_n: list[float] | None = None,
    ) -> None:
        """Atomically replace the tape with a sorted, deduplicated OHLC set.

        Used when REST backfill arrives after a simulator has already built a
        newer tape. `push_bar` is intentionally append/last-bucket oriented and
        must not be used to insert an old backfill behind that tape.

        ``taker`` — optional per-bar taker-buy base volume aligned with
        ``bars`` (Binance kline row[9]). A bar without a value is recorded
        ``absent``, never as 0.0.

        ``quote_vol`` / ``trade_n`` — optional per-bar quote volume and
        trade count (rows[7] and [8]). Same absent-vs-zero discipline: the
        direction model's live-only features read quote units and
        per-trade terms, so a source that cannot supply them must say so
        rather than pass zeros.
        """
        by_time: dict[int, tuple] = {}
        duplicate_times: set[int] = set()
        for i, row in enumerate(bars):
            # Accepted shapes, SOURCE ALWAYS LAST (the stable contract
            # existing callers/tests read):
            #   7: ts,o,h,l,c,v,source                     (legacy)
            #   8: ts,o,h,l,c,v,taker,source
            #  10: ts,o,h,l,c,v,taker,qvol,trade_n,source  (REST backfill)
            _qv = _qn = None
            if len(row) >= 10:
                (ts, open_, high, low, close, volume,
                 tb, _qv, _qn, source) = row[:10]
            elif len(row) >= 8:
                ts, open_, high, low, close, volume, tb, source = row[:8]
            else:
                ts, open_, high, low, close, volume, source = row[:7]
                tb = None
            if not _valid_ohlcv(ts, open_, high, low, close, volume):
                continue
            stamp = int(float(ts))
            if stamp in by_time:
                duplicate_times.add(stamp)
                continue
            if tb is None and taker is not None and i < len(taker):
                tb = taker[i]
            _ok = (tb is not None and math.isfinite(float(tb))
                   and 0.0 <= float(tb) <= float(volume) + 1e-9)
            _q = (_qv if _qv is not None
                  else (quote_vol[i] if quote_vol is not None
                        and i < len(quote_vol) else None))
            _k = (_qn if _qn is not None
                  else (trade_n[i] if trade_n is not None
                        and i < len(trade_n) else None))
            _qok = bool(_q is not None and math.isfinite(float(_q))
                        and float(_q) >= 0.0)
            _kok = bool(_k is not None and math.isfinite(float(_k))
                        and float(_k) >= 0.0)
            by_time[stamp] = (float(open_), float(high), float(low),
                              float(close), float(volume), str(source),
                              float(tb) if _ok else 0.0,
                              "binance" if _ok else "absent",
                              float(_q) if _qok else 0.0,
                              "binance" if _qok else "absent",
                              float(_k) if _kok else 0.0)
        ordered = sorted((ts, bar) for ts, bar in by_time.items()
                         if ts not in duplicate_times)
        self.times = [ts for ts, _ in ordered]
        self.opens = [bar[0] for _, bar in ordered]
        self.highs = [bar[1] for _, bar in ordered]
        self.lows = [bar[2] for _, bar in ordered]
        self.closes = [bar[3] for _, bar in ordered]
        self.volumes = [bar[4] for _, bar in ordered]
        self.sources = [bar[5] for _, bar in ordered]
        self.taker_buy = [bar[6] for _, bar in ordered]
        self.taker_src = [bar[7] for _, bar in ordered]
        self.quote_vol = [bar[8] for _, bar in ordered]
        self.qvol_src = [bar[9] for _, bar in ordered]
        self.trade_n = [bar[10] for _, bar in ordered]

    def aligned(self) -> dict[int, tuple[float, float]]:
        return dict(zip(self.times, zip(self.closes, self.volumes)))

    def taker_flow(self, window: int = 40) -> dict:
        """The measured aggressor split over the last ``window`` bars.

        This is the quantity every order-flow formula used to reconstruct
        from candles because the feed threw the kline's taker column away.
        Reported as a bounded imbalance in [-1, 1] plus the raw totals and
        an explicit ``source``: ``binance`` when the split was READ from
        the exchange, ``absent`` when the venue does not publish it (the
        simulator) — in which case the imbalance is None, never 0.0,
        because "balanced" and "unmeasured" are different claims.
        """
        w = max(1, int(window))
        seg = self.taker_src[-w:]
        n_read = sum(1 for s in seg if s == "binance")
        if not seg or n_read < max(5, w // 3):
            # imbalance is None — never 0.0: "balanced" and "unmeasured"
            # are different claims and the panels must be able to say so
            return {"available": False, "source": "absent",
                    "imbalance": None, "window": len(seg),
                    "read_bars": n_read,
                    "why": (f"only {n_read}/{len(seg)} recent bars carry a "
                            "taker-buy split (venue does not publish it)")}
        buys = sum(self.taker_buy[-len(seg):])
        vols = sum(self.volumes[-len(seg):])
        sells = vols - buys
        tot = buys + sells
        return {
            "available": True, "source": "binance",
            "window": len(seg), "read_bars": n_read,
            "taker_buy": round(buys, 8), "taker_sell": round(sells, 8),
            "imbalance": round((buys - sells) / tot, 6) if tot > 0 else None,
            "rule": ("(taker_buy - taker_sell) / total volume, read from "
                     "the kline's taker column — not reconstructed"),
        }


class MarketFeed:
    def __init__(self) -> None:
        # honesty counters (advice D: never a bare "online")
        self.source = "boot"
        self.last_delivery = 0.0
        self.updates = 0
        self.rejected = 0
        self.quote_prints = 0            # volume<=0 prints (excluded from vol stats)
        self.last_real_delivery = 0.0    # last binance-path write (adopt/demote)
        # why the tape is simulated — recorded, never guessed
        self._real_error: str = ""
        self._real_attempts: int = 0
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
        # exchange-server physics telemetry (Chrono-Sieve-inspired gauges)
        from .micro import MicroPhysics
        from .book import DepthBook
        self.micro = MicroPhysics()
        self.book = DepthBook()                    # live top-20 L2 book
        self._fo_task: asyncio.Task | None = None   # forceOrder listener

    # ------------------------------------------------------------------ API
    def state(self, symbol: str) -> SymbolState:
        return self.states[symbol]

    def note(self, source: str) -> None:
        """Single-writer honesty: record which source is delivering NOW."""
        now = time.time()
        if source != self.source:
            if self.source not in ("boot",):
                self.switches += 1
            self.source = source
        self.last_delivery = now
        self.updates += 1
        self._tick_times.append(now)
        del self._tick_times[:-2000]     # depth@100ms alone is ~40 msg/s

    COVERAGE_TTL_S = 2.0

    def history_coverage(self, now: float | None = None) -> dict[str, dict]:
        """Measure active-family closed 1m candles; never infer missing bars.

        Memoised for 2 s: the scan walks every stored timestamp of every
        asset, and the snapshot asks for it twice (feed block + chips) on
        top of /api/health. The cache is invalidated by a new bar, so the
        coverage numbers are never staler than the tape.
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
            stamps = set()
            for ts, source in zip(state.times, state.sources):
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
            gaps = [b - a for a, b in zip(recent, recent[1:]) if b - a != 60]
            complete = (len(recent) == 1440 and recent[0] == cutoff
                        and recent[-1] == current - 60 and not gaps)
            out[symbol] = {
                "family": family, "bars": len(ordered),
                "last_24h_bars": len(recent), "expected_24h_bars": 1440,
                "continuous_24h": complete,
                "from": ordered[0] if ordered else None,
                "to": ordered[-1] if ordered else None,
                "gaps_24h": len(gaps),
                "largest_gap_minutes": max(gaps, default=0) // 60,
                **({} if ordered else {"why": "no active-family source candles"}),
            }
        self._cov_cache = (_ck, now, out)
        return out

    def stats(self) -> dict:
        """Feed state with provenance and measured historical coverage."""
        now = time.time()
        recent = [t for t in self._tick_times if now - t <= 10.0]
        tps = len(recent) / 10.0
        age = round(now - self.last_delivery, 1) if self.last_delivery else None
        stale = (age is None) or age > 30.0
        history = self.history_coverage(now)
        return {
            "source": self.source,
            "mode": self.mode,
            "simulated": self.mode != "binance",
            "last_delivery_age_s": age,
            "ticks_per_s": round(tps, 2),
            "updates": self.updates,
            "switches": self.switches,
            "rejected": self.rejected,
            "quote_prints": self.quote_prints,
            "real_age_s": (round(now - self.last_real_delivery, 1)
                           if self.last_real_delivery else None),
            "bars": sum(len(st.times) for st in self.states.values()),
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
            # WHY the tape is simulated. Without this the UI could only say
            # "simulated", which reads as a design choice; every exchange host
            # may simply be unreachable from the deployment (geo/TLS), and the
            # user is entitled to see that the real feed was tried and failed.
            "real_error": self._real_error,
            "real_attempts": self._real_attempts,
            "real_reason": (None if self.mode == "binance" else
                            ("real feed connected" if not self._real_error else
                             f"real feed unreachable after {self._real_attempts} "
                             f"attempt(s): {self._real_error} — retrying every 30 s. "
                             "Prices on screen are SIMULATED, not market prices")),
            "label": ("SIMULATED TAPE" if self.mode != "binance"
                      else f"live · {self.source} · {tps:.1f} ticks/s"),
        }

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
        writer supplies a print.
        """
        if new_mode == self.mode:
            return
        if new_mode not in ("binance", "sim"):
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
        the state machine says sim; demote to the simulator when the real
        feed goes silent; revive attempts run under the same loop."""
        while not self._stop.is_set():
            await asyncio.sleep(10.0)
            now = time.time()
            if FEED_MODE == "sim":
                continue
            delivering = (self.last_real_delivery > 0
                          and now - self.last_real_delivery < 30.0)
            if self.mode == "sim" and delivering:
                log.info("feed: real feed delivering -> adopt (D-2)")
                for t in list(self._sim_tasks):
                    t.cancel()
                self._sim_tasks.clear()
                self._switch_tape("binance", "binance-ws")
            elif self.mode == "binance" and FEED_MODE == "auto" \
                    and now - self.last_real_delivery > REAL_STALE_S:
                log.warning("feed: real feed silent %.0fs -> simulator",
                            now - self.last_real_delivery)
                if not self._sim_tasks:
                    for sym, st in self.states.items():
                        if st.live_price:
                            self._sim_price[sym] = st.live_price
                    await self._start_sim()
                self._switch_tape("sim", "sim")
            # backfill retry: adopted but klines came up short (or the
            # first fetch was geo-refused) — keep pulling until every
            # window is full, so formulas never sit on a 4-bar tape
            if (self.mode == "binance"
                    and (any(len(st.indices_for_family("binance")) < BACKFILL_BARS
                             for st in self.states.values())
                         or not all(row.get("continuous_24h")
                                    for row in self.history_coverage(now).values()))
                    and now >= getattr(self, "_next_backfill", 0.0)):
                self._next_backfill = now + 30.0
                try:
                    await self._fetch_backfill()
                    log.info("feed: backfill retry delivered %s",
                             {k: len(v.closes)
                              for k, v in self.states.items()})
                except Exception as exc:
                    log.info("feed: backfill retry failed (%s)", exc)
            # revive: while in sim under auto, keep probing Binance
            if (self.mode == "sim" and FEED_MODE == "auto"
                    and now >= self._next_revive and not self._probing):
                self._next_revive = now + 30.0
                self._probing = True
                try:
                    async with httpx.AsyncClient(base_url=BINANCE_REST,
                                                 timeout=5.0) as c:
                        r = await c.get("/api/v3/ping")
                        r.raise_for_status()
                    await self._start_binance()   # backfill + ws task
                    self.last_real_delivery = time.time()
                    for t in list(self._sim_tasks):
                        t.cancel()
                    self._sim_tasks.clear()
                    self._switch_tape("binance", "binance-rest")
                except Exception as exc:
                    self._real_error = f"{type(exc).__name__}: {str(exc)[:120]}"
                    self._real_attempts += 1
                finally:
                    self._probing = False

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
            # auto: the simulator starts IMMEDIATELY so the tape is never
            # empty at boot (formula/emotion windows must exist from the
            # first compute — an empty tape made every reading 0.00).
            # The real feed is probed in the background and ADOPTED the
            # moment it delivers (advice D-1/D-2: sim runs under real).
            await self._start_sim()
            self.mode = "sim"
            self._tasks.append(asyncio.create_task(self._try_binance_once()))
        self._reconcile_task = asyncio.create_task(self._reconcile_loop())
        self._tasks.append(self._reconcile_task)

    async def _try_binance_once(self) -> None:
        """Background probe: adopt Binance as soon as it answers — never
        blocking the tape the UI and formulas already depend on."""
        await asyncio.sleep(2.0)          # let the sim tape settle first
        if FEED_MODE != "auto" or self.mode == "binance":
            return
        if self._probing:
            return
        self._probing = True
        try:
            await self._start_binance()
            self.last_real_delivery = time.time()
            for t in list(self._sim_tasks):
                t.cancel()
            self._sim_tasks.clear()
            self._switch_tape("binance", "binance-rest")
            log.info("feed: real feed adopted over the simulator (D-2)")
        except Exception as exc:
            self._real_error = f"{type(exc).__name__}: {str(exc)[:120]}"
            self._real_attempts += 1
            log.info("feed: real feed not available yet (%s) — "
                     "simulator keeps the tape; retrying in reconcile", exc)
        finally:
            self._probing = False

    async def connect_real(self) -> dict:
        """Try to adopt the real exchange feed ON DEMAND, and say what happened.

        The header's "CONNECT BINANCE" promised a connection but
        `PUT /api/settings` silently dropped `feed_mode`, so nothing could
        actually change from the UI — the only honest options were "wait for
        auto-adopt" or restart with FEED_MODE=binance. This tries it now,
        verifies a real print landed, and reports the error verbatim so a
        blocked host is distinguishable from a working one instead of both
        looking like "simulated".
        """
        if self.mode == "binance":
            return {"ok": True, "mode": self.mode, "source": self.source,
                    "already": True, "detail": "real feed already active"}
        if self._probing:
            return {"ok": False, "mode": self.mode,
                    "detail": "a real-feed attempt is already in flight"}
        self._probing = True
        try:
            await self._start_binance()
            self.last_real_delivery = time.time()
            # a real print must land before we claim the tape is real
            deadline = time.time() + 15.0
            while time.time() < deadline:
                if any(st.last_tick for st in self.states.values()):
                    break
                await asyncio.sleep(0.5)
            for t in list(self._sim_tasks):
                t.cancel()
            self._sim_tasks.clear()
            self._switch_tape("binance", "binance-rest")
            self._real_error = ""
            self._real_attempts = 0
            log.info("feed: real feed connected on request")
            return {"ok": True, "mode": self.mode, "source": self.source,
                    "detail": (f"real tape adopted · {self.source} · "
                               f"{len(self.states)} assets")}
        except Exception as exc:
            self._real_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            self._real_attempts += 1
            log.info("feed: on-demand real feed failed (%s)", exc)
            return {"ok": False, "mode": self.mode,
                    "error": self._real_error,
                    "detail": ("the exchange is unreachable from this host — "
                               "the simulator keeps the tape and the app stays "
                               "fully usable")}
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
        wanted = max(0, int(BACKFILL_BARS if count is None else count))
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
            response = await client.get(
                f"{base}/api/v3/klines",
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
                    taker = float(row[9]) if len(row) > 9 else None
                    # row[7] quote volume, row[8] trade count — the two
                    # columns the direction model's live-only features are
                    # defined on and the feed used to drop.
                    qvol = float(row[7]) if len(row) > 7 else None
                    trade_n = float(row[8]) if len(row) > 8 else None
                except (IndexError, TypeError, ValueError, OverflowError):
                    continue
                max_stamp = max(max_stamp or stamp_ms, stamp_ms)
                if (not math.isfinite(raw_ms) or raw_ms != stamp_ms
                        or stamp_ms % 60_000 or stamp_ms < cursor
                        or stamp_ms > end_ms or stamp in accepted
                        or not _valid_ohlcv(stamp, o, high, low, close, volume)):
                    continue
                # (ts, o, h, l, c, v, taker_buy, source) — the taker
                # column is the kline's own row[9], None when absent;
                # the SOURCE stays last (stable shape for existing
                # callers/tests that read row[-1]).
                accepted[stamp] = (stamp, o, high, low, close, volume,
                                   taker, qvol, trade_n, "binance-rest")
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
        """Paginated real 1m history from Binance, then its official mirror."""
        bases = [BINANCE_REST, BINANCE_REST_VISION]
        rows_by_sym: dict[str, list[tuple]] | None = None
        used_base = bases[0]
        last_exc: Exception | None = None
        end_ms = int(time.time() // 60) * 60_000 - 1
        async with httpx.AsyncClient(timeout=15.0) as client:
            for base in bases:
                try:
                    candidate = {}
                    for sym, ex_symbol in SYMBOLS.items():
                        candidate[sym] = await self._fetch_symbol_klines(
                            client, base, ex_symbol, end_ms=end_ms,
                            count=BACKFILL_BARS)
                    rows_by_sym = candidate
                    used_base = base
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
            if rows_by_sym is None:
                if last_exc is not None:
                    raise last_exc
                return 0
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
                        _tb = (st.taker_buy[i]
                               if i < len(st.taker_buy) else None)
                        _qv = (st.quote_vol[i]
                               if i < len(getattr(st, "quote_vol", ()))
                               else None)
                        _qn = (st.trade_n[i]
                               if i < len(getattr(st, "trade_n", ()))
                               else None)
                        row = (ts, st.opens[i], st.highs[i], st.lows[i],
                               st.closes[i], st.volumes[i],
                               _tb if (i < len(st.taker_src)
                                       and st.taker_src[i] == "binance")
                               else None,
                               _qv if (i < len(getattr(st, "qvol_src", ()))
                                       and st.qvol_src[i] == "binance")
                               else None,
                               _qn,
                               src)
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
                else:
                    st.live_price = st.live_volume = st.day_open = 0.0
                    st.live_open = st.live_high = st.live_low = 0.0
            # Binance's ticker is the authoritative daily anchor when available.
            try:
                async with httpx.AsyncClient(timeout=10.0) as ticker_client:
                    for sym, ex_symbol in SYMBOLS.items():
                        response = await ticker_client.get(
                            f"{used_base}/api/v3/ticker/24hr",
                            params={"symbol": ex_symbol})
                        response.raise_for_status()
                        open_price = float(response.json().get("openPrice") or 0)
                        if math.isfinite(open_price) and open_price > 0:
                            self.states[sym].day_open = open_price
            except Exception:
                pass                         # measured bar fallback remains
        return pushed

    async def _start_binance(self) -> None:
        # 1m kline backfill so all four TF windows (248 bars) are ready
        # instantly; D-3 mirror rotation lives in _fetch_backfill.
        await self._fetch_backfill()
        self.last_real_delivery = time.time()
        if all(len(self.states[s].closes) >= 30 for s in SYMBOL_ORDER):
            self.ready.set()

        self._tasks.append(asyncio.create_task(self._binance_ws_loop()))
        if self._fo_task is None or self._fo_task.done():
            self._fo_task = asyncio.create_task(self._forceorder_loop())
            self._tasks.append(self._fo_task)

    async def _binance_ws_loop(self) -> None:  # pragma: no cover - network
        # kline (tape) + aggTrade (micro telemetry: T/E clocks + trade-id
        # gaps — the clock-skew tomography input). aggTrade never writes
        # the tape; it only feeds the gauges.
        streams = "/".join(
            f"{ex.lower()}@kline_1m/{ex.lower()}@aggTrade"
            f"/{ex.lower()}@depth20@100ms"
            for ex in SYMBOLS.values())
        urls = [f"{BINANCE_WS}?streams={streams}",
                f"{BINANCE_WS_VISION}?streams={streams}"]   # D-3 rotation
        import websockets

        reverse = {v.lower(): k for k, v in SYMBOLS.items()}
        url_i = 0
        while not self._stop.is_set():
            try:
                async with websockets.connect(urls[url_i], ping_interval=20) as ws:
                    async for raw in ws:
                        msg = json.loads(raw)
                        data = msg.get("data", msg)
                        ev = data.get("e")
                        # every stream message is a tick for the rate
                        # meter (was: kline only -> "0.0 ticks/s" while
                        # depth/aggTrade poured in)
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
                                except Exception:
                                    pass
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
                                except Exception:
                                    pass
                            continue
                        if ev != "kline":
                            continue
                        k = data["k"]
                        ex = k["s"].lower()
                        sym = reverse.get(ex)
                        if not sym:
                            continue
                        self.last_real_delivery = time.time()
                        if not self._ingest_ok("binance-ws"):
                            continue          # D-1: foreign writer rejected
                        st = self.states[sym]
                        price = float(k["c"])
                        st.live_price = price
                        st.last_tick = time.time()
                        st.live_volume = float(k["v"])
                        st.live_open = float(k["o"])
                        st.live_high = float(k["h"])
                        st.live_low = float(k["l"])
                        ts = int(k["t"]) // 1000
                        # TAKER FLOW: the WS kline carries the taker-buy
                        # base volume as "V" (the REST kline as row[9]).
                        # It is the signed aggressor split the order-flow
                        # formulas need and the feed used to discard.
                        try:
                            _tb = float(k["V"]) if k.get("V") is not None else None
                        except (TypeError, ValueError):
                            _tb = None
                        # The WS kline also carries quote volume ("q") and
                        # trade count ("n"); the live-only direction
                        # features are defined on exactly those.
                        try:
                            _qv = float(k["q"]) if k.get("q") is not None else None
                        except (TypeError, ValueError):
                            _qv = None
                        try:
                            _qn = float(k["n"]) if k.get("n") is not None else None
                        except (TypeError, ValueError):
                            _qn = None
                        st.push_bar(
                            ts, price, float(k["v"]),
                            float(k["o"]), float(k["h"]), float(k["l"]),
                            source="binance-ws", taker_buy=_tb,
                            quote_vol=_qv, trade_n=_qn,
                        )
                        await self._emit_tick(sym, price, float(k["v"]))
            except asyncio.CancelledError:
                raise
            except Exception as exc:                        # reconnect + rotate
                log.warning("feed: ws reconnect (%s)", exc)
                url_i = (url_i + 1) % len(urls) if FEED_MODE == "auto" else url_i
                await asyncio.sleep(2.0)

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

    # ---------------------------------------------------------- Simulator
    async def _start_sim(self) -> None:
        rng = self._sim_rng
        # Align synthetic bars to the same epoch-minute buckets as Binance.
        # Without this, the final sim bar could be :47, so Binance's :00 bar
        # was rejected as out-of-order during handover.
        now_minute = int(time.time() // 60) * 60
        start_ts = now_minute - (BACKFILL_BARS + 5) * 60

        # regime-switching pre-history so baselines/regimes start populated
        for sym in SYMBOL_ORDER:
            st = self.states[sym]
            price = SIM_BASE_PRICES[sym] * (1.0 + rng.gauss(0, 0.01))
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
                volume = SIM_PER_MIN_VOL[sym] * rng.lognormvariate(0, 0.5) * vol_mult
                # candle OHLC: open at previous close, wick proportional to vol
                wick = abs(rng.gauss(0, 1.0)) * base_vol * (0.6 + 0.5 * vol_mult)
                o = prev
                h = max(o, price) * (1.0 + wick)
                l = min(o, price) * (1.0 - wick)
                ts = start_ts + i * 60
                # never overwrite bars a real feed already wrote (D-1)
                if not (st.times and ts <= st.times[-1]):
                    st.push_bar(ts, price, volume, o, h, l, source="sim")
            st.live_price = price
            st.last_tick = time.time()
            st.live_open = st.opens[-1]
            st.live_high = st.highs[-1]
            st.live_low = st.lows[-1]
            self._sim_price[sym] = price
            # day_open for percent display: bar from ~24h ago if available
            st.day_open = st.closes[0] if st.closes else price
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
                close = price * math.exp(rng.gauss(reg["drift"], swing))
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
                # (no peg pull: PAXG was the only pegged asset)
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
                    st.live_low or price, source="sim", taker_buy=None,
                )
                await self._emit_tick(sym, price, vol)
            last_minute = minute

    async def _emit_tick(self, symbol: str, price: float, volume: float) -> None:
        if volume <= 0:
            self.quote_prints += 1      # D-7: quote print, excluded from vol stats
        self.note("binance-ws" if self.mode == "binance" else "sim")
        if self.on_tick is not None:
            try:
                result = self.on_tick(symbol, price, volume)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                log.exception("feed: tick callback failed")
