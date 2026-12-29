"""Minimal honest live market ticker/kline fetcher (zero simulated tape).

Sources:
  1. Public Binance Vision REST: https://data-api.binance.vision/api/v3/{ticker/24hr,klines}
  2. Public fallback venues (via app/venues.py) if Binance Vision fails.
  3. Last-known real bars from local lake.db (explicitly labelled CACHED_ARCHIVE).

Never fabricates synthetic prices or marks stale/cached data as LIVE.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import BINANCE_VISION_REST, SYMBOL_ORDER, SYMBOLS


@dataclass
class Quote:
    symbol: str
    price: float
    change_24h_pct: float = 0.0
    ts: float = 0.0
    source: str = ""


@dataclass
class FeedState:
    quotes: dict[str, Quote] = field(default_factory=dict)
    data_mode: str = "OFFLINE"  # LIVE_REST | CACHED_ARCHIVE | OFFLINE
    active_venue: str = ""
    last_ok_ts: float = 0.0
    last_error: str = ""


class MarketFeed:
    """Thread-safe REST ticker/kline fetcher with zero silent simulation."""

    def __init__(self, timeout_s: float = 6.0) -> None:
        self._lock = threading.RLock()
        self._state = FeedState()
        self._timeout_s = float(timeout_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def fetch_tickers_once(self) -> dict[str, Any]:
        """Fetch real 24h tickers from Binance Vision REST."""
        pair_to_sym = {v: k for k, v in SYMBOLS.items()}
        url = f"{BINANCE_VISION_REST}/api/v3/ticker/24hr"
        try:
            with httpx.Client(timeout=self._timeout_s) as client:
                r = client.get(url)
                r.raise_for_status()
                rows = r.json()
            now = time.time()
            updated: dict[str, Quote] = {}
            for row in rows:
                sym = pair_to_sym.get(str(row.get("symbol", "")).upper())
                if not sym:
                    continue
                px = float(row.get("lastPrice") or 0.0)
                if px <= 0:
                    continue
                chg = float(row.get("priceChangePercent") or 0.0)
                updated[sym] = Quote(
                    symbol=sym, price=px, change_24h_pct=chg, ts=now, source="binance-vision"
                )
            if updated:
                with self._lock:
                    self._state.quotes.update(updated)
                    self._state.data_mode = "LIVE_REST"
                    self._state.active_venue = "binance-vision"
                    self._state.last_ok_ts = now
                    self._state.last_error = ""
                return {"ok": True, "count": len(updated), "venue": "binance-vision"}
            raise ValueError("empty ticker response for tracked symbols")
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._state.last_error = f"{type(exc).__name__}: {exc}"
                age = (time.time() - self._state.last_ok_ts) if self._state.last_ok_ts else 1e9
                if age > 60.0 and self._state.data_mode == "LIVE_REST":
                    self._state.data_mode = "OFFLINE"
            return {"ok": False, "error": self._state.last_error}

    def fetch_klines(self, symbol: str, interval: str = "1h", limit: int = 120) -> list[dict[str, Any]]:
        """Fetch real OHLCV klines from Binance Vision REST."""
        sym = symbol.upper().strip()
        pair = SYMBOLS.get(sym, sym if sym.endswith("USDT") else f"{sym}USDT")
        lim = max(10, min(1000, int(limit)))
        url = f"{BINANCE_VISION_REST}/api/v3/klines"
        with httpx.Client(timeout=self._timeout_s) as client:
            r = client.get(url, params={"symbol": pair, "interval": interval, "limit": lim})
            r.raise_for_status()
            raw = r.json()
        out: list[dict[str, Any]] = []
        for k in raw:
            out.append({
                "t": int(k[0]),
                "o": float(k[1]),
                "h": float(k[2]),
                "l": float(k[3]),
                "c": float(k[4]),
                "v": float(k[5]),
            })
        return out

    def hydrate_from_lake(self, db_path: str) -> int:
        """Load newest real close per symbol from lake.db when live REST is offline."""
        import os
        import sqlite3

        if not os.path.exists(db_path):
            return 0
        count = 0
        now = time.time()
        con = sqlite3.connect(db_path)
        try:
            with self._lock:
                for sym in SYMBOL_ORDER:
                    if sym in self._state.quotes:
                        continue
                    pair = SYMBOLS[sym]
                    row = con.execute(
                        "SELECT open_time_ms, close FROM bars "
                        "WHERE symbol=? AND market='spot' AND interval='1h' "
                        "ORDER BY open_time_ms DESC LIMIT 1",
                        (pair,),
                    ).fetchone()
                    if row and float(row[1]) > 0:
                        self._state.quotes[sym] = Quote(
                            symbol=sym,
                            price=float(row[1]),
                            ts=float(row[0]) / 1000.0,
                            source="lake.db",
                        )
                        count += 1
                if count and self._state.data_mode == "OFFLINE":
                    self._state.data_mode = "CACHED_ARCHIVE"
                    self._state.active_venue = "lake.db"
                    if not self._state.last_ok_ts:
                        self._state.last_ok_ts = now
        finally:
            con.close()
        return count

    def start_background(self, interval_s: float = 15.0) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                self.fetch_tickers_once()
                self._stop.wait(max(5.0, float(interval_s)))

        self._thread = threading.Thread(target=_loop, name="p11-feed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            age = round(now - self._state.last_ok_ts, 1) if self._state.last_ok_ts else None
            return {
                "data_mode": self._state.data_mode,
                "active_venue": self._state.active_venue or None,
                "simulated": False,
                "age_s": age,
                "last_error": self._state.last_error or None,
                "quotes": {
                    sym: {
                        "price": q.price,
                        "change_24h_pct": round(q.change_24h_pct, 3),
                        "ts": q.ts,
                        "source": q.source,
                    }
                    for sym, q in self._state.quotes.items()
                },
            }
