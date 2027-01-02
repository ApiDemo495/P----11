"""Phase 9A keyless real-data ingestion into gitignored data/market_store/phase9_ext.db.

Sources (all public, keyless, verified HTTP 200):
  1. Deribit DVOL 1h implied volatility index (BTC, ETH: 2021-03-24 -> now)
  2. Bybit linear perp 1h klines (BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT: 2021-06 -> now)
  3. Binance Vision 15m klines (BTC/ETH/SOL/BNB futures_um + PAXG spot: last 365 days)

Never writes into tracked files; idempotent & resumable via PRIMARY KEY OR IGNORE.
"""
from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

DB_PATH = Path("data/market_store/phase9_ext.db")
UA = {"User-Agent": "p11-research/1.0"}


def _get_json(url: str, timeout: float = 15.0, retries: int = 3) -> dict | list:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url} ({last_err})")


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS deribit_dvol (
            currency TEXT NOT NULL,
            open_time_ms INTEGER NOT NULL,
            open REAL, high REAL, low REAL, close REAL,
            PRIMARY KEY (currency, open_time_ms)
        );
        CREATE TABLE IF NOT EXISTS bybit_bars (
            symbol TEXT NOT NULL,
            interval TEXT NOT NULL,
            open_time_ms INTEGER NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume REAL, turnover REAL,
            PRIMARY KEY (symbol, interval, open_time_ms)
        );
        CREATE TABLE IF NOT EXISTS binance_15m (
            symbol TEXT NOT NULL,
            market TEXT NOT NULL,
            open_time_ms INTEGER NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume REAL,
            trades INTEGER, taker_buy_base REAL,
            PRIMARY KEY (symbol, market, open_time_ms)
        );
        """
    )
    conn.commit()


def ingest_deribit_dvol(conn: sqlite3.Connection, currency: str) -> int:
    row = conn.execute(
        "SELECT MAX(open_time_ms) FROM deribit_dvol WHERE currency=?", (currency,)
    ).fetchone()
    start_ms = int(row[0]) + 3600_000 if row and row[0] else 1616544000_000  # 2021-03-24
    now_ms = int(time.time() * 1000)
    # Deribit caps ~1000 points per call -> step 900h = 3_240_000_000 ms
    step_ms = 900 * 3600_000
    total = 0
    cur = start_ms
    while cur < now_ms:
        end = min(now_ms, cur + step_ms)
        url = (
            f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
            f"?currency={currency}&resolution=3600&start_timestamp={cur}&end_timestamp={end}"
        )
        try:
            doc = _get_json(url)
            pts = (doc.get("result") or {}).get("data") or [] if isinstance(doc, dict) else []
            if pts:
                conn.executemany(
                    "INSERT OR IGNORE INTO deribit_dvol VALUES (?, ?, ?, ?, ?, ?)",
                    [(currency, int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])) for x in pts],
                )
                conn.commit()
                total += len(pts)
        except RuntimeError as exc:
            print(f"[warn] deribit {currency} {cur}: {exc}", flush=True)
        cur = end
        time.sleep(0.08)
    cnt = conn.execute("SELECT COUNT(*) FROM deribit_dvol WHERE currency=?", (currency,)).fetchone()[0]
    print(f"[deribit_dvol] {currency}: +{total} new, total={cnt}", flush=True)
    return int(cnt)


def ingest_bybit_1h(conn: sqlite3.Connection, symbol: str, start_ms: int = 1622505600_000) -> int:
    # Bybit returns newest-first up to 1000 bars/page; paginate backward from now to max(start_ms, existing_max)
    row = conn.execute(
        "SELECT MAX(open_time_ms), MIN(open_time_ms) FROM bybit_bars WHERE symbol=? AND interval='60'",
        (symbol,),
    ).fetchone()
    now_ms = int(time.time() * 1000)
    # Two modes: if empty, pull full range backward to start_ms; else top up newer bars
    end_ms = now_ms
    stop_ms = int(row[0]) if (row and row[0] and row[1] and row[1] <= start_ms + 7 * 86400_000) else start_ms
    total = 0
    while end_ms > stop_ms:
        url = (
            f"https://api.bybit.com/v5/market/kline?category=linear"
            f"&symbol={symbol}&interval=60&limit=1000&end={end_ms}"
        )
        try:
            doc = _get_json(url)
            pts = ((doc.get("result") or {}).get("list") or []) if isinstance(doc, dict) else []
            if not pts:
                break
            conn.executemany(
                "INSERT OR IGNORE INTO bybit_bars VALUES (?, '60', ?, ?, ?, ?, ?, ?, ?)",
                [
                    (symbol, int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), float(x[6]))
                    for x in pts
                ],
            )
            conn.commit()
            total += len(pts)
            oldest = min(int(x[0]) for x in pts)
            if oldest >= end_ms:
                break
            end_ms = oldest - 1
        except RuntimeError as exc:
            print(f"[warn] bybit {symbol} end={end_ms}: {exc}", flush=True)
            break
        time.sleep(0.06)
    cnt = conn.execute("SELECT COUNT(*) FROM bybit_bars WHERE symbol=? AND interval='60'", (symbol,)).fetchone()[0]
    print(f"[bybit_1h] {symbol}: +{total} new, total={cnt}", flush=True)
    return int(cnt)


def ingest_binance_15m(conn: sqlite3.Connection, symbol: str, market: str, days: int = 365) -> int:
    now_ms = int(time.time() * 1000)
    base_start = now_ms - days * 86400_000
    row = conn.execute(
        "SELECT MAX(open_time_ms) FROM binance_15m WHERE symbol=? AND market=?",
        (symbol, market),
    ).fetchone()
    start_ms = max(base_start, int(row[0]) + 900_000) if (row and row[0]) else base_start
    total = 0
    cur = start_ms
    while cur < now_ms:
        if market == "spot":
            url = (
                f"https://data-api.binance.vision/api/v3/klines"
                f"?symbol={symbol}&interval=15m&limit=1000&startTime={cur}"
            )
        else:
            url = (
                f"https://fapi.binance.com/fapi/v1/klines"
                f"?symbol={symbol}&interval=15m&limit=1000&startTime={cur}"
            )
        try:
            pts = _get_json(url)
            if not isinstance(pts, list) or not pts:
                break
            conn.executemany(
                "INSERT OR IGNORE INTO binance_15m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        symbol, market, int(x[0]),
                        float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]),
                        int(x[8]), float(x[9]),
                    )
                    for x in pts
                ],
            )
            conn.commit()
            total += len(pts)
            newest = max(int(x[0]) for x in pts)
            if newest < cur:
                break
            cur = newest + 900_000
            if len(pts) < 1000:
                break
        except RuntimeError as exc:
            print(f"[warn] binance_15m {symbol}/{market} cur={cur}: {exc}", flush=True)
            break
        time.sleep(0.06)
    cnt = conn.execute(
        "SELECT COUNT(*) FROM binance_15m WHERE symbol=? AND market=?", (symbol, market)
    ).fetchone()[0]
    print(f"[binance_15m] {symbol}/{market}: +{total} new, total={cnt}", flush=True)
    return int(cnt)


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    for cur in ("BTC", "ETH"):
        ingest_deribit_dvol(conn, cur)
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"):
        ingest_bybit_1h(conn, sym)
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"):
        ingest_binance_15m(conn, sym, "futures_um", days=365)
    ingest_binance_15m(conn, "PAXGUSDT", "spot", days=730)
    conn.close()
    mb = DB_PATH.stat().st_size / (1024 * 1024)
    print(f"DONE -> {DB_PATH} ({mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
