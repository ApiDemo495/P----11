#!/usr/bin/env python3
"""Idempotent 6-year (2021-01-01 -> 2026-12-29) Binance Vision 1h + funding ingest.

- Core 4 USD-M Futures (BTC, ETH, BNB, SOL) + Spot (incl. PAXG) backfill
  2021-01..2023-12 directly into gitignored `data/market_store/lake.db`
  (never removes existing 2024-2026 rows).
- Extra 5 liquid USD-M Futures basket peers (XRP, DOGE, ADA, AVAX, LINK)
  2021-01..2026-11 (+ Dec 2026 via fapi REST) go into a separate gitignored
  `data/market_store/research_basket.db` so the live app's lake stays focused
  on its 5 core symbols while cross-sectional factor research gets 9 assets.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import data_lake as dl

CORE_FUTURES = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
CORE_SPOT = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "PAXGUSDT")
EXTRA_BASKET = ("XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT")

FUT_BASE = "https://data.binance.vision/data/futures/um/monthly"
SPOT_BASE = "https://data.binance.vision/data/spot/monthly"
BASKET_DB = ROOT / "data" / "market_store" / "research_basket.db"


def months_range(y0: int, m0: int, y1: int, m1: int) -> list[str]:
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _fetch_bytes(url: str, timeout: float = 20.0) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "P11-6Y-Ingest/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.6 * (attempt + 1))
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return None


def _parse_funding_zip(blob: bytes) -> list[tuple]:
    out = []
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            with zf.open(name) as fh:
                text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace").read()
                out.extend(dl.parse_funding_csv(text))
    return out


def _existing_months(conn: sqlite3.Connection, table: str, symbol: str, market: str, interval: str | None) -> set[str]:
    if table == "bars":
        rows = conn.execute(
            "SELECT DISTINCT strftime('%Y-%m', open_time_ms/1000, 'unixepoch') "
            "FROM bars WHERE symbol=? AND market=? AND interval=? GROUP BY 1 HAVING COUNT(*) >= 650",
            (symbol, market, interval),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT DISTINCT strftime('%Y-%m', open_time_ms/1000, 'unixepoch') "
            "FROM funding WHERE symbol=? AND market=? GROUP BY 1 HAVING COUNT(*) >= 80",
            (symbol, market),
        ).fetchall()
    return {r[0] for r in rows if r[0]}


def _dl_task(job: tuple) -> tuple:
    kind, sym, market, period = job
    if kind == "klines":
        if market == "futures_um":
            url = f"{FUT_BASE}/klines/{sym}/1h/{sym}-1h-{period}.zip"
        else:
            url = f"{SPOT_BASE}/klines/{sym}/1h/{sym}-1h-{period}.zip"
        blob = _fetch_bytes(url)
        if not blob:
            return (kind, sym, market, period, [], "404_or_err")
        try:
            return (kind, sym, market, period, dl.parse_klines_zip(blob), "ok")
        except Exception as e:
            return (kind, sym, market, period, [], f"zip_err:{e}")
    else:
        url = f"{FUT_BASE}/fundingRate/{sym}/{sym}-fundingRate-{period}.zip"
        blob = _fetch_bytes(url)
        if not blob:
            return (kind, sym, market, period, [], "404_or_err")
        try:
            return (kind, sym, market, period, _parse_funding_zip(blob), "ok")
        except Exception as e:
            return (kind, sym, market, period, [], f"zip_err:{e}")


def _top_up_basket_dec2026(conn: sqlite3.Connection) -> None:
    """Fetch Dec 2026 1h klines + funding for extra basket peers via Binance fapi REST."""
    start_ms = 1764547200000  # 2025-12-01 fallback check? Compute exact 2026-12-01 UTC
    import datetime as dt
    start_ms = int(dt.datetime(2026, 12, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    for sym in EXTRA_BASKET:
        # 1h klines (max 1000 bars covers full Dec 2026 = ~700 bars)
        url = f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=1h&startTime={start_ms}&limit=1000"
        blob = _fetch_bytes(url, timeout=15.0)
        if blob:
            try:
                data = json.loads(blob.decode("utf-8"))
                rows = [
                    (int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
                     int(k[6]), float(k[7]), int(k[8]), float(k[9]), float(k[10]))
                    for k in data if isinstance(k, list) and len(k) >= 11
                ]
                if rows:
                    dl.ingest_klines(conn, symbol=sym, market="futures_um", interval="1h",
                                     rows=rows, source="fapi_rest", period="2026-12")
            except Exception as e:
                print(f"[rest] klines {sym} err: {e}", flush=True)
        # Funding
        furl = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&startTime={start_ms}&limit=500"
        fblob = _fetch_bytes(furl, timeout=15.0)
        if fblob:
            try:
                fdata = json.loads(fblob.decode("utf-8"))
                frows = [
                    (int(f["fundingTime"]), float(f["fundingRate"]),
                     float(f["markPrice"]) if f.get("markPrice") else None, None)
                    for f in fdata if isinstance(f, dict) and "fundingTime" in f
                ]
                if frows:
                    dl.ingest_funding(conn, symbol=sym, rows=frows, source="fapi_rest", period="2026-12")
            except Exception as e:
                print(f"[rest] funding {sym} err: {e}", flush=True)


def run_batch(conn: sqlite3.Connection, jobs: list[tuple], label: str) -> None:
    if not jobs:
        print(f"[{label}] already complete (0 jobs).", flush=True)
        return
    t0 = time.time()
    ok = fail = new_rows = 0
    print(f"[{label}] downloading {len(jobs)} monthly archives (12 workers)...", flush=True)
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        for i, (kind, sym, market, period, rows, status) in enumerate(ex.map(_dl_task, jobs), 1):
            if status == "ok" and rows:
                if kind == "klines":
                    res = dl.ingest_klines(conn, symbol=sym, market=market, interval="1h",
                                           rows=rows, source="binance_vision_6y", period=period)
                else:
                    res = dl.ingest_funding(conn, symbol=sym, rows=rows,
                                            source="binance_vision_6y", period=period)
                ok += 1
                new_rows += res["rows_new"]
            else:
                fail += 1
                if fail <= 15:
                    print(f"  [{label}] MISS {kind} {sym} {market} {period}: {status}", flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f"  [{label}] {i}/{len(jobs)} ok={ok} miss={fail} new_rows={new_rows} elapsed={time.time()-t0:.1f}s", flush=True)


def main() -> int:
    core_months = months_range(2021, 1, 2023, 12)
    basket_months = months_range(2021, 1, 2026, 11)

    lake = dl.connect()
    try:
        core_jobs = []
        for sym in CORE_FUTURES:
            have_k = _existing_months(lake, "bars", sym, "futures_um", "1h")
            have_f = _existing_months(lake, "funding", sym, "futures_um", None)
            for p in core_months:
                if p not in have_k:
                    core_jobs.append(("klines", sym, "futures_um", p))
                if p not in have_f:
                    core_jobs.append(("funding", sym, "futures_um", p))
        for sym in CORE_SPOT:
            have_k = _existing_months(lake, "bars", sym, "spot", "1h")
            for p in core_months:
                if p not in have_k:
                    core_jobs.append(("klines", sym, "spot", p))
        run_batch(lake, core_jobs, "core_lake_2021_2023")

        print("\n=== CORE LAKE COVERAGE ===")
        for r in lake.execute(
            "SELECT market, symbol, COUNT(*), datetime(MIN(open_time_ms)/1000,'unixepoch'), "
            "datetime(MAX(open_time_ms)/1000,'unixepoch') FROM bars WHERE interval='1h' "
            "GROUP BY market, symbol ORDER BY market, symbol"
        ).fetchall():
            print(" ", r)
        for r in lake.execute(
            "SELECT symbol, COUNT(*), datetime(MIN(open_time_ms)/1000,'unixepoch'), "
            "datetime(MAX(open_time_ms)/1000,'unixepoch') FROM funding GROUP BY symbol ORDER BY symbol"
        ).fetchall():
            print("  FUNDING", r)
    finally:
        lake.close()

    # Extra 5 liquid basket pairs in separate research_basket.db
    BASKET_DB.parent.mkdir(parents=True, exist_ok=True)
    bconn = dl.connect(str(BASKET_DB))
    try:
        bjobs = []
        for sym in EXTRA_BASKET:
            have_k = _existing_months(bconn, "bars", sym, "futures_um", "1h")
            have_f = _existing_months(bconn, "funding", sym, "futures_um", None)
            for p in basket_months:
                if p not in have_k:
                    bjobs.append(("klines", sym, "futures_um", p))
                if p not in have_f:
                    bjobs.append(("funding", sym, "futures_um", p))
        run_batch(bconn, bjobs, "extra_basket_2021_2026")
        print("[extra_basket] topping up Dec 2026 via fapi REST...", flush=True)
        _top_up_basket_dec2026(bconn)
        print("\n=== RESEARCH BASKET COVERAGE ===")
        for r in bconn.execute(
            "SELECT symbol, COUNT(*), datetime(MIN(open_time_ms)/1000,'unixepoch'), "
            "datetime(MAX(open_time_ms)/1000,'unixepoch') FROM bars WHERE market='futures_um' AND interval='1h' "
            "GROUP BY symbol ORDER BY symbol"
        ).fetchall():
            print(" ", r)
    finally:
        bconn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
