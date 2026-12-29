#!/usr/bin/env python3
"""Fetch real Binance Vision USD-M daily metrics zips and repopulate
metrics_daily.oi_usd (sum_open_interest_value) and long_short
(count_long_short_ratio) in data/market_store/lake.db with zero corruption."""
from __future__ import annotations

import csv
import io
import sqlite3
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import data_lake

SYMS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")
BASE = "https://data.binance.vision/data/futures/um/daily/metrics"


def _fetch_one(sym: str, day_str: str) -> tuple[str, str, list[tuple]]:
    url = f"{BASE}/{sym}/{sym}-metrics-{day_str}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "P11/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            raw = r.read()
    except Exception:
        return sym, day_str, []
    rows: list[tuple] = []
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            nm = zf.namelist()[0]
            txt = zf.read(nm).decode("utf-8", errors="ignore")
            for rec in csv.DictReader(io.StringIO(txt)):
                try:
                    dt = datetime.strptime(rec["create_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    ms = int(dt.timestamp() * 1000)
                    oi_usd = float(rec["sum_open_interest_value"])
                    ls = float(rec["count_long_short_ratio"])
                    if oi_usd > 0 and ls > 0:
                        rows.append((sym, "futures_um", ms, oi_usd, ls, "binance-vision-daily-metrics"))
                except (KeyError, ValueError):
                    continue
    except Exception:
        return sym, day_str, []
    return sym, day_str, rows


def main() -> int:
    conn = data_lake.connect()
    try:
        span = conn.execute(
            "SELECT MIN(day_ms), MAX(day_ms) FROM metrics_daily WHERE market='futures_um'"
        ).fetchone()
        if not span or not span[0]:
            print("No metrics_daily rows found.")
            return 1
        d0 = datetime.fromtimestamp(span[0] / 1000.0, tz=timezone.utc).date()
        d1 = datetime.fromtimestamp(span[1] / 1000.0, tz=timezone.utc).date()
        days = []
        cur = d0
        while cur <= d1:
            days.append(cur.strftime("%Y-%m-%d"))
            cur += timedelta(days=1)
        print(f"Fetching {len(SYMS)} symbols x {len(days)} days ({d0} .. {d1})...", flush=True)
        jobs = [(s, d) for s in SYMS for d in days]
        updated = 0
        ok_files = 0
        miss_files = 0
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(_fetch_one, s, d) for s, d in jobs]
            batch: list[tuple] = []
            for fut in as_completed(futs):
                _s, _d, rows = fut.result()
                if rows:
                    ok_files += 1
                    batch.extend(rows)
                else:
                    miss_files += 1
                if len(batch) >= 1000:
                    conn.executemany(
                        "INSERT OR REPLACE INTO metrics_daily "
                        "(symbol, market, day_ms, oi_usd, long_short, source) VALUES (?,?,?,?,?,?)",
                        batch,
                    )
                    conn.commit()
                    updated += len(batch)
                    batch.clear()
            if batch:
                conn.executemany(
                    "INSERT OR REPLACE INTO metrics_daily "
                    "(symbol, market, day_ms, oi_usd, long_short, source) VALUES (?,?,?,?,?,?)",
                    batch,
                )
                conn.commit()
                updated += len(batch)
        verify = conn.execute(
            "SELECT symbol, COUNT(*), COUNT(oi_usd), SUM(CASE WHEN oi_usd = long_short THEN 1 ELSE 0 END) "
            "FROM metrics_daily GROUP BY symbol ORDER BY symbol"
        ).fetchall()
        print(f"Done: ok_files={ok_files}, miss_files={miss_files}, rows_upserted={updated}", flush=True)
        for row in verify:
            print(f"  {row[0]}: total={row[1]} oi_usd_nonnull={row[2]} corrupted_eq_ls={row[3]}", flush=True)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
