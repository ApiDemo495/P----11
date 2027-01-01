#!/usr/bin/env python3
"""Backfill 6-year real Binance Vision USD-M 1h klines + 8h funding for the 6 expanded basket coins.

Populates LTCUSDT, DOTUSDT, ATOMUSDT, NEARUSDT, BCHUSDT, UNIUSDT in
`data/market_store/research_basket.db` (`market='futures_um'`, idempotent
`INSERT OR IGNORE`) from `2021-01` through `2026-11`, preserving existing
recent tail bars through `2027-01-01`.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import sqlite3
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASKET_DB = ROOT / "data" / "market_store" / "research_basket.db"
NEW_SYMS = ("LTCUSDT", "DOTUSDT", "ATOMUSDT", "NEARUSDT", "BCHUSDT", "UNIUSDT")
UA = "P11-QuantDashboard/1.0"


def _months(y0: int = 2021, m0: int = 1, y1: int = 2026, m1: int = 11) -> list[str]:
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _fetch_zip_csv(url: str) -> tuple[list[str], list[list[str]]]:
    req = Request(url, headers={"User-Agent": UA})
    try:
        with urlopen(req, timeout=20) as resp:
            blob = resp.read()
    except HTTPError as e:
        if e.code == 404:
            return [], []
        raise
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = zf.namelist()[0]
        raw = zf.read(name).decode("utf-8", errors="replace")
    header: list[str] = []
    rows: list[list[str]] = []
    for row in csv.reader(io.StringIO(raw)):
        if not row or not row[0].strip():
            continue
        if not row[0].strip()[0].isdigit():
            if not header:
                header = [c.strip().lower() for c in row]
            continue
        rows.append(row)
    return header, rows


def _download_pair(sym: str, ym: str) -> tuple[str, str, list[tuple], list[tuple], str]:
    k_url = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip"
    f_url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
    bars: list[tuple] = []
    funds: list[tuple] = []
    errs: list[str] = []
    try:
        _kh, krows = _fetch_zip_csv(k_url)
        for r in krows:
            if len(r) < 11:
                continue
            ts = int(r[0])
            cts = int(r[6])
            if ts > 10**14:
                ts //= 1000
            if cts > 10**14:
                cts //= 1000
            bars.append((
                sym, "futures_um", "1h", ts,
                float(r[1]), float(r[2]), float(r[3]), float(r[4]),
                float(r[5]), cts, float(r[7]), int(float(r[8])),
                float(r[9]), float(r[10]),
            ))
    except Exception as e:
        errs.append(f"kline:{e}")
    try:
        fh, frows = _fetch_zip_csv(f_url)
        rate_idx = -1
        for i, h in enumerate(fh):
            if "funding_rate" in h or h == "rate":
                rate_idx = i
                break
        if rate_idx < 0:
            rate_idx = 2 if (frows and len(frows[0]) >= 3) else 1
        for r in frows:
            if len(r) <= rate_idx:
                continue
            ts = int(r[0])
            if ts > 10**14:
                ts //= 1000
            rate = float(r[rate_idx])
            # Sanity guard: funding_interval_hours (e.g. 8.0) must never enter as funding_rate
            if abs(rate) > 0.25:
                continue
            funds.append((sym, "futures_um", ts, rate, None, None))
    except Exception as e:
        errs.append(f"fund:{e}")
    return sym, ym, bars, funds, ";".join(errs)


def main() -> int:
    if not BASKET_DB.exists():
        print(f"ERROR: missing {BASKET_DB}")
        return 1
    con = sqlite3.connect(str(BASKET_DB), timeout=60.0)
    months = _months(2021, 1, 2026, 11)
    jobs = [(s, ym) for s in NEW_SYMS for ym in months]
    print(f"Fetching {len(jobs)} symbol-month pairs across {len(NEW_SYMS)} coins...")

    total_bars = 0
    total_funds = 0
    err_cnt = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_download_pair, s, ym) for s, ym in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            sym, ym, bars, funds, err = fut.result()
            if err:
                err_cnt += 1
                print(f"  WARN {sym} {ym}: {err}")
            if bars:
                con.executemany(
                    "INSERT OR IGNORE INTO bars "
                    "(symbol, market, interval, open_time_ms, open, high, low, close, "
                    "volume, close_time_ms, quote_volume, trades, taker_buy_base, taker_buy_quote) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    bars,
                )
                total_bars += len(bars)
            if funds:
                con.executemany(
                    "INSERT OR IGNORE INTO funding "
                    "(symbol, market, open_time_ms, funding_rate, mark_price, index_price) "
                    "VALUES (?,?,?,?,?,?)",
                    funds,
                )
                total_funds += len(funds)
            if idx % 60 == 0 or idx == len(jobs):
                con.commit()
                print(f"  progress {idx}/{len(jobs)} | bars={total_bars} funds={total_funds} errs={err_cnt}")

    print("=== FINAL BASKET COVERAGE ===")
    for sym, cnt, mn, mx in con.execute(
        "SELECT symbol, COUNT(*), MIN(open_time_ms), MAX(open_time_ms) "
        "FROM bars WHERE market='futures_um' AND interval='1h' GROUP BY symbol ORDER BY symbol"
    ):
        a = dt.datetime.fromtimestamp(mn / 1000, dt.UTC).strftime("%Y-%m-%d")
        b = dt.datetime.fromtimestamp(mx / 1000, dt.UTC).strftime("%Y-%m-%d")
        print(f"  {sym:10s} n={cnt:6d}  {a} .. {b}")
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
