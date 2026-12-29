"""Fast idempotent 35-month real Binance Vision ingester into data/market_store/lake.db.

Fetches (no API key, 100% real public archives):
  - spot 1h klines      (BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, PAXGUSDT) 2024-01..2026-11
  - futures_um 1h klines (BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT)           2024-01..2026-11
  - futures_um funding  (BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT)            2024-01..2026-11
  - futures_um metrics  (hourly snapshot per day: oi_usd, long_short)   2024-01..2026-11

Idempotent (`INSERT OR IGNORE`) and preserves any existing bars in `lake.db`.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import datetime as dt
import io
import sqlite3
import sys
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.data_lake import DB_NAME, LAKE_DIR, ensure_schema, parse_funding_csv  # noqa: E402

SPOT_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "PAXGUSDT")
FUT_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
BASE = "https://data.binance.vision/data"


def _months(start_ym: tuple[int, int] = (2024, 1), end_ym: tuple[int, int] = (2026, 11)) -> list[str]:
    y, m = start_ym
    out: list[str] = []
    while (y, m) <= end_ym:
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _norm_ms(raw: str | int | float) -> int:
    v = int(float(raw))
    if v > 10**14:   # microseconds (Binance Vision 2025+ spot archives)
        return v // 1000
    if v < 10**11:   # seconds
        return v * 1000
    return v


def _parse_kline_zip(data: bytes, symbol: str, market: str, interval: str = "1h") -> list[tuple]:
    rows: list[tuple] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as fh:
            for rec in csv.reader(io.TextIOWrapper(fh, encoding="utf-8")):
                if not rec or not rec[0][0].isdigit():
                    continue
                rows.append((
                    symbol, market, interval,
                    _norm_ms(rec[0]),
                    float(rec[1]), float(rec[2]), float(rec[3]), float(rec[4]), float(rec[5]),
                    _norm_ms(rec[6]),
                    float(rec[7]), int(float(rec[8])), float(rec[9]), float(rec[10]),
                ))
    return rows


def _parse_funding_zip(data: bytes, symbol: str) -> list[tuple]:
    out: list[tuple] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = zf.namelist()[0]
        text = zf.read(name).decode("utf-8", errors="replace")
    for ts_ms, rate, mp, ip in parse_funding_csv(text):
        out.append((symbol, "futures_um", ts_ms, rate, mp, ip))
    return out


def _parse_metrics_zip(data: bytes, symbol: str) -> list[tuple]:
    """Sample top-of-hour rows from daily metrics zip to keep DB compact & aligned with 1h bars."""
    out: list[tuple] = []
    seen_h: set[int] = set()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8"))
            for rec in reader:
                ts_s = rec.get("create_time") or ""
                if not ts_s:
                    continue
                try:
                    t_dt = dt.datetime.strptime(ts_s.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
                except ValueError:
                    continue
                ts_ms = int(t_dt.timestamp() * 1000)
                hr_key = ts_ms // 3_600_000
                if hr_key in seen_h:
                    continue
                seen_h.add(hr_key)
                oi_raw = rec.get("sum_open_interest_value") or ""
                ls_raw = rec.get("count_long_short_ratio") or rec.get("sum_toptrader_long_short_ratio") or ""
                oi_v = float(oi_raw) if oi_raw else None
                ls_v = float(ls_raw) if ls_raw else None
                out.append((symbol, "futures_um", hr_key * 3_600_000, oi_v, ls_v, "binance-vision-metrics"))
    return out


def _fetch(client: httpx.Client, url: str) -> bytes | None:
    try:
        r = client.get(url)
        if r.status_code == 200 and r.content:
            return r.content
        return None
    except httpx.HTTPError:
        return None


def main() -> int:
    db_path = Path(LAKE_DIR) / DB_NAME
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=30.0)
    ensure_schema(con)

    months = _months((2024, 1), (2026, 11))
    print(f"Ingesting {len(months)} months ({months[0]}..{months[-1]}) into {db_path}")

    limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
    with httpx.Client(timeout=15.0, limits=limits) as client:
        # 1. Spot & Futures 1h klines + Funding (monthly zips)
        jobs: list[tuple[str, str, str, str]] = []
        for ym in months:
            for sym in SPOT_SYMS:
                jobs.append(("spot_1h", sym, "", f"{BASE}/spot/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip"))
            for sym in FUT_SYMS:
                jobs.append(("fut_1h", sym, "", f"{BASE}/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip"))
                jobs.append(("funding", sym, "", f"{BASE}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"))

        bar_batch: list[tuple] = []
        fund_batch: list[tuple] = []
        ok_cnt = 0
        with cf.ThreadPoolExecutor(max_workers=12) as pool:
            futs = {pool.submit(_fetch, client, url): (kind, sym, url) for kind, sym, _, url in jobs}
            for fut in cf.as_completed(futs):
                kind, sym, _url = futs[fut]
                raw = fut.result()
                if not raw:
                    continue
                ok_cnt += 1
                try:
                    if kind == "spot_1h":
                        bar_batch.extend(_parse_kline_zip(raw, sym, "spot", "1h"))
                    elif kind == "fut_1h":
                        bar_batch.extend(_parse_kline_zip(raw, sym, "futures_um", "1h"))
                    elif kind == "funding":
                        fund_batch.extend(_parse_funding_zip(raw, sym))
                except Exception as exc:  # noqa: BLE001
                    print(f"warn parse {kind} {sym}: {exc}")

        if bar_batch:
            con.executemany(
                "INSERT OR IGNORE INTO bars "
                "(symbol,market,interval,open_time_ms,open,high,low,close,volume,"
                "close_time_ms,quote_volume,trades,taker_buy_base,taker_buy_quote) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                bar_batch,
            )
        if fund_batch:
            con.executemany(
                "INSERT OR IGNORE INTO funding "
                "(symbol,market,open_time_ms,funding_rate,mark_price,index_price) "
                "VALUES (?,?,?,?,?,?)",
                fund_batch,
            )
        con.commit()
        print(f"Monthly archives done: {ok_cnt}/{len(jobs)} ok | bars+={len(bar_batch)} funding+={len(fund_batch)}")

        # 2. Daily metrics (hourly-sampled oi_usd & long_short) for 2024-01-01..2026-11-30
        d0 = dt.date(2024, 1, 1)
        d1 = dt.date(2026, 11, 30)
        days: list[str] = []
        cur = d0
        while cur <= d1:
            days.append(cur.strftime("%Y-%m-%d"))
            cur += dt.timedelta(days=1)

        met_jobs = [
            (sym, ds, f"{BASE}/futures/um/daily/metrics/{sym}/{sym}-metrics-{ds}.zip")
            for sym in FUT_SYMS
            for ds in days
        ]
        # Skip already-present days (idempotent resume)
        existing = set(
            con.execute(
                "SELECT symbol, CAST(day_ms / 86400000 AS INT) FROM metrics_daily"
            ).fetchall()
        )
        met_jobs_todo = []
        for sym, ds, url in met_jobs:
            d_epoch = int(dt.datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() // 86400)
            if (sym, d_epoch) not in existing:
                met_jobs_todo.append((sym, ds, url))
        print(f"Metrics daily zips to fetch: {len(met_jobs_todo)} (skipping {len(met_jobs)-len(met_jobs_todo)} cached)")

        met_batch: list[tuple] = []
        met_ok = 0
        with cf.ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_fetch, client, url): sym for sym, _ds, url in met_jobs_todo}
            for i, fut in enumerate(cf.as_completed(futs), 1):
                sym = futs[fut]
                raw = fut.result()
                if not raw:
                    continue
                met_ok += 1
                try:
                    met_batch.extend(_parse_metrics_zip(raw, sym))
                except Exception:  # noqa: BLE001
                    pass
                if len(met_batch) >= 5000:
                    con.executemany(
                        "INSERT OR IGNORE INTO metrics_daily "
                        "(symbol,market,day_ms,oi_usd,long_short,source) VALUES (?,?,?,?,?,?)",
                        met_batch,
                    )
                    con.commit()
                    met_batch.clear()
                if i % 800 == 0:
                    print(f"  metrics progress: {i}/{len(met_jobs_todo)} ({met_ok} ok)")

        if met_batch:
            con.executemany(
                "INSERT OR IGNORE INTO metrics_daily "
                "(symbol,market,day_ms,oi_usd,long_short,source) VALUES (?,?,?,?,?,?)",
                met_batch,
            )
            con.commit()
        print(f"Metrics done: {met_ok}/{len(met_jobs_todo)} ok")

    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
