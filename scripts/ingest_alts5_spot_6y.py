#!/usr/bin/env python3
"""Step 14 (A3): Fetch real 6Y Binance Vision spot 1h klines for EXTRA5 alts
(XRPUSDT, ADAUSDT, DOGEUSDT, AVAXUSDT, LINKUSDT) into gitignored research_basket.db
so HEDGE_MOE+CONF can be fairly evaluated on unseen alts WITH real spot-perp basis.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import io
import sqlite3
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RB_DB = ROOT / "data" / "market_store" / "research_basket.db"
SYMS = ("XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT")


def _months() -> list[tuple[int, int]]:
    out = []
    for y in range(2021, 2027):
        for m in range(1, 13):
            out.append((y, m))
    return out


def _fetch_month(args: tuple[str, int, int]) -> tuple[str, int, int, list[tuple]]:
    sym, y, m = args
    url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1h/{sym}-1h-{y}-{m:02d}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "P11-SpotIngest/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            blob = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return sym, y, m, []
        return sym, y, m, []
    except Exception:
        return sym, y, m, []

    rows = []
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as fh:
                reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
                for r in reader:
                    if not r or not r[0].isdigit():
                        continue
                    t_open = int(r[0])
                    # Binance spot klines from 2025-01 onward use microseconds (16 digits)!
                    if t_open > 10**14:
                        t_open //= 1000
                    t_close = int(r[6])
                    if t_close > 10**14:
                        t_close //= 1000
                    rows.append((
                        sym, "spot", "1h", t_open,
                        float(r[1]), float(r[2]), float(r[3]), float(r[4]),
                        float(r[5]), t_close, float(r[7]), int(float(r[8])),
                        float(r[9]), float(r[10]),
                    ))
    except Exception:
        return sym, y, m, []
    return sym, y, m, rows


def main() -> int:
    if not RB_DB.is_file():
        print(f"MISSING {RB_DB}")
        return 1
    con = sqlite3.connect(str(RB_DB))
    cols = [r[1] for r in con.execute("PRAGMA table_info(bars)").fetchall()]
    print(f"research_basket.db bars columns: {cols}", flush=True)

    tasks = [(s, y, m) for s in SYMS for y, m in _months()]
    print(f"Fetching {len(tasks)} monthly Binance Vision spot 1h zips...", flush=True)
    inserted: dict[str, int] = dict.fromkeys(SYMS, 0)
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        for sym, _y, _m, rows in ex.map(_fetch_month, tasks):
            if not rows:
                continue
            con.executemany(
                """INSERT OR IGNORE INTO bars (
                    symbol, market, interval, open_time_ms,
                    open, high, low, close, volume,
                    close_time_ms, quote_volume, trades,
                    taker_buy_base, taker_buy_quote
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                rows,
            )
            inserted[sym] += len(rows)
    con.commit()

    print("\n=== SPOT 1H BAR COUNTS IN research_basket.db ===")
    for s in SYMS:
        cnt, mn, mx = con.execute(
            "SELECT COUNT(*), MIN(open_time_ms), MAX(open_time_ms) FROM bars WHERE symbol=? AND market='spot' AND interval='1h'",
            (s,),
        ).fetchone()
        print(f"  {s:10s}: {cnt:6d} bars (fetched={inserted[s]:6d}) min={mn} max={mx}")
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
