#!/usr/bin/env python3
"""Phase 10B: Historical Binance bookDepth ingest + 3-source 1m & L2 orderbook verification.

Sources (all keyless public endpoints):
  1. data.binance.vision  -> futures/um/daily/bookDepth/<SYM>/<SYM>-bookDepth-YYYY-MM-DD.zip
     (aggregated into 1-minute depth snapshots at +/-0.2%, +/-1%, +/-2%, +/-5%)
  2. api.bybit.com        -> /v5/market/kline (1m) + /v5/market/orderbook (L2)
  3. www.okx.com          -> /api/v5/market/candles (1m) + /api/v5/market/books (L2)
  4. api.exchange.coinbase.com -> /products/<BASE>-USD/book?level=2 (4th web cross-check)

Outputs (all gitignored):
  - data/market_store/orderbook_3src.db (SQLite WAL)
  - data/orderbook_3src_verify.json (exact agreement % & mismatch report)

Policy: only flag cross-checked 1m candles/orderbooks as `verified=True` when
>= 80.0% of overlapping 1m bars agree within 15 bp across 3 independent venues.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "market_store" / "orderbook_3src.db"
VERIFY_JSON = ROOT / "data" / "orderbook_3src_verify.json"

CORE_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
OKX_MAP = {
    "BTCUSDT": "BTC-USDT-SWAP",
    "ETHUSDT": "ETH-USDT-SWAP",
    "SOLUSDT": "SOL-USDT-SWAP",
    "BNBUSDT": "BNB-USDT-SWAP",
}
CB_MAP = {
    "BTCUSDT": "BTC-USD",
    "ETHUSDT": "ETH-USD",
    "SOLUSDT": "SOL-USD",
}
UA = "P11-OrderbookVerify/1.0"
AGREE_BPS_TOL = 15.0
AGREE_MIN_PCT = 80.0


def _http_get(url: str, timeout: float = 15.0) -> bytes:
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=timeout) as resp:
        return bytes(resp.read())


def _init_db(con: sqlite3.Connection) -> None:
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        """CREATE TABLE IF NOT EXISTS book_depth_1m (
            symbol TEXT NOT NULL,
            ts_ms INTEGER NOT NULL,
            bid_02 REAL, ask_02 REAL,
            bid_1 REAL, ask_1 REAL,
            bid_2 REAL, ask_2 REAL,
            bid_5 REAL, ask_5 REAL,
            notional_bid_1 REAL, notional_ask_1 REAL,
            imbalance_02 REAL, imbalance_1 REAL, imbalance_5 REAL,
            PRIMARY KEY (symbol, ts_ms)
        )"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS cross_1m (
            venue TEXT NOT NULL,
            symbol TEXT NOT NULL,
            ts_ms INTEGER NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            PRIMARY KEY (venue, symbol, ts_ms)
        )"""
    )
    con.commit()


def _imb(bid: float, ask: float) -> float:
    tot = bid + ask
    if tot <= 1e-12:
        return 0.0
    return (bid - ask) / tot


def ingest_book_depth_days(con: sqlite3.Connection, days: int, symbols: tuple[str, ...]) -> dict[str, int]:
    today = dt.datetime.now(dt.UTC).date()
    counts: dict[str, int] = {}
    for sym in symbols:
        inserted = 0
        for d_off in range(2, days + 2):
            day = today - dt.timedelta(days=d_off)
            ds = day.isoformat()
            url = (
                f"https://data.binance.vision/data/futures/um/daily/bookDepth/"
                f"{sym}/{sym}-bookDepth-{ds}.zip"
            )
            try:
                raw = _http_get(url, timeout=20.0)
            except (HTTPError, URLError, TimeoutError):
                continue
            try:
                zf = zipfile.ZipFile(io.BytesIO(raw))
                name = zf.namelist()[0]
                text = zf.read(name).decode("utf-8", "replace")
            except (zipfile.BadZipFile, IndexError, OSError):
                continue
            # Bucket 30s snapshots into 1m averages
            buckets: dict[int, dict[str, list[float]]] = {}
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                ts_s = row.get("timestamp", "")
                try:
                    t = dt.datetime.strptime(ts_s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.UTC)
                    min_ms = (int(t.timestamp()) // 60) * 60_000
                    pct = float(row["percentage"])
                    dep = float(row["depth"])
                    notional = float(row["notional"])
                except (KeyError, ValueError):
                    continue
                b = buckets.setdefault(min_ms, {})
                b.setdefault(f"{pct:.2f}_d", []).append(dep)
                if abs(abs(pct) - 1.0) < 0.05:
                    b.setdefault(f"{pct:.2f}_n", []).append(notional)

            batch = []
            for min_ms, b in sorted(buckets.items()):
                def avg(k: str, _b: dict[str, list[float]] = b) -> float:
                    xs = _b.get(k)
                    return sum(xs) / len(xs) if xs else 0.0

                b02, a02 = avg("-0.20_d"), avg("0.20_d")
                b1, a1 = avg("-1.00_d"), avg("1.00_d")
                b2, a2 = avg("-2.00_d"), avg("2.00_d")
                b5, a5 = avg("-5.00_d"), avg("5.00_d")
                nb1, na1 = avg("-1.00_n"), avg("1.00_n")
                batch.append((
                    sym, min_ms, b02, a02, b1, a1, b2, a2, b5, a5,
                    nb1, na1, _imb(b02, a02), _imb(b1, a1), _imb(b5, a5),
                ))
            if batch:
                con.executemany(
                    "INSERT OR REPLACE INTO book_depth_1m VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                con.commit()
                inserted += len(batch)
        counts[sym] = inserted
        print(f"  bookDepth {sym}: {inserted} 1m rows ingested", flush=True)
    return counts


def _fetch_binance_1m(sym: str, limit: int = 200) -> dict[int, tuple[float, float]]:
    url = f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=1m&limit={limit}"
    try:
        rows = json.loads(_http_get(url).decode())
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={sym}&interval=1m&limit={limit}"
        rows = json.loads(_http_get(url).decode())
    return {int(r[0]): (float(r[4]), float(r[5])) for r in rows}


def _fetch_bybit_1m(sym: str, limit: int = 200) -> dict[int, tuple[float, float]]:
    url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={sym}&interval=1&limit={limit}"
    data = json.loads(_http_get(url).decode())
    rows = (data.get("result") or {}).get("list") or []
    return {int(r[0]): (float(r[4]), float(r[5])) for r in rows}


def _fetch_okx_1m(sym: str, limit: int = 100) -> dict[int, tuple[float, float]]:
    inst = OKX_MAP[sym]
    url = f"https://www.okx.com/api/v5/market/candles?instId={inst}&bar=1m&limit={limit}"
    data = json.loads(_http_get(url).decode())
    rows = data.get("data") or []
    return {int(r[0]): (float(r[4]), float(r[5])) for r in rows}


def _live_l2_mid_and_imb(venue: str, sym: str) -> dict[str, float | str] | None:
    try:
        if venue == "binance":
            d = json.loads(_http_get(f"https://data-api.binance.vision/api/v3/depth?symbol={sym}&limit=20").decode())
            bids = [(float(p), float(q)) for p, q in d["bids"]]
            asks = [(float(p), float(q)) for p, q in d["asks"]]
        elif venue == "bybit":
            d = json.loads(_http_get(f"https://api.bybit.com/v5/market/orderbook?category=linear&symbol={sym}&limit=20").decode())
            r = d["result"]
            bids = [(float(p), float(q)) for p, q in r["b"]]
            asks = [(float(p), float(q)) for p, q in r["a"]]
        elif venue == "okx":
            d = json.loads(_http_get(f"https://www.okx.com/api/v5/market/books?instId={OKX_MAP[sym]}&sz=20").decode())
            r = d["data"][0]
            bids = [(float(p), float(q)) for p, q, *_ in r["bids"]]
            asks = [(float(p), float(q)) for p, q, *_ in r["asks"]]
        elif venue == "coinbase" and sym in CB_MAP:
            d = json.loads(_http_get(f"https://api.exchange.coinbase.com/products/{CB_MAP[sym]}/book?level=2").decode())
            bids = [(float(p), float(q)) for p, q, *_ in d["bids"][:20]]
            asks = [(float(p), float(q)) for p, q, *_ in d["asks"][:20]]
        else:
            return None
        if not bids or not asks:
            return None
        mid = 0.5 * (bids[0][0] + asks[0][0])
        bv = sum(q for _, q in bids)
        av = sum(q for _, q in asks)
        return {"venue": venue, "mid": mid, "spread_bp": (asks[0][0] - bids[0][0]) / mid * 10_000.0, "imb20": _imb(bv, av)}
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError, ZeroDivisionError):
        return None


def cross_check_3_sources(con: sqlite3.Connection, symbols: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sym in symbols:
        try:
            bn = _fetch_binance_1m(sym, 100)
            bb = _fetch_bybit_1m(sym, 100)
            ox = _fetch_okx_1m(sym, 100)
        except Exception as exc:
            out[sym] = {"ok": False, "error": repr(exc)}
            continue

        batch = []
        for venue, mp in (("binance", bn), ("bybit", bb), ("okx", ox)):
            for t, (c, v) in mp.items():
                batch.append((venue, sym, t, c, v))
        con.executemany("INSERT OR REPLACE INTO cross_1m VALUES (?,?,?,?,?)", batch)
        con.commit()

        common = sorted(set(bn) & set(bb) & set(ox))
        agree = 0
        max_bps = 0.0
        sum_bps = 0.0
        for t in common:
            cs = (bn[t][0], bb[t][0], ox[t][0])
            med = sorted(cs)[1]
            if med <= 0:
                continue
            disp = max(abs(x - med) / med * 10_000.0 for x in cs)
            max_bps = max(max_bps, disp)
            sum_bps += disp
            if disp <= AGREE_BPS_TOL:
                agree += 1
        agree_pct = (agree / len(common) * 100.0) if common else 0.0
        mean_bps = (sum_bps / len(common)) if common else math.nan

        l2_list = [x for x in (_live_l2_mid_and_imb(v, sym) for v in ("binance", "bybit", "okx", "coinbase")) if x is not None]
        l2_mids = [float(x["mid"]) for x in l2_list]
        l2_agree_pct = 0.0
        if len(l2_mids) >= 3:
            med_m = sorted(l2_mids)[len(l2_mids) // 2]
            ok_m = sum(1 for m in l2_mids if med_m > 0 and abs(m - med_m) / med_m * 10_000.0 <= 25.0)
            l2_agree_pct = ok_m / len(l2_mids) * 100.0

        out[sym] = {
            "ok": True,
            "overlap_bars_1m": len(common),
            "agree_within_15bp_pct": round(agree_pct, 2),
            "mismatch_pct": round(100.0 - agree_pct, 2),
            "mean_disp_bp": round(mean_bps, 2) if math.isfinite(mean_bps) else None,
            "max_disp_bp": round(max_bps, 2),
            "verified_ge_80pct": bool(agree_pct >= AGREE_MIN_PCT and len(common) >= 50),
            "l2_venues_responded": len(l2_list),
            "l2_mid_agree_25bp_pct": round(l2_agree_pct, 2),
            "l2_snapshots": l2_list,
        }
        print(
            f"  verify {sym}: overlap={len(common)} bars | 3-src agree={agree_pct:.1f}% "
            f"(disp={mean_bps:.2f}bp) | L2 venues={len(l2_list)} ({l2_agree_pct:.0f}%)",
            flush=True,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30, help="Days of Binance bookDepth daily ZIPs to ingest")
    args = ap.parse_args()

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH))
    _init_db(con)
    print(f"Phase 10B: ingesting {args.days}d Binance bookDepth + 3-venue 1m/L2 verification...", flush=True)
    bd_counts = ingest_book_depth_days(con, args.days, CORE_SYMS)
    verify = cross_check_3_sources(con, CORE_SYMS)
    con.close()

    report = {
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "ts": time.time(),
        "days_requested": args.days,
        "agree_rule": f">= {AGREE_MIN_PCT}% overlap within {AGREE_BPS_TOL} bp across Binance + Bybit + OKX",
        "book_depth_1m_rows": bd_counts,
        "cross_check": verify,
        "all_verified": all(bool(v.get("verified_ge_80pct")) for v in verify.values()),
    }
    VERIFY_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {VERIFY_JSON} (all_verified={report['all_verified']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
