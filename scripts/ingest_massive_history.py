#!/usr/bin/env python3
"""Massive-history ingest into the local data lake (app/data_lake.py).

    scripts/ingest_massive_history.py --profile standard --dry-run
    scripts/ingest_massive_history.py --profile deep --symbols BTCUSDT,ETHUSDT
    scripts/ingest_massive_history.py --profile max --intervals 1m,1h

Sources (binance public data — keyless, no account):
  spot  monthly klines …/spot/monthly/klines/{SYM}/{INT}/{SYM}-{INT}-{YYYY-MM}.zip
        + .CHECKSUM (SHA-256) verified before anything touches SQLite
  fut UM monthly …/futures/um/monthly/{klines,fundingRate,indexPriceKlines}/…
  fut UM daily  …/futures/um/daily/metrics/…        (OI / long-short)
  PAXGUSDT has NO USDⓈ-M future — those rungs are recorded as skipped
  'n/a', never silently omitted.

Honesty rules:
  * every artefact lands via resumable .part + atomic rename;
  * every artefact gets a manifest row (checksum, rows, first/last UTC);
  * P11_MAX_HIST_MONTHS / P11_DISK_CAP_GB are hard caps;
  * offline (air-gapped): prints SKIP per artefact with the transport
    error, exits 0, and never fabricates a bar.

Stdlib only for the data path (zipfile/csv/gzip/sqlite3/hashlib).
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import data_lake as dl


def month_keys(n: int) -> list[str]:
    """Last ``n`` completed months, oldest first: ['YYYY-MM', …]."""
    out: list[str] = []
    y, m = dt.datetime.now(dt.UTC).year, dt.datetime.now(
        dt.UTC).month
    for _ in range(max(1, n)):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y:04d}-{m:02d}")
    return list(reversed(out))


def day_keys(n: int) -> list[str]:
    out: list[str] = []
    d = dt.datetime.now(dt.UTC).date() - dt.timedelta(days=1)
    for _ in range(max(1, n)):
        out.append(d.isoformat())
        d -= dt.timedelta(days=1)
    return list(reversed(out))


def fetch_bytes(url: str, dest: str) -> tuple[bool, str]:
    ok, status = dl.resumable_download(url, dest)
    return ok, status


def load_artifact(path: str) -> bytes | None:
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        return None


def ingest_spot(conn, args, months, log) -> dict:
    stats = {"ok": 0, "skipped": 0, "failed": 0, "rows_new": 0}
    for sym in args.symbols:
        for iv in args.intervals:
            for month in months:
                base = (f"{dl.SPOT_BASE}/klines/{sym}/{iv}/"
                        f"{sym}-{iv}-{month}")
                period = month
                if args.dry_run:
                    log(f"[dry-run] spot {sym} {iv} {month}: "
                        f"{base}.zip + .CHECKSUM")
                    stats["ok"] += 1
                    continue
                if not dl.cap_ok():
                    log(f"[cap] disk cap reached — stopping before "
                        f"{sym} {iv} {month}")
                    stats["failed"] += 1
                    return stats
                cache = os.path.join(dl.lake_dir(), "zips")
                os.makedirs(cache, exist_ok=True)
                zip_path = os.path.join(
                    cache, f"{sym}-{iv}-{month}.zip")
                ok, status = fetch_bytes(base + ".zip", zip_path)
                if not ok:
                    log(f"[skip] spot {sym} {iv} {month}: {status}")
                    stats["skipped"] += 1
                    continue
                cs_path = zip_path + ".CHECKSUM"
                checksum = None
                ok_cs, cs_status = fetch_bytes(base + ".CHECKSUM", cs_path)
                if ok_cs:
                    sidecar = load_artifact(cs_path)
                    checksum = dl.parse_checksum_sidecar(
                        sidecar.decode("utf-8", "replace") if sidecar else "")
                else:
                    log(f"[warn] no .CHECKSUM for {sym} {iv} {month}: "
                        f"{cs_status} — recorded 'unverified'")
                blob = load_artifact(zip_path)
                if blob is None:
                    stats["failed"] += 1
                    continue
                if checksum and dl.verify_checksum(blob, checksum) is False:
                    log(f"[reject] {sym} {iv} {month}: SHA-256 mismatch — "
                        f"corrupt download never enters the lake")
                    try:
                        os.remove(zip_path)
                    except OSError:
                        pass
                    stats["failed"] += 1
                    continue
                try:
                    rows = dl.parse_klines_zip(blob)
                except Exception as exc:       # noqa: BLE001 — status text
                    log(f"[reject] {sym} {iv} {month}: unreadable zip "
                        f"({type(exc).__name__})")
                    stats["failed"] += 1
                    continue
                res = dl.ingest_klines(
                    conn, symbol=sym, market="spot", interval=iv,
                    rows=rows, source="binance.vision", period=period,
                    checksum=checksum,
                    status="ok" if checksum else "unverified")
                stats["rows_new"] += res["rows_new"]
                stats["ok"] += 1
                log(f"[ok] spot {sym} {iv} {month}: {res['rows_total']} rows"
                    f" (+{res['rows_new']} new)"
                    f" {dl._iso(res['first_ms'])} -> {dl._iso(res['last_ms'])}")
    return stats


def ingest_futures(conn, args, months, days, log) -> dict:
    stats = {"ok": 0, "skipped": 0, "failed": 0, "rows_new": 0,
             "n_a": 0}
    for sym in args.symbols:
        if sym in dl.FUTURES_UNLISTED:
            note = "n/a — no USDⓈ-M future for this symbol"
            if args.dry_run:
                log(f"[dry-run] futures {sym}: {note}")
            else:
                dl.skip_manifest(conn, symbol=sym, market="futures_um",
                                 kind="klines_monthly", period="all",
                                 note=note)
                dl.skip_manifest(conn, symbol=sym, market="futures_um",
                                 kind="fundingRate", period="all",
                                 note=note)
                dl.skip_manifest(conn, symbol=sym, market="futures_um",
                                 kind="metrics_daily", period="all",
                                 note=note)
                log(f"[n/a] futures {sym}: {note} (recorded in manifest)")
            stats["n_a"] += 1
            continue
        for iv in args.intervals:
            for month in months:
                base = (f"{dl.FUT_BASE}/monthly/klines/{sym}/{iv}/"
                        f"{sym}-{iv}-{month}")
                if args.dry_run:
                    log(f"[dry-run] fut-klines {sym} {iv} {month}")
                    stats["ok"] += 1
                    continue
                if not dl.cap_ok():
                    log("[cap] disk cap reached — stopping")
                    stats["failed"] += 1
                    return stats
                cache = os.path.join(dl.lake_dir(), "zips")
                os.makedirs(cache, exist_ok=True)
                zip_path = os.path.join(
                    cache, f"fut-{sym}-{iv}-{month}.zip")
                ok, status = fetch_bytes(base + ".zip", zip_path)
                if not ok:
                    log(f"[skip] fut-klines {sym} {iv} {month}: {status}")
                    stats["skipped"] += 1
                    continue
                cs_path = zip_path + ".CHECKSUM"
                checksum = None
                if fetch_bytes(base + ".CHECKSUM", cs_path)[0]:
                    sidecar = load_artifact(cs_path)
                    checksum = dl.parse_checksum_sidecar(
                        sidecar.decode("utf-8", "replace") if sidecar else "")
                blob = load_artifact(zip_path)
                if blob is None:
                    stats["failed"] += 1
                    continue
                if checksum and dl.verify_checksum(blob, checksum) is False:
                    log(f"[reject] fut-klines {sym} {iv} {month}: "
                        f"SHA-256 mismatch")
                    stats["failed"] += 1
                    continue
                try:
                    rows = dl.parse_klines_zip(blob)
                except Exception as exc:       # noqa: BLE001
                    log(f"[reject] fut-klines {sym} {iv} {month}: "
                        f"{type(exc).__name__}")
                    stats["failed"] += 1
                    continue
                res = dl.ingest_klines(
                    conn, symbol=sym, market="futures_um", interval=iv,
                    rows=rows, source="binance.vision", period=month,
                    checksum=checksum)
                stats["rows_new"] += res["rows_new"]
                stats["ok"] += 1
        # fundingRate (monthly, no interval dimension)
        import io as _io, zipfile as _zf
        def _zip_text(blob: bytes) -> str:
            with _zf.ZipFile(_io.BytesIO(blob)) as z:
                for n in z.namelist():
                    if not n.endswith("/"):
                        return z.read(n).decode("utf-8", errors="replace")
            return ""
        for month in months:
            base = (f"{dl.FUT_BASE}/monthly/fundingRate/{sym}/"
                    f"{sym}-fundingRate-{month}")
            if args.dry_run:
                log(f"[dry-run] funding {sym} {month}")
                continue
            cache = os.path.join(dl.lake_dir(), "zips")
            gz_path = os.path.join(cache, f"fut-{sym}-funding-{month}.zip")
            ok, status = fetch_bytes(base + ".zip", gz_path)
            if not ok:
                log(f"[skip] funding {sym} {month}: {status}")
                stats["skipped"] += 1
                continue
            blob = load_artifact(gz_path)
            if blob is None:
                stats["failed"] += 1
                continue
            try:
                rows = dl.parse_funding_csv(_zip_text(blob))
            except Exception as exc:           # noqa: BLE001
                log(f"[reject] funding {sym} {month}: {type(exc).__name__}")
                stats["failed"] += 1
                continue
            res = dl.ingest_funding(conn, symbol=sym, rows=rows,
                                    source="binance.vision", period=month)
            stats["rows_new"] += res["rows_new"]
            stats["ok"] += 1
        # daily metrics (OI / long-short), .zip
        for day in days:
            base = (f"{dl.FUT_BASE}/daily/metrics/{sym}/"
                    f"{sym}-metrics-{day}")
            if args.dry_run:
                log(f"[dry-run] metrics {sym} {day}")
                continue
            cache = os.path.join(dl.lake_dir(), "zips")
            gz_path = os.path.join(
                cache, f"fut-{sym}-metrics-{day}.zip")
            ok, status = fetch_bytes(base + ".zip", gz_path)
            if not ok:
                log(f"[skip] metrics {sym} {day}: {status}")
                stats["skipped"] += 1
                continue
            blob = load_artifact(gz_path)
            if blob is None:
                stats["failed"] += 1
                continue
            try:
                rows = dl.parse_metrics_csv(_zip_text(blob))
            except Exception as exc:           # noqa: BLE001
                log(f"[reject] metrics {sym} {day}: {type(exc).__name__}")
                stats["failed"] += 1
                continue
            res = dl.ingest_metrics(conn, symbol=sym, rows=rows,
                                    source="binance.vision", period=day)
            stats["rows_new"] += res["rows_new"]
            stats["ok"] += 1
    return stats


def gap_fill(conn, args, log) -> dict:
    total = {"filled": 0, "failed": 0}
    for sym in args.symbols:
        for iv in args.intervals:
            gaps = dl.detect_gaps(conn, symbol=sym, market="spot",
                                  interval=iv)
            if gaps:
                dl.record_gaps(conn, symbol=sym, market="spot",
                               interval=iv, gaps=gaps)
                log(f"[gaps] spot {sym} {iv}: {len(gaps)} gap(s) recorded")
            if args.dry_run:
                continue
            res = dl.fill_gaps_rest(conn, symbol=sym, market="spot",
                                    interval=iv)
            total["filled"] += res["filled"]
            total["failed"] += res["failed"]
    return total


def current_month_daily_keys() -> list[str]:
    """Completed UTC days of the current incomplete month (01..yesterday)."""
    today = dt.datetime.now(dt.UTC).date()
    start = today.replace(day=1)
    out: list[str] = []
    cur = start
    while cur < today:
        out.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return out


def ingest_spot_daily(conn, args, daily_keys: list[str], log) -> dict:
    stats = {"ok": 0, "skipped": 0, "failed": 0, "rows_new": 0}
    daily_base = "https://data.binance.vision/data/spot/daily/klines"
    for sym in args.symbols:
        for iv in args.intervals:
            for day in daily_keys:
                base = f"{daily_base}/{sym}/{iv}/{sym}-{iv}-{day}"
                if args.dry_run:
                    log(f"[dry-run] spot-daily {sym} {iv} {day}: {base}.zip")
                    stats["ok"] += 1
                    continue
                if not dl.cap_ok():
                    log(f"[cap] disk cap reached before daily {sym} {iv} {day}")
                    stats["failed"] += 1
                    return stats
                cache = os.path.join(dl.lake_dir(), "zips_daily")
                os.makedirs(cache, exist_ok=True)
                zip_path = os.path.join(cache, f"{sym}-{iv}-{day}.zip")
                ok, status = fetch_bytes(base + ".zip", zip_path)
                if not ok:
                    stats["skipped"] += 1
                    continue
                blob = load_artifact(zip_path)
                if blob is None:
                    stats["failed"] += 1
                    continue
                checksum = None
                cs_path = zip_path + ".CHECKSUM"
                ok_cs, _ = fetch_bytes(base + ".CHECKSUM", cs_path)
                if ok_cs:
                    sidecar = load_artifact(cs_path)
                    checksum = dl.parse_checksum_sidecar(
                        sidecar.decode("utf-8", "replace") if sidecar else "")
                if checksum and dl.verify_checksum(blob, checksum) is False:
                    log(f"[reject] spot-daily {sym} {iv} {day}: SHA-256 mismatch")
                    try:
                        os.remove(zip_path)
                    except OSError:
                        pass
                    stats["failed"] += 1
                    continue
                try:
                    rows = dl.parse_klines_zip(blob)
                except Exception as exc:       # noqa: BLE001
                    log(f"[reject] spot-daily {sym} {iv} {day}: {type(exc).__name__}")
                    stats["failed"] += 1
                    continue
                res = dl.ingest_klines(
                    conn, symbol=sym, market="spot", interval=iv,
                    rows=rows, source="binance.vision-daily", period=day,
                    checksum=checksum,
                    status="ok" if checksum else "unverified")
                stats["rows_new"] += res["rows_new"]
                stats["ok"] += 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=("standard", "deep", "max"),
                    default="standard")
    ap.add_argument("--days", type=int, default=0,
                    help="minimum recent days override (0 = profile months + current month daily)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--symbols", default=",".join(dl.LAKE_SYMBOLS),
                    help="comma-separated (default: the lake set)")
    ap.add_argument("--intervals", default=",".join(dl.SPOT_INTERVALS),
                    help="comma-separated (default: 1m,5m,15m,1h)")
    ap.add_argument("--market", choices=("spot", "futures", "both"),
                    default="both")
    ap.add_argument("--no-gap-fill", action="store_true")
    args = ap.parse_args()
    args.symbols = [s.strip().upper() for s in args.symbols.split(",")
                    if s.strip()]
    args.intervals = [s.strip() for s in args.intervals.split(",")
                      if s.strip()]

    def log(msg: str) -> None:
        print(msg, flush=True)

    months_n = dl.max_hist_months(args.profile)
    if args.days and args.days > 0:
        months_n = max(months_n, (args.days + 27) // 28)
    months = month_keys(months_n)
    days = day_keys(max(dl.max_hist_days(args.profile), args.days or 0))
    cur_daily = current_month_daily_keys()
    log(f"[plan] profile={args.profile} months={len(months)} "
        f"({months[0]}..{months[-1]}) cur_month_days={len(cur_daily)} days={len(days)} "
        f"symbols={','.join(args.symbols)} "
        f"intervals={','.join(args.intervals)} "
        f"disk_cap={dl.disk_cap_bytes() / 1e9:.1f}GB "
        f"dry_run={args.dry_run}")
    if args.dry_run:
        if args.market in ("spot", "both"):
            ingest_spot(conn=None, args=args, months=months, log=log)
            ingest_spot_daily(conn=None, args=args, daily_keys=cur_daily, log=log)
        if args.market in ("futures", "both"):
            ingest_futures(conn=None, args=args, months=months, days=days,
                           log=log)
        log("[dry-run] nothing was written")
        return 0

    conn = dl.connect()
    t0 = time.time()
    try:
        spot = (ingest_spot(conn, args, months, log)
                if args.market in ("spot", "both") else {})
        spot_daily = (ingest_spot_daily(conn, args, cur_daily, log)
                      if args.market in ("spot", "both") and cur_daily else {})
        fut = (ingest_futures(conn, args, months, days, log)
               if args.market in ("futures", "both") else {})
        gaps = (gap_fill(conn, args, log)
                if not args.no_gap_fill else {"filled": 0, "failed": 0})
    finally:
        st = dl.status_payload(conn)
        conn.close()
    log(f"[done] spot={spot} spot_daily={spot_daily} futures={fut} gaps={gaps} "
        f"elapsed={time.time() - t0:.1f}s")
    log(f"[lake] bars={st['bars']} funding={st['funding_rows']} "
        f"metrics={st['metrics_rows']} manifest={st['manifest_rows']} "
        f"(skipped={st['manifest_skipped']}) "
        f"pending_gaps={st['pending_gaps']} "
        f"has_30d={st.get('has_30d')} "
        f"disk={st['disk_mb']}MB/{st['disk_cap_mb']}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
