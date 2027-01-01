"""Local market-data lake (2026-12 mandate): SQLite WAL under
``data/market_store/`` (gitignored — never commit gigabytes).

Design contract
---------------
* One WAL-mode SQLite database, standard library only (sqlite3/zipfile/
  csv/gzip/hashlib) — no ORM, no numpy.
* Every bar is indexed by ``(symbol, market, interval, open_time_ms)``;
  inserts are idempotent (``INSERT OR IGNORE``), so a re-ingest or a
  crash mid-import never double-counts.
* A ``manifest`` row per downloaded artefact records its checksum, row
  counts, first/last open time (UTC) and detected gaps — the audit
  trail for "what is actually in the lake".
* Resumable downloads land as ``.part`` next to the cache zip and are
  renamed atomically; ``.CHECKSUM`` SHA-256 sidecars are verified before
  anything touches SQLite.
* Caps: ``P11_MAX_HIST_MONTHS`` (history depth) and ``P11_DISK_CAP_GB``
  (hard disk stop). A cap is never silently crossed.
* Offline honesty: with no network and an empty lake, every consumer
  reports "no lake data" — never fabricated bars.

Sources (binance public data, keyless):
  spot  monthly klines : data.binance.vision/data/spot/monthly/klines/…
  fut UM monthly       : …/futures/um/monthly/{klines,fundingRate,
                         indexPriceKlines}/…
  fut UM daily metrics : …/futures/um/daily/metrics/…  (OI / long-short)
  tail gap-fill        : data-api.binance.vision/api/v3/klines (limit
                         1000, 10 s timeout, 429 backoff), with the
                         app.venues probe ladder as fallback on 451 or
                         transport errors.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import csv
import gzip
import hashlib
import io
import itertools
import json
import os
import sqlite3
import threading
import time
import zipfile
from collections.abc import Iterable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE_DIR = os.path.join(ROOT, "data", "market_store")
DB_NAME = "lake.db"

# ── symbols / intervals (the mandate's exact set) ─────────────────────
LAKE_SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "PAXGUSDT")
# PAXGUSDT has no USDⓈ-M future — the futures rungs must skip it "n/a"
FUTURES_UNLISTED = {"PAXGUSDT"}


def canonical_symbol(symbol: str) -> str:
    """Normalize bare tickers (BTC) and pairs (BTCUSDT) to one canonical key."""
    s = str(symbol or "").strip().upper().replace("-", "").replace("/", "")
    if not s:
        return s
    if s in ("BTC", "ETH", "BNB", "SOL", "PAXG"):
        return f"{s}USDT"
    return s
SPOT_INTERVALS = ("1m", "5m", "15m", "1h")
FUT_KLINES = ("1m", "5m", "15m", "1h")
FUT_SERIES = ("klines", "fundingRate", "indexPriceKlines")

SPOT_BASE = "https://data.binance.vision/data/spot/monthly"
FUT_BASE = "https://data.binance.vision/data/futures/um"
REST_KLINES = "https://data-api.binance.vision/api/v3/klines"
REST_LIMIT = 1000
REST_TIMEOUT_S = 10.0
REST_BACKOFF_S = (1.0, 2.0, 4.0)      # 429 / transient

PROFILE_MONTHS = {"standard": 3, "deep": 12, "max": 36}
PROFILE_DAILY = {"standard": 7, "deep": 30, "max": 90}

_WRITE_LOCK = threading.RLock()


# ── env caps ──────────────────────────────────────────────────────────
def max_hist_months(profile: str = "standard") -> int:
    raw = os.environ.get("P11_MAX_HIST_MONTHS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return PROFILE_MONTHS.get(profile, 3)


def max_hist_days(profile: str = "standard") -> int:
    return PROFILE_DAILY.get(profile, 7)


def disk_cap_bytes() -> int:
    raw = os.environ.get("P11_DISK_CAP_GB", "").strip()
    try:
        gb = float(raw) if raw else 2.0
    except ValueError:
        gb = 2.0
    # floor 64 MB — a nonsense tiny value must not disable the cap logic
    return max(64 * 1024 * 1024, int(gb * (1024 ** 3)))


def lake_dir() -> str:
    os.makedirs(LAKE_DIR, exist_ok=True)
    return LAKE_DIR


def db_path() -> str:
    return os.path.join(lake_dir(), DB_NAME)


def disk_bytes() -> int:
    total = 0
    for base, _dirs, files in os.walk(lake_dir()):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError as _sexc:
                _silence_rec("data_lake:119", _sexc)
    return total


def cap_ok(extra_bytes: int = 0) -> bool:
    """True when the lake can take ``extra_bytes`` more without crossing
    the disk cap. A cap is a STOP, not a warning."""
    return disk_bytes() + int(extra_bytes) <= disk_cap_bytes()


# ── schema ────────────────────────────────────────────────────────────
SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    symbol           TEXT    NOT NULL,
    market           TEXT    NOT NULL,
    interval         TEXT    NOT NULL,
    open_time_ms     INTEGER NOT NULL,
    open             REAL,
    high             REAL,
    low              REAL,
    close            REAL,
    volume           REAL,
    close_time_ms    INTEGER,
    quote_volume     REAL,
    trades           INTEGER,
    taker_buy_base   REAL,
    taker_buy_quote  REAL,
    PRIMARY KEY (symbol, market, interval, open_time_ms)
);
CREATE INDEX IF NOT EXISTS bars_open_time
    ON bars (symbol, market, interval, open_time_ms);

CREATE TABLE IF NOT EXISTS funding (
    symbol        TEXT    NOT NULL,
    market        TEXT    NOT NULL,
    open_time_ms  INTEGER NOT NULL,
    funding_rate  REAL,
    mark_price    REAL,
    index_price   REAL,
    PRIMARY KEY (symbol, market, open_time_ms)
);

CREATE TABLE IF NOT EXISTS metrics_daily (
    symbol      TEXT    NOT NULL,
    market      TEXT    NOT NULL,
    day_ms      INTEGER NOT NULL,
    oi_usd      REAL,
    long_short  REAL,
    source      TEXT,
    PRIMARY KEY (symbol, market, day_ms)
);

CREATE TABLE IF NOT EXISTS manifest (
    id          INTEGER PRIMARY KEY,
    symbol      TEXT    NOT NULL,
    market      TEXT    NOT NULL,
    interval    TEXT,
    kind        TEXT    NOT NULL,
    period      TEXT    NOT NULL,
    source      TEXT,
    checksum    TEXT,
    rows_total  INTEGER DEFAULT 0,
    rows_new    INTEGER DEFAULT 0,
    first_ms    INTEGER,
    last_ms     INTEGER,
    gaps        TEXT,
    status      TEXT    NOT NULL,
    note        TEXT,
    fetched_at  REAL
);

CREATE TABLE IF NOT EXISTS gaps (
    id          INTEGER PRIMARY KEY,
    symbol      TEXT    NOT NULL,
    market      TEXT    NOT NULL,
    interval    TEXT    NOT NULL,
    start_ms    INTEGER NOT NULL,
    end_ms      INTEGER NOT NULL,
    status      TEXT    NOT NULL DEFAULT 'pending',
    note        TEXT,
    detected_at REAL,
    filled_at   REAL
);

CREATE TABLE IF NOT EXISTS trade_sizes (
    symbol     TEXT    NOT NULL,
    market     TEXT    NOT NULL,
    bucket_ms  INTEGER NOT NULL,
    n_trades   INTEGER NOT NULL,
    sum_size   REAL,
    max_size   REAL,
    PRIMARY KEY (symbol, market, bucket_ms)
);
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    """WAL-mode connection (the lake is read by HTTP handlers while the
    ingest worker writes — WAL keeps both honest)."""
    p = path or db_path()
    if p != ":memory:":
        os.makedirs(os.path.dirname(p), exist_ok=True)
    conn = sqlite3.connect(p, timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    ensure_schema(conn)
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


# ── checksums / resumable downloads ───────────────────────────────────
def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_checksum(data: bytes, checksum: str | None) -> bool | None:
    """True/False when a checksum was published, None when it was not.

    A published mismatch is a HARD failure — corrupt market data must
    never enter the lake."""
    if not checksum:
        return None
    want = checksum.strip().strip('"').lower()
    if ":" in want:                      # "sha256:<hex>" style
        want = want.split(":", 1)[1]
    return sha256_hex(data) == want


def parse_checksum_sidecar(text: str) -> str | None:
    """A .CHECKSUM file is a checksum line for its artefact ("<hex> name"
    or bare hex)."""
    for line in str(text or "").splitlines():
        token = line.strip().split()[0] if line.strip() else ""
        if len(token) == 64 and all(c in "0123456789abcdefABCDEF"
                                    for c in token):
            return token.lower()
    return None


def resumable_download(url: str, dest: str, *, opener=None,
                       timeout: float = 30.0,
                       retries: int = 2,
                       sleep=time.sleep) -> tuple[bool, str]:
    """Fetch ``url`` to ``dest`` via a resumable ``.part`` + atomic
    rename. Returns (ok, status). ``opener(url, headers, timeout)`` is
    injectable for mocked-HTTP tests."""
    tmp = dest + ".part"
    opener = opener or _urllib_opener
    last_status = ""
    for attempt in range(max(1, retries + 1)):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            fh = opener(url, headers, timeout)
            status = int(getattr(fh, "status", 200) or 200)
            headers_resp = getattr(fh, "headers", None) or {}
            content_range = ""
            if hasattr(headers_resp, "get"):
                content_range = str(headers_resp.get("Content-Range") or headers_resp.get("content-range") or "")
            if status == 206 and have:
                if content_range and not content_range.lower().startswith(f"bytes {have}-"):
                    # Server returned a mismatched range — restart cleanly instead of corrupting
                    try:
                        os.remove(tmp)
                    except OSError as _sexc:
                        _silence_rec("data_lake:289", _sexc)
                    last_status = f"bad Content-Range: {content_range[:40]}"
                    if attempt < retries:
                        sleep(REST_BACKOFF_S[min(attempt, len(REST_BACKOFF_S) - 1)])
                        continue
                    return False, last_status
                mode = "ab"
            elif status == 200:
                mode = "wb"
                have = 0
            elif status == 416 and have:
                if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
                    os.replace(tmp, dest)
                    return True, "HTTP 416 part complete"
                return False, "HTTP 416 empty partial file"
            elif status in (429, 500, 502, 503, 504) and attempt < retries:
                last_status = f"HTTP {status}"
                sleep(REST_BACKOFF_S[min(attempt, len(REST_BACKOFF_S) - 1)])
                continue
            else:
                if status in (400, 404, 410) and os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError as _sexc:
                        _silence_rec("data_lake:313", _sexc)
                return False, f"HTTP {status}"
            with open(tmp, mode) as out:
                while True:
                    if not hasattr(fh, "read"):
                        break
                    try:
                        chunk = fh.read(65536)
                        zero_arg = False
                    except TypeError:
                        chunk = fh.read()
                        zero_arg = True
                    if not chunk:
                        break
                    out.write(chunk)
                    if zero_arg or getattr(fh, "_one_shot", False):
                        break
            os.replace(tmp, dest)
            return True, ("HTTP 206 resumed" if have else "HTTP 200")
        except Exception as exc:                   # noqa: BLE001 — status text
            code = getattr(exc, "code", None)
            if code in (429, 500, 502, 503, 504) and attempt < retries:
                last_status = f"HTTP {code}"
                sleep(REST_BACKOFF_S[min(attempt, len(REST_BACKOFF_S) - 1)])
                continue
            if code in (400, 404, 410) and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError as _sexc:
                    _silence_rec("data_lake:342", _sexc)
            if code:
                return False, f"HTTP {code}"
            last_status = f"{type(exc).__name__}: {str(exc)[:80]}"
            if attempt < retries:
                sleep(REST_BACKOFF_S[min(attempt, len(REST_BACKOFF_S) - 1)])
                continue
    return False, last_status or "download failed"


def _urllib_opener(url: str, headers: dict, timeout: float):
    import urllib.request

    class _Resp:
        def __init__(self, raw, status, resp_headers=None):
            self._raw, self.status = raw, status
            self.headers = resp_headers or {}

        def read(self, n=-1):
            if n is None or n < 0:
                return self._raw
            data, self._raw = self._raw[:n], self._raw[n:]
            return data

    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return _Resp(r.read(), int(getattr(r, "status", 200) or 200),
                         dict(r.headers.items()) if getattr(r, "headers", None) else {})
    except Exception as exc:
        code = getattr(exc, "code", None)
        if code in (206, 416):                 # rare: error-shaped status
            return _Resp(b"", int(code))
        raise


# ── parsing (stdlib streaming only) ───────────────────────────────────
def _norm_epoch_ms(ts: float | int) -> int:
    """Normalize epoch timestamps (s, ms, or Binance 2025+ spot us) to ms."""
    v = int(ts)
    if v >= 10**14:
        return v // 1000
    if 0 < v < 10**11:
        return v * 1000
    return v


def parse_klines_csv(text: str) -> list[tuple]:
    """binance.vision CSV klines -> the lake's bar tuples."""
    rows: list[tuple] = []
    for rec in csv.reader(io.StringIO(text)):
        if not rec or str(rec[0]).strip().lower() in ("open_time", "open time"):
            continue
        try:
            vals = [float(x) for x in rec[:11]]
        except (ValueError, IndexError):
            continue
        rows.append((
            _norm_epoch_ms(vals[0]), vals[1], vals[2], vals[3], vals[4], vals[5],
            _norm_epoch_ms(vals[6]), vals[7], int(vals[8]), vals[9], vals[10],
        ))
    return rows


def parse_klines_zip(blob: bytes) -> list[tuple]:
    """Stream a monthly klines .zip (CSV inside) without extracting."""
    out: list[tuple] = []
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            with zf.open(name) as fh:
                text = io.TextIOWrapper(fh, encoding="utf-8",
                                        errors="replace")
                out.extend(parse_klines_csv(text.read()))
    return out


def parse_funding_csv(text: str) -> list[tuple]:
    """Parse Binance Vision fundingRate CSVs (2-col legacy and 3-col with funding_interval_hours)."""
    rows: list[tuple] = []
    rate_idx: int | None = None
    mark_idx: int | None = None
    index_idx: int | None = None
    for rec in csv.reader(io.StringIO(text)):
        if not rec:
            continue
        first = str(rec[0]).strip()
        if not first.isdigit():
            low = [str(c).strip().lower() for c in rec]
            for i, col in enumerate(low):
                if col in ("last_funding_rate", "funding_rate", "fundingrate"):
                    rate_idx = i
                elif col in ("mark_price", "markprice"):
                    mark_idx = i
                elif col in ("index_price", "indexprice"):
                    index_idx = i
            continue
        try:
            ri = rate_idx
            if ri is None:
                # Headerless fallback: 3-col files with rec[1] in {1,4,8} put rate at rec[2]
                if len(rec) >= 3 and rec[1].strip() in ("1", "2", "4", "8") and abs(float(rec[2])) < 0.5:
                    ri = 2
                else:
                    ri = 1
            rate_val = float(rec[ri])
            # Sanity guard: funding rate per interval is < 50% (interval_hours=8 must never enter)
            if abs(rate_val) >= 0.5:
                continue
            mp = float(rec[mark_idx]) if mark_idx is not None and mark_idx < len(rec) and rec[mark_idx] else None
            ip = float(rec[index_idx]) if index_idx is not None and index_idx < len(rec) and rec[index_idx] else None
            rows.append((_norm_epoch_ms(int(first)), rate_val, mp, ip))
        except (ValueError, IndexError):
            continue
    return rows


def parse_metrics_csv(text: str) -> list[tuple]:
    """daily metrics: create_time, symbol, sum_open_interest,
    sum_open_interest_value, count_toptrader_long_short_ratio,
    sum_toptrader_long_short_ratio, …"""
    from datetime import UTC, datetime
    rows: list[tuple] = []
    for rec in csv.reader(io.StringIO(text)):
        if not rec:
            continue
        raw_t = str(rec[0]).strip()
        if not raw_t or raw_t.lower() in ("create_time", "timestamp"):
            continue
        try:
            if raw_t.isdigit():
                ts = _norm_epoch_ms(int(raw_t))
            else:
                dt_obj = datetime.fromisoformat(raw_t.replace("Z", "+00:00"))
                if dt_obj.tzinfo is None:
                    dt_obj = dt_obj.replace(tzinfo=UTC)
                ts = int(dt_obj.timestamp() * 1000)
            oi = float(rec[2]) if len(rec) > 2 and rec[2] else None
            oi_val = float(rec[3]) if len(rec) > 3 and rec[3] else None
            ls = (float(rec[5]) if len(rec) > 5 and rec[5]
                  else float(rec[4]) if len(rec) > 4 and rec[4] else None)
            rows.append((ts, oi, oi_val, ls))
        except (ValueError, IndexError):
            continue
    return rows


def _gz_text(blob: bytes) -> str:
    """Daily metrics ship as .csv.gz — gzip is stdlib."""
    if blob[:2] == b"\x1f\x8b":
        return gzip.decompress(blob).decode("utf-8", "replace")
    return blob.decode("utf-8", "replace")


# ── ingestion (idempotent) ────────────────────────────────────────────
def ingest_klines(conn: sqlite3.Connection, *, symbol: str, market: str,
                  interval: str, rows: Iterable[tuple], source: str,
                  period: str, checksum: str | None = None,
                  kind: str = "klines_monthly",
                  status: str = "ok") -> dict:
    """Insert kline rows idempotently + one manifest row."""
    rows = list(rows)
    sym = canonical_symbol(symbol)
    with _WRITE_LOCK:
        cur = conn.executemany(
            "INSERT OR IGNORE INTO bars (open_time_ms, open, high, low,"
            " close, volume, close_time_ms, quote_volume, trades,"
            " taker_buy_base, taker_buy_quote, symbol, market, interval)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
              r[9], r[10], sym, market, interval) for r in rows])
        new = int(cur.rowcount or 0)
        first_ms = min((r[0] for r in rows), default=None)
        last_ms = max((r[0] for r in rows), default=None)
        conn.execute(
            "INSERT INTO manifest (symbol, market, interval, kind, period,"
            " source, checksum, rows_total, rows_new, first_ms, last_ms,"
            " gaps, status, fetched_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sym, market, interval, kind, period, source, checksum,
             len(rows), new, first_ms, last_ms, None, status, time.time()))
        conn.commit()
    return {"rows_total": len(rows), "rows_new": new,
            "first_ms": first_ms, "last_ms": last_ms}


def ingest_funding(conn: sqlite3.Connection, *, symbol: str,
                   rows: Iterable[tuple], source: str,
                   period: str, checksum: str | None = None) -> dict:
    rows = list(rows)
    sym = canonical_symbol(symbol)
    with _WRITE_LOCK:
        cur = conn.executemany(
            "INSERT OR IGNORE INTO funding (open_time_ms, funding_rate,"
            " mark_price, index_price, symbol, market)"
            " VALUES (?,?,?,?,?, 'futures_um')",
            [(r[0], r[1], r[2], r[3], sym) for r in rows])
        new = int(cur.rowcount or 0)
        conn.execute(
            "INSERT INTO manifest (symbol, market, interval, kind, period,"
            " source, checksum, rows_total, rows_new, first_ms, last_ms,"
            " status, fetched_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sym, "futures_um", None, "fundingRate", period, source,
             checksum, len(rows), new,
             min((r[0] for r in rows), default=None),
             max((r[0] for r in rows), default=None), "ok", time.time()))
        conn.commit()
    return {"rows_total": len(rows), "rows_new": new}


def ingest_metrics(conn: sqlite3.Connection, *, symbol: str,
                   rows: Iterable[tuple], source: str,
                   period: str, checksum: str | None = None) -> dict:
    """Insert futures daily metrics (ts, oi, oi_usd, long_short).

    Bug fixed: previously wrote (r[0], r[3], r[3]) duplicating long_short
    into oi_usd and discarding sum_open_interest_value (r[2]).
    """
    rows = list(rows)
    sym = canonical_symbol(symbol)
    with _WRITE_LOCK:
        cur = conn.executemany(
            "INSERT OR IGNORE INTO metrics_daily (day_ms, oi_usd,"
            " long_short, symbol, market, source)"
            " VALUES (?,?,?,?, 'futures_um', ?)",
            [(r[0], r[2], r[3], sym, source) for r in rows])
        new = int(cur.rowcount or 0)
        conn.execute(
            "INSERT INTO manifest (symbol, market, interval, kind, period,"
            " source, checksum, rows_total, rows_new, first_ms, last_ms,"
            " status, fetched_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sym, "futures_um", None, "metrics_daily", period, source,
             checksum, len(rows), new,
             min((r[0] for r in rows), default=None),
             max((r[0] for r in rows), default=None), "ok", time.time()))
        conn.commit()
    return {"rows_total": len(rows), "rows_new": new}


def skip_manifest(conn: sqlite3.Connection, *, symbol: str, market: str,
                  kind: str, period: str, note: str) -> None:
    """An explicit 'n/a' — e.g. PAXGUSDT has no USDⓈ-M future. Skips are
    RECORDED, never silently omitted."""
    sym = canonical_symbol(symbol)
    with _WRITE_LOCK:
        conn.execute(
            "INSERT INTO manifest (symbol, market, interval, kind, period,"
            " source, status, note, fetched_at)"
            " VALUES (?,?,?,?,?, 'n/a', 'skipped', ?, ?)",
            (sym, market, None, kind, period, note, time.time()))
        conn.commit()


# ── gaps + tail fill ──────────────────────────────────────────────────
def interval_ms(interval: str) -> int:
    unit = interval[-1]
    n = int(interval[:-1])
    return n * {"m": 60_000, "h": 3_600_000, "d": 86_400_000}[unit]


def detect_gaps(conn: sqlite3.Connection, *, symbol: str, market: str,
                interval: str) -> list[dict]:
    """Contiguous missing stretches of the stored timeline."""
    sym = canonical_symbol(symbol)
    step = interval_ms(interval)
    cur = conn.execute(
        "SELECT open_time_ms FROM bars"
        " WHERE symbol=? AND market=? AND interval=? ORDER BY open_time_ms",
        (sym, market, interval))
    times = [r[0] for r in cur.fetchall()]
    out: list[dict] = []
    for a, b in itertools.pairwise(times):
        if b - a > step:
            out.append({"start_ms": a + step, "end_ms": b - step,
                        "minutes": round((b - a - step) / 60000)})
    return out


def record_gaps(conn: sqlite3.Connection, *, symbol: str, market: str,
                interval: str, gaps: list[dict]) -> int:
    """Record detected gaps idempotently (skip already-recorded pending/filled ranges)."""
    sym = canonical_symbol(symbol)
    n = 0
    with _WRITE_LOCK:
        for g in gaps:
            s_ms, e_ms = int(g["start_ms"]), int(g["end_ms"])
            exists = conn.execute(
                "SELECT 1 FROM gaps WHERE symbol=? AND market=? AND interval=?"
                " AND start_ms=? AND end_ms=? LIMIT 1",
                (sym, market, interval, s_ms, e_ms)).fetchone()
            if exists:
                continue
            conn.execute(
                "INSERT INTO gaps (symbol, market, interval, start_ms,"
                " end_ms, status, note, detected_at)"
                " VALUES (?,?,?,?,?, 'pending', ?, ?)",
                (sym, market, interval, s_ms, e_ms, g.get("note"), time.time()))
            n += 1
        conn.commit()
    return n


def fill_gaps_rest(conn: sqlite3.Connection, *, symbol: str,
                   market: str, interval: str,
                   fetch=None, sleep=time.sleep) -> dict:
    """Tail gap-fill from the public REST klines endpoint."""
    sym = canonical_symbol(symbol)
    fetch = fetch or _rest_fetch
    step = interval_ms(interval)
    filled = failed = 0
    cur = conn.execute(
        "SELECT id, start_ms, end_ms FROM gaps"
        " WHERE symbol=? AND market=? AND interval=? AND status='pending'"
        " ORDER BY start_ms", (sym, market, interval))
    for gid, start_ms, end_ms in cur.fetchall():
        got = 0
        cursor = start_ms
        ok = True
        while cursor <= end_ms:
            status, rows = fetch(sym, interval, cursor, end_ms,
                                 REST_LIMIT)
            if status == 429:
                for backoff in REST_BACKOFF_S:
                    sleep(backoff)
                    status, rows = fetch(sym, interval, cursor,
                                         end_ms, REST_LIMIT)
                    if status != 429:
                        break
            if status != 200 or not rows:
                ok = False
                break
            res = ingest_klines(
                conn, symbol=sym, market=market, interval=interval,
                rows=rows, source="rest-tail-fill", period="live",
                kind="klines_rest")
            got += res["rows_new"]
            next_cursor = max(int(r[0]) for r in rows) + step
            if next_cursor <= cursor:
                ok = False
                break
            cursor = next_cursor
            if len(rows) < REST_LIMIT:
                break
        with _WRITE_LOCK:
            conn.execute(
                "UPDATE gaps SET status=?, note=?, filled_at=? WHERE id=?",
                ("filled" if ok else "failed",
                 f"rest rows={got}", time.time() if ok else None, gid))
            conn.commit()
        filled += 1 if ok else 0
        failed += 0 if ok else 1
    return {"filled": filled, "failed": failed}


def _rest_fetch(symbol: str, interval: str, start_ms: int,
                end_ms: int, limit: int) -> tuple[int, list[tuple]]:
    """One REST call, 10 s timeout, venues fallback & relay support."""
    import urllib.error
    import urllib.parse
    import urllib.request

    params = urllib.parse.urlencode({
        "symbol": canonical_symbol(symbol), "interval": interval,
        "startTime": int(start_ms), "endTime": int(end_ms),
        "limit": int(limit)})
    urls = [f"{REST_KLINES}?{params}"]
    import contextlib
    with contextlib.suppress(Exception):
        from . import venues
        for _n, v in getattr(venues, "VENUES", {}).items():
            url_v = v[1] if isinstance(v, tuple) else v
            if "binance" in _n and "/api/v3/ping" in url_v:
                urls.append(url_v.replace("/api/v3/ping",
                                          "/api/v3/klines") + "?" + params)
    last_status = 0
    for url in urls:
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(
                    req, timeout=REST_TIMEOUT_S) as r:
                payload = json.loads(r.read().decode("utf-8", "replace"))
            rows = []
            for rec in payload:
                try:
                    rows.append((int(rec[0]), float(rec[1]), float(rec[2]),
                                 float(rec[3]), float(rec[4]), float(rec[5]),
                                 int(rec[6]), float(rec[7]), int(rec[8]),
                                 float(rec[9]), float(rec[10])))
                except (ValueError, IndexError, TypeError):
                    continue
            return 200, rows
        except urllib.error.HTTPError as exc:
            last_status = int(exc.code or 0)
            if last_status in (451, 403, 404):
                continue        # try the next venue rung
            return last_status, []
        except Exception:                      # noqa: BLE001 — next rung
            last_status = 599
            continue
    return last_status or 599, []


# ── consumers: hot window + status + batched bar sink ─────────────────
def hot_window(conn: sqlite3.Connection, *, symbol: str,
               interval: str = "1m", n: int = 20000) -> list[tuple]:
    """Newest ``n`` bars for the RAM hot window (10k–20k 1m bars)."""
    n = max(1000, min(int(n), 20000))
    cur = conn.execute(
        "SELECT open_time_ms, open, high, low, close, volume FROM bars"
        " WHERE symbol=? AND market='spot' AND interval=?"
        " ORDER BY open_time_ms DESC LIMIT ?",
        (symbol, interval, n))
    return list(reversed(cur.fetchall()))


def write_bar_batch(conn: sqlite3.Connection, rows: list[tuple]) -> int:
    """engine_ws batched writer: (symbol, market, interval, otime, o, h,
    l, c, v, ctime, qv, ntrades, tbb, tbq). Idempotent."""
    if not rows:
        return 0
    with _WRITE_LOCK:
        cur = conn.executemany(
            "INSERT OR IGNORE INTO bars (symbol, market, interval,"
            " open_time_ms, open, high, low, close, volume, close_time_ms,"
            " quote_volume, trades, taker_buy_base, taker_buy_quote)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        return int(cur.rowcount or 0)


def record_trade_bucket(conn: sqlite3.Connection, *, symbol: str,
                        market: str, bucket_ms: int, n_trades: int,
                        sum_size: float, max_size: float) -> None:
    """Persisted aggTrade size summary (E10's whale-vs-retail evidence)."""
    with _WRITE_LOCK:
        conn.execute(
            "INSERT OR REPLACE INTO trade_sizes (symbol, market,"
            " bucket_ms, n_trades, sum_size, max_size)"
            " VALUES (?,?,?,?,?,?)",
            (symbol, market, int(bucket_ms), int(n_trades),
             float(sum_size), float(max_size)))
        conn.commit()


_STATUS_CACHE: dict[str, tuple[float, tuple[int, int], dict]] = {}
_STATUS_CACHE_TTL_S = 30.0


def coverage(conn: sqlite3.Connection) -> list[dict]:
    """Per (symbol, market, interval) coverage for the DATA STORE card."""
    gap_map: dict[tuple[str, str, str], int] = {}
    for sym, market, iv, gn in conn.execute(
        "SELECT symbol, market, interval, COUNT(*) FROM gaps"
        " WHERE status='pending' GROUP BY symbol, market, interval"
    ).fetchall():
        gap_map[(sym, market, iv)] = int(gn)
    out: list[dict] = []
    cur = conn.execute(
        "SELECT symbol, market, interval, COUNT(*),"
        " MIN(open_time_ms), MAX(open_time_ms) FROM bars"
        " GROUP BY symbol, market, interval"
        " ORDER BY symbol, market, interval")
    for sym, market, iv, n, first_ms, last_ms in cur.fetchall():
        out.append({"symbol": sym, "market": market, "interval": iv,
                    "bars": int(n),
                    "oldest_utc": _iso(first_ms),
                    "newest_utc": _iso(last_ms),
                    "gaps": gap_map.get((sym, market, iv), 0)})
    return out


def _iso(ms: int | None) -> str:
    if not ms:
        return ""
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(ms / 1000))


def status_payload(conn: sqlite3.Connection | None = None) -> dict:
    """GET /api/data/status + the DATA STORE card, one honest picture."""
    own = conn is None
    path = db_path()
    sig = (0, 0)
    if own:
        try:
            st_f = os.stat(path)
            wal_p = path + "-wal"
            wal_sz = os.stat(wal_p).st_size if os.path.exists(wal_p) else 0
            sig = (int(st_f.st_mtime_ns), int(st_f.st_size + wal_sz))
        except OSError:
            sig = (0, 0)
        cached = _STATUS_CACHE.get(path)
        if cached and cached[1] == sig and (time.time() - cached[0]) < _STATUS_CACHE_TTL_S:
            return dict(cached[2])
        try:
            conn = connect()
        except Exception as exc:               # noqa: BLE001
            return {"ok": False, "error": f"lake unavailable: {exc}"}
    try:
        cov = coverage(conn)
        rows = sum(int(c["bars"]) for c in cov)
        spot_1m = {c["symbol"]: int(c["bars"]) for c in cov
                   if c["market"] == "spot" and c["interval"] == "1m"}
        min_1m = min(spot_1m.get(sym, 0) for sym in LAKE_SYMBOLS) if LAKE_SYMBOLS else 0
        fund = conn.execute("SELECT COUNT(*) FROM funding").fetchone()[0]
        met = conn.execute("SELECT COUNT(*) FROM metrics_daily").fetchone()[0]
        pend = sum(int(c["gaps"]) for c in cov)
        man = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN status='skipped' THEN 1"
            " ELSE 0 END) FROM manifest").fetchone()
        payload = {
            "ok": True,
            "db": path,
            "bars": int(rows),
            "funding_rows": int(fund),
            "metrics_rows": int(met),
            "manifest_rows": int(man[0] or 0),
            "manifest_skipped": int(man[1] or 0),
            "pending_gaps": int(pend),
            "disk_mb": round(disk_bytes() / 1e6, 2),
            "disk_cap_mb": round(disk_cap_bytes() / 1e6, 0),
            "cap_ok": cap_ok(),
            "coverage": cov,
            "data_mode_hint": ("LAKE" if rows else
                               "no lake data — backtest/cache fallback "
                               "stamped CACHED_ARCHIVE"),
            "min_1m_per_symbol": int(min_1m),
            "has_30d": int(min_1m) >= MIN_30D_1M_BARS,
        }
        if own:
            _STATUS_CACHE[path] = (time.time(), sig, payload)
        return payload
    finally:
        if own:
            conn.close()


MIN_30D_1M_BARS = 30 * 1440  # 43,200 1-minute bars per asset

_INTERVAL_MS_MAP = {
    "1m": 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "1h": 60 * 60_000,
    "60m": 60 * 60_000,
    "2h": 120 * 60_000,
    "130m": 130 * 60_000,
    "4h": 240 * 60_000,
    "247m": 247 * 60_000,
    "6h": 360 * 60_000,
    "12h": 720 * 60_000,
    "720m": 720 * 60_000,
    "360m": 360 * 60_000,
    "1d": 1440 * 60_000,
    "3d": 3 * 1440 * 60_000,
    "1w": 7 * 1440 * 60_000,
}


def min_1m_bars_per_symbol(conn: sqlite3.Connection) -> int:
    counts = []
    for sym in LAKE_SYMBOLS:
        row = conn.execute(
            "SELECT COUNT(*) FROM bars WHERE symbol=? AND market='spot' AND interval='1m'",
            (sym,)).fetchone()
        counts.append(int(row[0] or 0) if row else 0)
    return min(counts) if counts else 0


def has_minimum_30d(conn: sqlite3.Connection,
                    min_bars: int = MIN_30D_1M_BARS) -> bool:
    return min_1m_bars_per_symbol(conn) >= min_bars


def load_resampled_bars(conn: sqlite3.Connection, *, symbol: str,
                        interval: str, limit: int = 400,
                        market: str = "spot") -> list[dict]:
    """Return ascending OHLCV dicts for any target TF, preferring stored bars
    and resampling from 1m (or 1h fallback for coarse TFs) when needed."""
    pair = canonical_symbol(symbol)
    bucket_ms = _INTERVAL_MS_MAP.get(interval)
    if bucket_ms is None:
        return []
    limit = max(1, min(int(limit), 5000))
    # Direct hit for native stored intervals
    if interval in ("1m", "5m", "15m", "1h"):
        cur = conn.execute(
            "SELECT open_time_ms, open, high, low, close, volume FROM bars"
            " WHERE symbol=? AND market=? AND interval=?"
            " ORDER BY open_time_ms DESC LIMIT ?",
            (pair, market, interval, limit))
        rows = list(reversed(cur.fetchall()))
        if rows:
            return [{"t": int(t) // 1000, "o": float(o), "h": float(h),
                     "l": float(l), "c": float(c), "v": float(v)}
                    for (t, o, h, l, c, v) in rows if o and h and l and c]
    # Prefer 1m when it fits comfortably inside the scan cap; otherwise fall
    # back to 1h (or 5m/15m) so coarse requests (e.g. 1w, limit=400) aren't truncated.
    raw_need_1m = int((limit + 2) * (bucket_ms / 60_000))
    src: list[tuple] = []
    src_iv = "1m"
    if raw_need_1m <= 100_000:
        need_src = max(500, raw_need_1m)
        cur = conn.execute(
            "SELECT open_time_ms, open, high, low, close, volume FROM bars"
            " WHERE symbol=? AND market=? AND interval='1m'"
            " ORDER BY open_time_ms DESC LIMIT ?",
            (pair, market, need_src))
        src = list(reversed(cur.fetchall()))
    if not src and bucket_ms >= 3_600_000:
        src_iv = "1h"
        need_1h = min(50_000, max(64, int((limit + 2) * (bucket_ms / 3_600_000))))
        cur = conn.execute(
            "SELECT open_time_ms, open, high, low, close, volume FROM bars"
            " WHERE symbol=? AND market=? AND interval='1h'"
            " ORDER BY open_time_ms DESC LIMIT ?",
            (pair, market, need_1h))
        src = list(reversed(cur.fetchall()))
    if not src and bucket_ms >= 900_000:
        src_iv = "15m"
        need_15m = min(50_000, max(64, int((limit + 2) * (bucket_ms / 900_000))))
        cur = conn.execute(
            "SELECT open_time_ms, open, high, low, close, volume FROM bars"
            " WHERE symbol=? AND market=? AND interval='15m'"
            " ORDER BY open_time_ms DESC LIMIT ?",
            (pair, market, need_15m))
        src = list(reversed(cur.fetchall()))
    if not src:
        src_iv = "1m"
        cur = conn.execute(
            "SELECT open_time_ms, open, high, low, close, volume FROM bars"
            " WHERE symbol=? AND market=? AND interval='1m'"
            " ORDER BY open_time_ms DESC LIMIT 100000",
            (pair, market))
        src = list(reversed(cur.fetchall()))
    if not src:
        return []
    out: list[dict] = []
    cur_b = -1
    bo = bh = bl = bc = bv = 0.0
    for (t_ms, o, h, l, c, v) in src:
        if not (o and h and l and c):
            continue
        b = (int(t_ms) // bucket_ms) * bucket_ms
        if b != cur_b:
            if cur_b >= 0:
                out.append({"t": cur_b // 1000, "o": bo, "h": bh,
                            "l": bl, "c": bc, "v": bv, "src_iv": src_iv})
            cur_b = b
            bo, bh, bl, bc, bv = float(o), float(h), float(l), float(c), float(v or 0.0)
        else:
            if float(h) > bh:
                bh = float(h)
            if float(l) < bl:
                bl = float(l)
            bc = float(c)
            bv += float(v or 0.0)
    if cur_b >= 0:
        out.append({"t": cur_b // 1000, "o": bo, "h": bh,
                    "l": bl, "c": bc, "v": bv, "src_iv": src_iv})
    return out[-limit:]


def latest_futures_snapshot(symbol: str, path: str | None = None) -> dict | None:
    """Return latest real futures funding_rate, oi_usd, long_short from lake.db."""
    pair = canonical_symbol(symbol)
    if pair == "PAXGUSDT":
        return None
    p = path or db_path()
    if not os.path.exists(p):
        return None
    conn = None
    try:
        conn = connect(p)
        out: dict = {"symbol": pair, "source": "lake.db"}
        row_f = conn.execute(
            "SELECT open_time_ms, funding_rate FROM funding"
            " WHERE symbol=? ORDER BY open_time_ms DESC LIMIT 1",
            (pair,),
        ).fetchone()
        if row_f and row_f[1] is not None:
            out["funding_ts_ms"] = int(row_f[0])
            out["funding_rate"] = float(row_f[1])
        rows_m = conn.execute(
            "SELECT day_ms, oi_usd, long_short FROM metrics_daily"
            " WHERE symbol=? AND (oi_usd IS NOT NULL OR long_short IS NOT NULL)"
            " ORDER BY day_ms DESC LIMIT 2",
            (pair,),
        ).fetchall()
        if rows_m:
            latest = rows_m[0]
            out["metrics_ts_ms"] = int(latest[0])
            if latest[1] is not None:
                out["oi_usd"] = float(latest[1])
            if latest[2] is not None:
                out["long_short"] = float(latest[2])
            if len(rows_m) > 1 and latest[1] is not None and rows_m[1][1]:
                prev_oi = float(rows_m[1][1])
                if prev_oi > 0:
                    out["oi_delta_pct"] = round((float(latest[1]) - prev_oi) / prev_oi * 100.0, 3)
            ls_hist = [
                float(r[0]) for r in conn.execute(
                    "SELECT long_short FROM metrics_daily"
                    " WHERE symbol=? AND long_short IS NOT NULL AND long_short > 0"
                    " ORDER BY day_ms DESC LIMIT 200",
                    (pair,),
                ).fetchall()
            ]
            if len(ls_hist) >= 10:
                ls_hist.sort()
                out["ls_baseline"] = ls_hist[len(ls_hist) // 2]
        return out if len(out) > 2 else None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception as _sexc:
                _silence_rec("data_lake:1063", _sexc)


def top_up_recent_lake(
    *,
    hours: int = 1500,
    timeout_s: float = 10.0,
    symbols: tuple[str, ...] | None = None,
    db_path: str | None = None,
    include_spot: bool = True,
) -> dict:
    """Fast REST top-up for spot 1h, futures_um 1h, fundingRate, and OI/LS metrics.

    Used both on boot (so fresh Codespaces go from 0 -> >=1,500 1h bars in seconds,
    unlocking both Trigger Engine >=550 and TSMOM >=1,445 bars) and to keep an
    existing multi-year lake current through today without re-downloading zip
    archives. Never fabricates any bar.
    """
    import json as _json
    import urllib.request as _ur

    syms = tuple(symbols or ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "PAXGUSDT"))
    fut_syms = tuple(s for s in syms if s != "PAXGUSDT")
    limit = max(100, min(1500, int(hours)))
    report: dict = {"ok": True, "spot_1h": {}, "futures_1h": {}, "funding": {}, "metrics": {}, "errors": []}

    def _get_json(url: str):
        req = _ur.Request(url, headers={"User-Agent": "P11-DataLake/1.0"})
        with _ur.urlopen(req, timeout=timeout_s) as resp:
            return _json.loads(resp.read().decode("utf-8"))

    conn = connect(path=db_path)
    try:
        bar_rows: list[tuple] = []
        fund_rows: list[tuple] = []
        metric_rows: list[tuple] = []

        # 1) Spot 1h from data-api.binance.vision (paginate when >1000 bars so PAXG gets >=1445)
        if include_spot:
            for sym in syms:
                try:
                    fetched: dict[int, list] = {}
                    end_ms: int | None = None
                    remaining = limit
                    while remaining > 0:
                        chunk_n = min(remaining, 1000)
                        url = f"{REST_KLINES}?symbol={sym}&interval=1h&limit={chunk_n}"
                        if end_ms is not None:
                            url += f"&endTime={end_ms}"
                        data = _get_json(url)
                        if not isinstance(data, list) or not data:
                            break
                        for k in data:
                            fetched[int(k[0])] = k
                        remaining -= len(data)
                        oldest = int(data[0][0])
                        if len(data) < chunk_n or (end_ms is not None and oldest >= end_ms):
                            break
                        end_ms = oldest - 1
                    for k in fetched.values():
                        bar_rows.append((
                            sym, "spot", "1h", int(k[0]),
                            float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
                            int(k[6]), float(k[7]), int(k[8]), float(k[9]), float(k[10]),
                        ))
                    report["spot_1h"][sym] = len(fetched)
                except Exception as exc:  # noqa: BLE001
                    report["errors"].append(f"spot_1h {sym}: {type(exc).__name__}: {exc}")

        # 2) Futures UM 1h, fundingRate, OI & L/S ratio from fapi.binance.com
        for sym in fut_syms:
            try:
                data = _get_json(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=1h&limit={min(limit, 1500)}")
                if isinstance(data, list):
                    for k in data:
                        bar_rows.append((
                            sym, "futures_um", "1h", int(k[0]),
                            float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
                            int(k[6]), float(k[7]), int(k[8]), float(k[9]), float(k[10]),
                        ))
                    report["futures_1h"][sym] = len(data)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"futures_1h {sym}: {type(exc).__name__}: {exc}")

            try:
                fdata = _get_json(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&limit=500")
                if isinstance(fdata, list):
                    for f in fdata:
                        fund_rows.append((
                            sym, "futures_um", int(f["fundingTime"]),
                            float(f["fundingRate"]),
                            float(f["markPrice"]) if f.get("markPrice") not in (None, "") else None,
                            None,
                        ))
                    report["funding"][sym] = len(fdata)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"funding {sym}: {type(exc).__name__}: {exc}")

            try:
                oi_data = _get_json(f"https://fapi.binance.com/futures/data/openInterestHist?symbol={sym}&period=1h&limit=200")
                ls_data = _get_json(f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={sym}&period=1h&limit=200")
                ls_map = {int(x["timestamp"]): float(x["longShortRatio"]) for x in (ls_data if isinstance(ls_data, list) else []) if x.get("longShortRatio") is not None}
                mcnt = 0
                for x in (oi_data if isinstance(oi_data, list) else []):
                    ts_ms = int(x["timestamp"])
                    oi_val = float(x["sumOpenInterestValue"]) if x.get("sumOpenInterestValue") is not None else None
                    metric_rows.append((sym, "futures_um", ts_ms, oi_val, ls_map.get(ts_ms), "fapi_rest"))
                    mcnt += 1
                report["metrics"][sym] = mcnt
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"metrics {sym}: {type(exc).__name__}: {exc}")

        with _WRITE_LOCK:
            if bar_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO bars "
                    "(symbol,market,interval,open_time_ms,open,high,low,close,volume,"
                    "close_time_ms,quote_volume,trades,taker_buy_base,taker_buy_quote) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    bar_rows,
                )
            if fund_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO funding "
                    "(symbol,market,open_time_ms,funding_rate,mark_price,index_price) "
                    "VALUES (?,?,?,?,?,?)",
                    fund_rows,
                )
            if metric_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO metrics_daily "
                    "(symbol,market,day_ms,oi_usd,long_short,source) "
                    "VALUES (?,?,?,?,?,?)",
                    metric_rows,
                )
            conn.commit()
        report["bars_written"] = len(bar_rows)
        report["funding_written"] = len(fund_rows)
        report["metrics_written"] = len(metric_rows)
        if not bar_rows and report["errors"]:
            report["ok"] = False
        return report
    finally:
        conn.close()
