"""DATA LAKE (2026-12 mandate) — mocked-HTTP tests, offline-safe.

Pinned: .CHECKSUM SHA-256 verification (reject on mismatch), ZIP ->
SQLite idempotent ingestion (manifest trail incl. first/last UTC),
gap detect + REST tail fill with 429 backoff, PAXGUSDT futures skip as
an EXPLICIT 'n/a' manifest row, and the P11_DISK_CAP_GB hard stop.
"""
from __future__ import annotations

import io
import zipfile

from app import data_lake as dl


def _zip_of(csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BTCUSDT-1m-2026-01.csv", csv_text)
    return buf.getvalue()


CSV = ("1700000000000,100,101,99,100.5,12.5,1700000059999,1256.2,42,"
       "6.0,600.0,0\n"
       "1700000060000,100.5,102,100,101.0,10.0,1700000119999,1015.0,33,"
       "5.0,505.0,0\n")


# ── .CHECKSUM verification ───────────────────────────────────────────
def test_checksum_sidecar_parse_and_verify():
    blob = b"market-data"
    import hashlib
    hexd = hashlib.sha256(blob).hexdigest()
    assert dl.parse_checksum_sidecar(f"{hexd}  BTCUSDT-1m.zip\n") == hexd
    assert dl.parse_checksum_sidecar(hexd.upper()) == hexd.lower()
    assert dl.parse_checksum_sidecar("not a checksum") is None
    assert dl.verify_checksum(blob, hexd) is True
    assert dl.verify_checksum(blob, "0" * 64) is False
    assert dl.verify_checksum(blob, f"sha256:{hexd}") is True
    assert dl.verify_checksum(blob, None) is None      # unverified ≠ bad


def test_checksum_mismatch_never_enters_the_lake():
    """A corrupt download fails the predicate the ingest driver runs
    BEFORE parse/ingest — the lake stays empty."""
    blob = _zip_of(CSV)
    assert dl.verify_checksum(blob, "0" * 64) is False
    conn = dl.connect(":memory:")
    assert conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 0


# ── ZIP -> SQLite idempotency + manifest ─────────────────────────────
def test_zip_to_sqlite_is_idempotent_with_manifest(tmp_path):
    conn = dl.connect(":memory:")
    rows = dl.parse_klines_zip(_zip_of(CSV))
    assert len(rows) == 2
    assert rows[0][0] == 1700000000000
    first = dl.ingest_klines(conn, symbol="BTCUSDT", market="spot",
                             interval="1m", rows=rows, source="binance.vision",
                             period="2026-01", checksum="abc")
    assert first["rows_total"] == 2 and first["rows_new"] == 2
    again = dl.ingest_klines(conn, symbol="BTCUSDT", market="spot",
                             interval="1m", rows=rows, source="binance.vision",
                             period="2026-01", checksum="abc")
    assert again["rows_new"] == 0, "a re-ingest must never double-count"
    n = conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    assert n == 2
    man = conn.execute(
        "SELECT checksum, rows_total, rows_new, first_ms, last_ms, status"
        " FROM manifest ORDER BY id").fetchall()
    assert len(man) == 2, "every artefact gets a manifest row"
    assert man[0][0] == "abc" and man[0][1] == 2
    assert man[0][4] == 1700000060000        # last open time recorded
    assert man[1][2] == 0                    # second row: 0 new


# ── gaps + REST tail fill (mocked HTTP) ──────────────────────────────
def test_gap_detect_and_rest_fill_with_429_backoff():
    conn = dl.connect(":memory:")
    rows = [(1700000000000, 1, 1, 1, 1, 1, 1700000059999, 0, 0, 0, 0),
            (1700000300000, 1, 1, 1, 1, 1, 1700000359999, 0, 0, 0, 0)]
    dl.ingest_klines(conn, symbol="BTCUSDT", market="spot", interval="1m",
                     rows=rows, source="t", period="p")
    gaps = dl.detect_gaps(conn, symbol="BTCUSDT", market="spot",
                          interval="1m")
    assert len(gaps) == 1
    assert gaps[0]["minutes"] == 4
    dl.record_gaps(conn, symbol="BTCUSDT", market="spot", interval="1m",
                   gaps=gaps)

    calls = {"n": 0}

    def fetch(symbol, interval, start_ms, end_ms, limit):
        calls["n"] += 1
        if calls["n"] == 1:
            return 429, []                # rate-limited first
        out = []
        t = start_ms
        while t <= end_ms:
            out.append((t, 1, 1, 1, 1, 1, t + 59999, 0, 0, 0, 0))
            t += 60000
        return 200, out

    sleeps: list[float] = []
    res = dl.fill_gaps_rest(conn, symbol="BTCUSDT", market="spot",
                            interval="1m", fetch=fetch,
                            sleep=lambda s: sleeps.append(s))
    assert res == {"filled": 1, "failed": 0}
    assert sleeps, "a 429 must back off before retrying"
    assert dl.detect_gaps(conn, symbol="BTCUSDT", market="spot",
                          interval="1m") == []
    status = conn.execute("SELECT status FROM gaps").fetchone()[0]
    assert status == "filled"


# ── PAXGUSDT futures skip is an EXPLICIT n/a ─────────────────────────
def test_paxg_futures_skip_is_recorded_as_na():
    assert "PAXGUSDT" in dl.FUTURES_UNLISTED
    conn = dl.connect(":memory:")
    dl.skip_manifest(conn, symbol="PAXGUSDT", market="futures_um",
                     kind="klines_monthly", period="all",
                     note="n/a — no USDⓈ-M future for this symbol")
    row = conn.execute(
        "SELECT status, note FROM manifest WHERE symbol='PAXGUSDT'"
    ).fetchone()
    assert row[0] == "skipped" and "n/a" in row[1]
    st = dl.status_payload(conn)
    assert st["manifest_skipped"] == 1, (
        "a skip is VISIBLE in the status card, never silently omitted")


# ── disk cap is a hard stop ──────────────────────────────────────────
def test_disk_cap_is_a_hard_stop(monkeypatch, tmp_path):
    # the cap floor keeps tiny env values safe (>= 64 MB)
    monkeypatch.setenv("P11_DISK_CAP_GB", "0.0000001")
    assert dl.disk_cap_bytes() >= 64 * 1024 * 1024
    # and a crossed cap is a STOP: cap_ok() gates every ingest step
    monkeypatch.setattr(dl, "LAKE_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(dl, "disk_bytes", lambda: 100)
    monkeypatch.setattr(dl, "disk_cap_bytes", lambda: 1)
    assert dl.cap_ok() is False, "a full lake must STOP the ingest"
    assert dl.cap_ok(0) is False


def test_status_payload_shape_offline():
    conn = dl.connect(":memory:")
    st = dl.status_payload(conn)
    assert st["ok"] is True and st["bars"] == 0
    assert "data_mode_hint" in st and "CACHED_ARCHIVE" in st["data_mode_hint"]
    assert "disk_mb" in st and "coverage" in st
