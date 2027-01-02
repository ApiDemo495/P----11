"""Block 3 — brain download/unzip state machine + never-stuck progress.

Pins app/brain.py's ConnectomeStore (the full state machine:
idle → checking → downloading → verifying → unpacking → ready, with
error/guard exits) and its LoadBand (the FlyWire load estimator that
replaces the frozen "60 % – loading connectome"):

* resumable .part + HTTP Range + ATOMIC rename;
* checksum + minimum size — a corrupted archive is rejected AND purged;
* never-cache: Cache-Control: no-store + ETag/mtime revalidation — a
  stale or tampered local file is redownloaded; deletion auto-redownloads;
* hard memory/disk guard before any network call;
* progress monotonic 0 → 100, exactly 100 at ready; the load band never
  freezes at 60 and reports stalled honestly;
* BrainChip ready clears the pill (static/app.js #brain-chip wiring).
"""
from __future__ import annotations

import hashlib
import time
import zipfile
from pathlib import Path

from app.brain import ConnectomeStore, LoadBand
from tests._src import read_main as _read_main

ROOT = Path(__file__).resolve().parent.parent


class _Resp:
    def __init__(self, code, body, *, etag="e1", modified="Mon, 01 Jan 2024",
                 chunk=7, content_range=None):
        self.status_code = code
        self.body = body
        self.chunk = chunk
        self.headers = {
            "etag": etag, "last-modified": modified,
            "content-length": str(len(body)),
        }
        if content_range:
            self.headers["content-range"] = content_range

    def iter_bytes(self, size=1 << 20):
        for i in range(0, len(self.body), self.chunk):
            yield self.body[i:i + self.chunk]


class _Fetcher:
    """Records every request (headers verbatim) and serves scripted
    responses — the transport half of the state machine."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, url, headers):
        self.calls.append({"url": url, "headers": dict(headers)})
        if not self.responses:
            raise AssertionError("fetch called too many times")
        return self.responses.pop(0)


def _mk(tmp_path: Path, fetch, *, sha256=None, min_bytes=1, is_zip=False,
        **kw):
    sleeps: list[float] = []
    store = ConnectomeStore(
        "https://brain.invalid/connectome.dat", tmp_path / "connectome.dat",
        sha256=sha256, min_bytes=min_bytes, is_zip=is_zip,
        fetch=fetch, free_disk=kw.pop("free_disk", lambda: 10 << 30),
        free_ram=kw.pop("free_ram", lambda: 10 << 30),
        sleep=sleeps.append, **kw)
    return store, sleeps


def _meta_for(path: Path, body: bytes, *, etag="e1") -> None:
    import json
    path.with_name(path.name + ".meta.json").write_text(json.dumps({
        "etag": etag, "last_modified": "Mon, 01 Jan 2024",
        "sha256": hashlib.sha256(body).hexdigest(),
        "size": len(body), "mtime": path.stat().st_mtime,
        "fetched_at": time.time(),
    }))


# ──────────────────────────────────────────────────────────────────────
# 1. resumable .part + HTTP Range + atomic rename
# ──────────────────────────────────────────────────────────────────────
def test_brain_download_resumes_from_partial(tmp_path):
    body = b"CONNECTOME-" + bytes(range(256)) * 40          # ~10 KB
    sha = hashlib.sha256(body).hexdigest()
    half = len(body) // 2
    part = tmp_path / "connectome.dat.part"
    part.write_bytes(body[:half])                           # pre-seeded .part
    rest = body[half:]
    fetch = _Fetcher([
        _Resp(206, rest, content_range=f"bytes {half}-{len(body) - 1}/"
                                       f"{len(body)}"),
    ])
    store, sleeps = _mk(tmp_path, fetch, sha256=sha, min_bytes=len(body))
    st = store.ensure()
    assert st["state"] == "ready" and st["pct"] == 100.0
    assert (tmp_path / "connectome.dat").read_bytes() == body
    assert not part.exists(), "the .part is consumed by the atomic rename"
    # the resume asked for EXACTLY the missing range — never-cache included
    h = fetch.calls[0]["headers"]
    assert h["Range"] == f"bytes={half}-"
    assert h["Cache-Control"] == "no-store"
    # ordered state machine, monotonic progress
    assert st["history"] == ["idle", "checking", "downloading", "verifying",
                             "unpacking", "ready"]
    track = st["pct_track"]
    assert track == sorted(track) and track[-1] == 100.0


# ──────────────────────────────────────────────────────────────────────
# 2. corrupted archive rejected + purged, with bounded retries/backoff
# ──────────────────────────────────────────────────────────────────────
def test_brain_rejects_corrupted_archive(tmp_path):
    good = b"REAL-CONNECTOME-BYTES" * 20
    bad = b"X" * len(good)                    # right size, wrong content
    pinned = hashlib.sha256(good).hexdigest()
    # every attempt delivers the SAME corrupted bytes
    fetch = _Fetcher([_Resp(200, bad), _Resp(200, bad), _Resp(200, bad)])
    store, sleeps = _mk(tmp_path, fetch, sha256=pinned,
                        min_bytes=len(good),
                        retry_backoff_s=(1.0, 2.0))
    st = store.ensure()
    assert st["state"] == "error"
    assert "corrupted archive" in st["error"]
    assert st["attempts"] == 2, "bounded retries — never an infinite loop"
    assert sleeps == [1.0], "backoff 1.0 between the two attempts"
    assert not (tmp_path / "connectome.dat").exists(), "bad bytes purged"
    assert not (tmp_path / "connectome.dat.part").exists()
    assert not (tmp_path / "connectome.dat.meta.json").exists()

    # a corrupt ARCHIVE (right checksum contract, broken zip) is rejected
    # at unpack — the artefact is purged, never half-loaded
    fake_zip = b"PK\x03\x04 not really a zip"
    sha2 = hashlib.sha256(fake_zip).hexdigest()
    fetch2 = _Fetcher([_Resp(200, fake_zip)])
    dest2 = tmp_path / "z" / "connectome.zip"
    dest2.parent.mkdir(parents=True, exist_ok=True)
    store2 = ConnectomeStore(
        "https://brain.invalid/c.zip", dest2, sha256=sha2,
        min_bytes=4, is_zip=True, fetch=fetch2,
        free_disk=lambda: 10 << 30, free_ram=lambda: 10 << 30,
        sleep=lambda s: None)
    st2 = store2.ensure()
    assert st2["state"] == "error"
    assert "corrupted archive" in st2["error"] and "unzip" in st2["error"]
    assert not dest2.exists() and not dest2.with_name(
        dest2.name + ".part").exists()


# ──────────────────────────────────────────────────────────────────────
# 3. never-cache: stale/tampered local artefacts are never trusted
# ──────────────────────────────────────────────────────────────────────
def test_brain_never_uses_stale_cache(tmp_path):
    v1, v2 = b"OLD-ARTEFACT-v1-CONTENT", b"NEW-ARTEFACT-v2-CONTENT!"
    dest = tmp_path / "connectome.dat"
    dest.write_bytes(v1)                       # stale local cache
    _meta_for(dest, v1, etag="etag-v1")
    fetch = _Fetcher([_Resp(200, v2, etag="etag-v2")])
    store, _ = _mk(tmp_path, fetch,
                   sha256=hashlib.sha256(v2).hexdigest(),
                   min_bytes=len(v2))
    st = store.ensure()
    assert st["state"] == "ready"
    assert dest.read_bytes() == v2, "stale cache redownloaded, never reused"
    h = fetch.calls[0]["headers"]
    assert h["Cache-Control"] == "no-store", "explicitly never-cache"
    assert h["If-None-Match"] == "etag-v1", "ETag revalidation"
    assert h["If-Modified-Since"], "mtime revalidation"

    # a TAMPERED file (bytes flipped, meta checksum stale) is redownloaded
    # even though its size still looks right
    dest.write_bytes(v2[:-1] + b"?")
    fetch2 = _Fetcher([_Resp(200, v2, etag="etag-v2")])
    store2, _ = _mk(tmp_path, fetch2,
                    sha256=hashlib.sha256(v2).hexdigest(),
                    min_bytes=len(v2))
    st2 = store2.ensure()
    assert st2["state"] == "ready"
    assert fetch2.calls, "tampered cache forces a real redownload"
    assert dest.read_bytes() == v2


# ──────────────────────────────────────────────────────────────────────
# 4. deletion → auto redownload
# ──────────────────────────────────────────────────────────────────────
def test_brain_wipe_and_redownload_on_delete(tmp_path):
    body = b"BRAIN-ARTEFACT-CONTENT-42" * 8
    sha = hashlib.sha256(body).hexdigest()
    fetch = _Fetcher([_Resp(200, body), _Resp(200, body)])
    store, _ = _mk(tmp_path, fetch, sha256=sha, min_bytes=len(body))
    assert store.ensure()["state"] == "ready"
    assert (tmp_path / "connectome.dat").exists()

    st_del = store.delete()
    assert st_del["state"] == "idle" and st_del["pct"] == 0.0
    assert not (tmp_path / "connectome.dat").exists()
    assert not (tmp_path / "connectome.dat.meta.json").exists()
    assert not (tmp_path / "connectome.dat.part").exists()

    st2 = store.ensure()                     # auto redownload
    assert st2["state"] == "ready" and st2["pct"] == 100.0
    assert len(fetch.calls) == 2, "the deleted artefact was fetched again"
    assert (tmp_path / "connectome.dat").read_bytes() == body


# ──────────────────────────────────────────────────────────────────────
# 5. hard memory/disk guard — refused BEFORE any network call
# ──────────────────────────────────────────────────────────────────────
def test_brain_memory_guard_enforced(tmp_path):
    fetch = _Fetcher([_Resp(200, b"x" * 10)])
    store, _ = _mk(tmp_path, fetch, min_bytes=4,
                   min_free_disk_bytes=64 << 20,
                   min_free_ram_bytes=96 << 20,
                   free_disk=lambda: 1 << 20,     # 1 MB free disk
                   free_ram=lambda: 10 << 30)
    st = store.ensure()
    assert st["state"] == "guard"
    assert "hard guard" in st["error"] and "free disk 1 MB" in st["error"]
    assert fetch.calls == [], "the guard refuses BEFORE any network call"

    store2, _ = _mk(tmp_path / "ram", fetch, min_bytes=4,
                    min_free_disk_bytes=64 << 20,
                    min_free_ram_bytes=96 << 20,
                    free_disk=lambda: 10 << 30,
                    free_ram=lambda: 8 << 20)    # 8 MB free RAM
    (tmp_path / "ram").mkdir(exist_ok=True)
    st2 = store2.ensure()
    assert st2["state"] == "guard"
    assert "free RAM 8 MB" in st2["error"]
    assert len(fetch.calls) == 0


# ──────────────────────────────────────────────────────────────────────
# 6. ordered state machine + monotonic 0→100 + LoadBand never stuck at 60
# ──────────────────────────────────────────────────────────────────────
def test_brain_state_transition_ordered(tmp_path):
    payload = b"member-bytes-of-the-connectome" * 30
    buf = __import__("io").BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("neurons.npz", payload)
        zf.writestr("meta.json", b"{}")
    body = buf.getvalue()
    sha = hashlib.sha256(body).hexdigest()
    fetch = _Fetcher([_Resp(200, body)])
    store, _ = _mk(tmp_path, fetch, sha256=sha, min_bytes=len(body),
                   is_zip=True)
    st = store.ensure()
    assert st["history"] == ["idle", "checking", "downloading", "verifying",
                             "unpacking", "ready"], st["history"]
    track = st["pct_track"]
    assert track == sorted(track), f"progress must be monotonic: {track}"
    assert track[0] == 0.0 and track[-1] == 100.0
    assert st["pct"] == 100.0, "ready lands on exactly 100"
    unzipped = tmp_path / "connectome.dat.unpacked" / "neurons.npz"
    assert unzipped.read_bytes() == payload, "members unpacked atomically"

    # LoadBand — the FlyWire load band: 0→100, never stuck at 60
    band = LoadBand(start_pct=60.0, cap_pct=95.0, span_s=10.0,
                    stall_after_s=60.0)
    assert band.pct(0.0) == 60.0
    assert band.pct(1.0) > 60.0, "the pill MOVES off 60 immediately"
    assert band.pct(5.0) == 77.5
    assert band.pct(10.0) == 95.0
    assert band.pct(3600.0) == 95.0, "capped, honestly — not fake 100"
    assert band.stalled(now=time.time() + 120.0) is True, (
        "a wedged load reports stalled instead of freezing")
    assert band.finish() == 100.0 and band.pct(0.0) == 100.0


# ──────────────────────────────────────────────────────────────────────
# 7. BrainChip ready clears the pill
# ──────────────────────────────────────────────────────────────────────
def test_brain_ready_clears_pill():
    # the chip machine: ready → kind "ok", pct 100, no loading text
    from app.flywire import FlyWireBrain
    fw = FlyWireBrain.__new__(FlyWireBrain)
    fw.state = "ready"
    fw.meta = {"neurons": 138_000}
    fw.last_pass_at = time.time()
    fw.last_pass_ms = 12.0
    chip = fw.chip()
    assert chip["kind"] == "ok" and chip["pct"] == 100.0
    assert "loading" not in chip["text"] and "60 %" not in chip["text"]

    # the UI: #brain-chip reads the chip, the build pill follows pct 0→100,
    # and BrainChip ready CLEARS the pill (title + data-pct reset)
    js = (ROOT / "static" / "app.js").read_text()
    html = (ROOT / "static" / "index.html").read_text()
    assert 'id="brain-chip"' in html and "brain-chip" in js
    assert "ready clears the pill" in js
    assert 'bchip.dataset.pct = ""' in js
    assert "bchip.dataset.pct" in js and "brain build progress" in js
    # the backend: the 60-band is the estimator, forced to 100 at ready
    fw_src = (ROOT / "app" / "flywire.py").read_text()
    assert "from .brain import LoadBand" in fw_src
    assert "loading connectome (est.)" in fw_src
    assert "band.finish()" in fw_src
    # the authoritative chip flows through the snapshot (single source)
    main_src = _read_main()
    assert '"chip": (fw.chip()' in main_src
