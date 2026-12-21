"""CLI download hardening (2026-12 mandate): resumable HTTP Range
``.part`` downloads, SHA-256 verification against the source ETag,
timeouts on every call, atomic rename — tested with mocked HTTP so the
suite stays offline-safe. `scripts/fetch_real_brain.py` writes its
output atomically and records per-artefact SHA-256 checksums.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def dm():
    return _load("p11_download_models", "scripts/download_models.py")


class _Resp:
    def __init__(self, status, headers, chunks):
        self.status_code = status
        self.headers = headers
        self._chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_bytes(self, _n):
        yield from self._chunks


def _sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def test_fetch_one_resumes_with_range_and_appends(dm, tmp_path, monkeypatch):
    import httpx

    dest = str(tmp_path / "model.gguf")
    Path(dest + ".part").write_bytes(b"AAA")     # interrupted earlier
    seen = {}

    def fake_stream(method, url, **kw):
        seen["headers"] = kw.get("headers") or {}
        return _Resp(206, {}, [b"BBB"])

    monkeypatch.setattr(httpx, "stream", fake_stream)
    ok, status = dm._fetch_one("https://x/m", dest)
    assert ok and "206" in status
    assert seen["headers"].get("Range") == "bytes=3-", "must RESUME"
    assert Path(dest).read_bytes() == b"AAABBB"
    assert not Path(dest + ".part").exists(), "atomic rename leaves no part"


def test_fetch_one_restarts_when_server_ignores_range(
        dm, tmp_path, monkeypatch):
    import httpx

    dest = str(tmp_path / "model.gguf")
    Path(dest + ".part").write_bytes(b"STALE")
    monkeypatch.setattr(
        httpx, "stream",
        lambda *a, **kw: _Resp(200, {}, [b"FULL"]))
    ok, _ = dm._fetch_one("https://x/m", dest)
    assert ok
    assert Path(dest).read_bytes() == b"FULL", "a 200 replaces the part"


def test_fetch_one_accepts_a_verified_source_sha256(
        dm, tmp_path, monkeypatch):
    import httpx

    payload = b"REAL-BYTES"
    dest = str(tmp_path / "model.gguf")
    monkeypatch.setattr(
        httpx, "stream",
        lambda *a, **kw: _Resp(200, {"etag": _sha(payload)}, [payload]))
    ok, _ = dm._fetch_one("https://x/m", dest)
    assert ok
    assert Path(dest).read_bytes() == payload
    assert dm.sha256_file(dest) == _sha(payload)


def test_fetch_one_rejects_sha_mismatch_and_removes_part(
        dm, tmp_path, monkeypatch):
    import httpx

    dest = str(tmp_path / "model.gguf")
    monkeypatch.setattr(
        httpx, "stream",
        lambda *a, **kw: _Resp(200, {"etag": "0" * 64}, [b"CORRUPT"]))
    ok, status = dm._fetch_one("https://x/m", dest)
    assert not ok and "sha256" in status
    assert not Path(dest).exists()
    assert not Path(dest + ".part").exists()


def test_fetch_one_keeps_the_part_on_network_errors_for_resume(
        dm, tmp_path, monkeypatch):
    import httpx

    dest = str(tmp_path / "model.gguf")
    Path(dest + ".part").write_bytes(b"HALF")

    def boom(*a, **kw):
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "stream", boom)
    ok, status = dm._fetch_one("https://x/m", dest)
    assert not ok and status == "ReadTimeout"
    assert Path(dest + ".part").read_bytes() == b"HALF", \
        "the .part must SURVIVE a timeout — that is the resume path"


def test_fetch_one_completes_a_resumed_part_on_416(dm, tmp_path, monkeypatch):
    import httpx

    payload = b"COMPLETE"
    dest = str(tmp_path / "model.gguf")
    Path(dest + ".part").write_bytes(payload)
    monkeypatch.setattr(
        httpx, "stream",
        lambda *a, **kw: _Resp(416, {"etag": _sha(payload)}, []))
    ok, status = dm._fetch_one("https://x/m", dest)
    assert ok and "416" in status
    assert Path(dest).read_bytes() == payload


# ── fetch_real_brain: atomic output + artefact checksums ─────────────
def test_fetch_real_brain_writes_atomically_and_checksums_artefacts(
        tmp_path, monkeypatch):
    fb = _load("p11_fetch_real_brain", "scripts/fetch_real_brain.py")
    out = tmp_path / "brain_real.json"
    monkeypatch.setattr(fb, "OUT", str(out))
    monkeypatch.setattr(fb, "fetch_neuprint", lambda: None)

    # canned CSV fixtures through the REAL fetch_github — the sha256 of
    # every input artefact must travel with the derived file
    canon = {
        "degree": "total_degree\n9\n4\n2\n",
        "hubs": "type,instance,total_degree,bodyId\nAPL,APL,100,1\n",
        "summary": "neurons=21739\nedges=2500000\n",
        "nt": "top_nt,n_neurons\nGABA,5\n",
        "types": "cell_type,n_neurons\nAPL,1\n",
    }

    def fake_gh(path):
        key = {v: k for k, v in fb.FILES.items()}[path]
        text = canon[key]
        return text, _sha(text.encode())

    monkeypatch.setattr(fb, "_gh", fake_gh)
    assert fb.main() == 0
    assert out.exists()
    assert not (tmp_path / "brain_real.json.part").exists(), \
        "atomic rename — the app must never parse a half-written file"
    data = json.loads(out.read_text())
    assert set(data["artifacts_sha256"]) == {
        v.rsplit("/", 1)[-1] for v in fb.FILES.values()}
    # each recorded checksum matches its artefact bytes exactly
    for key in ("degree", "hubs"):
        fname = fb.FILES[key].rsplit("/", 1)[-1]
        assert data["artifacts_sha256"][fname] == _sha(canon[key].encode())
    assert data["stats"]["neurons"] == 21739
