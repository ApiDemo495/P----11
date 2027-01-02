#!/usr/bin/env python
"""Auto-download the preferred local AI model (app.agents tiers).

    >= 5 GB  Qwen/Qwen2.5-Coder-3B-Instruct-GGUF  Q4_K_M  (preferred)
    else     Qwen/Qwen2-0.5B-Instruct-GGUF       Q4_K_M

Always exits 0 on SKIP (offline / hub unavailable) so setup flows
keep going; prints a machine-readable status line.
"""
from __future__ import annotations

import argparse
import os
import sys

# fail fast when the Hub is unreachable (auto-start must never stall)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "8")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "8")
import logging as _logging

_logging.getLogger("huggingface_hub").setLevel(_logging.ERROR)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def ram_gb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:") or line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    try:
        import subprocess
        out = subprocess.run(["free", "-m"], capture_output=True, text=True,
                             timeout=3).stdout
        for line in out.splitlines():
            if line.lower().startswith("mem:"):
                return float(line.split()[1]) / 1024.0
    except Exception as exc:
        print(f"warn: could not probe RAM via `free -m`: {exc}", flush=True)
    return 4.0


# Mirror ladder: huggingface.co first, then the hf-mirror.com endpoint
# (HF_ENDPOINT convention), then ModelScope. Every rung records its exact
# status so a failed run prints the real code for each host.
MIRROR_TEMPLATES = (
    ("huggingface.co", "https://huggingface.co/{repo}/resolve/main/{file}"),
    ("hf-mirror.com", "https://hf-mirror.com/{repo}/resolve/main/{file}"),
    ("modelscope.cn",
     "https://www.modelscope.cn/models/{repo}/resolve/master/{file}"),
)


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _etag_sha256(headers) -> str | None:
    """A bare 64-hex ETag is the source's SHA-256 (HF LFS serves exactly
    that). Quoted or multipart ETags are not checksums — ignore them."""
    import re
    raw = (headers.get("x-linked-etag") or headers.get("etag")
           or "").strip().strip('"')
    m = re.fullmatch(r"[0-9a-fA-F]{64}", raw)
    return m.group(0).lower() if m else None


def _fetch_one(url: str, dest: str) -> tuple[bool, str]:
    """Stream ``url`` to ``dest`` via a RESUMABLE ``.part`` download.

    * HTTP Range resume — an interrupted 4 GB GGUF continues from its
      ``.part`` instead of restarting (``.part`` survives failures);
    * SHA-256 verification against the source ETag whenever the server
      publishes one (HF + hf-mirror LFS objects carry the content
      sha256 as their ETag) — a mismatch deletes the part and fails;
    * timeouts on every call (auto-start must never stall);
    * atomic rename — ``dest`` never shows a half-written file.
    """
    import httpx
    tmp = dest + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    try:
        with httpx.stream("GET", url, follow_redirects=True,
                          timeout=httpx.Timeout(15.0, read=60.0),
                          headers=headers) as r:
            if have and r.status_code == 206:
                mode = "ab"            # resumed where the .part stopped
                resumed = True
            elif r.status_code == 200:
                mode = "wb"            # full body (server ignored Range)
                have, resumed = 0, False
            elif have and r.status_code == 416:
                # .part already covers the whole object — verify + rename
                want = _etag_sha256(r.headers)
                if want and sha256_file(tmp) != want:
                    os.remove(tmp)
                    return False, "sha256 mismatch on resumed part"
                os.replace(tmp, dest)
                return True, "HTTP 416 part complete"
            else:
                return False, f"HTTP {r.status_code}"
            want_sha = _etag_sha256(r.headers)
            with open(tmp, mode) as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        if want_sha and sha256_file(tmp) != want_sha:
            os.remove(tmp)
            return False, "sha256 mismatch vs source ETag"
        os.replace(tmp, dest)
        return True, ("HTTP 206 resumed" if resumed else "HTTP 200")
    except httpx.HTTPError as exc:
        # KEEP the .part — the next attempt resumes it (Range)
        return False, type(exc).__name__


def mirror_ladder(repo: str, fname: str, path: str) -> list[dict]:
    """Try each mirror in order; stop at the first success."""
    rows: list[dict] = []
    for host, tpl in MIRROR_TEMPLATES:
        url = tpl.format(repo=repo, file=fname)
        ok, status = _fetch_one(url, path)
        rows.append({"host": host, "ok": ok, "status": status})
        print(f"[model] mirror {host}: {status}")
        if ok:
            break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ram", type=float, default=None,
                    help="override detected RAM (GB)")
    ap.add_argument("--dry-run", action="store_true",
                    help="only print which model would be fetched")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the file exists")
    ap.add_argument("--all", action="store_true",
                    help="download full failover roster fitting in detected RAM")
    args = ap.parse_args()

    from app.agents import LOCAL_MODELS, MODELS_DIR, pick_local_model_chain

    ram = args.ram if args.ram is not None else ram_gb()
    targets = pick_local_model_chain(ram) if args.all else [next(
        ((r, f, lab) for min_ram, r, f, lab in LOCAL_MODELS if ram >= min_ram),
        (LOCAL_MODELS[-1][1], LOCAL_MODELS[-1][2], LOCAL_MODELS[-1][3]),
    )]
    print(f"[model] detected RAM: {ram:.1f} GB -> {len(targets)} target(s)")
    if args.dry_run:
        for repo, fname, label in targets:
            path = os.path.join(MODELS_DIR, fname)
            print(f"[model] DRY-RUN [{label}] would fetch {repo}/{fname} -> {path}")
        return 0
    repo, fname, label = targets[0]
    path = os.path.join(MODELS_DIR, fname)
    if args.all:
        from app.agents import model_validation, write_model_sidecar
        os.makedirs(MODELS_DIR, exist_ok=True)
        for repo_i, fname_i, lab_i in targets:
            p_i = os.path.join(MODELS_DIR, fname_i)
            if os.path.exists(p_i) and not args.force:
                v = model_validation(p_i)
                if v["magic_ok"]:
                    print(f"[model] OK cached [{lab_i}]: {p_i}")
                    continue
            print(f"[model] fetching [{lab_i}]: {repo_i}/{fname_i}")
            rows = mirror_ladder(repo_i, fname_i, p_i)
            if rows and rows[-1]["ok"]:
                write_model_sidecar(p_i)
                print(f"[model] DONE [{lab_i}] -> {p_i}")
            else:
                print(f"[model] SKIP [{lab_i}] (mirrors unavailable)")
        return 0
    from app.agents import model_validation, write_model_sidecar
    if os.path.exists(path) and not args.force:
        v = model_validation(path)
        if v["magic_ok"]:
            if v["sha"].startswith("unverified"):
                write_model_sidecar(path)   # record checksum once
            print(f"[model] DONE already present: {path} "
                  f"({v['bytes'] / 1e9:.2f} GB, sha {model_validation(path)['sha']}, "
                  f"0 bytes fetched)")
            return 0
        print("[model] existing file is corrupt (not a GGUF) — re-fetching")
        os.remove(path)

    os.makedirs(MODELS_DIR, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
    except Exception as e:
        print(f"[model] huggingface_hub unavailable ({e.__class__.__name__}); "
              "using the HTTP mirror ladder")
        rows = mirror_ladder(repo, fname, path)
        if rows and rows[-1]["ok"]:
            rec = write_model_sidecar(path)
            print(f"[model] DONE -> {path} (sha256 {rec['sha256'][:12]}…)")
            return 0
        print("[model] SKIPPED every mirror failed: "
              + ", ".join(f"{r['host']} {r['status']}" for r in rows))
        return 0

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Resolve the REAL filename from the repo listing. The tier table names a
    # canonical file, but GGUF repos rename their quantisations; a hard-coded
    # name that 404s used to look like "huggingface is blocked". Exact match
    # wins, otherwise the first *.gguf that carries the quantisation tag.
    resolved = fname
    try:
        files = [f for f in list_repo_files(repo_id=repo) if f.endswith(".gguf")]
        if fname not in files and files:
            tag = fname.split(".")[0].rsplit("-", 1)[-1]     # e.g. q4_k_m
            preferred = [f for f in files if tag.lower() in f.lower()]
            resolved = (preferred or files)[0]
            print(f"[model] {fname} is not in {repo}; using {resolved}")
            # keep the tier table's path so the rest of the app agrees
            path = os.path.join(MODELS_DIR, fname)
    except Exception as e:
        print(f"[model] could not list {repo} ({e.__class__.__name__}) — "
              f"trying the canonical name")
        resolved = fname

    print(f"[model] downloading {repo}/{resolved} …")
    try:
        got = hf_hub_download(repo_id=repo, filename=resolved,
                              local_dir=MODELS_DIR)
        # A renamed file must still land at the path the app validates.
        want = os.path.join(MODELS_DIR, fname)
        if os.path.abspath(got) != os.path.abspath(want):
            try:
                os.replace(got, want)
                got = want
            except OSError:
                pass
        rec = write_model_sidecar(got)
        print(f"[model] DONE -> {got} (sha256 {rec['sha256'][:12]}…, "
              f"{rec['size'] / 1e9:.2f} GB)")
        return 0
    except Exception as e:
        reason = f"{e.__class__.__name__}: {str(e)[:160]}"
        print(f"[model] huggingface.co failed ({reason}); trying mirrors")
        rows = mirror_ladder(repo, fname, path)
        if rows and rows[-1]["ok"]:
            rec = write_model_sidecar(path)
            print(f"[model] DONE via mirror -> {path} (sha256 {rec['sha256'][:12]}…)")
            return 0
        print("[model] SKIPPED every mirror failed: "
              + ", ".join(f"{r['host']} {r['status']}" for r in rows)
              + " — huggingface.co "
              "or its CDN is unreachable from this host, or the repo/file "
              "name changed; the app stays fully usable and retries on the "
              "next attempt")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
