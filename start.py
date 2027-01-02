#!/usr/bin/env python3
"""start.py — the ENTIRE boot system in one stdlib-only Python file.

Replaces the old shell chain (devcontainer hooks -> auto_start.sh
-> setup.sh -> supervise.sh -> placeholder + flock files + curl).
That chain kept wedging in real Codespaces: curl-based health
checks, a flock fd leaking into hung editor-CLI children, and
unbounded git/pip steps. This file depends on NOTHING but
python3 itself:

    python3 start.py            foreground: provision + serve + watch
    python3 start.py --detach   (devcontainer hooks) returns in <1 s;
                                a detached copy does the work
    python3 start.py --stop     stop the detached instance
    python3 start.py --status   print what is answering on the port

Flow inside --serve:
  1. a placeholder page binds the port in a thread and answers
     200 / with live boot logs (the proxy never finds a dead port)
  2. venv + core requirements are provisioned (stamp-cached)
  3. `import app.main` must pass BEFORE the placeholder is stopped
  4. uvicorn runs as a child; when /api/health answers, the
     placeholder thread shuts down and the app owns the port
  5. a watchdog restarts the child on crashes (placeholder
     returns during restarts); a hung child is killed after
     120 s of failed health checks
Logs: data/boot.log (this file), data/server.log (uvicorn).
"""
from __future__ import annotations

import html
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
PORT = int(os.environ.get("PORT", "8000"))
DATA = os.path.join(ROOT, "data")
PIDFILE = os.path.join(DATA, "start.pid")
ENGINE_PIDFILE = os.path.join(DATA, "engine.pid")
START_LOCK = os.path.join(DATA, "start.lock")
STAMP = os.path.join(ROOT, ".setup_stamp")
BOOTLOG = os.path.join(DATA, "boot.log")
SERVERLOG = os.path.join(DATA, "server.log")
VENV_PY = os.path.join(ROOT, ".venv", "bin", "python")
HEALTH = f"http://127.0.0.1:{PORT}/api/health"

_state = {"stage": "starting", "detail": "booting"}
_child: subprocess.Popen | None = None


def log(msg: str) -> None:
    line = f"[start {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


# ── tiny HTTP helpers (urllib only — no curl anywhere) ──────────────
def http_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except urllib.error.HTTPError as e:
        return 200 <= e.code < 300
    except Exception:
        return False


def tcp_ok(port: int = PORT, timeout: float = 1.5) -> bool:
    """Is the port accepting connections at all?"""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def health_probe() -> tuple[bool, bool]:
    """(port_open, http_ok)."""
    if not tcp_ok():
        return False, False
    return True, http_ok(HEALTH, 8.0)


def healthy() -> bool:
    return http_ok(HEALTH, 8.0)


# ── placeholder: answers from second ~0 until the app is ready ─────
def _tail(path: str, n: int = 26) -> str:
    try:
        with open(path, errors="replace") as fh:
            return "".join(fh.readlines()[-n:]).strip() or "(empty)"
    except OSError:
        return "(no log yet)"


class _Placeholder(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/healthz"):
            return self._send(200, json.dumps(
                {"ok": True, "stage": _state["stage"]}))
        if self.path.startswith("/api/"):
            return self._send(503, json.dumps(
                {"ok": False, "stage": _state["stage"],
                 "reason": "engine still starting — page auto-refreshes"}))
        stage = html.escape(str(_state["stage"]))
        detail = html.escape(str(_state["detail"]))
        boot_t = html.escape(_tail(BOOTLOG))
        srv_t = html.escape(_tail(SERVERLOG))
        page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Starting…</title><meta http-equiv="refresh" content="3">
<style>body{{background:#0b0e13;color:#dbe4f0;font:14px system-ui;
margin:40px auto;max-width:820px;padding:0 18px}}
pre{{background:#11161f;border:1px solid #22304a;border-radius:8px;
padding:12px;overflow:auto;font-size:12px;white-space:pre-wrap}}</style>
</head><body><h1>⏳ app is starting — {stage}</h1>
<p>{detail}. This page refreshes itself; the app takes
over the moment it is healthy. Downloads, if any, happen here —
watch the logs below, not the terminal.</p>
<h3>boot log</h3><pre>{boot_t}</pre>
<h3>server log</h3><pre>{srv_t}</pre>
</body></html>"""
        return self._send(200, page, "text/html; charset=utf-8")


class _PlaceholderServer:
    def __init__(self):
        self.httpd: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> bool:
        if self.httpd is not None:
            return True
        for _ in range(30):                    # port may be draining
            try:
                self.httpd = ThreadingHTTPServer(("0.0.0.0", PORT),
                                                 _Placeholder)
                break
            except OSError:
                if healthy():
                    return False               # the app already owns it
                time.sleep(1)
        if self.httpd is None:
            log("WARN: placeholder could not bind the port")
            return False
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()
        log(f"placeholder serving on :{PORT}")
        return True

    def stop(self):
        """Synchronous: returns only when the port is actually free."""
        if self.httpd is not None:
            httpd, self.httpd = self.httpd, None
            httpd.shutdown()
            httpd.server_close()
            if self.thread:
                self.thread.join(timeout=3)


# ── provisioning ────────────────────────────────────────────────────
def _req_hash() -> str:
    try:
        with open(os.path.join(ROOT, "requirements.txt"), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return "none"


def _run(cmd, timeout_s, logfile=None):
    log("+ " + " ".join(str(c) for c in cmd))
    out = open(logfile, "ab") if logfile else None
    try:
        r = subprocess.run(cmd, timeout=timeout_s, stdout=out or None,
                           stderr=subprocess.STDOUT if out else None)
        return r.returncode
    except subprocess.TimeoutExpired:
        log(f"WARN: step timed out after {timeout_s}s: {cmd[0]}")
        return 124
    finally:
        if out:
            out.close()


def ensure_env() -> str:
    """Create venv + install core requirements when stale.
    Returns the interpreter to run the app with."""
    os.makedirs(os.path.join(DATA, "history"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    settings = os.path.join(DATA, "settings.json")
    if not os.path.exists(settings):
        with open(settings, "w") as fh:
            json.dump({"theme": "dark", "haptics": True, "sound": True,
                       "equity": 10.0, "risk_pct": 1.0}, fh)
    if not os.path.exists(VENV_PY):
        _state["stage"] = "creating virtualenv"
        _run([sys.executable, "-m", "venv", ".venv"], 300)
    py = VENV_PY if os.path.exists(VENV_PY) else sys.executable
    want = _req_hash()
    have = ""
    if os.path.exists(STAMP):
        with open(STAMP) as fh:
            have = fh.read().split(" ")[0].strip()
    if os.environ.get("SKIP_SETUP") == "1" or (have == want
                                               and py == VENV_PY):
        log("environment fresh — skipping provisioning")
        return py
    _state["stage"] = "downloading core requirements (pip)"
    rc = _run([py, "-m", "pip", "install", "-q",
               "--disable-pip-version-check", "--no-input",
               "--retries", "2", "--timeout", "30",
               "-r", "requirements.txt"], 900)
    if rc != 0:
        log(f"WARN: pip exited {rc} — attempting engine start anyway; "
            "provisioning will retry on the next launch")
        try:
            os.unlink(STAMP)
        except FileNotFoundError:
            pass
    else:
        log("core requirements installed ✓")
        with open(STAMP, "w") as fh:
            fh.write(f"{want} {int(time.time())}\n")
    return py


def git_update() -> None:
    """Opt-in ff-pull (disabled by default; enable via P11_AUTO_PULL=1)."""
    if os.environ.get("P11_AUTO_PULL") != "1":
        return
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        dirty = subprocess.run(["git", "diff", "--name-only"],
                               capture_output=True, text=True,
                               timeout=10, env=env).stdout.split()
        if dirty:
            log(f"auto-update skipped — dirty tree: {' '.join(dirty)}")
            return
        status = subprocess.run(["git", "status", "--porcelain"],
                                capture_output=True, text=True,
                                timeout=10, env=env).stdout.strip()
        if status:
            log("auto-update skipped — untracked/staged changes present")
            return
        before = subprocess.run(["git", "rev-parse", "HEAD"],
                                capture_output=True, text=True,
                                timeout=10, env=env).stdout.strip()
        r = subprocess.run(["git", "pull", "-q", "--ff-only"],
                           capture_output=True, text=True,
                           timeout=30, env=env)
        after = subprocess.run(["git", "rev-parse", "HEAD"],
                               capture_output=True, text=True,
                               timeout=10, env=env).stdout.strip()
        if r.returncode == 0 and before != after:
            log(f"code updated {before[:7]} -> {after[:7]}")
    except Exception as e:
        log(f"auto-update skipped ({e.__class__.__name__})")


def editor_extras() -> None:
    """Opt-in editor niceties (disabled by default; enable via P11_INSTALL_VSCODE_EXTS=1)."""
    if os.environ.get("P11_INSTALL_VSCODE_EXTS") != "1":
        return
    def work():
        try:
            have = subprocess.run(["timeout", "20", "code",
                                   "--list-extensions"],
                                  capture_output=True, text=True,
                                  timeout=30).stdout.lower()
            for ext in ("shd101wyy.markdown-preview-enhanced",
                        "yzhang.markdown-all-in-one"):
                if ext not in have:
                    subprocess.run(["timeout", "120", "code",
                                    "--install-extension", ext],
                                   capture_output=True, timeout=150)
        except Exception:
            pass
        try:
            subprocess.run([sys.executable,
                            "scripts/ensure_md_keybindings.py"],
                           capture_output=True, timeout=30)
        except Exception:
            pass
        try:
            subprocess.run(["bash", "scripts/fix_markdown_preview.sh"],
                           capture_output=True, timeout=30)
        except Exception:
            pass
        try:
            subprocess.run([sys.executable, "scripts/make_docs_html.py"],
                           capture_output=True, timeout=60)
        except Exception:
            pass
    threading.Thread(target=work, daemon=True).start()


def make_port_public() -> None:
    """Keep Codespaces port PRIVATE by default; public requires explicit opt-in.

    Earlier code forced port 8000 public unless P11_PRIVATE_PORT=1, exposing
    Settings/keys/webhooks/execution controls to the public internet.
    """
    name = os.environ.get("CODESPACE_NAME")
    if not name:
        return
    if os.environ.get("P11_ALLOW_PUBLIC_PORT", "").strip() != "1":
        log("port visibility: keeping PRIVATE (default safe). "
            "Set P11_ALLOW_PUBLIC_PORT=1 only if you explicitly want public access.")
        return
    log("SECURITY WARNING: P11_ALLOW_PUBLIC_PORT=1 — exposing port 8000 publicly!")
    def attempt() -> bool:
        try:
            r = subprocess.run(
                ["gh", "codespace", "ports", "visibility",
                 f"{PORT}:public", "-c", name],
                capture_output=True, text=True, timeout=25)
            if r.returncode == 0:
                return True
            log(f"port visibility attempt failed (gh {r.returncode}): "
                f"{(r.stderr or r.stdout or '').strip()[:160]}")
        except Exception as e:
            log(f"port visibility attempt skipped "
                f"({e.__class__.__name__})")
        return False
    def work():
        time.sleep(2)
        for _ in range(6):
            if attempt():
                log("port visibility -> public ✓")
                return
            time.sleep(30)
        log("WARN: could not force port public after 6 attempts — "
            "set it once via Ports tab > Port Visibility > Public")
    threading.Thread(target=work, daemon=True).start()


LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUPS = 2


def _rotate_log(path: str, max_bytes: int = LOG_MAX_BYTES,
                backups: int = LOG_BACKUPS) -> None:
    """Simple size-capped log rotation (max_bytes x backups)."""
    try:
        if not os.path.exists(path) or os.path.getsize(path) < max_bytes:
            return
        for idx in range(backups, 0, -1):
            src = path if idx == 1 else f"{path}.{idx - 1}"
            dst = f"{path}.{idx}"
            if os.path.exists(src):
                os.replace(src, dst)
    except OSError:
        pass


def _read_pidfile(path: str) -> int | None:
    try:
        with open(path) as fh:
            pid = int(fh.read().strip())
        return pid if pid > 0 and _pid_alive(pid) else None
    except (OSError, ValueError):
        return None


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _stop_pid_group(pid: int, timeout_s: float = 5.0) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    steps = max(1, int(timeout_s / 0.2))
    for _ in range(steps):
        if not _pid_alive(pid):
            return
        time.sleep(0.2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


# ── engine child ────────────────────────────────────────────────────
def launch_engine(py: str) -> subprocess.Popen:
    stale = _read_pidfile(ENGINE_PIDFILE)
    if stale:
        log(f"cleaning up stale engine pid {stale}")
        _stop_pid_group(stale)
    _unlink_quiet(ENGINE_PIDFILE)
    _rotate_log(SERVERLOG)
    out = open(SERVERLOG, "ab")
    try:
        proc = subprocess.Popen(
            [py, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0",
             "--port", str(PORT), "--workers", "1"],
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        out.close()
    _atomic_pidfile(proc.pid, path=ENGINE_PIDFILE)
    log(f"uvicorn launched (pid {proc.pid}) — log: data/server.log")
    return proc


def stop_engine(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
    _unlink_quiet(ENGINE_PIDFILE)


def _atomic_pidfile(pid: int, path: str = PIDFILE) -> None:
    """Replace a PID file atomically so lifecycle hooks see it."""
    os.makedirs(DATA, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "x") as fh:
            fh.write(f"{int(pid)}\n")
        os.replace(tmp, path)
    finally:
        _unlink_quiet(tmp)


def _claim_start_lock() -> bool:
    """Atomic, stdlib-only duplicate-launch guard for overlapping hooks."""
    os.makedirs(DATA, exist_ok=True)
    tmp = f"{START_LOCK}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "x") as fh:
            fh.write(f"{os.getpid()}\n")
        try:
            os.link(tmp, START_LOCK)
            return True
        except FileExistsError:
            pass
        except OSError as exc:
            log(f"WARN: cannot create starter lock ({exc.__class__.__name__})")
            return False

        try:
            old_stat = os.stat(START_LOCK)
            with open(START_LOCK) as lock_fh:
                old_pid = int(lock_fh.read().strip())
        except (OSError, ValueError):
            old_stat = None
            old_pid = 0
        if old_pid and _pid_alive(old_pid):
            return False
        if old_stat is not None:
            try:
                current = os.stat(START_LOCK)
                if current.st_ino == old_stat.st_ino:
                    os.unlink(START_LOCK)
            except OSError:
                pass
        try:
            os.link(tmp, START_LOCK)
            return True
        except (FileExistsError, OSError):
            return False
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _release_start_lock() -> None:
    try:
        with open(START_LOCK) as lock_fh:
            owner = int(lock_fh.read().strip())
        if owner == os.getpid():
            os.unlink(START_LOCK)
    except (OSError, ValueError):
        pass


def serve() -> int:
    def _term(signum, frame):
        stop_engine(_child)
        try:
            os.unlink(PIDFILE)
        except OSError:
            pass
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    os.makedirs(DATA, exist_ok=True)
    _atomic_pidfile(os.getpid())
    placeholder = _PlaceholderServer()
    placeholder.start()
    make_port_public()
    git_update()
    editor_extras()

    if os.environ.get("P11_AUTO_BACKTEST") == "1":
        def _deferred_backtest():
            time.sleep(600)
            _run(["bash", "scripts/run_backtest_once.sh"], 3600)
        threading.Thread(target=_deferred_backtest, daemon=True).start()
    py = ensure_env()

    if (not os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("P11_NO_AUTO_DOWNLOAD") != "1"):
        def _auto_bootstrap_assets() -> None:
            import glob
            # 1) Real macro & liquidity DB (DefiLlama + FRED + CoinGecko)
            macro_db = os.path.join(DATA, "market_store", "macro.db")
            try:
                need_macro = (not os.path.exists(macro_db)) or (
                    time.time() - os.path.getmtime(macro_db) > 86400)
                if need_macro and os.path.exists(os.path.join(ROOT, "scripts", "ingest_macro_data.py")):
                    log("auto-download: refreshing data/market_store/macro.db …")
                    _run([py, "scripts/ingest_macro_data.py"], 180, BOOTLOG)
            except Exception as exc:
                log(f"auto-download macro skipped ({exc})")
            # 2) Real market data lake top-up if missing
            lake_db = os.path.join(DATA, "market_store", "lake.db")
            try:
                if (not os.path.exists(lake_db) or os.path.getsize(lake_db) < 5_000_000) and os.path.exists(os.path.join(ROOT, "scripts", "ingest_massive_history.py")):
                    log("auto-download: bootstrapping data/market_store/lake.db …")
                    _run([py, "scripts/ingest_massive_history.py", "--profile", "standard", "--days", "65"], 900, BOOTLOG)
            except Exception as exc:
                log(f"auto-download lake skipped ({exc})")
            # 3) Local LLM GGUF (only if models/ is empty and auto-agent not disabled)
            try:
                ggufs = glob.glob(os.path.join(ROOT, "models", "*.gguf"))
                if (not ggufs
                        and os.environ.get("PREDICT_NO_AUTO_AGENT") != "1"
                        and os.path.exists(os.path.join(ROOT, "scripts", "download_models.py"))):
                    log("auto-download: fetching local GGUF model …")
                    _run([py, "scripts/download_models.py"], 900, BOOTLOG)
            except Exception as exc:
                log(f"auto-download LLM skipped ({exc})")
        threading.Thread(target=_auto_bootstrap_assets, name="auto-bootstrap",
                         daemon=True).start()

    if (os.environ.get("P11_AUTO_INSTALL_LOCAL_LLM") == "1"
            and os.environ.get("PREDICT_NO_AUTO_AGENT") != "1"):
        def _warm_local_llm() -> None:
            import shutil
            ollama_url = os.environ.get(
                "OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
            try:
                urllib.request.urlopen(f"{ollama_url}/api/tags",
                                       timeout=1.5).read()
                log(f"local LLM daemon already listening on {ollama_url}")
                return
            except Exception:
                pass
            binp = shutil.which("ollama")
            if not binp:
                log("local LLM: no ollama binary — embedded/cloud agents only")
                return
            try:
                subprocess.Popen([binp, "serve"],
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL,
                                 stdin=subprocess.DEVNULL,
                                 start_new_session=True, close_fds=True)
                log("local LLM: ollama serve spawned (detached)")
            except Exception as exc:
                log(f"local LLM: spawn failed ({exc})")
        threading.Thread(target=_warm_local_llm, name="warm-llm",
                         daemon=True).start()

    global _child
    fails = 0
    crash_times: list[float] = []
    max_restarts = int(os.environ.get("P11_MAX_RESTARTS_15M", "10"))
    window_s = 15 * 60.0

    def _log_crash_tail() -> None:
        try:
            with open(SERVERLOG, "rb") as _fh:
                _fh.seek(0, os.SEEK_END)
                size = _fh.tell()
                _fh.seek(max(0, size - 1200))
                tail = _fh.read().decode("utf-8", "replace").strip()
            if tail:
                last_lines = " | ".join(tail.splitlines()[-4:])
                log(f"last server log: {last_lines}")
        except OSError:
            pass

    def _record_crash_and_check() -> bool:
        now = time.time()
        crash_times.append(now)
        crash_times[:] = [t for t in crash_times if now - t <= window_s]
        if len(crash_times) >= max_restarts:
            _state["stage"] = f"halted: {len(crash_times)} crashes in 15m (see server log)"
            log(f"supervisor halted after {len(crash_times)} crashes in {int(window_s)}s")
            placeholder.start()
            return False
        return True

    while True:
        _state["stage"] = "starting engine"
        _state["detail"] = "uvicorn is booting"
        placeholder.stop()          # free the port BEFORE uvicorn binds
        _child = launch_engine(py)
        deadline = time.time() + 240
        is_up = False
        while time.time() < deadline:
            if _child.poll() is not None:
                log(f"engine exited rc={_child.returncode} during boot")
                _log_crash_tail()
                break
            if healthy():
                is_up = True
                break
            time.sleep(1)
        if is_up:
            _state["stage"] = "live"
            log(f"✓ app healthy on http://0.0.0.0:{PORT}")
            make_port_public()      # re-assert public on the real app
            fails = 0
        else:
            fails += 1
            backoff = min(120, 5 * (2 ** min(fails, 5)))
            stop_engine(_child)
            _child = None
            placeholder.start()
            if not _record_crash_and_check():
                return 1
            _state["stage"] = "engine failed to boot (see server log)"
            log(f"engine not healthy — placeholder restored, retry in {backoff} s (fail #{fails})")
            time.sleep(backoff)
            continue
        launched = time.time()
        dead = silent = 0
        while True:
            time.sleep(5)
            if _child.poll() is not None:
                fails += 1
                log(f"engine died rc={_child.returncode} — restarting")
                _log_crash_tail()
                placeholder.start()
                if not _record_crash_and_check():
                    return 1
                break
            port_open, ok = health_probe()
            if ok:
                dead = silent = 0
                fails = 0
            elif port_open:
                silent += 1
                dead = 0
            else:
                dead += 1
                silent = 0
            warm = time.time() - launched < 300
            if dead >= 12:                     # ~60 s with the port closed
                log("engine stopped listening (60 s) — restarting")
                stop_engine(_child)
                placeholder.start()
                if not _record_crash_and_check():
                    return 1
                break
            if silent >= (60 if not warm else 120):   # 5 min (10 in warm-up)
                log(f"engine unresponsive for {silent * 5}s — restarting")
                stop_engine(_child)
                placeholder.start()
                if not _record_crash_and_check():
                    return 1
                break
        time.sleep(min(60, 3 * (2 ** min(fails, 4))))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def running_pid() -> int | None:
    try:
        with open(PIDFILE) as fh:
            pid = int(fh.read().strip())
        return pid if _pid_alive(pid) else None
    except (OSError, ValueError):
        return None


def detach() -> int:
    if healthy():
        print("app already healthy — nothing to do", flush=True)
        return 0
    pid = running_pid()
    if pid:
        print(f"starter already running (pid {pid})", flush=True)
        return 0
    if not _claim_start_lock():
        pid = running_pid()
        if pid:
            print(f"starter already running (pid {pid})", flush=True)
        else:
            print("starter launch already in progress", flush=True)
        return 0
    try:
        if healthy():
            print("app already healthy — nothing to do", flush=True)
            return 0
        pid = running_pid()
        if pid:
            print(f"starter already running (pid {pid})", flush=True)
            return 0
        _rotate_log(BOOTLOG)
        with open(BOOTLOG, "ab") as out:
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--serve"],
                stdout=out, stderr=out, start_new_session=True)
        _atomic_pidfile(proc.pid)
        print(f"starter launched (pid {proc.pid}) — port {PORT} is "
              f"covered by the placeholder within seconds", flush=True)
        return 0
    finally:
        _release_start_lock()


def stop() -> int:
    pid = running_pid()
    if pid:
        _stop_pid_group(pid, timeout_s=5.0)
        _unlink_quiet(PIDFILE)
        print(f"stopped starter pid {pid}", flush=True)
    else:
        _unlink_quiet(PIDFILE)
        print("no starter running", flush=True)
    eng_pid = _read_pidfile(ENGINE_PIDFILE)
    if eng_pid:
        _stop_pid_group(eng_pid, timeout_s=5.0)
        print(f"stopped orphaned engine pid {eng_pid}", flush=True)
    _unlink_quiet(ENGINE_PIDFILE)
    return 0


def status() -> int:
    if healthy():
        print(f"port {PORT}: app HEALTHY")
    elif http_ok(f"http://127.0.0.1:{PORT}/healthz", 2):
        print(f"port {PORT}: placeholder (app still starting)")
    else:
        print(f"port {PORT}: NOTHING LISTENING (run: python3 start.py --detach)")
    pid = running_pid()
    print(f"starter pid: {pid or 'none'}")
    return 0


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) > 1 else "--detach"
    if arg == "--detach":
        return detach()
    if arg == "--serve":
        try:
            return serve()
        except KeyboardInterrupt:
            stop_engine(_child)
            return 0
    if arg == "--stop":
        return stop()
    if arg == "--status":
        return status()
    if arg in ("--foreground", "-f"):
        try:
            return serve()
        except KeyboardInterrupt:
            stop_engine(_child)
            return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
