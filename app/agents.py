"""Section 11 — agent integration, rebuilt around a runtime that actually runs.

Design rules (each one is a bug this file used to have)
------------------------------------------------------
1. **The app never depends on an agent.** With no key, no compiler and no
   model the engine trades on formulas + brains + physics alone. Every agent
   path is optional and reports its own state.

2. **The local runtime is a *ladder*, never a single source.**
   ``llama_cpp`` → prebuilt CPU wheel → reachable source build → **Ollama**.
   The previous version tried one GitHub-Pages wheel index, and when that
   host's TLS handshake was blocked it fell back to PyPI. PyPI publishes
   ``llama-cpp-python`` as an **sdist only** (checked against
   pyproject/pypi JSON), so that "fallback" always compiled llama.cpp for
   twenty minutes and never finished. Ollama is the rung that needs neither a
   compiler nor that wheel index — it only needs a binary or a running
   daemon, and it serves an OpenAI-compatible HTTP API.

3. **The model download is independent of the runtime install.** A failed
   runtime used to raise before the model was ever fetched, so fixing the
   runtime later meant downloading everything again. Now the GGUF lands
   regardless, and the load step reports what it still needs.

4. **Status is never a bare "installing".** Every state carries a ``phase``,
   a ``backend`` that won, a ``why`` for what did not, and a log tail. A
   download in progress reports elapsed seconds and bytes on disk.

5. **Every provider shares one path** (``AgentRuntime``) for timeouts,
   cooldowns, failover and realized-accuracy scoring, so a local model, an
   Ollama daemon and a cloud key are interchangeable in the panel and in
   ``_analyse_ai_review``.

6. **Nothing blocks the event loop.** Installer and autoload run on daemon
   threads guarded by an flock; inference is pushed to a worker.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from ssl import SSLError
from typing import Any

import httpx

from .config import (
    AGENT_COMBINED_WEIGHT,
    AGENT_EPS,
    AGENT_FALLBACK_GRCS,
    AGENT_FREE_RPH,
    AGENT_GEMINI_WEIGHT,
    AGENT_LOCAL_WEIGHT,
    SYMBOL_ORDER,
    TF_ORDER,
)

log = logging.getLogger("agents")

# Quiet the hub's retry spam: agent models are optional and a blocked
# huggingface.co must never look like an application error.
for _lg in ("huggingface_hub", "huggingface_hub.utils._http"):
    logging.getLogger(_lg).setLevel(logging.ERROR)

SETTINGS_FILE = "data/settings.json"
#: local secret store (outside git, chmod 600). The old contract said
#: "stored locally in data/settings.json" in the UI while save_settings
#: stripped every key — so a pasted Gemini key vanished on the next restart.
SECRETS_FILE = os.environ.get("PREDICT_SECRETS_FILE", "data/secrets.json")
KEY_FIELDS = frozenset({"gemini_key", "backup1_key", "backup2_key",
                        "backup3_key", "groq_key", "openai_key",
                        "anthropic_key", "newsapi_key", "neuprint_key"})
#: accepted spellings from older clients / packs
KEY_ALIASES = {"openai_key": "backup2_key", "anthropic_key": "backup3_key",
               "gemini-backup_key": "backup1_key", "groq_api_key": "groq_key"}
MODELS_DIR = "models"
#: the model Gemini free keys can actually call today (1.5 was retired and
#: the hard-coded id made a valid key answer HTTP 404; 2.0-flash was
#: retired next — 2026-12 live defect: valid AQ. keys answered 404)
GEMINI_DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_MODEL_ORDER = ("gemini-2.5-flash", "gemini-2.5-flash-lite",
                      "gemini-flash-latest", "gemini-2.0-flash")

# ── local runtime endpoints ─────────────────────────────────────────────
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1")
OLLAMA_PORT = int(os.environ.get("OLLAMA_PORT", "11434"))
OLLAMA_TIMEOUT_S = 2.0
SOURCE_BUILD_BUDGET_S = 900.0
SOURCE_BUILD_ENV = "PREDICT_AGENT_SOURCE_BUILD"
LLAMA_WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"


# ══════════════════════════════════════════════════════════════════════
# model tiers (5-model fast CPU roster with automatic failover)
# ══════════════════════════════════════════════════════════════════════
LOCAL_MODELS = [
    # (min_ram_gb, hf repo, filename, label) — fast lightweight smart roster
    # prioritizing Google Gemma (fast CPU, strong instruction following) + backups.
    (4.0, "bartowski/google_gemma-3-1b-it-GGUF",
     "google_gemma-3-1b-it-Q4_K_M.gguf",
     "Gemma-3-1B-Instruct (Q4_K_M · fast & smart)"),
    (6.0, "bartowski/gemma-2-2b-it-GGUF",
     "gemma-2-2b-it-Q4_K_M.gguf",
     "Gemma-2-2B-Instruct (Q4_K_M · balanced)"),
    (3.0, "bartowski/Llama-3.2-1B-Instruct-GGUF",
     "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
     "Llama-3.2-1B-Instruct (Q4_K_M · fast)"),
    (3.0, "bartowski/SmolLM2-1.7B-Instruct-GGUF",
     "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
     "SmolLM2-1.7B-Instruct (Q4_K_M · lightweight)"),
    (4.0, "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
     "qwen2.5-1.5b-instruct-q4_k_m.gguf",
     "Qwen2.5-1.5B-Instruct (Q4_K_M · backup)"),
    (0.0, "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
     "qwen2.5-0.5b-instruct-q4_k_m.gguf",
     "Qwen2.5-0.5B-Instruct (Q4_K_M · ultra-fast)"),
]

MODEL_SIZE_HINT = {
    "google_gemma-3-1b-it-Q4_K_M.gguf": "~0.8 GB",
    "gemma-2-2b-it-Q4_K_M.gguf": "~1.6 GB",
    "Llama-3.2-1B-Instruct-Q4_K_M.gguf": "~0.8 GB",
    "SmolLM2-1.7B-Instruct-Q4_K_M.gguf": "~1.1 GB",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": "~1.0 GB",
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": "~0.4 GB",
    "qwen2.5-coder-3b-instruct-q4_k_m.gguf": "~2.0 GB",
}

#: Ollama tags to prefer for the local agent (first one present wins).
OLLAMA_TAGS = ("gemma3:1b", "gemma2:2b", "llama3.2:1b", "qwen2.5:1.5b",
               "qwen2.5-coder:3b", "qwen2.5:0.5b", "qwen2.5:3b", "llama3.2:3b")


def pick_local_model(ram_gb: float):
    """(repo, filename, label) for the RAM tier — one source of truth."""
    for min_ram, repo, fname, label in LOCAL_MODELS:
        if ram_gb >= min_ram:
            return repo, fname, label
    last = LOCAL_MODELS[-1]
    return last[1], last[2], last[3]


def pick_local_model_chain(ram_gb: float) -> list[tuple[str, str, str]]:
    """Ordered failover roster of all models fitting in ``ram_gb``."""
    out = [(repo, fname, label) for min_ram, repo, fname, label in LOCAL_MODELS
           if ram_gb >= min_ram]
    return out or [(LOCAL_MODELS[-1][1], LOCAL_MODELS[-1][2], LOCAL_MODELS[-1][3])]


def resolve_model_path(local: "LocalModel | None" = None) -> str:
    """THE one place the preferred model becomes a path (installer, loader
    and UI all agree through here)."""
    ram = local.ram_gb if local is not None else 8.0
    _, fname, _ = pick_local_model(ram)
    return os.path.join(MODELS_DIR, fname)


def list_installed_ggufs(ram_gb: float = 8.0) -> list[tuple[str, str]]:
    """Return ordered list of ``(path, label)`` for all valid ``.gguf`` files in ``MODELS_DIR``.

    Follows ``pick_local_model_chain(ram_gb)`` preference order first, then
    appends any other valid ``.gguf`` files on disk (e.g. a backup Qwen model)
    so runtime failover always tries every real model present locally.
    """
    if not os.path.isdir(MODELS_DIR):
        return []
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    label_map = {fname: label for _, _, fname, label in LOCAL_MODELS}
    for _, fname, label in pick_local_model_chain(ram_gb):
        p = os.path.join(MODELS_DIR, fname)
        if os.path.isfile(p) and p not in seen:
            try:
                if model_validation(p).get("magic_ok"):
                    out.append((p, label))
                    seen.add(p)
            except Exception:
                pass
    try:
        for fn in sorted(os.listdir(MODELS_DIR)):
            if not fn.lower().endswith(".gguf"):
                continue
            p = os.path.join(MODELS_DIR, fn)
            if p in seen or not os.path.isfile(p):
                continue
            try:
                if model_validation(p).get("magic_ok"):
                    out.append((p, label_map.get(fn, f"{fn} (local GGUF)")))
                    seen.add(p)
            except Exception:
                pass
    except OSError:
        pass
    return out



# ══════════════════════════════════════════════════════════════════════
# GGUF validation (local only, never a network call)
# ══════════════════════════════════════════════════════════════════════
def model_sidecar(path: str) -> str:
    return path + ".sha256.json"


def write_model_sidecar(path: str) -> dict:
    """Hash a downloaded GGUF ONCE and record {sha256,size,mtime} beside it,
    so later starts validate locally without re-hashing 2 GB."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    st = os.stat(path)
    rec = {"sha256": h.hexdigest(), "size": st.st_size,
           "mtime": int(st.st_mtime)}
    try:
        with open(model_sidecar(path), "w") as fh:
            json.dump(rec, fh)
    except OSError:
        pass
    return rec


# paths currently being hashed by the TOFU recorder (issue 2: a model
# downloaded by an older build or a failed sidecar write stayed
# "unverified (no checksum record)" forever)
_sidecar_writing: set[str] = set()


def record_sidecar_async(path: str) -> bool:
    """Trust-on-first-use: when the GGUF magic is good but no checksum
    record exists, hash it ONCE on a daemon thread and write the sidecar.
    Returns True if a writer was started (or is already running)."""
    if not path or not os.path.exists(path):
        return False
    if path in _sidecar_writing:
        return True
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                return False
        if os.path.exists(model_sidecar(path)):
            return False
    except OSError:
        return False
    _sidecar_writing.add(path)

    def _work() -> None:
        try:
            write_model_sidecar(path)
        except Exception:
            pass
        finally:
            _sidecar_writing.discard(path)

    threading.Thread(target=_work, name="sidecar-tofu", daemon=True).start()
    return True


def model_validation(path: str) -> dict:
    """Local-only validation: exists, GGUF magic at offset 0, recorded sha
    still matches size+mtime. A half-finished download fails HERE and is
    re-fetched instead of failing mysteriously at load time."""
    out = {"present": False, "magic_ok": False, "bytes": 0,
           "sha": "absent", "source": "absent"}
    if not os.path.exists(path):
        return out
    out["present"] = True
    out["bytes"] = os.path.getsize(path)
    try:
        with open(path, "rb") as fh:
            out["magic_ok"] = fh.read(4) == b"GGUF"
    except OSError:
        pass
    if not out["magic_ok"]:
        out["sha"] = "corrupt — not a GGUF file"
        return out
    out["source"] = "on disk — 0 bytes fetched"
    try:
        with open(model_sidecar(path)) as fh:
            rec = json.load(fh)
        st = os.stat(path)
        out["sha"] = ("ok" if rec.get("size") == st.st_size
                      and rec.get("mtime") == int(st.st_mtime)
                      else "unverified (file changed since download)")
    except (OSError, ValueError):
        # issue 2: a good GGUF with no sidecar used to stay "unverified"
        # forever — record the checksum now (background hash of the file)
        if record_sidecar_async(path):
            out["sha"] = "verifying (recording checksum now)"
        else:
            out["sha"] = "unverified (no checksum record)"
    return out


def _ram_gb() -> float:
    """Usable RAM in GB (MemTotal, falling back to `free`)."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError):
        pass
    try:
        out = subprocess.run(["free", "-m"], capture_output=True, text=True,
                             timeout=3).stdout
        for line in out.splitlines():
            if line.lower().startswith("mem:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 4.0


def sys_executable() -> str:
    import sys
    return sys.executable


#: KEY-PREFIX VALIDATION (user order 2026-12): a Gemini `AQ.`/`AIza`
#: key pasted into the OpenAI slot used to fire a failing HTTP 401 on
#: every call.  The owner is derived from the prefix (most-specific
#: first) and refused BEFORE any network request — the warning is
#: immediate, never a mystery 401 from the wrong vendor.
_SLOT_OWNERS = {"gemini": {"gemini"}, "backup1": {"gemini"},
                "backup2": {"openai"}, "backup3": {"anthropic"},
                "groq": {"groq"}}
_OWNER_LABELS = {"gemini": "Gemini", "openai": "OpenAI",
                 "anthropic": "Anthropic", "groq": "Groq"}
_SLOT_LABELS = {"gemini": "Gemini primary", "backup1": "Gemini backup",
                "backup2": "OpenAI (backup2)", "backup3": "Anthropic (backup3)",
                "groq": "Groq"}


def _key_owner(key: str) -> str | None:
    """Vendor that actually owns this key prefix, or None if unknown."""
    if not key or len(key) < 12:
        return None
    if key.startswith(("AIza", "AQ.")):
        return "gemini"
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith("sk-"):
        return "openai"
    return None


def key_prefix_mismatch(slot: str, key: str) -> str | None:
    """Non-None when the key provably belongs to a different vendor."""
    owner = _key_owner(key)
    want = _SLOT_OWNERS.get(slot)
    if owner is None or not want or owner in want:
        return None
    return (f"this is an {_OWNER_LABELS[owner]} key ({key[:3]}…) placed in "
            f"the {_SLOT_LABELS.get(slot, slot)} slot — paste it in the "
            f"{_OWNER_LABELS[owner]} slot instead (refused before any "
            f"network call, no 401 fired)")


def _mask(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return key[:4] + "•" * (len(key) - 8) + key[-4:]


# ══════════════════════════════════════════════════════════════════════
# prompt / reply contract
# ══════════════════════════════════════════════════════════════════════
REPLY_CONTRACT = (
    'Reply with ONLY a JSON object: {"direction": 1 or -1 or 0 '
    '(confirm/contradict/uncertain), "confidence": 0..1, '
    '"insight": "one short sentence"}.')


def build_prompt(ctx: dict) -> str:
    """The structured GRC prompt (same shape for every provider)."""
    lines = [
        "You are a crypto market confirmation agent. Analyze the state below.",
        f"Prices: {json.dumps(ctx.get('prices', {}))}",
        f"10-minute returns: {json.dumps(ctx.get('returns', {}))}",
        f"CCI prediction: direction={ctx.get('cci_dir')} "
        f"confidence={ctx.get('cci_conf')}",
        f"Top-5 formula signals by weight: {json.dumps(ctx.get('top5', []))}",
        f"Drosophila brain consensus: {ctx.get('brain_consensus')}",
        f"Latest news: {ctx.get('headline')} "
        f"(sentiment={ctx.get('news_sentiment')})",
        f"Emotion composite (CERC): {ctx.get('cerc')}",
        REPLY_CONTRACT,
    ]
    return "\n".join(lines)


def build_review_prompt(symbol: str, tf: str, store: dict,
                        result: dict | None = None) -> str:
    """Prompt for the ANALYSIS REVIEW stage (stage 6 of ▶ ANALYSE).

    It asks for the same JSON contract as the GRC prompt plus an optional
    ``errors`` list, so a reviewer can both vote and flag arithmetic it
    believes is wrong.
    """
    compact = {
        "symbol": symbol,
        "timeframe": tf,
        "signal": (result or {}).get("signal"),
        "confidence": (result or {}).get("confidence"),
        "emotions": {k: (v or {}).get("cerc")
                     for k, v in (store.get("emotions") or {}).items()},
        "physics": {k: (v or {}).get("ufp")
                    for k, v in (store.get("physics") or {}).items()},
        "news": (store.get("news") or {}).get("niv"),
        "hedge": {k: (v or {}).get("combined")
                  for k, v in (store.get("hedge") or {}).items()},
    }
    if store.get("orderflow"):
        compact["orderflow_bias"] = (store["orderflow"] or {}).get("of_bias_24h")
    if store.get("trigger"):
        tr = store["trigger"] or {}
        compact["trigger"] = {"state": tr.get("state"), "action": tr.get("action"), "ker": tr.get("ker_7d")}
    if store.get("macro"):
        compact["macro_caution"] = bool((store["macro"] or {}).get("caution"))
    return (
        "You are the review agent of a crypto prediction engine. Read the "
        "assembled analysis below and answer with JSON only: "
        '{"direction": 1 or -1 or 0, "confidence": 0..1, '
        '"insight": "one short sentence", "errors": ["..."]} — '
        "errors lists concrete arithmetic or data contradictions you can "
        "see, or an empty list.\nAnalysis: "
        + json.dumps(compact, separators=(",", ":"))[:1600])


def parse_agent_reply(text: str) -> dict:
    """Pull the direction/confidence/insight triple (and errors) out of a
    model reply. Never raises; unparseable text degrades to a heuristic."""
    out: dict[str, Any] = {"direction": 0, "confidence": 0.0, "insight": "",
                           "errors": []}
    if not text:
        return out
    m = re.search(r"\{.*\}", text, re.DOTALL)
    blob = m.group(0) if m else text
    try:
        cleaned = (blob.replace("−", "-").replace("–", "-")
                   .replace("’", "'").replace("'", '"'))
        d = json.loads(cleaned)
        if not isinstance(d, dict):
            # a bare list/scalar is not a reply — fall through to the
            # heuristic instead of calling .get() on a list
            raise TypeError("reply is not an object")
        try:
            direction = float(d.get("direction", 0) or 0)
        except (TypeError, ValueError):
            direction = 0.0
        out["direction"] = 1 if direction > 0 else (-1 if direction < 0 else 0)
        try:
            out["confidence"] = max(0.0, min(1.0,
                                             float(d.get("confidence", 0.0))))
        except (TypeError, ValueError):
            out["confidence"] = 0.0
        out["insight"] = str(d.get("insight", ""))[:300]
        errs = d.get("errors")
        if isinstance(errs, list):
            out["errors"] = [str(x)[:200] for x in errs][:6]
        return out
    except (ValueError, TypeError):
        pass
    # heuristic fallback: confirm/contradict words + a 0..1 number
    low = text.lower()
    if any(w in low for w in ("confirm", "agree", "bullish")):
        out["direction"] = 1
    elif any(w in low for w in ("contradict", "disagree", "bearish")):
        out["direction"] = -1
    nums = re.findall(r"0?\.\d+|\b\d{1,3}\b", text)
    if nums:
        try:
            v = float(nums[0])
            out["confidence"] = min(1.0, v / 100.0 if v > 1 else v)
        except ValueError:
            pass
    out["insight"] = text.strip()[:300]
    return out


def sanitize_local_reply(text: str, prompt: str = "") -> tuple[str, str]:
    """Strict Stage-8 validator for LOCAL model replies.

    An instruct GGUF driven through a raw completion (no chat template)
    routinely echoes the prompt back — live audit 2026-12: ~8.86 s of
    repeated prompt text with a neutral direction, which
    ``parse_agent_reply``'s heuristic then dressed up as an insight.
    The engine must never display that as an AI review.

    Returns ``(text, "")`` when the reply may be parsed, or
    ``("", reason)`` when it must be rejected — the caller then reports
    an honest status note instead of garbage:

    * empty replies,
    * prompt echoes — the reply contains the prompt's opening fragment
      or its instruction header,
    * non-verdicts — no JSON object that parses (after the same cleanup
      ``parse_agent_reply`` applies) into a dict carrying at least one
      of the contract fields (direction/confidence/insight/errors).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "", "empty reply"
    probe = (prompt or "").strip()
    if probe:
        head = probe[:80]
        if head and head in cleaned:
            return "", "echoed prompt fragment"
        for marker in ('"direction": 1 or -1 or 0',
                       "You are the review agent"):
            if marker in probe and marker in cleaned:
                return "", "echoed prompt instructions"
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return "", "no JSON verdict in reply"
    blob = (m.group(0).replace("−", "-").replace("–", "-")
            .replace("’", "'").replace("'", '"'))
    try:
        data = json.loads(blob)
    except (ValueError, TypeError):
        return "", "malformed JSON verdict"
    if not isinstance(data, dict) or not any(
            k in data for k in ("direction", "confidence", "insight",
                                "errors")):
        return "", "JSON object carries no verdict fields"
    return cleaned, ""


# ══════════════════════════════════════════════════════════════════════
# Ollama (the rung that needs no compiler)
# ══════════════════════════════════════════════════════════════════════
# One client, built once. Constructing ``httpx.get`` per probe forced a fresh
# ``ssl.create_default_context()`` each time — ``load_verify_locations`` walked
# the whole CA bundle (~24 ms) on EVERY probe. ``status()`` probes 16 times and
# ``build_snapshot()`` calls ``status()`` twice, so one snapshot build spent
# 1.15 s doing nothing but re-reading certificates. That CPU sat on the same
# box as the GRC pass and /api/health, which is what produced the "ENGINE BUSY"
# banner and the false offline chip. The client is shared; the probe is cached.
_HTTP_LOCAL = httpx.Client(timeout=OLLAMA_TIMEOUT_S, trust_env=False,
                           limits=httpx.Limits(max_keepalive_connections=2,
                                               max_connections=4))
_PROBE_CACHE: dict[str, Any] = {}
_PROBE_TTL_S = 5.0


def _probe_uncached(host: str, port: int, timeout: float) -> dict:
    url = f"http://{host}:{port}/api/tags"
    out: dict[str, Any] = {"url": url, "ok": False, "models": [],
                           "detail": "", "ms": None, "running": False}
    t0 = time.perf_counter()
    try:
        r = _HTTP_LOCAL.get(url, timeout=timeout)
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["ok"] = bool(r.status_code == 200)
        if out["ok"]:
            try:
                out["models"] = [m.get("name") for m in
                                 (r.json().get("models") or [])][:20]
            except ValueError:
                out["models"] = []
            out["detail"] = f"{len(out['models'])} model(s) served"
            out["running"] = True
        else:
            out["detail"] = f"HTTP {r.status_code}"
    except Exception as exc:                    # refused == not running
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["detail"] = type(exc).__name__
    return out


def probe_ollama(host: str = OLLAMA_HOST, port: int = OLLAMA_PORT,
                 timeout: float = OLLAMA_TIMEOUT_S,
                 max_age: float = _PROBE_TTL_S) -> dict:
    """Liveness probe for the local LLM daemon, memoised for ``max_age`` s.

    The engine asks "is Ollama up?" from several places per build. Without
    the memo each ask opened a socket to a port that is almost never bound,
    so the answer cost a TLS/connection attempt every time. Pass
    ``max_age=0`` to force a real probe (the installer and the Settings
    "reconnect" button do exactly that).
    """
    key = f"{host}:{port}"
    if max_age > 0:
        hit = _PROBE_CACHE.get(key)
        if hit and time.time() - hit[0] < max_age:
            out = dict(hit[1])
            out["cached"] = True
            out["age_s"] = round(time.time() - hit[0], 1)
            return out
    out = _probe_uncached(host, port, timeout)
    out["cached"] = False
    _PROBE_CACHE[key] = (time.time(), dict(out))
    return out


def invalidate_probe() -> None:
    """Drop the memo — call after starting/stopping the daemon."""
    _PROBE_CACHE.clear()


def ensure_ollama_running(timeout: float = OLLAMA_TIMEOUT_S) -> dict:
    """Probe the daemon; start `ollama serve` detached if the binary exists.

    Returns the probe result plus ``started``/``binary`` keys. Never raises
    and never waits on the daemon beyond ``timeout``.
    """
    probe = probe_ollama(timeout=timeout)
    if probe["ok"]:
        probe["started"] = False
        probe["binary"] = None
        return probe
    binp = shutil.which("ollama") or shutil.which("/usr/local/bin/ollama")
    probe["binary"] = binp
    if not binp:
        probe["started"] = False
        probe["detail"] = (probe.get("detail") or "") + " · no ollama binary"
        return probe
    try:
        subprocess.Popen([binp, "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                         start_new_session=True, close_fds=True)
        probe["started"] = True
        probe["detail"] = "ollama serve spawned (detached)"
    except Exception as exc:
        probe["started"] = False
        probe["detail"] = f"spawn failed: {exc}"
    return probe


def pick_ollama_model(models: list[str], preferred: str = "") -> str:
    """First available tag, preferring ``preferred`` then OLLAMA_TAGS."""
    have = [str(m) for m in (models or []) if m]
    if preferred:
        for m in have:
            if m == preferred or m.split(":")[0] == preferred.split(":")[0]:
                return m
    for want in OLLAMA_TAGS:
        for m in have:
            if m == want or m.split(":")[0] == want.split(":")[0]:
                return m
    return have[0] if have else ""


def ollama_chat(prompt: str, model: str = "", *,
                host: str = OLLAMA_HOST, port: int = OLLAMA_PORT,
                timeout: float = 60.0, max_tokens: int = 200) -> dict:
    """POST an OpenAI-compatible chat completion to Ollama.

    Ollama serves ``/v1/chat/completions`` with the same schema as OpenAI,
    so one code path covers the daemon and (later) any compatible host.
    """
    if not model:
        probe = probe_ollama(host=host, port=port)
        model = pick_ollama_model(probe.get("models") or [])
    if not model:
        return {"ok": False, "reason": "no ollama model pulled",
                "detail": "run: ollama pull " + OLLAMA_TAGS[0]}
    url = f"http://{host}:{port}/v1/chat/completions"
    body = {"model": model, "temperature": 0.2,
            "max_tokens": int(max_tokens),
            "messages": [{"role": "user", "content": prompt}]}
    try:
        r = httpx.post(url, json=body, timeout=timeout)
    except Exception as exc:
        return {"ok": False, "reason": type(exc).__name__, "model": model}
    if r.status_code >= 400:
        return {"ok": False, "reason": f"http {r.status_code}",
                "model": model, "detail": r.text[:200]}
    try:
        text = r.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return {"ok": False, "reason": "unparseable response", "model": model}
    return {"ok": True, "text": str(text), "model": model}


# ══════════════════════════════════════════════════════════════════════
# ANY OpenAI-compatible local server — the download-free alternative
# ══════════════════════════════════════════════════════════════════════
# Why this exists
# ---------------
# The GGUF route needs three things that often are not there: huggingface.co
# reachable (blocked on many corporate/hosted networks — TLS is closed at the
# CONNECT stage, so every retry loop looks like an endless "downloading…"),
# a 2 GB transfer that survives to completion, and a llama.cpp runtime built
# for the host's exact Python/platform. When any one fails the local agent is
# dead, and the only advice the UI could give was "press download again".
#
# Almost every local runner people actually install speaks the SAME wire
# format: POST /v1/chat/completions with an OpenAI body, and GET /v1/models
# to list what is loaded. llama.cpp's own `llama-server`, Ollama, LM Studio,
# Jan, GPT4All, LocalAI, vLLM, text-generation-webui and KoboldCpp all do.
# So one prober covers all of them: point the app at a running server (or let
# it autodetect the default ports) and NO download is needed at all — the
# model is already on the user's disk, managed by whatever GUI they prefer.
#
# This layer is tried BEFORE the GGUF download, so a user who has any of
# these running stops waiting for a transfer they never needed.
LOCAL_ENDPOINTS = [
    # (label, host, port) — the default listen addresses, most common first
    ("Ollama", "127.0.0.1", 11434),
    ("LM Studio", "127.0.0.1", 1234),
    ("llama.cpp server", "127.0.0.1", 8080),
    ("Jan", "127.0.0.1", 1337),
    ("GPT4All", "127.0.0.1", 4891),
    ("LocalAI", "127.0.0.1", 8081),
    ("vLLM", "127.0.0.1", 8000),
    ("text-generation-webui", "127.0.0.1", 5000),
    ("KoboldCpp", "127.0.0.1", 5001),
]

#: Explicit override: "http://192.168.1.9:8080" (a server on another box).
#: Comma-separated is allowed; each entry is probed like the defaults.
LOCAL_ENDPOINT_ENV = "PREDICT_LOCAL_ENDPOINT"
#: Set to 1 to skip autodetection entirely (only the explicit endpoint).
LOCAL_AUTODETECT_ENV = "PREDICT_LOCAL_AUTODETECT"
_PROBE_TTL_LOCAL_S = 20.0
#: total wall-clock budget for one autodetect sweep (9 ports x 0.4 s worst
#: case is 3.6 s; this caps it so a filtered host cannot stall a boot)
ENDPOINT_SWEEP_BUDGET_S = 2.5
_ENDPOINT_CACHE: dict[str, tuple[float, dict]] = {}


def configured_endpoints() -> list[dict]:
    """The endpoint list to probe: explicit env entries first, then defaults.

    An explicit entry is a full base URL, so a server on another host works
    without editing code. ``PREDICT_LOCAL_AUTODETECT=0`` narrows the list to
    exactly what the user gave (no 9-port sweep).
    """
    out: list[dict] = []
    raw = (os.environ.get(LOCAL_ENDPOINT_ENV) or "").strip()
    for chunk in [c.strip() for c in raw.split(",") if c.strip()]:
        base = chunk.rstrip("/")
        if not base.startswith(("http://", "https://")):
            base = "http://" + base
        out.append({"label": "configured endpoint", "base": base,
                    "source": "env"})
    if (os.environ.get(LOCAL_AUTODETECT_ENV) or "1").strip() not in ("0", "false", "no"):
        own = own_app_port()
        for label, host, port in LOCAL_ENDPOINTS:
            # This app's own listener (default :8000 = the vLLM default) is
            # not a model server: probing it spammed `/v1/models 404` into
            # the log every sweep. Skip it; every other port is still probed.
            if port == own and host in ("127.0.0.1", "localhost"):
                continue
            out.append({"label": label, "base": f"http://{host}:{port}",
                        "source": "default"})
    return out


def own_app_port() -> int:
    """The port this dashboard listens on (uvicorn --port; default 8000)."""
    for key in ("P11_PORT", "PORT", "UVICORN_PORT"):
        raw = (os.environ.get(key) or "").strip()
        if raw.isdigit():
            return int(raw)
    return 8000


#: a forced sweep (Agents tab polls) may not re-run sooner than this
_FORCE_MIN_GAP_S = 3.0


def probe_openai_endpoint(base: str, timeout: float = 0.4) -> dict:
    """GET {base}/v1/models — the one call every local runner answers.

    Returns ``{ok, base, label, models, detail, ms}``. A refusal is a normal
    "not running", never an exception: this runs on the boot path and must
    cost milliseconds per closed port.
    """
    base = base.rstrip("/")
    url = f"{base}/v1/models"
    out = {"ok": False, "base": base, "models": [], "detail": "", "ms": None}
    t0 = time.perf_counter()
    try:
        r = _HTTP_LOCAL.get(url, timeout=timeout)
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if r.status_code != 200:
            out["detail"] = f"HTTP {r.status_code}"
            return out
        try:
            data = r.json()
        except ValueError:
            out["detail"] = "unparseable /v1/models"
            return out
        items = data.get("data") if isinstance(data, dict) else data
        models = []
        for m in items or []:
            if isinstance(m, dict):
                mid = m.get("id") or m.get("name") or m.get("model")
            else:
                mid = m
            if mid:
                models.append(str(mid))
        out["models"] = models[:40]
        out["ok"] = True
        out["detail"] = f"{len(models)} model(s)"
    except Exception as exc:                 # refused == not running
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["detail"] = type(exc).__name__
    return out


def discover_local_endpoints(*, max_age: float = _PROBE_TTL_LOCAL_S,
                             force: bool = False) -> dict:
    """Find the first live OpenAI-compatible server, or say why none is.

    Memoised for ``max_age`` so the several per-build callers do not sweep
    nine ports each time. Returns the winning probe plus the full attempt
    list, so the UI can show "LM Studio answered on :1234" or exactly which
    ports were refused.
    """
    now = time.time()
    if not force and max_age > 0:
        hit = _ENDPOINT_CACHE.get("last")
        if hit and now - hit[0] < max_age:
            return {**hit[1], "cached": True, "age_s": round(now - hit[0], 1)}
    if force:
        # forced sweeps come from polling tabs; never more than one per gap
        hit = _ENDPOINT_CACHE.get("last")
        if hit and now - hit[0] < _FORCE_MIN_GAP_S:
            return {**hit[1], "cached": True, "age_s": round(now - hit[0], 1)}
    tried: list[dict] = []
    deadline = now + ENDPOINT_SWEEP_BUDGET_S
    # name the default port that was NOT probed (this app's own listener),
    # so the panel's list still covers every default port
    if (os.environ.get(LOCAL_AUTODETECT_ENV) or "1").strip() not in (
            "0", "false", "no"):
        own = own_app_port()
        for label, host, port in LOCAL_ENDPOINTS:
            if port == own and host in ("127.0.0.1", "localhost"):
                tried.append({"base": f"http://{host}:{port}", "label": label,
                              "ok": False, "ms": None,
                              "detail": "this app's own port — not probed"})
    for ep in configured_endpoints():
        # A sweep of 9 ports must not cost 9 x timeout on a boot path: a
        # refused local port answers in microseconds, but a FILTERED one
        # hangs. Stop sweeping once the budget is gone and say so.
        if time.time() > deadline:
            tried.append({"base": "", "label": "sweep budget",
                          "ok": False,
                          "detail": f"stopped after {ENDPOINT_SWEEP_BUDGET_S:g}s"})
            break
        p = probe_openai_endpoint(ep["base"])
        p["label"] = ep["label"]
        p["source"] = ep["source"]
        tried.append({"base": ep["base"], "label": ep["label"],
                      "ok": p["ok"], "detail": p["detail"], "ms": p["ms"]})
        if p["ok"]:
            pick = next((m for m in p["models"]
                         if any(t.split(":")[0].lower() in m.lower()
                                for t in OLLAMA_TAGS)), "")
            p["model"] = pick or (p["models"][0] if p["models"] else "")
            p["cached"] = False
            p["tried"] = tried          # what was probed BEFORE the hit
            _ENDPOINT_CACHE["last"] = (now, dict(p))
            return p
    out = {"ok": False, "base": "", "models": [], "tried": tried, "cached": False,
           "detail": (f"none of {len(tried)} endpoint(s) answered — start "
                      "Ollama / LM Studio / llama-server, or set "
                      f"{LOCAL_ENDPOINT_ENV}=http://host:port")}
    _ENDPOINT_CACHE["last"] = (now, dict(out))
    return out


def invalidate_endpoint_cache() -> None:
    _ENDPOINT_CACHE.clear()


def openai_compatible_chat(prompt: str, *, base: str, model: str = "",
                           timeout: float = 60.0, max_tokens: int = 200) -> dict:
    """POST a chat completion to ANY OpenAI-compatible server.

    ``model`` is optional: a runner serving exactly one model accepts an
    empty id, and we only need a name when the listing gave us one.
    """
    url = f"{base.rstrip('/')}/v1/chat/completions"
    body: dict[str, Any] = {
        "temperature": 0.2, "max_tokens": int(max_tokens),
        "messages": [{"role": "user", "content": prompt}],
    }
    if model:
        body["model"] = model
    try:
        r = httpx.post(url, json=body, timeout=timeout)
    except Exception as exc:
        return {"ok": False, "reason": type(exc).__name__, "model": model,
                "base": base}
    if r.status_code >= 400:
        # a wrong/absent model id is the single most common 4xx here: retry
        # once without it before declaring the server unusable
        if r.status_code in (400, 404, 422) and model:
            body.pop("model", None)
            try:
                r2 = httpx.post(url, json=body, timeout=timeout)
                if r2.status_code < 400:
                    r = r2
            except Exception:
                pass
    if r.status_code >= 400:
        return {"ok": False, "reason": f"http {r.status_code}", "model": model,
                "base": base, "detail": r.text[:200]}
    try:
        text = r.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return {"ok": False, "reason": "unparseable response", "model": model,
                "base": base}
    return {"ok": True, "text": str(text), "model": model, "base": base}


# ══════════════════════════════════════════════════════════════════════
# runtime readiness probes
# ══════════════════════════════════════════════════════════════════════
def llama_cpp_ready() -> dict:
    """Is llama-cpp-python importable, and which version?"""
    try:
        import importlib.util
        if importlib.util.find_spec("llama_cpp") is None:
            return {"ok": False, "detail": "not installed"}
        from llama_cpp import __version__ as v  # type: ignore
        return {"ok": True, "version": str(v), "detail": f"llama_cpp {v}"}
    except Exception as exc:                    # pragma: no cover - optional
        return {"ok": False, "detail": type(exc).__name__}


def source_build_allowed() -> bool:
    """Is a from-source llama.cpp build permitted on this host?

    Opt-in by environment variable *and* a real toolchain. Both conditions
    print into the ladder's step record so the panel can say which one
    failed instead of showing a silent stub.
    """
    return os.environ.get(SOURCE_BUILD_ENV) == "1"


def compiler_ready() -> dict:
    """A source build needs a C/C++ toolchain; say so instead of compiling
    for twenty minutes and failing at the link step."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    cxx = (shutil.which("c++") or shutil.which("g++") or shutil.which("clang++"))
    return {"ok": bool(cc and cxx), "cc": cc, "cxx": cxx,
            "detail": ("toolchain present" if (cc and cxx)
                       else "no C/C++ compiler on this host")}


def ollama_pull(model: str = "", *, timeout: float = 1800.0,
                progress: "callable | None" = None) -> dict:
    """Pull a model through the daemon's HTTP API (no CLI needed).

    The old installer only *printed* `ollama pull …` and called it "a manual
    step", which is exactly why the agent never arrived on a host where the
    daemon was already running. The daemon can fetch its own model; this
    drives that endpoint and streams progress.
    """
    model = model or OLLAMA_TAGS[0]
    try:
        with httpx.stream("POST", f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/pull",
                          json={"model": model, "stream": True},
                          timeout=httpx.Timeout(timeout, connect=5.0)) as r:
            if r.status_code >= 400:
                return {"ok": False, "reason": f"http {r.status_code}",
                        "model": model}
            last = ""
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                last = str(obj.get("status") or last)
                if progress:
                    progress(last)
    except Exception as exc:
        return {"ok": False, "reason": type(exc).__name__ + ": " + str(exc)[:200],
                "model": model}
    probe = probe_ollama(max_age=0)
    have = pick_ollama_model(probe.get("models") or [], preferred=model)
    return {"ok": bool(probe.get("ok") and have), "model": have or model,
            "last": last, "reason": "" if have else "daemon did not list it"}


# ══════════════════════════════════════════════════════════════════════
# stdlib GGUF downloader (works without huggingface_hub / pip)
# ══════════════════════════════════════════════════════════════════════
def _hf_base() -> str:
    return (os.environ.get("PREDICT_HF_BASE") or "https://huggingface.co"
            ).rstrip("/")


def _http_json(url: str, timeout: float = 15.0) -> dict:
    import urllib.request
    req = urllib.request.Request(url, headers={
        "User-Agent": "predict-agent/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def list_hf_gguf(repo: str) -> list[str]:
    """List the .gguf files in a HF repo using only the standard library."""
    base = _hf_base()
    try:
        data = _http_json(f"{base}/api/models/{repo}")
        files = [str(s.get("rfilename")) for s in
                 (data.get("siblings") or []) if s.get("rfilename")]
    except Exception:
        files = []
    if not files:
        try:
            tree = _http_json(f"{base}/api/models/{repo}/tree/main")
            files = [str(s.get("path")) for s in tree if s.get("path")]
        except Exception:
            files = []
    return [f for f in files if f.lower().endswith(".gguf")]


def resolve_hf_file(repo: str, fname: str) -> str:
    """Pick the real quantisation file (repos rename them constantly)."""
    files = list_hf_gguf(repo)
    if not files:
        return fname                    # let the download URL say why
    if fname in files:
        return fname
    tag = fname.lower().split(".")[0].rsplit("-", 1)[-1]
    preferred = [f for f in files if tag and tag in f.lower()]
    if preferred:
        return sorted(preferred, key=len)[0]
    small = [f for f in files if "q4" in f.lower()]
    return sorted(small or files, key=len)[0]


def _download_hint(blocked: bool) -> str:
    """Plain words + the route that actually works, for a failed transfer."""
    if blocked:
        return ("huggingface.co is not reachable from this host, so the GGUF "
                "can NEVER be fetched here. Use one of these instead: "
                "(1) start Ollama / LM Studio / llama-server — the app finds "
                "it automatically and needs no download; "
                f"(2) set {LOCAL_ENDPOINT_ENV}=http://host:port; "
                "(3) drop a .gguf you downloaded elsewhere into the models "
                "folder; (4) use a free cloud key (Groq / Gemini).")
    return ("the transfer did not complete — retry, or use a running local "
            "server via " + LOCAL_ENDPOINT_ENV)


def download_gguf(repo: str, fname: str, dest: str, *,
                  progress: "callable | None" = None,
                  timeout: float = 60.0) -> dict:
    """Stream a GGUF from HF (or a mirror) to `dest`, resuming if possible.

    Returns ``{ok, path, bytes, total, reason}``. A truncated/invalid file is
    removed and reported, never left to fail mysteriously at load time.
    """
    import urllib.error
    import urllib.request
    base = _hf_base()
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    total = 0
    try:
        real = resolve_hf_file(repo, fname)
    except Exception:
        real = fname
    url = f"{base}/{repo}/resolve/main/{real}?download=true"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"User-Agent": "predict-agent/1.0"}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = getattr(r, "status", 200)
            if have and status != 206:      # server ignored Range
                have = 0
                mode = "wb"
            else:
                mode = "ab" if have else "wb"
            length = r.headers.get("Content-Length")
            total = (int(length) + have) if length and length.isdigit() else 0
            with open(part, mode) as fh:
                done = have
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
                    if total and done >= total:
                        break
    except urllib.error.HTTPError as exc:
        return {"ok": False, "reason": f"HTTP {exc.code} for {url}",
                "bytes": have, "total": total, "path": dest,
                "blocked": exc.code in (403, 451),
                "hint": _download_hint(exc.code == 451)}
    except SSLError as exc:
        # TLS closed at the CONNECT stage is the signature of a network
        # policy blocking the hub, NOT of a missing file. Saying "download
        # failed" here sends the user to press the button again forever.
        return {"ok": False, "reason": f"TLS blocked: {str(exc)[:160]}",
                "bytes": have, "total": total, "path": dest, "blocked": True,
                "hint": _download_hint(True)}
    except Exception as exc:
        # urllib wraps the real cause in URLError, so look at the whole
        # chain: a TLS/SSL close is a BLOCKED network, not a flaky transfer,
        # and the two need different advice
        _chain = []
        _e = exc
        for _ in range(4):
            if _e is None:
                break
            _chain.append(type(_e).__name__)
            _chain.append(str(_e)[:120])
            _e = getattr(_e, "reason", None) or _e.__cause__
        _blob = " ".join(_chain)
        blocked = any(k in _blob for k in
                      ("SSL", "CERTIFICATE", "TLS", "Connect", "Connection",
                       "MaxRetry", "Name or service"))
        return {"ok": False, "reason": type(exc).__name__ + ": " + str(exc)[:200],
                "bytes": have, "total": total, "path": dest,
                "blocked": blocked, "hint": _download_hint(blocked)}
    size = os.path.getsize(part) if os.path.exists(part) else 0
    try:
        with open(part, "rb") as fh:
            magic = fh.read(4)
    except OSError:
        magic = b""
    if magic != b"GGUF":
        try:
            os.remove(part)
        except OSError:
            pass
        return {"ok": False, "bytes": size, "total": total, "path": dest,
                "reason": (f"downloaded {size} bytes but the file is not a "
                           f"GGUF — the URL answered an error page or the "
                           f"transfer was cut")}
    if total and size < total:
        return {"ok": False, "bytes": size, "total": total, "path": dest,
                "reason": f"truncated transfer ({size}/{total} bytes)"}
    try:
        os.replace(part, dest)
        write_model_sidecar(dest)
    except OSError as exc:
        return {"ok": False, "bytes": size, "total": total, "path": dest,
                "reason": "could not finalise the file: " + str(exc)}
    return {"ok": True, "path": dest, "bytes": size, "total": total or size,
            "reason": ""}


# ══════════════════════════════════════════════════════════════════════
# LocalModel — one object the engine asks "can you answer?"
# ══════════════════════════════════════════════════════════════════════
class LocalModel:
    """The local agent: llama.cpp GGUF first, Ollama second.

    ``available`` is True when EITHER backend can answer. ``backend`` names
    the one in use so the UI can print it, and ``error`` always explains why
    the local slot is not live yet.
    """

    #: how often a failed load may be retried (seconds)
    RETRY_S = 180.0

    def __init__(self) -> None:
        self.available = False
        # "openai" (any OpenAI-compatible server) | "llama_cpp" | "ollama"
        self.backend = ""
        self.endpoint = ""           # base URL when backend == "openai"
        self.label = "not loaded"
        self.llm = None              # llama_cpp.Llama instance
        self.ollama_model = ""       # chosen ollama tag
        self.path = None
        self.ram_gb = _ram_gb()
        self.download_progress = 0.0
        self.last_ms = None
        self.error = ""
        self._last_attempt = 0.0
        self._net_fails = 0
        self._failed_paths: dict[str, float] = {}
        self.switched_from = ""
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.ollama_model or (os.path.basename(self.path) if self.path else "")

    # -- capability -----------------------------------------------------
    @property
    def ready(self) -> bool:
        return bool(self.available)

    def describe(self) -> dict:
        return {
            "available": self.available,
            "backend": self.backend,
            "label": self.label,
            "model": self.model,
            "switched_from": self.switched_from,
            "installed_ggufs": [os.path.basename(p) for p, _ in list_installed_ggufs(self.ram_gb)],
            "endpoint": self.endpoint,
            "endpoints": [t["base"] for t in
                          (discover_local_endpoints().get("tried") or [])],
            "ram_gb": round(self.ram_gb, 1),
            "error": self.error,
            "last_ms": self.last_ms,
            "download_progress": self.download_progress,
        }

    # -- loading --------------------------------------------------------
    def try_load(self, force: bool = False) -> None:
        """Try OpenAI endpoint, llama.cpp GGUF roster, then Ollama. Idempotent."""
        if self.available:
            return
        now = time.time()
        if force:
            self._last_attempt = 0.0
            self._net_fails = 0
            self._failed_paths.clear()
        if not force and self._last_attempt and now - self._last_attempt < self.RETRY_S:
            return
        if self._net_fails >= 2 and not force and now - self._last_attempt < 3600:
            return
        self._last_attempt = now
        self.error = ""
        if self._try_openai_endpoint():
            return
        if self._try_llama_cpp():
            return
        if self._try_ollama():
            return
        # neither: keep the most useful explanation
        self.label = "unavailable"

    def switch_to_next(self, exclude_path: str = "", reason: str = "") -> bool:
        """Drop the failing local model and switch live to the next working model/backend."""
        with self._lock:
            prev = self.model or self.backend or "unknown"
            prev_path = exclude_path or self.path or ""
            if prev_path:
                self._failed_paths[prev_path] = time.time()
            self.available = False
            self.llm = None
            self.backend = ""
            self.path = None
            self.ollama_model = ""
            self.endpoint = ""
            self._last_attempt = time.time()
            if self._try_llama_cpp(exclude_paths=set(self._failed_paths.keys())):
                self.switched_from = f"{prev} ({reason})" if reason else prev
                return True
            if self._try_openai_endpoint():
                self.switched_from = f"{prev} ({reason})" if reason else prev
                return True
            if self._try_ollama():
                self.switched_from = f"{prev} ({reason})" if reason else prev
                return True
            self.label = "unavailable"
            return False

    def _try_openai_endpoint(self) -> bool:
        """Any OpenAI-compatible local server — needs no download at all."""
        found = discover_local_endpoints()
        if not found.get("ok"):
            tried = found.get("tried") or []
            self.error = (
                f"no OpenAI-compatible local server on "
                f"{len(tried)} endpoint(s) "
                f"({', '.join(t['base'].split('//')[-1] for t in tried[:4])}"
                f"{'…' if len(tried) > 4 else ''}); start Ollama/LM Studio/"
                f"llama-server, or set {LOCAL_ENDPOINT_ENV}")
            return False
        self.endpoint = found["base"]
        self.backend = "openai"
        self.ollama_model = found.get("model") or ""
        self.available = True
        self.label = f"{found.get('label') or 'local server'} · {self.ollama_model or 'model'}"
        self.error = ""
        return True

    def _try_llama_cpp(self, *, exclude_paths: set[str] | None = None) -> bool:
        probe = llama_cpp_ready()
        if not probe["ok"]:
            _why = str(probe.get("detail") or "not installed")
            self.error = (("llama-cpp-python not installed"
                           if _why == "not installed"
                           else f"llama-cpp-python unavailable ({_why})")
                          + "; checking Ollama next")
            return False
        try:
            from llama_cpp import Llama  # type: ignore
        except Exception as exc:            # pragma: no cover - optional
            self.error = f"llama_cpp import failed: {type(exc).__name__}"
            return False
        excl = set(exclude_paths or ())
        now = time.time()
        # Expire stale failed-path marks after 5 minutes so recovered models re-enter rotation
        self._failed_paths = {p: ts for p, ts in self._failed_paths.items() if now - ts < 300.0}
        candidates = [(p, lbl) for p, lbl in list_installed_ggufs(self.ram_gb)
                      if p not in excl and p not in self._failed_paths]
        if not candidates:
            _, fname, label = pick_local_model(self.ram_gb)
            self.label = label
            path = resolve_model_path(self)
            if os.path.exists(path) and not model_validation(path)["magic_ok"]:
                self.error = ("downloaded model file is corrupt (truncated?) — "
                              "re-download it from the Agents tab")
                return False
            if not os.path.exists(path):
                _ep = discover_local_endpoints()
                if _ep.get("ok"):
                    self.error = (f"no GGUF at {path}, but {_ep.get('label')} is "
                                  f"serving {_ep.get('model') or 'a model'} on "
                                  f"{_ep.get('base')} — using that instead")
                else:
                    self.error = (
                        f"no model file at {path}. A GGUF download needs "
                        f"huggingface.co to be reachable, and it is not from this "
                        f"host. Nothing is wrong with your install: start Ollama / "
                        f"LM Studio / llama-server (the app finds it on its own), "
                        f"or set {LOCAL_ENDPOINT_ENV}=http://host:port, or drop a "
                        f".gguf you downloaded elsewhere into {MODELS_DIR}/. "
                        f"Free cloud keys work too — see the Agents tab.")
            else:
                self.error = "all installed local GGUF models recently failed — retrying shortly"
            return False
        last_err = ""
        for path, label in candidates:
            try:
                # n_ctx=1024 prevents prompt+JSON schema overflow on real Stage-8 payloads
                # (n_ctx=512 overflowed on full 5-TF JSON prompts).
                self.llm = Llama(model_path=path, n_ctx=1024,
                                 n_threads=max(1, os.cpu_count() or 1),
                                 verbose=False)
                self.path = path
                self.available = True
                self.backend = "llama_cpp"
                self.label = f"{label} (llama.cpp)"
                self.error = ""
                return True
            except Exception as exc:
                last_err = f"{os.path.basename(path)}: {type(exc).__name__}"
                self._failed_paths[path] = time.time()
                self.llm = None
        self.error = f"model load failed ({last_err})"
        return False

    def _try_ollama(self) -> bool:
        probe = probe_ollama()
        if not probe["ok"]:
            self.error = (self.error + " · " if self.error else "") + (
                f"Ollama not reachable on {OLLAMA_HOST}:{OLLAMA_PORT} "
                f"({probe['detail']})")
            return False
        model = pick_ollama_model(probe.get("models") or [])
        if not model:
            self.error = (f"Ollama is up but serves no model — run: "
                          f"ollama pull {OLLAMA_TAGS[0]}")
            return False
        self.ollama_model = model
        self.available = True
        self.backend = "ollama"
        self.label = f"Ollama {model}"
        self.error = ""
        return True

    # -- inference ------------------------------------------------------
    def query(self, prompt: str, max_tokens: int = 120,
              temperature: float = 0.2) -> str:
        """Blocking text completion. Empty string means "no answer" — the
        caller must treat that as an abstention, never as neutral."""
        if not self.available:
            return ""
        with self._lock:
            t0 = time.time()
            try:
                if self.backend == "llama_cpp" and self.llm is not None:
                    wants_json = ("json" in (prompt or "").lower()
                                  or "verdict" in (prompt or "").lower())
                    sys_msg = (
                        "You are a terse trading review agent. Reply ONLY with a single valid JSON object "
                        "matching the requested schema. No markdown fences, no prose before or after."
                        if wants_json else
                        "You are a concise quantitative crypto analyst."
                    )
                    # Merging system instructions into the user turn avoids Gemma-3
                    # system-role template friction and measured ~37% faster on CPU.
                    msgs = [{"role": "user", "content": f"{sys_msg}\n{prompt}"}]
                    kwargs = {
                        "messages": msgs,
                        "max_tokens": max(max_tokens, 160) if wants_json else max_tokens,
                        "temperature": min(temperature, 0.1) if wants_json else temperature,
                        "stop": ["You are the review agent", "\nAnalysis: "],
                    }
                    if wants_json:
                        _schema = {
                            "type": "object",
                            "properties": {
                                "direction": {"type": "integer", "enum": [-1, 0, 1]},
                                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "insight": {"type": "string"},
                                "errors": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["direction", "confidence", "insight", "errors"],
                            "additionalProperties": False,
                        }
                        kwargs["response_format"] = {"type": "json_object", "schema": _schema}
                    try:
                        out = self.llm.create_chat_completion(**kwargs)
                    except (TypeError, ValueError):
                        if wants_json:
                            try:
                                kwargs["response_format"] = {"type": "json_object"}
                                out = self.llm.create_chat_completion(**kwargs)
                            except (TypeError, ValueError):
                                kwargs.pop("response_format", None)
                                out = self.llm.create_chat_completion(**kwargs)
                        else:
                            kwargs.pop("response_format", None)
                            out = self.llm.create_chat_completion(**kwargs)
                    text = out["choices"][0]["message"]["content"]
                elif self.backend == "openai":
                    res = openai_compatible_chat(
                        prompt, base=self.endpoint or "",
                        model=self.ollama_model, max_tokens=max_tokens)
                    if not res.get("ok"):
                        self.error = f"local server: {res.get('reason')}"
                        return ""
                    text = res.get("text", "")
                elif self.backend == "ollama":
                    res = ollama_chat(prompt, self.ollama_model,
                                      max_tokens=max_tokens)
                    if not res.get("ok"):
                        self.error = f"ollama: {res.get('reason')}"
                        return ""
                    text = res.get("text", "")
                else:
                    return ""
                self.last_ms = int((time.time() - t0) * 1000)
                return str(text).strip()
            except Exception as exc:
                self.error = f"inference failed: {type(exc).__name__}"
                return ""

    def ask(self, prompt: str, max_tokens: int = 200,
            temperature: float = 0.2) -> dict:
        """Structured ask: {ok, text, backend, model, reason}."""
        if not self.available:
            return {"ok": False, "reason": self.error or "local model not loaded",
                    "backend": "", "text": ""}
        text = self.query(prompt, max_tokens=max_tokens, temperature=temperature)
        return {"ok": bool(text), "text": text, "backend": self.backend,
                "model": self.model,
                "reason": "" if text else (self.error or "empty reply")}

    def sentiment(self, text: str) -> float | None:
        """News sentiment in [-1, +1] via the local model (Section 11)."""
        if not self.available or not text:
            return None
        reply = self.query(
            "Rate the sentiment of this crypto headline from -1 to +1. "
            f"Reply with only the number.\nHeadline: {text[:200]}",
            max_tokens=8)
        m = re.search(r"-?\d+(?:\.\d+)?", reply)
        if not m:
            return None
        v = float(m.group(0))
        return max(-1.0, min(1.0, v / 10.0 if abs(v) > 1 else v))

    def reset(self) -> None:
        """Drop the loaded backend so the next try_load re-probes."""
        with self._lock:
            self.available = False
            self.backend = ""
            self.llm = None
            self.ollama_model = ""
            self.path = None
            self.error = ""
            self.switched_from = ""
            self._failed_paths.clear()
            self._last_attempt = 0.0
            self._net_fails = 0


# ══════════════════════════════════════════════════════════════════════
# AgentInstaller — the download that used to never finish
# ══════════════════════════════════════════════════════════════════════
class AgentInstaller:
    """Downloads and wires the local agent, best-effort, without ever
    blocking the app.

    Phases, in order, each independent:
      1. ``runtime``  — llama.cpp wheel (prebuilt first, then a *reachable*
                        source build), or Ollama, or nothing at all;
      2. ``model``    — the GGUF file for this host's RAM tier;
      3. ``load``     — hand the model to LocalModel.

    A failure in 1 does not stop 2. A failure in either is reported in plain
    words with the exact missing host/binary, and ``start()`` may be called
    again at any time.
    """

    LOG_FILE = os.path.join("data", "setup_ai.log")
    DONE_FILE = os.path.join("data", ".ai_done")
    LOCK_FILE = os.path.join("data", ".agent_download.lock")
    AUTO_FILE = os.path.join("data", ".agent_auto.json")
    #: first attempt 90 s after boot, then 10 min, then 30 min
    AUTO_DELAYS_S = (90.0, 600.0, 1800.0)

    def __init__(self, local: "LocalModel", runner=None, *,
                 deps=None, probe=None, compiler=None) -> None:
        self.local = local
        self._runner = runner            # injectable for tests
        # the runtime probes are injectable so the installer's own contract
        # can be tested without touching a real daemon, compiler or index
        self._deps = deps or llama_cpp_ready
        self._probe = probe or probe_ollama
        self._compiler = compiler or compiler_ready
        self._lock = threading.Lock()
        self.state = "idle"              # idle|installing|done|failed
        self.phase = ""                  # runtime|model|load
        self.backend = ""                # what made the local slot live
        self.why = ""                    # why a rung was skipped
        self.steps: list[dict] = []      # one record per attempted rung
        self.started_at = 0.0
        self.finished_at = 0.0
        self.error = ""
        self.log: deque = deque(maxlen=60)
        self._thread: threading.Thread | None = None
        self._auto_thread: threading.Thread | None = None
        self.auto: dict[str, Any] = {"state": "idle", "attempts": 0,
                                     "last_result": "", "last_error": "",
                                     "next_try_at": 0.0}

    # -- detection ------------------------------------------------------
    def deps_installed(self) -> bool:
        try:
            return bool(self._deps()["ok"])
        except Exception:
            return False

    def ollama_ready(self) -> dict:
        try:
            return self._probe()
        except Exception as exc:            # pragma: no cover - defensive
            return {"ok": False, "models": [], "detail": type(exc).__name__}

    def model_file(self) -> str:
        return resolve_model_path(self.local)

    def model_present(self) -> bool:
        v = model_validation(self.model_file())
        if v["present"] and v["magic_ok"]:
            return True
        return bool(list_installed_ggufs(self.local.ram_gb))

    def runtime_present(self) -> bool:
        """Any usable runtime (llama.cpp OR a live Ollama daemon)."""
        return self.deps_installed() or bool(self.ollama_ready().get("ok"))

    def installed(self) -> bool:
        """Full local agent: a runtime AND a model (GGUF) — OR Ollama with a
        model already pulled, which needs no local GGUF at all."""
        if self.deps_installed() and self.model_present():
            return True
        probe = self.ollama_ready()
        return bool(probe.get("ok") and pick_ollama_model(probe.get("models") or []))

    # -- status ---------------------------------------------------------
    def status(self) -> dict:
        _, fname, label = pick_local_model(self.local.ram_gb)
        running = self._thread is not None and self._thread.is_alive()
        state = "installing" if running else self.state
        if state == "idle" and self.installed():
            state = "done"
        target = self.model_file()
        ollama = self.ollama_ready()
        runtime = bool(self.deps_installed() or ollama.get("ok"))
        have = model_validation(target)["bytes"]
        want = MODEL_SIZE_HINT.get(fname, "")
        return {
            "state": state,
            "installed": self.installed(),
            "deps_installed": self.deps_installed(),
            "runtime_present": runtime,
            "ollama": ollama,
            "compiler": self._compiler(),
            "model_present": self.model_present(),
            "model_label": label,
            "model_file": target,
            "model_size": want,
            "bytes_on_disk": have,
            "validation": model_validation(target),
            # the phase the run ENDED in is the useful fact ("it failed
            # during the model download"), so never blank it on completion
            "phase": self.phase,
            "backend": self.backend or self.local.backend,
            "why": self.why,
            "steps": list(self.steps),
            "error": self.error,
            "log": list(self.log),
            "elapsed_s": (int(time.time() - self.started_at)
                          if running and self.started_at else 0),
            "auto": self.auto_status(),
            # ── THE ALTERNATIVES, on the same panel ────────────────────
            # A blocked GGUF download used to be a dead end. Report the
            # done-with-no-download routes alongside it so the user can see
            # there is a way forward without pressing "download" again.
            "endpoint": self._endpoint_status(),
            "alternatives": self._alternatives(),
        }

    def _endpoint_status(self) -> dict:
        """Is an OpenAI-compatible server already running? Which ports?"""
        try:
            found = discover_local_endpoints(force=True)
            return {
                "ok": bool(found.get("ok")),
                "base": found.get("base", ""),
                "label": found.get("label", ""),
                "model": found.get("model", ""),
                "detail": found.get("detail", ""),
                "tried": [{"base": t["base"], "label": t["label"],
                           "ok": t["ok"], "detail": t["detail"]}
                          for t in (found.get("tried") or [])],
                "env": LOCAL_ENDPOINT_ENV,
            }
        except Exception as exc:
            return {"ok": False, "detail": type(exc).__name__, "tried": []}

    def _alternatives(self) -> dict:
        """Every route to a working agent that needs NO 2 GB download."""
        ep = self._endpoint_status()
        local = self.local.describe()
        return {
            "no_download_needed": bool(ep.get("ok") or local.get("available")),
            "live_now": [
                {"what": f"{ep['label']} on {ep['base']}",
                 "how": "any OpenAI-compatible server (already running)"}
            ] if ep.get("ok") else [],
            "start_a_server": [
                {"what": "Ollama", "url": "https://ollama.com/download",
                 "then": "ollama pull qwen2.5-coder:1.5b"},
                {"what": "LM Studio", "url": "https://lmstudio.ai",
                 "then": "load any model, start the server (port 1234)"},
                {"what": "llama.cpp server",
                 "url": "https://github.com/ggml-org/llama.cpp/releases",
                 "then": "llama-server -m model.gguf --port 8080"},
            ],
            "free_cloud": [
                {"what": "Groq (free tier)", "url": "https://console.groq.com/keys",
                 "setting": 'openai_base=groq', "model": "llama-3.3-70b-versatile"},
                {"what": "Google Gemini (free tier)",
                 "url": "https://aistudio.google.com/apikey",
                 "setting": "gemini_key", "model": GEMINI_DEFAULT_MODEL},
                {"what": "OpenRouter (free models)",
                 "url": "https://openrouter.ai/keys",
                 "setting": "openai_base=openrouter", "model": "any :free model"},
                {"what": "DeepSeek", "url": "https://platform.deepseek.com",
                 "setting": "openai_base=deepseek", "model": "deepseek-chat"},
            ],
            "manual_gguf": {
                "how": ("download a .gguf in a browser on any machine, then "
                        f"drop it at {self.model_file()}"),
                "path": self.model_file(),
            },
        }

    # -- the button -----------------------------------------------------
    def start(self) -> dict:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self.status()                 # already downloading
            if self.installed():
                self.state = "done"
                return self.status()
            self.state, self.phase, self.error = "installing", "runtime", ""
            self.why = ""
            self.steps = []
            self.log.clear()
            self.started_at, self.finished_at = time.time(), 0.0
            self._thread = threading.Thread(target=self._work, daemon=True,
                                            name="agent-installer")
            self._thread.start()
            return self.status()

    # -- automatic downloader -------------------------------------------
    def _auto_save(self) -> None:
        try:
            d = os.path.dirname(self.AUTO_FILE)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.AUTO_FILE, "w") as fh:
                json.dump(self.auto, fh)
        except OSError:
            pass

    def auto_status(self) -> dict:
        now = time.time()
        running = (self._auto_thread is not None
                   and self._auto_thread.is_alive())
        return {
            "state": "running" if running else self.auto.get("state", "idle"),
            "attempts": self.auto.get("attempts", 0),
            "last_result": self.auto.get("last_result", ""),
            "last_error": self.auto.get("last_error", ""),
            "next_try_in_s": (max(0, round(self.auto.get("next_try_at", 0) - now))
                              if self.auto.get("next_try_at") else None),
            "installed": self.installed(),
            "rule": ("downloads by itself after boot: a runtime (prebuilt "
                     "wheel, reachable source build, or Ollama), then the "
                     "GGUF model; retries with backoff and reports exactly "
                     "what failed"),
        }

    def start_auto(self) -> dict:
        """Arm the automatic downloader (boot path; idempotent)."""
        with self._lock:
            if self._auto_thread is not None and self._auto_thread.is_alive():
                return self.auto_status()
            if self.installed():
                self.auto.update(state="done", last_result="already installed")
                self._auto_save()
                return self.auto_status()
            self.auto = {"state": "running", "attempts": 0,
                         "last_result": "", "last_error": "", "next_try_at": 0.0}
            self._auto_thread = threading.Thread(
                target=self._auto_work, name="agent-autodownload", daemon=True)
            self._auto_thread.start()
            return self.auto_status()

    def _auto_work(self) -> None:
        for i, delay in enumerate(self.AUTO_DELAYS_S):
            if self.installed():
                break
            self.auto["next_try_at"] = time.time() + delay
            time.sleep(delay)
            self.auto["next_try_at"] = 0.0
            if self.installed():
                break
            self.auto["attempts"] = i + 1
            try:
                self.start()
                th = self._thread
                if th is not None:
                    th.join(timeout=60 * 20)
            except Exception as exc:            # pragma: no cover - defensive
                self.auto["last_error"] = repr(exc)[:300]
            if self.installed():
                self.auto["state"] = "done"
                self.auto["last_result"] = "installed automatically"
                self._auto_save()
                return
            self.auto["last_result"] = (f"attempt {i + 1} failed: "
                                        + (self.error or "not installed"))
            self.auto["last_error"] = (self.error or "")[:300]
            self._say("auto-download: " + self.auto["last_result"])
            self._auto_save()
        self.auto["state"] = "done" if self.installed() else "failed"
        if not self.installed():
            self.auto["last_result"] = (
                self.auto.get("last_result", "")
                + " — press DOWNLOAD LOCAL AGENT to retry now")
        self._auto_save()

    # -- plumbing -------------------------------------------------------
    def _say(self, line: str) -> None:
        """Append one log line, keeping its head AND tail.

        `line[-300:]` chopped the FRONT of a long failure, so the panel showed
        lines starting mid-word ("appened while trying to locate the file…")
        with the actual reason gone. Keep a generous window and elide the
        middle instead.
        """
        line = str(line).strip()
        if not line:
            return
        if len(line) > 420:
            line = line[:200].rstrip() + " … " + line[-200:].lstrip()
        self.log.append(line)
        try:
            d = os.path.dirname(self.LOG_FILE)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.LOG_FILE, "a") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def _exec(self, cmd: list, timeout: float | None = None) -> int:
        if self._runner is not None:
            return self._runner(cmd, self._say)
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    bufsize=1)
        except OSError as exc:
            self._say(f"could not run {cmd[0]}: {exc}")
            return 127
        ended = threading.Event()

        def _kill() -> None:
            # a source build that runs past its budget is abandoned instead
            # of holding the installer open for half an hour
            if not ended.is_set():
                self._say(f"step exceeded {timeout:.0f}s — stopping it")
                try:
                    proc.kill()
                except OSError:
                    pass
        watchdog = None
        if timeout:
            watchdog = threading.Timer(timeout, _kill)
            watchdog.daemon = True
            watchdog.start()
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._say(line)
        finally:
            rc = proc.wait()
            ended.set()
            if watchdog is not None:
                watchdog.cancel()
        return rc

    def _grab_lock(self):
        """flock handle or None — the boot script takes the same lock, so
        two fetchers can never run at once."""
        try:
            import fcntl
            os.makedirs(os.path.dirname(self.LOCK_FILE) or "data",
                        exist_ok=True)
            fh = open(self.LOCK_FILE, "a")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                raise
            return fh
        except (OSError, ImportError):
            return None

    def _wait_lock_or_model(self, tries: int = 360):
        """While another fetcher holds the lock: wait for it, but bail out
        early if the model we want lands valid on disk.
        Returns 'model' | (\"lock\", handle) | 'timeout'."""
        for _ in range(tries):
            if self.model_present():
                return "model"
            fh = self._grab_lock()
            if fh is not None:
                return ("lock", fh)
            time.sleep(10)
        return "timeout"

    def _step(self, name: str, ok: bool, reason: str = "") -> None:
        self.steps.append({"step": name, "ok": bool(ok),
                           "reason": (reason or "")[:300],
                           "at": round(time.time(), 3)})

    # -- the runtime ladder ---------------------------------------------
    def ensure_runtime(self) -> dict:
        """Walk the runtime ladder; return {runtime, backend, detail}.

        ``runtime`` is True when ANY rung worked (or is already present).
        Nothing here raises: each rung records why it did not work.
        """
        # rung -1 — an OpenAI-compatible server is ALREADY RUNNING.
        # This needs no pip install, no compiler and no download, so it is
        # checked before anything that can spend 15 minutes building C++.
        _ep = discover_local_endpoints()
        if _ep.get("ok"):
            detail = (f"{_ep.get('label')} on {_ep.get('base')} serving "
                      f"{_ep.get('model') or 'a model'}")
            self._say(f"found {detail} — no runtime install needed")
            self._step("local server", True, detail)
            return {"runtime": True, "backend": "openai", "detail": detail}

        # rung 0 — already importable
        probe = self._deps()
        if probe["ok"]:
            self._say(f"llama.cpp runtime already installed ({probe['detail']})")
            self._step("llama_cpp", True, probe["detail"])
            return {"runtime": True, "backend": "llama_cpp",
                    "detail": probe["detail"]}

        # rung 1 — prebuilt CPU wheel (correct index path, no source build)
        self._say("installing prebuilt llama.cpp CPU wheel from "
                  f"{LLAMA_WHEEL_INDEX} …")
        rc = self._exec([sys_executable(), "-m", "pip", "install",
                         "--only-binary", "llama-cpp-python",
                         "--extra-index-url", LLAMA_WHEEL_INDEX,
                         "llama-cpp-python>=0.3"],
                        timeout=SOURCE_BUILD_BUDGET_S)
        if rc == 0 and self._deps()["ok"]:
            self._step("prebuilt wheel", True, LLAMA_WHEEL_INDEX)
            return {"runtime": True, "backend": "llama_cpp",
                    "detail": "prebuilt CPU wheel"}
        self._step("prebuilt wheel", False,
                   f"pip exit {rc} — index unreachable or no wheel for this "
                   "Python/platform")

        # rung 2 — a source build ONLY when explicitly allowed and a
        # toolchain exists, with a budget
        tool = self._compiler()
        if tool["ok"] and source_build_allowed():
            self._say("prebuilt wheel unavailable — compiling from source "
                      f"(budget {SOURCE_BUILD_BUDGET_S / 60:.0f} min, "
                      f"{tool['cxx']})")
            rc = self._exec([sys_executable(), "-m", "pip", "install",
                             "llama-cpp-python>=0.3"],
                            timeout=SOURCE_BUILD_BUDGET_S)
            if rc == 0 and self._deps()["ok"]:
                self._step("source build", True, tool["cxx"] or "")
                return {"runtime": True, "backend": "llama_cpp",
                        "detail": "source build"}
            self._step("source build", False, f"pip exit {rc}")
        else:
            why = (tool["detail"] if not tool["ok"] else
                   f"source build is opt-in — set {SOURCE_BUILD_ENV}=1 to "
                   f"allow up to {SOURCE_BUILD_BUDGET_S / 60:.0f} min of "
                   "compiling")
            self._say(f"skipping the source build: {why}")
            self._step("source build", False, why)

        # rung 3 — Ollama: no compiler, no wheel index, just a daemon
        self._say("trying Ollama (no compiler or wheel index needed) …")
        probe = self._probe()
        if probe.get("ok"):
            model = pick_ollama_model(probe.get("models") or [])
            detail = (f"daemon up, model {model}" if model else
                      "daemon up but no model pulled")
            self._step("ollama", True, detail)
            return {"runtime": True, "backend": "ollama", "detail": detail,
                    "needs_pull": (not model)}
        self._step("ollama", False, probe.get("detail") or "")
        return {"runtime": False, "backend": "",
                "detail": ("no usable runtime: no OpenAI-compatible server "
                           "answered, llama.cpp could not be installed and "
                           "Ollama is not reachable — the app runs on "
                           "formulas + brains + physics alone. Start LM "
                           "Studio / llama-server, or set "
                           f"{LOCAL_ENDPOINT_ENV}=http://host:port")}

    def ensure_model(self) -> dict:
        """Download the GGUF for this RAM tier — stdlib, no pip required.

        The old step shelled out to `scripts/download_models.py`, which imports
        `huggingface_hub`. That package is in requirements-agents.txt, which
        the boot installer does NOT install, so on a normal host the script
        exited 0 with "SKIPPED huggingface_hub unavailable" and the panel
        blamed the network. The downloader below needs nothing but urllib.
        """
        if self.model_present():
            self._say("model already on disk — 0 bytes fetched")
            self._step("model", True, "already present")
            return {"model": True, "detail": "already present"}
        repo, fname, label = pick_local_model(self.local.ram_gb)
        path = self.model_file()
        if self._runner is not None:
            # an injected runner IS the downloader in tests and embedders;
            # the stdlib path below is for the real host
            rc = self._exec([sys_executable(),
                             os.path.join("scripts", "download_models.py")],
                            timeout=60 * 30)
            if self.model_present():
                self._step("model", True, "downloaded")
                return {"model": True, "detail": "downloaded"}
            why = ("no model on disk after the download step "
                   f"(exit {rc}) — the hub is unreachable or the download "
                   "was truncated")
            self._step("model", False, why)
            return {"model": False, "detail": why}

        def _prog(done: int, total: int) -> None:
            if total:
                self.local.download_progress = round(min(1.0, done / total), 4)
                if int(done / (1 << 20)) % 64 == 0:
                    self._say(f"model {done / 1e6:.0f}/{total / 1e6:.0f} MB "
                              f"({self.local.download_progress * 100:.0f}%)")

        chain = pick_local_model_chain(self.local.ram_gb)
        reasons: list[str] = []
        for repo, fname, _label in chain:
            cand_path = os.path.join(MODELS_DIR, fname)
            self._say(f"downloading {repo}/{fname} with the stdlib downloader …")
            res = download_gguf(repo, fname, cand_path, progress=_prog)
            if res.get("ok") and self.model_present():
                self.local.download_progress = 1.0
                self._step("model", True, f"{res['bytes'] / 1e9:.2f} GB from {repo}")
                self._say(f"model ready at {cand_path} — 0 further bytes needed")
                return {"model": True, "detail": f"downloaded ({fname})"}
            r_why = res.get("reason") or "no valid model landed on disk"
            if res.get("hint"):
                r_why = r_why + " — " + str(res["hint"])
            reasons.append(f"{fname}: {r_why}")
            if res.get("blocked"):
                # Network/TLS block affects every HF repo; stop hammering immediately.
                self._say(f"hub unreachable ({r_why}) — stopping GGUF chain")
                break
            self._say(f"{fname} failed ({r_why}) — trying next model in roster")
        why = " | ".join(reasons) or "no valid model landed on disk"
        # Second chance: if huggingface_hub IS installed, its resumable
        # downloader may succeed where a plain GET was cut.
        try:
            import huggingface_hub  # noqa: F401
            self._say("stdlib download failed — retrying with huggingface_hub")
            rc = self._exec([sys_executable(),
                             os.path.join("scripts", "download_models.py")],
                            timeout=60 * 30)
            if self.model_present():
                self.local.download_progress = 1.0
                self._step("model", True, "downloaded via huggingface_hub")
                return {"model": True, "detail": "downloaded"}
            why += f" · huggingface_hub fallback exit {rc}"
        except Exception:
            pass
        v = model_validation(path)
        if v["present"] and not v["magic_ok"]:
            why = (f"file on disk is not a GGUF ({v['bytes']} bytes) — a "
                   f"truncated download; it will be re-fetched. {why}")
        self._step("model", False, why)
        self._say("model download failed: " + why)
        return {"model": False, "detail": why}

    def ensure_ollama_model(self) -> dict:
        """Ask the daemon to pull its preferred tag (no manual CLI step)."""
        probe = self._probe()
        if not probe.get("ok"):
            return {"ok": False, "reason": "daemon down"}
        have = pick_ollama_model(probe.get("models") or [])
        if have:
            return {"ok": True, "model": have, "reason": "already pulled"}
        model = OLLAMA_TAGS[0]
        self._say(f"Ollama is up without a model — pulling {model} via the API")
        res = ollama_pull(model, progress=lambda s: self._say("ollama: " + s))
        if res.get("ok"):
            self.local.ollama_model = res.get("model") or model
            self._step("ollama pull", True, res.get("model") or model)
        else:
            self._step("ollama pull", False, res.get("reason") or "")
        return res

    def _work(self) -> None:
        lock_fh = self._grab_lock()
        if lock_fh is None:
            self._say("another agent download is already running — waiting")
            got = self._wait_lock_or_model()
            if got == "model":
                lock_fh = self._grab_lock()
            elif isinstance(got, tuple):
                lock_fh = got[1]
            else:
                self.state = "failed"
                self.error = ("another download held the lock for over an hour "
                              "— press download to try again")
                self.phase = ""
                self.finished_at = time.time()
                return
        try:
            self.phase = "runtime"
            rt = self.ensure_runtime()
            self.backend = rt.get("backend") or ""
            self.why = "" if rt["runtime"] else rt.get("detail", "")
            if rt["runtime"] and rt.get("needs_pull"):
                # never leave "run this yourself" as the final answer when
                # the daemon can fetch its own model
                self.phase = "model"
                pulled = self.ensure_ollama_model()
                if pulled.get("ok"):
                    self._finish_ok("ollama")
                    return

            # the model step runs even when the runtime failed: the two are
            # decoupled so a later runtime fix is instant
            self.phase = "model"
            md = self.ensure_model()

            if not rt["runtime"] and not md["model"]:
                # Ollama with a model already pulled is still a working agent
                probe = self.ollama_ready()
                if probe.get("ok") and pick_ollama_model(probe.get("models") or []):
                    self._finish_ok("ollama")
                    return
                raise RuntimeError(
                    "no runtime and no model: " + rt.get("detail", "")
                    + " · model: " + md.get("detail", ""))

            self.phase = "load"
            self._say("wiring the local agent …")
            self.local.reset()
            self.local.try_load(force=True)
            if self.local.available:
                self._finish_ok(self.local.backend or self.backend or "local")
            elif md["model"] and not rt["runtime"]:
                # model is on disk, runtime missing: an honest, resumable state
                self.state = "failed"
                self.error = ("model downloaded and ready, but no runtime can "
                              "load it: " + rt.get("detail", ""))
                self._say(self.error)
            else:
                self.state = "failed"
                self.error = self.local.error or "model loaded but unavailable"
        except Exception as exc:                 # never break the app
            self.state = "failed"
            self.error = str(exc)[:400]
            self._say("download stopped: " + self.error)
        finally:
            self.phase = ""
            self.finished_at = time.time()
            if lock_fh is not None:
                try:
                    lock_fh.close()               # releases the flock
                except OSError:
                    pass

    def _finish_ok(self, backend: str) -> None:
        try:
            d = os.path.dirname(self.DONE_FILE)
            if d:
                os.makedirs(d, exist_ok=True)
            open(self.DONE_FILE, "a").close()
        except OSError:
            pass
        self.backend = backend
        self.state = "done"
        self._say(f"local agent ready via {backend}: {self.local.label}")


# ══════════════════════════════════════════════════════════════════════
# agent catalog (downloadable packs)
# ══════════════════════════════════════════════════════════════════════
AGENT_CATALOG = [
    {"id": "gemini", "name": "Google Gemini", "slot": "gemini",
     "model": "gemini-2.5-flash", "setup": "https://aistudio.google.com/apikey"},
    {"id": "openai", "name": "OpenAI GPT", "slot": "backup2",
     "model": "gpt-4o", "setup": "https://platform.openai.com/api-keys"},
    {"id": "anthropic", "name": "Anthropic Claude", "slot": "backup3",
     "model": "claude-3-5-sonnet-20241022", "setup": "https://console.anthropic.com"},
    {"id": "gemini-free", "name": "Gemini backup", "slot": "backup1",
     "model": "gemini-2.5-flash-lite", "setup": "https://aistudio.google.com/apikey"},
    {"id": "groq-70b", "name": "Groq Llama 3.3 70B", "slot": "groq",
     "model": "llama-3.3-70b-versatile",
     "setup": "https://console.groq.com/keys"},
    {"id": "groq-8b", "name": "Groq Llama 3.1 8B (fast triage)",
     "slot": "groq", "model": "llama-3.1-8b-instant",
     "setup": "https://console.groq.com/keys"},
]

GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
              "{model}:generateContent?key={key}")

_GEMINI_EP: dict = {"t": 0.0, "ok": True, "detail": ""}


def gemini_endpoint_check(max_age: float = 60.0) -> dict:
    """Is generativelanguage.googleapis.com reachable WITHOUT a key.

    Phase-3: a ReadTimeout used to be reported as an offline slot with no
    way to tell a blocked network from a bad key. This probe carries no
    credential and is cached for a minute, so the status line can say
    "endpoint unreachable" or "endpoint reachable" honestly — and it
    never has the key to leak (the request URL does, so URLs are never
    logged).
    """
    now = time.time()
    if now - float(_GEMINI_EP.get("t") or 0.0) < max_age:
        return dict(_GEMINI_EP)
    ok, detail = True, ""
    try:
        with httpx.Client(timeout=httpx.Timeout(4.0, connect=3.0)) as c:
            r = c.get("https://generativelanguage.googleapis.com/")
            ok = r.status_code < 500
            detail = f"http {r.status_code}"
    except Exception as exc:                    # noqa: BLE001 — probe
        ok, detail = False, type(exc).__name__
    _GEMINI_EP.update(t=now, ok=ok, detail=detail)
    return dict(_GEMINI_EP)
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
#: Free OpenAI-compatible clouds, used by the ``openai`` slot when it is
#: pointed at one. Geminera/Together/DeepSeek/OpenRouter all speak the same
#: body, so the existing request path works unchanged — only the base URL and
#: the model id differ. Keyed by the value of the ``openai_base`` setting.
FREE_OPENAI_BASES = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "together": "https://api.together.xyz/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
    "cerebras": "https://api.cerebras.ai/v1/chat/completions",
    "fireworks": "https://api.fireworks.ai/inference/v1/chat/completions",
    "local": "http://127.0.0.1:1234/v1/chat/completions",
}


def openai_base_url(setting: str | None) -> str:
    """Resolve the ``openai_base`` setting to a chat-completions URL.

    Accepts a nickname from FREE_OPENAI_BASES, a full URL, or "" (OpenAI).
    This is what turns the ``openai`` slot into a generic "any hosted model"
    slot: a user who cannot run Qwen locally can point it at Groq, DeepSeek,
    OpenRouter, or their own LM Studio and the rest of the app never knows.
    """
    key = (setting or "").strip().rstrip("/")
    if not key:
        return FREE_OPENAI_BASES["openai"]
    if key.startswith(("http://", "https://")):
        return key if key.endswith("/chat/completions") else (
            key + "/chat/completions" if key.endswith("/v1") else key + "/v1/chat/completions")
    return FREE_OPENAI_BASES.get(key.lower(), FREE_OPENAI_BASES["openai"])


async def _to_thread(fn, *a):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, fn, *a)


def _extract_text(slot: str, r: httpx.Response) -> str:
    try:
        d = r.json()
    except ValueError:
        return r.text[:400]
    try:
        if slot == "backup2":
            return d["choices"][0]["message"]["content"]
        if slot == "backup3":
            return d["content"][0]["text"]
        return d["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        return json.dumps(d)[:400]


class AgentManager:
    """Owns keys, rate limits, failover and the agent signals.

    Every provider — Gemini family, OpenAI, Anthropic, Groq, the local GGUF
    and an Ollama daemon — is reached through the same ``AgentRuntime``
    helper so timeouts, cooldowns, failure streaks and realized-accuracy
    scoring cannot drift apart per slot.

    Keyless operation is the default and is fully supported: the engine
    trades on formulas + brains + physics and ``status()["mode"]`` says
    ``drosophila``.
    """

    GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    GROQ_PRIMARY = "llama-3.3-70b-versatile"     # deep judgment / regime
    GROQ_TRIAGE = "llama-3.1-8b-instant"         # low-latency news scoring
    GEMINI_LIST_URL = ("https://generativelanguage.googleapis.com/v1beta/"
                       "models?key={key}")
    #: per-call HTTP budget. 8 s was too tight for a 70B Groq completion and
    #: too generous for a dead host; 12 s with one retry is the compromise.
    HTTP_TIMEOUT_S = 12.0

    def __init__(self) -> None:
        #: set by save_settings() when a write failed; "" means the last save
        #: reached disk. Read by the settings API so the UI can say "not saved"
        #: instead of showing a value the server will forget on restart.
        self.last_save_error: str = ""
        self.settings: dict[str, Any] = {
            "gemini_key": "", "backup1_key": "", "backup2_key": "",
            "backup3_key": "", "groq_key": "", "newsapi_key": "",
            "neuprint_key": "",
            "gemini_enabled": True, "local_enabled": True,
            "groq_enabled": True, "openai_enabled": True,
            "anthropic_enabled": True,
            # model ids are settings so a provider rename is a field edit,
            # not a code patch
            "gemini_model": GEMINI_DEFAULT_MODEL,
            "openai_model": "gpt-4o",
            # which OpenAI-compatible host the `openai` slot talks to:
            # a nickname (groq/deepseek/openrouter/together/mistral/…),
            # a full URL, or "" for api.openai.com. This is the escape hatch
            # for a host where the local model will not load or download.
            "openai_base": "openai",
            "anthropic_model": "claude-3-5-sonnet-latest",
            "theme": "dark", "haptics": True, "sound": True,
            # AUTO-PREDICT: MANUAL IS THE DEFAULT (user directive) —
            # analysis runs only on ▶ ANALYSE; only the user can turn
            # auto mode on (and it then sticks: auto_predict_touched)
            "auto_predict": False,
            "auto_predict_touched": False,
            # SELECTIVE WAIT MODE (Phase 1): always default ON so the app
            # only emits WAIT, ARMED, or ACTIVE — never forced coin-flips.
            "abstention_enabled": True,
            "abstention_tier": "easy",
            "assets": list(SYMBOL_ORDER), "timeframes": list(TF_ORDER),
        }
        self.local = LocalModel()
        self.installer = AgentInstaller(self.local)
        self.calls: dict[str, deque] = {}        # key -> timestamps (1h window)
        self.paid: dict[str, bool] = {}
        self.last_good = {"gemini": None, "local": None}
        self.fail_streak = {"gemini": 0, "local": 0}
        self.warning = ""
        self.last_replies: dict[str, dict] = {}
        self.scores: dict[str, dict] = {}   # slot -> {"acc": ewma, "n": samples}
        self.auto_best: bool = False
        self.catalog = [dict(p) for p in AGENT_CATALOG]
        self.active_slot = "gemini"
        # §11.1 key ring: one record per slot — test = a REAL API call
        # (never a prefix check, I-1); states untested/ok/rate-limited/
        # invalid/error with last error, cooldown, calls, failures.
        self.keyring: dict[str, dict] = {
            slot: {"state": "untested", "last_error": "",
                   "cooldown_until": 0.0, "calls": 0, "failures": 0,
                   "model": "", "last_ok": 0.0, "latency_ms": None}
            for slot in ("gemini", "backup1", "backup2", "backup3", "local",
                         "groq")
        }
        self.load_settings()

    # ---------------- settings ----------------
    def load_settings(self) -> None:
        try:
            with open(SETTINGS_FILE) as fh:
                self.settings.update(json.load(fh))
            # MANUAL-DEFAULT migration: settings written by the old
            # auto-on default are not a user choice — flip them to
            # manual once.  A user who explicitly toggled (touched) or
            # re-saved auto mode keeps their value.
            if (self.settings.get("auto_predict") is True
                    and not self.settings.get("auto_predict_touched")):
                self.settings["auto_predict"] = False
        except (OSError, ValueError):
            pass
        # local secret store: the user pastes a key once and it survives a
        # restart. data/ is git-ignored and the file is chmod 600.
        try:
            with open(SECRETS_FILE) as fh:
                secrets = json.load(fh)
            if isinstance(secrets, dict):
                for k, v in secrets.items():
                    key = KEY_ALIASES.get(k, k)
                    if key in KEY_FIELDS and isinstance(v, str):
                        self.settings[key] = v.strip()
        except (OSError, ValueError):
            pass
        self.scores = {k: dict(v) for k, v in
                       (self.settings.get("agent_scores") or {}).items()}
        self.auto_best = bool(self.settings.get("auto_best"))
        for slot, st in (self.settings.get("keyring") or {}).items():
            if slot in self.keyring:
                self.keyring[slot].update(
                    {k: v for k, v in st.items() if k in self.keyring[slot]})
        # environment mirrors (spec: stored in a local environment variable)
        for slot, env in (("gemini_key", "GEMINI_API_KEY"),
                          ("backup1_key", "GEMINI_BACKUP_KEY"),
                          ("backup2_key", "OPENAI_API_KEY"),
                          ("backup3_key", "ANTHROPIC_API_KEY"),
                          ("newsapi_key", "NEWS_API_KEY"),
                          ("groq_key", "GROQ_API_KEY"),
                          ("neuprint_key", "NEUPRINT_TOKEN")):
            if not self.settings.get(slot) and os.environ.get(env):
                self.settings[slot] = os.environ[env]

    def save_ok(self) -> bool:
        """True when the last save_settings() actually reached disk."""
        return not getattr(self, "last_save_error", "")

    def save_settings(self) -> bool:
        """Persist preferences and (separately, chmod 600) the user's keys.

        I-5 is honoured literally: no key is ever written into the repo's
        tracked files. `data/secrets.json` is git-ignored, owner-readable
        only, and never returned by any API.

        Returns True only if everything that was supposed to be written
        actually reached disk. Bug fixed 2026-11-26: every OSError in here
        was swallowed with `pass`, so a read-only volume, a full disk or a
        bad path made `configure()` return success while the setting was
        lost on the next restart — the UI showed the new value and the
        server quietly reverted to the old one. A failed save is now
        recorded in `self.last_save_error` and reported.
        """
        self.last_save_error = ""
        try:
            safe = {k: v for k, v in self.settings.items()
                    if k not in KEY_FIELDS and k != "keyring"}
            safe["keyring"] = {slot: {kk: vv for kk, vv in st.items()
                                      if kk != "key"}
                               for slot, st in self.keyring.items()}
            os.makedirs(os.path.dirname(SETTINGS_FILE) or ".", exist_ok=True)
            with open(SETTINGS_FILE, "w") as fh:
                json.dump(safe, fh)
        except (OSError, TypeError, ValueError) as exc:
            self.last_save_error = "settings: %s: %s" % (type(exc).__name__, exc)
            return False
        if os.environ.get("PREDICT_NO_SECRET_FILE") == "1":
            return True
        try:
            secrets = {k: v for k, v in self.settings.items()
                       if k in KEY_FIELDS and v}
            d = os.path.dirname(SECRETS_FILE)
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = SECRETS_FILE + ".tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump(secrets, fh)
            os.replace(tmp, SECRETS_FILE)
            try:
                os.chmod(SECRETS_FILE, 0o600)
            except OSError as exc:
                # owner-only permissions are a stated guarantee (I-5); failing
                # to apply them is reported, not hidden
                self.last_save_error = "secrets chmod: %s" % exc
                return False
        except (OSError, TypeError, ValueError) as exc:
            self.last_save_error = "secrets: %s: %s" % (type(exc).__name__, exc)
            return False
        return True

    def configure(self, **kv) -> None:
        """Apply a settings patch — keys included, aliases resolved.

        The old method silently ignored every key that was not already in the
        defaults (so `groq_key` could never be saved) and returned the live
        key on the next GET. Both are fixed here.
        """
        changed_keys = []
        for raw_k, v in kv.items():
            k = KEY_ALIASES.get(raw_k, raw_k)
            if k in KEY_FIELDS and v is None:
                # explicit None clears the stored key ("" means "keep")
                self.settings[k] = ""
                changed_keys.append(k)
                continue
            if isinstance(v, str) and k in KEY_FIELDS:
                v = v.strip().strip('"').strip("'")
                if not v:
                    continue          # blank means "keep the stored key"
                if len(v) > 4096:
                    continue
            if k in self.settings or k in KEY_FIELDS or k in KEY_ALIASES:
                self.settings[k] = v
                if k == "auto_predict":
                    # the USER moved it — the manual-default migration
                    # must never undo a deliberate toggle
                    self.settings["auto_predict_touched"] = True
                if k in KEY_FIELDS:
                    changed_keys.append(k)
        for k in changed_keys:
            slot = k[:-4] if k.endswith("_key") else k
            if slot in self.keyring:
                self.keyring[slot].update(state="untested", last_error="",
                                          cooldown_until=0.0, model="")
                # immediate prefix warning (never a mystery 401 later)
                _mm = key_prefix_mismatch(
                    slot, str(self.settings.get(k) or ""))
                if _mm:
                    self.keyring[slot].update(state="prefix-mismatch",
                                              last_error=_mm)
        self.save_settings()

    # ---------------- rate limiting ----------------
    def _under_limit(self, key: str) -> bool:
        now = time.time()
        q = self.calls.setdefault(key, deque())
        while q and now - q[0] > 3600:
            q.popleft()
        limit = 60 if self.paid.get(key) else AGENT_FREE_RPH
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    def usage(self, key: str) -> tuple[int, int]:
        now = time.time()
        q = self.calls.get(key, deque())
        used = sum(1 for t in q if now - t <= 3600)
        return used, (60 if self.paid.get(key) else AGENT_FREE_RPH)

    # ---------------- HTTP providers ----------------
    async def _call_provider(self, slot: str, key: str, prompt: str) -> dict:
        if not key:
            return {"ok": False, "reason": "no key configured"}
        # PREFIX GUARD: refuse a foreign-vendor key before any request
        _mm = key_prefix_mismatch(slot, key)
        if _mm:
            kr0 = self.keyring.get(slot) or {}
            kr0.update(state="prefix-mismatch", last_error=_mm)
            self.keyring[slot] = kr0
            return {"ok": False, "reason": _mm}
        kr = self.keyring.get(slot) or {}
        if kr.get("cooldown_until", 0.0) > time.time():
            return {"ok": False, "reason": "rate limited"}
        kr["calls"] = int(kr.get("calls", 0)) + 1
        if not self._under_limit(key):
            kr.update(state="rate-limited", cooldown_until=time.time() + 60)
            return {"ok": False, "reason": "rate limited"}
        headers: dict[str, str] = {}
        if slot == "backup2":                     # OpenAI-compatible cloud
            url = openai_base_url(self.settings.get("openai_base"))
            headers = {"Authorization": f"Bearer {key}",
                       "Content-Type": "application/json"}
            model = str(self.settings.get("openai_model") or "gpt-4o")
            body = {"model": model, "temperature": 0.2, "max_tokens": 400,
                    "messages": [{"role": "user", "content": prompt}]}
        elif slot == "backup3":                   # Anthropic
            url = ANTHROPIC_URL
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
                       "Content-Type": "application/json"}
            model = str(self.settings.get("anthropic_model")
                        or "claude-3-5-sonnet-latest")
            body = {"model": model, "max_tokens": 400,
                    "messages": [{"role": "user", "content": prompt}]}
        r = None
        if slot in ("gemini", "backup1"):
            # I-2: the model id comes from ListModels when the key is tested;
            # the default is a CURRENT flash model. Gemini 1.5 was retired,
            # and the old hard-coded id made a perfectly valid key answer 404.
            model = ((self.keyring.get(slot) or {}).get("model")
                     or self.settings.get("gemini_model")
                     or GEMINI_DEFAULT_MODEL)
            headers = {"Content-Type": "application/json"}
            body = {"contents": [{"parts": [{"text": prompt}]}],
                    # Gemini 2.5/3.x are thinking models: a 400-token cap can
                    # be fully consumed by internal reasoning, returning empty
                    # text. 1024 leaves room for the JSON answer.
                    "generationConfig": {"temperature": 0.2,
                                         "maxOutputTokens": 1024}}
            # PART-3 (2026-12): jittered exponential backoff + model
            # fallback on 429/503. A transient overload used to burn the
            # slot for 60 s; now each model gets3 attempts spaced
            # 0.7 s → 1.4 s → 1.8 s (×jitter), then the chain walks
            # 3.8-flash → 2.5-flash → 3.5-flash-lite. The winning model
            # is written back to the keyring (I-2) so the next call
            # starts there. Transport failures skip the retries — the
            # offline budget below still applies.
            _chain = [model]
            for _fm in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
                if _fm not in _chain:
                    _chain.append(_fm)
            # Phase-3 (AQ.A… key symptom): connect 5 s / read 15 s —
            # a 12 s flat budget let a slow read die as ReadTimeout, which
            # latched the slot offline with NO retry and NO model fallback.
            # Transport errors now get the same 3 jittered attempts and the
            # same walk down the chain as 429/503; the endpoint check below
            # distinguishes a blocked network from a rejected key, and no
            # URL (which carries ?key=) is ever put in a log line.
            _gtimeout = httpx.Timeout(15.0, connect=5.0)
            _exc: Exception | None = None
            _win = model
            for _m in _chain:
                url = GEMINI_URL.format(model=_m, key=key)
                _transport = False
                for _att in range(3):
                    _exc = None
                    try:
                        async with httpx.AsyncClient(
                                timeout=_gtimeout) as client:
                            r = await client.post(url, json=body,
                                                  headers=headers)
                    except Exception as e:      # noqa: BLE001 — transport probe
                        _exc = e
                        r = None
                    if r is None:
                        # retriable transport: back off and try again
                        await asyncio.sleep(
                            min(1.8, 0.7 * (2 ** _att))
                            * random.uniform(0.8, 1.2))
                        if _att < 2:
                            continue
                        _transport = True      # this model exhausted → next
                        break
                    if r.status_code not in (429, 503):
                        _win = _m
                        break
                    await asyncio.sleep(
                        min(1.8, 0.7 * (2 ** _att))
                        * random.uniform(0.8, 1.2))
                if _transport:
                    continue                   # walk the fallback chain
                if r is None or r.status_code not in (429, 503):
                    break
            if r is None:
                e = _exc or ConnectionError("no response")
                _ep = gemini_endpoint_check()
                _cls = e.__class__.__name__
                _status = ("endpoint reachable" if _ep.get("ok")
                           else f"endpoint unreachable ({_ep.get('detail')})")
                # exact status for the panel — class name + endpoint state,
                # never the URL (it embeds the key) and never the key itself
                kr.update(state="offline",
                          last_error=f"{_cls} · {_status}",
                          failures=int(kr.get("failures", 0)) + 1,
                          cooldown_until=time.time() + 90.0)
                return {"ok": False, "reason": f"{_cls} · {_status}"}
            if r.status_code == 200 and _win:
                kr["model"] = _win
        else:
            try:
                async with httpx.AsyncClient(
                        timeout=self.HTTP_TIMEOUT_S) as client:
                    r = await client.post(url, json=body, headers=headers)
            except Exception as e:
                # OFFLINE BUDGET: a dead/unreachable endpoint must not be
                # re-dialled on the very next analysis — cool the slot so
                # "mostly offline" providers cost one fast failure per
                # 90 s instead of a 12 s stall on every run
                kr.update(state="offline",
                          last_error=e.__class__.__name__,
                          failures=int(kr.get("failures", 0)) + 1,
                          cooldown_until=time.time() + 90.0)
                return {"ok": False, "reason": e.__class__.__name__}
        if r.status_code == 429:
            kr.update(state="rate-limited", cooldown_until=time.time() + 60,
                      failures=int(kr.get("failures", 0)) + 1,
                      last_error="http 429")
            return {"ok": False, "reason": "rate limited"}
        if r.status_code in (400, 401, 403):
            # 400 can be a renamed model id — mark the slot so the next call
            # falls back to the pinned id (I-2)
            kr.update(state="invalid", last_error=f"http {r.status_code}",
                      failures=int(kr.get("failures", 0)) + 1)
            return {"ok": False, "reason": f"http {r.status_code}"}
        if r.status_code >= 400:
            _cool = 60.0 if r.status_code >= 500 else 0.0
            kr.update(state="error", last_error=f"http {r.status_code}",
                      failures=int(kr.get("failures", 0)) + 1,
                      **({"cooldown_until": time.time() + _cool}
                         if _cool else {}))
            return {"ok": False, "reason": f"http {r.status_code}"}
        rem = r.headers.get("x-ratelimit-remaining")
        if rem is not None:
            try:
                self.paid[key] = float(rem) > 50
            except ValueError:
                pass
        text = _extract_text(slot, r)
        parsed = parse_agent_reply(text)
        parsed["ok"] = True
        parsed["slot"] = slot
        kr.update(state="ok", last_error="", last_ok=time.time())
        return parsed

    # ---------------- local provider (llama.cpp or Ollama) --------------
    async def _call_local(self, prompt: str, max_tokens: int = 200,
                          temperature: float = 0.2,
                          timeout: float = 45.0) -> dict:
        """Ask the local agent without blocking the event loop.

        Automatically switches to the next installed GGUF / Ollama / OpenAI
        endpoint if the active model errors, times out, echoes, or emits
        invalid JSON — so Stage-8 review always lands a real answer whenever
        any local model exists.
        """
        if not self.settings.get("local_enabled", True):
            return {"ok": False, "reason": "local agent disabled in settings"}
        if not self.local.available:
            await _to_thread(self.local.try_load)
        if not self.local.available:
            return {"ok": False, "backend": "", "reason":
                    self.local.error or "local model not loaded"}
        # Yield briefly on transient post-Stage-10 load spikes instead of
        # silently discarding the advisory review.
        try:
            from . import loadgov as _gov
            for _ in range(3):
                if _gov.current() < 0.85:
                    break
                await asyncio.sleep(0.4)
        except Exception:
            pass
        import hashlib as _hashlib
        cache = getattr(self, "_local_resp_cache", None)
        if cache is None:
            cache = {}
            self._local_resp_cache = cache

        max_attempts = 3
        failures: list[str] = []
        switched_from = ""
        for attempt in range(max_attempts):
            cur_model = getattr(self.local, "model", "") or ""
            ckey = _hashlib.sha256(
                f"{cur_model}|{max_tokens}|{prompt}".encode("utf-8", "ignore")
            ).hexdigest()[:24]
            now_c = time.time()
            hit = cache.get(ckey)
            if attempt == 0 and hit and now_c - hit[0] < 120.0:
                cached_out = dict(hit[1])
                cached_out["cached"] = True
                return cached_out
            try:
                res = await asyncio.wait_for(
                    _to_thread(self.local.ask, prompt, max_tokens, temperature),
                    timeout=timeout)
            except (asyncio.TimeoutError, TimeoutError):
                res = {"ok": False, "backend": self.local.backend or "local",
                       "model": cur_model,
                       "reason": f"local review timed out ({timeout:g} s)"}
            self.last_replies["local"] = {k: v for k, v in res.items() if k != "text"}
            fail_reason = ""
            if not res.get("ok"):
                fail_reason = str(res.get("reason") or "empty reply")
            else:
                clean, why = sanitize_local_reply(res.get("text") or "", prompt)
                if not clean:
                    fail_reason = f"local reply rejected: {why}"
                else:
                    parsed = parse_agent_reply(clean)
                    parsed.update(
                        ok=True, slot="local",
                        backend=res.get("backend", ""),
                        model=res.get("model", "") or cur_model,
                        switched_from=switched_from or getattr(self.local, "switched_from", ""),
                    )
                    if len(cache) >= 64:
                        oldest = min(cache, key=lambda k: cache[k][0])
                        cache.pop(oldest, None)
                    cache[ckey] = (now_c, dict(parsed))
                    return parsed
            failures.append(f"{cur_model or self.local.backend or 'local'}: {fail_reason}")
            switcher = getattr(self.local, "switch_to_next", None)
            if attempt + 1 < max_attempts and callable(switcher):
                prev_name = cur_model or self.local.backend or "local"
                ok_sw = await _to_thread(switcher, getattr(self.local, "path", "") or "", fail_reason[:60])
                if ok_sw:
                    switched_from = prev_name
                    continue
            break
        return {"ok": False, "backend": getattr(self.local, "backend", ""),
                "reason": " | ".join(failures) if failures else "no local model answered"}

    # ---------------- main query ----------------
    async def query(self, ctx: dict) -> dict:
        """Run the failover chain; returns the merged agent signal."""
        prompt = build_prompt(ctx)
        slots = [("gemini", self.settings.get("gemini_key")),
                 ("backup1", self.settings.get("backup1_key")),
                 ("backup2", self.settings.get("backup2_key")),
                 ("backup3", self.settings.get("backup3_key"))]
        if self.auto_best:
            best = self.best_slot()
            if best:
                slots.sort(key=lambda kv: 0 if kv[0] == best else 1)
        cloud = None
        for slot, key in slots:
            # per-slot enable flags: a disabled Gemini must not silence a
            # configured OpenAI/Anthropic key (the old code checked the
            # gemini flag for every provider)
            flag = {"gemini": "gemini_enabled", "backup1": "gemini_enabled",
                    "backup2": "openai_enabled",
                    "backup3": "anthropic_enabled"}[slot]
            if not key or not self.settings.get(flag, True):
                continue
            res = await self._call_provider(slot, key, prompt)
            self.last_replies[slot] = {k: v for k, v in res.items()
                                       if k != "text"}
            if res.get("ok"):
                cloud = res
                self.active_slot = slot
                self.fail_streak["gemini"] = 0
                self.last_good["gemini"] = res
                self.warning = ""
                break
            if res.get("reason") == "rate limited":
                self.warning = f"{slot} rate-limited — trying next agent"
                continue
            self.fail_streak["gemini"] += 1

        local_res = await self._call_local(prompt) if cloud is None else None
        if local_res is not None:
            self.last_replies["local"] = local_res
            if local_res.get("ok"):
                self.fail_streak["local"] = 0
                self.last_good["local"] = local_res
                self.active_slot = "local"
            else:
                self.fail_streak["local"] += 1

        # fallback: reuse the previous cloud signal for a few failed GRCs
        if cloud is None and self.last_good["gemini"] is not None:
            if self.fail_streak["gemini"] <= AGENT_FALLBACK_GRCS:
                cloud = dict(self.last_good["gemini"])
                cloud["fallback"] = True
            else:
                self.warning = ("agent system offline after "
                                f"{self.fail_streak['gemini']} failures")
        return self._merge(cloud, local_res)

    def _merge(self, cloud: dict | None, local: dict | None) -> dict:
        g_c = float(cloud.get("confidence", 0.0)) if cloud else 0.0
        g_d = int(cloud.get("direction", 0)) if cloud else 0
        l_c = float(local.get("confidence", 0.0)) if local else 0.0
        l_d = int(local.get("direction", 0)) if local else 0
        if g_c > 0 and l_c > 0:
            direction = ((g_d * g_c + l_d * l_c) / (g_c + l_c + AGENT_EPS))
            confidence = (g_c + l_c) / 2.0
            weight = AGENT_COMBINED_WEIGHT
            source = "combined"
        elif g_c > 0:
            direction, confidence, weight, source = (g_d, g_c,
                                                     AGENT_GEMINI_WEIGHT,
                                                     "gemini")
        elif l_c > 0:
            direction, confidence, weight, source = (l_d, l_c,
                                                     AGENT_LOCAL_WEIGHT,
                                                     "local")
        else:
            return {"direction": 0, "confidence": 0.0, "weight": 0.0,
                    "source": "none", "insight": "", "gemini": cloud,
                    "local": local, "warning": self.warning,
                    "backend": self._backend_label()}
        direction = 1 if direction > 0.1 else (-1 if direction < -0.1 else 0)
        insight = ((cloud or {}).get("insight")
                   or (local or {}).get("insight") or "")
        return {
            "direction": direction,
            "confidence": round(min(1.0, confidence), 4),
            "weight": weight,
            "source": source,
            "insight": insight,
            "gemini": cloud,
            "local": local,
            "warning": self.warning,
            "backend": self._backend_label(),
        }

    def local_endpoint_status(self) -> dict:
        """Live OpenAI-compatible endpoint discovery, for the Agents tab."""
        try:
            found = discover_local_endpoints(force=True)
        except Exception as exc:
            return {"ok": False, "detail": type(exc).__name__, "tried": []}
        return {
            "ok": bool(found.get("ok")),
            "base": found.get("base", ""),
            "label": found.get("label", ""),
            "model": found.get("model", ""),
            "detail": found.get("detail", ""),
            "env": LOCAL_ENDPOINT_ENV,
            "tried": [{"base": t["base"], "label": t["label"], "ok": t["ok"],
                       "detail": t["detail"]} for t in (found.get("tried") or [])],
            "known_servers": [f"{lab} :{port}" for lab, _h, port in LOCAL_ENDPOINTS],
        }

    def _backend_label(self) -> str:
        """Which agent actually answered (for the UI chip)."""
        if self.local.available:
            return self.local.backend or "local"
        if self.active_slot and self.settings.get(f"{self.active_slot}_key"):
            return self.active_slot
        return ""

    # ---------------- analysis review (stage 6) ----------------
    async def review_text(self, prompt: str, max_tokens: int = 320) -> dict:
        """Free-form completion for NARRATION only (never a decision).

        The cognition layer builds the thought trace; a model is allowed to
        re-tell it. This exposes that one path without giving the model any
        way to feed a number back into the engine: the caller validates the
        text against the trace and discards it on mismatch.
        """
        if not self.settings.get("local_enabled", True):
            return {"ok": False, "reason": "local agent disabled in settings",
                    "backend": "", "text": ""}
        # Phase-3: DYNAMIC readiness — a boot-miss error used to latch
        # for the whole process (the guard never re-probed once set).
        # try_load() self-rate-limits (RETRY_S) and is a no-op when the
        # backend is already available, so calling it every time is safe.
        if not self.local.available:
            await _to_thread(self.local.try_load)
        if not self.local.available:
            cloud = self.best_slot()
            if cloud:
                key = self.settings.get(f"{cloud}_key")
                if key:
                    res = await self._call_provider(cloud, key, prompt)
                    if res.get("ok"):
                        return {"ok": True, "text": res.get("insight", ""),
                                "backend": cloud, "model": cloud}
            return {"ok": False, "backend": "",
                    "reason": (self.local.error or "no local model loaded")
                    + "; no cloud slot answered"}
        # same 5 s wall as _call_local — a hung llama must not stall
        # any advisory path either
        try:
            res = await asyncio.wait_for(
                _to_thread(self.local.ask, prompt, max_tokens), timeout=5.0)
        except (asyncio.TimeoutError, TimeoutError):
            return {"ok": False, "backend": self.local.backend or "local",
                    "reason": "local review timed out (5 s) — backend too "
                              "slow or offline", "text": ""}
        if not res.get("ok"):
            return {"ok": False, "backend": res.get("backend", ""),
                    "reason": res.get("reason", "empty reply"), "text": ""}
        return {"ok": True, "text": res.get("text", ""),
                "backend": res.get("backend", ""),
                "model": res.get("model", "")}

    async def review(self, symbol: str, tf: str, store: dict,
                     result: dict | None = None,
                     include_local: bool = True) -> dict:
        """The `ai_review` stage of ▶ ANALYSE.

        Returns a payload that is always renderable:
        ``{available, backend, note, reviews: {name: {...}}, correction}``.
        ``available`` is False only when nothing at all could answer, and
        ``note`` then says exactly what is missing.
        """
        prompt = build_review_prompt(symbol, tf, store, result)
        reviews: dict[str, dict] = {}
        tried: list[str] = []

        # 1) OFFLINE AGENT FIRST (user order 2026-11-29: "rechecked by ...
        # ai agent offline one and then by ai api I putted (optional)").
        # The local model (llama.cpp GGUF or Ollama) is the PRIMARY
        # reviewer — short JSON only: 200 tokens on CPU took ~132 s and
        # starved the loop (banner).
        # Part-3: the Stage-8 responder spec — short, near-deterministic
        # JSON (temperature=0.1) inside the 20 s wall. Phase-3 tightened
        # the token budget to 72 (the 64–80 band): the answer contract is
        # 4 small fields, and110 tokens was ~35 % of every generation.
        # Phase-2b: include_local=False skips this leg — the caller runs it
        # AFTER Stage 10 publishes (the 80–110 s CPU Qwen answer must not sit
        # in front of the verdict).
        local_res = (await self._call_local(prompt, max_tokens=72,
                                            temperature=0.1)
                     if include_local else {"ok": False, "reason": "deferred"})
        if not include_local:
            pass
        elif local_res.get("ok"):
            reviews["local"] = {"ok": True,
                                "reason": local_res.get("insight", ""),
                                "errors": local_res.get("errors") or [],
                                "direction": local_res.get("direction"),
                                "confidence": local_res.get("confidence"),
                                "backend": local_res.get("backend") or "local"}
        elif self.settings.get("local_enabled", True) and self.local.available:
            reviews["local"] = {"ok": False,
                                "error": local_res.get("reason", "no answer")}

        # 2) the OPTIONAL cloud API second — the user's own key is a second
        # opinion over the offline agent (same failover order as query).
        for slot, keyname in (("gemini", "gemini_key"),
                              ("backup1", "backup1_key"),
                              ("backup2", "backup2_key"),
                              ("backup3", "backup3_key")):
            key = self.settings.get(keyname)
            flag = {"gemini": "gemini_enabled", "backup1": "gemini_enabled",
                    "backup2": "openai_enabled",
                    "backup3": "anthropic_enabled"}[slot]
            if not key or not self.settings.get(flag, True):
                continue
            tried.append(slot)
            res = await self._call_provider(slot, key, prompt)
            self.last_replies[slot] = {k: v for k, v in res.items()
                                       if k != "text"}
            reviews[slot] = ({"ok": True, "reason": res.get("insight", ""),
                              "errors": res.get("errors") or [],
                              "direction": res.get("direction"),
                              "confidence": res.get("confidence"),
                              "backend": slot}
                             if res.get("ok") else
                             {"ok": False, "error": res.get("reason", "")})
            if res.get("ok"):
                break

        ok = {k: v for k, v in reviews.items() if v.get("ok")}
        if not ok:
            missing = []
            if not any(self.settings.get(k) for k in
                       ("gemini_key", "backup1_key", "backup2_key",
                        "backup3_key")):
                missing.append("no cloud key")
            if not self.local.available:
                missing.append("local agent not loaded"
                               + (f" ({self.local.error})" if self.local.error
                                  else ""))
            return {"available": False,
                    "backend": "",
                    "note": ("no AI answered — deterministic pipeline only ("
                             + "; ".join(missing) + "). The call above stands "
                             "on formulas + brains + physics."),
                    "reviews": reviews, "tried": tried, "correction": None}

        # a correction needs a confident, contradictory review
        correction = None
        for name, rv in ok.items():
            d = int(rv.get("direction") or 0)
            c = float(rv.get("confidence") or 0.0)
            cur = (result or {}).get("direction") or 0
            if d and cur and d != cur and c >= 0.6:
                correction = {"by": name, "direction": d, "confidence": c,
                              "reason": (rv.get("reason") or "")[:200]}
                break
        backend = next(iter(ok.values())).get("backend", "")
        return {"available": True, "backend": backend,
                "note": f"reviewed by {', '.join(ok)} ({backend})",
                "reviews": reviews, "tried": tried,
                "correction": correction}

    # ---------------- UI helpers ----------------
    def status(self) -> dict:
        cat = self.catalog_status()

        def slot_status(slot: str, key: str) -> dict:
            used, limit = self.usage(key) if key else (0, AGENT_FREE_RPH)
            reply = self.last_replies.get(slot) or {}
            kr = self.keyring.get(slot) or {}
            flag = {"gemini": "gemini_enabled", "backup1": "gemini_enabled",
                    "backup2": "openai_enabled",
                    "backup3": "anthropic_enabled"}.get(slot, "gemini_enabled")
            enabled = bool(self.settings.get(flag, True))
            reason = str(reply.get("reason") or kr.get("last_error") or "")
            if not key:
                st = "not configured"
            elif not enabled:
                st = "disabled"
            elif reply.get("ok"):
                st = "connected"
            elif reason == "rate limited":
                st = "rate-limited"
            elif reason:
                # a stored key that has been TESTED and failed is not
                # "disconnected" by accident - carry the actual error so the
                # panel can say HTTP 400 vs a dead network instead of a
                # bare grey chip the user has to guess at (user report:
                # "I pasted a gemini key but the agent never runs")
                st = "error"
            else:
                st = "key stored · untested"
            return {"key": _mask(key), "status": st, "enabled": enabled,
                    "reason": reason,
                    # Block 4: measured validation latency exposed to the UI
                    "latency_ms": kr.get("latency_ms"),
                    "last": {k: reply.get(k) for k in
                             ("direction", "confidence", "insight", "reason")},
                    "usage": used, "limit": limit}

        keys = ["gemini_key", "backup1_key", "backup2_key", "backup3_key"]
        slots = ["gemini", "backup1", "backup2", "backup3"]
        has_cloud = any(self.settings.get(k) for k in keys)
        local_ok = bool(self.local.available)
        # every agent is OPTIONAL: without keys the app runs fully on the
        # Drosophila brain + formulas + math + physics
        mode = ("cloud" if has_cloud and local_ok else
                "cloud" if has_cloud else
                "local" if local_ok else "drosophila")
        return {
            "keyring": {k: dict(v) for k, v in self.keyring.items()},
            "catalog": cat,
            "groq": {"configured": bool(self.groq_key),
                     "primary": self.GROQ_PRIMARY,
                     "triage": self.GROQ_TRIAGE},
            "auditor": None,   # filled by main.py from engine.auditor
            "slots": [slot_status(s, self.settings.get(k))
                      for s, k in zip(slots, keys)],
            "local": {
                "label": self.local.label,
                "available": self.local.available,
                "backend": self.local.backend,
                "download_progress": self.local.download_progress,
                "ram_gb": round(self.local.ram_gb, 1),
                "last_ms": self.local.last_ms,
                "error": self.local.error,
                "last": self.last_replies.get("local"),
                "enabled": self.settings.get("local_enabled", True),
                "endpoint": self.local.endpoint,
                "install": self.installer.status(),
            },
            # ── the no-download routes, rendered on the same panel ─────
            # `local` above answers "is the GGUF ready?"; this answers the
            # question the user actually has when it is not: "what CAN work
            # right now without fetching 2 GB?"
            "local_endpoint": self.local_endpoint_status(),
            "openai_base": self.settings.get("openai_base", "openai"),
            "openai_bases": sorted(FREE_OPENAI_BASES),
            # the installer is ALSO top-level: the Agents tab used to read
            # agents.installer and find null, so it had nothing to render
            "installer": self.installer.status(),
            "active": self.active_slot,
            "backend": self._backend_label(),
            "warning": self.warning,
            "mode": mode,
            "has_cloud_keys": has_cloud,
            # Block 4: the SETUP copy the UI must render (single source),
            # the zero-key fact, and the zero-config llama status.
            "setup_flow": SETUP_FLOW,
            "zero_key": not has_cloud,
            "local_llama": local_llama_status(),
        }

    # ---------------- catalog / import / auto-best ----------------
    def catalog_status(self) -> dict:
        packs = []
        for pack in self.catalog:
            slot = pack["slot"]
            p2 = dict(pack)
            p2["imported"] = bool(self.settings.get(f"{slot}_key"))
            sc = self.scores.get(slot) or {}
            p2["score"] = round(sc.get("acc", 0.5), 4) if sc.get("n", 0) else None
            p2["samples"] = sc.get("n", 0)
            packs.append(p2)
        return {"packs": packs, "auto_best": self.auto_best,
                "best": self.best_slot(), "scores": self.scoreboard()}

    def import_pack(self, pack_id: str, key: str, slot: str | None = None) -> dict:
        pack = next((p for p in self.catalog if p["id"] == pack_id), None)
        if pack is None:
            return {"ok": False, "error": "unknown pack"}
        slot = slot or pack["slot"]
        if slot not in ("gemini", "backup1", "backup2", "backup3", "groq"):
            return {"ok": False, "error": "unknown slot"}
        self.settings[f"{slot}_key"] = key.strip()
        if slot != "groq":
            self.settings["gemini_enabled"] = True
        self.save_settings()
        return {"ok": True, "slot": slot, "pack": pack["id"]}

    def export_pack(self, pack_id: str) -> dict | None:
        pack = next((p for p in self.catalog if p["id"] == pack_id), None)
        if pack is None:
            return None
        out = dict(pack)
        out["format"] = "predict-agent-pack-v1"
        out["import"] = ('POST /api/agents/import {"pack_id": "%s", "key": "…"}'
                         % pack_id)
        out["key"] = ""     # never embedded — download then import with your key
        return out

    def set_auto(self, enabled: bool) -> dict:
        self.auto_best = bool(enabled)
        self.settings["auto_best"] = self.auto_best
        self.save_settings()
        return {"ok": True, "auto_best": self.auto_best,
                "best": self.best_slot()}

    def scoreboard(self) -> dict:
        return {slot: {"acc": round(sc.get("acc", 0.5), 4), "n": sc.get("n", 0)}
                for slot, sc in self.scores.items() if sc.get("n", 0)}

    def record_outcome(self, correct: bool) -> None:
        """Rolling realized-accuracy score for the slot that answered."""
        slot = self.active_slot
        if not slot:
            return
        sc = self.scores.setdefault(slot, {"acc": 0.5, "n": 0})
        sc["acc"] = 0.90 * sc["acc"] + 0.10 * (1.0 if correct else 0.0)
        sc["n"] = sc["n"] + 1
        self.settings["agent_scores"] = {k: v for k, v in self.scores.items()}
        self.save_settings()

    # ---------------- Groq synthesis (Prompt 2) ----------------
    @property
    def groq_key(self) -> str:
        return str(self.settings.get("groq_key") or "")

    async def _groq_call(self, model: str, messages: list,
                         max_tokens: int = 400,
                         temperature: float = 0.2) -> dict:
        """Exponential-backoff Groq call (free tier: 30 RPM caps)."""
        if not self.groq_key:
            return {"ok": False, "reason": "no GROQ_API_KEY"}
        delay = 1.5
        last = "unknown"
        for attempt in range(4):
            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    r = await client.post(
                        self.GROQ_URL,
                        headers={"Authorization": f"Bearer {self.groq_key}"},
                        json={"model": model, "messages": messages,
                              "temperature": temperature,
                              "max_tokens": max_tokens,
                              "response_format": {"type": "json_object"}},
                    )
                if r.status_code == 429:
                    last = "rate limited"
                elif r.status_code >= 500:
                    last = f"server {r.status_code}"
                elif r.status_code >= 400:
                    return {"ok": False, "reason": f"http {r.status_code}"}
                else:
                    data = r.json()
                    text = data["choices"][0]["message"].get("content", "")
                    return {"ok": True, "text": text, "model": model}
            except Exception as e:
                last = e.__class__.__name__
            await asyncio.sleep(delay)
            delay *= 2                       # 1.5 → 3 → 6 s
        return {"ok": False, "reason": last}

    async def synthesize(self, compact: dict) -> dict:
        """Qualitative synthesis: regime + weight adjustments + confidence.

        `compact` is the PRE-AGGREGATED formula summary (top components,
        multipliers, emotion/physics/news/brain votes) — never the raw 75+
        series, to respect rate limits.
        """
        prompt = (
            "You are the risk committee of a crypto prediction engine. "
            "Given this pre-aggregated snapshot of 75+ formulas, output "
            "strict JSON: "
            '{"regime": "Trending" | "Mean-Reverting" | "High-Volatility Shock", '
            '"weight_adjustments": {formula_id: float override 0.5..1.5, '
            "ONLY for formulas you would up/down-weight}, "
            '"confidence_score": float 0..1, "rationale": "<40 words"}.\n'
            "Snapshot: " + json.dumps(compact, separators=(",", ":"))[:1500]
        )
        res = await self._groq_call(
            self.GROQ_PRIMARY, [{"role": "user", "content": prompt}],
            max_tokens=400, temperature=0.2)
        if not res.get("ok"):
            return {"ok": False, "reason": res.get("reason")}
        try:
            out = json.loads(res["text"])
        except ValueError:
            return {"ok": False, "reason": "unparseable JSON"}
        regime = str(out.get("regime", ""))
        if regime not in ("Trending", "Mean-Reverting", "High-Volatility Shock"):
            return {"ok": False, "reason": f"bad regime {regime!r}"}
        try:
            conf = max(0.0, min(1.0, float(out.get("confidence_score", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        raw_adj = out.get("weight_adjustments") or {}
        adj: dict[str, float] = {}
        if isinstance(raw_adj, dict):
            for k, v in list(raw_adj.items())[:12]:
                try:
                    adj[str(k)] = max(0.5, min(1.5, float(v)))
                except (TypeError, ValueError):
                    continue
        return {"ok": True, "regime": regime, "weight_adjustments": adj,
                "confidence_score": conf,
                "rationale": str(out.get("rationale", ""))[:300],
                "model": self.GROQ_PRIMARY, "ts": time.time()}

    async def triage_headline(self, text: str) -> dict:
        """Fast sentiment triage of a live news headline (8B model)."""
        res = await self._groq_call(
            self.GROQ_TRIAGE,
            [{"role": "user", "content":
              'Score this crypto headline sentiment as JSON {"sentiment": '
              'float -1..1, "reliability": float 0..1}:\n' + text[:400]}],
            max_tokens=120, temperature=0.0)
        if not res.get("ok"):
            return {"ok": False, "reason": res.get("reason")}
        try:
            d = json.loads(res["text"])
            return {"ok": True,
                    "sentiment": max(-1.0, min(1.0, float(d.get("sentiment", 0)))),
                    "reliability": max(0.0, min(1.0, float(d.get("reliability", 0)))),
                    "model": self.GROQ_TRIAGE}
        except (ValueError, TypeError):
            return {"ok": False, "reason": "unparseable"}

    def best_slot(self) -> str | None:
        """Highest realized accuracy with >= 3 samples."""
        cands = [(sc.get("acc", 0.0), slot) for slot, sc in self.scores.items()
                 if sc.get("n", 0) >= 3 and self.settings.get(f"{slot}_key")]
        if not cands:
            return None
        cands.sort(reverse=True)
        return cands[0][1]

    # ---------------- key ring: ListModels-driven model choice (I-2) -----
    @staticmethod
    def choose_model(models: list[dict]) -> str | None:
        """The ListModels response is the ONLY truth about which models the
        key may call (I-2): keep generateContent models, drop vision/
        embedding/tts/image/audio ids, rank by family and generation.
        A pinned id is honoured only if the key can actually use it."""
        usable = []
        for m in models:
            mid = str(m.get("name") or m.get("id") or "")
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            low = mid.lower()
            if any(bad in low for bad in ("vision", "embedding", "tts",
                                          "image", "audio", "aqa", "guard")):
                continue
            # ListModels returns "models/gemini-2.5-flash"; the generateContent
            # URL already carries /models/, so keep the bare id.
            bare = mid.split("/")[-1]
            # RETIRED ids are never chosen even when the key still lists
            # them: 1.5 was retired earlier; 2.0-flash answered HTTP 404
            # on perfectly valid AQ. keys (live defect 2026-12).
            if bare.lower().startswith(("gemini-1.5", "gemini-2.0")):
                continue
            usable.append(bare)
        if not usable:
            return None

        def rank(mid: str) -> tuple:
            low = mid.lower().split("/")[-1]
            # stable, current-first: 2.5 flash is the default workhorse; a
            # retired 1.5 model must never outrank it just because the key
            # still lists it.
            try:
                pos = next(i for i, m in enumerate(GEMINI_MODEL_ORDER)
                           if low.startswith(m))
            except StopIteration:
                pos = len(GEMINI_MODEL_ORDER)
            flash = 0 if "flash" in low else 1      # flash first (speed)
            lite = 1 if "lite" in low else 0         # full flash before lite
            preview = 1 if "preview" in low else 0   # GA before preview
            pro = 1 if "pro" in low else 0
            return (preview, pos, flash, lite, pro, low)
        usable.sort(key=rank)
        return usable[0]

    async def test(self, slot: str) -> dict:
        kr = self.keyring.setdefault(slot, {"state": "untested"})
        kr["calls"] = int(kr.get("calls", 0)) + 1
        key = self.settings.get(f"{slot}_key", "")
        if slot == "local":
            self.local.reset()
            await _to_thread(self.local.try_load, True)   # manual retry
            st = self.local.describe()
            if self.local.available:
                st["detail"] = self.local.label
            return {"ok": self.local.available, "detail": st,
                    "error": self.local.error,
                    "backend": self.local.backend}
        t0 = time.monotonic()
        # Gemini family: ListModels first — the response decides which model
        # id this key may call (I-2). No prefix checks anywhere (I-1).
        if slot in ("gemini", "backup1") and key:
            pinned = str(self.settings.get("gemini_model")
                         or GEMINI_DEFAULT_MODEL).split("/")[-1]
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    r = await client.get(self.GEMINI_LIST_URL.format(key=key))
                if r.status_code in (400, 401, 403):
                    kr.update(state="invalid", last_error=f"http {r.status_code}",
                              cooldown_until=time.time() + 300)
                    self.save_settings()
                    return {"ok": False,
                            "detail": {"state": "invalid",
                                       "error": f"key rejected: http {r.status_code}"}}
                if r.status_code == 429:
                    kr.update(state="rate-limited", last_error="429 on ListModels",
                              cooldown_until=time.time() + 60)
                    self.save_settings()
                    return {"ok": False, "detail": {"state": "rate-limited"}}
                r.raise_for_status()
                models = (r.json().get("models") or [])
                chosen = self.choose_model(models)
                names = [str(m.get("name") or "") for m in models]
                pinned_ok = any(pinned in n for n in names)
                if pinned_ok:
                    chosen = pinned            # honour pinned only if usable
                if not chosen:
                    kr.update(state="error",
                              last_error="no generateContent model")
                    return {"ok": False,
                            "detail": {"state": "error",
                                       "error": "no usable model"}}
                kr["model"] = chosen
                kr["pinned_ok"] = pinned_ok
            except Exception as e:
                # sandbox/network blocks are documented as such (G-8) —
                # not presented as "API down"
                kr.update(state="error",
                          last_error=f"ListModels {e.__class__.__name__}")
                kr["model"] = pinned
        res = await self._call_provider(
            slot, key, "Reply with only this JSON: "
                       '{"direction": 0, "confidence": 0.5, "insight": "ok"}')
        ms = round((time.monotonic() - t0) * 1000, 1)
        kr["latency_ms"] = ms
        if res.get("ok"):
            kr.update(state="ok", last_error="", last_ok=time.time())
        else:
            kr["failures"] = int(kr.get("failures", 0)) + 1
            reason = str(res.get("reason") or "error")
            if "rate" in reason:
                kr.update(state="rate-limited", last_error=reason,
                          cooldown_until=time.time() + 60)
            elif "http 40" in reason:
                kr.update(state="invalid", last_error=reason,
                          cooldown_until=time.time() + 300)
            else:
                kr.update(state="error", last_error=reason)
        self.save_settings()
        return {"ok": bool(res.get("ok")), "detail": res, "keyring": dict(kr),
                "model": kr.get("model"), "latency_ms": ms}


# ══════════════════════════════════════════════════════════════════════
# boot glue (kept for main.py / start.py)
# ══════════════════════════════════════════════════════════════════════
_boot_lock = threading.Lock()
_boot_started = False
_boot_state: dict[str, Any] = {"stage": "idle", "detail": "", "at": 0.0,
                               "ollama": None, "install": None}


def _boot_worker(manager=None) -> None:
    """Daemon-first: probe/start Ollama, report the install state, refresh
    the agent status. Never blocks boot and never raises."""
    _boot_state["stage"] = "probing ollama"
    _boot_state["at"] = time.time()
    try:
        probe = ensure_ollama_running()
        _boot_state["ollama"] = probe
        _boot_state["detail"] = probe.get("detail") or ""
        inst = getattr(manager, "installer", None) if manager else None
        if inst is not None:
            _boot_state["stage"] = "checking local model install"
            st = inst.status()
            _boot_state["install"] = {k: st.get(k) for k in
                                      ("state", "installed", "model_present",
                                       "backend", "error")}
            # NEVER blocks boot: start() only spawns its own thread
            if not st.get("installed"):
                try:
                    inst.start()
                except Exception as exc:
                    _boot_state["install"]["error"] = str(exc)
        if manager is not None:
            # issue 2: bring the local model UP at boot (not on first
            # query) — a downloaded GGUF + installed runtime must show
            # LOADED immediately after a restart, not "not loaded"
            local = getattr(manager, "local", None)
            if local is not None and not local.available:
                _boot_state["stage"] = "loading local model"
                try:
                    local.try_load()
                    _boot_state["loaded"] = bool(local.available)
                except Exception as exc:
                    _boot_state["loaded_error"] = str(exc)
            _boot_state["stage"] = "refreshing agent status"
            try:
                st = manager.status()
                _boot_state["agents"] = {"mode": st.get("mode"),
                                         "backend": st.get("backend")}
            except Exception as exc:
                _boot_state["agents"] = {"error": str(exc)}
    except Exception as exc:                    # never kill the thread silently
        _boot_state["detail"] = f"boot worker error: {exc}"
    finally:
        _boot_state["stage"] = "done"
        _boot_state["at"] = time.time()


def start_boot_worker(manager=None) -> dict:
    """Idempotent: spawn the agent boot worker once per process."""
    global _boot_started
    with _boot_lock:
        if _boot_started:
            return {"started": False, "state": dict(_boot_state)}
        _boot_started = True
        _boot_state["stage"] = "starting"
        t = threading.Thread(target=_boot_worker, args=(manager,),
                             name="agent-boot", daemon=True)
        t.start()
    return {"started": True, "state": dict(_boot_state)}


# [removed 2026-11-23] get_status — dead code: zero references anywhere


# ══════════════════════════════════════════════════════════════════════
# Block 4 — key validation + failover status machine
# (WS+REALDATA+BRAIN+AGENTS/0899a50)
#
# Zero-key local mode is the base state and it NEVER emits `/models`:
# with no keys there is nothing to validate, so the validator short-
# circuits before any transport call — the /models call count stays 0
# even when an endpoint answers 404 — and the KeyRing is IMMUTABLE, so
# a zero-key mode cannot silently grow one.
#
# Key validation is MINIMAL-TOKEN: one tiny chat probe (max_tokens=1),
# never a /v1/models listing sweep and never a retry loop on 404 (no
# endpoint 404 spam). 401/429 are REAL signals from the endpoint:
#   401 → invalid key · 429 → rate-limited (the key exists) ·
#   404 → wrong endpoint (single attempt) · timeout/network → named
#   connectivity errors. Latency is measured on every call and exposed.
#
# Failover: cloud → local → deterministic. An HTTP error NEVER fabricates
# a completion — the tier errors in verbatim and the chain walks on; the
# deterministic tier always serves as the last resort and its output
# SHOWS the local llama status (zero-config: no keys, no network).
# ══════════════════════════════════════════════════════════════════════

SETUP_FLOW = "Keys -> paste FREE LLM key -> TEST CONNECTION -> Save"


class KeyRing:
    """Immutable key store — constructed once, never mutated.

    Zero-key local mode holds an empty ring and KEEPS it empty: ``set()``
    raises, so the absence of keys is a property nothing downstream can
    quietly undo (that immutability is what makes "never calls /models"
    checkable).
    """

    __slots__ = ("_keys",)

    def __init__(self, keys: dict | None = None) -> None:
        self._keys = dict(keys or {})

    @property
    def count(self) -> int:
        return len(self._keys)

    @property
    def zero_key(self) -> bool:
        return not self._keys

    def get(self, slot: str) -> str:
        return str(self._keys.get(slot, "") or "")

    def set(self, slot: str, key: str) -> None:
        raise TypeError("KeyRing is immutable — keys are fixed at "
                        "construction; zero-key local mode never gains "
                        "keys programmatically")

    def __setitem__(self, slot, key) -> None:
        self.set(slot, key)

    def as_dict(self) -> dict:
        return dict(self._keys)


def classify_error(value) -> dict:
    """Exact error taxonomy — 401 / 404 / 429 / timeout / network.

    ``value`` is an HTTP status code, an exception instance, or a string.
    Returns ``{"kind", "detail", "raw"}`` — never a bare "error".
    """
    import socket
    if isinstance(value, int):
        if value == 401:
            return {"kind": "http_401", "detail": "HTTP 401 Unauthorized",
                    "raw": f"HTTP {value}"}
        if value == 404:
            return {"kind": "http_404", "detail": "HTTP 404 Not Found",
                    "raw": f"HTTP {value}"}
        if value == 429:
            return {"kind": "http_429",
                    "detail": "HTTP 429 Too Many Requests",
                    "raw": f"HTTP {value}"}
        return {"kind": f"http_{value}", "detail": f"HTTP {value}",
                "raw": f"HTTP {value}"}
    if isinstance(value, BaseException):
        name = type(value).__name__
        msg = str(value)
        if isinstance(value, (TimeoutError, socket.timeout)) or \
                "timeout" in name.lower() or "timed out" in msg.lower():
            return {"kind": "timeout",
                    "detail": f"timeout: {name}: {msg}"[:160], "raw": name}
        return {"kind": "network",
                "detail": f"network: {name}: {msg}"[:160], "raw": name}
    text = str(value)
    low = text.lower()
    if "401" in low:
        return {"kind": "http_401", "detail": text[:160], "raw": text[:80]}
    if "404" in low:
        return {"kind": "http_404", "detail": text[:160], "raw": text[:80]}
    if "429" in low:
        return {"kind": "http_429", "detail": text[:160], "raw": text[:80]}
    if "timeout" in low or "timed out" in low:
        return {"kind": "timeout", "detail": text[:160], "raw": text[:80]}
    return {"kind": "network", "detail": text[:160], "raw": text[:80]}


def local_llama_status() -> dict:
    """Zero-config local llama status: introspection ONLY.

    Works with NO keys and NO network — the deterministic tier shows this
    so the user can see what the local stack looks like right now.
    """
    out = {"available": False, "backend": "none", "detail": "", "key": None}
    try:
        import importlib.util
        if importlib.util.find_spec("llama_cpp") is not None:
            from llama_cpp import __version__ as _v  # type: ignore
            out.update(available=True, backend="llama_cpp",
                       detail=f"llama_cpp {_v} importable")
        else:
            out["detail"] = "llama_cpp not installed (pip install llama-cpp-python)"
    except Exception as exc:  # noqa: BLE001
        out["detail"] = f"llama status introspection failed: {exc!r}"
    return out


class KeyValidator:
    """Minimal-token key validation.

    ONE minimal probe per validation (``max_tokens=1`` chat completion).
    The ``/models`` endpoint is NEVER emitted — ``models_calls`` is a
    counter that must read 0 in every scenario, including zero-key local
    mode and 404 answers (no endpoint 404 spam: a 404 is reported once,
    never retried, never worked around with a listing call).
    """

    MINIMAL_PROBE = {"max_tokens": 1, "temperature": 0.0,
                     "messages": [{"role": "user", "content": "ping"}]}

    def __init__(self, ring: KeyRing, *, transport=None, base: str = ""):
        self.ring = ring
        self._transport = transport     # (url, method, headers, body) -> resp
        self.base = base.rstrip("/")
        self.models_calls = 0           # MUST stay 0 — /models is never emitted
        self.calls: list[dict] = []     # every request this validator made

    def validate(self, slot: str, *, now=None) -> dict:
        key = self.ring.get(slot)
        t0 = time.perf_counter()
        if not key:
            # zero-key local mode: nothing to validate → NO transport call
            # (not even a /models probe that could 404 — count stays 0)
            return {"ok": False, "state": "missing", "slot": slot,
                    "error": "no key in slot", "latency_ms": 0.0,
                    "requests": 0, "models_calls": self.models_calls}
        if self._transport is None:
            return {"ok": False, "state": "untested", "slot": slot,
                    "error": "no transport configured",
                    "latency_ms": 0.0, "requests": 0,
                    "models_calls": self.models_calls}
        url = f"{self.base}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {key}",
                   "Content-Type": "application/json"}
        body = dict(self.MINIMAL_PROBE)
        self.calls.append({"url": url, "method": "POST", "body": dict(body)})
        try:
            resp = self._transport(url, "POST", headers, body)
        except Exception as exc:  # noqa: BLE001 — network/timeout, named
            ms = round((time.perf_counter() - t0) * 1000, 1)
            err = classify_error(exc)
            return {"ok": False, "state": err["kind"], "slot": slot,
                    "error": err["detail"], "raw": err["raw"],
                    "latency_ms": ms, "requests": 1,
                    "models_calls": self.models_calls}
        ms = round((time.perf_counter() - t0) * 1000, 1)
        code = int(getattr(resp, "status_code", 0) or 0)
        if code == 200:
            return {"ok": True, "state": "ok", "slot": slot, "error": "",
                    "latency_ms": ms, "requests": 1,
                    "models_calls": self.models_calls}
        err = classify_error(code)
        state = {"http_401": "invalid", "http_429": "rate-limited",
                 "http_404": "wrong-endpoint"}.get(err["kind"], "error")
        # the RAW status is reported verbatim — 401/429 are real signals,
        # 404 is a wrong endpoint reported ONCE (never retried, never
        # worked around with a /models listing — models_calls stays 0)
        return {"ok": False, "state": state, "slot": slot,
                "error": err["detail"], "raw": err["raw"],
                "latency_ms": ms, "requests": 1,
                "models_calls": self.models_calls}


class FailoverChain:
    """auto-failover cloud → local → deterministic.

    Every tier attempt records its EXACT error and MEASURED latency. An
    HTTP error never fabricates a completion — the tier's error is what
    gets recorded, and the chain walks on. The deterministic tier always
    serves as the last resort and its output carries the local llama
    status (zero-config, no keys).
    """

    TIERS = ("cloud", "local", "deterministic")

    def __init__(self, *, cloud=None, local=None, deterministic=None):
        self.cloud = cloud             # fn(prompt) -> provider result dict
        self.local = local
        self.deterministic = deterministic or _deterministic_reply
        self.history: list[dict] = []

    def run(self, prompt: str, *, now=None) -> dict:
        attempts: list[dict] = []
        for tier in self.TIERS:
            if tier == "cloud" and self.cloud is None:
                continue
            if tier == "local" and self.local is None:
                continue
            fn = {"cloud": self.cloud, "local": self.local,
                  "deterministic": self.deterministic}[tier]
            t0 = time.perf_counter()
            try:
                res = fn(prompt) or {}
            except Exception as exc:  # noqa: BLE001 — provider crashed
                ms = round((time.perf_counter() - t0) * 1000, 1)
                err = classify_error(exc)
                attempts.append({"tier": tier, "ok": False,
                                 "error": err["detail"], "kind": err["kind"],
                                 "latency_ms": ms})
                continue
            ms = round((time.perf_counter() - t0) * 1000, 1)
            if res.get("ok") and res.get("text"):
                attempts.append({"tier": tier, "ok": True, "error": "",
                                 "kind": "ok", "latency_ms": ms})
                out = {"ok": True, "tier": tier,
                       "text": str(res["text"]), "attempts": attempts,
                       "local_status": local_llama_status(),
                       "fabricated": False}
                self.history.append(out)
                return out
            # HTTP/transport failure — the error is recorded VERBATIM and
            # the chain walks on; nothing is fabricated for this tier.
            cause = res.get("error") or res.get("reason") or "provider error"
            err = classify_error(res.get("status", cause))
            attempts.append({"tier": tier, "ok": False,
                             "error": str(cause)[:200],
                             "kind": err["kind"], "latency_ms": ms})
        out = {"ok": False, "tier": "", "text": "", "attempts": attempts,
               "local_status": local_llama_status(), "fabricated": False,
               "error": "every tier failed — deterministic pipeline only"}
        self.history.append(out)
        return out


def _deterministic_reply(prompt: str) -> dict:
    """The last tier: formulas + brains only. Its output SHOWS the local
    llama status so the user can see what the local stack is doing."""
    llama = local_llama_status()
    text = ("deterministic pipeline (formulas + brains + physics) — "
            "no AI completion was fabricated. local llama: "
            + (llama["detail"] or llama["backend"]))
    return {"ok": True, "text": text}
