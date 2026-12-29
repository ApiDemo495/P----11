"""Phase-3 repair receipts (2026-12-19 bug-hunt).

- llama boot miss: dynamic in-process readiness, no doubled
  "(not installed)" text
- LAST INFERENCE tuning: n_ctx in the 512–768 band, Stage-8 tokens in
  64–80, compact engine-JSON prompt (n_ctx-safe)
- Gemini: connect 5 s / read 15 s, transport retry + model fallback,
  keyless endpoint check, status that never carries the URL/key
- key UI: autofill blocked, ellipsis placeholder, the GET mask can
  never be saved back into a slot
"""
from __future__ import annotations

import inspect
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ── llama readiness ──────────────────────────────────────────────────────
def test_llama_rung_message_is_not_doubled():
    src = _read("app/agents.py")
    assert "not installed (not installed)" not in src
    assert 'f"llama-cpp-python unavailable ({_why})"' in src


def test_local_readiness_reprobes_instead_of_latching():
    src = _read("app/agents.py")
    # the two guards that once read `and not self.local.error` (a
    # boot-miss error then latched for the whole process)
    assert "if not self.local.available and not self.local.error:" not in src
    assert src.count("if not self.local.available:\n"
                     "            await _to_thread(self.local.try_load)") == 2


def test_llama_context_sits_inside_the_512_768_band():
    src = _read("app/agents.py")
    # Phase-2b: n_ctx 768 -> 512 (inside the band, the Stage-8 prompt fits)
    assert "n_ctx=512" in src
    assert "n_ctx=768" not in src
    assert "n_threads=max(1, os.cpu_count() or 1)" in src


def test_stage8_local_tokens_in_the_64_80_band():
    src = _read("app/agents.py")
    i = src.index("async def review(")
    body = src[i:i + 3000]
    assert "max_tokens=72" in body
    assert "max_tokens=110" not in body


def test_explain_prompt_context_is_nctx_safe():
    src = _read("app/explainer.py")
    assert src.count("[:1400]") == 2
    assert "[:4000]" not in src


# ── Gemini transport ─────────────────────────────────────────────────────
def test_gemini_timeouts_are_connect5_read15():
    src = _read("app/agents.py")
    assert "httpx.Timeout(15.0, connect=5.0)" in src


def test_gemini_transport_errors_retry_and_walk_the_chain():
    src = _read("app/agents.py")
    assert "_transport = True" in src
    assert "walk the fallback chain" in src
    assert "# transport: no model retry" not in src


def test_gemini_endpoint_check_is_keyless_by_signature():
    from app.agents import gemini_endpoint_check

    params = list(inspect.signature(gemini_endpoint_check).parameters)
    assert params == ["max_age"]


def test_gemini_offline_status_names_the_class_and_endpoint_not_the_url():
    src = _read("app/agents.py")
    i = src.index("_ep = gemini_endpoint_check()")
    body = src[i:i + 600]
    assert 'last_error=f"{_cls} · {_status}"' in body
    # the request URL embeds ?key= — it must never reach a log/status
    assert "url=" not in body and "GEMINI_URL" not in body


# ── key UI ───────────────────────────────────────────────────────────────
def test_key_inputs_block_browser_and_manager_autofill():
    html = _read("static/index.html")
    for eid in ("key-gemini", "key-backup1", "key-backup2", "key-backup3",
                "key-newsapi", "key-neuprint", "tr-key", "tr-secret",
                "ds-key", "ds-secret"):
        i = html.index(f'id="{eid}"')
        seg = html[i:i + 260]
        assert "data-lpignore" in seg, eid
        assert 'autocomplete="new-password"' in seg, eid


def test_saved_key_shows_as_ellipsis_and_never_as_a_value():
    js = _read("static/app.js")
    assert '"•••••• stored — paste a new key to replace"' in js
    # the form fill must keep clearing the value (blank submit = keep)
    assert 'el.value = "";\n      // Phase-3' in js


def test_settings_put_treats_the_mask_as_keep():
    src = _read("app/main.py")
    assert 'set(v.strip()) <= {"•", "·", "∗", "*"}' in src


# ── Stage-8 wall (already honest — pinned so it stays) ───────────────────
def test_stage8_wall_is_async_and_reports_timeout_past_20s():
    src = _read("app/engine_analyse.py")
    # async wall: the review runs under wait_for, never inline
    i = src.index("async def _analyse_ai_review")
    body = src[i:i + 3200]
    # Phase-2b: the CLOUD leg is the synchronous one (15 s wall, local deferred)
    assert "await asyncio.wait_for(" in body
    assert "timeout=15.0)" in body
    assert "include_local=False" in body
    assert "except TimeoutError:" in body
    assert "exceeded the 15 s budget" in body
    assert "deterministic pipeline only" in body
    # the local leg is queued and runs AFTER Stage 10 publishes
    assert "_stage8_local_bg" in src
    assert "_st8 = job.pop(\"_stage8_local\", None)" in src
    # the skip/error is emitted as a stage — never a silent hang or fake done
    assert '"skipped"' in src and '"error" if reviews else "skipped"' in src
