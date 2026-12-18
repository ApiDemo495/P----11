"""Stage-8 local responder: strict reply guard + chat-template formatting.

Prior audit on 6a41995a observed the local ``llama_cpp`` leg answering
with malformed/unrelated text that REPEATED THE PROMPT (~8.86 s) and a
neutral direction — which ``parse_agent_reply``'s heuristic then dressed
up as an insight. Three defences are pinned here:

1. ``LocalModel.query`` runs instruct GGUFs through their CHAT template
   (``create_chat_completion``), never a raw completion, with stops that
   cut a re-echo loop;
2. ``sanitize_local_reply`` rejects echoed prompt fragments and
   non-JSON/non-verdict outputs BEFORE the heuristic can paint them;
3. ``AgentManager._call_local`` turns a rejected reply into an honest
   ``local reply rejected: …`` status note (ok=False), never a review.

The ``.gguf`` weights themselves cannot be downloaded in this sandbox
(huggingface.co TLS dead end — only github/pypi are reachable), so every
test here mocks the llama_cpp outputs, exactly as the audit asked.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import agents as ag

VALID = ('{"direction": 1, "confidence": 0.7, '
         '"insight": "flow confirms", "errors": []}')


def _prompt() -> str:
    return ag.build_review_prompt("BTC", "tf1",
                                  {"news": {"niv": 0.1}},
                                  {"direction": 1})


# ── 1. sanitize: echoes, garbage, and real verdicts ───────────────────
def test_sanitize_rejects_echoed_prompt() -> None:
    prompt = _prompt()
    clean, why = ag.sanitize_local_reply(prompt + VALID, prompt)
    assert clean == "" and "echoed" in why
    # even without the head fragment, the instruction header counts
    clean2, why2 = ag.sanitize_local_reply(
        "You are the review agent of a crypto prediction engine. " + VALID,
        prompt)
    assert clean2 == "" and "echoed" in why2


def test_sanitize_rejects_truncated_and_garbage_text() -> None:
    prompt = _prompt()
    # truncated mid-JSON (no closing brace)
    clean, why = ag.sanitize_local_reply('{"direction": 1, "confid', prompt)
    assert clean == "" and "no JSON verdict" in why
    # free-form words — the case the heuristic used to turn into a
    # "neutral" review with the garbage itself as the insight
    clean2, why2 = ag.sanitize_local_reply(
        "I think this is fine, bullish enough, confidence 72", prompt)
    assert clean2 == "" and "no JSON verdict" in why2
    # braces present but not JSON
    clean3, why3 = ag.sanitize_local_reply("{direction: 1,,}", prompt)
    assert clean3 == "" and "malformed" in why3
    # JSON object without any contract field
    clean4, why4 = ag.sanitize_local_reply('{"chatter": "ok"}', prompt)
    assert clean4 == "" and "no verdict fields" in why4
    # empty reply
    clean5, why5 = ag.sanitize_local_reply("   ", prompt)
    assert clean5 == "" and "empty" in why5


def test_sanitize_accepts_a_real_json_verdict_and_it_parses() -> None:
    prompt = _prompt()
    clean, why = ag.sanitize_local_reply(VALID, prompt)
    assert why == "" and clean == VALID
    parsed = ag.parse_agent_reply(clean)
    assert parsed["direction"] == 1
    assert parsed["confidence"] == 0.7
    assert parsed["insight"] == "flow confirms"
    # unicode-minus JSON still passes (same cleanup as the parser)
    clean2, why2 = ag.sanitize_local_reply(
        '{"direction": −1, "confidence": 0.4, "insight": "x"}', prompt)
    assert why2 == "" and ag.parse_agent_reply(clean2)["direction"] == -1


# ── 2. chat-template formatting for the llama_cpp leg ─────────────────
class _StubLLM:
    """Mocked llama_cpp.Llama: records the call shape, never a raw one."""

    def __init__(self, reply: str = VALID) -> None:
        self.reply = reply
        self.chat_calls: list[dict] = []

    def create_chat_completion(self, **kw):
        self.chat_calls.append(kw)
        return {"choices": [{"message": {"content": self.reply}}]}

    def __call__(self, *a, **k):      # raw completion — must never run
        raise AssertionError("raw completion path used on an instruct GGUF")


def test_query_uses_chat_template_not_raw_completion() -> None:
    lm = ag.LocalModel()
    lm.available = True
    lm.backend = "llama_cpp"
    lm.llm = _StubLLM()
    text = lm.query(_prompt(), max_tokens=110, temperature=0.1)
    assert text == VALID
    assert len(lm.llm.chat_calls) == 1
    call = lm.llm.chat_calls[0]
    assert call["messages"] == [{"role": "user", "content": _prompt()}]
    assert call["max_tokens"] == 110 and call["temperature"] == 0.1
    # re-echo stops ride along
    assert "You are the review agent" in (call.get("stop") or [])


def test_query_returns_empty_string_when_backend_unavailable() -> None:
    lm = ag.LocalModel()               # available=False, nothing loaded
    assert lm.query("anything") == ""


# ── 3. _call_local: rejected replies become honest status notes ───────
def _manager_with_reply(reply: str) -> ag.AgentManager:
    am = ag.AgentManager()
    am.local.available = True
    am.local.backend = "llama_cpp"
    am.local.path = "/tmp/fake.gguf"
    am.local.ask = lambda p, mt=200, t=0.2: {   # type: ignore[assignment]
        "ok": True, "text": reply, "backend": "llama_cpp",
        "model": "qwen2.5-coder-3b", "reason": ""}
    return am


def test_call_local_rejects_an_echoed_prompt_end_to_end() -> None:
    am = _manager_with_reply(_prompt() + VALID)
    res = asyncio.run(am._call_local(_prompt(), 110, 0.1))
    assert res["ok"] is False
    assert res["reason"].startswith("local reply rejected")
    assert "echoed" in res["reason"]


def test_call_local_rejects_garbage_and_accepts_a_real_verdict() -> None:
    am = _manager_with_reply("neutral text with no structure at all")
    res = asyncio.run(am._call_local(_prompt(), 110, 0.1))
    assert res["ok"] is False
    assert "no JSON verdict" in res["reason"]

    am2 = _manager_with_reply(VALID)
    res2 = asyncio.run(am2._call_local(_prompt(), 110, 0.1))
    assert res2["ok"] is True
    assert res2["direction"] == 1
    assert res2["confidence"] == 0.7
    assert res2["backend"] == "llama_cpp"


def test_call_local_disabled_setting_short_circuits() -> None:
    am = _manager_with_reply(VALID)
    am.settings["local_enabled"] = False
    res = asyncio.run(am._call_local(_prompt(), 110, 0.1))
    assert res["ok"] is False and "disabled" in res["reason"]
