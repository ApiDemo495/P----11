"""Phase-2b Stage 8: the cloud leg is synchronous with exact reasons; the
local leg is deferred and its card finishes as done or error (never a fake
answer, never a key in the text)."""
from __future__ import annotations

import asyncio
import types

from app import engine_analyse as ea


class _Fake:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self._emit_stage = types.MethodType(ea._emit_stage, self)

    async def emit(self, msg: dict) -> None:
        self.events.append(msg)


def _job() -> dict:
    return {"symbol": "BTC", "tf": "tf1", "stages": []}


def test_no_keys_and_no_local_says_no_key_configured():
    eng, job = _Fake(), _job()
    asyncio.run(ea._stage8_compose(eng, job, {}, {}, 1.0, 2.0))
    assert job["ai"]["available"] is False
    assert "cloud: no key configured" in job["ai"]["note"]
    stage = eng.events[-1]["stage"]
    assert stage["stage"] == "ai_review" and stage["status"] == "skipped"


def test_local_timeout_is_an_error_row_with_the_exact_reason():
    eng, job = _Fake(), _job()
    reviews = {"local": {"ok": False,
                         "error": "local review timed out (150 s) — slow"}}
    asyncio.run(ea._stage8_compose(eng, job, reviews, {}, 1.0, 2.0))
    stage = eng.events[-1]["stage"]
    assert stage["status"] == "error"
    assert "timed out (150 s)" in stage["summary"]
    assert job["ai"]["available"] is False


def test_successful_local_review_is_done_and_names_the_backend():
    eng, job = _Fake(), _job()
    reviews = {"local": {"ok": True, "direction": 1, "confidence": 0.7,
                         "reason": "ok", "errors": [], "backend": "llama_cpp"}}
    asyncio.run(ea._stage8_compose(eng, job, reviews, {}, 1.0, 2.0))
    stage = eng.events[-1]["stage"]
    assert stage["status"] == "done"
    assert stage["summary"].endswith("[llama_cpp]")
    assert job["ai"]["available"] is True


def test_cloud_rows_never_carry_the_key():
    raw = {"gemini": {"ok": False, "error": "http 429"}}
    out = ea._stage8_reviews(raw)
    assert out == {"gemini": {"ok": False, "error": "http 429"}}
