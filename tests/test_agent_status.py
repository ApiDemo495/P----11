"""Block 4 — key validation + failover status machine + exact errors.

Pins app/agents.py's Block-4 subsystem:

* zero-key local mode NEVER emits /models — the call count stays 0 even
  when an endpoint answers 404, and the KeyRing is immutable;
* key validation is minimal-token (max_tokens=1 probe) — no /v1/models
  listing sweep, no 404 retry spam;
* HTTP errors are classified exactly (401/404/429/timeout/network) and
  reported RAW — never a bare "error", never a fabricated completion;
* latency is MEASURED on every call and exposed in every result;
* auto-failover cloud → local → deterministic, deterministic output
  showing the local llama status (zero-config, no keys, no network);
* the SETUP copy matches the behavior:
  Keys -> paste FREE LLM key -> TEST CONNECTION -> Save.
"""
from __future__ import annotations

from pathlib import Path

from app.agents import (
    SETUP_FLOW,
    FailoverChain,
    KeyRing,
    KeyValidator,
    classify_error,
    local_llama_status,
)

ROOT = Path(__file__).resolve().parent.parent


class _Resp:
    def __init__(self, code, payload=None):
        self.status_code = code
        self._payload = payload or {}

    def json(self):
        return self._payload


class _Transport:
    """Scripted transport: records every request verbatim."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, url, method, headers, body):
        self.calls.append({"url": url, "method": method,
                           "headers": dict(headers), "body": dict(body)})
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


# ──────────────────────────────────────────────────────────────────────
# 1. zero-key local mode never emits /models
# ──────────────────────────────────────────────────────────────────────
def test_zero_key_local_mode_never_calls_models():
    ring = KeyRing()                       # zero keys — the base state
    assert ring.zero_key is True and ring.count == 0
    # keys are immutable: nothing downstream can grow one silently
    try:
        ring.set("gemini", "sk-sneaky")
        raise AssertionError("KeyRing.set must raise")
    except TypeError:
        pass
    assert ring.count == 0 and ring.zero_key is True

    # a transport that WOULD 404 on /models — and must never be asked
    transport = _Transport([_Resp(404, {}), _Resp(404, {}), _Resp(404, {})])
    validator = KeyValidator(ring, transport=transport,
                             base="http://127.0.0.1:9")
    for slot in ("gemini", "backup1", "backup2", "backup3"):
        res = validator.validate(slot)
        assert res["requests"] == 0, "zero-key mode makes NO requests"
        assert res["state"] == "missing"
    assert transport.calls == [], "the transport was never touched"
    assert validator.models_calls == 0, "/models count must read 0"
    assert validator.calls == []

    # the deterministic tier is what serves in zero-key mode — and its
    # output carries the zero-config llama status (no keys, no network)
    chain = FailoverChain()
    out = chain.run("what now?")
    assert out["tier"] == "deterministic"
    assert out["local_status"] is not None
    assert "local llama:" in out["text"]


# ──────────────────────────────────────────────────────────────────────
# 2. minimal-token validation — one tiny probe, never a /models sweep
# ──────────────────────────────────────────────────────────────────────
def test_missing_key_detection_uses_minimal_token():
    ring = KeyRing({"gemini": "sk-test-123"})
    transport = _Transport([_Resp(200, {"choices": []})])
    validator = KeyValidator(ring, transport=transport,
                             base="http://llm.invalid")
    res = validator.validate("gemini")
    assert res["ok"] is True and res["state"] == "ok"
    assert len(transport.calls) == 1, "exactly ONE request per validation"
    call = transport.calls[0]
    assert call["url"] == "http://llm.invalid/v1/chat/completions"
    assert "/models" not in call["url"], "never a /models listing sweep"
    assert call["body"]["max_tokens"] == 1, "minimal-token probe"
    assert call["body"]["messages"] == [{"role": "user", "content": "ping"}]
    assert call["headers"]["Authorization"] == "Bearer sk-test-123"
    assert validator.models_calls == 0

    # a MISSING key is detected with zero requests (no probe to 404-spam)
    res_missing = validator.validate("backup3")
    assert res_missing["state"] == "missing" and res_missing["requests"] == 0
    assert len(transport.calls) == 1, "missing keys cost nothing"
    assert validator.models_calls == 0


# ──────────────────────────────────────────────────────────────────────
# 3. an HTTP error never fabricates a completion
# ──────────────────────────────────────────────────────────────────────
def test_http_error_never_fabricates_completion():
    def cloud_401(prompt):
        return {"ok": False, "error": "HTTP 401 Unauthorized", "status": 401}

    def local_dead(prompt):
        raise TimeoutError("llama load timed out")

    chain = FailoverChain(cloud=cloud_401, local=local_dead)
    out = chain.run("should we buy?")
    assert out["ok"] is True and out["tier"] == "deterministic"
    assert out["fabricated"] is False
    # the failing tiers recorded their errors VERBATIM — no invented text
    by_tier = {a["tier"]: a for a in out["attempts"]}
    assert by_tier["cloud"]["ok"] is False
    assert by_tier["cloud"]["error"] == "HTTP 401 Unauthorized"
    assert by_tier["cloud"]["kind"] == "http_401"
    assert by_tier["local"]["kind"] == "timeout"
    assert all("text" not in a or not a.get("text")
               for a in out["attempts"] if not a["ok"])
    # the served text is the DETERMINISTIC pipeline's own words — labelled
    # as such, never dressed up as an AI completion
    assert "deterministic pipeline" in out["text"]
    assert "no AI completion was fabricated" in out["text"]

    # the deterministic last tier ALWAYS serves per config — a cloud 429
    # is recorded and the chain lands on the deterministic pipeline
    chain2 = FailoverChain(cloud=lambda p: {"ok": False, "error": "HTTP 429",
                                            "status": 429})
    out2 = chain2.run("hi")
    assert out2["tier"] == "deterministic" and out2["fabricated"] is False
    assert [a["kind"] for a in out2["attempts"]] == ["http_429", "ok"]
    # and when even the deterministic tier fails, ok=False — NEVER a
    # fabricated reply
    chain3 = FailoverChain(
        cloud=lambda p: {"ok": False, "error": "HTTP 429", "status": 429},
        deterministic=lambda p: {"ok": False, "error": "pipeline broke"})
    out3 = chain3.run("hi")
    assert out3["ok"] is False and out3["text"] == ""
    assert out3["fabricated"] is False
    assert "every tier failed" in out3["error"]


# ──────────────────────────────────────────────────────────────────────
# 4. latency is measured and exposed everywhere
# ──────────────────────────────────────────────────────────────────────
def test_latency_measured_and_exposed():
    ring = KeyRing({"gemini": "sk-latency"})
    transport = _Transport([_Resp(200, {}), _Resp(401, {})])
    validator = KeyValidator(ring, transport=transport, base="http://x")
    ok = validator.validate("gemini")
    bad = validator.validate("gemini")
    for res in (ok, bad):
        assert isinstance(res["latency_ms"], float), "latency measured"
        assert res["latency_ms"] >= 0.0
    assert ok["ok"] is True and bad["ok"] is False, "scripted outcomes held"

    chain = FailoverChain(
        cloud=lambda p: {"ok": False, "error": "HTTP 429", "status": 429},
        local=lambda p: {"ok": True, "text": "local says hold"})
    out = chain.run("hi")
    assert out["tier"] == "local"
    for a in out["attempts"]:
        assert isinstance(a["latency_ms"], float), \
            f"attempt {a['tier']} must carry measured latency"
        assert a["latency_ms"] >= 0.0
    # the exposure wiring: Hub.status slots carry latency_ms, the UI shows it
    agents_src = (ROOT / "app" / "agents.py").read_text()
    assert '"latency_ms": kr.get("latency_ms")' in agents_src
    js = (ROOT / "static" / "app.js").read_text()
    assert "s.latency_ms" in js and "test latency" in js


# ──────────────────────────────────────────────────────────────────────
# 5. auto-failover cloud → local → deterministic
# ──────────────────────────────────────────────────────────────────────
def test_failover_cloud_to_local_to_deterministic():
    order: list[str] = []

    def cloud_401(p):
        order.append("cloud")
        return {"ok": False, "error": "HTTP 401 Unauthorized", "status": 401}

    def local_err(p):
        order.append("local")
        return {"ok": False, "error": "network: ConnectionRefusedError: x"}

    def det(p):
        order.append("deterministic")
        return {"ok": True, "text": "deterministic answer"}

    chain = FailoverChain(cloud=cloud_401, local=local_err,
                          deterministic=det)
    out = chain.run("q")
    assert order == ["cloud", "local", "deterministic"], (
        "the walk is strictly cloud → local → deterministic")
    assert out["tier"] == "deterministic" and out["text"] == \
        "deterministic answer"
    kinds = [(a["tier"], a["kind"]) for a in out["attempts"]]
    assert kinds == [("cloud", "http_401"), ("local", "network"),
                     ("deterministic", "ok")]

    # a healthy cloud short-circuits: nothing else is tried
    order2: list[str] = []
    chain2 = FailoverChain(
        cloud=lambda p: (order2.append("cloud"),
                         {"ok": True, "text": "cloud answer"})[1],
        local=lambda p: order2.append("local"),
        deterministic=lambda p: order2.append("det"))
    out2 = chain2.run("q")
    assert order2 == ["cloud"] and out2["tier"] == "cloud"
    assert out2["text"] == "cloud answer"
    assert out2["local_status"] is not None, (
        "zero-config llama status is exposed on every run")

    # with no cloud/local configured the deterministic tier serves alone
    chain3 = FailoverChain()
    out3 = chain3.run("q")
    assert [a["tier"] for a in out3["attempts"]] == ["deterministic"]


# ──────────────────────────────────────────────────────────────────────
# 6. SETUP copy matches the behavior
# ──────────────────────────────────────────────────────────────────────
def test_setup_instructions_match_behavior():
    exact = "Keys -> paste FREE LLM key -> TEST CONNECTION -> Save"
    assert SETUP_FLOW == exact
    js = (ROOT / "static" / "app.js").read_text()
    assert exact in js, "the panel documents the exact SETUP flow"
    main_src = (ROOT / "app" / "main.py").read_text()
    # TEST CONNECTION = the per-slot test route the copy names
    assert '@app.post("/api/agents/test/{slot}")' in main_src
    # Save = the settings route that persists the pasted key
    assert '@app.put("/api/settings")' in main_src
    # the copy promises a minimal-token probe — the validator delivers one
    ring = KeyRing({"gemini": "sk-copy"})
    transport = _Transport([_Resp(200, {})])
    KeyValidator(ring, transport=transport, base="http://x").validate("gemini")
    assert transport.calls[0]["body"]["max_tokens"] == 1
    assert "/models" not in transport.calls[0]["url"]
    # …and the copy's promise of raw 401/429 reporting holds (agents.py
    # classifies exactly — pinned by test_connection_test_reports_raw_errors)
    assert "classify_error" in (ROOT / "app" / "agents.py").read_text()


# ──────────────────────────────────────────────────────────────────────
# 7. connection test reports raw errors — exactly, never generically
# ──────────────────────────────────────────────────────────────────────
def test_connection_test_reports_raw_errors():
    ring = KeyRing({"gemini": "sk-raw"})

    def _one(resp):
        transport = _Transport([resp])
        v = KeyValidator(ring, transport=transport, base="http://x")
        return v.validate("gemini"), len(transport.calls)

    # 401 — the real endpoint's verdict, verbatim
    res, n = _one(_Resp(401, {}))
    assert res["ok"] is False and res["state"] == "invalid"
    assert res["raw"] == "HTTP 401" and "401" in res["error"]
    assert n == 1

    # 404 — wrong endpoint: reported ONCE, never retried (no 404 spam)
    res, n = _one(_Resp(404, {}))
    assert res["state"] == "wrong-endpoint"
    assert res["raw"] == "HTTP 404" and "404" in res["error"]
    assert n == 1, "a 404 is never retried and never /models-worked-around"

    # 429 — rate limit is a real signal, distinct from invalid
    res, n = _one(_Resp(429, {}))
    assert res["state"] == "rate-limited"
    assert res["raw"] == "HTTP 429" and "429" in res["error"]

    # timeout — named, not swallowed
    res, n = _one(TimeoutError("connect timed out"))
    assert res["state"] == "timeout"
    assert "timed out" in res["error"] and "TimeoutError" in res["raw"]

    # network — the exception class is in the raw field
    res, n = _one(ConnectionRefusedError("connection refused"))
    assert res["state"] == "network"
    assert "ConnectionRefusedError" in res["raw"]
    assert "connection refused" in res["error"]

    # the taxonomy is exposed for any caller (tests + UI reasons)
    assert classify_error(401)["kind"] == "http_401"
    assert classify_error(404)["kind"] == "http_404"
    assert classify_error(429)["kind"] == "http_429"
    assert classify_error(TimeoutError())["kind"] == "timeout"
    assert classify_error(OSError("x"))["kind"] == "network"
    llama = local_llama_status()
    assert "backend" in llama and "detail" in llama, (
        "zero-config llama status works with no keys and no network")
