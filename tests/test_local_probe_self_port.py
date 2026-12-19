"""The local-model probe must not poll this dashboard's own port.

Default endpoint list includes vLLM 127.0.0.1:8000 — the app's own listener
on the default port — so every sweep requested /v1/models from itself and
logged 404s. Other default ports stay probed; the llama.cpp in-process path
is untouched.
"""
from __future__ import annotations

from app import agents


def _bases(monkeypatch, env: dict) -> list[str]:
    for k in ("P11_PORT", "PORT", "UVICORN_PORT", "PREDICT_LOCAL_ENDPOINT",
              "PREDICT_LOCAL_AUTODETECT"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return [e["base"] for e in agents.configured_endpoints()]


def test_own_port_8000_is_not_probed_by_default(monkeypatch):
    bases = _bases(monkeypatch, {})
    assert "http://127.0.0.1:8000" not in bases
    assert "http://127.0.0.1:11434" in bases          # Ollama still probed
    assert "http://127.0.0.1:1234" in bases           # LM Studio still probed


def test_own_port_is_read_from_env(monkeypatch):
    bases = _bases(monkeypatch, {"P11_PORT": "8001"})
    assert "http://127.0.0.1:8000" in bases           # now a real vLLM slot
    assert "http://127.0.0.1:8001" not in bases


def test_explicit_endpoint_is_always_kept(monkeypatch):
    bases = _bases(monkeypatch, {"PREDICT_LOCAL_ENDPOINT":
                                 "http://127.0.0.1:8000"})
    assert bases[0] == "http://127.0.0.1:8000"        # user asked for it


def test_forced_sweeps_are_rate_limited(monkeypatch):
    calls = []

    def fake_probe(base, timeout=0.4):
        calls.append(base)
        return {"ok": False, "base": base, "models": [], "detail": "x",
                "ms": 0.1}

    monkeypatch.setattr(agents, "probe_openai_endpoint", fake_probe)
    monkeypatch.setattr(agents, "configured_endpoints",
                        lambda: [{"label": "t", "base": "http://127.0.0.1:1",
                                  "source": "default"}])
    agents._ENDPOINT_CACHE.pop("last", None)
    agents.discover_local_endpoints(force=True)
    n1 = len(calls)
    agents.discover_local_endpoints(force=True)       # inside the gap
    assert len(calls) == n1
    agents._ENDPOINT_CACHE.pop("last", None)
