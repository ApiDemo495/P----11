"""Regression tests for remaining overnight hardening:
- News near-duplicate headline dedupe (Jaccard >= 0.72)
- Auth bearer token + CSRF Origin check under P11_REQUIRE_AUTH=1
- Local LLM SHA-256 prompt-hash TTL cache
- Emotion V2 numpy array acceptance
- Real lake.db oi_usd non-corrupted integrity check (when lake.db exists)
"""
from __future__ import annotations

import asyncio
import pathlib
import sqlite3
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import agents, emotion_v2, news
from app import main as app_main


def test_news_near_duplicate_dedupe_counts_dupes():
    ns = news.NewsSystem()
    ns.items = []
    ns._fingerprints = {}
    ns.source_stats = {}
    ns.filtered = 0
    ns.filtered_examples = []
    now = time.time()
    a = {"headline": "Bitcoin surges past major resistance amid strong ETF inflows today",
         "category": "institutional", "sentiment": 0.6, "reliability": 0.8,
         "source": "CoinDesk", "symbols": ["BTC"], "ts": now, "synthetic": False}
    b = {"headline": "Bitcoin surges past major resistance amid strong ETF inflows now",
         "category": "institutional", "sentiment": 0.6, "reliability": 0.8,
         "source": "CoinTelegraph", "symbols": ["BTC"], "ts": now + 1, "synthetic": False}
    c = {"headline": "Ethereum developers finalize network upgrade schedule for next quarter",
         "category": "protocol", "sentiment": 0.4, "reliability": 0.8,
         "source": "Decrypt", "symbols": ["ETH"], "ts": now + 2, "synthetic": False}
    assert ns._append(a) is True
    assert ns._append(b) is False
    assert ns.source_stats["CoinTelegraph"]["dupes"] == 1
    assert ns._append(c) is True


def test_auth_csrf_guard_enforced_when_enabled(monkeypatch):
    monkeypatch.setenv("P11_REQUIRE_AUTH", "1")
    client = TestClient(app_main.app)
    tok = app_main._AUTH_TOKEN
    assert len(tok) >= 20
    # Unauthenticated mutating route -> 401
    r_unauth = client.post("/api/explain", json={"view": "dashboard", "symbol": "BTC", "tf": "tf1"})
    assert r_unauth.status_code == 401
    # Cross-origin mutating route -> 403
    r_csrf = client.post(
        "/api/explain",
        json={"view": "dashboard", "symbol": "BTC", "tf": "tf1"},
        headers={"Origin": "https://evil.example", "Host": "127.0.0.1:8000", "Authorization": f"Bearer {tok}"},
    )
    assert r_csrf.status_code == 403
    # Valid bearer token passes auth guard (status != 401 and != 403)
    r_ok = client.post(
        "/api/explain",
        json={"view": "dashboard", "symbol": "BTC", "tf": "tf1"},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert r_ok.status_code not in (401, 403)
    # Read-only GET stays accessible
    r_get = client.get("/api/health")
    assert r_get.status_code == 200


def test_local_llm_sha256_cache_hits_without_recomputing():
    calls = {"n": 0}

    class _FakeLocal:
        available = True
        backend = "llama_cpp"
        model = "fake-local"
        error = ""

        def try_load(self):
            return True

        def ask(self, prompt, max_tokens, temperature):
            calls["n"] += 1
            return {"ok": True, "backend": "llama_cpp", "model": "fake-local",
                    "text": '{"verdict":"HOLD","summary":"Cached test reply.","confidence":0.5}'}

    hub = agents.AgentManager.__new__(agents.AgentManager)
    hub.settings = {"local_enabled": True}
    hub.local = _FakeLocal()
    hub.last_replies = {}
    r1 = asyncio.run(hub._call_local("Test prompt BTC tf1", 64, 0.1, 5.0))
    r2 = asyncio.run(hub._call_local("Test prompt BTC tf1", 64, 0.1, 5.0))
    assert r1["ok"] is True and r2["ok"] is True
    assert r2.get("cached") is True
    assert calls["n"] == 1


def test_emotion_v2_accepts_numpy_arrays():
    rng = np.random.default_rng(1)
    c = 50000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=80)))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * 1.002
    l = np.minimum(o, c) * 0.998
    v = rng.uniform(10.0, 100.0, size=80)
    res = emotion_v2.compute_emotion_v2(
        symbol="BTC", tf="tf1", opens=o, highs=h, lows=l, closes=c, volumes=v,
    )
    assert res["emotion_composite"] is not None


def test_lake_db_oi_usd_clean_if_present():
    db = pathlib.Path(__file__).resolve().parent.parent / "data" / "market_store" / "lake.db"
    if not db.exists():
        pytest.skip("lake.db absent in isolated test env")
    conn = sqlite3.connect(str(db))
    try:
        corrupt = conn.execute(
            "SELECT COUNT(*) FROM metrics_daily WHERE oi_usd IS NOT NULL AND oi_usd = long_short"
        ).fetchone()[0]
        nonnull = conn.execute("SELECT COUNT(*) FROM metrics_daily WHERE oi_usd IS NOT NULL").fetchone()[0]
        assert corrupt == 0
        assert nonnull > 0
    finally:
        conn.close()
