"""Phase-0 bridge: venue status probe, opt-in relay, hydrate workflow shape.

Deterministic on any network: the probe target is a reserved ``.invalid``
host, so it always fails with a transport error, never a fake 200.
"""
from __future__ import annotations

import urllib.parse

import pytest

from app import venues


def test_relay_disabled_passes_url_through(monkeypatch):
    monkeypatch.delenv("P11_MARKET_PROXY_URL", raising=False)
    assert venues.relay_url("https://api.kraken.com/0/public/Time") == \
        "https://api.kraken.com/0/public/Time"


def test_relay_wraps_target_with_user_relay(monkeypatch):
    monkeypatch.setenv("P11_MARKET_PROXY_URL", "https://relay.example.invalid/fetch")
    out = venues.relay_url("https://api.kraken.com/0/public/Time?x=1")
    base, _, q = out.partition("?u=")
    assert base == "https://relay.example.invalid/fetch"
    assert urllib.parse.unquote(q) == "https://api.kraken.com/0/public/Time?x=1"


def test_probe_reports_transport_error_not_fake_status(monkeypatch):
    monkeypatch.delenv("P11_MARKET_PROXY_URL", raising=False)
    row = venues.probe_one("bogus", "https://no-such-host.invalid/ping", timeout=2.0)
    assert row["ok"] is False
    assert row["http_status"] in ("000", "timeout")
    assert row["error"]


def test_snapshot_never_blocks_and_has_contract_keys(monkeypatch):
    monkeypatch.delenv("P11_MARKET_PROXY_URL", raising=False)
    venues._CACHE.update(at=0.0, rows={})
    snap = venues.snapshot()           # cold cache: returns immediately
    assert set(snap) >= {"rows", "refreshing", "age_s", "best_live", "relay"}
    assert snap["relay"] is False


def test_hydrate_workflow_is_manual_and_parses():
    yaml = pytest.importorskip("yaml")
    with open(".github/workflows/hydrate_cache.yml") as fh:
        wf = yaml.safe_load(fh)
    on = wf.get(True) or wf.get("on")
    assert set(on) == {"workflow_dispatch"}          # manual only, no schedule
    steps = wf["jobs"]["hydrate"]["steps"]
    text = yaml.safe_dump(steps)
    for needle in ("fetch_binance_mirror.py", "test_audit_whitelist",
                   "wr_noflat", "wr_continuous", "tier_wf", "wr_matrix",
                   "upload-artifact"):
        assert needle in text, needle
