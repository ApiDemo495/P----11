"""Live Alternative.me F&G layer (user order 2026-12).

Pins: the published index (all six components) reaches the composite
when the network/cache answers — ``partial`` flips False, coverage 1.0,
the cognition assumption "the Fear & Greed composite is fully measured"
goes from DOES NOT HOLD to holds; an unreachable endpoint with no cache
is an honest failure (partial stays), never a fabricated 100 %; the
default HTTP seam opens no socket under pytest.
"""
from __future__ import annotations

import pytest

import app.emotion as emo


@pytest.fixture(autouse=True)
def _reset_fg_state(tmp_path, monkeypatch):
    monkeypatch.setattr(emo, "FG_CACHE_PATH", str(tmp_path / "fng.json"))
    emo._fg_memo.update(at=0.0, payload=None)
    emo._fg_fail_at = 0.0
    yield
    emo._fg_memo.update(at=0.0, payload=None)
    emo._fg_fail_at = 0.0


def _fng_ok(url: str, timeout: float = 4.0) -> dict:
    if "global" in url:
        return {"data": [{"market_cap_percentage": {"BTC": "54.2"}}]}
    return {"data": [{"value": "71", "value_classification": "Greed",
                      "timestamp": "1790000000"}]}


def test_live_index_is_fully_measured_and_holds():
    monkey_calls = []

    def spy(url, timeout=4.0):
        monkey_calls.append(url)
        return _fng_ok(url, timeout)

    emo._fg_http_get = spy
    try:
        live = emo.fetch_live_fg(now=1_000_000.0)
        assert live["ok"] and live["index"] == 71.0
        assert live["label"] == "Greed" and live["source"] == "live"
        assert live["dominance"] == 54.2
        fg = emo.fear_greed_index(vol_stress=0.3, momentum=0.6, live=live)
        assert fg["partial"] is False
        assert fg["coverage"] == 1.0 and fg["measured_weight"] == 1.0
        assert fg["index"] == 71.0 and fg["unmeasured"] == {}
        # cognition assumption "fully measured" holds on this dict
        assert not bool(fg.get("partial"))
        # local proxies still visible beside the published number
        assert "volatility" in fg["components"]
        # memo: a second fetch inside the TTL does not re-hit the network
        again = emo.fetch_live_fg(now=1_000_100.0)
        assert again["index"] == 71.0
        assert len(monkey_calls) == 2          # fng + global, once only
    finally:
        emo._fg_http_get = _default_get_backup


_default_get_backup = emo._fg_http_get


def test_offline_without_cache_is_an_honest_partial():
    def dead(url, timeout=4.0):
        raise OSError("network down")

    emo._fg_http_get = dead
    try:
        live = emo.fetch_live_fg(now=2_000_000.0)
        assert live["ok"] is False and "unreachable" in live["reason"]
        fg = emo.fear_greed_index(vol_stress=0.3, momentum=0.6, live=live)
        assert fg["partial"] is True and fg["coverage"] < 1.0
        # default (no live at all) is the unchanged honest partial
        fg2 = emo.fear_greed_index(vol_stress=0.3, momentum=0.6)
        assert fg2["partial"] is True
        assert fg2["coverage"] == pytest.approx(0.5)
    finally:
        emo._fg_http_get = _default_get_backup


def test_cache_is_served_when_the_network_is_down():
    import json
    import pathlib
    p = pathlib.Path(emo.FG_CACHE_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"ok": True, "index": 33.0, "label": "Fear",
                             "dominance": None, "as_of": 1_700_000_000.0,
                             "source": "live"}))
    emo._fg_memo.update(at=0.0, payload=None)
    emo._fg_fail_at = 0.0

    def dead(url, timeout=4.0):
        raise OSError("network down")

    emo._fg_http_get = dead
    try:
        live = emo.fetch_live_fg(now=3_000_000.0)
        assert live["ok"] and live["index"] == 33.0
        assert live["source"] == "cache"
        fg = emo.fear_greed_index(vol_stress=0.9, momentum=0.1, live=live)
        assert fg["partial"] is False and fg["index"] == 33.0
    finally:
        emo._fg_http_get = _default_get_backup


def test_default_transport_never_opens_a_socket_under_pytest():
    # PYTEST_CURRENT_TEST is set by the runner: the seam itself must
    # refuse the network so the suite stays deterministic/offline.
    out = emo._fg_http_get(emo.FG_LIVE_URL)
    assert isinstance(out, dict) and out.get("error") == "offline-under-pytest"


def test_failure_memo_prevents_hammering_a_dead_endpoint():
    calls = []

    def dead(url, timeout=4.0):
        calls.append(url)
        raise OSError("down")

    emo._fg_http_get = dead
    try:
        a = emo.fetch_live_fg(now=4_000_000.0)
        b = emo.fetch_live_fg(now=4_000_010.0)   # inside FAIL_TTL
        assert a["ok"] is False and b["ok"] is False
        assert len(calls) == 1                   # second call was memoised
    finally:
        emo._fg_http_get = _default_get_backup
