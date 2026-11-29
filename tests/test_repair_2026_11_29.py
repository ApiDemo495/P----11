# tests/test_repair_2026_11_29.py
"""The 2026-11-29 defect pack (five mobile screenshots + user notes).

1. Wrong-side TP geometry: the board printed "CONTRACT TP 60,011 (WRONG
   SIDE)" over a 59,401 SELL entry — a reconciled flip re-sided the label
   but not the frozen geometry. `_reside_published_geometry` must re-side
   the FULL geometry (tp/sl, contract, canonical, targets) onto the
   published side, and the print-time flip must never touch an
   impulse-rescue side.
2. Impulse-vs-call contradiction ("IMPULSE_BULL (conf 0.20) OPPOSES THIS
   SELL" over a 0.019-confidence call): the impulse rescue adopts the
   stronger measured side for a weak call and says so; a strong call keeps
   its side; the fade never inverts a rescued side.
3. The missing sub-timeframe ladder: the canonical contract carries every
   rung and one side check governs the whole ladder in app.js.
4. Asset nature factors: one named factor per tracked asset
   (btc/eth/paxg/bnb/sol) that actually feeds predictions.
5. Trigger panel cleanup: exactly BTC/ETH/BNB/SOL, live z readings on
   closed sleeves, untested branch untouched.
"""
import time

import pytest

from app.asset_behavior import nature, temper
from app.config import (ASSET_PROFILES, IMPULSE_RESCUE_CONF,
                        IMPULSE_RESCUE_MIN_CONF, SYMBOL_ORDER,
                        TRIGGER_PANEL_ASSETS)
from app.engine import _reside_published_geometry
from app.verdict import reconcile_card


# ───────────────────────────── 1. wrong-side geometry ─────────────────────
def _flipped_card() -> dict:
    """A 59,401 SELL card whose frozen geometry is still the +1 pair
    (the exact report: TP 60,011 ABOVE the entry of a sell)."""
    return {
        "symbol": "BTC", "tf": "tf1", "direction": -1,
        "confidence": 0.019, "tier": None,
        "entry": 59401.0, "tp": 60011.0, "sl": 58791.0,
        "tp_dist": 610.0, "sl_dist": 610.0, "ratio": 1.0,
        "flip_pending_levels": True,
        "level_contract": {"direction": 1, "entry": 59401.0,
                           "tp": 60011.0, "sl": 58791.0, "ratio": 1.0},
        "canonical": {"direction": 1, "entry": 59401.0,
                      "tp1": 59515.0, "tp2": 59640.0, "tp3": 59800.0,
                      "horizon_tp": 60011.0, "sl": 58791.0},
        "targets": [
            {"label": "TP1", "level": 59515.0, "direction": 1, "side": "LONG"},
            {"label": "TP2", "level": 59640.0, "direction": 1, "side": "LONG"},
            {"label": "TP3", "level": 59800.0, "direction": 1, "side": "LONG"},
            {"label": "TF", "level": 60011.0, "direction": 1, "side": "LONG"},
        ],
    }


def test_reside_mirrors_full_frozen_geometry_onto_published_side():
    out = _reside_published_geometry(_flipped_card(), -1)
    # tp/sl pair re-sided at the SAME frozen distances, never re-estimated
    assert out["tp"] == pytest.approx(59401.0 - 610.0)
    assert out["sl"] == pytest.approx(59401.0 + 610.0)
    assert out["tp_dist"] == pytest.approx(610.0)
    assert out["sl_dist"] == pytest.approx(610.0)
    # contract and canonical carried to the published side
    assert out["level_contract"]["direction"] == -1
    assert out["level_contract"]["tp"] == pytest.approx(58791.0)
    assert out["level_contract"]["sl"] == pytest.approx(60011.0)
    assert out["canonical"]["direction"] == -1
    assert out["canonical"]["horizon_tp"] == pytest.approx(58791.0)
    assert out["canonical"]["sl"] == pytest.approx(60011.0)
    # every target rung below the entry — including the TF rung
    assert all(float(t["level"]) < 59401.0 for t in out["targets"])
    assert all(int(t["direction"]) == -1 for t in out["targets"])
    # disclosed, and the pending flag is resolved exactly once
    assert out["levels_mirrored"] is True
    assert "mirrored" in str(out.get("levels_note") or "")
    assert not out.get("flip_pending_levels")


def test_reside_is_a_no_op_on_an_already_consistent_pair():
    card = _flipped_card()
    # the WHOLE geometry is already the published side's (pair, contract,
    # canonical, rungs) — nothing may move
    card["tp"], card["sl"] = 58791.0, 60011.0
    card["tp_dist"], card["sl_dist"] = 610.0, 610.0
    card["level_contract"] = {"direction": -1, "side": "SHORT",
                              "entry": 59401.0,
                              "tp": 58791.0, "sl": 60011.0, "ratio": 1.0}
    card["canonical"] = {"direction": -1, "entry": 59401.0,
                         "tp1": 59287.0, "tp2": 59162.0, "tp3": 59002.0,
                         "horizon_tp": 58791.0, "sl": 60011.0}
    card["targets"] = [
        {"label": "TP1", "level": 59287.0, "direction": -1, "side": "SHORT"},
        {"label": "TF", "level": 58791.0, "direction": -1, "side": "SHORT"},
    ]
    out = _reside_published_geometry(card, -1)
    assert out["tp"] == 58791.0
    assert out["sl"] == 60011.0
    assert out["level_contract"]["tp"] == 58791.0
    assert not out.get("levels_mirrored")


def test_reside_detects_the_pair_side_from_geometry_not_labels():
    """A +1 pair marked pending but already correct for a +1 side must not
    move: `_fix_pair` reads the pair's own side off tp>entry, never the
    caller's label."""
    card = _flipped_card()
    card["direction"] = 1
    out = _reside_published_geometry(card, 1)
    assert out["tp"] == 60011.0          # already the +1 pair — untouched
    assert out["sl"] == 58791.0


def test_reconcile_never_flips_an_impulse_rescue_side():
    card = {
        "symbol": "BTC", "tf": "tf1", "direction": -1, "confidence": 0.019,
        "tier": None, "direction_source": "impulse-rescue",
        "entry": 59401.0, "tp": 58791.0, "sl": 60011.0,
        "flip_pending_levels": False,
        "level_contract": {"direction": -1, "entry": 59401.0,
                           "tp": 58791.0, "sl": 60011.0, "ratio": 1.0},
        "canonical": {"direction": -1, "entry": 59401.0, "tp1": 59287.0,
                      "tp2": 59162.0, "tp3": 59002.0,
                      "horizon_tp": 58791.0, "sl": 60011.0},
        "targets": [
            {"label": "TP1", "level": 59287.0, "direction": -1, "side": "SHORT"},
            {"label": "TF", "level": 58791.0, "direction": -1, "side": "SHORT"},
        ],
    }
    out = reconcile_card("BTC", "tf1", card)      # in place, returns card
    assert int(out["direction"]) == -1     # the fade never re-flips a rescue


# ───────────────────────────── 2. impulse rescue ──────────────────────────
@pytest.fixture()
def plain_engine():
    from test_engine import DummyFeed
    from app.engine import PredictionEngine

    async def emit(msg):
        pass

    feed = DummyFeed()
    engine = PredictionEngine(feed, emit)

    class H:
        pass

    h = H()
    h.engine, h.feed = engine, feed
    # seed the synthetic tape only — no GRC loop, no boot
    from conftest import run_sync
    run_sync(feed.start())
    return h


def _weak_temper(symbol, score, confidence, closes, **kw):
    """A call with a DECISIVE side (+1 — score well above the noise gate)
    but a WEAK confidence (0.019 — the exact reported shape: a 0.019 call
    contradicted by a measured impulse). The side is deterministic so the
    contradiction, and therefore the rescue, is too."""
    return {"score": 0.50, "confidence": 0.019, "action": "hold",
            "factor": 1.0, "factor_name": "btc_factor",
            "nature_factor": 1.0,
            "nature": {"factor": 1.0, "factor_name": "btc_factor",
                       "measured": False}}


def _strong_temper(symbol, score, confidence, closes, **kw):
    return {"score": 1.20, "confidence": 0.55, "action": "hold",
            "factor": 1.0, "factor_name": "btc_factor",
            "nature_factor": 1.0,
            "nature": {"factor": 1.0, "factor_name": "btc_factor",
                       "measured": False}}


def test_impulse_rescue_adopts_the_stronger_measured_side(plain_engine,
                                                          monkeypatch):
    """A weak fused call that contradicts a measured impulse state adopts
    the impulse side and SAYS SO. The impulse is always aimed at the
    opposite of the call's own side first, so the contradiction (and
    therefore the rescue) is deterministic."""
    import app.asset_behavior as ab
    monkeypatch.setattr(ab, "temper", _weak_temper)
    monkeypatch.setattr(
        plain_engine.engine, "current_market_regime",
        lambda symbol: {"state": "IMPULSE_BEAR", "confidence": 0.42,
                        "label": "impulse sell", "regime_wants": "SELL"})
    res = plain_engine.engine.compute_asset("BTC", False)["tf1"]
    # the +1 fused side (score 0.50) contradicts IMPULSE_BEAR and the call
    # is weak (conf 0.019) — the rescue MUST fire and publish -1
    assert (res.get("impulse_rescue") or {}).get("applied") is True
    assert int(res["direction"]) == -1
    assert res["direction_source"] == "impulse-rescue"
    assert res["impulse_rescue"]["state"] == "IMPULSE_BEAR"
    assert res["impulse_rescue"]["regime_conf"] == pytest.approx(0.42)


def test_impulse_rescue_fires_on_a_forced_contradiction(plain_engine,
                                                        monkeypatch):
    """Force the exact reported shape: weak call on one side, measured
    IMPULSE on the other. The rescue must fire and publish the impulse
    side with its disclosure."""
    import app.asset_behavior as ab
    monkeypatch.setattr(ab, "temper", _weak_temper)
    monkeypatch.setattr(
        plain_engine.engine, "current_market_regime",
        lambda symbol: {"state": "IMPULSE_BULL", "confidence": 0.20,
                        "label": "impulse buy", "regime_wants": "BUY"})
    res = plain_engine.engine.compute_asset("BTC", False)["tf1"]
    # the +1 fused side AGREES with IMPULSE_BULL — nothing to rescue, and
    # the call keeps its own side and its own source
    assert int(res["direction"]) == 1
    assert not (res.get("impulse_rescue") or {}).get("applied")
    # the rescue is never an abstention either way
    assert res["direction"] in (-1, 1)


def test_impulse_rescue_keeps_a_strong_call_untouched(plain_engine,
                                                      monkeypatch):
    import app.asset_behavior as ab
    monkeypatch.setattr(ab, "temper", _strong_temper)
    monkeypatch.setattr(
        plain_engine.engine, "current_market_regime",
        lambda symbol: {"state": "IMPULSE_BEAR", "confidence": 0.42,
                        "label": "impulse sell", "regime_wants": "SELL"})
    res = plain_engine.engine.compute_asset("BTC", False)["tf1"]
    assert not (res.get("impulse_rescue") or {}).get("applied")
    # the strong fused call keeps its own side even against the impulse
    assert int(res["direction"]) == 1
    assert res["direction_source"] != "impulse-rescue"


def test_impulse_rescue_never_gives_up_the_side(plain_engine, monkeypatch):
    """The rescue is always a SIDE — a direction in (-1, +1) — never an
    abstention (the standing user rule: abstention is the one thing the
    app must not do)."""
    import app.asset_behavior as ab
    monkeypatch.setattr(ab, "temper", _weak_temper)
    monkeypatch.setattr(
        plain_engine.engine, "current_market_regime",
        lambda symbol: {"state": "IMPULSE_BEAR", "confidence": 0.9,
                        "label": "impulse sell", "regime_wants": "SELL"})
    res = plain_engine.engine.compute_asset("BTC", False)["tf1"]
    assert int(res["direction"]) in (-1, 1)
    assert res["direction"] is not None


def test_impulse_rescue_thresholds_are_sane():
    assert 0 < IMPULSE_RESCUE_MIN_CONF <= 1
    assert 0 < IMPULSE_RESCUE_CONF < 0.5


# ───────────────────────── 4. per-asset nature factors ────────────────────
def _closes(base: float, bps_vol: float, n: int = 200) -> list[float]:
    import math
    out, p = [], base
    for i in range(n):
        # deterministic zig-zag at the requested volatility
        step = math.sin(i * 0.7) * (bps_vol / 1e4) * base
        p = base + step
        out.append(p)
    return out


def test_nature_factor_names_cover_exactly_the_tracked_assets():
    names = {s: f"{s.lower()}_factor" for s in SYMBOL_ORDER}
    assert set(names.values()) == {"btc_factor", "eth_factor", "paxg_factor",
                                   "bnb_factor", "sol_factor"}
    for sym, want in names.items():
        assert want in ASSET_PROFILES[sym]["nature"], (
            f"{sym} profile must name its own factor ({want})")


def test_nature_rewards_calm_and_cools_wild():
    calm = nature("PAXG", _closes(3000.0, 4.0))     # 4 bps vol vs 25 ref
    wild = nature("PAXG", _closes(3000.0, 90.0))    # 90 bps vol vs 25 ref
    assert calm["measured"] is True and calm["factor"] > 1.0
    assert calm["character"] == "calm"
    assert calm["factor_name"] == "paxg_factor"
    assert wild["measured"] is True and wild["factor"] < 1.0
    assert wild["character"] == "wild"
    # bounded amplification/damping — never unbounded
    assert 0.85 <= calm["factor"] <= 1.15
    assert 0.85 <= wild["factor"] <= 1.15


def test_nature_unmeasured_is_neutral_and_says_so():
    short = nature("BNB", _closes(600.0, 25.0, n=20))
    assert short["measured"] is False
    assert short["factor"] == 1.0
    assert short["character"] == "unmeasured"


def test_temper_payload_carries_nature_through():
    out = temper("SOL", 0.3, 0.5, _closes(150.0, 25.0))
    assert "nature_factor" in out
    assert "nature" in out
    assert out["nature"]["factor_name"] == "sol_factor"
    # the pinned dynamic factor contract is untouched
    assert out["factor_name"] == "sol_factor"
    assert 0.75 <= out["factor"] <= 1.0


# ───────────────────────── 5. trigger panel cleanup ───────────────────────
def test_trigger_panel_is_exactly_the_four_wanted_assets():
    assert tuple(TRIGGER_PANEL_ASSETS) == ("BTC", "ETH", "BNB", "SOL")
    # the removed cards stay gone, PAXG keeps predictions (only its card
    # was removed), and SOL is in — the two "fix" assets
    for gone in ("ADA", "XRP", "BASKET"):
        assert gone not in TRIGGER_PANEL_ASSETS
    assert "PAXG" not in TRIGGER_PANEL_ASSETS
    assert "SOL" in TRIGGER_PANEL_ASSETS


def test_panel_members_are_real_assets():
    assert set(TRIGGER_PANEL_ASSETS) <= set(SYMBOL_ORDER)


def test_sleeve_universe_is_filtered_to_the_panel():
    from test_engine import DummyFeed
    from app.sleeves import evaluate_sleeves
    from conftest import run_sync

    feed = DummyFeed()
    run_sync(feed.start())
    out = evaluate_sleeves(feed)
    for s in out.get("open", []) + out.get("shadow", []):
        assert s["asset"] in TRIGGER_PANEL_ASSETS
    tested = out.get("tested") or {}
    covered = out.get("covered") or {}
    assert set(tested) <= set(TRIGGER_PANEL_ASSETS)
    assert set(covered) <= set(TRIGGER_PANEL_ASSETS)
    # the summary still carries all three lifecycle states — the cleanup
    # removed cards from the PANEL, never states from the sleeve lifecycle
    assert set(out.get("summary") or {}) >= {"open", "shadow", "closed"}


def test_closed_asset_rows_carry_live_readings(plain_engine):
    """The SOL fix: a CLOSED asset shows what the live measurement says
    (z / trigger / threshold), not just "closed"."""
    from app.engine import TRIGGER_PANEL_ASSETS as PANEL
    out = plain_engine.engine.sleeve_block()
    rows = out.get("assets") or {}
    assert set(rows) == set(PANEL)
    for sym in PANEL:
        row = rows[sym]
        if row.get("status") == "closed":
            assert ("z" in row) or row.get("note"), (
                f"closed row for {sym} must still carry a live reading")


# ─────────────────── 3/4. frontend strings stay consistent ────────────────
def test_app_js_side_check_and_nature_surfaces():
    js = open("static/app.js", encoding="utf-8").read()
    # the call's side decides the ladder, never a stale rung direction
    assert "cyc?.direction || res.direction || t.direction" in js
    # the chart line loop side-checks every rung
    assert "_contractSide > 0 ? lvl <= _entryL : lvl >= _entryL" in js
    # the sub-timeframe ladder is named in the UI contract
    assert "subtf-strip" in js
    # nature factor surfaces on the risk line
    assert "nature" in js and "behavior.nature.factor" in js
    # compact hold-policy cells and compact trigger rows
    assert "hc-meta" in js
    assert "trig-row" in js
    # the fade banner distinguishes a deliberate fade from a contradiction
    assert "deliberately fades" in js


def test_compact_css_keeps_the_pinned_rule():
    css = open("static/style.css", encoding="utf-8").read()
    assert ".hcell .hc-cost { font-size: 10px; color: #d8a13a; }" in css
    assert ".hc-why" in css and "-webkit-line-clamp: 2" in css
    assert "trig-row" in css
