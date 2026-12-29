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
5. Trigger panel: the five tracked assets (BTC/ETH/BNB/SOL/PAXG — PAXG
   restored same day after the user called its removal a prompt mistake),
   live z readings on closed sleeves.

Same-day follow-up brief (items 6-10 of this file):

6. Strict 1:1: NO published TP/SL ratio below 1:1 anywhere
   (levels.freeze/mirror, contracts.build_contract, the residence pass) —
   tests/test_rr_never_below_one.py carries the arithmetic matrix.
7. The brain-recheck ANALYSE stage: 4 brains x 2 rounds over the five
   systems, between hedge and ai_review (9 analyse stages total).
8. Never FLAT: the app ships BUY or SELL, never HOLD/FLAT — a forced
   direction-0 resolves through the measured chain (forward buckets ->
   brain consensus -> trend fade -> last bar) and labels its evidence.
9. Win-rate levers: the forward-bucket P(up) record decides weak/zero
   directions before the coin-flip last bar (see _forward_pick).
10. The blue WORTH-IT box below the signal (test_worth_it_box_*): the
    call always ships; this says whether to ACT on it, with the payoff
    arithmetic and every measured reason.
"""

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


def _pin_rescue_chain(monkeypatch):
    """These tests exercise the rescue_first chain's semantics. BTC|tf1's
    measured per-cell chain is "current" (no impulse tier) — pin the
    chain under test instead of the cell's policy (2026-11-29 matrix)."""
    from app import sidechain
    monkeypatch.setitem(sidechain.CELL_CHAIN, ("BTC", "tf1"), "rescue_first")


def test_impulse_rescue_adopts_the_stronger_measured_side(plain_engine,
                                                          monkeypatch):
    """A weak fused call that contradicts a measured impulse state adopts
    the impulse side and SAYS SO. The impulse is always aimed at the
    opposite of the call's own side first, so the contradiction (and
    therefore the rescue) is deterministic."""
    import app.asset_behavior as ab
    _pin_rescue_chain(monkeypatch)
    monkeypatch.setattr(ab, "temper", _weak_temper)
    monkeypatch.setattr(
        plain_engine.engine, "current_market_regime",
        lambda symbol: {"state": "IMPULSE_BEAR", "confidence": 0.42,
                        "label": "impulse sell", "regime_wants": "SELL"})
    # COHERENCE RULE (2026-11-29): a CLEAR tape now leads the chain —
    # neutralise the fixture's seeded uptrend with a whipsaw tail so the
    # IMPULSE tier is the measured evidence under test here. (On a clear
    # tape the tape-coherence tier leads and the rescue never needs to
    # fire — that is tests/test_tape_regime.py.)
    import random as _rnd
    _st = plain_engine.feed.states["BTC"]
    _rng2 = _rnd.Random(11)
    for _i in range(len(_st.closes) - 400, len(_st.closes)):
        _w = 68000.0 * (1.0 + (0.002 if _i % 2 == 0 else -0.002)) \
            * (1.0 + _rng2.gauss(0, 0.0003))
        _st.closes[_i] = _w
        _st.highs[_i] = _w * 1.0006
        _st.lows[_i] = _w * 0.9994
        _st.opens[_i] = _w
    _st.live_price = _st.closes[-1]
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
    """The AGREEMENT case (kept from the force-the-contradiction era when
    this fixture's regime landed on the score's own side): a weak call and
    a measured IMPULSE pointing the SAME way — nothing to rescue, no
    disclosure noise, the call keeps its own side. The rescue disclosure
    exists only for genuine contradictions (the test above)."""
    import app.asset_behavior as ab
    _pin_rescue_chain(monkeypatch)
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
    _pin_rescue_chain(monkeypatch)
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
    _pin_rescue_chain(monkeypatch)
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
    calm = nature("PAXG", _closes(3000.0, 2.0))     # ultra-calm vs 7 bps ref
    wild = nature("PAXG", _closes(3000.0, 90.0))    # 90 bps vol vs 7 bps ref
    assert calm["measured"] is True and calm["factor"] == 1.0
    assert calm["character"] in ("calm", "typical")
    assert calm["factor_name"] == "paxg_factor"
    assert wild["measured"] is True and wild["factor"] < calm["factor"]
    assert wild["character"] == "wild"
    # bounded damping only — never artificially boosts weak scores >1.0x
    assert 0.85 <= calm["factor"] <= 1.00
    assert 0.85 <= wild["factor"] < 1.00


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
def test_trigger_panel_is_the_tracked_five():
    # 2026-11-29 revision ("you didn't needed to remove paxg that was my
    # mistake"): PAXG is RESTORED — the panel is the five tracked assets.
    assert tuple(TRIGGER_PANEL_ASSETS) == ("BTC", "ETH", "BNB", "SOL", "PAXG")
    # the removed cards stay gone; the two "fix" assets stay in
    for gone in ("ADA", "XRP", "BASKET", "GOLD"):
        assert gone not in TRIGGER_PANEL_ASSETS
    assert "PAXG" in TRIGGER_PANEL_ASSETS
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


# ═══════════════════════════════════════════════════════════════════
# 14. THE BLUE WORTH-IT BOX (user order 2026-11-29: "Add a blue box
#    below buy sell signal telling me is that trade worth it or not
#    ... since it either gives buy or sell signal it can't give hold
#    ... on blue box I need proper reason"). The app never withholds a
#    side; this verdict says whether to ACT on it, and every word of
#    its reason must come from arithmetic or measured records.
# ═══════════════════════════════════════════════════════════════════

def test_worth_it_box_calls_the_trade_and_justifies_it():
    from app.verdict import worth_the_trade

    # a clean call: 2:1 payoff, measured win rate above break-even,
    # voters agree, brains confirmed
    w = worth_the_trade(
        direction=1, confidence=0.4, entry=100.0, tp=102.0, sl=99.0,
        ratio=2.0, p_correct=0.55, p_correct_n=60,
        strength=0.7,
        brain_recheck={"systems": {
            "formulas": {"agreement": 0.75, "disputed": False},
            "emotions": {"agreement": 0.62, "disputed": False}}})
    assert w["worth"] is True
    assert w["label"] == "WORTH IT"
    assert w["breakeven"] is not None and 0.0 < w["breakeven"] < 0.5
    assert any(r["kind"] == "for" for r in w["reasons"])
    assert w["why"]

    # a trade whose calibrated win rate is BELOW break-even is not worth it
    w2 = worth_the_trade(
        direction=-1, confidence=0.2, entry=100.0, tp=101.0, sl=99.0,
        ratio=1.0, p_correct=0.35, p_correct_n=80)
    assert w2["worth"] is False
    assert w2["label"] == "NOT WORTH IT"
    assert any("break-even" in r["text"] for r in w2["reasons"])

    # routing held by a regime disagreement: continuous evidence, never
    # a blocker (2026-12-09 rule — only measured negative EV blocks)
    w3 = worth_the_trade(
        direction=1, confidence=0.3, ratio=2.0,
        regime_conflict={"state": "IMPULSE_BEAR", "regime_conf": 0.2})
    assert w3["worth"] is True
    assert any("HELD" in r["text"] for r in w3["reasons"])
    assert any(r["kind"] == "against" for r in w3["reasons"])

    # the fresh analysis contradicting the sealed window sizes down the
    # fresh side — it does not flip the box to "don't act"
    w4 = worth_the_trade(
        direction=1, confidence=0.3, ratio=2.0,
        locked_call={"direction": -1})
    assert w4["worth"] is True
    assert any(r["kind"] == "against" for r in w4["reasons"])

    # nothing measured yet: the payoff arithmetic carries it, honestly
    w5 = worth_the_trade(direction=1, ratio=2.0)
    assert w5["label"] in ("WORTH IT", "NOT WORTH IT")
    assert w5["why"]
    assert all(isinstance(r["text"], str) and r["text"] for r in w5["reasons"])

    # an AI correction against the call is advisory evidence — it moves
    # the score, it never withholds acting (2026-12-09 rule)
    w6 = worth_the_trade(
        direction=1, ratio=2.0,
        ai={"correction": {"direction": -1, "by": "gemini",
                           "reason": "the impulse is bearish"}})
    assert w6["worth"] is True
    assert any(r["kind"] == "against" for r in w6["reasons"])

    # a whisper under the issue floor: the call ships, the box sizes it
    # down — the floor is a continuous weight, not a veto (2026-12-09)
    w7 = worth_the_trade(direction=1, confidence=0.01, conf_floor=0.15,
                         ratio=2.0)
    assert w7["worth"] is True
    assert any("floor" in r["text"] for r in w7["reasons"])
    assert any(r["kind"] == "against" for r in w7["reasons"])


def test_worth_it_box_never_withholds_the_call():
    """The verdict is an ACTING decision — the signal still ships."""
    from pathlib import Path
    from app.verdict import worth_the_trade
    w = worth_the_trade(direction=0)
    assert w["worth"] is False
    assert "no side" in w["why"]
    # the UI renders the box from this dict on BOTH the hero and the
    # analyse panel
    js = (Path(__file__).resolve().parent.parent
          / "static" / "app.js").read_text()
    assert "worthBoxHtml" in js
    i = js.index("function worthBoxHtml")
    block = js[i:i + 1400]
    assert "WORTH IT" not in block  # label comes from the server, never
    # invented client-side
    assert "worth-why" in block and "worth-reasons" in block
    assert "${worthBox}" in js or "worthBoxHtml(r.worth)" in js
    assert "worthBoxHtml(res.worth)" in js   # hero
    css = (Path(__file__).resolve().parent.parent
           / "static" / "style.css").read_text()
    assert ".worth-box" in css and "worth-yes" in css and "worth-no" in css
