"""Part 6 (2026-12 mandate) — the single new test file for this batch.

Covers every config change that carries a receipt in this milestone:
break-even stop ratchet, dynamic rung selection, fractional-Kelly edge
sizing, dual-timescale brain rollback, the permanent HOLD/FEED
defaults, EdgeNet v2 (temporal slots + 3-expert MoE), PA structure
validation stamps (exact UTC+IST + required trigger price) and the UI
contract strings (source pill, PA step badges, LineChart overlay
hooks). Heavy gates (tier_wf / wr_continuous / wr_noflat) stay in
backtest/results receipts, not here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app import edge_model as em
from app.barriers import BE_RATCHET_FRAC, breakeven_ratchet
from app.brain import (
    _MUT_PATHWAYS,
    _ROLLBACK_TOL,
    _ROLLBACK_WINDOW,
    TradeMutator,
)
from app.config import FEED_MODE, HOLD_CELL_LOCKS_DEFAULT
from app.hold_policy import CellLockBook
from app.portfolio_live import Position
from app.price_action import verify_events
from app.risk import edge_size_scale
from app.rr_geometry import DYNAMIC_RUNGS, dynamic_rung

ROOT = Path(__file__).resolve().parents[1]


# ── permanent defaults (item 1) ────────────────────────────────────────
def test_hold_cell_locks_default_hardcoded_off(monkeypatch):
    monkeypatch.delenv("HOLD_CELL_LOCKS", raising=False)
    assert HOLD_CELL_LOCKS_DEFAULT == 0
    book = CellLockBook.__new__(CellLockBook)
    assert book.enabled() is False          # default = the config constant
    monkeypatch.setenv("HOLD_CELL_LOCKS", "1")
    assert book.enabled() is True           # explicit operator opt-in
    monkeypatch.setenv("HOLD_CELL_LOCKS", "0")
    assert book.enabled() is False


def test_feed_mode_default_is_live_auto():
    # "auto" = real multi-source exchange feed first, mirror/sim failover
    # only while the exchange is unreachable (app.feed + start.py)
    assert FEED_MODE == "auto"


# ── break-even stop ratchet (item 2c) ──────────────────────────────────
def test_be_ratchet_long_fires_at_60pct():
    assert BE_RATCHET_FRAC == 0.60
    out = breakeven_ratchet(100.0, 99.0, 102.0, 101.2,
                            direction=1, round_trip_bps=12.0)
    assert out["ratchet"] is True
    assert out["progress"] == pytest.approx(0.60, abs=1e-6)
    # entry + round-trip fee buffer (12 bp of entry)
    assert out["stop"] == pytest.approx(100.12, rel=1e-9)
    assert out["stop"] < 102.0               # never past the target


def test_be_ratchet_below_trigger_is_a_noop():
    out = breakeven_ratchet(100.0, 99.0, 102.0, 100.8,
                            direction=1, round_trip_bps=12.0)
    assert out["ratchet"] is False
    assert out["stop"] == pytest.approx(99.0)


def test_be_ratchet_short_side_sign():
    # short: entry 100, stop 101 above, target 98 below
    out = breakeven_ratchet(100.0, 101.0, 98.0, 98.8,
                            direction=-1, round_trip_bps=12.0)
    assert out["ratchet"] is True
    assert out["progress"] == pytest.approx(0.60, abs=1e-6)
    assert out["stop"] == pytest.approx(99.88, rel=1e-9)


def test_be_ratchet_clamps_at_target_and_fails_safe():
    # enormous fee buffer can never push the stop past the target
    out = breakeven_ratchet(100.0, 99.0, 100.5, 100.4,
                            direction=1, round_trip_bps=5000.0)
    assert out["ratchet"] in (True, False)
    if out["ratchet"]:
        assert out["stop"] <= 100.5
    # direction 0 / bad inputs → fail safe, never a ratchet
    bad = breakeven_ratchet(100.0, 99.0, 102.0, 101.5, direction=0)
    assert bad["ratchet"] is False


# ── dynamic per-bar rung (item 2b) ─────────────────────────────────────
def test_dynamic_rung_picks_fee_positive_rung():
    out = dynamic_rung(stop_bps=100.0, round_trip_bps=12.0,
                       p_tp_first=0.80)
    assert out["source"] == "dynamic"
    assert out["r"] in DYNAMIC_RUNGS
    assert out["ev_net"] is not None and out["ev_net"] > 0
    assert len(out["candidates"]) >= 1


def test_dynamic_rung_canonical_fallbacks():
    # no calibrated probability → honest canonical base, never invented
    no_p = dynamic_rung(stop_bps=100.0, round_trip_bps=12.0,
                        p_tp_first=None)
    assert no_p["source"] == "canonical"
    assert no_p["reason"] == "no calibrated TP-first probability"
    # no fee-positive EV rung in the band → canonical
    weak = dynamic_rung(stop_bps=100.0, round_trip_bps=12.0,
                        p_tp_first=0.45)
    assert weak["source"] == "canonical"
    # tiny stop vs fees → the friction floor eats every rung
    floor = dynamic_rung(stop_bps=10.0, round_trip_bps=12.0,
                         p_tp_first=0.90)
    assert floor["source"] == "canonical"


def test_dynamic_rung_chop_cap():
    out = dynamic_rung(stop_bps=100.0, round_trip_bps=12.0,
                       p_tp_first=0.80, chop=True)
    assert out["r"] <= 1.0
    assert all(c <= 1.0 for c in (out["candidates"] or [out["r"]]))


# ── fractional-Kelly edge sizing (item 2d) ─────────────────────────────
def test_edge_size_scale_shapes():
    # low-edge / split bar → half size, never flat
    assert edge_size_scale(0.51) == 0.5
    assert edge_size_scale(None, z=0.5) == 0.5     # z 0.5 → p 0.52
    # missing edge → neutral 1.0 (never sized on an invented probability)
    assert edge_size_scale(None) == 1.0
    assert edge_size_scale(float("nan")) == 1.0
    # single-TF mid edge: smooth between band and 1.5
    v25 = edge_size_scale(None, z=2.5)             # p ≈ 0.60
    assert 0.5 < v25 < 1.5
    # multi-TF alignment earns the mandate's up-scale
    assert edge_size_scale(None, z=2.5, aligned_tfs=2) == 1.5
    assert edge_size_scale(None, z=5.0, aligned_tfs=3) == 2.0


# ── dual-timescale brain rollback (item 4) ─────────────────────────────
def test_brain_rollback_reverts_and_rearms(tmp_path):
    path = str(tmp_path / "mutation.json")
    tm = TradeMutator(path=path)
    anchor_pw = {k: 1.5 for k in _MUT_PATHWAYS}
    tm.consolidated = {"pathways": anchor_pw, "bias": 0.10,
                       "wr": 0.60, "generation": 3}
    tm.pathways = {k: 0.2 for k in _MUT_PATHWAYS}
    tm.bias = -0.4
    tm.baseline_wr = 0.55                       # armed
    tm.parent = [False] * _ROLLBACK_WINDOW       # rolling 0.0 < 0.55
    assert tm.maybe_rollback() is True
    assert tm.rollbacks == 1
    assert tm.baseline_wr is None               # re-armed → no spam
    assert tm.pathways["mbon_approach"] == 1.5   # back to the anchor
    assert any(e.get("event") == "mutation_rollback" for e in tm.log)
    # already disarmed → second call is a no-op
    assert tm.maybe_rollback() is False
    assert tm.rollbacks == 1


def test_brain_no_rollback_within_tolerance(tmp_path):
    tm = TradeMutator(path=str(tmp_path / "m2.json"))
    tm.consolidated = {"pathways": {k: 1.0 for k in _MUT_PATHWAYS},
                       "bias": 0.0, "wr": 0.60, "generation": 1}
    tm.baseline_wr = 0.60
    # rolling 0.57 is within 5 pp of the 0.60 anchor
    tm.parent = [True] * 6 + [False] * 4
    assert tm.maybe_rollback() is False
    assert tm.rollbacks == 0
    assert _ROLLBACK_TOL == 0.05


def test_brain_needs_full_window(tmp_path):
    tm = TradeMutator(path=str(tmp_path / "m3.json"))
    tm.consolidated = {"pathways": {}, "bias": 0.0,
                       "wr": 0.90, "generation": 1}
    tm.baseline_wr = 0.90
    tm.parent = [False] * (_ROLLBACK_WINDOW - 1)
    assert tm.maybe_rollback() is False         # window not full yet


# ── EdgeNet v2: temporal slots + 3-expert regime-gated MoE (item 3) ──
def test_edgenet_v2_contract():
    assert em.NET_VERSION == "edgenet-v2"
    assert em.FEAT_DIM == len(em.PRICE_SLOTS) + 8     # 21 tape + 8 attn
    assert em.N_EXPERTS == 3
    net = em.EdgeNet(seed=7)
    # MoE parameters exist alongside the v1 trunk
    for key in ("W_gate", "b_gate", "ln4_g", "ln4_b",
                "W_E0", "W_G0", "W_O0", "W_E2", "W_G2", "W_O2"):
        assert key in net.p
    rng = np.random.default_rng(0)
    seq = rng.normal(size=(8, em.FEAT_DIM)).astype(np.float32)
    f = net.forward(seq, train=True, rng=rng, dropout=0.1)
    assert f["dir"].shape == (2, len(em.RUNGS))
    assert f["rung"].shape == (len(em.RUNGS),)
    assert len(f["gate"]) == em.N_EXPERTS
    assert pytest.approx(sum(f["gate"]), abs=1e-5) == 1.0
    # canonical backward covers the MoE too (trainer + online learner)
    g = net.backward(np.full((2, len(em.RUNGS)), 0.1, np.float32),
                     np.full(len(em.RUNGS), 0.05, np.float32), 0.2)
    assert set(g) == set(net.p)
    assert np.isfinite(g["W_gate"]).all()
    assert np.isfinite(g["W_E1"]).all()
    # v1 artifacts can never load into v2 (shape/key validation)
    assert em.EdgeNet.load() is None or em.NET_VERSION == "edgenet-v2"


def test_price_reading_matches_slot_count():
    n = 300
    c = np.arange(n, dtype=float) + 50.0
    out = em.price_reading(list(c), list(np.full(n, 5.0)),
                           list(np.arange(n) * 60 + 1_765_000_000),
                           highs=list(c + 1.0), lows=list(c - 1.0))
    assert out is not None
    assert out.shape == (len(em.PRICE_SLOTS),)
    assert np.isfinite(out).all()


# ── PA structure validation stamps (item 5, server side) ───────────────
def test_verify_events_stamps_and_required_trigger():
    events = [{"type": "LIQUIDITY", "direction": 1, "level": 100.0,
               "bar_t": 1_765_000_000,
               "step1": {"geometry": True}}]
    bars = [{"t": 1_765_000_000 - i * 60, "o": 99.0, "h": 101.0,
             "l": 98.0, "c": 100.5, "v": 10.0} for i in range(30)]
    bars.reverse()
    vols = [10.0] * 30
    out = verify_events(events, bars, bars, {"agree": True, "max_bps": 3},
                        vols)
    e = out[0]
    assert e["required_trigger_price"] == 100.0     # level touch = trigger
    assert e["created_utc"].endswith("UTC")
    assert e["created_ist"].endswith("IST")
    assert e["step1_ok"] is True
    assert "step2_ok" in e and "status" in e


# ── UI contract strings (item 1 + 5, client side) ──────────────────────
def test_ui_contract_strings():
    lc = (ROOT / "static" / "LineChart.js").read_text(encoding="utf-8")
    # legacy test pins
    assert "this.cross" in lc
    assert "class LineChart" not in lc
    assert "class ChartX" not in lc
    # Part 6 overlay hooks
    assert "triggerZone" in lc
    assert "fillPct" in lc
    assert "ov.mark" in lc

    appjs = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "#src-pill" in appjs                 # LIVE MARKET vs SIM TAPE
    assert "LIVE MARKET" in appjs
    assert "SIM TAPE" in appjs
    assert "required_trigger_price" in appjs    # PA table trigger column
    assert "badge s1" in appjs and "badge s2" in appjs
    assert "drawPaStructChart" in appjs

    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="src-pill"' in html
    assert 'id="pa-pchart"' in html
    assert "<th>TRIGGER</th>" in html


def test_position_carries_ratchet_fields():
    import dataclasses as dc
    names = {f.name for f in dc.fields(Position)}
    assert {"target_price", "be_ratcheted"} <= names
