"""Regression tests for all Phase-1 code/math audit fixes."""
from __future__ import annotations

import time

import numpy as np

from app.advanced import jumps_vote, kalman_vote, pairs_vote
from app.alpha_lab import Bars, evaluate_symbol, triple_barrier
from app.auditor import FormulaAuditor
from app.barriers import breakeven_ratchet
from app.book import DepthBook
from app.cci import CCIEngine
from app.cell_registry import cell_params
from app.chartlink import link_report
from app.cognition import _assumptions, _working_memory
from app.data_lake import parse_funding_csv
from app.emotion_v2 import compute_emotion_v2
from app.hedgefund import compute_hedgefund_suite
from app.news import sentiment_score


def test_alpha_lab_short_barrier_direction_and_ambiguous_sl_first():
    # Bar 1 touches BOTH +2% high and -2% low -> SL-first MUST lose for BOTH sides
    t = np.arange(5, dtype=float)
    o = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    h = np.array([100.0, 102.0, 100.5, 100.5, 100.5])
    l = np.array([100.0, 98.0, 99.5, 99.5, 99.5])
    c = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    v = np.ones(5)
    b = Bars(t=t, o=o, h=h, l=l, c=c, v=v)
    tb_long = triple_barrier(b, 0, 3, 0.01, 0.01, direction=1)
    tb_short = triple_barrier(b, 0, 3, 0.01, 0.01, direction=-1)
    assert tb_long["label"] == -1 and tb_long["ret"] < 0
    assert tb_short["label"] == -1 and tb_short["ret"] < 0


def test_alpha_lab_evaluate_symbol_runs_without_direction_bug():
    rng = np.random.default_rng(7)
    n = 2500
    rets = rng.normal(0.0, 0.002, n)
    c = 100.0 * np.exp(np.cumsum(rets))
    o = np.roll(c, 1); o[0] = c[0]
    h = np.maximum(o, c) * (1.0 + rng.uniform(0.0, 0.001, n))
    l = np.minimum(o, c) * (1.0 - rng.uniform(0.0, 0.001, n))
    b = Bars(t=np.arange(n, dtype=float) * 60.0, o=o, h=h, l=l, c=c, v=np.full(n, 100.0))
    res = evaluate_symbol(b, horizon=4, friction_bps=12.0)
    assert res.get("n", 0) > 0
    assert np.isfinite(res["after"]["ev_bp"])


def test_breakeven_ratchet_refuses_stop_past_price_when_fees_exceed_target():
    # Entry 100, target 100.10 (+10 bp), current price 100.08 (+8 bp), RT fee 20 bp -> be_stop 100.20 > px!
    rl = breakeven_ratchet(100.0, 99.0, 100.10, 100.08, direction=1, round_trip_bps=20.0)
    assert rl["ratchet"] is False
    assert rl["stop"] == 99.0
    # Short mirror: entry 100, target 99.90, px 99.92, RT fee 20 bp -> be_stop 99.80 < px!
    rs = breakeven_ratchet(100.0, 101.0, 99.90, 99.92, direction=-1, round_trip_bps=20.0)
    assert rs["ratchet"] is False
    assert rs["stop"] == 101.0


def test_depthbook_does_not_double_count_consumed_aggtrade():
    bk = DepthBook()
    bids = [(100.0, 10.0), (99.0, 10.0)]
    asks = [(101.0, 10.0), (102.0, 10.0)]
    bk.on_depth("BTC", bids, asks, 1000)
    bk.on_aggtrade("BTC", qty=5.0, seller_aggressor=True, t_ms=1050)
    # First snapshot consumes the 5.0 trade
    bk.on_depth("BTC", [(100.0, 5.0), (99.0, 10.0)], asks, 1100)
    assert len(bk._agg.get("BTC") or ()) == 0
    # Second snapshot 100ms later must NOT re-insert the consumed trade
    bk.on_depth("BTC", [(100.0, 5.0), (99.0, 10.0)], asks, 1200)
    assert len(bk._agg.get("BTC") or ()) == 0


def test_cci_prev_price_keyed_per_tf():
    c = CCIEngine()
    c.store_signals("BTC", "tf1", {5: 1.0})
    c.store_signals("BTC", "tf2", {5: 1.0})
    c.store_price("BTC", 100.0, tf="tf1")
    c.store_price("BTC", 100.0, tf="tf2")
    w2_before = c.get_weights("BTC", "tf2")[5]
    # tf1 updates price to 105; tf2 MUST still see its own prev_price=100.0
    c.update_weights("BTC", "tf1", 105.0, eta=0.05)
    c.store_price("BTC", 105.0, tf="tf1")
    c.update_weights("BTC", "tf2", 105.0, eta=0.05)
    assert c.get_weights("BTC", "tf2")[5] > w2_before


def test_parse_funding_csv_handles_3col_binance_vision_header():
    txt = (
        "calc_time,funding_interval_hours,last_funding_rate\n"
        "1790812800001,8,0.00007981\n"
        "1790841600005,8,-0.00004568\n"
    )
    rows = parse_funding_csv(txt)
    assert len(rows) == 2
    assert abs(rows[0][1] - 0.00007981) < 1e-10
    assert abs(rows[1][1] + 0.00004568) < 1e-10
    # Headerless fallback
    rows_nh = parse_funding_csv("1790812800001,8,0.00005000\n")
    assert len(rows_nh) == 1 and abs(rows_nh[0][1] - 0.00005) < 1e-10


def test_futures_ls_baseline_prevents_artificial_saturation():
    n = 120
    c = [50000.0 + i * 2.0 for i in range(n)]
    o = [x - 1.0 for x in c]
    h = [x + 3.0 for x in c]
    l = [x - 3.0 for x in c]
    v = [100.0] * n
    fut = {"funding_rate": 0.00005, "oi_usd": 5e9, "long_short": 2.4, "ls_baseline": 2.35, "oi_change_pct": 0.5}
    ev = compute_emotion_v2(symbol="BTC", tf="tf1", opens=o, highs=h, lows=l, closes=c, volumes=v, futures_metrics=fut)
    ef_map = {f["id"]: f["value"] for f in ev["formulas"]}
    assert abs(ef_map["EF12"]) < 0.25
    assert abs(ef_map["EF13"]) < 0.25
    hf = compute_hedgefund_suite(symbol="BTC", opens=o, highs=h, lows=l, closes=c, volumes=v, futures_metrics=fut)
    hf_map = {f["id"]: f["value"] for f in hf["formulas"]}
    # HF-T3C was upgraded in the 6y audit to an extreme-only (>35% APR) Funding
    # Crowding Guard: on uncrowded tape it emits mild trend-aligned drift (<= 0.5),
    # never saturated fade; EF12/EF13/HF-T4C check the L/S baseline directly.
    assert abs(hf_map["HF-T3C"]) <= 0.5
    assert abs(hf_map["HF-T4C"]) < 0.25


def test_news_benign_phrase_protection():
    assert sentiment_score("Bitcoin upgrades to quantum-resistant wallet standard") >= 0.0
    assert sentiment_score("Exchange announces zero exit fees for withdrawals") >= 0.0
    assert sentiment_score("No security breach occurred after audit") >= 0.0
    assert sentiment_score("Coinbase suffers $85 million exploit in breach") < -0.3


def test_advanced_kalman_jumps_pairs_sanity():
    p = [100.0 * (1.0 + 0.001 * np.sin(i / 5.0)) for i in range(100)]
    kv = kalman_vote(p, horizon=4)
    assert np.isfinite(kv["vote"])
    jv = jumps_vote(p)
    assert np.isfinite(jv["jump_share"])
    # Inject a non-positive point in peer series and verify pairs stays aligned/finite
    peer = list(p)
    peer[30] = -1.0
    pv = pairs_vote("BTC", p, {"ETH": peer})
    assert np.isfinite(pv["vote"])


def test_cognition_empty_news_and_unmeasured_correlation():
    wm = _working_memory({"news": {"live_items": 0, "items": []}, "physics": {}, "emotions": {}}, {"_tf": "tf1"})
    wh_srcs = {x["source"] for x in wm["withheld"]}
    assert "news" in wh_srcs and "physics" in wh_srcs and "emotion" in wh_srcs
    assump = _assumptions({}, {}, {})
    corr_a = [a for a in assump if "secretly the same source" in str(a)][0]
    assert corr_a["holds"] is None


def test_cell_registry_sizes_and_auditor_cooldown_scoping():
    cell = cell_params("BTC", "tf1")
    assert len(cell.formula_weight_init) == 44
    assert len(cell.emotion_weight_init) == 30
    aud = FormulaAuditor()
    aud._ping_at = time.time()
    aud._available = False
    assert aud._enqueue("BTC", "tf1", "F1", "exc", [0.0], "err") is True
    assert aud._enqueue("ETH", "tf1", "F1", "exc", [0.0], "err") is True
    assert aud._enqueue("BTC", "tf1", "F1", "exc", [0.0], "err") is False


def test_chartlink_archive_fallback_detects_foreign_bars():
    class _St:
        times = [100, 160, 220]
        opens = highs = lows = closes = [100.0, 100.0, 100.0]
        sources = ["archive", "binance", "archive"]
        live_price = 100.0
        def indices_for_family(self, fam):
            return []
    class _Feed:
        mode = "archive"
        def state(self, sym):
            return _St()
        def stats(self):
            return {}
    rep = link_report(_Feed(), "BTC", now=220.0)
    assert rep["foreign_bars"] == 1
