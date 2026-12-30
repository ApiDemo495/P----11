"""Regression tests for Phase 1 P0/P1/P2 audit fixes & zero-weighted compute skips."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np

from app.advanced import MODULE_WEIGHTS, advanced_block, pairs_vote
from app.agent_committee import AgentCommittee, contrarian_vote, lead_lag_vote
from app.asset_behavior import nature
from app.bgn import BgnSynchronizer
from app.book import DepthBook
from app.alpha_lab import Bars, _cascade_trades, build_features, evaluate_deep, evaluate_symbol, load_csv


def _make_bars(n: int = 900, seed: int = 7, ms_ts: bool = False) -> Bars:
    rng = random.Random(seed)
    base_t = 1_700_000_000
    t, o, h, l, c, v, tb, qv, tr = [], [], [], [], [], [], [], [], []
    px = 100.0
    for i in range(n):
        ret = rng.gauss(0.0, 0.004)
        o_i = px
        c_i = max(1.0, px * (1.0 + ret))
        h_i = max(o_i, c_i) * (1.0 + abs(rng.gauss(0.0, 0.002)))
        l_i = min(o_i, c_i) * (1.0 - abs(rng.gauss(0.0, 0.002)))
        v_i = 100.0 + abs(rng.gauss(0.0, 25.0))
        t_i = (base_t + i * 3600) * (1000 if ms_ts else 1)
        t.append(t_i)
        o.append(o_i); h.append(h_i); l.append(l_i); c.append(c_i)
        v.append(v_i); tb.append(v_i * 0.52); qv.append(v_i * c_i); tr.append(50.0 + (i % 10))
        px = c_i
    return Bars(
        np.asarray(t, float), np.asarray(o, float), np.asarray(h, float),
        np.asarray(l, float), np.asarray(c, float), np.asarray(v, float),
        np.asarray(tb, float), np.asarray(qv, float), np.asarray(tr, float),
    )


def test_lead_lag_btc_crash_is_bearish_and_flat_is_neutral():
    # Both BTC and peers crashing must yield a bearish vote (never +1.0)
    btc_crash = [1000.0, 995.0, 990.0, 985.0, 980.0, 970.0, 960.0]
    peers_crash = [[-0.01, -0.01]] * 7
    v_crash = lead_lag_vote({"closes": btc_crash, "peer_returns": peers_crash}, symbol="BTC")
    assert v_crash.direction < 0.0, v_crash
    # Both flat must yield 0.0 (never +0.3)
    v_flat = lead_lag_vote({"closes": [100.0] * 7, "peer_returns": [[0.0, 0.0]] * 7}, symbol="BTC")
    assert v_flat.direction == 0.0, v_flat


def test_contrarian_falsy_zero_is_not_turned_into_neutral():
    # Literal 0.0 reading on channel 18 (chasing) means extreme non-chasing (contrarian +1.0), not 0.5
    out_zero = contrarian_vote({"emotions": {18: 0.0}})
    out_mid = contrarian_vote({"emotions": {18: 0.5}})
    assert out_zero.direction != out_mid.direction
    assert out_zero.direction > 0.0


def test_agent_committee_single_voter_not_fake_unanimity():
    cm = AgentCommittee()
    # Only contrarian fires (flow/lead_lag abstain, governor direction=0.0)
    res = cm.vote(market={}, emotion={"emotions": {18: 0.0}}, regime=None,
                  metacog_status="SHADOW", symbol="BTC")
    active = [v for v in res.votes if abs(v.direction) > 1e-9]
    assert len(active) == 1
    assert res.agreement < 1.0


def test_depth_book_unified_clock_per_symbol_snap_and_view_bps():
    bk = DepthBook()
    for i in range(5):
        tms = 1_700_000_000_000 + i * 200
        bk.on_aggtrade("BTC", tms, 2.0, False)
        bk.on_depth("BTC", [[99.9, 10.0], [99.8, 5.0]], [[100.1, 10.0], [100.2, 5.0]], tms)
    bk.on_depth("ETH", [[1999.0, 1.0]], [[2001.0, 1.0]], 1_700_000_000_800)
    assert bk._snap_count["BTC"] == 5
    assert bk._snap_count["ETH"] == 1
    vw = bk.view("BTC")["latest"]
    assert vw["wall_bid"] is not None and vw["wall_bid"].get("bps") == 10.0
    assert vw["wall_ask"] is not None and vw["wall_ask"].get("bps") == 10.0


def test_bgn_outlier_resists_single_tf_spike():
    from app.history import HistoryStore
    tfs = ("tf1", "tf2", "tf3", "tf4", "tf5")
    mat = {a: {b: (1.0 if a == b else 0.7) for b in tfs} for a in tfs}
    vals = {"tf1": 0.9, "tf2": 0.0, "tf3": 0.0, "tf4": 0.0, "tf5": 0.0}
    adj = BgnSynchronizer.adjust(mat, vals)
    # Single spike among silent TFs must not get boosted above raw 0.9
    assert adj["tf1"] <= 0.9 + 1e-9
    # Strong consensus across >=60% TFs gets amplified over the unmodulated smoothed mean (~0.52)
    vals_cons = {"tf1": 0.8, "tf2": 0.7, "tf3": 0.6, "tf4": 0.5, "tf5": -0.1}
    adj_cons = BgnSynchronizer.adjust(mat, vals_cons)
    assert adj_cons["tf1"] > 0.55
    hs = HistoryStore()
    bgn = BgnSynchronizer(hs)
    # Below min_pts=10 returns neutral unmeasured sentinel (0.5) and increments unmeasured
    coh = bgn._coherence("BTC", "tf1", "tf2")
    assert coh in (None, 0.5, 1.0)
    assert bgn.unmeasured >= 1


def test_asset_behavior_has_no_dead_calm_boost_branch():
    res = nature("BTC", [100.0 + 0.01 * i for i in range(60)])
    assert res["factor"] <= 1.0001
    assert res.get("label") != "calm"


def test_alpha_lab_csv_preserves_alignment(tmp_path):
    csv_file = tmp_path / "test.csv"
    csv_file.write_text(
        "t,o,h,l,c,v,taker_buy_v,quote_v,trades\n"
        "1000,100,101,99,100.5,10,5,1005,4\n"
        "2000,100.5,102,100,101,20,,2020,6\n"
        "3000,101,103,100.5,102,30,15,3060,8\n",
        encoding="utf-8",
    )
    bars = load_csv(str(csv_file))
    assert len(bars) == 3
    assert math.isnan(bars.taker_buy_v[1])
    assert bars.taker_buy_v[2] == 15.0


def test_alpha_lab_ms_timestamps_and_eval_contracts():
    bars = _make_bars(800, seed=19, ms_ts=True)
    X, idx, _ = build_features(bars)
    assert X.shape[0] == len(idx) and X.shape[1] == 13
    assert np.all(np.isfinite(X))
    ev = evaluate_symbol(bars, horizon=12, friction_bps=10.0)
    assert ev["n"] > 0 and "before_hi" in ev and "after_gated" in ev
    ed = evaluate_deep(bars, horizon=12, friction_bps=10.0, folds=3)
    assert ed["n"] > 0 and "calib" in ed and 0.0 <= ed["calib"]["p_net_brier"] <= 1.0


def test_alpha_lab_cascade_non_overlap_and_costs():
    bars = _make_bars(200, seed=3)
    evs = [{"i": 40, "side": 1}, {"i": 42, "side": 1}, {"i": 45, "side": -1}]
    t0 = _cascade_trades(bars, evs, (5, 3.0, 2.0, 2.0, 30), fees_bps=0.0, slip_bps=0.0, funding_bps_per_8h=0.0)
    t1 = _cascade_trades(bars, evs, (5, 3.0, 2.0, 2.0, 30), fees_bps=10.0, slip_bps=2.0, funding_bps_per_8h=1.0)
    # Non-overlap prevents entering i=42 while trade entered at i=41 is open
    assert len(t0) <= 2
    assert t1[0]["net"] < t0[0]["net"]


def test_advanced_block_skips_zero_weighted_and_rqa_by_default():
    P = [100.0 * (1.0005 ** i) for i in range(250)]
    ctx = SimpleNamespace(P=P, V=[10.0] * len(P), W=22, p=P[-1])
    out = advanced_block("BTCUSDT", "tf1", ctx, full_closes=P, minutes=22)
    for mod, w in MODULE_WEIGHTS.items():
        if w == 0.0:
            assert out["modules"][mod].get("skipped") is True, (mod, out["modules"][mod])
    assert out["rqa"].get("skipped") is True
    assert out["soft_gate_modules"] == ["ou_hurst"]
    assert pairs_vote("PAXG", P, {"BTC": P, "ETH": P})["vote"] == 0.0
