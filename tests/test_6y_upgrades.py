"""Regression tests for 6-year upgrades: Malaysian SNR, OrderFlow/Footprint,
Bookmap heatmap, Turtle dual-sleeve TP1-TP4 ladder, Physics 6y weights,
Hedge Fund TF2/TF3C replacements, Emotion V2 real taker flow, and F24 O(N)."""
from __future__ import annotations

import time

from app import (
    config,
    emotion_v2,
    hedgefund,
    malaysian_snr,
    orderflow_engine,
    paper_book,
    physics_blocks,
    trigger_engine,
)
from app.formulas.f24_fbps import fractal_boundary_levels
from app.models import FormulaContext


def test_config_formula_counts_match_reality() -> None:
    assert config.N_FORMULAS == 44
    assert config.N_FORMULAS_ACTIVE == 39


def test_malaysian_snr_detects_a_and_v_zones_and_y_zhe_gating() -> None:
    # Build synthetic rally -> drop (A-shape peak) -> rally back to mid-air
    o, h, l, c = [], [], [], []
    px = 100.0
    for i in range(40):
        move = 1.5 if i < 12 else (-1.8 if i < 24 else 1.2)
        op = px
        cl = px + move
        hi = max(op, cl) + 0.3
        lo = min(op, cl) - 0.3
        o.append(op); h.append(hi); l.append(lo); c.append(cl)
        px = cl
    res = malaysian_snr.detect_malaysian_snr(o, h, l, c, orderflow_bias=0.8)
    assert res["ok"] is True
    assert len(res["zones"]) >= 1
    # Mid-air order flow MUST score 0.0 (y_zhe_ rule)
    assert malaysian_snr.score_level_confluence(999.0, res["zones"], atr=2.0, orderflow_bias=1.0) == 0.0


def test_orderflow_footprint_and_heatmap_ring() -> None:
    trades = [
        (1000, 100.0, 2.5, False),
        (1001, 100.0, 0.5, True),
        (1002, 100.1, 3.0, True),
        (1003, 100.2, 4.0, False),
    ]
    fp = orderflow_engine.compute_footprint(trades, cur_price=100.1, n_levels=12)
    assert fp["ok"] is True
    assert fp["bid_total"] == 3.5
    assert fp["ask_total"] == 6.5
    assert fp["delta"] == 3.0
    assert fp["poc_price"] is not None

    orderflow_engine.record_depth_snapshot("TESTCOIN", [[99.9, 10.0], [99.8, 5.0]], [[100.1, 8.0], [100.2, 4.0]], src="test", ts_s=100.0)
    assert len(orderflow_engine._HEATMAP_RING.get("TESTCOIN", ())) >= 1
    orderflow_engine._HEATMAP_RING.pop("TESTCOIN", None)


def test_physics_6y_weights_keep_only_verified_winners() -> None:
    art = physics_blocks.load_artifact()
    w = art["weights"]
    assert w["thermo"] > 0.0
    assert w["potential"] > 0.0
    assert w["elasticity"] == 0.0
    assert w["spectral"] == 0.0
    assert w["kinematics"] == 0.0
    assert w["statmech_ou"] == 0.0


def test_hedgefund_and_emotion_v2_accept_real_taker_buy_vols() -> None:
    n = 120
    o = [100.0 + i * 0.2 for i in range(n)]
    c = [x + 0.15 for x in o]
    h = [x + 0.4 for x in c]
    l = [x - 0.4 for x in o]
    v = [10.0] * n
    tb = [8.0] * n  # 80% aggressive buy flow
    hf = hedgefund.compute_hedgefund_suite(
        symbol="BTC", opens=o, highs=h, lows=l, closes=c, volumes=v,
        taker_buy_vols=tb, futures_metrics={"funding_rate": 0.0001, "long_short": 1.1},
    )
    assert hf["ok"] is True and hf["formula_count"] == 15
    by_id = {f["id"]: f for f in hf["formulas"]}
    assert by_id["HF-T2A"]["name"] == "Turtle Donchian Trend Pos"
    assert by_id["HF-T2B"]["name"] == "Vol-Adjusted TSMOM Trend"
    assert "real taker_buy" in by_id["HF-T2C"]["desc"]
    assert by_id["HF-T3B"]["value"] > 0.5

    em = emotion_v2.compute_emotion_v2(
        symbol="BTC", tf="tf5", opens=o, highs=h, lows=l, closes=c, volumes=v, taker_buy_vols=tb,
    )
    e_map = {f["id"]: f for f in em["formulas"]}
    assert "real taker_buy" in e_map["EF20"]["detail"]
    assert e_map["EF21"]["value"] > 0.5
    assert e_map["EF30"]["value"] > 0.5  # upside skew positive in steady rally


def test_paper_book_tp1_tp4_persistence(tmp_path) -> None:
    pb = paper_book.LocalPaperBook(path=str(tmp_path / "tp.db"), initial_equity=10.0)
    t0 = time.time()
    tr = pb.arm_trigger(
        symbol="BTC", action="BUY_STOP", side="BUY", order_type="STOP",
        trigger_price=50_000.0, invalidation_price=48_000.0,
        sl=49_000.0, tp=56_000.0,
        tp1=51_000.0, tp2=52_000.0, tp3=53_500.0, tp4=56_000.0,
        expiry_hours=24.0, now_ts=t0,
    )
    assert tr["ok"] is True and tr["tp1"] == 51_000.0 and tr["tp4"] == 56_000.0
    evs = pb.process_triggers({"BTC": 50_010.0}, now_ts=t0 + 60.0)
    assert evs and evs[0]["event"] == "filled"
    pos = pb.status()["open"][0]
    assert pos["tp1"] == 51_000.0 and pos["tp2"] == 52_000.0 and pos["tp3"] == 53_500.0 and pos["tp4"] == 56_000.0
    pb.close()


def test_trigger_engine_6y_turtle_snapshot() -> None:
    snap = trigger_engine.trigger_snapshot(equity_usdt=10.0)
    assert snap["ok"] is True
    assert "TURTLE" in snap["strategy"]
    assert len(snap["triggers"]) == 5


def test_f24_fbps_fast_on_4320_bars() -> None:
    p = [100.0 + (i % 37) * 0.2 + i * 0.005 for i in range(4320)]
    ctx = FormulaContext(symbol="BTC", tf="tf5", W=4319, P=p, V=[1.0] * len(p), T=list(range(len(p))), hist=None)
    t0 = time.perf_counter()
    below, above = fractal_boundary_levels(ctx)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"f24_fbps took {elapsed:.2f}s (expected <1s)"
    assert isinstance(below, list) and isinstance(above, list)
