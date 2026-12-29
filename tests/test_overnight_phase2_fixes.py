"""Comprehensive regression tests for Phase 2 critical/high/medium fixes."""
from __future__ import annotations

import math
import sqlite3
import time

import numpy as np
import pytest

from app import (
    agent_committee,
    alpha_lab,
    barriers,
    bgn,
    cci,
    cognition,
    contracts,
    data_lake,
    edge_gate,
    edge_model,
)


def test_edgenet_predict_no_numpy_truthiness_crash():
    net = edge_model.EdgeNet(seed=7)
    rng = np.random.default_rng(7)
    seq = rng.normal(0.0, 0.5, size=(edge_model.SEQ_LEN, edge_model.FEAT_DIM)).astype(np.float32)
    out = net.predict(seq)
    assert len(out["gate"]) == edge_model.N_EXPERTS
    assert all(math.isfinite(x) for x in out["gate"])
    assert all(0.0 <= p <= 1.0 for p in out["p_tp_long"])
    assert all(0.0 <= p <= 1.0 for p in out["p_tp_short"])


def test_edgenet_finite_difference_gradient_check():
    """Verify analytic backprop (incl. unmasked du3->dx2) matches central diff."""
    net = edge_model.EdgeNet(seed=42)
    rng = np.random.default_rng(42)
    seq = rng.normal(0.0, 0.4, size=(edge_model.SEQ_LEN, edge_model.FEAT_DIM)).astype(np.float32)
    # Fixed deterministic linear scalar loss over all heads
    w_dir = rng.normal(0.0, 0.5, size=(2, len(edge_model.RUNGS))).astype(np.float64)
    w_rung = rng.normal(0.0, 0.5, size=net.p["b_rung"].shape).astype(np.float64)
    w_hor = 0.7

    def loss_fn():
        f = net.forward(seq, train=False)
        p_h = min(max(float(f["hor"]), 1e-7), 1.0 - 1e-7)
        hor_logit = math.log(p_h / (1.0 - p_h))
        return (float(np.sum(np.asarray(f["dir"], np.float64) * w_dir))
                + float(np.sum(np.asarray(f["rung"], np.float64) * w_rung))
                + hor_logit * w_hor)

    net.forward(seq, train=True)
    grads = net.backward(
        w_dir.ravel().astype(np.float32),
        w_rung.astype(np.float32),
        float(w_hor),
    )
    eps = 1e-3
    # Spot-check representative params across every block including W_gate, W1, W3, Wq, Wo
    for name in ("W_dir", "W_rung", "W_hor", "W_gate", "W_E0", "W_G0", "W_O0",
                 "W3", "Wg3", "W4", "W1", "Wg", "W2", "Wo", "Wq", "Wk", "Wv"):
        arr = net.p[name]
        flat_idx = 0
        old = float(arr.ravel()[flat_idx])
        arr.ravel()[flat_idx] = old + eps
        lp = loss_fn()
        arr.ravel()[flat_idx] = old - eps
        lm = loss_fn()
        arr.ravel()[flat_idx] = old
        num_g = (lp - lm) / (2.0 * eps)
        ana_g = float(grads[name].ravel()[flat_idx])
        tol = max(2e-2, 0.15 * abs(num_g))  # float32 forward precision
        assert abs(ana_g - num_g) <= tol, f"{name}: ana={ana_g:.5f} num={num_g:.5f}"


def test_hurst_distinguishes_rw_mean_revert_and_trend():
    rng = np.random.default_rng(123)
    rw = np.exp(np.cumsum(rng.normal(0.0, 0.005, size=257)))
    h_rw = edge_model._hurst(rw)
    assert 0.35 <= h_rw <= 0.72, f"RW hurst out of range: {h_rw}"

    # Strong trend: persistent positive AR(1) returns
    r_tr = np.zeros(256)
    for i in range(1, 256):
        r_tr[i] = 0.75 * r_tr[i - 1] + rng.normal(0.0, 0.003)
    trend = np.exp(np.cumsum(r_tr))
    h_tr = edge_model._hurst(trend)
    assert h_tr > 0.60, f"trend hurst too low: {h_tr}"

    # Mean-reverting OU log-prices
    x = np.zeros(257)
    for i in range(1, 257):
        x[i] = 0.25 * x[i - 1] + rng.normal(0.0, 0.01)
    ou = np.exp(x)
    h_ou = edge_model._hurst(ou)
    assert h_ou < h_tr, f"OU hurst {h_ou} should be below trend {h_tr}"


def test_data_lake_metrics_corruption_fixed_and_symbol_canonical():
    conn = data_lake.connect(":memory:")
    try:
        rows = [(1700000000000, 1234.5, 98_765_432.0, 1.42)]
        data_lake.ingest_metrics(conn, symbol="btc", rows=rows, source="test", period="2026-11")
        got = conn.execute("SELECT symbol, oi_usd, long_short FROM metrics_daily").fetchone()
        assert got == ("BTCUSDT", 98_765_432.0, 1.42)
        assert got[1] != got[2]

        assert data_lake.canonical_symbol("BTC") == "BTCUSDT"
        assert data_lake.canonical_symbol("eth-usdt") == "ETHUSDT"
        # record_gaps dedupe
        g = [{"start_ms": 60_000, "end_ms": 120_000}]
        assert data_lake.record_gaps(conn, symbol="BTC", market="spot", interval="1m", gaps=g) == 1
        assert data_lake.record_gaps(conn, symbol="BTCUSDT", market="spot", interval="1m", gaps=g) == 0
        # fill_gaps_rest forward-progress guard (returns stuck row -> fails cleanly, never loops forever)
        def _stuck(sym, iv, start_ms, end_ms, limit):
            return 200, [(start_ms - 60_000, 1, 1, 1, 1, 1, start_ms, 1, 1, 0, 0)]
        res = data_lake.fill_gaps_rest(conn, symbol="BTC", market="spot", interval="1m", fetch=_stuck)
        assert res["failed"] == 1
    finally:
        conn.close()


def test_triple_barrier_symmetric_and_pessimistic_both_sides():
    # Dual-barrier ambiguous candle: both SL and TP touched on bar 1
    b = alpha_lab.Bars(
        t=np.array([0, 60, 120]),
        o=np.array([100.0, 100.0, 100.0]),
        h=np.array([100.0, 105.0, 100.0]),
        l=np.array([100.0, 95.0, 100.0]),
        c=np.array([100.0, 100.0, 100.0]),
        v=np.array([1.0, 1.0, 1.0]),
        quote_v=np.array([100.0, 100.0, 100.0]),
        trades=np.array([1.0, 1.0, 1.0]),
        taker_buy_v=np.array([0.5, 0.5, 0.5]),
        taker_buy_qv=np.array([50.0, 50.0, 50.0]),
    )
    res_l = alpha_lab.triple_barrier(b, 0, 2, 0.02, 0.01, direction=1)
    res_s = alpha_lab.triple_barrier(b, 0, 2, 0.02, 0.01, direction=-1)
    assert res_l["label"] == -1 and res_l["barrier"] == "sl" and res_l["ambiguous"] is True
    assert res_s["label"] == -1 and res_s["barrier"] == "sl" and res_s["ambiguous"] is True
    assert res_l["ret"] == -0.01 and res_s["ret"] == -0.01

    # Mirrored-series test: price up 3% hits long TP (+0.02), inverse price hits short TP (+0.02)
    b_up = alpha_lab.Bars(
        t=np.array([0, 60]), o=np.array([100.0, 100.0]),
        h=np.array([100.0, 103.0]), l=np.array([100.0, 99.8]),
        c=np.array([100.0, 102.5]), v=np.ones(2), quote_v=np.ones(2),
        trades=np.ones(2), taker_buy_v=np.ones(2), taker_buy_qv=np.ones(2),
    )
    b_inv = alpha_lab.Bars(
        t=np.array([0, 60]), o=np.array([1.0 / 100.0, 1.0 / 100.0]),
        h=np.array([1.0 / 100.0, 1.0 / 99.8]), l=np.array([1.0 / 100.0, 1.0 / 103.0]),
        c=np.array([1.0 / 100.0, 1.0 / 102.5]), v=np.ones(2), quote_v=np.ones(2),
        trades=np.ones(2), taker_buy_v=np.ones(2), taker_buy_qv=np.ones(2),
    )
    r1 = alpha_lab.triple_barrier(b_up, 0, 1, 0.02, 0.01, direction=1)
    r2 = alpha_lab.triple_barrier(b_inv, 0, 1, 0.02, 0.01, direction=-1)
    assert r1["barrier"] == r2["barrier"] == "tp"
    assert r1["ret"] == r2["ret"] == 0.02


def test_cci_drhe_zero_and_nan_inf_fail_closed():
    z = cci.calibrate_confidence({"cci_adjusted": 0.08, "drhe": 0.0})
    assert z["confidence"] == 0.0 and z["issued"] is False
    for kw in (
        {"experience_quality": float("nan")},
        {"p_dominant": float("inf")},
        {"rtp": float("nan")},
        {"pcv": float("-inf")},
        {"wfcp": float("nan")},
        {"drpt": float("nan")},
        {"gspi": float("inf")},
        {"agreement": float("nan")},
    ):
        r = cci.calibrate_confidence({"cci_adjusted": 0.08, "drhe": 1.0}, **kw)
        assert r.get("invalid") is True and r["confidence"] == 0.0 and r["issued"] is False

    # Agreement step included in trace
    ok = cci.calibrate_confidence({"cci_adjusted": 0.08, "drhe": 1.0}, agreement=0.8)
    assert any("agreement" in s["label"] for s in ok["steps"])


def test_brier_decompose_murphy_identity_and_sorting():
    rng = np.random.default_rng(9)
    # Balanced discrete 5-level probabilities -> zero within-bin variance -> exact Murphy identity
    levels = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    ps = np.repeat(levels, 50)
    rng.shuffle(ps)
    ys = (rng.uniform(0, 1, size=250) < ps).astype(int)
    d = cognition.brier_decompose(list(zip(ps, ys)), bins=5)
    assert d["state"] == "measured" and d["brier"] is not None
    diff = abs(d["brier"] - (d["reliability"] - d["resolution"] + d["uncertainty"]))
    assert diff < 1e-3, f"Murphy identity violated: {d}"
    assert d["resolution"] > 0.04, f"sorting should preserve strong resolution: {d}"


def test_contracts_reject_neutral_direction_zero():
    assert contracts.build_ladder(100.0, 0, 105.0, [5, 10, 20]) == []
    assert contracts.build_contract(
        symbol="BTC", timeframe="tf1", direction=0,
        entry=100.0, horizon_tp=105.0, sl=98.0, minutes=[5, 10, 20]) == {}
    assert contracts.rung_level(100.0, 0, 105.0, [5, 10, 20]) is None
    assert contracts.clamp_rung(102.0, 100.0, 0, sl=98.0) is None


def test_agent_committee_ofi_symmetry_and_veto_fixes():
    v_ofi = agent_committee.flow_vote({"ofi": 0.4, "closes": [100, 101], "volumes": [10] * 10})
    assert "ofi +0.40" in v_ofi.reason and v_ofi.direction > 0

    e_pos = {"cerc_vectors": {"retail_herd": 0.5}}
    e_neg = {"cerc_vectors": {"retail_herd": -0.5}}
    e_zero = {"cerc_vectors": {"retail_herd": 0.0}}
    assert math.isclose(agent_committee.contrarian_vote(e_zero).direction, 0.0, abs_tol=1e-9)
    assert math.isclose(
        agent_committee.contrarian_vote(e_pos).direction,
        -agent_committee.contrarian_vote(e_neg).direction,
        abs_tol=1e-9,
    )

    c = agent_committee.AgentCommittee()
    res = c.vote({}, {}, {}, metacog_status="CONFIRMED", allows_capital=True)
    # No fake veto crash; neutral flow/lead_lag/contrarian don't inject +0.60 bias
    assert abs(res.consensus) < 0.25


def test_barriers_ratchet_short_note_uses_abs():
    r = barriers.breakeven_ratchet(
        entry=100.0, stop=105.0, target=90.0, price=91.0, direction=-1, round_trip_bps=12.0)
    assert r["ratchet"] is True
    assert "note" in r and "1000000" not in r["note"]


def test_edge_gate_enforces_bonferroni_and_min_fold_size():
    trades = [
        edge_gate.Trade(
            entry_t=i * 3600,
            exit_t=(i + 1) * 3600,
            fold=i % 4,
            pnl_bps=15.0 if i % 3 else -5.0,
            direction=1,
            asset="BTC",
        )
        for i in range(40)
    ]
    res = edge_gate.sleeve_gate("BTC::tf1", trades, tested_candidates=1000)
    assert res.details["t_bonferroni_threshold"] >= 4.9
    if abs(res.t_effective) < res.details["t_bonferroni_threshold"]:
        assert res.status != edge_gate.STATUS_OPEN
        assert any("Bonferroni" in r for r in res.reasons)


def test_start_py_private_by_default():
    import ast
    import pathlib
    src = (pathlib.Path(__file__).resolve().parent.parent / "start.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_port_public")
    fn_code = "\n".join(src.splitlines()[fn.body[1].lineno - 1:fn.end_lineno])
    assert 'P11_ALLOW_PUBLIC_PORT' in fn_code
    assert 'P11_PRIVATE_PORT' not in fn_code
