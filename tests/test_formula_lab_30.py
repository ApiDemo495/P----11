"""Regression tests for verified Lab-30 champion signal engine (app/formula_lab_30.py)."""
from __future__ import annotations

import numpy as np
import pytest

from app import formula_lab_30 as l30


def test_champion_signals_causal_and_finite_with_literal_zero() -> None:
    """Signals must be strictly finite in [-1, 1], handle literal 0.0 prices, and stay causal."""
    rng = np.random.default_rng(42)
    n, m = 400, 4
    rets = rng.normal(0.0005, 0.015, size=(n, m))
    cl = 100.0 * np.exp(np.cumsum(rets, axis=0))
    op = np.vstack([cl[:1], cl[:-1]])
    hi = np.maximum(op, cl) * 1.005
    lo = np.minimum(op, cl) * 0.995
    # Inject literal 0.0 and NaN stress rows
    op[10, 0] = 0.0
    cl[10, 0] = 0.0
    hi[20, 1] = float("nan")
    lo[20, 1] = float("inf")

    sigs, vol = l30.compute_champion_signals_matrix(op, hi, lo, cl)
    expected = {"S1", "S5", "I8", "I9", "G2", "G5", "W5", "S4", "W2"}
    assert expected.issubset(set(sigs.keys()))
    for fid, arr in sigs.items():
        assert arr.shape == (n, m), fid
        assert np.all(np.isfinite(arr)), fid
        assert np.max(np.abs(arr)) <= 1.0 + 1e-9, fid
    assert np.all(np.isfinite(vol))
    assert float(np.min(vol)) >= 0.10

    # Strict causality check: modifying the final 50 bars must NOT alter bar 300!
    cl2 = cl.copy()
    op2 = op.copy()
    hi2 = hi.copy()
    lo2 = lo.copy()
    cl2[350:] *= 10.0
    op2[350:] *= 10.0
    hi2[350:] *= 10.0
    lo2[350:] *= 10.0
    sigs2, vol2 = l30.compute_champion_signals_matrix(op2, hi2, lo2, cl2)
    for fid in expected:
        assert np.allclose(sigs[fid][:350], sigs2[fid][:350], atol=1e-12), f"lookahead in {fid}"
    assert np.allclose(vol[:350], vol2[:350], atol=1e-12)


def test_weights_respect_gross_cap_and_long_only() -> None:
    rng = np.random.default_rng(7)
    n, m = 200, 4
    cl = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n, m)), axis=0))
    sigs, vol = l30.compute_champion_signals_matrix(cl, cl * 1.01, cl * 0.99, cl)
    w_c5 = l30._latest_weights(sigs, vol, l30.CHAMP_CRYPTO_FIDS, rebal_hours=24, long_only=False)
    assert w_c5.shape == (m,)
    assert float(np.sum(np.abs(w_c5))) <= 1.0 + 1e-9

    w_px = l30._latest_weights(
        {k: v[:, :1] for k, v in sigs.items()},
        vol[:, :1],
        l30.CHAMP_PAXG_FIDS,
        rebal_hours=48,
        long_only=True,
    )
    assert w_px.shape == (1,)
    assert float(w_px[0]) >= 0.0
    assert float(w_px[0]) <= 1.0 + 1e-9


def test_paxg_isolation_and_live_snapshot() -> None:
    if not l30.LAKE_DB.is_file():
        pytest.skip("lake.db not present in CI")
    c = l30.lab30_live_snapshot(symbol="BTC", mode="crypto")
    assert c["ok"] is True
    assert c["market"] == "futures_um"
    assert c["gross_exposure"] <= 1.0 + 1e-6
    assert all(a["asset"] != "PAXG" for a in c["assets"])

    e = l30.lab30_live_snapshot(symbol="PAXG", mode="etal")
    assert e["ok"] is True
    assert e["market"] == "spot"
    assert e["venue"] == "spot_generic"
    assert 0.0 <= e["target_weight"] <= 1.0
    assert "EXPERIMENTAL" in e["badge"]


def test_lab30_route_registered() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.routes.quant import build_quant_router

    app = FastAPI()
    app.include_router(build_quant_router(lambda: None))
    cli = TestClient(app)
    r = cli.get("/api/lab30/state?symbol=BTC&mode=crypto")
    assert r.status_code in (200, 500)
    if l30.LAKE_DB.is_file():
        assert r.status_code == 200
        j = r.json()
        assert j["ok"] is True
        assert j["ensemble_name"] == "CHAMP5 (S1+S5+I8+I9+G2)"
