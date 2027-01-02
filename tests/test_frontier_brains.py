"""Unit tests for Step 11C frontier lightweight causal meta-brains."""
from __future__ import annotations

import numpy as np

from app.frontier_brains import (
    AdaptiveConformalGate,
    LinearRidgeControl,
    LiquidESNBrain,
    OnlineHedgeMoE,
)


def test_liquid_esn_brain_fits_and_streams_finite() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(0.0, 1.0, size=(80, 5))
    y = 0.01 * X[:, 0] - 0.008 * X[:, 1] + rng.normal(0.0, 0.002, size=80)
    esn = LiquidESNBrain(n_inputs=5, n_reservoir=16, ridge_alpha=10.0, seed=7)
    esn.fit(X, y)
    esn.reset_state()
    preds = esn.predict_stream(X)
    assert preds.shape == (80,)
    assert np.all(np.isfinite(preds))
    assert np.corrcoef(preds, y)[0, 1] > 0.3


def test_online_hedge_moe_shifts_weight_to_winning_expert() -> None:
    moe = OnlineHedgeMoE(n_experts=3, eta=0.25, decay=1.0)
    for _ in range(30):
        moe.update(np.array([1.0, -1.0, 0.0]), realized_ret_frac=0.01)
    w = moe.weights()
    assert np.isclose(float(np.sum(w)), 1.0)
    assert w[0] > w[2] > w[1]


def test_adaptive_conformal_gate_abstains_on_high_noise() -> None:
    cg = AdaptiveConformalGate(window=60, alpha=0.2)
    for _ in range(40):
        cg.update(pred_bp=5.0, actual_bp=400.0, high_vol=True)
        cg.update(pred_bp=5.0, actual_bp=40.0, high_vol=False)
    assert cg.should_trade(10.0, high_vol=True, min_edge_bp=6.0) is False
    assert cg.should_trade(10.0, high_vol=False, min_edge_bp=6.0) is True


def test_linear_ridge_control_recovers_sign() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(0.0, 1.0, size=(120, 4))
    y = 0.02 * X[:, 0] + rng.normal(0.0, 0.001, size=120)
    rc = LinearRidgeControl(alpha=1.0)
    rc.fit(X, y)
    assert float(rc.predict(np.array([[1.0, 0.0, 0.0, 0.0]]))[0]) > 0.01


def test_frontier_shadow_scorecard_resolves_futures_only(tmp_path) -> None:
    import json
    import sqlite3

    from app.frontier_live import frontier_shadow_scorecard

    db = tmp_path / "lake.db"
    con = sqlite3.connect(str(db))
    con.execute(
        "CREATE TABLE bars (symbol TEXT, market TEXT, interval TEXT, open_time_ms INTEGER, close REAL)"
    )
    t0 = 1_700_000_000_000
    t24 = t0 + 24 * 3_600_000
    # Decoy spot row at +24h should be ignored (must query market='futures_um')
    con.execute("INSERT INTO bars VALUES ('BTCUSDT', 'spot', '1h', ?, 99999.0)", (t24,))
    con.execute("INSERT INTO bars VALUES ('BTCUSDT', 'futures_um', '1h', ?, 50500.0)", (t24,))
    con.commit()
    con.close()

    lp = tmp_path / "shadow.jsonl"
    rows = [
        {"key": f"BTC:{t0}", "symbol": "BTC", "as_of_ms": t0, "moe_action": "LONG", "moe_score": 0.3, "conformal_pass": True, "close": 50000.0},
        # Duplicate key must collapse cleanly
        {"key": f"BTC:{t0}", "symbol": "BTC", "as_of_ms": t0, "moe_action": "LONG", "moe_score": 0.3, "conformal_pass": True, "close": 50000.0},
        # Pending signal with no +24h bar yet
        {"key": f"ETH:{t24}", "symbol": "ETH", "as_of_ms": t24, "moe_action": "SHORT", "moe_score": -0.35, "conformal_pass": True, "close": 3000.0},
        # WAIT entry should count as logged but not signal/resolved
        {"key": f"SOL:{t0}", "symbol": "SOL", "as_of_ms": t0, "moe_action": "WAIT", "moe_score": 0.05, "conformal_pass": False, "close": 100.0},
    ]
    lp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    sc = frontier_shadow_scorecard(log_path=lp, lake_db=db, hold_h=24)
    assert sc["ok"] is True
    assert sc["n_logged"] == 3
    assert sc["n_signals"] == 2
    assert sc["n_resolved"] == 1
    assert sc["n_pending"] == 1
    # +100 bp gross - 4 bp MKR / - 10 bp TKR
    assert sc["moe_stats"]["mean_net_bp_mkr4"] == 96.0
    assert sc["moe_stats"]["mean_net_bp_tkr10"] == 90.0
    assert sc["moe_stats"]["wr_pct"] == 100.0
