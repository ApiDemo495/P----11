"""Tests for lean orthogonal 8-feature quant_core (causality, overlap, honesty)."""
from __future__ import annotations

import numpy as np

from app import quant_core as qc


def _synth_series(n: int = 320, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + 1_788_220_800_000
    rets = rng.normal(0.0, 0.004, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, size=n)))
    vol = rng.uniform(10.0, 100.0, size=n)
    buy = vol * rng.uniform(0.35, 0.65, size=n)
    fut_close = close * (1.0 + rng.normal(0.0003, 0.0005, size=n))
    f_ts = ts[::8]
    f_rate = rng.normal(0.0001, 0.00008, size=f_ts.size)
    return {
        "ts_ms": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "taker_buy_base": buy,
        "fut_ts_ms": ts,
        "fut_close": fut_close,
        "funding_ts_ms": f_ts,
        "funding_rate": f_rate,
        "metrics_ts_ms": np.array([], dtype=np.int64),
        "oi_usd": np.array([], dtype=float),
        "long_short": np.array([], dtype=float),
    }


def test_feature_matrix_truncation_invariance() -> None:
    """Cutting off future bars MUST leave all earlier feature rows bit-identical."""
    d = _synth_series(300)
    cut = 220
    X_full, _ = qc.build_feature_matrix(
        d["ts_ms"], d["close"], d["volume"], d["taker_buy_base"],
        fut_ts_ms=d["fut_ts_ms"], fut_close=d["fut_close"],
        funding_ts_ms=d["funding_ts_ms"], funding_rate=d["funding_rate"],
    )
    f_keep = d["funding_ts_ms"] < d["ts_ms"][cut]
    X_cut, _ = qc.build_feature_matrix(
        d["ts_ms"][:cut], d["close"][:cut], d["volume"][:cut], d["taker_buy_base"][:cut],
        fut_ts_ms=d["fut_ts_ms"][:cut], fut_close=d["fut_close"][:cut],
        funding_ts_ms=d["funding_ts_ms"][f_keep], funding_rate=d["funding_rate"][f_keep],
    )
    np.testing.assert_allclose(X_full[:cut], X_cut, rtol=0.0, atol=0.0, equal_nan=True)


def test_purged_folds_strictly_forward() -> None:
    """Every train index MUST precede te_lo - embargo (zero future-fold leakage)."""
    embargo = 13
    folds = qc.purged_folds(500, n_folds=5, embargo=embargo)
    assert len(folds) == 5
    for tr, te in folds:
        assert tr.size > 0 and te.size > 0
        assert int(np.max(tr)) < int(np.min(te)) - embargo + 1


def test_missing_metrics_reported_honestly_as_nan() -> None:
    d = _synth_series(220)
    X, cov = qc.build_feature_matrix(
        d["ts_ms"], d["close"], d["volume"], d["taker_buy_base"]
    )
    assert cov["funding_z"] == 0.0
    assert cov["basis_z"] == 0.0
    assert cov["oi_div"] == 0.0
    assert cov["ls_crowding"] == 0.0
    assert np.all(np.isnan(X[:, qc.FEATURE_NAMES.index("basis_z")]))
    assert np.all(np.isnan(X[:, qc.FEATURE_NAMES.index("oi_div")]))


def test_sizing_10usd_flags_binance_min_notional() -> None:
    s_small = qc.sizing_for_equity(
        equity_usdt=10.0, p_win=0.55, rr=1.5, stop_dist_pct=0.025, max_risk_pct=0.01
    )
    assert s_small["min_notional_ok"] is False
    assert "MIN_NOTIONAL" in s_small["note"]
    assert 0.0 <= s_small["risk_frac"] <= 0.01
    s_ok = qc.sizing_for_equity(equity_usdt=10.0, p_win=0.55, rr=1.5, stop_dist_pct=0.015)
    assert s_ok["min_notional_ok"] is True
    assert s_ok["target_notional_usdt"] >= 5.0
    s_zero = qc.sizing_for_equity(equity_usdt=10.0, p_win=0.30, rr=1.0)
    assert s_zero["risk_frac"] == 0.0
    assert s_zero["target_notional_usdt"] == 0.0


def test_evaluate_asset_horizon_smoke_and_dsr_bounds() -> None:
    d = _synth_series(520, seed=11)
    res = qc.evaluate_asset_horizon(d, "BTC", 8, n_folds=4, n_trials=16, p_threshold=0.52)
    assert res["status"] == "ok"
    assert 0.0 <= res["maker_dsr"] <= 1.0
    assert 0.0 <= res["taker_dsr"] <= 1.0
    assert res["taker_n"] <= res["n_oos_rows"] // 8 + 5  # non-overlapping check
    assert res["brier_vs_coin"] is not None


def test_api_quant_status_endpoint() -> None:
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/paper/status").status_code == 200
    assert client.get("/api/cost-gate?asset=BTC&tf=tf3").status_code == 200
    r = client.get("/api/quant/status?asset=BTC")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["mode"] == "lean_quant_core"
    assert "sizing" in data


def test_funding_pnl_bp_signs_exact() -> None:
    f_ts = np.array([1000, 2000, 3000], dtype=np.int64)
    f_rate = np.array([0.0001, 0.0002, -0.0001], dtype=float)
    # Crosses 2000 (+2bp) and 3000 (-1bp) => net sum +1bp => long pays -1bp, short earns +1bp
    assert np.isclose(qc.funding_pnl_bp(1000, 3000, 1, f_ts, f_rate), -1.0)
    assert np.isclose(qc.funding_pnl_bp(1000, 3000, -1, f_ts, f_rate), +1.0)
    assert qc.funding_pnl_bp(1000, 1500, 1, f_ts, f_rate) == 0.0


def test_apply_maker_stress_is_strictly_worse() -> None:
    trades = np.array([50.0, 40.0, 30.0, 20.0, 10.0, -15.0, -25.0, -5.0, 15.0, 25.0])
    stressed = qc.apply_maker_stress(trades, miss_win_frac=0.30, loss_slip_bp=2.0)
    assert stressed.size < trades.size
    assert float(np.mean(stressed)) < float(np.mean(trades))
    assert qc.PROMO_MIN_N == 300
    assert qc.PROMO_MIN_DSR == 0.95
    assert qc.PROMO_MAX_BRIER == 0.25
    assert qc.PROMO_MIN_POS_YEARS == 2

