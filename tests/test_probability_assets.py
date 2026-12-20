"""Empirical probabilities + measured per-asset behaviour factors."""
from pathlib import Path

from app.asset_behavior import regime, temper

ROOT = Path(__file__).resolve().parent.parent


def _vol_burst(n=120):
    """Low realized vol followed by a measured high-volatility segment."""
    out, p = [], 100.0
    for i in range(n):
        step = 0.01 if i >= n - 10 else 0.001
        p *= 1 + (step if i % 2 else -step)
        out.append(p)
    return out


def _steady(n=120):
    out, p = [], 100.0
    for i in range(n):
        p *= 1 + (0.001 if i % 2 else -0.001)
        out.append(p)
    return out


def test_all_five_asset_factors_are_named_measured_and_bounded():
    names = {"BTC": "btc_factor", "ETH": "eth_factor",
             "PAXG": "paxg_factor", "BNB": "bnb_factor",
             "SOL": "sol_factor"}
    for symbol, name in names.items():
        result = temper(symbol, 0.30, 0.40, _vol_burst())
        assert result["factor_name"] == name
        assert result["regime"]["measured"] is True
        assert 0.75 <= result["factor"] <= 1.0
        assert result["score"] == round(0.30 * result["factor"], 5)
        assert result["confidence"] <= 0.40
    assert temper("ETH", 0.3, 0.4, _vol_burst())["factor"] < 1.0


def test_no_vol_expansion_does_not_amplify_and_short_history_is_unmeasured():
    steady = temper("BTC", 0.3, 0.4, _steady())
    assert steady["factor"] == 1.0
    assert steady["score"] == 0.3
    short = temper("PAXG", 0.3, 0.4, [100.0, 101.0])
    assert short["regime"]["measured"] is False
    assert short["factor"] == 1.0
    assert "unavailable" in short["action"]


def test_regime_reports_recent_and_baseline_volatility_in_bps():
    r = regime(_vol_burst())
    assert r["measured"] and r["n"] == 120
    assert r["recent_vol_bps"] > r["baseline_vol_bps"]
    assert r["vol_ratio"] > 1.0


def test_branch_stats_is_empirical_with_n():
    src = (ROOT / "app" / "engine.py").read_text()
    # must anchor on the METHOD itself: plain "def branch_stats" also
    # matches "def branch_stats_cached" 35 lines earlier, which pushed the
    # 26000-char window past the driftless-fallback literal
    i = src.index("def branch_stats(self")
    # window widened 22000 → 26000 for the Stage-1 first-passage /
    # graded-barrier block (2026-12-09) — literals must still live
    # inside branch_stats itself, not somewhere later in the file
    seg = src[i:i + 26000]
    assert "empirical-first-touch" in seg and '"n": _n' in seg
    assert "STOP first" in seg
    assert "driftless-fallback (thin tape)" in seg


def test_engine_wires_temper_before_issue_and_surfaces_named_factor():
    src = (ROOT / "app" / "engine.py").read_text()
    js = (ROOT / "static" / "app.js").read_text()
    assert "from .asset_behavior import temper as _temper" in src
    assert 'fin["behavior"] = _beh' in src
    assert "factor_name" in js and "behavior?.factor" in js


def test_charts_true_window_axis_and_series():
    js = (ROOT / "static" / "app.js").read_text()
    assert "function realisedSeries(" in js
    assert "d.cycle_start" in js and "nowT: tN" in js
    assert "S.candleSeries = { symbol, bars: seeded }" in js
    assert "loadCandles().catch(() => {})" in js
