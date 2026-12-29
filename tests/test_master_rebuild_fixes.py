"""Focused regression tests for the P----11 Master Rebuild (Phases 0-9)."""
from __future__ import annotations

import json
import math
import os
import pathlib
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_evt_tail_gpd_shape_exponential_not_pinned():
    import random

    from app.advanced import evt_tail
    rng = random.Random(42)
    # Build exponential-ish returns with realistic variance
    p = 100.0
    prices = [p]
    for _ in range(600):
        p *= math.exp(rng.gauss(0.0, 0.004))
        prices.append(p)
    res = evt_tail(prices)
    assert res["q99_bps"] is not None
    # Old broken formula pinned every exponential/heavy tail to exactly -0.2
    assert res["xi"] > -0.2, f"GPD shape still pinned at -0.2: {res}"
    assert res["q99_bps"] >= res["thr_bps"]


def test_genesis_domains_fixed_and_rho_aligned():
    from app import genesis as G
    assert G.WALKFORWARD_MAX_RHO == G.MAX_CORR == 0.60
    rng = np.random.default_rng(7)
    p = 100.0 + np.cumsum(rng.normal(0.05, 0.5, 60))
    r = np.diff(p) / p[:-1]
    feats = {
        "prices": p, "returns": r, "volumes": rng.uniform(10, 50, 60),
        "signs": np.sign(r),
        "first_half": p[:30], "second_half": p[30:],
        "rets_first": r[:30], "rets_second": r[30:],
        "level": float(p[-1]),
    }
    # d09 must NOT be stuck at +1.0 on every tape
    d09_fn = G._d09_algorithmic(feats)[0][1]
    v_up = d09_fn(feats)
    feats_dn = dict(feats, signs=-feats["signs"])
    v_dn = d09_fn(feats_dn)
    assert v_up != 1.0 and v_dn != 1.0
    assert v_up * v_dn <= 0.0


def test_hold_era_path_env_scoped_per_cell(tmp_path, monkeypatch):
    from app.hold_era import EraAccountant
    monkeypatch.setenv("HOLD_ERA_PATH", str(tmp_path / "era.json"))
    a = EraAccountant("BTC", "tf1")
    b = EraAccountant("ETH", "tf2")
    assert a.path != b.path
    assert "BTC_tf1" in a.path and "ETH_tf2" in b.path


def test_historydb_mutual_exclusion_and_providers(tmp_path):
    from app.historydb import HistoryDB, _day_stats, empty_record
    rec = empty_record()
    for p in ("gemini", "groq", "openrouter", "openai", "anthropic", "local"):
        assert p in rec["agent_signals"]
    st = _day_stats("2026-12-25", [
        {"outcomes": {"tf1": {"target_hit": True, "sl_hit": True, "pnl_pct": 0.0}}}
    ])
    assert st["targets_hit"] == 0 and st["sls_hit"] == 0 and st["resolved"] == 1
    db = HistoryDB(str(tmp_path))
    db.append(rec)
    assert len(db.days()) == 1


def test_all_44_formula_files_exist():
    fdir = ROOT / "app" / "formulas"
    for n in range(1, 45):
        matches = list(fdir.glob(f"f{n:02d}_*.py"))
        assert matches, f"Missing individual file for F{n:02d}"


def test_data_lake_resampler_and_30d_check():
    from app import data_lake as dl
    conn = dl.connect(":memory:")
    try:
        rows = []
        base = 1_760_000_000_000
        for i in range(180):
            t = base + i * 60_000
            px = 100.0 + i * 0.1
            rows.append((t, px, px + 0.2, px - 0.1, px + 0.05, 10.0, t + 59999, 1000.0, 5, 5.0, 500.0))
        dl.ingest_klines(conn, symbol="BTCUSDT", market="spot", interval="1m",
                         rows=rows, source="test", period="test")
        b1h = dl.load_resampled_bars(conn, symbol="BTC", interval="1h", limit=10)
        assert len(b1h) >= 3
        assert dl.has_minimum_30d(conn) is False
        st0 = dl.status_payload(conn)
        assert st0["has_30d"] is False and st0["min_1m_per_symbol"] == 0
        for sym in dl.LAKE_SYMBOLS:
            if sym != "BTCUSDT":
                dl.ingest_klines(conn, symbol=sym, market="spot", interval="1m",
                                 rows=rows, source="test", period="test")
        st = dl.status_payload(conn)
        assert st["has_30d"] is False and st["min_1m_per_symbol"] == 180
    finally:
        conn.close()


def test_paper_book_10_dollar_lifecycle(tmp_path):
    from app.paper_book import LocalPaperBook
    pb = LocalPaperBook(str(tmp_path / "pb.db"), initial_equity=10.0)
    try:
        op = pb.open_position(symbol="BTC", tf="tf1", side="BUY",
                              entry=100.0, tp=104.0, sl=98.0, notional=5.0)
        assert op["ok"] is True
        # Hit +1R (102) -> ratchets BE, not closed yet
        c1 = pb.mark_and_settle({"BTC": 102.5})
        assert c1 == []
        # Hit TP (104.5)
        c2 = pb.mark_and_settle({"BTC": 104.5})
        assert len(c2) == 1 and c2[0]["exit_reason"] == "TP"
        st = pb.status()
        assert st["closed_count"] == 1 and st["win_count"] == 1
        assert st["equity_usdt"] > 10.0
    finally:
        pb.close()


def test_chartlink_none_jump_and_cross_venue():
    from app.chartlink import candle_tape_integrity, cross_venue_delta_bps
    rep = candle_tape_integrity([], live_price=0.0, family="unknown")
    assert rep["history_jump_bps"] is None
    assert cross_venue_delta_bps(100.0, 100.2) == 19.96
    assert cross_venue_delta_bps(100.0, 0.0) is None


def test_tape_regime_distinguishes_trend_from_chop():
    from app.tape_regime import read
    # Clear uptrend over 60 bars
    up_c = [100.0 + i * 0.5 for i in range(70)]
    up_h = [x + 0.2 for x in up_c]
    up_l = [x - 0.2 for x in up_c]
    r_up = read(up_c, up_h, up_l, n=40)
    assert r_up["regime"] == "trend_up", r_up
    # Pure sideways chop
    chop_c = [100.0 + (0.4 if i % 2 == 0 else -0.4) for i in range(70)]
    chop_h = [x + 0.3 for x in chop_c]
    chop_l = [x - 0.3 for x in chop_c]
    r_ch = read(chop_c, chop_h, chop_l, n=40)
    assert r_ch["regime"] in ("fluctuating", "quiet", "volatile_range"), r_ch


def test_maxent_standardized_nonzero_on_tiny_returns():
    import types

    from app.physics import estimators
    p = [100.0 * (1.0 + 0.0002 * math.sin(i * 0.5) + 0.00005 * i) for i in range(80)]
    t = [1_760_000_000.0 + i * 3600.0 for i in range(80)]
    sc = types.SimpleNamespace(P=p, V=[10.0] * 80, T=t, O=[], H=p, L=p,
                               raws={}, cci_ref=0.0, atr=0.01, tau=60.0,
                               symbol="BTC", tf="tf2", others={})
    d = estimators(sc)
    mx = d.get("maxent") or {}
    assert mx.get("standardized") is True
    assert 0.0 < mx.get("p_up", 0.0) < 1.0


def test_news_offline_default_rss_and_drop_sum():
    from app.news import NewsSystem
    ns = NewsSystem()
    assert ns.source == "offline"
    xml = b"<rss><channel><item><title>Solana SOL breaks ATH on ETF filing</title></item><item><title>Local cat wins baking contest</title></item></channel></rss>"
    r = ns.fetch_rss_feeds(opener=lambda u, t: xml)
    assert r["ok"] is True and ns.source == "rss"
    agg = ns.aggregate("SOL")
    assert agg["total_dropped_count"] == agg["relevance_dropped"]
    assert sum(agg["dropped_reasons"].values()) == agg["total_dropped_count"]


def test_calib_filters_zero_conf_rows():
    from app.calib import MIN_SAMPLES, Calibrator
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        path = tf.name
    try:
        os.unlink(path)
        cal = Calibrator(path=path)
        # Inject 40 bogus conf=0.0 standby rows + 45 valid rows (>= MIN_SAMPLES)
        n_win = 27
        n_loss = max(MIN_SAMPLES + 5 - n_win, 18)
        cal._lanes["BTC|TF1"] = [[0.0, 0.0]] * 40 + [[0.6, 1.0]] * n_win + [[0.6, 0.0]] * n_loss
        fit = cal._fit(cal._lanes["BTC|TF1"])
        assert fit is not None and fit["n"] == n_win + n_loss
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_agents_5_model_roster_and_gemini_25():
    from app.agents import GEMINI_DEFAULT_MODEL, LOCAL_MODELS, pick_local_model_chain
    assert GEMINI_DEFAULT_MODEL.startswith("gemini-2.5")
    assert len(LOCAL_MODELS) >= 5
    chain = pick_local_model_chain(8.0)
    assert len(chain) >= 4


def test_real_brains_provenance_honest():
    from app.real_brains import RealBrains
    rb = RealBrains.__new__(RealBrains)
    rb.circuits = {}
    rb.built_ms = 0.0
    s = rb.summary()
    assert "honey" in s["honey_fire_protocol"]
    assert "fire" in s["honey_fire_protocol"]
    assert "1 full FlyWire v783" in s["files_on_disk"]


def test_default_equity_10_in_ui_and_trading():
    from app.trading import DEFAULTS
    assert DEFAULTS["equity_usdt"] == 10.0
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="risk-eq" type="number" value="10"' in html
    assert 'id="btn-settings-top"' in html
    tasks = json.loads((ROOT / ".vscode" / "tasks.json").read_text(encoding="utf-8"))
    assert not [t for t in tasks["tasks"] if t.get("runOptions", {}).get("runOn") == "folderOpen"]
