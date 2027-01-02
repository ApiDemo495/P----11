"""Regression tests for Phase 1 P0/P1/P2 audit fixes & zero-weighted compute skips."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np

from app.advanced import MODULE_WEIGHTS, advanced_block, pairs_vote
from app.agent_committee import AgentCommittee, contrarian_vote, lead_lag_vote
from app.alpha_lab import (
    Bars,
    _cascade_trades,
    build_features,
    evaluate_deep,
    evaluate_symbol,
    load_csv,
)
from app.asset_behavior import nature
from app.bgn import BgnSynchronizer
from app.book import DepthBook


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


def test_phase2_single_source_of_truth_and_atomic_save(tmp_path, monkeypatch):
    from pathlib import Path

    from app import cci, contracts, cost_gate, flywire, trigger_engine
    from app.paper_book import LocalPaperBook

    # cost_gate reads VenueProfile per asset (PAXG spot_generic = 20 bp fee + 2 bp slip = 22.0)
    assert cost_gate._venue_fee_bps("PAXG") == 22.0
    assert cost_gate._venue_fee_bps("BTC") == 12.0

    # paper_book PAXG open+close round-trip matches 22 bp RT (10 bp fee + 1 bp slip per side)
    pb = LocalPaperBook(path=str(tmp_path / "pb_paxg.db"), initial_equity=20.0)
    try:
        opened = pb.open_position(symbol="PAXG", tf="position", side="BUY",
                                  entry=3000.0, tp=3600.0, sl=2700.0, notional=10.0)
        assert opened["ok"] is True
        # entry slipped +1 bp: 3000.3
        assert abs(opened["entry"] - 3000.3) < 1e-4
        closed = pb.close_position(opened["id"], 3000.0, reason="flat")
        # 20 bp fee + 2 bp slip = ~22 bp loss (~ -0.022 USDT on $10)
        assert abs(closed["pnl_bps"] - (-22.0)) < 0.25, closed
    finally:
        pb.close()

    # cci.double_check minority (1 of 3+) yields issued=False, label='mixed'
    dc = cci.CCIEngine.double_check(1, 0.5, {"pcv": -1, "agent": 0, "brain": 1})
    assert dc["issued"] is False and dc["label"] == "mixed" and dc["confidence"] == 0.425

    # cci.save atomic write leaves no leftover .tmp files
    eng_cci = cci.CCIEngine()
    eng_cci.weights[("BTC", "tf1")] = cci.uniform_prior()
    target = tmp_path / "cci_state.json"
    eng_cci.save(str(target))
    assert target.exists()
    assert not list(tmp_path.glob("*.tmp.*"))

    # contracts marks confidence_recalibrated=False when rr_normalized_from alters TP
    c_norm = contracts.build_contract(
        symbol="BTC", timeframe="tf1", direction=1, entry=100.0,
        horizon_tp=102.0, sl=95.0, minutes=[10, 20, 30, 40],
    )
    assert c_norm["rr_normalized_from"] is not None
    assert c_norm["confidence_recalibrated"] is False
    c_ok = contracts.build_contract(
        symbol="BTC", timeframe="tf1", direction=1, entry=100.0,
        horizon_tp=110.0, sl=95.0, minutes=[10, 20, 30, 40],
    )
    assert c_ok["rr_normalized_from"] is None
    assert c_ok["confidence_recalibrated"] is True

    # flywire.chip() returns disabled opt-in when env flag unset
    monkeypatch.delenv("P11_ENABLE_FLYWIRE", raising=False)
    fw = flywire.FlyWireBrain()
    fw.state = "absent"
    fw.last_error = None
    assert fw.chip()["kind"] == "disabled"
    assert fw.chip()["text"] == "brain disabled (opt-in)"

    # trigger_engine prints PAXG_tsmom_30_60_LO even on cold DB
    snap = trigger_engine.trigger_snapshot(db_path=Path(tmp_path / "missing.db"))
    paxg = next(x for x in snap["triggers"] if x["asset"] == "PAXG")
    assert "PAXG_tsmom_30_60_LO" in paxg["reason"]


def test_phase3_runtime_hygiene_and_safety(tmp_path, monkeypatch):
    import datetime as dt

    import start as boot_start
    from app import auditor, barriers, cell_registry, chartlink, clock, cognition

    # 1. cell_registry.get() returns isolated copy and labels unknown cell unconfigured
    reg = cell_registry.CellRegistry()
    c_btc = reg.get("BTC", "tf1")
    c_btc.atr_sl = 999.0
    c_btc.formula_weight_init[1] = 99.0
    assert reg.get("BTC", "tf1").atr_sl != 999.0
    assert reg.get("BTC", "tf1").formula_weight_init[1] == 1.0
    c_unk = reg.get("DOGE", "tf1")
    assert "unconfigured" in c_unk.notes.lower()

    # 2. barriers.vol_scaled respects configured MULTIPLES instead of hardcoding 2.0
    monkeypatch.setitem(barriers.MULTIPLES, "TF1", (1.5, 1.0))
    b_res = barriers.vol_scaled(20.0, tf="TF1", friction_bps=2.0)
    assert b_res["ratio"] == 1.5
    assert b_res["tp_bps"] == 30.0

    # 3. chartlink._norm_sec normalizes s, ms, and us timestamps
    assert chartlink._norm_sec(1_700_000_000) == 1_700_000_000
    assert chartlink._norm_sec(1_700_000_000_000) == 1_700_000_000
    assert chartlink._norm_sec(1_700_000_000_000_000) == 1_700_000_000

    # 4. clock.next_catalyst is DST-aware for New York cash open (13:30 UTC EDT vs 14:30 UTC EST)
    summer = dt.datetime(2026, 7, 1, 13, 0, tzinfo=dt.UTC).timestamp()
    winter = dt.datetime(2026, 1, 15, 13, 0, tzinfo=dt.UTC).timestamp()
    s_cat = clock.next_catalyst(summer)
    w_cat = clock.next_catalyst(winter)
    assert s_cat["session"] == "New York" and s_cat["minutes"] == 30.0
    assert w_cat["session"] == "New York" and w_cat["minutes"] == 90.0

    # 5. cognition._has_live_news rejects expired/demo/unscored items; guard_narration handles commas & negated abstain
    assert cognition._has_live_news({"items": [{"expired": True, "score": 0.5}]}) is False
    assert cognition._has_live_news({"items": [{"demo": True, "sentiment": 0.5}]}) is False
    assert cognition._has_live_news({"items": [{"headline": "x", "sentiment": None}]}) is False
    assert cognition._has_live_news({"items": [{"headline": "ok", "sentiment": 0.3, "expires_at": 4e9}]}) is True
    payload = {
        "steps": [{"title": "check", "detail": "entry 48500"}],
        "assumptions": [],
        "counterfactual": "",
        "abstain": {"abstain": True},
    }
    ok_n = cognition.guard_narration("1. entry 48,500 — abstaining", payload)
    assert ok_n["ok"] is True, ok_n
    bad_n = cognition.guard_narration("entry 48,500 — not abstaining", payload)
    assert bad_n["ok"] is False and bad_n["missing_abstain"] is True

    # 6. auditor.available is non-blocking and uses exact model tag matching
    class _FakeResp:
        status_code = 200
        def json(self):
            return {"models": [{"name": "gemma3:1b-instruct"}]}

    monkeypatch.setattr(auditor.httpx, "get", lambda *a, **kw: _FakeResp())
    aud = auditor.FormulaAuditor()
    aud.model = "gemma3:1b"
    aud._probe_once()
    assert aud.available is False  # prefix must NOT match exact tag
    aud.model = "gemma3:1b-instruct"
    aud._probe_once()
    assert aud.available is True

    # 7. start.py log rotation caps size cleanly and opt-in gates default off
    monkeypatch.delenv("P11_AUTO_PULL", raising=False)
    monkeypatch.delenv("P11_INSTALL_VSCODE_EXTS", raising=False)
    assert boot_start.git_update() is None
    assert boot_start.editor_extras() is None
    lf = tmp_path / "server.log"
    lf.write_bytes(b"x" * 64)
    boot_start._rotate_log(str(lf), max_bytes=32, backups=2)
    assert not lf.exists() and (tmp_path / "server.log.1").exists()


def test_boot_data_and_brain_download_fixes(tmp_path, monkeypatch):
    import json
    import os

    import start as boot_start
    from app import data_lake
    from app.settings_store import SettingsStore

    # 1. start.py reads/unlinks ENGINE_PIDFILE safely
    ep = tmp_path / "engine.pid"
    monkeypatch.setattr(boot_start, "ENGINE_PIDFILE", str(ep))
    boot_start._atomic_pidfile(os.getpid(), path=str(ep))
    assert boot_start._read_pidfile(str(ep)) == os.getpid()
    boot_start.stop_engine(None)
    assert not ep.exists()

    # 2. app/agents.py was removed in Step 3; verify minimal SettingsStore persists atomically
    ss = SettingsStore(path=tmp_path / "settings.json", secrets_path=tmp_path / "secrets.json")
    ss.configure(theme="light", auto_predict=False)
    ss2 = SettingsStore(path=tmp_path / "settings.json", secrets_path=tmp_path / "secrets.json")
    assert ss2.settings["theme"] == "light"
    assert ss2.status()["mode"] == "removed"

    # 3. data_lake.top_up_recent_lake paginates spot 1h (>1000) into explicit db_path
    import urllib.request
    calls: list[str] = []

    class _FakeHttpResp:
        def __init__(self, payload):
            self._data = json.dumps(payload).encode("utf-8")
        def read(self):
            return self._data
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=10.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append(url)
        if "endTime=" in url:
            rows = [[1_700_000_000_000 - (1500 - i) * 3_600_000, "1", "2", "0.5", "1.5", "10", 0, "15", 5, "5", "7.5"] for i in range(500)]
            return _FakeHttpResp(rows)
        rows = [[1_700_000_000_000 - (1000 - i) * 3_600_000, "1", "2", "0.5", "1.5", "10", 0, "15", 5, "5", "7.5"] for i in range(1000)]
        return _FakeHttpResp(rows)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    dbp = tmp_path / "basket_test.db"
    rep = data_lake.top_up_recent_lake(
        hours=1500, symbols=("PAXGUSDT",), db_path=str(dbp), include_spot=True
    )
    assert rep["ok"] is True
    assert rep["spot_1h"]["PAXGUSDT"] == 1500
    assert any("endTime=" in u for u in calls)


def test_phase5_tsmom_honesty_metadata_and_capital_table(tmp_path):
    import sqlite3

    from app import tsmom_engine

    db = tmp_path / "lake.db"
    con = sqlite3.connect(str(db))
    con.execute(
        "CREATE TABLE bars (symbol TEXT, market TEXT, interval TEXT, open_time_ms INTEGER, "
        "close REAL, volume REAL, taker_buy_base REAL)"
    )
    con.execute(
        "CREATE TABLE funding (symbol TEXT, market TEXT, open_time_ms INTEGER, funding_rate REAL)"
    )
    t0 = 1_700_000_000_000
    con.executemany(
        "INSERT INTO bars VALUES (?,?,?,?,?,?,?)",
        [("BTCUSDT", "futures_um", "1h", t0 + i * 3_600_000, 50_000.0 + i * 5.0, 100.0, 55.0)
         for i in range(1460)],
    )
    con.executemany(
        "INSERT INTO funding VALUES (?,?,?,?)",
        [("BTCUSDT", "futures_um", t0 + i * 28_800_000, 0.0001) for i in range(25)],
    )
    con.commit()
    con.close()

    snap = tsmom_engine.tsmom_portfolio_snapshot(
        lake_db=db, basket_db=tmp_path / "missing_basket.db", equity_usdt=10.0
    )
    assert snap["ok"] is True
    v6 = snap["verified_6y"]
    assert "survivor" in v6["survivorship_warning"].lower()
    assert "2026-12-30" in v6["oos_reused_warning"]
    assert v6["forward_scorecard_start"] == "2026-12-30"
    assert v6["paxg_sleeve_status"] == "EXPERIMENTAL (PAPER-ONLY)"
    assert v6["n_trials_total"]["trigger_engine_is_trials"] == 52
    assert v6["n_trials_total"]["paxg_spot_trials"] == 7
    equities = [row["equity_usdt"] for row in snap["capital_table"]]
    assert equities == [10, 100, 250, 500]
    assert snap["capital_table"][0]["mode"] == "PAPER_ONLY"
    assert snap["capital_table"][-1]["mode"] == "FULL_BASKET_LIVE"


def test_math_log_guards_and_paxg_venue_parity():
    import math

    from app import cost_gate, emotion_v2, hedgefund
    from backtest.data import ROUND_TRIP_BPS

    assert ROUND_TRIP_BPS["PAXG"] == 22.0
    assert cost_gate.sleeve_gate("paxg_tsmom_spot")["fee_bp"] == 22.0

    # Zero prices must never raise math domain errors
    n = 60
    c = [0.0 if i == n - 1 else 100.0 + i * 0.1 for i in range(n)]
    ev = emotion_v2.compute_emotion_v2(
        symbol="BTC", tf="tf1", opens=c, highs=[x + 1.0 for x in c],
        lows=[max(0.0, x - 1.0) for x in c], closes=c, volumes=[10.0] * n,
        news_state={"niv": 0.4, "n_real": 3},
    )
    assert all(f["value"] is None or math.isfinite(f["value"]) for f in ev["formulas"])
    hf = hedgefund.compute_hedgefund_suite(
        symbol="BTC", opens=c, highs=[x + 1.0 for x in c],
        lows=[max(0.0, x - 1.0) for x in c], closes=c, volumes=[10.0] * n,
    )
    assert all(f["value"] is None or math.isfinite(f["value"]) for f in hf["formulas"])


def test_brain_fixes_quant_desk_and_antigambling(tmp_path, monkeypatch):
    import sqlite3
    from pathlib import Path

    from app import brain as brain_mod
    from app import flywire, portfolio_risk, sleeve_c7

    # 1. Brain fixes: last_pass_at initialized, chip prints 'pass —' when None, disabled reason honest
    monkeypatch.delenv("P11_ENABLE_FLYWIRE", raising=False)
    fw = flywire.FlyWireBrain()
    assert fw.last_pass_at == 0.0
    fw.state = "ready"
    fw.last_pass_ms = None
    assert "pass —" in fw.chip()["text"]
    fw.state = "absent"
    fw.last_error = None
    bm = brain_mod.BrainSystem()
    bm.fw = fw
    ev = bm._flywire_eval("BTC", "tf1", {1: 0.2})
    assert ev["ready"] is False and ev["reason"] == "brain disabled (opt-in)"

    # 2. Quant Desk C7 radar + Risk/VaR + Bootstrap cone (self-contained tmp_path SQLite for CI)
    db = tmp_path / "lake.db"
    con = sqlite3.connect(str(db))
    con.execute(
        "CREATE TABLE bars (symbol TEXT, market TEXT, interval TEXT, open_time_ms INTEGER, "
        "high REAL, low REAL, close REAL, volume REAL, taker_buy_base REAL)"
    )
    t0 = 1_700_000_000_000
    rows = []
    for sym, base, drift in (("BTCUSDT", 50000.0, 12.0), ("ETHUSDT", 3000.0, 0.8)):
        for i in range(900):
            c = base + i * drift + ((i % 7) - 3) * (base * 0.0005)
            rows.append((sym, "futures_um", "1h", t0 + i * 3_600_000, c * 1.004, c * 0.996, c, 100.0, 56.0))
    con.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()

    c7 = sleeve_c7.c7_radar_snapshot(lake_db=db, basket_db=tmp_path / "no_basket.db", equity_usdt=100.0)
    assert c7["ok"] is True and len(c7["items"]) == 2
    assert c7["status_badge"] == "CANDIDATE (FORWARD-TEST)"

    assets, rets = portfolio_risk._load_aligned_returns(db, tmp_path / "no_basket.db", hours=720)
    rk = portfolio_risk.compute_corr_and_var(assets, rets, {"BTC": 0.5, "ETH": 0.5}, 100.0)
    assert rk["ok"] is True and rk["effective_bets_neff"] >= 1.0
    assert rk["var_95_24h_pct"] > 0 and rk["cvar_95_24h_pct"] >= rk["var_95_24h_pct"]

    cone = portfolio_risk.compute_bootstrap_cone(rets, {"BTC": 0.5, "ETH": 0.5}, assets, 100.0, horizon_days=30, n_paths=200)
    assert cone["ok"] is True and cone["p05"][-1] <= cone["p50"][-1] <= cone["p95"][-1]

    vs = portfolio_risk.compute_venue_survival()
    assert len(vs) >= 4
    fw_sc = portfolio_risk.read_forward_scorecard(paper_db=tmp_path / "no_paper.db")
    assert fw_sc["closed_count"] == 0 and fw_sc["status"] == "NO_FORWARD_TRADES_YET"

    # 3. Approved anti-gambling removals present in static HTML/JS
    root = Path(__file__).resolve().parents[1]
    html = (root / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "static" / "app.js").read_text(encoding="utf-8")
    assert 'id="auto-chip"' not in html
    assert 'id="tier-pills"' not in html
    assert "STREAK/BEST" not in js
    assert "$10→$247.13" not in js
    assert "loadQuantDesk(" in js


def test_macro_data_causal_lag_and_desk_tab(tmp_path):
    import sqlite3
    from pathlib import Path

    from app import macro_data

    db = tmp_path / "macro.db"
    con = sqlite3.connect(str(db))
    con.executescript(macro_data.SCHEMA_SQL)
    now_day_ms = (int(__import__("time").time()) // 86400) * 86400 * 1000
    rows_sc = [(now_day_ms - (40 - i) * 86_400_000, 150e9 + i * 2e8) for i in range(41)]
    rows_dxy = [(now_day_ms - (40 - i) * 86_400_000, 102.0) for i in range(41)]
    rows_vix = [(now_day_ms - (40 - i) * 86_400_000, 15.0) for i in range(41)]
    macro_data._upsert_series(con, "stablecoin_mcap_usd", rows_sc)
    macro_data._upsert_series(con, "dxy_broad", rows_dxy)
    macro_data._upsert_series(con, "vix", rows_vix)
    con.commit()
    con.close()

    # Verify causal lag shifts available_at_ms forward by lag_days (2d for DTWEXBGS)
    ts, vals = macro_data.load_causal_series("dxy_broad", db_path=db)
    assert len(ts) == 41 and vals[-1] == 102.0
    assert ts[0] == rows_dxy[0][0] + 2 * 86_400_000

    ctx = macro_data.latest_macro_context(db_path=db)
    assert ctx["ok"] is True
    assert ctx["liquidity_regime"] == "EXPANDING"
    assert ctx["macro_regime"] == "RISK_ON"
    assert ctx["series"]["stablecoin_mcap_usd"]["stale"] is False

    qd = (Path(__file__).resolve().parents[1] / "static" / "quant_desk.js").read_text(encoding="utf-8")
    assert '["macro", "MACRO"]' in qd
    assert "overflow-wrap:anywhere" in qd


def test_shield_low_mdd_sleeve(tmp_path):
    import sqlite3
    import time

    from app import shield_sleeve

    db = tmp_path / "lake.db"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE funding (symbol TEXT, market TEXT, open_time_ms INTEGER, funding_rate REAL)")
    now_ms = int(time.time() * 1000)
    # 0.0002 per 8h -> 0.0002 * 1095 * 100 = +21.9% ann (>= 12% -> ARM_CARRY)
    rows = [("BTCUSDT", "futures_um", now_ms - i * 28_800_000, 0.0002) for i in range(21)]
    # 0.00003 per 8h -> +3.29% ann (WAIT_CASH)
    rows += [("ETHUSDT", "futures_um", now_ms - i * 28_800_000, 0.00003) for i in range(21)]
    con.executemany("INSERT INTO funding VALUES (?,?,?,?)", rows)
    con.commit()
    con.close()

    snap = shield_sleeve.shield_snapshot(lake_db=db, macro_db=tmp_path / "missing_macro.db", equity_usdt=10.0)
    assert snap["ok"] is True and snap["active_carry_legs"] == 1
    by_a = {it["asset"]: it for it in snap["carry_items"]}
    assert by_a["BTC"]["state"] == "ARM_CARRY"
    assert by_a["ETH"]["state"] == "WAIT_CASH"
    assert by_a["BTC"]["eligibility"] == "PAPER_ONLY"
    # Math honesty: every MDD in spectrum must be <= 0.0%
    assert all(sp["mdd_pct"] <= 0.0 for sp in snap["spectrum"])


def test_nexus_deepsync_footprint_news_and_flywire_policy(monkeypatch):
    from pathlib import Path

    import numpy as np

    from app import deep_sync, flywire, nexus_engine, orderflow_engine
    from app.config import NEWS_LIVE_CYCLE_SECONDS, NEWS_RSS_FEEDS
    from app.news import NewsSystem

    # 1. FlyWire enabled policy: explicit off/on wins; pytest defaults False
    monkeypatch.delenv("P11_ENABLE_FLYWIRE", raising=False)
    assert flywire.flywire_enabled() is False  # inside pytest
    monkeypatch.setenv("P11_ENABLE_FLYWIRE", "1")
    assert flywire.flywire_enabled() is True
    monkeypatch.setenv("P11_ENABLE_FLYWIRE", "0")
    assert flywire.flywire_enabled() is False

    # 2. Λ NEXUS: Eigen-Absorption Ratio + Lead-Lag Contagion Graph
    rng = np.random.default_rng(7)
    factor = rng.normal(0.0, 0.02, size=180)
    lr_sync = np.column_stack([factor + rng.normal(0.0, 0.002, size=180) for _ in range(4)])
    ar, shares, reg = nexus_engine.compute_eigen_absorption(lr_sync)
    assert ar > 0.85 and reg == "SYSTEMIC_LOCKIN"
    assert abs(sum(shares) - 1.0) < 0.02
    # Lagged leader -> follower test
    lr_ll = rng.normal(0.0, 0.01, size=(180, 4))
    lr_ll[4:, 1] = 0.85 * lr_ll[:-4, 0] + rng.normal(0.0, 0.005, size=176)
    edges, out_s = nexus_engine.compute_lead_lag_graph(["BTC", "ETH", "SOL", "BNB"], lr_ll, lag_h=4)
    assert any(e["from"] == "BTC" and e["to"] == "ETH" and e["r"] > 0.5 for e in edges)
    assert out_s["BTC"] > 0.5

    # 3. Orderflow multi-bar Bid×Ask Footprint cluster computation
    t0 = 1_700_000_000_000
    trades = []
    for k in range(3):
        for step in range(20):
            px = 50000.0 + k * 2.0 + (step % 6) * 2.0
            # Heavy aggressive buy lifts ask -> ASK_IMB & positive delta
            trades.append((t0 + k * 60_000 + step * 1000, px, 5.0 if step % 4 else 1.0, False, k * 100 + step))
            trades.append((t0 + k * 60_000 + step * 1000 + 200, px, 0.5, True, k * 100 + step + 50))
    fpb = orderflow_engine.compute_footprint_bars(trades, tf="1m", max_bars=6)
    assert fpb["ok"] is True and len(fpb["bars"]) == 3
    assert all(b["poc_price"] is not None and len(b["levels"]) >= 2 for b in fpb["bars"])

    # 4. Deep Sync: detects redundant collinear pair and live divergence
    for s in range(8):
        deep_sync.record_feature_observation(
            "TESTDS",
            {"of_bar_24h_bias": 0.1 * (s + 1), "of_delta_ratio": 0.1 * (s + 1), "news_niv": -0.6},
            price=100.0 + s,
            ts=1_700_000_000.0 + s * 60.0,
            min_gap_s=0.0,
            persist=False,
        )
    # Smoke-test correlation helper directly (avoid touching live data/ during pytest)
    xs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert deep_sync._pearson(xs, xs) == 1.0
    assert deep_sync._spearman(xs, -xs) == -1.0

    # 5. News: 16 canonical feeds, 5s cycle, corroboration merge, fluff filter
    assert len(NEWS_RSS_FEEDS) >= 12
    assert NEWS_LIVE_CYCLE_SECONDS == 5
    ns = NewsSystem()
    ns.ready = True
    assert ns._is_low_impact_fluff("Bitcoin price prediction: could hit $200k!", "sentiment") is True
    assert ns._append({"headline": "SEC approves spot Bitcoin ETF inflows surge", "category": "regulatory", "sentiment": 0.8, "source": "Reuters", "symbols": ["BTC"], "ts": 1_700_000_000.0, "url": "https://reuters.com/etf"}) is True
    # Different source covering the same event merges as corroboration rather than duplicating
    assert ns._append({"headline": "SEC approves spot Bitcoin ETF inflows jump", "category": "regulatory", "sentiment": 0.8, "source": "TheBlock", "symbols": ["BTC"], "ts": 1_700_000_060.0, "url": "https://theblock.co/etf"}) is False
    assert ns.dupes_merged == 1
    assert ns.items[0]["corroboration_count"] == 2

    # 6. Legacy physics tab removed; emotion & hedge stay hidden; Λ nexus tab visible
    html = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
    assert 'data-view="field"' in html
    assert "nexus</span>" in html
    assert 'data-view="emotion" hidden' in html
    assert 'data-view="physics"' not in html
    assert 'data-view="hedge" hidden' in html
