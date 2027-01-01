"""Phase 3 — one lock snapshot, live R:R, negative-EV label, standby truth.

Exact-equality tests: the ratio is recomputed from (entry, tp, sl) and must
equal the explainer's ratio and the snapshot's own label for BUY and SELL.
"""
from __future__ import annotations

import re

import pytest

from app.lock_snapshot import LockSnapshot, tp_warnings
from app.verdict import worth_the_trade

BUY = {"lock_id": "lock-buy-1", "side": "BUY", "entry": 100.0, "tp": 102.0, "sl": 99.0}
SELL = {"lock_id": "lock-sell-1", "side": "SELL", "entry": 100.0, "tp": 98.0, "sl": 101.0}


# ── 1. one immutable snapshot, TP:SL recomputed (never typed) ──────────
@pytest.mark.parametrize("pair", [BUY, SELL])
def test_ratio_is_exact_from_entry_tp_sl(pair):
    s = LockSnapshot.build(**pair)
    assert s is not None
    assert s.ratio() == abs(pair["tp"] - pair["entry"]) / abs(pair["entry"] - pair["sl"])
    assert s.ratio() == 2.0
    assert s.ratio_label() == "2.00:1"


def test_non_2_to_1_pair_is_not_printed_as_2():
    s = LockSnapshot.build(lock_id="x", side="BUY", entry=100.0, tp=101.61, sl=99.0)
    assert s.ratio_label() == "1.61:1"  # reward 1.61 / risk 1.00, from the prices


def test_snapshot_rejects_wrong_side_and_zero_risk():
    assert LockSnapshot.build(lock_id="x", side="BUY", entry=100, tp=98, sl=99) is None
    assert LockSnapshot.build(lock_id="x", side="SELL", entry=100, tp=98, sl=99) is None
    assert LockSnapshot.build(lock_id="x", side="BUY", entry=100, tp=101, sl=100) is None
    assert LockSnapshot.build(lock_id="x", side="FLAT", entry=100, tp=101, sl=99) is None


@pytest.mark.parametrize("pair", [BUY, SELL])
def test_explainer_ratio_equals_snapshot_ratio(pair):
    from app.explainer import _tp_sl_block
    snap = LockSnapshot.build(**pair)
    ctx = {"source": "analyse lock", "lock_id": pair["lock_id"],
           "lock_status": "locked", "direction": 1 if pair["side"] == "BUY" else -1,
           "entry": pair["entry"], "tp": pair["tp"], "sl": pair["sl"],
           "tps": [{"k": 1, "minutes": 60, "level": pair["tp"]}]}
    text = _tp_sl_block(ctx)
    # the CONTRACT pair's measured ratio, named for the horizon rung
    assert f"CONTRACT ratio TP4 (60m):SL = {snap.ratio():.2f}" in text
    assert "ACTUAL ratio" not in text
    # and the first tracked rung's interim R (derived from the sealed pair)
    m = re.search(r"TP1 \((\d+)m\) interim R = (-?[\d.]+)", text)
    assert m and int(m.group(1)) > 0, text


# ── 2. locked vs live R:R, drift warning, 0.01 BTC preview ─────────────
def test_live_r_and_drift_warning_below_1R():
    s = LockSnapshot.build(**BUY)               # entry 100, tp 102, sl 99
    assert s.r_live(100.0) == 2.0               # at the locked entry
    assert s.r_live(101.5) == pytest.approx(0.5 / 2.5)   # spot near TP
    warns = tp_warnings(s, 101.5)
    assert any("drift" in w and "1.0R" in w for w in warns)
    assert tp_warnings(s, 100.0) == []
    assert any("STALE" in w for w in tp_warnings(s, 100.0, stale=True))


def test_pnl_preview_0_01_btc_locked_and_spot():
    s = LockSnapshot.build(**BUY)
    p = s.pnl_preview(101.0)
    assert p["qty"] == 0.01
    assert p["locked"]["tp_pnl"] == 0.02 and p["locked"]["sl_pnl"] == -0.01
    assert p["spot"]["tp_pnl"] == 0.01 and p["spot"]["sl_pnl"] == -0.02


def test_sell_pnl_sign_and_r_live():
    s = LockSnapshot.build(**SELL)              # entry 100, tp 98, sl 101
    assert s.r_live(100.0) == 2.0
    assert s.pnl_preview(None)["spot"] is None
    assert s.pnl_preview(None)["locked"]["tp_pnl"] == 0.02


# ── 3. negative replay EV never prints WORTH IT ─────────────────────────
def _worth(**kw):
    base = {"direction": 1, "confidence": 0.7, "entry": 100.0, "tp": 102.0, "sl": 99.0,
                "ratio": 2.0, "round_trip_bps": 0.0, "strength": 0.7, "gate_ok": True,
                "recheck_passed": True, "levels_ok": True, "abstention_enabled": False}
    base.update(kw)
    return worth_the_trade(**base)


def test_negative_replay_ev_is_not_worth_it():
    w = _worth(exp_bps=-7.4, exp_n=25)
    assert w["worth"] is False
    assert w["ev_negative"] is True
    assert w["label"] == "⚠ NEGATIVE REPLAY EV (-7.4 bp) — theoretical 2.00:1 only"
    assert "WORTH IT" not in w["label"].replace("NOT WORTH IT", "")


def test_negative_replay_ev_small_sample_still_flagged():
    w = _worth(exp_bps=-0.5, exp_n=3)
    assert w["ev_negative"] is True and w["worth"] is False


def test_positive_or_unmeasured_ev_keeps_normal_label():
    w = _worth(exp_bps=None, exp_n=0)
    assert w["ev_negative"] is False
    assert "NEGATIVE" not in w["label"]
    w2 = _worth(exp_bps=4.0, exp_n=40)
    assert w2["ev_negative"] is False and "⚠" not in w2["label"]


def test_theoretical_ratio_in_label_follows_geometry():
    w = _worth(exp_bps=-3.0, exp_n=30, ratio=1.61)
    assert w["label"].endswith("theoretical 1.61:1 only")


# ── card LockSnapshot ≡ the four WHY views (final-gate item a) ─────────
def test_final_stage_reconciles_lock_snapshot_to_the_journal_lock(tmp_path):
    """The "final" stage snapshot must carry the SAME (lock_id, side,
    entry, tp, sl, ratio) the WHY panels print from the journal — even
    when the press's own levels differ from the sealed lock (a re-press
    inside an already-locked window: "levels as sealed" everywhere)."""
    from app.predlock import PredictionJournal
    from tests.test_engine import make_engine, run

    engine, _feed, _e = make_engine()
    engine.predlocks = PredictionJournal(path=str(tmp_path / "pl.json"))
    engine.predlocks.rows = [{
        "id": "pl-7bdeae71b439", "symbol": "BTC", "tf": "tf2",
        "minutes": 120, "direction": -1,
        "entry": 72630.021423, "tp": 70617.139424, "sl": 73636.462422,
        "confidence": 0.7, "status": "lost", "created_at": 1797826436.34,
    }]
    # the press's OWN unsealed pair (a later re-press in the same window)
    unsealed = LockSnapshot.build(lock_id=None, side="SELL",
                                  entry=73718.368621, tp=71786.283899,
                                  sl=74684.410982)
    assert unsealed is not None
    final = {"lock_snapshot": unsealed.to_dict(spot=74198.66)}
    job = {"stages": [], "symbol": "BTC", "tf": "tf2",
           "request_id": "req-1"}
    run(engine._emit_stage(job, "final", "done", 0.0, 0.1, "x", final))
    snap = final["lock_snapshot"]
    # identical to what the four WHY views print (the overlay row)
    assert snap["lock_id"] == "pl-7bdeae71b439"
    assert snap["side"] == "SELL"
    assert abs(snap["entry"] - 72630.021423) < 1e-6
    assert abs(snap["tp"] - 70617.139424) < 1e-6
    assert abs(snap["sl"] - 73636.462422) < 1e-6
    assert abs(snap["ratio"] - 2.0) < 0.01
    # the unsealed re-press pair is gone from the snapshot
    assert snap["entry"] != 73718.368621


def test_final_stage_keeps_call_snapshot_when_no_journal_lock(tmp_path):
    from app.predlock import PredictionJournal
    from tests.test_engine import make_engine, run

    engine, _feed, _e = make_engine()
    engine.predlocks = PredictionJournal(path=str(tmp_path / "pl.json"))
    engine.predlocks.rows = []
    own = LockSnapshot.build(lock_id=None, side="SELL",
                             entry=100.0, tp=98.0, sl=101.0)
    final = {"lock_snapshot": own.to_dict()}
    job = {"stages": [], "symbol": "BTC", "tf": "tf2",
           "request_id": "req-2"}
    run(engine._emit_stage(job, "final", "done", 0.0, 0.1, "x", final))
    # no journal row → the press's own snapshot stands (labelled periodic)
    assert final["lock_snapshot"] == own.to_dict()
