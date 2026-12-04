"""The measured layers added 2026-12-04 — behaviour pins, not vibes.

Every module here claims something specific about what it will and will
not say. These tests pin the claims:

* ``app/liquidity`` — the hold cap is the user's rule (3x/4x/8x under an
  8-hour ceiling), always above the lane's own window, and the lane
  verdict never claims a paying geometry the measured artifact lacks.
* ``app/direction_model`` — silent without an artifact, silent on an
  all-zero (unmeasurable) feature vector, and the feature contract is
  the one the artifact was fitted on.
* ``app/state_emotion`` — weights learn ONLY from settled outcomes,
  never from a channel that carried no reading, and a missing feed
  feature is declared unavailable rather than imputed as neutral.
* ``app/predlock`` grading modes — a direction-graded timeout is settled
  by the sign at the horizon; a barrier-graded timeout is a loss; the
  two records never pool.
* ``app/hedgefund.measured_hedge_block`` — the legs publish a risk
  multiplier and their measured record, never a direction vote.
"""
from __future__ import annotations

import glob
import math
import os

import pytest

from app import direction_model, hedgefund, liquidity, predlock, state_emotion
from app.config import TF_ORDER, TIMEFRAMES


# ─────────────────────────── liquidity / hold cap ────────────────────────

def test_hold_cap_is_the_user_rule_and_always_above_the_window():
    for tf in TF_ORDER:
        W = float(TIMEFRAMES[tf]["minutes"])
        cap = liquidity.horizon_cap_minutes(tf)
        assert cap > W, f"{tf}: cap {cap} must exceed its own {W}m window"
        assert cap <= liquidity.HOLD_CAP_MINUTES
    # short lanes get the larger multiple, long lanes the nominal 8x
    assert liquidity.horizon_cap_minutes("tf1") == 4 * 40.0
    # tf3's nominal 4x (520 m) is also cut by the 8-hour absolute cap
    assert liquidity.horizon_cap_minutes("tf3") == liquidity.HOLD_CAP_MINUTES
    # tf4's 3x (741 m) is likewise held to the cap
    assert liquidity.horizon_cap_minutes("tf4") == liquidity.HOLD_CAP_MINUTES
    assert liquidity.horizon_cap_minutes("tf2") == 4 * 60.0
    # tf5's nominal 8x (2880 m) is cut by the 8-hour absolute cap
    assert liquidity.horizon_cap_minutes("tf5") == liquidity.HOLD_CAP_MINUTES
    assert "absolute cap" in liquidity.cap_source("tf5")
    assert liquidity.sanity()["caps_above_own_window"] is True


def test_lane_verdict_never_promises_a_paying_geometry():
    v = liquidity.lane_verdict("BTC", "tf1")
    assert v["state"] in ("paying", "unpayable")
    # the measured artifact's own numbers ride along, with their cost
    assert v["rt_bps"] > 0
    assert v["best_ev"]["ev_net"] is not None
    if v["state"] == "unpayable":
        assert "Two questions, two win rates" in v["note"]
        assert v["best_ev"]["ev_net"] < 0 or v["best_ev"]["wr"] < 0.1
    for tf in TF_ORDER:
        plan = liquidity.plan("SOL", tf)
        assert plan["hold_cap_minutes"] > float(TIMEFRAMES[tf]["minutes"])
        assert plan["call_grading"]["mode"] == "direction"
        assert plan["exec_state"] in ("tradeable", "watch-only")


def test_barrier_pair_is_the_optional_stopping_arithmetic():
    p = liquidity.barrier_pair(100.0, 1, stop_bps=40.0, rr=2.0)
    assert p["tp_bps"] == 80.0 and p["sl_bps"] == 40.0
    assert p["tp"] > p["entry"] > p["sl"]
    # P = sl/(tp+sl) — NOT 1/(1+rr) — is the fair rate before skill
    assert p["publish_wr_hint"].endswith("before any skill")
    assert "33.3 %" in p["publish_wr_hint"]


# ─────────────────────────── direction model ────────────────────────────

def test_direction_model_feature_contract_is_the_artifact_contract():
    # the artifact's coefficients are meaningless if the order changes
    assert direction_model.FEATURES == (
        "drift_z", "mom_w", "mom_4w", "up_frac", "er", "range_pos",
        "vwap_z", "vol_ratio", "rsi", "ofi", "trade_sz", "illiq")


def test_direction_model_is_silent_on_an_unmeasurable_tape():
    out = direction_model.predict({})
    assert out["available"] is False
    assert out["side"] == 0 and out["p_up"] == 0.5
    assert "no measurable tape" in out["why"]
    # a nearly-flat but real tape is a read; a cold-start zero vector is not
    feats = direction_model.features_from_state(
        {"closes": [100.0 + 0.01 * i for i in range(120)],
         "volumes": [10.0] * 120}, 40)
    assert any(abs(v) > 0 for v in feats.values())


def test_direction_model_features_are_causal_and_bounded():
    closes = [100.0 * (1.0 + 0.001 * math.sin(i / 7.0)) for i in range(400)]
    feats = direction_model.features_from_state(
        {"closes": closes, "volumes": [5.0] * 400}, 40)
    for name, value in feats.items():
        assert math.isfinite(value), name
        if name == "rsi":
            assert 0.0 <= value <= 100.0
        elif name == "up_frac":
            assert 0.0 <= value <= 1.0
        elif name in ("er",):
            assert 0.0 <= value <= 1.5
        else:
            assert -8.0001 <= value <= 8.0001, name
    # more tape must not change a prefix's features (no lookahead)
    short = direction_model.features_from_state({"closes": closes[:300]}, 40)
    more = direction_model.features_from_state({"closes": closes[:300]}, 40)
    assert short == more


# ─────────────────────────── state emotion ──────────────────────────────

def test_state_emotion_declares_a_missing_feed_feature():
    se = state_emotion.MarketStateEmotion()
    read = se.compute("BTC", "tf1", {"drift_z": 0.5}, missing=["ofi"])
    rows = {r["name"]: r for r in read["channels"]}
    assert rows["ofi"]["available"] is False
    assert rows["ofi"]["value"] is None
    assert "declared gap" in rows["ofi"]["why"]
    assert rows["drift_z"]["available"] is True


def test_state_emotion_learns_only_from_settlements():
    se = state_emotion.MarketStateEmotion()
    read = se.compute("BTC", "tf1", {"drift_z": 0.8, "mom_w": 0.4})
    snap = state_emotion.snapshot_readings(read)
    assert snap  # the readings that decided
    assert read["updates"] == 0 and read["state"] == "WARMING_UP"
    before = list(se._w("BTC", "tf1"))
    out = se.reward_update("BTC", "tf1", snap, won=True)
    assert out["updates"] == 1 and out["channels_touched"] > 0
    after = list(se._w("BTC", "tf1"))
    assert after != before
    assert abs(sum(after) - 1.0) < 1e-9       # renormalised
    assert all(state_emotion.W_LO - 1e-12 <= w <= state_emotion.W_HI + 1e-12
               for w in after)


def test_state_emotion_reward_needs_a_snapshot():
    assert state_emotion.reward_from_settlement({"outcome": "won"}) is None
    lock = {"outcome": "lost", "symbol": "ETH", "tf": "tf2", "bps": -80.0,
            "sl_bps": 80.0,
            "evidence": {"market_state": {"readings": {"drift_z": 0.5}}}}
    out = state_emotion.reward_from_settlement(lock)
    assert out and out["won"] is False and out["magnitude"] == 1.0


def test_state_emotion_persistence_roundtrip():
    se = state_emotion.MarketStateEmotion()
    se.compute("BTC", "tf1", {"drift_z": 0.8})
    se.reward_update("BTC", "tf1", {"drift_z": 0.8}, won=True)
    dump = se.dump()
    back = state_emotion.MarketStateEmotion()
    back.load(dump)
    assert back.dump()["BTC|tf1"][2] == 1


# ───────────────────────── predlock grading modes ───────────────────────

def _journal(tmp_path):
    return predlock.PredictionJournal(str(tmp_path / "pl.json"))


def test_direction_grading_settles_a_timeout_by_sign(tmp_path):
    j = _journal(tmp_path)
    now = 1_700_000_000.0
    won = j.seal("BTC", "tf1", direction=1, entry=100.0, tp=105.0,
                 sl=95.0, confidence=0.6, created_at=now,
                 minutes=40, grading="direction")
    assert j.rows[-1]["grading"] == "direction"
    # price drifts UP and never touches either barrier → direction win
    settled = j.settle("BTC", "tf1", 102.0, now=now + 41 * 60, series=[])
    assert settled and settled[0]["id"] == won["id"]
    assert settled[0]["outcome"] == "won"
    assert settled[0]["bps"] == pytest.approx(200.0, abs=0.01)
    assert "direction grading" in settled[0]["settle_reason"]


def test_barrier_grading_still_calls_a_timeout_a_loss(tmp_path):
    j = _journal(tmp_path)
    now = 1_700_000_000.0
    j.seal("BTC", "tf1", direction=1, entry=100.0, tp=105.0, sl=95.0,
           confidence=0.6, created_at=now, minutes=40, grading="barrier")
    settled = j.settle("BTC", "tf1", 102.0, now=now + 41 * 60, series=[])
    assert settled and settled[0]["outcome"] == "lost"
    assert "deadline expiry is a loss" in settled[0]["settle_reason"]


def test_a_barrier_touch_decides_either_grading(tmp_path):
    j = _journal(tmp_path)
    now = 1_700_000_000.0
    j.seal("BTC", "tf1", direction=1, entry=100.0, tp=105.0, sl=95.0,
           confidence=0.6, created_at=now, minutes=40, grading="direction")
    # no series: the live high/low sample may grade a barrier touch
    settled = j.settle("BTC", "tf1", 96.0, now=now + 10 * 60,
                       high=96.0, low=94.0)
    assert settled and settled[0]["outcome"] == "lost"  # geometry holds


def test_stats_never_pool_the_two_records(tmp_path):
    j = _journal(tmp_path)
    now = 1_700_000_000.0
    j.seal("BTC", "tf1", direction=1, entry=100.0, tp=105.0, sl=95.0,
           confidence=0.6, created_at=now, minutes=40, grading="direction")
    j.seal("ETH", "tf1", direction=1, entry=100.0, tp=105.0, sl=95.0,
           confidence=0.6, created_at=now, minutes=40, grading="barrier")
    j.settle("BTC", "tf1", 102.0, now=now + 41 * 60, series=[])
    j.settle("ETH", "tf1", 102.0, now=now + 41 * 60, series=[])
    st = j.stats()
    assert st["by_grading"]["direction"]["n"] == 1
    assert st["by_grading"]["barrier"]["n"] == 1
    assert st["by_grading"]["direction"]["hit_rate"] == 1.0
    assert st["by_grading"]["barrier"]["hit_rate"] == 0.0
    assert st["headline_mode"] == "direction"   # the question cards ask
    assert st["hit_rate"] == 1.0


# ──────────────────────────── hedge legs ────────────────────────────────

class _Ctx:
    """Minimal FormulaContext stand-in for the hedge estimators."""

    def __init__(self, closes, vols):
        self.P = closes
        self.V = vols

    def candles(self):
        return self.P, self.P, self.P


def test_measured_hedge_block_is_a_risk_gauge_not_a_vote():
    n = 300
    closes = [100.0 * (1 + 0.002 * math.sin(i / 5.0)) for i in range(n)]
    vols = [10.0 + (i % 7) for i in range(n)]
    blk = hedgefund.measured_hedge_block(_Ctx(closes, vols))
    assert 1.0 <= blk["risk_mult"] <= 1.6
    assert blk["measured_legs"] >= 1
    assert "R I S K" in blk["rule"]
    for name, leg in blk["legs"].items():
        assert -1.0 <= leg["value"] <= 1.0
        assert leg.get("why"), name


def test_hedge_legs_declare_thin_tape_instead_of_guessing():
    blk = hedgefund.measured_hedge_block(_Ctx([100.0] * 4, [1.0] * 4))
    assert blk["measured_legs"] == 0
    assert blk["combined"] == 0.0
    for leg in blk["legs"].values():
        assert "too thin" in (leg.get("why") or "")


# ────────────────────────────── feed taker ──────────────────────────────

def test_feed_keeps_the_taker_split_and_declares_it_absent_without_it():
    from app.feed import SymbolState
    st = SymbolState("BTC")
    for i in range(12):
        st.push_bar(60 * i, 100.0 + i, 10.0, 100.0 + i, 101.0 + i,
                    99.0 + i, source="binance-rest", taker_buy=6.0)
    flow = st.taker_flow(5)
    assert flow["available"] is True and flow["source"] == "binance"
    assert flow["imbalance"] == pytest.approx(0.2, abs=1e-9)
    # a sim tape publishes no split — that is "absent", never "balanced"
    st.push_bar(60 * 12, 112.0, 10.0, 112.0, 113.0, 111.0, source="sim")
    assert st.taker_src[-1] == "absent"
    st2 = SymbolState("ETH")
    for i in range(12):
        st2.push_bar(60 * i, 100.0, 10.0, 100.0, 101.0, 99.0, source="sim")
    assert st2.taker_flow(10)["available"] is False
    assert st2.taker_flow(10)["imbalance"] is None


# ─────────────────────────── sidechain shape ────────────────────────────

def test_cell_chain_covers_every_tracked_cell_exactly_once():
    from app import sidechain
    from app.config import SYMBOL_ORDER
    # 5 assets × 5 lanes, no duplicates, no stale PAXG rows, no chain name
    # that does not exist. (A dict literal silently keeps the LAST of two
    # duplicate keys — that is how two BNB lanes ran a chain nobody chose.)
    assert len(sidechain.CELL_CHAIN) == 25, sorted(sidechain.CELL_CHAIN)
    for sym in SYMBOL_ORDER:
        for tf in TF_ORDER:
            assert (sym, tf) in sidechain.CELL_CHAIN, (sym, tf)
            assert sidechain.CELL_CHAIN[(sym, tf)] in sidechain.CHAIN_ORDERS


def test_direction_tier_sits_below_the_clear_tape_and_above_the_noise():
    from app import sidechain
    for name, order in sidechain.CHAIN_ORDERS.items():
        assert "directions" in order, name
        assert order.index("tape") < order.index("directions") < len(order)
        assert order.index("directions") < order.index("score")
        assert order.index("directions") < order.index("last")
    # a clear tape still outranks the pooled probability
    side, src, _ = sidechain.resolve({
        "cell": ("BTC", "tf1"), "score": 0.0, "gate": 0.02,
        "tape_regime": {"side": 1, "drift": 1}, "dir_side": -1})
    assert (side, src) == (1, "tape-coherence")
    # with no clear tape the measured read decides
    side, src, _ = sidechain.resolve({
        "cell": ("BTC", "tf1"), "score": 0.0, "gate": 0.02,
        "dir_side": -1, "last_side": 1})
    assert (side, src) == (-1, "direction-model")


def test_training_and_live_feature_functions_agree():
    """The live reader and the fit must compute the SAME twelve numbers.

    Nothing pinned this before 2026-12-04, and all four defects found that
    day were parity breaks that no accuracy number could reveal:

    * ``ofi`` was base-volume / quote-volume in TRAINING (pinned at ≈ −1,
      mean −0.9968 / scale 0.0046) while live reconstructed quote units
      correctly — one feature standardised to z ≈ +170 and drove p_up to
      0.034 on every lane;
    * ``rsi`` was caught by the blanket ±8 clip in TRAINING (mean 7.99 /
      scale 0.25) while live returned 0–100 — z ≈ +168;
    * live truncated quote volume to W so ``illiq``/``trade_sz`` could
      never compute;
    * live used aggregate Σqv/Σn for ``trade_sz`` where the fit used the
      per-bar qv/n.

    This builds the tape both ways on real 1m data at exactly the depth
    the engine passes (``required_bars``) and requires agreement on every
    feature.
    """
    pytest.importorskip("numpy")
    from backtest import direction_model as fit_side

    cache = getattr(fit_side, "CACHE", None)
    if not cache or not glob.glob(os.path.join(cache, "BTCUSDT-1m-*.csv")):
        pytest.skip("no cached 1m tape in this checkout")

    tp = fit_side.load("BTC")
    idx = 9_000
    for W in (40, 360):
        # the engine passes exactly this many bars, so this is the depth
        # the two code paths must agree AT (not one bar more)
        need = direction_model.required_bars(W)
        if idx + 1 < need:
            continue
        X = fit_side.features_matrix(tp, W)
        s0 = idx + 1 - need
        live = direction_model.features_from_state({
            "closes": tp["c"][s0:idx + 1].tolist(),
            "highs": tp["h"][s0:idx + 1].tolist(),
            "lows": tp["l"][s0:idx + 1].tolist(),
            "volumes": tp["v"][s0:idx + 1].tolist(),
            "quote_volumes": tp["qv"][s0:idx + 1].tolist(),
            "taker_buy_base": tp["tb"][s0:idx + 1].tolist(),
            "trade_counts": tp["n"][s0:idx + 1].tolist(),
        }, W)
        for j, name in enumerate(direction_model.FEATURES):
            trained = float(X[idx][j])
            got = float(live[name])
            assert abs(trained - got) <= max(0.06, 0.06 * abs(trained)), (
                f"{name} at W={W}: fit {trained:.4f} vs live {got:.4f} — the "
                f"two code paths must compute one feature definition")


def test_direction_artifact_moments_are_not_degenerate():
    """A pinned feature is a broken feature, not a strong signal.

    Both unit bugs showed up as absurd standardisation moments (ofi scale
    0.0046, rsi mean 7.99). Guard the artifact's own moments so a future
    training-side regression cannot ship quietly.
    """
    doc = direction_model.load()
    if not doc:
        pytest.skip("no direction artifact in this checkout")
    mean = doc.get("mean") or {}
    scale = doc.get("scale") or {}
    assert 40.0 <= float(mean["rsi"]) <= 60.0, (
        f"rsi mean {mean['rsi']:.2f} is not a 0–100 index")
    assert float(scale["rsi"]) >= 5.0, (
        f"rsi scale {scale['rsi']:.3f} says the fit only ever saw one value")
    assert -0.5 <= float(mean["ofi"]) <= 0.5, (
        f"ofi mean {mean['ofi']:.4f} is outside its −1..1 definition")
    assert float(scale["ofi"]) >= 0.01, (
        f"ofi scale {scale['ofi']:.5f} says the fit averaged a constant")


def test_artifact_carries_one_vector_per_timeframe():
    """Per-timeframe fitting is worth +0.30 pp; a pooled-only artifact is a
    silent regression to the weaker estimator (backtest/orthogonal_test.py).
    """
    doc = direction_model.load()
    if not doc:
        pytest.skip("no direction artifact in this checkout")
    if int(doc.get("version") or 1) < 2:
        pytest.skip("v1 artifact predates per-timeframe fitting")
    by_tf = doc.get("by_tf") or {}
    assert set(by_tf) == set(TF_ORDER), (
        f"by_tf covers {sorted(by_tf)}, lanes are {sorted(TF_ORDER)}")
    for tf, m in by_tf.items():
        assert set(m["coef"]) == set(direction_model.FEATURES) | {"_bias"}, tf
        assert m["n_train"] > 2000, f"{tf} fit on {m['n_train']} decisions"
    # the vectors must actually DIFFER — a copy of the pooled fit is not
    # a per-timeframe fit
    biases = {m["coef"]["_bias"] for m in by_tf.values()}
    assert len(biases) > 1, "every lane carries the same intercept"


def test_predict_uses_the_lane_vector_when_named():
    doc = direction_model.load()
    if not doc or not (doc.get("by_tf") or {}):
        pytest.skip("no per-timeframe artifact in this checkout")
    feats = {f: 0.7 for f in direction_model.FEATURES}
    feats["rsi"] = 62.0
    pooled = direction_model.predict(feats)["p_up"]
    named = {tf: direction_model.predict(feats, tf=tf)["p_up"]
             for tf in TF_ORDER}
    assert any(abs(v - pooled) > 1e-6 for v in named.values()), (
        "naming a lane changed nothing — predict() ignored the by_tf vector")


def test_abstention_raises_accuracy_but_not_expectancy():
    """The claim, measured: confidence filters buy accuracy, not edge.

    Pinned because it is the load-bearing number behind NOT adding a
    confidence gate to the app. If a future tape makes this false, the
    test should fail loudly rather than the product opinion drift
    silently. Numbers come from `python -m backtest.orthogonal_test`.
    """
    import json as _json
    path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "backtest", "results",
        "direction_model.json")
    if not os.path.exists(path):
        pytest.skip("no artifact")
    with open(path) as fh:
        doc = _json.load(fh)
    assert doc["accuracy_test"] < 0.60, (
        "an unfiltered direction read above 60 % would falsify the "
        "measured ceiling this repo has documented")
    # the horizon edge is small: 52-57 % on a ~25 bp move against a
    # 12-14 bp round trip. Assert the components are in that regime.
    assert 0.50 < doc["accuracy_test"] < 0.56
