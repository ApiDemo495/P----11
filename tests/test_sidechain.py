# tests/test_sidechain.py
"""The deep-contradiction cleanup (user, 2026-11-29: "there is too much
contradictions in the code").

A window's side used to be decided up to five times by writers that could
all disagree (inline chain, hysteresis, impulse rescue, forward rescue,
then _direction_ladder overwriting everything). The cleanup made
app/sidechain.resolve the ONE resolution: a strict total order over
evidence tiers where the first tier holding evidence decides and nothing
below it may re-flip. These tests pin that invariant.
"""
import pytest

from app.sidechain import ORDER, SOURCE, resolve


@pytest.fixture()
def plain_engine():
    from test_engine import DummyFeed
    from app.engine import PredictionEngine

    async def emit(msg):
        pass

    feed = DummyFeed()
    engine = PredictionEngine(feed, emit)

    class H:
        pass

    h = H()
    h.engine, h.feed = engine, feed
    from conftest import run_sync
    run_sync(feed.start())
    return h


def _ev(**kw):
    e = {"score": 0.0, "gate": 0.02, "conf": 0.5, "lock": 0,
         "last_side": 1}
    e.update(kw)
    return e


def test_chain_is_a_strict_total_order():
    """The deciding tier's side IS the outcome; later tiers never move it."""
    # v4 (2026-11-29): "score" sits BELOW the measured tiers — silent
    # higher tiers here, so the confident score decides and the tiers
    # below it (all disagreeing) must not move it
    e = _ev(score=0.5, fwd_side=-1, fwd_edge=-0.4, imp_side=-1, imp_conf=0.9,
            brain_side=-1, brain_str=0.9, lean=-1.0, last_side=-1,
            order=("tape", "meta", "score", "score_weak", "lock", "last"))
    side, src, trace = resolve(e)
    assert side == 1 and src == SOURCE["score"]
    # the trace is the full precedence walk, in order
    tiers = [t["tier"] for t in trace]
    assert tiers[: len(tiers)] == [t for t in ORDER if t in tiers]
    # and the shipped order really does put score below the measured
    # tiers (the v4 sweep demotion — backtest/wr_sweep.md)
    assert ORDER.index("score") > ORDER.index("brain")
    assert ORDER.index("score") > ORDER.index("trend_fade")


def test_weak_score_passes_to_measured_tiers():
    # below the noise floor -> the score does not decide
    side, src, _ = resolve(_ev(score=0.005, imp_side=-1, imp_conf=0.4))
    assert side == -1 and src == SOURCE["impulse"]
    # a whispered score (low confidence) is not a decision either
    side, src, _ = resolve(_ev(score=0.5, conf=0.01, fwd_side=-1,
                               fwd_edge=-0.3))
    assert side == -1 and src == SOURCE["forward"]
    # hysteresis folded in: a merely-weak flip of the lock is not a
    # decision — the lock holds
    side, src, _ = resolve(_ev(score=0.025, conf=0.5, lock=-1))
    assert side == -1 and src == SOURCE["lock"]


def test_rescue_labels_are_stable_api():
    """impulse-rescue / forward-rescue strings survive the cleanup."""
    # v4: the impulse tier is ABOVE the score tier — a confident score
    # contradicted by a measured impulse state is the rescue case, and
    # the impulse side wins (the engine prints the contradiction
    # disclosure: "a RESCUE means the measured state MOVED the side")
    side, src, _ = resolve(_ev(score=-0.5, imp_side=1, imp_conf=0.4))
    assert side == 1 and src == "impulse-rescue"
    side, src, _ = resolve(_ev(score=0.001, imp_side=1, imp_conf=0.4))
    assert src == "impulse-rescue"
    side, src, _ = resolve(_ev(score=0.001, fwd_side=1, fwd_edge=0.3))
    assert src == "forward-rescue"
    # with every measured tier silent, a confident score still decides
    side, src, _ = resolve(_ev(score=-0.5, conf=0.9))
    assert side == -1 and src == "fused-score"


def test_sell_on_the_bare_score_sign_needs_more_evidence():
    """v4 asymmetry (user 2026-11-29: "i am on loosing streak"): the
    score family's shorts won 38-43% while its longs won 53-57% on the
    continuous tape — a SELL resting on the score sign alone must clear
    SELL_EVIDENCE_MULT x the noise floor. A clear downtrend still sells
    (tape-coherence, tests/test_tape_regime.py)."""
    from app.sidechain import SELL_EVIDENCE_MULT
    assert SELL_EVIDENCE_MULT >= 1.5
    # 1.25x gate of negative score: not enough for a SELL anywhere in
    # the score family — it falls through to the measured tail
    e = _ev(score=-0.025, conf=0.9)     # gate 0.02 -> 1.25x
    side, src, trace = resolve(e)
    assert src not in ("fused-score", "weak-fused-score")
    assert side == 1                    # last_side fallback, never flat
    # the SAME asymmetry in the weak tail: a below-gate positive still
    # absorbs as BUY, a below-gate negative must not publish SELL
    e = _ev(score=0.015, conf=0.9)
    side, src, _ = resolve(e)
    assert side == 1 and src == "weak-fused-score"
    e = _ev(score=-0.015, conf=0.9)
    side, src, _ = resolve(e)
    assert side == 1 and src == "noise-gate fallback"
    # and 1.5x+ of negative score still publishes SELL
    e = _ev(score=-0.031, conf=0.9)
    side, src, _ = resolve(e)
    assert side == -1 and src == "fused-score"


def test_measured_tiers_decide_before_the_fused_score():
    """v4 demotion (backtest/wr_sweep.md: score-below-trend_fade was the
    best variant on train AND test at 2:1): even a CONFIDENT fused
    score does not pre-empt the measured fade of the chase."""
    e = _ev(score=0.5, conf=0.9, trend_sign=-1,
            tape_regime={"regime": "fluctuating", "side": 0,
                         "strength": 0.2})
    side, src, _ = resolve(e)
    assert side == 1 and src == "trend-fade"


def test_coin_flip_is_the_last_resort_and_never_flat():
    side, src, trace = resolve(_ev(score=0.0, last_side=-1))
    assert side == -1 and src == SOURCE["last"]
    assert trace[-1]["tier"] == "last"
    side, src, _ = resolve(_ev(score=0.0))
    assert side in (1, -1)       # never 0


def test_engine_decides_exactly_once_per_compute(plain_engine):
    """The second ladder call is gone: one compute = one chain run."""
    eng = plain_engine.engine
    eng.score_hist.clear()
    eng.compute_asset("BTC", False)
    grows = [len(v) for v in eng.score_hist.values()]
    assert grows and all(g == 1 for g in grows), grows
    res = eng.compute_asset("BTC", False)["tf1"]
    assert res["direction"] in (-1, 1)
    lad = res.get("ladder") or {}
    assert lad.get("trace"), lad
    assert lad.get("source"), lad
    # the published side's provenance is the chain's deciding tier
    tiers = {t["tier"] for t in lad["trace"] if t.get("side")}
    assert tiers, lad["trace"]


def test_mandate_mask_is_named_when_it_moves_the_side(plain_engine):
    """A side flipped by the per-cell policy says so — it must never
    print the chain's evidence as if the chain had said this."""
    import app.mandate_cfg as mcfg
    eng = plain_engine.engine
    real_rule = mcfg.direction_rule
    real_apply = mcfg.apply_direction
    try:
        mcfg.direction_rule = lambda s, t: "fade"
        mcfg.apply_direction = lambda s, tf, raw, x, feed: -raw
        res = eng.compute_asset("BTC", False)["tf1"]
        if res["direction"] != res["direction_raw"]:
            assert str(res.get("direction_source", "")).startswith("mandate:")
            mf = res.get("mandate_flip") or {}
            assert mf.get("from") == res["direction_raw"]
            assert mf.get("to") == res["direction"]
    finally:
        mcfg.direction_rule = real_rule
        mcfg.apply_direction = real_apply
