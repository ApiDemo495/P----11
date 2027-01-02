# tests/test_tape_regime.py
"""Tape coherence (user 2026-11-29: "it doesn't know about fluctuations
... it doesn't see price action it give buy signal on a clear sell
side").

Three invariants, tested end to end where the user feels them:

1. ``app/tape_regime.py`` classifies a one-way tape as CLEAR (who owns
   it) and a whipsaw tape as FLUCTUATING;
2. the side chain's coherence tier makes a clear tape own the call —
   no score, fade or rescue tier may publish the opposite side;
3. the mandate mask (fade_prev / hold policy / RSI flips) never
   publishes against a clear tape — its mean-reversion rules are
   fluctuation plays (backtest/tape_regime_audit.md).
"""
import time

import pytest

from app import tape_regime
from app.sidechain import SOURCE, resolve


def _series(n, step, start=100.0, noise=0.0):
    out = []
    p = start
    for i in range(n + 1):
        out.append(p)
        p = p * (1.0 + step) if step > 0 else p * (1.0 + step)
    return out


def _whipsaw(n, amp=0.02, start=100.0):
    out = [start]
    for i in range(n):
        out.append(out[-1] * (1.0 + (amp if i % 2 == 0 else -amp)))
    return out


# ─────────────────────────────── the tape reader
def test_read_clear_downtrend():
    c = _series(40, -0.004)
    r = tape_regime.read(c)
    assert r["regime"] == "trend_down"
    assert r["side"] == -1
    assert r["strength"] >= tape_regime.CLEAR_MIN
    assert "downtrend" in r["label"]


def test_read_clear_uptrend():
    r = tape_regime.read(_series(40, 0.004))
    assert r["regime"] == "trend_up"
    assert r["side"] == 1


def test_read_whipsaw_has_no_owner():
    r = tape_regime.read(_whipsaw(60))
    assert r["side"] == 0
    assert r["regime"] in ("fluctuating", "quiet")
    assert r["regime"] != "trend_up" and r["regime"] != "trend_down"


def test_read_thin_tape_is_quiet():
    r = tape_regime.read(_series(5, -0.01))
    assert r["regime"] == "quiet"
    assert r["side"] == 0


# ─────────────────────────────── the chain: coherence
def _ev(**kw):
    e = {"score": 0.0, "gate": 0.02, "conf": 0.5, "lock": 0,
         "last_side": 1}
    e.update(kw)
    return e


def test_no_buy_on_a_clear_sell_side():
    """THE user bug: every evidence tier says BUY, the tape is clearly
    falling — the published call must be SELL."""
    tape = tape_regime.read(_series(40, -0.004))
    assert tape["side"] == -1
    e = _ev(score=0.5, conf=0.9, fwd_side=1, fwd_edge=0.5, imp_side=1,
            imp_conf=0.9, brain_side=1, brain_str=0.9, lean=2.0,
            edge_side=1, trend_sign=1, last_side=1, tape_regime=tape)
    side, src, trace = resolve(e)
    assert side == -1
    assert src == SOURCE["tape"] == "tape-coherence"
    assert trace[0]["tier"] == "tape" and trace[0]["side"] == -1


def test_no_sell_on_a_clear_buy_side():
    tape = tape_regime.read(_series(40, 0.004))
    e = _ev(score=-0.5, conf=0.9, fwd_side=-1, fwd_edge=0.5, imp_side=-1,
            imp_conf=0.9, brain_side=-1, brain_str=0.9, lean=-2.0,
            edge_side=-1, trend_sign=-1, last_side=-1, tape_regime=tape)
    side, src, _ = resolve(e)
    assert side == 1 and src == "tape-coherence"


def test_fade_is_a_fluctuation_play():
    """In a fluctuating tape the measured fade of the chase stands; in a
    (not-yet-clear) trend-flavoured tape it must never print the
    opposite side."""
    chop = tape_regime.read(_whipsaw(60))
    assert chop["side"] == 0
    e = _ev(trend_sign=-1, tape_regime=chop,
            order=("trend_fade", "last"))
    side, src, trace = resolve(e)
    assert trace[0]["side"] == 1      # fade of the down-chase = BUY
    assert side == 1
    # same chase, trend-flavoured tape: the fade does NOT fire
    e = _ev(trend_sign=-1,
            tape_regime={"regime": "trend_down", "side": 0, "strength": .4},
            order=("trend_fade", "last"))
    side, src, trace = resolve(e)
    assert trace[0]["side"] == 0
    assert side == 1 and src == SOURCE["last"]   # fell through, never flat


def test_fade_still_works_when_tape_evidence_is_absent():
    """Offline replays (wr_matrix capture rows) carry no tape read —
    the measured legacy behaviour stands there."""
    e = _ev(trend_sign=-1, order=("trend_fade", "last"))
    side, src, trace = resolve(e)
    assert trace[0]["side"] == 1


# ─────────────────────────────── end to end through the engine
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


def test_engine_clear_downtrend_publishes_sell_everywhere(plain_engine):
    """The user's scenario, end to end: a clearly falling tape must
    never come back as BUY on any tf."""
    import random
    eng, feed = plain_engine.engine, plain_engine.feed
    rng = random.Random(7)
    st = feed.states["BTC"]
    n = len(st.closes)
    # overwrite the TAIL with a long, noisy decline: 400 bars cover
    # even the longest window (tf5 = 360 bars), so every cell's tape
    # read sees a clear downtrend — the user's "clear sell side"
    for i in range(n - 400, n):
        fall = 68000.0 * (1.0 - 0.0005) ** (i - (n - 400)) \
            * (1.0 + rng.gauss(0, 0.0004))
        st.closes[i] = fall
        st.highs[i] = fall * 1.0008
        st.lows[i] = fall * 0.9992
        st.opens[i] = fall
    st.live_price = st.closes[-1]
    res = eng.compute_asset("BTC", False)
    for tf, r in res.items():
        if not isinstance(r, dict) or "direction" not in r:
            continue
        assert int(r["direction"]) == -1, (tf, r.get("direction_source"))
        tape = r.get("tape_regime") or {}
        assert tape.get("regime") == "trend_down", (tf, tape)
        assert tape.get("side") == -1
        assert "tape-coherence" in str(
            r.get("direction_source") or
            (r.get("ladder") or {}).get("source") or "")


# ─────────────────────────────── the mandate mask guard
def _hour_feed(symbol: str, closes: list, updown_prev: float = 0.0):
    """A feed of ONE bar per hour bucket (hourly_bars maps each to its
    own bucket) ending near the current wall clock."""
    from test_engine import DummyFeed
    feed = DummyFeed()
    st = feed.states[symbol]
    now = int(time.time()) // 3600 * 3600
    start = now - 3600 * len(closes)
    for i, c in enumerate(closes):
        st.push_bar(start + i * 3600, c, 100.0)
    st.live_price = closes[-1]
    return feed


def test_mandate_never_publishes_against_a_clear_tape():
    """fade_prev would BUY a falling tape (fade of the down window) —
    coherence: the clear downtrend owns the published side."""
    from app import mandate_cfg as mc
    closes = [100.0 * (1.0 - 0.006) ** i for i in range(80)]
    feed = _hour_feed("BTC", closes)
    assert mc.apply_direction("BTC", "tf2", +1, 0, feed) == -1
    assert mc.apply_direction("BTC", "tf2", -1, 0, feed) == -1
    up = [100.0 * (1.0 + 0.006) ** i for i in range(80)]
    feed_up = _hour_feed("ETH", up)
    assert mc.apply_direction("ETH", "tf1", -1, 0, feed_up) == +1


def test_mandate_fade_prev_still_applies_on_fluctuating_tape():
    """The measured fade survives where it was measured to win: a
    whipsaw long enough to CLASSIFY as fluctuating still gets the
    fade_prev rule's side (here: BUY after a falling hour)."""
    from test_engine import DummyFeed

    from app import mandate_cfg as mc
    now = int(time.time())
    w0 = now // 3600 * 3600            # current hour boundary
    feed = DummyFeed()
    st = feed.states["BNB"]
    # 26 hours of minute bars: an hour-close zigzag (fluctuating tape)
    # with the PREVIOUS completed hour falling hard (fade reads BUY)
    hour_closes = [100.0 * (1.0 + (0.02 if h % 2 == 0 else -0.02))
                   for h in range(26)]
    hour_closes[-2] = hour_closes[-3] * 0.97    # prev hour falls
    p = 100.0
    for h in range(26):
        h_start = w0 - (26 - h) * 3600
        target = hour_closes[h]
        for m in range(60):
            p = p + (target - p) / (60 - m) * 0.6
            st.push_bar(h_start + m * 60, p, 100.0)
    st.live_price = p
    tape = tape_regime.read(mc.hourly_closes(feed, "BNB"))
    assert tape["side"] == 0 and tape["regime"] in (
        "fluctuating", "quiet"), tape
    got = mc.apply_direction("BNB", "tf2", -1, 0, feed)
    assert got == 1      # fade_prev's BUY after the falling hour — kept


# ── THE DRIFT CROSS (measured 2024-26, five assets, five windows) ──
# In a 7-day DOWN drift the visible move is FADED (54.7%/51.9% wins);
# in an UP drift the tape is FOLLOWED (53.0%/52.1%). Same cross at
# 336h/720h. These pins freeze the wiring in chain AND guard.

def test_drift_side_hourly_resample():
    from app.tape_regime import drift_side
    # 200 hourly buckets, falling -> drift -1 even if the raw feed is 1m
    times = [i * 3600 for i in range(200)]
    closes = [100.0 - i * 0.1 for i in range(200)]
    assert drift_side(closes, times) == -1
    closes_up = [100.0 + i * 0.1 for i in range(200)]
    assert drift_side(closes_up, times) == 1
    # too little history -> 0 (the rule then follows the tape)
    assert drift_side(closes[:50], times[:50]) == 0


def test_read_carries_drift_field():
    from app import tape_regime
    times = [i * 3600 for i in range(400)]
    closes = [100.0 - i * 0.05 for i in range(400)]
    hs = [c + 0.4 for c in closes]
    ls = [c - 0.4 for c in closes]
    reg = tape_regime.read(closes, hs, ls, n=60, times=times)
    assert reg["drift"] == -1
    assert "DOWN drift" in reg["label"]


def test_chain_drift_fade_wins_in_down_drift():
    from app import sidechain
    tr = {"regime": "trend_down", "side": -1, "er": 0.6, "pressure": -0.7,
          "structure": -2, "net_atr": -3.0, "strength": 0.3, "drift": -1}
    ev = {"tape_regime": tr, "score": 0.0, "gate": 0.02, "conf": 0.0}
    side, src, tr_out = sidechain.resolve(ev)
    assert side == 1                     # FADE the visible slide
    assert src == "tape-drift-fade"


def test_chain_follows_tape_in_up_drift():
    from app import sidechain
    tr = {"regime": "trend_down", "side": -1, "er": 0.6, "pressure": -0.7,
          "structure": -2, "net_atr": -3.0, "strength": 0.3, "drift": 1}
    ev = {"tape_regime": tr, "score": 0.0, "gate": 0.02, "conf": 0.0}
    side, src, tr_out = sidechain.resolve(ev)
    assert side == -1
    assert src == "tape-coherence"


def test_guard_shares_the_drift_cross():
    from app.mandate_cfg import apply_direction

    class _St:
        def __init__(self):
            self.times = [i * 3600 for i in range(400)]
            self.closes = [100.0 - i * 0.05 for i in range(400)]
            self.highs = [c + 0.4 for c in self.closes]
            self.lows = [c - 0.4 for c in self.closes]

    class _Feed:
        def state(self, sym):
            return _St()

    # clear downtrend + 7-day DOWN drift -> guard publishes the FADE (BUY)
    assert apply_direction("BTCUSDT", "1h", -1, -1, _Feed()) == 1
