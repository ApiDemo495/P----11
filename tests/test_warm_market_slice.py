"""Warm-up market slice: the bounded version must equal the original.

``_market_slice_reference`` below is the function exactly as it stood at
2727d95 (full-tape rebuild per call). The replay was stalling at
``seeding`` because that version ran six times per window; this test pins
that the fast version returns identical values on gappy, zero-close and
BTC-less tapes.
"""
from __future__ import annotations

import random

from app.config import SYMBOL_ORDER as _SYMS  # production peer order
from app.warmup import _market_slice, _peer_prep


def _market_slice_reference(tapes: dict[str, dict], symbol: str, upto: int,
                  at: int) -> dict:
    """The market bundle the emotion/physics layers read, as-of ``at``.

    Only bars with ``ts <= at`` are exposed (cross-asset and BTC references
    included), so no subsystem can see the window's own future.
    """
    def upto_series(tape: dict) -> list[float]:
        lo, hi = 0, len(tape["times"])
        while lo < hi:
            mid = (lo + hi) // 2
            if tape["times"][mid] <= at:
                lo = mid + 1
            else:
                hi = mid
        return tape["closes"][:lo]

    closes = upto_series(tapes[symbol])[-600:]
    vols = tapes[symbol]["volumes"][:len(upto_series(tapes[symbol]))][-600:]
    highs = tapes[symbol]["highs"][:len(upto_series(tapes[symbol]))][-600:]
    lows = tapes[symbol]["lows"][:len(upto_series(tapes[symbol]))][-600:]
    btc = upto_series(tapes["BTC"]) if "BTC" in tapes else closes
    peer_series = {s: [((c[i] - c[i - 1]) / c[i - 1])
                       for i in range(1, len(c)) if c[i - 1]]
                   for s, c in ((s, upto_series(t)) for s, t in tapes.items())}
    k = min(len(v) for v in peer_series.values()) if peer_series else 0
    peer_returns = ([[peer_series[s][k - 10 + j] for s in _SYMS]
                     for j in range(10)] if k >= 10 else [])
    live = closes[-1] if closes else 0.0
    return {
        "closes": closes,
        "volumes": vols,
        "times": tapes[symbol]["times"][:len(closes)],
        "ohlc": {"highs": highs, "lows": lows, "closes": closes},
        "live": live,
        "session_open": closes[-1440] if len(closes) > 1440 else
                        (closes[0] if closes else live),
        "session_high": max(highs) if highs else live,
        "btc_closes": btc[-600:],
        "peer_returns": peer_returns,
        "ofti": 0.0,
        "cmp_divergence": 0.0,
        "news_price_corr": 0.0,
        "news_value": 0.0,
    }


def _tape(rng: random.Random, n: int, t0: int = 1_700_000_000, gap=0.02):
    times, closes, opens, highs, lows, vols = [], [], [], [], [], []
    t = t0
    px = 100.0 * (1 + rng.random())
    for _ in range(n):
        t += 60 if rng.random() > gap else 60 * rng.randint(2, 4)
        px = max(1e-6, px * (1 + rng.gauss(0, 0.002)))
        if rng.random() < 0.01:
            px = 0.0
        times.append(t)
        closes.append(px)
        opens.append(px)
        highs.append(px * 1.001)
        lows.append(px * 0.999)
        vols.append(rng.random() * 10)
    return {"times": times, "closes": closes, "opens": opens,
            "highs": highs, "lows": lows, "volumes": vols}


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if k == "ohlc":
            assert a[k].keys() == b[k].keys()
            for kk in a[k]:
                assert a[k][kk] == b[k][kk], kk
        else:
            assert a[k] == b[k], k


def test_bounded_market_slice_equals_reference_over_many_cuts():
    rng = random.Random(7)
    for trial in range(3):
        n = 1500 + 300 * trial
        tapes = {s: _tape(random.Random(hash((trial, s)) & 0xFFFF), n)
                 for s in _SYMS}
        prep = _peer_prep(tapes)
        t_lo = tapes["BTC"]["times"][0]
        t_hi = tapes["BTC"]["times"][-1]
        cuts = [t_lo - 500, t_lo, t_hi + 500]
        cuts += [rng.randint(t_lo, t_hi) for _ in range(40)]
        for at in cuts:
            for sym in _SYMS:
                ref = _market_slice_reference(tapes, sym, 0, at)
                fast = _market_slice(tapes, sym, 0, at, prep=prep)
                _same(ref, fast)
                # and without a precomputed prep (the per-call path)
                _same(ref, _market_slice(tapes, sym, 0, at))
