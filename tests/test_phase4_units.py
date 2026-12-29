"""Phase-4/5 unit regression tests: P2, P4, P7, P18 (and the P15 units).

Synthetic AR(1) tapes: φ=+0.7 trend, φ=−0.7 choppy, φ=0 random walk. These
pin the behaviour the audit found broken (saturation at ±1, β0 ≡ 1)."""
import math
import random

from app import physics as ph
from tests.test_part3 import _scene, _trend_ctx

PHI = {"trend": 0.7, "choppy": -0.7, "rw": 0.0}


def _prices(kind: str, seed: int, n: int = 300) -> list[float]:
    rng = random.Random(seed)
    p, prev = [100.0], 0.0
    for _ in range(n - 1):
        prev = PHI[kind] * prev + rng.gauss(0.0, 0.002)
        p.append(p[-1] * (1.0 + prev))
    return p


def _scene_for(kind: str, seed: int):
    ctx = _trend_ctx(n=300, W=120, seed=seed)
    ctx.P = _prices(kind, seed)
    return _scene(ctx)


SEEDS = range(12)


def test_p7_is_not_pinned_at_tanh_one():
    vals = [ph.p07_beofc(_scene_for(k, s))[0] for k in PHI for s in SEEDS]
    # old behaviour: every reading was ±0.7616 (sign-only)
    # typical tape readings sit in ~0.45–0.60; the tail (t_ratio ≈ 0.001) reaches ~0.64
    assert max(abs(v) for v in vals) <= 0.65
    assert len({round(abs(v), 3) for v in vals}) > 3


def test_p7_magnitude_falls_as_t_ratio_rises():
    # the mapping is monotone in t_ratio: a larger ratio means less condensate
    sc = _scene_for("rw", 1)
    base = ph.p07_beofc(sc)[1]["t_ratio"]
    v_lo = abs(ph._tanh(-math.log10(max(base, ph.EPS)) / ph.P7_LOG_WIDTH))
    v_hi = abs(ph._tanh(-math.log10(max(base * 10, ph.EPS)) / ph.P7_LOG_WIDTH))
    assert v_lo > v_hi


def test_p2_is_not_pinned_at_one():
    vals = [ph.p02_wfcp(_scene_for(k, s))[0] for k in PHI for s in SEEDS]
    assert sum(1 for v in vals if v >= 0.9999) < len(vals) * 0.2
    assert max(vals) - min(vals) > 0.5


def test_p4_is_not_pinned_at_plus_minus_one_on_choppy_tapes():
    vals = [ph.p04_qtpb(_scene_for("choppy", s))[0] for s in SEEDS]
    assert sum(1 for v in vals if abs(v) >= 0.9999) <= len(vals) * 0.2


def test_p18_constant_tape_gives_zero_delta():
    assert ph.betti_numbers([100.0] * 200) == (1, 0)


def test_p18_beta0_is_not_identically_one():
    seen = {ph.betti_numbers(_prices(k, s))[0] for k in PHI for s in range(6)}
    assert seen != {1}


def test_p18_delta_beta0_nonzero_on_rolling_windows():
    P = _prices("trend", 3, n=300)
    bs = [ph.betti_numbers(P[t - 120:t + 1])[0] for t in range(120, len(P))]
    assert any(bs[i] != bs[i - 1] for i in range(1, len(bs)))
