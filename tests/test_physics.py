"""The physics layer — measured before it may speak (2026-11-30).

Pins: (1) the block suite exists and is pure; (2) the consensus is
ARTIFACT-GATED — silent and UNTESTED without the scan; (3) the chain's
physics tier speaks above the fused score but below the measured tape
rules; (4) the train-fitted margin gate from the artifact is honoured.
"""
from __future__ import annotations

from app import physics as PH
from app.sidechain import ORDER, resolve


def _series(n=300, drift=0.0, seed=7):
    # deterministic pseudo-tape
    out = [100.0]
    x = 0.0
    for i in range(n - 1):
        x = x * 0.7 + ((i * 2654435761) % 1000) / 1000.0 - 0.5
        out.append(out[-1] * (1.0 + drift + 0.004 * x / 5.0))
    return out


def test_all_blocks_return_readings():
    c = _series()
    v = [1.0 + (i % 7) for i in range(len(c))]
    reads = PH.blocks(c, None, None, v, W=60)
    assert set(reads) == set(PH.BLOCKS)
    for r in reads.values():
        assert r["side"] in (-1, 0, 1)


def test_consensus_is_silent_without_the_scan():
    out = PH.vote(_series(), W=60, artifact={})
    assert out["side"] == 0
    assert out["note"] == "UNTESTED — not in the scan"


def test_consensus_honours_the_margin_gate():
    art = {"weights": {"elasticity": 1.0, "diffusion": 1.0},
           "margin_gate": 0.5}
    out = PH.vote(_series(drift=0.004), W=60, artifact=art)
    assert abs(out["margin"]) >= 0.0
    # side fires only when margin clears the gate
    assert out["side"] == (1 if out["margin"] >= 0.5 else
                           (-1 if out["margin"] <= -0.5 else 0))
    assert out["gate"] == 0.5


def test_chain_physics_beats_the_fused_score():
    e = {"tape_regime": {"regime": "fluctuating", "side": 0,
                         "strength": 0.2},
         "phys_side": 1, "phys_margin": 0.9,
         "score": -0.5, "gate": 0.02, "conf": 0.9}
    side, src, _ = resolve(e)
    assert side == 1 and src == "physics-consensus"


def test_chain_trend_fade_still_outranks_physics():
    e = {"tape_regime": {"regime": "fluctuating", "side": 0,
                         "strength": 0.2},
         "trend_sign": -1, "phys_side": -1, "phys_margin": 0.9,
         "score": 0.5, "gate": 0.02, "conf": 0.9}
    side, src, _ = resolve(e)
    assert side == 1 and src == "trend-fade"


def test_physics_sits_between_trend_fade_and_score():
    assert ORDER.index("physics") > ORDER.index("trend_fade")
    assert ORDER.index("score") > ORDER.index("physics")
    assert ORDER.index("score") > ORDER.index("brain")


def test_physics_off_ablation_silences_the_consensus(monkeypatch):
    monkeypatch.setenv("PHYSICS_OFF", "1")
    out = PH.vote(_series(), W=60,
                  artifact={"weights": {"diffusion": 1.0},
                            "margin_gate": 0.1})
    assert out["side"] == 0
    assert out["note"] == "PHYSICS_OFF ablation run"
