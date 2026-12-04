"""Per-lane policy and trust model: the measured claims, pinned.

Two artifacts drive two app modules:

* ``backtest/results/tf_policy.json`` -> ``app/tf_policy.py`` — the geometry
  (stop multiple K, payoff R) and the EXECUTION HORIZON multiple (1..8x of
  the lane's own window) that the lane's real tape supports.
* ``backtest/results/trust_model.json`` -> ``app/trust_model.py`` — which
  direction era decides each lane, the brain-strength band the capture
  measured (0.25-0.55, above which the same tier won 40.4 %), and the tape's
  efficiency bar (0.40).

The point of these tests is that NOTHING is invented: an absent artifact, an
unmeasured lane, or a lane whose record says ``ok: False`` must all fall back
to the shipped behaviour and SAY SO in ``source``/``why``.
"""
from __future__ import annotations

import json

import pytest

from app import tf_policy, trust_model


@pytest.fixture()
def policy_artifact(tmp_path, monkeypatch):
    doc = {"generated_at": "test", "tape": {"bars": 24096}, "cells": {
        "BTC": {"lanes": {
            "tf1": {"ok": False, "why": "no admissible point at 1x-8x"},
            "tf3": {"ok": True, "admissible": True,
                    "chosen": {"H": 4, "K": 1.2, "R": 1.75,
                               "rule": "takers24+fade", "minutes_exec": 520},
                    "test": {"n": 300, "wr": 0.57,
                             "ev_after_round_trip": 0.05,
                             "fair_wr_at_this_payoff": 0.3636},
                    "why": "measured"},
        }},
    }}
    path = tmp_path / "tf_policy.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(tf_policy, "ARTIFACT", str(path))
    tf_policy.reload()
    yield path
    tf_policy.reload()


@pytest.fixture()
def trust_artifact(tmp_path, monkeypatch):
    doc = {"weights_by_lane": {"tf1": {"brain": 0.3, "score": -0.1}},
           "chosen": {"BTC|tf1": {"policy": "v6", "train_wr": 0.54,
                                  "test_wr": 0.55},
                      "ETH|tf2": {"policy": "v4", "train_wr": 0.53,
                                  "test_wr": 0.56},
                      "SOL|tf3": {"policy": "v5", "train_wr": 0.55,
                                  "test_wr": 0.57}},
           "per_lane": {}, "cells": {"tr": {"v6": {"wr": 0.53}},
                                     "te": {"v6": {"wr": 0.57}}},
           "tiers_v3": {}}
    path = tmp_path / "trust_model.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(trust_model, "ARTIFACT", str(path))
    trust_model.reload()
    yield path
    trust_model.reload()


# ───────────────────────────── tf_policy ───────────────────────────────
def test_measured_lane_reports_its_own_horizon(policy_artifact):
    h = tf_policy.horizon("BTC", "tf3")
    assert h["mult"] == 4 and h["horizon_minutes"] == 130 * 4
    assert h["admissible"] is True
    assert h["held_out"]["n"] == 300 and h["held_out"]["wr"] == 0.57
    assert "measured" in h["source"] and "held-out" in h["why"]


def test_unmeasured_lane_still_obeys_the_rule(policy_artifact):
    """No admissible point is not a licence to run for one window."""
    h = tf_policy.horizon("BTC", "tf1")
    assert h["mult"] == 8                     # tf1 is a very short lane
    assert h["horizon_minutes"] == 40 * 8
    assert h["measured_mult"] is None
    assert "no admissible point" in h["why"]
    assert "rule" in h["why"].lower()


def test_absent_artifact_never_pretends(tmp_path, monkeypatch):
    """No artifact: the rule's number, and a source that says so."""
    monkeypatch.setattr(tf_policy, "ARTIFACT", str(tmp_path / "missing.json"))
    tf_policy.reload()
    h = tf_policy.horizon("BTC", "tf4")
    assert h["mult"] == 3 and h["horizon_minutes"] == 247 * 3
    assert h["measured_mult"] is None
    assert "rule" in h["source"].lower() or "rule" in h["why"].lower()
    tf_policy.reload()


def test_the_rule_follows_the_lane_length():
    """The user's sentence: 8x very short, 4x medium, 3x/4x long."""
    assert tf_policy.rule_horizon("tf1", None)["mult"] == 8
    assert tf_policy.rule_horizon("tf2", None)["mult"] == 8
    assert tf_policy.rule_horizon("tf3", None)["mult"] == 4
    assert tf_policy.rule_horizon("tf4", None)["mult"] == 3
    assert tf_policy.rule_horizon("tf5", None)["mult"] == 3
    # a long lane may use 4x when ITS OWN measurement asked for 4x
    assert tf_policy.rule_horizon("tf4", 4)["mult"] == 4
    assert tf_policy.rule_horizon("tf5", 4)["mult"] == 4
    # but never 8x, and never 1x/2x
    assert tf_policy.rule_horizon("tf5", 8)["mult"] == 4
    assert tf_policy.rule_horizon("tf1", 1)["mult"] == 8
    assert tf_policy.rule_horizon("tf3", 2)["mult"] == 4
    # the shipped multiple is always inside the allowed set
    for tf in ("tf1", "tf2", "tf3", "tf4", "tf5"):
        for measured in (None, 1, 2, 3, 4, 8, 99):
            assert tf_policy.rule_horizon(tf, measured)["mult"] in (3, 4, 8)


def test_stop_support_is_measured_from_the_tape(policy_artifact):
    import math
    closes = [100.0]
    for i in range(200):
        closes.append(closes[-1] * (1.0 + (0.001 if i % 2 else -0.001)))
    s = tf_policy.stop_bps(closes, 1.2, 520, bar_minutes=1.0)
    assert s["ok"] and s["sl_bps"] > 0
    # sigma·sqrt(bars)·k, by construction
    assert s["bars"] == pytest.approx(520.0)
    assert math.isfinite(s["sl_bps"])
    thin = tf_policy.stop_bps([100.0, 101.0], 1.2, 60)
    assert thin["ok"] is False and thin["source"]


def test_block_prints_window_and_horizon_apart(policy_artifact):
    b = tf_policy.block("BTC", "tf3")
    assert b["window_minutes"] == 130 and b["horizon_minutes"] == 520
    assert b["horizon_mult"] == 4 and b["payoff"] == pytest.approx(1.75)
    assert b["measured"] is True


# ──────────────────────────── trust model ──────────────────────────────
def test_brain_band_is_the_measured_one():
    assert trust_model.brain_gain(0.30)["accept"] is True
    assert trust_model.brain_gain(0.60)["accept"] is False
    # the refusal must name the measurement, not just say "no"
    assert "40.4" in trust_model.brain_gain(0.62)["why"]
    assert trust_model.brain_gain(0.10)["accept"] is False


def test_tape_bar_requires_real_efficiency():
    below = {"side": 1, "er": 0.31}
    above = {"side": 1, "er": 0.62}
    assert trust_model.tape_gain(below, 1)["accept"] is False
    got = trust_model.tape_gain(above, 1)
    assert got["accept"] is True and got["owns"] is True
    # an owner-grade tape keeps its authority on BOTH sides (a one-way down
    # tape is the case the coherence tier exists for)
    assert trust_model.tape_gain({"side": -1, "er": 0.8}, -1)["accept"] is True
    # a mid-grade tape is evidence, not an owner
    mid = trust_model.tape_gain({"side": -1, "er": 0.45}, -1)
    assert mid["accept"] is True and mid["owns"] is False
    assert trust_model.tape_gain({"side": 0, "er": 0.9})["accept"] is False


def test_chain_precedence_follows_the_measured_cell(trust_artifact):
    v6 = trust_model.chain_for("BTC", "tf1")
    assert v6["policy"] == "v6"
    # v6 is the shipped order with the bars on
    assert v6["order"][0] == "tape"
    v4 = trust_model.chain_for("ETH", "tf2")
    assert v4["policy"] == "v4"
    # v4 puts the brain consensus ABOVE the tape tier
    assert v4["order"].index("brain") < v4["order"].index("tape")
    vote = trust_model.chain_for("SOL", "tf3")
    assert vote["policy"] == "vote"


def test_unmeasured_cell_gets_the_shipped_order(trust_artifact):
    out = trust_model.chain_for("PAXG", "tf5")
    assert out["policy"] == "v3" and out["order"][0] == "tape"
    assert "shipped" in out["source"]


def test_shares_are_normalised_and_move_toward_the_brain(trust_artifact):
    got = trust_model.shares("BTC", "tf1")
    assert abs(sum(got["shares"].values()) - 1.0) < 1e-3
    assert got["brain_edge"] == pytest.approx(0.3)
    base = dict(trust_model.DEFAULT_SUBSYSTEM_RELIABILITY)
    plain = trust_model.shares("PAXG", "tf1", base)
    assert abs(sum(plain["shares"].values()) - 1.0) < 1e-3


def test_vote_is_never_flat_and_can_be_traced(trust_artifact):
    ev = {"tape_regime": {"side": 1, "er": 0.7, "regime": "trend_up"},
          "brain_side": 1, "brain_str": 0.4, "score": 0.05, "gate": 0.02,
          "conf": 0.5, "imp_side": -1, "imp_conf": 0.4, "fwd_side": 1,
          "fwd_edge": 0.2, "trend_sign": 1, "lean": 0.3,
          "last_side": 1, "lock": 1}
    out = trust_model.vote("BTC", "tf1", ev)
    assert out["side"] in (1, -1) and out["contributed"]
    # everything neutral -> still a side, from the lock/last bar
    empty = {"last_side": -1, "lock": -1}
    tie = trust_model.vote("BTC", "tf1", empty)
    assert tie["side"] == -1


def test_summary_exposes_the_artifacts_numbers(trust_artifact):
    s = trust_model.summary()
    assert s["brain_band"] == [0.25, 0.55]
    assert s["chosen_by_cell"]["BTC|tf1"]["policy"] == "v6"
    assert s["source"]
