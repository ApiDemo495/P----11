"""The user's horizon rule, implemented and tested (2026-12-04).

User: "maximum time a prediction can [live] for execution is maximum 3x into
its original tf or 4x or 8x depending on situation ... and I realised 60
minutes prediction last days why?"

Two things are pinned here:

1. **Why 60 minutes appeared.** tf2's own window IS 60 minutes, and the seal
   used to stamp ``expires_at = created_at + window`` with no multiple at all.
   A 60-minute row on tf2 was therefore the CORRECT window and the WRONG
   horizon — the rule says a call may run 3x/4x/8x its own window, and
   nothing implemented that.

2. **The rule itself.** ``predlock.horizon_for`` reads the measured per-lane
   policy (``backtest/results/tf_policy.json``) and snaps it into the user's
   allowed set — 3x, 4x or 8x of the lane's OWN window, never 1x/2x and
   never an arbitrary number of minutes — by how short the lane is: the
   very short lanes (tf1 40m, tf2 60m) get 8x, tf3 130m gets 4x, and the
   long lanes (tf4 247m, tf5 360m) get 3x or 4x, never 8x. The seal stores
   ``window_minutes`` / ``horizon_mult`` / ``horizon_minutes`` so a reader
   can always tell "60-minute call, 8x horizon" (480 minutes of life) from
   an 8-hour call. The window key — one lock per WINDOW — does not change,
   so a longer horizon never creates a second lock for the same window.
"""
from __future__ import annotations

import json
import os

import pytest

from app import predlock, tf_policy
from app.predlock import PredictionJournal

RESULTS = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "backtest", "results")


def _j(tmp_path) -> PredictionJournal:
    return PredictionJournal(str(tmp_path / "locks.json"))


@pytest.fixture()
def fake_policy(tmp_path, monkeypatch):
    """A policy with three measured multiples: 1x, 3x and 8x."""
    doc = {"generated_at": "test", "cells": {}}
    for sym, mult, ok in (("BTC", 3, True), ("ETH", 8, True),
                          ("SOL", 1, True)):
        doc["cells"][sym] = {"lanes": {"tf2": {
            "ok": ok, "admissible": True,
            "chosen": {"H": mult, "K": 0.8, "R": 2.0,
                       "rule": "takers24", "minutes_exec": 60 * mult},
            "test": {"n": 400, "wr": 0.53, "ev_after_round_trip": 0.02,
                     "fair_wr_at_this_payoff": 1 / 3},
            "why": "test fixture",
        }}}
    path = tmp_path / "tf_policy.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(tf_policy, "ARTIFACT", str(path))
    tf_policy.reload()
    yield path
    tf_policy.reload()


def test_horizon_is_a_multiple_of_the_lane_window(fake_policy):
    """tf2 is a very short lane: its life is 60 min x 8, whatever was measured."""
    for sym in ("BTC", "ETH", "SOL"):
        h = predlock.horizon_for(sym, "tf2")
        assert h["window_minutes"] == 60, h
        assert h["mult"] == 8, h
        assert h["horizon_minutes"] == 480, h
        assert "measured" in h["source"]
    # the measurement is still reported, never hidden by the rule
    assert predlock.horizon_for("BTC", "tf2")["measured_mult"] == 3
    assert predlock.horizon_for("SOL", "tf2")["measured_mult"] == 1


def test_multiple_is_capped_at_eight(fake_policy, monkeypatch):
    doc = json.loads(fake_policy.read_text())
    doc["cells"]["BTC"]["lanes"]["tf2"]["chosen"]["H"] = 99
    fake_policy.write_text(json.dumps(doc))
    tf_policy.reload()
    h = predlock.horizon_for("BTC", "tf2")
    assert h["mult"] == predlock.HORIZON_MULT_CAP == 8
    assert h["horizon_minutes"] == 480


def test_long_lanes_may_not_use_eight_times(fake_policy):
    """8x is for VERY SHORT lanes: a 6-hour call may not live 48 hours."""
    doc = json.loads(fake_policy.read_text())
    doc["cells"]["BTC"]["lanes"]["tf5"] = {
        "ok": True, "admissible": True,
        "chosen": {"H": 8, "K": 0.5, "R": 1.0, "rule": "takers24",
                   "minutes_exec": 2880},
        "test": {"n": 300, "wr": 0.55, "ev_after_round_trip": 0.01,
                 "fair_wr_at_this_payoff": 0.5},
        "why": "test fixture"}
    fake_policy.write_text(json.dumps(doc))
    tf_policy.reload()
    h = predlock.horizon_for("BTC", "tf5")
    assert h["mult"] == 4, h
    assert h["horizon_minutes"] == 360 * 4
    assert h["measured_mult"] == 8
    assert tf_policy.rule_horizon("tf5", 8)["verdict"].startswith("capped")


def test_unmeasured_lane_still_gets_the_rule(fake_policy):
    """Unmeasured is not unconstrained: the rule still sets the life."""
    h = predlock.horizon_for("PAXG", "tf2")
    assert h["mult"] == 8 and h["horizon_minutes"] == 480
    assert h["measured_mult"] is None
    assert "rule" in h["why"].lower()
    long_lane = predlock.horizon_for("PAXG", "tf5")
    assert long_lane["mult"] == 3 and long_lane["horizon_minutes"] == 1080


def test_seal_stamps_window_and_horizon_separately(fake_policy, tmp_path):
    j = _j(tmp_path)
    row = j.seal("ETH", "tf2", direction=1, entry=100, tp=102, sl=99,
                 confidence=0.5, created_at=1_000_000)
    assert row["locked"] is True
    # the WINDOW is unchanged (one lock per window, 60-minute lane)
    assert row["minutes"] == 60 and row["window_minutes"] == 60
    # the LIFE is the rule's multiple of it (tf2 is a very short lane)
    assert row["horizon_mult"] == 8
    assert row["horizon_minutes"] == 480
    assert row["expires_at"] == 1_000_000 + 480 * 60
    assert row["horizon_source"] and row["horizon_why"]


def test_three_four_and_eight_times_horizons(fake_policy, tmp_path):
    """3x on a long lane, 4x on a medium one, 8x on a very short one."""
    j = _j(tmp_path)
    three = j.seal("SOL", "tf5", direction=1, entry=100, tp=102, sl=99,
                   confidence=0.5, created_at=2_000_000)
    assert three["horizon_mult"] == 3
    assert three["expires_at"] - three["created_at"] == 360 * 3 * 60
    four = j.seal("SOL", "tf3", direction=1, entry=100, tp=102, sl=99,
                  confidence=0.5, created_at=2_500_000)
    assert four["horizon_mult"] == 4
    assert four["expires_at"] - four["created_at"] == 130 * 4 * 60
    eight = j.seal("SOL", "tf1", direction=1, entry=100, tp=102, sl=99,
                   confidence=0.5, created_at=3_000_000)
    assert eight["horizon_mult"] == 8
    assert eight["expires_at"] - eight["created_at"] == 40 * 8 * 60


def test_requested_hold_cannot_exceed_the_horizon(fake_policy, tmp_path):
    j = _j(tmp_path)
    row = j.seal("BTC", "tf2", direction=1, entry=100, tp=102, sl=99,
                 confidence=0.5, created_at=3_000_000,
                 max_hold_s=30 * 24 * 3600)
    assert row["max_hold_s"] == 480 * 60          # clamped to the horizon
    assert row["expires_at"] - row["created_at"] == 480 * 60


def test_expiry_reason_names_the_horizon(fake_policy, tmp_path):
    j = _j(tmp_path)
    row = j.seal("BTC", "tf2", direction=1, entry=100, tp=102, sl=99,
                 confidence=0.5, created_at=4_000_000)
    # settle well past the horizon with price stuck between the barriers
    j.settle("BTC", "tf2", 100.5, now=4_000_000 + 481 * 60)
    done = [r for r in j.rows if r.get("id") == row["id"]][0]
    assert done["status"] == "lost"
    reason = str(done.get("settle_reason") or "")
    assert "480-minute execution horizon" in reason, reason
    assert "60-minute window x 8x" in reason, reason
    assert "deadline expiry is a loss" in reason


def test_window_key_ignores_the_horizon(fake_policy, tmp_path):
    """A longer horizon must not create a second lock in the same window."""
    j = _j(tmp_path)
    a = j.seal("BTC", "tf2", direction=1, entry=100, tp=102, sl=99,
               confidence=0.5, created_at=5_000_000)
    b = j.seal("BTC", "tf2", direction=-1, entry=100, tp=98, sl=101,
               confidence=0.5, created_at=5_000_000 + 60)
    assert a["id"] == b["id"] and b["already"] is True
    assert len(j.rows) == 1


def test_a_policy_asking_for_one_x_still_ships_the_rule(fake_policy, tmp_path):
    """1x is never a legal life: the measured 1x is raised to 8x on a short lane."""
    j = _j(tmp_path)
    row = j.seal("SOL", "tf2", direction=1, entry=100, tp=102, sl=99,
                 confidence=0.5, created_at=6_000_000)
    assert row["horizon_mult"] == 8
    assert row["expires_at"] - row["created_at"] == 480 * 60
