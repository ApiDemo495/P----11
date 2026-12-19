"""Warm-up learner fan-out: each graded replay window reaches the live
learners exactly once across boots, and the NN loss never silently stalls.

Why: the ledger de-duplicates the replay, so from the second boot on every
row is a duplicate and the old "new rows only" test left the fan-out (and
therefore NN updates / brain mutations) empty forever.
"""
from __future__ import annotations

import json

from app.warmup import FANOUT_IDS_CAP, _load_fanned_ids, _save_fanned_ids


def test_fanned_id_journal_round_trips(tmp_path):
    p = str(tmp_path / "data" / "warm_fanout_ids.json")
    assert _load_fanned_ids(p) == []                 # missing file
    assert _save_fanned_ids(p, ["warm-v2:a", "warm-v2:b"]) is True
    assert _load_fanned_ids(p) == ["warm-v2:a", "warm-v2:b"]


def test_fanned_id_journal_is_capped_and_keeps_newest(tmp_path):
    p = str(tmp_path / "ids.json")
    ids = [f"id{i}" for i in range(FANOUT_IDS_CAP + 5)]
    _save_fanned_ids(p, ids)
    got = _load_fanned_ids(p)
    assert len(got) == FANOUT_IDS_CAP
    assert got[-1] == ids[-1]


def test_corrupt_journal_is_treated_as_empty(tmp_path):
    p = tmp_path / "ids.json"
    p.write_text("{not json", encoding="utf-8")
    assert _load_fanned_ids(str(p)) == []
    p.write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert _load_fanned_ids(str(p)) == []


def test_loss_ema_falls_back_to_stated_confidence_not_none():
    """A settle with no model reading and no p_hat must still move the
    loss EMA, using the trade's own stated confidence (a real value)."""
    from app.learning import LiveOnlineNet

    net = LiveOnlineNet.__new__(LiveOnlineNet)
    import collections

    import numpy as np

    net._np = np
    net.net = None
    net.updates = 0
    net.loss_ema = None
    net.rolling = collections.deque(maxlen=50)
    net.buf = []
    net.last_attr = {}
    net.metrics = lambda: {"rolling_nn_wr": None}
    out = net.on_settle(symbol="BTC", tf="tf1", won=True, confidence=0.8)
    assert out["loss_ema"] is not None
    assert abs(net.loss_ema - (-np.log(0.8))) < 1e-6   # BCE(0.8, y=1)
