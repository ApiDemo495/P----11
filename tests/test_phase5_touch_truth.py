"""Phase 5: "target already touched" must mean the ACTIVE target was crossed.

Regression for BTC TF2: a stale ladder rung (k=1, level 73,331) had status
"hit" while the active forecast target (k=2, 75,005) was still untouched; the
window was wrongly shown as 100% TARGET FIRST.
"""
from __future__ import annotations

import types

from app.engine import PredictionEngine as Engine

ENTRY = 73394.04
TP_ACTIVE = 75004.99
SL = 71455.51


def _d(targets, price):
    return {
        "direction": 1, "sl": SL, "tp": TP_ACTIVE, "entry": ENTRY,
        "symbol": "BTC", "countdown_s": 1800, "targets": targets,
        "contract_tp_hit": False, "sl_observed": False,
    }


def _run(targets, price):
    fake = types.SimpleNamespace(feed=None)
    return Engine.branch_stats(fake, _d(targets, price), price, 1797763500.0, "tf2")


def test_stale_hit_rung_behind_price_does_not_mark_target_touched():
    targets = [
        {"k": 1, "minutes": 15, "level": 73330.97, "status": "hit", "direction": 1},
        {"k": 2, "minutes": 30, "level": TP_ACTIVE, "status": "locked", "direction": 1},
    ]
    out = _run(targets, price=73365.0)
    res = (out or {}).get("resolved")
    assert not (res and res.get("tp_first")), res


def test_active_target_hit_does_mark_target_touched():
    targets = [
        {"k": 1, "minutes": 15, "level": 73330.97, "status": "hit", "direction": 1},
        {"k": 2, "minutes": 30, "level": TP_ACTIVE, "status": "hit", "direction": 1},
    ]
    out = _run(targets, price=73365.0)
    res = (out or {}).get("resolved")
    assert res and res.get("tp_first") is True
    assert res.get("barrier") == "target already touched"
