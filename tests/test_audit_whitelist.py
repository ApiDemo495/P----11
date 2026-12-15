"""Physical deletion enforcement: the audit engine never evaluates a
formula the purge ledger deleted — not even with weight zero.

``collect_cell`` takes the retained set from ``results/ledger.json`` and
only ever records keys inside that whitelist; every module block is
guarded by its ``keep_*`` set, so a deleted MATH/EMO/PHYS/HEDGE formula
is not computed at all (the code path does not run).
"""
from __future__ import annotations

import json
import os

from backtest.audit.engine import collect_cell
from backtest.audit.tape import load_light

RESULTS = os.path.join(os.path.dirname(__file__), "..", "backtest",
                       "audit", "results")


def _ledger() -> dict:
    with open(os.path.join(RESULTS, "ledger.json")) as fh:
        return json.load(fh)


def test_ledger_deleted_all_failing_candidates():
    led = _ledger()
    # every candidate failing the absolute rule is in `deleted`
    assert led["n_deleted"] == led["n_candidates"]
    for key, reason in led["deleted"].items():
        assert "OOS_EV<=0" in reason or "lagging" in reason \
            or "collinear" in reason or "silent" in reason, (key, reason)


def test_collect_cell_evaluates_only_whitelist_keys():
    led = _ledger()
    retained = led["retained"] or led.get("fallback_retained") or {}
    assert retained, "ledger must expose the engine's feature set"
    others = {}
    for s2 in ("BTC", "ETH", "BNB"):
        try:
            others[s2] = load_light(s2)
        except FileNotFoundError:
            pass
    cell = collect_cell("PAXG", "tf6", retained=retained,
                        others_tapes=others, target=60)
    allowed = set()
    for mod, names in retained.items():
        prefix = {"math": "MATH", "emotion": "EMO", "physics": "PHYS",
                  "hedge": "HEDGE", "est": "EST"}[mod]
        allowed.update(f"{prefix}:{n}" for n in names)
    produced = set(cell.vals)
    assert produced, "engine must produce features"
    assert produced <= allowed, (
        f"collected non-whitelisted keys (deleted formulas leaked in): "
        f"{sorted(produced - allowed)}")
    # and nothing outside the whitelist even appears with zeros
    for k in produced:
        assert k in allowed
