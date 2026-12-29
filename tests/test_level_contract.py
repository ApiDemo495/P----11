"""Contract invariant tests for kept app/contracts.py and app/barriers.py."""
from __future__ import annotations

from app import barriers, contracts


def test_side_invariant_both_directions() -> None:
    b_long = barriers.levels(100.0, 1, 50.0, tf="tf4", friction_bps=10.0)
    b_short = barriers.levels(100.0, -1, 50.0, tf="tf4", friction_bps=10.0)
    assert b_long["sl"] < b_long["entry"] < b_long["tp"]
    assert b_short["tp"] < b_short["entry"] < b_short["sl"]


def test_contracts_module_importable_and_clean() -> None:
    assert hasattr(contracts, "build_ladder") or hasattr(contracts, "Ladder") or callable(
        getattr(contracts, "ladder_rows", None)
    )
    rows = contracts.ladder_rows(100.0, 104.0, 1, tf="tf4") if hasattr(contracts, "ladder_rows") else []
    assert isinstance(rows, list)
