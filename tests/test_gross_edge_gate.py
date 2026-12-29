"""Current-horizon evidence is duration-keyed and never borrowed.

The checked-in walk contains historical 22/44/130/247-minute measurements.
Only the exact-duration 130m and 247m lanes still match today's registry;
40m, 60m, and 360m remain unmeasured. Historical PAXG rows are retained for
provenance but do not imply a current edge or justify removing the asset.
"""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "backtest" / "results" / "per_tf_full_engine_real.csv"


def _rows():
    with CSV.open() as fh:
        out = list(csv.DictReader(fh))
    for row in out:
        row["gross"] = float(row["bps_gross"])
        row["net"] = float(row["bps_net"])
        row["win"] = int(row["win"])
    return out


def test_historical_gross_measurements_reproduce_from_the_source_walk():
    """The archived table is auditable, but not automatically current."""
    from app.hold_policy import CELL_GROSS_BPS

    rows = _rows()
    assert len(rows) == 893
    for (symbol, tf), record in CELL_GROSS_BPS.items():
        sample = [r["gross"] for r in rows
                  if r["asset"] == symbol and r["tf"] == tf]
        assert sample, (symbol, tf)
        assert abs(st.mean(sample) - record["gross"]) < 0.05
        assert len(sample) == int(record["n"])


def test_only_exact_duration_gross_results_are_current():
    from app.config import SYMBOL_ORDER, TF_ORDER, TIMEFRAMES
    from app.hold_policy import gross_edge, has_gross_edge

    # Current 40m, 60m and 360m lanes do not match the source walk's 22m,
    # 44m and absent 360m rows. The unchanged 130m/247m rows can be shown.
    for symbol in SYMBOL_ORDER:
        for tf in ("tf1", "tf2", "tf5"):
            assert gross_edge(symbol, tf) is None
            assert has_gross_edge(symbol, tf) is None
    assert TIMEFRAMES["tf1"]["minutes"] == 40
    assert TIMEFRAMES["tf2"]["minutes"] == 60
    assert TIMEFRAMES["tf5"]["minutes"] == 360
    for symbol in ("BTC", "ETH", "BNB"):
        for tf in ("tf3", "tf4"):
            assert gross_edge(symbol, tf) is not None
            assert has_gross_edge(symbol, tf) is True
    for symbol in ("PAXG", "SOL"):
        for tf in TF_ORDER:
            assert gross_edge(symbol, tf) is None
            assert has_gross_edge(symbol, tf) is None


def test_paxg_legacy_measurements_are_archived_not_live():
    from app.config import SYMBOL_ORDER
    from app.hold_policy import ARCHIVED_CELL_GROSS_BPS, gross_edge

    assert "PAXG" in SYMBOL_ORDER
    assert set(ARCHIVED_CELL_GROSS_BPS) == {
        ("PAXG", tf) for tf in ("tf1", "tf2", "tf3", "tf4")}
    assert all(gross_edge("PAXG", tf) is None
               for tf in ("tf1", "tf2", "tf3", "tf4", "tf5"))
    # Keep historical values accessible for audits without assigning them
    # to the restored asset's current prediction lanes.
    assert any(v["gross"] < 0 for v in ARCHIVED_CELL_GROSS_BPS.values())
    assert any(v["gross"] > 0 for v in ARCHIVED_CELL_GROSS_BPS.values())


def test_unknown_current_evidence_is_never_a_zero_or_guessed_win_rate():
    from app.config import SYMBOL_ORDER, TF_ORDER
    from app.hold_policy import summary

    for symbol in SYMBOL_ORDER:
        for tf in TF_ORDER:
            if tf in ("tf1", "tf2", "tf5") or symbol == "SOL" or (symbol == "PAXG" and tf != "tf4"):
                row = summary(symbol, tf)
                assert row["win_rate"] is None, (symbol, tf, row)
                assert row["confidence"] is None, (symbol, tf, row)
