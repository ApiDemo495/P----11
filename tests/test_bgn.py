"""Bgn synchronization follows the configured timeframe durations."""
import math

from app.bgn import BASE_COUPLING, base_coupling
from app.bgn import BgnSynchronizer
from app.history import HistoryStore
from app.config import TF_ORDER, TIMEFRAMES


def test_base_coupling_matches_configured_duration_formula():
    for i, left in enumerate(TF_ORDER):
        for right in TF_ORDER[i + 1:]:
            expected = base_coupling(TIMEFRAMES[left]["minutes"],
                                     TIMEFRAMES[right]["minutes"])
            assert math.isclose(BASE_COUPLING[(left, right)], expected,
                                rel_tol=1e-12)
            assert math.isclose(BASE_COUPLING[(right, left)], expected,
                                rel_tol=1e-12)


def test_diagonal_always_one():
    for left in TF_ORDER:
        for right in TF_ORDER:
            if left == right:
                assert BASE_COUPLING[(left, right)] == 1.0


def test_adjust_weighted_average_bootstrap():
    hist = HistoryStore()
    bgn = BgnSynchronizer(hist)
    matrix = bgn.matrix("BTC")
    raw = {t: 0.0 for t in TF_ORDER}
    raw["tf1"] = 1.0
    adj = BgnSynchronizer.adjust(matrix, raw)
    row = matrix["tf1"]
    expected = row["tf1"] / sum(row.values())
    assert math.isclose(adj["tf1"], expected, rel_tol=1e-9)

    const = {t: 0.7 for t in TF_ORDER}
    adj_const = BgnSynchronizer.adjust(matrix, const)
    assert all(math.isclose(v, 0.7, rel_tol=1e-9)
               for v in adj_const.values())
    for tf in TF_ORDER:
        row = matrix[tf]
        assert row[tf] == max(row.values())


def test_coupling_tracks_retimed_short_lanes_and_tf5_six_hours():
    assert [TIMEFRAMES[t]["minutes"] for t in TF_ORDER] == [60, 130, 247, 360, 720]
    # Nearby 60m (tf1) and 130m (tf2) are more coupled than 60m (tf1) and 12h (tf5).
    assert BASE_COUPLING[("tf1", "tf2")] > BASE_COUPLING[("tf1", "tf5")]
    assert BASE_COUPLING[("tf2", "tf5")] < BASE_COUPLING[("tf2", "tf3")]


def test_base_coupling_symmetry():
    assert math.isclose(base_coupling(1440, 44), base_coupling(44, 1440))
    assert base_coupling(1440, 1440) == 1.0
