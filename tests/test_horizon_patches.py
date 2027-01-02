"""Horizon patches: minutes must never be used as bar counts.

The three legacy harnesses graded settle windows as ``bars[t + W]`` with
``W`` in MINUTES on hourly tapes — tf1 traded 22 hours, tf4 traded
10.3 days.  These tests pin the patched sources and prove the per-TF
graded horizon in ``backtest/collect_features.py``,
``backtest/physics_search.py`` and ``backtest/mandate.py``.
"""
from __future__ import annotations

from backtest.per_tf_real import TF_W, bars_for

HOURLY = 3600


def test_collect_features_settle_converts_minutes_to_bars():
    with open("backtest/collect_features.py", encoding="utf-8") as _fh:
        src = _fh.read()
    assert "bars[t + bars_for(W)].c" in src
    assert "bars[t + W].c" not in src          # the buggy index is gone
    assert "bars_for(max(TF_W.values()))" in src


def test_physics_search_label_converts_minutes_to_bars():
    with open("backtest/physics_search.py", encoding="utf-8") as _fh:
        src = _fh.read()
    assert "w_bars = bars_for(W, 3600)" in src
    assert "closes[t + W]" not in src          # label no longer stretches
    assert src.count("closes[t + w_bars]") == 4  # both scan loops, both branches


def test_mandate_future_window_converts_minutes_to_bars():
    with open("backtest/mandate.py", encoding="utf-8") as _fh:
        src = _fh.read()
    assert "_nb = bars_for(W)" in src
    assert "bars[t + 1:t + 1 + _nb]" in src
    assert "bars[t + 1:t + 1 + W]" not in src
    assert "_BAR_MINUTES = 60.0" in src        # tape is hourly, gap-checked
    assert "bars_for(TF_W" in src              # end/warmup guards converted


def test_per_tf_graded_horizon_is_never_stretched():
    """Per-TF duration proof: graded horizon == window minutes (floored
    to one bar on the hourly tape), never window *hours*."""
    for tf, minutes in TF_W.items():
        n_bars = bars_for(minutes, HOURLY)
        graded_minutes = n_bars * (HOURLY // 60)
        # never stretched: at most the window in minutes (1-bar floor
        # applies only to sub-hour windows: 22/44 min -> 60 min bar)
        assert graded_minutes <= max(minutes, 60), tf
        # and never equal to the old bug (minute count used as hours)
        assert n_bars != minutes, tf
        # the graded horizon in hours equals round(minutes/60)
        assert n_bars == max(1, round(minutes / 60)), tf


def test_windows_tuple_also_converted():
    """physics_search grades WINDOWS=(40,60,130,247,360) on hourly data."""
    for minutes in (40, 60, 130, 247, 360):
        n_bars = bars_for(minutes, HOURLY)
        graded_minutes = n_bars * 60
        assert graded_minutes <= max(minutes, 60)
        assert n_bars != minutes               # old bug: t+360h for 360m
