"""Compatibility re-export shim — surviving F37 RPG and F42 MDC formulas (11A pruned 15 OOS losers)."""
from __future__ import annotations

from ._f36_44_shared import (
    _clamp,
    _diffs,
    _minute_series,
    _px,
    _ret,
    _sma,
    _stdev,
    _z_move,
)
from .f37_rpg import f37_rpg
from .f42_mdc import f42_mdc

EPS = 1e-12

__all__ = [
    "EPS",
    "_clamp",
    "_diffs",
    "_minute_series",
    "_px",
    "_ret",
    "_sma",
    "_stdev",
    "_z_move",
    "annotations",
    "f37_rpg",
    "f42_mdc",
]
