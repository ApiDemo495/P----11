"""Compatibility re-export shim — each formula now lives in its own file."""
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
from .f36_tvf import f36_tvf
from .f37_rpg import f37_rpg
from .f38_vrp import f38_vrp
from .f39_ctx import f39_ctx
from .f40_vlq import _f40_raw, f40_vlq
from .f41_fnd import f41_fnd
from .f42_mdc import f42_mdc
from .f43_crc import f43_crc
from .f44_hdg import f44_hdg

EPS = 1e-12

__all__ = [
    "EPS",
    "_clamp",
    "_diffs",
    "_f40_raw",
    "_minute_series",
    "_px",
    "_ret",
    "_sma",
    "_stdev",
    "_z_move",
    "annotations",
    "f36_tvf",
    "f37_rpg",
    "f38_vrp",
    "f39_ctx",
    "f40_vlq",
    "f41_fnd",
    "f42_mdc",
    "f43_crc",
    "f44_hdg",
]
