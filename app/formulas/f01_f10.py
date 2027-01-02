"""Compatibility re-export shim — surviving F02, F05, F06 formulas (11A pruned 15 OOS losers)."""
from __future__ import annotations

from ._helpers import abs_changes
from .f02_cdif import f02_cdif
from .f05_irkg import f05_irkg
from .f06_ssbd import f06_ssbd

EPS = 1e-12

__all__ = [
    "EPS",
    "abs_changes",
    "annotations",
    "f02_cdif",
    "f05_irkg",
    "f06_ssbd",
]
