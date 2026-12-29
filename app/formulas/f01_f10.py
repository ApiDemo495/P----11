"""Compatibility re-export shim — each formula now lives in its own file."""
from __future__ import annotations

from ._helpers import abs_changes
from .f01_rpic import f01_rpic
from .f02_cdif import f02_cdif
from .f03_pem import f03_pem
from .f04_satd import f04_satd
from .f05_irkg import f05_irkg
from .f06_ssbd import f06_ssbd
from .f07_wrpp import f07_wrpp
from .f08_rtdi import f08_rtdi
from .f09_cldf import f09_cldf
from .f10_dvdi import f10_dvdi

EPS = 1e-12

__all__ = [
    "EPS",
    "abs_changes",
    "annotations",
    "f01_rpic",
    "f02_cdif",
    "f03_pem",
    "f04_satd",
    "f05_irkg",
    "f06_ssbd",
    "f07_wrpp",
    "f08_rtdi",
    "f09_cldf",
    "f10_dvdi",
]
