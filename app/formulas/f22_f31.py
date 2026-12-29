"""Compatibility re-export shim — each formula now lives in its own file."""
from __future__ import annotations

from .f22_bapr import f22_bapr
from .f23_sard import f23_sard
from .f24_fbps import f24_fbps, fractal_boundary_levels
from .f25_tmdm import f25_tmdm
from .f26_ifds import f26_ifds
from .f27_vcdp import analyze_vol_clusters, f27_vcdp
from .f30_pcv import f30_pcv
from .f31_clre import (
    _ar_fit,
    _ar_iterate,
    _perm_rank,
    _perm_unrank,
    _retro_pair,
    clre_anomaly,
    f31_clre,
    factorial,
)

EPS = 1e-12

__all__ = [
    "EPS",
    "_ar_fit",
    "_ar_iterate",
    "_perm_rank",
    "_perm_unrank",
    "_retro_pair",
    "analyze_vol_clusters",
    "annotations",
    "clre_anomaly",
    "f22_bapr",
    "f23_sard",
    "f24_fbps",
    "f25_tmdm",
    "f26_ifds",
    "f27_vcdp",
    "f30_pcv",
    "f31_clre",
    "factorial",
    "fractal_boundary_levels",
]
