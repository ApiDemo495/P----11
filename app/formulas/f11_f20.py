"""Compatibility re-export shim — each formula now lives in its own file."""
from __future__ import annotations

from ._helpers import pct_returns, safe_tanh, sign
from .f11_msrc import f11_msrc
from .f12_rmet import f12_rmet
from .f13_diq import f13_diq
from .f14_tci import f14_tci
from .f15_arsi import f15_arsi
from .f16_isa import f16_isa
from .f17_vad import f17_vad
from .f18_ccmdr import current_streak, f18_ccmdr
from .f19_pmtl import f19_pmtl
from .f20_drhe import _weibull_k_mle, f20_drhe

EPS = 1e-12

__all__ = [
    "EPS",
    "_weibull_k_mle",
    "annotations",
    "current_streak",
    "f11_msrc",
    "f12_rmet",
    "f13_diq",
    "f14_tci",
    "f15_arsi",
    "f16_isa",
    "f17_vad",
    "f18_ccmdr",
    "f19_pmtl",
    "f20_drhe",
    "pct_returns",
    "safe_tanh",
    "sign",
]
