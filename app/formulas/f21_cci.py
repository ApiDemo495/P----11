"""Individual formula module: F21_CCI (master aggregator).

Re-exports :class:`app.cci.CCIEngine` so all 44 numbered formulas have a
dedicated file under ``app/formulas/``.
"""
from __future__ import annotations

from ..cci import CCIEngine

__all__ = ["CCIEngine"]
