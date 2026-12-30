"""[RE-EXPORT SHIM] Individual formula module: F21_CCI (master aggregator).

Canonical implementation lives in ``app/cci.py`` (``CCIEngine``). Re-exported
here solely so all 44 numbered formulas have a dedicated file under
``app/formulas/``.
"""
from __future__ import annotations

from ..cci import CCIEngine

__all__ = ["CCIEngine"]
