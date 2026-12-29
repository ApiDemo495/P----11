"""Shared order-book helpers for F32-F35 formulas."""
from __future__ import annotations

from ..book import DepthBook  # noqa: F401   (docs/typing only)

_BK_MIN = 10           # ring samples before a book formula may speak
_LIQ_MIN = 1           # one real forceOrder print is enough to move it


def _book(ctx) -> dict:
    return getattr(ctx, "book", None) or {}


def _mean_last(ring, n: int) -> float | None:
    if not ring or len(ring) < n:
        return None
    vals = list(ring)[-n:]
    return sum(vals) / len(vals)

