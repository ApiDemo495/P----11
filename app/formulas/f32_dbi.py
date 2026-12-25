"""Individual formula module: F32_DBI."""
from __future__ import annotations

from ..book import DepthBook  # noqa: F401   (docs/typing only)

_BK_MIN = 10           # ring samples before a book formula may speak
_LIQ_MIN = 1           # one real forceOrder print is enough to move it
from ._f32_35_shared import _book, _mean_last


def f32_dbi(ctx) -> float:
    """F32 DBI — order-book depth imbalance (top-20), mean over the
    available window: (Σbid − Σask)/(Σbid + Σask) ∈ [−1, +1].
    >0 = bid side heavier (resting support), <0 = ask side heavier."""
    v = _mean_last(_book(ctx).get("dbi_ring"), _BK_MIN)
    return 0.0 if v is None else max(-1.0, min(1.0, v))

