"""Individual formula module: F33_MPD."""
from __future__ import annotations

from ..book import DepthBook  # noqa: F401   (docs/typing only)

_BK_MIN = 10           # ring samples before a book formula may speak
_LIQ_MIN = 1           # one real forceOrder print is enough to move it
from ._f32_35_shared import _book, _mean_last


def f33_mpd(ctx) -> float:
    """F33 MPD — inventory-weighted micro-price position inside the
    spread: 2·((P_micro − bid)/(ask − bid) − 0.5). >0 = flow pressure
    toward the ask (buyers lifting), <0 = toward the bid."""
    v = _mean_last(_book(ctx).get("dev_ring"), _BK_MIN)
    return 0.0 if v is None else max(-1.0, min(1.0, v))

