"""Individual formula module: F34_CWA."""
from __future__ import annotations
from ..book import DepthBook  # noqa: F401   (docs/typing only)
_BK_MIN = 10           # ring samples before a book formula may speak
_LIQ_MIN = 1           # one real forceOrder print is enough to move it
from ._f32_35_shared import _book, _mean_last

def f34_cwa(ctx) -> float:
    """F34 CWA — cancellation wavefront elasticity Λ =
    ln(V_cancel_ask / V_cancel_bid) over the trailing second,
    normalised by ±3 → [-1, +1]. >0 = makers yanking Asks faster
    (overhead supply pulled = bullish vacuum), <0 = Bids yanked."""
    ring = _book(ctx).get("lambda_ring") or []
    if len(ring) < _BK_MIN:
        return 0.0
    lam = ring[-1]
    return max(-1.0, min(1.0, lam / 3.0))

