"""Single source of truth for the 4-tier formula promotion badge system (Step 10C).

Thresholds (evaluated strictly on blind out-of-sample net-of-cost results):
  - TIER1_PROMOTED   : OOS net > 0  AND  PF >= 1.50  AND  WR >= 60.0%
  - TIER2_MIDDLE     : OOS net > 0  AND  PF >= 1.30  AND  WR >= 56.5%
  - TIER3_BORDERLINE : OOS net > 0  AND  PF >  1.10  AND  WR >  53.0%
  - TIER4_WATCHLIST  : OOS net > 0  (profitable, 3-4 pts below borderline; paper-only)
  - DELETED          : OOS net <= 0 (negative EV — pruned from codebase)
  - LOW_N            : n_oos < 30   (insufficient blind sample)
  - FLAT_NEEDS_BOOK  : zero variance without live L2 orderbook feed
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TierId = Literal[
    "TIER1_PROMOTED",
    "TIER2_MIDDLE",
    "TIER3_BORDERLINE",
    "TIER4_WATCHLIST",
    "DELETED",
    "LOW_N",
    "FLAT_NEEDS_BOOK",
]


@dataclass(frozen=True)
class TierMeta:
    tier: TierId
    label: str
    color: str
    live_eligible: bool


TIER_META: dict[TierId, TierMeta] = {
    "TIER1_PROMOTED": TierMeta("TIER1_PROMOTED", "TIER 1 · PROMOTED", "#22c55e", True),
    "TIER2_MIDDLE": TierMeta("TIER2_MIDDLE", "TIER 2 · MIDDLE", "#38bdf8", True),
    "TIER3_BORDERLINE": TierMeta("TIER3_BORDERLINE", "TIER 3 · BORDERLINE", "#facc15", True),
    "TIER4_WATCHLIST": TierMeta("TIER4_WATCHLIST", "TIER 4 · WATCHLIST", "#94a3b8", False),
    "DELETED": TierMeta("DELETED", "DELETED (NEG EV)", "#f43f5e", False),
    "LOW_N": TierMeta("LOW_N", "LOW N (<30)", "#64748b", False),
    "FLAT_NEEDS_BOOK": TierMeta("FLAT_NEEDS_BOOK", "L2 BOOK ONLY", "#a78bfa", False),
}

TIER1_MIN_PF = 1.50
TIER1_MIN_WR = 60.0
TIER2_MIN_PF = 1.30
TIER2_MIN_WR = 56.5
TIER3_MIN_PF = 1.10
TIER3_MIN_WR = 53.0
MIN_OOS_TRADES = 30


def classify_formula_tier(
    *,
    oos_net_bp: float,
    oos_pf: float,
    oos_wr_pct: float,
    n_oos: int,
    needs_book: bool = False,
) -> TierId:
    """Classify a signal/formula purely from blind out-of-sample metrics."""
    if needs_book:
        return "FLAT_NEEDS_BOOK"
    if n_oos < MIN_OOS_TRADES:
        return "LOW_N"
    if oos_net_bp <= 0.0:
        return "DELETED"
    if oos_pf >= TIER1_MIN_PF and oos_wr_pct >= TIER1_MIN_WR:
        return "TIER1_PROMOTED"
    if oos_pf >= TIER2_MIN_PF and oos_wr_pct >= TIER2_MIN_WR:
        return "TIER2_MIDDLE"
    if oos_pf > TIER3_MIN_PF and oos_wr_pct > TIER3_MIN_WR:
        return "TIER3_BORDERLINE"
    return "TIER4_WATCHLIST"


def tier_badge(tier: TierId) -> dict[str, object]:
    m = TIER_META[tier]
    return {
        "tier": m.tier,
        "label": m.label,
        "color": m.color,
        "live_eligible": m.live_eligible,
    }
