"""Typed Single-Source-of-Truth configuration snapshot & PAXG routing helpers.

All API views, frontend boot hydration (`GET /api/meta/config`), and venue/market
guards read from here instead of duplicating hardcoded literals.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import (
    CONFIDENCE_FLOOR,
    INTRADAY_MAX_TRADES_PER_DAY,
    INTRADAY_MIN_TRADES_PER_DAY,
    ISSUE_BAR,
    SYMBOL_ORDER,
    SYMBOLS,
    TF_HARD_EXPIRY,
    TF_MAX_DURATION_MIN,
    TF_MAX_DURATION_MULT,
    TF_ORDER,
    TIMEFRAMES,
    TWO_TO_ONE_LANE,
    asset_issue_floor,
)
from .venue_profiles import VenueProfile, builtin_presets, list_profiles

SPOT_ONLY_ASSETS: frozenset[str] = frozenset({"PAXG"})


def norm_asset(symbol: str) -> str:
    """Normalize 'PAXGUSDT' / 'paxg' -> 'PAXG'."""
    return str(symbol or "").upper().strip().replace("USDT", "")


def is_spot_only(symbol: str) -> bool:
    """True for assets restricted strictly to spot long-only execution (PAXG)."""
    return norm_asset(symbol) in SPOT_ONLY_ASSETS


def route_market(symbol: str) -> str:
    """Canonical SQL `bars`/`funding` market scope for an asset."""
    return "spot" if is_spot_only(symbol) else "futures_um"


def route_venue_id(symbol: str, default_perp_venue: str = "binance_usdm") -> str:
    """Canonical VenueProfile id for an asset (PAXG -> spot_generic always)."""
    return "spot_generic" if is_spot_only(symbol) else default_perp_venue


def route_venue_profile(symbol: str, default_perp_venue: str = "binance_usdm") -> VenueProfile:
    """Return the canonical VenueProfile for an asset (PAXG strictly spot_generic)."""
    presets = builtin_presets()
    vid = route_venue_id(symbol, default_perp_venue=default_perp_venue)
    return presets.get(vid) or presets["binance_usdm"]


@dataclass(frozen=True)
class TimeframeSpec:
    tf: str
    minutes: int
    targets: tuple[int, ...]
    hard_expiry: bool
    max_duration_mult: float
    max_duration_min: int
    two_to_one: bool


@dataclass(frozen=True)
class StrategyMeta:
    id: str
    role: str
    status: str
    venue_kind: str


STRATEGY_ROSTER: tuple[StrategyMeta, ...] = (
    StrategyMeta("INTRADAY_NX_v1", "intraday_2to4_per_day", "KEEP (Maker 4bp RT)", "perp"),
    StrategyMeta("NEXUS_D20_3to1_AR_VR_SC", "swing_information_geometry", "CANDIDATE (FORWARD-TEST)", "perp"),
    StrategyMeta("SHIELD_75Carry_25C7r10", "low_mdd_carry_blend", "CANDIDATE (FORWARD-TEST)", "perp"),
    StrategyMeta("BO_stp_d20_s2.0_k0.18_LS", "selective_trigger_breakout", "PROMOTED (PAPER-DEFAULT)", "perp"),
    StrategyMeta("PAXG_tsmom_30_60_LO", "gold_spot_long_only", "EXPERIMENTAL (PAPER-ONLY)", "spot"),
)


@dataclass(frozen=True)
class RuntimeConfigSnapshot:
    schema_version: int
    symbols: dict[str, str]
    symbol_order: tuple[str, ...]
    spot_only_assets: tuple[str, ...]
    tf_order: tuple[str, ...]
    timeframes: tuple[TimeframeSpec, ...]
    tf_hard_expiry: bool
    tf_max_duration_mult: dict[str, float]
    tf_max_duration_min: dict[str, int]
    two_to_one_lane: str
    intraday_daily_quota: tuple[int, int]
    confidence_floor: float
    issue_bar: float
    issue_floor_effective: float
    venue_profiles: dict[str, Any]
    strategies: tuple[StrategyMeta, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "schema_version": self.schema_version,
            "symbols": dict(self.symbols),
            "symbol_order": list(self.symbol_order),
            "paxg_policy": {
                "spot_only_assets": list(self.spot_only_assets),
                "market": "spot",
                "venue_id": "spot_generic",
                "long_only": True,
                "excluded_from_crypto_beta_baskets": True,
                "strategy_badge": "EXPERIMENTAL (PAPER-ONLY)",
            },
            "tf_order": list(self.tf_order),
            "timeframes": {s.tf: asdict(s) for s in self.timeframes},
            "tf_hard_expiry": self.tf_hard_expiry,
            "tf_max_duration_mult": dict(self.tf_max_duration_mult),
            "tf_max_duration_min": dict(self.tf_max_duration_min),
            "two_to_one_lane": self.two_to_one_lane,
            "intraday_daily_quota": {
                "min": self.intraday_daily_quota[0],
                "max": self.intraday_daily_quota[1],
            },
            "confidence_floor": self.confidence_floor,
            "issue_bar": self.issue_bar,
            "issue_floor_effective": self.issue_floor_effective,
            "venue_profiles": dict(self.venue_profiles),
            "strategies": [asdict(s) for s in self.strategies],
        }


def build_runtime_config(equity_usdt: float = 10.0) -> dict[str, Any]:
    """Assemble the canonical runtime configuration snapshot for `/api/meta/config`."""
    tf_specs = tuple(
        TimeframeSpec(
            tf=tf,
            minutes=int(TIMEFRAMES[tf]["minutes"]),
            targets=tuple(int(x) for x in TIMEFRAMES[tf]["targets"]),
            hard_expiry=bool(TIMEFRAMES[tf].get("hard_expiry", True)),
            max_duration_mult=float(TF_MAX_DURATION_MULT[tf]),
            max_duration_min=int(TF_MAX_DURATION_MIN[tf]),
            two_to_one=(tf == TWO_TO_ONE_LANE),
        )
        for tf in TF_ORDER
    )
    snap = RuntimeConfigSnapshot(
        schema_version=1,
        symbols=dict(SYMBOLS),
        symbol_order=tuple(SYMBOL_ORDER),
        spot_only_assets=tuple(sorted(SPOT_ONLY_ASSETS)),
        tf_order=tuple(TF_ORDER),
        timeframes=tf_specs,
        tf_hard_expiry=bool(TF_HARD_EXPIRY),
        tf_max_duration_mult=dict(TF_MAX_DURATION_MULT),
        tf_max_duration_min=dict(TF_MAX_DURATION_MIN),
        two_to_one_lane=TWO_TO_ONE_LANE,
        intraday_daily_quota=(int(INTRADAY_MIN_TRADES_PER_DAY), int(INTRADAY_MAX_TRADES_PER_DAY)),
        confidence_floor=float(CONFIDENCE_FLOOR),
        issue_bar=float(ISSUE_BAR),
        issue_floor_effective=float(asset_issue_floor("BTC")),
        venue_profiles=list_profiles(equity_usdt=equity_usdt),
        strategies=STRATEGY_ROSTER,
    )
    return snap.to_dict()
