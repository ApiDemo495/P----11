"""Pluggable Execution Venue Profile system (exchange/broker agnostic).

Decouples strategy logic from any single exchange, broker, or account type.
Defaults to `binance_usdm` solely because `data/market_store/lake.db` stores
Binance history — switching to Bybit, OKX, Spot, or a custom CFD broker
immediately updates fees, carry/swap costs, lot/step filters, min stop
distance, leverage/stop-out guards, and per-asset $10 eligibility badges.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .silence import record as _silence_rec

ROOT = Path(__file__).resolve().parents[1]
PROFILE_STATE_PATH = ROOT / "data" / "venue_profile.json"

DEFAULT_REF_PRICES: dict[str, float] = {
    "BTC": 60000.0,
    "ETH": 2000.0,
    "BNB": 550.0,
    "SOL": 100.0,
    "PAXG": 3000.0,
}


@dataclass
class SymbolFilter:
    tick_size: float = 0.01
    step_size: float = 0.001
    min_qty: float = 0.001
    min_notional: float = 5.0
    min_stop_bps: float = 0.0
    contract_size: float = 1.0  # units of base asset per 1.0 lot


@dataclass
class VenueProfile:
    id: str
    label: str
    kind: str  # "perp" | "spot" | "cfd"
    taker_rt_bps: float
    maker_rt_bps: float
    bnb_discount_available: bool = False
    bnb_discount_enabled: bool = False
    bnb_discount_factor: float = 0.90  # 10% off futures; 0.75 (25% off) for spot
    spread_bps: float = 0.0
    slippage_bps: float = 1.0
    uses_funding: bool = True
    swap_bps_per_day: float = 0.0
    long_only: bool = False
    max_leverage: float = 1.0
    stop_out_pct: float = 50.0
    max_risk_pct: float = 2.0
    min_stop_bps: float = 0.0
    default_min_lot: float = 0.001
    default_min_notional: float = 5.0
    note: str = ""
    symbol_filters: dict[str, SymbolFilter] = field(default_factory=dict)

    def effective_taker_rt_bps(self) -> float:
        base = self.taker_rt_bps
        if self.bnb_discount_available and self.bnb_discount_enabled:
            base *= self.bnb_discount_factor
        return round(base + self.spread_bps + 2.0 * self.slippage_bps, 3)

    def effective_maker_rt_bps(self) -> float:
        base = self.maker_rt_bps
        if self.bnb_discount_available and self.bnb_discount_enabled:
            base *= self.bnb_discount_factor
        return round(base, 3)

    def fee_rt_bps_only(self, *, maker: bool = False) -> float:
        base = self.maker_rt_bps if maker else self.taker_rt_bps
        if self.bnb_discount_available and self.bnb_discount_enabled:
            base *= self.bnb_discount_factor
        return round(base, 3)

    def filter_for(self, asset: str) -> SymbolFilter:
        a = asset.upper().replace("USDT", "").strip()
        if a in self.symbol_filters:
            return self.symbol_filters[a]
        return SymbolFilter(
            step_size=self.default_min_lot,
            min_qty=self.default_min_lot,
            min_notional=self.default_min_notional,
            min_stop_bps=self.min_stop_bps,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_taker_rt_bps"] = self.effective_taker_rt_bps()
        d["effective_maker_rt_bps"] = self.effective_maker_rt_bps()
        return d


def _binance_filters() -> dict[str, SymbolFilter]:
    return {
        "BTC": SymbolFilter(tick_size=0.1, step_size=0.001, min_qty=0.001, min_notional=50.0),
        "ETH": SymbolFilter(tick_size=0.01, step_size=0.001, min_qty=0.001, min_notional=20.0),
        "BNB": SymbolFilter(tick_size=0.01, step_size=0.01, min_qty=0.01, min_notional=20.0),
        "SOL": SymbolFilter(tick_size=0.01, step_size=0.01, min_qty=0.01, min_notional=20.0),
        "PAXG": SymbolFilter(tick_size=0.01, step_size=0.001, min_qty=0.001, min_notional=5.0),
    }


def _perp_filters_generic(btc_min: float = 50.0) -> dict[str, SymbolFilter]:
    return {
        "BTC": SymbolFilter(tick_size=0.1, step_size=0.001, min_qty=0.001, min_notional=btc_min),
        "ETH": SymbolFilter(tick_size=0.01, step_size=0.001, min_qty=0.001, min_notional=20.0),
        "BNB": SymbolFilter(tick_size=0.01, step_size=0.01, min_qty=0.01, min_notional=10.0),
        "SOL": SymbolFilter(tick_size=0.01, step_size=0.01, min_qty=0.01, min_notional=10.0),
    }


def _cfd_filters() -> dict[str, SymbolFilter]:
    return {
        "BTC": SymbolFilter(tick_size=0.1, step_size=0.01, min_qty=0.01, min_notional=0.0, min_stop_bps=25.0),
        "ETH": SymbolFilter(tick_size=0.01, step_size=0.1, min_qty=0.1, min_notional=0.0, min_stop_bps=30.0),
        "BNB": SymbolFilter(tick_size=0.01, step_size=0.1, min_qty=0.1, min_notional=0.0, min_stop_bps=35.0),
        "SOL": SymbolFilter(tick_size=0.01, step_size=1.0, min_qty=1.0, min_notional=0.0, min_stop_bps=40.0),
        "PAXG": SymbolFilter(tick_size=0.01, step_size=0.01, min_qty=0.01, min_notional=0.0, min_stop_bps=15.0),
    }


def builtin_presets() -> dict[str, VenueProfile]:
    """Fresh copies of the 5 built-in Execution Venue Profiles."""
    return {
        "binance_usdm": VenueProfile(
            id="binance_usdm",
            label="Binance USD-M Futures (VIP 0)",
            kind="perp",
            taker_rt_bps=10.0,
            maker_rt_bps=4.0,
            bnb_discount_available=True,
            bnb_discount_enabled=False,
            bnb_discount_factor=0.90,  # 9.0 / 3.6 bp RT with BNB
            spread_bps=0.0,
            slippage_bps=1.0,
            uses_funding=True,
            max_leverage=1.0,
            default_min_notional=20.0,
            note="Default baseline matching lake.db historical archive. Optional 10% BNB discount.",
            symbol_filters=_binance_filters(),
        ),
        "bybit_perp": VenueProfile(
            id="bybit_perp",
            label="Bybit USDT Perpetual",
            kind="perp",
            taker_rt_bps=11.0,
            maker_rt_bps=4.0,
            bnb_discount_available=False,
            spread_bps=0.0,
            slippage_bps=1.0,
            uses_funding=True,
            max_leverage=1.0,
            default_min_notional=10.0,
            note="VIP 0 linear perp schedule (0.055% taker / 0.02% maker per side).",
            symbol_filters=_perp_filters_generic(btc_min=20.0),
        ),
        "okx_perp": VenueProfile(
            id="okx_perp",
            label="OKX USDT Perpetual",
            kind="perp",
            taker_rt_bps=10.0,
            maker_rt_bps=4.0,
            bnb_discount_available=False,
            spread_bps=0.0,
            slippage_bps=1.0,
            uses_funding=True,
            max_leverage=1.0,
            default_min_notional=10.0,
            note="Regular tier linear perp schedule (0.05% taker / 0.02% maker per side).",
            symbol_filters=_perp_filters_generic(btc_min=20.0),
        ),
        "spot_generic": VenueProfile(
            id="spot_generic",
            label="Spot Generic / PAXG (VIP 0)",
            kind="spot",
            taker_rt_bps=20.0,
            maker_rt_bps=20.0,
            bnb_discount_available=True,
            bnb_discount_enabled=False,
            bnb_discount_factor=0.75,  # 15.0 bp RT with BNB
            spread_bps=0.0,
            slippage_bps=1.0,
            uses_funding=False,
            long_only=True,
            max_leverage=1.0,
            default_min_notional=5.0,
            note="Long-only spot, no funding. Used for PAXGUSDT and spot-only accounts.",
            symbol_filters={
                k: SymbolFilter(tick_size=0.01, step_size=0.001, min_qty=0.001, min_notional=5.0)
                for k in ("BTC", "ETH", "BNB", "SOL", "PAXG")
            },
        ),
        "custom_cfd": VenueProfile(
            id="custom_cfd",
            label="Custom CFD Broker (Editable)",
            kind="cfd",
            taker_rt_bps=0.0,
            maker_rt_bps=0.0,
            bnb_discount_available=False,
            spread_bps=12.0,
            slippage_bps=2.0,
            uses_funding=False,
            swap_bps_per_day=3.0,
            max_leverage=1.0,
            stop_out_pct=50.0,
            min_stop_bps=25.0,
            default_min_lot=0.01,
            default_min_notional=0.0,
            note="Placeholder CFD defaults — edit commission, spread, swap/day, min lot & min stop in Settings.",
            symbol_filters=_cfd_filters(),
        ),
    }


def _floor_to_step(val: float, step: float) -> float:
    if val <= 0:
        return 0.0
    if step <= 0:
        return float(val)
    n = math.floor(val / step + 1e-12)
    dec = max(0, -int(math.floor(math.log10(step))))
    return round(n * step, min(12, dec + 2))


def min_legal_notional(profile: VenueProfile, asset: str, price: float) -> tuple[float, float]:
    """Return (min_qty, min_notional_usdt) genuinely accepted on this venue at `price`."""
    f = profile.filter_for(asset)
    px = max(1e-9, float(price))
    step = max(f.step_size, 0.0)
    qty = max(f.min_qty, step if step > 0 else 0.0)
    if f.min_notional > 0 and qty * px < f.min_notional - 1e-9:
        raw_need = f.min_notional / px
        if step > 0:
            n = math.ceil(raw_need / step - 1e-12)
            dec = max(0, -int(math.floor(math.log10(step))))
            qty = round(n * step, min(12, dec + 2))
        else:
            qty = raw_need
    return qty, round(qty * px, 2)


def asset_eligibility(
    profile: VenueProfile,
    asset: str,
    price: float,
    *,
    equity_usdt: float = 10.0,
    risk_pct: float = 1.0,
    stop_bps: float = 150.0,
    reduce_only: bool = False,
) -> dict[str, Any]:
    """Compute honest per-asset order eligibility for `equity_usdt` on `profile`.

    - Entry orders ALWAYS floor quantity to step size (never round UP past risk limits).
    - Closing `reduce_only=True` TP/SL orders are exempt from min_notional.
    - Returns badge: `EXECUTABLE`, `NEEDS $X+ AT 1x`, or
      `BLOCKED: EFFECTIVE LEVERAGE / STOP-OUT RISK`.
    """
    a = asset.upper().replace("USDT", "").strip()
    px = float(price or DEFAULT_REF_PRICES.get(a, 1.0))
    eq = max(0.0, float(equity_usdt))
    f = profile.filter_for(a)

    if reduce_only:
        return {
            "asset": a,
            "venue": profile.id,
            "reduce_only": True,
            "eligible": True,
            "badge": "EXECUTABLE (REDUCE-ONLY)",
            "reason": "reduceOnly closing TP/SL order is exempt from min_notional",
        }

    if profile.kind == "perp" and a == "PAXG":
        return {
            "asset": a,
            "venue": profile.id,
            "eligible": False,
            "badge": "UNLISTED (USE spot_generic)",
            "min_notional_usdt": None,
            "reason": "PAXGUSDT has no USD-M perp on standard crypto perp venues; switch to spot_generic",
        }

    min_qty, min_notional = min_legal_notional(profile, a, px)
    eff_lev_at_min = (min_notional / eq) if eq > 0 else float("inf")

    # Max budget allowed by risk_pct and max_leverage (never round up past this!)
    stop_frac = max(1e-5, float(stop_bps) / 10_000.0)
    risk_usdt = eq * max(0.001, float(risk_pct)) / 100.0
    max_notional_risk = risk_usdt / stop_frac
    max_notional_lev = eq * max(1.0, profile.max_leverage)
    approved_notional = min(max_notional_risk, max_notional_lev)
    floored_qty = _floor_to_step(approved_notional / max(px, 1e-9), f.step_size)

    stop_too_tight = f.min_stop_bps > 0 and stop_bps < f.min_stop_bps
    if stop_too_tight:
        return {
            "asset": a,
            "venue": profile.id,
            "price": round(px, 4),
            "min_qty": min_qty,
            "min_notional_usdt": min_notional,
            "approved_qty": floored_qty,
            "effective_leverage_at_min": round(eff_lev_at_min, 2) if math.isfinite(eff_lev_at_min) else None,
            "eligible": False,
            "badge": "BLOCKED: MIN STOP DISTANCE",
            "reason": f"stop {stop_bps:.0f} bp < venue min_stop_bps {f.min_stop_bps:.0f} bp",
        }

    if floored_qty < min_qty - 1e-12 or floored_qty * px < min_notional - 1e-9:
        if eff_lev_at_min >= 5.0 or (profile.kind == "cfd" and eff_lev_at_min > profile.max_leverage):
            badge = "BLOCKED: EFFECTIVE LEVERAGE / STOP-OUT RISK"
            reason = (
                f"min legal order {min_qty:g} {a} (~${min_notional:.2f}) = "
                f"{eff_lev_at_min:.1f}x effective leverage on ${eq:.2f} equity"
            )
        else:
            badge = f"NEEDS ${min_notional:.0f}+ AT 1x"
            reason = (
                f"floored risk-sized qty {floored_qty:g} {a} (~${floored_qty * px:.2f}) "
                f"< min legal order {min_qty:g} {a} (~${min_notional:.2f})"
            )
        return {
            "asset": a,
            "venue": profile.id,
            "price": round(px, 4),
            "min_qty": min_qty,
            "min_notional_usdt": min_notional,
            "approved_qty": floored_qty,
            "effective_leverage_at_min": round(eff_lev_at_min, 2) if math.isfinite(eff_lev_at_min) else None,
            "eligible": False,
            "badge": badge,
            "reason": reason,
        }

    return {
        "asset": a,
        "venue": profile.id,
        "price": round(px, 4),
        "min_qty": min_qty,
        "min_notional_usdt": min_notional,
        "approved_qty": floored_qty,
        "approved_notional_usdt": round(floored_qty * px, 2),
        "effective_leverage_at_min": round(eff_lev_at_min, 2),
        "eligible": True,
        "badge": "EXECUTABLE",
        "reason": f"floored qty {floored_qty:g} {a} (~${floored_qty * px:.2f}) meets {profile.label} filters",
    }


_LOCK = threading.RLock()
_ACTIVE_ID: str = "binance_usdm"
_OVERRIDES: dict[str, dict[str, Any]] = {}


def _load_state() -> None:
    global _ACTIVE_ID, _OVERRIDES
    if not PROFILE_STATE_PATH.exists():
        return
    try:
        raw = json.loads(PROFILE_STATE_PATH.read_text(encoding="utf-8"))
        aid = str(raw.get("active_id") or "binance_usdm")
        if aid in builtin_presets():
            _ACTIVE_ID = aid
        ov = raw.get("overrides") or {}
        if isinstance(ov, dict):
            _OVERRIDES = ov
    except (OSError, ValueError) as _sexc:
        _silence_rec("venue_profiles:377", _sexc)


def _save_state() -> None:
    try:
        PROFILE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROFILE_STATE_PATH.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"active_id": _ACTIVE_ID, "overrides": _OVERRIDES, "updated_at": time.time()}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, PROFILE_STATE_PATH)
    except (OSError, ValueError) as _sexc:
        _silence_rec("venue_profiles:390", _sexc)


_load_state()


_EDITABLE_FIELDS = (
    "bnb_discount_enabled",
    "taker_rt_bps",
    "maker_rt_bps",
    "spread_bps",
    "slippage_bps",
    "swap_bps_per_day",
    "min_stop_bps",
    "default_min_lot",
    "default_min_notional",
    "max_leverage",
    "stop_out_pct",
    "max_risk_pct",
)


def _apply_override(p: VenueProfile, ov: dict[str, Any]) -> VenueProfile:
    for k in _EDITABLE_FIELDS:
        if k in ov and ov[k] is not None:
            cur = getattr(p, k)
            if isinstance(cur, bool):
                setattr(p, k, bool(ov[k]))
            else:
                setattr(p, k, max(0.0, float(ov[k])))
    if p.id == "custom_cfd" and "default_min_lot" in ov:
        ml = max(1e-6, float(ov["default_min_lot"]))
        for sf in p.symbol_filters.values():
            sf.step_size = ml
            sf.min_qty = ml
    if "min_stop_bps" in ov and ov["min_stop_bps"] is not None:
        msb = max(0.0, float(ov["min_stop_bps"]))
        for sf in p.symbol_filters.values():
            sf.min_stop_bps = msb
    return p


def get_active_profile() -> VenueProfile:
    with _LOCK:
        presets = builtin_presets()
        p = presets.get(_ACTIVE_ID, presets["binance_usdm"])
        ov = _OVERRIDES.get(p.id)
        if isinstance(ov, dict):
            _apply_override(p, ov)
        return p


def set_active_profile(profile_id: str, overrides: dict[str, Any] | None = None) -> VenueProfile:
    global _ACTIVE_ID
    presets = builtin_presets()
    pid = str(profile_id or "").strip().lower()
    if pid not in presets:
        raise ValueError(f"unknown venue profile {pid!r}; choose from {sorted(presets)}")
    with _LOCK:
        _ACTIVE_ID = pid
        if overrides:
            cur = dict(_OVERRIDES.get(pid) or {})
            for k, v in overrides.items():
                if k in _EDITABLE_FIELDS:
                    cur[k] = v
            _OVERRIDES[pid] = cur
        _save_state()
    return get_active_profile()


def list_profiles(equity_usdt: float = 10.0, prices: dict[str, float] | None = None) -> dict[str, Any]:
    px_map = dict(DEFAULT_REF_PRICES)
    if prices:
        for k, v in prices.items():
            if v and float(v) > 0:
                px_map[k.upper().replace("USDT", "")] = float(v)
    with _LOCK:
        presets = builtin_presets()
        active = get_active_profile()
        out_presets = []
        for pid, p in presets.items():
            ov = _OVERRIDES.get(pid)
            if isinstance(ov, dict):
                _apply_override(p, ov)
            out_presets.append(p.to_dict())
    elig = {
        a: asset_eligibility(active, a, px_map.get(a, 1.0), equity_usdt=equity_usdt)
        for a in ("BTC", "ETH", "BNB", "SOL", "PAXG")
    }
    return {
        "ok": True,
        "active_id": active.id,
        "active": active.to_dict(),
        "presets": out_presets,
        "equity_usdt": round(float(equity_usdt), 2),
        "eligibility": elig,
    }
