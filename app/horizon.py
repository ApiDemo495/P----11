"""Dynamic horizon / friction-clearing geometry.

The deep walk-forward (`backtest/results/ALPHA_LAB_DEEP.md`) made one thing
unambiguous: the *direction* module can be right and the lane can still be
untradable, because a window whose typical excursion σ is smaller than a
few multiples of the round trip cannot pay for itself at ANY hit rate.

Measured on real sub-hour data (2026-01 → 08, BTC/ETH/BNB, 12 bp round trip,
adaptive friction from Kyle's λ):

    TF1 (≈20 min)   σ ≈ 22 bp   friction ≈ 15 bp   tradable   1 %
    TF2 (≈45 min)   σ ≈ 34 bp   friction ≈ 15 bp   tradable  13 %
    TF3 (≈135 min)  σ ≈ 60 bp   friction ≈ 17 bp   tradable  64 %
    TF4 (≈240 min)  σ ≈ 81 bp   friction ≈ 23 bp   tradable  75 %

So the honest architecture is: *choose the horizon where the move clears
the cost*, and tell the user when it does not, instead of dressing a
20-minute coin flip as a signal.

This module is the live implementation of that rule. It takes the lane's
realised σ and the measured friction and decides:

    "tradable"      σ ≥ 3 × friction          → normal issuance
    "marginal"      2 × friction ≤ σ < 3 ×    → watch only, say why
    "untradable"    σ < 2 × friction          → do not present as a trade
"""
from __future__ import annotations

import math

GATE_MULT = 3.0        # σ must clear 3× the round trip
MARGINAL_MULT = 2.0
# §18.1 round trip per asset — now DERIVED from the venue the order path
# actually uses (backtest.data.venue_rt), not hardcoded to Binance spot.
#
# The old table charged the spot taker fee (10 bps/side) on every asset,
# but app/trading.py posts MARKET orders to /fapi/v1/order, i.e. USDⓈ-M
# futures at 5 bps/side. That overcharged every EV figure in the repo by
# ~19 bps a round trip and made the tradability gate refuse windows the
# real execution could have paid for.
from backtest.data import venue_name as _venue_name
from backtest.data import venue_rt as _venue_rt

# Round-trip cost per asset in bps (taker both ways + half-spread). PAXG's
# 20 bps row is gone with the asset; SOL is 14 bps — one of the reasons it
# beat ZEC (20 bps) on the same book depth — a cost fact, not a win rate.
ASSET_RT_BPS = {"BTC": 12.0, "ETH": 12.0, "BNB": 14.0, "SOL": 14.0, "PAXG": 20.0}
DEFAULT_FRICTION_BPS = 12.0            # BTC RT on the default venue


def asset_rt(symbol: str) -> float:
    """The asset's full round trip (bps) on the configured venue."""
    try:
        return float(_venue_rt(str(symbol).upper()))
    except Exception:                                   # pragma: no cover
        try:
            return float(ASSET_RT_BPS.get(symbol, DEFAULT_FRICTION_BPS))
        except (TypeError, ValueError):
            return DEFAULT_FRICTION_BPS


def venue() -> str:
    """Which venue schedule the cost model is pricing."""
    try:
        return str(_venue_name())
    except Exception:                                   # pragma: no cover
        return "binance_fut"


def classify(sigma_bps: float | None, friction_bps: float | None = None,
             gate_mult: float = GATE_MULT) -> dict:
    """Return the lane's tradability state with the arithmetic shown."""
    try:
        sig = float(sigma_bps) if sigma_bps is not None else float("nan")
    except (TypeError, ValueError):
        sig = float("nan")
    try:
        fr = float(friction_bps) if friction_bps is not None else DEFAULT_FRICTION_BPS
    except (TypeError, ValueError):
        fr = DEFAULT_FRICTION_BPS
    if not math.isfinite(fr) or fr <= 0:
        fr = DEFAULT_FRICTION_BPS
    if not math.isfinite(sig) or sig <= 0:
        return {"state": "unknown", "sigma_bps": None, "friction_bps": rounded(fr),
                "ratio": None, "required_bps": rounded(gate_mult * fr),
                "note": "no realised σ yet"}
    ratio = sig / fr
    if ratio >= gate_mult:
        state, note = "tradable", (f"σ {sig:.1f}bp clears {gate_mult:g}× friction "
                                   f"({gate_mult * fr:.1f}bp)")
    elif ratio >= MARGINAL_MULT:
        state, note = "marginal", (f"σ {sig:.1f}bp is only {ratio:.1f}× friction — "
                                   f"watch only, the round trip eats the edge")
    else:
        state, note = "untradable", (f"σ {sig:.1f}bp < {MARGINAL_MULT:g}× friction "
                                     f"({MARGINAL_MULT * fr:.1f}bp): this horizon "
                                     f"cannot pay for itself")
    return {"state": state, "sigma_bps": rounded(sig),
            "friction_bps": rounded(fr), "ratio": rounded(ratio),
            "required_bps": rounded(gate_mult * fr), "note": note}


def rounded(v: float, n: int = 2) -> float:
    return round(float(v), n)


# Measured viability table (deep walk-forward, 12 bp floor). Used by the UI
# to label a timeframe before any live σ is available, and as a prior for
# the "which horizons should I trust" explanation.
#
# ── EVERY ROW MUST SAY WHICH WINDOW IT WAS MEASURED ON (2026-11-28) ────
# Historical rows retain their measured duration, not just a timeframe key.
# Current tf1/tf2/tf5 are 40/60/360m, while those rows were measured at
# 22/44m and no 360m row exists. `prior()` may scale σ as a labelled derived
# estimate, but refuses to carry `tradable_share` across durations because
# resolution frequency is not √-scalable and represents a different experiment.
MEASURED = {
    "TF1": {"sigma_bps": 22.5, "friction_bps": 14.9, "tradable_share": 0.01,
            "window_minutes": 22},
    "TF2": {"sigma_bps": 33.8, "friction_bps": 14.9, "tradable_share": 0.13,
            "window_minutes": 44},
    "TF3": {"sigma_bps": 59.8, "friction_bps": 17.4, "tradable_share": 0.64,
            "window_minutes": 130},
    "TF4": {"sigma_bps": 81.1, "friction_bps": 23.3, "tradable_share": 0.75,
            "window_minutes": 247},
}


def prior(tf: str) -> dict:
    """The measured prior for a timeframe (BTC, 2026-01..08).

    When the lane's configured window differs from the window the row was
    measured on, σ is rescaled by √(now/then) and the result is labelled
    DERIVED. Nothing else is carried over silently.
    """
    m = MEASURED.get(str(tf).upper())
    if not m:
        return {"state": "unknown", "note": "unmeasured timeframe"}
    sig = float(m["sigma_bps"])
    _measured_window = int(m.get("window_minutes") or 0)
    _now_window = 0
    try:
        from .config import TIMEFRAMES
        _now_window = int((TIMEFRAMES.get(str(tf).lower()) or {})
                          .get("minutes") or 0)
    except Exception:
        _now_window = 0
    derived = ""
    share = m.get("tradable_share")
    if _measured_window and _now_window and _now_window != _measured_window:
        sig = sig * math.sqrt(_now_window / _measured_window)
        derived = (f"σ rescaled √({_now_window}/{_measured_window}) from the "
                   f"{_measured_window}-minute measurement — the lane is "
                   f"{_now_window} minutes now; the tradable SHARE is "
                   "dropped because it does not rescale")
        share = None
    c = classify(sig, m["friction_bps"])
    out = {**c, "measured_tradable_share": share,
           "sigma_measured_on_minutes": _measured_window or None,
           "source": "deep walk-forward 2026-01..08"}
    if derived:
        out["derived"] = derived
        out["note"] = f"{c['note']} · {derived}"
    return out
