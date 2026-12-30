"""Volatility-scaled triple barriers, with an explicit friction floor.

Why this module exists: the lab (`backtest/results/ALPHA_LAB.md`) scored
the same signals against the SAME trade geometry the app ships — a fixed
2:1 target/stop in units of realised σ — and against multiples chosen on
each train fold.  Two findings drove the design here:

  1. Barrier geometry matters more than the entry side once friction is
     charged.  At 2 h, a 1 σ excursion is 15–25 bp on BTC/ETH, so a 12 bp
     round trip eats half of a 1 σ target.  Any barrier closer than
     `FRICTION_MULT ×` friction is a guaranteed loser no matter how good
     the direction call is.
  2. The fitted multiples drift with regime (k_pt 1.0–2.5), so the app
     should not hard-code a single pair forever; it should scale by the
     measured σ of the lane and enforce the friction floor.

Live use is deliberately conservative: `vol_scaled()` returns the barrier
distances, the multiples used, and `floor_ok`.  The level contract keeps
its own measured-move ladder (one rung per horizon, frozen at the lock);
this block only (a) supplies the σ anchors, (b) refuses a geometry that
cannot clear friction, and (c) is published as telemetry so the UI can
show *why* a window is watch-only.
"""
from __future__ import annotations

import math

# per-timeframe multiples (k_pt, k_sl) in units of the lane's realised σ.
# Defaults are the medians of the walk-forward fits, widened slightly for
# the longer horizons where σ is larger and the relative cost of the stop
# is smaller.
#
# ── THE LANE'S TARGET RATIO IS NOT FREE TO CHOOSE (2026-11-28) ──────────
# `tf5` IS the 2:1 lane (config.TWO_TO_ONE_LANE = "tf5"); contracts.py sets
# the 1:1 minimum, barriers.vol_scaled() defaults to 2:1, and tier ladders
# scale targets per WR tier. Every card footnotes its own contract ratio.
# target as "2:1 (global default)". `TF1` read (1.5, 1.0) here, so the only
# lane the whole 2:1 thesis is stated about was publishing a 1.5:1 pair —
# TP:SL 1.61:1 on the live board while the hero advertised 2:1. Whichever
# number is right, they cannot both be: the ratio is now DERIVED from the
# 2:1 lane's own stop multiple, so the geometry and the copy cannot drift
# apart again. (1.5, 1.0) is kept in the comment because it is where the
# walk-forward median sat; the lane cannot use it.
TWO_TO_ONE_K_SL = 1.0
MULTIPLES = {
    "TF1": (2.0 * TWO_TO_ONE_K_SL, TWO_TO_ONE_K_SL),
    "TF2": (2.0, 1.0),
    "TF3": (2.0, 1.0),
    "TF4": (2.0, 1.0),
    "TF5": (2.0, 1.0),
}
FRICTION_MULT = 3.0      # a TP thinner than 3× friction is not a trade
MAX_SIGMA_MULT = 4.0     # never ask for more than 4 σ in a single window


def friction_floor_bps(friction_bps: float = 12.0) -> float:
    """Minimum TP distance that can survive the round trip."""
    return max(6.0, float(friction_bps) * FRICTION_MULT)


#: MINIMUM FEE CLEARANCE for the Hard(80%)/Extreme(90%) tiers
#: (closed-loop mandate 2026-12-10): TP must exceed 2.2 × the full
#: round trip, so EVERY winning trade nets positive profit after
#: fees with margin — the substitute those tiers use instead of the
#: p > breakeven EV floor (at R ≤ 0.40 the fee-inclusive breakeven
#: sits above any quotable win probability, so the floor would
#: refuse every sub-0.25R rung the mandate unlocks).
FEE_CLEAR_MULT = 2.2


def fee_clearance_ok(tp_bps: float, round_trip_bps: float,
                     mult: float = FEE_CLEAR_MULT) -> dict:
    """``{ok, tp_bps, required_bps, mult, note}`` for one geometry.

    ``tp_bps`` is the target distance in bps of entry (r × stop);
    ``round_trip_bps`` the venue round trip (fee + slippage both
    ways, backtest.data.venue_rt).  Non-finite inputs fail safe.
    """
    try:
        tp = float(tp_bps)
        rt = float(round_trip_bps)
        m = float(mult)
    except (TypeError, ValueError):
        return {"ok": False, "tp_bps": None, "required_bps": None,
                "mult": None, "note": "unmeasurable fee clearance"}
    if (math.isnan(tp) or math.isnan(rt) or math.isnan(m)
            or not (rt > 0 and m > 0)):
        return {"ok": False, "tp_bps": None,
                "required_bps": (round(2.2 * rt, 2)
                                 if not math.isnan(rt) else None),
                "mult": None if math.isnan(m) else m,
                "note": "no measured round trip — fee clearance "
                        "cannot be certified"}
    req = m * rt
    ok = tp > req
    return {"ok": ok, "tp_bps": round(tp, 2),
            "required_bps": round(req, 2), "mult": m,
            "note": (f"TP {tp:.1f}bp > {m:g}× round trip "
                     f"({req:.1f}bp) — every win clears fees"
                     if ok else
                     f"TP {tp:.1f}bp ≤ {m:g}× round trip "
                     f"({req:.1f}bp) — winning trades would not "
                     f"clear fees with margin")}


def vol_scaled(sigma_bps: float | None, tf: str = "TF1",
               friction_bps: float = 12.0) -> dict:
    """Barrier distances from the lane's realised σ.

    Returns `{ok, tp_bps, sl_bps, k_pt, k_sl, sigma_bps, floor_bps,
    reason}`.  `ok=False` means the geometry cannot clear friction — the
    caller may still display the numbers, but must not present them as
    tradable.
    """
    k_pt, k_sl = MULTIPLES.get(str(tf).upper(), MULTIPLES["TF1"])
    floor = friction_floor_bps(friction_bps)
    try:
        sig = float(sigma_bps) if sigma_bps is not None else 0.0
    except (TypeError, ValueError):
        sig = 0.0
    if not math.isfinite(sig) or sig <= 0:
        return {"ok": False, "tp_bps": None, "sl_bps": None, "k_pt": k_pt,
                "k_sl": k_sl, "sigma_bps": None, "floor_bps": round(floor, 2),
                "reason": "no realised σ yet"}
    sig = min(sig, 400.0)
    sl = k_sl * sig
    tp_raw = k_pt * sig
    # Preserve the measured stop. The target is derived from that same
    # distance; a friction shortfall makes the geometry ineligible rather
    # than silently widening the stop or publishing a different ratio.
    tp = max(1.0 * sl, tp_raw)
    tp = min(tp, 4.0 * sl)
    ok = floor <= tp <= 4.0 * sl
    return {
        "ok": ok,
        "tp_bps": round(tp, 2),
        "sl_bps": round(sl, 2),
        "ratio": round(tp / sl, 2) if sl > 0 else None,
        "k_pt": k_pt, "k_sl": k_sl,
        "sigma_bps": round(sig, 2),
        "floor_bps": round(floor, 2),
        "reason": ("clears friction" if ok else
                   f"target {tp:.1f}bp < friction floor {floor:.1f}bp — "
                   f"watch-only, the round trip eats it"),
    }


# ── Part 6 (2026-12): dynamic break-even protection ────────────────────
#: Once a trade covers this fraction of the distance to its target the
#: stop RATCHETS to entry + the round-trip fee buffer: a winner that
#: reversed after 60% progress must never pay a full stop-out.
BE_RATCHET_FRAC = 0.60


def breakeven_ratchet(entry: float, stop: float, target: float,
                      price: float, *, direction: int,
                      round_trip_bps: float = 12.0) -> dict:
    """Ratchet ``stop`` toward break-even once ``price`` has covered
    ``BE_RATCHET_FRAC`` of the entry→target distance.

    ``price`` is the FAVOURABLE extreme of the bar being marked (high
    for a long, low for a short). Returns ``{ratchet, stop, progress,
    note}``; the stop only ever moves in the trade's favour and never
    past ``target``. Non-finite inputs fail safe (no ratchet).
    """
    try:
        e, s, t, px = float(entry), float(stop), float(target), float(price)
        d = 1 if int(direction) > 0 else (-1 if int(direction) < 0 else 0)
        rt = float(round_trip_bps)
    except (TypeError, ValueError):
        return {"ratchet": False, "stop": None, "progress": None,
                "note": "unmeasurable ratchet inputs"}
    if d == 0 or not (e > 0 and t > 0) or (t - e) * d <= 0:
        return {"ratchet": False, "stop": None, "progress": None,
                "note": "target not on the trade's side of entry"}
    # (px − e)/(t − e) is direction-signed correctly for BOTH sides:
    # a short's target sits BELOW entry, so both deltas flip together.
    progress = (px - e) / (t - e)
    if (not math.isfinite(progress)
            or progress + 1e-12 < BE_RATCHET_FRAC):
        return {"ratchet": False, "stop": round(s, 8),
                "progress": (round(progress, 4)
                             if math.isfinite(progress) else None),
                "note": f"below the {int(BE_RATCHET_FRAC * 100)}% trigger"}
    # entry + round-trip fee buffer: the winner locks a hair over
    # break-even, enough that a reversal closes at ≥ -fees, not -R.
    be_stop = e + d * e * max(rt, 0.0) / 1e4
    if (be_stop - px) * d >= 0:
        return {"ratchet": False, "stop": round(s, 8),
                "progress": round(progress, 4),
                "note": (f"fee-adjusted break-even ({rt:g}bp) would cross "
                         f"current price {px:g} — refusing bogus stop-out")}
    # TRAILING (Part-4 mandate): beyond the 60% trigger the stop keeps
    # every further favourable tick — excess progress past the trigger
    # is added to the break-even stop, so at exactly 60% it sits at
    # entry + fees and on any deeper excursion it rides the extreme.
    excess = max(0.0, (px - e) * d - BE_RATCHET_FRAC * (t - e) * d)
    new_stop = be_stop + d * excess
    # never past the target, never past current price, never against the trade
    if d > 0:
        new_stop = min(new_stop, t, px)
        tightened = new_stop > s
    else:
        new_stop = max(new_stop, t, px)
        tightened = new_stop < s
    if not tightened:
        return {"ratchet": False, "stop": round(s, 8),
                "progress": round(progress, 4),
                "note": "current stop already at/above break-even"}
    return {"ratchet": True, "stop": round(new_stop, 8),
            "progress": round(progress, 4),
            "note": (f"{progress * 100:.0f}% to target — stop ratcheted "
                     f"to entry + {rt:g}bp round trip"
                     + (f" + {excess / max(abs(t - e), 1e-12) * 100:.0f}% "
                        "trailing progress" if excess > 0 else ""))}


def swing_trail(entry: float, stop: float, target: float, price: float,
                *, direction: int, swings: list[float],
                min_progress: float = BE_RATCHET_FRAC,
                min_r: float = 2.0, max_r: float = 4.0) -> dict:
    """PART-6 TRAILING STOPS — trail behind confirmed 15m/1H PA swings.

    Once the runner has covered ``min_progress`` of entry→target AND its
    target ratio sits in the 2:1–4:1 band, the stop ratchets to the
    swing level just behind price: for a long the highest CONFIRMED
    swing LOW below the current price, for a short the lowest confirmed
    swing HIGH above it. Tighten-only (never moves against the trade),
    never past the target, never above/below price itself. ``swings``
    are fractal pivot prices computed on CLOSED bars only, so a level
    is always already confirmed when it trails.

    Returns ``{trail, stop, swing, progress, note}``.
    """
    try:
        e, s, t, px = float(entry), float(stop), float(target), float(price)
        d = 1 if int(direction) > 0 else (-1 if int(direction) < 0 else 0)
    except (TypeError, ValueError):
        return {"trail": False, "stop": None, "swing": None,
                "progress": None, "note": "unmeasurable trail inputs"}
    if d == 0 or not (e > 0 and t > 0) or (t - e) * d <= 0 or not swings:
        return {"trail": False, "stop": round(s, 8) if s else None,
                "swing": None, "progress": None,
                "note": "no confirmed swing levels"}
    progress = (px - e) / (t - e)
    risk = abs(e - s)
    reward = abs(t - e)
    r_mult = (reward / risk) if risk > 0 else 0.0
    if not math.isfinite(progress) or progress + 1e-12 < min_progress:
        return {"trail": False, "stop": round(s, 8), "swing": None,
                "progress": (round(progress, 4)
                             if math.isfinite(progress) else None),
                "note": f"below the {int(min_progress * 100)}% trigger"}
    if not (min_r - 1e-9 <= r_mult <= max_r + 1e-9):
        return {"trail": False, "stop": round(s, 8), "swing": None,
                "progress": round(progress, 4),
                "note": f"R={r_mult:.2f} outside the {min_r:g}-{max_r:g}:1 "
                        "runner band"}
    cands = []
    for sv in swings:
        try:
            v = float(sv)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v) or v <= 0:
            continue
        if d > 0:
            # swing low strictly behind price, able to tighten
            if v < px and v > s:
                cands.append(v)
        else:
            if v > px and v < s:
                cands.append(v)
    if not cands:
        return {"trail": False, "stop": round(s, 8), "swing": None,
                "progress": round(progress, 4),
                "note": "no swing level between the stop and price"}
    # the LEVEL NEAREST price (just behind it) — the strongest trail
    lvl = max(cands) if d > 0 else min(cands)
    # never past the target
    if d > 0:
        lvl = min(lvl, t)
    else:
        lvl = max(lvl, t)
    return {"trail": True, "stop": round(lvl, 8), "swing": round(lvl, 8),
            "progress": round(progress, 4),
            "note": (f"trailing behind the confirmed {'low' if d > 0 else 'high'} "
                     f"at {lvl:g} (R={r_mult:.2f}, {int(progress * 100)}% "
                     "of target)")}


def levels(entry: float, direction: int, sigma_bps: float, tf: str = "TF1",
           friction_bps: float = 12.0) -> dict:
    """Concrete TP/SL prices around `entry` for `direction`."""
    block = vol_scaled(sigma_bps, tf=tf, friction_bps=friction_bps)
    try:
        e = float(entry)
        d = 1 if int(direction) > 0 else (-1 if int(direction) < 0 else 0)
    except (TypeError, ValueError):
        return {**block, "entry": None, "tp": None, "sl": None}
    if not (e > 0) or d == 0 or block["tp_bps"] is None:
        return {**block, "entry": e if e > 0 else None, "tp": None, "sl": None}
    tp = e * (1 + d * block["tp_bps"] / 1e4)
    sl = e * (1 - d * block["sl_bps"] / 1e4)
    return {**block, "entry": e, "tp": round(tp, 6), "sl": round(sl, 6)}
