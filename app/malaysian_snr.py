"""Malaysian Support & Resistance (SNR) Engine + y_zhe_ Confluence Scorer.

Core Malaysian SNR rules (strictly causal — no future lookahead):
  - **A-Shape Resistance (Storyline Peak):** bullish candle body followed by
    bearish candle body whose joint (`max(close[i-1], open[i])`) sits at a
    local peak, confirmed by impulse displacement away (>= 1.5 ATR).
  - **V-Shape Support (Storyline Valley):** bearish candle body followed by
    bullish candle body whose joint (`min(close[i-1], open[i])`) sits at a
    local trough, confirmed by impulse displacement away (>= 1.5 ATR).
  - **RBS / SBR Flips:** When price closes decisively through a fresh A-shape
    resistance, it flips to RBS (Support); closing below V-shape support flips
    to SBR (Resistance).
  - **Freshness matters:** Only untouched (`touches == 0`) or first-retest
    zones carry full score; repeatedly chewed levels decay sharply.
  - **y_zhe_ Principle:** Price Action / SNR defines WHERE (the map);
    Volumetric Order Flow defines WHEN (the x-ray confirmation). A large delta
    spike in mid-air with no nearby key zone receives `confluence = 0.0`.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _atr(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], period: int = 24) -> float:
    n = min(len(highs), len(lows), len(closes))
    if n < 2:
        return max((highs[-1] - lows[-1]) if n == 1 else 0.0, 1e-9)
    start = max(1, n - period)
    trs = []
    for i in range(start, n):
        trs.append(max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        ))
    return max(sum(trs) / max(len(trs), 1), 1e-9)


def detect_malaysian_snr(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    *,
    timestamps: Sequence[int] | None = None,
    lookback: int = 240,
    impulse_atr: float = 1.5,
    max_zones: int = 12,
    orderflow_bias: float = 0.0,
    orderflow_absorption: float = 0.0,
    l2_wall_bids: list[dict[str, Any]] | None = None,
    l2_wall_asks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect fresh Malaysian SNR body-close levels, RBS/SBR flips, and y_zhe_ confluence."""
    n = min(len(opens), len(highs), len(lows), len(closes))
    if n < 20:
        return {
            "ok": True,
            "zones": [],
            "nearest_support": None,
            "nearest_resistance": None,
            "active_setup": None,
            "y_zhe_note": "insufficient bars (<20) for Malaysian SNR",
        }

    s = max(0, n - lookback)
    O, H, L, C = list(opens[s:n]), list(highs[s:n]), list(lows[s:n]), list(closes[s:n])
    T = list(timestamps[s:n]) if (timestamps is not None and len(timestamps) >= n) else list(range(len(C)))
    m = len(C)
    atr = _atr(H, L, C, period=24)
    px = float(C[-1])
    band = max(0.28 * atr, px * 0.0012)

    zones: list[dict[str, Any]] = []

    def _add_zone(kind: str, orig_kind: str, price: float, idx: int, strength_atr: float) -> None:
        # Merge into existing zone if within 0.35 ATR
        for z in zones:
            if abs(z["price"] - price) <= 0.35 * atr:
                z["strength_atr"] = max(z["strength_atr"], strength_atr)
                z["merged_count"] += 1
                return
        zones.append({
            "kind": kind,              # "resistance" | "support"
            "orig_kind": orig_kind,    # "A-shape" | "V-shape"
            "role": orig_kind,         # "A-shape" | "V-shape" | "RBS" | "SBR"
            "price": round(float(price), 6),
            "zone_lo": round(float(price - band), 6),
            "zone_hi": round(float(price + band), 6),
            "created_idx": int(idx),
            "created_t": int(T[idx]),
            "strength_atr": round(float(strength_atr), 2),
            "touches": 0,
            "fresh": True,
            "flipped": False,
            "merged_count": 1,
        })

    # Causal pass: detect A/V body-close joints confirmed by impulse >= impulse_atr within next 3 bars
    for i in range(2, m - 3):
        b1 = C[i - 1] - O[i - 1]
        b2 = C[i] - O[i]
        # Local peak/trough body sanity
        joint_hi = max(C[i - 1], O[i])
        joint_lo = min(C[i - 1], O[i])
        fwd_hi = max(H[i + 1:i + 4])
        fwd_lo = min(L[i + 1:i + 4])

        # A-Shape (Resistance): green candle -> red candle + drop away
        if b1 > 0.22 * atr and b2 < -0.22 * atr:
            disp = (joint_hi - fwd_lo) / atr
            if disp >= impulse_atr and joint_hi >= max(O[i - 2], C[i - 2]) - 0.1 * atr:
                _add_zone("resistance", "A-shape", joint_hi, i, disp)
        # V-Shape (Support): red candle -> green candle + rally away
        elif b1 < -0.22 * atr and b2 > 0.22 * atr:
            disp = (fwd_hi - joint_lo) / atr
            if disp >= impulse_atr and joint_lo <= min(O[i - 2], C[i - 2]) + 0.1 * atr:
                _add_zone("support", "V-shape", joint_lo, i, disp)

    # Simulate subsequent causal touches and decisive body-close RBS/SBR flips
    for i in range(m):
        for z in zones:
            if i <= z["created_idx"] + 3:
                continue
            zl, zh = z["zone_lo"], z["zone_hi"]
            if z["kind"] == "resistance":
                if C[i] > zh + 0.18 * atr:
                    # Decisive body break -> RBS (Resistance Become Support)
                    z["kind"] = "support"
                    z["role"] = "RBS"
                    z["flipped"] = True
                    z["touches"] = 0
                    z["fresh"] = True
                elif H[i] >= zl and L[i] <= zh:
                    z["touches"] += 1
                    z["fresh"] = (z["touches"] == 0)
            else:
                if C[i] < zl - 0.18 * atr:
                    # Decisive body break -> SBR (Support Become Resistance)
                    z["kind"] = "resistance"
                    z["role"] = "SBR"
                    z["flipped"] = True
                    z["touches"] = 0
                    z["fresh"] = True
                elif L[i] <= zh and H[i] >= zl:
                    z["touches"] += 1
                    z["fresh"] = (z["touches"] == 0)

    # Annotate distance, freshness, L2 wall overlap, and y_zhe_ OrderFlow confluence
    scored: list[dict[str, Any]] = []
    for z in zones:
        zp = z["price"]
        dist_bps = ((zp - px) / max(px, 1e-9)) * 10_000.0
        dist_atr = abs(px - zp) / atr
        at_level = dist_atr <= 0.85

        # Optional L2 wall check (Bookmap confirmation)
        wall_qty = 0.0
        walls = (l2_wall_bids or []) if z["kind"] == "support" else (l2_wall_asks or [])
        for w in walls:
            wp = float(w.get("price") or 0.0)
            if abs(wp - zp) <= max(band * 2.0, px * 0.002):
                wall_qty = max(wall_qty, float(w.get("qty") or 0.0))

        fresh_mult = 1.0 if z["fresh"] else (0.6 if z["touches"] == 1 else 0.25)
        flip_bonus = 0.15 if z["flipped"] else 0.0
        # y_zhe_ rule: orderflow only scores WHEN price is AT a key Malaysian SNR level!
        side_sign = 1.0 if z["kind"] == "support" else -1.0
        if at_level:
            of_align = max(0.0, side_sign * float(orderflow_bias))
            of_conf = min(1.0, 0.55 * of_align + 0.30 * max(0.0, float(orderflow_absorption)) + (0.15 if wall_qty > 0 else 0.0))
        else:
            of_conf = 0.0

        score = round(min(1.0, (0.45 * min(1.0, z["strength_atr"] / 3.5) + 0.25 + flip_bonus) * fresh_mult + 0.30 * of_conf), 3)
        z_out = {
            **z,
            "dist_bps": round(dist_bps, 1),
            "dist_atr": round(dist_atr, 2),
            "at_level": at_level,
            "l2_wall_qty": round(wall_qty, 4),
            "orderflow_confirm": round(of_conf, 3),
            "score": score,
            "age_bars": int(m - 1 - z["created_idx"]),
        }
        scored.append(z_out)

    # Keep closest & freshest levels around current price
    supports = sorted([z for z in scored if z["price"] <= px * 1.001], key=lambda x: (-x["score"], abs(x["dist_bps"])))
    resistances = sorted([z for z in scored if z["price"] >= px * 0.999], key=lambda x: (-x["score"], abs(x["dist_bps"])))
    nearest_sup = min(supports, key=lambda x: abs(x["dist_bps"]), default=None)
    nearest_res = min(resistances, key=lambda x: abs(x["dist_bps"]), default=None)

    keep = sorted(scored, key=lambda x: (not x["at_level"], abs(x["dist_bps"]) - 40.0 * x["score"]))[:max_zones]
    keep.sort(key=lambda x: x["price"], reverse=True)

    active_setup = None
    candidates = [z for z in keep if z["at_level"] and z["fresh"] and z["orderflow_confirm"] >= 0.25]
    if candidates:
        best = max(candidates, key=lambda x: x["score"])
        active_setup = {
            "side": "BUY" if best["kind"] == "support" else "SELL",
            "role": best["role"],
            "level": best["price"],
            "orderflow_confirm": best["orderflow_confirm"],
            "score": best["score"],
            "reason": f"Price at fresh {best['role']} ({best['price']}) with OrderFlow confirm {best['orderflow_confirm']:.2f}",
        }

    return {
        "ok": True,
        "price": round(px, 6),
        "atr24": round(atr, 6),
        "band": round(band, 6),
        "zones": keep,
        "fresh_count": sum(1 for z in keep if z["fresh"]),
        "flipped_count": sum(1 for z in keep if z["flipped"]),
        "nearest_support": nearest_sup,
        "nearest_resistance": nearest_res,
        "active_setup": active_setup,
        "y_zhe_note": (
            active_setup["reason"]
            if active_setup
            else (
                "No fresh Malaysian SNR level currently receiving Order Flow confirmation "
                "(mid-air delta spikes intentionally ignored)."
            )
        ),
    }


def score_level_confluence(
    price: float,
    zones: list[dict[str, Any]],
    *,
    atr: float,
    orderflow_bias: float,
) -> float:
    """y_zhe_ gating scalar in [-1, +1]: 0.0 when mid-air, signed when OF confirms a key zone."""
    if not zones or atr <= 0 or price <= 0:
        return 0.0
    best = min(zones, key=lambda z: abs(float(z["price"]) - price))
    dist_atr = abs(float(best["price"]) - price) / atr
    if dist_atr > 1.0:
        return 0.0  # mid-air order flow is meaningless
    prox = 1.0 - dist_atr
    fresh = 1.0 if best.get("fresh") else 0.45
    sign = 1.0 if best.get("kind") == "support" else -1.0
    align = max(0.0, sign * float(orderflow_bias))
    return round(max(-1.0, min(1.0, sign * prox * fresh * (0.25 + 0.75 * align))), 4)
