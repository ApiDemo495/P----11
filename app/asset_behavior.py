"""Measured, bounded asset behaviour adjustments.

Each asset gets an explicitly named factor (``btc_factor`` through
``sol_factor``). The factor is derived from that asset's recent realized
volatility relative to its own rolling baseline. A volatility expansion may
reduce the score and confidence; it never boosts them or changes a side. This
keeps the adjustment observable and avoids hard-coded asset stereotypes.

With insufficient history the factor is neutral and marked unmeasured. The
asset name identifies which tape was measured, not a claim that one asset is
inherently calmer or more volatile than another.
"""
from __future__ import annotations

import math

_FACTOR_NAMES = {
    "BTC": "btc_factor",
    "ETH": "eth_factor",
    "PAXG": "paxg_factor",
    "BNB": "bnb_factor",
    "SOL": "sol_factor",
}
_MIN_FACTOR = 0.75


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))


def regime(closes: list[float]) -> dict:
    """Return recent-vs-baseline realized volatility, in return units."""
    clean = []
    for value in closes:
        try:
            x = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x) and x > 0:
            clean.append(x)
    if len(clean) < 35:
        return {"measured": False, "n": len(clean), "vol_ratio": None,
                "recent_vol_bps": None, "baseline_vol_bps": None}

    returns = [(clean[i] - clean[i - 1]) / clean[i - 1]
               for i in range(1, len(clean)) if clean[i - 1] > 0]
    baseline = _std(returns[-60:])
    recent = _std(returns[-10:])
    if baseline <= 1e-12:
        ratio = 1.0
    else:
        ratio = recent / baseline
    return {
        "measured": True,
        "n": len(clean),
        "vol_ratio": round(ratio, 4),
        "recent_vol_bps": round(recent * 10_000, 3),
        "baseline_vol_bps": round(baseline * 10_000, 3),
    }


def temper(symbol: str, score: float, confidence: float,
           closes: list[float]) -> dict:
    """Apply a conservative volatility-expansion factor to score/confidence.

    Factor = clamp(1 / sqrt(recent_vol / baseline_vol), 0.75, 1.0) when
    realized volatility is above its baseline; otherwise it is 1.0. It can
    damp a signal in a measured volatility expansion, but cannot amplify a
    direction or confidence. Missing/short history is reported as neutral.
    """
    symbol = str(symbol or "").upper()
    r = regime(closes)
    try:
        s, conf = float(score), float(confidence)
    except (TypeError, ValueError, OverflowError):
        s, conf = 0.0, 0.0
    if not math.isfinite(s):
        s = 0.0
    if not math.isfinite(conf):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    ratio = r.get("vol_ratio")
    factor = (max(_MIN_FACTOR, min(1.0, 1.0 / math.sqrt(max(1.0, ratio))))
              if r["measured"] and ratio is not None else 1.0)
    factor_name = _FACTOR_NAMES.get(symbol, "asset_factor")
    if not r["measured"]:
        action = "volatility factor unavailable — insufficient tape; neutral factor"
    elif factor < 1.0:
        action = (f"{factor_name} {factor:.3f}× — recent realized volatility "
                  f"{ratio:.2f}× baseline; score and confidence damped")
    else:
        action = (f"{factor_name} 1.000× — no measured volatility expansion "
                  "to damp")
    return {
        "score": round(s * factor, 5),
        "confidence": round(conf * factor, 5),
        "factor": round(factor, 5),
        "factor_name": factor_name,
        "action": action,
        "regime": r,
    }
