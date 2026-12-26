"""Measured, bounded asset behaviour adjustments.

Each asset gets an explicitly named factor (``btc_factor`` through
``sol_factor``). Two measurements ride under that name:

* the DYNAMIC factor — the asset's recent realized volatility against its
  own rolling baseline. A volatility expansion may reduce the score and
  confidence; it never boosts them or changes a side.
* the NATURE factor (``nature()``) — the asset's persistent character:
  long-run realized volatility against one shared reference scale, so a
  wild tape (PAXG-like) gets wider barriers and a damped confidence while
  a calm tape (BNB-like) gets reachable targets and a modest lift. It is
  bounded, measured (never hand-labelled) and disclosed beside every call.

With insufficient history both are neutral and marked unmeasured. The
asset name identifies which tape was measured, not a claim that one asset
is inherently calmer or more volatile than another.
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

#: ── ASSET NATURE (2026-11-29, user directive) ──────────────────────────
#: Each asset gets a persistent, NAMED nature factor — ``btc_factor`` …
#: ``sol_factor`` — that manipulates predictions on the basis of the asset's
#: own character (a wild tape like PAXG gets wider barriers and a damped
#: confidence; a calm tape like BNB gets reachable targets and a modest
#: confidence lift). The character is MEASURED, not hand-labelled: the
#: asset's long-run realized volatility per bar is compared against one
#: shared reference scale, so "volatile" and "calm" are relative to a
#: declared yardstick rather than a hard-coded stereotype. The factor is
#: bounded and disclosed; it can never flip a side.
NATURE_REF_VOL_BPS = 7.0      # reference realized vol per 1-min bar (~51% ann)
NATURE_MIN, NATURE_MAX = 0.85, 1.00
_NATURE_MIN_BARS = 60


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


def nature(symbol: str, closes: list[float]) -> dict:
    """The asset's persistent NATURE factor, named per asset.

    ``factor = clamp(sqrt(ref_vol / asset_long_vol), 0.85, 1.00)`` — damp-only
    conservative clamp (no artificial confidence boost on calm assets).
    tape scores above 1.0 (predictions tightened and confidence lifted a
    little), a wild tape below 1.0 (barriers widened, confidence damped).
    Short tape is explicitly unmeasured and the factor stays neutral: no
    asset gets an assumed character.
    """
    symbol = str(symbol or "").upper()
    name = _FACTOR_NAMES.get(symbol, "asset_factor")
    clean = []
    for value in closes:
        try:
            x = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x) and x > 0:
            clean.append(x)
    if len(clean) < _NATURE_MIN_BARS:
        return {"factor": 1.0, "factor_name": name, "measured": False,
                "n": len(clean), "long_vol_bps": None,
                "ref_vol_bps": NATURE_REF_VOL_BPS,
                "character": "unmeasured",
                "note": (f"{name} neutral — needs ≥{_NATURE_MIN_BARS} bars "
                         f"to measure this asset's character (have {len(clean)})")}
    returns = [(clean[i] - clean[i - 1]) / clean[i - 1]
               for i in range(1, len(clean)) if clean[i - 1] > 0]
    long_vol = _std(returns) * 10_000.0     # bps per bar
    if long_vol <= 1e-9:
        factor = NATURE_MAX
    else:
        factor = math.sqrt(NATURE_REF_VOL_BPS / long_vol)
    factor = max(NATURE_MIN, min(NATURE_MAX, factor))
    character = ("calm" if factor > 1.02
                 else "wild" if factor < 0.98 else "typical")
    return {
        "factor": round(factor, 5),
        "factor_name": name,
        "measured": True,
        "n": len(clean),
        "long_vol_bps": round(long_vol, 3),
        "ref_vol_bps": NATURE_REF_VOL_BPS,
        "character": character,
        "note": (f"{name} {factor:.3f}× — {character} tape "
                 f"({long_vol:.1f} bp/bar vs {NATURE_REF_VOL_BPS:g} reference); "
                 + ("barriers widened and confidence damped"
                    if factor < 0.98 else
                    "barriers tightened and confidence lifted modestly"
                    if factor > 1.02 else "no nature adjustment")),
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
    _nat = nature(symbol, closes)
    return {
        "score": round(s * factor, 5),
        "confidence": round(conf * factor, 5),
        "factor": round(factor, 5),
        "factor_name": factor_name,
        "action": action,
        "regime": r,
        # The asset's persistent NATURE factor travels with the dynamic one:
        # `factor`/`score`/`confidence` above keep their exact
        # measured-volatility-expansion semantics (tests rely on it), while
        # `nature_factor` carries the named per-asset character adjustment
        # (btc_factor … sol_factor). The engine multiplies the published
        # chain by factor × nature_factor and discloses both on the card.
        "nature_factor": _nat["factor"],
        "nature": _nat,
    }
