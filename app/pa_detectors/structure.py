"""Pillar 1: Market structure detectors (pivots, BOS/CHoCH, IDM)."""
from __future__ import annotations

from ..pa_registry import _k_pivots, _PaRegCtx, _pev, pa_detector

# ── pillar 1: market structure (primary/internal pivots, BOS/CHoCH) ──

def _pivot_pair_dir(piv: list[float], rising_is_bull: bool) -> tuple[int, float]:
    """Direction + anchor level from the last two pivots (0 = flat)."""
    if len(piv) < 2:
        return 0, 0.0
    a, b = piv[-2], piv[-1]
    if b > a:
        return (1 if rising_is_bull else -1), b
    if b < a:
        return (-1 if rising_is_bull else 1), b
    return 0, b


@pa_detector("Primary HH Structure", "structure")
def _d_primary_hh(ctx: _PaRegCtx) -> list[dict]:
    d, lv = _pivot_pair_dir(ctx.ph, True)
    if d > 0 and lv > 0:
        i = ctx.abs_i(ctx.hi_p[-1])
        return [_pev(ctx, "STRUCTURE", 1, level=lv, kind="HH",
                    pattern="Higher Highs",
                    detail=f"primary structure: HH pivot {lv:.6g}",
                    bar=i, step1_kind="structure")]
    return []


@pa_detector("Primary HL Structure", "structure")
def _d_primary_hl(ctx: _PaRegCtx) -> list[dict]:
    d, lv = _pivot_pair_dir(ctx.pl, True)
    if d > 0 and lv > 0:
        i = ctx.abs_i(ctx.lo_p[-1])
        return [_pev(ctx, "STRUCTURE", 1, level=lv, kind="HL",
                    pattern="Higher Lows",
                    detail=f"primary structure: HL pivot {lv:.6g}",
                    bar=i, step1_kind="structure")]
    return []


@pa_detector("Primary LH Structure", "structure")
def _d_primary_lh(ctx: _PaRegCtx) -> list[dict]:
    d, lv = _pivot_pair_dir(ctx.ph, True)
    if d < 0 and lv > 0:
        i = ctx.abs_i(ctx.hi_p[-1])
        return [_pev(ctx, "STRUCTURE", -1, level=lv, kind="LH",
                    pattern="Lower Highs",
                    detail=f"primary structure: LH pivot {lv:.6g}",
                    bar=i, step1_kind="structure")]
    return []


@pa_detector("Primary LL Structure", "structure")
def _d_primary_ll(ctx: _PaRegCtx) -> list[dict]:
    d, lv = _pivot_pair_dir(ctx.pl, True)
    if d < 0 and lv > 0:
        i = ctx.abs_i(ctx.lo_p[-1])
        return [_pev(ctx, "STRUCTURE", -1, level=lv, kind="LL",
                    pattern="Lower Lows",
                    detail=f"primary structure: LL pivot {lv:.6g}",
                    bar=i, step1_kind="structure")]
    return []


def _internal_pivots(ctx: _PaRegCtx) -> tuple[list[int], list[int]]:
    if ctx.win_n < 30:
        return [], []
    return _k_pivots(ctx.hs, ctx.ls, 3, 3)


@pa_detector("Internal HH Structure", "structure")
def _d_int_hh(ctx: _PaRegCtx) -> list[dict]:
    hp, _ = _internal_pivots(ctx)
    piv = [ctx.hs[i] for i in hp]
    d, lv = _pivot_pair_dir(piv, True)
    if d > 0 and lv > 0 and hp:
        return [_pev(ctx, "STRUCTURE", 1, level=lv, kind="internal-HH",
                    pattern="Internal Higher Highs",
                    detail=f"internal structure: HH {lv:.6g}",
                    bar=ctx.abs_i(hp[-1]), step1_kind="structure")]
    return []


@pa_detector("Internal HL Structure", "structure")
def _d_int_hl(ctx: _PaRegCtx) -> list[dict]:
    _, lp = _internal_pivots(ctx)
    piv = [ctx.ls[i] for i in lp]
    d, lv = _pivot_pair_dir(piv, True)
    if d > 0 and lv > 0 and lp:
        return [_pev(ctx, "STRUCTURE", 1, level=lv, kind="internal-HL",
                    pattern="Internal Higher Lows",
                    detail=f"internal structure: HL {lv:.6g}",
                    bar=ctx.abs_i(lp[-1]), step1_kind="structure")]
    return []


@pa_detector("Internal LH Structure", "structure")
def _d_int_lh(ctx: _PaRegCtx) -> list[dict]:
    hp, _ = _internal_pivots(ctx)
    piv = [ctx.hs[i] for i in hp]
    d, lv = _pivot_pair_dir(piv, True)
    if d < 0 and lv > 0 and hp:
        return [_pev(ctx, "STRUCTURE", -1, level=lv, kind="internal-LH",
                    pattern="Internal Lower Highs",
                    detail=f"internal structure: LH {lv:.6g}",
                    bar=ctx.abs_i(hp[-1]), step1_kind="structure")]
    return []


@pa_detector("Internal LL Structure", "structure")
def _d_int_ll(ctx: _PaRegCtx) -> list[dict]:
    _, lp = _internal_pivots(ctx)
    piv = [ctx.ls[i] for i in lp]
    d, lv = _pivot_pair_dir(piv, True)
    if d < 0 and lv > 0 and lp:
        return [_pev(ctx, "STRUCTURE", -1, level=lv, kind="internal-LL",
                    pattern="Internal Lower Lows",
                    detail=f"internal structure: LL {lv:.6g}",
                    bar=ctx.abs_i(lp[-1]), step1_kind="structure")]
    return []


def _prevailing(ctx: _PaRegCtx) -> int:
    """Settled structure direction from the last two primary pivots."""
    dh, _ = _pivot_pair_dir(ctx.ph, True)
    dl, _ = _pivot_pair_dir(ctx.pl, True)
    if dh and dh == dl:
        return dh
    return dh or dl


@pa_detector("BOS Body Close Break", "structure")
def _d_bos_body(ctx: _PaRegCtx) -> list[dict]:
    """Break of Structure on a candle BODY close beyond the swing."""
    if not ctx.ph or not ctx.pl or ctx.atr <= 0:
        return []
    prev = _prevailing(ctx)
    c = ctx.close_at(ctx.last_i())
    ph, pl = ctx.ph[-1], ctx.pl[-1]
    if prev > 0 and c > ph:
        return [_pev(ctx, "BOS", 1, level=ph, kind="body-close",
                    detail=f"BOS: body close {c:.6g} above swing high "
                           f"{ph:.6g} with the trend",
                    bar=ctx.last_i(), step1_kind="structure")]
    if prev < 0 and c < pl:
        return [_pev(ctx, "BOS", -1, level=pl, kind="body-close",
                    detail=f"BOS: body close {c:.6g} below swing low "
                           f"{pl:.6g} with the trend",
                    bar=ctx.last_i(), step1_kind="structure")]
    return []


@pa_detector("BOS Wick Rejection", "structure")
def _d_bos_wick(ctx: _PaRegCtx) -> list[dict]:
    """Wick beyond the swing but the body closed back inside (wick BOS)."""
    if not ctx.ph or not ctx.pl or ctx.atr <= 0:
        return []
    lb = ctx._last or {}
    h, l, c = float(lb.get("h") or 0), float(lb.get("l") or 0), \
        float(lb.get("c") or 0)
    ph, pl = ctx.ph[-1], ctx.pl[-1]
    if h > ph and c < ph and (h - ph) >= 0.25 * ctx.atr:
        return [_pev(ctx, "BOS", 1, level=ph, kind="wick-rejection",
                    detail=f"wick BOS: high {h:.6g} pierced swing high "
                           f"{ph:.6g}, body closed back inside",
                    bar=ctx.last_i(), step1_kind="structure")]
    if l < pl and c > pl and (pl - l) >= 0.25 * ctx.atr:
        return [_pev(ctx, "BOS", -1, level=pl, kind="wick-rejection",
                    detail=f"wick BOS: low {l:.6g} pierced swing low "
                           f"{pl:.6g}, body closed back inside",
                    bar=ctx.last_i(), step1_kind="structure")]
    return []


@pa_detector("CHoCH Bullish", "structure")
def _d_choch_bull(ctx: _PaRegCtx) -> list[dict]:
    if _prevailing(ctx) >= 0 or not ctx.ph:
        return []
    ph = ctx.ph[-1]
    if ctx.close_at(ctx.last_i()) > ph:
        return [_pev(ctx, "CHoCH", 1, level=ph, kind="bull",
                    detail="CHoCH: close broke the last lower high "
                           "against the settled downtrend",
                    bar=ctx.last_i(), step1_kind="structure")]
    return []


@pa_detector("CHoCH Bearish", "structure")
def _d_choch_bear(ctx: _PaRegCtx) -> list[dict]:
    if _prevailing(ctx) <= 0 or not ctx.pl:
        return []
    pl = ctx.pl[-1]
    if ctx.close_at(ctx.last_i()) < pl:
        return [_pev(ctx, "CHoCH", -1, level=pl, kind="bear",
                    detail="CHoCH: close broke the last higher low "
                           "against the settled uptrend",
                    bar=ctx.last_i(), step1_kind="structure")]
    return []


@pa_detector("MSS Displacement Shift", "structure")
def _d_mss(ctx: _PaRegCtx) -> list[dict]:
    """Market Structure Shift: CHoCH confirmed by a ≥1.5×ATR body."""
    if ctx.atr <= 0:
        return []
    i = ctx.last_i()
    body = abs(ctx.closes[i] - ctx.opens[i])
    if body < 1.5 * ctx.atr:
        return []
    if _prevailing(ctx) < 0 and ctx.ph and ctx.closes[i] > ctx.ph[-1]:
        return [_pev(ctx, "CHoCH", 1, level=ctx.ph[-1], kind="MSS",
                    detail=f"MSS: {body:.6g} bullish displacement "
                           "through the last lower high",
                    bar=i, step1_kind="structure")]
    if _prevailing(ctx) > 0 and ctx.pl and ctx.closes[i] < ctx.pl[-1]:
        return [_pev(ctx, "CHoCH", -1, level=ctx.pl[-1], kind="MSS",
                    detail=f"MSS: {body:.6g} bearish displacement "
                           "through the last higher low",
                    bar=i, step1_kind="structure")]
    return []


@pa_detector("Protected Swing High", "structure")
def _d_prot_high(ctx: _PaRegCtx) -> list[dict]:
    """A swing high that was tested and held (low retest stayed below)."""
    if len(ctx.hi_p) < 2 or ctx.atr <= 0:
        return []
    piv_i = ctx.hi_p[-1]
    lvl = ctx.hs[piv_i]
    after = ctx.bars[ctx.abs_i(piv_i) + 1:]
    if len(after) < 4:
        return []
    tested = [b for b in after if abs(float(b["h"]) - lvl) <= 0.5 * ctx.atr]
    touches_all = sum(1 for b in ctx.bars[ctx.base:] if abs(float(b["h"]) - lvl) <= 0.35 * ctx.atr)
    # >=3 repeated tests defines a WEAK high (resting liquidity), never protected.
    if tested and touches_all < 3 and all(float(b["c"]) < lvl for b in tested[-2:]):
        return [_pev(ctx, "PROTECTED", -1, level=lvl, kind="protected-high",
                    detail=f"protected high: {lvl:.6g} tested ({touches_all}×) and held",
                    bar=int(tested[-1]["t"]), step1_kind="structure")]
    return []


@pa_detector("Protected Swing Low", "structure")
def _d_prot_low(ctx: _PaRegCtx) -> list[dict]:
    if len(ctx.lo_p) < 2 or ctx.atr <= 0:
        return []
    piv_i = ctx.lo_p[-1]
    lvl = ctx.ls[piv_i]
    after = ctx.bars[ctx.abs_i(piv_i) + 1:]
    if len(after) < 4:
        return []
    tested = [b for b in after if abs(float(b["l"]) - lvl) <= 0.5 * ctx.atr]
    touches_all = sum(1 for b in ctx.bars[ctx.base:] if abs(float(b["l"]) - lvl) <= 0.35 * ctx.atr)
    if tested and touches_all < 3 and all(float(b["c"]) > lvl for b in tested[-2:]):
        return [_pev(ctx, "PROTECTED", 1, level=lvl, kind="protected-low",
                    detail=f"protected low: {lvl:.6g} tested ({touches_all}×) and held",
                    bar=int(tested[-1]["t"]), step1_kind="structure")]
    return []


@pa_detector("Weak Swing High", "structure")
def _d_weak_high(ctx: _PaRegCtx) -> list[dict]:
    """A swing high touched ≥3 times without a break — resting liquidity."""
    if not ctx.hi_p or ctx.atr <= 0:
        return []
    lvl = ctx.hs[ctx.hi_p[-1]]
    touches = sum(1 for b in ctx.bars[ctx.base:]
                  if abs(float(b["h"]) - lvl) <= 0.35 * ctx.atr)
    if touches >= 3:
        return [_pev(ctx, "LIQUIDITY", -1, level=lvl, kind="weak-high",
                    detail=f"weak high: {lvl:.6g} touched {touches}× "
                           "without a break",
                    bar=ctx.last_i(), step1_kind="level")]
    return []


@pa_detector("Weak Swing Low", "structure")
def _d_weak_low(ctx: _PaRegCtx) -> list[dict]:
    if not ctx.lo_p or ctx.atr <= 0:
        return []
    lvl = ctx.ls[ctx.lo_p[-1]]
    touches = sum(1 for b in ctx.bars[ctx.base:]
                  if abs(float(b["l"]) - lvl) <= 0.35 * ctx.atr)
    if touches >= 3:
        return [_pev(ctx, "LIQUIDITY", 1, level=lvl, kind="weak-low",
                    detail=f"weak low: {lvl:.6g} touched {touches}× "
                           "without a break",
                    bar=ctx.last_i(), step1_kind="level")]
    return []


@pa_detector("IDM Sweep Bullish", "structure")
def _d_idm_bull(ctx: _PaRegCtx) -> list[dict]:
    """Inducement: an internal higher low swept then reclaimed (bull)."""
    _hp, lp = _internal_pivots(ctx)
    if not lp or ctx.atr <= 0:
        return []
    lvl = ctx.ls[lp[-1]]
    lb = ctx._last or {}
    if float(lb.get("l") or 0) < lvl and float(lb.get("c") or 0) > lvl:
        return [_pev(ctx, "IDM", 1, level=lvl, kind="inducement-bull",
                    detail=f"IDM: internal low {lvl:.6g} swept and "
                           "reclaimed — inducement cleared",
                    bar=ctx.last_i(), step1_kind="structure")]
    return []


@pa_detector("IDM Sweep Bearish", "structure")
def _d_idm_bear(ctx: _PaRegCtx) -> list[dict]:
    hp, _lp = _internal_pivots(ctx)
    if not hp or ctx.atr <= 0:
        return []
    lvl = ctx.hs[hp[-1]]
    lb = ctx._last or {}
    if float(lb.get("h") or 0) > lvl and float(lb.get("c") or 0) < lvl:
        return [_pev(ctx, "IDM", -1, level=lvl, kind="inducement-bear",
                    detail=f"IDM: internal high {lvl:.6g} swept and "
                           "rejected — inducement cleared",
                    bar=ctx.last_i(), step1_kind="structure")]
    return []


@pa_detector("Impulse Velocity Ratio", "structure")
def _d_impulse_velocity(ctx: _PaRegCtx) -> list[dict]:
    """Impulse leg speed vs pullback speed over the last 12 bars."""
    if ctx.n < 16 or ctx.atr <= 0:
        return []
    seg = 6
    imp = abs(ctx.closes[-1] - ctx.closes[-1 - seg])
    pb = abs(ctx.closes[-1 - seg] - ctx.closes[-1 - 2 * seg])
    if pb <= 0 or imp < 1.5 * ctx.atr:
        return []
    ratio = imp / pb
    if ratio < 1.6:
        return []
    d = 1 if ctx.closes[-1] >= ctx.closes[-1 - 2 * seg] else -1
    return [_pev(ctx, "VELOCITY", d, level=ctx.closes[-1],
                kind="impulse",
                detail=f"impulse velocity: {ratio:.2f}× the pullback "
                       "over the last 12 bars",
                bar=ctx.last_i(), step1_kind="structure")]


@pa_detector("Pullback Depth Ratio", "structure")
def _d_pullback_depth(ctx: _PaRegCtx) -> list[dict]:
    """Shallow vs deep retracement of the last impulse (0.382/0.618)."""
    if ctx.n < 20 or ctx.atr <= 0:
        return []
    hi = max(ctx.highs[-20:])
    lo = min(ctx.lows[-20:])
    span = hi - lo
    if span < 2.0 * ctx.atr:
        return []
    c = ctx.closes[-1]
    retr = (hi - c) / span if ctx.closes[-1] >= ctx.closes[0] else \
        (c - lo) / span
    d = 1 if ctx.closes[-1] >= ctx.closes[0] else -1
    # a retracement that stayed shallow keeps the impulse alive
    if retr <= 0.382:
        kind, note = "shallow", "stayed above the 0.382 retracement"
    elif retr >= 0.786:
        kind, note = "deep", "gave back past the 0.786 — impulse at risk"
        d = -d
    else:
        return []
    lvl = hi if d > 0 else lo
    return [_pev(ctx, "PULLBACK", d, level=lvl, kind=kind,
                detail=f"pullback depth: {retr:.3f} retracement {note}",
                bar=ctx.last_i(), step1_kind="structure")]


@pa_detector("Complex Pullback ABC", "structure")
def _d_complex_abc(ctx: _PaRegCtx) -> list[dict]:
    """Three-swing corrective structure (A-B-C) against the trend."""
    if len(ctx.lo_p) < 4 or len(ctx.hi_p) < 3 or ctx.atr <= 0:
        return []
    # rising trend: higher lows, corrective A-B-C = last LH between HLs
    d = _prevailing(ctx)
    if d > 0 and len(ctx.hi_p) >= 2:
        h1, h2 = ctx.hi_p[-2], ctx.hi_p[-1]
        if ctx.hs[h2] < ctx.hs[h1] and ctx.lo_p[-1] > \
                ctx.ls[ctx.lo_p[-2]]:
            lvl = ctx.hs[h2]
            return [_pev(ctx, "PATTERN", -1, level=lvl,
                        pattern="Complex Pullback ABC",
                        detail=f"ABC correction: A {ctx.hs[h1]:.6g} → "
                               f"B {lvl:.6g} inside a bullish trend",
                        bar=ctx.abs_i(h2), step1_kind="structure")]
    if d < 0 and len(ctx.lo_p) >= 2:
        l1, l2 = ctx.lo_p[-2], ctx.lo_p[-1]
        if ctx.ls[l2] > ctx.ls[l1] and ctx.hi_p[-1] < \
                ctx.hs[ctx.hi_p[-2]]:
            lvl = ctx.ls[l2]
            return [_pev(ctx, "PATTERN", 1, level=lvl,
                        pattern="Complex Pullback ABC",
                        detail=f"ABC correction: A {ctx.ls[l1]:.6g} → "
                               f"B {lvl:.6g} inside a bearish trend",
                        bar=ctx.abs_i(l2), step1_kind="structure")]
    return []


@pa_detector("Three Drives Expansion", "structure")
def _d_three_drives(ctx: _PaRegCtx) -> list[dict]:
    """Three successive higher highs at expanding intervals (bull)."""
    if len(ctx.hi_p) < 3 or ctx.atr <= 0:
        return []
    a, b, c = ctx.hi_p[-3], ctx.hi_p[-2], ctx.hi_p[-1]
    if not (ctx.hs[a] < ctx.hs[b] < ctx.hs[c]):
        return []
    d1, d2 = b - a, c - b
    if d1 <= 0 or d2 <= 0:
        return []
    lvl = ctx.hs[c]
    if d2 <= 1.6 * d1:
        # symmetric completion at the last high
        return [_pev(ctx, "PATTERN", -1, level=lvl,
                    pattern="Three Drives",
                    detail=f"3-drive: highs {ctx.hs[a]:.6g}/"
                           f"{ctx.hs[b]:.6g}/{lvl:.6g} — completion zone",
                    bar=ctx.abs_i(c), step1_kind="structure")]
    return []


@pa_detector("Trend Acceleration", "structure")
def _d_accel(ctx: _PaRegCtx) -> list[dict]:
    """Later swing legs are steeper than earlier ones (acceleration)."""
    if len(ctx.lo_p) < 3 or len(ctx.hi_p) < 3 or ctx.atr <= 0:
        return []
    h1, h2 = ctx.hi_p[-2], ctx.hi_p[-1]
    l1, l2 = ctx.lo_p[-2], ctx.lo_p[-1]
    if h2 <= h1 or l2 <= l1:
        return []
    slope_new = (ctx.hs[h2] - ctx.ls[l2]) / max(1, h2 - l2)
    slope_old = (ctx.hs[h1] - ctx.ls[l1]) / max(1, h1 - l1)
    if slope_old > 0 and slope_new > 1.5 * slope_old:
        return [_pev(ctx, "ACCEL", 1, level=ctx.hs[h2],
                    detail=f"trend acceleration: slope {slope_new:.6g} "
                           f"vs {slope_old:.6g} prior leg",
                    bar=ctx.abs_i(h2), step1_kind="structure")]
    return []


@pa_detector("Trend Deceleration", "structure")
def _d_decel(ctx: _PaRegCtx) -> list[dict]:
    if len(ctx.lo_p) < 3 or len(ctx.hi_p) < 3 or ctx.atr <= 0:
        return []
    h1, h2 = ctx.hi_p[-2], ctx.hi_p[-1]
    l1, l2 = ctx.lo_p[-2], ctx.lo_p[-1]
    if h2 <= h1 or l2 <= l1:
        return []
    slope_new = (ctx.hs[h2] - ctx.ls[l2]) / max(1, h2 - l2)
    slope_old = (ctx.hs[h1] - ctx.ls[l1]) / max(1, h1 - l1)
    if slope_old > 0 and 0.0 <= slope_new < 0.5 * slope_old:
        return [_pev(ctx, "ACCEL", -1, level=ctx.hs[h2],
                    detail=f"trend deceleration: slope {slope_new:.6g} "
                           f"vs {slope_old:.6g} prior leg",
                    bar=ctx.abs_i(h2), step1_kind="structure")]
    return []


@pa_detector("SFP Swing Failure Bull", "structure")
def _d_sfp_bull(ctx: _PaRegCtx) -> list[dict]:
    """Swing failure pattern: low undercuts the prior low, closes above."""
    if not ctx.pl or ctx.atr <= 0:
        return []
    lvl = ctx.pl[-1]
    lb = ctx._last or {}
    if float(lb.get("l") or 0) < lvl and float(lb.get("c") or 0) > lvl:
        return [_pev(ctx, "SWEEP", 1, level=lvl, kind="SFP-bull",
                    detail=f"SFP: low under {lvl:.6g} reclaimed — "
                           "bullish swing failure",
                    bar=ctx.last_i(), step1_kind="sweep")]
    return []


@pa_detector("SFP Swing Failure Bear", "structure")
def _d_sfp_bear(ctx: _PaRegCtx) -> list[dict]:
    if not ctx.ph or ctx.atr <= 0:
        return []
    lvl = ctx.ph[-1]
    lb = ctx._last or {}
    if float(lb.get("h") or 0) > lvl and float(lb.get("c") or 0) < lvl:
        return [_pev(ctx, "SWEEP", -1, level=lvl, kind="SFP-bear",
                    detail=f"SFP: high over {lvl:.6g} rejected — "
                           "bearish swing failure",
                    bar=ctx.last_i(), step1_kind="sweep")]
    return []


def _range_state(ctx: _PaRegCtx, days: int) -> dict | None:
    """Daily-tape range state over `days` UTC days (0-100 position)."""
    if not ctx.daily or len(ctx.daily) < 2:
        return None
    seg = ctx.daily[-days:] if len(ctx.daily) >= days else ctx.daily
    hi = max(float(d["h"]) for d in seg)
    lo = min(float(d["l"]) for d in seg)
    c = ctx.price or (ctx.closes[-1] if ctx.closes else 0.0)
    if hi <= lo or c <= 0:
        return None
    pos = (c - lo) / (hi - lo)
    return {"hi": hi, "lo": lo, "pos": pos}


@pa_detector("1-Day Range State", "structure")
def _d_range_1d(ctx: _PaRegCtx) -> list[dict]:
    r = _range_state(ctx, 1)
    if not r:
        return []
    d = 1 if r["pos"] >= 0.6 else (-1 if r["pos"] <= 0.4 else 0)
    return [_pev(ctx, "RANGE", d, level=r["hi"], kind="1D",
                zone=(r["lo"], r["hi"]),
                detail=f"1D range: price at {r['pos'] * 100:.0f}% of the "
                       f"day's {r['lo']:.6g}-{r['hi']:.6g} span",
                bar=ctx.last_i(), step1_kind="range")]


@pa_detector("3-Day Range State", "structure")
def _d_range_3d(ctx: _PaRegCtx) -> list[dict]:
    r = _range_state(ctx, 3)
    if not r:
        return []
    d = 1 if r["pos"] >= 0.6 else (-1 if r["pos"] <= 0.4 else 0)
    return [_pev(ctx, "RANGE", d, level=r["hi"], kind="3D",
                zone=(r["lo"], r["hi"]),
                detail=f"3D range: price at {r['pos'] * 100:.0f}% of the "
                       f"3-day {r['lo']:.6g}-{r['hi']:.6g} span",
                bar=ctx.last_i(), step1_kind="range")]


@pa_detector("7-Day Range State", "structure")
def _d_range_7d(ctx: _PaRegCtx) -> list[dict]:
    r = _range_state(ctx, 7)
    if not r:
        return []
    d = 1 if r["pos"] >= 0.6 else (-1 if r["pos"] <= 0.4 else 0)
    return [_pev(ctx, "RANGE", d, level=r["hi"], kind="7D",
                zone=(r["lo"], r["hi"]),
                detail=f"7D range: price at {r['pos'] * 100:.0f}% of the "
                       f"week's {r['lo']:.6g}-{r['hi']:.6g} span",
                bar=ctx.last_i(), step1_kind="range")]


@pa_detector("Weekly Range State", "structure")
def _d_range_week(ctx: _PaRegCtx) -> list[dict]:
    r = _range_state(ctx, 7)
    if not r:
        return []
    # weekly open from the oldest bar of the last 7 daily bars
    wo = float(ctx.daily[-min(7, len(ctx.daily))]["o"])
    c = ctx.price
    d = 1 if c >= wo else -1
    return [_pev(ctx, "RANGE", d, level=r["hi"], kind="weekly",
                zone=(r["lo"], r["hi"]),
                detail=f"weekly range: price {c:.6g} vs open {wo:.6g} "
                       "inside the week's span",
                bar=ctx.last_i(), step1_kind="range")]


