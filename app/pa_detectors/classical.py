"""Pillar 4: Classical, harmonic, and Wyckoff detectors."""
from __future__ import annotations

from ..pa_registry import _PaRegCtx, _pev, pa_detector
from .structure import _prevailing

# ── pillar 4: classical / harmonic / Wyckoff ────────────────────────

def _tri_slopes(ctx: _PaRegCtx, seg: int) -> tuple[float, float]:
    hs, ls = ctx.hs[-seg:], ctx.ls[-seg:]
    xs = list(range(seg))
    mh = sum(xs) / seg

    def slope(vals: list[float]) -> float:
        cov = sum((i - mh) * (v - sum(vals) / seg) for i, v in
                  enumerate(vals))
        var = sum((i - mh) ** 2 for i in xs) or 1.0
        return cov / var
    return slope(hs), slope(ls)


@pa_detector("Ascending Triangle", "classical")
def _d_asc_triangle(ctx: _PaRegCtx) -> list[dict]:
    if ctx.win_n < 40 or ctx.atr <= 0:
        return []
    seg = min(40, ctx.win_n)
    sh, sl = _tri_slopes(ctx, seg)
    hi = max(ctx.hs[-seg:])
    lo = min(ctx.ls[-seg:])
    flat_top = abs(sh) < 0.15 * ctx.atr and sl > 0
    if flat_top and hi > lo:
        return [_pev(ctx, "PATTERN", 1, pattern="Ascending Triangle", level=hi,
                    detail=f"ascending triangle — flat top {hi:.6g}, "
                           "rising floor",
                    bar=ctx.last_i(), step1_kind="classical")]
    return []


@pa_detector("Descending Triangle", "classical")
def _d_desc_triangle(ctx: _PaRegCtx) -> list[dict]:
    if ctx.win_n < 40 or ctx.atr <= 0:
        return []
    seg = min(40, ctx.win_n)
    sh, sl = _tri_slopes(ctx, seg)
    hi = max(ctx.hs[-seg:])
    lo = min(ctx.ls[-seg:])
    flat_bot = abs(sl) < 0.15 * ctx.atr and sh < 0
    if flat_bot and hi > lo:
        # breakdown trigger = the flat floor; LEVEL/ZONE must never be blank
        return [_pev(ctx, "PATTERN", -1, pattern="Descending Triangle", level=lo,
                    detail=f"descending triangle — flat floor {lo:.6g}, "
                           "falling ceiling",
                    bar=ctx.last_i(), step1_kind="classical")]
    return []


@pa_detector("Cup and Handle", "classical")
def _d_cup_handle(ctx: _PaRegCtx) -> list[dict]:
    """Rounded decline and recovery (U) plus a shallow handle pull."""
    if ctx.n < 60 or ctx.atr <= 0:
        return []
    seg = min(60, ctx.n)
    closes = ctx.closes[-seg:]
    mid = seg // 2
    left = closes[:mid]
    right = closes[mid:]
    if not left or not right:
        return []
    # U-shape: left falls, right recovers, rim≈ start level
    if not (left[0] > min(left) and right[-1] > min(right)):
        return []
    rim = max(left[0], right[-1])
    dip = min(closes)
    if rim - dip < 2.0 * ctx.atr:
        return []
    if right[-1] < 0.9 * rim:
        return []
    # handle: last 8 bars pull back <33% of the cup depth
    handle = closes[-8:]
    if (max(handle) - min(handle)) > 0.33 * (rim - dip):
        return []
    return [_pev(ctx, "PATTERN", 1, pattern="Cup and Handle",
                detail=f"cup & handle — {rim - dip:.6g} U, handle holds "
                       f"above {dip:.6g}",
                bar=ctx.last_i(), step1_kind="classical")]


@pa_detector("Rounding Bottom", "classical")
def _d_rounding_bottom(ctx: _PaRegCtx) -> list[dict]:
    if ctx.n < 50 or ctx.atr <= 0:
        return []
    seg = min(50, ctx.n)
    closes = ctx.closes[-seg:]
    q = seg // 4
    if not (closes[0] > min(closes[:q + 1]) + ctx.atr
            and closes[-1] > min(closes[-q - 1:]) + ctx.atr):
        return []
    mid_min = min(closes[q:seg - q])
    if closes[0] - mid_min < 1.5 * ctx.atr:
        return []
    return [_pev(ctx, "PATTERN", 1, pattern="Rounding Bottom",
                detail=f"rounding bottom — saucer from {closes[0]:.6g} "
                       f"through {mid_min:.6g}",
                bar=ctx.last_i(), step1_kind="classical")]


@pa_detector("Rounding Top", "classical")
def _d_rounding_top(ctx: _PaRegCtx) -> list[dict]:
    if ctx.n < 50 or ctx.atr <= 0:
        return []
    seg = min(50, ctx.n)
    closes = ctx.closes[-seg:]
    q = seg // 4
    if not (closes[0] < max(closes[:q + 1]) - ctx.atr
            and closes[-1] < max(closes[-q - 1:]) - ctx.atr):
        return []
    mid_max = max(closes[q:seg - q])
    if mid_max - closes[0] < 1.5 * ctx.atr:
        return []
    return [_pev(ctx, "PATTERN", -1, pattern="Rounding Top",
                detail=f"rounding top — dome to {mid_max:.6g}",
                bar=ctx.last_i(), step1_kind="classical")]


@pa_detector("Megaphone Broadening", "classical")
def _d_megaphone(ctx: _PaRegCtx) -> list[dict]:
    if ctx.win_n < 40 or ctx.atr <= 0:
        return []
    seg = min(40, ctx.win_n)
    sh, sl = _tri_slopes(ctx, seg)
    width_first = (sum(ctx.hs[-seg:-seg // 2]) -
                   sum(ctx.ls[-seg:-seg // 2])) / (seg // 2)
    width_last = (sum(ctx.hs[-seg // 2:]) -
                  sum(ctx.ls[-seg // 2:])) / (seg // 2)
    if width_last > 1.3 * width_first and sh > 0 and sl < 0:
        lvl = max(ctx.hs[-seg:])
        return [_pev(ctx, "PATTERN", -1, level=lvl,
                    pattern="Megaphone",
                    detail="megaphone — higher highs and lower lows "
                           "broadening",
                    bar=ctx.last_i(), step1_kind="classical")]
    return []


@pa_detector("Diamond Top", "classical")
def _d_diamond(ctx: _PaRegCtx) -> list[dict]:
    """Broadening then narrowing — reversal diamond at a swing high."""
    if ctx.win_n < 50 or ctx.atr <= 0:
        return []
    seg = min(50, ctx.win_n)
    h25 = max(ctx.hs[-seg:-seg + seg // 2])
    l25 = min(ctx.ls[-seg:-seg + seg // 2])
    h_last = max(ctx.hs[-seg // 2:])
    l_last = min(ctx.ls[-seg // 2:])
    widened = (h25 - l25) > 0 and (h_last - l_last) < 0.7 * (h25 - l25)
    if widened and h_last >= h25 - 0.5 * ctx.atr:
        return [_pev(ctx, "PATTERN", -1, level=h_last,
                    pattern="Diamond Top",
                    detail=f"diamond top — expands then contracts into "
                           f"{h_last:.6g}",
                    bar=ctx.last_i(), step1_kind="classical")]
    return []


@pa_detector("Bull Trap Failed Breakout", "classical")
def _d_bull_trap(ctx: _PaRegCtx) -> list[dict]:
    if ctx.atr <= 0 or ctx.n < 10 or not ctx.ph:
        return []
    lvl = ctx.ph[-1]
    tail = ctx.bars[-min(ctx.n, 6):]
    broke = next((b for b in tail if float(b["h"]) > lvl), None)
    if broke is None:
        return []
    if ctx.closes[-1] < lvl:
        return [_pev(ctx, "FAILED_BREAKOUT", -1, level=lvl,
                    pattern="Bull Trap",
                    detail=f"bull trap — high {float(broke['h']):.6g} "
                           f"over {lvl:.6g}, close back under",
                    bar=ctx.last_i(), step1_kind="fakeout")]
    return []


@pa_detector("Bear Trap Failed Breakout", "classical")
def _d_bear_trap(ctx: _PaRegCtx) -> list[dict]:
    if ctx.atr <= 0 or ctx.n < 10 or not ctx.pl:
        return []
    lvl = ctx.pl[-1]
    tail = ctx.bars[-min(ctx.n, 6):]
    broke = next((b for b in tail if float(b["l"]) < lvl), None)
    if broke is None:
        return []
    if ctx.closes[-1] > lvl:
        return [_pev(ctx, "FAILED_BREAKOUT", 1, level=lvl,
                    pattern="Bear Trap",
                    detail=f"bear trap — low {float(broke['l']):.6g} "
                           f"under {lvl:.6g}, close back above",
                    bar=ctx.last_i(), step1_kind="fakeout")]
    return []


@pa_detector("Wyckoff Spring", "classical")
def _d_spring(ctx: _PaRegCtx) -> list[dict]:
    """Sell-side liquidity raid below support then a reclaim (bull)."""
    if ctx.atr <= 0 or not ctx.pl:
        return []
    lvl = ctx.pl[-1]
    lb = ctx._last or {}
    if float(lb.get("l") or 0) < lvl and float(lb.get("c") or 0) > lvl \
            and float(lb.get("c") or 0) > lvl:
        depth = lvl - float(lb.get("l") or 0)
        if depth >= 0.2 * ctx.atr:
            return [_pev(ctx, "WYCKOFF", 1, level=lvl, kind="spring",
                        detail=f"spring — raid to {float(lb['l']):.6g} "
                               f"under {lvl:.6g}, reclaimed",
                        bar=ctx.last_i(), step1_kind="sweep")]
    return []


@pa_detector("Wyckoff UTAD", "classical")
def _d_utad(ctx: _PaRegCtx) -> list[dict]:
    """Up-thrust-after-distribution: raid above resistance then reject."""
    if ctx.atr <= 0 or not ctx.ph:
        return []
    lvl = ctx.ph[-1]
    lb = ctx._last or {}
    if float(lb.get("h") or 0) > lvl and float(lb.get("c") or 0) < lvl:
        depth = float(lb.get("h") or 0) - lvl
        if depth >= 0.2 * ctx.atr:
            return [_pev(ctx, "WYCKOFF", -1, level=lvl, kind="UTAD",
                        detail=f"UTAD — thrust to {float(lb['h']):.6g} "
                               f"over {lvl:.6g}, rejected",
                        bar=ctx.last_i(), step1_kind="sweep")]
    return []


@pa_detector("Wyckoff SOS Sign of Strength", "classical")
def _d_sos(ctx: _PaRegCtx) -> list[dict]:
    """Demand outpacing supply: wide-range up bar through resistance."""
    if ctx.atr <= 0 or not ctx.ph:
        return []
    i = ctx.last_i()
    body = abs(ctx.closes[i] - ctx.opens[i])
    if body >= 1.5 * ctx.atr and ctx.closes[i] > ctx.ph[-1] \
            and ctx.closes[i] > ctx.opens[i]:
        return [_pev(ctx, "WYCKOFF", 1, level=ctx.ph[-1], kind="SOS",
                    detail=f"SOS — {body:.6g} demand bar through "
                           f"{ctx.ph[-1]:.6g}",
                    bar=i, step1_kind="structure")]
    return []


@pa_detector("Wyckoff SOW Sign of Weakness", "classical")
def _d_sow(ctx: _PaRegCtx) -> list[dict]:
    if ctx.atr <= 0 or not ctx.pl:
        return []
    i = ctx.last_i()
    body = abs(ctx.closes[i] - ctx.opens[i])
    if body >= 1.5 * ctx.atr and ctx.closes[i] < ctx.pl[-1] \
            and ctx.closes[i] < ctx.opens[i]:
        return [_pev(ctx, "WYCKOFF", -1, level=ctx.pl[-1], kind="SOW",
                    detail=f"SOW — {body:.6g} supply bar through "
                           f"{ctx.pl[-1]:.6g}",
                    bar=i, step1_kind="structure")]
    return []


@pa_detector("AMD Power of Three", "classical")
def _d_amd(ctx: _PaRegCtx) -> list[dict]:
    """Accumulation → Manipulation → Distribution: range, raid, exit."""
    if ctx.n < 40 or ctx.atr <= 0:
        return []
    seg = min(40, ctx.n)
    hi = max(ctx.highs[-seg:])
    lo = min(ctx.lows[-seg:])
    rng = hi - lo
    if rng < 3.0 * ctx.atr or rng <= 0:
        return []
    # phase1 = first half tight, phase2 = raid of one extreme, phase3 exit
    h1 = max(ctx.highs[-seg:-seg // 2])
    l1 = min(ctx.lows[-seg:-seg // 2])
    if (h1 - l1) > 0.8 * rng:
        return []
    c = ctx.closes[-1]
    raided_hi = max(ctx.highs[-seg // 2:]) > h1 + 0.2 * ctx.atr
    raided_lo = min(ctx.lows[-seg // 2:]) < l1 - 0.2 * ctx.atr
    if raided_hi and c < h1:
        return [_pev(ctx, "PATTERN", -1, level=h1, pattern="AMD",
                    detail=f"AMD power-of-3 — accumulation to {h1:.6g}, "
                           "manipulation up, distribution down",
                    bar=ctx.last_i(), step1_kind="classical")]
    if raided_lo and c > l1:
        return [_pev(ctx, "PATTERN", 1, level=l1, pattern="AMD",
                    detail=f"AMD power-of-3 — accumulation to {l1:.6g}, "
                           "manipulation down, accumulation up",
                    bar=ctx.last_i(), step1_kind="classical")]
    return []


@pa_detector("Measured Move AB=CD", "classical")
def _d_abcd(ctx: _PaRegCtx) -> list[dict]:
    """AB leg projected from C — the classic 1:1 measured move."""
    if len(ctx.lo_p) < 3 or len(ctx.hi_p) < 3 or ctx.atr <= 0:
        return []
    d = _prevailing(ctx)
    if d > 0 and len(ctx.lo_p) >= 3 and len(ctx.hi_p) >= 2:
        a = ctx.ls[ctx.lo_p[-3]]
        b = ctx.hs[ctx.hi_p[-2]]
        c_lvl = ctx.ls[ctx.lo_p[-1]]
        ab = b - a
        if ab < 1.5 * ctx.atr:
            return []
        cd = c_lvl + ab
        if ctx.closes[-1] <= c_lvl:
            return []
        return [_pev(ctx, "MEASURED", 1, level=cd, kind="AB=CD",
                    detail=f"AB=CD: A {a:.6g} B {b:.6g} C {c_lvl:.6g} → "
                           f"D {cd:.6g}",
                    bar=ctx.last_i(), step1_kind="classical")]
    if d < 0 and len(ctx.hi_p) >= 3 and len(ctx.lo_p) >= 2:
        a = ctx.hs[ctx.hi_p[-3]]
        b = ctx.ls[ctx.lo_p[-2]]
        c_lvl = ctx.hs[ctx.hi_p[-1]]
        ab = a - b
        if ab < 1.5 * ctx.atr:
            return []
        cd = c_lvl - ab
        if ctx.closes[-1] >= c_lvl:
            return []
        return [_pev(ctx, "MEASURED", -1, level=cd, kind="AB=CD",
                    detail=f"AB=CD: A {a:.6g} B {b:.6g} C {c_lvl:.6g} → "
                           f"D {cd:.6g}",
                    bar=ctx.last_i(), step1_kind="classical")]
    return []


