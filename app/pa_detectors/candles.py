"""Pillar 3: Named candlestick pattern detectors."""
from __future__ import annotations

from ..pa_registry import _PaRegCtx, _pev, pa_detector
from ..silence import record as _silence_rec

# ── pillar 3: named candlesticks (classic geometry, closed bars) ────

def _cand(ctx: _PaRegCtx, i: int) -> tuple:
    """(o, h, l, c, body, rng, lw, uw) for absolute bar i."""
    o, h = ctx.opens[i], ctx.highs[i]
    l, c = ctx.lows[i], ctx.closes[i]
    body = abs(c - o)
    rng = h - l
    lw = (min(c, o)) - l
    uw = h - (max(c, o))
    return o, h, l, c, body, rng, lw, uw


def _scan_candles(ctx: _PaRegCtx, fn) -> list[dict]:
    """Run `fn(ctx, i, bars)` over the last 60 closed bars; return the
    first (newest) non-empty result."""
    for i in range(max(1, ctx.n - 60), ctx.n):
        out = fn(ctx, i)
        if out:
            return out
    return []


@pa_detector("Inverted Hammer", "candles")
def _d_inv_hammer(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        _o, _h, _l, _cc, body, rng, lw, uw = _cand(c, i)
        if body <= 0 or rng <= 0:
            return []
        if uw >= 2 * body and lw <= body <= 0.35 * rng:
            return [_pev(c, "PATTERN", 1, pattern="Inverted Hammer",
                        detail="inverted hammer — upper wick ≥2× body, "
                               "small body at the low",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Hanging Man", "candles")
def _d_hanging_man(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        o, h, _l, cc, body, rng, lw, uw = _cand(c, i)
        if body <= 0 or rng <= 0 or i < 20:
            return []
        hi20 = max(c.highs[i - 20:i + 1])
        if (lw >= 2 * body and uw <= body
                and h >= hi20 - 0.25 * rng and cc < o):
            return [_pev(c, "PATTERN", -1, pattern="Hanging Man",
                        detail="hanging man — hammer geometry at the "
                               "top of a 20-bar run",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Dragonfly Doji", "candles")
def _d_dragonfly(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        _o, _h, _l, _cc, body, rng, lw, uw = _cand(c, i)
        if rng <= 0:
            return []
        if body <= 0.1 * rng and uw <= 0.05 * rng and lw >= 0.6 * rng:
            return [_pev(c, "PATTERN", 1, pattern="Dragonfly Doji",
                        detail="dragonfly doji — no upper shadow, long "
                               "lower rejection",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Gravestone Doji", "candles")
def _d_gravestone(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        _o, _h, _l, _cc, body, rng, lw, uw = _cand(c, i)
        if rng <= 0:
            return []
        if body <= 0.1 * rng and lw <= 0.05 * rng and uw >= 0.6 * rng:
            return [_pev(c, "PATTERN", -1, pattern="Gravestone Doji",
                        detail="gravestone doji — no lower shadow, long "
                               "upper rejection",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Long-Legged Doji", "candles")
def _d_long_legged(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        _o, _h, _l, _cc, body, rng, lw, uw = _cand(c, i)
        if rng <= 0:
            return []
        if (body <= 0.05 * rng and lw >= 0.4 * rng and uw >= 0.4 * rng):
            return [_pev(c, "PATTERN", 0, pattern="Long-Legged Doji",
                        detail="long-legged doji — tiny body, equal "
                               "long shadows (deadlock)",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Spinning Top", "candles")
def _d_spinning_top(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        _o, _h, _l, _cc, body, rng, lw, uw = _cand(c, i)
        if rng <= 0 or body <= 0:
            return []
        if (body <= 0.33 * rng and lw >= body and uw >= body
                and abs(lw - uw) <= 0.5 * rng):
            return [_pev(c, "PATTERN", 0, pattern="Spinning Top",
                        detail="spinning top — small body centred "
                               "between two shadows",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("High-Wave Candle", "candles")
def _d_high_wave(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        _o, _h, _l, _cc, body, rng, lw, uw = _cand(c, i)
        if rng <= 0 or body <= 0:
            return []
        if body <= 0.3 * rng and lw >= 2 * body and uw >= 2 * body:
            return [_pev(c, "PATTERN", 0, pattern="High-Wave",
                        detail="high-wave — both shadows ≥2× body, "
                               "two-way fight",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Harami Bullish", "candles")
def _d_harami_bull(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        o1, _h1, _l1, c1, b1, _r1, _, _ = _cand(c, i - 1)
        o2, _h2, _l2, c2, b2, _r2, _, _ = _cand(c, i)
        if b1 <= 0 or b2 <= 0 or b2 >= 0.6 * b1:
            return []
        if (c1 < o1 and c2 > o2 and min(o2, c2) >= min(o1, c1)
                and max(o2, c2) <= max(o1, c1)):
            return [_pev(c, "PATTERN", 1, pattern="Bullish Harami",
                        detail="bullish harami — small up body inside "
                               "the prior down body",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Harami Bearish", "candles")
def _d_harami_bear(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        o1, _h1, _l1, c1, b1, _r1, _, _ = _cand(c, i - 1)
        o2, _h2, _l2, c2, b2, _r2, _, _ = _cand(c, i)
        if b1 <= 0 or b2 <= 0 or b2 >= 0.6 * b1:
            return []
        if (c1 > o1 and c2 < o2 and min(o2, c2) >= min(o1, c1)
                and max(o2, c2) <= max(o1, c1)):
            return [_pev(c, "PATTERN", -1, pattern="Bearish Harami",
                        detail="bearish harami — small down body inside "
                               "the prior up body",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Harami Cross Bullish", "candles")
def _d_harami_cross_bull(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        o1, _h1, _l1, c1, b1, _r1, _, _ = _cand(c, i - 1)
        o2, _h2, _l2, c2, b2, r2, _, _ = _cand(c, i)
        if b1 <= 0 or r2 <= 0 or b2 > 0.1 * r2:
            return []
        if (c1 < o1 and min(o2, c2) >= min(o1, c1)
                and max(o2, c2) <= max(o1, c1)):
            return [_pev(c, "PATTERN", 1, pattern="Bullish Harami Cross",
                        detail="bullish harami cross — doji inside the "
                               "prior down body",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Harami Cross Bearish", "candles")
def _d_harami_cross_bear(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        o1, _h1, _l1, c1, b1, _r1, _, _ = _cand(c, i - 1)
        o2, _h2, _l2, c2, b2, r2, _, _ = _cand(c, i)
        if b1 <= 0 or r2 <= 0 or b2 > 0.1 * r2:
            return []
        if (c1 > o1 and min(o2, c2) >= min(o1, c1)
                and max(o2, c2) <= max(o1, c1)):
            return [_pev(c, "PATTERN", -1, pattern="Bearish Harami Cross",
                        detail="bearish harami cross — doji inside the "
                               "prior up body",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Piercing Line", "candles")
def _d_piercing(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        o1, _h1, l1, c1, b1, _r1, _, _ = _cand(c, i - 1)
        o2, _h2, l2, c2, _b2, _r2, _, _ = _cand(c, i)
        if b1 <= 0 or c1 >= o1 or c2 <= o2:
            return []
        mid = (o1 + c1) / 2.0
        if l2 < l1 and o2 < c1 and c2 > mid and c2 < o1:
            return [_pev(c, "PATTERN", 1, pattern="Piercing Line",
                        detail="piercing line — opens below the prior "
                               "low, closes past its midpoint",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Dark Cloud Cover", "candles")
def _d_dark_cloud(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        o1, h1, _l1, c1, b1, _r1, _, _ = _cand(c, i - 1)
        o2, h2, _l2, c2, _b2, _r2, _, _ = _cand(c, i)
        if b1 <= 0 or c1 <= o1 or c2 >= o2:
            return []
        mid = (o1 + c1) / 2.0
        if h2 > h1 and o2 > c1 and c2 < mid and c2 > o1:
            return [_pev(c, "PATTERN", -1, pattern="Dark Cloud Cover",
                        detail="dark cloud — opens above the prior high, "
                               "closes past its midpoint down",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Tweezer Top", "candles")
def _d_tweezer_top(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        if i < 1 or c.atr <= 0:
            return []
        h1, h2 = c.highs[i - 1], c.highs[i]
        o1, cl1 = c.opens[i - 1], c.closes[i - 1]
        o2, cl2 = c.opens[i], c.closes[i]
        if (abs(h1 - h2) <= 0.1 * c.atr and cl1 > o1 and cl2 < o2
                and max(h1, h2) >= max(c.highs[max(0, i - 6):i + 1])
                - 0.3 * c.atr):
            return [_pev(c, "PATTERN", -1, pattern="Tweezer Top",
                        detail=f"tweezer top — twin highs {h1:.6g}/"
                               f"{h2:.6g} rejected",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Tweezer Bottom", "candles")
def _d_tweezer_bottom(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        if i < 1 or c.atr <= 0:
            return []
        l1, l2 = c.lows[i - 1], c.lows[i]
        o1, cl1 = c.opens[i - 1], c.closes[i - 1]
        o2, cl2 = c.opens[i], c.closes[i]
        if (abs(l1 - l2) <= 0.1 * c.atr and cl1 < o1 and cl2 > o2
                and min(l1, l2) <= min(c.lows[max(0, i - 6):i + 1])
                + 0.3 * c.atr):
            return [_pev(c, "PATTERN", 1, pattern="Tweezer Bottom",
                        detail=f"tweezer bottom — twin lows {l1:.6g}/"
                               f"{l2:.6g} held",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Morning Doji Star", "candles")
def _d_morning_doji_star(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        if i < 2:
            return []
        o1, _, _, c1, b1, _, _, _ = _cand(c, i - 2)
        o2, _, _, c2, b2, r2, _, _ = _cand(c, i - 1)
        o3, _, _, c3, b3, _, _, _ = _cand(c, i)
        if b1 <= 0 or r2 <= 0 or b2 > 0.1 * r2 or b3 <= 0.5 * b1:
            return []
        if (c1 < o1 and c3 > o3 and c3 > o1
                and min(o2, c2) < c1):
            return [_pev(c, "PATTERN", 1, pattern="Morning Doji Star",
                        detail="morning doji star — down, doji star, "
                               "bullish reclaim",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Evening Doji Star", "candles")
def _d_evening_doji_star(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        if i < 2:
            return []
        o1, _, _, c1, b1, _, _, _ = _cand(c, i - 2)
        o2, _, _, c2, b2, r2, _, _ = _cand(c, i - 1)
        o3, _, _, c3, b3, _, _, _ = _cand(c, i)
        if b1 <= 0 or r2 <= 0 or b2 > 0.1 * r2 or b3 <= 0.5 * b1:
            return []
        if (c1 > o1 and c3 < o3 and c3 < o1
                and max(o2, c2) > c1):
            return [_pev(c, "PATTERN", -1, pattern="Evening Doji Star",
                        detail="evening doji star — up, doji star, "
                               "bearish rejection",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Three White Soldiers", "candles")
def _d_three_soldiers(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        if i < 2 or c.atr <= 0:
            return []
        ok = True
        prev_close = None
        for k in (i - 2, i - 1, i):
            o, _, _, cl, body, _rng, _, _ = _cand(c, k)
            if cl <= o or body < 0.5 * c.atr:
                ok = False
                break
            if prev_close is not None and cl <= prev_close:
                ok = False
                break
            if prev_close is not None and o < c.closes[k - 2]:
                pass  # open inside prior body preferred, not required
            prev_close = cl
        if ok:
            lvl = c.lows[i - 2]
            return [_pev(c, "PATTERN", 1, pattern="Three White Soldiers",
                        detail="three white soldiers — three rising "
                               f"≥0.5×ATR bodies from {lvl:.6g}",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Three Black Crows", "candles")
def _d_three_crows(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        if i < 2 or c.atr <= 0:
            return []
        ok = True
        prev_close = None
        for k in (i - 2, i - 1, i):
            o, _, _, cl, body, _rng, _, _ = _cand(c, k)
            if cl >= o or body < 0.5 * c.atr:
                ok = False
                break
            if prev_close is not None and cl >= prev_close:
                ok = False
                break
            prev_close = cl
        if ok:
            lvl = c.highs[i - 2]
            return [_pev(c, "PATTERN", -1, pattern="Three Black Crows",
                        detail="three black crows — three falling "
                               f"≥0.5×ATR bodies from {lvl:.6g}",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


def _three_inside(ctx: _PaRegCtx, i: int, bull: bool) -> list[dict]:
    if i < 2 or ctx.atr <= 0:
        return []
    o1, _, _, c1, b1, _, _, _ = _cand(ctx, i - 2)
    o2, _, _, c2, b2, _, _, _ = _cand(ctx, i - 1)
    _o3, _, _, c3, b3, _, _, _ = _cand(ctx, i)
    if b1 < 0.8 * ctx.atr or b2 <= 0 or b2 >= b1 or b3 <= 0:
        return []
    inside = min(o2, c2) >= min(o1, c1) and max(o2, c2) <= max(o1, c1)
    if not inside:
        return []
    if bull and c1 < o1 and c2 > o2 and c3 > o1:
        return [_pev(ctx, "PATTERN", 1, pattern="Three Inside Up",
                    detail="three inside up — harami confirmed by the "
                           "third close above bar-1 open",
                    bar=i, step1_kind="candle")]
    if not bull and c1 > o1 and c2 < o2 and c3 < o1:
        return [_pev(ctx, "PATTERN", -1, pattern="Three Inside Down",
                    detail="three inside down — harami confirmed by the "
                           "third close below bar-1 open",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("Three Inside Up", "candles")
def _d_three_inside_up(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _three_inside(c, i, True))


@pa_detector("Three Inside Down", "candles")
def _d_three_inside_down(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _three_inside(c, i, False))


def _three_outside(ctx: _PaRegCtx, i: int, bull: bool) -> list[dict]:
    if i < 2 or ctx.atr <= 0:
        return []
    o1, _, _, c1, b1, _, _, _ = _cand(ctx, i - 2)
    o2, _, _, c2, b2, _, _, _ = _cand(ctx, i - 1)
    _o3, _, _, c3, b3, _, _, _ = _cand(ctx, i)
    if b1 < 0.8 * ctx.atr or b2 <= b1 or b3 <= 0:
        return []
    if bull and c1 < o1 and c2 > o2 and o2 <= c1 and c2 >= o1 \
            and c3 > c2:
        return [_pev(ctx, "PATTERN", 1, pattern="Three Outside Up",
                    detail="three outside up — engulfing then a higher "
                           "close",
                    bar=i, step1_kind="candle")]
    if (not bull) and c1 > o1 and c2 < o2 and o2 >= c1 and c2 <= o1 \
            and c3 < c2:
        return [_pev(ctx, "PATTERN", -1, pattern="Three Outside Down",
                    detail="three outside down — engulfing then a "
                           "lower close",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("Three Outside Up", "candles")
def _d_three_outside_up(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _three_outside(c, i, True))


@pa_detector("Three Outside Down", "candles")
def _d_three_outside_down(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _three_outside(c, i, False))


@pa_detector("Outside Bar", "candles")
def _d_outside_bar(ctx: _PaRegCtx) -> list[dict]:
    def fn(c: _PaRegCtx, i: int):
        if i < 1 or c.atr <= 0:
            return []
        if (c.highs[i] > c.highs[i - 1] and c.lows[i] < c.lows[i - 1]
                and abs(c.closes[i] - c.opens[i]) >= 0.5 * c.atr):
            d = 1 if c.closes[i] > c.opens[i] else -1
            return [_pev(c, "PATTERN", d, pattern="Outside Bar",
                        detail="outside bar — range engulfs the prior "
                               "bar with a ≥0.5×ATR body",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("Fakey False Break", "candles")
def _d_fakey(ctx: _PaRegCtx) -> list[dict]:
    """Inside bar, then a break that closes back inside (fakeout)."""
    def fn(c: _PaRegCtx, i: int):
        if i < 2 or c.atr <= 0:
            return []
        # i-1 is an inside bar of i-2; bar i pokes out then reclaims
        if not (c.highs[i - 1] <= c.highs[i - 2]
                and c.lows[i - 1] >= c.lows[i - 2]):
            return []
        up, dn = c.highs[i - 1], c.lows[i - 1]
        h, l, cl = c.highs[i], c.lows[i], c.closes[i]
        if h > up and cl < up and cl > l:
            return [_pev(c, "PATTERN", -1, pattern="Fakey",
                        detail=f"fakey — break of the inside high {up:.6g} "
                               "closed back inside",
                        bar=i, step1_kind="candle")]
        if l < dn and cl > dn and cl < h:
            return [_pev(c, "PATTERN", 1, pattern="Fakey",
                        detail=f"fakey — break of the inside low {dn:.6g} "
                               "closed back inside",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("NR4 Narrow Range", "candles")
def _d_nr4(ctx: _PaRegCtx) -> list[dict]:
    try:
        from p11_fast_core import pa_nr_flags
        flags = pa_nr_flags(ctx.highs, ctx.lows, 4)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_detectors:candles_fast", _exc)
        flags = None
    for i in range(max(3, ctx.n - 30), ctx.n):
        if flags is not None:
            hit = bool(int(flags[i]))
        else:
            r = ctx.highs[i] - ctx.lows[i]
            hit = all((ctx.highs[k] - ctx.lows[k]) >= r
                      for k in range(i - 3, i))
        if hit:
            lvl = (ctx.highs[i] + ctx.lows[i]) / 2.0
            return [_pev(ctx, "PATTERN", 0, pattern="NR4",
                        detail=f"NR4 — smallest range of 4 at "
                               f"{lvl:.6g} (compression)",
                        bar=i, step1_kind="candle")]
    return []


@pa_detector("NR7 Narrow Range", "candles")
def _d_nr7(ctx: _PaRegCtx) -> list[dict]:
    try:
        from p11_fast_core import pa_nr_flags
        flags = pa_nr_flags(ctx.highs, ctx.lows, 7)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_detectors:candles_fast", _exc)
        flags = None
    for i in range(max(6, ctx.n - 30), ctx.n):
        if flags is not None:
            hit = bool(int(flags[i]))
        else:
            r = ctx.highs[i] - ctx.lows[i]
            hit = all((ctx.highs[k] - ctx.lows[k]) >= r
                      for k in range(i - 6, i))
        if hit:
            lvl = (ctx.highs[i] + ctx.lows[i]) / 2.0
            return [_pev(ctx, "PATTERN", 0, pattern="NR7",
                        detail=f"NR7 — smallest range of 7 at "
                               f"{lvl:.6g} (squeeze)",
                        bar=i, step1_kind="candle")]
    return []


def _three_methods(ctx: _PaRegCtx, i: int, bull: bool) -> list[dict]:
    """Five-bar continuation: strong pole, three small counter bars
    inside the pole, fifth close beyond the pole's extreme."""
    if i < 4 or ctx.atr <= 0:
        return []
    o0, h0, l0, c0, b0, _, _, _ = _cand(ctx, i - 4)
    if b0 < 1.0 * ctx.atr:
        return []
    if bull and not (c0 > o0):
        return []
    if (not bull) and not (c0 < o0):
        return []
    for k in (i - 3, i - 2, i - 1):
        ok_range = ctx.highs[k] <= h0 and ctx.lows[k] >= l0
        body_ok = abs(ctx.closes[k] - ctx.opens[k]) < 0.5 * b0
        if not (ok_range and body_ok):
            return []
    oc, cc = ctx.opens[i], ctx.closes[i]
    if bull and cc > o0 and cc > oc:
        return [_pev(ctx, "PATTERN", 1, pattern="Rising Three Methods",
                    detail=f"rising three methods — pole {b0:.6g} then "
                           "three holders, fifth closes the high",
                    bar=i, step1_kind="candle")]
    if (not bull) and cc < o0 and cc < oc:
        return [_pev(ctx, "PATTERN", -1, pattern="Falling Three Methods",
                    detail=f"falling three methods — pole {b0:.6g} then "
                           "three holders, fifth closes the low",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("Rising Three Methods", "candles")
def _d_rising_three(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _three_methods(c, i, True))


@pa_detector("Falling Three Methods", "candles")
def _d_falling_three(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _three_methods(c, i, False))


def _abandoned_baby(ctx: _PaRegCtx, i: int, bull: bool) -> list[dict]:
    if i < 2 or ctx.atr <= 0:
        return []
    o1, h1, l1, c1, b1, _, _, _ = _cand(ctx, i - 2)
    _o2, h2, l2, _c2, b2, r2, _, _ = _cand(ctx, i - 1)
    o3, _h3, _l3, c3, b3, _, _, _ = _cand(ctx, i)
    if b1 < 0.8 * ctx.atr or r2 <= 0 or b2 > 0.15 * r2 or b3 <= 0:
        return []
    if bull and c1 < o1 and l2 > h1 and c3 > o3 and c3 > (o1 + c1) / 2:
        return [_pev(ctx, "PATTERN", 1, pattern="Bullish Abandoned Baby",
                    detail="bullish abandoned baby — doji gapped clear "
                           "below the prior low, reclaimed",
                    bar=i, step1_kind="candle")]
    if (not bull) and c1 > o1 and h2 < l1 and c3 < o3 \
            and c3 < (o1 + c1) / 2:
        return [_pev(ctx, "PATTERN", -1, pattern="Bearish Abandoned Baby",
                    detail="bearish abandoned baby — doji gapped clear "
                           "above the prior high, rejected",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("Bullish Abandoned Baby", "candles")
def _d_ababy_bull(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _abandoned_baby(c, i, True))


@pa_detector("Bearish Abandoned Baby", "candles")
def _d_ababy_bear(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _abandoned_baby(c, i, False))


def _kicker(ctx: _PaRegCtx, i: int, bull: bool) -> list[dict]:
    if i < 1 or ctx.atr <= 0:
        return []
    o1, _, _, c1, b1, _, _, _ = _cand(ctx, i - 1)
    o2, _h2, _l2, c2, b2, _, _, _ = _cand(ctx, i)
    if b1 < 0.5 * ctx.atr or b2 < 0.5 * ctx.atr:
        return []
    if bull and c1 < o1 and c2 > o2 and o2 >= o1 and c2 > c1:
        return [_pev(ctx, "PATTERN", 1, pattern="Bullish Kicker",
                    detail=f"kicker — gap open {o2:.6g} over the prior "
                           "open, close drives on",
                    bar=i, step1_kind="candle")]
    if (not bull) and c1 > o1 and c2 < o2 and o2 <= o1 and c2 < c1:
        return [_pev(ctx, "PATTERN", -1, pattern="Bearish Kicker",
                    detail=f"kicker — gap open {o2:.6g} under the prior "
                           "open, close drives down",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("Bullish Kicker", "candles")
def _d_kicker_bull(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _kicker(c, i, True))


@pa_detector("Bearish Kicker", "candles")
def _d_kicker_bear(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _kicker(c, i, False))


def _belt_hold(ctx: _PaRegCtx, i: int, bull: bool) -> list[dict]:
    o, h, l, c, body, rng, lw, uw = _cand(ctx, i)
    if body < 0.6 * ctx.atr or rng <= 0:
        return []
    if bull and lw <= 0.1 * rng and c > o and (c - l) >= 0.8 * rng:
        return [_pev(ctx, "PATTERN", 1, pattern="Bullish Belt Hold",
                    detail=f"bullish belt hold — opens at the low {l:.6g} "
                           "and holds",
                    bar=i, step1_kind="candle")]
    if (not bull) and uw <= 0.1 * rng and c < o and (h - c) >= 0.8 * rng:
        return [_pev(ctx, "PATTERN", -1, pattern="Bearish Belt Hold",
                    detail=f"bearish belt hold — opens at the high {h:.6g} "
                           "and fades",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("Bullish Belt Hold", "candles")
def _d_belt_hold_bull(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _belt_hold(c, i, True))


@pa_detector("Bearish Belt Hold", "candles")
def _d_belt_hold_bear(ctx: _PaRegCtx) -> list[dict]:
    return _scan_candles(ctx, lambda c, i: _belt_hold(c, i, False))


@pa_detector("Mat Hold", "candles")
def _d_mat_hold(ctx: _PaRegCtx) -> list[dict]:
    """Rising-three variant with four small holders inside the pole."""
    def fn(c: _PaRegCtx, i: int):
        if i < 5 or c.atr <= 0:
            return []
        o0, h0, l0, c0, b0, _, _, _ = _cand(c, i - 5)
        if b0 < 1.0 * c.atr or c0 <= o0:
            return []
        for k in range(i - 4, i):
            if not (c.highs[k] <= h0 and c.lows[k] >= l0
                    and abs(c.closes[k] - c.opens[k]) < 0.5 * b0):
                return []
        if c.closes[i] > h0 and c.closes[i] > c.opens[i]:
            return [_pev(c, "PATTERN", 1, pattern="Mat Hold",
                        detail=f"mat hold — {b0:.6g} pole, four holders, "
                               "close above the pole high",
                        bar=i, step1_kind="candle")]
        return []
    return _scan_candles(ctx, fn)


@pa_detector("CLV Exhaustion", "candles")
def _d_clv_exhaustion(ctx: _PaRegCtx) -> list[dict]:
    """Close-location value ≥0.9 (or ≤-0.9) on ≥1.5× average volume."""
    if ctx.n < 25:
        return []
    i = ctx.last_i()
    h, l, c = ctx.highs[i], ctx.lows[i], ctx.closes[i]
    rng = h - l
    if rng <= 0:
        return []
    clv = ((c - l) - (h - c)) / rng
    avg_v = sum(ctx.volumes[-21:-1]) / 20.0 if ctx.n > 21 else 0.0
    vol_ok = avg_v > 0 and ctx.volumes[i] >= 1.5 * avg_v
    if clv >= 0.9 and vol_ok:
        return [_pev(ctx, "CLV", 1, level=c, kind="exhaustion",
                    detail=f"CLV exhaustion: CLV {clv:.2f} with volume "
                           "1.5× average — buying climax watch",
                    bar=i, step1_kind="candle")]
    if clv <= -0.9 and vol_ok:
        return [_pev(ctx, "CLV", -1, level=c, kind="exhaustion",
                    detail=f"CLV exhaustion: CLV {clv:.2f} with volume "
                           "1.5× average — selling climax watch",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("Bullish Engulfing (kernel)", "candles")
def _d_engulf_bull(ctx: _PaRegCtx) -> list[dict]:
    try:
        from p11_fast_core import pa_engulfing
        flags = pa_engulfing(ctx.opens, ctx.closes)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_detectors:candles_fast", _exc)
        flags = None
    for i in range(max(1, ctx.n - 40), ctx.n):
        if flags is not None:
            hit = int(flags[i]) == 1
        else:
            o1, c1 = ctx.opens[i - 1], ctx.closes[i - 1]
            o2, c2 = ctx.opens[i], ctx.closes[i]
            hit = (c2 > o2 and c1 < o1 and abs(c2 - o2) >= abs(c1 - o1)
                   and o2 <= c1 and c2 >= o1)
        if hit:
            return [_pev(ctx, "PATTERN", 1, pattern="Bullish Engulfing",
                        detail="bullish engulfing — body fully envelopes "
                               "the prior down candle",
                        bar=i, step1_kind="candle")]
    return []


@pa_detector("Bearish Engulfing (kernel)", "candles")
def _d_engulf_bear(ctx: _PaRegCtx) -> list[dict]:
    try:
        from p11_fast_core import pa_engulfing
        flags = pa_engulfing(ctx.opens, ctx.closes)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_detectors:candles_fast", _exc)
        flags = None
    for i in range(max(1, ctx.n - 40), ctx.n):
        if flags is not None:
            hit = int(flags[i]) == -1
        else:
            o1, c1 = ctx.opens[i - 1], ctx.closes[i - 1]
            o2, c2 = ctx.opens[i], ctx.closes[i]
            hit = (c2 < o2 and c1 > o1 and abs(c2 - o2) >= abs(c1 - o1)
                   and o2 >= c1 and c2 <= o1)
        if hit:
            return [_pev(ctx, "PATTERN", -1, pattern="Bearish Engulfing",
                        detail="bearish engulfing — body fully envelopes "
                               "the prior up candle",
                        bar=i, step1_kind="candle")]
    return []


