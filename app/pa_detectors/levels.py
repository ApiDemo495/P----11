"""Pillar 2: Key levels and SMC detectors."""
from __future__ import annotations

from datetime import UTC, datetime

from ..pa_registry import _PaRegCtx, _pev, pa_detector

# ── pillar 2: key levels / SMC ──────────────────────────────────────

@pa_detector("Multi-Touch S/R", "levels")
def _d_multitouch(ctx: _PaRegCtx) -> list[dict]:
    """A level touched ≥3 times inside the window without breaking."""
    if ctx.atr <= 0 or ctx.win_n < 40:
        return []
    best, best_touch, best_dir = 0.0, 0, 0
    for pivs, lvls, d in ((ctx.hi_p, ctx.hs, -1), (ctx.lo_p, ctx.ls, 1)):
        for i in pivs[-4:]:
            lvl = lvls[i]
            touches = sum(1 for b in ctx.bars[ctx.base:]
                          if abs(float(b["h"] if d < 0 else b["l"]) - lvl)
                          <= 0.35 * ctx.atr)
            if touches > best_touch:
                best, best_touch, best_dir = lvl, touches, d
    if best_touch >= 3 and best > 0:
        return [_pev(ctx, "SR_LEVEL", best_dir, level=best,
                    kind="multi-touch",
                    detail=f"multi-touch S/R: {best:.6g} tested "
                           f"{best_touch}×",
                    bar=ctx.last_i(), step1_kind="level")]
    return []


@pa_detector("S/R Role Reversal", "levels")
def _d_role_flip(ctx: _PaRegCtx) -> list[dict]:
    """A broken swing retested from the new side (role reversal)."""
    if ctx.atr <= 0:
        return []
    for piv_i, lvl, broke_up in (
            [(i, ctx.hs[i], True) for i in ctx.hi_p[-4:]] +
            [(i, ctx.ls[i], False) for i in ctx.lo_p[-4:]]):
        after = ctx.bars[ctx.abs_i(piv_i) + 1:]
        if len(after) < 4:
            continue
        if broke_up:
            brk = next((k for k, b in enumerate(after)
                        if float(b["c"]) > lvl), None)
            if brk is None or brk < 2:
                continue
            retest = [b for b in after[brk + 1:]
                      if abs(float(b["l"]) - lvl) <= 0.5 * ctx.atr]
            if retest and float(retest[-1]["c"]) > lvl:
                return [_pev(ctx, "ROLE_FLIP", 1, level=lvl,
                            kind="sr-flip",
                            detail="old resistance retested as support "
                                   "(role reversal)",
                            bar=int(retest[-1]["t"]),
                            step1_kind="level")]
        else:
            brk = next((k for k, b in enumerate(after)
                        if float(b["c"]) < lvl), None)
            if brk is None or brk < 2:
                continue
            retest = [b for b in after[brk + 1:]
                      if abs(float(b["h"]) - lvl) <= 0.5 * ctx.atr]
            if retest and float(retest[-1]["c"]) < lvl:
                return [_pev(ctx, "ROLE_FLIP", -1, level=lvl,
                            kind="sr-flip",
                            detail="old support retested as resistance "
                                   "(role reversal)",
                            bar=int(retest[-1]["t"]),
                            step1_kind="level")]
    return []


def _demand_supply(ctx: _PaRegCtx) -> tuple[list[dict], list[dict]]:
    """RBR/DBD/RBD/DBR base zones: (demand, supply) event lists."""
    dem: list[dict] = []
    sup: list[dict] = []
    if ctx.atr <= 0 or ctx.n < 12:
        return dem, sup
    for i in range(max(3, ctx.n - 62), ctx.n - 2):
        # leg-in = bar i, base = bar i+1 (small body), leg-out = i+2
        o1, c1 = ctx.opens[i], ctx.closes[i]
        ob_, cb = ctx.opens[i + 1], ctx.closes[i + 1]
        o3, c3 = ctx.opens[i + 2], ctx.closes[i + 2]
        if abs(cb - ob_) > 0.6 * abs(c1 - o1):
            continue
        if abs(c1 - o1) < 0.5 * ctx.atr or abs(c3 - o3) < 0.5 * ctx.atr:
            continue
        zlo = min(ctx.lows[i], ctx.lows[i + 1], ctx.lows[i + 2])
        zhi = max(ctx.highs[i], ctx.highs[i + 1], ctx.highs[i + 2])
        if zhi <= zlo:
            continue
        in_up = c1 > o1
        out_up = c3 > o3
        # canonical four: RBR/DBD hold as demand? No — the base zone
        # faces the direction of the LEG THAT BREAKS IT:
        #   rally-base-rally (RBR) = demand, drop-base-drop (DBD) =
        #   supply, rally-base-drop (RBD) = supply, drop-base-rally
        #   (DBR) = demand.
        if in_up and out_up:
            name, d = "RBR Demand Zone", 1
        elif not in_up and not out_up:
            name, d = "DBD Supply Zone", -1
        elif in_up and not out_up:
            name, d = "RBD Supply Zone", -1
        else:
            name, d = "DBR Demand Zone", 1
        if name is None:
            continue
        ev = _pev(ctx, "ZONE", d, zone=(zlo, zhi), kind=name,
                  detail=f"{name}: base {zlo:.6g}-{zhi:.6g}",
                  bar=i + 1, step1_kind="zone")
        (dem if d > 0 else sup).append(ev)
    return dem, sup


@pa_detector("RBR Demand Base", "levels")
def _d_rbr(ctx: _PaRegCtx) -> list[dict]:
    dem, _ = _demand_supply(ctx)
    return dem[-1:] if dem else []


@pa_detector("DBD Supply Base", "levels")
def _d_dbd(ctx: _PaRegCtx) -> list[dict]:
    _, sup = _demand_supply(ctx)
    # DBD specifically: down leg, base, down leg — filter by name
    hits = [e for e in sup if "DBD" in str(e.get("kind") or "")]
    return hits[-1:] if hits else (sup[-1:] if sup else [])


@pa_detector("RBD Supply Base", "levels")
def _d_rbd(ctx: _PaRegCtx) -> list[dict]:
    _, sup = _demand_supply(ctx)
    hits = [e for e in sup if "RBD" in str(e.get("kind") or "")]
    return hits[-1:] if hits else []


@pa_detector("DBR Demand Base", "levels")
def _d_dbr(ctx: _PaRegCtx) -> list[dict]:
    dem, _ = _demand_supply(ctx)
    hits = [e for e in dem if "DBR" in str(e.get("kind") or "")]
    return hits[-1:] if hits else []


def _ob_events(ctx: _PaRegCtx, extreme_only: bool = False,
               decisional_only: bool = False) -> list[dict]:
    """Last opposing candle before a ≥1.5×ATR displacement body."""
    out: list[dict] = []
    if ctx.atr <= 0 or ctx.n < 4:
        return out
    for i in range(max(3, ctx.n - 60), ctx.n):
        body = abs(ctx.closes[i] - ctx.opens[i])
        if body < 1.5 * ctx.atr:
            continue
        po, pc = ctx.opens[i - 1], ctx.closes[i - 1]
        bull_disp = ctx.closes[i] > ctx.opens[i] and pc < po
        bear_disp = ctx.closes[i] < ctx.opens[i] and pc > po
        if not (bull_disp or bear_disp):
            continue
        zlo, zhi = ctx.lows[i - 1], ctx.highs[i - 1]
        w = zhi - zlo
        if w <= 0:
            continue
        hi_w = max(ctx.highs[ctx.base:]) if ctx.win_n else zhi
        lo_w = min(ctx.lows[ctx.base:]) if ctx.win_n else zlo
        at_extreme = (bull_disp and zlo <= lo_w + 0.25 * ctx.atr) or \
            (bear_disp and zhi >= hi_w - 0.25 * ctx.atr)
        at_decision = not at_extreme and (
            (zlo + zhi) / 2.0 >= 0.4 * lo_w + 0.6 * hi_w if bull_disp
            else (zlo + zhi) / 2.0 <= 0.6 * lo_w + 0.4 * hi_w)
        if extreme_only and not at_extreme:
            continue
        if decisional_only and not at_decision:
            continue
        if not extreme_only and not decisional_only:
            pass  # plain detector takes the latest anywhere
        d = 1 if bull_disp else -1
        kind = ("bull" if bull_disp else "bear") + (
            "-extreme" if at_extreme else
            ("-decisional" if at_decision else ""))
        broken = (any(ctx.closes[j] < zlo for j in range(i + 1, ctx.n))
                  if d > 0 else
                  any(ctx.closes[j] > zhi for j in range(i + 1, ctx.n)))
        out.append(_pev(ctx, "OrderBlock" if not broken else "Breaker",
                        d, zone=(zlo, zhi), kind=kind,
                        detail=("extreme " if at_extreme else "") +
                               ("decisional " if at_decision else "") +
                               ("demand" if d > 0 else "supply") +
                               " zone before displacement",
                        bar=i - 1, step1_kind="ob"))
    return out


@pa_detector("Order Block Bull", "levels")
def _d_ob_bull(ctx: _PaRegCtx) -> list[dict]:
    evs = [e for e in _ob_events(ctx) if e["direction"] > 0]
    return evs[-1:] if evs else []


@pa_detector("Order Block Bear", "levels")
def _d_ob_bear(ctx: _PaRegCtx) -> list[dict]:
    evs = [e for e in _ob_events(ctx) if e["direction"] < 0]
    return evs[-1:] if evs else []


@pa_detector("Order Block Extreme", "levels")
def _d_ob_extreme(ctx: _PaRegCtx) -> list[dict]:
    evs = [e for e in _ob_events(ctx, extreme_only=True)]
    return evs[-1:] if evs else []


@pa_detector("Order Block Decisional", "levels")
def _d_ob_decisional(ctx: _PaRegCtx) -> list[dict]:
    evs = [e for e in _ob_events(ctx, decisional_only=True)]
    return evs[-1:] if evs else []


@pa_detector("Breaker Block Bull", "levels")
def _d_breaker_bull(ctx: _PaRegCtx) -> list[dict]:
    evs = [e for e in _ob_events(ctx)
           if e["type"] == "Breaker" and e["direction"] > 0]
    return evs[-1:] if evs else []


@pa_detector("Breaker Block Bear", "levels")
def _d_breaker_bear(ctx: _PaRegCtx) -> list[dict]:
    evs = [e for e in _ob_events(ctx)
           if e["type"] == "Breaker" and e["direction"] < 0]
    return evs[-1:] if evs else []


def _last_ob_zone(ctx: _PaRegCtx, direction: int) -> tuple[float, float] | None:
    evs = [e for e in _ob_events(ctx)
           if e["direction"] == direction and e.get("zone")]
    if not evs:
        return None
    z = evs[-1]["zone"]
    return (float(z[0]), float(z[1]))


@pa_detector("Mitigation Block", "levels")
def _d_mitigation(ctx: _PaRegCtx) -> list[dict]:
    """An unmitigated order block touched by the latest bar's wick."""
    if ctx.atr <= 0:
        return []
    lb = ctx._last or {}
    h, l = float(lb.get("h") or 0), float(lb.get("l") or 0)
    for d in (1, -1):
        z = _last_ob_zone(ctx, d)
        if not z:
            continue
        if z[0] <= l <= z[1] or z[0] <= h <= z[1]:
            return [_pev(ctx, "MITIGATION", d, zone=z,
                        kind="order-block mitigation",
                        detail=f"mitigation: latest wick traded into the "
                               f"{z[0]:.6g}-{z[1]:.6g} block",
                        bar=ctx.last_i(), step1_kind="ob")]
    return []


@pa_detector("Propulsion Block", "levels")
def _d_propulsion(ctx: _PaRegCtx) -> list[dict]:
    """A block that held a retest and propelled price away (last 20)."""
    if ctx.atr <= 0 or ctx.n < 25:
        return []
    for d in (1, -1):
        z = _last_ob_zone(ctx, d)
        if not z:
            continue
        retests = [i for i in range(max(0, ctx.n - 20), ctx.n)
                   if z[0] <= ctx.lows[i] <= z[1] or
                   z[0] <= ctx.highs[i] <= z[1]]
        if len(retests) >= 1:
            last_close = ctx.closes[-1]
            moved = (last_close > z[1] + 0.5 * ctx.atr) if d > 0 else \
                (last_close < z[0] - 0.5 * ctx.atr)
            if moved:
                return [_pev(ctx, "PROPULSION", d, zone=z,
                            kind="propulsion",
                            detail=f"propulsion: {z[0]:.6g}-{z[1]:.6g} "
                                   "held and price drove away",
                            bar=ctx.last_i(), step1_kind="ob")]
    return []


@pa_detector("Rejection Block", "levels")
def _d_rejection_block(ctx: _PaRegCtx) -> list[dict]:
    """A block whose retest was rejected by a ≥1 ATR wick."""
    if ctx.atr <= 0 or ctx.n < 10:
        return []
    lb = ctx._last or {}
    h, l, c = float(lb.get("h") or 0), float(lb.get("l") or 0), \
        float(lb.get("c") or 0)
    rng = h - l
    if rng <= 0:
        return []
    for d in (1, -1):
        z = _last_ob_zone(ctx, d)
        if not z:
            continue
        touched = z[0] <= l <= z[1] or z[0] <= h <= z[1]
        if not touched:
            continue
        if d > 0 and (h - c) >= 0.6 * rng and (h - c) >= ctx.atr:
            return [_pev(ctx, "REJECTION", -1, zone=z,
                        kind="rejection-block",
                        detail=f"rejection block: upper wick rejected "
                               f"the {z[0]:.6g}-{z[1]:.6g} supply",
                        bar=ctx.last_i(), step1_kind="ob")]
        if d < 0 and (c - l) >= 0.6 * rng and (c - l) >= ctx.atr:
            return [_pev(ctx, "REJECTION", 1, zone=z,
                        kind="rejection-block",
                        detail=f"rejection block: lower wick rejected "
                               f"the {z[0]:.6g}-{z[1]:.6g} demand",
                        bar=ctx.last_i(), step1_kind="ob")]
    return []


@pa_detector("Equal Highs EQH", "levels")
def _d_eqh(ctx: _PaRegCtx) -> list[dict]:
    """Two pivot highs within 0.15×ATR — buy-side liquidity pool."""
    if len(ctx.hi_p) < 2 or ctx.atr <= 0:
        return []
    a, b = ctx.hi_p[-2], ctx.hi_p[-1]
    if abs(ctx.hs[a] - ctx.hs[b]) <= 0.15 * ctx.atr and b - a >= 3:
        lvl = max(ctx.hs[a], ctx.hs[b])
        return [_pev(ctx, "LIQUIDITY", -1, level=lvl, kind="EQH",
                    detail=f"equal highs: {lvl:.6g} within "
                           f"{0.15 * ctx.atr:.6g} twice",
                    bar=ctx.abs_i(b), step1_kind="level")]
    return []


@pa_detector("Equal Lows EQL", "levels")
def _d_eql(ctx: _PaRegCtx) -> list[dict]:
    if len(ctx.lo_p) < 2 or ctx.atr <= 0:
        return []
    a, b = ctx.lo_p[-2], ctx.lo_p[-1]
    if abs(ctx.ls[a] - ctx.ls[b]) <= 0.15 * ctx.atr and b - a >= 3:
        lvl = min(ctx.ls[a], ctx.ls[b])
        return [_pev(ctx, "LIQUIDITY", 1, level=lvl, kind="EQL",
                    detail=f"equal lows: {lvl:.6g} within "
                           f"{0.15 * ctx.atr:.6g} twice",
                    bar=ctx.abs_i(b), step1_kind="level")]
    return []


def _daily_extremes(ctx: _PaRegCtx, back: int) -> tuple[float, float] | None:
    if len(ctx.daily) < 2:
        return None
    seg = ctx.daily[-back - 1:-1] if back < len(ctx.daily) - 1 \
        else ctx.daily[:-1]
    if not seg:
        seg = ctx.daily[:-1]
    if not seg:
        return None
    return (max(float(d["h"]) for d in seg),
            min(float(d["l"]) for d in seg))


@pa_detector("Prior Day High PDH", "levels")
def _d_pdh(ctx: _PaRegCtx) -> list[dict]:
    ex = _daily_extremes(ctx, 1)
    if not ex or ex[0] <= 0:
        return []
    return [_pev(ctx, "LIQUIDITY", 0, level=ex[0], kind="PDH",
                detail=f"prior-day high {ex[0]:.6g}",
                bar=ctx.last_i(), step1_kind="level")]


@pa_detector("Prior Day Low PDL", "levels")
def _d_pdl(ctx: _PaRegCtx) -> list[dict]:
    ex = _daily_extremes(ctx, 1)
    if not ex or ex[1] <= 0:
        return []
    return [_pev(ctx, "LIQUIDITY", 0, level=ex[1], kind="PDL",
                detail=f"prior-day low {ex[1]:.6g}",
                bar=ctx.last_i(), step1_kind="level")]


def _week_extremes(ctx: _PaRegCtx) -> tuple[float, float] | None:
    """Prior week high/low from the daily tape (ISO week buckets)."""
    if len(ctx.daily) < 3:
        return None
    weeks: dict[int, dict] = {}
    for d in ctx.daily[:-1]:
        t = int(d["t"])
        dt = datetime.fromtimestamp(t / 1000.0, tz=UTC) \
            if t > 10 ** 11 else datetime.fromtimestamp(
                t, tz=UTC)
        wk = dt.isocalendar()[:2]
        cur = weeks.get(wk)
        if cur is None:
            weeks[wk] = {"h": float(d["h"]), "l": float(d["l"])}
        else:
            cur["h"] = max(cur["h"], float(d["h"]))
            cur["l"] = min(cur["l"], float(d["l"]))
    keys = sorted(weeks.keys())
    if len(keys) < 2:
        return None
    prev = weeks[keys[-2]]
    return prev["h"], prev["l"]


@pa_detector("Prior Week High PWH", "levels")
def _d_pwh(ctx: _PaRegCtx) -> list[dict]:
    ex = _week_extremes(ctx)
    if not ex or ex[0] <= 0:
        return []
    return [_pev(ctx, "LIQUIDITY", 0, level=ex[0], kind="PWH",
                detail=f"prior-week high {ex[0]:.6g}",
                bar=ctx.last_i(), step1_kind="level")]


@pa_detector("Prior Week Low PWL", "levels")
def _d_pwl(ctx: _PaRegCtx) -> list[dict]:
    ex = _week_extremes(ctx)
    if not ex or ex[1] <= 0:
        return []
    return [_pev(ctx, "LIQUIDITY", 0, level=ex[1], kind="PWL",
                detail=f"prior-week low {ex[1]:.6g}",
                bar=ctx.last_i(), step1_kind="level")]


def _session_sweep(ctx: _PaRegCtx, h0: int, h1: int,
                   name: str) -> list[dict]:
    """Wick beyond the session's high/low then close back inside."""
    if ctx.n < 30 or ctx.atr <= 0:
        return []
    in_sess = [i for i in range(ctx.n)
               if h0 <= (int(ctx.bars[i]["t"]) // 3600000) % 24 < h1]
    if len(in_sess) < 10:
        return []
    hi = max(ctx.highs[i] for i in in_sess)
    lo = min(ctx.lows[i] for i in in_sess)
    lb = ctx._last or {}
    h, l, c = float(lb.get("h") or 0), float(lb.get("l") or 0), \
        float(lb.get("c") or 0)
    if h > hi and c < hi:
        return [_pev(ctx, "SWEEP", -1, level=hi, kind=f"{name} high",
                    detail=f"{name} session high {hi:.6g} swept and "
                           "closed back inside",
                    bar=ctx.last_i(), step1_kind="sweep")]
    if l < lo and c > lo:
        return [_pev(ctx, "SWEEP", 1, level=lo, kind=f"{name} low",
                    detail=f"{name} session low {lo:.6g} swept and "
                           "closed back inside",
                    bar=ctx.last_i(), step1_kind="sweep")]
    return []


@pa_detector("Asia Session Sweep", "levels")
def _d_asia_sweep(ctx: _PaRegCtx) -> list[dict]:
    return _session_sweep(ctx, 0, 8, "Asia")


@pa_detector("London Session Sweep", "levels")
def _d_london_sweep(ctx: _PaRegCtx) -> list[dict]:
    return _session_sweep(ctx, 7, 16, "London")


@pa_detector("New York Session Sweep", "levels")
def _d_ny_sweep(ctx: _PaRegCtx) -> list[dict]:
    return _session_sweep(ctx, 13, 22, "NY")


def _round_step(price: float) -> float:
    if price >= 10000.0:
        return 1000.0
    if price >= 1000.0:
        return 100.0
    if price >= 100.0:
        return 10.0
    if price >= 10.0:
        return 1.0
    return 0.1


@pa_detector("Round Number Resistance", "levels")
def _d_round_res(ctx: _PaRegCtx) -> list[dict]:
    c = ctx.price
    if c <= 0:
        return []
    step = _round_step(c)
    lvl = (int(c / step) + 1) * step
    dist = lvl - c
    if ctx.atr > 0 and dist <= 2.0 * ctx.atr:
        return [_pev(ctx, "ROUND", -1, level=lvl, kind="round-number",
                    detail=f"round number {lvl:g} overhead, "
                           f"{dist:.6g} away",
                    bar=ctx.last_i(), step1_kind="level")]
    return []


@pa_detector("Round Number Support", "levels")
def _d_round_sup(ctx: _PaRegCtx) -> list[dict]:
    c = ctx.price
    if c <= 0:
        return []
    step = _round_step(c)
    lvl = int(c / step) * step
    if lvl <= 0:
        return []
    dist = c - lvl
    if ctx.atr > 0 and dist <= 2.0 * ctx.atr:
        return [_pev(ctx, "ROUND", 1, level=lvl, kind="round-number",
                    detail=f"round number {lvl:g} underneath, "
                           f"{dist:.6g} away",
                    bar=ctx.last_i(), step1_kind="level")]
    return []


@pa_detector("Dynamic Trendline Support", "levels")
def _d_tl_support(ctx: _PaRegCtx) -> list[dict]:
    """Rising trendline through the last two pivot lows."""
    if len(ctx.lo_p) < 2 or ctx.win_n < 10:
        return []
    i1, i2 = ctx.lo_p[-2], ctx.lo_p[-1]
    if i2 <= i1:
        return []
    m = (ctx.ls[i2] - ctx.ls[i1]) / (i2 - i1)
    b0 = ctx.ls[i1] - m * i1
    val = m * (ctx.win_n - 1) + b0
    if val <= 0:
        return []
    return [_pev(ctx, "TRENDLINE", 0, level=val, kind="support",
                detail=f"rising support trendline at {val:.6g}",
                bar=ctx.last_i(), step1_kind="trendline",
                line={"m": round(m, 8), "b": round(b0, 8),
                      "t0": int(ctx.bars[ctx.abs_i(i1)]["t"]),
                      "t1": int(ctx.bars[ctx.abs_i(i2)]["t"]),
                      "p0": round(ctx.ls[i1], 8),
                      "p1": round(ctx.ls[i2], 8)})]


@pa_detector("Dynamic Trendline Resistance", "levels")
def _d_tl_resistance(ctx: _PaRegCtx) -> list[dict]:
    if len(ctx.hi_p) < 2 or ctx.win_n < 10:
        return []
    i1, i2 = ctx.hi_p[-2], ctx.hi_p[-1]
    if i2 <= i1:
        return []
    m = (ctx.hs[i2] - ctx.hs[i1]) / (i2 - i1)
    b0 = ctx.hs[i1] - m * i1
    val = m * (ctx.win_n - 1) + b0
    if val <= 0:
        return []
    return [_pev(ctx, "TRENDLINE", 0, level=val, kind="resistance",
                detail=f"falling resistance trendline at {val:.6g}",
                bar=ctx.last_i(), step1_kind="trendline",
                line={"m": round(m, 8), "b": round(b0, 8),
                      "t0": int(ctx.bars[ctx.abs_i(i1)]["t"]),
                      "t1": int(ctx.bars[ctx.abs_i(i2)]["t"]),
                      "p0": round(ctx.hs[i1], 8),
                      "p1": round(ctx.hs[i2], 8)})]


def _channel(ctx: _PaRegCtx) -> tuple[float, float] | None:
    """Parallel channel from the last two swing pairs (upper, lower)."""
    if len(ctx.hi_p) < 2 or len(ctx.lo_p) < 2 or ctx.atr <= 0:
        return None
    i1, i2 = ctx.hi_p[-2], ctx.hi_p[-1]
    j1, j2 = ctx.lo_p[-2], ctx.lo_p[-1]
    if i2 <= i1 or j2 <= j1:
        return None
    mh = (ctx.hs[i2] - ctx.hs[i1]) / (i2 - i1)
    ml = (ctx.ls[j2] - ctx.ls[j1]) / (j2 - j1)
    if abs(mh - ml) > 0.5 * ctx.atr / max(1, (i2 - i1)):
        return None          # not parallel enough
    upper = mh * (ctx.win_n - 1) + (ctx.hs[i1] - mh * i1)
    lower = ml * (ctx.win_n - 1) + (ctx.ls[j1] - ml * j1)
    if upper <= lower:
        return None
    return upper, lower


@pa_detector("Channel Upper Boundary", "levels")
def _d_chan_upper(ctx: _PaRegCtx) -> list[dict]:
    ch = _channel(ctx)
    if not ch:
        return []
    return [_pev(ctx, "CHANNEL", -1, level=ch[0], kind="upper",
                detail=f"channel upper boundary {ch[0]:.6g}",
                bar=ctx.last_i(), step1_kind="trendline")]


@pa_detector("Channel Lower Boundary", "levels")
def _d_chan_lower(ctx: _PaRegCtx) -> list[dict]:
    ch = _channel(ctx)
    if not ch:
        return []
    return [_pev(ctx, "CHANNEL", 1, level=ch[1], kind="lower",
                detail=f"channel lower boundary {ch[1]:.6g}",
                bar=ctx.last_i(), step1_kind="trendline")]


@pa_detector("Fib OTE Zone", "levels")
def _d_fib_ote(ctx: _PaRegCtx) -> list[dict]:
    """Optimal trade entry:0.618-0.786 retracement of the swing."""
    if ctx.n < 30 or ctx.atr <= 0:
        return []
    seg = min(60, ctx.n)
    hi = max(ctx.highs[-seg:])
    lo = min(ctx.lows[-seg:])
    span = hi - lo
    if span < 2.0 * ctx.atr:
        return []
    c = ctx.closes[-1]
    d = 1 if c >= ctx.closes[-seg] else -1
    if d > 0:
        # bullish impulse: retracement zones measured down from hi
        z0 = hi - 0.786 * span
        z1 = hi - 0.618 * span
        in_zone = lo + 0.618 * span <= c <= lo + 0.786 * span or \
            z0 <= c <= z1
        zone = (min(z0, z1), max(z0, z1))
    else:
        z0 = lo + 0.618 * span
        z1 = lo + 0.786 * span
        in_zone = z0 <= c <= z1
        zone = (min(z0, z1), max(z0, z1))
    if not in_zone:
        return []
    return [_pev(ctx, "FIB", d, zone=zone, kind="OTE 0.618-0.786",
                detail=f"Fib OTE: price {c:.6g} inside the "
                       f"{zone[0]:.6g}-{zone[1]:.6g} retracement",
                bar=ctx.last_i(), step1_kind="zone")]


def _fib_levels(ctx: _PaRegCtx) -> tuple[float, float, float] | None:
    if ctx.n < 30 or ctx.atr <= 0:
        return None
    seg = min(60, ctx.n)
    hi = max(ctx.highs[-seg:])
    lo = min(ctx.lows[-seg:])
    if hi <= lo:
        return None
    return lo, (hi + lo) / 2.0, hi


@pa_detector("Premium Zone", "levels")
def _d_premium(ctx: _PaRegCtx) -> list[dict]:
    f = _fib_levels(ctx)
    if not f:
        return []
    lo, eq, hi = f
    band = 0.05 * (hi - lo)
    c = ctx.closes[-1]
    if c <= eq + band:
        return []
    return [_pev(ctx, "PD_ARRAY", -1, zone=(eq + band, hi), kind="premium",
                detail=f"premium zone {eq + band:.6g}-{hi:.6g} — price "
                       f"{c:.6g} above equilibrium",
                bar=ctx.last_i(), step1_kind="zone")]


@pa_detector("Equilibrium Zone", "levels")
def _d_equilibrium(ctx: _PaRegCtx) -> list[dict]:
    f = _fib_levels(ctx)
    if not f:
        return []
    lo, eq, hi = f
    band = 0.05 * (hi - lo)
    c = ctx.closes[-1]
    if not (eq - band <= c <= eq + band):
        return []
    return [_pev(ctx, "PD_ARRAY", 0, zone=(eq - band, eq + band),
                kind="equilibrium",
                detail=f"equilibrium {eq:.6g} ±{band:.6g} — price "
                       "balanced",
                bar=ctx.last_i(), step1_kind="zone")]


@pa_detector("Discount Zone", "levels")
def _d_discount(ctx: _PaRegCtx) -> list[dict]:
    f = _fib_levels(ctx)
    if not f:
        return []
    lo, eq, hi = f
    band = 0.05 * (hi - lo)
    c = ctx.closes[-1]
    if c >= eq - band:
        return []
    return [_pev(ctx, "PD_ARRAY", 1, zone=(lo, eq - band), kind="discount",
                detail=f"discount zone {lo:.6g}-{eq - band:.6g} — price "
                       f"{c:.6g} below equilibrium",
                bar=ctx.last_i(), step1_kind="zone")]


@pa_detector("Prior Day Range Extension", "levels")
def _d_pd_range_ext(ctx: _PaRegCtx) -> list[dict]:
    """Close outside the prior day's full range (acceptance)."""
    ex = _daily_extremes(ctx, 1)
    if not ex:
        return []
    hi, lo = ex
    c = ctx.closes[-1]
    if c > hi:
        return [_pev(ctx, "RANGE_EXT", 1, level=hi, kind="above-PD",
                    detail=f"close {c:.6g} accepted above the prior "
                           f"day's high {hi:.6g}",
                    bar=ctx.last_i(), step1_kind="level")]
    if c < lo:
        return [_pev(ctx, "RANGE_EXT", -1, level=lo, kind="below-PD",
                    detail=f"close {c:.6g} accepted below the prior "
                           f"day's low {lo:.6g}",
                    bar=ctx.last_i(), step1_kind="level")]
    return []


@pa_detector("Weekly Open Reclaim", "levels")
def _d_weekly_open(ctx: _PaRegCtx) -> list[dict]:
    if not ctx.daily or len(ctx.daily) < 3:
        return []
    wo = float(ctx.daily[-min(7, len(ctx.daily))]["o"])
    if wo <= 0:
        return []
    c = ctx.closes[-1]
    d = 1 if c >= wo else -1
    return [_pev(ctx, "OPEN_FLIP", d, level=wo, kind="weekly-open",
                detail=f"price {c:.6g} {'above' if d > 0 else 'below'} "
                       f"the weekly open {wo:.6g}",
                bar=ctx.last_i(), step1_kind="level")]


@pa_detector("Daily Open Reclaim", "levels")
def _d_daily_open(ctx: _PaRegCtx) -> list[dict]:
    if not ctx.daily:
        return []
    do = float(ctx.daily[-1]["o"])
    if do <= 0:
        return []
    c = ctx.closes[-1]
    d = 1 if c >= do else -1
    return [_pev(ctx, "OPEN_FLIP", d, level=do, kind="daily-open",
                detail=f"price {c:.6g} {'above' if d > 0 else 'below'} "
                       f"the daily open {do:.6g}",
                bar=ctx.last_i(), step1_kind="level")]


