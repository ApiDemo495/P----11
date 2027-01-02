"""Pillar 5: Volatility, imbalance, and volume detectors."""
from __future__ import annotations

import math

from ..pa_registry import _PaRegCtx, _pev, pa_detector
from ..price_action import _FILL_DONE, _atr_roll
from ..silence import record as _silence_rec

# ── pillar 5: volatility / imbalance / volume ──────────────────────

@pa_detector("FVG Bullish Imbalance", "volatility")
def _d_fvg_bull(ctx: _PaRegCtx) -> list[dict]:
    try:
        from p11_fast_core import pa_fvg_scan
        zone_lo, zone_hi, flag = pa_fvg_scan(ctx.highs, ctx.lows)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_detectors:fvg_scan", _exc)
        zone_lo = zone_hi = None
        flag = None
    for i in range(max(2, ctx.n - 40), ctx.n):
        if flag is not None:
            hit = int(flag[i]) == 1
            z = (float(zone_lo[i]), float(zone_hi[i])) if hit else None
        else:
            z = None
            if ctx.highs[i - 2] < ctx.lows[i]:
                z = (ctx.highs[i - 2], ctx.lows[i])
        if z:
            fill = _fvg_fill(ctx, i, z, bull=True)
            return [_pev(ctx, "FVG", 1, zone=z, kind="bullish",
                        detail=f"bullish FVG {z[0]:.6g}-{z[1]:.6g}, "
                               f"fill {fill * 100:.0f}%",
                        bar=i - 1, step1_kind="gap",
                        fill_pct=round(fill * 100, 1),
                        mitigated=bool(fill >= _FILL_DONE))]
    return []


@pa_detector("FVG Bearish Imbalance", "volatility")
def _d_fvg_bear(ctx: _PaRegCtx) -> list[dict]:
    try:
        from p11_fast_core import pa_fvg_scan
        zone_lo, zone_hi, flag = pa_fvg_scan(ctx.highs, ctx.lows)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_detectors:fvg_scan", _exc)
        zone_lo = zone_hi = None
        flag = None
    for i in range(max(2, ctx.n - 40), ctx.n):
        if flag is not None:
            hit = int(flag[i]) == -1
            z = (float(zone_lo[i]), float(zone_hi[i])) if hit else None
        else:
            z = None
            if ctx.lows[i - 2] > ctx.highs[i]:
                z = (ctx.highs[i], ctx.lows[i - 2])
        if z:
            fill = _fvg_fill(ctx, i, z, bull=False)
            return [_pev(ctx, "FVG", -1, zone=z, kind="bearish",
                        detail=f"bearish FVG {z[0]:.6g}-{z[1]:.6g}, "
                               f"fill {fill * 100:.0f}%",
                        bar=i - 1, step1_kind="gap",
                        fill_pct=round(fill * 100, 1),
                        mitigated=bool(fill >= _FILL_DONE))]
    return []


def _fvg_fill(ctx: _PaRegCtx, i: int, z: tuple[float, float],
              bull: bool) -> float:
    lo, hi = z
    span = max(hi - lo, 1e-12)
    fill = 0.0
    for j in range(i + 1, ctx.n):
        if bull:
            low_j = ctx.lows[j]
            if low_j <= hi:
                fill = max(fill, min(1.0, (hi - low_j) / span))
        else:
            high_j = ctx.highs[j]
            if high_j >= lo:
                fill = max(fill, min(1.0, (high_j - lo) / span))
    return fill


@pa_detector("IFVG Inverse FVG", "volatility")
def _d_ifvg(ctx: _PaRegCtx) -> list[dict]:
    """A filled FVG whose level then broke the other way (inverse)."""
    if ctx.n < 10 or ctx.atr <= 0:
        return []
    try:
        from p11_fast_core import pa_fvg_scan
        zone_lo, zone_hi, flag = pa_fvg_scan(ctx.highs, ctx.lows)
        flags = [int(flag[i]) for i in range(ctx.n)]
        zones = [(float(zone_lo[i]), float(zone_hi[i])) for i in range(ctx.n)]
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_detectors:fvg_zones", _exc)
        flags, zones = [], []
        for i in range(2, ctx.n):
            if ctx.highs[i - 2] < ctx.lows[i]:
                flags.append(1)
                zones.append((ctx.highs[i - 2], ctx.lows[i]))
            elif ctx.lows[i - 2] > ctx.highs[i]:
                flags.append(-1)
                zones.append((ctx.highs[i], ctx.lows[i - 2]))
            else:
                flags.append(0)
                zones.append((0.0, 0.0))
    for i in range(max(2, ctx.n - 40), ctx.n):
        if flags[i] == 0:
            continue
        z = zones[i]
        fill = _fvg_fill(ctx, i, z, bull=(flags[i] == 1))
        if fill < 0.9:
            continue
        # inverse: price closed beyond the OPPOSITE edge after the fill
        if flags[i] == 1 and ctx.closes[-1] < z[0]:
            return [_pev(ctx, "IFVG", -1, zone=z, kind="inverse-bull",
                        detail=f"IFVG — bullish gap {z[0]:.6g}-{z[1]:.6g} "
                               "filled and closed below",
                        bar=i - 1, step1_kind="gap")]
        if flags[i] == -1 and ctx.closes[-1] > z[1]:
            return [_pev(ctx, "IFVG", 1, zone=z, kind="inverse-bear",
                        detail=f"IFVG — bearish gap {z[0]:.6g}-{z[1]:.6g} "
                               "filled and closed above",
                        bar=i - 1, step1_kind="gap")]
    return []


@pa_detector("Volume Imbalance", "volatility")
def _d_volume_imbalance(ctx: _PaRegCtx) -> list[dict]:
    """Equal-range candles with a ≥3× volume skew (SMC imbalance)."""
    if ctx.n < 20:
        return []
    for i in range(max(1, ctx.n - 30), ctx.n):
        r1 = ctx.highs[i - 1] - ctx.lows[i - 1]
        r2 = ctx.highs[i] - ctx.lows[i]
        v1, v2 = ctx.volumes[i - 1], ctx.volumes[i]
        if r1 <= 0 or r2 <= 0 or v1 <= 0:
            continue
        if abs(r1 - r2) <= 0.25 * min(r1, r2) and \
                max(v1, v2) >= 3.0 * min(v1, v2):
            d = 1 if v2 > v1 and ctx.closes[i] > ctx.opens[i] else -1
            lvl = (ctx.highs[i] + ctx.lows[i]) / 2.0
            return [_pev(ctx, "VOLUME_IMBALANCE", d, level=lvl,
                        detail=f"volume imbalance — {max(v1, v2):.4g} vs "
                               f"{min(v1, v2):.4g} on equal ranges",
                        bar=i, step1_kind="candle")]
    return []


def _gap_kind(ctx: _PaRegCtx, i: int) -> str | None:
    """Classify an opening gap: breakaway / runaway / exhaustion."""
    if i < 5 or ctx.atr <= 0:
        return None
    o = ctx.opens[i]
    prev_h, prev_l = ctx.highs[i - 1], ctx.lows[i - 1]
    if o > prev_h:
        gap_dir = 1
        gap_sz = o - prev_h
    elif o < prev_l:
        gap_dir = -1
        gap_sz = prev_l - o
    else:
        return None
    if gap_sz < 0.3 * ctx.atr:
        return None
    # compression before the gap → breakaway
    prior_ranges = [ctx.highs[k] - ctx.lows[k] for k in range(i - 4, i)]
    avg_prior = sum(prior_ranges) / len(prior_ranges)
    cur_rng = ctx.highs[i] - ctx.lows[i]
    if avg_prior > 0 and cur_rng > 2.0 * avg_prior:
        return "breakaway"
    # gap against a closing reversal → exhaustion
    c = ctx.closes[i]
    if (gap_dir == 1 and c < o) or (gap_dir == -1 and c > o):
        if abs(c - o) >= 0.5 * gap_sz:
            return "exhaustion"
    # trend already running → runaway
    trend = sum(1 for k in range(i - 3, i)
                if (ctx.closes[k] > ctx.opens[k]) == (gap_dir == 1))
    if trend >= 3:
        return "runaway"
    return None


@pa_detector("Breakaway Gap", "volatility")
def _d_breakaway_gap(ctx: _PaRegCtx) -> list[dict]:
    for i in range(max(5, ctx.n - 40), ctx.n):
        kind = _gap_kind(ctx, i)
        if kind == "breakaway":
            if ctx.opens[i] > ctx.highs[i - 1]:
                zone = (ctx.highs[i - 1], ctx.opens[i])
                d = 1
            else:
                zone = (ctx.opens[i], ctx.lows[i - 1])
                d = -1
            return [_pev(ctx, "GAP", d, zone=zone, kind="breakaway",
                        detail=f"breakaway gap {zone[0]:.6g}-"
                               f"{zone[1]:.6g} out of compression",
                        bar=i, step1_kind="gap")]
    return []


@pa_detector("Runaway Gap", "volatility")
def _d_runaway_gap(ctx: _PaRegCtx) -> list[dict]:
    for i in range(max(5, ctx.n - 40), ctx.n):
        kind = _gap_kind(ctx, i)
        if kind == "runaway":
            if ctx.opens[i] > ctx.highs[i - 1]:
                zone = (ctx.highs[i - 1], ctx.opens[i])
                d = 1
            else:
                zone = (ctx.opens[i], ctx.lows[i - 1])
                d = -1
            return [_pev(ctx, "GAP", d, zone=zone, kind="runaway",
                        detail=f"runaway gap {zone[0]:.6g}-{zone[1]:.6g} "
                               "inside the trend",
                        bar=i, step1_kind="gap")]
    return []


@pa_detector("Exhaustion Gap", "volatility")
def _d_exhaustion_gap(ctx: _PaRegCtx) -> list[dict]:
    for i in range(max(5, ctx.n - 40), ctx.n):
        kind = _gap_kind(ctx, i)
        if kind == "exhaustion":
            if ctx.opens[i] > ctx.highs[i - 1]:
                zone = (ctx.highs[i - 1], ctx.opens[i])
                d = -1
            else:
                zone = (ctx.opens[i], ctx.lows[i - 1])
                d = 1
            return [_pev(ctx, "GAP", d, zone=zone, kind="exhaustion",
                        detail=f"exhaustion gap {zone[0]:.6g}-"
                               f"{zone[1]:.6g} fading against the gap",
                        bar=i, step1_kind="gap")]
    return []


@pa_detector("ATR Squeeze", "volatility")
def _d_atr_squeeze(ctx: _PaRegCtx) -> list[dict]:
    if ctx.win_n < 50 or ctx.atr <= 0:
        return []
    series = _atr_roll(ctx.hs, ctx.ls, ctx.closes[ctx.base:], 14)
    if len(series) < 50:
        return []
    recent = series[-50:]
    floor_, ceil_ = min(recent), max(recent)
    if ctx.atr <= 1.1 * floor_ and floor_ < ceil_:
        lvl = (max(ctx.hs[-20:]) + min(ctx.ls[-20:])) / 2.0
        return [_pev(ctx, "ATR_COMPRESSION", 0, level=lvl, kind="squeeze",
                    detail=f"ATR squeeze — {ctx.atr:.6g} at "
                           f"{round(ctx.atr / ceil_ * 100, 1)}% of the "
                           "50-bar peak",
                    bar=ctx.last_i(), step1_kind="compression",
                    compression_ratio=round(ctx.atr / ceil_, 4))]
    return []


@pa_detector("Expansion Breakout", "volatility")
def _d_expansion_breakout(ctx: _PaRegCtx) -> list[dict]:
    """ATR expanding >1.5× its50-bar floor with a range close outside."""
    if ctx.win_n < 50 or ctx.atr <= 0:
        return []
    series = _atr_roll(ctx.hs, ctx.ls, ctx.closes[ctx.base:], 14)
    if len(series) < 50:
        return []
    floor_ = min(series[-50:])
    if floor_ <= 0 or ctx.atr < 1.5 * floor_:
        return []
    i = ctx.last_i()
    hi20 = max(ctx.hs[-20:])
    lo20 = min(ctx.ls[-20:])
    if ctx.closes[i] > hi20:
        return [_pev(ctx, "EXPANSION", 1, level=hi20,
                    detail=f"expansion breakout — ATR {ctx.atr:.6g} over "
                           f"1.5× floor, close {ctx.closes[i]:.6g} above "
                           "the 20-bar high",
                    bar=i, step1_kind="compression")]
    if ctx.closes[i] < lo20:
        return [_pev(ctx, "EXPANSION", -1, level=lo20,
                    detail=f"expansion breakout — ATR {ctx.atr:.6g} over "
                           f"1.5× floor, close {ctx.closes[i]:.6g} below "
                           "the 20-bar low",
                    bar=i, step1_kind="compression")]
    return []


def _avg_vol(ctx: _PaRegCtx, i: int, n: int = 20) -> float:
    lo = max(0, i - n)
    vals = ctx.volumes[lo:i]
    return sum(vals) / len(vals) if vals else 0.0


@pa_detector("Volume Climax", "volatility")
def _d_volume_climax(ctx: _PaRegCtx) -> list[dict]:
    """≥2× average volume on a wide-range bar — climax watch."""
    if ctx.n < 25 or ctx.atr <= 0:
        return []
    i = ctx.last_i()
    avg = _avg_vol(ctx, i)
    if avg <= 0 or ctx.volumes[i] < 2.0 * avg:
        return []
    rng = ctx.highs[i] - ctx.lows[i]
    if rng < 1.2 * ctx.atr:
        return []
    d = 1 if ctx.closes[i] > ctx.opens[i] else -1
    lvl = ctx.closes[i]
    return [_pev(ctx, "VOLUME", d, level=lvl, kind="climax",
                detail=f"volume climax — {ctx.volumes[i]:.4g} vs "
                       f"{avg:.4g} avg on a {rng:.6g} range",
                bar=i, step1_kind="candle")]


@pa_detector("Stopping Volume", "volatility")
def _d_stopping_volume(ctx: _PaRegCtx) -> list[dict]:
    """High volume + close in the upper third after a down swing (bull
    stop); mirrored for the bear case."""
    if ctx.n < 25 or ctx.atr <= 0:
        return []
    i = ctx.last_i()
    avg = _avg_vol(ctx, i)
    if avg <= 0 or ctx.volumes[i] < 1.5 * avg:
        return []
    h, l, c = ctx.highs[i], ctx.lows[i], ctx.closes[i]
    rng = h - l
    if rng <= 0:
        return []
    pos = (c - l) / rng
    prior_down = ctx.closes[i - 1] < ctx.opens[i - 1]
    prior_up = ctx.closes[i - 1] > ctx.opens[i - 1]
    if prior_down and pos >= 0.66:
        return [_pev(ctx, "VOLUME", 1, level=c, kind="stopping",
                    detail=f"stopping volume — {ctx.volumes[i]:.4g} "
                           "into a down bar, close in the top third",
                    bar=i, step1_kind="candle")]
    if prior_up and pos <= 0.34:
        return [_pev(ctx, "VOLUME", -1, level=c, kind="stopping",
                    detail=f"stopping volume — {ctx.volumes[i]:.4g} "
                           "into an up bar, close in the bottom third",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("VSA Effort vs Result", "volatility")
def _d_effort_result(ctx: _PaRegCtx) -> list[dict]:
    """Big effort (volume) with no result (small spread) — no-go."""
    if ctx.n < 25 or ctx.atr <= 0:
        return []
    i = ctx.last_i()
    avg = _avg_vol(ctx, i)
    if avg <= 0 or ctx.volumes[i] < 1.5 * avg:
        return []
    rng = ctx.highs[i] - ctx.lows[i]
    avg_rng = sum(ctx.highs[k] - ctx.lows[k]
                  for k in range(max(0, i - 20), i)) / min(20, i)
    if avg_rng <= 0 or rng >= 0.7 * avg_rng:
        return []
    d = 1 if ctx.closes[i] >= (ctx.highs[i] + ctx.lows[i]) / 2 else -1
    lvl = (ctx.highs[i] + ctx.lows[i]) / 2.0
    return [_pev(ctx, "VSA", d, level=lvl, kind="effort-no-result",
                detail=f"effort without result — volume "
                       f"{ctx.volumes[i]:.4g}, spread {rng:.6g} "
                       f"< 0.7× {avg_rng:.6g} average",
                bar=i, step1_kind="candle")]


@pa_detector("No Demand", "volatility")
def _d_no_demand(ctx: _PaRegCtx) -> list[dict]:
    """Up bar on shrinking volume — no demand (bearish undertone)."""
    if ctx.n < 25 or ctx.atr <= 0:
        return []
    i = ctx.last_i()
    avg = _avg_vol(ctx, i)
    if avg <= 0 or ctx.volumes[i] >= 0.7 * avg:
        return []
    o, c = ctx.opens[i], ctx.closes[i]
    if c > o and c < ctx.highs[i - 1] and ctx.closes[i - 1] > 0:
        lvl = ctx.highs[i]
        return [_pev(ctx, "VSA", -1, level=lvl, kind="no-demand",
                    detail=f"no demand — up bar on {ctx.volumes[i]:.4g} "
                           f"(<0.7× {avg:.4g} avg) under the prior high",
                    bar=i, step1_kind="candle")]
    return []


@pa_detector("No Supply", "volatility")
def _d_no_supply(ctx: _PaRegCtx) -> list[dict]:
    if ctx.n < 25 or ctx.atr <= 0:
        return []
    i = ctx.last_i()
    avg = _avg_vol(ctx, i)
    if avg <= 0 or ctx.volumes[i] >= 0.7 * avg:
        return []
    o, c = ctx.opens[i], ctx.closes[i]
    if c < o and c > ctx.lows[i - 1]:
        lvl = ctx.lows[i]
        return [_pev(ctx, "VSA", 1, level=lvl, kind="no-supply",
                    detail=f"no supply — down bar on {ctx.volumes[i]:.4g} "
                           f"(<0.7× {avg:.4g} avg) above the prior low",
                    bar=i, step1_kind="candle")]
    return []


def _vwap(ctx: _PaRegCtx) -> tuple[float, float, float] | None:
    """Session VWAP + ±1σ bands from the current UTC day's bars."""
    if not ctx.daily:
        return None
    day_end = int(ctx.daily[-1]["t"]) + 86400000
    tp_sum = 0.0
    v_sum = 0.0
    var = 0.0
    count = 0
    for i in range(ctx.n - 1, -1, -1):
        t = int(ctx.bars[i]["t"])
        if t >= day_end:
            continue
        if t < day_end - 86400000:
            break
        tp = (ctx.highs[i] + ctx.lows[i] + ctx.closes[i]) / 3.0
        v = max(ctx.volumes[i], 1e-12)
        tp_sum += tp * v
        v_sum += v
        count += 1
    if v_sum <= 0 or count < 5:
        return None
    vwap = tp_sum / v_sum
    # second pass for the variance around vwap
    for i in range(ctx.n - 1, -1, -1):
        t = int(ctx.bars[i]["t"])
        if t >= day_end:
            continue
        if t < day_end - 86400000:
            break
        tp = (ctx.highs[i] + ctx.lows[i] + ctx.closes[i]) / 3.0
        v = max(ctx.volumes[i], 1e-12)
        var += v * (tp - vwap) ** 2
    sd = math.sqrt(var / v_sum)
    return vwap, vwap + sd, vwap - sd


@pa_detector("VWAP Anchor", "volatility")
def _d_vwap(ctx: _PaRegCtx) -> list[dict]:
    v = _vwap(ctx)
    if not v:
        return []
    vwap, _up, _dn = v
    c = ctx.closes[-1]
    d = 1 if c >= vwap else -1
    return [_pev(ctx, "VWAP", d, level=vwap, kind="anchor",
                detail=f"session VWAP {vwap:.6g} — price {c:.6g} "
                       f"{'above' if d > 0 else 'below'}",
                bar=ctx.last_i(), step1_kind="level")]


@pa_detector("VWAP Upper Band", "volatility")
def _d_vwap_up(ctx: _PaRegCtx) -> list[dict]:
    v = _vwap(ctx)
    if not v:
        return []
    _lv, up, _dn = v
    if up <= 0:
        return []
    return [_pev(ctx, "VWAP", -1, level=up, kind="upper-band",
                detail=f"VWAP +1σ {up:.6g} — mean-reversion resistance",
                bar=ctx.last_i(), step1_kind="level")]


@pa_detector("VWAP Lower Band", "volatility")
def _d_vwap_dn(ctx: _PaRegCtx) -> list[dict]:
    v = _vwap(ctx)
    if not v:
        return []
    _lv, _up, dn = v
    if dn <= 0:
        return []
    return [_pev(ctx, "VWAP", 1, level=dn, kind="lower-band",
                detail=f"VWAP −1σ {dn:.6g} — mean-reversion support",
                bar=ctx.last_i(), step1_kind="level")]


@pa_detector("Initial Balance Extension", "volatility")
def _d_ib_extension(ctx: _PaRegCtx) -> list[dict]:
    """Close beyond the first-hour range of the session by ≥0.5× IB."""
    if ctx.n < 40 or ctx.atr <= 0:
        return []
    # first hour of the current UTC day inside the tape
    if not ctx.daily:
        return []
    day_start = int(ctx.daily[-1]["t"])
    ib = [i for i in range(ctx.n)
          if day_start <= int(ctx.bars[i]["t"]) < day_start + 3600000]
    if len(ib) < 10:
        ib = list(range(max(0, ctx.n - 60), max(1, ctx.n - 50)))
    if len(ib) < 5:
        return []
    ib_hi = max(ctx.highs[i] for i in ib)
    ib_lo = min(ctx.lows[i] for i in ib)
    ib_rng = ib_hi - ib_lo
    if ib_rng <= 0:
        return []
    c = ctx.closes[-1]
    if c > ib_hi + 0.5 * ib_rng:
        return [_pev(ctx, "IB", 1, level=ib_hi, kind="extension-up",
                    detail=f"IB extension — close {c:.6g} >0.5×IB above "
                           f"{ib_hi:.6g}",
                    bar=ctx.last_i(), step1_kind="level")]
    if c < ib_lo - 0.5 * ib_rng:
        return [_pev(ctx, "IB", -1, level=ib_lo, kind="extension-down",
                    detail=f"IB extension — close {c:.6g} >0.5×IB below "
                           f"{ib_lo:.6g}",
                    bar=ctx.last_i(), step1_kind="level")]
    return []


@pa_detector("Volume Dry-Up", "volatility")
def _d_volume_dryup(ctx: _PaRegCtx) -> list[dict]:
    """Volume at a 20-bar low while price holds a tight range."""
    if ctx.n < 25:
        return []
    i = ctx.last_i()
    avg = _avg_vol(ctx, i)
    if avg <= 0 or ctx.volumes[i] > 0.4 * avg:
        return []
    rng = ctx.highs[i] - ctx.lows[i]
    if ctx.atr > 0 and rng > 1.0 * ctx.atr:
        return []
    lvl = (ctx.highs[i] + ctx.lows[i]) / 2.0
    return [_pev(ctx, "VOLUME", 0, level=lvl, kind="dry-up",
                detail=f"volume dry-up — {ctx.volumes[i]:.4g} vs "
                       f"{avg:.4g} avg, range {rng:.6g} (awaiting "
                       "expansion)",
                bar=ctx.last_i(), step1_kind="candle")]


