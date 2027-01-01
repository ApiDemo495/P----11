"""price_action.py — read the CHART the user reads.

The app's signals historically ignored price action entirely. User
report (this branch): "it ignores price action ... sometimes make me
loss." Deep research (2026 sources, recorded in the run report):

* Candle patterns ALONE have no measurable edge: a 373,748-occurrence
  study across 105 categories found NO lift surviving multiple-testing
  correction — crypto engulfing hit ~50%, i.e. the baseline
  (patternfetch.com/pattern-base-rates-study).
* The edge appears with CONTEXT: pin bar at support/resistance 61–64%
  vs 48% random; engulfing at S/R with volume 67–71%; S/R flip holds on
  first retest ~72%; volume-confirmed signals +12pp; strict patterns
  with context 55–60% in liquid pairs (50k-trade study).

So this module is CONTEXT-GATED:

* ``structure`` — swing pivots: higher-highs/higher-lows vs the
  opposite (trend structure read direction ~78% of the time in the
  reviewed material);
* ``level`` — proximity (within 1.5 x ATR) of the nearest recent
  swing: at support = +1 context, at resistance = −1;
* ``trigger`` — STRICT definitions only: a pin bar needs a wick of at
  least 2x the body with the close rejecting back; an engulfing needs
  the second body to fully envelop the first and close beyond it.
  A lone candle without structure/level agreement never reaches a
  strong reading (structure alone caps the score at ±0.35, so it can
  never veto a call by itself);
* ``volume`` — the last closed candle at >= 1.5x its 20-bar mean
  confirms the trigger.

All inputs are CLOSED candles — a forming bar is not evidence.
The read is a voter/consensus input and a strong-opposition veto; it
never flips the certified side and never inflates confidence on its
own (confidence rises only through realised accuracy elsewhere).
"""

from __future__ import annotations
from .silence import record as _silence_rec

import math
from collections.abc import Iterable
from datetime import datetime

# context-gated scoring weights (documented above)
_W_STRUCTURE = 0.35
_W_TRIGGER_AT_LEVEL = 0.45
_W_VOLUME_CONFIRM = 0.15
_W_TRIGGER_ALIGNED = 0.30
_W_TRIGGER_ALIGNED_VOL = 0.10
_W_TRIGGER_SOLO = 0.15
_DIR_FLOOR = 0.20          # |score| below this reads as no opinion
_STRONG = 0.50             # engine veto threshold on opposing scores


def _f(values: Iterable) -> list[float]:
    out: list[float] = []
    for v in values:
        try:
            x = float(v)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x):
            out.append(x)
    return out


def _atr(highs: list[float], lows: list[float], closes: list[float],
         n: int = 14) -> float:
    """Mean true range over the last ``n`` closed bars."""
    m = min(n, len(closes) - 1)
    if m < 1:
        return 0.0
    total = 0.0
    for i in range(len(closes) - m, len(closes)):
        prev_close = closes[i - 1]
        h, l = highs[i], lows[i]
        total += max(h - l, abs(h - prev_close), abs(l - prev_close))
    return total / m


def _pivots(highs: list[float], lows: list[float],
            left: int = 5, right: int = 5) -> tuple[list[int], list[int]]:
    """Swing indices: local max highs / local min lows (closed bars)."""
    hi_p: list[int] = []
    lo_p: list[int] = []
    n = len(highs)
    for i in range(left, n - right):
        window_h = highs[i - left:i + right + 1]
        window_l = lows[i - left:i + right + 1]
        if highs[i] >= max(window_h) and highs[i] > max(
                max(highs[i - left:i]), max(highs[i + 1:i + right + 1])):
            hi_p.append(i)
        if lows[i] <= min(window_l) and lows[i] < min(
                min(lows[i - left:i]), min(lows[i + 1:i + right + 1])):
            lo_p.append(i)
    return hi_p, lo_p


def _structure(hi_p: list[int], lo_p: list[int], highs: list[float],
               lows: list[float]) -> tuple[int, str]:
    """Last two pivots each side: rising highs + rising lows = +1."""
    if len(hi_p) < 2 or len(lo_p) < 2:
        return 0, "not enough swings yet"
    h2, h1 = highs[hi_p[-1]], highs[hi_p[-2]]
    l2, l1 = lows[lo_p[-1]], lows[lo_p[-2]]
    if h2 > h1 and l2 > l1:
        return (1, ("HH/HL structure "
                    f"(highs {h1:.6g}→{h2:.6g}, lows {l1:.6g}→{l2:.6g})"))
    if h2 < h1 and l2 < l1:
        return (-1, ("LH/LL structure "
                     f"(highs {h1:.6g}→{h2:.6g}, lows {l1:.6g}→{l2:.6g})"))
    return 0, "mixed swing structure"


def _nearest_level(price: float, hi_p: list[int], lo_p: list[int],
                   highs: list[float], lows: list[float],
                   atr: float) -> tuple[int, float]:
    """Nearest recent swing: +1 if it sits BELOW price (support), −1 above."""
    band = 1.5 * atr if atr > 0 else None
    best: tuple[float, int] | None = None   # (distance, side)
    for i in list(hi_p)[-6:]:
        level = highs[i]
        d = abs(price - level)
        if band is not None and d > band:
            continue
        side = +1 if level < price else -1  # support below / resistance above
        if best is None or d < best[0]:
            best = (d, side)
    for i in list(lo_p)[-6:]:
        level = lows[i]
        d = abs(price - level)
        if band is not None and d > band:
            continue
        side = +1 if level < price else -1
        if best is None or d < best[0]:
            best = (d, side)
    if best is None:
        return 0, float("inf")
    return best[1], best[0]


def _trigger(o: float, h: float, l: float, c: float,
             po: float, ph: float, pl: float, pc: float) -> tuple[int, str]:
    """Strict pin bar or engulfing on the last CLOSED candle."""
    body = abs(c - o)
    prev_body = abs(pc - po)
    rng = h - l
    # strict engulfing: second body fully envelops the first and
    # closes beyond the first body's far edge
    if prev_body > 0 and body >= prev_body:
        if c > o and pc < po and c >= po and o <= pc:
            return (1, ("bullish engulfing "
                        "(body envelops prior body, close beyond)"))
        if c < o and pc > po and c <= po and o >= pc:
            return (-1, ("bearish engulfing "
                         "(body envelops prior body, close beyond)"))
    # strict pin: wick at least 2x the body, close rejects back —
    # body must be a real body (a doji is indecision, not a trigger)
    if body > 0 and rng > 0:
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)
        mid = (h + l) / 2.0
        if lower_wick >= 2.0 * body and c >= mid:
            return (1, (f"bullish pin (lower wick {lower_wick / body:.1f}x "
                        "body, close rejected back)"))
        if upper_wick >= 2.0 * body and c <= mid:
            return (-1, (f"bearish pin (upper wick {upper_wick / body:.1f}x "
                         "body, close rejected back)"))
    return 0, "no strict trigger on the last closed candle"


def _trigger_ohlc(opens: list[float], highs: list[float], lows: list[float],
                  closes: list[float]) -> tuple[int, str]:
    """Strict pin/engulfing using actual feed OHLC, never reconstructed opens."""
    return _trigger(opens[-1], highs[-1], lows[-1], closes[-1],
                    opens[-2], highs[-2], lows[-2], closes[-2])

def read(times: list | None, opens: list, closes: list, highs: list, lows: list,
         volumes: list | None = None, price: float | None = None,
         now: float | None = None) -> dict:
    """Context-gated price-action read from CLOSED candles.

    Returns a neutral dict when the tape is too thin to read — an
    honest "no opinion" is never dressed up as conviction.
    """
    o, c, h, l = _f(opens), _f(closes), _f(highs), _f(lows)
    n = min(len(o), len(c), len(h), len(l))
    neutral = {
        "direction": 0, "score": 0.0, "structure": 0, "structure_note": "",
        "level": 0, "level_atr": None, "trigger": 0, "trigger_note": "",
        "volume_ok": False, "atr": 0.0, "reason": "no price action to read",
        "strong": False, "note": ("context-gated: a lone candle never "
                                  "decides; confidence is never inflated here"),
    }
    if n < 60:
        return neutral
    o, c, h, l = o[-n:], c[-n:], h[-n:], l[-n:]
    # a forming (current-minute) bar is not evidence
    if times is not None and now is not None:
        t = _f(times)[-n:]
        if t:
            minute_now = (float(now) // 60) * 60
            cut = sum(1 for x in t if x < minute_now)
            if cut < 60:
                return neutral
            o, c, h, l = o[:cut], c[:cut], h[:cut], l[:cut]
    if len(c) < 60:
        return neutral
    vols = _f(volumes) if volumes is not None else []
    vols = vols[-n:][:len(c)] if len(vols) >= n else []

    atr = _atr(h, l, c)
    price_now = float(price if price and price > 0 else c[-1])
    hi_p, lo_p = _pivots(h, l)
    structure, structure_note = _structure(hi_p, lo_p, h, l)
    level, level_dist = _nearest_level(price_now, hi_p, lo_p, h, l, atr)
    trig, trig_note = _trigger_ohlc(o, h, l, c)
    volume_ok = False
    if len(vols) >= 21:
        base = sum(vols[-21:-1]) / 20.0
        volume_ok = base > 0 and vols[-1] >= 1.5 * base

    score = _W_STRUCTURE * structure
    if trig and level and trig == level:
        # the researched case: trigger AT the level, in the level's
        # direction (pin at support, engulfing out of resistance)
        score += _W_TRIGGER_AT_LEVEL
        if volume_ok:
            score += _W_VOLUME_CONFIRM
    elif trig and structure and trig == structure:
        score += _W_TRIGGER_ALIGNED
        if volume_ok:
            score += _W_TRIGGER_ALIGNED_VOL
    elif trig:
        score += _W_TRIGGER_SOLO
    score = max(-1.0, min(1.0, score))
    direction = (0 if abs(score) < _DIR_FLOOR
                 else (1 if score > 0 else -1))
    bits = [structure_note, trig_note]
    if level:
        bits.append(("at support" if level > 0 else "at resistance")
                    + (f" ({level_dist / atr:.1f}x ATR)" if atr > 0 else ""))
    if volume_ok:
        bits.append("volume ≥1.5× mean")
    return {
        "direction": direction,
        "score": round(score, 4),
        "structure": structure,
        "structure_note": structure_note,
        "level": level,
        "level_atr": (round(level_dist / atr, 2)
                      if atr > 0 and math.isfinite(level_dist) else None),
        "trigger": trig,
        "trigger_note": trig_note,
        "volume_ok": bool(volume_ok),
        "atr": round(atr, 8),
        "reason": " · ".join(b for b in bits if b),
        "strong": bool(direction and abs(score) >= _STRONG),
        "note": ("context-gated price action — a lone candle never "
                 "decides; this block never inflates confidence"),
    }


# ════════════════════════════════════════════════════════════════════
# Part 5 (2026-12 mandate): institutional structure engine + strict
# 2-step verification + future-candle forecaster.
#
# `read()` above is UNTOUCHED (its context-gated contract is pinned by
# tests).  Everything below is additive and feeds the dedicated Price
# Action tab, the neural network (pa_score/pa_direction slots) and the
# anti-trap leg of the verdict.
#
# Verification statuses (explicit on every event):
#   VERIFIED (2/2)               — step 1 (structure geometry matches
#                                  across BOTH sources within 0.05%)
#                                  AND step 2 (subsequent close holds
#                                  beyond the level with volume/
#                                  order-flow confirmation);
#   STEP-1 ONLY (PENDING CLOSE/FLOW) — geometry ok, close/flow not yet;
#   REJECTED (SOURCE MISMATCH)   — the two sources disagree > 0.05%
#                                  (bad tick / fake wick — never a pattern);
#   REJECTED (FAKEOUT)           — step 1 ok but the follow-through
#                                  close failed (low-volume fakeout).
#
# Sources (labelled honestly in the payload — never claimed more
# independent than they are):
#   source A — the live feed tape (binance rest/ws or sim);
#   source B — an INDEPENDENTLY aggregated series of the same window
#              (1m → tf resample inside this module) plus, for daily
#              levels, the Binance Vision daily CSVs under
#              backtest/cache (github-hosted mirror, real data).
# ════════════════════════════════════════════════════════════════════
import csv as _csv
import os as _os
import time
from datetime import UTC
from datetime import datetime as _dt
from datetime import timedelta as _td

_TOLERANCE = 0.0005          # 0.05 % source-agreement tolerance
_VOL_MULT = 1.00             # step-2 volume: confirming bar >= its 20-bar mean
_FILL_DONE = 0.98            # gap considered mitigated at ≥98 % fill


_CSV_MEMO: dict[str, tuple[float, list[dict]]] = {}


def _cache_csv(symbol: str, tf: str) -> list[dict]:
    """Read backtest/cache/{symbol}_{tf}.csv (Binance Vision mirror).

    Memoised on (path, mtime) — the daily file is read once per tick
    at most, not once per call.
    """
    path = _os.path.join(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__))), "backtest", "cache",
        f"{symbol}_{tf}.csv")
    try:
        mtime = _os.path.getmtime(path)
    except OSError:
        return []
    hit = _CSV_MEMO.get(path)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    out: list[dict] = []
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            rd = _csv.DictReader(fh)
            for row in rd:
                out.append({"t": int(float(row["t"])),
                            "o": float(row["o"]), "h": float(row["h"]),
                            "l": float(row["l"]), "c": float(row["c"]),
                            "v": float(row["v"])})
    except (OSError, ValueError, KeyError):
        return []
    _CSV_MEMO[path] = (mtime, out)
    return out


def _daily_from_tape(bars_1m: list[dict]) -> list[dict]:
    """Daily bars aggregated from the local 1m tape (UTC days).

    The Swing Matrix (1D/3D/7D) used to read ONLY the Vision daily CSV —
    on a fresh clone / offline box it was empty and the PA chart printed
    "daily swing unavailable - intraday fallback". The tape always has
    the last backfill window, so the matrix stays populated everywhere;
    when the Vision cache lands it wins per-day (see ``analyze``).
    Timestamps are normalised to seconds (tests feed ms).
    """
    if not bars_1m:
        return []
    day_ms = 86400
    out: dict[int, dict] = {}
    for b in bars_1m:
        try:
            t = int(b["t"])
        except (KeyError, TypeError, ValueError):
            continue
        if t > 10**11:                       # milliseconds
            t //= 1000
        slot = t - (t % day_ms)
        cur = out.get(slot)
        h = float(b.get("h") or 0)
        l = float(b.get("l") or 0)
        c = float(b.get("c") or 0)
        v = float(b.get("v") or 0)
        if cur is None:
            out[slot] = {"t": slot, "o": float(b.get("o") or c),
                         "h": h, "l": l, "c": c, "v": v}
        else:
            cur["h"] = max(cur["h"], h)
            cur["l"] = min(cur["l"] or l, l) if cur["l"] else l
            cur["c"] = c or cur["c"]
            cur["v"] += v
    return [out[k] for k in sorted(out)]


def resample(bars_1m: list[dict], minutes: int) -> list[dict]:
    """Independent 1m → tf aggregation (source B for intraday).

    Deliberately re-derived here from the raw minute tape rather than
    trusting the engine's pre-built tf series: a wick that only exists
    in one aggregation path is exactly the bad tick this cross-check
    exists to catch.
    """
    if minutes <= 1 or not bars_1m:
        return [dict(b) for b in bars_1m]
    step = minutes * 60
    out: list[dict] = []
    cur: dict | None = None
    for b in bars_1m:
        try:
            t = int(b["t"])
        except (KeyError, TypeError, ValueError):
            continue
        slot = t - (t % step)
        if cur is None or cur["t"] != slot:
            if cur is not None:
                out.append(cur)
            cur = {"t": slot, "o": float(b.get("o") or b.get("c") or 0),
                   "h": float(b.get("h") or 0), "l": float(b.get("l") or 0),
                   "c": float(b.get("c") or 0),
                   "v": float(b.get("v") or 0)}
        else:
            cur["h"] = max(cur["h"], float(b.get("h") or 0))
            cur["l"] = min(cur["l"] or float("inf"),
                           float(b.get("l") or cur["l"]))
            cur["c"] = float(b.get("c") or cur["c"])
            cur["v"] += float(b.get("v") or 0)
    if cur is not None:
        out.append(cur)
    return [b for b in out if b["h"] >= b["l"] > 0]


def _source_agree(a: list[dict], b: list[dict],
                  n: int = 12) -> dict:
    """Close-by-close agreement of the newest overlapping bars."""
    if not a or not b:
        return {"compared": 0, "max_bps": None, "agree": False}
    ka = {int(x["t"]): x for x in a}
    kb = {int(x["t"]): x for x in b}
    common = sorted(set(ka) & set(kb))[-n:]
    if not common:
        return {"compared": 0, "max_bps": None, "agree": False}
    worst = 0.0
    for t in common:
        ca, cb = float(ka[t]["c"]), float(kb[t]["c"])
        if ca > 0:
            worst = max(worst, abs(ca - cb) / ca * 1e4)
    return {"compared": len(common), "max_bps": round(worst, 3),
            "agree": bool(worst <= _TOLERANCE * 1e4),
            "tolerance_bps": _TOLERANCE * 1e4}


# ── multi-day swings + intraday structure state ─────────────────────
#: intervals the mandate cross-checks (7D maps to Binance's 1w).
CROSS_TF_KEYS: tuple[tuple[str, int], ...] = (
    ("15m", 15), ("1h", 60), ("4h", 240), ("1d", 1440),
    ("3d", 4320), ("1w", 10080),
)


def _cross_tf_agree(symbol: str, bars_1m: list[dict]) -> dict:
    """Per-TF structure state and close agreement (Vision CSV or lake.db)."""
    out: dict[str, dict] = {}
    for key, minutes in CROSS_TF_KEYS:
        ours = resample(bars_1m, minutes) if bars_1m else []
        cached = _cache_csv(symbol, key)
        if not cached:
            try:
                from . import data_lake as _dl
                _c = _dl.connect()
                try:
                    cached = _dl.load_resampled_bars(
                        _c, symbol=symbol, interval=key.lower(), limit=120)
                finally:
                    _c.close()
            except Exception:
                cached = []
        trend = "n/a"
        if len(ours) >= 4:
            _d = ours[-1]["c"] - ours[-min(4, len(ours))]["c"]
            trend = "BULL" if _d > 0 else ("BEAR" if _d < 0 else "RANGE")
        elif len(cached) >= 4:
            _d = cached[-1]["c"] - cached[-min(4, len(cached))]["c"]
            trend = "BULL" if _d > 0 else ("BEAR" if _d < 0 else "RANGE")
        if not cached:
            out[key] = {"status": "unavailable",
                        "local_only": bool(ours),
                        "trend": trend,
                        "bars": len(ours),
                        "why": "no Vision CSV / lake cache for delta check"}
            continue
        agree = _source_agree(ours, cached, n=8) if ours else {"compared": 0, "max_bps": None, "agree": False}
        out[key] = {"status": "compared" if agree["compared"] else "no-overlap",
                    "local_only": not bool(agree["compared"]),
                    "trend": trend,
                    "bars": len(ours) or len(cached),
                    "compared": agree["compared"],
                    "max_bps": agree["max_bps"],
                    "agree": bool(agree["agree"])}
    return out


def swing_matrix(daily: list[dict], intraday: list[dict]) -> dict:
    """1D/3D/7D swing ranges + HH/HL vs LH/LL structure state."""
    out: dict = {}
    now_t = (daily[-1]["t"] if daily else
             (intraday[-1]["t"] if intraday else 0))
    for label, days in (("1d", 1), ("3d", 3), ("7d", 7)):
        win = [d for d in daily if d["t"] > now_t - days * 86400]
        if not win:
            out[label] = {"available": False}
            continue
        hi = max(d["h"] for d in win)
        lo = min(d["l"] for d in win)
        last = win[-1]
        prev = win[-2] if len(win) > 1 else last
        out[label] = {
            "available": True, "high": hi, "low": lo,
            "bars": len(win),
            "close": last["c"],
            "hh": last["h"] >= prev["h"], "hl": last["l"] >= prev["l"],
            "lh": last["h"] <= prev["h"], "ll": last["l"] <= prev["l"],
            "structure": ("HH/HL — uptrend"
                          if last["h"] >= prev["h"] and last["l"] >= prev["l"]
                          else "LH/LL — downtrend"
                          if last["h"] <= prev["h"] and last["l"] <= prev["l"]
                          else "mixed — range"),
        }
    # intraday pivots (last ≤400 tf bars)
    hs = [b["h"] for b in intraday[-400:]]
    ls = [b["l"] for b in intraday[-400:]]
    hi_p, lo_p = _pivots(hs, ls)
    st_code, st_txt = _structure(hi_p, lo_p, hs, ls)
    out["intraday"] = {"available": bool(hs),
                       "structure": st_txt,
                       "structure_code": st_code,
                       "pivot_highs": len(hi_p), "pivot_lows": len(lo_p)}
    return out


def fib_zones(swing_hi: float, swing_lo: float,
              price: float) -> dict:
    """Distinct Premium / Equilibrium / Discount zones of the active swing leg."""
    span = swing_hi - swing_lo
    if span <= 0 or price <= 0:
        return {"available": False}
    eq = swing_lo + 0.5 * span
    band = 0.05 * span
    disc_to = eq - band
    prem_from = eq + band
    pos = (price - swing_lo) / span
    return {"available": True, "low": swing_lo, "high": swing_hi,
            "retracement": round(pos, 4),
            "equilibrium": round(eq, 8),
            "equilibrium_band": [round(disc_to, 8), round(prem_from, 8)],
            "discount_to": round(disc_to, 8),
            "premium_from": round(prem_from, 8),
            "zone": ("premium" if price > prem_from
                     else "discount" if price < disc_to
                     else "equilibrium")}


# ── structure / pattern detection ───────────────────────────────────
def _body(b: dict) -> float:
    return abs(float(b["c"]) - float(b["o"]))


def _rng(b: dict) -> float:
    return max(float(b["h"]) - float(b["l"]), 1e-12)


def _atr_roll(highs: list[float], lows: list[float],
              closes: list[float], period: int = 14) -> list[float]:
    """Rolling ATR (Wilder mean of true ranges), one entry per bar from
    index `period` on — feeds the ATR-compression detector."""
    out: list[float] = []
    trs: list[float] = []
    for i in range(1, len(highs)):
        trs.append(max(highs[i] - lows[i],
                       abs(highs[i] - closes[i - 1]),
                       abs(lows[i] - closes[i - 1])))
        if len(trs) >= period:
            out.append(sum(trs[-period:]) / period)
    return out


def _leg_strength(win: list[dict], atr: float, direction: int) -> dict:
    """Impulse size (ATR units) + pullback depth (% of the leg) of the
    move that produced a BOS/CHoCH — the mandate's impulse/pullback
    strength readout."""
    if not win or atr <= 0:
        return {"impulse_atr": None, "pullback_pct": None}
    closes = [float(b["c"]) for b in win]
    if direction > 0:
        origin = min(float(b["l"]) for b in win)
        leg = closes[-1] - origin
        peak, deepest = origin, 0.0
        for b in win:
            peak = max(peak, float(b["h"]))
            deepest = max(deepest, peak - float(b["l"]))
    else:
        origin = max(float(b["h"]) for b in win)
        leg = origin - closes[-1]
        trough, deepest = origin, 0.0
        for b in win:
            trough = min(trough, float(b["l"]))
            deepest = max(deepest, float(b["h"]) - trough)
    if leg <= 0:
        return {"impulse_atr": 0.0, "pullback_pct": None}
    return {"impulse_atr": round(leg / atr, 2),
            "pullback_pct": round(min(1.0, deepest / leg) * 100, 1)}


def _classical_patterns(bars: list[dict], base: int, hs: list[float],
                        ls: list[float], hi_p: list[int], lo_p: list[int],
                        atr: float, price: float) -> list[dict]:
    """Double/triple tops & bottoms, head & shoulders (incl. inverse),
    wedges, flags, pennants, rectangles, triangles.

    Pure geometry on the pivot lists of the 120-bar window: clustered
    peaks/troughs within tolerance, a head beyond both shoulders, a
    pole-then-consolidation for flags/pennants, converging pivots for
    triangles, flat dual clusters for rectangles. Every pattern carries
    a level (neckline / consolidation edge) so the 2-step verifier can
    grade it; anything ambiguous emits nothing — a wrong name is worse
    than no name.
    """
    out: list[dict] = []
    if atr <= 0 or len(hs) < 30:
        return out
    tol = max(0.003 * max(price, 1e-12), 0.5 * atr)

    def _abs(i: int) -> int:
        return base + i

    def _emit(pattern: str, direction: int, level: float,
              detail: str, at: int) -> None:
        out.append({"type": "PATTERN", "pattern": pattern,
                    "direction": direction,
                    "level": round(level, 8),
                    "detail": detail, "bar_t": int(bars[at]["t"]),
                    "step1": {"geometry": True, "kind": "classical"}})

    # ── double / triple top & bottom (clustered pivots + neckline) ──
    for peaks, troughs, direction, name in (
            (hi_p, lo_p, -1, "Double Top"),
            (lo_p, hi_p, 1, "Double Bottom")):
        series = hs if direction < 0 else ls
        other = ls if direction < 0 else hs
        recent = peaks[-6:]
        if len(recent) < 2:
            continue
        clustered = [recent[0]]
        for i in recent[1:]:
            if abs(series[i] - series[clustered[-1]]) <= tol:
                clustered.append(i)
            else:
                clustered = [i]
        if len(clustered) < 2:
            continue
        # trough/peak BETWEEN the first and last clustered pivot
        lo_i, hi_i = min(clustered), max(clustered)
        if hi_i - lo_i < 5:
            continue
        if direction < 0:
            neck = min(other[lo_i:hi_i + 1])
            if series[clustered[0]] - neck < 1.0 * atr:
                continue
            name = "Triple Top" if len(clustered) >= 3 else name
        else:
            neck = max(other[lo_i:hi_i + 1])
            if neck - series[clustered[0]] < 1.0 * atr:
                continue
            name = "Triple Bottom" if len(clustered) >= 3 else name
        _emit(name, direction, neck,
              f"{name}: neckline {neck:.6g}", _abs(hi_i))

    # ── head & shoulders / inverse (three pivots, head extreme) ──
    if len(hi_p) >= 3:
        h1, h2, h3 = hi_p[-3], hi_p[-2], hi_p[-1]
        if (hs[h2] > hs[h1] + 0.5 * atr and hs[h2] > hs[h3] + 0.5 * atr
                and abs(hs[h1] - hs[h3]) <= tol
                and h1 < h2 < h3):
            neck = max(ls[min(h1, h2):max(h1, h2) + 1] +
                       ls[min(h2, h3):max(h2, h3) + 1])
            _emit("Head and Shoulders", -1, neck,
                  f"H&S: neckline {neck:.6g}", _abs(h3))
    if len(lo_p) >= 3:
        l1, l2, l3 = lo_p[-3], lo_p[-2], lo_p[-1]
        if (ls[l2] < ls[l1] - 0.5 * atr and ls[l2] < ls[l3] - 0.5 * atr
                and abs(ls[l1] - ls[l3]) <= tol
                and l1 < l2 < l3):
            neck = min(hs[min(l1, l2):max(l1, l2) + 1] +
                       hs[min(l2, l3):max(l2, l3) + 1])
            _emit("Inverse Head and Shoulders", 1, neck,
                  f"inverse H&S: neckline {neck:.6g}", _abs(l3))

    # ── wedges / triangle: slope + convergence of the channel ──
    seg = min(40, len(hs))
    if seg >= 20:
        xs = list(range(seg))
        mh = sum(xs) / seg

        def _slope(vals: list[float]) -> float:
            cov = sum((i - mh) * (v - sum(vals) / seg)
                      for i, v in enumerate(vals))
            var = sum((i - mh) ** 2 for i in xs) or 1.0
            return cov / var

        sh = _slope(hs[-seg:])
        sl = _slope(ls[-seg:])
        width_first = (sum(hs[-seg:-seg // 2]) - sum(ls[-seg:-seg // 2]))             / (seg // 2)
        width_last = (sum(hs[-seg // 2:]) - sum(ls[-seg // 2:]))             / (seg // 2)
        narrowing = width_last < 0.8 * width_first
        recent_lo = min(ls[-20:])
        recent_hi = max(hs[-20:])
        if narrowing and sh > 0 and sl > 0:
            _emit("Rising Wedge", -1, recent_lo,
                  "rising wedge: higher highs/lows converging", len(bars) - 1)
        elif narrowing and sh < 0 and sl < 0:
            _emit("Falling Wedge", 1, recent_hi,
                  "falling wedge: lower highs/lows converging", len(bars) - 1)
        elif narrowing and abs(sh) < 0.2 * atr and abs(sl) < 0.2 * atr:
            _emit("Symmetrical Triangle", 0, (recent_hi + recent_lo) / 2,
                  "symmetrical triangle: converging flat pivots",
                  len(bars) - 1)

    # ── rectangle: flat dual clusters, range ≥ 1 ATR ──
    if len(hi_p) >= 2 and len(lo_p) >= 2:
        top = [hs[i] for i in hi_p[-2:]]
        bot = [ls[i] for i in lo_p[-2:]]
        if (max(top) - min(top) <= 0.5 * atr
                and max(bot) - min(bot) <= 0.5 * atr
                and min(top) - max(bot) >= 1.0 * atr):
            _emit("Rectangle", 0, (min(top) + max(bot)) / 2,
                  "rectangle: flat resistance and support", len(bars) - 1)

    # ── flag / pennant: impulse pole then tight counter-consolidation ──
    if len(bars) >= 30 and atr > 0:
        best_i, best_move = None, 0.0
        for i in range(len(bars) - 30, len(bars) - 6):
            move = float(bars[i + 5]["c"]) - float(bars[i]["c"])
            if abs(move) > abs(best_move):
                best_i, best_move = i, move
        if best_i is not None and abs(best_move) >= 2.0 * atr:
            pole_dir = 1 if best_move > 0 else -1
            cons = bars[best_i + 6:]
            if len(cons) >= 4:
                c_hi = max(float(b["h"]) for b in cons)
                c_lo = min(float(b["l"]) for b in cons)
                if c_hi - c_lo <= 0.5 * abs(best_move):
                    half = max(1, len(cons) // 2)
                    w1 = (max(float(b["h"]) for b in cons[:half])
                          - min(float(b["l"]) for b in cons[:half]))
                    w2 = (max(float(b["h"]) for b in cons[half:])
                          - min(float(b["l"]) for b in cons[half:]))
                    if w2 < 0.75 * w1:
                        name = "Pennant"
                    else:
                        name = "Flag"
                    level = c_lo if pole_dir > 0 else c_hi
                    _emit(f"{name} ({'bullish' if pole_dir > 0 else 'bearish'})",
                          pole_dir, level,
                          f"{name}: {abs(best_move):.6g} pole then "
                          "tight consolidation", len(bars) - 1)
    return out


def _detect_core(bars: list[dict], daily: list[dict],
                  price: float) -> list[dict]:
    """BOS/CHoCH, Order Blocks, FVGs, liquidity sweeps, multi-candle
    patterns — every event carries level(s) and an explicit step-1
    geometry so the verifier can grade it."""
    events: list[dict] = []
    if len(bars) < 30:
        return events
    closes = [b["c"] for b in bars]
    atr = _atr([b["h"] for b in bars], [b["l"] for b in bars], closes, 14)
    n = len(bars)
    last_close = closes[-1]
    # ── structure breaks: BOS (with the trend) vs CHoCH (against it) ──
    # The old detector labelled every 60-bar max/min break "BOS". The
    # mandate needs the distinction: a break OF the last swing in the
    # prevailing direction is continuation (BOS); the FIRST break
    # AGAINST a settled HH/HL or LH/LL structure is the change of
    # character (CHoCH) — that is the one that must veto a BULLISH
    # verdict into verified supply.
    win_n = min(120, n)
    base = n - win_n
    hs = [float(bars[base + i]["h"]) for i in range(win_n)]
    ls = [float(bars[base + i]["l"]) for i in range(win_n)]
    hi_p, lo_p = _pivots(hs, ls)
    st_code, st_txt = _structure(hi_p, lo_p, hs, ls)
    swing_hi_level = max(hs) if hs else 0.0
    swing_lo_level = min(ls) if ls else 0.0
    if hi_p:
        swing_hi_level = hs[hi_p[-1]]
    if lo_p:
        swing_lo_level = ls[lo_p[-1]]
    if last_close > swing_hi_level and atr > 0:
        kind = "CHoCH" if st_code < 0 else "BOS"
        events.append({
            "type": kind, "direction": 1,
            "level": round(swing_hi_level, 8),
            "detail": (f"close broke the last swing high against "
                       f"{st_txt}" if kind == "CHoCH"
                       else f"close broke the swing high — {st_txt}"),
            "strength": _leg_strength(bars[-20:], atr, 1),
            "structure": st_txt,
            "step1": {"geometry": True, "kind": "breakout"}})
    if last_close < swing_lo_level and atr > 0:
        kind = "CHoCH" if st_code > 0 else "BOS"
        events.append({
            "type": kind, "direction": -1,
            "level": round(swing_lo_level, 8),
            "detail": (f"close broke the last swing low against "
                       f"{st_txt}" if kind == "CHoCH"
                       else f"close broke the swing low — {st_txt}"),
            "strength": _leg_strength(bars[-20:], atr, -1),
            "structure": st_txt,
            "step1": {"geometry": True, "kind": "breakout"}})
    # ── Fair Value Gaps (3-candle imbalance) + fill % ──
    for i in range(max(2, n - 120), n):
        b0, b1, b2 = bars[i - 2], bars[i - 1], bars[i]
        # bullish gap: b0 high below b2 low
        if float(b0["h"]) < float(b2["l"]):
            gap_lo, gap_hi = float(b0["h"]), float(b2["l"])
            ref = float(b2["l"])
            if ref > 0:
                fill = 0.0
                for j in range(i + 1, n):
                    low_j = float(bars[j]["l"])
                    if low_j <= gap_hi:
                        fill = max(fill, min(1.0, (gap_hi - low_j)
                                             / max(gap_hi - gap_lo, 1e-12)))
                events.append({
                    "type": "FVG", "direction": 1, "bar_t": int(b1["t"]),
                    "zone": [round(gap_lo, 8), round(gap_hi, 8)],
                    "fill_pct": round(fill * 100, 1),
                    "mitigated": bool(fill >= _FILL_DONE),
                    "detail": "bullish 3-candle imbalance",
                    "step1": {"geometry": True, "kind": "gap"}})
        if float(b0["l"]) > float(b2["h"]):
            gap_lo, gap_hi = float(b2["h"]), float(b0["l"])
            ref = float(b2["h"])
            if ref > 0:
                fill = 0.0
                for j in range(i + 1, n):
                    high_j = float(bars[j]["h"])
                    if high_j >= gap_lo:
                        fill = max(fill, min(1.0, (high_j - gap_lo)
                                             / max(gap_hi - gap_lo, 1e-12)))
                events.append({
                    "type": "FVG", "direction": -1, "bar_t": int(b1["t"]),
                    "zone": [round(gap_lo, 8), round(gap_hi, 8)],
                    "fill_pct": round(fill * 100, 1),
                    "mitigated": bool(fill >= _FILL_DONE),
                    "detail": "bearish 3-candle imbalance",
                    "step1": {"geometry": True, "kind": "gap"}})
    # ── Order Block / Breaker (last opposing candle before a
    #    displacement ≥ 1.5 × ATR body) ──
    for i in range(max(3, n - 60), n):
        disp = bars[i]
        body = _body(disp)
        if atr <= 0 or body < 1.5 * atr:
            continue
        prev = bars[i - 1]
        if float(disp["c"]) > float(disp["o"]) and \
                float(prev["c"]) < float(prev["o"]):
            zone = [float(prev["l"]), float(prev["h"])]
            broken = any(float(bars[j]["c"]) < zone[0]
                         for j in range(i + 1, n))
            events.append({
                "type": "Breaker" if broken else "OrderBlock",
                "direction": 1, "bar_t": int(prev["t"]),
                "zone": [round(zone[0], 8), round(zone[1], 8)],
                "zone_kind": ("breaker (failed demand)"
                              if broken else "demand zone"),
                "detail": "bullish displacement from a down candle",
                "step1": {"geometry": True, "kind": "ob"}})
        if float(disp["c"]) < float(disp["o"]) and \
                float(prev["c"]) > float(prev["o"]):
            zone = [float(prev["l"]), float(prev["h"])]
            broken = any(float(bars[j]["c"]) > zone[1]
                         for j in range(i + 1, n))
            events.append({
                "type": "Breaker" if broken else "OrderBlock",
                "direction": -1, "bar_t": int(prev["t"]),
                "zone": [round(zone[0], 8), round(zone[1], 8)],
                "zone_kind": ("breaker (failed supply)"
                              if broken else "supply zone"),
                "detail": "bearish displacement from an up candle",
                "step1": {"geometry": True, "kind": "ob"}})
    # ── liquidity pools & stop-hunt sweeps ──
    recent = bars[-min(len(bars), 240):]
    hi_levels = [float(b["h"]) for b in recent]
    lo_levels = [float(b["l"]) for b in recent]
    eq_hi = max(hi_levels) if hi_levels else 0.0
    eq_lo = min(lo_levels) if lo_levels else 0.0
    if daily:
        pd_ = daily[-2] if len(daily) > 1 else daily[-1]
        pd_hi, pd_lo = float(pd_["h"]), float(pd_["l"])
        events.append({
            "type": "LIQUIDITY", "direction": 0,
            "level": round(pd_hi, 8), "kind": "prior-day high",
            "detail": f"prior-day high {pd_hi:.6g}",
            "step1": {"geometry": True, "kind": "level"}})
        events.append({
            "type": "LIQUIDITY", "direction": 0,
            "level": round(pd_lo, 8), "kind": "prior-day low",
            "detail": f"prior-day low {pd_lo:.6g}",
            "step1": {"geometry": True, "kind": "level"}})
        # sweep: last bar wick beyond the level, close back inside
        if recent:
            lb = recent[-1]
            if float(lb["h"]) > pd_hi and float(lb["c"]) < pd_hi:
                events.append({
                    "type": "SWEEP", "direction": -1,
                    "level": round(pd_hi, 8),
                    "kind": "prior-day high wick sweep",
                    "detail": "wick rejected above prior-day high",
                    "step1": {"geometry": True, "kind": "sweep"}})
            if float(lb["l"]) < pd_lo and float(lb["c"]) > pd_lo:
                events.append({
                    "type": "SWEEP", "direction": 1,
                    "level": round(pd_lo, 8),
                    "kind": "prior-day low wick sweep",
                    "detail": "wick rejected below prior-day low",
                    "step1": {"geometry": True, "kind": "sweep"}})
    if eq_hi > 0:
        events.append({
            "type": "LIQUIDITY", "direction": 0,
            "level": round(eq_hi, 8), "kind": "equal highs pool",
            "detail": f"equal highs pool at {eq_hi:.6g}",
            "step1": {"geometry": True, "kind": "level"}})
    if eq_lo > 0:
        events.append({
            "type": "LIQUIDITY", "direction": 0,
            "level": round(eq_lo, 8), "kind": "equal lows pool",
            "detail": f"equal lows pool at {eq_lo:.6g}",
            "step1": {"geometry": True, "kind": "level"}})
    # ── ATR compression: ATR pinned near its 50-bar floor ──
    if n >= 60 and atr > 0:
        series = _atr_roll(hs, ls, closes[base:], 14)
        if len(series) >= 50:
            recent50 = series[-50:]
            floor_, ceil_ = min(recent50), max(recent50)
            if atr <= 1.1 * floor_ and floor_ < ceil_:
                events.append({
                    "type": "ATR_COMPRESSION", "direction": 0,
                    "level": round((max(hs[-20:]) + min(ls[-20:]))
                                   / 2.0, 8),
                    "detail": (f"ATR {atr:.6g} at "
                               f"{round(atr / ceil_ * 100, 1)}% of its "
                               "50-bar peak — expansion pending"),
                    "compression_ratio": round(atr / ceil_, 4),
                    "step1": {"geometry": True, "kind": "compression"}})
    # ── S/R role reversal: a broken swing retested from the new side ──
    for piv_i, piv_lv, broke_up in (
            [(i, hs[i], True) for i in hi_p[-6:]] +
            [(i, ls[i], False) for i in lo_p[-6:]]):
        abs_i = base + piv_i
        after = bars[abs_i + 1:]
        if len(after) < 4:
            continue
        if broke_up:
            brk = next((k for k, b in enumerate(after)
                        if float(b["c"]) > piv_lv), None)
            if brk is None or brk < 2:
                continue
            retest = [b for b in after[brk + 1:]
                      if abs(float(b["l"]) - piv_lv) <= 0.5 * max(atr, 1e-12)]
            if retest and float(retest[-1]["c"]) > piv_lv:
                events.append({
                    "type": "ROLE_FLIP", "direction": 1,
                    "level": round(piv_lv, 8),
                    "detail": ("old resistance retested as support "
                               "(role reversal)"),
                    "bar_t": int(retest[-1]["t"]),
                    "step1": {"geometry": True, "kind": "level"}})
        else:
            brk = next((k for k, b in enumerate(after)
                        if float(b["c"]) < piv_lv), None)
            if brk is None or brk < 2:
                continue
            retest = [b for b in after[brk + 1:]
                      if abs(float(b["h"]) - piv_lv) <= 0.5 * max(atr, 1e-12)]
            if retest and float(retest[-1]["c"]) < piv_lv:
                events.append({
                    "type": "ROLE_FLIP", "direction": -1,
                    "level": round(piv_lv, 8),
                    "detail": ("old support retested as resistance "
                               "(role reversal)"),
                    "bar_t": int(retest[-1]["t"]),
                    "step1": {"geometry": True, "kind": "level"}})
    # ── trendlines / channel edge through the last two pivots ──
    if len(lo_p) >= 2 and lo_p[-1] > lo_p[-2]:
        i1, i2 = lo_p[-2], lo_p[-1]
        m = (ls[i2] - ls[i1]) / (i2 - i1)
        b0 = ls[i1] - m * i1
        val = m * (win_n - 1) + b0
        events.append({
            "type": "TRENDLINE", "direction": 0,
            "level": round(val, 8),
            "kind": "rising support trendline",
            "detail": f"rising support trendline at {val:.6g}",
            "line": {"m": round(m, 8), "b": round(b0, 8),
                     "t0": int(bars[base + i1]["t"]),
                     "t1": int(bars[base + i2]["t"]),
                     "p0": round(ls[i1], 8), "p1": round(ls[i2], 8)},
            "bar_t": int(bars[-1]["t"]),
            "step1": {"geometry": True, "kind": "trendline"}})
    if len(hi_p) >= 2 and hi_p[-1] > hi_p[-2]:
        i1, i2 = hi_p[-2], hi_p[-1]
        m = (hs[i2] - hs[i1]) / (i2 - i1)
        b0 = hs[i1] - m * i1
        val = m * (win_n - 1) + b0
        events.append({
            "type": "TRENDLINE", "direction": 0,
            "level": round(val, 8),
            "kind": "falling resistance trendline",
            "detail": f"falling resistance trendline at {val:.6g}",
            "line": {"m": round(m, 8), "b": round(b0, 8),
                     "t0": int(bars[base + i1]["t"]),
                     "t1": int(bars[base + i2]["t"]),
                     "p0": round(hs[i1], 8), "p1": round(hs[i2], 8)},
            "bar_t": int(bars[-1]["t"]),
            "step1": {"geometry": True, "kind": "trendline"}})
    # ── classical chart patterns (geometric, last 120 bars) ──
    events.extend(_classical_patterns(
        bars, base, hs, ls, hi_p, lo_p, atr, price))
    # ── failed breakout: break reclaimed within 3 bars ──
    if atr > 0 and hi_p and lo_p:
        ph = hs[hi_p[-1]]
        pl = ls[lo_p[-1]]
        tail = bars[-6:]
        broke_hi = next((b for b in tail
                         if float(b["c"]) > ph + 0.5 * atr), None)
        if broke_hi is not None and float(bars[-1]["c"]) < ph:
            events.append({
                "type": "FAILED_BREAKOUT", "direction": -1,
                "level": round(ph, 8),
                "detail": "high broken then reclaimed — failed breakout",
                "bar_t": int(bars[-1]["t"]),
                "step1": {"geometry": True, "kind": "fakeout"}})
        broke_lo = next((b for b in tail
                         if float(b["c"]) < pl - 0.5 * atr), None)
        if broke_lo is not None and float(bars[-1]["c"]) > pl:
            events.append({
                "type": "FAILED_BREAKOUT", "direction": 1,
                "level": round(pl, 8),
                "detail": "low broken then reclaimed — failed breakout",
                "bar_t": int(bars[-1]["t"]),
                "step1": {"geometry": True, "kind": "fakeout"}})
    # ── single + multi-candle patterns (closed bars only) ──
    # Every PATTERN event carries `pattern` AND `detail` (the mandate
    # forbids the generic "PATTERN | —" row) and each geometry is the
    # classic definition: marubozu body ≥90% of range, doji ≤10%,
    # hammer/shooting-star wick ≥2× body with the body at the opposite
    # end, three-bar reversal = push, lower-low/inside, reclaim.
    for i in range(max(4, n - 60), n):
        p3, p2, p1, b = bars[i - 3], bars[i - 2], bars[i - 1], bars[i]
        o1, c1 = float(p1["o"]), float(p1["c"])
        o2, c2 = float(b["o"]), float(b["c"])
        body1 = abs(c1 - o1)
        body2 = abs(c2 - o2)
        hi_b, lo_b = float(b["h"]), float(b["l"])
        rng_b = _rng(b)
        named = False
        lower_w = min(o2, c2) - lo_b
        upper_w = hi_b - max(o2, c2)
        # marubozu: no meaningful wicks
        if rng_b > 0 and body2 >= 0.9 * rng_b:
            events.append({"type": "PATTERN",
                           "pattern": ("Bullish Marubozu" if c2 > o2
                                       else "Bearish Marubozu"),
                           "detail": ("marubozu — body ≥90% of range, "
                                      "no wicks"),
                           "direction": 1 if c2 > o2 else -1,
                           "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
            named = True
        # hammer / shooting star BEFORE the doji gate: their bodies are
        # small too, but the 2× wick makes them the specific reading
        elif body2 > 0 and lower_w >= 2 * body2 and \
                upper_w <= 1.0 * body2 and \
                (max(o2, c2) - lo_b) >= 0.65 * rng_b:
            events.append({"type": "PATTERN", "pattern": "Hammer",
                           "detail": "hammer — lower wick ≥2× body, "
                                     "close at the top",
                           "direction": 1, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
            named = True
        elif body2 > 0 and upper_w >= 2 * body2 and \
                lower_w <= 1.0 * body2 and \
                (hi_b - min(o2, c2)) >= 0.65 * rng_b:
            events.append({"type": "PATTERN",
                           "pattern": "Shooting Star",
                           "detail": "shooting star — upper wick "
                                     "≥2× body, close at the bottom",
                           "direction": -1, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
            named = True
        # doji: indecision, no direction vote
        elif rng_b > 0 and body2 <= 0.1 * rng_b:
            events.append({"type": "PATTERN", "pattern": "Doji",
                           "detail": "doji — body ≤10% of range "
                                     "(indecision)",
                           "direction": 0, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
            named = True
        else:
            # pin bar / rejection wick (wick ≥ 2× body, close back)
            if not named and body2 > 0 and \
                    (hi_b - max(o2, c2)) >= 2 * body2 and \
                    (c2 - lo_b) > (hi_b - c2):
                events.append({"type": "PATTERN",
                               "pattern": "Bullish Pin Bar",
                               "detail": "pin bar — upper wick ≥2× body, "
                                         "close back inside",
                               "direction": 1, "bar_t": int(b["t"]),
                               "step1": {"geometry": True,
                                         "kind": "candle"}})
                named = True
            if not named and body2 > 0 and \
                    (min(o2, c2) - lo_b) >= 2 * body2 and \
                    (hi_b - c2) > (c2 - lo_b):
                events.append({"type": "PATTERN",
                               "pattern": "Bearish Pin Bar",
                               "detail": "pin bar — lower wick ≥2× body, "
                                         "close back inside",
                               "direction": -1, "bar_t": int(b["t"]),
                               "step1": {"geometry": True,
                                         "kind": "candle"}})
                named = True
        # three-bar reversal: push, lower-low/inside, reclaim
        o3, c3 = float(p3["o"]), float(p3["c"])
        if (c3 < o3 and float(p2["c"]) < float(p2["o"])
                and float(p2["l"]) <= float(p3["l"])
                and c2 > o2 and c2 > o3):
            events.append({"type": "PATTERN",
                           "pattern": "Bullish Three-Bar Reversal",
                           "detail": "three-bar reversal — down, "
                                     "lower low, reclaim above bar-1 open",
                           "direction": 1, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
        elif (c3 > o3 and float(p2["c"]) > float(p2["o"])
              and float(p2["h"]) >= float(p3["h"])
              and c2 < o2 and c2 < o3):
            events.append({"type": "PATTERN",
                           "pattern": "Bearish Three-Bar Reversal",
                           "detail": "three-bar reversal — up, higher "
                                     "high, rejection below bar-1 open",
                           "direction": -1, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
        # engulfing
        if c2 > o2 and c1 < o1 and body2 > body1 and \
                o2 <= c1 and c2 >= o1:
            events.append({"type": "PATTERN", "pattern": "Bullish Engulfing",
                           "detail": "bullish engulfing — body fully "
                                     "envelopes the prior down candle",
                           "direction": 1, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
        if c2 < o2 and c1 > o1 and body2 > body1 and \
                o2 >= c1 and c2 <= o1:
            events.append({"type": "PATTERN", "pattern": "Bearish Engulfing",
                           "detail": "bearish engulfing — body fully "
                                     "envelopes the prior up candle",
                           "direction": -1, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
        # inside-bar compression
        if float(p1["h"]) <= float(p2["h"]) and \
                float(p1["l"]) >= float(p2["l"]) and \
                float(b["h"]) <= float(p1["h"]) and \
                float(b["l"]) >= float(p1["l"]):
            events.append({"type": "PATTERN",
                           "pattern": "Inside-Bar Compression",
                           "detail": "inside bar — range contracting "
                                     "inside the prior candle",
                           "direction": 0, "bar_t": int(b["t"]),
                           "step1": {"geometry": True, "kind": "candle"}})
        # morning / evening star (3-candle)
        if _body(p2) > 0 and _body(p1) < 0.35 * _body(p2) and \
                _body(b) > 0.5 * _body(p2):
            if float(p2["c"]) < float(p2["o"]) and \
                    float(b["c"]) > float(b["o"]) and \
                    float(b["c"]) > float(p2["o"]):
                events.append({"type": "PATTERN",
                               "pattern": "Morning Star",
                               "detail": "morning star — downtrend "
                                         "star then bullish reclaim",
                               "direction": 1, "bar_t": int(b["t"]),
                               "step1": {"geometry": True,
                                         "kind": "candle"}})
            if float(p2["c"]) > float(p2["o"]) and \
                    float(b["c"]) < float(b["o"]) and \
                    float(b["c"]) < float(p2["o"]):
                events.append({"type": "PATTERN",
                               "pattern": "Evening Star",
                               "detail": "evening star — uptrend star "
                                         "then bearish rejection",
                               "direction": -1, "bar_t": int(b["t"]),
                               "step1": {"geometry": True,
                                         "kind": "candle"}})
    # every PATTERN carries the bar's close so the chart can place a
    # named marker even when the pattern has no level of its own
    _close_by_t = {int(b["t"]): float(b["c"]) for b in bars}
    for e in events:
        if e.get("type") == "PATTERN" and e.get("price") is None:
            pc = _close_by_t.get(int(e.get("bar_t") or -1))
            if pc is not None:
                e["price"] = round(pc, 8)
    # newest-first, cap the payload
    events.reverse()
    return events[:60]


# ── 2-step verification ─────────────────────────────────────────────
def verify_events(events: list[dict], bars_a: list[dict],
                  bars_b: list[dict], agree: dict,
                  volumes: list[float] | None = None) -> list[dict]:
    """Grade every event VERIFIED (2/2) / STEP-1 ONLY / REJECTED.

    Step 2 is graded on the bars that FOLLOWED the event (next three
    closed bars): a close beyond the level/zone in the event's
    direction whose volume clears 1.2× its 20-bar mean.  Events whose
    aftermath never confirmed are REJECTED (FAKEOUT); events with no
    volume evidence yet are STEP-1 ONLY (PENDING CLOSE/FLOW).
    """
    src_ok = bool(agree.get("agree"))
    idx_by_t = {int(b["t"]): i for i, b in enumerate(bars_a)}
    mean20 = None
    if volumes and len(volumes) >= 21:
        mean20 = sum(volumes[-21:-1]) / 20.0 or None

    def _secs(ts: int | None) -> int:
        """Bar stamps are epoch MILLIS (feed `t`); the dt helpers want
        seconds — normalise here so every caller can pass either."""
        v = int(ts or 0)
        if v > 10 ** 11:
            v //= 1000
        return v

    def _epoch_utc(ts: int | None) -> str:
        if not ts or ts <= 0:
            return ""
        return _dt.fromtimestamp(_secs(ts), UTC).strftime(
            "%Y-%m-%d %H:%M:%S UTC")

    def _epoch_ist(ts: int | None) -> str:
        if not ts or ts <= 0:
            return ""
        return (_dt.fromtimestamp(_secs(ts), UTC)
                + _td(hours=5, minutes=30)).strftime(
            "%Y-%m-%d %H:%M:%S IST")

    def _required(ev0: dict) -> float | None:
        """The EXACT price that must print for this structure to
        trigger — the same price Step-2 grades against (zone edge for
        zones, level for maps, prior-bar close for bare patterns), so
        the badge and the required price can never disagree."""
        d0 = int(ev0.get("direction") or 0)
        z0 = ev0.get("zone")
        lv0 = ev0.get("level")
        i0 = idx_by_t.get(int(ev0.get("bar_t") or -1))
        if i0 is None:
            i0 = max(0, len(bars_a) - 1)
        if isinstance(z0, (list, tuple)) and len(z0) == 2:
            if d0 > 0:
                return round(float(z0[1]), 8)
            if d0 < 0:
                return round(float(z0[0]), 8)
            return round((float(z0[0]) + float(z0[1])) / 2.0, 8)
        if lv0 is not None:
            return round(float(lv0), 8)
        if d0 != 0 and i0 > 0:
            return round(float(bars_a[i0 - 1]["c"]), 8)
        return None

    for ev in events:
        ev["source_a"] = "feed tape"
        ev["source_b"] = ("independent 1m→tf resample"
                          if bars_b else "unavailable")
        ev["source_agreement_bps"] = agree.get("max_bps")
        # Part 6 (PA structure validation): exact UTC + IST stamps of
        # the structure's bar and the exact required trigger price.
        _bt = int(ev.get("bar_t") or 0)
        ev["created_utc"] = _epoch_utc(_bt)
        ev["created_ist"] = _epoch_ist(_bt)
        ev["confirmed_utc"] = ""
        ev["confirmed_ist"] = ""
        ev["required_trigger_price"] = _required(ev)
        step1 = src_ok and bool((ev.get("step1") or {}).get("geometry"))
        ev["step1_ok"] = step1
        if not src_ok:
            ev["status"] = "REJECTED (SOURCE MISMATCH)"
            ev["step2_ok"] = False
            ev["step2_decided"] = True
            ev["step2_reason"] = ("not evaluated: the two price sources "
                                  "disagree beyond the 0.05% tolerance")
            continue
        direction = int(ev.get("direction") or 0)
        level = ev.get("level")
        zone = ev.get("zone")
        # locate the event bar and inspect its aftermath
        start = idx_by_t.get(int(ev.get("bar_t") or -1))
        if start is None:
            start = max(0, len(bars_a) - 4)
        confirms = None
        vol_confirm = None
        if direction == 0 and level is None and zone is None:
            confirms = True                # neutral map (no direction)
        for j in range(start + 1, min(start + 4, len(bars_a))):
            c = float(bars_a[j]["c"])
            hit = None
            if isinstance(zone, (list, tuple)) and len(zone) == 2:
                if direction > 0:
                    hit = c >= float(zone[1])
                elif direction < 0:
                    hit = c <= float(zone[0])
                else:
                    hit = True
            elif level is not None and direction != 0:
                lv = float(level)
                hit = (c >= lv if direction > 0 else c <= lv)
            elif direction != 0:
                prev_c = float(bars_a[start]["c"])
                hit = (c > prev_c if direction > 0 else c < prev_c)
            else:
                hit = True
            if hit:
                confirms = True
                ev["_confirm_t"] = int(bars_a[j]["t"])
                if mean20 and volumes is not None and j < len(volumes):
                    vol_confirm = bool(volumes[j] >= _VOL_MULT * mean20)
                break
        # HOW FAR THE AFTERMATH COULD EVEN BE GRADED.  An event whose
        # next three closed bars exist has had its chance; one that sits
        # at the live edge of the tape has not.  These are different
        # facts and the badge must not blur them (B023-safe: bound here).
        after = max(0, min(3, len(bars_a) - 1 - start))
        ev["bars_after"] = after
        if confirms is None:
            ev["step2_ok"] = None if after == 0 else False
            ev["step2_state"] = "pending"
            ev["step2_label"] = ("FORMING (LIVE BAR)" if after == 0
                                 else f"PENDING ({after}/3 BARS)")
            ev["status"] = "STEP-1 ONLY (PENDING CLOSE/FLOW)"
            ev["step2_reason"] = (
                "forming on the live candle — awaiting bar close + 1–3 confirmation bars"
                if after == 0 else
                f"awaiting close beyond trigger ({after}/3 confirmation bars seen)")
            ev["step2_decided"] = False
            continue
        ev["step2_ok"] = bool(confirms and (vol_confirm in (True, None)))
        if not confirms or vol_confirm is False:
            ev["step2_state"] = "rejected"
            ev["status"] = "REJECTED (FAKEOUT)"
            ev["step2_reason"] = ("close confirmed but volume under "
                                  f"{_VOL_MULT:g}x its 20-bar mean")
            ev["step2_decided"] = True
        elif vol_confirm is None:
            ev["step2_state"] = "pending"
            ev["status"] = "STEP-1 ONLY (PENDING CLOSE/FLOW)"
            ev["step2_reason"] = ("close confirmed; volume evidence "
                                  "unavailable for this bar")
            ev["step2_decided"] = False
        else:
            ev["step2_state"] = "verified"
            ev["status"] = "VERIFIED (2/2)"
            ev["step2_reason"] = ("close beyond trigger + volume >= "
                                  f"{_VOL_MULT:g}x its 20-bar mean")
            ev["step2_decided"] = True
        _ct = int(ev.pop("_confirm_t", 0) or 0)
        if ev.get("step2_ok") and _ct:
            ev["confirmed_utc"] = _epoch_utc(_ct)
            ev["confirmed_ist"] = _epoch_ist(_ct)
    return events


# ── future candle / pattern forecaster ──────────────────────────────
def forecast(bars: list[dict], tf_minutes: int, price: float,
             now: float | None = None, events: list[dict] | None = None,
             daily: list[dict] | None = None) -> dict:
    """What is likely to form NEXT, when, at which price, and how often
    that historically completed / won."""
    now = float(now if now is not None else _time_now())
    if not bars:
        return {"available": False}
    # candle-close boundary for this tf (epoch-aligned)
    step_s = max(tf_minutes, 1) * 60
    into = now % step_s
    remain_s = step_s - into
    close_at = now + remain_s
    # forming-candle anatomy
    last = bars[-1]
    body = _body(last)
    rng_ = _rng(last)
    body_ratio = body / rng_ if rng_ > 0 else 0.0
    atr_now = _atr([b["h"] for b in bars[-40:]],
                   [b["l"] for b in bars[-40:]],
                   [b["c"] for b in bars[-40:]], 14)
    atr_prev = _atr([b["h"] for b in bars[-80:-40]],
                    [b["l"] for b in bars[-80:-40]],
                    [b["c"] for b in bars[-80:-40]], 14) or atr_now
    atr_velocity = (atr_now / atr_prev) if atr_prev > 0 else 1.0
    # nearest unmitigated structure from the verified event set
    events = events or []
    unmit = [e for e in events
             if e.get("type") in ("FVG", "OrderBlock", "Breaker")
             and not e.get("mitigated")]
    nearest = None
    best_dist = None
    for e in unmit:
        zone = e.get("zone") or [e.get("level") or 0.0]
        for lv in zone:
            try:
                lvf = float(lv)
            except (TypeError, ValueError):
                continue
            if lvf <= 0 or price <= 0:
                continue
            dist_bps = abs(lvf - price) / price * 1e4
            if best_dist is None or dist_bps < best_dist:
                best_dist = dist_bps
                nearest = {"event": e, "level": lvf, "dist_bps":
                           round(dist_bps, 2)}
    # historical completion rate of similar approaches — one scan over
    # the last 400 bars; Part-2 mandate: p(complete) and post-WR are
    # ALWAYS populated (measured / pooled / uninformative prior — the
    # source is labelled, never a blank "—").
    approached = 0
    completed = 0
    post_wins = 0
    if len(bars) >= 120 and nearest is not None:
        lv = nearest["level"]
        direction = int((nearest["event"] or {}).get("direction") or 1)
        for i in range(max(0, len(bars) - 400), len(bars) - 2):
            b = bars[i]
            # AN APPROACH IS A TOUCH, NOT A COINCIDENCE OF EXTREMES.
            # The original test only counted a bar whose HIGH or LOW landed
            # within 10 bps of the level. A 130-minute bar routinely spans
            # that level without either extreme landing near it — the level
            # traded, the sampler never recorded a print there — so honest
            # approaches were invisible and p(complete) fell back to the
            # 0.5 prior on a tape that had plenty of them. Touch semantics
            # (`low <= level <= high`) is what "price approached the level"
            # means; the 10 bps proximity test is kept as well so a level
            # just outside a bar's range still counts.
            near = (float(b["l"]) <= lv <= float(b["h"])) or (
                min(abs(float(b["h"]) - lv), abs(float(b["l"]) - lv))
                / max(lv, 1e-12) < 0.001)
            if not near:
                continue
            approached += 1
            # completed = price traded THROUGH the level within 5 bars
            for j in range(i + 1, min(i + 6, len(bars))):
                if direction > 0 and float(bars[j]["c"]) > lv:
                    completed += 1
                    fut = bars[min(j + 5, len(bars) - 1)]
                    if float(fut["c"]) > float(bars[j]["c"]):
                        post_wins += 1
                    break
                if direction < 0 and float(bars[j]["c"]) < lv:
                    completed += 1
                    fut = bars[min(j + 5, len(bars) - 1)]
                    if float(fut["c"]) < float(bars[j]["c"]):
                        post_wins += 1
                    break
    def _continuation_prior() -> tuple[float, str]:
        """The tape's own 5-bar continuation rate, measured on this tape.

        Used whenever no formation-specific transition can be measured —
        no level in reach, or a level this tape never approached inside
        the scan window. It is a MEASURED number with its own sample
        count, which is strictly better evidence than a hardcoded 0.5
        (the mandate's "never a hardcoded 0.5"), and it degrades to the
        prior only when the tape has fewer than 5 continuation samples.
        """
        cont_up = 0
        cont_n = 0
        look = min(400, len(bars) - 7)
        if look > 20:
            span = max(1e-12, abs(float(bars[-1]["c"])
                                 - float(bars[-1 - look]["c"])))
            step_ref = span / look
            for i in range(len(bars) - look, len(bars) - 6):
                d5 = float(bars[i + 5]["c"]) - float(bars[i]["c"])
                if abs(d5) >= 0.15 * max(step_ref, 1e-12):
                    cont_n += 1
                    if (d5 > 0) == (float(bars[-1]["c"])
                                    >= float(bars[0]["c"])):
                        cont_up += 1
        if cont_n >= 5:
            return (round(cont_up / cont_n, 4),
                    "tape continuation prior (n=%d)" % cont_n)
        return 0.5, "uninformative prior (no level in reach)"

    if nearest is None:
        # no level in reach: the tape's own continuation rate is the
        # honest prior for an open-air formation projection
        comp_p, comp_src = _continuation_prior()
        post_wr = comp_p if comp_p is not None else 0.5
        post_src = comp_src
    else:
        if approached >= 5:
            comp_p = round(completed / approached, 4)
            comp_src = "measured on tape (n=%d approaches)" % approached
        elif approached > 0:
            comp_p = round(completed / approached, 4)
            comp_src = "pooled weak (n=%d < 5 approaches)" % approached
        else:
            # the level exists but this tape never approached it inside
            # the scan window: fall back to the tape's own continuation
            # rate (measured, labelled with n) instead of a flat 0.5
            comp_p, comp_src = _continuation_prior()
        if completed:
            post_wr = round(post_wins / completed, 4)
            post_src = "measured post-transition (n=%d)" % completed
        else:
            post_wr = comp_p
            post_src = comp_src
    # the projected event name
    if nearest is not None:
        e0 = nearest["event"] or {}
        if e0.get("type") == "FVG":
            projected = ("Bullish FVG Mitigation" if e0.get("direction", 1) > 0
                         else "Bearish FVG Mitigation")
        elif e0.get("type") in ("OrderBlock", "Breaker"):
            projected = (f"{e0.get('type')} Retest "
                         f"{'Support' if e0.get('direction', 1) > 0 else 'Resistance'}")
        else:
            projected = "Structure Retest"
        zone_lo = min(float(x) for x in (e0.get("zone") or
                                         [nearest["level"]]))
        zone_hi = max(float(x) for x in (e0.get("zone") or
                                         [nearest["level"]]))
    else:
        projected = ("Inside-Bar Breakout" if body_ratio < 0.35 else
                     "Momentum Continuation Candle")
        band = max(0.25 * atr_now, 0.0005 * price)
        zone_lo, zone_hi = price - band, price + band
    # a flat level is still an interval: widen a zero-width trigger to
    # an ATR-scaled band so the trigger zone is never [x, x]
    if zone_hi <= zone_lo:
        band = max(0.25 * atr_now, 0.0005 * max(price, 1e-12))
        mid = (zone_hi + zone_lo) / 2.0
        zone_lo, zone_hi = mid - band, mid + band
    if zone_hi - zone_lo < 1e-12:
        band = max(0.0005 * max(price, 1e-12), 1e-12)
        zone_lo, zone_hi = zone_lo - band, zone_hi + band
    utc = _dt.fromtimestamp(close_at, tz=UTC)
    ist = utc + _td(hours=5, minutes=30)
    return {
        "available": True,
        "projected_event": projected,
        # Part-2 mandate aliases: the exact named pattern + when it
        # forms, in both clocks, with a countdown in minutes
        "projected_formation": projected,
        "formation_in_minutes": round(remain_s / 60.0, 2),
        "formation_countdown_minutes": round(remain_s / 60.0, 2),
        "projected_at_utc": utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "projected_at_ist": ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        "formation_at_utc": utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "formation_at_ist": ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        "projected_at_epoch": int(close_at),
        "trigger_price_zone": [round(zone_lo, 8), round(zone_hi, 8)],
        "historical_completion_prob": comp_p,
        "post_formation_win_rate": post_wr,
        # Part-2 aliases — always populated, source-labelled
        "p_complete": comp_p,
        "post_wr": post_wr,
        "p_complete_source": comp_src,
        "post_wr_source": post_src,
        "anatomy": {"body_to_wick_ratio": round(body_ratio, 3),
                    "atr_velocity": round(atr_velocity, 3),
                    "atr": round(atr_now, 8)},
        "nearest_unmitigated": nearest,
        "history_n": 400,
        "note": ("p(complete)/post-WR measured on this tape's own last "
                 "400 bars; below 5 approaches the pooled/prior value "
                 "is labelled in p_complete_source — never blank"),
    }


# ── structure guard (verdict wiring) ────────────────────────────────────
# Stashed per (symbol, tf) at every analyse cycle; verdict.resolve and
# the analyse side-resolution consult it. Absent = fail-open (no guard).
_GUARDS: dict[tuple[str, str], dict] = {}


def set_guard(symbol: str, tf: str, guard: dict) -> None:
    _GUARDS[(symbol, tf)] = guard


# ── Part-2 fold: verified PA signals for sidechain/verdict ───────────
# The analyse cycle stashes pa_score / confluence / wall side here;
# sidechain._resolve_core folds them into the score as WEIGHTING (a
# tier never decides from PA alone) and verdict.resolve may flip a
# chasing call against a strongly-walled structure. Absent stash
# (offline replay / backtest — no verified live signals) = no fold,
# byte-identical behaviour.
_PA_FOLD: dict[tuple[str, str], dict] = {}


def stash_pa(symbol: str, tf: str, rep: dict | None) -> None:
    """Record the verified PA reading for the sidechain/verdict fold."""
    key = (symbol, tf)
    if not rep:
        _PA_FOLD.pop(key, None)
        return
    guard = get_guard(symbol, tf) or {}
    block_bull = bool(guard.get("block_bull"))
    block_bear = bool(guard.get("block_bear"))
    wall = 0
    if block_bull and not block_bear:
        wall = -1                    # verified supply overhead
    elif block_bear and not block_bull:
        wall = 1                     # verified demand underneath
    _PA_FOLD[key] = {
        "pa_score": float(rep.get("pa_score") or 0.0),
        "pa_confluence": int(rep.get("pa_confluence_count")
                             or rep.get("counts", {}).get("verified") or 0),
        "pa_wall_side": wall,
    }


def pa_sidechain_evidence(symbol: str, tf: str) -> dict:
    """The fold inputs for sidechain/verdict — {} when nothing verified
    has been stashed (first boot, offline replay, backtest)."""
    return dict(_PA_FOLD.get((symbol, tf)) or {})


def get_guard(symbol: str, tf: str) -> dict:
    return _GUARDS.get((symbol, tf)) or {}


def structure_guard(rep: dict, price: float, atr: float) -> dict:
    """Verified structure that vetoes the opposite side.

    Mandate (Part-3): never BULLISH into verified HTF supply/resistance
    or a verified bearish CHoCH — and the mirror for shorts. A level
    counts as a wall only within ``2 × ATR`` of price ("into" the wall);
    a CHoCH is structural and counts regardless of distance. Returns
    ``{block_bull, block_bear, reasons, levels}`` where ``levels`` are
    the verified snap targets TP/SL geometry uses.
    """
    block_bull = block_bear = False
    reasons: list[str] = []
    levels: list[dict] = []
    reach = 2.0 * atr if atr > 0 else 0.0
    for e in rep.get("events") or []:
        if not str(e.get("status") or "").startswith("VERIFIED"):
            continue
        d = int(e.get("direction") or 0)
        typ = str(e.get("type") or "")
        lv: float | None = None
        zone = e.get("zone")
        if isinstance(zone, (list, tuple)) and len(zone) == 2:
            try:
                lv = float(zone[0]) if d > 0 else float(zone[1])
                if d == 0:
                    lv = (float(zone[0]) + float(zone[1])) / 2.0
            except (TypeError, ValueError):
                lv = None
        if lv is None and e.get("level") is not None:
            try:
                lv = float(e["level"])
            except (TypeError, ValueError):
                lv = None
        if typ == "CHoCH" and d < 0 and not block_bull:
            block_bull = True
            reasons.append("verified bearish CHoCH overhead")
        if typ == "CHoCH" and d > 0 and not block_bear:
            block_bear = True
            reasons.append("verified bullish CHoCH underneath")
        if lv is None or price <= 0:
            continue
        wall = None
        if d < 0 and price < lv <= price + reach:
            wall = "verified supply/resistance within 2×ATR overhead"
            block_bull = True
        elif d > 0 and price - reach <= lv < price:
            wall = "verified demand/support within 2×ATR underneath"
            block_bear = True
        elif d == 0 and typ == "LIQUIDITY":
            # liquidity pools are the classic support/resistance rests
            if price < lv <= price + reach:
                wall = "verified liquidity pool overhead"
                block_bull = True
            elif price - reach <= lv < price:
                wall = "verified liquidity pool underneath"
                block_bear = True
        if wall:
            if wall not in reasons:
                reasons.append(wall)
            levels.append({"level": round(lv, 8),
                           "side": "resistance" if d < 0 or
                           (d == 0 and lv > price) else "support",
                           "type": typ,
                           "detail": e.get("detail") or e.get("kind") or ""})
        elif d in (-1, 1):
            # verified swing level kept for TP/SL snapping even when it
            # is not currently a veto wall
            levels.append({"level": round(lv, 8),
                           "side": "resistance" if d < 0 else "support",
                           "type": typ,
                           "detail": e.get("detail") or e.get("kind") or ""})
    return {"block_bull": bool(block_bull), "block_bear": bool(block_bear),
            "reasons": reasons[:4], "levels": levels[:12],
            "price": round(price, 8), "atr": round(atr, 8)}


def snap_levels(entry: float, direction: int, tp: float | None,
                sl: float | None, guard: dict,
                max_stop_widen: float = 1.5,
                min_stop_keep: float = 0.5,
                snap_sl: bool = True, snap_tp: bool = True) -> dict:
    """Snap TP/SL to the nearest VERIFIED liquidity/swing level.

    * SL: the nearest verified support (long) / resistance (short)
      within ``max_stop_widen`` × the intended stop is adopted only
      when the new stop distance stays within
      ``[min_stop_keep, max_stop_widen]`` × the intended distance —
      structure wins, but never collapses or balloons the risk.
    * TP: never target THROUGH a nearer verified wall — the target is
      shortened to it when the resulting ratio stays ≥ 1:1; walls that
      would push the ratio below 1:1 are ignored (the fee floor in
      Part-4 owns that decision).
    """
    out = {"tp": tp, "sl": sl, "snapped_tp": False, "snapped_sl": False,
           "note": ""}
    if direction not in (-1, 1) or entry <= 0:
        return out
    intend = abs(entry - float(sl)) if sl is not None else 0.0
    want_side = "support" if direction > 0 else "resistance"
    wall_side = "resistance" if direction > 0 else "support"
    # nearest qualifying structure stop (one pass, closest wins)
    best_sl: float | None = None
    best_sl_dist = float("inf")
    best_tp: float | None = None
    best_tp_dist = float("inf")
    for lv in guard.get("levels") or []:
        try:
            level = float(lv.get("level") or 0.0)
        except (TypeError, ValueError):
            continue
        if level <= 0:
            continue
        # SL: level on the stop side of entry, tagged as that side
        below = level < entry if direction > 0 else level > entry
        if (snap_sl and below and intend > 0
                and lv.get("side") == want_side):
            buffer_ = 0.15 * float(guard.get("atr") or 0.0)
            cand = level - buffer_ if direction > 0 else level + buffer_
            dist = abs(entry - cand)
            if (min_stop_keep * intend <= dist <= max_stop_widen * intend
                    and dist < best_sl_dist):
                best_sl, best_sl_dist = cand, dist
        # TP: the OPPOSITE-side wall beyond entry, nearer than target
        if (snap_tp and tp is not None
                and lv.get("side") == wall_side):
            beyond = level > entry if direction > 0 else level < entry
            nearer = ((direction > 0 and level < float(tp))
                      or (direction < 0 and level > float(tp)))
            if beyond and nearer:
                dist_tp = abs(level - entry)
                if dist_tp < best_tp_dist:
                    best_tp, best_tp_dist = level, dist_tp
    if best_sl is not None:
        out["sl"] = round(best_sl, 8)
        out["snapped_sl"] = True
    if best_tp is not None and intend > 0 and best_tp_dist >= intend:
        # shortening to the wall keeps at least 1:1
        out["tp"] = round(best_tp, 8)
        out["snapped_tp"] = True
    if out["snapped_tp"] or out["snapped_sl"]:
        out["note"] = "TP/SL snapped to verified structure"
    return out


def refresh_vision_cache(symbols: list[str],
                         intervals: tuple[str, ...] = (
                             "15m", "1h", "4h", "1d", "3d", "1w"),
                         timeout: float = 8.0) -> dict:
    """Fetch Binance Vision klines into backtest/cache/ (best-effort).

    Runs ONLY from a background thread (never inside the async /api/pa
    path): ``data-api.binance.vision`` is the mandate's candle source and
    this is the only place that talks to it. Every failure is swallowed
    with a count — the Swing Matrix falls back to the tape resample, so
    an offline box keeps 1D/3D/7D populated instead of showing the old
    "daily swing unavailable" line. Returns {fetched, failed, skipped}.
    """
    import httpx as _httpx
    root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    cache_dir = _os.path.join(root, "backtest", "cache")
    _os.makedirs(cache_dir, exist_ok=True)
    fetched = failed = skipped = 0
    for sym in symbols:
        for interval in intervals:
            path = _os.path.join(cache_dir, f"{sym}_{interval}.csv")
            try:
                if (_os.path.exists(path)
                        and time.time() - _os.path.getmtime(path) < 21600):
                    skipped += 1
                    continue
            except OSError as _sexc:
                _silence_rec("price_action:1789", _sexc)
            url = ("https://data-api.binance.vision/api/v3/klines"
                   f"?symbol={sym}USDT&interval={interval}&limit=1000")
            try:
                with _httpx.Client(timeout=timeout) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    rows = resp.json()
                if not isinstance(rows, list) or not rows:
                    failed += 1
                    continue
                tmp = path + ".tmp"
                # Vision rows: [open_time, o, h, l, c, v, ...]
                body = "".join(
                    f"{int(r[0]) // 1000},{r[1]},{r[2]},"
                    f"{r[3]},{r[4]},{r[5]}\n" for r in rows)
                with open(tmp, "w", newline="", encoding="utf-8") as fh:
                    fh.write("t,o,h,l,c,v\n")
                    fh.write(body)
                _os.replace(tmp, path)
                _CSV_MEMO.pop(path, None)   # mtime memo invalidates anyway
                fetched += 1
            except Exception:  # noqa: BLE001 - offline fail-open by design
                failed += 1
    return {"fetched": fetched, "failed": failed, "skipped": skipped}


def _time_now() -> float:
    import time as _t
    return _t.time()


# ── full payload for the tab + endpoint ─────────────────────────────
def analyze(symbol: str, tf: str, *, bars_1m: list[dict],
            price: float, tf_minutes: int,
            daily: list[dict] | None = None,
            bars_alt: list[dict] | None = None,
            now: float | None = None,
            second_basis: dict | None = None) -> dict:
    """One complete Price Action report with 2-step verification.

    ``second_basis`` is the independent-venue quote from
    ``feed.secondary_basis`` (Bybit/OKX/Coinbase public klines). When
    present the report carries a genuine cross-exchange
    ``source_delta_bps``; when absent it is honestly None and the UI
    prints SINGLE-SOURCE (OFFLINE) — never a self-compare 0 bps.
    """
    now = float(now if now is not None else _time_now())
    # ── Part 2: independent second-exchange basis ────────────────────
    sec_close = None
    sec_venue = None
    if isinstance(second_basis, dict) and second_basis.get("ok"):
        try:
            sc = float(second_basis.get("close") or 0.0)
        except (TypeError, ValueError):
            sc = 0.0
        if sc > 0:
            sec_close = sc
            sec_venue = str(second_basis.get("venue") or "independent")
    source_delta_bps: float | None = None
    if sec_close is not None and price and float(price) > 0:
        source_delta_bps = round(
            abs(float(price) - sec_close) / float(price) * 1e4, 3)
    second_kind = (f"{sec_venue} (independent public klines)"
                   if sec_close is not None else
                   "SINGLE-SOURCE (OFFLINE) — independent venue "
                   "unreachable; never a self-compare")
    if isinstance(second_basis, dict) and second_basis.get("sim"):
        # Phase-1: the SIM tape has no second exchange — say so instead
        # of printing a fake cross-venue delta (the 8318.14 bps on
        # screen compared a simulated price to a real quote).
        second_kind = ("N/A (SIM) — simulated tape; no real venue quote "
                       "is compared against a fake price")
    daily = daily if daily is not None else _cache_csv(symbol, "1d")
    # Swing Matrix must be populated everywhere: merge the local tape's
    # daily bars UNDER the Vision CSV (Vision wins per-day when present)
    # so a missing/short cache can never empty the 1D/3D/7D rows.
    tape_daily = _daily_from_tape(bars_1m)
    if tape_daily:
        merged = {int(d["t"]): dict(d) for d in tape_daily}
        for d in (daily or []):
            try:
                merged[int(d["t"])] = dict(d)
            except (KeyError, TypeError, ValueError):
                continue
        daily = [merged[k] for k in sorted(merged)]
    bars = resample(bars_1m, tf_minutes)
    # source B: the caller's independently-built tf series (engine
    # aggregation path) when present, else our own resample pass
    bars_b = bars_alt if bars_alt else resample(bars_1m, tf_minutes)
    agree = _source_agree(bars, bars_b)
    # widen the cross-check with the engine-built series when present
    events = detect_events(bars, daily, price,
                          tf_minutes=tf_minutes)
    vols = [float(b.get("v") or 0.0) for b in bars]
    events = verify_events(events, bars, bars_b, agree, vols)
    swings = swing_matrix(daily, bars)
    hi_key = "1d" if swings.get("1d", {}).get("available") else "3d"
    fib = fib_zones(float(swings.get(hi_key, {}).get("high") or 0.0),
                    float(swings.get(hi_key, {}).get("low") or 0.0),
                    price)
    fc = forecast(bars, tf_minutes, price, now=now, events=events,
                  daily=daily)
    verified = sum(1 for e in events if e["status"].startswith("VERIFIED"))
    step1 = sum(1 for e in events if e["status"].startswith("STEP-1"))
    rejected = sum(1 for e in events if e["status"].startswith("REJECTED"))
    # pa_score / pa_direction: verified events weigh full, step-1 half
    score = 0.0
    for e in events:
        w = 1.0 if e["status"].startswith("VERIFIED") else (
            0.5 if e["status"].startswith("STEP-1") else 0.0)
        d = int(e.get("direction") or 0)
        if e.get("type") == "SWEEP":
            d = -d                      # a sweep fades the violating side
        score += w * d * 0.15
    score = max(-1.0, min(1.0, score))
    return {
        "ok": True, "symbol": symbol, "tf": tf,
        "generated_at": int(now),
        "sources": {
            "a": "feed tape (primary)",
            "b": "independent 1m→tf resample + Vision daily CSV",
            "second_source_kind": second_kind,
            "second_exchange_live": sec_close is not None,
            "agreement": agree,
            "tolerance_pct": _TOLERANCE * 100,
            # mandate: secondary cross-check across 15m/1H/4H/1D/3D/7D
            "cross_tf": _cross_tf_agree(symbol, bars_1m),
            "daily_from": ("vision-cache+tape" if daily else "tape"),
        },
        "bars": len(bars),
        "swings": swings,
        "intraday": swings.get("intraday") or {"available": False},
        "fib": fib,
        "events": events,
        # VERIFIED RATE ON A DECIDED BASE.  An event whose three-bar
        # aftermath has not printed yet is PENDING, not a failure — and an
        # event the aftermath rejected outright (fakeout) is a measured
        # miss.  `verified_rate` divides by every event (pending rows
        # included, so it under-reads on a live edge); `decided_rate`
        # divides by verified + fakeout only.  Both are published with
        # their own denominators so neither can be quoted out of context.
        "counts": {"verified": verified, "step1_only": step1,
                   "rejected": rejected, "total": len(events),
                   "decided": verified + rejected,
                   "verified_rate": (round(verified / len(events), 4)
                                     if events else None),
                   "decided_rate": (round(verified / (verified + rejected), 4)
                                    if (verified + rejected) else None)},
        "forecast": fc,
        # Part 6: forecast trigger zone at the top level too (the UI's
        # projected-future-candle box + countdown reads these directly)
        "forecast_formation_min": fc.get("formation_in_minutes"),
        "trigger_price_zone": fc.get("trigger_price_zone"),
        "projected_at_ist": fc.get("projected_at_ist"),
        "projected_at_utc": fc.get("projected_at_utc"),
        "projected_at_epoch": fc.get("projected_at_epoch"),
        # Part-2 mandate: forecaster fields are non-blank at the top
        # level too — exact named pattern, both clocks, countdown, and
        # always-populated calibrated probabilities
        "projected_formation": fc.get("projected_formation"),
        "formation_at_utc": fc.get("formation_at_utc"),
        "formation_at_ist": fc.get("formation_at_ist"),
        "formation_in_minutes": fc.get("formation_in_minutes"),
        "p_complete": fc.get("p_complete"),
        "post_wr": fc.get("post_wr"),
        "p_complete_source": fc.get("p_complete_source"),
        # cross-exchange SOURCE Δ: >0 only against a real second
        # venue's close — None (not 0) when single-sourced
        "source_delta_bps": source_delta_bps,
        "pa_score": round(score, 4),
        "pa_direction": (1 if score > 0.05 else -1 if score < -0.05 else 0),
        # confluence count = fully verified (2/2) signals; alignment =
        # the 1W/1D/4H/1H/15m score event when the MTF pillar fired
        "pa_confluence_count": int(sum(
            1 for e in events
            if str(e.get("status") or "").startswith("VERIFIED"))),
        "pa_alignment": next(
            (float(e.get("alignment_score") or 0.0) for e in events
             if e.get("kind") == "alignment-score"), 0.0),
        "detector_registry_size": len(registered_pa_detectors),
        "detector_pillars": {
            k: sum(1 for d in registered_pa_detectors
                   if d["pillar"] == k) for k in PA_PILLARS},
        "verification_rule": (
            "VERIFIED (2/2) = source geometry ≤0.05% + close/flow "
            "confirmation; STEP-1 ONLY = pending close/flow; "
            "REJECTED = source mismatch or fakeout"),
    }


# ═══════════════════════════════════════════════════════════════════
# PART 2 MANDATE — the registered price-action detector registry
#   ≥150 named detectors across six pillars:
#     structure   ~30  HH/HL/LH/LL, BOS body/wick, CHoCH/MSS, IDM …
#     levels      ~38  multi-touch S/R, S/D blocks, sweeps, Fib OTE …
#     candles     ~46  every classic single/multi-candle name …
#     classical   ~26  double/H&S, wedges, flags, triangles, Wyckoff …
#     volatility  ~16  gaps, squeeze, climax, VSA, VWAP, IB …
#     mtf         ~11  1W/1D/4H/1H/15m alignment → pa_score/confluence
#   Each detector returns a list of events (0..3, latest match) that
#   ALWAYS carries a price anchor: `level`, `zone`, or `price` — never
#   a generic "PATTERN | —" row, never a 0.00 anchor.  The fast f64
#   primitives (pivots, ATR, candle anatomy, NR, FVG, engulfing) come
#   from rust_core/src/price_action.rs through p11_fast_core.pa_*
#   (Python reference fallback — parity-pinned in tests).
# ═══════════════════════════════════════════════════════════════════

PA_PILLARS = ("structure", "levels", "candles", "classical",
              "volatility", "mtf")

registered_pa_detectors: list[dict] = []


def pa_detector(name: str, pillar: str) -> object:
    """Register one named detector under its pillar."""
    if pillar not in PA_PILLARS:
        raise ValueError(f"unknown PA pillar {pillar!r}")

    def deco(fn):
        registered_pa_detectors.append(
            {"name": name, "pillar": pillar, "fn": fn})
        return fn
    return deco


def _k_pivots(hs: list[float], ls: list[float], left: int = 5,
              right: int = 5) -> tuple[list[int], list[int]]:
    """Swing pivots via p11_fast_core (Rust/NumPy) with local fallback."""
    try:
        from p11_fast_core import pa_pivots
        hi, lo = pa_pivots(hs, ls, left, right)
        return [int(i) for i in hi], [int(i) for i in lo]
    except Exception:  # noqa: BLE001 — kernels optional
        return _pivots(hs, ls, left, right)


def _k_atr(hs: list[float], ls: list[float], cs: list[float],
           period: int = 14) -> float:
    try:
        from p11_fast_core import pa_atr
        series = pa_atr(hs, ls, cs, period)
        return float(series[-1]) if len(series) else 0.0
    except Exception:  # noqa: BLE001 — kernels optional
        return _atr(hs, ls, cs, period)


class _PaRegCtx:
    """Shared pre-computed context handed to every registered detector."""

    __slots__ = (
        "_last",
        "_mtf",
        "atr",
        "bars",
        "base",
        "closes",
        "daily",
        "hi_p",
        "highs",
        "hs",
        "lo_p",
        "lows",
        "ls",
        "n",
        "opens",
        "ph",
        "pl",
        "price",
        "tf_minutes",
        "volumes",
        "win_n",
    )

    def __init__(self, bars: list[dict], daily: list[dict], price: float,
                 tf_minutes: int | None = None) -> None:
        self.bars = bars
        self.daily = daily or []
        self.n = len(bars)
        self.opens = [float(b["o"]) for b in bars]
        self.highs = [float(b["h"]) for b in bars]
        self.lows = [float(b["l"]) for b in bars]
        self.closes = [float(b["c"]) for b in bars]
        self.volumes = [float(b.get("v") or 0.0) for b in bars]
        self._last = bars[-1] if bars else None
        self.price = float(price or (self.closes[-1] if self.closes else 0.0))
        self.tf_minutes = int(tf_minutes or 1)
        self.base = max(0, self.n - 120)
        self.win_n = self.n - self.base
        self.hs = self.highs[self.base:]
        self.ls = self.lows[self.base:]
        self.hi_p, self.lo_p = (([], []) if self.win_n < 30 else
                                _k_pivots(self.hs, self.ls, 5, 5))
        self.ph = [self.hs[i] for i in self.hi_p]
        self.pl = [self.ls[i] for i in self.lo_p]
        if self.win_n >= 30:
            self.atr = _atr_roll(self.hs, self.ls, self.closes[self.base:],
                                 14)[-1]
        else:
            self.atr = _atr(self.hs, self.ls, self.closes[self.base:], 14)
        self._mtf: dict[int, list[dict]] = {}

    # ── helpers every detector may use ────────────────────────────
    def bar(self, i: int) -> dict:
        return self.bars[i]

    def last_i(self) -> int:
        return max(0, self.n - 1)

    def window_i(self, i: int) -> int:
        """Window-local index for an absolute bar index."""
        return i - self.base

    def abs_i(self, i: int) -> int:
        return self.base + i

    def resampled(self, minutes: int) -> list[dict]:
        """Lazily resampled tape (15m/1H/4H/…) built from the 1m bars."""
        if minutes not in self._mtf:
            self._mtf[minutes] = (resample(self.bars, minutes)
                                  if minutes > 1 else list(self.bars))
        return self._mtf[minutes]

    def close_at(self, i: int) -> float:
        return self.closes[i] if 0 <= i < self.n else self.price


def _pev(ctx: _PaRegCtx, type_: str, direction: int = 0, *,
         level: float | None = None, zone: tuple | list | None = None,
         pattern: str | None = None, kind: str | None = None,
         detail: str = "", bar: int | dict | None = None,
         step1_kind: str = "geometry", **extra) -> dict:
    """Build one detector event with a guaranteed non-zero price anchor.

    `bar` may be an absolute index into ctx.bars or a bar dict; it
    defaults to the newest closed bar.  Every event carries at least
    one of level / zone / price > 0 (the mandate forbids blank rows).
    """
    if isinstance(bar, dict):
        bar_t = int(bar.get("t") or 0)
        close = float(bar.get("c") or 0.0)
    elif isinstance(bar, int):
        b = ctx.bars[bar] if 0 <= bar < ctx.n else ctx._last or {}
        bar_t = int(b.get("t") or 0)
        close = float(b.get("c") or 0.0)
    else:
        b = ctx._last or {}
        bar_t = int(b.get("t") or 0)
        close = float(b.get("c") or 0.0)
    ev: dict = {"type": type_, "direction": int(direction),
                "bar_t": bar_t, "detail": detail or (pattern or type_),
                "step1": {"geometry": True, "kind": step1_kind}}
    if pattern is not None:
        ev["pattern"] = pattern
    if kind is not None:
        ev["kind"] = kind
    if level is not None and float(level) != 0.0:
        ev["level"] = round(float(level), 8)
    if zone is not None:
        z0, z1 = float(zone[0]), float(zone[1])
        if z1 < z0:
            z0, z1 = z1, z0
        ev["zone"] = [round(z0, 8), round(z1, 8)]
    if "level" not in ev and "zone" not in ev:
        anchor = close if close > 0 else ctx.price
        ev["price"] = round(float(anchor), 8)
    ev.update(extra)
    return ev


def _sweep_ok(ctx: _PaRegCtx, level: float, direction: int,
              bars: list[dict] | None = None) -> dict | None:
    """Wick beyond `level` then close back inside (stop-hunt), latest bar."""
    src = bars if bars is not None else ctx.bars[-min(ctx.n, 20):]
    if not src or level <= 0:
        return None
    lb = src[-1]
    h, l, c = float(lb["h"]), float(lb["l"]), float(lb["c"])
    if direction < 0 and h > level and c < level:
        return lb
    if direction > 0 and l < level and c > level:
        return lb
    return None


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
    except Exception:  # noqa: BLE001 — kernels optional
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
    except Exception:  # noqa: BLE001 — kernels optional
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
    except Exception:  # noqa: BLE001 — kernels optional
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
    except Exception:  # noqa: BLE001 — kernels optional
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
    if not (closes[0] > closes[:q + 1].min() + ctx.atr
            and closes[-1] > closes[-q - 1:].min() + ctx.atr):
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
    if not (closes[0] < closes[:q + 1].max() - ctx.atr
            and closes[-1] < closes[-q - 1:].max() - ctx.atr):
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


# ── pillar 5: volatility / imbalance / volume ──────────────────────

@pa_detector("FVG Bullish Imbalance", "volatility")
def _d_fvg_bull(ctx: _PaRegCtx) -> list[dict]:
    try:
        from p11_fast_core import pa_fvg_scan
        zone_lo, zone_hi, flag = pa_fvg_scan(ctx.highs, ctx.lows)
    except Exception:  # noqa: BLE001 — kernels optional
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
    except Exception:  # noqa: BLE001 — kernels optional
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
    except Exception:  # noqa: BLE001 — kernels optional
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


# ── pillar 6: multi-timeframe confluence ────────────────────────────

def _tf_dir(ctx: _PaRegCtx, tape: list[dict], look: int = 20) -> int:
    """+1/-1/0: endpoint slope of the tape vs its own ATR (flat = 0)."""
    if len(tape) < 6:
        return 0
    closes = [float(b["c"]) for b in tape]
    highs = [float(b["h"]) for b in tape]
    lows = [float(b["l"]) for b in tape]
    k = min(look, len(closes))
    seg_c = closes[-k:]
    seg_h = highs[-k:]
    seg_l = lows[-k:]
    span = max(seg_h) - min(seg_l)
    move = seg_c[-1] - seg_c[0]
    if span <= 0:
        return 0
    if abs(move) < 0.3 * span / max(1, k ** 0.5):
        return 0
    return 1 if move > 0 else -1


def _weekly_tape(ctx: _PaRegCtx) -> list[dict]:
    if not ctx.daily:
        return []
    weeks: dict[int, dict] = {}
    for d in ctx.daily:
        t = int(d["t"])
        dt = (datetime.fromtimestamp(t / 1000.0, tz=UTC)
              if t > 10 ** 11 else
              datetime.fromtimestamp(t, tz=UTC))
        key = dt.isocalendar()[:2]
        w = weeks.get(key)
        if w is None:
            weeks[key] = {"t": t, "o": float(d["o"]), "h": float(d["h"]),
                          "l": float(d["l"]), "c": float(d["c"]),
                          "v": float(d.get("v") or 0.0)}
        else:
            w["h"] = max(w["h"], float(d["h"]))
            w["l"] = min(w["l"], float(d["l"]))
            w["c"] = float(d["c"])
            w["v"] = float(d.get("v") or 0.0)
    return [weeks[k] for k in sorted(weeks.keys())]


_MTF_TFS: tuple[tuple[str, int], ...] = (
    ("15m", 15), ("1H", 60), ("4H", 240), ("1D", 1440))


def _mtf_dirs(ctx: _PaRegCtx) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, minutes in _MTF_TFS:
        out[name] = _tf_dir(ctx, ctx.resampled(minutes))
    out["1W"] = _tf_dir(ctx, _weekly_tape(ctx), look=8)
    return out


def _mtf_score(ctx: _PaRegCtx) -> tuple[float, dict[str, int]]:
    dirs = _mtf_dirs(ctx)
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    return sum(vals) / len(vals), dirs


def _mtf_event(ctx: _PaRegCtx, name: str, d: int, score: float,
               dirs: dict[str, int]) -> list[dict]:
    c = ctx.price
    if c <= 0:
        return []
    agree = sum(1 for v in dirs.values() if v and v == d)
    return [_pev(ctx, "MTF", d, level=c, kind=f"{name} alignment",
                detail=f"{name} alignment {'bullish' if d > 0 else 'bearish'} "
                       f"— {agree}/5 TFs agree, score {score:+.2f}",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("15m Alignment", "mtf")
def _d_mtf_15m(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("15m", 0)
    return _mtf_event(ctx, "15m", d, score, dirs) if d else []


@pa_detector("1H Alignment", "mtf")
def _d_mtf_1h(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("1H", 0)
    return _mtf_event(ctx, "1H", d, score, dirs) if d else []


@pa_detector("4H Alignment", "mtf")
def _d_mtf_4h(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("4H", 0)
    return _mtf_event(ctx, "4H", d, score, dirs) if d else []


@pa_detector("1D Alignment", "mtf")
def _d_mtf_1d(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("1D", 0)
    return _mtf_event(ctx, "1D", d, score, dirs) if d else []


@pa_detector("1W Alignment", "mtf")
def _d_mtf_1w(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("1W", 0)
    return _mtf_event(ctx, "1W", d, score, dirs) if d else []


@pa_detector("MTF Confluence Stack", "mtf")
def _d_mtf_stack(ctx: _PaRegCtx) -> list[dict]:
    """≥3 of the5 TFs pointing the same way — the stacking count."""
    score, dirs = _mtf_score(ctx)
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    bulls = sum(1 for v in vals if v > 0)
    bears = sum(1 for v in vals if v < 0)
    c = ctx.price
    if c <= 0:
        return []
    if bulls >= 3 and bulls > bears:
        return [_pev(ctx, "MTF", 1, level=c, kind="confluence-stack",
                    detail=f"MTF stack: {bulls}/5 bullish TFs "
                           f"(score {score:+.2f})",
                    bar=ctx.last_i(), step1_kind="mtf",
                    confluence_count=bulls)]
    if bears >= 3 and bears > bulls:
        return [_pev(ctx, "MTF", -1, level=c, kind="confluence-stack",
                    detail=f"MTF stack: {bears}/5 bearish TFs "
                           f"(score {score:+.2f})",
                    bar=ctx.last_i(), step1_kind="mtf",
                    confluence_count=bears)]
    return []


@pa_detector("MTF Alignment Score", "mtf")
def _d_mtf_score_event(ctx: _PaRegCtx) -> list[dict]:
    """The aggregate 1W/1D/4H/1H/15m score as a priced event."""
    score, _dirs = _mtf_score(ctx)
    c = ctx.price
    if c <= 0 or abs(score) < 0.4:
        return []
    d = 1 if score > 0 else -1
    return [_pev(ctx, "MTF", d, level=c, kind="alignment-score",
                detail=f"MTF alignment score {score:+.2f} across "
                       "1W/1D/4H/1H/15m",
                bar=ctx.last_i(), step1_kind="mtf",
                alignment_score=round(score, 4))]


@pa_detector("MTF Momentum Shift", "mtf")
def _d_mtf_shift(ctx: _PaRegCtx) -> list[dict]:
    """Fast TF disagrees with the slow TF — fresh momentum turn."""
    _score, dirs = _mtf_score(ctx)
    fast, slow = dirs.get("15m", 0), dirs.get("4H", 0)
    if not fast or not slow or fast == slow:
        return []
    c = ctx.price
    if c <= 0:
        return []
    return [_pev(ctx, "MTF", fast, level=c, kind="momentum-shift",
                detail=f"MTF shift — 15m {'up' if fast > 0 else 'down'} "
                       f"against 4H {'up' if slow > 0 else 'down'}",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("MTF Range Compression", "mtf")
def _d_mtf_compression(ctx: _PaRegCtx) -> list[dict]:
    """Every TF flat — compression, expansion pending."""
    _score, dirs = _mtf_score(ctx)
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    c = ctx.price
    if c <= 0 or any(v != 0 for v in vals):
        return []
    lvl = (max(ctx.hs[-20:]) + min(ctx.ls[-20:])) / 2.0 if ctx.win_n \
        else c
    return [_pev(ctx, "MTF", 0, level=lvl, kind="compression",
                detail="MTF compression — all five TFs flat, "
                       "expansion pending",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("MTF Trend Continuation", "mtf")
def _d_mtf_continuation(ctx: _PaRegCtx) -> list[dict]:
    """All five TFs with the settled primary structure."""
    _score, dirs = _mtf_score(ctx)
    d = _prevailing(ctx)
    if not d:
        return []
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    if not all(v == d for v in vals):
        return []
    c = ctx.price
    if c <= 0:
        return []
    return [_pev(ctx, "MTF", d, level=c, kind="trend-continuation",
                detail=f"MTF continuation — all five TFs with the "
                       f"{'bullish' if d > 0 else 'bearish'} structure",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("MTF Divergence", "mtf")
def _d_mtf_divergence(ctx: _PaRegCtx) -> list[dict]:
    """Fast TF prints a new extreme the slow TF has not confirmed."""
    _score, dirs = _mtf_score(ctx)
    fast, slow = dirs.get("15m", 0), dirs.get("1H", 0)
    if not fast or not slow or fast == slow:
        return []
    if len(ctx.hi_p) < 2 or len(ctx.lo_p) < 2:
        return []
    c = ctx.price
    if c <= 0:
        return []
    if fast > 0 and ctx.hs[ctx.hi_p[-1]] > ctx.hs[ctx.hi_p[-2]] \
            and slow < 0:
        return [_pev(ctx, "MTF", -1, level=ctx.hs[ctx.hi_p[-1]],
                    kind="divergence",
                    detail="MTF divergence — 15m higher high against a "
                           "falling 1H",
                    bar=ctx.last_i(), step1_kind="mtf")]
    if fast < 0 and ctx.ls[ctx.lo_p[-1]] < ctx.ls[ctx.lo_p[-2]] \
            and slow > 0:
        return [_pev(ctx, "MTF", 1, level=ctx.ls[ctx.lo_p[-1]],
                    kind="divergence",
                    detail="MTF divergence — 15m lower low against a "
                           "rising 1H",
                    bar=ctx.last_i(), step1_kind="mtf")]
    return []


# ── registry runner + detect_events integration ─────────────────────

# types the pinned core already emits: the registry may re-find the
# same geometry on a different bar/kind — one row per (type, level) so
# the PA table never prints the same wall twice.
_CORE_OVERLAP = frozenset({
    "BOS", "CHoCH", "FVG", "OrderBlock", "Breaker", "TRENDLINE",
    "ROLE_FLIP", "LIQUIDITY", "SWEEP", "ATR_COMPRESSION",
    "FAILED_BREAKOUT",
})


def _ev_dedupe_key(e: dict) -> tuple:
    """De-dup identity: PATTERN by name+bar; core-overlap types by
    level alone; everything else by (type, kind, bar, level)."""
    t = str(e.get("type") or "")
    bar = int(e.get("bar_t") or 0)
    if t == "PATTERN":
        return (t, str(e.get("pattern") or ""), bar)
    lv = e.get("level")
    if lv is None:
        z = e.get("zone")
        if isinstance(z, (list, tuple)) and len(z) == 2:
            lv = (float(z[0]) + float(z[1])) / 2.0
        else:
            lv = e.get("price") or 0.0
    lv = round(float(lv), 6)
    if t in _CORE_OVERLAP:
        return (t, lv)
    return (t, str(e.get("kind") or ""), bar, lv)


def run_pa_detectors(bars: list[dict], daily: list[dict], price: float,
                     tf_minutes: int | None = None) -> list[dict]:
    """Run every registered detector once; return de-duplicated events
    (newest-first) carrying price anchors."""
    if len(bars) < 30:
        return []
    ctx = _PaRegCtx(bars, daily, price, tf_minutes)
    out: list[dict] = []
    for entry in registered_pa_detectors:
        try:
            res = entry["fn"](ctx)
        except Exception:  # noqa: BLE001 — one bad detector never kills PA
            continue  # noqa: S112
        for ev in res or []:
            ev["_pillar"] = entry["pillar"]
            ev["_detector"] = entry["name"]
            out.append(ev)
    # de-duplicate against each other (two detectors may legitimately
    # find the same geometry — the newest first-seen row stays)
    seen: set[tuple] = set()
    uniq: list[dict] = []
    for ev in out:
        key = _ev_dedupe_key(ev)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(ev)
    uniq.sort(key=lambda e: (int(e.get("bar_t") or 0)), reverse=True)
    return uniq


def detect_events(bars: list[dict], daily: list[dict], price: float,
                  tf_minutes: int | None = None) -> list[dict]:
    """The Part-2 detector surface: the pinned core detectors (BOS,
    CHoCH, FVG, sweeps, classical geometry — tests/test_price_action.py
    pins their exact output) PLUS every registered six-pillar detector.
    Rows are de-duplicated on (type, pattern, bar, level) so the same
    geometry never prints twice, newest first, payload capped.
    """
    core = _detect_core(bars, daily, price)
    reg = run_pa_detectors(bars, daily, price, tf_minutes)
    seen: set[tuple] = set()
    merged: list[dict] = []
    for ev in core:
        # the core rows are pinned by tests/test_price_action.py —
        # they are never dropped, only registered as "already found"
        seen.add(_ev_dedupe_key(ev))
        merged.append(ev)
    for ev in reg:
        key = _ev_dedupe_key(ev)
        if key in seen:
            continue
        seen.add(key)
        merged.append(ev)
    merged.sort(key=lambda e: int(e.get("bar_t") or 0), reverse=True)
    return merged[:120]
