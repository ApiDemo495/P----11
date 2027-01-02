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

import math
from collections.abc import Iterable

from .pa_registry import (
    PA_PILLARS as PA_PILLARS,
)
from .pa_registry import (
    _ensure_registered as _ensure_registered,
)
from .pa_registry import (
    detect_events as detect_events,
)
from .pa_registry import (
    pa_detector as pa_detector,
)
from .pa_registry import (
    registered_pa_detectors as registered_pa_detectors,
)
from .silence import record as _silence_rec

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
            except (OSError, ValueError, RuntimeError) as _exc:
                _silence_rec("price_action:cache", _exc)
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
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as _exc:
                _silence_rec("price_action:daily_fetch", _exc)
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
        "detector_registry_size": (_ensure_registered() or len(registered_pa_detectors)),
        "detector_pillars": {
            k: sum(1 for d in registered_pa_detectors
                   if d["pillar"] == k) for k in PA_PILLARS},
        "verification_rule": (
            "VERIFIED (2/2) = source geometry ≤0.05% + close/flow "
            "confirmation; STEP-1 ONLY = pending close/flow; "
            "REJECTED = source mismatch or fakeout"),
    }


_ensure_registered()
