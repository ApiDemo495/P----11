"""tape_regime.py — is the tape TRENDING or FLUCTUATING, and who owns it?

User report (2026-11-29): "it doesn't know about fluctuations ... it
doesn't see price action it give buy signal on a clear sell side." The
root cause was regime blindness: the chain's ``trend_fade`` tier, the
``fade_prev`` mandate rule and the RSI-oversold flips are all MEAN-
REVERSION plays. Measured over a mostly-choppy record the fade wins
(56.2% vs 46.0%, n=861 — ``backtest/trend_gate_audit.py``), but on a
CLEAR trend the same rules print the exact opposite of the tape, every
window. The fix is not to delete the fades — it is to let them fire
only where they were measured to win: fluctuating tapes.

This module is the tape reader both the chain and the mandate mask
consult. Three causal inputs over the last ``N`` CLOSED bars:

* **Efficiency ratio** (Kaufman): ``ER = |c[-1] - c[-1-N]| / Σ|Δc|``
  in [0, 1]. A whipsaw tape cancels itself (ER → 0); a one-way tape
  moves efficiently (ER → 1).
* **Body pressure**: share of the last N bars closing with the net
  direction — a trend is a majority of cooperating bars, not one spike.
* **Structure**: swing-pivot sequence (higher highs/lows vs the
  opposite), when highs/lows are supplied.
* **Fluctuation intensity**: fast σ (5 bars) vs slow σ (20 bars) — the
  "fluctuations" the user says the app ignores.

``read()`` returns a plain dict: ``regime`` is one of ``trend_up``,
``trend_down``, ``fluctuating``, ``quiet``; ``side`` is the owning side
when the tape is clear (else 0); ``strength`` is a 0..1 confidence in
that ownership. The decision policy around it is simple and is the
user's rule made mechanical:

    a CLEAR tape (strength >= CLEAR_MIN) is followed — no fade, no
    oversold flip, no mandate rule may publish the opposite side;
    a FLUCTUATING tape is where the measured fades apply.

Nothing here looks ahead: every metric reads bars that were already
closed when the call is made.
"""

from __future__ import annotations

import math

import numpy as np

#: efficiency-ratio lookback (bars)
N = 24
#: fast/slow volatility windows for the fluctuation intensity
VOL_FAST, VOL_SLOW = 5, 20
#: a tape is CLEAR when strength reaches this (see ``read``)
CLEAR_MIN = 0.60
#: ER above this is trend-like cooperation; below it the tape cancels
ER_TREND = 0.30
#: net move over the lookback must cover this many ATRs to call a side
NET_ATR_MIN = 1.0
#: fast/slow σ above this means the tape is fluctuating (whipsaw/vol
#: expansion) even when ER momentarily flickers up
VOL_SPIKE = 1.25


def session_weights(ts: float | None = None) -> dict:
    """PART-6 SESSION WEIGHTING (clock.py + this module, published).

    * **asia-chop** (UTC 00:00–07:00): mean-rev / FVG **fades UP**
      (`fade = 1.25`), breakout/BOS momentum **down** (`breakout = 0.75`).
    * **london-ny** (UTC 07:00–16:00, the open window): breakout/BOS
      **momentum UP** (`breakout = 1.25`), fades **down** (`fade = 0.75`).
    * **us-close** (UTC 16:00–24:00): neutral (1.00 / 1.00).

    The LABELS are the published part (the dashboard session card reads
    e.g. `asia-chop fade1.25 breakout0.75`); the multipliers are
    advisory inputs for sizing/selection layers that ask for them.
    Time-of-day dependent by construction — the measured gates never
    move because of this function (they read settlement, not clock).
    """
    import datetime as _dt
    try:
        when = (_dt.datetime.fromtimestamp(float(ts), _dt.UTC)
                if ts is not None else _dt.datetime.now(_dt.UTC))
        h = when.hour
    except (OverflowError, OSError, ValueError, TypeError):
        return {"session": "unknown", "fade": 1.0, "breakout": 1.0,
                "utc_hour": None}
    if 7 <= h < 16:
        return {"session": "london-ny", "fade": 0.75, "breakout": 1.25,
                "utc_hour": h}
    if h < 7:
        return {"session": "asia-chop", "fade": 1.25, "breakout": 0.75,
                "utc_hour": h}
    return {"session": "us-close", "fade": 1.0, "breakout": 1.0,
            "utc_hour": h}


def _f(values) -> list[float]:
    out: list[float] = []
    for v in values or []:
        try:
            x = float(v)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x):
            out.append(x)
    return out


def _atr(highs: list[float], lows: list[float], closes: list[float],
         n: int = 14) -> float:
    m = min(n, len(closes) - 1)
    if m < 1:
        return 0.0
    total = 0.0
    for i in range(len(closes) - m, len(closes)):
        pc = closes[i - 1]
        total += max(highs[i] - lows[i], abs(highs[i] - pc),
                     abs(lows[i] - pc))
    return total / m


def _sigma(rets: list[float]) -> float:
    n = len(rets)
    if n < 2:
        return 0.0
    mu = sum(rets) / n
    return math.sqrt(sum((r - mu) ** 2 for r in rets) / (n - 1))


def _structure_side(highs: list[float], lows: list[float],
                    pivots: int = 4) -> int:
    """Sign of the swing sequence: +1 higher-highs/higher-lows, −1 the
    opposite, 0 mixed or not enough pivots."""
    ph: list[int] = []
    pl: list[int] = []
    # Phase-2c perf: the pivot test "≥ (or ≤) both neighbours on each side"
    # was a Python loop over the full tape (≈1.7 s per compute_asset). It is
    # the same comparison over shifted NumPy views; indices are identical.
    if len(highs) >= 5:
        _h = np.asarray(highs, dtype=np.float64)
        _l = np.asarray(lows, dtype=np.float64)
        _hp = _h[2:-2] >= np.maximum(np.maximum(_h[0:-4], _h[1:-3]),
                                     np.maximum(_h[3:-1], _h[4:]))
        _lp = _l[2:-2] <= np.minimum(np.minimum(_l[0:-4], _l[1:-3]),
                                     np.minimum(_l[3:-1], _l[4:]))
        ph = (np.flatnonzero(_hp) + 2).tolist()
        pl = (np.flatnonzero(_lp) + 2).tolist()
    if len(ph) < 2 or len(pl) < 2:
        return 0
    hh = sum(1 for a, b in zip(ph[-pivots:], ph[-pivots + 1:])
             if highs[b] > highs[a])
    lh = sum(1 for a, b in zip(ph[-pivots:], ph[-pivots + 1:])
             if highs[b] < highs[a])
    hl = sum(1 for a, b in zip(pl[-pivots:], pl[-pivots + 1:])
             if lows[b] > lows[a])
    ll = sum(1 for a, b in zip(pl[-pivots:], pl[-pivots + 1:])
             if lows[b] < lows[a])
    up = hh + hl
    dn = lh + ll
    if up == dn:
        return 0
    return 1 if up > dn else -1


#: slow DRIFT window in HOURS (7 days — the live feed backfills 7 days
#: of 1m bars = 168 hourly buckets; 336h/720h measure the same cross).
#: The drift decides WHETHER the visible move is followed or faded:
#: 2024-2026 real tape, five assets x five windows (n=2,400-7,700 per
#: cell, backtest/tape_regime_audit.py addendum 2026-11-30):
#:     drift UP   + trend_up   -> follow  53.0% vs fade 47.0%
#:     drift UP   + trend_down -> follow  52.1% vs fade 47.9%
#:     drift DOWN + trend_up   -> fade    54.7% vs follow 45.3%
#:     drift DOWN + trend_down -> fade    51.9% vs follow 48.1%
DRIFT_HOURS = 168


def drift_side(closes, times=None, hours: int = DRIFT_HOURS) -> int:
    """Sign of the slow drift over ``hours`` of HOURLY closes.

    ``times`` (unix seconds) triggers an hourly resample so a live 1m
    feed and the 1h backtest measure the same window. 0 = not enough
    history (the rule then falls back to following the visible tape).
    """
    c = _f(closes)
    if times:
        buckets: dict[int, float] = {}
        for t, v in zip(times, c):
            try:
                buckets[int(float(t)) // 3600] = float(v)
            except (TypeError, ValueError):
                continue
        c = [buckets[k] for k in sorted(buckets)]
    if len(c) < hours + 1:
        return 0
    net = c[-1] - c[-1 - hours]
    return 1 if net > 0 else (-1 if net < 0 else 0)


def read(closes, highs=None, lows=None, n: int = N, times=None) -> dict:
    """Classify the tape from CLOSED bars only.

    ``n`` is the lookback in BARS and should be the cell's window
    length (``TIMEFRAMES[tf]["minutes"]`` bars of the native feed): the
    horizon whose chart the user reads when they say "a clear sell
    side". The default N=24 is for standalone callers only — the
    engine and the mandate guard both pass the cell window so every
    writer reads the SAME tape (a mismatch here let the mandate mask
    print BUY over a clear downtrend on 2026-11-29). ``times`` feeds
    the slow DRIFT read (hourly resample).

    Returns ``{"regime", "side", "strength", "er", "pressure",
    "structure", "net_atr", "vol_ratio", "label"}``. ``side`` is 0
    whenever the tape is not clear; callers must still publish a call
    (the app never abstains) — this only says whether the tape has an
    owner.
    """
    c = _f(closes)
    h = _f(highs) if highs is not None else list(c)
    lo = _f(lows) if lows is not None else list(c)
    m = min(len(c), len(h), len(lo))
    c, h, lo = c[-m:], h[-m:], lo[-m:]
    # PART-6: the session card rides on every tape read — the LAST CLOSED
    # BAR's clock (causal), falling back to wall time for callers with no
    # times. asia-chop fade1.25 breakout0.75 / london-ny fade0.75
    # breakout1.25 / us-close neutral.
    _last_ts = None
    if times:
        try:
            _last_ts = float(times[-1])
        except (TypeError, ValueError, IndexError):
            _last_ts = None
    out = {"regime": "quiet", "side": 0, "strength": 0.0, "er": 0.0,
           "pressure": 0.0, "structure": 0, "net_atr": 0.0,
           "vol_ratio": 1.0, "drift": drift_side(closes, times),
           "session": session_weights(_last_ts),
           "label": "quiet tape — no clear owner"}
    if m < n + 1:
        return out

    look = c[-(n + 1):]
    moves = [abs(look[i] - look[i - 1]) for i in range(1, len(look))]
    gross = sum(moves)
    net = look[-1] - look[0]
    er = abs(net) / gross if gross > 0 else 0.0

    ups = sum(1 for i in range(len(c) - n, len(c)) if c[i] > c[i - 1])
    downs = n - ups
    pressure = (ups - downs) / n          # +1 all up, −1 all down

    atr = _atr(h, lo, c) or (gross / n if n else 0.0)
    net_atr = abs(net) / atr if atr > 0 else 0.0

    rets = [(c[i] / c[i - 1] - 1.0) for i in range(len(c) - VOL_SLOW - 1,
                                                  len(c)) if c[i - 1] > 0]
    rets = rets[-(VOL_SLOW + 1):]
    sig_f = _sigma(rets[-VOL_FAST:])
    sig_s = _sigma(rets)
    vol_ratio = (sig_f / sig_s) if sig_s > 0 else 1.0

    struct = _structure_side(h, lo) if (highs is not None
                                        and lows is not None) else 0

    direction = 1 if net > 0 else (-1 if net < 0 else 0)
    agree_p = 1.0 if (direction and pressure * direction > 0) else 0.0
    agree_s = 1.0 if (struct == direction) else 0.0

    # Linear-regression slope t-stat over the lookback window (scale-free)
    slope_t = 0.0
    if len(look) >= 6:
        arr = np.asarray(look, dtype=float)
        x = np.arange(arr.size, dtype=float)
        xm = x - x.mean()
        ym = arr - arr.mean()
        sxx = float(np.dot(xm, xm))
        if sxx > 0:
            slope = float(np.dot(xm, ym) / sxx)
            resid = ym - slope * xm
            dof = max(1, arr.size - 2)
            se = math.sqrt(float(np.dot(resid, resid)) / dof / sxx)
            if se > 1e-12:
                slope_t = slope / se

    # On longer 1m lookbacks (40m..360m), microstructure noise lowers raw ER
    # roughly as 1/sqrt(n/24). Scale ER threshold smoothly per timeframe.
    er_thr = max(0.12, ER_TREND / math.sqrt(max(1.0, float(n) / 24.0)))
    net_atr_thr = max(0.8, NET_ATR_MIN * math.sqrt(max(1.0, float(n) / 24.0)) * 0.65)
    slope_dir = 1 if slope_t > 2.2 else (-1 if slope_t < -2.2 else 0)
    agree_lin = 1.0 if (direction and slope_dir == direction) else 0.0

    if direction == 0:
        strength = 0.0
    else:
        strength = min(1.0, 0.40 * min(1.0, er / er_thr * 0.65)
                       + 0.25 * agree_lin
                       + 0.20 * agree_p
                       + 0.15 * agree_s
                       + 0.10 * min(1.0, net_atr / (net_atr_thr * 2.0)))

    clear = (direction != 0
             and (er >= er_thr or (abs(slope_t) >= 2.8 and agree_lin > 0))
             and net_atr >= net_atr_thr
             and (agree_p > 0 or agree_lin > 0)
             and strength >= max(0.50, CLEAR_MIN - 0.08)
             and vol_ratio < VOL_SPIKE * 1.15)
    if clear:
        _dr = out["drift"]
        _fade = (_dr == -1)      # drift-down regimes: fade the move
        out.update({
            "regime": "trend_up" if direction > 0 else "trend_down",
            "side": direction, "strength": round(strength, 3),
            "label": (
                ("clear uptrend in a 7-day DOWN drift — the measured "
                 "FADE of the move (fades win 54.7% vs 45.3% in this "
                 "regime)" if _fade else
                 "clear uptrend in a 7-day UP drift — the call follows "
                 "the tape (follows win 53.0% vs 47.0%)")
                if direction > 0 else
                ("clear downtrend in a 7-day DOWN drift — the measured "
                 "FADE of the slide, a bounce trade (fades win 51.9% "
                 "vs 48.1% in this regime)" if _fade else
                 "clear downtrend in a 7-day UP drift — the call "
                 "follows the tape (follows win 52.1% vs 47.9%)")),
        })
    elif vol_ratio >= VOL_SPIKE:
        out.update({
            "regime": "volatile_range", "side": 0,
            "strength": round(strength, 3),
            "label": "volatile range — volatility expansion without clean direction",
        })
    elif er < er_thr * 0.75 and abs(slope_t) < 1.8:
        out.update({
            "regime": "fluctuating", "side": 0,
            "strength": round(strength, 3),
            "label": "fluctuating / sideways tape — whipsaw regime, measured fades apply",
        })
    else:
        out.update({
            "regime": "quiet", "side": 0,
            "strength": round(strength, 3),
            "label": "transitional tape — weak slope, no clear owner",
        })
    out.update({"er": round(er, 3), "er_thr": round(er_thr, 3),
                "slope_t": round(slope_t, 2),
                "pressure": round(pressure, 3),
                "structure": struct, "net_atr": round(net_atr, 2),
                "vol_ratio": round(vol_ratio, 2)})
    return out
