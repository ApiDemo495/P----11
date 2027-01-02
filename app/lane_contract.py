"""The lanetable — one derived description of every (asset, window) the app trades.

WHY THIS MODULE EXISTS (user report 2026-11-28, three screenshots)
------------------------------------------------------------------
"implement six hours properly ... everything is above the surface not in
sync with anything."

The historical screenshot that triggered this audit showed BTC tf1 as a 360-minute window. The current ascending mapping is tf1=60m, tf2=130m, tf3=247m, tf4=360m, tf5=720m (40m removed); this example records the original inconsistency, not today's labels:

    TF1 · 360m window · sub-timeframes 90/180/270/360m      (the lane table)
    TP:SL barriers from separate scales (the lane contract now owns both)
    VOL BARRIERS   TP 5.1bp  SL 3.4bp  <- target 5.1bp < friction floor 36bp
    FORECAST IF NEW 360m 60,863 (276.46 bp)
    MICROSTRUCTURE  OFI — persist — VPIN — size skew — Hawkes — friction —bp
    COST GATE       unavailable
    HORIZON         unavailable
    ▲ BULLISH conf 0.698 … 📉 impulse bear · conf 0.10

Every one of those lines was produced by a DIFFERENT computation of "the six
hour window", and nothing compared them:

* 5.1 bp of target came from the ONE-MINUTE ATR (7.9 bps) fed into
  ``barriers.vol_scaled`` as if it were the window's σ. The window's σ, from
  the same engine, is 221.3 bps — 28x larger. Both were published.
* MICROSTRUCTURE, COST GATE and HORIZON were all shipped as "unavailable"
  because a single missing exchange field (``taker_buy_v``) raised inside
  ``micro_alpha.kyle_lambda`` — and the engine's broad ``except`` reported the
  whole block absent, so a working tape looked like a dead one.
* The regime chip said "impulse bear" for a tape whose efficiency ratio is
  0.55 with |drift z| 0.26: neither an impulse nor directional. That boolean
  was invented by the FALLBACK branch, which had to name one of the five
  states and picked the sign of a 0.00 drift.

WHAT THIS MODULE IS
-------------------
A single, pure function per question, so no panel has to guess:

* :func:`window_sigma_bps` — the ONE σ a window has (bps), measured from the
  lane's own bar spacing and THIS asset's realised volatility, scaled by
  sqrt(horizon / bar). Fallback chain is explicit and labelled.
* :func:`geometry` — the barriers a lane can host, derived from that σ, with
  the friction floor applied and everything the card prints computed from the
  same numbers (target bps, stop bps, ratio, floor verdict).
* :func:`micro_features` — microstructure from whatever fields the tape has,
  degrading per-measurement instead of per-block.
* :func:`lane_state` — the horizon/friction verdict, which must never be
  "unknown" just because a microstructure extra failed.
* :func:`sync_check` — the cross-panel audit the user is really asking for:
  every surface's numbers for one lane, and every disagreement named.

Nothing here abstains: an unmeasurable quantity is reported with the reason
it could not be measured, never as zero and never as a failure of the lane.
"""
from __future__ import annotations

import math
from typing import Any

from .config import TIMEFRAMES

#: A window's σ is scaled from realised per-bar volatility by sqrt(time).
#: Guard rails only: below SIGMA_FLOOR_BPS a "volatility" is a rounding
#: artefact, above SIGMA_CAP_BPS it is a data error, not a market.
SIGMA_FLOOR_BPS = 0.5
SIGMA_CAP_BPS = 5000.0


def window_minutes(tf: str) -> int:
    """The window's own length in minutes (single source: config.TIMEFRAMES)."""
    return int((TIMEFRAMES.get(str(tf).lower()) or {}).get("minutes") or 0)


def bar_minutes_for(tf: str) -> float:
    """The spacing of the bars the engine builds a lane's context from.

    ``build_ctx`` slices the 1-minute tape for every lane (``slice(-(W+1))``
    of minute closes), so the spacing is 1.0 minute for every timeframe. It
    is a function here rather than a literal so that a future resample cannot
    silently leave a caller assuming minutes.
    """
    return 1.0


def _finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ─────────────────────────── the window's σ ───────────────────────────


def measured_sigma_bps(closes: list[float], minutes: int,
                       bar_minutes: float = 1.0) -> dict:
    """Realised σ of THIS window, in bps, from the tape's own closes.

    σ_window = σ_bar · sqrt(window_minutes / bar_minutes), the standard
    diffusion scaling, with σ_bar measured as the sample standard deviation
    of log returns over the tape handed in (not assumed, not a prior).

    Returns ``{ok, sigma_bps, sigma_bar_bps, bars, window_minutes,
    bar_minutes, source, reason}``.
    """
    c = [float(x) for x in (closes or []) if _finite(x) and float(x) > 0]
    m = int(minutes or 0)
    bmin = float(bar_minutes or 1.0)
    out = {"ok": False, "sigma_bps": None, "sigma_bar_bps": None,
           "bars": len(c), "window_minutes": m, "bar_minutes": bmin,
           "source": "", "reason": ""}
    if len(c) < 8 or m <= 0 or bmin <= 0:
        out["reason"] = (f"needs >=8 closes and a positive window; have "
                         f"{len(c)} closes, window {m}min")
        return out
    rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c))
            if c[i - 1] > 0 and c[i] > 0]
    if len(rets) < 7:
        out["reason"] = f"only {len(rets)} log returns — cannot measure σ"
        return out
    n = len(rets)
    mu = sum(rets) / n
    var = sum((r - mu) ** 2 for r in rets) / max(1, n - 1)
    sd = math.sqrt(var)
    if not math.isfinite(sd) or sd <= 0:
        out["reason"] = "zero-variance tape — no volatility to measure"
        return out
    scale = math.sqrt(max(m, 1e-9) / max(bmin, 1e-9))
    sig = sd * scale * 1e4
    sig = max(SIGMA_FLOOR_BPS, min(SIGMA_CAP_BPS, sig))
    out.update({
        "ok": True,
        "sigma_bps": round(sig, 2),
        "sigma_bar_bps": round(sd * 1e4, 3),
        "source": (f"measured: σ_bar {sd * 1e4:.2f}bp on {bmin:g}m bars × "
                   f"sqrt({m:g}/{bmin:g}) = {sig:.2f}bp"),
    })
    return out


def window_sigma_bps(tf: str, closes: list[float],
                     atr: float = 0.0, price: float = 0.0,
                     measured: dict | None = None,
                     bar_minutes: float = 1.0) -> dict:
    """The window's σ, from the best available evidence, labelled.

    Priority (each step says so in ``source``):

    1. ``measured`` — a block already produced by ``moves_risk.moves_stats``
       (q80 MAE etc.) whose σ this app already publishes. One measurement,
       reused, never re-derived.
    2. the tape's own log returns scaled by sqrt(window / bar).
    3. the per-BAR ATR scaled by the same factor — LABELLED as the fallback
       it is, because this is the number the old board published raw (7.9bp
       for a 360-minute window whose σ was 221bp).

    The returned dict is the ONLY volatility any panel should print for this
    lane; ``sync_check`` compares them.
    """
    m = window_minutes(tf)
    if measured:
        for key in ("sigma_bps", "measured_sigma_bps"):
            v = _finite(measured.get(key))
            if v and v > 0:
                return {"ok": True, "sigma_bps": round(min(SIGMA_CAP_BPS, v), 2),
                        "window_minutes": m, "bar_minutes": bar_minutes,
                        "source": f"measured window σ from moves_stats ({key})",
                        "reason": ""}
    got = measured_sigma_bps(closes, m, bar_minutes=bar_minutes)
    if got["ok"]:
        return got
    atr_f = _finite(atr)
    px = _finite(price)
    if atr_f and px and atr_f > 0 and px > 0 and m > 0:
        base = atr_f / px * 1e4
        scale = math.sqrt(max(m, 1e-9) / max(bar_minutes, 1e-9))
        sig = max(SIGMA_FLOOR_BPS, min(SIGMA_CAP_BPS, base * scale))
        return {"ok": True, "sigma_bps": round(sig, 2),
                "sigma_bar_bps": round(base, 3),
                "window_minutes": m, "bar_minutes": bar_minutes,
                "source": (f"FALLBACK: per-bar ATR {base:.2f}bp × "
                           f"sqrt({m:g}) = {sig:.2f}bp (no usable tape σ)"),
                "reason": got["reason"], "fallback": True}
    return {"ok": False, "sigma_bps": None, "window_minutes": m,
            "bar_minutes": bar_minutes, "source": "",
            "reason": got["reason"] or "no σ available"}


# ───────────────────────── the lane's geometry ─────────────────────────


def geometry(tf: str, side: int, entry: float, closes: list[float],
             round_trip_bps: float, atr: float = 0.0,
             measured: dict | None = None,
             bar_minutes: float = 1.0) -> dict:
    """Barriers for this lane, every printed number derived from one σ.

    The rule the old board broke: the target and the stop must be expressed
    in the SAME volatility unit the lane was measured on. Here that unit is
    ``window_sigma_bps`` and nothing else, so "TP 5.1bp" can no longer sit
    beside a 221 bp window σ.

    ``floor_bps`` is ``friction_floor_bps`` — the minimum target that can pay
    the round trip (see :mod:`app.barriers`). ``pays`` is the verdict; a lane
    that cannot pay is still reported, with the arithmetic.
    """
    from .barriers import MULTIPLES, friction_floor_bps, vol_scaled
    sig = window_sigma_bps(tf, closes, atr=atr, price=entry,
                           measured=measured, bar_minutes=bar_minutes)
    floor = friction_floor_bps(round_trip_bps)
    out = {
        "tf": str(tf).lower(), "window_minutes": window_minutes(tf),
        "side": int(1 if side > 0 else (-1 if side < 0 else 0)),
        "entry": _finite(entry),
        "round_trip_bps": round(float(round_trip_bps or 0.0), 2),
        "floor_bps": round(floor, 2),
        "sigma": sig,
        "sigma_bps": sig.get("sigma_bps"),
        "sigma_source": sig.get("source") or sig.get("reason"),
        "k_pt": MULTIPLES.get(str(tf).upper(), MULTIPLES["TF1"])[0],
        "k_sl": MULTIPLES.get(str(tf).upper(), MULTIPLES["TF1"])[1],
        "ok": False, "pays": None, "tp_bps": None, "sl_bps": None,
        "ratio": None, "tp": None, "sl": None, "reason": "",
    }
    if not sig.get("ok"):
        out["reason"] = (f"no window σ — {sig.get('reason') or 'unmeasured'}; "
                         "no barrier can be priced from a volatility the "
                         "app cannot measure")
        return out
    block = vol_scaled(sig["sigma_bps"], tf=tf,
                       friction_bps=round_trip_bps)
    tp_bps, sl_bps = block.get("tp_bps"), block.get("sl_bps")
    out.update({
        "tp_bps": tp_bps, "sl_bps": sl_bps,
        "ratio": block.get("ratio"),
        "ok": bool(block.get("ok")),
        "pays": bool(block.get("ok")),
        "reason": block.get("reason") or "",
    })
    e, s = out["entry"], out["side"]
    if e and s and tp_bps and sl_bps:
        out["tp"] = round(e * (1 + s * tp_bps / 1e4), 8)
        out["sl"] = round(e * (1 - s * sl_bps / 1e4), 8)
    return out


# ────────────────────── the lane's side vs its tape ──────────────────


def tape_side(tf: str, closes: list[float],
              bar_minutes: float = 1.0) -> dict:
    """Which way the LANE'S OWN WINDOW has actually travelled.

    This is the measurement the board was missing. Two published facts
    disagreed on the same card and NEITHER of them was the window:

      * the fused score said "sell" (BTC tf1: direction −1, conf 0.02),
      * the 5-state chip said "impulse bear" — a DIRECTIONAL regime whose
        own definition is a drift DOWN.

    The hero read "▼ BEARISH", the chip read "📉 impulse bear", the two
    looked consistent, and the card still landed a -875 bp stop on the buy
    side of a tape that had gone up. A direction and a regime name are both
    DERIVED; the window's own displacement is not. So the card gets it:
    ``move_bps`` = (last close / first close − 1) × 1e4 over exactly the
    window this card is about.

    ``agrees`` is None when there is no side to agree with, and the whole
    block is unavailable (``ok=False``) rather than zero-filled when the
    tape is too short to contain the window — a distance measured on a
    truncated tape is not the window's distance.
    """
    m = window_minutes(tf)
    try:
        px = [float(x) for x in (closes or []) if _finite(x) and float(x) > 0]
    except Exception:
        px = []
    need = max(2, int(round(m / max(bar_minutes, 1e-9))) + 1)
    if len(px) < min(need, 2):
        return {"ok": False, "window_minutes": m, "need_bars": need,
                "have_bars": len(px),
                "reason": (f"tape too short for a {m}-minute window "
                           f"({len(px)} prices, needs ~{need})"),
                "move_bps": None, "side": 0, "agrees": None}
    if len(px) < need:
        return {"ok": False, "window_minutes": m, "need_bars": need,
                "have_bars": len(px),
                "reason": (f"tape holds {len(px)} of the {need} prices a "
                           f"{m}-minute window needs, so its displacement is "
                           f"HISTORICAL, not this window's — not published"),
                "move_bps": None, "side": 0, "agrees": None}
    first, last = px[0], px[-1]
    move = (last / first - 1.0) * 1e4
    side = 1 if move > 0 else (-1 if move < 0 else 0)
    return {"ok": True, "window_minutes": m, "need_bars": need,
            "have_bars": len(px),
            "first": round(first, 8), "last": round(last, 8),
            "move_bps": round(move, 2), "side": side,
            "reason": ""}


def side_check(call_side: int, tape: dict) -> dict:
    """Does the published side agree with the window's own displacement?

    ``agrees`` is the single boolean the UI needs to decide whether to
    print a disagreement banner, so it is computed in ONE place for every
    card instead of being re-derived (differently) per panel.
    """
    call = int(1 if call_side > 0 else (-1 if call_side < 0 else 0))
    if not tape.get("ok"):
        return {"ok": False, "agrees": None,
                "note": "the window's own displacement is unavailable — "
                        "cannot say whether the call agrees with the tape"}
    if call == 0:
        return {"ok": True, "agrees": None,
                "note": "no side was taken, so there is nothing to agree"}
    agrees = int(tape.get("side") or 0) == call
    return {
        "ok": True, "agrees": agrees,
        "note": (f"{'the call agrees with' if agrees else 'the call OPPOSES'} "
                 f"this window's own move of "
                 f"{float(tape.get('move_bps') or 0):+.1f} bp"),
    }


# ─────────────────────────── microstructure ───────────────────────────


def micro_features(candles: dict, index: int | None = None) -> dict:
    """Microstructure readings that degrade ONE AT A TIME, never as a block.

    ``candles`` is a dict of arrays (``c``, ``o``, ``h``, ``l``, ``v`` and,
    when the exchange provides them, ``taker_buy_v``, ``quote_v``,
    ``trades``). Missing aggressor fields are a normal state — Binance's
    REST klines omit the taker split for some endpoints, and the simulator
    never has it — so each measurement reports ``None`` plus the field it
    needed instead of raising.

    The bug this replaces: ``kyle_lambda`` broadcast a zero-length
    ``taker_buy_v`` array against ``v``, raised ``ValueError``, and the
    engine's single ``except`` around the whole block then published
    ``microstructure: null``, ``horizon: unknown`` and ``edge: unknown`` for
    every asset on every window. One absent optional field turned three
    panels off.
    """
    from .micro_alpha import (
        MICRO_NAMES,
        amihud,
        hawkes_branching,
        kyle_lambda,
        ofi,
        size_skew,
        vpin,
    )

    def arr(name: str):
        v = (candles or {}).get(name)
        if v is None:
            return None
        try:
            import numpy as np
            a = np.asarray(v, dtype=float)
        except Exception:
            return None
        return a if a.size else None

    fields = {k: arr(k) for k in
              ("c", "o", "h", "l", "v", "taker_buy_v", "quote_v", "trades")}
    c = fields["c"]
    out: dict[str, Any] = {k: None for k in (*MICRO_NAMES, "friction_bps")}
    out.update({"n": 0 if c is None else int(c.size), "available": False,
                "missing_fields": [], "reasons": {}})
    if c is None or c.size < 30:
        out["reasons"]["*"] = f"needs >=30 bars, have {0 if c is None else c.size}"
        return out
    i = int(c.size - 1 if index is None else index)
    out["n"] = int(c.size)

    class _Bars:
        """Adapter: micro_alpha wants attributes, tests pass dict-like input."""
        pass

    bars = _Bars()
    # every field micro_alpha may read, as an attribute; absent ones stay
    # absent so the library's own `_arr` fallback applies
    for k, v in fields.items():
        if v is not None:
            setattr(bars, k, v)
    if fields["v"] is not None and fields["quote_v"] is None:
        px = fields["c"] if fields["c"].size == fields["v"].size else None
        if px is not None:
            bars.quote_v = px * fields["v"]

    def try_one(name: str, fn):
        try:
            v = fn()
        except Exception as exc:                       # one field, one reason
            out["reasons"][name] = f"{type(exc).__name__}: {str(exc)[:90]}"
            return None
        vf = _finite(v)
        if vf is None or (isinstance(v, float) and math.isnan(v)):
            out["reasons"][name] = "not finite on this tape"
            return None
        return round(vf, 6)

    if fields["taker_buy_v"] is None:
        out["missing_fields"].append("taker_buy_v")
        for k in ("ofi", "ofi_persist", "ofi_long", "vpin"):
            out["reasons"][k] = ("needs the exchange's taker-buy split "
                                "(taker_buy_v), which this tape omits")
    else:
        try:
            o = ofi(bars, i)
        except Exception as exc:
            out["reasons"]["ofi"] = f"{type(exc).__name__}: {str(exc)[:90]}"
            o = None
        if isinstance(o, dict):
            for k in ("ofi", "ofi_persist", "ofi_long"):
                vf = _finite(o.get(k))
                if vf is not None and not math.isnan(vf):
                    out[k] = round(vf, 6)
                else:
                    out["reasons"][k] = "not finite on this tape"
        out["vpin"] = try_one("vpin", lambda: vpin(bars, i))
    if fields["trades"] is None:
        out["missing_fields"].append("trades")
        out["reasons"]["hawkes"] = "needs per-bar trade counts (trades)"
    else:
        out["hawkes"] = try_one("hawkes", lambda: hawkes_branching(bars, i))
        out["size_skew"] = try_one("size_skew", lambda: size_skew(bars, i))
    out["kyle"] = (try_one("kyle", lambda: kyle_lambda(bars, i))
                   if fields["taker_buy_v"] is not None else None)
    out["amihud"] = try_one("amihud", lambda: amihud(bars, i))
    try:
        from .micro_alpha import friction_bps as _fr
        out["friction_bps"] = try_one("friction_bps", lambda: _fr(bars, i))
    except Exception as exc:
        out["reasons"]["friction_bps"] = f"{type(exc).__name__}: {str(exc)[:90]}"
    out["available"] = any(out.get(k) is not None for k in MICRO_NAMES)
    return out


# ─────────────────────────── lane state ───────────────────────────


def lane_state(tf: str, closes: list[float], round_trip_bps: float,
               atr: float = 0.0, price: float = 0.0,
               measured: dict | None = None,
               bar_minutes: float = 1.0) -> dict:
    """Can this horizon pay its own round trip? (``horizon.classify`` + σ)

    Kept separate from microstructure so a missing taker field can never
    make the tradability verdict read "unknown" — the two questions are
    independent and were wrongly fused into one ``try`` block.
    """
    from .horizon import classify
    sig = window_sigma_bps(tf, closes, atr=atr, price=price,
                           measured=measured, bar_minutes=bar_minutes)
    if not sig.get("ok"):
        out = classify(None, round_trip_bps)
        out["sigma_source"] = sig.get("reason")
        out["window_minutes"] = window_minutes(tf)
        return out
    out = classify(sig["sigma_bps"], round_trip_bps)
    out["sigma_source"] = sig.get("source")
    out["window_minutes"] = window_minutes(tf)
    return out


# ─────────────────────── the cross-panel audit ───────────────────────


def sync_check(lane: dict) -> dict:
    """Name every disagreement between the panels that describe one lane.

    ``lane`` is what the engine publishes for this (asset, tf): the card's
    ``tp_bps``/``sl_bps``, the regime block, the geometry block,
    magnitude and the microstructure. Each check is a comparison of two
    published numbers, so the result is a list of concrete contradictions
    (with both values and the sentence a user would read) rather than a
    score.

    A lane with no contradictions is the goal; a lane with any is a bug in
    the assembly, and this function is how the assembly proves it agrees
    with itself before it reaches the screen.
    """
    issues: list[dict] = []
    checks = 0

    def clash(kind: str, panel_a: str, a: Any, panel_b: str, b: Any,
              why: str) -> None:
        issues.append({"kind": kind, "a": {"panel": panel_a, "value": a},
                       "b": {"panel": panel_b, "value": b}, "why": why})

    geo = lane.get("geometry") or {}
    vb = lane.get("vol_barriers") or {}
    card_tp = _finite(lane.get("tp_bps"))
    card_sl = _finite(lane.get("sl_bps"))
    geo_tp = _finite(geo.get("tp_bps"))
    geo_sl = _finite(geo.get("sl_bps"))
    floor = _finite(geo.get("floor_bps") or lane.get("floor_bps"))

    # 1. the card's barriers vs the lane geometry's barriers
    if card_tp and geo_tp:
        checks += 1
        if abs(card_tp / geo_tp - 1.0) > 0.10:
            clash("barrier_mismatch", "card TP", round(card_tp, 2),
                  "lane geometry TP", round(geo_tp, 2),
                  "the same window publishes two different target distances")
    if card_sl and geo_sl:
        checks += 1
        if abs(card_sl / geo_sl - 1.0) > 0.10:
            clash("barrier_mismatch", "card SL", round(card_sl, 2),
                  "lane geometry SL", round(geo_sl, 2),
                  "the same window publishes two different stop distances")

    # 2. the vol-barrier telemetry vs the lane geometry
    vtp = _finite(vb.get("tp_bps"))
    if vtp and geo_tp:
        checks += 1
        if abs(vtp / geo_tp - 1.0) > 0.10:
            clash("barrier_mismatch", "VOL BARRIERS TP", round(vtp, 2),
                  "lane geometry TP", round(geo_tp, 2),
                  "the vol-barrier line is priced off a different volatility "
                  "than the lane's own σ")
    vsig = _finite(vb.get("sigma_bps"))
    gsig = _finite(geo.get("sigma_bps"))
    if vsig and gsig:
        checks += 1
        if abs(vsig / gsig - 1.0) > 0.10:
            clash("sigma_mismatch", "VOL BARRIERS σ", round(vsig, 2),
                  "window σ", round(gsig, 2),
                  "a per-bar ATR and a window σ were printed as the same unit")

    # 3. the floor verdict must match the numbers it is derived from
    if floor and card_tp and "floor_bps" in vb:
        checks += 1
        says_pays = bool(vb.get("ok"))
        really_pays = card_tp >= floor
        if says_pays != really_pays:
            clash("floor_verdict", "VOL BARRIERS ok", says_pays,
                  "TP vs floor", f"{card_tp:.1f}bp vs {floor:.1f}bp",
                  "the watch-only verdict contradicts its own arithmetic")

    # 5. the regime chip vs the card's own efficiency/drift readings
    rg = lane.get("regime") or {}
    if str(rg.get("state") or "").startswith("IMPULSE"):
        m = rg.get("metrics") or {}
        er = _finite(m.get("er30"))
        dz = _finite(m.get("drift_z"))
        checks += 1
        if er is not None and dz is not None and er < 0.50 and abs(dz) < 0.8:
            clash("regime_not_directional", "regime chip", rg.get("state"),
                  "measured ER/z", f"ER {er:.2f}, z {dz:+.2f}",
                  "an 'impulse' chip is being printed on a tape that is "
                  "neither efficient nor drifting")

    # 6. the side: nothing may call a direction and print an opposite chip
    side = int(lane.get("side") or 0)
    rr = lane.get("regime_conflict") or {}
    checks += 1
    if side and rr and int(rr.get("regime_wants") or 0) == -side:
        # this one is NOT an assembly bug: it is a real disagreement, and the
        # card is required to carry both facts. Flagged so the surface shows
        # the banner rather than a silent contradiction.
        issues.append({"kind": "regime_conflict", "severity": "explained",
                       "a": {"panel": "certified side", "value": side},
                       "b": {"panel": "regime chip",
                             "value": rr.get("state")},
                       "why": ("the side and the regime disagree; the card "
                               "must print both, with routing held")})

    # 7. microstructure: absent because a field is absent must SAY so
    micro = lane.get("micro") or {}
    if micro and micro.get("available") is False:
        checks += 1
        if not (micro.get("reasons") or micro.get("reason")):
            clash("silent_absence", "microstructure", "unavailable",
                  "reason", None,
                  "a panel is off with nothing on the card saying why")

    return {"ok": not [i for i in issues if i.get("severity") != "explained"],
            "checks": checks, "issues": issues}


def lane_contract(tf: str, side: int, entry: float, closes: list[float],
                  round_trip_bps: float, atr: float = 0.0,
                  measured: dict | None = None,
                  bar_minutes: float = 1.0) -> dict:
    """Everything one lane is entitled to print, derived once.

    This is the object the engine hands to the card builders so that the
    TP/SL line, the VOL BARRIERS line, the HORIZON line and the 2:1 geometry
    card are all views of the same arithmetic.
    """
    geo = geometry(tf, side, entry, closes, round_trip_bps, atr=atr,
                   measured=measured, bar_minutes=bar_minutes)
    state = lane_state(tf, closes, round_trip_bps, atr=atr, price=entry,
                       measured=measured, bar_minutes=bar_minutes)
    tape = tape_side(tf, closes, bar_minutes=bar_minutes)
    return {
        "tf": str(tf).lower(),
        "window_minutes": window_minutes(tf),
        "bar_minutes": float(bar_minutes),
        "round_trip_bps": round(float(round_trip_bps or 0.0), 2),
        "geometry": geo,
        "window_sigma_bps": geo.get("sigma_bps"),
        "window_sigma_source": geo.get("sigma_source"),
        "horizon": state,
        "target_clears_friction": bool(geo.get("pays")),
        # the window's own displacement, and whether the call agrees with it
        "tape": tape,
        "side_check": side_check(side, tape),
        "note": ("one window, one σ, one barrier pair — every panel prints "
                 "these numbers or says why it cannot"),
    }
