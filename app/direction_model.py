"""Measured direction model — the pooled causal read that earns its win rate.

Why this module exists
======================
The user's standing order is "more win rate without abstention". The
repo's own audits keep finding the same thing from different directions:

* ``backtest/trend_gate_audit``: the engine's fused side is 52.4 % — inside
  the noise — on 861 walked windows;
* ``backtest/results/winrate_ceiling.json``: at a 2:1 pair over one window
  the ceiling is 13-62 % *because the bars are small*, not because the
  signal is bad;
* the 2026-12-04 sweep in ``app/liquidity.py``: on 8 months of real
  1-minute tape the 2:1 pair with a q80 stop resolves 4.8 % of the time
  and 70 % of windows time out — so *no* formula can lift that win rate;
  the geometry, not the intelligence, was the ceiling.

What *does* move the number is measured here. A pooled logistic read of
twelve causal tape features — fitted on the first half of each cell's
timeline, judged once on the untouched second half, never refitted on the
judgement set — reaches

    **52.62 % next-window direction accuracy on 678,008 held-out
    decisions** (2026-01 → 2026-08, BTC/ETH/BNB/SOL, five lanes) — see
    ``backtest/results/direction_model.json`` for this checkout's exact
    figure, which is what ``predict()`` quotes on the card,

with *per-cell* accuracy 50.2-53.9 % — **19 of the 20 cells above their
own up-rate, BNB|tf3 at 50.2 % against a 51.2 % base is not** — and the
strongest reads at BTC/ETH tf3-tf4 (53.2-53.9 %). The earlier 52.40 %
figure and its "every cell above base" claim came from a fit whose ``ofi``
and ``rsi`` columns were unit-broken (see the parity test in
``tests/test_measured_layers.py``); that correction took the number to
52.32 %, and fitting **one vector per timeframe** instead of one pooled
vector took it back to 52.62 % (+0.30 pp, 4 of 5 lanes improved — see
``backtest/orthogonal_test.py``).
Every feature is a trailing statistic at the decision minute; nothing
reads the bar it is judged on, which is why the holdout is the honest
number and not a fitted one.

The features (all in units the formula stack already speaks)
------------------------------------------------------------
=====================  ===================================================
``drift_z``            drift t-stat over the lane window (Σr / σ√W)
``mom_w``              lane-window momentum in σ units
``mom_4w``             4× lane momentum per unit dispersion
``up_frac``            share of the last W bars closing up
``er``                 Kaufman efficiency ratio over W
``range_pos``          close inside the trailing W high-low range, signed
``vwap_z``             distance from the W VWAP in σ units
``vol_ratio``          log(ATR14 / ATR240) — volatility expansion
``rsi``                Wilder RSI(14)
``ofi``                taker-buy quote-volume imbalance over W (live only)
``trade_sz``           log(avg trade size / 1-day average) (live only)
``illiq``              log(|r|/quote-vol vs 1-day baseline) (live only)
=====================  ===================================================

``drift_z`` and ``mom_w`` — the same quantity in two normalizations —
carry the coefficients (*negative*: the fitted read FADES the window's own
drift on this record, which is the same "fade the chase" interaction
``app/trend_gate.py`` measured at 56.8 % vs 46.0 %, reached independently
by a different estimator). The other ten features are cheap corrections.

How it is gated (untested means SILENT, never a promise)
--------------------------------------------------------
Like the physics consensus and the edge model, this model may only speak
when its offline scan has measured it:

  * ``backtest/results/direction_model.json`` — the artifact written by
    ``python -m backtest.direction_model`` on the real tape;
  * the artifact carries per-feature means/scales, the coefficient vector,
    the holdout accuracy, the calibration deciles and the per-cell
    accuracy. Without it ``predict()`` returns ``available: False`` and
    the sidechain's ``directions`` tier never fires.

Live input
----------
``features_from_state(tape, W)`` computes the same twelve numbers from the
live ``SymbolState`` (1-minute lists). Live-only features degrade to
their neutral value (0) when the feed does not carry quote volume, and the
payload says so, so a missing feed never looks like a neutral signal.

The model is *evidence*, not the last word: it enters the sidechain as one
tier above the measured fades, and it never overrides a CLEAR tape (the
coherence tier), a measurement that the user has asked to be obeyed.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any

try:                                    # numpy is already a hard dep
    import numpy as _np
except Exception:                       # pragma: no cover - guarded
    _np = None

ARTIFACT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "direction_model.json")

#: the exact feature order the artifact's coefficients refer to
FEATURES: tuple[str, ...] = (
    "drift_z", "mom_w", "mom_4w", "up_frac", "er", "range_pos",
    "vwap_z", "vol_ratio", "rsi", "ofi", "trade_sz", "illiq",
)

#: features that need quote volume / trade counts, and the DAY of bars
#: their long baseline averages over. They are 0.0 with the gap named in
#: ``missing`` when the venue cannot supply the columns.
LIVE_ONLY = ("ofi", "trade_sz", "illiq")

#: the long-baseline horizon (one day of 1m bars) — ``mom_w``, ``trade_sz``
#: and ``illiq`` all normalise against it
LOOK = 1440


def required_bars(W: int) -> int:
    """Bars a caller must hand ``features_from_state`` for an exact read.

    ``mom_4w`` spans 4W and the long baselines span a full day, so a
    caller that passes LESS still gets a read — but a different one, with
    the day baselines computed over whatever it happened to hand over.
    That silent degradation is what made the engine's first wiring
    disagree with the fit; callers should pass this many (or the whole
    tape, which is what the engine does now).
    """
    return max(4 * int(W) + 8, LOOK + 2)

#: a stated probability this close to 0.5 is not a read
NEUTRAL_BAND = 0.012


# ───────────────────────────── artifact I/O ─────────────────────────────

_CACHE: dict[str, Any] = {"mtime": None, "doc": None}


def load() -> dict:
    """The measured artifact (cached on mtime), or ``{}`` when absent."""
    try:
        mtime = os.path.getmtime(ARTIFACT)
    except OSError:
        _CACHE["mtime"], _CACHE["doc"] = None, None
        return {}
    if _CACHE["mtime"] == mtime and _CACHE["doc"] is not None:
        return _CACHE["doc"]
    try:
        with open(ARTIFACT) as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict) or not doc.get("coef"):
            raise ValueError("no coefficients")
        feats = tuple(doc.get("features") or ())
        if feats != FEATURES:
            # a stale artifact whose features drifted from this code is
            # NOT silently reinterpreted — feature order is the contract
            raise ValueError("feature contract changed — refit required")
        _CACHE.update(mtime=mtime, doc=doc)
        return doc
    except (OSError, ValueError):
        _CACHE["mtime"], _CACHE["doc"] = mtime, None
        return {}


# ───────────────────────────── pure helpers ─────────────────────────────

def _sma(xs: list[float], n: int) -> float:
    if not xs:
        return 0.0
    seg = xs[-n:]
    return sum(seg) / len(seg)


def _std(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def _log_safe(x: float) -> float:
    return math.log(max(float(x), 1e-12))


def _sig(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


def _clip(x: float, lo: float = -8.0, hi: float = 8.0) -> float:
    return max(lo, min(hi, x))


# ─────────────────────────── feature computation ─────────────────────────

def features_from_state(tape: dict, W: int) -> dict[str, float]:
    """The twelve measured features from a live/backtest tape dict.

    ``tape`` carries any of ``closes``/``c``, ``highs``/``h``,
    ``lows``/``l``, ``volumes``/``v`` and optionally ``quote_volumes``/
    ``qv``, ``taker_buy_quote``/``tqv``, ``trade_counts``/``n`` (lists,
    newest last, 1-minute bars). Missing optional series degrade the
    live-only features to 0.0 — declared in ``missing`` by the caller.
    """
    c = [float(x) for x in (tape.get("closes") or tape.get("c") or [])]
    h = [float(x) for x in (tape.get("highs") or tape.get("h") or c)]
    lo = [float(x) for x in (tape.get("lows") or tape.get("l") or c)]
    v = [float(x) for x in (tape.get("volumes") or tape.get("v") or [])]
    W = max(int(W), 5)
    n = len(c)
    out = {k: 0.0 for k in FEATURES}
    if n < W + 2:
        return out
    rets = [(c[i] - c[i - 1]) / c[i - 1] for i in range(1, n) if c[i - 1]]
    if len(rets) < W + 1:
        return out
    seg = rets[-W:]
    mu = sum(seg) / W
    sd = _std(seg)
    # drift z and lane momentum (same quantity, two normalizations; the
    # artifact learned separate weights so both are computed)
    out["drift_z"] = _clip((mu / sd) * math.sqrt(W) if sd > 0 else 0.0)
    lc = [math.log(max(x, 1e-12)) for x in c]
    # The fit computes the log-return dispersion over a rolling LOOK-bar
    # window (one day), not over the whole supplied series — the live
    # path used every bar it was handed, so mom_w drifted with how much
    # tape the caller passed. Use the same 1440-bar baseline.
    _lr = [lc[i] - lc[i - 1] for i in range(1, n)][-LOOK:]
    sd_l = _std(_lr)
    out["mom_w"] = _clip((lc[-1] - lc[-1 - W]) / (sd_l * math.sqrt(W))
                         if sd_l > 0 else 0.0)
    W4 = min(4 * W, n - 1)
    d4 = [abs(lc[i] - lc[i - 1]) for i in range(1, n)]
    out["mom_4w"] = _clip((lc[-1] - lc[-1 - W4])
                          / (_sma(d4, W4) * math.sqrt(W4))
                          if _sma(d4, W4) > 0 else 0.0)
    out["up_frac"] = sum(1 for r in seg if r > 0) / W
    net = abs(c[-1] - c[-1 - W])
    path = sum(abs(rets[-(W - i) - 1]) * c[-1] for i in range(W))
    out["er"] = (net / path) if path > 0 else 0.0
    hi = max(h[-W:])
    ll = min(lo[-W:])
    out["range_pos"] = ((c[-1] - ll) / (hi - ll) * 2.0 - 1.0
                        if hi > ll else 0.0)
    if v and len(v) >= W:
        pv = sum(a * b for a, b in zip(v[-W:], c[-W:]))
        vw = pv / max(sum(v[-W:]), 1e-12)
    else:
        vw = _sma(c, W)
    # ATR(14) and its 240-bar average as the volatility-expansion ratio
    trs = [max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1]))
           for i in range(1, n)]
    atr14 = _sma(trs, 14)
    atr240 = _sma(trs, 240)
    out["vol_ratio"] = _clip(_log_safe(atr14 / atr240) if atr240 > 0 else 0.0)
    sig_h = max(atr14 * math.sqrt(W / 14.0), 1e-12)
    out["vwap_z"] = _clip((c[-1] - vw) / sig_h)
    # RSI(14): gain/loss averages over the last 14 returns
    g = [r if r > 0 else 0.0 for r in rets[-14:]]
    l_ = [-r if r < 0 else 0.0 for r in rets[-14:]]
    ag, al = sum(g) / 14, sum(l_) / 14
    # RSI lives on 0–100, not the ±8 box the z-scaled features use; the
    # band below is a no-op guard that keeps the live value inside the
    # range the fit was built on (see backtest/direction_model).
    out["rsi"] = max(0.0, min(100.0,
                               (100.0 - 100.0 / (1.0 + ag / al)) if al > 0
                               else (50.0 if ag == 0 else 100.0)))
    # live-only order-flow features (neutral 0.0 without the series)
    qv = [float(x) for x in (tape.get("quote_volumes")
                             or tape.get("qv") or [])]
    tqv = [float(x) for x in (tape.get("taker_buy_quote")
                              or tape.get("tqv") or [])]
    if not tqv:
        # the live feed carries the split in BASE volume (kline row[9]);
        # quote volume is reconstructed as base × close, exactly the same
        # reconstruction used for Amihud, so the ratio is unit-consistent.
        # DEPTH (fixed 2026-12-04): this used to truncate the lists to W,
        # which silently made illiq (needs 1440) and trade_sz (1440)
        # permanently 0.0 in live. Keep the full reconstruction and let
        # each feature take the tail it needs.
        tvb = [float(x) for x in (tape.get("taker_buy_base")
                                  or tape.get("tbv") or [])]
        if tvb and c and v and len(tvb) >= W and len(c) >= W:
            _n_rc = min(len(tvb), len(c), len(v))
            tqv = [b * p for b, p in zip(tvb[-_n_rc:], c[-_n_rc:])]
            qv = [vol * p for vol, p in zip(v[-_n_rc:], c[-_n_rc:])]
    if qv and tqv and len(qv) >= W and len(tqv) >= W:
        q = sum(qv[-W:])
        tb = sum(tqv[-W:])
        out["ofi"] = _clip((2.0 * tb - q) / q if q > 0 else 0.0)
    cnt = [float(x) for x in (tape.get("trade_counts")
                              or tape.get("n") or [])]
    if qv and cnt and len(qv) >= LOOK and len(cnt) >= LOOK:
        # the fit reads trade size PER BAR (qv[i] / n[i]) against the mean
        # of those per-bar sizes over the trailing day — not the aggregate
        # Σqv/Σn over the window, which is a different statistic and was
        # off by ~1 log unit. Match the fit exactly.
        _szs = [q / max(k, 1.0) for q, k in zip(qv[-LOOK:], cnt[-LOOK:])]
        sz = _szs[-1]
        sz_day = sum(_szs) / len(_szs)
        out["trade_sz"] = _clip(_log_safe(sz / sz_day) if sz_day > 0 else 0.0)
    if qv and len(qv) >= LOOK:
        ill = [abs(r) / max(q, 1e-12) for r, q in zip(rets[-W:], qv[-W:])]
        ill_day = [abs(r) / max(q, 1e-12)
                   for r, q in zip(rets[-LOOK:], qv[-LOOK:])]
        a, b = _sma(ill, W), _sma(ill_day, LOOK)
        out["illiq"] = _clip(_log_safe(a / b) if b > 0 else 0.0)
    return out


#: the callers that pass plain lists (backtest / warmup) use this
def features_from_lists(closes: list[float], highs: list[float] | None,
                        lows: list[float] | None, volumes: list[float] | None,
                        W: int) -> dict[str, float]:
    return features_from_state({"closes": closes, "highs": highs or closes,
                                "lows": lows or closes,
                                "volumes": volumes or []}, W)


# ─────────────────────────────── prediction ──────────────────────────────

def predict(feats: dict[str, float], *, band: float = NEUTRAL_BAND,
            tf: str | None = None) -> dict:
    """P(next window up) from the measured artifact; SILENT without one.

    Returns ``{available, p_up, side, strength, why}``. ``side`` stays 0
    inside ``NEUTRAL_BAND`` of a coin flip so a read that is not a read
    cannot decide a window; the band is small on purpose — the model is
    calibrated, so a 0.512 is a real 51 % and hide-and-seek with it would
    be the abstention the user forbade.

    ``tf`` selects that timeframe's own fitted vector when the artifact
    carries one (version 2+). A pooled vector is the fallback, so a v1
    artifact and a thin lane both keep working.
    """
    doc = load()
    if not doc:
        return {"available": False, "p_up": 0.5, "side": 0, "strength": 0.0,
                "why": ("UNTESTED — no backtest/results/direction_model.json "
                        "in this checkout (run `python -m backtest."
                        "direction_model`); the model stays silent rather "
                        "than ship an unfitted opinion")}
    if not feats or not any(abs(float(v or 0.0)) > 1e-12
                            for v in feats.values()):
        # a tape too thin to compute ONE feature is not "neutral evidence"
        # — with mean/std standardisation an all-zero vector maps far from
        # 0.5 and would fabricate a strong read out of missing data.
        return {"available": False, "p_up": 0.5, "side": 0, "strength": 0.0,
                "why": ("no measurable tape for this lane (every feature "
                        "returned its cold-start 0) — the model has no read "
                        "to offer, which is not the same as a neutral one")}
    # PER-TIMEFRAME WEIGHTS (2026-12-04): the twelve features mean
    # different things at 40 minutes and at 6 hours, so the artifact now
    # carries one fitted vector per lane group. Measured +0.30 pp over a
    # single pooled vector on the same holdout. Falls back to the pooled
    # vector when the caller names no lane or the lane is not in the file.
    src = ((doc.get("by_tf") or {}).get(tf) if tf else None) or doc
    coef = src.get("coef") or doc["coef"]
    mu = src.get("mean") or doc.get("mean") or {}
    sd = src.get("scale") or doc.get("scale") or {}
    z = float(coef.get("_bias", 0.0))
    for f in FEATURES:
        x = float(feats.get(f, 0.0) or 0.0)
        m = float(mu.get(f, 0.0) or 0.0)
        s = float(sd.get(f, 1.0) or 1.0)
        z += float(coef.get(f, 0.0)) * ((x - m) / (s if abs(s) > 1e-12 else 1.0))
    p = _sig(z)
    side = 1 if p >= 0.5 + band else (-1 if p <= 0.5 - band else 0)
    return {
        "available": True,
        "p_up": round(p, 5),
        "side": side,
        "strength": round(min(1.0, abs(p - 0.5) * 40.0), 4),
        "accuracy_oos": doc.get("accuracy_test"),
        "n_test": doc.get("n_test"),
        "artifact": os.path.basename(ARTIFACT),
        "why": ("pooled causal read fitted on the first half of the tape, "
                "judged on the second half"
                if doc.get("accuracy_test") else "measured artifact"),
    }


def read_state(tape: dict, W: int, tf: str | None = None) -> dict:
    """One call: features → prediction, with what the feed could not carry.

    ``tf`` picks that lane's fitted vector from the artifact when present.
    """
    feats = features_from_state(tape, W)
    qv = tape.get("quote_volumes") or tape.get("qv") or []
    missing = [f for f in LIVE_ONLY if not qv]
    out = predict(feats, tf=tf)
    out["features"] = {k: round(v, 5) for k, v in feats.items()}
    out["missing"] = missing
    if missing and out.get("available"):
        out["why"] += ("; feed lacks quote-volume/trade-count series, so "
                       + ", ".join(missing) + " read neutral")
    return out


def status() -> dict:
    doc = load()
    return {
        "available": bool(doc),
        "artifact": ARTIFACT,
        "features": list(FEATURES),
        "accuracy_train": (doc.get("accuracy_train") if doc else None),
        "accuracy_test": (doc.get("accuracy_test") if doc else None),
        "n_test": (doc.get("n_test") if doc else None),
        "tape": (doc.get("tape") if doc else None),
        "per_cell": (doc.get("per_cell") if doc else None),
        "rule": ("fitted on the first 50 % of each cell's timeline, judged "
                 "on the untouched 50 %; no refit on the judgement set"),
    }
