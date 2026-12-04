"""Market-state channels — emotion that is learned from SETTLED outcomes.

The defect this fixes (measured, 2026-12-04)
============================================
``app/emotion.py`` learns its 21 channel weights from the move since the
previous GRC. On 8 months of real 1-minute tape that target is noise: the
mean absolute 4-minute move of BTC is ~4 bps against a ~14 bps round trip,
so a channel can be "right" 55 % of the time on a quantity that never pays
for itself. The weights therefore describe *4-minute weather*, not whether
this market state precedes a trade that resolves.

What replaces it
================
Twelve MARKET-STATE channels, each one a measured statistic of the tape
that the direction model's own coefficient vector says carries sign:

========================  ================================================
``drift_z``               window drift in σ units (fade on this record)
``mom_w``                 lane momentum in σ units
``mom_4w``                4× lane momentum per unit dispersion
``up_frac``               share of window bars closing up
``er``                    Kaufman efficiency ratio
``range_pos``             close inside the window range, signed
``vwap_z``                distance from VWAP in σ
``vol_ratio``             volatility expansion (ATR14 / ATR240)
``rsi``                   Wilder RSI(14)
``ofi``                   taker-buy quote-volume imbalance (live only)
``trade_sz``              average trade size vs its day (live only)
``illiq``                 price impact per unit volume vs its day (live only)
========================  ================================================

Each channel is compressed to [-1, +1] **by its own measured scale**, and
contributes ``w_i · c_i`` to a state score. The weights ``w_i`` are learned
by the same reward rule the rest of the repo uses
(``w ← w · (1 + η·reward)``, renormalised, clamped), but the reward is the
sign of a **settled prediction** — the outcome the user is actually
scored on — not the next GRC's move. That is the difference between
fittings weather and fitting outcomes.

Honesty rules (the ones the tests pin)
--------------------------------------
* **No channel scores a settlement nobody decided.** The reward exists
  only for a settled lock with a stored channel snapshot; with no settled
  outcomes the weights stay uniform and ``updates == 0``.
* **Abstention is declared, never imputed.** A channel the feed cannot
  carry (no quote volume series) is reported ``unavailable`` with a cause,
  not as a neutral 0.0 that pretends to be a reading.
* **Cold-start learning decays to a floor.** ``ETA_COLD`` on the first
  updates (half-life 150 GRCs) so a fresh book can differentiate, then the
  floor rate. Both constants are shared with emotion/physics
  (``config.ETA_*``) rather than invented here.
* **The composite is clamped by construction.** Σ w·c with Σ w = 1 and
  c ∈ [-1,1] is inside [-1,1] — no rescaling that could turn a 0.2 into a
  displayed 0.6.

Why this is "more advanced emotion"
-----------------------------------
The 21-channel Ekman/Russell layout answers *what is the crowd feeling*;
it keeps doing that and keeps its panel. This module answers the question
that pays: *does this measured market state, historically, resolve the
way the seal needs it to* — and it learns that from settlements, per
(symbol, lane), with the accuracy of every channel published beside it.
"""
from __future__ import annotations

import math
import time

from .config import ETA_EMOTION, ETA_EMOTION_COLD

#: channel ids 1..12 in the published order (stable API for the UI row)
CHANNELS: tuple[tuple[int, str, str], ...] = (
    (1, "drift_z", "window drift t-stat (fade when positive on this tape)"),
    (2, "mom_w", "lane momentum in σ units"),
    (3, "mom_4w", "4× lane momentum per unit dispersion"),
    (4, "up_frac", "share of window bars closing up"),
    (5, "er", "Kaufman efficiency ratio over the window"),
    (6, "range_pos", "close inside the trailing high-low range, signed"),
    (7, "vwap_z", "distance from the window VWAP in σ"),
    (8, "vol_ratio", "volatility expansion: log(ATR14 / ATR240)"),
    (9, "rsi", "Wilder RSI(14), rescaled to ±1"),
    (10, "ofi", "taker-buy quote-volume imbalance (live feed only)"),
    (11, "trade_sz", "average trade size vs its one-day baseline"),
    (12, "illiq", "price impact per unit volume vs its one-day baseline"),
)
IDS: tuple[int, ...] = tuple(c[0] for c in CHANNELS)

#: per-channel compression gain — how many σ make a full ±1 reading.
#: Chosen so the 99th percentile of each feature on the measured tape maps
#: to ~1.0 (drift_z is already in σ; rsi is rescaled separately).
_GAIN = {"drift_z": 1.0 / 3.0, "mom_w": 1.0 / 3.0, "mom_4w": 1.0 / 3.0,
         "up_frac": 2.5, "er": 1.5, "range_pos": 1.0, "vwap_z": 1.0 / 2.0,
         "vol_ratio": 2.0, "rsi": 1.0 / 25.0, "ofi": 1.0, "trade_sz": 1.5,
         "illiq": 1.5}
#: sign convention: a channel's contribution is its reading * this sign,
#: so the panel prints what the number MEANS (drift_z fades; RSI high is a
#: fade too; volume expansion is risk-off). Measured coefficients decide
#: the direction at fit time; these defaults match the 2026-12-04 fit.
_SIGN = {"drift_z": -1, "mom_w": +1, "mom_4w": +1, "up_frac": -1,
         "er": +1, "range_pos": +1, "vwap_z": +1, "vol_ratio": +1,
         "rsi": +1, "ofi": -1, "trade_sz": -1, "illiq": +1}

W_LO, W_HI = 0.02, 0.25          # per-channel share bounds
ACC_SMOOTH = 0.90
COLD_HALFLIFE = 150.0
MIN_UPDATES_READ = 8             # below this the learned read is WARMING_UP


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _compress(name: str, x: float) -> float:
    """Bounded [-1,1] reading of one feature, by that feature's own scale."""
    if name == "rsi":
        return _clamp((float(x) - 50.0) / 25.0, -1.0, 1.0)
    g = _GAIN.get(name, 1.0)
    return math.tanh(g * float(x))


class MarketStateEmotion:
    """Per-(symbol, lane) learned read of the measured market state.

    The class is deliberately small: one weight vector, one accuracy
    vector, one update counter, all persisted by the caller (the engine
    already owns state files; this module never writes one).
    """

    def __init__(self) -> None:
        self.weights: dict[tuple[str, str], list[float]] = {}
        self.acc: dict[tuple[str, str], list[float]] = {}
        self.n: dict[tuple[str, str], int] = {}

    # ── state ─────────────────────────────────────────────────────────
    def _w(self, symbol: str, tf: str) -> list[float]:
        key = (symbol, tf)
        w = self.weights.get(key)
        if w is None or len(w) != len(IDS):
            w = [1.0 / len(IDS)] * len(IDS)
            self.weights[key] = w
        return w

    def _a(self, symbol: str, tf: str) -> list[float]:
        key = (symbol, tf)
        a = self.acc.get(key)
        if a is None or len(a) != len(IDS):
            a = [0.5] * len(IDS)
            self.acc[key] = a
        return a

    def load(self, rows: dict) -> None:
        """Restore persisted weights (``{ "BTC|tf1": [w…, a…, n] }``)."""
        for k, v in (rows or {}).items():
            try:
                sym, tf = str(k).split("|", 1)
                w = [float(x) for x in v[0]][:len(IDS)]
                a = [float(x) for x in v[1]][:len(IDS)]
                n = int(v[2])
            except (TypeError, ValueError, IndexError):
                continue
            if len(w) != len(IDS) or len(a) != len(IDS):
                continue
            tot = sum(w)
            if tot > 0:
                self.weights[(sym, tf)] = [x / tot for x in w]
                self.acc[(sym, tf)] = a
                self.n[(sym, tf)] = max(0, n)

    def dump(self) -> dict:
        return {f"{s}|{tf}": [list(self._w(s, tf)), list(self._a(s, tf)),
                              int(self.n.get((s, tf), 0))]
                for (s, tf) in self.weights}

    # ── read ──────────────────────────────────────────────────────────
    def compute(self, symbol: str, tf: str, feats: dict[str, float],
                *, missing: list[str] | None = None) -> dict:
        """The state read for one pass, with every channel's own basis."""
        missing = list(missing or [])
        w = self._w(symbol, tf)
        a = self._a(symbol, tf)
        n_upd = int(self.n.get((symbol, tf), 0))
        rows: list[dict] = []
        score_terms: list[float] = []
        avail_mass = 0.0
        for i, (cid, name, basis) in enumerate(CHANNELS):
            raw = float(feats.get(name, 0.0) or 0.0)
            if name in missing:
                rows.append({"id": cid, "name": name, "basis": basis,
                             "value": None, "reading": None,
                             "weight": round(w[i], 5),
                             "accuracy": round(a[i], 4),
                             "available": False,
                             "why": ("feed does not carry the series this "
                                     "channel measures — a declared gap, "
                                     "not a neutral reading")})
                continue
            reading = _compress(name, raw) * _SIGN.get(name, 1)
            term = w[i] * reading
            score_terms.append(term)
            avail_mass += w[i]
            rows.append({"id": cid, "name": name, "basis": basis,
                         "value": round(raw, 5),
                         "reading": round(reading, 4),
                         "weight": round(w[i], 5),
                         "accuracy": round(a[i], 4),
                         "available": True})
        # renormalise over what the feed could carry, so a missing channel
        # cannot dilute the read toward 0 (that would be an imputed neutral)
        score = (sum(score_terms) / avail_mass) if avail_mass > 1e-9 else 0.0
        score = _clamp(score, -1.0, 1.0)
        dominant = (max((r for r in rows if r["available"]),
                        key=lambda r: abs(r["weight"] * r["reading"]),
                        default=None))
        state = ("WARMING_UP" if n_upd < MIN_UPDATES_READ else
                 "bullish" if score > 0.10 else
                 "bearish" if score < -0.10 else "mixed")
        return {
            "available": True,
            "tf": tf,
            "score": round(score, 4),
            "side": (1 if score > 0.10 else -1 if score < -0.10 else 0),
            "state": state,
            "updates": n_upd,
            "learned_from": ("settled prediction outcomes; a channel's "
                             "weight moves only after a real lock settles"),
            "dominant": ({"id": dominant["id"], "name": dominant["name"],
                          "contribution": round(dominant["weight"]
                                                * dominant["reading"], 4)}
                         if dominant else None),
            "channels": rows,
            "measured_at": time.time(),
        }

    # ── learn ─────────────────────────────────────────────────────────
    def reward_update(self, symbol: str, tf: str,
                      snapshot: dict[str, float], *, won: bool,
                      eta: float | None = None,
                      magnitude: float = 1.0) -> dict:
        """One settled outcome → one multiplicative update.

        ``snapshot`` is the ``{channel name: reading}`` stored on the seal
        (so credit lands on the state that actually decided). ``won`` is
        the settled result; ``magnitude`` ∈ [0.3, 1.5] scales the lesson
        by R-multiple so a full-stop loss teaches more than a scratch.
        """
        key = (symbol, tf)
        n = int(self.n.get(key, 0))
        rate = max(float(eta if eta is not None else ETA_EMOTION),
                   ETA_EMOTION_COLD * 0.5 ** (n / COLD_HALFLIFE))
        w = self._w(symbol, tf)
        a = self._a(symbol, tf)
        outcome = 1.0 if won else -1.0
        mag = _clamp(float(magnitude), 0.3, 1.5)
        touched = 0
        for i, (_cid, name, _b) in enumerate(CHANNELS):
            try:
                c = float(snapshot.get(name, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if abs(c) < 1e-9:
                continue                    # no reading is not a miss
            correct = (1 if c > 0 else -1) == (1 if outcome > 0 else -1)
            a[i] = ACC_SMOOTH * a[i] + (1 - ACC_SMOOTH) * (1.0 if correct else 0.0)
            reward = mag if correct else -mag
            w[i] = _clamp(w[i] * (1.0 + rate * reward), W_LO, W_HI)
            touched += 1
        total = sum(w)
        if total > 0:
            for i in range(len(w)):
                w[i] /= total
        self.n[key] = n + 1
        return {"updates": n + 1, "rate": round(rate, 5),
                "channels_touched": touched}

    def status(self) -> dict:
        return {f"{s}|{tf}": {"weights": [round(x, 4) for x in w],
                              "updates": int(self.n.get((s, tf), 0))}
                for (s, tf), w in self.weights.items()}


#: module-level singleton — the engine owns one, exactly like emotions/physics
SYSTEM = MarketStateEmotion()


def snapshot_readings(read: dict) -> dict[str, float]:
    """The seal-time snapshot the learner needs (channel name → reading)."""
    return {r["name"]: float(r["reading"]) for r in read.get("channels") or []
            if r.get("available") and r.get("reading") is not None}


def reward_from_settlement(lock: dict) -> dict | None:
    """Turn a settled lock's stored state snapshot into one update payload."""
    ev = (lock or {}).get("evidence") or {}
    snap = ev.get("market_state") or {}
    readings = snap.get("readings") or {}
    if not readings:
        return None
    out = (lock.get("outcome") == "won")
    R = 1.0
    try:
        bps = float(lock.get("bps") or 0.0)
        sl_bps = float(lock.get("sl_bps") or 0.0)
        if sl_bps > 0:
            R = _clamp(abs(bps) / sl_bps, 0.3, 1.5)
    except (TypeError, ValueError):
        R = 1.0
    return {"symbol": str(lock.get("symbol")), "tf": str(lock.get("tf")),
            "snapshot": {str(k): float(v) for k, v in readings.items()},
            "won": bool(out), "magnitude": R}
