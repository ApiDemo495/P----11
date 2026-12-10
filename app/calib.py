"""Honest confidence: isotonic calibration of stated confidence → P(win).

The complaint this answers: "the card says 0.62 and the win rate is 0.54",
and its cousin "every asset's confidence hovers in the same narrow band".
Stated confidence is a *score* magnitude, not a probability.  Calibration
maps one to the other with the monotone (isotonic / PAV) fit the
calibration literature prescribes, and reports the three numbers that
prove whether the map is honest:

    Brier   mean (p − y)²  — 0.25 is a coin flip, lower is sharper
    ECE     mean |p − observed rate| over probability bins
    slope   reliability slope of y ~ logit(p); 1.0 perfect, <1 overconfident

Design rules (deliberate, from the walk-forward audit):

  * fit ONLY on settled, non-seeded ledger rows that carry a confidence —
    never on the live window being scored;
  * below `MIN_SAMPLES` the calibrator is an identity and says so
    (`source: "insufficient"`), so a fresh install cannot pretend;
  * pooled across assets/TFs when a single lane is thin, but a lane's own
    fit always wins once it has enough rows;
  * every observation is kept (bounded at `MAX_SAMPLES` per lane) so the
    map can be refitted as the regime moves — stale calibration is
    reported, never hidden.

The engine only ever *displays* `p_correct` and, when the map is real,
uses it to gate issuance.  Confidence itself is left to the fusion layer.
"""
from __future__ import annotations

import json
import math
import os
import threading

MIN_SAMPLES = 40
MAX_SAMPLES = 4000
STORE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "calibration.json")


def _brier(p, y) -> float:
    if not p:
        return float("nan")
    return sum((a - b) ** 2 for a, b in zip(p, y)) / len(p)


def _ece(p, y, bins: int = 10) -> float:
    if len(p) < 20:
        return float("nan")
    tot, n = 0.0, len(p)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, v in enumerate(p)
               if (lo <= v < hi) or (b == bins - 1 and v == hi)]
        if not idx:
            continue
        pm = sum(p[i] for i in idx) / len(idx)
        ym = sum(y[i] for i in idx) / len(idx)
        tot += abs(pm - ym) * len(idx)
    return tot / n


def _slope(p, y) -> float:
    """OLS slope of y on logit(p): 1.0 = calibrated, <1 = overconfident."""
    if len(p) < 30:
        return float("nan")
    xs, ys = [], []
    for a, b in zip(p, y):
        a = min(max(a, 1e-4), 1 - 1e-4)
        xs.append(math.log(a / (1 - a)))
        ys.append(b)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-12 else float("nan")


def isotonic_fit(x, y):
    """Pool-adjacent-violators. Returns (kx, ky) non-decreasing in y."""
    if x is None or y is None or len(x) == 0 or len(x) != len(y):
        return [], []
    pairs = sorted((float(p[0]), float(p[1])) for p in zip(x, y))
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    ws = [1.0] * len(ys)
    vy, vw, vx = [], [], []
    for i in range(len(ys)):
        cy, cw, cx = ys[i], ws[i], [xs[i]]
        while vy and cy < vy[-1]:
            py, pw, px = vy.pop(), vw.pop(), vx.pop()
            cy = (cy * cw + py * pw) / (cw + pw)
            cw += pw
            cx = px + cx
        vy.append(cy)
        vw.append(cw)
        vx.append(cx)
    kx = [float(sum(v) / len(v)) for v in vx]
    return kx, [float(v) for v in vy]


def isotonic_apply(kx, ky, x: float) -> float:
    if not kx:
        return float("nan")
    if x <= kx[0]:
        return ky[0]
    if x >= kx[-1]:
        return ky[-1]
    for i in range(1, len(kx)):
        if x <= kx[i]:
            span = kx[i] - kx[i - 1]
            f = 0.0 if span <= 0 else (x - kx[i - 1]) / span
            return ky[i - 1] + f * (ky[i] - ky[i - 1])
    return ky[-1]


class Calibrator:
    """Per (symbol, tf) isotonic calibrators with pooled fallback."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or STORE
        self._lock = threading.RLock()
        self._lanes: dict[str, list[list[float]]] = {}
        self._fits: dict[str, dict] = {}
        self.load()

    # ── persistence ──────────────────────────────────────────────────
    def load(self) -> None:
        try:
            with open(self.path) as f:
                raw = json.load(f)
            lanes = raw.get("lanes") if isinstance(raw, dict) else None
            if isinstance(lanes, dict):
                self._lanes = {str(k): [[float(a), float(b)] for a, b in v][-MAX_SAMPLES:]
                               for k, v in lanes.items() if isinstance(v, list)}
        except Exception:
            self._lanes = {}
        self._refit_all()

    def save(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump({"lanes": self._lanes,
                           "fits": {k: {"n": v["n"], "brier_raw": v["brier_raw"],
                                        "brier_iso": v["brier_iso"],
                                        "ece_iso": v["ece_iso"],
                                        "slope_raw": v["slope_raw"],
                                        "slope_iso": v["slope_iso"]}
                                    for k, v in self._fits.items()}},
                          f)
            return True
        except Exception:
            return False

    # ── fitting ──────────────────────────────────────────────────────
    @staticmethod
    def _key(symbol: str, tf: str) -> str:
        return f"{symbol}|{tf}"

    def _pooled(self, tf: str | None = None) -> list[list[float]]:
        rows: list[list[float]] = []
        for k, v in self._lanes.items():
            if tf and not k.endswith(f"|{tf}"):
                continue
            rows.extend(v)
        return rows

    def _fit(self, rows: list[list[float]]) -> dict | None:
        if len(rows) < MIN_SAMPLES:
            return None
        xs = [r[0] for r in rows]
        ys = [r[1] for r in rows]
        kx, ky = isotonic_fit(xs, ys)
        if not kx:
            return None
        p_iso = [isotonic_apply(kx, ky, x) for x in xs]
        # BEFORE = the published confidence taken at face value (that is
        # exactly the number the card prints today); AFTER = isotonic.
        p_raw = [min(max(x, 1e-4), 1 - 1e-4) for x in xs]
        base = float(sum(ys) / len(ys))
        return {
            "kx": kx, "ky": ky, "n": len(rows), "base_rate": base,
            "brier_raw": _brier(p_raw, ys), "brier_iso": _brier(p_iso, ys),
            "ece_iso": _ece(p_iso, ys), "slope_iso": _slope(p_iso, ys),
            "slope_raw": float("nan"),
        }

    def _refit_all(self) -> None:
        with self._lock:
            self._fits = {}
            for key in list(self._lanes):
                f = self._fit(self._lanes[key])
                if f:
                    self._fits[key] = f
            for tf in ("TF1", "TF2", "TF3", "TF4", "TF5"):
                rows = self._pooled(tf)
                f = self._fit(rows)
                if f:
                    self._fits[f"*|{tf}"] = f
            pooled = self._pooled(None)
            f = self._fit(pooled)
            if f:
                self._fits["*|*"] = f

    # ── public API ───────────────────────────────────────────────────
    def observe(self, symbol: str, tf: str, conf, won) -> None:
        """Add one settled sample. Non-finite confidences are ignored."""
        try:
            c = float(conf)
        except (TypeError, ValueError):
            return
        if not (0.0 < c <= 1.0):
            return
        key = self._key(symbol, tf)
        with self._lock:
            lane = self._lanes.setdefault(key, [])
            lane.append([round(c, 4), 1.0 if won else 0.0])
            if len(lane) > MAX_SAMPLES:
                del lane[:len(lane) - MAX_SAMPLES]
            f = self._fit(lane)
            if f:
                self._fits[key] = f

    def fit_for(self, symbol: str, tf: str) -> tuple[dict | None, str]:
        with self._lock:
            for key, src in ((self._key(symbol, tf), "lane"),
                             (f"*|{tf}", "pooled-tf"),
                             ("*|*", "pooled")):
                f = self._fits.get(key)
                if f:
                    return f, src
        return None, "insufficient"

    def apply(self, symbol: str, tf: str, conf) -> dict:
        """Confidence → P(this call wins). Never raises."""
        try:
            c = float(conf)
        except (TypeError, ValueError):
            return {"p": None, "source": "insufficient", "n": 0}
        f, src = self.fit_for(symbol, tf)
        if not f:
            return {"p": None, "source": src, "n": 0}
        # clamp to the observed range so extrapolation cannot invent a 99%
        p = isotonic_apply(f["kx"], f["ky"], min(max(c, 0.0), 1.0))
        return {"p": round(float(min(max(p, 0.02), 0.98)), 4),
                "source": src, "n": int(f["n"]),
                "base_rate": round(float(f["base_rate"]), 4),
                "brier_iso": round(float(f["brier_iso"]), 4),
                "slope": (None if math.isnan(f["slope_iso"])
                          else round(float(f["slope_iso"]), 3))}

    def telemetry(self, symbol: str | None = None, tf: str | None = None) -> dict:
        if symbol and tf:
            f, src = self.fit_for(symbol, tf)
        else:
            with self._lock:
                f, src = self._fits.get("*|*"), "pooled" if self._fits.get("*|*") else "insufficient"
        if not f:
            return {"source": "insufficient", "n": 0, "min_samples": MIN_SAMPLES,
                    "lanes": len(self._lanes)}
        return {
            "source": src, "n": int(f["n"]),
            "brier_raw": round(float(f["brier_raw"]), 4),
            "brier_iso": round(float(f["brier_iso"]), 4),
            "ece": (None if math.isnan(f["ece_iso"]) else round(float(f["ece_iso"]), 4)),
            "slope": (None if math.isnan(f["slope_iso"]) else round(float(f["slope_iso"]), 3)),
            "base_rate": round(float(f["base_rate"]), 4),
            "min_samples": MIN_SAMPLES, "lanes": len(self._lanes),
        }


# ═════════════════════════════════════════════════════════════════════
# WR TIER GATE (feature: abstention toggle, 2026-12-10)
#
# The five tier buttons (mandate_cfg.WR_TIERS) compare a CALIBRATED
# win probability against floors of 0.50–0.90.  Two rules make that
# comparison honest:
#
#   1. NEVER raw confidence.  `calibrated_win_prob()` walks a fixed
#      ladder: the R:R-conditioned TierCalibrator fit if its lane has
#      enough settled rows, else the (symbol, tf) isotonic map the app
#      already ships, else None — and None means WAIT with an honest
#      "calibration insufficient" note, never a silent pass.
#   2. A LOWER-CONFIDENCE-BOUND margin sits on top of whichever fit
#      answers (Wilson bound at z=1.0 ≈ 68% one-sided), so a 40-row
#      lane quoting 0.90 is reported at ~0.83 until the evidence
#      earns the number.  Fees are NOT haircut out of the probability
#      (a TP-first touch either happens or it does not); they enter
#      the gate through the geometry's net-EV check in
#      rr_geometry.tier_geometry() (breakeven_win_rate includes the
#      round trip).
# ═════════════════════════════════════════════════════════════════════

TIER_STORE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "tier_calibration.json")
TIER_MIN_SAMPLES = 30        # rows before a Tier lane is trusted
TIER_LCB_Z = 1.645           # one-sided ~95% Wilson safety margin
# Walk-forward receipt (backtest/results/tier_wf.md, first run): at
# z=1.0 the isotonic point still ran ~5-7pp hot against realized OOS
# wins, so every tier above Easy borrowed confidence it had not earned.
# z=1.645 widens the margin until the evidence earns the number.
TIER_PRIOR_MARGIN = 0.03     # haircut when only analytic/prior odds exist


def wilson_lcb(wins: float, n: float, z: float = TIER_LCB_Z) -> float:
    """Wilson score lower bound for a (possibly fractional) count.

    Conservative stand-in for a confidence interval: a lane with few
    rows reports a materially lower number than its point estimate,
    and the margin shrinks as n grows.  Clamped to [0, 1].
    """
    try:
        n = float(n)
        p = float(wins) / n if n > 0 else 0.0
    except (TypeError, ValueError):
        return 0.0
    if n <= 0:
        return 0.0
    p = min(max(p, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    rad = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return round(min(max((centre - rad) / denom, 0.0), 1.0), 4)


def _rr_bucket(r) -> str:
    """R:R lane bucket: exact to 2dp, with sub-1:1 folded together."""
    try:
        rr = float(r)
    except (TypeError, ValueError):
        rr = 2.0
    if rr < 1.0:
        return "lt1"
    return f"{round(rr, 2):g}"


class TierCalibrator:
    """R:R-conditioned second-stage calibrator for the WR tier gate.

    Lanes are keyed ``symbol|tf|R<bucket>`` with a fallback chain
    (lane → symbol|tf pooled across R → *|tf → *|*) so a thin
    geometry never invents precision: the first fit with enough rows
    answers, and `fit_for` reports which rung it used.  Each fit is
    the same isotonic map as `Calibrator`, then `apply` reports the
    Wilson LCB of the fitted rate — the number the tier buttons read.
    """

    def __init__(self, path: str | None = None) -> None:
        self.path = path or TIER_STORE
        self._lock = threading.RLock()
        self._lanes: dict[str, list[list[float]]] = {}
        self._fits: dict[str, dict] = {}
        self._seeded = False
        self._seed_rows = 0
        self.load()

    @staticmethod
    def _key(symbol: str, tf: str, r) -> str:
        return f"{symbol}|{tf}|R{_rr_bucket(r)}"

    def load(self) -> None:
        seeded_store = False
        try:
            with open(self.path) as f:
                raw = json.load(f)
            lanes = raw.get("lanes") if isinstance(raw, dict) else None
            if isinstance(lanes, dict):
                self._lanes = {str(k): [[float(a), float(b)]
                                        for a, b in v][-MAX_SAMPLES:]
                               for k, v in lanes.items()
                               if isinstance(v, list)}
            seeded_store = bool(raw.get("seeded")) \
                if isinstance(raw, dict) else False
        except (OSError, ValueError, TypeError, KeyError):
            self._lanes = {}
        # COLD START (user order 2026-12-10): a fresh deploy's live
        # store is EMPTY, so every tier answer would be "Calibration
        # insufficient" until 30 live rows settle per lane — days of
        # silence on bar 1.  Merge the walk-forward OOS backtest rows
        # as the baseline (hierarchical pooling + Wilson LCB shrink
        # thin lanes toward the pooled fits); live observes continue
        # updating online on top.  A store that already carries the
        # seeded flag holds the merged rows — never merge twice.
        if not seeded_store:
            self._merge_seed()
        self._refit_all()

    def _merge_seed(self) -> None:
        """Pre-seed lanes from `backtest/tier_wf.py`'s OOS settled rows.

        The artifact `backtest/results/tier_calibration_seed.json` is
        written by the walk-forward receipt run and keyed exactly like
        this store (`symbol|tf|R<bucket>`).  Seed rows go UNDER any
        live rows (most recent kept by the MAX_SAMPLES cap), so online
        observation always wins the tail.  Only the LIVE default store
        auto-merges; explicit `path=` callers (tests) stay isolated
        unless they set `TIER_SEED_PATH`.
        """
        default_store = (self.path == TIER_STORE)
        env_path = os.environ.get("TIER_SEED_PATH")
        if env_path:
            path = env_path
        elif default_store:
            path = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))),
                "backtest", "results", "tier_calibration_seed.json")
        else:
            return
        try:
            with open(path) as f:
                raw = json.load(f)
            lanes = raw.get("lanes") if isinstance(raw, dict) else None
            if not isinstance(lanes, dict) or not lanes:
                return
            seed = {str(k): [[float(a), float(b)] for a, b in v]
                    for k, v in lanes.items() if isinstance(v, list)}
        except (OSError, ValueError, TypeError, KeyError):
            return
        merged: dict[str, list] = {k: [list(r) for r in v]
                                   for k, v in seed.items()}
        for k, rows in self._lanes.items():
            merged.setdefault(k, []).extend(rows)
        self._lanes = {k: rows[-MAX_SAMPLES:] for k, rows in merged.items()}
        self._seeded = True
        self._seed_rows = sum(len(v) for v in seed.values())

    def save(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump({"lanes": self._lanes,
                           "seeded": bool(self._seeded)}, f)
            return True
        except (OSError, TypeError, ValueError):
            return False

    def _pooled(self, suffix: str) -> list[list[float]]:
        rows: list[list[float]] = []
        for k, v in self._lanes.items():
            if k.endswith(suffix):
                rows.extend(v)
        return rows

    @staticmethod
    def _fit(rows: list[list[float]]) -> dict | None:
        if len(rows) < TIER_MIN_SAMPLES:
            return None
        kx, ky = isotonic_fit([r[0] for r in rows], [r[1] for r in rows])
        if not kx:
            return None
        return {"kx": kx, "ky": ky, "n": len(rows),
                "base_rate": float(sum(r[1] for r in rows) / len(rows))}

    def _refit_all(self) -> None:
        with self._lock:
            self._fits = {}
            for key in list(self._lanes):
                f = self._fit(self._lanes[key])
                if f:
                    self._fits[key] = f

    def observe(self, symbol: str, tf: str, r, conf, won) -> None:
        """One settled (geometry, confidence, outcome) sample."""
        try:
            c = float(conf)
        except (TypeError, ValueError):
            return
        if not (0.0 < c <= 1.0):
            return
        key = self._key(symbol, tf, r)
        with self._lock:
            lane = self._lanes.setdefault(key, [])
            lane.append([round(c, 4), 1.0 if won else 0.0])
            if len(lane) > MAX_SAMPLES:
                del lane[:len(lane) - MAX_SAMPLES]
            f = self._fit(lane)
            if f:
                self._fits[key] = f

    def fit_for(self, symbol: str, tf: str, r) -> tuple[dict | None, str]:
        base = f"|{tf}|R{_rr_bucket(r)}"
        with self._lock:
            for key, src in ((self._key(symbol, tf, r), "tier-lane"),
                             (f"{symbol}|{tf}", "tier-pooled-r"),
                             (f"*|{tf}", "tier-pooled-tf"),
                             ("*|*", "tier-pooled")):
                f = self._fits.get(key)
                if f:
                    return f, src
            # suffix pools for keys we never fitted individually —
            # hierarchical: this (tf, R_bucket) across cells (the
            # bucket-scoped parent fit; runE's whole-store rung is
            # deliberately NOT here — it pre-empted the cell-specific
            # isotonic map and smeared every gate)
            for suffix, src in ((base, "tier-lane"),
                                (f"|{tf}", "tier-pooled-tf")):
                rows = self._pooled(suffix)
                f = self._fit(rows)
                if f:
                    return f, src
        return None, "insufficient"


def calibrated_win_prob(symbol: str, tf: str, r, conf, *,
                        calib: Calibrator | None = None,
                        tier_calib: TierCalibrator | None = None) -> dict:
    """The number the tier buttons read — calibrated, LCB'd, or None.

    Ladder (first rung with evidence answers):
      1. TierCalibrator fit at this R:R geometry (isotonic + Wilson LCB);
      2. the shipped (symbol, tf) isotonic `p_correct` + Wilson LCB;
      3. None — the caller must WAIT with an honest insufficient note
         (raw confidence is NEVER compared to a tier floor).
    """
    try:
        c = float(conf)
    except (TypeError, ValueError):
        return {"p": None, "source": "no-confidence", "n": 0}
    tc = tier_calib if tier_calib is not None else tier_calibrator()
    try:
        fit, src = tc.fit_for(symbol, tf, r)
    except Exception:  # noqa: BLE001 — calibration outage → conservative
        fit, src = None, "tier-error"
    if fit:
        p_iso = isotonic_apply(fit["kx"], fit["ky"],
                               min(max(c, 0.0), 1.0))
        p = wilson_lcb(p_iso * fit["n"], fit["n"])
        return {"p": p, "source": src, "n": int(fit["n"]),
                "point": round(float(min(max(p_iso, 0.0), 1.0)), 4),
                "raw": round(c, 4)}
    # fall back to the app's shipped isotonic map (confidence → P(win))
    try:
        base = (calib if calib is not None else calibrator()
                ).apply(symbol, tf, c)
    except Exception:  # noqa: BLE001
        base = {"p": None, "source": "error", "n": 0}
    if base.get("p") is not None and int(base.get("n") or 0) >= 30:
        n = int(base["n"])
        p = wilson_lcb(float(base["p"]) * n, n)
        return {"p": p, "source": f"isotonic-lcb:{base.get('source')}",
                "n": n, "point": float(base["p"]), "raw": round(c, 4)}
    return {"p": None,
            "source": str(base.get("source") or "insufficient"),
            "n": int(base.get("n") or 0), "raw": round(c, 4)}


_tier_default: TierCalibrator | None = None


def tier_calibrator() -> TierCalibrator:
    """Process-wide tier calibrator (engine + API share this one)."""
    global _tier_default
    if _tier_default is None:
        _tier_default = TierCalibrator()
    return _tier_default


_default: Calibrator | None = None


def calibrator() -> Calibrator:
    """Process-wide calibrator (the engine holds this one instance)."""
    global _default
    if _default is None:
        _default = Calibrator()
    return _default
