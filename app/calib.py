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
from .silence import record as _silence_rec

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
        clean = [r for r in rows
                 if r and len(r) >= 2
                 and isinstance(r[0], (int, float))
                 and math.isfinite(r[0]) and 0.0 < float(r[0]) <= 1.0]
        if len(clean) < MIN_SAMPLES:
            return None
        xs = [float(r[0]) for r in clean]
        ys = [float(r[1]) for r in clean]
        kx, ky = isotonic_fit(xs, ys)
        if not kx:
            return None
        rows = clean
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
#      answers (Wilson z=1.645 ≈ 95% one-sided; z=2.05 ≈ 98% for
#      ok/hard/extreme — final precision pass), MINUS the measured
#      out-of-fold upper-tail bias Δ(p), so a 40-row lane quoting
#      0.90 is reported at ~0.80 until the evidence earns the number.  Fees are NOT haircut out of the probability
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


#: FINAL PRECISION PASS (user order 2026-12-10): the upper tail ran
#: 5-12pp hot because an in-sample isotonic map overfits its own
#: sparse top decile (live quoted 0.9723 where OOS realized ~0.80).
#: Three surgical corrections, all measured out-of-fold:
#:   1. every fit reports an OOF upper-tail bias Δ(p) for p >= 0.70,
#:      subtracted before the tier gate ever sees the number (a runT
#:      trial lowered the line to 0.60 — it starved easy/normal take
#:      density, collapsed wait coverage to 73.8% and moved no tier
#:      WR up, so the ordered 0.70 stands);
#:   2. ok/hard/extreme gate on a stricter Wilson bound (z = 2.05,
#:      ~98% one-sided) while easy/normal keep z = 1.645;
#:   3. thin (symbol, tf) lanes stop fragmenting to n = 5 — the
#:      hierarchical rung pools the whole (r_bucket, regime_family)
#:      bin at N >= 200 before any tf-wide pool is consulted.
TIER_LCB_Z_STRICT = 2.05         # ok_ok / hard / extreme (~98% one-sided)
BUCKET_POOL_MIN = 200            # (r_bucket, regime) pooled-bin minimum
BETA_MIN_ROWS = 200              # Beta calibration only on pooled bins
OOF_MIN_ROWS = 40                # below this, no OOF claims are made
OOF_FOLDS = 5                    # blocked (chronological) folds
DELTA_MIN_BIN = 8                # OOF samples before a decile speaks
OOF_UPPER_P = 0.70               # bias is measured in the upper deciles
                                # (ordered; runT's 0.60 trial regressed
                                # density + coverage — see header note)

# ── CLOSED-LOOP EMPIRICAL CUTOFF SOLVER (mandate 2026-12-10) ──────────
#: Instead of trusting the isotonic quote (p=0.97 that realized ~80%),
#: each tier solves (τ_T, R_T) directly on the walk's calibration
#: rows: the minimum composite score threshold τ and maximum barrier
#: ratio R whose HELD-OUT realized win rate clears T + 0.025 — the
#: +2.5pp safety margin so out-of-sample test runs clear T on every
#: seed.  The deployed gate is then literally `score ≥ τ ∧ R ≤ R_T`,
#: backed by the empirical Wilson LCB (z = 2.05) the solve reports.
CUTOFF_MARGIN = 0.025            # +2.5pp over the tier floor
CUTOFF_MIN_N = 20                # rows a deployed τ must have selected
CUTOFF_TRAIN_MIN = 8             # per-fold train selection minimum
CUTOFF_OOF_MIN = 12              # pooled held-out rows an OOS claim needs
CUTOFF_FOLDS = 5                 # blocked folds over walk order
CUTOFF_WALK_MAX = 8000           # walk-order ring (rows carry R)
#: Structure-scoped stage-2 solve (mandate item 2): only hard/extreme
#: (target ≥ 0.80) may fall back to a cross-symbol same-TF pool —
#: their mandate structure IS tf-scoped (tf1-3 alignment / top-decile
#: MTF).  Easy/normal/ok must solve on their own walk rows or keep
#: warm-up teaching: an early pool gate collapses their enforced WR
#: to the whole-population level (receipt run1f: seeded ok 57.1% vs
#: run1's late-gated 78.6%).
CUTOFF_TF_POOL_MIN_TARGET = 0.80


def lcb_z_for_target(target) -> float:
    """Wilson z for a tier floor: strict above Easy/Normal."""
    try:
        t = float(target)
    except (TypeError, ValueError):
        return TIER_LCB_Z
    return TIER_LCB_Z_STRICT if t >= 0.70 - 1e-9 else TIER_LCB_Z


def _solve3(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting (3x3); None if singular."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    n = 3
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r == col:
                continue
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    try:
        return [m[i][n] / m[i][i] for i in range(n)]
    except ZeroDivisionError:
        return None


def _beta_fit(rows: list, iters: int = 15) -> tuple[float, float, float] | None:
    """3-parameter Beta calibration (log s, log(1-s), intercept) by IRLS.

    Smooth, monotone-by-construction alternative to the stepwise PAVA
    map: eta = b0 + b1·log(s) + b2·log(1−s), fitted binomially.  Any
    non-monotone or divergent solution is REFUSED (returns None) — the
    isotonic map then carries the fit alone; a bad smooth map must
    never degrade an honest step function.
    """
    xs: list[tuple[float, float]] = []
    ys: list[float] = []
    for r in rows:
        try:
            s = min(max(float(r[0]), 1e-4), 1 - 1e-4)
            y = 1.0 if float(r[1]) else 0.0
        except (TypeError, ValueError, IndexError):
            return None
        xs.append((math.log(s), math.log(1.0 - s)))
        ys.append(y)
    n = len(xs)
    # availability (N >= 200) is gated by the callers; folds train on
    # ~80% of a pooled bin, so the fit itself only needs OOF_MIN_ROWS
    if n < OOF_MIN_ROWS:
        return None
    my = min(max(sum(ys) / n, 1e-3), 1 - 1e-3)
    beta = [math.log(my / (1.0 - my)), 0.0, 0.0]
    for _ in range(iters):
        h = [[0.0] * 3 for _ in range(3)]
        g = [0.0] * 3
        for (f1, f2), y in zip(xs, ys):
            eta = min(max(beta[0] + beta[1] * f1 + beta[2] * f2, -30.0), 30.0)
            p = 1.0 / (1.0 + math.exp(-eta))
            w = max(p * (1.0 - p), 1e-8)
            resid = y - p
            phi = (1.0, f1, f2)
            for i in range(3):
                g[i] += phi[i] * resid
                for j in range(3):
                    h[i][j] += w * phi[i] * phi[j]
        for i in range(3):
            h[i][i] += 1e-6
        step = _solve3(h, g)
        if step is None:
            return None
        beta = [beta[i] + step[i] for i in range(3)]
        if max(abs(x) for x in beta) > 30.0:
            # separation: the binomial MLE does not exist (coefficients
            # run away) — refuse rather than ship a diverged map
            return None
        if max(abs(x) for x in step) < 1e-8:
            break
    b0, b1, b2 = beta
    if not all(math.isfinite(v) for v in (b0, b1, b2)):
        return None
    if b1 < 0.0 or b2 > 0.0:          # non-monotone in s -> refuse
        return None
    if max(abs(b0), abs(b1), abs(b2)) > 30.0:
        return None
    return (b0, b1, b2)


def _beta_apply(params: tuple[float, float, float], s: float) -> float:
    b0, b1, b2 = params
    s = min(max(float(s), 1e-4), 1 - 1e-4)
    eta = min(max(b0 + b1 * math.log(s) + b2 * math.log(1.0 - s),
                  -30.0), 30.0)
    return 1.0 / (1.0 + math.exp(-eta))


def _upper_deltas(ps: list[float], ys: list[float]) -> list[tuple]:
    """OOF upper-tail optimism Δ(p) = max(0, p̂ − realized), p ≥ 0.70.

    Per-decile when the fold evidence supports it (≥ DELTA_MIN_BIN
    samples), pooled across the upper region otherwise; no claim when
    the sample cannot back one (returns [] → the gate loses nothing
    but its correction).
    """
    deltas: list[tuple] = []
    for lo, hi in ((0.70, 0.80), (0.80, 0.90), (0.90, 1.01)):
        idx = [i for i, p in enumerate(ps) if lo <= p < hi]
        if len(idx) >= DELTA_MIN_BIN:
            mp = sum(ps[i] for i in idx) / len(idx)
            my = sum(ys[i] for i in idx) / len(idx)
            if mp > my:
                deltas.append((lo, hi, round(mp - my, 4)))
    if not deltas:
        idx = [i for i, p in enumerate(ps) if p >= OOF_UPPER_P]
        if len(idx) >= DELTA_MIN_BIN:
            mp = sum(ps[i] for i in idx) / len(idx)
            my = sum(ys[i] for i in idx) / len(idx)
            if mp > my:
                deltas.append((OOF_UPPER_P, 1.01, round(mp - my, 4)))
    return deltas


def _delta_at(deltas, p: float) -> float:
    for lo, hi, d in deltas or ():
        if lo <= p < hi:
            return float(d)
    return 0.0


def _oof_assess(rows: list, *, allow_beta: bool
                ) -> tuple[float, list[tuple], tuple | None]:
    """Blocked k-fold out-of-fold assessment of a fit on `rows`.

    Returns (w_beta, deltas, beta_params): every row is scored by a
    map that never saw it (walk-forward order preserved — folds are
    contiguous blocks, never shuffled), the Beta/isotonic blend weight
    comes from OOF Brier (the smoother map earns its weight only by
    predicting held-out rows better), and the upper-tail bias is
    measured on those same held-out predictions.
    """
    n = len(rows)
    if n < OOF_MIN_ROWS:
        return 0.0, [], None
    beta_full = _beta_fit(rows) if (allow_beta and n >= BETA_MIN_ROWS) \
        else None
    k = OOF_FOLDS
    chunk = n // k
    if chunk < 4:
        return 0.0, [], None
    p_iso: list[float] = []
    p_beta: list[float] = []
    ys: list[float] = []
    beta_ok = beta_full is not None
    for i in range(k):
        lo = i * chunk
        hi = n if i == k - 1 else (i + 1) * chunk
        te, tr = rows[lo:hi], rows[:lo] + rows[hi:]
        if not te or len(tr) < 10:
            return 0.0, [], None
        kx, ky = isotonic_fit([r[0] for r in tr], [r[1] for r in tr])
        bf = _beta_fit(tr) if beta_ok else None
        if beta_ok and bf is None:
            beta_ok = False
        for r in te:
            s = min(max(float(r[0]), 1e-4), 1 - 1e-4)
            p_iso.append(isotonic_apply(kx, ky, s))
            p_beta.append(_beta_apply(bf, s) if bf else 0.0)
            ys.append(1.0 if r[1] else 0.0)
    w = 0.0
    if beta_ok and len(p_beta) == len(ys):
        b_iso = sum((a - y) ** 2 for a, y in zip(p_iso, ys)) / len(ys)
        b_beta = sum((a - y) ** 2 for a, y in zip(p_beta, ys)) / len(ys)
        denom = b_iso + b_beta
        w = (b_iso / denom) if denom > 1e-12 else 0.5
        w = min(max(w, 0.0), 1.0)
        blended = [w * b + (1.0 - w) * a for a, b in zip(p_iso, p_beta)]
    else:
        beta_ok = False
        blended = p_iso
    deltas = _upper_deltas(blended, ys)
    return (w, deltas, beta_full if beta_ok else None)


def _cutoff_select(pairs: list[tuple[float, float]],
                   target: float, min_n: int
                   ) -> tuple[float, int, int] | None:
    """Minimum score threshold whose selection clears T + margin.

    ``pairs`` = [(score, won)] on the rows the solve may fit on.
    Thresholds are tried ascending, so the first hit IS the minimum
    τ; the selection must also carry at least ``min_n`` rows (a τ
    that certifies three lucky trades certifies nothing).
    """
    if not pairs:
        return None
    need = float(target) + CUTOFF_MARGIN - 1e-12
    for tau in sorted({s for s, _ in pairs}):
        sel = [(s, w) for s, w in pairs if s >= tau - 1e-12]
        if len(sel) < min_n:
            # ascending τ only shrinks the selection from here
            break
        wins = sum(1 for _, w in sel if w)
        if wins / len(sel) >= need:
            return (tau, len(sel), wins)
    return None


def solve_empirical_cutoff(walk_rows: list, target: float,
                           ladder: tuple | list) -> dict | None:
    """Solve (τ_T, R_T) for one tier on the walk's calibration rows.

    ``walk_rows`` = [(score, r, won)] in walk order; ``ladder`` the
    tier's own rungs (any order).  For R_T from the widest rung
    downward: rows at ladder rungs ≤ R_T form the candidate pool;
    a blocked-fold pass measures the SELECT-ON-TRAIN, EVALUATE-ON-
    HELD-OUT win rate of the τ procedure (the mandate's "on
    walk-forward calibration folds"); R_T is accepted only when the
    pooled held-out WR clears T + 0.025.  The deployed τ is the
    minimum threshold meeting the margin on the full pool (n ≥ 20),
    and the result carries its empirical Wilson LCB (z = 2.05) as
    the backing statistic.  None → the caller waits/warm-ups; a
    cutoff is never invented from rows that cannot back it.
    """
    try:
        t = float(target)
        rungs = tuple(sorted({round(float(x), 4) for x in ladder
                              if float(x) > 0}, reverse=True))
    except (TypeError, ValueError):
        return None
    if not rungs:
        return None
    eligible_all = [(float(s), round(float(rr), 4), 1.0 if w else 0.0)
                    for s, rr, w in walk_rows
                    if rr is not None and any(
                        abs(float(rr) - rg) <= 1e-9 for rg in rungs)]
    for r_top in rungs:                       # widest R_T first
        eligible = [row for row in eligible_all if row[1] <= r_top + 1e-9]
        if len(eligible) < CUTOFF_MIN_N:
            break                            # tighter rungs are thinner
        # blocked-fold OOS evaluation of the τ procedure
        n = len(eligible)
        chunk = max(1, n // CUTOFF_FOLDS)
        oos_w = oos_n = solved_folds = 0
        for i in range(CUTOFF_FOLDS):
            lo = i * chunk
            hi = n if i == CUTOFF_FOLDS - 1 else (i + 1) * chunk
            te, tr = eligible[lo:hi], eligible[:lo] + eligible[hi:]
            if not te or len(tr) < 2 * CUTOFF_TRAIN_MIN:
                continue
            sol = _cutoff_select([(s, w) for s, _, w in tr],
                                 t, CUTOFF_TRAIN_MIN)
            if sol is None:
                continue
            tau_k = sol[0]
            solved_folds += 1
            for s, _, w in te:
                if s >= tau_k - 1e-12:
                    oos_n += 1
                    oos_w += int(w)
        if solved_folds < 3 or oos_n < CUTOFF_OOF_MIN:
            continue
        oos_wr = oos_w / oos_n
        if oos_wr < t + CUTOFF_MARGIN - 1e-12:
            continue
        dep = _cutoff_select([(s, w) for s, _, w in eligible],
                             t, CUTOFF_MIN_N)
        if dep is None:
            continue
        tau, dn, dw = dep
        lcb = wilson_lcb(dw, dn, TIER_LCB_Z_STRICT)
        return {"tau": round(float(tau), 4), "r_max": float(r_top),
                "n": dn, "wins": dw, "wr": round(dw / dn, 4),
                "oos_n": oos_n, "oos_wins": oos_w,
                "oos_wr": round(oos_wr, 4),
                "lcb": round(float(lcb), 4),
                "lcb_ok": bool(lcb >= t - 1e-12),
                "margin": CUTOFF_MARGIN, "target": t,
                "folds": solved_folds,
                "n_candidates": len(eligible_all),
                "note": (f"held-out WR {oos_wr:.1%} ≥ "
                         f"{t + CUTOFF_MARGIN:.1%} over "
                         f"{solved_folds} blocked folds · τ={tau:g} "
                         f"selects n={dn} (WR {dw / dn:.1%}, "
                         f"Wilson LCB {lcb:.3f} @ z=2.05)")}
    return None


def _rr_bucket(r) -> str:
    """R:R lane bucket: exact to 2dp, with sub-1:1 folded together."""
    try:
        rr = float(r)
    except (TypeError, ValueError):
        rr = 2.0
    if rr < 1.0:
        return "lt1"
    return f"{round(rr, 2):g}"


def _tier_row(r) -> list | None:
    """Parse a stored tier row: [conf, win], [conf, win, regime], or
    the closed-loop layout [conf, win, regime, R] (R = the exact
    barrier ratio the row settled at — the empirical cutoff solver
    needs per-row geometry; legacy rows without R stay valid for the
    isotonic fit and are simply excluded from cutoff solves)."""
    try:
        out: list = [round(float(r[0]), 4), 1.0 if float(r[1]) else 0.0]
        fam = r[2] if len(r) > 2 else None
        if fam is not None and str(fam):
            out.append(str(fam))
        elif len(r) > 3:
            out.append("")          # explicit slot so R keeps index 3
        if len(r) > 3 and r[3] is not None:
            rr = float(r[3])
            if rr > 0:
                out.append(round(rr, 4))
        # closed-loop composite score S (5th slot) — only when the
        # row already carries R at index 3, else the layout would shift
        if len(out) >= 4 and len(r) > 4 and r[4] is not None:
            ss = float(r[4])
            if ss > 0:
                out.append(round(ss, 4))
        return out
    except (TypeError, ValueError, IndexError):
        return None


def _row_r(row: list) -> float | None:
    """The exact R a stored tier row settled at (None for legacy)."""
    try:
        if len(row) >= 4 and row[3] is not None:
            rr = float(row[3])
            return rr if rr > 0 else None
    except (TypeError, ValueError, IndexError):
        return None
    return None


def _row_s(row: list) -> float | None:
    """The composite edge score S a row settled with (None = legacy).

    S = the confidence composite (isotonic × Wilson-LCB quote the
    row's confidence already carries) — the mandate's ranking score
    for the empirical cutoff solve.  The structure factors
    (tf1-tf3 confluence share, extreme top-decile alignment) were
    measured ANTI-correlated on the receipt walk (structure-clean
    realized 76-84% vs pooled 85.7% at extreme), so structure stays
    enforced as gate FILTERS, not as rank weights.  Legacy rows
    without S fall back to their raw confidence in ``cutoff_for``.
    """
    try:
        if len(row) >= 5 and row[4] is not None:
            s = float(row[4])
            return s if s > 0 else None
    except (TypeError, ValueError, IndexError):
        return None
    return None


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
        # rev-stamped pool-fit cache + throttled OOF assessment cache
        # (the OOF/Beta pass is too expensive to redo on every observe;
        #  it refreshes when a bin grows by ≥20% or ≥20 rows)
        self._rev = 0
        self._pcache: dict[tuple, tuple] = {}
        self._assess: dict[tuple, tuple] = {}
        # walk-order rows (score, R, won) for the empirical cutoff
        # solver + rev-stamped cutoff cache; _walk_meta carries the
        # (symbol, tf) of each walk row so the solver can scope its
        # pool to the requesting cell or pool a rare lane across
        # symbols (see cutoff_for's two-stage solve); _pool is the
        # optional frozen cross-symbol receipt rows (TIER_POOL_PATH)
        # that stage 2 may consult for structure tiers
        self._walk: list[list] = []
        self._walk_meta: list[tuple[str, str]] = []
        self._pool: list[tuple[list, str, str]] = []
        # per-lane count of merged seed rows sitting at the FRONT of
        # each lane — the cutoff walk skips them so the walk-forward
        # solve stays in-run (seeded lanes still answer p_base and
        # the fits from slot 1; see _rebuild_walk)
        self._seed_counts: dict[str, int] = {}
        self._cutoff_cache: dict[tuple, tuple] = {}
        self.load()
        self._rebuild_walk()

    def _rebuild_walk(self) -> None:
        """Seed the walk-order ring from the stored lanes (boot state).

        Lane-dict order is not chronological, but seed rows are all
        pre-live anyway — the folds treat them as one earlier block,
        which is exactly what they are.
        """
        walk: list[list] = []
        meta: list[tuple[str, str]] = []
        for key in sorted(self._lanes):
            # lane keys are "symbol|tf|R<bucket>" — split on BOTH
            # separators (partition would leave "tf|R…" as the tf)
            parts = key.split("|")
            sym = parts[0]
            tf = parts[1] if len(parts) > 1 else ""
            # seed rows sit at the lane front (merged under live
            # rows) and are EXCLUDED here: the empirical cutoff
            # solves on the in-run walk only, so the receipt's
            # warm-up phase and late solve keep run1's timing while
            # the seeded fits still answer p_base from slot 1
            skip = self._seed_counts.get(key, 0)
            for row in self._lanes[key][skip:]:
                if _row_r(row) is not None:
                    walk.append(row)
                    meta.append((sym, tf))
        self._walk = walk[-CUTOFF_WALK_MAX:]
        self._walk_meta = meta[-CUTOFF_WALK_MAX:]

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
                parsed: dict[str, list] = {}
                for k, v in lanes.items():
                    if not isinstance(v, list):
                        continue
                    rows = [x for x in (_tier_row(r) for r in v) if x]
                    if rows:
                        parsed[str(k)] = rows[-MAX_SAMPLES:]
                self._lanes = parsed
            seeded_store = bool(raw.get("seeded")) \
                if isinstance(raw, dict) else False
            sc = raw.get("seed_counts") if isinstance(raw, dict) else None
            if isinstance(sc, dict):
                self._seed_counts = {
                    str(k): int(v) for k, v in sc.items()
                    if isinstance(v, (int, float)) and v > 0}
        except (OSError, ValueError, TypeError, KeyError):
            self._lanes = {}
        self._pool = self._load_pool()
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
        observation always wins the tail.  Seeded rows answer the
        FITS (p_base) from slot 1 but are EXCLUDED from the cutoff
        walk (`_seed_counts`) — the empirical solve stays on in-run
        rows so the walk-forward receipt keeps run1's warm-up/late-
        solve timing.  Only the LIVE default store auto-merges;
        explicit `path=` callers (tests) stay isolated unless they
        set `TIER_SEED_PATH`.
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
            seed: dict[str, list] = {}
            for k, v in lanes.items():
                if not isinstance(v, list):
                    continue
                srows = [x for x in (_tier_row(r) for r in v) if x]
                if srows:
                    seed[str(k)] = srows
        except (OSError, ValueError, TypeError, KeyError):
            return
        merged: dict[str, list] = {k: [list(r) for r in v]
                                   for k, v in seed.items()}
        for k, rows in self._lanes.items():
            merged.setdefault(k, []).extend(rows)
        counts: dict[str, int] = {}
        capped: dict[str, list] = {}
        for k, rows in merged.items():
            # the MAX_SAMPLES cap trims from the FRONT = seed side;
            # record how many seed rows survive so the walk can skip
            # exactly that prefix
            n_seed = len(seed.get(k, ()))
            dropped = max(0, len(rows) - MAX_SAMPLES)
            n_seed = max(0, n_seed - dropped)
            capped[k] = rows[-MAX_SAMPLES:]
            if n_seed:
                counts[k] = n_seed
        self._lanes = capped
        self._seed_counts = counts
        self._seeded = True
        self._seed_rows = sum(len(v) for v in seed.values())
        self._rebuild_walk()

    def _load_pool(self) -> list[tuple[list, str, str]]:
        """Frozen cross-symbol receipt rows for the stage-2 solve.

        `TIER_POOL_PATH` points at a tier_wf seed artifact (lanes
        keyed ``symbol|tf|R<bucket>``).  The rows do NOT join this
        store's lanes or walk — stage 1 keeps solving on the store's
        own chronological rows (the walk-forward receipt's warm-up
        phase is untouched); only cutoff_for's stage 2 may consult
        the pool, and only for structure tiers (see
        CUTOFF_TF_POOL_MIN_TARGET).  No env → empty (stage 2 then
        falls back to the store's own same-TF rows, which is what
        the live bootstrap store already holds).
        """
        path = os.environ.get("TIER_POOL_PATH")
        if not path:
            return []
        try:
            with open(path) as f:
                raw = json.load(f)
            lanes = raw.get("lanes") if isinstance(raw, dict) else None
            if not isinstance(lanes, dict):
                return []
            pool: list[tuple[list, str, str]] = []
            for k, v in lanes.items():
                if not isinstance(v, list):
                    continue
                parts = str(k).split("|")
                sym = parts[0]
                tf = parts[1] if len(parts) > 1 else ""
                for r in v:
                    row = _tier_row(r)
                    if row is not None and _row_r(row) is not None:
                        pool.append((row, sym, tf))
            return pool
        except (OSError, ValueError, TypeError, KeyError):
            return []

    def save(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump({"lanes": self._lanes,
                           "seeded": bool(self._seeded),
                           "seed_counts": dict(self._seed_counts)}, f)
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

    def observe(self, symbol: str, tf: str, r, conf, won, *,
                fam: str | None = None, s: float | None = None) -> None:
        """One settled (geometry, confidence, outcome) sample.

        ``fam`` tags the row's regime family (trend | range) so the
        (r_bucket, regime_family) pool can filter; rows without one
        stay honest as "unknown" and only ever join the unfiltered bin.
        ``s`` is the composite edge score the gate ranked on (the
        confidence composite — structure stays gate filters, receipt
        run1-redo) — stored in the 5th slot so the empirical cutoff
        solves on the same score the live gate compares to τ; rows
        without S solve on confidence.
        """
        try:
            c = float(conf)
        except (TypeError, ValueError):
            return
        if not (0.0 < c <= 1.0):
            return
        key = self._key(symbol, tf, r)
        row: list = [round(c, 4), 1.0 if won else 0.0]
        row.append(str(fam) if fam else "")
        try:
            rr = float(r)
            if rr > 0:
                row.append(round(rr, 4))
        except (TypeError, ValueError) as _sexc:
            _silence_rec("calib:1016", _sexc)
        if s is not None:
            try:
                sv = float(s)
                if sv > 0:
                    while len(row) < 4:      # keep R's index 3 stable
                        row.append(0.0)
                    row.append(round(sv, 4))
            except (TypeError, ValueError) as _sexc:
                _silence_rec("calib:1025", _sexc)
        with self._lock:
            lane = self._lanes.setdefault(key, [])
            lane.append(row)
            if len(lane) > MAX_SAMPLES:
                del lane[:len(lane) - MAX_SAMPLES]
            # global walk order for the empirical cutoff solver —
            # observe() is called as the walk settles, so insertion
            # order IS chronological across cells
            self._walk.append(row)
            self._walk_meta.append((symbol, tf))
            if len(self._walk) > CUTOFF_WALK_MAX:
                del self._walk[:len(self._walk) - CUTOFF_WALK_MAX]
                del self._walk_meta[:len(self._walk_meta)
                                     - CUTOFF_WALK_MAX]
            self._rev += 1
            f = self._fit(lane)
            if f:
                self._fits[key] = f

    def _pooled_fit(self, tag: tuple, rows: list) -> dict | None:
        """Rev-cached isotonic on a pooled row set (fit_for hot path)."""
        hit = self._pcache.get(tag)
        if hit is not None and hit[0] == self._rev:
            return hit[1]
        f = self._fit(rows)
        self._pcache[tag] = (self._rev, f)
        return f

    def _serve(self, key: tuple, fit: dict, src: str,
               rows: list) -> tuple[dict, str]:
        """Attach the throttled OOF assessment (blend weight + Δ).

        The blocked-fold pass is too expensive to redo on every
        observe; it refreshes on first use and whenever the bin grows
        by ≥20% or ≥20 rows (both thresholds depend only on row
        counts, so the walk-forward receipt stays deterministic).
        """
        n = len(rows)
        hit = self._assess.get(key)
        if (hit is None or n < hit[0]
                or n - hit[0] >= max(20, int(0.2 * max(hit[0], 1)))):
            w, deltas, beta = _oof_assess(
                rows, allow_beta=(n >= BETA_MIN_ROWS))
            hit = (n, w, deltas, beta)
            self._assess[key] = hit
        out = dict(fit)
        out.update({"w_beta": hit[1], "deltas": hit[2],
                    "beta": hit[3]})
        return out, src

    def fit_for(self, symbol: str, tf: str, r, *,
                regime: str | None = None) -> tuple[dict | None, str]:
        bucket = _rr_bucket(r)
        base = f"|{tf}|R{bucket}"
        with self._lock:
            # SUB-1:1 rungs (r < 1) answer ONLY from the N≥200
            # bucket (final precision pass, receipt-measured): thin
            # sub-1 lanes (n=30–60) quoted ≥0.70 realized 37–56%
            # while the pooled N≥200 bin realized 70–100% — an n=30
            # fragment cannot certify a sub-1 geometry, which is the
            # exact doctrine the N≥200 bin exists for.  r≥1 keeps
            # its lanes (r2.0 lanes measured honest at 80–100%).
            if bucket == "lt1":
                pass  # fall through to the N≥200 bucket below
            else:
                # 1. the cell's own fitted rungs — the exact lane is
                #    never preempted (runE's whole-store lesson)
                for key, src in ((self._key(symbol, tf, r), "tier-lane"),
                                 (f"{symbol}|{tf}", "tier-pooled-r"),
                                 (f"*|{tf}", "tier-pooled-tf"),
                                 ("*|*", "tier-pooled")):
                    f = self._fits.get(key)
                    if f:
                        return self._serve(key, f, src,
                                           self._lanes.get(key) or [])
                # 1b. LAZY cell pool (symbol|tf across R) — the
                #     documented chain's second rung: observe() only
                #     fits exact R-lanes, so a fresh store (walk-forward)
                #     never had this key.  Computed on demand and
                #     warmed into _fits so a thin exact lane answers
                #     from its own cell's settled rows instead of
                #     starving below the bucket minimum.
                rows_c: list = []
                for k_c, v_c in self._lanes.items():
                    if k_c.startswith(f"{symbol}|{tf}|"):
                        rows_c.extend(v_c)
                if len(rows_c) >= TIER_MIN_SAMPLES:
                    key_c = f"{symbol}|{tf}"
                    f = self._pooled_fit(("cell", symbol, tf), rows_c)
                    if f:
                        self._fits[key_c] = f
                        return self._serve(key_c, f, "tier-pooled-r",
                                           rows_c)
                # 2. this (tf, R_bucket) across cells — bucket-scoped
                #    parent; the whole-store rung stays OUT (runE)
                rows = self._pooled(base)
                f = self._pooled_fit(("suf", base), rows)
                if f:
                    return self._serve(("suf", base), f, "tier-lane",
                                       rows)
            # 3. THE N≥200 BIN (final precision pass): the whole
            #    (r_bucket, regime_family) pool — rescues tf3-5 cells
            #    whose lane AND tf-bucket both starve below n=30
            #    (measured n=5).  A regime-filtered bin is used only
            #    when it itself reaches N≥200; otherwise the honest
            #    unfiltered bucket answers.
            rows_b = self._pooled(f"|R{bucket}")
            if rows_b:
                use, tag = rows_b, ("bucket", bucket, "*")
                if regime:
                    rf = [row for row in rows_b
                          if len(row) > 2 and str(row[2]) == str(regime)]
                    if len(rf) >= BETA_MIN_ROWS:
                        use, tag = rf, ("bucket", bucket, str(regime))
                if len(use) >= BUCKET_POOL_MIN:
                    f = self._pooled_fit(tag, use)
                    if f:
                        return self._serve(tag, f, "tier-bucket", use)
            # 4. tf-wide suffix pool
            rows = self._pooled(f"|{tf}")
            f = self._pooled_fit(("suf", f"|{tf}"), rows)
            if f:
                return self._serve(("suf", f"|{tf}"), f,
                                   "tier-pooled-tf", rows)
        return None, "insufficient"

    def cutoff_for(self, target, ladder, *, sym: str | None = None,
                   tf: str | None = None) -> dict | None:
        """The tier's empirical (τ, R_T) cutoff — rev-cached solve.

        ``ladder`` is the tier's own rung set (rr_geometry.
        TIER_R_RUNGS).  Two-stage solve (receipt run1-redo/run1f):
        (1) the requesting symbol's own walk rows — the store's
        chronological ring scoped to that symbol, exactly the
        walk-forward receipt's own rows; (2) for STRUCTURE tiers
        only (target ≥ CUTOFF_TF_POOL_MIN_TARGET), if stage 1
        cannot back a solve, the same-TF rows pooled ACROSS symbols
        (tagged ``source="tf-pool"``; frozen TIER_POOL_PATH rows
        when present) — a rare lane starves its own folds while the
        cross-sectional pool clears CUTOFF_MIN_N (receipt: extreme
        tf5 n=35 at 97.0% pooled OOS ≥ the 92.5% bar; the tf1-4
        pools stay unsolved so those cells keep warm-up teaching;
        easy/normal/ok never reach stage 2 so their warm-up phase
        and late solve stay exactly as run1).  None while the rows
        cannot back a solve —
        callers then wait (live) or warm-up teach (walk-forward);
        a cutoff is never fabricated.
        """
        try:
            base = (round(float(target), 2),
                    tuple(sorted({round(float(x), 4) for x in ladder})))
        except (TypeError, ValueError):
            return None
        key = (base, sym, tf)
        with self._lock:
            hit = self._cutoff_cache.get(key)
            if hit is not None and hit[0] == self._rev:
                return hit[1]
            if len(self._walk) == len(self._walk_meta):
                pairs = list(zip(self._walk, self._walk_meta))
            else:                        # desync guard: cell-blind
                pairs = [(r, ("", "")) for r in self._walk]

            def _solve(pool: list) -> dict | None:
                rows = [((_row_s(r) if _row_s(r) is not None
                          else float(r[0])),
                         _row_r(r), float(r[1]))
                        for r in pool if _row_r(r) is not None]
                return solve_empirical_cutoff(rows, target, ladder)

            stage1 = [r for r, (sym_r, _tf_r) in pairs
                      if sym is None or sym_r == sym]
            out = _solve(stage1)
            if (out is None and tf
                    and float(target) >= CUTOFF_TF_POOL_MIN_TARGET):
                # stage 2 — structure tiers only: same-TF rows pooled
                # across symbols from the frozen receipt pool when
                # present (TIER_POOL_PATH), else the store's own
                # same-TF rows (live bootstrap already holds every
                # symbol's seeded rows)
                if self._pool:
                    stage2 = [r for r, _sym_p, tf_p in self._pool
                              if tf_p == tf]
                else:
                    stage2 = [r for r, (_sym_p, tf_p) in pairs
                              if tf_p == tf]
                out = _solve(stage2)
                if out is not None:
                    out["source"] = "tf-pool"
                    out["pool_tf"] = tf
                    out["pool_n"] = len(stage2)
            self._cutoff_cache[key] = (self._rev, out)
            return out


def calibrated_win_prob(symbol: str, tf: str, r, conf, *,
                        calib: Calibrator | None = None,
                        tier_calib: TierCalibrator | None = None,
                        target: float | None = None,
                        regime: str | None = None) -> dict:
    """The number the tier buttons read — calibrated, LCB'd, or None.

    Ladder (first rung with evidence answers):
      1. TierCalibrator fit at this R:R geometry — isotonic, blended
         with the OOF-validated Beta map when the bin is pooled
         (N≥200), MINUS the measured out-of-fold upper-tail bias
         Δ(p), then Wilson-LCB'd (z=2.05 for ok/hard/extreme when
         `target` says so, z=1.645 otherwise);
      2. the shipped (symbol, tf) isotonic `p_correct` + Wilson LCB;
      3. None — the caller must WAIT with an honest insufficient note
         (raw confidence is NEVER compared to a tier floor).

    `regime` (trend | range) selects the regime-filtered N≥200 bin
    when it exists on its own; otherwise the unfiltered bucket pool
    answers.  The payload always carries `point` (de-biased, pre-LCB),
    `bias_delta` and `lcb_z` so the receipt can audit every step.
    """
    try:
        c = float(conf)
    except (TypeError, ValueError):
        return {"p": None, "source": "no-confidence", "n": 0}
    z = lcb_z_for_target(target)
    tc = tier_calib if tier_calib is not None else tier_calibrator()
    try:
        fit, src = tc.fit_for(symbol, tf, r, regime=regime)
    except Exception:  # noqa: BLE001 — calibration outage → conservative
        fit, src = None, "tier-error"
    if fit:
        s = min(max(c, 0.0), 1.0)
        p_iso = isotonic_apply(fit["kx"], fit["ky"], s)
        p_blend = float(p_iso)
        w = float(fit.get("w_beta") or 0.0)
        beta = fit.get("beta")
        if beta and w > 0.0 and math.isfinite(p_blend):
            p_blend = (w * _beta_apply(beta, s)
                       + (1.0 - w) * p_blend)
        if not math.isfinite(p_blend):
            p_blend = float(p_iso)
        delta = _delta_at(fit.get("deltas"), p_blend)
        point = max(0.0, min(1.0, p_blend - delta))
        p = wilson_lcb(point * fit["n"], fit["n"], z)
        return {"p": p, "source": src, "n": int(fit["n"]),
                "point": round(point, 4),
                "bias_delta": round(delta, 4), "lcb_z": z,
                "raw": round(c, 4)}
    # fall back to the app's shipped isotonic map (confidence → P(win))
    try:
        base = (calib if calib is not None else calibrator()
                ).apply(symbol, tf, c)
    except Exception:  # noqa: BLE001
        base = {"p": None, "source": "error", "n": 0}
    if base.get("p") is not None and int(base.get("n") or 0) >= 30:
        n = int(base["n"])
        p = wilson_lcb(float(base["p"]) * n, n, z)
        return {"p": p, "source": f"isotonic-lcb:{base.get('source')}",
                "n": n, "point": float(base["p"]), "lcb_z": z,
                "raw": round(c, 4)}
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


# ═════════════════════════════════════════════════════════════════════
# PART 3 — OFF/ON DECOUPLING (mandate 2026-12-13)
#
# abstention=false ("Continuous") learns into THIS store only:
# isotonic conf→outcome lanes per (symbol, tf) with pooled fallback
# plus a Wilson-LCB conformal read (`apply_lcb`), and the tier-shaped
# (conf, R) rows OFF settles are kept in `tier_lanes` here — never in
# TIER_STORE.  abstention=true keeps `Calibrator`/`TierCalibrator`
# exactly as the receipt ships them; an OFF-floor run must leave
# `tier_calibration_seed_v1.json` and the ON brain checkpoint md5
# unchanged (tests/test_part3_decouple.py proves it).
# ═════════════════════════════════════════════════════════════════════
CONT_STORE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "calibration_continuous.json")


class ContinuousCalibrator(Calibrator):
    """OFF-mode calibrator: isotonic + Wilson conformal per symbol×tf.

    Identical fitting math to `Calibrator` (same lanes, same fallback
    chain) on its own store, plus:
      * `apply_lcb` — the isotonic point estimate capped by the
        one-sided Wilson bound (z = TIER_LCB_Z), the conformal-style
        margin the OFF policy reads;
      * `observe_tier` / `tier_telemetry` — tier-shaped (conf, R)
        rows recorded OFF-side so the ON lane store never sees them.
    """

    def __init__(self, path: str | None = None) -> None:
        super().__init__(path or CONT_STORE)
        self._tier_rows: dict[str, list[list[float]]] = {}

    # ── persistence ──────────────────────────────────────────────────
    def load(self) -> None:
        super().load()
        try:
            with open(self.path) as f:
                raw = json.load(f)
            tl = raw.get("tier_lanes") if isinstance(raw, dict) else None
            if isinstance(tl, dict):
                self._tier_rows = {
                    str(k): [[float(a), float(b)] for a, b in v][-MAX_SAMPLES:]
                    for k, v in tl.items() if isinstance(v, list)}
        except Exception:
            self._tier_rows = {}

    def save(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump({"lanes": self._lanes,
                           "tier_lanes": self._tier_rows,
                           "fits": {k: {"n": v["n"], "brier_raw": v["brier_raw"],
                                        "brier_iso": v["brier_iso"],
                                        "ece_iso": v["ece_iso"],
                                        "slope_raw": v["slope_raw"],
                                        "slope_iso": v["slope_iso"]}
                                    for k, v in self._fits.items()}}, f)
            return True
        except Exception:
            return False

    # ── conformal read ───────────────────────────────────────────────
    def apply_lcb(self, symbol: str, tf: str, conf,
                  *, z: float = TIER_LCB_Z) -> dict:
        """Isotonic p capped by the one-sided Wilson LCB — never raises."""
        out = self.apply(symbol, tf, conf)
        p = out.get("p")
        if p is None:
            return out
        n = float(out.get("n") or 0)
        out["p_point"] = p
        out["p"] = round(max(0.0, wilson_lcb(p * n, n, z)), 4) if n else None
        out["lcb_z"] = z
        return out

    # ── tier-shaped OFF rows ─────────────────────────────────────────
    def observe_tier(self, symbol: str, tf: str, r: float, conf, won) -> None:
        """Record an OFF settle against its geometry — OFF store only."""
        try:
            c, rw = float(conf), float(r)
            y = 1.0 if won else 0.0
        except (TypeError, ValueError):
            return
        key = f"{symbol}|{tf}"
        with self._lock:
            rows = self._tier_rows.setdefault(key, [])
            rows.append([c, y, rw])
            if len(rows) > MAX_SAMPLES:
                del rows[:len(rows) - MAX_SAMPLES]

    def tier_telemetry(self) -> dict:
        with self._lock:
            return {"lanes": len(self._tier_rows),
                    "rows": sum(len(v) for v in self._tier_rows.values()),
                    "store": os.path.basename(self.path)}


_cont_default: ContinuousCalibrator | None = None


def continuous_calibrator() -> ContinuousCalibrator:
    """Process-wide OFF calibrator (engine holds this one instance)."""
    global _cont_default
    if _cont_default is None:
        _cont_default = ContinuousCalibrator()
    return _cont_default
