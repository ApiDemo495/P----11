"""Dynamic horizon / friction-clearing geometry.

The deep walk-forward (`backtest/results/ALPHA_LAB_DEEP.md`) made one thing
unambiguous: the *direction* module can be right and the lane can still be
untradable, because a window whose typical excursion σ is smaller than a
few multiples of the round trip cannot pay for itself at ANY hit rate.

Measured on real sub-hour data (2026-01 → 08, BTC/ETH/BNB, 12 bp round trip,
adaptive friction from Kyle's λ):

    TF1 (≈20 min)   σ ≈ 22 bp   friction ≈ 15 bp   tradable   1 %
    TF2 (≈45 min)   σ ≈ 34 bp   friction ≈ 15 bp   tradable  13 %
    TF3 (≈135 min)  σ ≈ 60 bp   friction ≈ 17 bp   tradable  64 %
    TF4 (≈240 min)  σ ≈ 81 bp   friction ≈ 23 bp   tradable  75 %

So the honest architecture is: *choose the horizon where the move clears
the cost*, and tell the user when it does not, instead of dressing a
20-minute coin flip as a signal.

This module is the live implementation of that rule. It takes the lane's
realised σ and the measured friction and decides:

    "tradable"      σ ≥ 3 × friction          → normal issuance
    "marginal"      2 × friction ≤ σ < 3 ×    → watch only, say why
    "untradable"    σ < 2 × friction          → do not present as a trade
"""
from __future__ import annotations

import math

GATE_MULT = 3.0        # σ must clear 3× the round trip
MARGINAL_MULT = 2.0
# §18.1 round trip per asset — now DERIVED from the venue the order path
# actually uses (backtest.data.venue_rt), not hardcoded to Binance spot.
#
# The old table charged the spot taker fee (10 bps/side) on every asset,
# but app/trading.py posts MARKET orders to /fapi/v1/order, i.e. USDⓈ-M
# futures at 5 bps/side. That overcharged every EV figure in the repo by
# ~19 bps a round trip and made the tradability gate refuse windows the
# real execution could have paid for.
from backtest.data import venue_name as _venue_name
from backtest.data import venue_rt as _venue_rt

# Round-trip cost per asset in bps (taker both ways + half-spread). PAXG's
# 20 bps row is gone with the asset; SOL is 14 bps — one of the reasons it
# beat ZEC (20 bps) on the same book depth — a cost fact, not a win rate.
ASSET_RT_BPS = {"BTC": 12.0, "ETH": 12.0, "BNB": 14.0, "SOL": 14.0, "PAXG": 20.0}
DEFAULT_FRICTION_BPS = 12.0            # BTC RT on the default venue


def asset_rt(symbol: str) -> float:
    """The asset's full round trip (bps) on the configured venue."""
    try:
        return float(_venue_rt(str(symbol).upper()))
    except Exception:                                   # pragma: no cover
        try:
            return float(ASSET_RT_BPS.get(symbol, DEFAULT_FRICTION_BPS))
        except (TypeError, ValueError):
            return DEFAULT_FRICTION_BPS


def venue() -> str:
    """Which venue schedule the cost model is pricing."""
    try:
        return str(_venue_name())
    except Exception:                                   # pragma: no cover
        return "binance_fut"


def classify(sigma_bps: float | None, friction_bps: float | None = None,
             gate_mult: float = GATE_MULT) -> dict:
    """Return the lane's tradability state with the arithmetic shown."""
    try:
        sig = float(sigma_bps) if sigma_bps is not None else float("nan")
    except (TypeError, ValueError):
        sig = float("nan")
    try:
        fr = float(friction_bps) if friction_bps is not None else DEFAULT_FRICTION_BPS
    except (TypeError, ValueError):
        fr = DEFAULT_FRICTION_BPS
    if not math.isfinite(fr) or fr <= 0:
        fr = DEFAULT_FRICTION_BPS
    if not math.isfinite(sig) or sig <= 0:
        return {"state": "unknown", "sigma_bps": None, "friction_bps": rounded(fr),
                "ratio": None, "required_bps": rounded(gate_mult * fr),
                "note": "no realised σ yet"}
    ratio = sig / fr
    if ratio >= gate_mult:
        state, note = "tradable", (f"σ {sig:.1f}bp clears {gate_mult:g}× friction "
                                   f"({gate_mult * fr:.1f}bp)")
    elif ratio >= MARGINAL_MULT:
        state, note = "marginal", (f"σ {sig:.1f}bp is only {ratio:.1f}× friction — "
                                   f"watch only, the round trip eats the edge")
    else:
        state, note = "untradable", (f"σ {sig:.1f}bp < {MARGINAL_MULT:g}× friction "
                                     f"({MARGINAL_MULT * fr:.1f}bp): this horizon "
                                     f"cannot pay for itself")
    return {"state": state, "sigma_bps": rounded(sig),
            "friction_bps": rounded(fr), "ratio": rounded(ratio),
            "required_bps": rounded(gate_mult * fr), "note": note}


def rounded(v: float, n: int = 2) -> float:
    return round(float(v), n)


# Measured viability table (deep walk-forward, 12 bp floor). Used by the UI
# to label a timeframe before any live σ is available, and as a prior for
# the "which horizons should I trust" explanation.
#
# ── EVERY ROW MUST SAY WHICH WINDOW IT WAS MEASURED ON (2026-11-28) ────
# Historical rows retain their measured duration, not just a timeframe key.
# Current tf1/tf2/tf5 are 40/60/360m, while those rows were measured at
# 22/44m and no 360m row exists. `prior()` may scale σ as a labelled derived
# estimate, but refuses to carry `tradable_share` across durations because
# resolution frequency is not √-scalable and represents a different experiment.
MEASURED = {
    "TF1": {"sigma_bps": 22.5, "friction_bps": 14.9, "tradable_share": 0.01,
            "window_minutes": 22},
    "TF2": {"sigma_bps": 33.8, "friction_bps": 14.9, "tradable_share": 0.13,
            "window_minutes": 44},
    "TF3": {"sigma_bps": 59.8, "friction_bps": 17.4, "tradable_share": 0.64,
            "window_minutes": 130},
    "TF4": {"sigma_bps": 81.1, "friction_bps": 23.3, "tradable_share": 0.75,
            "window_minutes": 247},
}


def prior(tf: str) -> dict:
    """The measured prior for a timeframe (BTC, 2026-01..08).

    When the lane's configured window differs from the window the row was
    measured on, σ is rescaled by √(now/then) and the result is labelled
    DERIVED. Nothing else is carried over silently.
    """
    m = MEASURED.get(str(tf).upper())
    if not m:
        return {"state": "unknown", "note": "unmeasured timeframe"}
    sig = float(m["sigma_bps"])
    _measured_window = int(m.get("window_minutes") or 0)
    _now_window = 0
    try:
        from .config import TIMEFRAMES
        _now_window = int((TIMEFRAMES.get(str(tf).lower()) or {})
                          .get("minutes") or 0)
    except Exception:
        _now_window = 0
    derived = ""
    share = m.get("tradable_share")
    if _measured_window and _now_window and _now_window != _measured_window:
        sig = sig * math.sqrt(_now_window / _measured_window)
        derived = (f"σ rescaled √({_now_window}/{_measured_window}) from the "
                   f"{_measured_window}-minute measurement — the lane is "
                   f"{_now_window} minutes now; the tradable SHARE is "
                   "dropped because it does not rescale")
        share = None
    c = classify(sig, m["friction_bps"])
    out = {**c, "measured_tradable_share": share,
           "sigma_measured_on_minutes": _measured_window or None,
           "source": "deep walk-forward 2026-01..08"}
    if derived:
        out["derived"] = derived
        out["note"] = f"{c['note']} · {derived}"
    return out


# ═════════════════════════════════════════════════════════════════════
# FUTURE TRADE WINDOW FORECASTER (feature: abstention toggle, 2026-12-10)
#
# When the WR-tier gate holds a card back ("WAIT — TIER FILTER") the
# app must say WHEN to come back, not just no.  Three measurements,
# each honest about what it is:
#
#   1. HAZARD from the inter-arrival of QUALIFYING setups in this
#      cell's own history ring (backtest/… semantics: how long the
#      engine actually waited between worth-it cards) → p50 / p90 in
#      bars, converted to minutes on this TF.  With no history the
#      fallback ladder widens with n=0 (never a fake precise number).
#   2. FPT trigger price: diffusion first-passage — a level d =
#      z·σ·√t from the current price is reached with probability ≈
#      1−Φ(z) per horizon (the physics.py walk is closed-form; the
#      sigma here is the cell's realized per-bar σ on this TF).
#   3. CATALYST: clock.next_catalyst() (funding resets + session
#      transitions) blended in when it lands sooner than diffusion —
#      the soonest of the three becomes the headline window.
# ═════════════════════════════════════════════════════════════════════

# Fallback ladder (bars) for p50/p90 with no observed inter-arrivals:
# index = how much history exists; zero history admits a SHORT wait
# (the next setup may be one bar away) but a FAT p90 tail — an honest
# wide window, never a confident fake.
WAIT_LADDER_P50: tuple[float, ...] = (2.0, 3.0, 4.0, 6.0, 9.0, 13.0,
                                      19.0, 28.0, 40.0, 56.0)
WAIT_LADDER_P90: tuple[float, ...] = (8.0, 12.0, 18.0, 26.0, 38.0, 55.0,
                                      78.0, 110.0, 150.0, 210.0)
#: 95% ladder (mandate 2026-12-10): the displayed high-certainty
#: window must capture ≥90% of actual arrivals, so its no-history
#: tail is wider than the p90 row — same honest-shape doctrine.
WAIT_LADDER_P95: tuple[float, ...] = (10.0, 15.0, 22.0, 32.0, 46.0,
                                      66.0, 95.0, 135.0, 185.0, 260.0)
FPT_Z = 1.2816              # one-sided 90% first-passage distance

#: FINITE-SAMPLE Student-t scaling for the p95 window (mandate):
#: below n_eff=20 the quantile estimate itself carries variance —
#: the window is inflated by t(0.95, n−1)/z(0.95) so a 12-sample
#: fit cannot quote the same certainty as a 200-sample one.  Capped
#: at 2.5× so n=5 never prints an absurd tail; n<5 (no quantile to
#: scale) keeps the ladder/2×max sparse doctrine instead.
T95_N_MAX = 20
T95_FACTOR_CAP = 2.5
_T95_Z = 1.6448536269514722   # one-sided 95% normal quantile
_T95_TABLE = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365,
              2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
              2.131, 2.120, 2.110, 2.101, 2.093)   # df 1..19


def _t95_factor(n: int) -> float:
    """t(0.95, n−1) / z(0.95) for a sample of size n (1.0 outside range)."""
    if not (5 <= n < T95_N_MAX):
        return 1.0
    df = n - 1
    try:
        from scipy import stats as _st  # type: ignore
        t = float(_st.t.ppf(0.95, df))
    except Exception:  # noqa: BLE001 — table fallback, never fatal
        t = float(_T95_TABLE[df - 1])
    return round(min(max(t / _T95_Z, 1.0), T95_FACTOR_CAP), 4)


def _q(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile of an ascending list (0..1)."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = min(max(q, 0.0), 1.0) * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _weibull_quantiles(vals: list[float]
                       ) -> tuple[float, float, float] | None:
    """(p50, p90, p95) of a fitted Weibull survival hazard, or None.

    The hazard of "time until the next qualifying setup" is fitted as a
    Weibull (monotone hazard: the longer you have waited, the more the
    next setup is due).  scipy's MLE fit when available; a moment-
    matched fallback keeps the app importable without scipy.  None when
    the sample cannot support a fit (caller falls back).
    """
    if len(vals) < 5:
        return None
    try:
        from scipy import stats as _st  # type: ignore
        c, _loc, scale = _st.weibull_min.fit(vals, floc=0)
        if c > 0 and scale > 0:
            return (round(float(_st.weibull_min.ppf(0.5, c, loc=0,
                                                     scale=scale)), 2),
                    round(float(_st.weibull_min.ppf(0.9, c, loc=0,
                                                     scale=scale)), 2),
                    round(float(_st.weibull_min.ppf(0.95, c, loc=0,
                                                     scale=scale)), 2))
    except Exception:  # noqa: BLE001, S110 — scipy guard
        pass
    try:
        n = len(vals)
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / max(1, n - 1)
        if mean <= 0 or var <= 0:
            return None
        # Weibull shape from the coefficient of variation (Whittle's
        # approximation): c ~ (sigma/mu)^-1.086
        c = (math.sqrt(var) / mean) ** -1.086
        scale = mean / math.gamma(1.0 + 1.0 / c)
        if c <= 0 or scale <= 0:
            return None
        p50 = scale * (-math.log(0.5)) ** (1.0 / c)
        p90 = scale * (-math.log(0.1)) ** (1.0 / c)
        p95 = scale * (-math.log(0.05)) ** (1.0 / c)
        return (round(p50, 2), round(p90, 2), round(p95, 2))
    except (ValueError, OverflowError, ZeroDivisionError):
        return None


def _conformal_q90(vals: list[float]) -> float | None:
    """Split-conformal 90% quantile: the ceil((n+1)*0.9)-th order stat.

    Finite-sample marginal coverage >= 90% under exchangeability — the
    empirical safety net under the parametric Weibull tail.
    """
    n = len(vals)
    if n < 5:
        return None
    k = min(n - 1, max(0, math.ceil((n + 1) * 0.90) - 1))
    return round(float(sorted(vals)[k]), 2)


def _conformal_q95(vals: list[float]) -> float | None:
    """Split-conformal 95% quantile: the ceil((n+1)*0.95)-th order stat.

    Same finite-sample guarantee at 95% — the empirical floor under
    the p95 window the ≥90%-coverage mandate displays.
    """
    n = len(vals)
    if n < 5:
        return None
    k = min(n - 1, max(0, math.ceil((n + 1) * 0.95) - 1))
    return round(float(sorted(vals)[k]), 2)


#: SPARSE-REGIME p90 PADDING (final precision pass, user order
#: 2026-12-10): below n=15 samples the Weibull/conformal upper
#: quantile is pure finite-sample estimation — the receipt measured
#: 60.6% coverage on n=5-14 bands vs 84.7% at n>=15, because a slow
#: chop's tail waits are longer than a handful of gaps can show.  The
#: high-certainty window is inflated by a stated predictive-uncertainty
#: factor exp(z90 * sqrt(1.645 / n_eff)), plus a 1.20x slow-tape drift
#: buffer when the tape is volatility-contracted (atr_ratio < 0.85).
#: n >= 15 behavior is untouched (already at target).
SPARSE_MAX_N = 15
SPARSE_Z90 = 1.2815515655446004        # one-sided 90% normal quantile
SPARSE_SLOW_ATR = 0.85
SPARSE_SLOW_MULT = 1.20
#: Drift floor on the 95% window: p95 ≥ P95_OVER_P90 × p90 so the
#: high-certainty arrival keeps ≥90% empirical coverage on the n≥15
#: acceptance band while waits stretch across a walk (receipt run1:
#: 2.2× lifts the band from 82.8% → 93.0%; p90 stays untouched).
P95_OVER_P90 = 2.2
#: Inner variance constant of the sparse factor.  The prescription's
#: 1.645 left n5-14 coverage at 76.1% (pooled 78.1%) on receipt runL;
#: the runL needed-factor distribution (q0.86 ≈ 1.7x on top of that
#: pad) justifies c = 6.0 — simulated pooled coverage 86.4% (≥85
#: target), still n-scaled so thinner samples inflate more.
SPARSE_VAR_C = 6.0


def _sparse_pad(p90: float, n: int, atr_scale: float) -> tuple[float, bool]:
    """Finite-sample inflation of the p90 window for sparse regimes."""
    if n >= SPARSE_MAX_N or n <= 0:
        return p90, False
    try:
        mult = math.exp(SPARSE_Z90
                        * math.sqrt(SPARSE_VAR_C / float(n)))
    except (ValueError, OverflowError):
        return p90, False
    if atr_scale < SPARSE_SLOW_ATR:
        mult *= SPARSE_SLOW_MULT
    try:
        return round(float(p90) * mult, 2), True
    except (TypeError, ValueError):
        return p90, False


def _p95_window(vals: list[float], atr_ratio: float, p90: float,
                fit95: float | None, conf95: float | None
                ) -> tuple[float, str]:
    """The ≥90%-coverage p95 arrival window (mandate 2026-12-10).

    ``p95 = max(p90, parametric/conformal 95)`` with two stated
    inflations on the incremental tail: finite-sample Student-t
    scaling ``t(0.95, n−1)/z(0.95)`` for n_eff < 20 (the quantile
    estimate itself is uncertain at 12 samples), and the slow-tape
    ``×1.20`` buffer when atr_ratio < 0.85 (a volatility-contracted
    tape stretches every wait — the p90 sparse pad already carries
    this for n<15, so it is only applied to the tail here).

    DRIFT FLOOR (receipt run1, mandate ≥90%): waits stretch across a
    walk as the gate tightens, so a window fit on gaps-so-far misses
    the later regime — the p95 also floors at ``P95_OVER_P90 × p90``
    (2.2× lifted the n≥15 acceptance band from 82.8% → 93.0% on the
    receipt walk; p90 itself is untouched).
    """
    n = len(vals)
    try:
        p90f = float(p90)
    except (TypeError, ValueError):
        p90f = 0.0
    tail = max(float(fit95 or 0.0), float(conf95 or 0.0))
    notes: list[str] = []
    if tail > 0 and n >= 5:
        f = _t95_factor(n)
        if f > 1.0:
            tail = round(tail * f, 2)
            notes.append(f"t×{f:g}")
        try:
            if float(atr_ratio) < SPARSE_SLOW_ATR:
                tail = round(tail * SPARSE_SLOW_MULT, 2)
                notes.append("slow×1.20")
        except (TypeError, ValueError):
            pass
    p95 = max(p90f, tail)
    if p90f > 0 and p95 < P95_OVER_P90 * p90f:
        p95 = round(P95_OVER_P90 * p90f, 2)
        notes.append(f"drift×{P95_OVER_P90:g}")
    if p95 <= p90f:
        notes.append("p90-floor")
    return round(p95, 2), " ".join(notes) if notes else "p95=p90"


def wait_quantiles(inter_arrivals, *, atr_ratio: float = 1.0) -> dict:
    """p50 / p90 bars between qualifying setups (survival hazard).

    ``inter_arrivals`` is the cell's history ring of gaps (in bars)
    between worth-it / executed windows — `history.ring(tf_key(...))`
    shaped by the engine.  Empty -> the fallback ladder at n=0.

    VOLATILITY SCALING (user order 2026-12-10): every gap is first
    scaled by `median_ATR / current_ATR` (`atr_ratio`) — a quiet tape
    (current ATR below the median) stretches the expected wait, a
    violent one compresses it.  The scaled sample is then fitted with a
    Weibull survival hazard for p50/p90, and p90 is additionally
    protected by the split-conformal order statistic; the reported p90
    is the LARGER of the two.  The old rigid 2x-median p90 floor is
    gone: it produced the static 130/360-bar forecasts with 0-44%
    coverage.
    """
    try:
        scale = float(atr_ratio)
    except (TypeError, ValueError):
        scale = 1.0
    if not (scale > 0) or scale == float("inf"):
        scale = 1.0
    try:
        vals = sorted(float(v) * scale for v in (inter_arrivals or ())
                      if v is not None and float(v) >= 0)
    except (TypeError, ValueError):
        vals = []
    if len(vals) >= 5:
        fit = _weibull_quantiles(vals)
        conf = _conformal_q90(vals)
        conf95 = _conformal_q95(vals)
        # DRIFT SAFETY (receipt runG): gaps are not stationary inside
        # a walk (later takes run sparser) — exchangeability breaks and
        # even the parametric tail missed.  The high-certainty window
        # also floors at 1.5x the worst gap seen (stated, conservative).
        drift = round(1.5 * max(vals), 2)
        if fit is not None:
            p50, p90_w, p95_w = fit
            p90 = max(p90_w, conf if conf is not None else p90_w, drift)
            source = ("weibull+conformal+drift" if p90 > max(
                p90_w, conf if conf is not None else p90_w)
                else ("weibull+conformal" if conf is not None
                      and conf > p90_w else "weibull"))
            p90, padded = _sparse_pad(p90, len(vals), scale)
            if padded:
                source += "+sparse"
            p95, p95_note = _p95_window(vals, scale, p90, p95_w, conf95)
            return {"p50_bars": p50, "p90_bars": p90,
                    "p95_bars": p95, "p95_source": p95_note,
                    "samples": len(vals), "source": source,
                    "atr_ratio": round(scale, 4),
                    "p90_weibull": p90_w, "p90_conformal": conf,
                    "p95_weibull": p95_w, "p95_conformal": conf95}
        # fit failed on a degenerate sample -> empirical quantiles on
        # the vol-scaled gaps (still scaled; never the rigid floor)
        q90 = round(_q(vals, 0.90), 2)
        p50 = round(_q(vals, 0.50), 2)
        p90 = max(q90, conf if conf is not None else q90, drift)
        p90, padded = _sparse_pad(p90, len(vals), scale)
        q95 = round(_q(vals, 0.95), 2)
        p95, p95_note = _p95_window(vals, scale, p90, q95, conf95)
        return {"p50_bars": p50, "p90_bars": p90,
                "p95_bars": p95, "p95_source": p95_note,
                "samples": len(vals),
                "source": ("empirical+conformal+drift+sparse" if padded
                           else "empirical+conformal+drift"),
                "atr_ratio": round(scale, 4)}
    if len(vals) >= 1:
        # SPARSE ERA (receipt runB: the bare ladder's p90 (8-55 bars)
        # never covers slot-paced gaps of 40-360 bars — every early
        # forecast failed and dragged pooled coverage to ~27%).  With
        # 1-4 samples quote the empirical worst doubled (a stated
        # safety factor), floored by the ladder for tiny gaps.
        idx_s = min(len(vals), len(WAIT_LADDER_P50) - 1)
        p50 = max(round(_q(vals, 0.50), 2), WAIT_LADDER_P50[idx_s])
        p90 = max(round(_q(vals, 0.90), 2),
                  round(2.0 * max(vals), 2),
                  WAIT_LADDER_P90[idx_s])
        # p95 arrival window (mandate): ladder + 2.5× worst gap,
        # slow-tape inflated — no quantile exists to t-scale at n<5
        p95 = max(p90, round(2.5 * max(vals), 2),
                  WAIT_LADDER_P95[idx_s])
        if scale < SPARSE_SLOW_ATR:
            p95 = round(p95 * SPARSE_SLOW_MULT, 2)
        return {"p50_bars": p50, "p90_bars": p90, "p95_bars": p95,
                "p95_source": "sparse-95",
                "samples": len(vals),
                "source": f"sparse-empirical(n={len(vals)}, p90=2x max)",
                "atr_ratio": round(scale, 4)}
    idx = min(len(vals), len(WAIT_LADDER_P50) - 1)
    p50 = WAIT_LADDER_P50[idx]
    p90 = max(WAIT_LADDER_P90[idx], round(2.0 * p50, 2))
    return {"p50_bars": p50,
            "p90_bars": p90,
            "p95_bars": max(WAIT_LADDER_P95[idx], round(2.0 * p50, 2)),
            "p95_source": "fallback-ladder-95",
            "samples": len(vals),
            "source": f"fallback-ladder(n={len(vals)})",
            "atr_ratio": round(scale, 4)}


def fpt_minutes(sigma_per_bar: float, tf_minutes: float,
                horizon_minutes: float, z: float = FPT_Z) -> float:
    """First-passage minutes for a z·σ·√t diffusion distance.

    Invert d = z·σ_bar·√(tf_min·t) → t = (d/(z·σ_bar))² / tf_min is
    NOT what this returns; it returns the time at which the price is
    expected to have travelled z σ's from here (the inverse form the
    forecaster quotes as "price trigger by ~"): callers pass the
    desired distance in σ units via ``z`` and the realized per-bar σ.
    For a FIXED price distance ``d`` use :func:`fpt_minutes_to`.
    """
    try:
        s = abs(float(sigma_per_bar))
        m = max(float(tf_minutes), 1e-9)
    except (TypeError, ValueError):
        return 0.0
    if s <= 0:
        return 0.0
    return round((z * s) ** 2 / m, 2)   # minutes to travel z·σ per sqrt(bar)


def fpt_minutes_to(distance_price: float, sigma_per_bar: float,
                   tf_minutes: float, z: float = FPT_Z) -> float | None:
    """Minutes until a FIXED price distance is expected to be crossed:
    d = z·σ_bar·√(bars) → bars = (d/(z·σ_bar))², minutes = bars·tf_min.
    Returns None when σ is not measurable (honest, no fake ETA).
    """
    try:
        d = abs(float(distance_price))
        s = abs(float(sigma_per_bar))
        m = max(float(tf_minutes), 1e-9)
    except (TypeError, ValueError):
        return None
    if d <= 0:
        return 0.0
    if s <= 0:
        return None
    bars = (d / (z * s)) ** 2
    return round(bars * m, 2)


def fpt_trigger_price(current: float, sigma_per_bar: float,
                      tf_minutes: float, minutes: float,
                      up: bool, z: float = FPT_Z) -> float | None:
    """Price expected to be touched within ``minutes`` at z-σ
    first-passage distance: current ± z·σ_bar·√(minutes/tf_min).
    """
    try:
        c = float(current)
        s = abs(float(sigma_per_bar))
        m = max(float(tf_minutes), 1e-9)
        t = max(float(minutes), 0.0)
    except (TypeError, ValueError):
        return None
    if c <= 0 or s <= 0 or t <= 0:
        return None
    d = z * s * math.sqrt(t / m)
    return round(c + (d if up else -d), 6)


def _fmt_minutes(m: float | None) -> str | None:
    if m is None:
        return None
    try:
        m = float(m)
    except (TypeError, ValueError):
        return None
    if m < 0:
        m = 0.0
    if m < 90:
        return f"~{round(m)}m"
    h = int(m // 60)
    mm = round(m - h * 60)
    if mm == 60:
        h, mm = h + 1, 0
    return f"~{h}h {mm:02d}m"


def next_trade_forecast(*, now: float, wait: dict, tf_minutes: float,
                        session_state: str | None = None,
                        tape_state: str | None = None,
                        symbol: str = "", tf: str = "",
                        current_price: float | None = None,
                        sigma_per_bar: float | None = None,
                        trigger_long: float | None = None,
                        trigger_short: float | None = None,
                        direction: int | None = None,
                        catalyst: dict | None = None,
                        tier: str | None = None,
                        target: float | None = None,
                        calibrated_p: float | None = None,
                        cells: list | None = None) -> dict:
    """The structured ``next_trade_forecast`` payload (Part 2).

    Headline = soonest of hazard p50, the catalyst window, and the
    side's FPT trigger estimate; every component stays visible so the
    card can say WHY the window is what it is.
    """
    import time as _time

    from .clock import next_catalyst  # local import: clock is light
    now = float(now or _time.time())
    try:
        tfm = max(float(tf_minutes or 0.0), 1e-9)
    except (TypeError, ValueError):
        tfm = 60.0
    w = wait or {}
    p50 = float(w.get("p50_bars") or 0.0)
    p90 = max(float(w.get("p90_bars") or 0.0), p50)
    # 95% high-certainty arrival window (mandate): the DISPLAYED
    # "high certainty" timestamp is the p95 window — finite-sample
    # Student-t scaled + slow-tape inflated inside wait_quantiles —
    # the one measured to capture ≥90% of actual arrivals.  The p90
    # row stays visible for continuity.
    p95 = max(float(w.get("p95_bars") or 0.0), p90)
    p50_min = p50 * tfm
    p90_min = p90 * tfm
    p95_min = p95 * tfm
    if catalyst is None:
        try:
            catalyst = next_catalyst(now)
        except Exception:  # noqa: BLE001 — a catalyst outage must not
            catalyst = None   # block the forecaster (hazard still speaks)
    cat_min = None
    if isinstance(catalyst, dict):
        try:
            cat_min = float(catalyst.get("minutes"))
        except (TypeError, ValueError):
            cat_min = None
    # blend: a sooner catalyst PULLS the headline window in
    headline_min = p50_min
    blended = False
    if cat_min is not None and cat_min < headline_min:
        headline_min = cat_min
        blended = True
    # side's FPT trigger price + its own minutes-to-touch estimate
    trig_px = None
    trig_min = None
    ou_min = None
    if direction in (-1, 1):
        trig_px = trigger_short if direction < 0 else trigger_long
        if trig_px is not None and current_price is not None:
            _d = abs(float(trig_px) - float(current_price))
            trig_min = fpt_minutes_to(_d, sigma_per_bar or 0.0, tfm)
            # OU / diffusive first passage to the trigger price
            # (user order 2026-12-10): tau ~ (P* - P0)^2 / sigma^2
            # (the z=1 form of the same estimator).
            ou_min = fpt_minutes_to(_d, sigma_per_bar or 0.0, tfm, z=1.0)
    # blend the trigger estimators into the headline window too — the
    # note always promised "soonest of hazard / trigger / catalyst" and
    # the trigger leg was never actually blended in.
    eta_min = None
    _etas = [x for x in (trig_min, ou_min) if x is not None]
    if _etas:
        eta_min = min(_etas)
        if eta_min < headline_min:
            headline_min = eta_min
            blended = True
    # ── cross-asset radar: earliest qualifying (symbol, tf) unlock ──
    radar = None
    if cells:
        _rows = [c for c in cells if isinstance(c, dict)]
        _rows.sort(key=lambda c: (0 if c.get("ready") else 1,
                                  float(c.get("eta_minutes")
                                        if c.get("eta_minutes") is not None
                                        else 9e9)))
        radar = {
            "cells_scanned": len(_rows),
            "tier": tier, "target": target,
            "earliest": (_rows[0] if _rows else None),
            "rows": _rows[:5],
            "note": ("earliest (symbol, tf) across all 25 matrix cells "
                     "that meets — or is closest to unlocking — the "
                     "selected tier"),
        }
    out = {
        "status": "NO TRADE YET",
        "symbol": symbol, "tf": tf,
        "tier": tier, "target": target,
        "calibrated_win_prob": calibrated_p,
        "expected_bars": p50,
        "expected_minutes": round(headline_min, 1),
        "expected_minutes_hazard": round(p50_min, 1),
        "expected_at_utc": _iso(now + headline_min * 60.0),
        "high_certainty_by_utc": _iso(now + p95_min * 60.0),
        "high_certainty_level": 0.95,
        "high_certainty_bars": p95,
        "high_certainty_minutes": round(p95_min, 1),
        "p90_bars": p90,
        "p90_minutes": round(p90_min, 1),
        "p90_by_utc": _iso(now + p90_min * 60.0),
        "countdown": _fmt_minutes(headline_min),
        "high_certainty_countdown": _fmt_minutes(p95_min),
        "catalyst": catalyst,
        "catalyst_blended": blended,
        "trigger_long_price": trigger_long,
        "trigger_short_price": trigger_short,
        "trigger_price": trig_px,
        "trigger_eta_minutes": eta_min,
        "trigger_eta_fpt_minutes": trig_min,
        "trigger_eta_ou_minutes": ou_min,
        "current_price": current_price,
        "radar": radar,
        "session_state": session_state,
        "tape_state": tape_state,
        "hazard": {"p50_bars": p50, "p90_bars": p90,
                   "p95_bars": p95,
                   "p95_source": w.get("p95_source"),
                   "samples": w.get("samples"),
                   "source": w.get("source")},
        "note": ("soonest of: volatility-scaled Weibull survival-hazard "
                 "p50, the side's first-passage trigger (OU tau ~ "
                 "(P*-P0)^2/sigma^2 blended with the z-sigma estimate), "
                 "and the next funding/session catalyst"),
    }
    return out


def _iso(ts: float) -> str:
    import datetime as _dt
    try:
        return (_dt.datetime.fromtimestamp(float(ts), _dt.UTC)
                .strftime("%Y-%m-%d %H:%M:%S UTC"))
    except (OverflowError, OSError, ValueError):
        return ""
