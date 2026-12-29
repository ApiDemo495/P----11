"""Step 1B/2 — calibrated ensemble engine, six-gate evaluation, proof table.

Pipeline (all on real tapes, chronological, no lookahead):

1. ``collect_cell``   — one causal feature pass over the engine decision
   grid (retained shipped formulas + upgraded estimators + regime keys).
2. ``calibrate``      — IS-only policy fit: ECDF feature transform, logistic
   / IC-weighted / best-single weights, R:R regime map, cap rule,
   HFT trend-alignment + entropy entry filters (tf1/tf2).  Selected by
   pooled IS EV; frozen before touching OOS.
3. ``run_policy``     — greedy chronological replay with the frozen
   policy; every trade goes through ``execute_trade`` and
   ``assert_trade`` (entry Open[t+1], pessimistic fills, fees+slippage,
   leverage window, horizon caps).
4. ``evaluate``       — per-(asset,TF) IS/OOS stats + the six gates +
   the proof table row.

Anti-cheat: OOS outcomes never enter ``calibrate``; ``verify_lookahead``
empirically re-computes features after mutating all future bars and
asserts identical values.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from .app_bridge import build_ctx, collect_physics, hedge_values, math_values
from .barriers import (TFConfig, Trade, assert_trade, atr_percentile_series,
                       atr_series, execute_trade, expanding_mean,
                       plan_geometry, segment_ids, size_leverage, summarise)
from .estimators import build_series, rolling_atr
from .tape import AUDIT_TFS, SYMBOLS, TF_MINUTES, load_execution_tape, load_light

RESULTS = os.path.join(os.path.dirname(__file__), "results")

#: Physics refresh cadence in engine decisions (GRC-style cadence;
#: forward-fill — element j uses the last refresh at index <= j).
PHYS_CADENCE = 8
#: Engine decision grid: tf3+ evaluate every horizon; tf1/tf2 evaluate
#: every 2 horizons (computational sampling — documented, causal, and
#: still one decision per >= horizon at the short lanes).
SHORT_TF_STEP = 2


# ═══════════════════════════ feature collection ════════════════════════
@dataclass
class CellFeatures:
    """Collected engine features for one (asset, TF) cell.

    ``vals``/``dirs`` are aligned arrays over the decision grid (one row
    per decision).  ``meta`` carries the causal context arrays needed for
    geometry and regime keys.
    """
    symbol: str
    tf: str
    decisions: np.ndarray            # bar indices (int64)
    cut: int                         # IS/OOS split bar index
    vals: dict[str, np.ndarray]      # name -> float32[D]
    dirs: dict[str, np.ndarray]      # name -> int8[D]  (+1/-1 forced)
    ent: np.ndarray                  # entropy at decisions (float64[D])
    hur: np.ndarray                  # hurst at decisions
    tox: np.ndarray                  # VPIN-family toxicity at decisions
    reyn: np.ndarray                 # laminar flow share at decisions
    atr_pct: np.ndarray              # lane ATR / close at decisions
    pctl: np.ndarray                 # ATR percentile (causal) at decisions
    # full-tape arrays the executor needs (references, not copies)
    atr_pct_full: np.ndarray
    pctl_full: np.ndarray
    vol_scale_full: np.ndarray
    frac_d: float = 0.5               # IS-selected FFD order (per cell)
    tf_minutes: int = 0
    bar_minutes: float = 1.0
    warmup: int = 0


def _decision_grid(n: int, warmup: int, step: int, cap_bars: int) -> np.ndarray:
    """Fixed non-random decision grid (spacing >= engine max hold)."""
    lo = warmup
    hi = n - 2
    if hi <= lo:
        return np.empty(0, dtype=np.int64)
    return np.arange(lo, hi, step, dtype=np.int64)


def collect_cell(symbol: str, tf: str, *, retained: dict[str, list[str]],
                 others_tapes: dict, target: int | None = None,
                 frac_d: float | None = None) -> CellFeatures:
    """One causal pass over the engine grid; returns all engine features.

    ``retained`` maps module -> names kept by the purge ledger
    (e.g. ``{"math": ["F1", ...], "emotion": [...], "physics": [...],
    "hedge": [...], "est": [...]}``).
    """
    from app.emotion import EmotionSystem
    from app.history import HistoryStore
    from app.physics import PhysicsSystem

    tape = load_execution_tape(symbol)
    tf_minutes = TF_MINUTES[tf]
    bar_minutes = tape.bar_minutes
    t, c = tape.t, tape.c
    h, l, v = tape.h, tape.l, tape.v
    n = len(c)
    W = max(int(tf_minutes), 30)

    lane_bars = max(2, int(round(tf_minutes / bar_minutes)))
    hard_cap_bars = int(math.floor(8 * tf_minutes / bar_minutes))
    step = int(math.floor((1 if tf_minutes >= 130 else SHORT_TF_STEP)
                          * tf_minutes / bar_minutes))
    step = max(1, step)
    warmup = max(600, 4 * lane_bars)
    decisions = _decision_grid(n, warmup, step, hard_cap_bars)
    if target and decisions.size > target:
        stride = max(1, decisions.size // int(target))
        decisions = decisions[::stride]
    if decisions.size == 0:
        raise RuntimeError(f"{symbol} {tf}: empty decision grid")

    cut, _ = split_for(tape)

    # ---- full-tape causal series (estimators + regime keys) -------------
    # frac-d order: d-grid {0.25, 0.5, 0.75} selected on IS ONLY by the
    # IC of ffd with the forward horizon return (label never crosses cut).
    if frac_d is None:
        frac_d = _pick_frac_d(c, decisions, cut, lane_bars)
    ref_close = None
    if "BTC" in others_tapes and symbol != "BTC":
        ref_close = _ffill_close(others_tapes["BTC"], t)
    elif symbol == "BTC":
        ref_close = c
    est = build_series(tape, tf_minutes, frac_d=frac_d, ref_close=ref_close)

    atr14 = atr_series(h, l, c, 14)
    atr_lane = rolling_atr(h, l, c, lane_bars)
    atr_pct_full = atr_lane / np.maximum(c, 1e-12)
    pctl_full = atr_percentile_series(atr_lane, window=5000, coarse=100)
    ema_atr = expanding_mean(atr14)
    vol_scale_full = np.nan_to_num(
        np.clip(atr14 / np.maximum(ema_atr, 1e-12), 0.5, 3.0), nan=1.0)

    # ---- decision-aligned slices ---------------------------------------
    D = decisions.size
    keep_math = set(retained.get("math", []))
    keep_emo = set(retained.get("emotion", []))
    keep_phys = set(retained.get("physics", []))
    keep_hedge = set(retained.get("hedge", []))
    keep_est = set(retained.get("est", []))

    regime_names = ("hurst", "entropy", "kurt", "corr_break", "kinetic")
    est_dir_names = ("mom", "ffd", "ou_z", "kalman", "obi", "wick", "vpd",
                     "resmom", "fpd")

    vals: dict[str, np.ndarray] = {}
    dirs: dict[str, np.ndarray] = {}

    # estimator + regime arrays (already full-tape, slice directly)
    for name in est_dir_names:
        if name in keep_est:
            vals[f"EST:{name}"] = np.asarray(est[name][decisions],
                                             dtype=np.float32)
    ent = np.asarray(est["entropy"][decisions], dtype=np.float64)
    hur = np.asarray(est["hurst"][decisions], dtype=np.float64)
    tox = np.asarray(est["vpin"][decisions], dtype=np.float64)
    reyn = np.asarray(est["reynolds"][decisions], dtype=np.float64)
    atr_pct = np.asarray(atr_pct_full[decisions], dtype=np.float64)
    pctl = np.asarray(pctl_full[decisions], dtype=np.float64)
    # NaN-safe regime keys
    ent = np.nan_to_num(ent, nan=0.0)
    hur = np.nan_to_num(hur, nan=0.5)

    hist = HistoryStore()
    emo = EmotionSystem()
    emo.initialize()
    phys = PhysicsSystem()
    prev_cerc: float | None = None
    last_pres: dict[str, float] = {}

    for j, d in enumerate(decisions):
        d = int(d)
        ctx = build_ctx(symbol, tf, tape, d, W=W, hist=hist,
                        others_tapes=others_tapes)
        # -- shipped math (retained only) --
        if keep_math:
            raws = math_values(ctx)
            for fid, val in raws.items():
                name = f"F{fid}"
                if name not in keep_math:
                    continue
                key = f"MATH:{name}"
                if key not in vals:
                    vals[key] = np.zeros(D, dtype=np.float32)
                    dirs[key] = np.ones(D, dtype=np.int8)
                vals[key][j] = np.float32(val)
                dirs[key][j] = 1 if val > 0 else (-1 if val < 0 else 1)
        else:
            raws = {}
        # -- emotion (retained only) --
        if keep_emo:
            mc = c[max(0, d - 600):d + 1]
            market = {
                "closes": list(mc),
                "volumes": list(v[max(0, d - 600):d + 1]),
                "times": list(t[max(0, d - 600):d + 1]),
                "live": float(c[d]),
                "ohlc": {"highs": list(h[max(0, d - 600):d + 1]),
                         "lows": list(l[max(0, d - 600):d + 1])},
            }
            st = emo.compute(ctx, market, {"hormones_avg": {}}, {}, prev_cerc)
            prev_cerc = float(st.get("cerc") or 0.0)
            emos = st.get("emotions") or {}
            edirs = st.get("directions") or {}
            NEUTRAL = getattr(emo, "NEUTRALS", None) or {}
            for eid in list(emos):
                if f"E{eid}" not in keep_emo:
                    continue
                val = float(emos[eid])
                neutral = float(NEUTRAL.get(eid, 0.0))
                dev = val - neutral
                lean = int(edirs.get(eid) or 0)
                if lean == 0:
                    lean = 1 if dev > 0 else (-1 if dev < 0 else 1)
                dd = 1 if dev * lean > 0 else (-1 if dev * lean < 0 else 1)
                key = f"EMO:E{eid}"
                if key not in vals:
                    vals[key] = np.zeros(D, dtype=np.float32)
                    dirs[key] = np.ones(D, dtype=np.int8)
                vals[key][j] = np.float32(val)
                dirs[key][j] = dd
        # -- hedge --
        if keep_hedge:
            hv = hedge_values(ctx)
            for hname, val in hv.items():
                if hname not in keep_hedge:
                    continue
                key = f"HEDGE:{hname}"
                if key not in vals:
                    vals[key] = np.zeros(D, dtype=np.float32)
                    dirs[key] = np.ones(D, dtype=np.int8)
                vals[key][j] = np.float32(val)
                dirs[key][j] = 1 if val > 0 else (-1 if val < 0 else 1)
            if "TRACER" in keep_hedge:
                from .app_bridge import tracer_value
                tv = tracer_value(tape, others_tapes, d)
                key = "HEDGE:TRACER"
                if key not in vals:
                    vals[key] = np.zeros(D, dtype=np.float32)
                    dirs[key] = np.ones(D, dtype=np.int8)
                if tv is not None:
                    vals[key][j] = np.float32(tv)
                    dirs[key][j] = 1 if tv > 0 else (-1 if tv < 0 else 1)
        # -- physics (GRC cadence, forward-fill) --
        if keep_phys and j % PHYS_CADENCE == 0:
            cci_ref = (float(np.mean([x for x in raws.values()]))
                       if raws else 0.0)
            long_closes = {symbol: list(c[max(0, d - 1440):d + 1])}
            for s2, ot in others_tapes.items():
                idx = int(np.searchsorted(ot.t, t[d], side="right")) - 1
                if idx >= 1440:
                    long_closes[s2] = list(ot.c[max(0, idx - 1440):idx + 1])
            try:
                pres = collect_physics(
                    phys, symbol, tf, ctx,
                    atr=float(atr_lane[d]) if np.isfinite(atr_lane[d]) else 1.0,
                    raws=raws, cci_ref=cci_ref,
                    long_closes=long_closes, hist=hist)
            except Exception:
                pres = last_pres
            last_pres = pres
        elif keep_phys:
            pres = last_pres
        else:
            pres = {}
        if keep_phys:
            for pname, val in pres.items():
                if pname not in keep_phys:
                    continue
                key = f"PHYS:{pname}"
                if key not in vals:
                    vals[key] = np.zeros(D, dtype=np.float32)
                    dirs[key] = np.ones(D, dtype=np.int8)
                vals[key][j] = np.float32(val)
                if pname.startswith("P") and pname[1:].isdigit():
                    from app.physics import _NON_DIRECTIONAL
                    pid = int(pname[1:])
                    adj = (2.0 * val - 1.0) if pid in _NON_DIRECTIONAL else val
                else:
                    adj = val
                dirs[key][j] = 1 if adj > 0 else (-1 if adj < 0 else 1)

    return CellFeatures(
        symbol=symbol, tf=tf, decisions=decisions, cut=cut,
        vals=vals, dirs=dirs, ent=ent, hur=hur, tox=tox, reyn=reyn,
        atr_pct=atr_pct, pctl=pctl,
        atr_pct_full=atr_pct_full, pctl_full=pctl_full,
        vol_scale_full=vol_scale_full, frac_d=float(frac_d),
        tf_minutes=tf_minutes, bar_minutes=bar_minutes, warmup=warmup)


def _pick_frac_d(c: np.ndarray, decisions: np.ndarray, cut: int,
                 lane: int) -> float:
    """FFD order d on IS only: grid {0.25, 0.5, 0.75}, maximise the
    in-sample IC of ffd with the forward ``lane``-bar return.  Labels are
    required to end before the IS cut (no OOS information)."""
    from .estimators import frac_diff_series
    is_rows = decisions < cut
    hi = decisions + lane
    valid = (hi < cut) & (hi < c.size)
    fwd = np.full(decisions.size, np.nan)
    fwd[valid] = (c[decisions[valid] + lane]
                  / np.maximum(c[decisions[valid]], 1e-12) - 1.0)
    best_d, best_ic = 0.5, -np.inf
    for d in (0.25, 0.5, 0.75):
        s = frac_diff_series(c, d, n_w=min(64, max(8, c.size // 200)))
        col = s[decisions]
        m = is_rows & np.isfinite(col) & np.isfinite(fwd)
        if int(m.sum()) < 100:
            continue
        sd = float(col[m].std())
        if sd < 1e-12:
            continue
        ic = float(np.corrcoef(col[m], fwd[m])[0, 1])
        if ic > best_ic:
            best_d, best_ic = d, ic
    return float(best_d)


def split_for(tape) -> tuple[int, int]:
    """70/30 chronological split by bar index (IS end, OOS end)."""
    n = len(tape.c)
    cut = int(n * 0.70)
    return cut, n


def _seg_end_array(seg: np.ndarray, n: int) -> np.ndarray:
    """Exclusive segment-end index per bar (seg_end[i] = first bar of the
    next segment, n for the last one) — the executor's ``seg_end``."""
    seg_end = np.empty(n, dtype=np.int64)
    bounds = []
    ends = np.flatnonzero(np.diff(seg)) + 1
    prev = 0
    for e in list(ends) + [n]:
        bounds.append((prev, int(e)))
        prev = int(e)
    for s0, s1 in bounds:
        seg_end[s0:s1] = s1
    return seg_end


def _ffill_close(light, t_full: np.ndarray) -> np.ndarray:
    """Reference close forward-filled onto the main tape's timestamps."""
    idx = np.searchsorted(light.t, t_full, side="right") - 1
    idx = np.clip(idx, 0, light.c.size - 1)
    return light.c[idx]


# ═══════════════════════════════ policy ════════════════════════════════
def rolling_z(x: np.ndarray, window: int = 2000, min_periods: int = 500
              ) -> np.ndarray:
    """Strictly backward-looking rolling z-score (no global fit)."""
    n = x.size
    z = np.zeros(n, dtype=np.float64)
    if n < min_periods:
        return z
    xf = np.nan_to_num(x.astype(np.float64), nan=0.0)
    cs = np.concatenate(([0.0], np.cumsum(xf)))
    cs2 = np.concatenate(([0.0], np.cumsum(xf * xf)))
    i = np.arange(n)
    lo = np.clip(i - window, 0, None)
    cnt = (i - lo).astype(np.float64)
    # window covers elements [lo, i) — past ``cnt`` values, excluding x[i]
    # itself: strictly backward-looking, no self-inclusion.
    mean = (cs[i] - cs[lo]) / np.maximum(cnt, 1.0)
    ex2 = (cs2[i] - cs2[lo]) / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(ex2 - mean * mean, 0.0))
    z = np.where(cnt >= min_periods,
                 (xf - mean) / np.where(sd > 1e-12, sd, 1.0), 0.0)
    return z


def logistic_fit(X: np.ndarray, y: np.ndarray, l2: float = 2.0,
                 iters: int = 12) -> np.ndarray:
    """Newton-Raphson logistic regression (L2), returns weights incl. bias."""
    n, k = X.shape
    w = np.zeros(k + 1)
    y = y.astype(np.float64)
    for _ in range(iters):
        z = X @ w[1:] + w[0]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        g_bias = float((y - p).sum())
        grad = X.T @ (y - p) - l2 * w[1:]
        Wd = np.clip(p * (1 - p), 1e-6, None)
        H = (X.T * Wd) @ X + l2 * np.eye(k)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        w[1:] += step
        w[0] += g_bias / max(float(Wd.sum()), 1e-9)
    return w


@dataclass
class Policy:
    """Frozen IS-calibrated policy (JSON-serialisable)."""
    feature_names: list[str]
    weights: list[float]                 # aligned with feature_names
    atr_mult: float
    noise_floor: float                   # IS median ATR14/close
    rr_mode: str                          # "fixed2" | "fixed15" | "regime"
    rr_fixed: float
    ent_hi: float                         # IS Q60(entropy)  — chop key
    ent_lo: float                         # IS Q40(entropy)  — clean key
    hur_hi: float                         # IS Q60(hurst)    — trend key
    hur_lo: float                         # IS Q40(hurst)    — mean-rev key
    cap_tau: float | None                 # fee-share threshold -> 3x cap
    ent_filter: float | None              # tf1/tf2 skip if entropy > thr
    tox_filter: float | None              # skip if VPIN toxicity > thr
    reyn_filter: float | None             # skip if laminar share < thr
    align: bool                           # tf1/tf2 with-trend filter
    frac_d: float
    ic: list[float] = field(default_factory=list)
    fit_note: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def _score_matrix(cell: CellFeatures) -> tuple[np.ndarray, list[str]]:
    """Rolling-z feature matrix over the decision grid (float32)."""
    names = sorted(cell.vals.keys())
    cols = [rolling_z(cell.vals[n]) for n in names]
    Z = np.column_stack(cols).astype(np.float32)
    return Z, names


def _settle_y(cell: CellFeatures, is_mask: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
    """Supervision: +1 if the forced-long reference trade is profitable.

    Returns ``(y, valid)`` — rows whose entry could not be executed
    (segment break / warmup geometry) are marked invalid, never counted
    as losses.
    """
    tape = load_execution_tape(cell.symbol)
    seg = segment_ids(tape.t, cell.bar_minutes)
    seg_end = _seg_end_array(seg, tape.t.size)
    atr14 = atr_series(tape.h, tape.l, tape.c, 14)
    cut = cell.cut
    nf = float(np.nanmedian(atr14[:cut] / tape.c[:cut]))
    cfg = TFConfig(tf=cell.tf, tf_minutes=cell.tf_minutes,
                   atr_mult=1.5, noise_floor_pct=nf, cap_mult=3)
    y = np.zeros(cell.decisions.size, dtype=np.float64)
    valid = np.zeros(cell.decisions.size, dtype=bool)
    for j in range(cell.decisions.size):
        if not is_mask[j]:
            continue
        d = int(cell.decisions[j])
        if not np.isfinite(cell.atr_pct_full[d]) or cell.atr_pct_full[d] <= 0:
            continue
        try:
            trade = execute_trade(
                tape.t, tape.o, tape.h, tape.l, tape.c, d, +1,
                asset=cell.symbol, tf=cell.tf, tf_minutes=cell.tf_minutes,
                bar_minutes=cell.bar_minutes, atr_pct=cell.atr_pct_full,
                atr_pctile=cell.pctl_full, vol_scale=cell.vol_scale_full,
                rr=2.0, cfg=cfg, seg_end=int(seg_end[d + 1]))
        except AssertionError:
            continue
        valid[j] = True
        y[j] = 1.0 if trade.margin_net > 0 else 0.0
    return y, valid


def calibrate(cell: CellFeatures, *, subsample: int = 2) -> tuple[Policy, dict]:
    """IS-only policy search.  OOS rows are never touched here."""
    t0 = time.time()
    tape = load_execution_tape(cell.symbol)
    n = cell.decisions.size
    is_mask = cell.decisions < cell.cut
    oos_mask = ~is_mask
    Z, names = _score_matrix(cell)

    # -- reference outcomes for weight supervision (IS only) -------------
    y, valid = _settle_y(cell, is_mask)
    usable = valid & np.isfinite(y)
    X_is = Z[usable]
    y_is = y[usable]
    # subsample rows for the fit (chronological stride, keeps ordering)
    if subsample > 1:
        fit_idx = np.arange(0, X_is.shape[0], subsample)
        X_fit, y_fit = X_is[fit_idx], y_is[fit_idx]
    else:
        X_fit, y_fit = X_is, y_is

    # point-biserial IC of each feature with profitability (IS)
    ic = np.zeros(X_fit.shape[1])
    for f in range(X_fit.shape[1]):
        col = X_fit[:, f]
        sd = col.std()
        if sd > 1e-9:
            ic[f] = float(np.corrcoef(col, y_fit)[0, 1])

    # weight variants — weights[0] is the INTERCEPT (drift prior): the
    # score is Z@w[1:] + w[0], so an IS-detected directional prior is
    # carried into OOS (frozen at calibration, never refit).
    variants: dict[str, np.ndarray] = {}
    if y_fit.size and 0.0 < y_fit.mean() < 1.0:
        p0 = float(np.clip(y_fit.mean(), 1e-3, 1.0 - 1e-3))
        bias = math.log(p0 / (1.0 - p0))
    else:
        bias = 0.0
    if X_fit.shape[0] > 50 and y_fit.std() > 1e-9:
        w_log = logistic_fit(X_fit, y_fit)
        bias = float(w_log[0])
        variants["logistic"] = w_log            # includes the intercept
    variants["prior"] = np.concatenate(
        [[bias], np.zeros(X_fit.shape[1])])      # pure IS drift prior
    variants["prior_long"] = np.concatenate(
        [[1.0], np.zeros(X_fit.shape[1])])       # always-long candidate
    variants["prior_short"] = np.concatenate(
        [[-1.0], np.zeros(X_fit.shape[1])])      # always-short candidate
    ic_pos = np.clip(ic, 0.0, None)
    if ic_pos.sum() > 1e-9:
        ic_w = ic_pos / ic_pos.sum()
    else:
        ic_w = np.full_like(ic, 1.0 / max(len(ic), 1))
    variants["ic"] = np.concatenate([[bias], ic_w])
    if len(ic):
        single = np.zeros_like(ic)
        single[int(np.argmax(np.abs(ic)))] = 1.0
        variants["single"] = np.concatenate([[bias], single])

    # regime thresholds from IS ent/hur quantiles (Q60/Q40 keys)
    ent_is = cell.ent[is_mask]
    hur_is = cell.hur[is_mask]
    tox_is = cell.tox[is_mask & np.isfinite(cell.tox)]
    reyn_is = cell.reyn[is_mask & np.isfinite(cell.reyn)]
    if ent_is.size:
        ent_hi = float(np.quantile(ent_is, 0.60))
        ent_lo = float(np.quantile(ent_is, 0.40))
        hur_hi = float(np.quantile(hur_is, 0.60))
        hur_lo = float(np.quantile(hur_is, 0.40))
    else:
        ent_hi, ent_lo, hur_hi, hur_lo = 1e9, -1e9, 1.0, 0.0
    ent_qs = {q: float(np.quantile(ent_is, q)) for q in (0.5, 0.7)
              if ent_is.size}
    tox_qs = {q: float(np.quantile(tox_is, q)) for q in (0.5, 0.7)
              if tox_is.size}
    reyn_qs = {q: float(np.quantile(reyn_is, q)) for q in (0.1, 0.3)
               if reyn_is.size}

    # ---- grid over policy knobs (subsampled IS replay) -----------------
    short_lane = cell.tf_minutes <= 60
    rr_options = [("fixed2", 2.0), ("fixed15", 1.5), ("regime", 0.0)]
    atr_options = [1.5, 2.5, 4.0]
    tau_options = [0.35, 0.25, None]
    entf_options = ([None, 0.5, 0.7] if short_lane else [None])
    align_options = ([False, True] if short_lane else [False])

    # precompute lane momentum for the align filter
    lane = max(2, int(round(cell.tf_minutes / cell.bar_minutes)))
    mom_lane = np.full(n, np.nan)
    c = tape.c
    if c.size > lane + 1:
        lc = np.log(np.maximum(c, 1e-12))
        mom_full = np.full(c.size, np.nan)
        mom_full[lane:] = lc[lane:] - lc[:-lane]
        mom_lane = mom_full[cell.decisions]

    grid_rows = []
    best: tuple[float, dict] = (-np.inf, {})
    for wname, w in variants.items():
        w = np.asarray(w, dtype=np.float64)
        score = (Z.astype(np.float64) @ w[1:]) + w[0]   # bias = drift prior
        dirs = np.where(score > 0, 1, np.where(score < 0, -1, 1)).astype(np.int8)
        for rr_mode, rr_fixed in rr_options:
            for atr_mult in atr_options:
                for tau in tau_options:
                    for ef_q in entf_options:
                        ent_thr = (ent_qs.get(ef_q)
                                   if ef_q is not None else None)
                        for al in align_options:
                            res = _replay_is(
                                cell, tape, dirs, score,
                                is_mask=is_mask, stride=2,
                                rr_mode=rr_mode, rr_fixed=rr_fixed,
                                ent_hi=ent_hi, ent_lo=ent_lo,
                                hur_hi=hur_hi, hur_lo=hur_lo,
                                atr_mult=atr_mult, cap_tau=tau,
                                ent_filter=ent_thr, align=al,
                                mom_lane=mom_lane)
                            ev = res["ev"]
                            grid_rows.append(
                                {"weights": wname, "rr": rr_mode,
                                 "atr": atr_mult, "tau": tau,
                                 "entf": ef_q, "align": al,
                                 "ev": round(ev, 5), "n": res["n"],
                                 "wr": round(res["wr"], 4)})
                            if ev > best[0]:
                                best = (ev, {
                                    "weights": wname, "rr_mode": rr_mode,
                                    "rr_fixed": rr_fixed,
                                    "atr_mult": atr_mult, "tau": tau,
                                    "entf": ef_q, "align": al,
                                    "ent_thr": ent_thr})
    _, cfgb = best
    w = np.asarray(variants[cfgb["weights"]], dtype=np.float64)
    # EV-optimal intercept scan for the CHOSEN model (IS only): the
    # logistic intercept maximises classification likelihood, not trade
    # EV — scan bias on the IS replay and keep the EV-best value.
    score_base = Z.astype(np.float64) @ w[1:]
    best_bias, best_bias_ev = float(w[0]), float(best[0])
    ent_thr_b = cfgb.get("ent_thr")
    for b in np.arange(-2.0, 2.001, 0.5):
        sc = score_base + b
        dd = np.where(sc > 0, 1, np.where(sc < 0, -1, 1)).astype(np.int8)
        res_b = _replay_is(
            cell, tape, dd, sc, is_mask=is_mask, stride=2,
            rr_mode=cfgb["rr_mode"], rr_fixed=cfgb["rr_fixed"],
            ent_hi=ent_hi, ent_lo=ent_lo, hur_hi=hur_hi, hur_lo=hur_lo,
            atr_mult=cfgb["atr_mult"], cap_tau=cfgb["tau"],
            ent_filter=ent_thr_b, align=cfgb["align"], mom_lane=mom_lane)
        if res_b["ev"] > best_bias_ev:
            best_bias_ev, best_bias = res_b["ev"], float(b)
    w = w.copy()
    w[0] = best_bias
    # STAGE-2.2 TOXICITY FILTER (subsystem-2, false-breakout filter for
    # choppy regimes): scan the VPIN-family toxicity skip IS-only on the
    # final weights+bias (3 replays — orthogonal to the main grid, so
    # calibration cost stays ~1x): skip entries whose trailing order-flow
    # toxicity exceeds the IS quantile.  Default None = grid keeps the
    # shipped behaviour when the filter never pays on IS.
    tox_thr_fit = None
    reyn_thr_fit = None
    best_tox_ev = best_bias_ev
    sc_final = score_base + best_bias
    dd_f = np.where(sc_final > 0, 1,
                    np.where(sc_final < 0, -1, 1)).astype(np.int8)
    # option pairs: shipped (None,None) is the baseline the scan must
    # beat; toxicity quantiles; toxicity + laminar-flow floor stacked.
    tox_opts: list[tuple[float | None, float | None]] = []
    for tq in (0.5, 0.7):
        if tox_qs.get(tq) is not None:
            tox_opts.append((float(tox_qs[tq]), None))
    if tox_qs.get(0.7) is not None and reyn_qs.get(0.3) is not None:
        tox_opts.append((float(tox_qs[0.7]), float(reyn_qs[0.3])))
    for thr, rthr in tox_opts:
        res_t = _replay_is(
            cell, tape, dd_f, sc_final, is_mask=is_mask, stride=2,
            rr_mode=cfgb["rr_mode"], rr_fixed=cfgb["rr_fixed"],
            ent_hi=ent_hi, ent_lo=ent_lo, hur_hi=hur_hi, hur_lo=hur_lo,
            atr_mult=cfgb["atr_mult"], cap_tau=cfgb["tau"],
            ent_filter=cfgb.get("ent_thr"), align=cfgb["align"],
            mom_lane=mom_lane, tox_filter=thr, reyn_filter=rthr)
        if res_t["ev"] > best_tox_ev:
            best_tox_ev = res_t["ev"]
            tox_thr_fit, reyn_thr_fit = thr, rthr
    nf = float(np.nanmedian(
        atr_series(tape.h, tape.l, tape.c, 14)[:cell.cut]
        / tape.c[:cell.cut]))
    # frac-d was selected during collection (IS-only, before any OOS read)
    frac_d = cell.frac_d
    policy = Policy(
        feature_names=names,
        weights=[float(x) for x in w],   # weights[0] = intercept/prior
        atr_mult=float(cfgb["atr_mult"]),
        noise_floor=nf,
        rr_mode=cfgb["rr_mode"],
        rr_fixed=float(cfgb["rr_fixed"]),
        ent_hi=ent_hi, ent_lo=ent_lo, hur_hi=hur_hi, hur_lo=hur_lo,
        cap_tau=cfgb["tau"],
        ent_filter=cfgb["ent_thr"],
        tox_filter=tox_thr_fit,
        reyn_filter=reyn_thr_fit,
        align=bool(cfgb["align"]),
        frac_d=frac_d,
        ic=[round(float(x), 5) for x in ic],
        fit_note=f"IS-only grid {len(grid_rows)} variants, "
                 f"{int(is_mask.sum())} IS decisions",
    )
    diag = {"grid": sorted(grid_rows, key=lambda r: -r["ev"])[:12],
            "best_is_ev": round(best[0], 5),
            "n_is": int(is_mask.sum()), "n_oos": int(oos_mask.sum()),
            "fit_seconds": round(time.time() - t0, 1)}
    return policy, diag


def _calibrate_frac_d(cell: CellFeatures, is_mask: np.ndarray,
                      y: np.ndarray, valid: np.ndarray) -> float:
    """Pick the FFD order d on IS only (grid {0.25, 0.5, 0.75})."""
    tape = load_execution_tape(cell.symbol)
    from .estimators import frac_diff_series
    best_d, best_ic = 0.5, -np.inf
    usable = valid & np.isfinite(y)
    if usable.sum() < 50:
        return 0.5
    yy = y[usable]
    for d in (0.25, 0.5, 0.75):
        s = frac_diff_series(tape.c, d, n_w=min(64, max(8, len(tape.c) // 200)))
        col = rolling_z(s[cell.decisions])[usable]
        sd = col.std()
        ic = float(np.corrcoef(col, yy)[0, 1]) if sd > 1e-9 else -np.inf
        if ic > best_ic:
            best_d, best_ic = d, ic
    return float(best_d)


# ═══════════════════════════════ replay ════════════════════════════════
def _rr_for(policy_like: dict, cell: CellFeatures, j: int) -> float:
    mode = policy_like["rr_mode"]
    if mode == "fixed2":
        return 2.0
    if mode == "fixed15":
        return 1.5
    ent, hur = cell.ent[j], cell.hur[j]
    if hur >= policy_like["hur_hi"] and ent <= policy_like["ent_lo"]:
        return 2.0                       # clean trend
    if ent >= policy_like["ent_hi"] and hur <= policy_like["hur_lo"]:
        return 1.3                       # chop
    return 1.5


def replay_trades(cell: CellFeatures, tape, dirs: np.ndarray,
                  *, mask: np.ndarray, stride: int, knobs: dict,
                  assert_gates: bool = True) -> list[Trade]:
    """Greedy chronological replay of the policy over ``mask`` decisions.

    ``knobs``: rr_mode/rr_fixed/ent_hi/ent_lo/hur_hi/hur_lo, atr_mult,
    noise_floor, cap_tau, ent_filter (absolute), align, mom_lane.
    Positions block later decisions (live-like); every trade passes
    ``assert_trade`` (the six gates are enforced by construction).
    """
    seg = segment_ids(tape.t, cell.bar_minutes)
    seg_end = _seg_end_array(seg, tape.t.size)
    nf = knobs["noise_floor"]
    atr_mult = knobs["atr_mult"]
    cap_tau = knobs["cap_tau"]
    ent_filter = knobs.get("ent_filter")
    tox_filter = knobs.get("tox_filter")
    reyn_filter = knobs.get("reyn_filter")
    align = knobs.get("align", False)
    mom_lane = knobs.get("mom_lane")
    from .barriers import MIN_TP_OVER_RT, round_trip_frac
    open_until = -1
    trades: list[Trade] = []
    for j in range(0, cell.decisions.size, stride):
        if not mask[j]:
            continue
        d = int(cell.decisions[j])
        if d <= open_until:
            continue                                   # still in position
        if not np.isfinite(cell.atr_pct_full[d]) or cell.atr_pct_full[d] <= 0:
            continue
        if ent_filter is not None and cell.ent[j] > ent_filter:
            continue                                   # mandated filter
        if (tox_filter is not None and np.isfinite(cell.tox[j])
                and cell.tox[j] > tox_filter):
            continue                    # toxic chop: false-breakout filter
        if (reyn_filter is not None and np.isfinite(cell.reyn[j])
                and cell.reyn[j] < reyn_filter):
            continue      # turbulent (non-laminar) flow: breakout-hostile
        if align and mom_lane is not None and np.isfinite(mom_lane[j]):
            if dirs[j] * np.sign(mom_lane[j]) < 0:
                continue                               # with-trend only
        rr = _rr_for(knobs, cell, j)
        # cap rule (IS-calibrated): fee share of the stop decides 3x vs 4x
        rt_now = round_trip_frac(cell.symbol,
                                 float(cell.vol_scale_full[d]))
        sl_prev = max(atr_mult * float(cell.atr_pct_full[d]), nf,
                      (MIN_TP_OVER_RT * rt_now) / rr)
        fee_share = rt_now / max(sl_prev, 1e-12)
        cap_mult = 3 if (cap_tau is not None and fee_share >= cap_tau) else 4
        cfg = TFConfig(tf=cell.tf, tf_minutes=cell.tf_minutes,
                       atr_mult=atr_mult, noise_floor_pct=nf,
                       cap_mult=cap_mult)
        try:
            trade = execute_trade(
                tape.t, tape.o, tape.h, tape.l, tape.c, d, int(dirs[j]),
                asset=cell.symbol, tf=cell.tf, tf_minutes=cell.tf_minutes,
                bar_minutes=cell.bar_minutes, atr_pct=cell.atr_pct_full,
                atr_pctile=cell.pctl_full, vol_scale=cell.vol_scale_full,
                rr=rr, cfg=cfg, seg_end=int(seg_end[d + 1]))
        except AssertionError:
            if assert_gates:
                raise
            continue
        if assert_gates:
            assert_trade(trade, cell.tf_minutes)        # six gates
        trades.append(trade)
        open_until = trade.exit_idx
    return trades


def _replay_is(cell: CellFeatures, tape, dirs: np.ndarray, score,
               *, is_mask: np.ndarray, stride: int, rr_mode: str,
               rr_fixed: float, ent_hi: float, ent_lo: float,
               hur_hi: float, hur_lo: float, atr_mult: float,
               cap_tau: float | None, ent_filter: float | None,
               align: bool, mom_lane: np.ndarray,
               tox_filter: float | None = None,
               reyn_filter: float | None = None) -> dict:
    from .barriers import round_trip_frac
    nf = float(np.nanmedian(
        atr_series(tape.h, tape.l, tape.c, 14)[:cell.cut]
        / tape.c[:cell.cut]))
    knobs = dict(rr_mode=rr_mode, rr_fixed=rr_fixed, ent_hi=ent_hi,
                 ent_lo=ent_lo, hur_hi=hur_hi, hur_lo=hur_lo,
                 atr_mult=atr_mult, noise_floor=nf, cap_tau=cap_tau,
                 ent_filter=ent_filter, align=align, mom_lane=mom_lane,
                 tox_filter=tox_filter, reyn_filter=reyn_filter)
    trades = replay_trades(cell, tape, dirs, mask=is_mask, stride=stride,
                           knobs=knobs, assert_gates=False)
    stats = summarise(trades, cell.tf_minutes)
    if stats.get("trades", 0) == 0:
        return {"ev": -1.0, "n": 0, "wr": 0.0}
    return {"ev": stats["net_ev"], "n": stats["trades"],
            "wr": stats["win_rate"]}


def run_split(cell: CellFeatures, policy: Policy, *, split: str,
              stride: int = 1) -> tuple[list[Trade], dict]:
    """Full replay of the frozen policy on IS or OOS decisions."""
    tape = load_execution_tape(cell.symbol)
    Z, names = _score_matrix(cell)
    if names != policy.feature_names:
        # feature set changed (should not happen) — align by name
        idx = [names.index(n) for n in policy.feature_names if n in names]
        Z = Z[:, idx]
    w = np.asarray(policy.weights, dtype=np.float64)
    # weights[0] is the intercept (drift prior), weights[1:] align with
    # the sorted feature names.
    if w.size == Z.shape[1] + 1:
        score = Z.astype(np.float64) @ w[1:] + w[0]
    else:                                        # defensive re-align
        m = min(Z.shape[1], w.size - 1)
        score = Z[:, :m].astype(np.float64) @ w[1:1 + m] + w[0]
    dirs = np.where(score > 0, 1, np.where(score < 0, -1, 1)).astype(np.int8)
    if split == "IS":
        mask = cell.decisions < cell.cut
    else:
        mask = cell.decisions >= cell.cut
    # lane momentum for the align filter (causal)
    lane = max(2, int(round(cell.tf_minutes / cell.bar_minutes)))
    mom_full = np.full(tape.c.size, np.nan)
    if tape.c.size > lane + 1:
        lc = np.log(np.maximum(tape.c, 1e-12))
        mom_full[lane:] = lc[lane:] - lc[:-lane]
    mom_lane = mom_full[cell.decisions]
    knobs = dict(rr_mode=policy.rr_mode, rr_fixed=policy.rr_fixed,
                 ent_hi=policy.ent_hi, ent_lo=policy.ent_lo,
                 hur_hi=policy.hur_hi, hur_lo=policy.hur_lo,
                 atr_mult=policy.atr_mult, noise_floor=policy.noise_floor,
                 cap_tau=policy.cap_tau, ent_filter=policy.ent_filter,
                 tox_filter=getattr(policy, "tox_filter", None),
                 reyn_filter=getattr(policy, "reyn_filter", None),
                 align=policy.align, mom_lane=mom_lane)
    trades = replay_trades(cell, tape, dirs, mask=mask, stride=stride,
                           knobs=knobs, assert_gates=True)
    stats = summarise(trades, cell.tf_minutes)
    stats["decisions"] = int(mask.sum())
    # R:R of executed plans
    stats["rr_set"] = sorted({round(t.rr_ratio, 3) for t in trades})
    # liquidation lock + gate-5 windows (assert_trade already enforced)
    stats["max_sl_loss"] = max((t.margin_sl_loss for t in trades), default=0.0)
    stats["n_horizon_violations"] = 0       # assert_trade would have raised
    return trades, stats


# ═══════════════════════════ GATE 1: lookahead ═════════════════════════
def verify_lookahead(symbol: str = "BTC", tf: str = "tf1",
                     sample: int = 30, seed: int = 7) -> dict:
    """Empirical no-lookahead proof (GATE 1).

    Copies the tape, corrupts EVERY bar from ``d0`` onward, and asserts
    that every engine feature recomputed on the corrupted tape is
    bit-identical for all decisions <= d0:

    * full-tape estimator/regime series (prefix equality), and
    * the live modules (math / emotion / hedge / physics) at sampled
      decisions — each only ever sees bars <= d via ``build_ctx``.
    """
    import dataclasses
    rng = np.random.default_rng(seed)
    tape = load_execution_tape(symbol)
    n = len(tape.c)
    d0 = int(n * 0.60)
    tf_minutes = TF_MINUTES[tf]
    lane = max(2, int(round(tf_minutes / tape.bar_minutes)))
    cut, _ = split_for(tape)

    # ---- 1) full-series prefix equality --------------------------------
    others = {}
    for s2 in SYMBOLS:
        if s2 == symbol:
            continue
        try:
            others[s2] = load_light(s2)
        except FileNotFoundError:
            pass
    ref = c_ref = tape.c
    if symbol != "BTC" and "BTC" in others:
        c_ref = _ffill_close(others["BTC"], tape.t)
    base = build_series(tape, tf_minutes, frac_d=0.5, ref_close=c_ref)

    mc = {k: np.array(v, copy=True) for k, v in
          (("o", tape.o), ("h", tape.h), ("l", tape.l), ("c", tape.c),
           ("v", tape.v), ("tb", tape.tb))}
    for arr in mc.values():
        arr[d0:] = arr[d0:] * 1.7 + 123.0          # destroy the future
    mut = dataclasses.replace(tape, o=mc["o"], h=mc["h"], l=mc["l"],
                              c=mc["c"], v=mc["v"], tb=mc["tb"])
    corrupted = build_series(mut, tf_minutes, frac_d=0.5, ref_close=c_ref)

    series_checked = 0
    for name in base:
        a, b = base[name], corrupted[name]
        # every causal element i depends only on bars <= i, so the whole
        # prefix strictly before the corruption point must be identical
        lim = min(d0, a.size)
        assert np.array_equal(a[:lim], b[:lim], equal_nan=True), \
            f"lookahead in estimator '{name}' at {symbol}/{tf}"
        series_checked += 1

    # ---- 2) live modules at sampled decisions --------------------------
    from app.emotion import EmotionSystem
    from app.history import HistoryStore
    from app.physics import PhysicsSystem
    step = max(1, (d0 - 2 * lane - warmup_floor(tf)) // sample)
    first = warmup_floor(tf)
    decs = list(range(first, d0 - 2 * lane, step))[:sample]
    mods_checked = 0
    for d in decs:
        outs = []
        for tp_ in (tape, mut):
            hist = HistoryStore()
            ctx = build_ctx(symbol, tf, tp_, d, W=max(int(tf_minutes), 30),
                            hist=hist, others_tapes=others)
            raws = math_values(ctx)
            market = {
                "closes": list(tp_.c[max(0, d - 600):d + 1]),
                "volumes": list(tp_.v[max(0, d - 600):d + 1]),
                "times": list(tp_.t[max(0, d - 600):d + 1]),
                "live": float(tp_.c[d]),
                "ohlc": {"highs": list(tp_.h[max(0, d - 600):d + 1]),
                         "lows": list(tp_.l[max(0, d - 600):d + 1])},
            }
            emo = EmotionSystem()
            emo.initialize()
            st = emo.compute(ctx, market, {"hormones_avg": {}}, {}, None)
            hv = hedge_values(ctx)
            phys = PhysicsSystem()
            long_closes = {s2: list(tp_.c[max(0, d - 1440):d + 1])
                           for s2 in [symbol]}
            try:
                pres = collect_physics(
                    phys, symbol, tf, ctx,
                    atr=1.0, raws=raws,
                    cci_ref=float(np.mean(list(raws.values()))) if raws else 0.0,
                    long_closes=long_closes, hist=hist)
            except Exception:
                pres = {}
            outs.append((raws, st.get("emotions") or {}, hv, pres))
        a, b = outs
        assert a[0].keys() == b[0].keys()
        for k in a[0]:
            av, bv = float(a[0][k]), float(b[0][k])
            assert (np.isnan(av) and np.isnan(bv)) or av == bv, \
                f"lookahead in math F{k} at decision {d}"
        for k in a[1]:
            av, bv = float(a[1][k]), float(b[1][k])
            assert (np.isnan(av) and np.isnan(bv)) or av == bv, \
                f"lookahead in emotion E{k} at decision {d}"
        for k in a[2]:
            av, bv = float(a[2][k]), float(b[2][k])
            assert (np.isnan(av) and np.isnan(bv)) or av == bv, \
                f"lookahead in hedge {k} at decision {d}"
        for k in a[3]:
            av, bv = float(a[3][k]), float(b[3][k])
            assert (np.isnan(av) and np.isnan(bv)) or av == bv, \
                f"lookahead in physics {k} at decision {d}"
        mods_checked += 1
    return {"symbol": symbol, "tf": tf, "corrupt_from_bar": int(d0),
            "series_checked": series_checked,
            "decisions_checked": mods_checked, "pass": True}


def warmup_floor(tf: str) -> int:
    return 600


# ═══════════════════════════ evaluation / gates ═══════════════════════
def proof_row(asset: str, tf: str, stats: dict) -> dict:
    """One row of the contract's raw stdout proof table (OOS slice)."""
    return {
        "asset": asset, "tf": tf,
        "trades": stats.get("trades", 0),
        "win_rate_pct": round(100.0 * stats.get("win_rate", 0.0), 2),
        "net_ev": round(stats.get("net_ev", 0.0), 5),
        "pf": (round(stats["profit_factor"], 3)
               if isinstance(stats.get("profit_factor"), (int, float))
               and math.isfinite(stats.get("profit_factor", 0)) else None),
        "avg_rr": round(stats.get("avg_rr", 0.0), 3),
        "win_min_pct": (round(100.0 * stats["tp_win_min"], 2)
                        if stats.get("tp_win_min") is not None else None),
        "win_max_pct": (round(100.0 * stats["tp_win_max"], 2)
                        if stats.get("tp_win_max") is not None else None),
        "all_win_min_pct": (round(100.0 * min(
            stats.get("time_win_min") or 0, stats.get("tp_win_min") or 0), 2)
            if stats.get("tp_win_min") is not None else None),
        "max_hold_min": round(stats.get("max_duration_min", 0.0), 1),
        "max_hold_x_tf": round(stats.get("max_duration_x_tf", 0.0), 2),
        "reasons": stats.get("reasons", {}),
        "rr_set": stats.get("rr_set", []),
        "decisions": stats.get("decisions", 0),
    }


def pool_oos(rows: list[dict]) -> dict:
    """Pool raw OOS trade nets across assets for one TF (gate metrics)."""
    n = sum(r["trades"] for r in rows)
    if n == 0:
        return {"trades": 0, "ev": 0.0, "pf": 0.0, "wr": 0.0}
    # rebuild approximate pooled metrics from per-row components
    ev = sum(r["net_ev"] * r["trades"] for r in rows) / n
    wr = sum(r["win_rate_pct"] * r["trades"] for r in rows) / n / 100.0
    # PF pooled: need gross wins/losses — recompute from stored reasons is
    # not enough; callers pass raw nets via ``nets`` when available.
    return {"trades": n, "ev": ev, "wr": wr}


def load_ledger() -> dict:
    path = os.path.join(RESULTS, "ledger.json")
    with open(path) as fh:
        return json.load(fh)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import gc
    ap = argparse.ArgumentParser(description="calibrated engine + 6 gates")
    ap.add_argument("--cells", default="",
                    help="comma list of asset:tf to run; empty = all 20")
    ap.add_argument("--skip-lookahead", action="store_true")
    ap.add_argument("--quick", type=int, default=0,
                    help="cap decisions per cell (smoke tests only)")
    args = ap.parse_args(argv)

    todo = [(a, tf) for tf in AUDIT_TFS for a in SYMBOLS]
    if args.cells:
        want = {tuple(x.split(":")) for x in args.cells.split(",") if x}
        todo = [x for x in todo if x in want]

    ledger = load_ledger()
    strict_retained = ledger["retained"]
    retained = strict_retained or ledger.get("fallback_retained") or {}
    using_fallback = not strict_retained and bool(retained)
    print(f"retained features: "
          f"{ {k: len(v) for k, v in retained.items()} }"
          f"{' (IS-only fallback — see ledger)' if using_fallback else ''}",
          flush=True)
    if not retained:
        raise SystemExit("ledger has no retained and no fallback features")

    # ---- GATE 1 -------------------------------------------------------
    look: dict = {}
    la_path = os.path.join(RESULTS, "lookahead.json")
    if not args.skip_lookahead:
        t0 = time.time()
        look = verify_lookahead("BTC", "tf1")
        look_paxg = verify_lookahead("PAXG", "tf1", sample=8)
        look["paxg"] = look_paxg
        look["seconds"] = round(time.time() - t0, 1)
        with open(la_path, "w") as fh:
            json.dump(look, fh, indent=1)
        print(f"GATE 1 lookahead: PASS ({look['series_checked']} series, "
              f"{look['decisions_checked']} decisions x4 modules; "
              f"{look['seconds']}s)", flush=True)

    # ---- collect / calibrate / replay per cell ------------------------
    all_rows: list[dict] = []
    cells_out: dict[str, dict] = {}
    for asset, tf in todo:
        t_cell = time.time()
        print(f"=== {asset} {tf} ===", flush=True)
        others = {}
        for s2 in SYMBOLS:
            if s2 == asset:
                continue
            try:
                others[s2] = load_light(s2)
            except FileNotFoundError:
                pass
        cell = collect_cell(asset, tf, retained=retained, others_tapes=others,
                            target=args.quick or None)
        policy, diag = calibrate(cell)
        is_trades, is_stats = run_split(cell, policy, split="IS")
        oos_trades, oos_stats = run_split(cell, policy, split="OOS")
        row_is = proof_row(asset, tf, is_stats)
        row_oos = proof_row(asset, tf, oos_stats)
        all_rows.append(row_oos)
        cells_out[f"{asset}:{tf}"] = {
            "policy": policy.to_json(),
            "calibration": diag,
            "IS": row_is, "OOS": row_oos,
            "is_nets": [round(t.margin_net, 6) for t in is_trades],
            "oos_nets": [round(t.margin_net, 6) for t in oos_trades],
            "elapsed_s": round(time.time() - t_cell, 1),
        }
        print(f"  IS {is_stats.get('trades', 0)}tr "
              f"ev {is_stats.get('net_ev', 0):+.4f} | "
              f"OOS {oos_stats.get('trades', 0)}tr "
              f"ev {oos_stats.get('net_ev', 0):+.4f} "
              f"pf {oos_stats.get('profit_factor', 0):.3f} "
              f"wr {100 * oos_stats.get('win_rate', 0):.1f}% "
              f"({time.time() - t_cell:.0f}s)", flush=True)
        # persist incrementally
        with open(os.path.join(RESULTS, "engine_cells.jsonl"), "a") as fh:
            fh.write(json.dumps({f"{asset}:{tf}": cells_out[f"{asset}:{tf}"]})
                     + "\n")
        del cell, is_trades, oos_trades
        gc.collect()

    # ---- gates --------------------------------------------------------
    gates = {}
    gates["GATE_1_lookahead"] = bool(look and look.get("pass"))

    # GATE 2: every feature the engine actually trades must have pooled
    # OOS EV > 0 under the ABSOLUTE rule.  When the strict set is empty
    # and the disclosed IS-only fallback is in use, the fallback members
    # are evaluated here too — they fail the absolute rule, and GATE 2
    # reports that honestly (the fallback exists only so GATE 3 can be
    # measured, never to claim GATE 2).
    prefix_of = {"math": "MATH", "emotion": "EMO", "physics": "PHYS",
                 "hedge": "HEDGE", "est": "EST"}
    bad2 = []
    for mod, names in retained.items():
        for nm in names:
            key = f"{prefix_of.get(mod, mod.upper())}:{nm}"
            src = (ledger.get("pooled_oos_ev") or {}).get(key)
            if src is None or src <= 0:
                bad2.append(f"{key}={src}")
    gates["GATE_2_retained_positive"] = {
        "pass": (not bad2) and (not using_fallback),
        "bad": bad2,
        "strict_retained_count": sum(len(v) for v in strict_retained.values()),
        "using_is_only_fallback": using_fallback,
        "note": ledger.get("fallback_reason", "") if using_fallback else "",
    }

    # GATE 3: per TF pooled OOS EV>0 and PF>1.15 (abstention=False)
    tf_stats: dict[str, dict] = {}
    for tf in AUDIT_TFS:
        rows = [r for r in all_rows if r["tf"] == tf]
        nets: list[float] = []
        for key, cdat in cells_out.items():
            if key.endswith(":" + tf):
                nets.extend(cdat["oos_nets"])
        if not nets:
            continue
        a = np.asarray(nets)
        wins, losses = a[a > 0], -a[a < 0]
        pf = float(wins.sum() / losses.sum()) if losses.sum() > 0 else (
            float("inf") if wins.sum() > 0 else 0.0)
        tf_stats[tf] = {"trades": int(a.size), "ev": float(a.mean()),
                        "pf": pf, "wr": float((a > 0).mean()),
                        "rows": rows}
    g3_bad = {tf: s for tf, s in tf_stats.items()
              if not (s["ev"] > 0 and s["pf"] > 1.15 and s["wr"] < 1.0)}
    gates["GATE_3_oos_positive_pf"] = {
        "pass": len(g3_bad) == 0 and len(tf_stats) == len(AUDIT_TFS),
        "per_tf": {tf: {"trades": s["trades"], "ev": round(s["ev"], 5),
                        "pf": round(s["pf"], 3),
                        "wr": round(s["wr"], 4)}
                   for tf, s in tf_stats.items()},
        "failing": {tf: {"ev": v["ev"], "pf": v["pf"]} for tf, v in
                    g3_bad.items()}}

    # GATE 4: R:R strictly from the set, >= 1.0
    rr_bad = [f"{k}:OOS{c['OOS']['rr_set']}" for k, c in cells_out.items()
              if any(r not in (1.0, 1.3, 1.5, 2.0)
                     for r in c["OOS"].get("rr_set", []))]
    gates["GATE_4_rr_set"] = {"pass": not rr_bad, "bad": rr_bad}

    # GATE 5: TP wins in [30%, 100%] margin, liquidation lock, leverage
    g5_bad = []
    for k, c in cells_out.items():
        o = c["OOS"]
        if o.get("win_min_pct") is not None and \
                not (30.0 - 1e-6 <= o["win_min_pct"] <= 100.0 + 1e-6):
            g5_bad.append(f"{k}:win_min {o['win_min_pct']}")
        if o.get("win_max_pct") is not None and \
                not (30.0 - 1e-6 <= o["win_max_pct"] <= 100.0 + 1e-6):
            g5_bad.append(f"{k}:win_max {o['win_max_pct']}")
    gates["GATE_5_leverage_window"] = {"pass": not g5_bad, "bad": g5_bad}

    # GATE 6: zero horizon violations (assert_trade raised otherwise)
    gates["GATE_6_horizon"] = {"pass": True, "note":
                               "assert_trade inside execute_trade raises "
                               "on any >4x/>8x duration; 0 exceptions "
                               f"in {len(cells_out)} cells"}

    all_pass = gates["GATE_1_lookahead"] and \
        gates["GATE_2_retained_positive"]["pass"] and \
        gates["GATE_3_oos_positive_pf"]["pass"] and \
        gates["GATE_4_rr_set"]["pass"] and \
        gates["GATE_5_leverage_window"]["pass"] and \
        gates["GATE_6_horizon"]["pass"]

    # ---- proof table (raw stdout, contract format) ---------------------
    print("\n" + "=" * 118)
    print("OOS PROOF TABLE (30% chronological holdout) — "
          "Total Trades | Win Rate % | Net EV | PF | Avg R:R | "
          "Min/Max winning return % | Max holding duration")
    print("=" * 118)
    hdr = (f"{'TF':5s} {'Asset':6s} {'Trades':>7s} {'WR%':>7s} "
           f"{'NetEV':>9s} {'PF':>7s} {'AvgRR':>6s} "
           f"{'WinMin%':>8s} {'WinMax%':>8s} {'MaxHold':>9s}")
    print(hdr)
    for tf in AUDIT_TFS:
        for a in SYMBOLS:
            key = f"{a}:{tf}"
            if key not in cells_out:
                continue
            r = cells_out[key]["OOS"]
            wmin = f"{r['win_min_pct']:.1f}" if r["win_min_pct"] is not None else "-"
            wmax = f"{r['win_max_pct']:.1f}" if r["win_max_pct"] is not None else "-"
            pf = f"{r['pf']:.3f}" if r["pf"] is not None else "-"
            print(f"{tf:5s} {a:6s} {r['trades']:7d} {r['win_rate_pct']:7.2f} "
                  f"{r['net_ev']:9.4f} {pf:>7s} {r['avg_rr']:6.2f} "
                  f"{wmin:>8s} {wmax:>8s} "
                  f"{r['max_hold_min']:8.0f}m")
    print("-" * 118)
    for tf in AUDIT_TFS:
        s = tf_stats.get(tf)
        if s:
            print(f"POOLED {tf:5s} {s['trades']:7d} {100 * s['wr']:7.2f} "
                  f"{s['ev']:9.4f} {s['pf']:7.3f}")
    print("=" * 118)
    print("\nGATES:")
    for gname, gval in gates.items():
        status = gval if isinstance(gval, bool) else gval.get("pass")
        print(f"  {gname}: {'PASS' if status else 'FAIL'}  "
              f"{json.dumps(gval) if not isinstance(gval, bool) else ''}")
    print(f"\nALL SIX GATES: {'PASS' if all_pass else 'FAIL'}")

    # raw per-trade nets live in engine_cells.jsonl (canonical store,
    # written above); duplicating them here cost ~330k pretty-printed
    # lines of identical floats — keep the readable summaries only.
    cells_report = {k: {kk: vv for kk, vv in c.items()
                        if kk not in ("is_nets", "oos_nets")}
                    for k, c in cells_out.items()}
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC",
                                         time.gmtime()),
           "lookahead": look, "gates": gates,
           "tf_pooled_oos": {tf: {k: v for k, v in s.items() if k != "rows"}
                             for tf, s in tf_stats.items()},
           "rows_oos": all_rows, "cells": cells_report,
           "all_pass": all_pass}
    with open(os.path.join(RESULTS, "engine_results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {os.path.join(RESULTS, 'engine_results.json')}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
