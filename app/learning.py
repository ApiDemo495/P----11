"""Section 10 — the permanently active auto-learning system.

Three timescales:
  * MICRO  — every GRC (η updates live in cci/emotion/physics/brain; this
             module keeps the accuracy windows, brain influence weights and
             adaptive rates that drive them)
  * MACRO  — every 15 GRCs (probation/bonus, redundancy pruning, Brain-4
             biological loop, Weibull + λ_critical recalibration)
  * DEEP   — every 247 minutes (diagnostic mode, Bgn anchor, HMM retrain,
             Weibull × 5 regimes, subsystem weight re-shares)

Everything is persisted to LEARN_STATE_FILE so learning resumes exactly
where it left off between sessions.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import json
import math
import os
import tempfile
import time
from collections import deque
from typing import Any

from .config import (
    ACCURACY_ROLLING,
    CORE_SIGNAL_IDS,
    DEEP_DIAGNOSTIC_HR,
    DEEP_PERIOD_MINUTES,
    DEEP_RIGHT_BOOST,
    DEEP_WRONG_CUT,
    ETA_BRAIN,
    ETA_EMOTION,
    ETA_MICRO,
    ETA_PHYSICS,
    HIGH_ALERT_HIGH,
    HIGH_ALERT_LOW,
    HIGH_ALERT_PROBATION,
    LEARN_STATE_FILE,
    MACRO_ACC_WINDOW,
    MACRO_BONUS,
    MACRO_CORR_REDUNDANCY,
    MACRO_CUT,
    MACRO_PERIOD_GRC,
    MACRO_PROBATION,
    SUBSYSTEM_BEARINGS,
    SUBSYSTEM_SHARES_INIT,
    SYMBOL_ORDER,
    TF_ORDER,
    WEIGHT_IDS,
    WEIGHT_MAX,
    WEIGHT_MIN,
)

_EPOCH = deque


class HedgeMW:
    """Stage-2.7 EXP3-HEDGE multiplicative weights over formula ids
    (subsystem-7) — replaces flat fid averaging with online
    multiplicative-weights updates.

    Every scored GRC grades ALL fids that spoke (full-information
    Hedge): ``w_i ← w_i · exp(η · r_i)`` with r ∈ {0, 1}, renormalised
    each update. An exploration floor (γ spread uniformly) keeps every
    fid alive, and ``floor_n`` gates the OUTPUT: a fid with fewer than
    ``floor_n`` scored windows reports factor 1.0 — unmeasured stays
    neutral (honest cold start), and the factor is clamped to
    [0.92, 1.08] so Hedge tilts the score, never hijacks it.
    """

    def __init__(self, eta: float = 0.30, gamma: float = 0.10,
                 floor_n: int = 12, cap: float = 500) -> None:
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.floor_n = int(floor_n)
        self.cap = int(cap)
        self.w: dict[int, float] = {}
        self.n: dict[int, int] = {}

    def update(self, fid: int, correct: bool) -> None:
        wi = self.w.get(fid, 1.0) * math.exp(
            self.eta if correct else 0.0)
        self.w[fid] = wi
        self.n[fid] = min(self.n.get(fid, 0) + 1, self.cap)
        # renormalise ALL weights to sum 1 (Hedge normalisation)
        total = sum(self.w.values()) or 1.0
        for k in list(self.w):
            self.w[k] /= total

    def factor(self, fid: int) -> float:
        n = self.n.get(fid, 0)
        if n < self.floor_n or not self.w:
            return 1.0
        k = len(self.w)
        mix = (1.0 - self.gamma) * self.w.get(fid, 1.0 / k) \
            + self.gamma / k
        return round(max(0.92, min(1.08, mix * k)), 4)

    def status(self) -> dict:
        return {str(f): {"n": int(self.n.get(f, 0)),
                         "w": round(self.w.get(f, 0.0), 4),
                         "factor": self.factor(f)}
                for f in sorted(self.n)}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _pearson(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    a, b = a[-n:], b[-n:]
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 1e-18 or vb <= 1e-18:
        return 0.0
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return max(-1.0, min(1.0, cov / math.sqrt(va * vb)))


class HMM2:
    """2-state Gaussian HMM with Baum-Welch (Section 10, deep step 6).

    Kept as MSRC's regime-context module; the MSRC formula itself is the
    exact Part-1 transcription and is NOT modified by this trainer.
    """

    def __init__(self) -> None:
        self.pi = [0.5, 0.5]
        self.A = [[0.9, 0.1], [0.1, 0.9]]
        self.mu = [0.0, 0.0]
        self.var = [1e-4, 1e-4]
        self.n_iter = 0
        self.last_loglik = None

    def fit(self, series: list[float], iters: int = 8) -> float:
        """Baum-Welch; returns the final mean log-likelihood per step."""
        xs = [float(x) for x in series[-247:]]     # full TF4 window
        n = len(xs)
        if n < 12:
            return float("nan")
        # init by split
        srt = sorted(xs)
        self.mu = [srt[n // 4], srt[(3 * n) // 4]]
        self.var = [max(1e-10, _var(xs, self.mu[0])), max(1e-10, _var(xs, self.mu[1]))]
        ll = float("nan")
        for _ in range(iters):
            # E-step (scaled forward-backward)
            alpha = [[0.0, 0.0] for _ in range(n)]
            beta = [[0.0, 0.0] for _ in range(n)]
            c = [0.0] * n
            for i, x in enumerate(xs):
                a_i = [
                    (self.pi[s] if i == 0 else alpha[i - 1][0] * self.A[0][s]
                     + alpha[i - 1][1] * self.A[1][s]) * self._pdf(x, s)
                    for s in (0, 1)
                ]
                c[i] = max(1e-300, a_i[0] + a_i[1])
                alpha[i] = [a_i[0] / c[i], a_i[1] / c[i]]
            beta[n - 1] = [1.0 / c[n - 1], 1.0 / c[n - 1]]
            for i in range(n - 2, -1, -1):
                beta[i] = [
                    sum(self.A[s][j] * self._pdf(xs[i + 1], j) * beta[i + 1][j]
                        for j in (0, 1)) / c[i + 1]
                    for s in (0, 1)
                ]
            # gammas + xi
            gam = []
            for i in range(n):
                g = [alpha[i][s] * beta[i][s] for s in (0, 1)]
                tot = g[0] + g[1] or 1e-300
                gam.append([g[0] / tot, g[1] / tot])
            # M-step
            pi0 = gam[0]
            a_num = [[0.0, 0.0], [0.0, 0.0]]
            a_den = [0.0, 0.0]
            for i in range(n - 1):
                for s in (0, 1):
                    for j in (0, 1):
                        xi = (alpha[i][s] * self.A[s][j]
                              * self._pdf(xs[i + 1], j) * beta[i + 1][j])
                        a_num[s][j] += xi
                    a_den[s] += a_num[s][0] + a_num[s][1]
            for s in (0, 1):
                if a_den[s] > 1e-300:
                    self.A[s] = [a_num[s][j] / a_den[s] for j in (0, 1)]
            for s in (0, 1):
                gw = sum(gam[i][s] for i in range(n))
                if gw > 1e-12:
                    self.mu[s] = sum(gam[i][s] * xs[i] for i in range(n)) / gw
                    self.var[s] = max(
                        1e-12,
                        sum(gam[i][s] * (xs[i] - self.mu[s]) ** 2
                            for i in range(n)) / gw,
                    )
            self.pi = pi0
            ll = sum(math.log(x) for x in c) / n
        self.n_iter += 1
        self.last_loglik = ll
        return ll

    def _pdf(self, x: float, s: int) -> float:
        var = max(self.var[s], 1e-12)
        return math.exp(-0.5 * (x - self.mu[s]) ** 2 / var) / math.sqrt(
            2 * math.pi * var)

    def state_probability(self, series: list[float]) -> float:
        """P(state=1 | last observation) — the 'hot' regime posterior."""
        if not series:
            return 0.5
        p = [self.pi[s] * self._pdf(float(series[-1]), s) for s in (0, 1)]
        tot = p[0] + p[1]
        return p[1] / tot if tot > 0 else 0.5

    def to_dict(self) -> dict:
        return {"pi": self.pi, "A": self.A, "mu": self.mu, "var": self.var,
                "n_iter": self.n_iter, "last_loglik": self.last_loglik}

    def load_dict(self, d: dict) -> None:
        try:
            self.pi = [float(x) for x in d["pi"]]
            self.A = [[float(x) for x in row] for row in d["A"]]
            self.mu = [float(x) for x in d["mu"]]
            self.var = [float(x) for x in d["var"]]
            self.n_iter = int(d.get("n_iter", 0))
            self.last_loglik = d.get("last_loglik")
        except (KeyError, TypeError, ValueError) as _sexc:
            _silence_rec("learning:231", _sexc)


def _var(xs: list[float], mu: float) -> float:
    return sum((x - mu) ** 2 for x in xs) / max(1, len(xs))


#: ONLINE LIVE SELF-CORRECTING WIN-RATE CONTROLLER (mandate
#: 2026-12-10).  Rolling settled live outcomes per WR-tier button;
#: when a tier's realized rolling win rate dips below its button
#: target the controller tightens τ upward (an additive score
#: haircut) and steps R_T down one ladder rung — per deficit step —
#: until the rolling rate recovers.  Purely a function of the
#: rolling window (no hidden state machine): the adjustment shrinks
#: back to zero the moment the rolling WR clears the floor, so a
#: recovered tier immediately re-widens.
TIER_CTL_WINDOW = 30              # settled live outcomes per tier
TIER_CTL_MIN_N = 10               # rolling n before the controller speaks
TIER_CTL_TAU_STEP = 0.03          # τ additive tighten per deficit step
TIER_CTL_MAX_STEPS = 3            # never more than 3 rungs/0.09 tighter
TIER_CTL_DEFICIT_STEP = 0.05      # 5pp below the floor = one step


class TierWinController:
    """Rolling per-tier WR tracking → (τ tighten, R_T rung step)."""

    def __init__(self) -> None:
        self._ring: dict[str, deque] = {}

    def record(self, tier: str, won: bool) -> None:
        ring = self._ring.setdefault(str(tier), deque(
            maxlen=TIER_CTL_WINDOW))
        ring.append(1.0 if won else 0.0)

    def rolling(self, tier: str) -> tuple[float | None, int]:
        ring = self._ring.get(str(tier))
        if not ring:
            return None, 0
        return (sum(ring) / len(ring), len(ring))

    def steps(self, tier: str, target: float) -> int:
        """Deficit-driven tighten steps: 0 once the floor is cleared."""
        wr, n = self.rolling(tier)
        if wr is None or n < TIER_CTL_MIN_N:
            return 0
        try:
            t = float(target)
        except (TypeError, ValueError):
            return 0
        if wr >= t - 1e-12:
            return 0
        deficit = t - wr
        return min(TIER_CTL_MAX_STEPS,
                   max(1, int(deficit / TIER_CTL_DEFICIT_STEP + 0.999)))

    def adjustment(self, tier: str, target: float) -> dict:
        """``{active, steps, tau_add, rung_skip, wr, n, why}``."""
        steps = self.steps(tier, target)
        wr, n = self.rolling(tier)
        return {"active": steps > 0, "steps": steps,
                "tau_add": round(TIER_CTL_TAU_STEP * steps, 4),
                "rung_skip": steps,
                "wr": (round(wr, 4) if wr is not None else None),
                "n": n,
                "why": (f"rolling WR {wr:.1%} < {float(target):.0%} "
                        f"over n={n} — τ +{TIER_CTL_TAU_STEP * steps:.3f}, "
                        f"R_T down {steps} rung(s)"
                        if steps else
                        (f"rolling WR {wr:.1%} holds {float(target):.0%} "
                         f"over n={n}" if wr is not None
                         else "no settled live outcomes yet"))}

    def to_dict(self) -> dict:
        return {t: [int(x) for x in ring]
                for t, ring in self._ring.items() if ring}

    def load_dict(self, d: dict) -> None:
        if not isinstance(d, dict):
            return
        for t, vals in d.items():
            try:
                ring = deque((1.0 if v else 0.0 for v in vals),
                             maxlen=TIER_CTL_WINDOW)
            except (TypeError, ValueError):
                continue
            if ring:
                self._ring[str(t)] = ring


class LearningSystem:
    """Owns every Section-10/14 learning state that outlives a single GRC."""

    def __init__(self) -> None:
        # --- online WR-tier win-rate controller (closed-loop) ----------
        self.tier_win = TierWinController()
        # --- adaptive rates (high-alert mode doubles them) ---------------
        self.rates = {"micro": ETA_MICRO, "brain": ETA_BRAIN,
                      "emotion": ETA_EMOTION, "physics": ETA_PHYSICS}
        self.high_alert = False
        self.probation_threshold = MACRO_PROBATION

        # --- accuracy windows -------------------------------------------
        # per-formula all-time correctness (last 500 scored GRCs)
        self.acc500: dict[int, deque] = {f: _EPOCH(maxlen=500)
                                         for f in WEIGHT_IDS}
        # per (formula, tf) and per (formula, asset) last-100 correctness
        self.acc_tf: dict[tuple[int, str], deque] = {}
        self.acc_sym: dict[tuple[int, str], deque] = {}
        # per-timeframe hit-rate windows for the accuracy target
        self.tf_hits: dict[str, deque] = {tf: _EPOCH(maxlen=ACCURACY_ROLLING)
                                          for tf in TF_ORDER}   # 1=tp,0=sl
        self.tf_hr: dict[str, float] = {tf: 0.5 for tf in TF_ORDER}

        # --- macro state -------------------------------------------------
        self.probation: dict[tuple[str, str, int], float] = {}  # until ts
        self.macro_tone = 0.0             # Brain-4 DN controller tone
        self.last_macro_grc = -10 ** 9
        self.macro_count = 0

        # --- deep state --------------------------------------------------
        self.last_deep_ts = 0.0
        self.deep_count = 0
        self.diagnostic_until: dict[tuple[str, str], float] = {}
        self.subsystem_shares: dict[str, float] = dict(SUBSYSTEM_SHARES_INIT)
        # agreement-contribution accumulators (deep steps 8-11)
        self.contrib: dict[str, list[int]] = {k: [0, 0, 0, 0]
                                              for k in
                                              self.subsystem_shares}  # a_ok,a_n,d_ok,d_n
        self.bgn_anchor: dict[str, float] = {}   # deep coherence anchor

        # --- brain influence weights (per pair, renormalized across 4) ---
        self.brain_w: dict[tuple[str, str], list[float]] = {}

        # --- Stage-2.7 Hedge multiplicative weights over fids (sub-7) ---
        self.hedge = HedgeMW()

        # --- HMMs + Weibull ----------------------------------------------
        self.hmm: dict[tuple[str, str], HMM2] = {}
        self.weibull: dict[str, tuple[float, float]] = {}  # sym|tf|regime

        # --- L3/L4 performance series (filled by engine each GRC) --------
        self.f_returns: dict[tuple[str, str], deque] = {}

        self.grc_count = 0
        self.last_macro_ts = 0.0

    # ==================================================================
    # helpers
    # ==================================================================
    def _acc_ring(self, ring_map, key, maxlen):
        r = ring_map.get(key)
        if r is None:
            r = _EPOCH(maxlen=maxlen)
            ring_map[key] = r
        return r

    def hmm_for(self, symbol: str, tf: str) -> HMM2:
        key = (symbol, tf)
        if key not in self.hmm:
            self.hmm[key] = HMM2()
        return self.hmm[key]

    def brain_influence(self, symbol: str, tf: str) -> list[float]:
        return self.brain_w.get((symbol, tf), [0.25, 0.25, 0.25, 0.25])

    # ==================================================================
    # MICRO (called by the engine at every GRC)
    # ==================================================================
    def record_micro(self, symbol: str, tf: str, move_sign: int,
                     signals: dict[int, int], subsystems: dict[str, int],
                     brain_sigs: list[int],
                     target_hit: int | None, sl_hit: int | None) -> None:
        """Accuracy bookkeeping for one (asset, tf) pass at a GRC."""
        for fid, s in signals.items():
            if fid in self.acc500 and s:
                self.acc500[fid].append(1 if s == move_sign else 0)
            if fid and s:
                self._acc_ring(self.acc_tf, (fid, tf), ACCURACY_ROLLING).append(
                    1 if s == move_sign else 0)
                self._acc_ring(self.acc_sym, (fid, symbol), ACCURACY_ROLLING).append(
                    1 if s == move_sign else 0)
                # STAGE-2.7 Hedge update (subsystem-7): every spoken
                # fid is graded against the realised move — no lesson
                # when the tape itself gave no direction.
                if move_sign:
                    self.hedge.update(fid, s == move_sign)
        # subsystem agreement contribution (feeds deep steps 8-11)
        final_sign = int(subsystems.get("final", 0) or 0)
        final_ok = move_sign != 0 and final_sign == move_sign
        # A flat final call has no consensus outcome; do not classify every
        # live subsystem as an opposing vote against a directionless pick.
        if final_sign:
            for name in ("emotion", "physics", "news", "hf", "brain", "core", "adv"):
                s = int(subsystems.get(name, 0) or 0)
                if not s:
                    continue
                row = self.contrib.setdefault(name, [0, 0, 0, 0])
                if s == final_sign:
                    row[0] += 1 if final_ok else 0
                    row[1] += 1
                else:
                    row[2] += 1 if final_ok else 0
                    row[3] += 1
        # per-brain micro rewards (h_signal is float -> compare signs)
        w = self.brain_w.setdefault((symbol, tf), [0.25] * 4)
        for b, sig in enumerate(brain_sigs):
            if sig:
                sgn = 1 if sig > 0 else (-1 if sig < 0 else 0)
                reward = 1.0 if sgn == move_sign else -1.0
                w[b] = _clamp(w[b] * (1.0 + self.rates["brain"] * reward),
                              0.1, 0.4)
        tot = sum(w)
        if tot > 0:
            for b in range(4):
                w[b] /= tot
        # hit-rate window (targets before SL, per timeframe)
        if target_hit is not None:
            self.tf_hits[tf].append(1)
        elif sl_hit is not None:
            self.tf_hits[tf].append(0)
        self._refresh_tf_hr()
        # return history for the MSRC HMM
        self._acc_ring(self.f_returns, (symbol, tf), 62)

    def feed_return(self, symbol: str, tf: str, ret: float) -> None:
        r = self._acc_ring(self.f_returns, (symbol, tf), 62)
        r.append(float(ret))

    def _refresh_tf_hr(self) -> None:
        for tf in TF_ORDER:
            w = self.tf_hits[tf]
            self.tf_hr[tf] = (sum(w) / len(w)) if w else 0.5

    def update_adaptive_rates(self) -> None:
        """High-alert optimization mode (Section 10 accuracy target)."""
        hrs = list(self.tf_hr.values())
        worst = min(hrs) if hrs else 0.5
        best = max(hrs) if hrs else 0.5
        if not self.high_alert and worst < HIGH_ALERT_LOW:
            self.high_alert = True
        elif self.high_alert and best > HIGH_ALERT_HIGH:
            self.high_alert = False
        if self.high_alert:
            self.rates["micro"] = 0.04
            self.rates["brain"] = 0.02
            self.rates["emotion"] = 0.03
            self.rates["physics"] = 0.03
            self.probation_threshold = HIGH_ALERT_PROBATION
        else:
            self.rates["micro"] = ETA_MICRO
            self.rates["brain"] = ETA_BRAIN
            self.rates["emotion"] = ETA_EMOTION
            self.rates["physics"] = ETA_PHYSICS
            self.probation_threshold = MACRO_PROBATION

    def formula_accuracy(self, fid: int, tf: str | None = None) -> float | None:
        if tf is not None:
            r = self.acc_tf.get((fid, tf))
            return (sum(r) / len(r)) if r else None
        r = self.acc500.get(fid)
        return (sum(r) / len(r)) if r else None

    def performance_multiplier(self, fid: int, axis: str, key: str) -> float:
        """Level-3/4: perf_f_axis / avg_perf_f over the last 100 cycles."""
        ring_map = self.acc_tf if axis == "tf" else self.acc_sym
        r = ring_map.get((fid, key))
        if not r or len(r) < 5:
            return 1.0
        perf = sum(r) / len(r)
        peers = []
        for (f, k), ring in ring_map.items():
            if f == fid and len(ring) >= 5:
                peers.append(sum(ring) / len(ring))
        if not peers:
            return 1.0
        avg = sum(peers) / len(peers)
        if avg <= 1e-9:
            return 1.0
        # Stage-2.7: tilt by the Hedge multiplicative weight of this fid
        # (1.0 until the fid has earned its floor_n graded windows).
        return _clamp(perf / avg, 0.5, 2.0) * self.hedge.factor(fid)

    # ==================================================================
    # MACRO (every 15 GRCs)
    # ==================================================================
    def maybe_macro(self, grc_count: int, engine) -> bool:
        if grc_count - self.last_macro_grc < MACRO_PERIOD_GRC:
            return False
        self.last_macro_grc = grc_count
        self.macro_cycle(engine)
        return True

    def macro_cycle(self, engine) -> None:
        self.macro_count += 1
        now = time.time()
        self.last_macro_ts = now
        for symbol in SYMBOL_ORDER:
            for tf in TF_ORDER:
                w = engine.cci.get_weights(symbol, tf)
                if not w:
                    continue
                # Step 1-3: probation / bonus on the rolling-15 accuracy
                flags = []
                for fid in list(w.keys()):
                    acc = self.formula_accuracy(fid, None)
                    if acc is None:
                        continue
                    # structural review uses this pair's tf window when
                    # available, else the global ring
                    acc_tf = self.formula_accuracy(fid, tf)
                    use = acc_tf if acc_tf is not None else acc
                    flags.append((fid, use))
                    if use < self.probation_threshold:
                        w[fid] = _clamp(w[fid] * 0.5, WEIGHT_MIN, WEIGHT_MAX)
                        self.probation[(symbol, tf, fid)] = now + DEEP_PERIOD_MINUTES * 60
                    elif use > MACRO_BONUS:
                        bonus = MACRO_BONUS * (1.0 + self.macro_tone)
                        w[fid] = _clamp(w[fid] * (1.0 + bonus * 0.25),
                                        WEIGHT_MIN, WEIGHT_MAX)
                # Step 4: redundancy pruning via output correlation
                core = [f for f in CORE_SIGNAL_IDS if f in w]
                for i in range(len(core)):
                    for j in range(i + 1, len(core)):
                        fi, fj = core[i], core[j]
                        ri = engine.hist.ring(
                            engine.hist.tf_key(symbol, tf, f"fspark{fi}"), 15)
                        rj = engine.hist.ring(
                            engine.hist.tf_key(symbol, tf, f"fspark{fj}"), 15)
                        if len(ri) < MACRO_ACC_WINDOW:
                            continue
                        if abs(_pearson(list(ri), list(rj))) > MACRO_CORR_REDUNDANCY:
                            ai = self.formula_accuracy(fi, tf)
                            aj = self.formula_accuracy(fj, tf)
                            if ai is None or aj is None:
                                continue
                            loser = fi if (ai or 0) <= (aj or 0) else fj
                            w[loser] = _clamp(
                                w[loser] * (1.0 - MACRO_CUT), WEIGHT_MIN, WEIGHT_MAX)
                engine.cci.weights[(symbol, tf)] = w
                # Section 14: renormalize the row to sum 1 after weight edits
                # clamp + renormalise together (a single divide can leave sum != 1)
                from .cci import renorm_clamped as _rn
                _rn(w)
                engine.cci.save()
        # Step 5: Brain-4 biological loop — FSB receives the macro metrics
        metrics = {}
        for fid in CORE_SIGNAL_IDS:
            a = self.formula_accuracy(fid)
            if a is not None:
                metrics[fid] = a
        self.macro_tone = engine.brains.macro_feedback(metrics)
        # Step 6/7: Weibull + λ_critical come from the live stores the
        # formulas already append to each GRC (regime durations / streaks);
        # refresh the persisted snapshots here.
        self._snapshot_weibull(engine)
        self.update_adaptive_rates()

    def _snapshot_weibull(self, engine) -> None:
        try:
            from .formulas.f11_f20 import _weibull_k_mle
        except Exception:
            return
        rd = getattr(engine.hist, "regime_durations", {})
        for (symbol, tf, regime), durs in rd.items():
            if len(durs) >= 8:
                k = _weibull_k_mle([float(d) for d in durs])
                lam = ((sum(float(d) ** k for d in durs) / len(durs))
                       ** (1.0 / max(k, 1e-6)))
                self.weibull[f"{symbol}|{tf}|{regime}"] = (round(k, 5),
                                                           round(lam, 5))

    # ==================================================================
    # DEEP (every 247 minutes)
    # ==================================================================
    def maybe_deep(self, engine) -> bool:
        now = time.time()
        if self.last_deep_ts and now - self.last_deep_ts < DEEP_PERIOD_MINUTES * 60:
            return False
        if not self.last_deep_ts:
            self.last_deep_ts = now       # first boot: anchor at start
            return False
        self.last_deep_ts = now
        self.deep_cycle(engine)
        return True

    def deep_cycle(self, engine) -> None:
        self.deep_count += 1
        # --- Steps 1-4: per-timeframe hit rates + diagnostic mode -------
        for tf in TF_ORDER:
            hr = self.tf_hr.get(tf, 0.5)
            if hr >= DEEP_DIAGNOSTIC_HR:
                self.diagnostic_until.pop(tf, None)
                continue
            # diagnostic: rank formulas by weight×direction inside this tf
            wrong: list[tuple[float, int]] = []
            rescued: list[tuple[float, int]] = []
            for symbol in SYMBOL_ORDER:
                w = engine.cci.get_weights(symbol, tf) or {}
                for fid, wv in w.items():
                    ring = self.acc_tf.get((fid, tf))
                    if not ring:
                        continue
                    # wrong-prediction episodes: scored 0 more often than 1
                    wrongness = 1.0 - (sum(ring) / len(ring))
                    wrong.append((wv * wrongness, fid))
                    rescued.append(((sum(ring) / len(ring)) * wv, fid))
            wrong.sort(reverse=True)
            rescued.sort(reverse=True)
            bad = _unique_top([f for _, f in wrong], 3)
            good = _unique_top([f for _, f in rescued
                                if f not in bad], 3)
            until = now_until()
            for symbol in SYMBOL_ORDER:
                w = engine.cci.get_weights(symbol, tf) or {}
                for fid in bad:
                    if fid in w:
                        w[fid] = _clamp(w[fid] * (1.0 - DEEP_WRONG_CUT),
                                        WEIGHT_MIN, WEIGHT_MAX)
                for fid in good:
                    if fid in w:
                        w[fid] = _clamp(w[fid] * (1.0 + DEEP_RIGHT_BOOST),
                                        WEIGHT_MIN, WEIGHT_MAX)
                engine.cci.weights[(symbol, tf)] = w
                # Section 14: renormalize the row to sum 1 after weight edits
                # clamp + renormalise together (a single divide can leave sum != 1)
                from .cci import renorm_clamped as _rn
                _rn(w)
                engine.cci.save()
            # brain affinity inhibitory input for the next 247 minutes
            engine.brains.diagnostic_inhibit(tf, bad, until)
            self.diagnostic_until[(tf,)] = until
        # --- Step 5: deep Bgn coherence anchor (247-min RPIC history) ----
        anchor = {}
        for tf in TF_ORDER:
            series = []
            for symbol in SYMBOL_ORDER:
                r = engine.hist.ring(engine.hist.tf_key(symbol, tf, "fspark21"), 62)
                series.append(list(r))
            n = min((len(s) for s in series), default=0)
            row = {}
            for i in range(len(TF_ORDER)):
                for j in range(len(TF_ORDER)):
                    if n >= 5:
                        row[TF_ORDER[j]] = _pearson(series[i][-n:], series[j][-n:])
            if n >= 5:
                anchor[tf] = {k: abs(v) for k, v in row.items()}
        if anchor:
            self.bgn_anchor = anchor
            engine.bgn.force_anchor(anchor)
        # --- Step 6: Baum-Welch retrain of each MSRC HMM ----------------
        for symbol in SYMBOL_ORDER:
            for tf in TF_ORDER:
                ring = self.f_returns.get((symbol, tf))
                if ring and len(ring) >= 12:
                    self.hmm_for(symbol, tf).fit(list(ring))
        # --- Step 7: Weibull snapshot for all five regime types ----------
        self._snapshot_weibull(engine)
        # --- Steps 8-11: subsystem re-shares ---------------------------
        for name in ("emotion", "physics", "news", "hf"):
            row = self.contrib.get(name, [0, 0, 0, 0])
            a = row[0] / row[1] if row[1] else 0.5
            d = row[2] / row[3] if row[3] else 0.5
            contribution = a - d
            step = 0.05 if contribution > 0 else -0.05   # Section 10 ±5%
            cur = self.subsystem_shares.get(name, SUBSYSTEM_SHARES_INIT[name])
            lo, hi = SUBSYSTEM_BEARINGS[name]
            self.subsystem_shares[name] = _clamp(cur * (1.0 + step), lo, hi)
        # Level-1 rule (Section 14): renormalize all six to sum 1
        total = sum(self.subsystem_shares.values())
        if total > 0:
            for k in self.subsystem_shares:
                self.subsystem_shares[k] /= total
        # reset accumulators for the next window
        self.contrib = {k: [0, 0, 0, 0] for k in self.subsystem_shares}
        self.tf_hits = {tf: _EPOCH(maxlen=ACCURACY_ROLLING) for tf in TF_ORDER}
        self.update_adaptive_rates()

    # ==================================================================
    # persistence
    # ==================================================================
    def state_dict(self, engine=None) -> dict:
        core_w = {}
        if engine is not None:
            for (s, tf), w in engine.cci.weights.items():
                core_w[f"{s}|{tf}"] = {str(k): round(v, 6) for k, v in w.items()}
        return {
            "version": 4,
            "saved_at": time.time(),
            "rates": self.rates,
            "high_alert": self.high_alert,
            "probation": self.probation_threshold,
            "subsystem_shares": self.subsystem_shares,
            "macro_tone": self.macro_tone,
            "macro_count": self.macro_count,
            "deep_count": self.deep_count,
            "last_macro_grc": self.last_macro_grc,
            "last_macro_ts": self.last_macro_ts,
            "last_deep_ts": self.last_deep_ts,
            "brain_w": {f"{s}|{tf}": [round(x, 6) for x in w]
                        for (s, tf), w in self.brain_w.items()},
            "tf_hr": self.tf_hr,
            "contrib": self.contrib,
            "bgn_anchor": self.bgn_anchor,
            "weibull": self.weibull,
            "hmm": {f"{s}|{tf}": h.to_dict() for (s, tf), h in self.hmm.items()},
            "core_weights": core_w,
            "brains": (engine.brains.state_dict() if engine is not None else {}),
            "rings": _rings_snapshot(engine),
            # online WR-tier controller: rolling settled outcomes so a
            # restart does not forget that a tier was running hot/cold
            "tier_win": self.tier_win.to_dict(),
            # live online NN: counters/rolling survive restart (weights
            # persist separately in data/models/live_nn_state.npz)
            "live_nn": {"updates": live_nn().updates,
                        "rolling": list(live_nn().rolling),
                        "loss_ema": live_nn().loss_ema},
            # accuracy windows: without these every restart reset the
            # formula/subsystem leaderboard and the per-TF hit-rate to n=0
            # ("needs ≥8" forever), even though the settled ledger was fine.
            "acc500": {str(f): [int(v) for v in ring]
                       for f, ring in self.acc500.items() if len(ring)},
            "acc_tf": {f"{f}|{tf}": [int(v) for v in ring]
                       for (f, tf), ring in self.acc_tf.items() if len(ring)},
            "acc_sym": {f"{f}|{sym}": [int(v) for v in ring]
                        for (f, sym), ring in self.acc_sym.items() if len(ring)},
            "tf_hits": {tf: [int(v) for v in ring]
                        for tf, ring in self.tf_hits.items() if len(ring)},
        }

    def load_state(self, engine=None, emotion=None, physics=None,
                   brains=None) -> None:
        try:
            with open(LEARN_STATE_FILE) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            return
        self.rates = {**self.rates, **d.get("rates", {})}
        self.high_alert = bool(d.get("high_alert", False))
        self.probation_threshold = float(d.get("probation", MACRO_PROBATION))
        shares = d.get("subsystem_shares") or {}
        if set(shares) == set(SUBSYSTEM_SHARES_INIT):
            self.subsystem_shares = {k: float(v) for k, v in shares.items()}
        self.macro_tone = float(d.get("macro_tone", 0.0))
        self.macro_count = int(d.get("macro_count", 0))
        self.deep_count = int(d.get("deep_count", 0))
        self.last_macro_grc = int(d.get("last_macro_grc", -10 ** 9))
        self.last_macro_ts = float(d.get("last_macro_ts", 0.0))
        self.last_deep_ts = float(d.get("last_deep_ts", 0.0))
        for key, w in d.get("brain_w", {}).items():
            s, tf = key.split("|", 1)
            self.brain_w[(s, tf)] = [float(x) for x in w]
        for tf, v in d.get("tf_hr", {}).items():
            if tf in TF_ORDER:
                self.tf_hr[tf] = float(v)
        self.contrib = {k: [int(x) for x in row]
                        for k, row in d.get("contrib", {}).items()}
        self.bgn_anchor = d.get("bgn_anchor", {})
        self.weibull = {k: (float(v[0]), float(v[1]))
                        for k, v in d.get("weibull", {}).items()}
        for key, hd in d.get("hmm", {}).items():
            s, tf = key.split("|", 1)
            self.hmm_for(s, tf).load_dict(hd)
        self.tier_win.load_dict(d.get("tier_win") or {})
        try:
            _nnd = d.get("live_nn") or {}
            _nn = live_nn()
            _nn.updates = int(_nnd.get("updates") or _nn.updates)
            if _nnd.get("loss_ema") is not None:
                _nn.loss_ema = float(_nnd["loss_ema"])
            for _w in (_nnd.get("rolling") or [])[-30:]:
                _nn.rolling.append(bool(_w))
        except Exception as _sexc:
            _silence_rec("learning:803", _sexc)
        for key, vals in (d.get("acc500") or {}).items():
            try:
                fid = int(key)
            except (TypeError, ValueError):
                continue
            if fid in self.acc500:
                self.acc500[fid].extend(int(v) for v in vals
                                        if int(v) in (0, 1))
        for tag, target in (("acc_tf", self.acc_tf), ("acc_sym", self.acc_sym)):
            for key, vals in (d.get(tag) or {}).items():
                if "|" not in key:
                    continue
                f, k2 = key.split("|", 1)
                try:
                    fid = int(f)
                except (TypeError, ValueError):
                    continue
                ring = self._acc_ring(target, (fid, k2), ACCURACY_ROLLING)
                if not len(ring):
                    ring.extend(int(v) for v in vals if int(v) in (0, 1))
        for tf, vals in (d.get("tf_hits") or {}).items():
            if tf in self.tf_hits and not len(self.tf_hits[tf]):
                self.tf_hits[tf].extend(int(v) for v in vals
                                        if int(v) in (0, 1))
        if engine is not None:
            for key, w in d.get("core_weights", {}).items():
                s, tf = key.split("|", 1)
                if tf not in TF_ORDER:
                    continue
                loaded = {int(k): float(v) for k, v in w.items()}
                if set(loaded) != set(WEIGHT_IDS) or not loaded:
                    continue
                from .cci import renorm_clamped as _rn
                _rn(loaded)
                engine.cci.weights[(s, tf)] = loaded
            if self.bgn_anchor:
                engine.bgn.force_anchor(self.bgn_anchor)
            if brains is None and engine is not None:
                brains = engine.brains
            if brains is not None:
                brains.load_state(d.get("brains", {}))
            _rings_restore(engine, d.get("rings") or {})

    def save(self, engine=None) -> bool:
        """Atomically persist learning state; callers can report failures."""
        tmp = None
        try:
            directory = os.path.dirname(LEARN_STATE_FILE) or "."
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.state_dict(engine), fh, allow_nan=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, LEARN_STATE_FILE)
            return True
        except (OSError, TypeError, ValueError):
            if tmp:
                try:
                    os.remove(tmp)
                except OSError as _sexc:
                    _silence_rec("learning:865", _sexc)
            return False

    def reset(self, engine) -> None:
        self.__init__()
        engine.cci.weights.clear()
        for symbol in SYMBOL_ORDER:
            for tf in TF_ORDER:
                from .cci import uniform_prior
                engine.cci.weights[(symbol, tf)] = uniform_prior()
        engine.emotions.reset_weights()
        engine.physics.reset_weights()
        try:
            os.remove(LEARN_STATE_FILE)
        except OSError as _sexc:
            _silence_rec("learning:880", _sexc)
        self.save(engine)


def _rings_snapshot(engine) -> dict:
    """Persist the grading/calibration rings (adv_* module accuracy,
    conf_q conformal state, score_abs confidence pool) so a restart
    does not reset module scoreboards or calibration to zero."""
    out: dict[str, list[float]] = {}
    try:
        if engine is None or not hasattr(engine, "hist"):
            return out
        for key, ring in list(engine.hist._rings.items()):
            name = key.rsplit(":", 1)[-1]
            if (name.startswith(("adv_", "facc", "eacc", "pacc", "calib_"))
                    or name in ("conf_q", "score_abs", "dpi", "octo",
                                "pidx", "nsp", "fspark29", "t_mkt")):
                out[key] = [round(float(v), 6) for v in ring.values()][-600:]
    except Exception as _sexc:
        _silence_rec("learning:899", _sexc)
    return out


def _rings_restore(engine, rings: dict) -> None:
    try:
        if engine is None or not hasattr(engine, "hist") or not rings:
            return
        for key, vals in rings.items():
            ring = engine.hist.ring(key, 600)
            if len(ring) == 0:
                for v in vals:
                    ring.append(float(v))
    except Exception as _sexc:
        _silence_rec("learning:913", _sexc)


def now_until() -> float:
    return time.time() + DEEP_PERIOD_MINUTES * 60


def _unique_top(items: list[int], n: int) -> list[int]:
    out: list[int] = []
    for x in items:
        if x not in out:
            out.append(x)
        if len(out) >= n:
            break
    return out


# ════════════════════════════════════════════════════════════════════
# Part 3 (2026-12 mandate): the LIVE ONLINE neural network.
#
# After every settled trade the engine fans out here
# (engine.note_settlement → live_nn().on_settle): one bounded AdamW
# step on a prioritized batch (PER by |outcome − forecast|), anchored
# to the pre-train weights (EWC-lite unit-Fisher penalty on the
# trained readout + last residual block) so the net adapts to regime
# shift without catastrophic forgetting.  Bounded by construction:
# ≤1 step per settle, batch ≤32, global grad-clip 1.0, decoupled
# weight decay, cosine learning rate — a burst of settlements can
# never blow up the weights, and the trunk keeps its walk-forward
# prior.  Everything the dashboard shows (nn_version, online_updates,
# rolling_nn_wr, loss_ema, feature_attributions) comes from here.
# ════════════════════════════════════════════════════════════════════
LIVE_NN_STATE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "models", "live_nn_state.npz")
_EWC_LAMBDA = 1.0
_ONLINE_LR = 1e-3
_ONLINE_LR_MIN = 1e-4
# Part-2 mandate: the AdamW cosine schedule is CLAMPED at 5e-4 (the
# 2.90 loss spike came from a hot 1e-3 head step) and the global
# gradient clip is a named constant (max_norm = 1.0).
_ONLINE_LR_MAX = 5e-4
_ONLINE_MAX_NORM = 1.0
_ONLINE_PERIOD = 2000
_TRAINABLE = ("W3", "Wg3", "W4", "ln3_g", "ln3_b", "W_dir", "b_dir")


def _bce(p: float, y: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return float(-(y * math.log(p) + (1.0 - y) * math.log(1.0 - p)))


def _gelu_grad(a):
    import numpy as np
    u = 0.7978845608 * (a + 0.044715 * a ** 3)
    th = np.tanh(u)
    du = 0.7978845608 * (1.0 + 3.0 * 0.044715 * a ** 2)
    return 0.5 * (1.0 + th) + 0.5 * a * (1.0 - th * th) * du


def _nn_version(pretrained: bool) -> str:
    """`edgenet-v2+pretrained` / `+online-only` from the module constant
    so the card always names the architecture actually loaded."""
    try:
        from . import edge_model as _em
        ver = getattr(_em, "NET_VERSION", "edgenet")
    except Exception:  # noqa: BLE001
        ver = "edgenet"
    return f"{ver}{'+pretrained' if pretrained else '+online-only'}"


class LiveOnlineNet:
    """Bounded AdamW + PER + EWC online trainer over app.edge_model.EdgeNet."""

    def __init__(self) -> None:
        import numpy as np

        from . import edge_model as em
        self._np = np
        self.net = None
        self.pretrained = False
        sidecar = LIVE_NN_STATE + ".meta.json"
        try:
            self.net = em.EdgeNet.load(LIVE_NN_STATE)
            if self.net is not None:
                with open(sidecar, encoding="utf-8") as fh:
                    self.pretrained = bool(json.load(fh).get("pretrained"))
        except Exception:
            self.net = None
        if self.net is None:
            try:
                self.net = em.EdgeNet.load()      # walk-forward artifact
                self.pretrained = self.net is not None
            except Exception:
                self.net = None
        if self.net is None:
            self.net = em.EdgeNet(seed=7)         # online-only from seed
        # EWC anchor = weights as loaded (pre-train prior when present)
        self.anchor = {k: v.copy() for k, v in self.net.p.items()}
        self.fisher = {k: np.ones_like(v) for k, v in self.anchor.items()}
        self.buf: deque = deque(maxlen=512)       # (pri, seq, side, rung, y)
        self.updates = 0
        self.loss_ema: float | None = None
        self.rolling: deque = deque(maxlen=30)    # NN prob correct? (bool)
        self.last_attr: dict = {}
        self._m: dict = {}
        self._v: dict = {}
        self._rng = np.random.default_rng(11)
        self._saved_at = 0

    # ── the settle seam ────────────────────────────────────────────
    def on_settle(self, *, symbol: str, tf: str, won: bool,
                  confidence: float = 0.0, p_hat: float | None = None,
                  bps: float | None = None, features: Any = None,
                  side: int | None = None, rung: int | None = None) -> dict:
        np = self._np
        from . import edge_model as em
        y = 1.0 if won else 0.0
        self.updates += 1
        out = {"updates": self.updates}
        seq = None
        nn_p = None
        try:
            if features is not None:
                seq = em.build_seq(features)
                f = self.net.forward(seq, train=False)
                r_idx = (int(rung) if rung is not None
                         else int(np.argmax(f["rung"])))
                r_idx = max(0, min(len(em.RUNGS) - 1, r_idx))
                s_idx = 0 if (side or 1) > 0 else 1
                nn_p = float(1.0 / (1.0 + np.exp(
                    -np.clip(f["dir"][s_idx, r_idx], -30, 30))))
                self.last_attr = {
                    em.FEATURE_NAMES[i]: round(float(f["attr"][i]), 5)
                    for i in np.argsort(-np.abs(f["attr"]))[:8]}
                self.rolling.append(bool((nn_p > 0.5) == y))
        except Exception:
            seq, nn_p = None, None
        # Part-2 mandate: the loss EMA tracks the MODEL's own loss
        # (nn_p) — the raw engine confidence (p_hat) spiked the EMA to
        # 2.90 when it disagreed with the settle; p_hat still feeds the
        # buffer priority below, it just no longer defines the shown loss.
        p = nn_p if nn_p is not None else p_hat
        # no model reading and no p_hat (e.g. a live settle with no
        # features): the trade's own STATED confidence is the recorded
        # prediction for this settle. A real value, never a constant.
        if p is None and confidence:
            p = float(min(1.0, max(0.0, abs(float(confidence)))))
        if p is not None:
            loss = _bce(p, y)
            self.loss_ema = (loss if self.loss_ema is None
                             else 0.9 * self.loss_ema + 0.1 * loss)
        if seq is not None:
            pri = (abs(y - p) if p is not None else 0.5) + 1e-3
            s_idx = 0 if (side or 1) > 0 else 1
            r_idx = int(rung) if rung is not None else 0
            r_idx = max(0, min(len(em.RUNGS) - 1, r_idx))
            self.buf.append((float(pri), seq, s_idx, r_idx, y))
            if len(self.buf) >= 16:
                self._adamw_step()
        out["loss_ema"] = (round(self.loss_ema, 5)
                           if self.loss_ema is not None else None)
        out["rolling_nn_wr"] = self.metrics()["rolling_nn_wr"]
        if self.updates % 10 == 0:
            self.save()
        return out

    # ── one bounded AdamW step (head + last residual block) ───────
    def _adamw_step(self) -> None:
        np = self._np
        items = sorted(self.buf, key=lambda s: -s[0])
        top_n = max(8, min(24, len(items) // 2))
        top = list(items[:top_n])
        rest = list(items[top_n:])
        k = min(16 - len(top), len(rest))
        if k > 0:
            pick = self._rng.choice(len(rest), size=k, replace=False)
            top += [rest[int(i)] for i in np.atleast_1d(pick)]
        batch = top[:16]
        grads = {key: np.zeros_like(self.net.p[key])
                 for key in _TRAINABLE}
        loss_sum = 0.0
        for _, seq, s_idx, r_idx, y in batch:
            loss_sum += self._backward(seq, s_idx, r_idx, y, grads)
        n = max(len(batch), 1)
        step = self.updates
        lr = _ONLINE_LR_MIN + 0.5 * (_ONLINE_LR - _ONLINE_LR_MIN) * (
            1.0 + math.cos(math.pi * min(step, _ONLINE_PERIOD)
                           / _ONLINE_PERIOD))
        # Part-2 mandate: AdamW lr <= 5e-4, always
        lr = min(lr, _ONLINE_LR_MAX)
        # EWC anchor penalty (unit Fisher on the trained readout)
        for key in _TRAINABLE:
            g = grads[key] / n
            theta = self.net.p[key]
            g = g + _EWC_LAMBDA * self.fisher[key] * (theta - self.anchor[key])
            grads[key] = g
        # global grad clip — Part-2: named max_norm = 1.0
        total = math.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        scale = ((_ONLINE_MAX_NORM / total)
                 if total > _ONLINE_MAX_NORM else 1.0)
        for key in _TRAINABLE:
            g = grads[key] * scale
            m = self._m.setdefault(key, np.zeros_like(g))
            v = self._v.setdefault(key, np.zeros_like(g))
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.999 * (g * g)
            mh = m / (1.0 - 0.9 ** step)
            vh = v / (1.0 - 0.999 ** step)
            theta = self.net.p[key]
            theta -= lr * (mh / (np.sqrt(vh) + 1e-8) + 1e-4 * theta)
            self.net.p[key] = theta
        self.loss_ema = (loss_sum / n if self.loss_ema is None
                         else 0.9 * self.loss_ema + 0.1 * (loss_sum / n))

    def _backward(self, seq, s_idx: int, r_idx: int, y: float,
                  grads: dict) -> float:
        """BCE(traded entry) via the CANONICAL EdgeNet.backward.

        Part 6: the trunk +3-expert MoE math lives once in
        ``app.edge_model.EdgeNet.backward`` — shared with the
        walk-forward trainer, so the online step and the OOS receipt
        can never drift apart. Only the traded (side, rung) entry
        carries gradient (the trainer's masked loss); the MoE stays
        frozen at its walk-forward prior online (trunk-frozen rule —
        only ``_TRAINABLE`` accumulates here).
        """
        np = self._np
        from . import edge_model as em
        f = self.net.forward(seq, train=False)
        logit = float(f["dir"][s_idx, r_idx])
        pr = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30))))
        loss = _bce(pr, y)
        g_dir = np.zeros((2, len(em.RUNGS)), np.float32)
        g_dir[s_idx, r_idx] = np.float32(pr - y)
        g_rung = np.zeros(len(em.RUNGS), np.float32)
        gg = self.net.backward(g_dir, g_rung, 0.0)
        for key in grads:
            grads[key] += gg[key]
        return loss

    # ── persistence + metrics ──────────────────────────────────────
    def save(self) -> None:
        try:
            self.net.save(LIVE_NN_STATE)
            with open(LIVE_NN_STATE + ".meta.json", "w",
                      encoding="utf-8") as fh:
                json.dump({"pretrained": bool(self.pretrained),
                           "updates": int(self.updates)}, fh)
            self._saved_at = time.time()
        except Exception as _sexc:
            _silence_rec("learning:1165", _sexc)

    def metrics(self) -> dict:
        n_roll = len(self.rolling)
        return {
            "nn_version": _nn_version(self.pretrained),
            "online_updates": int(self.updates),
            "rolling_nn_wr": (round(sum(self.rolling) / n_roll, 4)
                              if n_roll else None),
            "rolling_n": n_roll,
            "loss_ema": (round(self.loss_ema, 5)
                         if self.loss_ema is not None else None),
            "feature_attributions": dict(self.last_attr),
            "buffer": len(self.buf),
            "pretrained": bool(self.pretrained),
            "ewc_lambda": _EWC_LAMBDA,
            "note": ("bounded AdamW + PER + EWC on every settled trade; "
                     "trunk frozen at its walk-forward prior"),
        }


_LIVE_NN: LiveOnlineNet | None = None


def live_nn() -> LiveOnlineNet:
    """Process-wide live network (one per engine)."""
    global _LIVE_NN
    if _LIVE_NN is None:
        _LIVE_NN = LiveOnlineNet()
    return _LIVE_NN
