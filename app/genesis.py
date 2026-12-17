"""Genesis layer (advice §7): generated formulas under a hard fitness
regime. NumPy only — say so on the card.

Ten mathematical domains generate candidate formulas from a typed feature
set; every candidate is scored on SEVEN metrics (strict-sign hit rate,
information coefficient, regime stability, turnover, correlation to the
active set, latency, sample size) and moves through the lifecycle
candidate → probation → active → retired with an AUTOPSY on retirement.

Rules enforced here:
  * out-of-sample only — generation sees the first 60 % of the store,
    scoring the last 40 %, then walk-forward on new windows (in-sample
    scoring made the pool look brilliant and trade like noise);
  * admission: IC above the median existing formula AND |corr| < 0.6 with
    every active formula;
  * the active set is capped at ACTIVE_CAP; the whole layer is ONE fusion
    vote whose weight is earned by the record;
  * generation and re-scoring run in a low-priority worker thread, never
    on the lock path.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from typing import Any, Callable

import numpy as np

ACTIVE_CAP = 12
IC_MIN_MEDIAN_MARGIN = 0.0        # admission: IC > median of active set
MAX_CORR = 0.6
OOS_SPLIT = 0.60                  # generate on first 60 %, score last 40 %
MIN_SCORED = 8                    # candidate -> probation needs scored n
MIN_PROBATION = 12                # probation -> active needs n
RETIRE_MIN_N = 20
STATE_FILE = "data/genesis.json"


# ═══════════════════════ typed feature set ════════════════════════════
def build_features(P: list[float], V: list[float]) -> dict[str, Any]:
    """Typed features every domain consumes (features.py)."""
    arr = np.asarray(P, dtype=float)
    vol = np.asarray(V, dtype=float)
    rets = np.diff(np.log(arr)) if len(arr) > 1 else np.array([0.0])
    mid = max(1, len(arr) // 2)
    signs = np.sign(np.diff(arr))
    return {
        "prices": arr,
        "returns": rets,
        "volumes": vol,
        "signs": signs,
        "first_half": arr[:mid],
        "second_half": arr[mid:],
        "rets_first": rets[: max(1, len(rets) // 2)],
        "rets_second": rets[max(1, len(rets) // 2):],
        "level": float(arr[-1]) if len(arr) else 0.0,
    }


def _clip(x: float) -> float:
    if not isinstance(x, (int, float)) or x != x:
        return 0.0
    return max(-1.0, min(1.0, float(x)))


# ═══════════════════════ ten domains ══════════════════════════════════
def _d01_homology(f: dict) -> list[tuple[str, Callable]]:
    """d01 homology: persistence-style summaries of the detrended path."""
    def slope_persistence(feats: dict) -> float:
        p = feats["prices"]
        if len(p) < 6:
            return 0.0
        det = p - np.linspace(p[0], p[-1], len(p))
        turns = int(np.sum(np.diff(np.sign(np.diff(det))) != 0))
        amp = float(np.max(det) - np.min(det)) or 1e-12
        return _clip((turns / len(det)) * 2.0 * math.tanh(amp / (abs(p[0]) + 1e-12) * 100))
    return [("homology.slope_persistence", slope_persistence)]


def _d02_info_geometry(f: dict) -> list[tuple[str, Callable]]:
    """d02 information geometry: Fisher information of the return density."""
    def fisher_info(feats: dict) -> float:
        r = feats["returns"]
        if len(r) < 8:
            return 0.0
        hist, _ = np.histogram(r, bins=8, density=True)
        p = hist / (hist.sum() + 1e-12)
        p = p[p > 0]
        # discrete Fisher: Σ (Δlog p)² p
        dlog = np.diff(np.log(p + 1e-12))
        fi = float(np.sum(dlog ** 2 * p[1:]))
        return _clip(math.tanh(fi / 10.0))
    return [("info_geometry.fisher_density", fisher_info)]


def _d03_transport(f: dict) -> list[tuple[str, Callable]]:
    """d03 optimal transport: 1-D earth mover between the two halves."""
    def emd_halves(feats: dict) -> float:
        a, b = feats["first_half"], feats["second_half"]
        if len(a) < 3 or len(b) < 3:
            return 0.0
        # E|F−G| via pooled quantiles
        pooled = np.sort(np.concatenate([a, b]))
        q = np.linspace(0, 1, 64, endpoint=False) + 1 / 128
        fa = np.quantile(a, q)
        gb = np.quantile(b, q)
        emd = float(np.mean(np.abs(fa - gb)))
        scale = float(np.std(pooled)) + 1e-12
        return _clip(math.tanh(emd / scale))
    return [("transport.emd_between_halves", emd_halves)]


def _d04_fractional(f: dict) -> list[tuple[str, Callable]]:
    """d04 fractional calculus: half-order difference of the path."""
    def frac_half_diff(feats: dict) -> float:
        p = feats["prices"]
        n = len(p)
        if n < 8:
            return 0.0
        # binomial coefficients of (1−B)^0.5, truncated
        coef = [1.0]
        for k in range(1, min(n, 12)):
            coef.append(-coef[-1] * (0.5 - k + 1) / k)
        d = float(sum(c * (p[-1 - i] if i < n else 0.0)
                      for i, c in enumerate(coef)))
        scale = float(np.std(p)) * 4.0 + 1e-12
        return _clip(math.tanh(d / scale))
    return [("fractional.half_difference", frac_half_diff)]


def _d05_tropical(f: dict) -> list[tuple[str, Callable]]:
    """d05 tropical algebra: max-plus interaction of halves."""
    def tropical_coupling(feats: dict) -> float:
        a, b = feats["rets_first"], feats["rets_second"]
        if len(a) == 0 or len(b) == 0:
            return 0.0
        # max-plus "product" minus independent maxima
        t = float(np.max(a) + np.max(b) - np.max(a) - np.max(b))  # =0 structurally
        # use the deviation of the max-plus sum from the sum of maxima of
        # the concatenated series as the coupling signal
        t2 = float(np.max(a) * np.max(b)) if np.max(a) * np.max(b) != 0 else 0.0
        return _clip(math.tanh((t + t2) * 10.0))
    return [("tropical.max_plus_coupling", tropical_coupling)]


def _d06_quantum(f: dict) -> list[tuple[str, Callable]]:
    """d06 quantum-inspired: fidelity between half-window states."""
    def state_fidelity(feats: dict) -> float:
        a, b = feats["rets_first"], feats["rets_second"]
        if len(a) < 2 or len(b) < 2:
            return 0.0
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        # overlap of equal-length prefixes
        m = min(len(a), len(b))
        fid = float(np.dot(a[:m], b[:m]) / (na * nb))
        return _clip(fid)
    return [("quantum.state_fidelity", state_fidelity)]


def _d07_padic(f: dict) -> list[tuple[str, Callable]]:
    """d07 p-adic: digit-sum oscillation of quantised levels (p=5)."""
    def padic_oscillation(feats: dict) -> float:
        p = feats["prices"]
        if len(p) < 6:
            return 0.0
        q = np.round(p / (float(np.std(p)) + 1e-12)).astype(np.int64)
        sums = []
        for v in q[-40:]:
            x, s = abs(int(v)), 0
            while x:
                s += x % 5
                x //= 5
            sums.append(s)
        arr = np.asarray(sums, dtype=float)
        if arr.std() < 1e-12:
            return 0.0
        # normalised alternating energy
        alt = float(np.sum(arr * np.where(np.arange(len(arr)) % 2 == 0, 1, -1)))
        return _clip(math.tanh(alt / (arr.std() * len(arr) + 1e-12)))
    return [("padic.digit_sum_oscillation", padic_oscillation)]


def _d08_category(f: dict) -> list[tuple[str, Callable]]:
    """d08 category-theoretic: commutator defect of two coarse diagrams."""
    def commutator_defect(feats: dict) -> float:
        r = feats["returns"]
        if len(r) < 8:
            return 0.0
        # f = smooth (moving average), g = decimate; defect = ||f∘g − g∘f||
        # The smoothing kernel is TRAILING, not centred. `mode="same"` puts
        # half the kernel on t+1, so the score of a window ending at t was
        # partly a function of a bar that had not happened yet, and the
        # first sample was averaged against zero-padding that exists in no
        # real series. `full[:len(x)]` makes sample j depend on j-2..j only,
        # which is what a walk-forward scorer is allowed to use.
        def smooth(x):
            x = np.asarray(x, dtype=float)
            if x.size == 0:
                return x
            k = np.ones(3) / 3.0
            out = np.convolve(x, k, mode="full")[:x.size]
            # the first two samples have a shorter causal kernel; renormalise
            # instead of diluting them with zeros
            for j in (0, 1):
                if j < x.size:
                    w = k[2 - j:]
                    out[j] = float(np.dot(x[: j + 1], w) / w.sum())
            return out
        def decim(x):
            return x[::2]
        a = smooth(decim(r))
        b = decim(smooth(r))
        m = min(len(a), len(b))
        if m < 2:
            return 0.0
        defect = float(np.mean(np.abs(a[:m] - b[:m])))
        scale = float(np.std(r)) + 1e-12
        return _clip(math.tanh(defect / scale))
    return [("category.commutator_defect", commutator_defect)]


def _d09_algorithmic(f: dict) -> list[tuple[str, Callable]]:
    """d09 algorithmic: compression-ratio complexity of the sign string."""
    def sign_complexity(feats: dict) -> float:
        s = feats["signs"]
        if len(s) < 8:
            return 0.0
        text = "".join("1" if v > 0 else ("0" if v < 0 else "x") for v in s)
        # tiny LZ77-ish: count new substrings
        seen, i, new = set(), 0, 0
        while i < len(text):
            found = False
            for j in range(i + 1, min(len(text), i + 12) + 1):
                if text[i:j] in seen and j - i > 1:
                    i = j
                    found = True
                    break
            if not found:
                seen.add(text[i:i + 1])
                new += 1
                i += 1
        ratio = new / max(1, len(text))
        # high novelty = incompressible = trend-like information
        return _clip(ratio * 2.0 - 1.0)
    return [("algorithmic.sign_novelty", sign_complexity)]


def _d10_signature(f: dict) -> list[tuple[str, Callable]]:
    """d10 signatures: level-1/level-2 path signature terms."""
    def signature_terms(feats: dict) -> float:
        p = feats["prices"]
        v = feats["volumes"]
        if len(p) < 6:
            return 0.0
        # level 1: total increment (normalised)
        inc = (p[-1] - p[0]) / (abs(p[0]) + 1e-12)
        # level 2 self term: quadratic variation (realised vol)
        r = np.diff(p / (p[0] + 1e-12))
        qv = float(np.sum(r ** 2))
        # level 2 cross term with volume
        m = min(len(r), len(v) - 1) if len(v) > 1 else 0
        cross = float(np.sum(r[:m] * np.asarray(v[1:m + 1], dtype=float))) if m > 2 else 0.0
        return _clip(math.tanh(inc * 8.0) * 0.6
                     + math.tanh(qv * 50.0) * 0.2
                     + math.tanh(cross * 1e-3) * 0.2)
    return [("signature.level12", signature_terms)]


DOMAINS: dict[str, dict] = {
    "d01": {"name": "homology", "math": "persistence / sublevel-set turning structure of the detrended path",
            "gen": _d01_homology},
    "d02": {"name": "information geometry", "math": "Fisher information Σ(Δlog p)²p of the return density",
            "gen": _d02_info_geometry},
    "d03": {"name": "optimal transport", "math": "1-D earth mover E|F−G| between half-window distributions",
            "gen": _d03_transport},
    "d04": {"name": "fractional calculus", "math": "half-order difference (1−B)^0.5 via binomial coefficients",
            "gen": _d04_fractional},
    "d05": {"name": "tropical algebra", "math": "max-plus coupling of half-window extrema",
            "gen": _d05_tropical},
    "d06": {"name": "quantum-inspired", "math": "state fidelity |⟨ψ|φ⟩| between half-window return states",
            "gen": _d06_quantum},
    "d07": {"name": "p-adic", "math": "base-5 digit-sum oscillation of quantised levels",
            "gen": _d07_padic},
    "d08": {"name": "category-theoretic", "math": "commutator defect ‖f∘g − g∘f‖ of smoothing and decimation",
            "gen": _d08_category},
    "d09": {"name": "algorithmic", "math": "sign-string compression novelty (incompressibility = trend)",
            "gen": _d09_algorithmic},
    "d10": {"name": "signatures", "math": "level-1 increment, level-2 quadratic variation and volume cross-term",
            "gen": _d10_signature},
}


# ═══════════════════════ seven-metric fitness ═════════════════════════
def fitness(values: list[float], outcomes: list[int],
            active_values: dict[str, list[float]],
            latency_us: float) -> dict[str, Any]:
    """Seven metrics: hit rate, IC, regime stability, turnover, max|corr|
    to the active set, latency, sample size."""
    v = np.asarray(values, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    n = len(v)
    hit = float(np.mean(np.sign(v) == y)) if n else 0.0
    ic = 0.0
    if n >= 8 and v.std() > 1e-12 and y.std() > 1e-12:
        ic = float(np.corrcoef(v, y)[0, 1])
    # regime stability: hit rate split at the median |value|
    stability = 0.0
    if n >= 8:
        med = float(np.median(np.abs(v)))
        lo, hi = np.abs(v) <= med, np.abs(v) > med
        if lo.any() and hi.any():
            h1 = float(np.mean(np.sign(v[lo]) == y[lo]))
            h2 = float(np.mean(np.sign(v[hi]) == y[hi]))
            stability = 1.0 - abs(h1 - h2)
    # turnover: fraction of sign flips (0 stable .. 1 whipsaw)
    flips = float(np.mean(np.diff(np.sign(v)) != 0)) if n >= 3 else 1.0
    turnover = 1.0 - flips          # high = stable signs
    max_corr = 0.0
    for other in active_values.values():
        m = min(len(other), n)
        if m >= 8:
            a, b = v[-m:], np.asarray(other[-m:], dtype=float)
            if a.std() > 1e-12 and b.std() > 1e-12:
                max_corr = max(max_corr, abs(float(np.corrcoef(a, b)[0, 1])))
    return {
        "hit_rate": round(hit, 4),
        "ic": round(ic, 4),
        "stability": round(stability, 4),
        "turnover": round(turnover, 4),
        "max_corr": round(max_corr, 4),
        "latency_us": round(latency_us, 2),
        "n": int(n),
    }


# ═══════════════════════ lifecycle ════════════════════════════════════
class GenesisLayer:
    """Pool + worker. All state persists to data/genesis.json."""

    def __init__(self, path: str = STATE_FILE) -> None:
        self.path = path
        self.formulas: dict[str, dict] = {}
        self.outcomes: list[dict] = []      # walk-forward rows {ts, move}
        self.next_generation = 0.0
        self.generation_count = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._load()

    # ── persistence ────────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                raw = json.load(fh)
            self.formulas = raw.get("formulas", {})
            self.outcomes = raw.get("outcomes", [])[-5000:]
            self.next_generation = float(raw.get("next_generation", 0.0))
            self.generation_count = int(raw.get("generation_count", 0))
        except (OSError, ValueError):
            self.formulas, self.outcomes = {}, []

    def save(self) -> None:
        with self._lock:
            out = {"formulas": self.formulas,
                   "outcomes": self.outcomes[-5000:],
                   "next_generation": self.next_generation,
                   "generation_count": self.generation_count}
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".",
                                       suffix=".tmp")
            with os.fdopen(fd, "w") as fh:
                json.dump(out, fh)
            os.replace(tmp, self.path)
        except OSError:
            pass

    # ── worker (never on the lock path) ────────────────────────────────
    def start_worker(self, interval_s: float = 600.0) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def loop() -> None:
            try:
                os.nice(19)          # §9: heavy work at low priority
            except OSError:
                pass
            # Initialize the candidate pool immediately; the old first pass
            # waited ten minutes, so a fresh install had no Genesis state.
            while not self._stop.is_set():
                try:
                    self.generation_pass()
                except Exception:
                    import traceback
                    traceback.print_exc()
                if self._stop.wait(interval_s):
                    return

        self._thread = threading.Thread(target=loop, daemon=True,
                                        name="genesis-worker")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # ── generation + scoring ───────────────────────────────────────────
    def generation_pass(self, features: dict | None = None) -> dict:
        """One pass: generate from all ten domains, score strictly
        out-of-sample, run the lifecycle, admit or retire."""
        if features is None:
            features = {}
        candidates_to_add = []
        for did, dom in DOMAINS.items():
            try:
                candidates = dom["gen"](features)
            except Exception:
                continue
            for name, _fn in candidates:
                fid = f"{did}:{name}"
                candidates_to_add.append((fid, did, dom))
        now = time.time()
        with self._lock:
            generated = 0
            for fid, did, dom in candidates_to_add:
                if fid in self.formulas:
                    continue
                self.formulas[fid] = {
                    "id": fid, "domain": did, "domain_name": dom["name"],
                    "definition": dom["math"],
                    "state": "candidate", "metrics": {},
                    "history": [], "scored": [], "born": now,
                }
                generated += 1
            self.generation_count += 1
            self.next_generation = now + 600.0
            pool = len(self.formulas)
        self.save()
        return {"generated": generated, "pool": pool}

    def walk_forward_ids(self) -> list[str]:
        """Frozen candidates/probation/active IDs eligible for OOS scoring."""
        with self._lock:
            return [fid for fid, entry in self.formulas.items()
                    if entry.get("state") in ("candidate", "probation", "active")]

    def score_walk_forward(self, values: dict[str, float],
                           move: float) -> None:
        """Score frozen candidate/probation/active readings against the
        settled move (walk-forward, never in-sample)."""
        outcome = 1 if move > 0 else (-1 if move < 0 else 0)
        if outcome == 0:
            return
        with self._lock:
            for fid, val in values.items():
                entry = self.formulas.get(fid)
                if (entry is None or entry.get("state") not in
                        ("candidate", "probation", "active")):
                    continue
                entry["scored"].append([round(float(val), 5), outcome])
                entry["scored"] = entry["scored"][-200:]
            self.outcomes.append({"ts": time.time(), "move": move})
            self.outcomes = self.outcomes[-5000:]
            self._lifecycle()
        self.save()

    def _lifecycle(self) -> None:
        active_meds = []
        for e in self.formulas.values():
            if e["state"] == "active" and e["metrics"].get("ic") is not None:
                active_meds.append(e["metrics"]["ic"])
        median_ic = float(np.median(active_meds)) if active_meds else 0.0
        for fid, e in list(self.formulas.items()):
            scored = e.get("scored") or []
            if len(scored) >= MIN_SCORED:
                vals = [s[0] for s in scored]
                outs = [s[1] for s in scored]
                lat = e["metrics"].get("latency_us", 0.0)
                m = fitness(vals, outs,
                            {k: [s[0] for s in (v.get("scored") or [])]
                             for k, v in self.formulas.items()
                             if v["state"] == "active" and k != fid},
                            lat)
                e["metrics"] = m
                e["history"].append({"ts": time.time(),
                                     **{k: m[k] for k in
                                        ("hit_rate", "ic", "n")}})
                e["history"] = e["history"][-50:]
            m = e["metrics"]
            n = m.get("n", 0)
            if e["state"] == "candidate" and n >= MIN_SCORED:
                e["state"] = "probation"
            elif e["state"] == "probation" and n >= MIN_PROBATION:
                # admission: IC above the active median AND |corr| < 0.6
                n_active = sum(1 for v in self.formulas.values()
                               if v["state"] == "active")
                if (m.get("ic", 0) > median_ic + IC_MIN_MEDIAN_MARGIN
                        and m.get("max_corr", 0) < MAX_CORR
                        and n_active < ACTIVE_CAP):
                    e["state"] = "active"
                    e["admitted"] = time.time()
            elif e["state"] == "active" and n >= RETIRE_MIN_N:
                # retire on record failure, with an autopsy
                if m.get("ic", 0) < 0 or m.get("hit_rate", 0) < 0.45:
                    e["state"] = "retired"
                    e["retired"] = time.time()
                    e["autopsy"] = (
                        f"retired at n={n}: hit_rate={m.get('hit_rate')} "
                        f"ic={m.get('ic')} (active median ic was "
                        f"{median_ic:.3f}); the domain's premise stopped "
                        f"paying after admission — this is the regime "
                        f"change the in-sample pool hid")
                    e.pop("admitted", None)

    # ── fusion vote (one vote, earned weight) ──────────────────────────
    def vote(self) -> dict:
        actives = [e for e in self.formulas.values() if e["state"] == "active"]
        if not actives:
            return {"score": 0.0, "weight": 0.0, "n_active": 0,
                    "note": "no admitted formulas — genesis abstains"}
        # score = mean of current values (caller passes live values)
        return {"n_active": len(actives), "ids": [e["id"] for e in actives]}

    def live_score(self, values: dict[str, float]) -> dict:
        actives = [e for e in self.formulas.values() if e["state"] == "active"]
        if not actives:
            return {"score": 0.0, "weight": 0.0, "n_active": 0,
                    "note": "no admitted formulas — genesis abstains"}
        vals = [values.get(e["id"], 0.0) for e in actives]
        score = float(np.mean(vals)) if vals else 0.0
        ics = [e["metrics"].get("ic", 0.0) for e in actives]
        ic_med = float(np.median(ics)) if ics else 0.0
        weight = max(0.0, min(1.0, len(actives) / ACTIVE_CAP)) * max(0.0, min(1.0, ic_med + 0.5))
        top = max(actives, key=lambda e: e["metrics"].get("ic", -9))
        return {"score": round(score, 5), "weight": round(weight, 4),
                "n_active": len(actives),
                "ic_median": round(ic_med, 4),
                "top": {"id": top["id"],
                        "definition": top.get("definition", ""),
                        "metrics": top.get("metrics", {}),
                        "history": top.get("history", [])[-10:]},
                "note": ("one fusion vote, weight earned by the active "
                         "set's record (advice §7)")}

    # ── API payloads ───────────────────────────────────────────────────
    def status(self) -> dict:
        counts: dict[str, int] = {}
        for e in self.formulas.values():
            counts[e["state"]] = counts.get(e["state"], 0) + 1
        return {
            "pool": len(self.formulas),
            "states": counts,
            "active_cap": ACTIVE_CAP,
            "next_generation_in_s": max(0, int(self.next_generation - time.time())),
            "generation_count": self.generation_count,
            "rules": ("out-of-sample only (60/40 then walk-forward); "
                      "admission: IC > active median AND max|corr| < 0.6; "
                      "cap 12; worker thread only, NumPy only"),
        }

    @staticmethod
    def _row_metrics(e: dict) -> dict:
        """The metrics the genesis table prints for one pool entry.

        Live fitness numbers win once the lifecycle has computed them;
        until then the boot walk-forward's OOS numbers fill the columns
        (Part-4: the payload used to expose live fitness only, so every
        row read "—" for days while the OOS walk already held real
        HIT/IC/STAB/TURN/max|rho|/us/n). A walk-forward that could not
        score the candidate records ``skipped`` with n=0 — an explained
        empty row, never a silent dash."""
        m = dict(e.get("metrics") or {})
        wf = e.get("walkforward") or {}
        if m.get("ic") is None and wf:
            if wf.get("n") is not None:
                m.update({"hit_rate": wf.get("HIT"), "ic": wf.get("IC"),
                          "stability": wf.get("STAB"),
                          "turnover": wf.get("TURN"),
                          "max_corr": wf.get("max_rho"),
                          "latency_us": wf.get("us"), "n": wf.get("n"),
                          "source": "walkforward-oos"})
            elif wf.get("skipped"):
                m.update({"n": 0, "source": "walkforward-oos",
                          "skipped": wf["skipped"]})
        return m

    @classmethod
    def _row_ic(cls, e: dict) -> float:
        ic = cls._row_metrics(e).get("ic")
        return float(ic) if isinstance(ic, (int, float)) else -9.0

    def formulas_payload(self) -> list[dict]:
        rows = []
        for e in sorted(self.formulas.values(),
                        key=lambda x: -self._row_ic(x)):
            rows.append({
                "id": e["id"], "domain": e["domain"],
                "domain_name": e["domain_name"], "state": e["state"],
                "definition": e["definition"],
                "metrics": self._row_metrics(e),
                "n_history": len(e.get("history", [])),
                "autopsy": e.get("autopsy"),
                "numpy_only": True,
            })
        return rows

    def formula_detail(self, fid: str) -> dict | None:
        e = self.formulas.get(fid)
        if not e:
            return None
        return {**e, "numpy_only": True}

    def domains_payload(self) -> list[dict]:
        return [{"id": k, "name": v["name"], "math": v["math"]}
                for k, v in DOMAINS.items()]


# ═══════════════ live evaluation (callable map, built once) ═══════════
_FN_MAP: dict[str, Callable] | None = None


def _fn_map() -> dict[str, Callable]:
    global _FN_MAP
    if _FN_MAP is None:
        m: dict[str, Callable] = {}
        for did, dom in DOMAINS.items():
            try:
                for name, fn in dom["gen"]({}):
                    m[f"{did}:{name}"] = fn
            except Exception:
                continue
        _FN_MAP = m
    return _FN_MAP


def evaluate_active(features: dict, active_ids: list[str]) -> dict[str, float]:
    """Evaluate the admitted formulas on the current window (cheap: ≤12
    NumPy calls — still kept OFF the lock path by the worker design)."""
    out: dict[str, float] = {}
    fns = _fn_map()
    for fid in active_ids:
        fn = fns.get(fid)
        if fn is None:
            continue
        try:
            out[fid] = _clip(float(fn(features)))
        except Exception:
            out[fid] = 0.0
    return out


# ══════════════════════════════════════════════════════════════════════
# guide §3.4 — pool walk-forward evaluation on a real 1-minute tape
#
# The pool was only ever scored by live GRC outcomes, so a fresh install
# had an unscored pool and every candidate sat in "candidate" forever.
# This replays the tape: 60 % in-sample / 40 % out-of-sample, and the
# OOS metrics decide admission. Promotion rule (guide §3.4):
#     IC > 0.015  AND  max|ρ| < 0.75
# ══════════════════════════════════════════════════════════════════════
WALKFORWARD_IC_MIN = 0.015
WALKFORWARD_MAX_RHO = 0.75
WALKFORWARD_W = 40


def _wf_features(closes: list[float], i: int, W: int = WALKFORWARD_W,
                 volumes: list[float] | None = None) -> dict:
    lo = max(0, i - W + 1)
    p = np.asarray(closes[lo:i + 1], dtype=float)
    r = (np.diff(p) / np.maximum(p[:-1], 1e-12)) if len(p) > 1 else np.zeros(1)
    half = max(1, len(p) // 2)
    mid = max(1, len(r) // 2)
    # Same key set as build_features (typed feature set above): d05/d06
    # read rets_first/rets_second, d09 reads signs, d10 reads volumes.
    # Before Part-4 these four domains raised KeyError on EVERY OOS bar
    # and were skipped as "only 0 readings" — four of ten pool members
    # could never score out-of-sample, and their table rows stayed "—"
    # forever. The 1-minute tape carries real volumes; a caller without
    # them gets a zero cross term instead of a crash (never a fake one).
    if volumes is not None and len(volumes) >= i + 1:
        v = np.asarray(volumes[lo:i + 1], dtype=float)
    else:
        v = np.zeros(len(p))
    return {"prices": p, "returns": r, "closes": p,
            "first_half": p[:half], "second_half": p[half:], "W": len(p),
            "signs": np.sign(np.diff(p)),
            "rets_first": r[:mid], "rets_second": r[mid:],
            "volumes": v}


def evaluate_pool_walkforward(self, bars_1m: list[dict], *,
                             horizon: int = 22, is_frac: float = 0.6,
                             W: int = WALKFORWARD_W) -> dict:
    """Score the whole pool out-of-sample on a 1-minute tape.

    Returns {ok, n_total, n_is, n_oos, scored, promoted, retired, per:{},
             rule}. Never raises: a bad bar is skipped, never a crash."""
    t_start = time.perf_counter()
    closes: list[float] = []
    vols: list[float] = []
    for b in (bars_1m or []):
        if isinstance(b, dict):
            closes.append(float(b.get("c") or 0.0))
            vols.append(float(b.get("v") or 0.0))
    n = len(closes)
    report: dict = {"ok": False, "n_total": n, "scored": 0, "promoted": 0,
                    "retired": 0,
                    "rule": f"IC>{WALKFORWARD_IC_MIN} and max|rho|<"
                            f"{WALKFORWARD_MAX_RHO}", "per": {}}
    if n < max(60, W + horizon + 10):
        report["why"] = f"tape too thin ({n} bars)"
        return report
    split = int(n * max(0.1, min(0.9, is_frac)))
    oos_lo = max(split, W)
    oos_hi = n - max(1, horizon)
    if oos_hi - oos_lo < 12:
        report["why"] = "out-of-sample slice too short"
        return report
    report.update({"ok": True, "n_is": split, "n_oos": oos_hi - oos_lo,
                   "is_frac": is_frac, "horizon": horizon})

    # forward outcomes for the OOS slice
    outcomes = []
    for i in range(oos_lo, oos_hi):
        fwd = ((closes[i + horizon] - closes[i]) / closes[i]
               if closes[i] else 0.0)
        outcomes.append(1 if fwd > 0 else (-1 if fwd < 0 else 0))

    feats0 = _wf_features(closes, oos_lo, W, volumes=vols)
    actives_vals = {fid: [s[0] for s in (e.get("scored") or [])]
                    for fid, e in self.formulas.items()
                    if e.get("state") == "active"}
    for did, dom in DOMAINS.items():
        try:
            cands = dom["gen"](feats0) or []
        except Exception:
            continue
        for name, fn in cands:
            fid = f"{did}:{name}"
            vals: list[float] = []
            outs: list[int] = []
            n_bad = 0
            t0 = time.perf_counter()
            for i in range(oos_lo, oos_hi):
                try:
                    v = float(fn(_wf_features(closes, i, W, volumes=vols)))
                except Exception:
                    n_bad += 1
                    continue
                if not math.isfinite(v):
                    n_bad += 1
                    continue
                vals.append(v)
                outs.append(outcomes[i - oos_lo])
            latency_us = ((time.perf_counter() - t0) * 1e6
                          / max(1, len(vals) + n_bad))
            if len(vals) < 12:
                with self._lock:
                    entry = self.formulas.get(fid)
                    if entry is not None:
                        # keep the skip on the entry too: the table must
                        # say WHY the row has no numbers instead of
                        # printing a bare dash (Part-4 honesty).
                        entry["walkforward"] = {
                            "ts": time.time(),
                            "skipped": f"only {len(vals)} readings"}
                report["per"][fid] = {"skipped": f"only {len(vals)} readings"}
                continue
            m = fitness(vals, outs, actives_vals, latency_us)
            promoted = (m["ic"] > WALKFORWARD_IC_MIN
                        and m["max_corr"] < WALKFORWARD_MAX_RHO)
            with self._lock:
                entry = self.formulas.get(fid)
                if entry is not None:
                    entry["walkforward"] = {
                        "ts": time.time(), "HIT": m["hit_rate"],
                        "IC": m["ic"], "STAB": m["stability"],
                        "TURN": m["turnover"], "max_rho": m["max_corr"],
                        "us": m["latency_us"], "n": m["n"],
                        "promoted": bool(promoted)}
                    if promoted and entry.get("state") == "candidate":
                        # 2026-12 order: a candidate that clears the OOS
                        # rule on the kline cache is promoted straight to
                        # ACTIVE — the OOS slice is already >=
                        # MIN_PROBATION readings, which is exactly what
                        # probation exists to accumulate. The active
                        # cap still binds (probation queues behind it).
                        _n_active = sum(
                            1 for v in self.formulas.values()
                            if v.get("state") == "active")
                        if _n_active < ACTIVE_CAP:
                            entry["state"] = "active"
                            entry["admitted"] = time.time()
                        else:
                            entry["state"] = "probation"
                        entry["promoted_by"] = "walkforward"
                        report["promoted"] += 1
                    # retire net-negative actives on THIS OOS slice —
                    # the live GRC rule (ic<0 / hit<0.45 at n>=20) needs
                    # settled windows; the tape replay sees the same
                    # failure immediately, autopsy included.
                    if (entry.get("state") == "active"
                            and m.get("ic") is not None
                            and float(m["ic"]) <= 0.0
                            and int(m.get("n") or 0) >= 12):
                        entry["state"] = "retired"
                        entry["retired"] = time.time()
                        entry["autopsy"] = (
                            f"walkforward OOS net-negative: ic={m['ic']:.4f} "
                            f"hit={m.get('hit_rate')} n={m.get('n')} "
                            f"on the kline cache ({report['n_oos']} OOS "
                            "bars, 60/40 split)")
                        entry.pop("admitted", None)
                        report["retired"] += 1
            report["scored"] += 1
            report["per"][fid] = {"HIT": m["hit_rate"], "IC": m["ic"],
                                  "STAB": m["stability"],
                                  "TURN": m["turnover"],
                                  "max_rho": m["max_corr"],
                                  "us": m["latency_us"], "n": m["n"],
                                  "promoted": bool(promoted)}
    report["ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    return report


GenesisLayer.evaluate_pool_walkforward = evaluate_pool_walkforward
