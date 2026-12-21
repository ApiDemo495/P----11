"""Formula traces, double-checks and zero-reasons (advice §2.1–2.4).

Every formula run is wrapped so the panel can print, for each formula:
  * value            — reading in [-1, +1]
  * µs               — time in the evaluator
  * span             — W_eff bars actually seen
  * guard_min        — the formula's documented data requirement
  * zero_reason      — WHY it returned 0 ("needs 15 bars, had 8",
                       "inner materiality gate", or "genuinely flat")
  * double_check     — declared identity string + replay + range verdict

The identity strings are the formula's own definition (name + what it
computes); the automated double check is (a) replay determinism on the same
snapshot, (b) range conformance, (c) NaN/inf exclusion — the same three
properties the spec's `double_check(trace)` re-derivations guarantee here.
"""
from __future__ import annotations

import math
import time
from typing import Any

from . import FORMULA_FUNCTIONS, FORMULA_NAMES

# Primary data requirement per formula: min W_eff (minutes of bars) before the
# formula can leave zero. Extracted from each formula's own first guard clause.
PRIMARY_GUARD: dict[int, int] = {
    1: 15, 2: 16, 3: 10, 4: 5, 5: 10, 6: 20, 7: 8, 8: 5, 9: 12, 10: 8,
    11: 14, 12: 8, 13: 8, 14: 10, 15: 12, 16: 16, 17: 22,
    18: 0, 19: 0, 20: 0,     # streak / cross-asset / regime: no simple W_eff gate
    22: 10, 23: 8, 24: 10, 25: 12, 26: 12, 27: 12, 31: 20,
}

# Secondary (inner) gates documented per formula — the zero reason prints these
# when the primary guard passed but the reading is still 0.
SECONDARY_GUARD: dict[int, str] = {
    5: "needs ≥2 scale samples",
    6: "needs ≥2 SS baseline samples",
    7: "needs ≥5 sigma samples",
    9: "needs ≥5 tau baseline samples",
    11: "gamma lag g must fit inside P",
    14: "needs ≥8 interval returns",
    31: "needs ≥5 R baseline samples",
    18: "streak shorter than 3 candles (inner gate N>=3)",
    19: "needs aligned other-asset series",
    20: "volatility baseline ring cold start",
}

# Declared identity of each formula (its own definition — advice §2.2
# "each formula declares a formula string").
DOUBLE_CHECK: dict[int, str] = {
    1: "RPIC: tanh(Σ path-identity-vector polarity / L) over W/5 sub-windows",
    2: "CDIF: inversion frequency of cumulative displacement, sign-anchored",
    3: "PEM: exhaustion ratio of terminal vs total interval move",
    4: "SATD: stochastic arrival-time differential of the last extreme",
    5: "IRKG: gradient of interval-return kurtosis vs its own scale samples",
    6: "SSBD: self-similarity breakpoint vs sigma_CWP baseline",
    7: "WRPP: recency-weighted persistence of same-polarity returns",
    8: "RTDI: tick-density imbalance between rising and falling minutes",
    9: "CLDF: cascading lag decay half-life vs tau baseline",
    10: "DVDI: displacement–volume divergence integral vs I_div baseline",
    11: "MSRC: return coherence across W/2, W/3, W/4 scales",
    12: "RMET: recursive mid-price equilibrium offset",
    13: "DIQ: directional inertia of the signed bar sequence",
    14: "TCI: temporal concentration of |return| mass (needs ≥8 intervals)",
    15: "ARSI: recovery speed asymmetry after down vs up excursions",
    16: "ISA: information surprise accumulator vs SA_max baseline",
    17: "VAD: acceleration of volume along displacement direction",
    18: "CCMDR: decay rate of consecutive-candle magnitudes (streak)",
    19: "PMTL: pairwise momentum-transfer lag vs aligned other assets",
    20: "DRHE: regime half-life estimator (confidence multiplier, not bounded)",
    22: "BAPR: phantom bid-ask pressure reconstructed from wick geometry",
    23: "SARD: sequential absorption rate differential",
    24: "FBPS: fractal boundary proximity of the live price",
    25: "TMDM: temporal momentum density mapping",
    26: "IFDS: information-flow decay structure",
    27: "VCDP: volatility cluster deceleration phase",
    31: "CLRE: close-range anomaly vs R_baseline/sigma_R",
}

# Event-gated formulas: they return 0 when THEIR event did not occur —
# never mislabel that as "flat" (the user reads a bare 0.00 as 'unused').
EVENT_REASON: dict[int, str] = {
    1: "up/down path balance sums to exactly 0 (equal polarities)",
    2: "inversion counts equal across window quarters (no recent skew)",
    14: "no return exceeds 1.5× the median — nothing significant this window",
    15: "no qualifying drop > 0.5·ATR to recover from (formula abstains)",
    18: "streak shorter than 3 candles — decay rate undefined this window",
    19: "aligned other-asset series not ready for this window",
    27: "volatility-cluster history needs ≥3 clusters before it speaks",
    # order-book / liquidation layer — cold feed reads as flat (cause 6)
    32: "flat this pass — no live depth book (or imbalance net-zero)",
    33: "flat this pass — no live depth book (or micro-price centred)",
    34: "flat this pass — no live cancel flow measured (quiet book)",
    35: "flat this pass — no live forceOrder prints (liq flow net-zero)",
    # F36-F44: a zero must say WHY (cause 6 honesty)
    37: "impulse fully spent or no net move to judge (persistence undefined)",
    39: "move is small relative to the round trip — cost eats it",
    40: "volume baseline missing or no directional move to amplify",
    41: "no funding series attached (offline tape has no carry data)",
    42: "no acceleration or deceleration measurable this window",
    43: "aligned other-asset series not ready, or assets disagree evenly",
    44: "too few sign changes to judge persistence",
}

# F32..F35 identities (selftest contract) — order-book / liquidation
DOUBLE_CHECK_EXTRA: dict[int, str] = {
    32: "DBI: order-book depth imbalance (Σbid−Σask)/(Σbid+Σask), top20",
    33: "MPD: micro-price position inside the spread (inventory-weighted)",
    34: "CWA: cancellation elasticity ln(Vcancel_ask/Vcancel_bid)/3",
    35: "LNP: liquidation net forced-flow share (real @forceOrder prints)",
    # F36-F44 — diagnosis-driven block (2026-11-23).  Each identity states
    # the DEFECT it answers, because that is why it exists.
    36: "TVF: multi-horizon trend agreement, vol-normalised legs",
    37: "RPG: regime-persistence gap — how much of the move is already spent",
    38: "VRP: volatility-risk-premium proxy (short vs long realised vol)",
    39: "CTX: cost-to-edge ratio — can this window's move pay the round trip",
    40: "VLQ: liquidity vacuum (thin tape amplifies a directional move)",
    41: "FND: funding / carry tilt (contrarian on CROWDING, not on price)",
    42: "MDC: move-decay / exhaustion (accelerating vs fading impulse)",
    43: "CRC: cross-asset confirmation (BTC/ETH must agree or stand down)",
    44: "HDG: hold-duration advisor (persistence vs chop of the tape)",
}

# Formulas whose honest 0 can be "genuinely flat" (no inner gate fired).
# Non-directional (never vote — advice §2.10) live in formulas/__init__.

# merge the new identities/guards into the contract dicts at import time
DOUBLE_CHECK.update(DOUBLE_CHECK_EXTRA)
for _fid in (32, 33, 34, 35):
    # bar-count floor (cold tape); the live-feed gate lives in EVENT_REASON
    PRIMARY_GUARD.setdefault(_fid, 5)
for _fid in (36, 37, 38, 39, 40, 41, 42, 43, 44):
    # F36-F44 all need a warmed window before their ratios mean anything
    PRIMARY_GUARD.setdefault(_fid, 12)

NON_DIRECTIONAL = {20}   # DRHE: regime/confidence, never a direction vote


def zero_reason(fid: int, value: float, w_eff: int, hit_exception: bool = False) -> str | None:
    """Why is this formula 0? Never a bare 0.00 (advice §2.6 / error F-6)."""
    if value != 0.0:
        return None
    if hit_exception:
        return "evaluator exception — see anomalies collector"
    need = PRIMARY_GUARD.get(fid, 0)
    if need and w_eff < need:
        return f"needs {need} bars, had {w_eff}"
    ev = EVENT_REASON.get(fid)
    if ev:
        return ev
    sec = SECONDARY_GUARD.get(fid)
    if sec:
        return f"inner gate: {sec}"
    return "computed, genuinely flat (inputs sufficient, reading ~ 0)"


# Cause buckets the user asks about for every 0.00: is it a miscalc/
# error, both sides equal, missing input, too little history, a
# materiality gate, an event-gate abstention, or an honestly-flat reading?
CAUSE_LABELS = {
    "abstained": "abstained (event gate / no input)",
    "error": "error (exception/failed)",
    "equal": "both sides equal",
    "input": "input missing/thin",
    "history": "not enough history",
    "materiality": "below materiality gate",
    "flat": "computed flat (genuinely ~0)",
}


def classify_zero(reason: str | None) -> str | None:
    """Bucket a zero_reason string into one of CAUSE_LABELS.

    Deterministic keyword mapping — never invents a cause: anything
    unrecognised falls back to 'flat' (the honest computed-zero case).
    """
    if not reason:
        return None
    r = reason.lower()
    # an explicit abstention is never an error — E13's "failed-breakout
    # trap" channel name must not read as a computation failure (2026-12
    # mandate: E13 shows "abstained", never "× error")
    if "abstain" in r:
        return "abstained"
    if "failed-breakout" in r or "failed breakout" in r:
        return "abstained"     # the trap's NAME, not a failure
    if any(k in r for k in ("exception", "failed", "nan", "mismatch",
                            "error")):
        return "error"
    if any(k in r for k in ("equal polarities", "exactly 0",
                            "both sides", "cancel each other",
                            "sums to exactly", "unchanged",
                            "equal across", "balanced")):
        return "equal"
    # history BEFORE input: "baseline rings cold — first windows abstain"
    # must read as history, not as a missing-window input
    if any(k in r for k in ("cold", "first window", "history",
                            "needs ≥", "rings", "n <", "not enough")):
        return "history"
    if any(k in r for k in ("tape too thin", "bars, had")) \
            or ("needs" in r and "bar" in r):
        return "input"
    if any(k in r for k in ("materiality", "inner gate", "gate:",
                            "below ", "reduced=")):
        return "materiality"
    return "flat"


def run_double_check(fid: int, value: float, replay_value: float) -> dict[str, Any]:
    """Automated double check: replay determinism + range + declared identity."""
    identity = DOUBLE_CHECK.get(fid, "")   # already carries the acronym
    finite = isinstance(value, float) and math.isfinite(value)
    in_range = (-1.000001 <= value <= 1.000001) or fid in NON_DIRECTIONAL
    replay_ok = finite and replay_value == value
    ok = bool(finite and in_range and replay_ok)
    problems = []
    if not finite:
        problems.append("NaN/inf")
    if finite and not in_range:
        problems.append(f"value {value} outside [-1,1]")
    if finite and not replay_ok:
        # 6 dp: a 17-digit float is noise, not evidence
        problems.append(f"replay mismatch {replay_value:.6f} != {value:.6f}")
    return {
        "identity": identity,
        "range_ok": in_range,
        "replay_ok": replay_ok,
        "ok": ok,
        "label": "✓✓ verified" if ok else ("✗ " + "; ".join(problems)),
    }


def traced_compute(ctx, record: bool = False,
                   anomalies: list | None = None) -> tuple[dict[int, float], dict[int, dict]]:
    """compute_all with per-formula traces (µs, span, guard, zero reason,
    double check). Values dict is identical to compute_all's."""
    from . import compute_all
    w_eff = ctx.W_eff
    # Phase-4 (replay mismatch F6/F7/F27/F31): the determinism replay must
    # read the SAME pre-state as the first pass. compute_all(record=True)
    # appends to the F6/F7/F31 baseline rings and commits the F27 vol cluster
    # AFTER its formulas run, so a replay taken afterwards read different
    # rings and reported a false "replay mismatch". Replay first, pure.
    replay = compute_all(ctx, record=False, anomalies=None)
    t0 = time.perf_counter_ns()
    out = compute_all(ctx, record=record, anomalies=anomalies)
    first_pass_us = (time.perf_counter_ns() - t0) / 1000.0

    traces: dict[int, dict] = {}
    anoms = {fid for fid, _k, _e in (anomalies or [])}
    # distribute the measured pass cost proportionally is overkill — report
    # the total pass cost and per-formula replay cost (fair, measured)
    for fid, fn in FORMULA_FUNCTIONS.items():
        rt0 = time.perf_counter_ns()
        try:
            replay_one = float(fn(ctx))
        except Exception:
            replay_one = float("nan")
        us = (time.perf_counter_ns() - rt0) / 1000.0
        value = out.get(fid, 0.0)
        hit_exc = fid in anoms
        traces[fid] = {
            "name": FORMULA_NAMES.get(fid, str(fid)),
            "value": round(value, 6),
            "us": round(us, 1),
            "span": w_eff,
            "guard_min": PRIMARY_GUARD.get(fid, 0),
            "non_directional": fid in NON_DIRECTIONAL,
            "zero_reason": zero_reason(fid, value, w_eff, hit_exc),
            "zero_cause": classify_zero(
                zero_reason(fid, value, w_eff, hit_exc)),
            "double_check": run_double_check(
                fid, value,
                replay.get(fid, replay_one) if replay_one == replay_one else float("nan")),
        }
    traces["_pass_us"] = round(first_pass_us, 1)   # type: ignore[assignment]
    return out, traces


# ══════════════════════════════════════════════════════════════════════
# guide §3.1 — trace-ring seeding
#
# Every baseline ring a formula reads (Gamma_max, sigma_CWP, tau, SSBD,
# R, lambda_critical, …) used to start EMPTY, so the first session showed
# a wall of 0.00 with the reason "baseline rings cold". Seeding replays
# the trailing 100 bars per timeframe through the real compute_all with
# record=True, which appends to exactly the rings those formulas read.
# ══════════════════════════════════════════════════════════════════════
TRACE_SEED_BARS = 100
TRACE_SEED_W = 22


def seed_trace_rings(history_buffers, *, bars: int = TRACE_SEED_BARS,
                     W: int = TRACE_SEED_W) -> dict:
    """Replay the trailing `bars` bars of every (symbol, tf) through
    compute_all(record=True) so F1–F35 wake up warm.

    `history_buffers` is either
      * {symbol: {"times","opens","highs","lows","closes","volumes",
                  ["hist"]}}            — one 1-minute tape per symbol, or
      * {(symbol, tf): {...same keys...}} — an already-bucketed tape.

    Returns a compact report; never raises (a seeding failure must not
    take the boot down)."""
    from ..config import TIMEFRAMES  # local import: avoid a cycle
    from ..models import FormulaContext
    from . import compute_all

    report: dict[str, Any] = {"bars": int(bars), "seeded": 0, "errors": 0,
                              "skipped": 0, "per": {}}
    if not history_buffers:
        return report
    if bars <= 0 or bars > 1000:
        return report

    items = []
    for key, tape in (history_buffers or {}).items():
        if isinstance(key, tuple) and len(key) == 2:
            items.append((key[0], key[1], tape))
        else:
            for tf in TIMEFRAMES:
                items.append((str(key), tf, tape))

    for symbol, tf, tape in items:
        try:
            width = max(1, int(TIMEFRAMES.get(tf, {}).get("minutes", 1) or 1))
            times = list(tape.get("times") or [])
            closes = list(tape.get("closes") or [])
            vols = list(tape.get("volumes") or [])
            highs = list(tape.get("highs") or closes)
            lows = list(tape.get("lows") or closes)
            opens = list(tape.get("opens") or closes)
            if len(closes) < W + 2 or len(times) < W + 2:
                report["skipped"] += 1
                continue
            # bucket the 1-minute tape to the timeframe grid (last print of
            # each bucket, like build_tf_candles' close series)
            idx = list(range(len(closes) - 1, W * width - 1, -width))[::-1]
            if len(idx) < W + 2:
                idx = list(range(W, len(closes), max(1, len(closes) // bars)))
            idx = idx[-int(bars) - 1:] if len(idx) > bars + 1 else idx
            hist = tape.get("hist")
            if hist is None:
                from ..history import HistoryStore
                hist = HistoryStore()
            n_ok = 0
            for j in range(W, len(idx)):
                end = idx[j]
                sl = idx[j - W:j + 1]
                try:
                    ctx = FormulaContext(
                        symbol=symbol, tf=tf, W=W,
                        P=[closes[i] for i in sl],
                        V=[vols[i] if i < len(vols) else 0.0 for i in sl],
                        T=[times[i] for i in sl], hist=hist,
                        O=[opens[i] if i < len(opens) else closes[i] for i in sl],
                        H=[highs[i] if i < len(highs) else closes[i] for i in sl],
                        L=[lows[i] if i < len(lows) else closes[i] for i in sl])
                    compute_all(ctx, record=True)
                    n_ok += 1
                except Exception:
                    report["errors"] += 1
            report["seeded"] += n_ok
            report["per"][f"{symbol}:{tf}"] = n_ok
        except Exception:
            report["errors"] += 1
            report["skipped"] += 1
    return report
