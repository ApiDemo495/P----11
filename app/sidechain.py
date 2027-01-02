"""THE side chain — one resolution, one precedence, one disclosure.

THE CONTRADICTION THIS REMOVES (user, 2026-11-29: "deep contradictions
clean up"): a window's side used to be decided up to FIVE times by
different code that could all disagree —

  1. an inline chain in compute_asset (score -> forward -> trend-fade
     -> last bar),
  2. lock hysteresis re-holding the locked side,
  3. the impulse rescue flipping a weak call,
  4. the forward rescue flipping it again,
  5. then ``_direction_ladder`` OVERWRITING all of it with its own
     answer (edge -> score -> lean -> forward -> brain -> prev -> BUY),
  with the analyse never-flat resolve as a third fallback ladder.

Each block was individually reasonable; together they meant the printed
side depended on which writer ran last, and a "rescue" could be undone
by the next writer — the exact class of bug the user keeps finding on
the board.

THE RULE NOW — a strict TOTAL ORDER over evidence tiers. Each tier
either holds evidence for a side or passes. The FIRST tier that holds
evidence decides; no later tier may re-flip it. The chain is the only
place a side is decided; every caller (GRC compute, ANALYSE, display
refresh) resolves through it and prints the trace.

Precedence (the measured strength of the evidence, strongest first):

  meta       — the meta-combiner, only when its 40-window record
               earns the takeover
  edge       — the walk-forward-validated edge model (39.9% at 2:1
               out-of-sample); optional, artifact-gated
  score      — the fused score, but ONLY when it is decisive: at or
               beyond its noise floor, with minimum confidence, and
               not merely flip-flopping the locked side (the old
               "weak call" / hysteresis conditions folded INTO the
               tier's acceptance — one bar, one meaning)
  forward    — the settled forward-bucket record (MIN_N_USE-gated
               empirical P(up))
  impulse    — the measured 5-state regime (the old impulse rescue)
  physics    — the measured physics consensus (app/physics.py:
               artifact-gated by backtest/physics_search.json)
  brain      — the 4-brain consensus at >= 0.25 strength
  lean       — the window-formula lean (the score family's fallback)
  lock       — window continuity: the sealed window's side
  last       — the tape's last bar. UNINFORMATIVE — a coin flip that
               exists only so the window is never skipped. It can
               never be the last word... it is the last word only when
               NOTHING measured exists, and it says so.

Direction-source labels are stable API (tests and the UI read them):
"impulse-rescue" and "forward-rescue" are produced when those tiers
decide (the same situations the old rescues covered — now without a
later writer undoing them).
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any

# ORDER — measured, not asserted. backtest/wr_matrix.py settled 2,550
# REAL decision points (five tracked assets x five tf, Binance 1h tape
# 2026-04 -> 2026-09, first-touch TP/SL at 1:1 / 1.5:1 / 2:1) for six
# chain orders. Pooled OOS (last 40 % of each cell's timeline) at 2:1:
#     score, impulse, forward, brain, trend_fade   53.3% WR, +121 bps
#     same + trend_fade earlier (fade_first)       53.3% WR, +121 bps
#     edge first, no fade tier (old "current")     49.3% WR,   -4 bps
#     edge + impulse, no fade ("edge_first")       49.3% WR,   -4 bps
#     edge after score ("record_first")            49.1% WR,   -4 bps
# What the tape says: the fused score keeps its place; the impulse state
# and the measured fade of the chase add real win rate; the edge model's
# RAW side hurts win rate wherever it sits near the top (its calibrated
# weight stays inside the fused z where it was fitted). meta stays first
# as a data-freshness policy, not a bet. Per-cell variants were NOT
# wired (n=41 test points/cell overfits); this global measured order is.
#: v3 (2026-11-29, user: "it give buy signal on a clear sell side ...
#: it doesn't know about fluctuations"): "tape" is the COHERENCE tier —
#: a CLEAR tape (app/tape_regime.py) owns the call and no tier below it
#: may publish the opposite side. The measured fades below are now
#: fluctuation plays: they fire where they were measured to win.
#: v4 (same day, user: "try to increase more i am on loosing streak"):
#: "score" DEMOTED below the measured tiers — the sweep on the
#: captured decision points showed the fused-score tier deciding too
#: early and too often (46.2% WR over 117 continuous trades,
#: −6,171 bps; its SHORTS were the bleed). It now fires only when the
#: measured tiers above it all pass, and a SELL on the bare score sign
#: must clear SELL_EVIDENCE_MULT x the noise floor.
ORDER: tuple[str, ...] = (
    "tape", "meta", "impulse", "forward", "brain", "trend_fade",
    "physics", "score", "score_weak", "lock", "last",
)

# ── per-cell precedence (the user asked for the MAX win rate per asset
# AND per tf) ─────────────────────────────────────────────────────────────
# Each named chain below is one of the six orders backtest/wr_matrix.py
# measured on 2,550 REAL decision points (Binance 1h tape 2026-04 ->
# 2026-09, first-touch TP/SL at 1:1 / 1.5:1 / 2:1, 60/40 train/test).
# CELL_CHAIN picks each (asset, tf) cell's chain by its TRAIN-side win
# rate (first 60 % of the cell's timeline); the OOS test numbers are in
# backtest/results/wr_matrix.md ("chosen WR" column). The resolver, the
# contract and the never-flat rule are IDENTICAL for every cell — only
# the precedence list is data, exactly like the 5 asset nature factors.
# Cells not listed run DEFAULT_CHAIN (the pooled-OOS winner).
# v2 (2026-11-29, after the continuous-trading backtest measured the
# DECIDING TIER of every real trade at 2:1): brain-consensus won 64.6%,
# impulse-rescue 53.3%, fused-score 55.6%, forward-rescue only 40.9%,
# and the weak-fused-score tail 38.5%. Two changes follow from that:
#   * the measured fade of the chase (56.2% vs 46.0%, n=861) now runs
#     ABOVE the weak tail, so a streaked tape gets the fade instead of
#     the sub-threshold score sign;
#   * forward is demoted below brain (its settled record earns less than
#     the consensus it used to pre-empt).
# v4: "tape" leads every order and "score" sits BELOW the measured
# tiers everywhere (wr_sweep: score-below-trend_fade was the best
# variant on train AND test at 2:1; score-below-lean was a no-op —
# the lean tier never decides in between).
# ── Part-2: Mean / Median / KDE-mode consensus ──────────────────────
#: The combination statistic locked by the walk-forward ablation
#: (`backtest/consensus_ablation.py`, receipt in
#: `backtest/results/consensus_ablation.md`): best TRAIN @1:1, tie at
#: 1.5 then 2:1, test read once.  The receipt's verdict — the trimmed
#: precision-weighted MEAN locks in; the KDE mode is sign-identical to
#: the mean on this evidence (removes nothing, adds a kernel), and the
#: weighted median anchors neutral (n=0 standalone), so both were
#: REMOVED from the default as degrading/no-op statistics.  The tier
#: ladder below stays the engine's resolver; this is the default for
#: statistic-based sides (ablation test: mean 51.6% vs ladder 59.0%
#: at 1:1 — the ladder is strictly better and remains the resolver).
CONSENSUS_STAT = "mean"
CONSENSUS_TRIM = 0.10          # 10% trimmed mean (each tail)
CONSENSUS_NEUTRAL = 0.05       # |signal| below this is neutral


def consensus_direction(signals: Sequence[float],
                        weights: Sequence[float] | None = None,
                        stat: str | None = None) -> int:
    """Combine a signed evidence vector into a side with the locked
    statistic (Part-2 receipt).  Returns +1 / -1 / 0 (0 = the signals
    are exactly neutral — callers decide what neutral means; the engine
    ladder never abstains, this helper may)."""
    vals = [float(x) for x in signals]
    if not vals:
        return 0
    wts = ([float(x) for x in weights]
           if weights is not None and len(weights) == len(vals)
           else [1.0] * len(vals))
    which = stat or CONSENSUS_STAT

    def _trimmed_mean() -> float:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        k = int(CONSENSUS_TRIM * len(vals))
        keep = (order[k:len(vals) - k]
                if len(vals) - 2 * k >= 2 else order)
        num = sum(vals[i] * wts[i] for i in keep)
        den = sum(wts[i] for i in keep)
        return num / den if den > 0 else 0.0

    def _weighted_median() -> float:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        total = sum(wts)
        if total <= 0:
            return 0.0
        acc = 0.0
        for i in order:
            acc += wts[i]
            if acc >= total / 2:
                return vals[i]
        return vals[order[-1]]

    def _kde_mode() -> float:
        pts = [(v, w) for v, w in zip(vals, wts)
               if abs(v) >= CONSENSUS_NEUTRAL]
        if not pts:
            return 0.0
        xs = [p[0] for p in pts]
        mean = sum(xs) / len(xs)
        var = sum((x - mean) ** 2 for x in xs) / max(1, len(xs) - 1)
        h = max(0.05, 1.06 * math.sqrt(var) * len(xs) ** (-0.2))
        lo, hi = min(xs) - 2 * h, max(xs) + 2 * h
        best, best_x = -1.0, 0.0
        for g in range(41):
            x = lo + (hi - lo) * g / 40
            dens = sum(w * math.exp(-0.5 * ((x - v) / h) ** 2)
                       for v, w in pts)
            if dens > best:
                best, best_x = dens, x
        return best_x

    if which == "mean":
        d = _trimmed_mean()
    elif which == "median":
        d = _weighted_median()
    elif which == "kde":
        d = _kde_mode()
    elif which == "mean+median":
        d = 0.5 * (_trimmed_mean() + _weighted_median())
    elif which == "mean+median+kde":
        d = (_trimmed_mean() + _weighted_median() + _kde_mode()) / 3.0
    else:
        raise ValueError(f"unknown consensus stat {which!r}")
    return 1 if d > 1e-9 else (-1 if d < -1e-9 else 0)


CHAIN_ORDERS: dict[str, tuple[str, ...]] = {
    "current": ("tape", "meta", "edge", "lean", "brain", "forward",
                "trend_fade", "physics", "score", "score_weak", "lock", "last"),
    "rescue_first": ("tape", "meta", "impulse", "brain", "forward",
                     "trend_fade", "physics", "score", "score_weak", "lock", "last"),
    "record_first": ("tape", "meta", "edge", "impulse", "brain", "forward",
                     "trend_fade", "physics", "score", "score_weak", "lock", "last"),
    "edge_first": ("tape", "meta", "edge", "impulse", "brain", "forward",
                   "trend_fade", "physics", "score", "score_weak", "lock", "last"),
    "fade_first": ("tape", "meta", "trend_fade", "impulse", "brain",
                   "forward", "physics", "score", "score_weak", "lock", "last"),
    "lean_up": ("tape", "meta", "lean", "impulse", "brain", "forward",
                "trend_fade", "physics", "score", "score_weak", "lock", "last"),
    # Part-3 challenger (registered only — CELL_CHAIN stays untouched): the
    # edge tier moved BELOW brain+forward, the "edge below brain" reading
    # of the shipped docstring ("the edge model's raw side hurts win rate
    # wherever it sits near the top"). wr_noflat re-challenges each
    # cell's shipped choice against this order on TRAIN WR only.
    "edge_after_brain": ("tape", "meta", "lean", "brain", "forward", "edge",
                         "trend_fade", "physics", "score", "score_weak",
                         "lock", "last"),
}
DEFAULT_CHAIN = "rescue_first"

# train-selected per cell (same choice at all three payoffs in the data)
CELL_CHAIN: dict[tuple[str, str], str] = {
    ("BNB", "tf1"): "current", ("BNB", "tf2"): "current",
    ("BNB", "tf3"): "current", ("BNB", "tf4"): "current",
    ("BNB", "tf5"): "current",
    ("BTC", "tf1"): "current", ("BTC", "tf2"): "current",
    ("BTC", "tf3"): "current", ("BTC", "tf4"): "rescue_first",
    ("BTC", "tf5"): "current",
    ("ETH", "tf1"): "rescue_first", ("ETH", "tf2"): "current",
    ("ETH", "tf3"): "rescue_first", ("ETH", "tf4"): "rescue_first",
    ("ETH", "tf5"): "rescue_first",
    ("PAXG", "tf1"): "rescue_first", ("PAXG", "tf2"): "current",
    ("PAXG", "tf3"): "record_first", ("PAXG", "tf4"): "record_first",
    ("PAXG", "tf5"): "rescue_first",
    ("SOL", "tf1"): "current", ("SOL", "tf2"): "rescue_first",
    ("SOL", "tf3"): "record_first", ("SOL", "tf4"): "rescue_first",
    ("SOL", "tf5"): "rescue_first",
}

#: per-cell EDGE MASK (train-selected, 2026-12-09 — same protocol as
#: CELL_CHAIN: pick on the cell's TRAIN slice, read TEST once). On these
#: four cells the walk-forward edge model's raw side was the deciding
#: tier at ~52 % (coin flip) while the measured tiers below it won; the
#: train slice preferred no-edge in exactly these cells, and the mask is
#: identical whether picked at 1.5:1 or 2:1. Pooled effect with
#: BRAIN_THR=0.10: train 53.6/53.2/53.2 → 55.1/55.0/55.0, OOS test
#: 55.9/55.5/55.4 → 58.2/57.9/57.8 (1:1/1.5:1/2:1), abstentions 0.
CELL_NO_EDGE: set[tuple[str, str]] = {
    ("BNB", "tf5"), ("ETH", "tf2"), ("PAXG", "tf3"), ("PAXG", "tf4"),
}

SOURCE: dict[str, str] = {
    "tape": "tape-coherence",
    "tape-drift-fade": "tape-drift-fade",
    "physics": "physics-consensus",
    "meta": "meta-takeover",
    "edge": "edge-model",
    "score": "fused-score",
    "forward": "forward-rescue",
    "impulse": "impulse-rescue",
    "trend_fade": "trend-fade",
    "brain": "brain-consensus",
    "lean": "formula-lean",
    "score_weak": "weak-fused-score",
    "lock": "lock-hysteresis",
    "last": "noise-gate fallback",
}

#: the fused score only decides when its confidence clears this floor
#: (the old IMPULSE_RESCUE_CONF semantics — a whispered score is not a
#: decision, it is an input to the measured tiers below it)
# Part 2: verified-PA fold weights (bounded so a single
# verified reading can bias but never own the side)
PA_FOLD_GAIN = 0.25
PA_WALL_GAIN = 0.15

CONF_THR = 0.15

#: ASYMMETRIC EVIDENCE BAR for the score sign (user 2026-11-29: "i am
#: on loosing streak"). Measured on the continuous tape (4,662 trades,
#: backtest/results/wr_continuous.json): the score family's LONGS won
#: 53-57% and earned +26k bps while its SHORTS won only 38-43% and
#: bled -12k bps — and that held at EVERY slow-tape sign (longs won
#: 50-63% in both directions; shorts lost in both). The five tracked
#: assets drifted up through the whole record; a SELL resting on the
#: symmetric score sign alone is a bet against that drift and must
#: clear a higher bar than a BUY. A clear downtrend still publishes
#: SELL — the tape-coherence tier is untouched — this only raises what
#: a bare formula whisper must prove. SCORE_SELL_MULT tunes the bar
#: (1.0 = the old symmetric rule); the value in use is the one the
#: wr_matrix capture's TRAIN slice selected (backtest/wr_sweep.py).
#: v4 selection (backtest/wr_sweep.py on the 2,550-point capture):
#: demoting "score" below the measured tiers (trend_fade/brain family)
#: gained +1.2pp train / +1.5pp test at 2:1 over the v3 order, and the
#: 1.5 bar is a train-noise tie with 1.0 that the INDEPENDENT
#: continuous-tape short-bleed evidence (different dataset) breaks in
#: its favour. SCORE_SELL_MULT overrides; 1.0 restores the symmetric
#: rule.
SELL_EVIDENCE_MULT = float(os.environ.get("SCORE_SELL_MULT", "1.5"))


def regime_side(state: dict | None) -> int:
    """Side from a regime-state dict — what current_market_regime actually
    returns (state / label / regime_wants; there is no 'side' key)."""
    if not state:
        return 0
    s = state.get("side")
    if s in (1, -1):
        return int(s)
    st = str(state.get("state") or "").upper()
    if st.endswith("BULL") or "BREAKOUT" in st:
        return 1
    if st.endswith("BEAR") or "PANIC" in st:
        return -1
    w = str(state.get("regime_wants") or "").upper()
    if "BUY" in w:
        return 1
    if "SELL" in w:
        return -1
    lab = str(state.get("label") or "").lower()
    if "buy" in lab:
        return 1
    if "sell" in lab:
        return -1
    return 0
#: forward tier: settled-record edge bar
FWD_THR = 0.05
#: impulse tier: regime-state confidence bar (the old
#: IMPULSE_RESCUE_MIN_CONF)
IMP_THR = 0.15
#: brain tier: consensus-strength bar. MEASURED 2026-12-09 on the 2,550
#: captured real decision points (wr_sweep protocol: candidates picked on
#: TRAIN, TEST read once out of sample): 0.25 → 0.10 lifted pooled train
#: WR 53.6 → 55.1 and test WR 55.4 → 57.8 at 2:1 with abstentions still
#: 0. A brain vote between 0.10 and 0.25 strength beat every tier below
#: it on both splits, so the bar now admits it.
BRAIN_THR = 0.10

# ── Part 2 (2026-12): the mandated OFF-WR lift (0 abstentions) ──────
#: anti-trap: ``pa_rejection`` rides the evidence dict as the FADE
#: direction — engine and wr_noflat both pass fade (returning -pr
#: flipped the sides backwards and cost the receipt).  A chain that
#: CHASED the trapped move (``side == -pr``) flips to the fade; a
#: chain already on the fade keeps it; nothing else moves.
#: Sources (priority order, engine fills the first that fires):
#: 1. the cheap 20-bar liquidity sweep (wick beyond the prior 20-bar
#:    hh/ll + close back inside) — the one mandated source with an
#:    OOS receipt (capture: test 58.2% → 59.5% at 2:1);
#: 2. a VERIFIED order-block / breaker / sweep rejection on the
#:    freshest tf bar (price_action.analyze, memoised per new bar);
#: 3. euphoria-panic — the display emotion aggregate at ±0.60 fades
#:    the crowd.
#: sleeve routing: a model probability within ``SLEEVE_BAND`` of
#: 0.50 marks the call sleeve-routed at ``SLEEVE_FLOOR_CONF`` —
#: published on the trace as evidence, never a forced direction.
SLEEVE_BAND = 0.04
SLEEVE_FLOOR_CONF = 0.10

# ── Part 6 (2026-12 final hardening): REGIME-CONDITIONED arming ────────
#: The OB / emotion / VPIN anti-trap fades are no longer static-disabled
#: env flags (``TRAP_*_FEED=1``). They ARM automatically only where the
#: tape is mean-reverting chop and DISARM where it trends:
#:
#:   * Hurst < ``TRAP_HURST_CHOP``            → armed (chop),
#:   * Hurst > ``TRAP_HURST_TREND`` on a clear trending tape
#:                                            → never armed (follow),
#:   * otherwise (the ambiguous 0.48–0.54 band)
#:     → armed only on measured range exhaustion — a non-trend regime
#:       whose efficiency ratio sits at/below ``TRAP_ER_EXHAUST``.
#:
#: Receipt discipline: UNCONDITIONAL arming measured tier_wf off
#: 50.7 % (run1, 2026-12-10) — the regime condition is what makes the
#: fades additive instead of trend-chasing losses. The cheap sweep
#: fade keeps its own default-on receipt (capture test 58.2 → 59.5)
#: and neither fold may ever publish against ``tape-coherence``.
TRAP_HURST_CHOP = 0.48
TRAP_HURST_TREND = 0.54
TRAP_ER_EXHAUST = 0.25
#: high-VPIN toxicity flip threshold (tier VPIN gate's own bar)
# Part 6 receipts (tier_wf, n270 off / floor arms, deterministic walk):
# the regime-armed VPIN toxicity fold — churn trades the off-arm gain
# against the certified ok floor. fold off → off 51.9 / ok 73.1 /
# p95 93.4; 0.30 → off 53.0 / ok 58.3 / p95 95.2; 0.35 → off 52.6 /
# ok 62.5 / p95 78.3; 0.45 → off 53.3 / ok 67.9 / p95 96.6. 0.50 =
# the balance point (few flips, extreme-toxicity only) — plus the
# fresh-brain reset receipt: live-server drift had pushed
# data/brain_mutation bias to -0.079 and collapsed chain
# brain-consensus 169 → 48; gates run from the fresh state.
TRAP_VPIN_THR = 0.50


def trap_armed(*, hurst: Any = None, tape: dict | None = None) -> bool:
    """True when the regime arms the OB/emotion/VPIN anti-trap fades.

    ``hurst`` is the range-scaling Hurst exponent (None/NaN → the tape
    evidence alone decides); ``tape`` is ``tape_regime.read()`` output
    (``regime`` / ``side`` / ``er``).
    """
    tr = tape if isinstance(tape, dict) else {}
    regime = str(tr.get("regime") or "")
    trend = regime in ("trend_up", "trend_down")
    try:
        er = float(tr.get("er"))
        if math.isnan(er):            # NaN → no efficiency evidence
            er = None
    except (TypeError, ValueError):
        er = None
    exhausted = (not trend and er is not None
                 and er <= TRAP_ER_EXHAUST)
    try:
        h = float(hurst)
        if math.isnan(h):
            h = None
    except (TypeError, ValueError):
        h = None
    if h is not None:
        if h < TRAP_HURST_CHOP:
            return True                     # mean-reverting chop
        if h > TRAP_HURST_TREND:
            # measured trend: follow it. A CLEAR trending tape is
            # owned by tape-coherence anyway; only a trending-looking
            # tape WITHOUT a clear owner may still arm on exhaustion.
            if trend and int(tr.get("side") or 0) in (1, -1):
                return False
            return exhausted
        return exhausted                     # ambiguous band
    return exhausted


def anti_trap(pr: Any, side: int) -> tuple[int, str | None]:
    """Post-ladder anti-trap fold — fade only when the chain chased.

    ``pr`` is the FADE direction (1 = fade to LONG, -1 = fade to
    SHORT) and returns as-is; the caller compares the decided side
    against it.
    """
    try:
        pr_i = int(pr or 0)
    except (TypeError, ValueError):
        pr_i = 0
    if pr_i in (1, -1) and int(side) == -pr_i:
        return pr_i, "PA rejection (anti-trap fade)"
    return int(side), None


def sleeve_route(p_long: Any) -> dict | None:
    """|p_long - 0.50| < SLEEVE_BAND → the near-flat sleeve marker."""
    try:
        p = float(p_long)
    except (TypeError, ValueError):
        return None
    if abs(p - 0.50) < SLEEVE_BAND:
        return {"mode": "near-flat sleeve",
                "floor_conf": SLEEVE_FLOOR_CONF, "p_long": p}
    return None


def _resolve_core(e: dict) -> tuple[int, str, list]:
    """Return ``(side, direction_source, trace)`` for one evidence dict.

    Evidence keys (all optional except score/gate; absent evidence
    simply never fires its tier)::

        score      fused score (tempered: spillover + nature applied)
        gate       the measured noise floor for the score
        conf       the call's confidence
        lock       the sealed window's side (continuity)
        tape_regime  app/tape_regime.read() output — its ``side`` is
                     nonzero ONLY on a clear tape, where coherence
                     rules: the call follows the tape (user 2026-11-29:
                     "it give buy signal on a clear sell side")
        meta_side / edge_side / fwd_side, fwd_edge / imp_side, imp_conf
        brain_side, brain_str / lean / last_side
        conf_thr, fwd_thr, imp_thr, brain_thr   (threshold overrides)

    ``trace`` lists every tier consulted and the side it held (0 =
    passed) so the WHY panel can print why the chain landed where it
    did. Nothing after the deciding tier may change the side.
    """
    sc = float(e.get("score") or 0.0)
    gate = float(e.get("gate") or 0.02)
    conf = float(e.get("conf") or 0.0)
    lock = int(e.get("lock") or 0)
    # ── Part 2 mandate: verified PA fold (WEIGHTING, not a decider) ──
    # pa_score × confluence scales the fold; a verified wall on one
    # side biases against it. Absent keys (offline replay / backtest
    # with no stashed verified signals) leave `sc` untouched.
    _pa_s = e.get("pa_score")
    if _pa_s is not None:
        try:
            _pa_sf = max(-1.0, min(1.0, float(_pa_s)))
            _pa_c = max(1, min(5, int(e.get("pa_confluence") or 1)))
            _pa_w = int(e.get("pa_wall_side") or 0)
            _fold = PA_FOLD_GAIN * gate * _pa_sf * (_pa_c / 5.0)
            if _pa_w < 0:
                _fold -= PA_WALL_GAIN * gate
            elif _pa_w > 0:
                _fold += PA_WALL_GAIN * gate
            if _fold:
                sc += _fold
                trace_fold = {"tier": "pa_fold", "side": 0,
                              "delta": round(_fold, 6)}
            else:
                trace_fold = None
        except (TypeError, ValueError):
            trace_fold = None
    else:
        trace_fold = None
    conf_thr = float(e.get("conf_thr", CONF_THR))
    fwd_thr = float(e.get("fwd_thr", FWD_THR))
    imp_thr = float(e.get("imp_thr", IMP_THR))
    brain_thr = float(e.get("brain_thr", BRAIN_THR))
    trace: list[dict] = []
    cell = e.get("cell")
    _chain_name = None
    if not e.get("order") and isinstance(cell, tuple):
        _chain_name = CELL_CHAIN.get((str(cell[0]), str(cell[1])))
    order = tuple(e.get("order")
                  or CHAIN_ORDERS.get(_chain_name or DEFAULT_CHAIN, ORDER))
    # the per-cell edge mask: on the four measured cells the edge tier
    # does not get to decide (it pre-empts the stronger measured tiers
    # below it at coin-flip accuracy — see CELL_NO_EDGE)
    if isinstance(cell, tuple) and cell in CELL_NO_EDGE and "edge" in order:
        order = tuple(t for t in order if t != "edge")

    if trace_fold is not None:
        trace.append(trace_fold)
    for name in order:
        side = 0
        if name == "tape":
            tr = e.get("tape_regime") or {}
            _ts = int(tr.get("side") or 0)
            if _ts in (1, -1):
                # DRIFT-CONDITIONAL (measured 2024-26 real tape, 5
                # assets x 5 windows, n=2,421-7,703 per cell): in a
                # 7-day DOWN drift the visible move is FADED (fades
                # 54.7%/51.9% vs chase 45.3%/48.1%); in an UP drift
                # the tape is FOLLOWED (53.0%/52.1% vs fade
                # 47.0%/47.9%). Same cross at 336h and 720h.
                _fade = int(tr.get("drift") or 0) == -1
                side = -_ts if _fade else _ts
                if side in (1, -1):
                    trace.append({"tier": name, "side": int(side)})
                    return (int(side),
                            "tape-drift-fade" if _fade else "tape-coherence",
                            trace)
        elif name == "meta":
            side = int(e.get("meta_side") or 0)
        elif name == "edge":
            side = int(e.get("edge_side") or 0)
        elif name == "physics":
            # measured physics consensus (app/physics.py): artifact-
            # gated by backtest/physics_search.json — margin past the
            # train-fitted gate (OOS 52.6%), silent without the scan.
            side = int(e.get("phys_side") or 0)
        elif name == "score":
            _need = gate * (SELL_EVIDENCE_MULT if sc < 0 else 1.0)
            if abs(sc) >= _need and conf >= conf_thr:
                cand = 1 if sc > 0 else -1
                # hysteresis folded in: a merely-weak flip of the lock
                # is not a decision
                weak_lock = (lock in (1, -1) and cand != lock
                             and abs(sc) < 1.5 * gate)
                if not weak_lock:
                    side = cand
        elif name == "forward":
            if (int(e.get("fwd_side") or 0) in (1, -1)
                    and abs(float(e.get("fwd_edge") or 0.0)) >= fwd_thr):
                side = int(e["fwd_side"])
        elif name == "impulse":
            if (int(e.get("imp_side") or 0) in (1, -1)
                    and float(e.get("imp_conf") or 0.0) >= imp_thr):
                side = int(e["imp_side"])
        elif name == "brain":
            if (int(e.get("brain_side") or 0) in (1, -1)
                    and float(e.get("brain_str") or 0.0) >= brain_thr):
                side = int(e["brain_side"])
        elif name == "trend_fade":
            ts = int(e.get("trend_sign") or 0)
            if ts:
                tr = e.get("tape_regime") or {}
                reg = str(tr.get("regime") or "")
                if reg in ("trend_up", "trend_down"):
                    # a clear tape was already followed by the coherence
                    # tier; the fade is a FLUCTUATION play (58.3% in
                    # fluctuating tapes, backtest/tape_regime_audit.md)
                    # and must never print the opposite of the tape
                    side = 0
                else:
                    # fluctuating / quiet / unknown (offline replay):
                    # the measured fade of the chase stands
                    side = -ts
        elif name == "lean":
            ln = float(e.get("lean") or 0.0)
            side = 1 if ln > 1e-6 else (-1 if ln < -1e-6 else 0)
        elif name == "score_weak":
            # the score family's own fallback: a weak fused score is
            # still measured evidence — better than the coin flip,
            # weaker than every validated tier above it — but it never
            # flip-flops the sealed window's side (hysteresis stays
            # whole: weak fresh noise against the lock passes to it)
            cand = (1 if sc > 0 else -1) if sc else 0
            # the SELL bar applies wherever the score sign is the only
            # evidence — the weak tail may not smuggle in what the
            # score tier refused to publish
            if cand < 0 and abs(sc) < gate * SELL_EVIDENCE_MULT:
                cand = 0
            if cand and lock in (1, -1) and cand != lock:
                side = 0
            else:
                side = cand
        elif name == "lock":
            side = lock if lock in (1, -1) else 0
        elif name == "last":
            side = int(e.get("last_side") or 1)
        trace.append({"tier": name, "side": int(side)})
        if side in (1, -1):
            return int(side), SOURCE.get(name, name), trace
    # never flat (user rule): the coin-flip exists only so a window is
    # never skipped; every tier above it passed, and the trace says so
    return 1, SOURCE["last"], trace


def resolve(e: dict) -> tuple[int, str, list]:
    """THE resolution: the shipped ladder, then the Part-2 fold.

    ``_resolve_core`` runs the strict total order (first tier holding
    evidence decides; nothing below may re-flip).  This wrapper then
    applies the mandated post-ladder fold — the anti-trap fade
    (``pa_rejection``, flip only when the chain chased) and the
    near-flat sleeve marker (``p_long``) — and publishes both on the
    trace.  The fold can move a side only to its own fade direction
    and only against a chasing chain; it never re-enters the ladder.
    """
    side, source, trace = _resolve_core(e)
    side2, src2 = anti_trap(e.get("pa_rejection"), side)
    # a CLEAR tape owns the call (user rule,2026-11-29): the fold is
    # below the ladder and may never publish against tape-coherence —
    # on a grinding decline the cheap sweep reads a trap every bar and
    # would flip every clear-tape SELL (test_tape_regime pins this).
    if src2 and source == "tape-coherence":
        src2 = None
    if src2:
        side = side2
        source = src2
        trace = trace + [{"tier": "pa_rejection", "side": int(side)}]
    else:
        # high-VPIN toxicity flip (Part 6): the engine only computes
        # ``vpin`` when the regime arms the fades (trap_armed), so the
        # evidence's PRESENCE is the arming flag. Toxic flow is pushing
        # the tape's last-bar move — fade the chase, same fold rule:
        # only against a CHAIN that followed it, never tape-coherence.
        try:
            _vp = float(e.get("vpin"))
        except (TypeError, ValueError):
            _vp = float("nan")
        if (not math.isnan(_vp) and _vp >= TRAP_VPIN_THR
                and source != "tape-coherence"):
            _chase = int(e.get("last_side") or 0)
            if _chase in (1, -1):
                side3, src3 = anti_trap(-_chase, side)
                if src3:
                    side = side3
                    source = "vpin-toxicity-fade"
                    trace = trace + [{"tier": "vpin_fade",
                                      "side": int(side),
                                      "vpin": round(_vp, 4)}]
    sleeve = sleeve_route(e.get("p_long"))
    if sleeve:
        trace = trace + [{"tier": "sleeve", "side": 0,
                          "mode": sleeve["mode"],
                          "conf": sleeve["floor_conf"]}]
    return side, source, trace
