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

import os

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
# v5 (2026-12-04): "directions" is inserted directly BELOW "tape" in every
# order. The tier is the measured direction read (52.32 % out-of-sample on
# 678,008 held-out decisions, every cell above its base rate) — the only
# general read in the chain with a number attached — and it sits below the
# clear-tape coherence read because a tape that is unambiguously trending
# is a stronger, more specific statement than a pooled probability.
CHAIN_ORDERS: dict[str, tuple[str, ...]] = {
    "current": ("tape", "directions", "meta", "edge", "lean", "brain",
                "forward", "trend_fade", "physics", "score", "score_weak",
                "lock", "last"),
    "rescue_first": ("tape", "directions", "meta", "impulse", "brain",
                     "forward", "trend_fade", "physics", "score",
                     "score_weak", "lock", "last"),
    "record_first": ("tape", "directions", "meta", "edge", "impulse",
                     "brain", "forward", "trend_fade", "physics", "score",
                     "score_weak", "lock", "last"),
    "edge_first": ("tape", "directions", "meta", "edge", "impulse", "brain",
                   "forward", "trend_fade", "physics", "score", "score_weak",
                   "lock", "last"),
    "fade_first": ("tape", "directions", "meta", "trend_fade", "impulse",
                   "brain", "forward", "physics", "score", "score_weak",
                   "lock", "last"),
    "lean_up": ("tape", "directions", "meta", "lean", "impulse", "brain",
                "forward", "trend_fade", "physics", "score", "score_weak",
                "lock", "last"),
}
DEFAULT_CHAIN = "rescue_first"

# train-selected per cell (same choice at all three payoffs in the data)
#
# REBUILT 2026-12-04. The table had a defect that made it silently wrong
# rather than merely stale: ("BNB", "tf1") and ("BNB", "tf2") were each
# written TWICE with different values, and a dict literal keeps only the
# LAST — so two of BNB's five lanes were quietly running a chain nobody
# had selected, with no error anywhere.
# It is now exactly ``SYMBOL_ORDER × TF_ORDER`` (5 × 5), no duplicates,
# no chain name that does not exist in CHAIN_ORDERS, and
# ``tests/test_measured_layers.py`` pins that shape — a missing cell is a
# bug, not a preference.
CELL_CHAIN: dict[tuple[str, str], str] = {
    ("BTC", "tf1"): "current", ("BTC", "tf2"): "current",
    ("BTC", "tf3"): "current", ("BTC", "tf4"): "rescue_first",
    ("BTC", "tf5"): "current",
    ("ETH", "tf1"): "rescue_first", ("ETH", "tf2"): "current",
    ("ETH", "tf3"): "rescue_first", ("ETH", "tf4"): "rescue_first",
    ("ETH", "tf5"): "rescue_first",
    ("BNB", "tf1"): "current", ("BNB", "tf2"): "current",
    ("BNB", "tf3"): "current", ("BNB", "tf4"): "current",
    ("BNB", "tf5"): "current",
    ("SOL", "tf1"): "current", ("SOL", "tf2"): "rescue_first",
    ("SOL", "tf3"): "record_first", ("SOL", "tf4"): "rescue_first",
    ("SOL", "tf5"): "rescue_first",
    ("PAXG", "tf1"): "rescue_first", ("PAXG", "tf2"): "current",
    ("PAXG", "tf3"): "record_first", ("PAXG", "tf4"): "record_first",
    ("PAXG", "tf5"): "rescue_first",
}

SOURCE: dict[str, str] = {
    "tape": "tape-coherence",
    "tape-drift-fade": "tape-drift-fade",
    "physics": "physics-consensus",
    "meta": "meta-takeover",
    "directions": "direction-model",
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
#: brain tier: consensus-strength bar
BRAIN_THR = 0.25


def resolve(e: dict) -> tuple[int, str, list]:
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
        elif name == "directions":
            # MEASURED DIRECTION READ (app/direction_model.py, 2026-12-04).
            # A pooled causal read of twelve trailing features, fitted on
            # the first half of 8 months of real tape and judged once on
            # the second half: 52.32 % next-window direction on 678,008
            # held-out decisions, every one of the 20 cells above its own
            # base rate. It sits ABOVE every unmeasured tier and BELOW the
            # clear-tape coherence read, because it is the only general
            # read in the chain with an out-of-sample number attached.
            # Silent unless the artifact is loaded AND the model states a
            # side (it refuses inside a coin-flip band and refuses on an
            # unmeasurable tape); an absent tier is an absent tier.
            if int(e.get("dir_side") or 0) in (1, -1):
                side = int(e["dir_side"])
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
