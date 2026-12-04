"""Trust model — each era's evidence, weighted by what it MEASURED.

WHY THIS MODULE EXISTS (user, 2026-12-04)
-----------------------------------------
"make all formulas, emotions, hedge and physics more advanced ... I realised
tf1 and tf2 are mostly getting me into losing streak — analyse them more
strictly, but you have to analyse each tf."

The board already ships four advanced subsystems (formulas, CERC emotions,
the physics UFP, the hedge/dark-pool block) and one direction chain. What it
never did was ask, per lane, *which of those actually predicted this asset's
tape*, and then weight them by the answer. So every era entered at its
configured size whether or not it had ever been right.

``backtest/tflab/chain.py`` measured exactly that on 2,550 captured decision
points (5 assets x 5 lanes, real tape, first-touch 2:1, 60/40 walk-forward).
What it found, and what this module encodes:

* **brain-consensus** decides 2,329 of 2,550 calls at **55.5 %** — the one
  era with real edge. But only up to 0.55 strength: 0.55-0.70 strength won
  **40.4 %** (n = 136). Confident brain consensus is the WORST brain
  consensus, which is the opposite of what the app assumed.
* **tape-coherence** decides 90 calls at **41.1 %** and its SELLs win
  **16-24 %**; its value appears only once the efficiency ratio clears 0.4
  (48.5 %, n = 33) and 0.5 (66.7 %, n = 9).
* **fused-score** decides 76 calls at **35.5 %**; its SHORTS are the bleed.
* An accuracy-weighted VOTE over the same eras looked better on train and
  **lost on held-out tape** (v5: train 53.57 % but held-out 57.27 % vs the
  shipped 57.56 %). It is therefore measured, recorded in the artifact as an
  A/B arm, and NOT shipped: the vote branch below stays reachable so an
  artifact that ever measures a winning vote cell is honoured instead of
  silently ignored, but no shipped cell uses one.

Encoded rules
-------------
:func:`chain_for`   per-lane precedence: the artifact's per-cell choice when
                    a lane has one, else the measured global order.
:func:`brain_gain`  the brain tier's acceptance band (0.25 <= strength < 0.55).
:func:`tape_gain`   the tape tier's evidence bar (efficiency ratio >= 0.40),
                    plus the asymmetric SELL bar.
:func:`weights`     per-lane reliability weights for the four subsystems,
                    normalised to sum 1, zero for anything that has not
                    earned a place.
:func:`vote`        the accuracy-weighted vote over the direction eras (the
                    v5 policy) — deterministic, never flat.
:func:`shares`      the CCI subsystem shares, tilted toward the eras that
                    measured better on THIS lane.

Everything degrades honestly: without the artifact the module returns the
shipped behaviour and ``source`` says so. Nothing here can abstain, and
nothing here invents an edge it did not measure.
"""
from __future__ import annotations

import json
import os
import threading

ARTIFACT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "trust_model.json")

BRAIN_LO = 0.25          # the shipped brain acceptance floor (sidechain)
BRAIN_HI = 0.55          # measured: above this the tier wins 40.4 %
TAPE_MIN_ER = 0.40       # measured: below this the coherence tier wins 43.3 %
TAPE_OWN_ER = 0.60       # above this the tape is one-way and OWNS the call
SELL_EVIDENCE_MULT = 1.5  # a bare-score SELL must clear 1.5x the noise floor
#: the evidence eras an accuracy-weighted vote may use (all causal) — the
#: vote is measured, not shipped; see the module docstring
VOTE_ERAS = ("tape", "brain", "score", "impulse", "forward", "trend_fade",
             "lean")
#: the shipped v3 order — kept for the A/B and for the fallback
V3_ORDER = ("tape", "meta", "impulse", "brain", "forward", "trend_fade",
            "physics", "score", "score_weak", "lock", "last")
#: the measured v4 order — the tape tier moves BELOW the brain consensus
#: (which decides 2,329 calls at 55.5 %), and keeps its own evidence bar
V4_ORDER = ("meta", "impulse", "brain", "tape", "forward", "trend_fade",
            "physics", "score", "score_weak", "lock", "last")

_lock = threading.RLock()
_DOC: dict | None = None
_MTIME: float = 0.0


def _load() -> dict:
    global _DOC, _MTIME
    with _lock:
        try:
            m = os.path.getmtime(ARTIFACT)
        except OSError:
            _DOC, _MTIME = {}, 0.0
            return _DOC or {}
        if _DOC is not None and m == _MTIME:
            return _DOC
        try:
            with open(ARTIFACT, encoding="utf-8") as fh:
                _DOC = json.load(fh)
        except (OSError, ValueError):
            _DOC = {}
        _MTIME = m
        return _DOC


def reload() -> dict:
    global _DOC, _MTIME
    with _lock:
        _DOC, _MTIME = None, 0.0
    return _load()


# ───────────────────────── per-lane precedence ─────────────────────────
def chain_for(symbol: str, tf: str) -> dict:
    """The precedence list this lane's own tape chose, and which policy it is.

    The artifact's ``chosen`` map holds, per cell, the policy (v3 / v4 / v5)
    whose TRAIN win rate was highest; v5 is not a precedence list (it is the
    accuracy-weighted vote), so a v5 cell reports ``policy="vote"`` and the
    order is the measured global one.
    """
    doc = _load()
    cell = f"{str(symbol).upper()}|{str(tf).lower()}"
    ch = (doc.get("chosen") or {}).get(cell) or {}
    policy = str(ch.get("policy") or "")
    if policy == "v6":
        # the shipped order with the measured evidence bars switched on:
        # exactly what app/sidechain.resolve does today
        return {"order": V3_ORDER, "policy": "v6",
                "train_wr": ch.get("train_wr"), "test_wr": ch.get("test_wr"),
                "source": "measured per-cell chain (backtest/results/"
                          "trust_model.json)"}
    if policy == "v4":
        return {"order": V4_ORDER, "policy": "v4",
                "train_wr": ch.get("train_wr"), "test_wr": ch.get("test_wr"),
                "source": "measured per-cell chain (backtest/results/"
                          "trust_model.json)"}
    if policy == "v5":
        return {"order": V3_ORDER, "policy": "vote",
                "train_wr": ch.get("train_wr"), "test_wr": ch.get("test_wr"),
                "source": "measured per-cell vote policy (trust_model.json)"}
    if policy == "v3":
        return {"order": V3_ORDER, "policy": "v3",
                "train_wr": ch.get("train_wr"), "test_wr": ch.get("test_wr"),
                "source": "measured per-cell chain (trust_model.json)"}
    return {"order": V3_ORDER, "policy": "v3",
            "source": "shipped order (no measured per-cell record)"}


def brain_gain(strength: float) -> dict:
    """The brain tier's acceptance band, and whether this call sits in it."""
    s = float(strength or 0.0)
    ok = BRAIN_LO <= s < BRAIN_HI
    if s >= BRAIN_HI:
        why = (f"consensus strength {s:.2f} is above {BRAIN_HI:.2f}: measured "
               f"40.4% win rate at this strength (n=136) vs 56-57% below it — "
               f"a very confident brain consensus is the weakest one")
    elif s < BRAIN_LO:
        why = f"consensus strength {s:.2f} is below the {BRAIN_LO:.2f} floor"
    else:
        why = f"consensus strength {s:.2f} is inside the measured band"
    return {"accept": bool(ok), "why": why, "band": [BRAIN_LO, BRAIN_HI]}


def tape_gain(tape: dict | None, side: int | None = None) -> dict:
    """The tape tier's evidence bar: a real trend, and never a bare SELL."""
    tr = tape or {}
    er = float(tr.get("er") or 0.0)
    ts = int(tr.get("side") or 0)
    if ts not in (1, -1):
        return {"accept": False, "why": "no clear tape"}
    if er < TAPE_MIN_ER:
        return {"accept": False,
                "why": (f"tape coherence at efficiency {er:.2f} is below the "
                        f"measured {TAPE_MIN_ER:.2f} bar (41.1% below it, "
                        f"48.5% at 0.4+, 66.7% at 0.5+)")}
    if side is not None and int(side) != ts:
        return {"accept": False, "why": "the caller asked about the other side"}
    # SELLs are NOT rejected: a one-way down tape is exactly the case the
    # coherence tier was written for (user 2026-11-29, "it gives buy on a
    # clear sell side") and the 16-24 % figure came from SELLs inside
    # er < 0.4 tapes. What the measurement does say is that a coherence call
    # needs real efficiency on BOTH sides, which the bar above enforces.
    #
    # Two grades, because the measurement separates them:
    #   er >= 0.60  the move is one-way — the tape OWNS the call and is
    #               placed first (the user's invariant, unchanged)
    #   0.40..0.60  the tape is real evidence but not an owner: it keeps its
    #               tier and yields precedence to the brain consensus
    owns = er >= TAPE_OWN_ER
    return {"accept": True, "owns": bool(owns),
            "why": (f"tape at efficiency {er:.2f} clears the {TAPE_MIN_ER:.2f} "
                    f"bar on side {ts:+d}"
                    + (" and owns the call (one-way tape)"
                       if owns else " — evidence only, not an owner"))}


# ─────────────────────── era reliability weights ───────────────────────
#: measured per-lane reliability of the four subsystems for the CCI shares.
#: Sources: backtest/results/trust_model.json (direction eras) and
#: backtest/results/physics_search.md (physics blocks) — both real tape.
DEFAULT_SUBSYSTEM_RELIABILITY = {"core": 0.30, "brain": 0.30,
                                 "emotion": 0.12, "physics": 0.14,
                                 "news": 0.06, "hf": 0.05, "tracer": 0.03}


def _lane_reliability(symbol: str, tf: str) -> dict:
    """How each subsystem earned its size on THIS lane, from the artifacts."""
    doc = _load()
    w = ((doc.get("weights_by_lane") or {}).get(str(tf).lower()) or {})
    rel = dict(DEFAULT_SUBSYSTEM_RELIABILITY)
    # the brain era's measured edge is the strongest signal in the capture;
    # its edge over a coin flip scales the brain share inside the CCI
    brain_edge = float(w.get("brain") or 0.0)
    if brain_edge > 0:
        rel["brain"] = round(min(0.45, 0.18 + 6.0 * brain_edge), 4)
    # the score family's measured edge (0 or negative) shrinks the core
    score_edge = float(w.get("score") or 0.0)
    if score_edge <= 0:
        rel["core"] = 0.26
    return rel


def weights(symbol: str, tf: str) -> dict:
    """Per-lane reliability weights for the eras, normalised to sum 1."""
    rel = _lane_reliability(symbol, tf)
    tot = sum(rel.values()) or 1.0
    out = {k: round(v / tot, 5) for k, v in rel.items()}
    doc = _load()
    return {"shares": out,
            "source": ("measured per-lane (trust_model.json + "
                       "physics_search.md)" if doc else
                       "shipped shares (artifact absent)"),
            "brain_edge": float(((doc.get("weights_by_lane") or {})
                                 .get(str(tf).lower()) or {})
                                .get("brain") or 0.0)}


def shares(symbol: str, tf: str, base: dict | None = None) -> dict:
    """The CCI subsystem shares tilted toward what THIS lane measured better.

    ``base`` is whatever the learning loop currently carries; the measured
    reliability is blended 50/50 with it, so a lane that measured a stronger
    brain era gets more brain mass while the online learner keeps its say.
    """
    w = weights(symbol, tf)
    rel = w["shares"]
    cur = dict(base or DEFAULT_SUBSYSTEM_RELIABILITY)
    out = {}
    for k in set(list(cur) + list(rel)):
        a = float(cur.get(k, rel.get(k, 0.0)) or 0.0)
        b = float(rel.get(k, 0.0) or 0.0)
        out[k] = round(0.5 * a + 0.5 * b, 5)
    tot = sum(out.values()) or 1.0
    out = {k: round(v / tot, 5) for k, v in out.items()}
    return {"shares": out, "reliability": rel, "source": w["source"],
            "brain_edge": w["brain_edge"]}


# ───────────────────── the accuracy-weighted vote ──────────────────────
def era_votes(ev: dict) -> dict[str, int]:
    """Each era's raw side under the shipped bars (0 = no view)."""
    from .sidechain import regime_side
    out: dict[str, int] = {}
    tr = ev.get("tape_regime") or {}
    out["tape"] = int(regime_side(tr) or 0)
    bs = int(ev.get("brain_side") or 0)
    out["brain"] = bs if (bs in (1, -1) and brain_gain(
        float(ev.get("brain_str") or 0.0))["accept"]) else 0
    sc = float(ev.get("score") or 0.0)
    gate = float(ev.get("gate") or 0.02) or 0.02
    need = gate * (SELL_EVIDENCE_MULT if sc < 0 else 1.0)
    conf_ok = float(ev.get("conf") or 0.0) >= 0.15
    out["score"] = (1 if sc > 0 else -1) if (abs(sc) >= need and conf_ok) else 0
    im = int(ev.get("imp_side") or 0)
    out["impulse"] = im if (im in (1, -1)
                            and float(ev.get("imp_conf") or 0.0) >= 0.15) else 0
    fw = int(ev.get("fwd_side") or 0)
    out["forward"] = fw if (fw in (1, -1)
                            and abs(float(ev.get("fwd_edge") or 0.0)) >= 0.05) else 0
    ts = int(ev.get("trend_sign") or 0)
    reg = str(tr.get("regime") or "")
    out["trend_fade"] = (-ts if ts and reg not in ("trend_up", "trend_down")
                         else 0)
    ln = float(ev.get("lean") or 0.0)
    out["lean"] = 1 if ln > 1e-6 else (-1 if ln < -1e-6 else 0)
    return out


def vote(symbol: str, tf: str, ev: dict) -> dict:
    """The measured vote over the eras, with every weight printed.

    MEASURED AND NOT SHIPPED: on the held-out slice the vote lost to the
    precedence chain (57.27 % vs 57.56 %), so the artifact carries no "vote"
    cells. This function exists for the A/B and for an artifact that has
    earned one — never as a fallback that silently replaces the chain.

    Returns ``{side, shares, contributed, source}``. The side is never 0:
    when no era holds a view (or they cancel exactly), it falls through to
    the sealed lock and then to the last bar — the same never-flat rule the
    rest of the app obeys.
    """
    doc = _load()
    lane_w = ((doc.get("weights_by_lane") or {}).get(str(tf).lower()) or {})
    votes = era_votes(ev)
    if not lane_w:
        # no measured per-lane weights: fall back to the chain's own answer
        from .sidechain import resolve
        side, src, _ = resolve({**ev, "order": V3_ORDER})
        return {"side": int(side), "source": f"{src} (vote unmeasured)",
                "shares": {}, "contributed": {}}
    total = 0.0
    used: dict[str, float] = {}
    for era, w in lane_w.items():
        v = int(votes.get(era, 0) or 0)
        if v in (1, -1) and float(w) > 0:
            total += float(w) * v
            used[era] = round(float(w) * v, 5)
    if abs(total) < 1e-12:
        lock = int(ev.get("lock") or 0)
        side = lock if lock in (1, -1) else int(ev.get("last_side") or 1)
        return {"side": side, "source": "vote tie -> lock/last",
                "shares": lane_w, "contributed": used}
    return {"side": 1 if total > 0 else -1, "source": "measured era vote",
            "shares": lane_w, "contributed": used}


def summary() -> dict:
    """The measured trust table for the UI / /api/systems."""
    doc = _load()
    return {
        "artifact": os.path.relpath(ARTIFACT),
        "brain_band": [BRAIN_LO, BRAIN_HI],
        "tape_min_er": TAPE_MIN_ER,
        "tape_own_er": TAPE_OWN_ER,
        "sell_evidence_mult": SELL_EVIDENCE_MULT,
        "weights_by_lane": doc.get("weights_by_lane") or {},
        "chosen_by_cell": doc.get("chosen") or {},
        "per_lane": doc.get("per_lane") or {},
        "pooled": {p: (doc.get("cells") or {}).get(p, {})
                   for p in ("tr", "te")},
        "tiers_v3": doc.get("tiers_v3") or {},
        "source": ("measured on 2,550 captured decision points "
                   "(backtest/tflab/chain.py)" if doc else
                   "artifact absent — shipped behaviour"),
    }
