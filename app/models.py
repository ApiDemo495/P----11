"""Shared data structures for the prediction application."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FormulaContext:
    """Immutable per-(asset, timeframe) snapshot handed to every formula.

    P/V/T are minute-resolution series.  The last element of P is always the
    current live price so formulas observe the freshest sample between GRCs;
    V's last element is the current partial-minute volume.
    """

    symbol: str
    tf: str
    W: int                            # timeframe duration in minutes (spec)
    P: list[float]
    V: list[float]
    T: list[int]                      # minute epoch (UTC seconds) per sample
    hist: Any                         # app.history.HistoryStore
    others: dict[str, tuple[list[int], list[float]]] = field(default_factory=dict)
    # others: aligned minute-epoch -> ffill price series of the other assets (F19)
    intermediates: dict[str, float] = field(default_factory=dict)
    # intermediates: pre-normalization scalars (Gamma, SS, I_div, SA, ...) that
    # the engine records into GRC histories exactly once per cycle.
    O: list[float] = field(default_factory=list)   # minute open  (F22 candles)
    H: list[float] = field(default_factory=list)   # minute high
    L: list[float] = field(default_factory=list)   # minute low
    # recent settled funding rates (8h settlements, newest last). ``None``
    # means "no derivs archive for this symbol" — F41 FND reads this and
    # returns an honest zero rather than inventing carry.
    funding: list[float] | None = None

    def candles(self) -> tuple[list[float], list[float], list[float]]:
        """OHLC-derived O/H/L aligned to P; falls back to close-only candles."""
        n = len(self.P)
        if len(self.O) == n and len(self.H) == n and len(self.L) == n:
            return self.O, self.H, self.L
        o = [self.P[0]] + self.P[:-1]
        h = [max(self.P[i], o[i]) for i in range(n)]
        lo = [min(self.P[i], o[i]) for i in range(n)]
        return o, h, lo

    @property
    def W_eff(self) -> int:
        """Effective window in minutes given available data."""
        return max(0, len(self.P) - 1)

    @property
    def ready(self) -> bool:
        return len(self.P) >= self.W + 1


@dataclass
class TargetState:
    """One sub-target of a prediction cycle (Tp1..Tp4)."""
    k: int                 # 1..4
    minutes: int           # horizon in minutes (5,10,15,22 ...)
    level: float | None    # projected price level (None until calculated)
    status: str            # pending | locked | hit | invalidated
    direction: int = 0     # +1 / -1 at lock time (hit detection uses this)
    locked_at: float | None = None   # epoch seconds
    hit_ts: float | None = None      # epoch seconds of first touch (B-3)
    locked_cci: float | None = None  # signed CCI at lock time (lock strength ref)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "minutes": self.minutes,
            "level": self.level,
            "status": self.status,
            "direction": self.direction,
            "locked_at": self.locked_at,
            "hit_ts": self.hit_ts,
            "locked_cci": self.locked_cci,
        }


@dataclass
class TFCycle:
    """Full state of one timeframe's current prediction cycle."""
    symbol: str
    tf: str
    W: int
    direction: int = 0               # +1 / -1
    direction_source: str = "cci"
    direction_fallback: str = ""     # uninformative side source; never route
    confidence: float = 0.0          # Confidence_final
    cci: float = 0.0                 # signed, double-checked CCI
    drhe: float = 1.0
    issued: bool = False             # side issued (docs11-doublecheck: always)
    #: the honest public verdict written with the sealed lock:
    #: "ISSUE" | "WATCH" | "NO CALL". `issued` stays true by contract, so
    #: the UI must read THIS field for the badge.
    verdict: str = "NO CALL"
    gate_ok: bool = False
    #: why the badge says what it says (floor cleared / how far below it).
    #: Always derived together with gate_ok by engine.public_verdict.
    issue_note: str = ""
    #: the trend-interaction rule's reading + measurement (app/trend_gate.py)
    trend_gate: dict = field(default_factory=dict)
    # The 5-state regime read on THIS asset's tape, and the disagreement
    # record when its impulse state opposes the certified side. Written by
    # EVERY path that writes a card (ANALYSE and each GRC refresh): it used
    # to be set only inside the analyse path, so a GRC-refreshed card drew
    # "▲ BULLISH" beside "📉 impulse bear" with no banner anywhere.
    regime_conflict: dict | None = None
    market_regime: dict | None = None
    #: THE LANE CONTRACT (app/lane_contract.py): this window's measured σ and
    #: the barriers / friction floor / horizon verdict derived from it.
    #: Carried on the card so the hero, the chart and the 2:1 panel quote one
    #: derivation instead of three ("everything is above the surface not in
    #: sync with anything", 2026-11-28).
    lane_contract: dict | None = None
    #: the FLIP this window's side took (app/trend_gate.py): {applied, from,
    #: to, why, trend, trend_bps, min_trend_bps, measured}. Empty when the
    #: engine's own side stood. Published so no card can print a side without
    #: saying it was reversed, and so the measurement travels with the call.
    trend_flip: dict = field(default_factory=dict)
    #: how a TP/SL pair that arrived on the wrong side of this window's entry
    #: was corrected (mirrored about the entry, or re-measured). Empty is the
    #: normal case; a non-empty value means the published pair is a REPAIR,
    #: not a raw measurement, and the UI must be able to say so.
    levels_repaired: str = ""
    restore_note: str = ""
    prediction_lock: dict = field(default_factory=dict)
    tier: str = "watch-only"         # full|half|quarter|watch-only (size hint)
    p_side: float = 0.5              # calibrated P(side) in [0.50, 1)
    # provenance of that probability — the board must be able to show the
    # measured sample size behind a tier instead of a bare label
    calib_n: int = 0
    calib_source: str = ""
    noise_floor_s: float = 0.0
    score_floor_ratio: float = 0.0
    tier_rule: str = ""
    cycle_start: float = 0.0         # epoch seconds
    cycle_end: float = 0.0           # epoch seconds (countdown target)
    #: THE HOLD DEADLINE — when the PREDICTION stops being valid, which is
    #: NOT this window's end: the user's rule (2026-12-04) lets a call run
    #: 3x/4x/8x its lane, held under an 8-hour cap, because a 2:1 pair
    #: over one window resolves ~5 % of the time on real tape and times
    #: out ~70 %. Written by the GRC so the card counts down to the real
    #: deadline instead of 0:00 while the call is still alive.
    #: {"until": epoch, "cap_minutes": 160.0, "rule": "4x 40m lane", ...}
    trade_deadline: dict = field(default_factory=dict)
    targets: list[TargetState] = field(default_factory=list)
    active_k: int | None = None      # sub-target currently being tracked (1..3)
    tp: float | None = None
    sl: float | None = None
    sl_dist: float | None = None     # stored so the SAFE event can tighten by 15%
    tp_dist: float | None = None
    ratio: float | None = None       # 1.0 / 1.5 / 3.0
    sl_tighten: float = 1.0
    safe_events: int = 0
    sl_observed: bool = False        # unissued cycle: SL crossed (one-shot event)
    risk: dict = field(default_factory=dict)   # measured-moves TP/SL block (frozen)
    # One lock-bound TP/SL contract is shared by display, grading and execution.
    cycle_id: str | None = None
    lock_id: str | None = None
    level_revision: int = 0
    contract_lock: dict = field(default_factory=dict)
    level_contract: dict = field(default_factory=dict)
    # ONE authoritative object for this window (app/contracts.py): entry,
    # TF-horizon TP, TP1..TP3 rungs, SL, ATR, both confidences, digest.
    # Every panel reads this; nobody recomputes a level.
    canonical: dict = field(default_factory=dict)
    execution_eligible: bool = False
    contract_tp_hit: bool = False
    strength: float = 0.0            # voter-agreement purity [0,1]
    winrate: float | None = None     # measured hit-rate in this conf bucket
    winrate_n: int = 0
    pending_reset: bool = False      # CLOSE POSITION -> fresh cycle at next GRC
    close_alert: bool = False        # one-shot UI flag
    safe_alert: bool = False         # one-shot UI flag
    warning: bool = False            # initial-analysis 4-minute expiry warning
    refreshed_at: float = 0.0        # last time prediction values changed
    qdpc_tau: float | None = None    # P21 confidence-decoherence timescale
    events: list[dict[str, Any]] = field(default_factory=list)

    def target(self, k: int) -> TargetState:
        return self.targets[k - 1]

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        # P21: effective confidence ages as the prediction window progresses
        eff = self.confidence
        if self.qdpc_tau and now:
            age = max(0.0, now - self.cycle_start)
            eff = self.confidence * math.exp(-age / max(self.qdpc_tau, 1e-9))
        return {
            "tier": self.tier,
            "p_side": self.p_side,
            "calib_n": self.calib_n,
            "calib_source": self.calib_source,
            "noise_floor_s": self.noise_floor_s,
            "score_floor_ratio": self.score_floor_ratio,
            "tier_rule": self.tier_rule,
            "symbol": self.symbol,
            "tf": self.tf,
            "W": self.W,
            "direction": self.direction,
            "direction_source": self.direction_source,
            "direction_fallback": self.direction_fallback,
            "confidence": round(self.confidence, 4),
            "confidence_effective": round(eff, 4),
            "cci": round(self.cci, 4),
            "strength": round(self.strength, 4),
            "winrate": self.winrate,
            "winrate_n": self.winrate_n,
            "drhe": round(self.drhe, 4),
            "issued": self.issued,
            "verdict": self.verdict,
            "gate_ok": self.gate_ok,
            "issue_note": self.issue_note,
            "trend_gate": self.trend_gate,
            "regime_conflict": self.regime_conflict,
            "market_regime": self.market_regime,
            "flat_market_warning": bool(
                (self.market_regime or {}).get("state") == "MEAN_REVERTING_RANGE"),
            # the lane's own σ + the barriers derived from it, ON the card
            "lane_contract": self.lane_contract,
            "window_sigma_bps": (self.lane_contract
                                 or {}).get("window_sigma_bps"),
            "window_sigma_source": (self.lane_contract
                                    or {}).get("window_sigma_source"),
            "vol_barriers": (self.lane_contract or {}).get("vol_barriers"),
            "horizon": (self.lane_contract or {}).get("horizon"),
            "micro": (self.lane_contract or {}).get("micro"),
            "trend_flip": self.trend_flip,
            "levels_repaired": self.levels_repaired,
            "restore_note": self.restore_note,
            "prediction_lock": self.prediction_lock,
            "cycle_start": self.cycle_start,
            "cycle_end": self.cycle_end,
            # THE HOLD DEADLINE (2026-12-04). `cycle_end` is the WINDOW's
            # end; the prediction may run past it to its lane's hold cap
            # (3x/4x/8x rule, 8 h absolute — app/liquidity.py), and the
            # card must show THAT deadline or a still-valid call counts
            # down to 0:00 and looks like a "60-minute prediction".
            "hold_cap_minutes": (self.trade_deadline or {}).get(
                "cap_minutes") if isinstance(self.trade_deadline, dict) else None,
            "trade_deadline": self.trade_deadline,
            "countdown_s": max(0, int(self.cycle_end - now)) if now else 0,
            "hold_remaining_s": (
                max(0, int(float((self.trade_deadline or {}).get("until")
                                 or self.cycle_end) - now)) if now else 0),
            "targets": [t.to_dict() for t in self.targets],
            "active_k": self.active_k,
            "tp": self.tp,
            "sl": self.sl,
            "risk": self.risk,
            "cycle_id": self.cycle_id,
            "lock_id": self.lock_id,
            "level_revision": self.level_revision,
            "level_contract": self.level_contract,
            "contract_id": (self.level_contract or {}).get("id"),
            # canonical window contract (app/contracts.py) — single source
            # of truth for entry / TP1..TP3 / TF-TP / SL / confidence
            "canonical": self.canonical,
            "canonical_id": (self.canonical or {}).get("id"),
            "execution_eligible": self.execution_eligible,
            "contract_tp_hit": self.contract_tp_hit,
            "sl_observed": self.sl_observed,
            # the LOCKED entry every level is anchored to (app/levels.py)
            "entry": (self.level_contract or {}).get("entry") or (self.risk or {}).get("entry"),
            "levels_ok": None,   # filled by the snapshot levels gate
            # PROV now means only: the frozen block itself is the
            # small-sample ATR fallback — never "seeded from spot"
            "sl_provisional": bool((self.risk or {}).get("provisional")),
            "ratio": self.ratio,
            "safe_events": self.safe_events,
            "pending_reset": self.pending_reset,
            "close_alert": self.close_alert,
            "safe_alert": self.safe_alert,
            "warning": self.warning,
            "refreshed_at": self.refreshed_at,
        }
