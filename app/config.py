"""Global configuration. Every constant mirrors the specification exactly."""
from __future__ import annotations

import os
from typing import TypedDict


class TimeframeSpec(TypedDict):
    minutes: int
    targets: list[int]
    hard_expiry: bool
    max_duration_mult: float
    max_duration_min: int

# ---------------------------------------------------------------------------
# Master clock — World Clock Alignment System
# ---------------------------------------------------------------------------
GRC_INTERVAL_SECONDS = 4 * 60          # 4-minute intervals -> 15 GRCs per hour
GRC_PER_HOUR = 15
INITIAL_ANALYSIS_MAX_SECONDS = 4 * 60  # Initial Analysis Phase cap: 4 minutes

# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------
# PAXG is restored at the user's request. Historical rows remain historical;
# historical results are reused only for lanes whose duration exactly
# matches the source walk (currently tf4 = 360m / 6h); no neighboring rate is carried
# across. SOL remains available as a separate
# asset with unmeasured status where its own data is absent.
SYMBOLS: dict[str, str] = {
    "BTC": "BTCUSDT",
    "SOL": "SOLUSDT",
    "ETH": "ETHUSDT",
    "BNB": "BNBUSDT",
    "PAXG": "PAXGUSDT",
}
SYMBOL_ORDER: list[str] = ["BTC", "PAXG", "ETH", "BNB", "SOL"]

# ---------------------------------------------------------------------------
# Prediction timeframes and sub-targets
# ---------------------------------------------------------------------------
# Strictly ascending target durations AND maximum trade lifetimes:
#   tf1 ( 60m /  1h) : max 3.0x =  180m ( 3h)
#   tf2 (130m)       : max 3.0x =  390m ( 6h 30m)
#   tf3 (247m)       : max 2.5x =  618m (10h 18m)
#   tf4 (360m /  6h) : max 2.0x =  720m (12h)
#   tf5 (720m / 12h) : max 2.0x = 1440m (24h)
# Unresolved trades are closed at max_duration_min (`TF_EXPIRY`). 40m lane removed.
TIMEFRAMES: dict[str, TimeframeSpec] = {
    "tf1": {"minutes": 60,  "targets": [15, 30, 45, 60],     "hard_expiry": True, "max_duration_mult": 3.0, "max_duration_min": 180},
    "tf2": {"minutes": 130, "targets": [30, 60, 90, 130],    "hard_expiry": True, "max_duration_mult": 3.0, "max_duration_min": 390},
    "tf3": {"minutes": 247, "targets": [60, 120, 180, 247],  "hard_expiry": True, "max_duration_mult": 2.5, "max_duration_min": 618},
    "tf4": {"minutes": 360, "targets": [90, 180, 270, 360],  "hard_expiry": True, "max_duration_mult": 2.0, "max_duration_min": 720},
    "tf5": {"minutes": 720, "targets": [180, 360, 540, 720], "hard_expiry": True, "max_duration_mult": 2.0, "max_duration_min": 1440},
}
TF_ORDER: list[str] = list(TIMEFRAMES)
TF_HARD_EXPIRY: bool = True
TF_MAX_DURATION_MULT: dict[str, float] = {k: float(v["max_duration_mult"]) for k, v in TIMEFRAMES.items()}
TF_MAX_DURATION_MIN: dict[str, int] = {k: int(v["max_duration_min"]) for k, v in TIMEFRAMES.items()}
INTRADAY_MIN_TRADES_PER_DAY: int = 2
INTRADAY_MAX_TRADES_PER_DAY: int = 4
#: Twelve-hour lane (longest ascending window, max 24h); canonical 2:1 lane.
TWO_TO_ONE_LANE = "tf5"
TWO_TO_ONE_STOP_PCT = 0.014

# Lock strengths (Composite Confidence Index shift required to adjust a locked sub-target)
LOCK_SHIFT_ADJUST: dict[str, float | None] = {
    "tp1": 0.0,
    "tp2": 0.3,
    "tp3": 0.5,
    "tp4": None,
}
EXTREME_OVERRIDE_CCI = 0.25
EXTREME_OVERRIDE_NEWS = 0.8

# ---------------------------------------------------------------------------
# Composite Confidence Index (Formula 21)
# ---------------------------------------------------------------------------
N_FORMULAS = 44                   # Full F01..F44 formula modules in app/formulas/
# Formulas entering the CCI weighted sum:
#   F1..F19 + F22..F27 + F31..F44 = 39 core signal formulas.
#   F20 (DRHE) is EXCLUDED from the sum: multiplier only.
#   F21 (CCI) is the aggregator itself; F28..F30 are risk/level/validator.
N_FORMULAS_ACTIVE = 39
LEARNING_RATE_ETA = 0.02
WEIGHT_MIN = 0.005
WEIGHT_MAX = 0.15
CONFIDENCE_FLOOR = 0.35           # below -> NO TRADE
# §18.2.5: one shared evidence floor. Asset-specific adjustments remain
# neutral until measured outcomes support them.
ISSUE_BAR = 1.10


def asset_issue_floor(symbol: str) -> float:
    """Return the shared measured-evidence floor (§18.2.5).

    Asset-specific threshold multipliers remain neutral until outcome data
    justifies them; volatility factors are applied separately and measured
    live from each asset's tape. Pure function — the engine only displays it.
    """
    return round(CONFIDENCE_FLOOR * float(ISSUE_BAR), 4)
# Analysis recheck: the weighted opinion score a call must clear. Opinion
# checks are weighted (consensus .30, ratio .20, confidence .30,
# expectancy .15, lock agreement .05); data correctness is hard and
# separate. 1.0 would demand a unanimous market, which never happens.
# ── IMPULSE RESCUE (2026-11-29, user: "make formulas more strong so they
# know the direction rather than contradictions") ──────────────────────────
# A weak fused call (confidence below IMPULSE_RESCUE_CONF) that CONTRADICTS
# a measured impulse regime state (classifier confidence at or above
# IMPULSE_RESCUE_MIN_CONF) adopts the impulse side: the stronger measured
# evidence takes the direction instead of publishing two panels that fight.
IMPULSE_RESCUE_MIN_CONF = 0.15
IMPULSE_RESCUE_CONF = 0.10
RECHECK_PASS_SCORE = 0.55
# conviction must be at least this fraction of the floor to be called at all
# (0.6 = "within 40 % of the floor counts, half of it does not")
RECHECK_CONF_REACH = 0.60

# Per-asset descriptions are metadata only. Until enough measured outcomes
# justify a different threshold or level scale, all hard-coded multipliers
# stay neutral. The live, bounded asset factors are computed from realized
# volatility in app/asset_behavior.py and disclose their sample coverage.
ASSET_PROFILES = {
    "BTC": {"nature": "btc_factor — BTC tape: live realized-volatility factor + measured nature factor"},
    "ETH": {"nature": "eth_factor — ETH tape: live realized-volatility factor + measured nature factor"},
    "PAXG": {"nature": "paxg_factor — PAXG tape: live realized-volatility factor + measured nature factor"},
    "BNB": {"nature": "bnb_factor — BNB tape: live realized-volatility factor + measured nature factor"},
    "SOL": {"nature": "sol_factor — SOL tape: live realized-volatility factor + measured nature factor"},
}


def asset_profile(symbol: str) -> dict[str, str]:
    return ASSET_PROFILES.get(symbol, ASSET_PROFILES["BTC"])


#: ASSET TRIGGERS panel universe (2026-11-29; revised same day: "you didn't
#: needed to remove paxg that was my mistake"). The sleeve-edge coverage
#: panel shows the assets the user tracks: ADA / BASKET / XRP / GOLD cards
#: are removed; PAXG is RESTORED (its removal was a prompt mistake); SOL is
#: fixed, not removed: a closed-by-the-gate asset still carries a live
#: trigger reading, so the card says what the trigger does NOW instead of a
#: bare "rejected".
TRIGGER_PANEL_ASSETS: tuple[str, ...] = ("BTC", "ETH", "BNB", "SOL", "PAXG")
DOUBLE_CHECK_RATIO = 0.6
DOUBLE_CHECK_PENALTY = 0.5

# ---------------------------------------------------------------------------
# Section 10 — auto-learning timescales
# ---------------------------------------------------------------------------
ETA_MICRO = 0.02                  # core formula weights (every GRC)
ETA_BRAIN = 0.01                  # per-brain influence weights (every GRC)
ETA_EMOTION = 0.015               # CERC member weights — FLOOR rate (every GRC)
ETA_PHYSICS = 0.015               # physics alpha weights — FLOOR rate (every GRC)
# Cold-start rates: keep modest so young learners do not whipsaw on noise.
ETA_EMOTION_COLD = 0.02
ETA_PHYSICS_COLD = 0.02
COLD_HALFLIFE = 150               # half-life in GRC updates for the cold rate
ACC_SMOOTH = 0.90                 # EWMA for per-channel predictive accuracy
BRAIN_W_MIN, BRAIN_W_MAX = 0.1, 0.4           # per-brain influence clamp
# Wide clamps: informative channels MUST be able to dominate. The old
# [0.01, 0.12] band made uniformity a fixed point — a perfect channel
# could never rise above ~2.5x a useless one.
EMOTION_W_MIN, EMOTION_W_MAX = 0.005, 0.30    # CERC member clamp
PHYSICS_W_MIN, PHYSICS_W_MAX = 0.005, 0.30    # physics alpha clamp
MACRO_PERIOD_GRC = 15             # every 60 minutes
MACRO_ACC_WINDOW = 15             # rolling accuracy window (GRCs)
MACRO_PROBATION = 0.4             # below -> halve weight + flag
MACRO_BONUS = 0.7                 # above -> +20% weight
MACRO_CORR_REDUNDANCY = 0.85      # pairwise correlation above -> cut 30%
MACRO_CUT = 0.30
DEEP_PERIOD_MINUTES = 360         # one full six-hour TF4 cycle
DEEP_DIAGNOSTIC_HR = 0.5          # HR below -> diagnostic mode
DEEP_WRONG_CUT = 0.40             # top-3 wrong formulas: -40%
DEEP_RIGHT_BOOST = 0.50           # rescued formulas: +50%
ACCURACY_TARGET = 0.56
HIGH_ALERT_LOW = 0.45             # rolling-100 accuracy below -> double rates
HIGH_ALERT_HIGH = 0.58            # above -> return to normal rates
HIGH_ALERT_PROBATION = 0.5        # probation threshold while in high-alert
ACCURACY_ROLLING = 100            # per-timeframe rolling window

# Section 14 Level 1 — subsystem weightages of the CCI
# Lean Quant default: unproven auxiliary subsystems (brain/emotion/physics/
# news/hf/tracer) carry 0.0 live directional weight until they prove
# purged out-of-fold net-of-fee lift. Core owns 1.0 of the live vote.
SUBSYSTEM_SHARES_INIT: dict[str, float] = {
    "core": 1.0, "brain": 0.0, "emotion": 0.0,
    "physics": 0.0, "news": 0.0, "hf": 0.0,
    "tracer": 0.0,
}
SUBSYSTEM_BEARINGS: dict[str, tuple[float, float]] = {
    "core": (0.05, 1.00), "brain": (0.0, 0.25), "emotion": (0.0, 0.25),
    "physics": (0.0, 0.25), "news": (0.0, 0.15), "hf": (0.0, 0.12),
    "tracer": (0.0, 0.15),
}
SUBSYSTEM_STEP = 0.02             # Level-1 adjustment step (Section 14)

# Section 11 — agent integration
AGENT_GEMINI_WEIGHT = 0.10
AGENT_LOCAL_WEIGHT = 0.08
AGENT_COMBINED_WEIGHT = 0.12
AGENT_FREE_RPH = 15               # free-tier requests per hour (1 / GRC)
AGENT_PAID_PER_GRC = 4            # per-asset calls when paid tier detected
AGENT_FALLBACK_GRCS = 3           # reuse last signal for 3 failed GRCs
AGENT_EPS = 1e-6

# Section 13 — history retention
HISTORY_DIR = "data/history"
HISTORY_RETENTION_DAYS = 90
LEARN_STATE_FILE = "data/auto_learning_state.json"

# ---------------------------------------------------------------------------
# Bgn synchronization
# ---------------------------------------------------------------------------
BGN_BETA = 1.2
BGN_RPIC_HISTORY = 50             # coherence over last 50 GRC cycles
BGN_MIN_COHERENCE_POINTS = 10     # below this, coherence is unmeasured (matches bgn.py)

# ---------------------------------------------------------------------------
# Formula history windows (number of GRC cycles)
# ---------------------------------------------------------------------------
HIST_GAMMA_MAX = 500              # Gamma_max over last 500 GRC cycles (F1)
HIST_IRECENT_MAX = 200            # max inversions over last 200 GRCs (F2)
HIST_SS = 100                     # self-similarity baseline (F6)
HIST_CWP = 200                    # sigma_CWP (F7)
HIST_TAU = 300                    # tau_half baseline (F9)
HIST_IDIV = 300                   # I_div_max (F10)
HIST_SA = 300                     # SA_max (F16)
HIST_STD_R = 200                  # volatility baseline (F20)
HIST_REGIME = 500                 # regime classification history (F20)
HIST_REGIME_DURATIONS = 500       # completed durations per regime type (F20)
HIST_CCMDR_STREAKS = 200          # completed (length, lambda) streaks (F18)
HIST_CCMDR_WINDOW = 50            # last 50 streaks similar in length feed lambda_critical (F18)

# ---------------------------------------------------------------------------
# Risk system (spec Section 1 — exact mapping; implementation seam for F28/F29 part 2)
# ---------------------------------------------------------------------------
RATIO_3_TO_1 = 3.0
RATIO_3_TO_2 = 1.5
RATIO_1_TO_1 = 1.0
SL_TIGHTEN_FACTOR = 0.15          # SL tightened by 15% after SAFE event
SL_CONFIDENCE_PENALTY = 0.15      # confidence reduced by 0.15 after SAFE event

# ---------------------------------------------------------------------------
# Provisional projection / level constants (replaced by exact F28/F29 in part 2)
# ---------------------------------------------------------------------------
TARGET_SCALE = 0.5                # provisional sub-target projection scale
LEVEL_BASE_SCALE = 0.25           # provisional TP/SL base distance scale (F29 seam)

# ---------------------------------------------------------------------------
# Data feed
# ---------------------------------------------------------------------------
BINANCE_REST = "https://api.binance.com"
BINANCE_WS = "wss://stream.binance.com:9443/stream"
# 1m klines at startup = 7 days of tape. This covers the active 360-minute
# maximum window plus warmup context, and the longer research scorecards.
# 10_080 bars = 7 days is fetched in 11 paginated REST calls per symbol.
# Startup REST backfill kept lean (deep history hydrates from lake.db).
BACKFILL_BARS = 4_320             # 3 full days of 1m bars (>10 TF5 360m windows)
# (Part-5 backfill mandate: 90–180 d × 5 assets so tf1–tf5 each reach
#  n ≥ 40 graded warm windows — 7 days capped every cell at n≈14.)
# The warmup gate clears the longest configured lane, whichever key that is.
MIN_BARS_FULL_WINDOW = max(m["minutes"] for m in TIMEFRAMES.values()) + 1
MIN_BARS_COMPUTE = 30             # below this a formula pass returns zeros
#: FEED_MODE: "auto" (THE DEFAULT) = live multi-source exchange feed
#: first — Binance REST + @kline WS with data-stream.binance.vision
#: mirror rotation — with AUTOMATIC failover to the deterministic
#: simulator only while the exchange is unreachable (probed every 30 s,
#: adopted back the instant it answers). "binance" refuses sim outright;
#: "sim" forces the tape. The UI header pill reads feed.stats() and
#: shows LIVE MARKET vs SIM TAPE + delivery latency, so which one is
#: on screen is never a guess.
FEED_MODE = os.environ.get("FEED_MODE", "auto").strip().lower()
if FEED_MODE not in {"auto", "binance", "sim"}:
    raise ValueError("FEED_MODE must be one of: auto, binance, sim")

#: HOLD_CELL_LOCKS default — HARDCODED OFF (Part 6 / 2026-12
#: live-freeze mandate). Continuous mode (abstention=false) must never
#: stall behind a per-cell timer: the lock book's default reads THIS
#: constant, not ambient env state, so the production default is a
#: reviewed number in version control. HOLD_CELL_LOCKS=1 remains the
#: explicit operator opt-in (the lock tests force it); =0 forces off.
HOLD_CELL_LOCKS_DEFAULT = 0

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = "data"
STATE_FILE = "data/state.json"

# ---------------------------------------------------------------------------
# PART 2 — Formulas 22-31, Drosophila Brain system, 22 Emotion formulas
# ---------------------------------------------------------------------------

# Weighted CCI summands: core signal formulas + brain consensus + CERC
# (part 2), then physics UFP + news aggregate + hedge/dark-pool combined
# (part 3) -> 31 components.
#   F20 (DRHE)     -> multiplier only (not a directional signal)
#   F28 (ARC)      -> risk management, not a signal ("not a signal formula")
#   F29 (DLP)      -> level placement (price outputs, not [-1,1])
#   F30 (PCV)      -> validator: needs CCI as input (post-CCI layer)
#   F21 (CCI)      -> the aggregator itself
# F32..F35 (order-book/liquidation layer) join the weighted core on
# explicit user authorization — total components:35 (30 signals +5 subs)
CORE_SIGNAL_IDS: list[int] = (list(range(1, 20))
                              + [22, 23, 24, 25, 26, 27, 31,
                                 32, 33, 34, 35,
                                 # F36-F44: diagnosis-driven block. Each
                                 # answers a defect measured on 3 years of
                                 # tape (see app/formulas/f36_f44.py).
                                 36, 37, 38, 39, 40, 41, 42, 43, 44])
BRAIN_COMPONENT_ID = 97        # brain_consensus weighted input to CCI
EMOTION_COMPONENT_ID = 98      # CERC weighted input to CCI
PHYSICS_COMPONENT_ID = 99      # P22 Unified Field Prediction (Bgn-synced)
NEWS_COMPONENT_ID = 100        # News Impact Aggregate (Bgn-synced)
HEDGE_COMPONENT_ID = 101       # HF1+HF2+HF3 combined (Bgn-synced)
# NEW (user request): Hedge-Flow Tracer — cross-asset rotation effect
# (volume-share delta + relative return) = real-time 'where is the
# money rotating' signal with its own CCI weightage
TRACER_COMPONENT_ID = 102
WEIGHT_IDS: list[int] = (
    CORE_SIGNAL_IDS
    + [BRAIN_COMPONENT_ID, EMOTION_COMPONENT_ID,
       PHYSICS_COMPONENT_ID, NEWS_COMPONENT_ID, HEDGE_COMPONENT_ID,
       TRACER_COMPONENT_ID]
)
N_WEIGHT_COMPONENTS = len(WEIGHT_IDS)   # 45 (39 signals +6 subsystems)
# Phase 9 6Y causal audit (2021-2024 design vs 2025-2026 blind OOS, H=24h, Maker 4bp RT):
# 14 formulas lost money on 2021-2024 design data (zeroed in phase9_pruned_prior()).
# Only F05 (IRKG) and F42 (MDC) beat Maker fees in BOTH IS and blind OOS.
PHASE9_IS_LOSER_IDS: frozenset[int] = frozenset({
    3, 4, 8, 13, 15, 17, 22, 23, 24, 25, 26, 35, 38, 44,
})
PHASE9_VERIFIED_WINNER_IDS: frozenset[int] = frozenset({5, 42})
# Section 8: "Their initial combined weight is 0.08 (8% of total CCI)."
HEDGE_INITIAL_WEIGHT = 0.08
# P22: physics layer's total contribution weighted by TME (P9):
# effective_omega(UFP) = omega(UFP) * TME(t)  (stored weight is the base)

# Formula 30 — PCV validator
PCV_CONFIDENCE_REDUCTION = 0.3   # when PCV < 0: confidence -= |PCV| * 0.3

# Emotion E9 — RTP confidence reduction
RTP_CONFIDENCE_REDUCTION = 0.2   # when RTP > 0.6: confidence -= RTP * 0.2

# Brain 2 — Experience Quality soft modifier: CCI * (0.7 + 0.3 * EQ)
EXPERIENCE_BASE, EXPERIENCE_RANGE = 0.7, 0.3

# Brain 3 — dominant market-state confidence boost
STATE_CONFIDENCE_BOOST = 0.1

# Brain 4 — secondary (slower) weight adjustment on top of CCI reward rule
BRAIN4_WEIGHT_LEARNING = 0.01

# Reduced-connectome optimization (spec: 5,000 individual + ~2,700 clusters)
BRAIN_INDIVIDUAL_UNITS = 5000
BRAIN_CLUSTER_UNITS = 2700
BRAIN_CLUSTER_SIZE = 50
BRAIN_OUT_DEGREE = 4             # sparse synthetic edge fan-out (perf budget)
BRAIN_TOTAL_UNITS = BRAIN_INDIVIDUAL_UNITS + BRAIN_CLUSTER_UNITS   # 7,700

# Named Drosophila populations (spec Section 4)
POP_SIZES = {
    "PAM": 130,      # dopaminergic (dopamine input)
    "SE": 80,        # serotonergic
    "OA": 40,        # octopaminergic
    "TA": 30,        # tyraminergic
    "MBON": 34,      # decision output layer
    "KC": 2000,      # kenyon cells (pattern recognition)
    "LH": 1500,      # lateral horn (innate valence)
    "CC": 250,       # central complex (state/navigation)
    "FSB": 150,      # fan-shaped body (working memory)
    "EB": 100,       # ellipsoid body (adaptive behavior)
    "DN": 500,       # descending neurons (motor/weight commands)
}
BRAIN_MARKET_STATES = ["accumulation", "distribution", "markup", "markdown", "ranging"]

# neuPrint (optional): set NEUPRINT_URL / NEUPRINT_TOKEN to attempt a live
# connectome fetch; otherwise a deterministic structural fallback is used.
NEUPRINT_URL = ""                # e.g. https://connectome-neo4j.janelia.org
NEUPRINT_TOKEN = ""

# Formula 27 — volatility-cluster auto-learning history
HIST_VOL_CLUSTERS = 200

# Formula 31 — retrodiction anomaly baselines
HIST_R_ANOMALY = 200

# E8 — GRC-lagged emotion history
HIST_EMOTION_LAG = 10

# E21 — composite emotion volatility over last 10 GRCs
HIST_COMPOSITE_EMOTION = 10

# ---------------------------------------------------------------------------
# PART 3 — Section 6: 22 Physics Formulas (Market Quantum State Framework)
# ---------------------------------------------------------------------------
PHYSICS_ALPHA_COUNT = 21            # alpha_p weights inside P22 UFP (1/21 each)
UFP_ALPHA_IDS: list[int] = list(range(1, 22))
PHYSICS_NAMES: dict[int, str] = {
    1: "PSSA", 2: "WFCP", 3: "HPVU", 4: "QTPB", 5: "MEE", 6: "DRPT",
    7: "BEOFC", 8: "FDPD", 9: "TME", 10: "PIPP", 11: "RGVF",
    12: "SSBD", 13: "GLPLO", 14: "CELG", 15: "DSMS", 16: "RTDMP",
    17: "BBIR", 18: "TPTI", 19: "GSPI", 20: "PDOBV", 21: "QDPC",
    22: "UFP",
}
PHYSICS_DISPLAY_IDS: list[int] = list(range(1, 23))   # P1..P22 for panels

QUANTUM_LEVELS = 21                # P1: N = 21 (odd, centered on price)
TAU_REF_MINUTES = 60.0             # P1 sigma scaling + P11 RGVF tau_ref
PIPP_PATHS = 1000                  # P10 Monte Carlo K
PIPP_MAX_STEPS = 20                # P10 M = min(20, tau)
QTPB_INTEGRAL_POINTS = 20          # P4 numerical integral points
PROFILE_BINS = 100                 # P13 volume profile bins
LVD_VACUUM_RATIO = 0.5             # P1 LVD: local volume ratio ramp anchor
TME_HOT_VOLUME_MULT = 2.0          # P9 hot minute: V > 2 * V_avg
TME_COLD_VOLUME_MULT = 0.5         # P9 cold minute: V < 0.5 * V_avg
TME_NEWS_GATE = 0.5                # P9 hot minute: news_impact(i) > 0.5
TME_NEWS_PRICE_GATE = 0.3          # P21 significant news event: > 0.3
SSBD_NEIGHBORS = 2                 # P12 z = 2 (Ising neighbours)
QDPC_K_B = 1.0                     # P21 Boltzmann constant set to 1
BBIR_K_B = 1.0                     # P17 Boltzmann constant set to 1
PHYSICS_COUPLING_WINDOW = 50       # P22 coupling: corr over last 50 GRCs
HIST_TPTI = 200                    # P18 beta1 baseline over last 200 GRCs
HIST_T_BASELINE = 200              # P17 T_baseline over last 200 GRCs
C_MARKET_WINDOW = 500              # P16 speed of light: max |r1min| / 500 min
C_MARKET_LEAD_WINDOW = 200         # P15 speed of light: / 200 min across assets

# ---------------------------------------------------------------------------
# PART 3 — Section 7: News categories, base weightages, impact durations
# ---------------------------------------------------------------------------
# `duration` is how long a headline of that category keeps having an effect,
# in minutes. `tf_impact` gives a lane ZERO for any headline shorter than the
# lane, so these numbers decide which lanes can see news at all.
#
# Each lane receives only categories whose persistence window reaches that
# horizon; short-lived signals are not stretched to justify long-duration calls.
NEWS_CATEGORIES: dict[str, dict[str, float]] = {
    "regulatory":    {"weight": 0.25, "duration": 1440, "half_life_min": 720},  # policy persists 12-24h
    "institutional": {"weight": 0.20, "duration": 720,  "half_life_min": 360},  # ETF/treasury flows 6-12h
    "protocol":      {"weight": 0.18, "duration": 720,  "half_life_min": 360},  # exploits/upgrades 6-12h
    "macro":         {"weight": 0.22, "duration": 1440, "half_life_min": 720},  # CPI/FOMC/NFP regime
    "structure":     {"weight": 0.18, "duration": 720,  "half_life_min": 360},  # hacks/liquidations/Mt.Gox
    "sentiment":     {"weight": 0.08, "duration": 90,   "half_life_min": 45},   # fastest print
    "geopolitical":  {"weight": 0.20, "duration": 1440, "half_life_min": 720},  # wars/strikes/tariffs
}
NEWS_FRESHNESS_RATE = 0.05         # legacy fallback rate (overridden by category half_life_min)
# Sum over this many minutes before clamping to [-1,1].
NEWS_AGGREGATE_WINDOW = 1440
# Source_Reliability tiers (GOLD / SILVER / BRONZE)
NEWS_RELIABILITY_TOP = 1.0         # GOLD: Reuters, Bloomberg, CoinDesk, SEC, Fed, official gov
NEWS_RELIABILITY_MID = 0.7         # SILVER: CoinTelegraph, The Block, Decrypt, CryptoSlate
NEWS_RELIABILITY_LOW = 0.4         # BRONZE: blogs, opinion, social media
NEWS_TOP_SOURCES = {
    "reuters", "bloomberg", "coindesk", "wsj", "ft", "financial times",
    "cnbc", "cnbc_economy", "marketwatch", "sec", "sec_press", "sec.gov",
    "federal reserve", "fedpress", "federalreserve.gov",
    "treasury.gov", "doj", "cftc", "ap news", "associated press",
    "forex factory", "faireconomy",
}
NEWS_MID_SOURCES = {
    "cointelegraph", "theblock", "the block", "coingeek", "decrypt",
    "cryptoslate", "blockworks", "messari", "glassnode", "cryptoquant",
    "dlnews", "dl news", "bitcoin magazine", "bitcoinmag",
    "investing_crypto", "investing_commodities", "yahoo_gold", "yahoo_btc",
}
# Single source of truth for real public keyless RSS/Atom feeds.
# tuple: (display_name, url, cooldown_seconds)
NEWS_RSS_FEEDS: tuple[tuple[str, str, int], ...] = (
    ("FedPress",              "https://www.federalreserve.gov/feeds/press_monetary.xml",                              90),
    ("SEC_Press",             "https://www.sec.gov/news/pressreleases.rss",                                           90),
    ("CNBC_Economy",          "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",  60),
    ("MarketWatch",           "https://feeds.content.dowjones.io/public/rss/mw_topstories",                           60),
    ("TheBlock",              "https://www.theblock.co/rss.xml",                                                      45),
    ("Blockworks",            "https://blockworks.co/feed",                                                           45),
    ("CoinTelegraph",         "https://cointelegraph.com/rss",                                                        45),
    ("Decrypt",               "https://decrypt.co/feed",                                                              45),
    ("DLNews",                "https://www.dlnews.com/arc/outboundfeeds/rss/",                                        60),
    ("BitcoinMag",            "https://bitcoinmagazine.com/.rss/full/",                                               60),
    ("Yahoo_BTC",             "https://feeds.finance.yahoo.com/rss/2.0/headline?s=BTC-USD&region=US&lang=en-US",      60),
    ("Yahoo_Gold",            "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US",         60),
    ("Investing_Crypto",      "https://www.investing.com/rss/news_301.rss",                                           60),
    ("Investing_Commodities", "https://www.investing.com/rss/news_11.rss",                                            60),
    ("BeInCrypto",            "https://beincrypto.com/feed/",                                                         60),
    ("CoinDesk",              "https://www.coindesk.com/arc/outboundfeeds/rss/",                                     180),
)
NEWS_LIVE_CYCLE_SECONDS = 5        # rotating poll/refresh cadence (respects per-feed cooldowns & ETag/304)
NEWS_API_URL = "https://newsapi.org/v2/everything"
NEWS_API_KEY = ""                  # optional live key -> falls back to RSS feeds
NEWS_POLL_SECONDS = 60             # NewsAPI poll cadence when key configured
NEWS_QUERY = "bitcoin OR ethereum OR crypto"
PHYSICS_STATE_FILE = "data/physics_weights.json"
