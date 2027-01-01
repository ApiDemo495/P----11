"""Section 7 — News system with categories and weightages.

Every news item is classified into one of the seven spec categories, scored

    Impact_Score(n) = Category_Weight(n) * Sentiment(n)
                      * Freshness(n) * Source_Reliability(n)

with Freshness = exp(-0.05 * age_minutes) and Sentiment in [-1, +1].
The aggregate

    News_Impact_Aggregate(t) = sum(impact of items younger than 247 min)

is clamped to [-1, +1] and feeds the CCI (component id 100), the Extreme
Override check, the Drosophila brain inputs and the risk display.

Per-timeframe impacts follow the spec table: a timeframe of duration D_min
receives Impact_Score * min(1, D_min / duration) when duration >= D_min.

Live ingestion: NewsAPI (NEWS_API_KEY) when configured, with the seeded /
simulated store as the always-available backup source (sandbox egress and
Codespaces firewalls otherwise block the API).
"""
from __future__ import annotations
from .silence import record as _silence_rec

import math
import random
import time
from typing import Any

from .config import (
    NEWS_AGGREGATE_WINDOW,
    NEWS_API_KEY,
    NEWS_API_URL,
    NEWS_CATEGORIES,
    NEWS_FRESHNESS_RATE,
    NEWS_LIVE_CYCLE_SECONDS,
    NEWS_MID_SOURCES,
    NEWS_QUERY,
    NEWS_RELIABILITY_LOW,
    NEWS_RELIABILITY_MID,
    NEWS_RELIABILITY_TOP,
    NEWS_RSS_FEEDS,
    NEWS_TOP_SOURCES,
    SYMBOL_ORDER,
    TIMEFRAMES,
    TF_ORDER,
)

# --------------------------------------------------------------------------
# Category classification: first matching keyword wins (most specific first).
# Order follows spec example sets; unmatched headlines fall back to the
# sentiment category (lowest weight, shortest duration — documented default).
# --------------------------------------------------------------------------
_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("geopolitical", (
        "war ", "war,", "sanction", "trade agreement", "election", "geopolit",
        "military", "conflict", "tariff", "embargo", "unrest", "strike",
        "airstrike", "missile", "drone attack", "invasion", "cuba", "iran",
        "retaliat", "blockade", "ceasefire",
    )),
    ("regulatory", (
        "sec ", "sec-", "securities", "ruling", "regulat", "ban ", "banned",
        "central bank", "cbdc", "tax ", "taxation", "government", "law ",
        "lawsuit", "legal", "court", "compliance", "clampdown", "restrict",
        "fine ", "fines", "fined", "penalty", "penalt", "doj ", "cftc", "ftc",
        "enforcement", "crackdown", "seized", "seizes", "vietnam", "policy",
        "clarity act", "legislation",
    )),
    ("macro", (
        "cpi", "ppi", "pce", "fed ", "fomc", "rate decision", "interest rate",
        "rate cut", "rate hike", "inflation", "employment", "nonfarm", "nfp",
        "jobless", "jobs ", "gdp", "recession", "dollar", "treasury yield",
        "macro", "powell",
    )),
    ("structure", (
        "hack", "hacked", "hacking", "exploit", "breach", "stolen", "depeg", "liquidation",
        "unwind", "mt. gox", "mt gox", "delist", "listing", "exchange outage",
        "outage", "halted", "withdrawal", "withdrawals", "insolvent", "bankrupt",
        "repayment", "coinbase", "gopax", "market structure", "order book",
    )),
    ("institutional", (
        "etf", "hedge fund", "bank ", "banking", "custody", "institutional",
        "treasury", "acquisition", "buys ", "buying ", "purchases", "adoption",
        "adopt", "spot ", "fund manager", "asset manager", "allocation",
        "strategy ", "microstrategy", "blackrock", "fidelity", "grayscale",
        "metaplanet", "invests", "crypto reserve", "bitcoin reserve",
    )),
    ("protocol", (
        "upgrade", "fork", "vulnerability", "smart contract", "mainnet",
        "testnet", "release", "validator", "congestion", "protocol", "burn ",
        "staking", "airdrop", "hard fork", "aave", "uniswap", "defi",
        "lending", "bridge", "layer 2",
    )),
    ("sentiment", (
        "tweet", "reddit", "viral", "trending", "influencer", "google trends",
        "survey", "poll ", "sentiment", "social", "meme", "hype",
    )),
]

# Deterministic local sentiment lexicon -> [-1, +1] (Part 4's agent layer
# replaces this scorer when an LLM is configured).
_BULL = (
    "approv", "adoption", "inflow", "upgrade", "partnership", "record",
    "surge", "rally", "bullish", "breakout", "growth", "accumulat",
    "launch", "boost", "soar", "gain", "support", "approval", "buy",
)
_BEAR = (
    "ban ", "hack", "exploit", "lawsuit", "outflow", "crash", "bearish",
    "downgrade", "depeg", "liquidat", "fraud", "scam", " plunge", "drop",
    "selloff", "fear", "reject", "suspend", "probe", "risk",
)
# Macro risk-on / risk-off phrasings wires ACTUALLY use (error C-2) — the
# crypto-desk word list alone scored a real world wire at exactly 0.0.
_MACRO_BULL = (
    "ceasefire", "de-escalat", "rate cut", "stimulus", "etf inflow",
    "inflows", "dovish", "cooling inflation", "jobs beat", "rally",
    "easing", "bailout", "rescue", "agreement", "truce",
)
_MACRO_BEAR = (
    "tariff", "tariffs", "strike", "strikes", "drone attack", "missile",
    "invasion", "war ", "sanction", "sanctions", "yields climb",
    "rate hike", "hawkish", "hot inflation", "cpi", "recession",
    "default", "halt", "halted", "outage", "bankruptcy", "collapse",
    "escalat",
)

# Per-asset relevance keywords + the macro set that hits everything
# (advice §4.1 relevance.py; error C-4: "News irrelevant" -> count drops).
_ASSET_KEYS: dict[str, tuple[str, ...]] = {
    "BTC": ("bitcoin", "btc", "crypto", "etf", "halving"),
    "PAXG": ("paxg", "gold", "bullion", "xau", "safe-haven", "safe haven"),
    "SOL": ("solana", "sol ", "validator", "l1", "ecosystem"),
    "ETH": ("ethereum", "eth", "ether", "layer 2", "staking"),
    "BNB": ("bnb", "binance coin", "binance smart chain", "bsc", "binance"),
}
_MACRO_KEYS = (
    "fed", "rate", "inflation", "cpi", "ppi", "pce", "fomc", "recession",
    "etf", "exchange", "regulat", "sec", "central bank", "enforcement",
    "monetary", "yield", "dollar", "coinbase", "aave", "defi", "gopax",
    "withdrawal", "withdrawals", "unwind", "mt. gox", "mt gox", "exploit",
)
# docs11 §4.1 geo tier: wires phrase risk in these, not in crypto words
_GEO_KEYS = (
    "war", "strike", "strikes", "missile", "troops", "drone", "attack",
    "sanction", "sanctions", "tariff", "tariffs", "blockade", "embargo",
    "invasion", "escalat", "airstrike", "bombing", "explosion",
)


def relevance(symbol: str, headline: str) -> float:
    """0..1 per-asset relevance (docs11 §4.1): direct asset terms 1.0,
    macro 0.7, geo 0.6, else 0.0. Zero-for-every-asset items are dropped
    at ingest AND counted with examples (N-5), never hidden."""
    h = (headline or "").lower()
    if any(k in h for k in _ASSET_KEYS.get(symbol, ())):
        return 1.0
    if any(k in h for k in _MACRO_KEYS):
        return 0.7
    words = set(h.split())
    if any((k in words) if len(k) <= 6 else (k in h) for k in _GEO_KEYS):
        return 0.6
    return 0.0

# ── theme -> signed per-asset impact priors (docs11 §4.4) ──────────────
# Data, not code: app/themes.json. Whole-word keywords, most specific first.
import json as _json
import os as _os
from pathlib import Path

_THEMES_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                             "themes.json")
try:
    with open(_THEMES_PATH, encoding="utf-8") as _fh:
        THEMES: list[dict] = (_json.load(_fh).get("themes") or [])
except (OSError, ValueError):            # pragma: no cover
    THEMES = []


def classify_theme(headline: str) -> dict | None:
    """First matching theme (keywords most-specific-first in file order)."""
    h = (headline or "").lower()
    words = set(h.replace("-", " ").split())
    for th in THEMES:
        for kw in th["keywords"]:
            if " " in kw:
                if kw in h:
                    return th
            elif kw in words:
                return th
    return None


def source_tier(source: str) -> int:
    """1 = wire/tier-1 desks, 2 = quality press, 3 = everything else."""
    s = (source or "").lower()
    if any(t in s for t in NEWS_TOP_SOURCES):
        return 1
    if any(m in s for m in NEWS_MID_SOURCES):
        return 2
    return 3


TIER_CREDIBILITY = {1: 1.0, 2: 0.7, 3: 0.4}
TIER_LABEL = {1: "GOLD", 2: "SILVER", 3: "BRONZE"}

# ── guide §5: live NIV decay + horizon weights ─────────────────────────
# Half-life ≈ 60 min, so a stale headline fades instead of pinning the
# aggregate; the ring is sampled at 90 s as the card draws it.
NIV_DECAY_PER_MIN = 0.0115
NIV_IMPULSE_WINDOW_MIN = 15.0
NIV_RING_STEP_S = 90.0
NIV_RING_MAX = 240
# Blend per-lane impacts in proportion to the configured window duration;
# deriving weights from the canonical registry keeps added/retimed lanes in sync.
_TF_HORIZON_WEIGHT = {tf: float(TIMEFRAMES[tf]["minutes"])
                      for tf in TF_ORDER}


def enrich_item(item: dict) -> dict:
    """docs11 §4: the full computed record at INGEST — tier, credibility,
    per-asset relevance, theme, magnitude, signed impacts, scope."""
    headline = str(item.get("headline") or "")
    tier = source_tier(str(item.get("source") or "") or str(item.get("url") or ""))
    item["tier"] = tier
    item["tier_label"] = TIER_LABEL.get(tier, "BRONZE")
    item.setdefault("credibility", TIER_CREDIBILITY[tier])
    item.setdefault("relevance_by_asset",
                    {sym: relevance(sym, headline) for sym in SYMBOL_ORDER})
    th = classify_theme(headline)
    item["theme"] = th["name"] if th else None
    item["magnitude"] = th["magnitude"] if th else 0.3
    item["impacts"] = dict(th["impacts"]) if th else {}
    item["scope"] = th["scope"] if th else "asset"
    item.setdefault("synthetic", str(item.get("source")) in ("seed", "sim"))
    return item


# Seed headlines (pre-launch content so the pipeline is never empty at boot).
_SEED: list[tuple[str, str, float, int, tuple[str, ...]]] = [
    # (headline, category, sentiment, age_min, symbols)
    ("Spot ETF net inflows accelerate for a fourth session",
     "institutional", 0.8, 12, ("BTC",)),
    ("Miners rotate treasury reserves to exchanges",
     "structure", -0.3, 40, ("BTC",)),
    ("SEC signals review of staking services",
     "regulatory", -0.5, 25, ("ETH", "BTC")),
    ("Real yields slip after soft labor print",
     "macro", 0.45, 28, ("SOL",)),
    ("Solana ecosystem activity hits monthly high",
     "protocol", 0.4, 45, ("SOL",)),
    ("L2 settlement volume hits monthly high",
     "protocol", 0.42, 18, ("ETH",)),
    ("Large validator queue exits observed",
     "protocol", -0.38, 55, ("ETH",)),
    ("Launchpool listing sparks platform demand",
     "institutional", 0.44, 30, ("BNB",)),
    ("Regulatory hearing scheduled next week",
     "regulatory", -0.5, 90, ("BNB",)),
    ("Community sentiment turns euphoric on social channels",
     "sentiment", 0.5, 6, ("BTC", "ETH", "BNB")),
]


# Per-asset overrides where the same wording has the opposite sign. Gold is
# the safe haven: "safe-haven demand" is bullish for PAXG and bearish for the
# crypto majors. Keyed by (template, symbol); everything else uses _SIM_POLARITY.
_SIM_POLARITY_ASSET: dict[tuple[str, str], float] = {
    ("Election uncertainty lifts safe-haven {s} demand", "PAXG"): 0.3,
    ("Election uncertainty lifts safe-haven {s} demand", "BTC"): -0.2,
    ("Election uncertainty lifts safe-haven {s} demand", "ETH"): -0.2,
    ("Election uncertainty lifts safe-haven {s} demand", "SOL"): -0.2,
    ("Election uncertainty lifts safe-haven {s} demand", "BNB"): -0.2,
}


# Declared polarity of every synthetic template (−1 bearish … +1 bullish).
# Keyed by the template text so the sign can never drift from the wording.
_SIM_POLARITY: dict[str, float] = {
    "SEC issues guidance on {s} custody rulemaking": 0.0,
    "Lawmakers propose new tax treatment for {s} staking": -0.3,
    "Central bank reiterates caution on {s} adoption": -0.4,
    "Fund manager discloses larger {s} spot position": 0.5,
    "Bank announces {s} custody service rollout": 0.4,
    "ETF provider files amended {s} registration": 0.0,
    "{s} mainnet upgrade activates performance patch": 0.4,
    "Developers patch vulnerability in {s} contract": 0.2,
    "{s} network congestion eases after fee spike": 0.3,
    "CPI print lands hot; {s} reacts to rate path shift": -0.5,
    "Fed minutes point to extended hold; {s} consolidates": -0.2,
    "GDP beat lifts risk appetite across {s} pairs": 0.4,
    "Exchange reports partial outage in {s} order book": -0.6,
    "Liquidation cluster cleared in {s} perpetuals": -0.5,
    "Stablecoin depeg fears pressure {s} liquidity": -0.7,
    "Social chatter on {s} spikes to weekly high": 0.3,
    "Influencer thread on {s} goes viral overnight": 0.3,
    "Search interest in {s} trends upward": 0.2,
    "New sanctions package complicates {s} flows": -0.4,
    "Election uncertainty lifts safe-haven {s} demand": -0.2,
    "Trade tensions resurface; {s} volatility bid": -0.3,
}


def classify_category(headline: str) -> str:
    """Keyword classifier for the seven spec categories (documented default:
    'sentiment' when nothing matches)."""
    low = headline.lower()
    for cat, keys in _CATEGORY_KEYWORDS:
        for k in keys:
            if k in low:
                return cat
    return "sentiment"


_PHRASE_BULL = (
    ("etf inflow", 0.8), ("etf inflows", 0.8), ("rate cut", 0.7),
    ("rate cuts", 0.7), ("cooling inflation", 0.7), ("soft cpi", 0.7),
    ("soft pce", 0.7), ("christmas rebound", 0.7), ("weekly bitcoin buy", 0.7),
    ("triples weekly", 0.7), ("adds bitcoin", 0.6), ("treasury buy", 0.7),
    ("buys bitcoin", 0.7), ("spot etf approv", 0.9), ("all-time high", 0.8),
    ("record inflow", 0.8), ("short squeeze", 0.6), ("breaks above", 0.6),
    ("reclaims ", 0.5), ("brings ", 0.0), ("green light", 0.7),
    ("drops lawsuit", 0.7), ("case dismissed", 0.7), ("strategic reserve", 0.8),
    ("institutional adoption", 0.7), ("rate pause", 0.3), ("dovish pivot", 0.7),
    ("jobs miss", 0.3), ("ceasefire", 0.5), ("de-escalat", 0.5),
    ("resumes withdrawals", 0.7), ("resume withdrawals", 0.7),
    ("withdrawals resume", 0.7), ("reopens withdrawals", 0.7),
    ("lifts withdrawal", 0.65), ("restores withdrawals", 0.7),
    ("resumes bitcoin purchases", 0.65),
    ("liquidity rescue", 0.6),
    ("gold rises", 0.6), ("gold climbs", 0.6), ("gold jumps", 0.7), ("gold surges", 0.8),
    ("safe-haven demand", 0.55), ("bullion rally", 0.7), ("sec approves", 0.85),
    ("bill passes", 0.65), ("senate passes", 0.65), ("hits new high", 0.75),
    ("tops $", 0.55), ("crosses $", 0.5), ("surges past", 0.7), ("institutional buy", 0.7),
)
_PHRASE_BEAR = (
    ("pauses bitcoin purchases", -0.65), ("pause bitcoin purchases", -0.65),
    ("pauses btc purchases", -0.65), ("pauses purchases", -0.55),
    ("halts bitcoin purchases", -0.7), ("suspends bitcoin purchases", -0.7),
    ("halts purchases", -0.6), ("suspends purchases", -0.6),
    ("mt. gox", -0.65), ("mt gox", -0.65),
    ("unwind", -0.65), ("unwinds", -0.65), ("unwinding", -0.65),
    ("cuba strike", -0.75), ("retaliatory strike", -0.75), ("iran strike", -0.75), ("oil surges", -0.55), ("oil jumps", -0.5), ("resuming iran", -0.7),
    ("fines ", -0.6), ("fined ", -0.6), ("hits with fine", -0.65),
    ("compliance violations", -0.5),
    ("coinbase exploit", -0.85), ("m exploit", -0.85),
    ("surrenders part of", -0.8), ("surrenders ", -0.7), ("gives back", -0.7),
    ("gold falls", -0.6), ("gold drops", -0.6), ("gold slides", -0.65),
    ("sec sues", -0.85), ("sec charges", -0.8), ("sec rejects", -0.8),
    ("billions wiped", -0.8), ("massive liquidation", -0.75), ("tumbles below", -0.7),
    ("falls below", -0.6), ("slides below", -0.6), ("slips below", -0.55),
    ("outflows hit", -0.7), ("record outflow", -0.8), ("etf outflow", -0.75), ("etf outflows", -0.75),
    ("rate hike", -0.7), ("hawkish", -0.65), ("tariff threat", -0.65), ("emergency halt", -0.9),
    ("drain", -0.7), ("drained", -0.75), ("rug pull", -0.9), ("subpoena", -0.7),
    ("erases gains", -0.8), ("erases rally", -0.8), ("pares gains", -0.6),
    ("pares early surge", -0.75), ("pares surge", -0.7), ("rally fades", -0.7),
    ("profit turns into loss", -0.9),
    ("turns into loss", -0.8), ("turns into a loss", -0.8), ("hot pce", -0.75),
    ("hot november pce", -0.8), ("hot cpi", -0.75), ("hot inflation", -0.75),
    ("hotter-than-expected", -0.7), ("inflation surprise", -0.65),
    ("sticky inflation", -0.65), ("rate hike", -0.75), ("higher for longer", -0.6),
    ("seizes ", -0.8), ("seized ", -0.8), ("doj seizes", -0.85),
    ("sec sues", -0.8), ("sec charges", -0.8), ("sec delays", -0.65),
    ("sec denies", -0.75), ("denies waiver", -0.7), ("denies application", -0.7),
    ("cracks down", -0.75),
    ("crackdown", -0.75), ("mining ban", -0.85), ("wider mining definition", -0.7),
    ("proposes wider", -0.55), ("exchange hack", -0.9), ("protocol exploit", -0.85),
    ("stablecoin depeg", -0.9), ("etf outflow", -0.75), ("etf outflows", -0.75),
    ("long liquidation", -0.7), ("mass liquidation", -0.8), ("bankruptcy", -0.9),
    ("withdrawal halt", -0.9), ("withdrawals halted", -0.9), ("partial outage", -0.6),
    ("tariff", -0.55), ("missile", -0.65), ("airstrike", -0.65),
    ("invasion", -0.75), ("sanctions", -0.55), ("recession fears", -0.7),
    ("falls below", -0.65), ("drops below", -0.65), ("slips below", -0.6),
    ("breaks below", -0.65), ("sell-off", -0.7), ("selloff", -0.7),
    ("fails to hold", -0.6), ("fails to rally", -0.7), ("rejected at", -0.5),
    ("never materialized", -0.7), ("not likely", -0.0),
    ("security breach", -0.85), ("crypto theft", -0.85), ("crypto thefts", -0.85),
    ("exits validator", -0.6), ("tax hike", -0.6), ("automate crypto tax", -0.35),
    ("toughest competitor", -0.45), ("political battle", -0.35),
    ("quantum exposure", -0.35), ("proposal to destroy", -0.55),
)
_PHRASE_BENIGN_MASK = (
    "quantum-resistant", "quantum resistant", "quantum-safe", "quantum safe",
    "zero exit fee", "zero exit fees", "no exit fee", "no exit fees",
    "tax exemption", "tax exempt", "tax-free", "tax free",
    "short sellers destroyed", "shorts destroyed", "bulls destroy shorts",
    "bears destroyed", "no breach", "no security breach", "no exploit",
)
_WORD_BULL = (
    "rebound", "rebounds", "rebounding", "surge", "surges", "surging",
    "soar", "soars", "rally", "rallies", "jump", "jumps", "climb", "climbs",
    "gain", "gains", "bullish", "breakout", "approve", "approves", "approved", "approval",
    "adoption", "mainstream", "inflow", "inflows", "upgrade", "growth", "accumulate",
    "accumulates", "accumulation", "buy", "buys", "buying", "boost", "boosts",
    "dovish", "stimulus", "record", "milestone", "expansion", "reclaim", "reclaims",
    "tops", "outperforms", "bull", "partnership", "burn", "burns", "burned",
    "treasury", "institutional", "surpasses", "revolutionary", "launch", "launches",
    "invests", "backs", "backed", "reserve",
)
_WORD_BEAR = (
    "ban", "bans", "banned", "hack", "hacked", "hacking", "exploit", "exploited", "breach", "breached",
    "theft", "thefts", "stolen", "drain", "drained", "attack", "attacks", "crisis",
    "lawsuit", "sues", "sued", "charges", "charged", "indict", "indicted",
    "outflow", "outflows", "crash", "crashes", "bearish", "downgrade",
    "depeg", "depegged", "liquidate", "liquidated", "liquidation", "liquidations",
    "fraud", "scam", "plunge", "plunges", "drop", "drops", "dropped",
    "tumble", "tumbles", "slump", "slumps", "slide", "slides", "fall", "falls",
    "retreat", "retreats", "loss", "losses", "fear", "fears", "reject", "rejects", "rejected",
    "deny", "denies", "denied", "brutal", "destroy", "destroyed", "competitor",
    "suspend", "suspended", "halt", "halted", "probe", "probes", "warning",
    "seize", "seizes", "seized", "hawkish", "recession", "default", "collapse",
    "bankrupt", "fine", "fined", "penalty", "delay", "delayed", "delays", "stalls", "stalled",
    "outage", "sell", "sells", "dump", "dumps", "dumped", "bear", "war",
    "exit", "exits", "exited", "sold",
)
_NEGATORS = frozenset({"not", "no", "never", "fails", "failed", "unlikely", "without", "denies", "denied"})
_POST_NEGATORS = frozenset({"not", "never", "unlikely"})


def sentiment_score(headline: str, body: str = "") -> float:
    """Context-aware financial headline sentiment in [-1, +1].

    Handles HTML entities, multi-word contrast/reversal clauses
    ('surrenders part of rally after hot PCE'), negation windows,
    macro inflation/rate polarity, regulatory enforcement, and whole-word
    directional verbs. Returns 0.0 when genuinely neutral or ambiguous.
    """
    import html as _html
    import re as _re

    raw = _html.unescape(f"{headline or ''} {body or ''}").strip()
    if not raw:
        return 0.0
    low = _re.sub(r"\s+", " ", raw.lower())
    for _bm in _PHRASE_BENIGN_MASK:
        if _bm in low:
            low = low.replace(_bm, " ")
    score = 0.0
    weight_sum = 0.0

    # 1) Multi-word phrases (strongest context: reversals, macro, regulatory)
    matched_bear_phrase = False
    for phr, w in _PHRASE_BEAR:
        if w != 0.0 and phr in low:
            score += w
            weight_sum += abs(w)
            matched_bear_phrase = True
    for phr, w in _PHRASE_BULL:
        if w != 0.0 and phr in low:
            if matched_bear_phrase and phr in ("christmas rebound",):
                score += w * 0.5
                weight_sum += abs(w) * 0.5
            else:
                score += w
                weight_sum += abs(w)

    # 2) Whole-word directional tokens with pre- and post-negation window
    tokens = _re.findall(r"[a-z0-9'-]+", low)
    bull_set = set(_WORD_BULL)
    bear_set = set(_WORD_BEAR)
    _pause_ctx = any(p in low for p in ("pauses bitcoin", "pause bitcoin", "pauses btc", "pauses purchases", "halts purchases", "suspends purchases"))
    _resume_ctx = any(p in low for p in ("resumes withdrawals", "resume withdrawals", "withdrawals resume", "reopens withdrawals", "restores withdrawals"))
    for idx, tok in enumerate(tokens):
        pre_neg = any(tokens[j] in _NEGATORS for j in range(max(0, idx - 2), idx))
        post_neg = any(
            tokens[j] in _POST_NEGATORS
            for j in range(idx + 1, min(len(tokens), idx + 3))
        )
        # Don't let "not" inside "is not likely" negate a following unrelated noun
        neg = pre_neg or post_neg
        if tok in bull_set:
            if _pause_ctx and tok in ("buy", "buys", "buying", "treasury", "accumulate", "accumulates"):
                continue
            if matched_bear_phrase and tok in ("rally", "rallies", "gain", "gains", "profit", "surge", "surges", "climbs"):
                continue
            val = -0.5 if neg else 0.55
            score += val
            weight_sum += abs(val)
        elif tok in bear_set:
            if _resume_ctx and tok in ("halt", "halted", "suspend", "suspended", "outage", "exit", "exits"):
                continue
            if tok in ("denies", "denied"):
                continue  # negation verb handled via pre_neg window on its object
            val = 0.45 if neg else -0.55
            score += val
            weight_sum += abs(val)

    if weight_sum <= 1e-9:
        return 0.0
    return round(max(-1.0, min(1.0, score / max(0.85, weight_sum))), 3)


def source_reliability(source: str) -> float:
    s = (source or "").lower()
    if any(t in s for t in NEWS_TOP_SOURCES):
        return NEWS_RELIABILITY_TOP
    if any(m in s for m in NEWS_MID_SOURCES):
        return NEWS_RELIABILITY_MID
    return NEWS_RELIABILITY_LOW


def impact_score(category: str, sentiment: float, age_minutes: float,
                 reliability: float) -> float:
    """Impact_Score(n) = Category_Weight * Sentiment * Freshness * Reliability.

    Uses category-specific decay half-lives (macro/geo/regulatory: 12h,
    institutional/protocol/structure: 6h, sentiment: 45m) so major events
    never vanish to 0.000 within an hour.
    """
    cat = NEWS_CATEGORIES.get(category) or NEWS_CATEGORIES["sentiment"]
    hl = float(cat.get("half_life_min") or 60.0)
    freshness = 0.5 ** (max(0.0, age_minutes) / max(1.0, hl))
    return cat["weight"] * sentiment * freshness * reliability


def tf_impact(score: float, duration: int, tf: str) -> float:
    """Section 7 timeframe distribution: TF receives the score scaled by
    min(1, tf_minutes / duration), only when duration covers that TF."""
    tf_min = TIMEFRAMES[tf]["minutes"]
    if duration < tf_min:
        return 0.0
    return score * min(1.0, tf_min / duration)


class NewsSystem:
    def __init__(self, now: float | None = None) -> None:
        self.ready = False
        self._t0 = now if now is not None else time.time()
        self.items: list[dict[str, Any]] = []
        self._rng = random.Random(49507)
        self._last_poll = 0.0
        self.source = "offline"
        self._fingerprints: dict[str, float] = {}   # fp -> first ts
        self.source_stats: dict[str, dict] = {}     # heartbeat per source
        # docs11 §4 evaluation state (pure arithmetic, no network)
        self.filtered = 0                           # all-asset relevance 0
        self.filtered_examples: list[str] = []
        self._theme_arrival: dict[str, float] = {}  # theme -> last arrival
        self._theme_streak: dict[str, float] = {}   # theme -> streak start
        self._theme_count: dict[str, int] = {}      # theme -> k since reset
        self._counted_heads: list[set] = []         # token sets (novelty)
        self.tape_accel: dict[str, float] = {}
        self.last_emergency: dict[str, float] = {}
        # docs11 §3: NewsAPI plan + key ring (3 slots) + conditional GET
        self.api_keys: list[str] = []
        self.key_slot: int = 0
        self.plan: str = _os.environ.get("NEWSAPI_PLAN", "auto")  # auto/free/paid
        self._etag: dict[str, tuple[str, str]] = {}   # url -> (etag, last-mod)
        self._load_keyring()
        self.emergency_history: list[dict] = []
        self.stats_bugs: list[dict] = []      # symbol -> accel (SMD)
        self._niv_hist: dict[str, list] = {}        # symbol -> [(ts, niv)]
        self.last_eval: dict[str, dict] = {}        # symbol -> evaluate()
        # Multi-feed 5s live RSS rotation state
        self._rss_cursor: int = 0
        self._rss_last_try: dict[str, float] = {}
        self._rss_urls_seen: dict[str, dict] = {}
        self._rss_thread_started: bool = False
        self._rss_stop = False
        self.last_cycle_ts: float = 0.0
        self.filtered_low_impact: int = 0
        self.dupes_merged: int = 0

    _LOW_IMPACT_PATTERNS = (
        "price prediction", "could hit $", "could reach $", "top 3 ", "top 5 ", "top 10 ",
        "3 coins to", "5 coins to", "altcoins to watch", "meme coin to", "memecoin to",
        "here's why", "how to buy", "best crypto wallet", "sponsored", "press release",
        "giveaway", "airdrop guide", "quiz:", "horoscope", "daily recap", "morning briefing",
        "weekly wrap", "weekend read", "podcast:", "video:", "watch live", "what $100 invested", "if you had invested", "what $1,000 invested", "would be worth",
    )

    @staticmethod
    def _norm_url(raw_url: str) -> str:
        from urllib.parse import urlsplit, urlunsplit
        u = str(raw_url or "").strip()
        if not u:
            return ""
        try:
            sp = urlsplit(u)
            return urlunsplit((sp.scheme.lower(), sp.netloc.lower(), sp.path.rstrip("/"), "", ""))
        except Exception:
            return u.split("?")[0].rstrip("/").lower()

    @classmethod
    def _is_low_impact_fluff(cls, headline: str, category: str) -> bool:
        low = (headline or "").lower()
        if any(pat in low for pat in cls._LOW_IMPACT_PATTERNS):
            return True
        if len(low.split()) < 4:
            return True
        return False

    # -- lifecycle ----------------------------------------------------------
    def initialize(self) -> None:
        self.ready = True
        if _os.environ.get("P11_ALLOW_SIM", "").strip().lower() in ("1", "true", "yes"):
            self._seed()
            self.source = "seed"
        self.refresh()
        is_pytest = bool(_os.environ.get("PYTEST_CURRENT_TEST"))
        no_live_rss = _os.environ.get("P11_NO_LIVE_RSS", "").strip().lower() in ("1", "true", "yes")
        if not is_pytest and not no_live_rss:
            if not any(not it.get("synthetic") for it in self.items):
                self.poll_rss_step(max_feeds=6, force=True, timeout=5.0)
            self.start_live_rss_loop()

    def start_live_rss_loop(self) -> None:
        """Background daemon cycling NEWS_RSS_FEEDS every NEWS_LIVE_CYCLE_SECONDS (5s)."""
        if self._rss_thread_started:
            return
        if _os.environ.get("PYTEST_CURRENT_TEST") or _os.environ.get("P11_NO_LIVE_RSS", "").strip() in ("1", "true"):
            return
        import threading
        self._rss_thread_started = True
        self._rss_stop = False

        def _loop() -> None:
            while not self._rss_stop:
                try:
                    self.poll_rss_step(max_feeds=3, force=False, timeout=5.0)
                except Exception as _sexc:
                    _silence_rec("news:620", _sexc)
                time.sleep(max(3.0, float(NEWS_LIVE_CYCLE_SECONDS)))

        t = threading.Thread(target=_loop, name="p11-rss-5s", daemon=True)
        t.start()

    def _fetch_one_rss(self, name: str, url: str, timeout: float = 6.0, opener=None) -> tuple[int, int, str | None]:
        """Fetch and ingest a single RSS/Atom feed with ETag/If-Modified-Since conditional GET."""
        import html as _html
        import urllib.error
        import urllib.request
        import xml.etree.ElementTree as ET
        from email.utils import parsedate_to_datetime as _parse_rfc822

        st = self.source_stats.setdefault(
            name, {"ok": 0, "dupes": 0, "errors": 0, "last_ok": 0.0, "tier": source_tier(name), "tier_label": TIER_LABEL.get(source_tier(name), "BRONZE")})
        st["tier"] = source_tier(name)
        st["tier_label"] = TIER_LABEL.get(st["tier"], "BRONZE")
        now = time.time()
        self._rss_last_try[name] = now
        try:
            if opener is not None:
                raw = opener(url, timeout)
            else:
                headers = {"User-Agent": "Mozilla/5.0 (compatible; P11-Trader/2.0; +rss)"}
                etag, last_mod = self._etag.get(url, ("", ""))
                if etag:
                    headers["If-None-Match"] = etag
                if last_mod:
                    headers["If-Modified-Since"] = last_mod
                req = urllib.request.Request(url, headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as r:
                        raw = r.read()
                        ne = r.headers.get("ETag") or ""
                        nl = r.headers.get("Last-Modified") or ""
                        if ne or nl:
                            self._etag[url] = (ne, nl)
                except urllib.error.HTTPError as he:
                    if he.code == 304:
                        st["last_ok"] = now
                        st["not_modified"] = int(st.get("not_modified") or 0) + 1
                        return 0, 0, None
                    raise
            root = ET.fromstring(raw)
            items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            got_src = 0
            rel_src = source_reliability(name)
            for el in items[:25]:
                title_el = (el.find("title")
                            if el.find("title") is not None
                            else el.find("{http://www.w3.org/2005/Atom}title"))
                headline = _html.unescape(
                    (title_el.text or "").strip() if title_el is not None else ""
                )
                if not headline:
                    continue
                link_el = el.find("link")
                if link_el is None:
                    link_el = el.find("{http://www.w3.org/2005/Atom}link")
                link_url = ""
                if link_el is not None:
                    link_url = (link_el.get("href") or link_el.text or "").strip()
                pub_el = None
                for tag in (
                    "pubDate",
                    "{http://www.w3.org/2005/Atom}published",
                    "{http://www.w3.org/2005/Atom}updated",
                    "{http://purl.org/dc/elements/1.1/}date",
                ):
                    cand = el.find(tag)
                    if cand is not None and (cand.text or "").strip():
                        pub_el = cand
                        break
                pub_ts = None
                if pub_el is not None and pub_el.text:
                    raw_dt = pub_el.text.strip()
                    try:
                        pub_ts = _parse_rfc822(raw_dt).timestamp()
                    except Exception:
                        pub_ts = _parse_ts(raw_dt)
                pub_missing = pub_ts is None or pub_ts <= 0
                ts_use = now if pub_missing else min(now, float(pub_ts))
                cat = classify_category(headline)
                sent = sentiment_score(headline)
                syms = [s for s in SYMBOL_ORDER if relevance(s, headline) > 0.0]
                if self._append({
                    "headline": headline,
                    "url": link_url,
                    "category": cat,
                    "sentiment": sent,
                    "reliability": rel_src,
                    "source": name,
                    "symbols": syms,
                    "ts": ts_use,
                    "pub_time_missing": pub_missing,
                    "synthetic": False,
                }):
                    got_src += 1
            st["ok"] = int(st.get("ok") or 0) + got_src
            st["last_ok"] = now
            st["backoff_level"] = 0
            st.pop("cooldown_until", None)
            st.pop("last_error", None)
            return got_src, 0, None
        except Exception as exc:  # noqa: BLE001
            st["errors"] = int(st.get("errors") or 0) + 1
            msg = f"{type(exc).__name__}: {str(exc)[:80]}"
            st["last_error"] = msg
            if "429" in msg or "403" in msg:
                st["dropped_429"] = int(st.get("dropped_429") or 0) + 1
                lvl = min(5, int(st.get("backoff_level") or 0) + 1)
                st["backoff_level"] = lvl
                st["cooldown_until"] = now + (180.0 * lvl)
            return 0, 1, msg

    def poll_rss_step(self, max_feeds: int = 3, *, force: bool = False, timeout: float = 5.0, opener=None) -> dict:
        """Rotate through NEWS_RSS_FEEDS respecting per-feed cooldowns & 429 backoff."""
        now = time.time()
        self.last_cycle_ts = now
        feeds = list(NEWS_RSS_FEEDS)
        n = len(feeds)
        added = 0
        errors = 0
        polled: list[str] = []
        tried = 0
        while tried < n and len(polled) < max_feeds:
            name, url, cd = feeds[self._rss_cursor % n]
            self._rss_cursor = (self._rss_cursor + 1) % n
            tried += 1
            st = self.source_stats.get(name) or {}
            if not force:
                if float(st.get("cooldown_until") or 0.0) > now:
                    continue
                if (now - float(self._rss_last_try.get(name) or 0.0)) < float(cd):
                    continue
            a, e, _ = self._fetch_one_rss(name, url, timeout=timeout, opener=opener)
            added += a
            errors += e
            polled.append(name)
        if added > 0 and self.source in ("offline", "seed", "sim"):
            self.source = "rss"
        self.items = [it for it in self.items if (now - float(it.get("ts") or now)) / 60.0 < NEWS_AGGREGATE_WINDOW]
        return {"ok": len(polled) > 0, "polled": polled, "added": added, "errors": errors, "source": self.source}

    def fetch_rss_feeds(self, timeout: float = 8.0, opener=None) -> dict:
        """Fetch all configured keyless crypto/macro/gold RSS/Atom feeds (zero fake data)."""
        now = time.time()
        self.last_cycle_ts = now
        added = 0
        errors = 0
        for name, url, _cd in NEWS_RSS_FEEDS:
            st = self.source_stats.get(name) or {}
            if opener is None and float(st.get("cooldown_until") or 0.0) > now:
                continue
            a, e, _ = self._fetch_one_rss(name, url, timeout=timeout, opener=opener)
            added += a
            errors += e
        if added > 0 and self.source in ("offline", "seed", "sim"):
            self.source = "rss"
        return {"ok": added > 0, "added": added, "errors": errors, "feeds_total": len(NEWS_RSS_FEEDS), "source": self.source}

    def brain_shock_inputs(self, symbol: str) -> tuple[float, float]:
        """Return (dopamine_surprise, octopamine_stress) from live non-synthetic news."""
        now = time.time()
        live = [it for it in self.items
                if not it.get("synthetic")
                and not self._expired(it, now)
                and symbol in (it.get("symbols") or ())]
        if not live:
            return 0.0, 0.0
        pols = [float(it.get("sentiment") or 0.0) for it in live[-12:]]
        dopa = max(-1.0, min(1.0, sum(pols) / max(1, len(pols))))
        stress = max(0.0, min(1.0, sum(abs(p) for p in pols) / 4.0))
        return round(dopa, 4), round(stress, 4)

    def _seed(self) -> None:
        now = time.time()
        self.items = []
        for headline, cat, sent, age, syms in _SEED:
            category = NEWS_CATEGORIES.get(cat)
            if category is None:
                cat_key = classify_category(headline)
            else:
                cat_key = cat
            self._append({
                "headline": headline,
                "category": cat_key,
                "sentiment": sent,
                "reliability": NEWS_RELIABILITY_MID,
                "source": "seed",
                "symbols": list(syms),
                "ts": now - age * 60.0,
            })

    @staticmethod
    def _fingerprint(headline: str) -> str:
        """Normalised title (advice C-5): repeats keep first timestamp."""
        return " ".join(headline.lower().split())[:120]

    @staticmethod
    def _title_tokens(headline: str) -> frozenset[str]:
        import re as _re
        alias = {
            "btc": "bitcoin", "eth": "ethereum", "ether": "ethereum",
            "sol": "solana", "microstrategy": "strategy", "xau": "gold",
            "bullion": "gold", "fomc": "fed", "federal": "fed",
        }
        stop = {
            "the", "a", "an", "of", "to", "in", "on", "for", "and", "or",
            "is", "are", "as", "by", "at", "with", "after", "amid", "says",
            "over", "from", "into", "about", "that", "this", "will", "new",
        }
        return frozenset(alias.get(w, w) for w in _re.findall(r"[a-z0-9]+", (headline or "").lower()) if len(w) > 2 and w not in stop)

    def _find_fuzzy_match(self, headline: str, url: str, now: float, window_s: float = 86400.0) -> dict | None:
        """Find existing story covering the same event (URL or token overlap)."""
        nurl = self._norm_url(url)
        if nurl and nurl in self._rss_urls_seen:
            cand = self._rss_urls_seen[nurl]
            if abs(now - float(cand.get("ts") or 0.0)) <= window_s:
                return cand
        toks = self._title_tokens(headline)
        if len(toks) < 3:
            return None
        for prev in reversed(self.items[-180:]):
            if abs(now - float(prev.get("ts") or 0.0)) > window_s:
                continue
            ptoks = self._title_tokens(str(prev.get("headline") or ""))
            if len(ptoks) < 3:
                continue
            inter = len(toks & ptoks)
            union = len(toks | ptoks)
            overlap = inter / min(len(toks), len(ptoks))
            if (union > 0 and (inter / union) >= 0.54) or (inter >= 4 and overlap >= 0.70):
                return prev
        return None

    def _is_fuzzy_dupe(self, headline: str, now: float, window_s: float = 21600.0) -> bool:
        return self._find_fuzzy_match(headline, "", now, window_s=window_s) is not None

    def _append(self, item: dict[str, Any]) -> bool:
        """False when irrelevant, low-impact fluff, or duplicate (cross-source dupes corroborate!)."""
        now = time.time()
        enrich_item(item)
        if "reliability" not in item or item.get("reliability") is None:
            item["reliability"] = source_reliability(str(item.get("source") or ""))
        item.setdefault("corroboration_count", 1)
        item.setdefault("corroborated_by", [str(item.get("source") or "?")])
        rb = item.get("relevance_by_asset") or {}
        if not item.get("synthetic") and all(v == 0.0 for v in rb.values()):
            self.filtered += 1
            head = str(item.get("headline") or "")[:90]
            if head not in self.filtered_examples:
                self.filtered_examples = (self.filtered_examples + [head])[-3:]
            st = self.source_stats.setdefault(item.get("source", "?"),
                                              {"ok": 0, "dupes": 0,
                                               "errors": 0, "last_ok": 0.0})
            st["filtered"] = st.get("filtered", 0) + 1
            return False
        if not item.get("synthetic") and self._is_low_impact_fluff(
            str(item.get("headline") or ""), str(item.get("category") or "")
        ):
            self.filtered_low_impact += 1
            self.filtered += 1
            st = self.source_stats.setdefault(item.get("source", "?"),
                                              {"ok": 0, "dupes": 0,
                                               "errors": 0, "last_ok": 0.0})
            st["filtered"] = st.get("filtered", 0) + 1
            return False
        fp = self._fingerprint(str(item.get("headline") or ""))
        first = self._fingerprints.get(fp)
        is_exact_dupe = first is not None and now - first < 600.0
        if is_exact_dupe:
            st = self.source_stats.setdefault(item.get("source", "?"),
                                              {"ok": 0, "dupes": 0,
                                               "errors": 0, "last_ok": 0.0})
            st["dupes"] += 1
            return False
        if (first is None) and (not item.get("synthetic")):
            item_ts = float(item.get("ts") or now)
            match = self._find_fuzzy_match(str(item.get("headline") or ""), str(item.get("url") or ""), item_ts)
            if match is not None:
                src = str(item.get("source") or "?")
                cby = list(match.get("corroborated_by") or [str(match.get("source") or "?")])
                if src not in cby:
                    cby.append(src)
                    match["corroborated_by"] = cby
                    match["corroboration_count"] = len(cby)
                    match["reliability"] = min(1.0, round(float(match.get("reliability") or 0.4) + 0.15, 2))
                    if len(cby) >= 3 and int(match.get("tier") or 3) > 1:
                        match["tier"] = 1
                        match["tier_label"] = "GOLD"
                    elif len(cby) >= 2 and int(match.get("tier") or 3) > 2:
                        match["tier"] = 2
                        match["tier_label"] = "SILVER"
                self.dupes_merged += 1
                st = self.source_stats.setdefault(src, {"ok": 0, "dupes": 0, "errors": 0, "last_ok": 0.0})
                st["dupes"] += 1
                return False
        self._fingerprints[fp] = now
        nurl = self._norm_url(str(item.get("url") or ""))
        if nurl:
            self._rss_urls_seen[nurl] = item
            if len(self._rss_urls_seen) > 1200:
                self._rss_urls_seen.pop(next(iter(self._rss_urls_seen)), None)
        dur = NEWS_CATEGORIES[item["category"]]["duration"]
        item["duration"] = dur
        item["arrival_impact"] = impact_score(
            item["category"], item["sentiment"], 0.0, item["reliability"]
        )
        st = self.source_stats.setdefault(item.get("source", "?"),
                                          {"ok": 0, "dupes": 0, "errors": 0,
                                           "last_ok": 0.0})
        st["ok"] += 1
        st["last_ok"] = now
        # novelty clock (docs11 §4.5): k-th distinct headline on a theme
        # since a 90-minute gap; a new gap resets the theme to full weight
        th = item.get("theme")
        if th:
            last = self._theme_arrival.get(th, 0.0)
            if now - last > 5400.0:                 # 90-min gap -> reset
                self._theme_count[th] = 0
                self._theme_streak[th] = now
            self._theme_arrival[th] = now
            self._theme_count[th] = self._theme_count.get(th, 0) + 1
            item["theme_k"] = self._theme_count[th]
        else:
            item["theme_k"] = 1
        self._counted_heads.append(
            (float(item.get("ts") or now),
             set(str(item.get("headline") or "").lower().split()),
             id(item), len(self._counted_heads)))
        if len(self._counted_heads) > 400:
            self._counted_heads = self._counted_heads[-400:]
        self.items.append(item)
        return True

    def refresh(self, ) -> None:
        """Drop expired items, poll the live source when configured, and top
        up the simulated stream (backup source) so live demos keep moving."""
        now = time.time()
        self.items = [
            it for it in self.items
            if (now - it["ts"]) / 60.0 < NEWS_AGGREGATE_WINDOW
        ]
        if (self.api_keys or NEWS_API_KEY) and \
                now - self._last_poll >= self._poll_interval():
            self._last_poll = now
            self._poll_newsapi(now)
        # keep the feed stocked: the UI must never show an empty table
        if self.source != "newsapi":
            by_sym: dict[str, int] = {}
            for it in self.items:
                for sym in it.get("symbols", []):
                    by_sym[sym] = by_sym.get(sym, 0) + 1
            # Fill each configured asset's minimum independently. A random
            # asset draw could leave one symbol under-covered after 24 tries,
            # and counting `items[-1]` after a dedupe could count a stale row.
            if _os.environ.get("P11_ALLOW_SIM", "").strip().lower() not in ("1", "true", "yes"):
                return
            for _ in range(max(100, 20 * len(SYMBOL_ORDER))):
                missing = [s for s in SYMBOL_ORDER if by_sym.get(s, 0) < 3]
                if not missing:
                    break
                target = min(missing, key=lambda s: by_sym.get(s, 0))
                before = len(self.items)
                self._sim_tick(now, force=True, symbol=target)
                if len(self.items) > before:
                    for sym in self.items[-1].get("symbols", []):
                        by_sym[sym] = by_sym.get(sym, 0) + 1
            # CONTINUOUS STREAM (user request): drip one fresh headline
            # roughly every 8 s while the ticker calls us every 4 s — the
            # News tab keeps receiving items without anyone pressing
            # refresh. Rate-limited so the 600 s dedupe and the
            # evaluation layer stay meaningful.
            youngest = max((float(it.get("ts") or 0) for it in self.items),
                           default=0.0)
            recent_n = sum(1 for it in self.items
                           if now - float(it.get("ts") or 0) < 300.0)
            if now - youngest > 8.0 and recent_n < 40:
                self._sim_tick(now, force=True)

    # -- live source (docs11 §3 ingest layer) -------------------------------
    def _load_keyring(self) -> None:
        """Up to 3 slots: NEWSAPI_KEYS env (comma), then data/keyring.json,
        then the legacy single NEWS_API_KEY. Slots rotate on 429/401."""
        keys: list[str] = []
        env = _os.environ.get("NEWSAPI_KEYS", "")
        keys += [k.strip() for k in env.split(",") if k.strip()]
        try:
            kr = Path(__file__).resolve().parent.parent / "data" / "keyring.json"
            if kr.exists():
                data = _json.loads(kr.read_text())
                if isinstance(data, list):
                    keys += [str(k) for k in data if k][: 3 - len(keys)]
        except Exception as _sexc:
            _silence_rec("news:1017", _sexc)
        if not keys and NEWS_API_KEY:
            keys = [NEWS_API_KEY]
        self.api_keys = keys[:3]

    def _key(self) -> str:
        if not self.api_keys:
            return NEWS_API_KEY or ""
        return self.api_keys[self.key_slot % len(self.api_keys)]

    def _rotate_key(self) -> None:
        if len(self.api_keys) > 1:
            self.key_slot = (self.key_slot + 1) % len(self.api_keys)

    def _backoff(self, name: str, reset_s: float | None = None) -> float:
        """docs11 §3.3 — exponential 60 s → 3000 s, unless the response
        carries a rate-limit reset (then honour it exactly)."""
        st = self.source_stats.setdefault(
            name, {"ok": 0, "dupes": 0, "errors": 0, "last_ok": 0.0})
        level = int(st.get("backoff_level") or 0) + 1
        st["backoff_level"] = level
        wait = reset_s if reset_s else min(3000.0, 60.0 * (2 ** level))
        st["cooldown_until"] = time.time() + wait
        return wait

    def _poll_interval(self) -> float:
        """Paid = 60 s, free = 900 s (docs11 §3.2); unknown starts at the
        free cadence and adapts the moment a limit header proves the plan."""
        if self.plan == "paid":
            return 60.0
        if self.plan == "free":
            return 900.0
        return float(_os.environ.get("NEWS_POLL_SECONDS", "900"))

    def _http_get(self, url: str, params: dict, name: str):
        """Named UA + conditional GET + 429/426/401 handling. Returns the
        httpx response, or None when the source is cooling down."""
        import httpx
        headers = {
            # docs11 §3.4: an honest, identifiable browser-style UA
            "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
            "Accept": "application/json",
        }
        cached = self._etag.get(url)
        if cached:
            if cached[0]:
                headers["If-None-Match"] = cached[0]
            if cached[1]:
                headers["If-Modified-Since"] = cached[1]
        params = dict(params or {})
        params["apiKey"] = self._key()
        try:
            resp = httpx.get(url, params=params, headers=headers, timeout=8.0)
        except Exception:
            st = self.source_stats.setdefault(
                name, {"ok": 0, "dupes": 0, "errors": 0, "last_ok": 0.0})
            st["errors"] = int(st.get("errors") or 0) + 1
            return None
        st = self.source_stats.setdefault(
            name, {"ok": 0, "dupes": 0, "errors": 0, "last_ok": 0.0})
        if resp.status_code == 304:
            st["not_modified"] = int(st.get("not_modified") or 0) + 1
            return resp
        if resp.status_code == 429:
            st["dropped_429"] = int(st.get("dropped_429") or 0) + 1
            st["last_429"] = time.time()
            reset_s = None
            try:
                remaining = resp.headers.get("X-RateLimit-Remaining")
                if remaining is not None and int(remaining) == 0:
                    if self.plan == "auto":
                        limit = int(resp.headers.get("X-RateLimit-Limit") or 0)
                        self.plan = "free" if limit and limit <= 100 else "paid"
                    reset = resp.headers.get("X-RateLimit-Reset")
                    if reset and int(reset) > 0:
                        reset_s = max(0.0, int(reset) - time.time())
            except Exception as _sexc:
                _silence_rec("news:1095", _sexc)
            self._backoff(name, reset_s)
            self._rotate_key()
            return resp
        if resp.status_code == 426:
            # plan-limited: the source itself says upgrade required
            st["plan_limited"] = True
            st["cooldown_until"] = time.time() + 3600.0
            return resp
        if resp.status_code in (401, 403):
            st["bad_key"] = True
            self._rotate_key()
            return resp
        # remember validators for the next conditional GET
        self._etag[url] = (resp.headers.get("ETag") or "",
                           resp.headers.get("Last-Modified") or "")
        if resp.status_code == 200 and self.plan == "auto":
            try:
                limit = int(resp.headers.get("X-RateLimit-Limit") or 0)
                if limit:
                    self.plan = "free" if limit <= 100 else "paid"
            except Exception as _sexc:
                _silence_rec("news:1117", _sexc)
        return resp

    def _poll_newsapi(self, now: float) -> None:
        try:                                   # pragma: no cover - external
            name = "newsapi"
            st = self.source_stats.get(name) or {}
            if float(st.get("cooldown_until") or 0.0) > now:
                return                          # backing off — no request
            resp = self._http_get(
                NEWS_API_URL,
                {"q": NEWS_QUERY, "pageSize": 30, "sortBy": "publishedAt",
                 "language": "en"},
                name,
            )
            if resp is None or resp.status_code == 304:
                return
            if resp.status_code != 200:
                return
            data = resp.json()
            if data.get("status") != "ok":
                return
            for art in data.get("articles", []):
                title = art.get("title") or ""
                if not title:
                    continue
                source = ((art.get("source") or {}).get("name") or "")
                ts = _parse_ts(art.get("publishedAt")) or now
                self._append({
                    "headline": title,
                    "category": classify_category(title),
                    "sentiment": sentiment_score(
                        title, (art.get("description") or "")
                    ),
                    "reliability": source_reliability(source),
                    "source": source,
                    "symbols": _symbol_tags(title),
                    "ts": ts,
                })
            self.source = "newsapi"
        except Exception:
            self.source = self.source or "sim"

    # -- backup source: deterministic simulator -----------------------------
    def _sim_tick(self, now: float, force: bool = False,
                  symbol: str | None = None) -> None:
        if _os.environ.get("P11_ALLOW_SIM", "").strip().lower() not in ("1", "true", "yes"):
            return
        # roughly one new headline every 1.5 minutes on average (forced when
        # the feed runs thin so the News tab is never empty)
        if not force and self._rng.random() > 0.12:
            return
        cat = self._rng.choice(list(NEWS_CATEGORIES))
        tier = self._rng.random()
        rel = (NEWS_RELIABILITY_TOP if tier > 0.75 else
               NEWS_RELIABILITY_MID if tier > 0.35 else
               NEWS_RELIABILITY_LOW)
        src = self._rng.choice(
            ["Reuters", "CoinDesk", "CryptoBlog", "forum-post", "X feed",
             "Bloomberg", "The Block"]
        )
        sym = symbol if symbol in SYMBOL_ORDER else self._rng.choice(SYMBOL_ORDER)
        _tpl = _SIM_TEMPLATES[cat][self._rng.randrange(
            len(_SIM_TEMPLATES[cat])
        )]
        headline = _tpl.format(s=sym)
        # Phase-4: a synthetic headline's sign is the sign of its WORDING.
        # The old code drew sentiment uniformly at random, so an "outage"
        # headline could score +0.08 and "caution" +0.39.
        pol = _SIM_POLARITY_ASSET.get((_tpl, sym), _SIM_POLARITY.get(_tpl, 0.0))
        sent = round(pol * self._rng.uniform(0.5, 1.0), 2)
        self.source = "sim"
        self._append({
            "headline": headline,
            "category": cat,
            "sentiment": sent,
            "reliability": rel,
            "source": src,
            "symbols": [sym],
            "ts": now,
            # A generated headline attributed to "Reuters" is still a
            # generated headline. Without this flag the sim fed tier-1
            # looking items into the critical-event detector, which fired a
            # genuine emergency re-lock every 60 s (60 s cooldown) on all
            # four 1-minute windows — i.e. trades changed mid-window
            # because the demo's own random news said so.
            "synthetic": True,
            "simulated": True,
        })

    # -- reads --------------------------------------------------------------
    @staticmethod
    def _expired(item: dict[str, Any], now: float) -> bool:
        """Whether an item is past its declared category lifetime.

        ``_live_items`` deliberately retains the wider aggregate window so
        the feed can still display a just-expired headline and label it as
        such.  Decision paths must use this narrower predicate: an expired
        row is audit evidence, not a vote.
        """
        age_min = max(0.0, (now - float(item.get("ts") or now)) / 60.0)
        duration = item.get("duration")
        if duration is None:
            category = NEWS_CATEGORIES.get(str(item.get("category") or ""), {})
            duration = category.get("duration")
        # Unenriched display/test rows have no declared lifetime.  Production
        # ingestion adds one in _append(); absence must not mean "expired at
        # birth", and this helper must not invent a category lifetime.
        if duration is None or float(duration) <= 0.0:
            return False
        return age_min >= float(duration)

    def _live_items(self) -> list[dict[str, Any]]:
        now = time.time()
        return [
            it for it in self.items
            if 0.0 <= (now - it["ts"]) / 60.0 < NEWS_AGGREGATE_WINDOW
        ]

    def stats(self) -> dict[str, Any]:
        """Honesty stats for the news pipe (advice item 6): per-source
        heartbeats + dupe counter. Used by NIV + the UI source table."""
        now = time.time()
        per_hour: dict[str, float] = {}
        for it in self.items:
            src = str(it.get("source") or "?")
            if now - float(it.get("ts") or 0) <= 3600:
                per_hour[src] = per_hour.get(src, 0.0) + 1.0
        return {
            "sources": {k: dict(v) for k, v in self.source_stats.items()},
            "items_per_hour": {k: round(v, 1) for k, v in per_hour.items()},
            "dupes": sum(v.get("dupes", 0) for v in self.source_stats.values()),
            "items": len(self.items),
            "critical_fired": len(getattr(self, "_critical_fired", {}) or {}),
        }

    # critical-event vocabulary: WHOLE-WORD match + the headline must also
    # name a market term + ≤10 min old + fire once per fingerprint (B-2:
    # substring "war" fired on "warning"/"forward" and broke locks hourly)
    _CRITICAL_WORDS = ("war", "hack", "ban", "halt", "attack", "sanctions",
                       "collapse", "depeg", "exploit", "invasion", "outage",
                       "default")
    # A critical headline must ALSO name a market term to fire. Keep this in
    # sync with the five active assets: PAXG was restored, so gold-specific
    # emergencies must not be silently withheld while SOL emergencies work.
    _MARKET_TERMS = ("bitcoin", "btc", "eth", "bnb", "sol", "solana",
                     "paxg", "gold", "bullion", "xau",
                     "exchange", "etf", "fed", "rate", "sec", "binance",
                     "coinbase", "market", "price")

    def critical(self, symbol: str, within_min: float = 30.0,
                 include_synthetic: bool = False) -> list[dict]:
        """docs11 §4.4 — recent tier-1/2 headlines carrying this asset
        (recency window in minutes, chosen by the caller).

        SYNTHETIC items are excluded by default: a simulated/seed headline
        must never be able to re-lock a real trade. They used to pass (the
        sim source carries a high reliability), so the engine's own random
        news generator fired an emergency re-lock every 60 s — the "trades
        keep changing mid-window" report. Pass include_synthetic=True for
        display lists only, which carry the `synthetic` flag per item.
        """
        now = time.time()
        return [it for it in self._live_items()
                if not self._expired(it, now)
                and (include_synthetic or not it.get("synthetic"))
                and (it.get("reliability") or 0.0) >= 0.8
                and float((it.get("relevance_by_asset") or {}).get(symbol, 0.0)) > 0
                and now - float(it.get("ts") or 0) <= within_min * 60.0]

    def _critical_check(self, items: list, now: float) -> dict:
        import re
        fired = getattr(self, "_critical_fired", None)
        if fired is None:
            fired = self._critical_fired = {}
        for it in items:
            head = str(it.get("headline") or "")
            low = head.lower()
            age_min = (now - float(it.get("ts") or 0)) / 60.0
            if self._expired(it, now) or age_min > 10.0:
                continue
            words = set(re.findall(r"[a-z]+", low))
            hit = [w for w in self._CRITICAL_WORDS
                   if w in words or any(m.startswith(w) for m in words)]
            has_market = any(t in low for t in self._MARKET_TERMS)
            if not hit or not has_market:
                continue
            fp = self._fingerprint(head)
            if fp in fired:
                continue                    # fires once per fingerprint
            fired[fp] = now
            self._critical_fired = {k: v for k, v in fired.items()
                                    if now - v < 3600}
            return {"active": True, "headline": head,
                    "word": hit[0], "age_min": round(age_min, 1),
                    "fired_at": now, "source": it.get("source")}
        # NIV-swing trigger (separate from headline trigger, advice §4.1)
        return {"active": False}

    def aggregate(self, symbol: str) -> dict:
        """Signed News Impact Aggregate + per-TF impacts for one asset."""
        now = time.time()
        # Phase-5: synthetic/simulated headlines never score (docs11 §4.7 — the
        # per-horizon layer already says "not scored"). Scoring them here made
        # AGGREGATE IMPACT disagree with PER-HORIZON.
        live = [it for it in self._live_items() if not it.get("synthetic")]
        # Display-only: simulated headlines are listed (flagged synthetic,
        # impact 0) so the table is not empty in simulator mode. They never
        # enter `total`, bull/bear, wsum, impacts, or NIV.
        sim_rows = [it for it in self._live_items()
                    if it.get("synthetic")
                    and symbol in (it.get("symbols") or ())]
        # relevance gate (C-4): candidates carry this symbol; score == 0
        # candidates are DROPPED AND COUNTED. Macro-scored items (≥0.6)
        # reach EVERY asset even when the tag list omits it — that is what
        # the macro set is for; a macro item never silently vanishes.
        candidates = [it for it in live if symbol in (it.get("symbols") or ())]
        dropped = sum(1 for it in candidates
                      if relevance(symbol, str(it.get("headline") or "")) == 0.0)
        mine = [it for it in candidates
                if relevance(symbol, str(it.get("headline") or "")) > 0.0]
        seen = {id(it) for it in mine}
        for it in live:
            if id(it) in seen:
                continue
            if relevance(symbol, str(it.get("headline") or "")) >= 0.6:
                mine.append(it)
        total = 0.0
        bull = 0.0
        bear = 0.0
        rows: list[dict] = []
        impacts = {tf: 0.0 for tf in TF_ORDER}
        n_expired = 0
        active_mine: list[dict] = []
        for it in mine:
            age = (now - it["ts"]) / 60.0
            # Retain expired rows for the audit table, but zero every decision
            # path.  Previously ``count`` said zero while ``value``/CCI still
            # carried the expired headline's decayed score.
            expired = self._expired(it, now)
            if expired:
                n_expired += 1
                score = 0.0
            else:
                active_mine.append(it)
                score = impact_score(
                    it["category"], it["sentiment"], age, it["reliability"]
                )
                total += score
                if score >= 0:
                    bull += score
                else:
                    bear += score
            dur = it["duration"]
            if not expired:
                for tf in TF_ORDER:
                    impacts[tf] += tf_impact(score, dur, tf)
            rows.append({
                # ts MUST survive the repack — without it the table
                # renders Date(0) = 05:30 IST for every row and the feed
                # looks frozen at app-open time (user report)
                "ts": it["ts"],
                "headline": it["headline"],
                "category": it["category"],
                "sentiment": round(it["sentiment"], 3),
                "impact": round(score, 4),
                "duration": dur,
                "age_min": round(age, 1),
                "source": it["source"],
                "url": it.get("url") or "",
                "tier": int(it.get("tier") or source_tier(str(it.get("source") or ""))),
                "tier_label": str(it.get("tier_label") or TIER_LABEL.get(int(it.get("tier") or 3), "BRONZE")),
                "corroboration_count": int(it.get("corroboration_count") or 1),
                "corroborated_by": list(it.get("corroborated_by") or [str(it.get("source") or "?")]),
                "reliability": round(float(it["reliability"]), 2),
                "synthetic": bool(it.get("synthetic")),
            })
        # NIV with resting evidence (advice C-3): divide by (sum|w| + W0)
        # so a single stale headline can never pin the aggregate.
        wsum = sum(abs(impact_score(it["category"], it["sentiment"],
                                    (now - it["ts"]) / 60.0,
                                    it["reliability"]))
                   for it in active_mine) or 0.0
        niv = (max(-1.0, min(1.0, total / (wsum + 0.5)))
               if active_mine else 0.0)
        # cache the resting base so niv_live() never has to call back into
        # aggregate() (that was an infinite recursion on the first sample)
        _nb = getattr(self, "_niv_base", None)
        if _nb is None:
            _nb = self._niv_base = {}
        _nb[symbol] = niv
        total = max(-1.0, min(1.0, total))
        # newest FIRST — the table used to render oldest-on-top so fresh
        # headlines appeared at the bottom (user: 'tilt it')
        for it in sim_rows:
            rows.append({
                "ts": it["ts"], "headline": it["headline"],
                "category": it["category"],
                "sentiment": round(float(it.get("sentiment") or 0.0), 3),
                "impact": 0.0, "duration": it.get("duration"),
                "age_min": round((now - it["ts"]) / 60.0, 1),
                "source": it.get("source"),
                "reliability": it.get("reliability"),
                "synthetic": True,
            })
        rows.sort(key=lambda r: float(r.get("ts") or 0.0), reverse=True)
        agg = {
            # signed Section-7 aggregate (component 100 / override / brains)
            "value": round(total, 4),
            # legacy split view (UI + E17/E20 consumers)
            "bull": round(max(0.0, min(1.0, bull)), 4),
            "bear": round(max(0.0, min(1.0, -bear)), 4),
            "polarity": round(total, 4),
            "count": len(active_mine),
            "expired": n_expired,
            # Phase-5: when this figure was computed. The analysis pass and the
            # news panel call aggregate() at different times, so the timestamp
            # is what makes two readings of the same asset comparable.
            "as_of": round(now, 3),
            "impacts": {tf: round(max(-1.0, min(1.0, impacts[tf])), 4)
                        for tf in TF_ORDER},
            "source": self.source,
            "niv": round(niv, 4),
            # horizon-weighted blend of the four per-TF impacts (guide §5.1)
            # so the card's AGGREGATE figure can never disagree with the
            # TF1..TF4 rows it sits above.
            "aggregate_impact": round(
                sum(impacts[tf] * _TF_HORIZON_WEIGHT.get(tf, 1.0)
                    for tf in TF_ORDER)
                / (sum(_TF_HORIZON_WEIGHT.get(tf, 1.0) for tf in TF_ORDER) or 1.0),
                4),
            "resting_evidence": 0.5,
            "source_count": len({str(it.get("source") or "") for it in live}),
            "active_feeds": len(NEWS_RSS_FEEDS),
            "dupes_merged": int(self.dupes_merged),
            "filtered_low_impact": int(self.filtered_low_impact),
            "cycle_interval_s": int(NEWS_LIVE_CYCLE_SECONDS),
            "last_cycle_ts": round(float(self.last_cycle_ts or now), 3),
            # in-window zeros + ingest-gate drops (N-5): never hidden
            "relevance_dropped": dropped + self.filtered,
            "critical": self._critical_check(live, now),
            "heartbeats": {k: {kk: (round(vv, 1) if isinstance(vv, float) else vv)
                               for kk, vv in v.items()}
                           for k, v in self.source_stats.items()},
            "items": rows,
            "high_impact_items": sorted([r for r in rows if abs(float(r.get("impact") or 0.0)) > 0.005 or int(r.get("tier") or 3) == 1], key=lambda r: (-abs(float(r.get("impact") or 0.0)), int(r.get("tier") or 3)))[:30],
            "_opposing": {"bull": max(0.0, min(1.0, bull)),
                          "bear": max(0.0, min(1.0, -bear))},
            # live decayed NIV + 90 s ring (guide §5.2)
            "live": self.niv_live(symbol),
        }
        agg.update(self.dropped_report())
        agg["relevance_dropped"] = int(agg.get("total_dropped_count", 0))
        return agg

    # ==================================================================
    # docs11 §4 EVALUATION layer — pure arithmetic over the cache, no
    # network. Runs every 4 s (the ticker) and on demand; this is the
    # layer that is actually "alive", not the poller.
    # ==================================================================
    def _novelty(self, item: dict, now: float) -> tuple[float, dict]:
        """(novelty weight, trace) — Jaccard near-dups weigh 0; the k-th
        distinct headline on a theme weighs 1/k; a theme continuously on
        the wire halves every 2 h and resets after a 90-minute gap."""
        head = set(str(item.get("headline") or "").lower().split())
        item_ts = float(item.get("ts") or now)
        dup = False
        # locate my ingestion order by token set (id() can be reused by
        # GC'd seed items, so identity matching is not safe here)
        my_seq = max((seq for _t, hset, _pid, seq in self._counted_heads
                      if hset == head), default=10 ** 9)
        for prev_ts, prev, prev_id, prev_seq in self._counted_heads:
            # chronological: only headlines ingested EARLIER can habituate
            # this one (equal timestamps fall back to ingestion order)
            if (prev_seq >= my_seq or prev_ts > item_ts
                    or not head or not prev or prev == head):
                continue
            j = len(head & prev) / max(1, len(head | prev))
            if j >= 0.6:
                dup = True
                break
        if dup:
            return 0.0, {"reason": "near-duplicate (Jaccard ≥ 0.6)"}
        k = int(item.get("theme_k") or 1)
        base = 1.0 / max(1, k)
        th = item.get("theme")
        habit = 1.0
        if th:
            last = self._theme_arrival.get(th, 0.0)
            streak = self._theme_streak.get(th, now)
            if now - last > 5400.0:
                habit = 1.0                          # 90-min gap -> reset
            else:
                hours = max(0.0, (now - streak) / 3600.0)
                habit = 0.5 ** (hours / 2.0)         # halves every 2 h
        return base * habit, {"k": k, "habituation": round(habit, 4)}

    def evaluate(self, symbol: str, now: float | None = None) -> dict:
        """Per asset × per horizon: impact index (docs11 §4.7), NIV with
        τ_h = W/4 and W₀ = 0.5 (§4.8), SMD = tanh(NIV − tape accel), and
        the top-4 drivers with their full weight traces."""
        now = now if now is not None else time.time()
        accel = float(self.tape_accel.get(symbol, 0.0))
        out: dict[str, Any] = {"symbol": symbol, "evaluated_at": now,
                               "tape_accel": accel, "horizons": {}}
        # Scored layer: real items only (docs11 §4.7 — synthetic coverage is
        # visible in the feed, never in the drivers). Synthetic items are
        # still reported SEPARATELY per horizon as `simulated_*`, so a demo
        # tape shows what the simulator is saying without pretending it is
        # wire copy and without letting it reach a decision: `critical()`
        # ignores them, so they can never fire a lock or a re-lock.
        _by_asset = [
            it for it in self._live_items()
            if not self._expired(it, now)
            and float((it.get("relevance_by_asset") or {}).get(symbol, 0.0)) > 0.0
        ]
        relevant = [it for it in _by_asset if not it.get("synthetic")]
        synthetic_items = [it for it in _by_asset if it.get("synthetic")]
        out["items_scored"] = len(relevant)
        out["simulated_items"] = len(synthetic_items)
        out["coverage_kind"] = (
            "simulated" if synthetic_items and not relevant
            else "mixed" if synthetic_items else
            "live" if relevant else "none")
        out["decision_note"] = (
            "synthetic headlines are listed as simulated_* per horizon; they "
            "can never trigger a lock, a re-lock or a learned theme")
        for tf in TF_ORDER:
            W = TIMEFRAMES[tf]["minutes"]
            halflife = W / 2.0
            tau = W / 4.0
            total = 0.0
            drivers: list[dict] = []
            niv_num = niv_den = 0.0
            newest: list[dict] = []
            for it in relevant:
                age_min = (now - float(it.get("ts") or now)) / 60.0
                cred = float(it.get("credibility") or 0.45)
                rel = float((it.get("relevance_by_asset") or {}).get(symbol, 0.0))
                # skip beyond 12 half-lives of this horizon (docs11 §4.6)
                if age_min > 12.0 * halflife:
                    continue
                novelty, ntrace = self._novelty(it, now)
                mag = float(it.get("magnitude") or 0.3)
                # STAGE-2.5 TWO-PHASE IMPULSE RESPONSE (subsystem-5):
                # a real surprise first DRIFTS — post-event drift, the
                # kernel's half-life stretched ×2.2 while the surprise
                # is fresh, drift span scaled by surprise magnitude
                # (novelty × mag) — and only then FADES at the normal
                # rate (overreaction fade). Small surprises never enter
                # the drift phase (span ~0 → shipped decay, bit-identical
                #); the kernel stays continuous at the phase boundary
                # and monotone in half-life. The phase is recorded on
                # the driver row so the panel shows which side of the
                # response the window is on — no abstention either way.
                _surprise = novelty * max(0.0, mag)
                _drift_span = min(6.0, 14.0 * _surprise)   # minutes
                if age_min <= _drift_span:
                    decay = 0.5 ** (age_min / (halflife * 2.2))
                    _phase = "drift"
                else:
                    _d0 = 0.5 ** (_drift_span / (halflife * 2.2))
                    decay = _d0 * 0.5 ** ((age_min - _drift_span)
                                          / halflife)
                    _phase = "fade"
                signed = float((it.get("impacts") or {}).get(symbol, 0.0))
                contrib = (cred * decay * novelty * mag * signed * rel)
                total += contrib
                drivers.append({
                    "headline": str(it.get("headline"))[:110],
                    "theme": it.get("theme"), "age_min": round(age_min, 1),
                    "novelty": round(novelty, 4), "k": ntrace.get("k"),
                    "habituation": ntrace.get("habituation"),
                    "contribution": round(contrib, 5),
                    "phase": _phase,
                    "synthetic": bool(it.get("synthetic")),
                })
                newest.append(it)
            # NIV: five newest relevant items, τ_h = W/4, W₀ = 0.5
            newest.sort(key=lambda x: -float(x.get("ts") or 0))
            for it in newest[:5]:
                age_min = (now - float(it.get("ts") or now)) / 60.0
                w = (float(it.get("credibility") or 0.45)
                     * rel if (rel := float((it.get("relevance_by_asset") or {}).get(symbol, 0.0))) > 0 else 0.0)
                w *= math.exp(-age_min / max(tau, 1e-9))
                niv_num += float(it.get("sentiment") or 0.0) * w
                niv_den += w
            niv = niv_num / (niv_den + 0.5) if (niv_den + 0.5) > 0 else 0.0
            drivers.sort(key=lambda d: -abs(d["contribution"]))
            # simulation view (display only, never scored)
            _sim_total = 0.0
            _sim_drivers: list[dict] = []
            for it in synthetic_items:
                _age = (now - float(it.get("ts") or now)) / 60.0
                if _age > 12.0 * halflife:
                    continue
                _rel = float((it.get("relevance_by_asset") or {}).get(symbol, 0.0))
                _c = (float(it.get("credibility") or 0.45)
                      * (0.5 ** (_age / halflife))
                      * float(it.get("magnitude") or 0.3)
                      * float((it.get("impacts") or {}).get(symbol, 0.0)) * _rel)
                _sim_total += _c
                _sim_drivers.append({
                    "headline": str(it.get("headline"))[:110],
                    "theme": it.get("theme"), "age_min": round(_age, 1),
                    "impact": round(_c, 5), "source": it.get("source"),
                    "synthetic": True})
            _sim_drivers.sort(key=lambda d: -abs(d["impact"]))
            out["horizons"][tf] = {
                "impact": round(math.tanh(total), 4),
                "niv": round(niv, 4),
                "smd": round(math.tanh(niv - accel), 4),
                "half_life_min": halflife,
                "tau_min": tau,
                "drivers": drivers[:4],
                "n_items": len(drivers),
                "simulated_impact": round(math.tanh(_sim_total), 4),
                "simulated_drivers": _sim_drivers[:4],
                "simulated_n": len(_sim_drivers),
            }
        # NIV history for the sentiment-swing trigger (|ΔNIV| over 90 s)
        hist = self._niv_hist.setdefault(symbol, [])
        hist.append((now, out["horizons"]["tf1"]["niv"]))
        self._niv_hist[symbol] = [h for h in hist if now - h[0] <= 90.0]
        swing = 0.0
        if len(self._niv_hist.get(symbol, [])) >= 2:
            vals = [v for _t, v in self._niv_hist[symbol]]
            swing = abs(vals[-1] - vals[0])
        out["niv_swing_90s"] = round(swing, 4)
        # theme inputs for the learned layer (docs11 §5 path 4)
        theme_inputs: dict[str, float] = {}
        for d in drivers:
            if d["theme"] and not d["synthetic"]:
                theme_inputs[f"news:theme:{d['theme']}"] = round(
                    theme_inputs.get(f"news:theme:{d['theme']}", 0.0)
                    + d["contribution"], 5)
        out["theme_inputs"] = theme_inputs
        # docs11 §4.9 / error N-8: CRITICAL event + sentiment swing
        # triggers an emergency re-lock; >6/hour is a BUG and is rejected.
        crit = self.critical(symbol, max(10.0, TIMEFRAMES["tf1"]["minutes"] / 10.0))
        out["critical_count"] = len(crit)
        trig = None
        if crit and swing > 0.02 and (now - self.last_emergency.get(symbol, 0.0)) > 60.0:
            hour = [t for t in self.emergency_history
                    if t.get("asset") == symbol and now - t.get("ts", 0.0) < 3600.0]
            if len(hour) >= 6:
                self.stats_bugs.append({
                    "at": now, "code": "N-8",
                    "detail": f">6 emergency re-locks in 1 h for {symbol} — BUG"})
            else:
                trig = {"reason": "NEWS_EMERGENCY: " + "; ".join(
                            str(c.get("headline"))[:70] for c in crit[:3]),
                        "niv_swing_90s": swing,
                        "items": [{"source": c.get("source"),
                                   "at": c.get("ts"),
                                   "headline": str(c.get("headline"))[:90]}
                                  for c in crit[:3]],
                        "synthetic": False}
        out["emergency_trigger"] = trig
        self.last_eval[symbol] = out
        return out

    def impact(self, symbol: str, tf: str) -> dict:
        """GET /api/news/impact?asset=&horizon= — index + drivers."""
        ev = self.last_eval.get(symbol) or self.evaluate(symbol)
        h = (ev.get("horizons") or {}).get(tf)
        if h is None:
            return {"ok": False, "error": "unknown horizon"}
        return {"ok": True, "asset": symbol, "horizon": tf, **h,
                "theme_inputs": ev.get("theme_inputs", {}),
                "niv_swing_90s": ev.get("niv_swing_90s", 0.0)}

    def impact_against(self, symbol: str, direction: int) -> float:
        """Opposing news impact magnitude in [0,1] (Extreme Override > 0.8)."""
        value = self.aggregate(symbol)["value"]
        if direction >= 0:
            return max(0.0, -value)
        return max(0.0, value)

    def arrival_minutes_last(self, minutes: int) -> dict[int, float]:
        """Minute epoch -> summed arrival impact score for the last
        `minutes` (P9 hot flags, P21 significant-event counting)."""
        now = time.time()
        cutoff = now - minutes * 60.0
        buckets: dict[int, float] = {}
        for it in self.items:
            if it["ts"] >= cutoff:
                minute = int(it["ts"] // 60) * 60
                buckets[minute] = buckets.get(minute, 0.0) + it["arrival_impact"]
        return buckets

    # ==================================================================
    # docs11 §5 — drop accounting (N-5) and the 90 s live NIV ring
    # ==================================================================
    def dropped_report(self) -> dict:
        """Explicit drop accounting: *what* was thrown away, *how many*,
        *why*. A silent relevance filter was the whole of error N-5 — the
        card showed "0 dropped" while the ingest gate binned half the wire."""
        reasons: dict[str, int] = {}
        total = 0
        for name in sorted(getattr(self, "source_stats", {}) or {}):
            st = self.source_stats[name]
            for key, label in (("dropped_429", "rate limited (429)"),
                               ("filtered", "no crypto relevance"),
                               ("dupes", "duplicate headline")):
                try:
                    n = int(st.get(key) or 0)
                except (TypeError, ValueError):
                    n = 0
                if n:
                    reasons[f"{name}: {label}"] = n
                    total += n
        # Phase-5 count fix: every relevance drop increments BOTH self.filtered
        # and the per-source "filtered" counter, so adding the feed gate on top
        # counted each drop twice (total 4 vs 3 listed). Only the residual that no
        # source attributes is reported as the feed-level gate.
        try:
            feed_gate = int(self.filtered or 0)
        except (TypeError, ValueError):
            feed_gate = 0
        attributed = sum(v for k, v in reasons.items() if k.endswith("no crypto relevance"))
        feed_residual = max(0, feed_gate - attributed)
        if feed_residual:
            reasons["feed-level relevance gate"] = feed_residual
            total += feed_residual
        seen = int(getattr(self, "_dropped_seen", 0) or 0)
        last = max(0, total - seen)
        self._dropped_seen = total
        return {
            "last_dropped_count": last,
            "total_dropped_count": total,
            "dropped_reasons": reasons,
        }

    def niv_live(self, symbol: str) -> dict:
        """90 s-resolution live NIV: base evidence decays geometrically
        between arrivals, and the freshest micro-impulse is added on top
        (guide §5.2). The card plots this instead of a flat snapshot."""
        now = time.time()
        # same relevance gate aggregate() uses — items carry `symbols`
        mine = [it for it in self._live_items()
                if not it.get("synthetic")
                and not self._expired(it, now)
                and symbol in (it.get("symbols") or ())
                and relevance(symbol, str(it.get("headline") or "")) > 0.0]
        last_ts = max((float(it.get("ts") or 0.0) for it in mine), default=0.0)
        dt_min = max(0.0, (now - last_ts) / 60.0) if last_ts else 0.0
        base = float(getattr(self, "_niv_base", {}).get(symbol, 0.0) or 0.0)
        decayed = base * math.exp(-NIV_DECAY_PER_MIN * dt_min)
        impulse = 0.0
        if mine:
            newest = max(mine, key=lambda it: float(it.get("ts") or 0.0))
            age_min = max(0.0, (now - float(newest.get("ts") or now)) / 60.0)
            if age_min <= NIV_IMPULSE_WINDOW_MIN:
                impulse = 0.5 * impact_score(
                    newest.get("category", ""), float(newest.get("sentiment") or 0.0),
                    age_min, float(newest.get("reliability") or 0.5))
        ring = getattr(self, "_niv_ring", None)
        if ring is None:
            ring = self._niv_ring = {}
        pts = ring.setdefault(symbol, [])
        live = max(-1.0, min(1.0, decayed + impulse))
        if not pts and abs(base) > 1e-9:
            # BACKFILL: the ring used to start empty every page load, so the
            # 90 s NIV trace drew one dot (a flat line). Reconstruct the
            # decay curve from the resting base — same model, same units.
            for k in range(13, 0, -1):
                _dtk = dt_min + k * (NIV_RING_STEP_S / 60.0)
                pts.append((now - k * NIV_RING_STEP_S,
                            round(max(-1.0, min(1.0, base * math.exp(
                                -NIV_DECAY_PER_MIN * _dtk))), 4)))
        if not pts or now - float(pts[-1][0]) >= NIV_RING_STEP_S:
            pts.append((now, round(live, 4)))
            del pts[:-NIV_RING_MAX]
        return {
            "niv_base": round(base, 4),
            "niv_live": round(live, 4),
            "niv_decay": round(decayed, 4),
            "niv_impulse": round(impulse, 4),
            "age_min": round(dt_min, 2),
            "ring": [[round(t, 1), v] for t, v in pts],
            "ring_step_s": NIV_RING_STEP_S,
        }

    def status(self) -> dict:
        live = self._live_items()
        return {
            "ready": self.ready,
            "items": len(live),
            "total": len(self.items),
            "source": self.source,
            "categories": len(NEWS_CATEGORIES),
            "filtered": self.filtered,
            "filtered_low_impact": int(self.filtered_low_impact),
            "dupes_merged": int(self.dupes_merged),
            "active_feeds": len(NEWS_RSS_FEEDS),
            "source_count": len({str(it.get("source") or "") for it in live if not it.get("synthetic")}),
            "cycle_interval_s": int(NEWS_LIVE_CYCLE_SECONDS),
            "last_cycle_ts": round(float(self.last_cycle_ts or 0.0), 3),
            "filtered_examples": self.filtered_examples,
            "niv": {sym: self.niv_live(sym) for sym in SYMBOL_ORDER},
            "coverage": self.coverage_string(),
            "sources": self.source_lines(),
            "horizons": {sym: ev.get("horizons")
                         for sym, ev in self.last_eval.items() if ev},
            "emergency_history": self.emergency_history[-10:],
            "plan": self.plan,
            "keys": len(self.api_keys),
            "poll_interval_s": self._poll_interval(),
            # pricing reference (docs11 §3.5): free = 100 req/day,
            # paid ≈ $449/mo — read from the spec at build time, not live
            "price_note": "free 100 req/day (429 cools the quota window); "
                          "paid plan unlimited-ish 60s cadence",
            **self.dropped_report(),
        }

    # ------------------------------------------------------------- docs11 §3.6
    def coverage_string(self) -> str:
        """Honest header, e.g. 'LIVE Reuters CoinDesk · last 15 min 7
        items · 2 topics skipped for no crypto relevance · rate limited
        1 sources'. SEED/SYNTHETIC items never claim to be live (N-2)."""
        now = time.time()
        live, down = [], []
        for name, st in self.source_stats.items():
            cool = float(st.get("cooldown_until") or 0.0)
            src_items = [i for i in self.items if i.get("source") == name]
            if name.lower() == "seed" or (src_items and all(i.get("synthetic") for i in src_items)):
                continue
            if cool > now:
                down.append(name)
            elif now - float(st.get("last_ok") or 0.0) < 300.0:
                live.append(name)
        recent = len([i for i in self.items
                      if now - float(i.get("ts") or 0) < 900.0
                      and not i.get("synthetic")])
        # Phase-5 coverage fix: SEED counts only synthetic/seed items. Older
        # LIVE headlines (>15 min) were mislabelled SEED, so the header claimed
        # synthetic coverage for real wire items.
        seeds = len([i for i in self.items if i.get("synthetic")])
        stale_live = len(self.items) - recent - seeds
        parts = []
        if live:
            parts.append("LIVE " + " ".join(sorted(live)))
        if seeds:
            parts.append(f"SEED x{seeds}")
        parts.append(f"last 15 min {recent} items")
        if stale_live:
            parts.append(f"{stale_live} older live (not in window)")
        if self.filtered:
            parts.append(
                f"{self.filtered} topics skipped for no crypto relevance")
        if down:
            parts.append(f"rate limited {len(down)} sources")
        if not any(not it.get("synthetic") for it in self.items):
            parts.append("coverage: synthetic")
        return " · ".join(parts)

    def source_lines(self) -> list[dict]:
        """Per-source lines for the news card (state + backoff level)."""
        now = time.time()
        out = []
        for name, st in sorted(self.source_stats.items()):
            cool = float(st.get("cooldown_until") or 0.0)
            last_ok = float(st.get("last_ok") or 0.0)
            age = (now - last_ok) if last_ok > 0 else None
            errs = int(st.get("errors") or 0)
            last_err = str(st.get("last_error") or "")
            if cool > now:
                state = "backing off"
            elif name.lower() == "seed":
                state = "seed"
            elif errs > 0 and last_ok <= 0:
                state = "rate_limited" if "429" in last_err else "error"
            elif any(it.get("source") == name for it in self.items) and all(
                it.get("synthetic") for it in self.items if it.get("source") == name
            ):
                state = "sim"
            elif age is not None and age < 300.0:
                state = "live"
            else:
                state = "idle"
            out.append({
                "source": name, "tier": source_tier(name),
                "state": state,
                "cooldown_s": round(max(0.0, cool - now)),
                "backoff_level": int(st.get("backoff_level") or 0),
                "dropped_429": int(st.get("dropped_429") or 0),
                "ok": int(st.get("ok") or 0),
                "dupes": int(st.get("dupes") or 0),
                "filtered": int(st.get("filtered") or 0),
                "errors": errs,
                "last_error": last_err or None,
                "last_ok_age_s": round(age, 1) if age is not None else None,
            })
        return out

    def record_emergency(self, asset: str, lock_id: str, reason: str,
                         old_entry: float, new_entry: float,
                         ok: bool = True) -> dict:
        """Audit row for every emergency re-lock (acceptance 6 / N-8)."""
        row = {"ts": time.time(), "asset": asset, "lock_id": lock_id,
               "reason": reason, "old_entry": old_entry,
               "new_entry": new_entry, "ok": ok}
        self.emergency_history.append(row)
        self.emergency_history = self.emergency_history[-50:]
        if ok:
            self.last_emergency[asset] = row["ts"]
        return row


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _symbol_tags(headline: str) -> list[str]:
    low = headline.lower()
    tags: list[str] = []
    if any(k in low for k in ("bitcoin", "btc", "spot etf")):
        tags.append("BTC")
    if any(k in low for k in ("ethereum", "eth ", "ether")):
        tags.append("ETH")
    if any(k in low for k in ("bnb", "binance")):
        tags.append("BNB")
    if any(k in low for k in ("solana", "sol ", "validator")):
        tags.append("SOL")
    return tags or list(SYMBOL_ORDER)


def _parse_ts(value: Any) -> float | None:      # pragma: no cover - external
    if not value or not isinstance(value, str):
        return None
    try:
        from datetime import datetime, timezone
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        ).astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


_SIM_TEMPLATES: dict[str, list[str]] = {
    "regulatory": [
        "SEC issues guidance on {s} custody rulemaking",
        "Lawmakers propose new tax treatment for {s} staking",
        "Central bank reiterates caution on {s} adoption",
    ],
    "institutional": [
        "Fund manager discloses larger {s} spot position",
        "Bank announces {s} custody service rollout",
        "ETF provider files amended {s} registration",
    ],
    "protocol": [
        "{s} mainnet upgrade activates performance patch",
        "Developers patch vulnerability in {s} contract",
        "{s} network congestion eases after fee spike",
    ],
    "macro": [
        "CPI print lands hot; {s} reacts to rate path shift",
        "Fed minutes point to extended hold; {s} consolidates",
        "GDP beat lifts risk appetite across {s} pairs",
    ],
    "structure": [
        "Exchange reports partial outage in {s} order book",
        "Liquidation cluster cleared in {s} perpetuals",
        "Stablecoin depeg fears pressure {s} liquidity",
    ],
    "sentiment": [
        "Social chatter on {s} spikes to weekly high",
        "Influencer thread on {s} goes viral overnight",
        "Search interest in {s} trends upward",
    ],
    "geopolitical": [
        "New sanctions package complicates {s} flows",
        "Election uncertainty lifts safe-haven {s} demand",
        "Trade tensions resurface; {s} volatility bid",
    ],
}
