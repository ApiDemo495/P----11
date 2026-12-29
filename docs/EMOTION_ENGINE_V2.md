# Emotion Engine V2 — Behavioral Finance & Microstructure Specification

Emotion Engine V2 replaces the legacy correlated `E1–E22` channel set (and its competing `cerc` vs `emotion_composite` scores) with **8 strictly causal behavioral-finance and microstructure families** projected into an **orthogonal 4-axis state space**.

## Non-Negotiable Principles
1. **Strict Causality (Zero Lookahead):** Every reading at bar `t` uses only OHLCV, futures metrics, order-book snapshots, and timestamped news closed at or before `t`. Truncating future bars must leave every historical row bit-identical.
2. **Honest Missingness:** Missing, stale, or spot-only inputs (e.g., `PAXGUSDT` has no USD-M futures OI/funding; uncorrupted `oi_usd` may be absent) emit `status: "unavailable" | "insufficient_data" | "no_event"` with `value: null` and a human-readable `reason`. They are **never** filled with `0.0` or `0.5` disguised as neutral.
3. **One Canonical Score:** Exactly one signed `emotion_composite ∈ [-1, 1]` and one separate unsigned `volatility_stress_score ∈ [0, 1]`. No competing `cerc` summary.
4. **Live Weight Earned Out-of-Sample:** Emotion V2 earns directional fusion weight (`> 0.0`) **only** when purged walk-forward ablation proves it beats both a shuffled null and the legacy `E1–E22` engine. Otherwise it operates as a **risk / volatility / regime** modulator (`direction_weight = 0.0`).

## 8 Behavioral-Finance & Microstructure Families

| # | Family ID | Literature Anchor | Observable Signal | Missingness Rule |
|---|---|---|---|---|
| 1 | `trapped_inventory` | Kahneman & Tversky (1979); Shefrin & Statman (1985) | `(close - VWAP_w) / ATR_w`, loss-aversion scaled (`λ = 2.25` underwater) | `insufficient_data` if `< 20` bars or zero ATR |
| 2 | `forced_flow_stress` | Barndorff-Nielsen & Shephard (2004); Brunnermeier & Pedersen (2009) | Realized variance vs bipower variation jump ratio + `|ret_z|·vol_z` + wick exhaustion | `insufficient_data` if `< 25` bars |
| 3 | `herding_fomo` | Chang, Cheng & Khorana (2000) CSAD | Cross-asset return dispersion compression during large `|r_mkt|`; single-asset run-ratio fallback tagged `reduced_basis` | `reduced_basis` when `< 3` peer assets |
| 4 | `crowding_fragility` | Futures OI×Price quadrants & funding skew | Funding z-score, long/short ratio z-score, and 4 OI×Price quadrants (strictly rejects `oi_usd == long_short`) | `unavailable` on spot-only (`PAXG`) or missing valid futures data |
| 5 | `indecision_entropy` | Shannon (1948) + range-pierce trap | Normalized return-bin Shannon entropy + wick-to-range fraction + inside-bar chop | `insufficient_data` if `< 20` bars |
| 6 | `liquidity_fear` | Kyle (1985); Amihud (2002); Easley, López de Prado & O'Hara (2012) | Amihud illiquidity z-score + bulk-volume-classified VPIN (flat bars split 50/50) + optional live book spread/cancel elasticity | `reduced_basis` without live L2 book |
| 7 | `news_surprise` | Tetlock (2007); real RSS/API decay | Non-synthetic headline sentiment decayed by real `pubDate` UTC timestamp + price-vs-news divergence | `no_event` when zero fresh real headlines match |
| 8 | `disposition_exhaustion` | Odean (1998) disposition effect | Momentum deceleration (`Δ²` log-price EMA), rolling range position, and post-shock reversal ratio | `insufficient_data` if `< 25` bars |

## Orthogonal 4-Axis State Space
- **`sentiment_pressure` ∈ `[-1, +1]`**: Signed directional balance from active directional families (`trapped_inventory`, `forced_flow_stress.dir`, `herding_fomo`, `news_surprise`, `disposition_exhaustion`).
- **`market_stress` ∈ `[0, 1]`**: Unsigned panic/jump/illiquidity stress (`forced_flow_stress.stress`, `liquidity_fear.stress`, tail variance ratio).
- **`crowding_fragility` ∈ `[0, 1] | null`**: Futures positioning fragility + herding compression (`null` when neither valid futures data nor peers are available).
- **`uncertainty_entropy` ∈ `[0, 1]`**: Shannon return entropy, wick chop, and price-news divergence.

## 2D Regime Quadrants (`sentiment_pressure` × `market_stress`)
- `sentiment_pressure >= 0.25, market_stress >= 0.55` → **Squeeze / Euphoric Spike**
- `sentiment_pressure >= 0.20, market_stress < 0.55` → **Constructive Risk-On**
- `sentiment_pressure <= -0.25, market_stress >= 0.55` → **Panic / Forced Liquidation**
- `sentiment_pressure <= -0.20, market_stress < 0.55` → **Distribution / Drift**
- `uncertainty_entropy >= 0.65` → **Chop / Indecision**
- Otherwise → **Calm Equilibrium**

## Multi-Timeframe Scaling
Timeframe scaling (`tf1=40m`, `tf2=60m`, `tf3=130m`, `tf4=247m`, `tf5=360m`) adapts lookback windows proportionally (capped cleanly to available bar history), so each lane reflects its own horizon's behavioral state rather than duplicating a single calculation.
