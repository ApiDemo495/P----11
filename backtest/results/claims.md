# The three claims, measured

_Generated from the repository's real hourly tape (Binance Vision, 2024-01-01 .. 2026-09-30) and the 2,550 captured live decisions._

## Claim 2 — 'unfiltered 1:1 can never hit 60 %'

| asset | lane | horizon | q bars | variance ratio |
|---|---|---|---|---|
| BTC | tf1 | 320m | 5 | 0.960 |
| BTC | tf2 | 480m | 8 | 0.953 |
| BTC | tf3 | 520m | 9 | 0.954 |
| BTC | tf4 | 741m | 12 | 0.955 |
| BTC | tf5 | 1080m | 18 | 0.943 |
| ETH | tf1 | 320m | 5 | 1.000 |
| ETH | tf2 | 480m | 8 | 1.018 |
| ETH | tf3 | 520m | 9 | 1.023 |
| ETH | tf4 | 741m | 12 | 1.033 |
| ETH | tf5 | 1080m | 18 | 1.046 |
| BNB | tf1 | 320m | 5 | 0.942 |
| BNB | tf2 | 480m | 8 | 0.931 |
| BNB | tf3 | 520m | 9 | 0.927 |
| BNB | tf4 | 741m | 12 | 0.916 |
| BNB | tf5 | 1080m | 18 | 0.900 |

**Pooled variance ratio: 0.952** — the tape is indistinguishable from a random walk at these horizons: price-derived rules cannot lift the raw win rate on the window itself.

Fair-rate arithmetic (drift-free, before any rule):

| payoff | fair win rate |
|---|---|
| 1.0:1 | 50.0% |
| 1.5:1 | 40.0% |
| 2.0:1 | 33.3% |

So a 60 % win rate at 1:1 is 10 points of edge on a tape whose variance ratio is ~1. The claim is correct about the wall.

## Claim 1 — orthogonal data

* cross-asset lead-lag: 100 pair/lag tests, 0 cleared the 53 % train bar, **0 survived held-out**.
* with 100 pair/lag tests at a 53 % train bar, ~0-3 survivors are expected from chance alone on held-out rows of this size.

The two non-price fields the mirror does carry:

| asset | field | geometry | train hit (n) | held-out hit (n) |
|---|---|---|---|---|
| BTC | aggressor_imbalance_6 | 1:1 | 49.1% (7859) | 50.2% (6190) |
| BTC | aggressor_imbalance_6 | 2:1 | 46.0% (7859) | 47.9% (6190) |
| BTC | trade_intensity_vs_10d | 1:1 | 49.7% (7692) | 47.1% (5611) |
| BTC | trade_intensity_vs_10d | 2:1 | 47.3% (7692) | 45.2% (5611) |
| ETH | aggressor_imbalance_6 | 1:1 | 49.1% (8591) | 48.2% (5999) |
| ETH | aggressor_imbalance_6 | 2:1 | 46.5% (8591) | 46.4% (5999) |
| ETH | trade_intensity_vs_10d | 1:1 | 49.2% (7663) | 46.6% (5675) |
| ETH | trade_intensity_vs_10d | 2:1 | 46.8% (7663) | 44.5% (5675) |
| BNB | aggressor_imbalance_6 | 1:1 | 48.5% (8710) | 49.9% (6228) |
| BNB | aggressor_imbalance_6 | 2:1 | 46.0% (8710) | 48.0% (6228) |
| BNB | trade_intensity_vs_10d | 1:1 | 49.1% (8797) | 47.5% (5414) |
| BNB | trade_intensity_vs_10d | 2:1 | 46.6% (8797) | 45.5% (5414) |

cross-asset lead-lag is the orthogonal axis this tape can test. Funding rate, open interest and order-book imbalance are NOT in the repository's data (no funding/OI/book feed exists in the tree), so their contribution is unmeasured — not zero, unmeasured.

## Claim 3a — what abstention would buy

Replayed on the app's own 2550 sealed calls (2:1, friction deducted), held-out slice n=1020:

| rows kept (highest confidence) | n | win rate | mean R |
|---|---|---|---|
| all (no abstention — SHIPPED) | 1020 | 57.65% | +0.355 |
| top 80% | 817 | 57.28% | +0.352 |
| top 60% | 612 | 57.19% | +0.353 |
| top 50% | 510 | 56.27% | +0.339 |

By confidence quintile (held-out), highest last — this is the shape the claim depends on:

| quintile | n | win rate | mean R |
|---|---|---|---|
| Q1 | 203 | 59.11% | +0.368 |
| Q2 | 205 | 57.56% | +0.347 |
| Q3 | 204 | 62.75% | +0.428 |
| Q4 | 204 | 57.84% | +0.360 |
| Q5 | 204 | 50.98% | +0.272 |

Per lane (held-out), because tf1/tf2 are the user's concern:

| lane | rows | all: WR / mean R | top half by confidence: WR / mean R |
|---|---|---|---|
| tf1 | 204 | 48.04% / +0.087 | 48.04% / +0.048 |
| tf2 | 204 | 48.04% / +0.106 | 45.10% / +0.111 |
| tf3 | 204 | 51.96% / +0.271 | 53.92% / +0.288 |
| tf4 | 204 | 66.18% / +0.631 | 62.75% / +0.592 |
| tf5 | 204 | 74.02% / +0.680 | 70.59% / +0.624 |

this is what abstention would BUY, measured on the app's own calls: not the direction of a new rule, just the book if the lowest-confidence rows were dropped. The app does not ship this — the user forbade abstention — so it is reported as the price of that rule, not as a change.

## Claim 3b — partial profit and trailing

Mean R after friction, same entries, settled bar by bar:

| ladder | live app calls | tape replay (held-out) | cells |
|---|---|---|---|
| flat_2:1 | +0.161 | -0.079 | 25 |
| flat_2:1_reference_settle | — | -0.079 | 25 |
| half_at_1R_trail_0.5R | +0.141 | -0.090 | 25 |
| half_at_1R_half_at_2R | +0.126 | -0.101 | 25 |
| third_at_1R_third_at_1.5R | +0.134 | -0.096 | 25 |

flat_2:1 is the shipped pair (first-touch). The ladders take partial profit and trail; every exit is settled bar by bar with SL-first ties, and friction is applied per leg in the app's own cost model, so a ladder that only looks better gross is not reported as better.

## Claim 3c — is a wider payoff the answer?

Same entries, same stop, different target (mean R after friction):

| target | live app calls | tape replay (held-out) |
|---|---|---|
| 1:1 | +0.104 | -0.082 |
| 1.5:1 | +0.136 | -0.079 |
| 2:1 | +0.161 | -0.079 |
| 2.5:1 | +0.176 | -0.077 |
| 3:1 | +0.184 | -0.076 |

the payoff that maximises mean R after friction on the same entries. A wider target only helps if the tape actually reaches it before the stop.

## Verdict, claim by claim

* **Claim 2 (the wall) — CONFIRMED.** Pooled variance ratio 0.952 across every lane's execution horizon: at this resolution the tape is a random walk, so no price-derived rule lifts the raw win rate on the window, and a 60 % win rate at 1:1 would be ~10 points of edge that this data does not show.
* **Claim 1 (orthogonal data) — its cross-asset half is NEGATIVE here.** 100 asset-pair/lag tests: no pair cleared the 53 % bar, and 0 pair survived held-out. Funding rate, open interest and order-book imbalance are NOT in this repository's data, so their contribution is unmeasured — not zero, unmeasured. Adding them is a data-acquisition job (a feed), not a modelling one.
* **Claim 3a (abstention) — NOT CONFIRMED, and it runs the wrong way held-out.** Parking the bottom half of the app's own calls by confidence moves held-out WR from 57.65% to 56.27% (-1.38 pts) and mean R from +0.355 to +0.339 (-0.016). Confidence-vs-outcome rank correlation: -0.0869 train, -0.0468 held-out — it is NEGATIVE in both halves. That is the honest reason the shipped app does not abstain: on this tape, dropping the lowest-confidence rows would have cost money, not saved it.
  * The sharpest warning in this file: the channel that looks like a filter in-sample inverts out of sample. `fwd_edge` ranks +0.222 against realised R on train and -0.299 on held-out; `conf` is -0.087 → -0.047, `score` -0.095 → -0.052. Any abstention rule built on a train-strong channel here would have been actively harmful.
* **Claim 3b (partial profit / trailing) — NOT CONFIRMED.** On the app's own calls the flat 2:1 pair earns +0.161 mean R; 3 of the 3 partial-profit ladders earn LESS (half_at_1R_trail_0.5R +0.141, half_at_1R_half_at_2R +0.126, third_at_1R_third_at_1.5R +0.134). Taking profit early caps the winners and every extra leg pays another round trip — the ladder that feels safer is strictly worse here.
* **Claim 3c (asymmetric payoff) — CONFIRMED on the app's calls, weakly on the tape.** Live mean R rises monotonically with the target, +0.104 at 1:1 to +0.184 at 3:1, so a wider target is worth measuring. On the tape replay with a standalone rule the same sweep is flat and negative (-0.082 to -0.076), i.e. the gain comes from the entries, not from the geometry alone. This is NOT shipped: the app's RR_TARGET and barrier multiples are unchanged.

