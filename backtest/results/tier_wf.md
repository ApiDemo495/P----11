# WR-tier walk-forward verification (abstention feature)

Wall 422s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = CLOSED-LOOP empirical cutoff (solve_empirical_cutoff: OOS folds, WR ≥ target + 2.5pp, Wilson z=2.05) → `tier_geometry` (own rungs ≤ R_T, fee clearance) — the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 58.1% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 181 | 51.9% | 59.2% | 79.7% | 60.0 bars | 247.0 bars |
| normal | 60% | 219 | 57.1% | 71.0% | 79.9% | 60.0 bars | 247.0 bars |
| ok_ok | 70% | 184 | 65.2% | 77.3% | 71.5% | 60.0 bars | 247.0 bars |
| hard | 80% | 213 | 76.5% | 90.0% | 83.4% | 60.0 bars | 247.0 bars |
| extreme | 90% | 261 | 85.1% | 93.3% | 98.2% | 60.0 bars | 247.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 cov | p95 cov | p95 cov n≥15 |
|---|---|---|---|---|---|---|
| BTC | easy | 11 | 35.8 | 100.0% | 100.0% | 100.0% |
| BTC | ok_ok | 26 | 96.4 | 84.6% | 96.2% | 96.2% |
| BTC | hard | 68 | 265.9 | 64.7% | 69.1% | 100.0% |
| ETH | easy | 27 | 88.6 | 88.9% | 96.3% | 96.3% |
| ETH | normal | 43 | 135.6 | 81.4% | 81.4% | 100.0% |
| ETH | ok_ok | 49 | 242.6 | 59.2% | 65.3% | 96.3% |
| BNB | extreme | 3 | 82.8 | 33.3% | 100.0% | 100.0% |
| SOL | easy | 20 | 67.5 | 90.0% | 95.0% | 88.9% |
| SOL | normal | 47 | 260.1 | 61.7% | 61.7% | 100.0% |
| SOL | hard | 13 | 68.4 | 84.6% | 92.3% | 100.0% |
| SOL | extreme | 9 | 46.7 | 100.0% | 100.0% | 100.0% |
| PAXG | easy | 4 | 28.2 | 100.0% | 100.0% | 100.0% |

**Pooled p95 coverage on the n≥15 acceptance band 98.4%** — mandate: future-window empirical coverage ≥ 90% on the p95 window (rows with ≥15 gap samples; early-history rows are reported unfiltered alongside).

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* ACCEPTANCE = `WR gated` (the enforced OOS win rate of score≥τ ∧ R≤R_T takes, warmups excluded) per the mandate's gate contract; `realized WR (test)` shows the whole walk including teaching takes, never the promise.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p95 coverage: share of realized waits at or under the forecaster's Student-t scaled p95 window — ≥90% is the high-certainty acceptance; p90 (pre-raising baseline) is shown alongside.
