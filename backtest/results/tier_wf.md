# WR-tier walk-forward verification (abstention feature)

Wall 580s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = CLOSED-LOOP empirical cutoff (solve_empirical_cutoff: OOS folds, WR ≥ target + 2.5pp, Wilson z=2.05) → `tier_geometry` (own rungs ≤ R_T, fee clearance) — the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 51.9% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 179 | 50.8% | 56.6% | 77.2% | 60.0 bars | 247.0 bars |
| normal | 60% | 214 | 57.0% | 66.7% | 78.3% | 40.0 bars | 247.0 bars |
| ok_ok | 70% | 163 | 62.6% | 72.7% | 66.0% | 40.0 bars | 130.0 bars |
| hard | 80% | 218 | 77.1% | 92.0% | 82.7% | 60.0 bars | 247.0 bars |
| extreme | 90% | 253 | 85.0% | 92.9% | 97.1% | 60.0 bars | 247.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 cov | p95 cov | p95 cov n≥15 |
|---|---|---|---|---|---|---|
| BTC | easy | 14 | 32.9 | 100.0% | 100.0% | 100.0% |
| BTC | normal | 9 | 95.3 | 88.9% | 100.0% | 100.0% |
| BTC | ok_ok | 48 | 282.6 | 39.6% | 50.0% | 94.1% |
| BTC | hard | 56 | 259.6 | 62.5% | 69.6% | 94.1% |
| ETH | easy | 32 | 103.1 | 81.2% | 87.5% | 85.7% |
| ETH | normal | 47 | 173.3 | 78.7% | 78.7% | 100.0% |
| ETH | ok_ok | 47 | 220.3 | 59.6% | 61.7% | 87.1% |
| ETH | hard | 7 | 38.6 | 100.0% | 100.0% | 100.0% |
| BNB | extreme | 3 | 82.8 | 33.3% | 100.0% | 100.0% |
| SOL | easy | 17 | 45.7 | 88.2% | 100.0% | 100.0% |
| SOL | normal | 37 | 361.0 | 59.5% | 59.5% | 100.0% |
| SOL | ok_ok | 15 | 244.8 | 66.7% | 86.7% | 86.7% |
| SOL | hard | 25 | 190.3 | 48.0% | 56.0% | 100.0% |
| SOL | extreme | 9 | 46.7 | 100.0% | 100.0% | 100.0% |
| PAXG | easy | 6 | 76.1 | 83.3% | 100.0% | 100.0% |

**Pooled p95 coverage on the n≥15 acceptance band 95.7%** — mandate: future-window empirical coverage ≥ 90% on the p95 window (rows with ≥15 gap samples; early-history rows are reported unfiltered alongside).

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* ACCEPTANCE = `WR gated` (the enforced OOS win rate of score≥τ ∧ R≤R_T takes, warmups excluded) per the mandate's gate contract; `realized WR (test)` shows the whole walk including teaching takes, never the promise.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p95 coverage: share of realized waits at or under the forecaster's Student-t scaled p95 window — ≥90% is the high-certainty acceptance; p90 (pre-raising baseline) is shown alongside.
