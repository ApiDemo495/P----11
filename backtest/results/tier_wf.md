# WR-tier walk-forward verification (abstention feature)

Wall 540s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = CLOSED-LOOP empirical cutoff (solve_empirical_cutoff: OOS folds, WR ≥ target + 2.5pp, Wilson z=2.05) → `tier_geometry` (own rungs ≤ R_T, fee clearance) — the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 58.1% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 186 | 52.7% | 59.2% | 81.8% | 60.0 bars | 247.0 bars |
| normal | 60% | 210 | 59.0% | 62.2% | 80.4% | 60.0 bars | 247.0 bars |
| ok_ok | 70% | 156 | 62.2% | 72.0% | 60.4% | 40.0 bars | 150.99999999999966 bars |
| hard | 80% | 221 | 77.4% | 88.0% | 82.1% | 40.0 bars | 247.0 bars |
| extreme | 90% | 256 | 84.4% | 100.0% | 97.5% | 60.0 bars | 247.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 cov | p95 cov | p95 cov n≥15 |
|---|---|---|---|---|---|---|
| BTC | easy | 13 | 29.4 | 100.0% | 100.0% | 100.0% |
| BTC | normal | 11 | 144.9 | 54.5% | 63.6% | 80.0% |
| BTC | ok_ok | 32 | 272.9 | 56.2% | 65.6% | 95.5% |
| BTC | hard | 62 | 373.5 | 46.8% | 50.0% | 93.8% |
| ETH | easy | 27 | 88.2 | 77.8% | 85.2% | 85.2% |
| ETH | normal | 45 | 206.0 | 75.6% | 75.6% | 100.0% |
| ETH | ok_ok | 50 | 276.1 | 52.0% | 54.0% | 86.2% |
| ETH | hard | 7 | 38.6 | 100.0% | 100.0% | 100.0% |
| SOL | easy | 9 | 37.4 | 77.8% | 100.0% | 100.0% |
| SOL | normal | 41 | 542.5 | 41.5% | 53.7% | 100.0% |
| SOL | ok_ok | 38 | 626.5 | 15.8% | 18.4% | 100.0% |
| SOL | hard | 24 | 179.1 | 75.0% | 83.3% | 100.0% |
| SOL | extreme | 9 | 46.7 | 100.0% | 100.0% | 100.0% |
| PAXG | easy | 8 | 88.9 | 87.5% | 100.0% | 100.0% |
| PAXG | hard | 1 | 18.6 | 100.0% | 100.0% | 100.0% |

**Pooled p95 coverage on the n≥15 acceptance band 95.0%** — mandate: future-window empirical coverage ≥ 90% on the p95 window (rows with ≥15 gap samples; early-history rows are reported unfiltered alongside).

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* ACCEPTANCE = `WR gated` (the enforced OOS win rate of score≥τ ∧ R≤R_T takes, warmups excluded) per the mandate's gate contract; `realized WR (test)` shows the whole walk including teaching takes, never the promise.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p95 coverage: share of realized waits at or under the forecaster's Student-t scaled p95 window — ≥90% is the high-certainty acceptance; p90 (pre-raising baseline) is shown alongside.
