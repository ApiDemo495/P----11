# WR-tier walk-forward verification (abstention feature)

Wall 485s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = CLOSED-LOOP empirical cutoff (solve_empirical_cutoff: OOS folds, WR ≥ target + 2.5pp, Wilson z=2.05) → `tier_geometry` (own rungs ≤ R_T, fee clearance) — the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 51.5% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 193 | 52.3% | 60.0% | 82.9% | 60.0 bars | 247.0 bars |
| normal | 60% | 224 | 57.6% | 64.3% | 84.5% | 60.0 bars | 247.0 bars |
| ok_ok | 70% | 199 | 62.3% | 81.2% | 75.1% | 40.0 bars | 244.20000000000016 bars |
| hard | 80% | 237 | 77.2% | 100.0% | 84.8% | 60.0 bars | 247.0 bars |
| extreme | 90% | 265 | 84.2% | 100.0% | 96.5% | 60.0 bars | 130.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 cov | p95 cov | p95 cov n≥15 |
|---|---|---|---|---|---|---|
| BTC | easy | 3 | 60.0 | 66.7% | 100.0% | 100.0% |
| BTC | hard | 62 | 373.5 | 46.8% | 50.0% | 93.8% |
| BTC | extreme | 5 | 1078.0 | 0.0% | 0.0% | — |
| ETH | easy | 27 | 88.2 | 77.8% | 85.2% | 85.2% |
| ETH | normal | 45 | 206.0 | 75.6% | 75.6% | 100.0% |
| ETH | ok_ok | 51 | 377.9 | 49.0% | 51.0% | 86.2% |
| ETH | extreme | 4 | 538.0 | 0.0% | 0.0% | — |
| BNB | extreme | 4 | 898.0 | 0.0% | 0.0% | — |
| SOL | easy | 3 | 70.7 | 66.7% | 100.0% | 100.0% |
| SOL | normal | 31 | 393.2 | 54.8% | 54.8% | 100.0% |
| SOL | ok_ok | 49 | 434.9 | 30.6% | 36.7% | 100.0% |
| SOL | hard | 24 | 179.1 | 75.0% | 83.3% | 100.0% |
| SOL | extreme | 3 | 236.7 | 66.7% | 66.7% | — |
| PAXG | easy | 10 | 80.9 | 90.0% | 100.0% | 100.0% |
| PAXG | extreme | 1 | 358.0 | 0.0% | 0.0% | — |

**Pooled p95 coverage on the n≥15 acceptance band 92.8%** — mandate: future-window empirical coverage ≥ 90% on the p95 window (rows with ≥15 gap samples; early-history rows are reported unfiltered alongside).

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* ACCEPTANCE = `WR gated` (the enforced OOS win rate of score≥τ ∧ R≤R_T takes, warmups excluded) per the mandate's gate contract; `realized WR (test)` shows the whole walk including teaching takes, never the promise.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p95 coverage: share of realized waits at or under the forecaster's Student-t scaled p95 window — ≥90% is the high-certainty acceptance; p90 (pre-raising baseline) is shown alongside.
