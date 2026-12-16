# WR-tier walk-forward verification (abstention feature)

Wall 530s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = CLOSED-LOOP empirical cutoff (solve_empirical_cutoff: OOS folds, WR ≥ target + 2.5pp, Wilson z=2.05) → `tier_geometry` (own rungs ≤ R_T, fee clearance) — the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 56.7% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 193 | 51.8% | 64.3% | 79.7% | 60.0 bars | 247.0 bars |
| normal | 60% | 215 | 57.2% | 68.3% | 82.8% | 60.0 bars | 247.0 bars |
| ok_ok | 70% | 138 | 65.2% | 82.5% | 58.6% | 40.0 bars | 130.0 bars |
| hard | 80% | 189 | 74.1% | 84.6% | 71.3% | 40.0 bars | 180.0 bars |
| extreme | 90% | 248 | 87.1% | 100.0% | 96.1% | 60.0 bars | 247.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 cov | p95 cov | p95 cov n≥15 |
|---|---|---|---|---|---|---|
| BTC | ok_ok | 15 | 97.1 | 73.3% | 93.3% | 93.3% |
| ETH | easy | 23 | 67.3 | 87.0% | 100.0% | 100.0% |
| ETH | normal | 32 | 129.1 | 78.1% | 84.4% | 100.0% |
| ETH | ok_ok | 34 | 162.5 | 64.7% | 73.5% | 100.0% |
| ETH | hard | 58 | 379.4 | 31.0% | 31.0% | 100.0% |
| BNB | easy | 22 | 79.2 | 81.8% | 95.5% | 87.5% |
| BNB | normal | 1 | 40.0 | 100.0% | 100.0% | 100.0% |
| BNB | ok_ok | 19 | 46.9 | 84.2% | 100.0% | 100.0% |
| BNB | hard | 64 | 201.3 | 51.6% | 57.8% | 100.0% |
| SOL | easy | 42 | 225.3 | 59.5% | 66.7% | 60.0% |
| SOL | normal | 57 | 257.3 | 42.1% | 49.1% | 55.6% |
| SOL | ok_ok | 2 | 73.0 | 100.0% | 100.0% | — |
| SOL | hard | 37 | 600.7 | 32.4% | 32.4% | 100.0% |
| SOL | extreme | 14 | 68.1 | 100.0% | 100.0% | 100.0% |

**Pooled p95 coverage on the n≥15 acceptance band 90.6%** — mandate: future-window empirical coverage ≥ 90% on the p95 window (rows with ≥15 gap samples; early-history rows are reported unfiltered alongside).

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* ACCEPTANCE = `WR gated` (the enforced OOS win rate of score≥τ ∧ R≤R_T takes, warmups excluded) per the mandate's gate contract; `realized WR (test)` shows the whole walk including teaching takes, never the promise.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p95 coverage: share of realized waits at or under the forecaster's Student-t scaled p95 window — ≥90% is the high-certainty acceptance; p90 (pre-raising baseline) is shown alongside.
