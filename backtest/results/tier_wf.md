# WR-tier walk-forward verification (abstention feature)

Wall 501s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = `calibrated_win_prob` → `tier_geometry` → tier floor, the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 51.5% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 93 | 55.9% | 56.8% | 44.1% | 120.0 bars | 360.0 bars |
| normal | 60% | 26 | 61.5% | 66.7% | 25.9% | 130.0 bars | 360.0 bars |
| ok_ok | 70% | 135 | 68.9% | 60.0% | 69.9% | 40.0 bars | 247.0 bars |
| hard | 80% | 134 | 74.6% | 50.0% | 68.7% | 40.0 bars | 247.0 bars |
| extreme | 90% | 130 | 75.4% | — | 67.8% | 40.0 bars | 247.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 coverage |
|---|---|---|---|---|
| BTC | easy | 26 | 43.8 | 100.0% |
| BTC | ok_ok | 6 | 190.8 | 50.0% |
| BTC | hard | 2 | 53.8 | 100.0% |
| ETH | easy | 31 | 51.8 | 93.5% |
| ETH | ok_ok | 7 | 149.4 | 100.0% |
| BNB | easy | 3 | 56.1 | 100.0% |
| BNB | hard | 9 | 324.5 | 100.0% |
| SOL | easy | 63 | 145.6 | 90.5% |
| SOL | normal | 28 | 166.1 | 85.7% |
| SOL | ok_ok | 25 | 185.6 | 80.0% |
| SOL | hard | 1 | 37.3 | 100.0% |
| PAXG | easy | 57 | 134.6 | 96.5% |

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p90 coverage: share of realized waits at or under the forecaster's p90 — near 90% means the high-certainty window is honest.
