# WR-tier walk-forward verification (abstention feature)

Wall 503s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = `calibrated_win_prob` → `tier_geometry` → tier floor, the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 52.6% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 80 | 56.2% | 54.7% | 41.4% | 130.0 bars | 360.0 bars |
| normal | 60% | 57 | 59.6% | 57.7% | 37.2% | 130.0 bars | 360.0 bars |
| ok_ok | 70% | 48 | 70.8% | 69.8% | 34.7% | 130.0 bars | 360.0 bars |
| hard | 80% | 23 | 78.3% | 77.8% | 27.6% | 130.0 bars | 360.0 bars |
| extreme | 90% | 15 | 80.0% | 80.0% | 24.3% | 130.0 bars | 360.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 coverage |
|---|---|---|---|---|
| BTC | easy | 29 | 50.1 | 89.7% |
| BTC | normal | 37 | 87.4 | 91.9% |
| BTC | ok_ok | 24 | 79.5 | 83.3% |
| BTC | hard | 28 | 144.3 | 82.1% |
| BTC | extreme | 31 | 188.8 | 80.6% |
| ETH | easy | 26 | 59.5 | 84.6% |
| ETH | normal | 32 | 76.7 | 81.2% |
| ETH | ok_ok | 36 | 96.5 | 80.6% |
| ETH | hard | 28 | 120.9 | 75.0% |
| BNB | easy | 5 | 61.0 | 80.0% |
| BNB | normal | 5 | 61.0 | 80.0% |
| BNB | ok_ok | 6 | 60.6 | 83.3% |
| BNB | hard | 7 | 127.9 | 85.7% |
| BNB | extreme | 9 | 324.5 | 55.6% |
| SOL | easy | 13 | 32.4 | 100.0% |
| SOL | normal | 14 | 69.0 | 100.0% |
| SOL | ok_ok | 19 | 125.2 | 73.7% |
| SOL | hard | 28 | 129.5 | 89.3% |
| SOL | extreme | 28 | 116.8 | 92.9% |
| PAXG | easy | 67 | 166.6 | 77.6% |
| PAXG | normal | 67 | 180.3 | 77.6% |
| PAXG | ok_ok | 71 | 238.8 | 66.2% |
| PAXG | hard | 72 | 319.9 | 59.7% |
| PAXG | extreme | 23 | 380.0 | 34.8% |

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p90 coverage: share of realized waits at or under the forecaster's p90 — near 90% means the high-certainty window is honest.
