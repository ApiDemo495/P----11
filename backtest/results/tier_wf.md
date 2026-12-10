# WR-tier walk-forward verification (abstention feature)

Wall 454s · 2600 eval bars/asset · train/test 60/40 · tape 1h (1h stand-in for 1m unless WR_INTERVAL=1m)

Gate = `calibrated_win_prob` → `tier_geometry` → tier floor, the same functions the live engine calls. OFF = continuous 2:1 at every slot (never flat).

| mode | target | taken (test) | realized WR (test) | WR gated | % slots traded | wait p50 | wait p90 |
|---|---|---|---|---|---|---|---|
| off | — | 270 | 51.9% | — | 100.0% | 60.0 bars | 247.0 bars |
| easy | 50% | 94 | 57.4% | 57.3% | 45.0% | 130.0 bars | 360.0 bars |
| normal | 60% | 41 | 51.2% | 50.0% | 29.5% | 130.0 bars | 360.0 bars |
| ok_ok | 70% | 17 | 52.9% | 50.0% | 24.1% | 130.0 bars | 360.0 bars |
| hard | 80% | 14 | 64.3% | 66.7% | 23.1% | 130.0 bars | 360.0 bars |
| extreme | 90% | 9 | 66.7% | 75.0% | 22.2% | 130.0 bars | 360.0 bars |

## Forecaster accuracy (pooled, per asset)

| asset | mode | fc n | p50 MAE (bars) | p90 coverage |
|---|---|---|---|---|
| BTC | easy | 23 | 455.4 | 8.7% |
| BTC | normal | 15 | 584.0 | 13.3% |
| BTC | ok_ok | 5 | 1024.0 | 0.0% |
| BTC | hard | 3 | 1026.7 | 0.0% |
| BTC | extreme | 2 | 740.0 | 0.0% |
| ETH | easy | 21 | 114.3 | 28.6% |
| ETH | normal | 2 | 980.0 | 0.0% |
| ETH | ok_ok | 1 | 1240.0 | 0.0% |
| ETH | hard | 1 | 1240.0 | 0.0% |
| ETH | extreme | 1 | 1240.0 | 0.0% |
| BNB | easy | 21 | 502.2 | 19.0% |
| BNB | normal | 4 | 146.8 | 50.0% |
| BNB | ok_ok | 1 | 590.0 | 0.0% |
| SOL | easy | 21 | 860.8 | 4.8% |
| SOL | normal | 14 | 1107.1 | 0.0% |
| SOL | ok_ok | 8 | 1322.5 | 0.0% |
| SOL | hard | 6 | 1343.3 | 0.0% |
| SOL | extreme | 2 | 1320.0 | 0.0% |
| PAXG | easy | 18 | 860.0 | 16.7% |
| PAXG | normal | 13 | 779.6 | 23.1% |
| PAXG | ok_ok | 4 | 250.0 | 0.0% |
| PAXG | hard | 2 | 200.0 | 0.0% |
| PAXG | extreme | 1 | 330.0 | 0.0% |

## Honest notes

* Warmup trades (taken while the calibrator cannot answer yet) are counted separately; `WR gated` excludes them — that column is the tier promise measured.
* Waits are in BARS on this tape (1 bar = 1h unless WR_INTERVAL=1m); minutes = bars × 60 on the stand-in.
* p90 coverage: share of realized waits at or under the forecaster's p90 — near 90% means the high-certainty window is honest.
