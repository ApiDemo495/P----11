# Per-timeframe strict audit (2026-12-04)

Tape: Binance Vision 1-minute, 2026-01..2026-08, BTC/ETH/BNB/SOL, stride 5, holdout = the untouched second half of each cell.

Rule: cell = asset × lane; accuracy from the fitted read; trading at the app's 2:1 geometry, q80 stop, friction = the venue round trip; verdict needs z >= 2 AND a positive net edge.

## Lane summary

| lane | window | acc (range) | timeouts h1 | timeouts h3 | 2:1 WR h3 | mean |move| | RT | worst streak h3 |
|---|---|---|---|---|---|---|---|---|
| tf1 | 40m | 51.1% (49.9-52.2) | 74.5% | 44.7% | 12.9% | 26.9 | 13.0 | 69 |
| tf2 | 60m | 52.1% (51.2-53.1) | 75.7% | 45.0% | 12.6% | 31.7 | 13.0 | 112 |
| tf3 | 130m | 52.9% (51.3-54.5) | 74.9% | 43.6% | 13.5% | 48.6 | 13.0 | 136 |
| tf4 | 247m | 53.4% (51.3-54.5) | 76.8% | 44.4% | 13.3% | 67.3 | 13.0 | 140 |
| tf5 | 360m | 51.9% (51.4-52.5) | 77.2% | 44.2% | 12.6% | 81.1 | 13.0 | 178 |

## Per cell

| cell | acc | z | mean |move| | gross edge | net edge | 2:1 h3 WR | TO h3 | streak | verdict |
|---|---|---|---|---|---|---|---|---|---|
| BTC|tf1 | 52.2% | +2.5 | 22.2 | +1.0 | -11.0 | 14.1% | 44.9% | 58 | cost-bound |
| BTC|tf2 | 51.2% | +1.3 | 25.9 | +0.6 | -11.4 | 12.4% | 43.0% | 112 | weak-forecaster |
| BTC|tf3 | 54.5% | +5.0 | 40.7 | +3.7 | -8.3 | 14.0% | 44.1% | 80 | cost-bound |
| BTC|tf4 | 54.2% | +4.6 | 56.0 | +4.7 | -7.3 | 13.8% | 44.5% | 139 | cost-bound |
| BTC|tf5 | 51.5% | +1.6 | 66.2 | +2.0 | -10.0 | 13.0% | 41.3% | 108 | weak-forecaster |
| ETH|tf1 | 50.0% | +0.0 | 27.4 | +0.0 | -12.0 | 12.0% | 45.9% | 69 | coin-flip |
| ETH|tf2 | 52.7% | +3.0 | 31.9 | +1.8 | -10.2 | 11.9% | 47.3% | 101 | cost-bound |
| ETH|tf3 | 52.1% | +2.3 | 50.6 | +2.2 | -9.8 | 13.6% | 43.9% | 106 | cost-bound |
| ETH|tf4 | 54.5% | +4.9 | 72.5 | +6.5 | -5.5 | 13.8% | 45.2% | 138 | cost-bound |
| ETH|tf5 | 52.4% | +2.6 | 86.3 | +4.1 | -7.9 | 12.9% | 46.1% | 132 | cost-bound |
| BNB|tf1 | 49.9% | -0.1 | 23.6 | -0.1 | -14.1 | 12.4% | 43.9% | 64 | coin-flip |
| BNB|tf2 | 53.1% | +3.4 | 27.7 | +1.7 | -12.3 | 13.3% | 44.6% | 78 | cost-bound |
| BNB|tf3 | 51.3% | +1.5 | 42.6 | +1.1 | -12.9 | 13.3% | 42.3% | 92 | weak-forecaster |
| BNB|tf4 | 51.3% | +1.5 | 58.6 | +1.6 | -12.4 | 13.6% | 42.9% | 128 | weak-forecaster |
| BNB|tf5 | 52.5% | +2.7 | 71.7 | +3.5 | -10.5 | 13.0% | 46.0% | 178 | cost-bound |
| SOL|tf1 | 52.2% | +2.5 | 34.4 | +1.5 | -12.5 | 13.2% | 44.0% | 64 | cost-bound |
| SOL|tf2 | 51.6% | +1.7 | 41.3 | +1.3 | -12.7 | 12.8% | 44.9% | 69 | weak-forecaster |
| SOL|tf3 | 53.7% | +4.0 | 60.7 | +4.5 | -9.6 | 13.1% | 44.0% | 136 | cost-bound |
| SOL|tf4 | 53.5% | +3.8 | 82.2 | +5.8 | -8.2 | 12.0% | 44.9% | 140 | cost-bound |
| SOL|tf5 | 51.4% | +1.5 | 100.3 | +2.8 | -11.2 | 11.7% | 43.6% | 150 | weak-forecaster |

## The tf1 / tf2 question

Short lanes (tf1/tf2) forecast **51.6 %** of the time and long lanes (tf4/tf5) **52.7 %** — a 1.0-point difference, i.e. the losing streak on short lanes is **not** a forecasting defect. What separates them is size: a tf1/tf2 window moves 29 bps on average against a 13 bps round trip, while tf4/tf5 moves 74 bps against the same cost. The short lanes spend a third of their excursion on friction before any skill is counted, and their one-window timeout rate is 75 % — every unresolved window was booked a loss, which is the streak the user saw. The fix implemented today is not a new formula: (1) grade the call on direction at the horizon (the question the cards ask) and publish the barrier record beside it; (2) let the call run 3-8x the lane so its own barriers are reachable; (3) show the friction ratio on the card so a cost-bound lane is never mistaken for a bad forecast.
