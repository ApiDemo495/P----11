# Cost audit — continuous trading (backtest/wr_costs)

Re-prices every trade in `wr_continuous.json` under four round-trip cost scenarios. The adjustment is exact (friction is additive and outcome-independent). WR is cost-independent and identical across scenarios.

The harness before 2026-11-29 charged **half a round trip** per completed trade (`as-charged`); `fut_full_rt` is the honest cost of the app's real order path (Binance USDⓈ-M MARKET taker, `/fapi/v1/order`). `1m_stress` answers the user's 1-minute question: spot taker plus double the slippage measured on 1h bars.

Per-trade round-trip cost (bps) per scenario — BTC/ETH/BNB/SOL/PAXG:

* **as-charged**: 12/12/14/14/20
* **fut_full_rt**: 12/12/14/14/20
* **spot_rt**: 22/22/24/24/30
* **1m_stress**: 24/24/28/28/40

## Pooled equity by scenario

| scenario | model | scope | R | trades | WR | cum bps | equity x |
|---|---|---|---|---|---|---|---|
| as-charged | chain | all | 1.0:1 | 894 | 51.1% | -7529 | 0.260x |
| as-charged | chain | all | 1.5:1 | 832 | 49.2% | +8697 | 1.270x |
| as-charged | chain | all | 2.0:1 | 791 | 50.4% | +18059 | 3.239x |
| as-charged | chain | test | 1.0:1 | 379 | 53.6% | +1303 | 0.833x |
| as-charged | chain | test | 1.5:1 | 345 | 49.6% | +7121 | 1.486x |
| as-charged | chain | test | 2.0:1 | 314 | 50.6% | +9330 | 1.910x |
| as-charged | slot | all | 1.0:1 | 715 | 45.6% | -21215 | 0.079x |
| as-charged | slot | all | 1.5:1 | 715 | 45.2% | -14102 | 0.151x |
| as-charged | slot | all | 2.0:1 | 715 | 45.0% | -13470 | 0.157x |
| as-charged | slot | test | 1.0:1 | 270 | 49.3% | -4956 | 0.518x |
| as-charged | slot | test | 1.5:1 | 270 | 48.9% | +1497 | 0.944x |
| as-charged | slot | test | 2.0:1 | 270 | 48.5% | +2934 | 1.062x |
| fut_full_rt | chain | all | 1.0:1 | 894 | 51.1% | -7529 | 0.260x |
| fut_full_rt | chain | all | 1.5:1 | 832 | 49.2% | +8697 | 1.270x |
| fut_full_rt | chain | all | 2.0:1 | 791 | 50.4% | +18059 | 3.239x |
| fut_full_rt | chain | test | 1.0:1 | 379 | 53.6% | +1303 | 0.833x |
| fut_full_rt | chain | test | 1.5:1 | 345 | 49.6% | +7121 | 1.486x |
| fut_full_rt | chain | test | 2.0:1 | 314 | 50.6% | +9330 | 1.910x |
| fut_full_rt | slot | all | 1.0:1 | 715 | 45.6% | -21215 | 0.079x |
| fut_full_rt | slot | all | 1.5:1 | 715 | 45.2% | -14102 | 0.151x |
| fut_full_rt | slot | all | 2.0:1 | 715 | 45.0% | -13470 | 0.157x |
| fut_full_rt | slot | test | 1.0:1 | 270 | 49.3% | -4956 | 0.518x |
| fut_full_rt | slot | test | 1.5:1 | 270 | 48.9% | +1497 | 0.944x |
| fut_full_rt | slot | test | 2.0:1 | 270 | 48.5% | +2934 | 1.062x |
| spot_rt | chain | all | 1.0:1 | 894 | 51.1% | -16469 | 0.106x |
| spot_rt | chain | all | 1.5:1 | 832 | 49.2% | +377 | 0.552x |
| spot_rt | chain | all | 2.0:1 | 791 | 50.4% | +10149 | 1.469x |
| spot_rt | chain | test | 1.0:1 | 379 | 53.6% | -2487 | 0.570x |
| spot_rt | chain | test | 1.5:1 | 345 | 49.6% | +3671 | 1.052x |
| spot_rt | chain | test | 2.0:1 | 314 | 50.6% | +6190 | 1.395x |
| spot_rt | slot | all | 1.0:1 | 715 | 45.6% | -28365 | 0.039x |
| spot_rt | slot | all | 1.5:1 | 715 | 45.2% | -21252 | 0.074x |
| spot_rt | slot | all | 2.0:1 | 715 | 45.0% | -20620 | 0.077x |
| spot_rt | slot | test | 1.0:1 | 270 | 49.3% | -7656 | 0.395x |
| spot_rt | slot | test | 1.5:1 | 270 | 48.9% | -1203 | 0.720x |
| spot_rt | slot | test | 2.0:1 | 270 | 48.5% | +234 | 0.810x |
| 1m_stress | chain | all | 1.0:1 | 894 | 51.1% | -20353 | 0.072x |
| 1m_stress | chain | all | 1.5:1 | 832 | 49.2% | -3227 | 0.385x |
| 1m_stress | chain | all | 2.0:1 | 791 | 50.4% | +6705 | 1.040x |
| 1m_stress | chain | test | 1.0:1 | 379 | 53.6% | -4061 | 0.487x |
| 1m_stress | chain | test | 1.5:1 | 345 | 49.6% | +2207 | 0.909x |
| 1m_stress | chain | test | 2.0:1 | 314 | 50.6% | +4856 | 1.221x |
| 1m_stress | slot | all | 1.0:1 | 715 | 45.6% | -31511 | 0.028x |
| 1m_stress | slot | all | 1.5:1 | 715 | 45.2% | -24398 | 0.054x |
| 1m_stress | slot | all | 2.0:1 | 715 | 45.0% | -23766 | 0.056x |
| 1m_stress | slot | test | 1.0:1 | 270 | 49.3% | -8844 | 0.351x |
| 1m_stress | slot | test | 1.5:1 | 270 | 48.9% | -2391 | 0.640x |
| 1m_stress | slot | test | 2.0:1 | 270 | 48.5% | -954 | 0.719x |

## Chain model per cell (test trades, 2:1) — `fut_full_rt` vs `1m_stress`

| cell | n | WR 2:1 | eq fut_full_rt | eq 1m_stress |
|---|---|---|---|---|
| BNB|tf1 | 29 | 44.8% | 0.891x | 0.856x |
| BNB|tf2 | 19 | 42.1% | 1.062x | 1.035x |
| BNB|tf3 | 9 | 66.7% | 1.135x | 1.121x |
| BNB|tf4 | 5 | 80.0% | 1.126x | 1.118x |
| BNB|tf5 | 2 | 50.0% | 1.034x | 1.031x |
| BTC|tf1 | 30 | 43.3% | 0.947x | 0.913x |
| BTC|tf2 | 21 | 57.1% | 1.019x | 0.994x |
| BTC|tf3 | 8 | 75.0% | 1.160x | 1.149x |
| BTC|tf4 | 4 | 75.0% | 1.091x | 1.086x |
| BTC|tf5 | 3 | 66.7% | 0.987x | 0.984x |
| ETH|tf1 | 29 | 44.8% | 1.072x | 1.035x |
| ETH|tf2 | 19 | 47.4% | 1.049x | 1.025x |
| ETH|tf3 | 7 | 57.1% | 1.172x | 1.162x |
| ETH|tf4 | 4 | 50.0% | 1.221x | 1.215x |
| ETH|tf5 | 4 | 0.0% | 0.731x | 0.727x |
| PAXG|tf1 | 27 | 55.6% | 0.969x | 0.918x |
| PAXG|tf2 | 18 | 61.1% | 1.016x | 0.980x |
| PAXG|tf3 | 6 | 16.7% | 0.896x | 0.885x |
| PAXG|tf4 | 3 | 66.7% | 1.011x | 1.005x |
| PAXG|tf5 | 2 | 50.0% | 0.941x | 0.937x |
| SOL|tf1 | 29 | 51.7% | 1.150x | 1.104x |
| SOL|tf2 | 20 | 40.0% | 0.987x | 0.959x |
| SOL|tf3 | 10 | 50.0% | 0.946x | 0.933x |
| SOL|tf4 | 4 | 75.0% | 1.071x | 1.065x |
| SOL|tf5 | 2 | 100.0% | 1.116x | 1.113x |

Read `as-charged` as the flattering number a run before 2026-11-29 printed; `fut_full_rt` is the number to quote; `1m_stress` is the 1-minute-execution downside. WRs were measured on 1h bars — a true 1m-candle replay also changes the TRADES (windows are 40–360 minutes live, 40–360 hours on this tape), not just the costs.
