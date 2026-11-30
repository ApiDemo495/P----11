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
| as-charged | chain | all | 1.0:1 | 904 | 52.3% | +1955 | 0.683x |
| as-charged | chain | all | 1.5:1 | 827 | 50.9% | +10577 | 1.529x |
| as-charged | chain | all | 2.0:1 | 787 | 51.0% | +17681 | 3.102x |
| as-charged | chain | test | 1.0:1 | 387 | 53.0% | +7328 | 1.538x |
| as-charged | chain | test | 1.5:1 | 342 | 50.9% | +14456 | 3.080x |
| as-charged | chain | test | 2.0:1 | 309 | 50.5% | +13524 | 2.884x |
| as-charged | slot | all | 1.0:1 | 715 | 48.4% | -23541 | 0.064x |
| as-charged | slot | all | 1.5:1 | 715 | 47.4% | -18006 | 0.103x |
| as-charged | slot | all | 2.0:1 | 715 | 47.3% | -16315 | 0.117x |
| as-charged | slot | test | 1.0:1 | 270 | 50.4% | -7096 | 0.419x |
| as-charged | slot | test | 1.5:1 | 270 | 48.5% | -3182 | 0.595x |
| as-charged | slot | test | 2.0:1 | 270 | 48.1% | -2742 | 0.612x |
| fut_full_rt | chain | all | 1.0:1 | 904 | 52.3% | +1955 | 0.683x |
| fut_full_rt | chain | all | 1.5:1 | 827 | 50.9% | +10577 | 1.529x |
| fut_full_rt | chain | all | 2.0:1 | 787 | 51.0% | +17681 | 3.102x |
| fut_full_rt | chain | test | 1.0:1 | 387 | 53.0% | +7328 | 1.538x |
| fut_full_rt | chain | test | 1.5:1 | 342 | 50.9% | +14456 | 3.080x |
| fut_full_rt | chain | test | 2.0:1 | 309 | 50.5% | +13524 | 2.884x |
| fut_full_rt | slot | all | 1.0:1 | 715 | 48.4% | -23541 | 0.064x |
| fut_full_rt | slot | all | 1.5:1 | 715 | 47.4% | -18006 | 0.103x |
| fut_full_rt | slot | all | 2.0:1 | 715 | 47.3% | -16315 | 0.117x |
| fut_full_rt | slot | test | 1.0:1 | 270 | 50.4% | -7096 | 0.419x |
| fut_full_rt | slot | test | 1.5:1 | 270 | 48.5% | -3182 | 0.595x |
| fut_full_rt | slot | test | 2.0:1 | 270 | 48.1% | -2742 | 0.612x |
| spot_rt | chain | all | 1.0:1 | 904 | 52.3% | -7085 | 0.276x |
| spot_rt | chain | all | 1.5:1 | 827 | 50.9% | +2307 | 0.669x |
| spot_rt | chain | all | 2.0:1 | 787 | 51.0% | +9811 | 1.412x |
| spot_rt | chain | test | 1.0:1 | 387 | 53.0% | +3458 | 1.045x |
| spot_rt | chain | test | 1.5:1 | 342 | 50.9% | +11036 | 2.189x |
| spot_rt | chain | test | 2.0:1 | 309 | 50.5% | +10434 | 2.119x |
| spot_rt | slot | all | 1.0:1 | 715 | 48.4% | -30691 | 0.031x |
| spot_rt | slot | all | 1.5:1 | 715 | 47.4% | -25156 | 0.050x |
| spot_rt | slot | all | 2.0:1 | 715 | 47.3% | -23465 | 0.057x |
| spot_rt | slot | test | 1.0:1 | 270 | 50.4% | -9796 | 0.319x |
| spot_rt | slot | test | 1.5:1 | 270 | 48.5% | -5882 | 0.454x |
| spot_rt | slot | test | 2.0:1 | 270 | 48.1% | -5442 | 0.467x |
| 1m_stress | chain | all | 1.0:1 | 904 | 52.3% | -11013 | 0.186x |
| 1m_stress | chain | all | 1.5:1 | 827 | 50.9% | -1285 | 0.467x |
| 1m_stress | chain | all | 2.0:1 | 787 | 51.0% | +6387 | 1.002x |
| 1m_stress | chain | test | 1.0:1 | 387 | 53.0% | +1844 | 0.889x |
| 1m_stress | chain | test | 1.5:1 | 342 | 50.9% | +9572 | 1.891x |
| 1m_stress | chain | test | 2.0:1 | 309 | 50.5% | +9118 | 1.858x |
| 1m_stress | slot | all | 1.0:1 | 715 | 48.4% | -33837 | 0.023x |
| 1m_stress | slot | all | 1.5:1 | 715 | 47.4% | -28302 | 0.037x |
| 1m_stress | slot | all | 2.0:1 | 715 | 47.3% | -26611 | 0.041x |
| 1m_stress | slot | test | 1.0:1 | 270 | 50.4% | -10984 | 0.284x |
| 1m_stress | slot | test | 1.5:1 | 270 | 48.5% | -7070 | 0.403x |
| 1m_stress | slot | test | 2.0:1 | 270 | 48.1% | -6630 | 0.414x |

## Chain model per cell (test trades, 2:1) — `fut_full_rt` vs `1m_stress`

| cell | n | WR 2:1 | eq fut_full_rt | eq 1m_stress |
|---|---|---|---|---|
| BNB|tf1 | 27 | 55.6% | 1.026x | 0.988x |
| BNB|tf2 | 19 | 42.1% | 1.062x | 1.035x |
| BNB|tf3 | 9 | 66.7% | 1.135x | 1.121x |
| BNB|tf4 | 5 | 80.0% | 1.126x | 1.118x |
| BNB|tf5 | 2 | 50.0% | 1.098x | 1.095x |
| BTC|tf1 | 29 | 48.3% | 0.934x | 0.902x |
| BTC|tf2 | 21 | 57.1% | 1.019x | 0.994x |
| BTC|tf3 | 8 | 75.0% | 1.160x | 1.149x |
| BTC|tf4 | 4 | 75.0% | 1.091x | 1.086x |
| BTC|tf5 | 2 | 100.0% | 1.181x | 1.178x |
| ETH|tf1 | 29 | 44.8% | 0.959x | 0.926x |
| ETH|tf2 | 19 | 42.1% | 1.045x | 1.022x |
| ETH|tf3 | 7 | 57.1% | 1.172x | 1.162x |
| ETH|tf4 | 4 | 50.0% | 1.221x | 1.215x |
| ETH|tf5 | 2 | 50.0% | 1.140x | 1.137x |
| PAXG|tf1 | 26 | 50.0% | 0.995x | 0.944x |
| PAXG|tf2 | 16 | 62.5% | 1.095x | 1.061x |
| PAXG|tf3 | 8 | 37.5% | 0.923x | 0.908x |
| PAXG|tf4 | 3 | 66.7% | 1.011x | 1.005x |
| PAXG|tf5 | 2 | 0.0% | 0.926x | 0.922x |
| SOL|tf1 | 30 | 43.3% | 1.093x | 1.048x |
| SOL|tf2 | 21 | 33.3% | 0.822x | 0.798x |
| SOL|tf3 | 10 | 40.0% | 0.802x | 0.790x |
| SOL|tf4 | 4 | 75.0% | 1.071x | 1.065x |
| SOL|tf5 | 2 | 100.0% | 1.116x | 1.113x |

Read `as-charged` as the flattering number a run before 2026-11-29 printed; `fut_full_rt` is the number to quote; `1m_stress` is the 1-minute-execution downside. WRs were measured on 1h bars — a true 1m-candle replay also changes the TRADES (windows are 40–360 minutes live, 40–360 hours on this tape), not just the costs.
