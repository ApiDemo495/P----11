# Cost audit — continuous trading (backtest/wr_costs)

Re-prices every trade in `wr_continuous.json` under four round-trip cost scenarios. The adjustment is exact (friction is additive and outcome-independent). WR is cost-independent and identical across scenarios.

The harness before 2026-11-29 charged **half a round trip** per completed trade (`as-charged`); `fut_full_rt` is the honest cost of the app's real order path (Binance USDⓈ-M MARKET taker, `/fapi/v1/order`). `1m_stress` answers the user's 1-minute question: spot taker plus double the slippage measured on 1h bars.

Per-trade round-trip cost (bps) per scenario — BTC/ETH/BNB/SOL/PAXG:

* **as-charged**: 6/6/7/7/10
* **fut_full_rt**: 12/12/14/14/20
* **spot_rt**: 22/22/24/24/30
* **1m_stress**: 24/24/28/28/40

## Pooled equity by scenario

| scenario | model | scope | R | trades | WR | cum bps | equity x |
|---|---|---|---|---|---|---|---|
| as-charged | chain | all | 1.0:1 | 897 | 53.2% | +18849 | 3.680x |
| as-charged | chain | all | 1.5:1 | 824 | 49.4% | +25479 | 6.533x |
| as-charged | chain | all | 2.0:1 | 792 | 49.4% | +31211 | 11.728x |
| as-charged | chain | test | 1.0:1 | 381 | 54.1% | +15167 | 3.352x |
| as-charged | chain | test | 1.5:1 | 341 | 49.6% | +16495 | 3.663x |
| as-charged | chain | test | 2.0:1 | 315 | 51.7% | +22804 | 7.181x |
| as-charged | slot | all | 1.0:1 | 715 | 46.6% | -18189 | 0.107x |
| as-charged | slot | all | 1.5:1 | 715 | 45.9% | -11991 | 0.185x |
| as-charged | slot | all | 2.0:1 | 715 | 45.7% | -11292 | 0.194x |
| as-charged | slot | test | 1.0:1 | 270 | 50.0% | -4257 | 0.555x |
| as-charged | slot | test | 1.5:1 | 270 | 49.3% | +1438 | 0.938x |
| as-charged | slot | test | 2.0:1 | 270 | 48.9% | +2060 | 0.979x |
| fut_full_rt | chain | all | 1.0:1 | 897 | 53.2% | +12419 | 1.935x |
| fut_full_rt | chain | all | 1.5:1 | 824 | 49.4% | +19572 | 3.621x |
| fut_full_rt | chain | all | 2.0:1 | 792 | 49.4% | +25527 | 6.650x |
| fut_full_rt | chain | test | 1.0:1 | 381 | 54.1% | +12473 | 2.562x |
| fut_full_rt | chain | test | 1.5:1 | 341 | 49.6% | +14076 | 2.878x |
| fut_full_rt | chain | test | 2.0:1 | 315 | 51.7% | +20560 | 5.743x |
| fut_full_rt | slot | all | 1.0:1 | 715 | 46.6% | -23337 | 0.064x |
| fut_full_rt | slot | all | 1.5:1 | 715 | 45.9% | -17139 | 0.111x |
| fut_full_rt | slot | all | 2.0:1 | 715 | 45.7% | -16440 | 0.116x |
| fut_full_rt | slot | test | 1.0:1 | 270 | 50.0% | -6201 | 0.456x |
| fut_full_rt | slot | test | 1.5:1 | 270 | 49.3% | -506 | 0.772x |
| fut_full_rt | slot | test | 2.0:1 | 270 | 48.9% | +116 | 0.806x |
| spot_rt | chain | all | 1.0:1 | 897 | 53.2% | +3449 | 0.789x |
| spot_rt | chain | all | 1.5:1 | 824 | 49.4% | +11332 | 1.589x |
| spot_rt | chain | all | 2.0:1 | 792 | 49.4% | +17607 | 3.014x |
| spot_rt | chain | test | 1.0:1 | 381 | 54.1% | +8663 | 1.751x |
| spot_rt | chain | test | 1.5:1 | 341 | 49.6% | +10666 | 2.048x |
| spot_rt | chain | test | 2.0:1 | 315 | 51.7% | +17410 | 4.197x |
| spot_rt | slot | all | 1.0:1 | 715 | 46.6% | -30487 | 0.031x |
| spot_rt | slot | all | 1.5:1 | 715 | 45.9% | -24289 | 0.054x |
| spot_rt | slot | all | 2.0:1 | 715 | 45.7% | -23590 | 0.056x |
| spot_rt | slot | test | 1.0:1 | 270 | 50.0% | -8901 | 0.348x |
| spot_rt | slot | test | 1.5:1 | 270 | 49.3% | -3206 | 0.589x |
| spot_rt | slot | test | 2.0:1 | 270 | 48.9% | -2584 | 0.615x |
| 1m_stress | chain | all | 1.0:1 | 897 | 53.2% | -441 | 0.534x |
| 1m_stress | chain | all | 1.5:1 | 824 | 49.4% | +7758 | 1.111x |
| 1m_stress | chain | all | 2.0:1 | 792 | 49.4% | +14159 | 2.135x |
| 1m_stress | chain | test | 1.0:1 | 381 | 54.1% | +7085 | 1.495x |
| 1m_stress | chain | test | 1.5:1 | 341 | 49.6% | +9238 | 1.775x |
| 1m_stress | chain | test | 2.0:1 | 315 | 51.7% | +16072 | 3.672x |
| 1m_stress | slot | all | 1.0:1 | 715 | 46.6% | -33633 | 0.023x |
| 1m_stress | slot | all | 1.5:1 | 715 | 45.9% | -27435 | 0.039x |
| 1m_stress | slot | all | 2.0:1 | 715 | 45.7% | -26736 | 0.041x |
| 1m_stress | slot | test | 1.0:1 | 270 | 50.0% | -10089 | 0.309x |
| 1m_stress | slot | test | 1.5:1 | 270 | 49.3% | -4394 | 0.523x |
| 1m_stress | slot | test | 2.0:1 | 270 | 48.9% | -3772 | 0.546x |

## Chain model per cell (test trades, 2:1) — `fut_full_rt` vs `1m_stress`

| cell | n | WR 2:1 | eq fut_full_rt | eq 1m_stress |
|---|---|---|---|---|
| BNB|tf1 | 31 | 38.7% | 0.841x | 0.805x |
| BNB|tf2 | 20 | 50.0% | 1.067x | 1.038x |
| BNB|tf3 | 9 | 66.7% | 1.135x | 1.121x |
| BNB|tf4 | 5 | 80.0% | 1.126x | 1.118x |
| BNB|tf5 | 2 | 50.0% | 1.034x | 1.031x |
| BTC|tf1 | 30 | 36.7% | 0.904x | 0.872x |
| BTC|tf2 | 22 | 54.5% | 0.957x | 0.932x |
| BTC|tf3 | 8 | 75.0% | 1.160x | 1.149x |
| BTC|tf4 | 4 | 75.0% | 1.091x | 1.086x |
| BTC|tf5 | 2 | 50.0% | 1.180x | 1.177x |
| ETH|tf1 | 30 | 43.3% | 1.021x | 0.985x |
| ETH|tf2 | 20 | 40.0% | 0.998x | 0.974x |
| ETH|tf3 | 7 | 57.1% | 1.172x | 1.162x |
| ETH|tf4 | 4 | 50.0% | 1.221x | 1.215x |
| ETH|tf5 | 2 | 50.0% | 1.140x | 1.137x |
| PAXG|tf1 | 28 | 50.0% | 0.992x | 0.938x |
| PAXG|tf2 | 17 | 70.6% | 1.077x | 1.042x |
| PAXG|tf3 | 6 | 33.3% | 0.934x | 0.922x |
| PAXG|tf4 | 3 | 66.7% | 1.011x | 1.005x |
| PAXG|tf5 | 2 | 0.0% | 0.926x | 0.922x |
| SOL|tf1 | 28 | 64.3% | 1.345x | 1.294x |
| SOL|tf2 | 18 | 55.6% | 1.239x | 1.209x |
| SOL|tf3 | 11 | 63.6% | 1.293x | 1.274x |
| SOL|tf4 | 4 | 50.0% | 1.003x | 0.997x |
| SOL|tf5 | 2 | 100.0% | 1.116x | 1.113x |

Read `as-charged` as the flattering number a run before 2026-11-29 printed; `fut_full_rt` is the number to quote; `1m_stress` is the 1-minute-execution downside. WRs were measured on 1h bars — a true 1m-candle replay also changes the TRADES (windows are 40–360 minutes live, 40–360 hours on this tape), not just the costs.
