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
| as-charged | chain | all | 1.0:1 | 896 | 54.9% | +21549 | 4.825x |
| as-charged | chain | all | 1.5:1 | 823 | 54.3% | +36341 | 19.839x |
| as-charged | chain | all | 2.0:1 | 797 | 52.4% | +28888 | 9.299x |
| as-charged | chain | test | 1.0:1 | 382 | 55.2% | +7910 | 1.625x |
| as-charged | chain | test | 1.5:1 | 341 | 54.0% | +20064 | 5.379x |
| as-charged | chain | test | 2.0:1 | 316 | 50.6% | +13683 | 2.908x |
| as-charged | slot | all | 1.0:1 | 715 | 51.0% | -350 | 0.649x |
| as-charged | slot | all | 1.5:1 | 715 | 50.2% | +8061 | 1.352x |
| as-charged | slot | all | 2.0:1 | 715 | 50.1% | +12155 | 1.894x |
| as-charged | slot | test | 1.0:1 | 270 | 53.7% | -942 | 0.781x |
| as-charged | slot | test | 1.5:1 | 270 | 52.2% | +3599 | 1.177x |
| as-charged | slot | test | 2.0:1 | 270 | 51.9% | +5445 | 1.375x |
| fut_full_rt | chain | all | 1.0:1 | 896 | 54.9% | +21549 | 4.825x |
| fut_full_rt | chain | all | 1.5:1 | 823 | 54.3% | +36341 | 19.839x |
| fut_full_rt | chain | all | 2.0:1 | 797 | 52.4% | +28888 | 9.299x |
| fut_full_rt | chain | test | 1.0:1 | 382 | 55.2% | +7910 | 1.625x |
| fut_full_rt | chain | test | 1.5:1 | 341 | 54.0% | +20064 | 5.379x |
| fut_full_rt | chain | test | 2.0:1 | 316 | 50.6% | +13683 | 2.908x |
| fut_full_rt | slot | all | 1.0:1 | 715 | 51.0% | -350 | 0.649x |
| fut_full_rt | slot | all | 1.5:1 | 715 | 50.2% | +8061 | 1.352x |
| fut_full_rt | slot | all | 2.0:1 | 715 | 50.1% | +12155 | 1.894x |
| fut_full_rt | slot | test | 1.0:1 | 270 | 53.7% | -942 | 0.781x |
| fut_full_rt | slot | test | 1.5:1 | 270 | 52.2% | +3599 | 1.177x |
| fut_full_rt | slot | test | 2.0:1 | 270 | 51.9% | +5445 | 1.375x |
| spot_rt | chain | all | 1.0:1 | 896 | 54.9% | +12589 | 1.971x |
| spot_rt | chain | all | 1.5:1 | 823 | 54.3% | +28111 | 8.729x |
| spot_rt | chain | all | 2.0:1 | 797 | 52.4% | +20918 | 4.196x |
| spot_rt | chain | test | 1.0:1 | 382 | 55.2% | +4090 | 1.109x |
| spot_rt | chain | test | 1.5:1 | 341 | 54.0% | +16654 | 3.829x |
| spot_rt | chain | test | 2.0:1 | 316 | 50.6% | +10523 | 2.121x |
| spot_rt | slot | all | 1.0:1 | 715 | 51.0% | -7500 | 0.317x |
| spot_rt | slot | all | 1.5:1 | 715 | 50.2% | +911 | 0.661x |
| spot_rt | slot | all | 2.0:1 | 715 | 50.1% | +5005 | 0.926x |
| spot_rt | slot | test | 1.0:1 | 270 | 53.7% | -3642 | 0.596x |
| spot_rt | slot | test | 1.5:1 | 270 | 52.2% | +899 | 0.899x |
| spot_rt | slot | test | 2.0:1 | 270 | 51.9% | +2745 | 1.050x |
| 1m_stress | chain | all | 1.0:1 | 896 | 54.9% | +8679 | 1.332x |
| 1m_stress | chain | all | 1.5:1 | 823 | 54.3% | +24509 | 6.090x |
| 1m_stress | chain | all | 2.0:1 | 797 | 52.4% | +17414 | 2.955x |
| 1m_stress | chain | test | 1.0:1 | 382 | 55.2% | +2488 | 0.944x |
| 1m_stress | chain | test | 1.5:1 | 341 | 54.0% | +15212 | 3.316x |
| 1m_stress | chain | test | 2.0:1 | 316 | 50.6% | +9165 | 1.852x |
| 1m_stress | slot | all | 1.0:1 | 715 | 51.0% | -10646 | 0.232x |
| 1m_stress | slot | all | 1.5:1 | 715 | 50.2% | -2235 | 0.482x |
| 1m_stress | slot | all | 2.0:1 | 715 | 50.1% | +1859 | 0.676x |
| 1m_stress | slot | test | 1.0:1 | 270 | 53.7% | -4830 | 0.529x |
| 1m_stress | slot | test | 1.5:1 | 270 | 52.2% | -289 | 0.798x |
| 1m_stress | slot | test | 2.0:1 | 270 | 51.9% | +1557 | 0.932x |

## Chain model per cell (test trades, 2:1) — `fut_full_rt` vs `1m_stress`

| cell | n | WR 2:1 | eq fut_full_rt | eq 1m_stress |
|---|---|---|---|---|
| BNB|tf1 | 29 | 48.3% | 0.915x | 0.879x |
| BNB|tf2 | 19 | 42.1% | 1.062x | 1.035x |
| BNB|tf3 | 9 | 66.7% | 1.135x | 1.121x |
| BNB|tf4 | 5 | 80.0% | 1.126x | 1.118x |
| BNB|tf5 | 3 | 66.7% | 1.054x | 1.049x |
| BTC|tf1 | 29 | 37.9% | 0.970x | 0.937x |
| BTC|tf2 | 20 | 60.0% | 1.056x | 1.031x |
| BTC|tf3 | 8 | 75.0% | 1.160x | 1.149x |
| BTC|tf4 | 4 | 75.0% | 1.091x | 1.086x |
| BTC|tf5 | 2 | 50.0% | 1.004x | 1.001x |
| ETH|tf1 | 29 | 55.2% | 1.245x | 1.202x |
| ETH|tf2 | 19 | 52.6% | 1.200x | 1.173x |
| ETH|tf3 | 7 | 57.1% | 1.172x | 1.162x |
| ETH|tf4 | 4 | 50.0% | 1.221x | 1.215x |
| ETH|tf5 | 2 | 50.0% | 1.140x | 1.137x |
| PAXG|tf1 | 27 | 48.1% | 0.921x | 0.872x |
| PAXG|tf2 | 17 | 58.8% | 1.024x | 0.990x |
| PAXG|tf3 | 8 | 37.5% | 0.987x | 0.971x |
| PAXG|tf4 | 3 | 66.7% | 1.011x | 1.005x |
| PAXG|tf5 | 2 | 0.0% | 0.926x | 0.922x |
| SOL|tf1 | 32 | 43.8% | 0.889x | 0.850x |
| SOL|tf2 | 21 | 38.1% | 0.768x | 0.746x |
| SOL|tf3 | 11 | 54.5% | 1.124x | 1.107x |
| SOL|tf4 | 4 | 75.0% | 1.071x | 1.065x |
| SOL|tf5 | 2 | 50.0% | 0.978x | 0.975x |

Read `as-charged` as the flattering number a run before 2026-11-29 printed; `fut_full_rt` is the number to quote; `1m_stress` is the 1-minute-execution downside. WRs were measured on 1h bars — a true 1m-candle replay also changes the TRADES (windows are 40–360 minutes live, 40–360 hours on this tape), not just the costs.
