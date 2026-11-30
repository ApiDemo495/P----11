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
| as-charged | chain | all | 1.0:1 | 894 | 54.9% | +28992 | 10.458x |
| as-charged | chain | all | 1.5:1 | 819 | 53.5% | +28340 | 8.877x |
| as-charged | chain | all | 2.0:1 | 779 | 52.5% | +35598 | 18.318x |
| as-charged | chain | test | 1.0:1 | 386 | 55.7% | +21761 | 6.667x |
| as-charged | chain | test | 1.5:1 | 340 | 52.4% | +19016 | 4.805x |
| as-charged | chain | test | 2.0:1 | 304 | 54.3% | +24547 | 8.622x |
| as-charged | slot | all | 1.0:1 | 715 | 50.6% | -2041 | 0.543x |
| as-charged | slot | all | 1.5:1 | 715 | 49.5% | +4481 | 0.951x |
| as-charged | slot | all | 2.0:1 | 715 | 49.4% | +6768 | 1.138x |
| as-charged | slot | test | 1.0:1 | 270 | 49.6% | -5666 | 0.483x |
| as-charged | slot | test | 1.5:1 | 270 | 48.1% | -1071 | 0.733x |
| as-charged | slot | test | 2.0:1 | 270 | 47.8% | -634 | 0.754x |
| fut_full_rt | chain | all | 1.0:1 | 894 | 54.9% | +28992 | 10.458x |
| fut_full_rt | chain | all | 1.5:1 | 819 | 53.5% | +28340 | 8.877x |
| fut_full_rt | chain | all | 2.0:1 | 779 | 52.5% | +35598 | 18.318x |
| fut_full_rt | chain | test | 1.0:1 | 386 | 55.7% | +21761 | 6.667x |
| fut_full_rt | chain | test | 1.5:1 | 340 | 52.4% | +19016 | 4.805x |
| fut_full_rt | chain | test | 2.0:1 | 304 | 54.3% | +24547 | 8.622x |
| fut_full_rt | slot | all | 1.0:1 | 715 | 50.6% | -2041 | 0.543x |
| fut_full_rt | slot | all | 1.5:1 | 715 | 49.5% | +4481 | 0.951x |
| fut_full_rt | slot | all | 2.0:1 | 715 | 49.4% | +6768 | 1.138x |
| fut_full_rt | slot | test | 1.0:1 | 270 | 49.6% | -5666 | 0.483x |
| fut_full_rt | slot | test | 1.5:1 | 270 | 48.1% | -1071 | 0.733x |
| fut_full_rt | slot | test | 2.0:1 | 270 | 47.8% | -634 | 0.754x |
| spot_rt | chain | all | 1.0:1 | 894 | 54.9% | +20052 | 4.283x |
| spot_rt | chain | all | 1.5:1 | 819 | 53.5% | +20150 | 3.918x |
| spot_rt | chain | all | 2.0:1 | 779 | 52.5% | +27808 | 8.421x |
| spot_rt | chain | test | 1.0:1 | 386 | 55.7% | +17901 | 4.538x |
| spot_rt | chain | test | 1.5:1 | 340 | 52.4% | +15616 | 3.424x |
| spot_rt | chain | test | 2.0:1 | 304 | 54.3% | +21507 | 6.373x |
| spot_rt | slot | all | 1.0:1 | 715 | 50.6% | -9191 | 0.265x |
| spot_rt | slot | all | 1.5:1 | 715 | 49.5% | -2669 | 0.465x |
| spot_rt | slot | all | 2.0:1 | 715 | 49.4% | -382 | 0.556x |
| spot_rt | slot | test | 1.0:1 | 270 | 49.6% | -8366 | 0.369x |
| spot_rt | slot | test | 1.5:1 | 270 | 48.1% | -3771 | 0.559x |
| spot_rt | slot | test | 2.0:1 | 270 | 47.8% | -3334 | 0.575x |
| 1m_stress | chain | all | 1.0:1 | 894 | 54.9% | +16178 | 2.907x |
| 1m_stress | chain | all | 1.5:1 | 819 | 53.5% | +16586 | 2.743x |
| 1m_stress | chain | all | 2.0:1 | 779 | 52.5% | +24404 | 5.992x |
| 1m_stress | chain | test | 1.0:1 | 386 | 55.7% | +16283 | 3.861x |
| 1m_stress | chain | test | 1.5:1 | 340 | 52.4% | +14168 | 2.962x |
| 1m_stress | chain | test | 2.0:1 | 304 | 54.3% | +20201 | 5.594x |
| 1m_stress | slot | all | 1.0:1 | 715 | 50.6% | -12337 | 0.194x |
| 1m_stress | slot | all | 1.5:1 | 715 | 49.5% | -5815 | 0.339x |
| 1m_stress | slot | all | 2.0:1 | 715 | 49.4% | -3528 | 0.406x |
| 1m_stress | slot | test | 1.0:1 | 270 | 49.6% | -9554 | 0.327x |
| 1m_stress | slot | test | 1.5:1 | 270 | 48.1% | -4959 | 0.497x |
| 1m_stress | slot | test | 2.0:1 | 270 | 47.8% | -4522 | 0.510x |

## Chain model per cell (test trades, 2:1) — `fut_full_rt` vs `1m_stress`

| cell | n | WR 2:1 | eq fut_full_rt | eq 1m_stress |
|---|---|---|---|---|
| BNB|tf1 | 27 | 55.6% | 1.026x | 0.988x |
| BNB|tf2 | 19 | 42.1% | 1.062x | 1.035x |
| BNB|tf3 | 9 | 66.7% | 1.135x | 1.121x |
| BNB|tf4 | 5 | 80.0% | 1.126x | 1.118x |
| BNB|tf5 | 2 | 50.0% | 1.098x | 1.095x |
| BTC|tf1 | 29 | 48.3% | 0.934x | 0.902x |
| BTC|tf2 | 20 | 60.0% | 1.056x | 1.031x |
| BTC|tf3 | 8 | 75.0% | 1.160x | 1.149x |
| BTC|tf4 | 4 | 75.0% | 1.091x | 1.086x |
| BTC|tf5 | 2 | 100.0% | 1.181x | 1.178x |
| ETH|tf1 | 28 | 53.6% | 1.193x | 1.154x |
| ETH|tf2 | 19 | 47.4% | 1.196x | 1.169x |
| ETH|tf3 | 7 | 57.1% | 1.172x | 1.162x |
| ETH|tf4 | 4 | 50.0% | 1.221x | 1.215x |
| ETH|tf5 | 2 | 100.0% | 1.242x | 1.239x |
| PAXG|tf1 | 28 | 46.4% | 0.986x | 0.933x |
| PAXG|tf2 | 16 | 62.5% | 1.095x | 1.061x |
| PAXG|tf3 | 7 | 28.6% | 0.888x | 0.875x |
| PAXG|tf4 | 3 | 66.7% | 1.011x | 1.005x |
| PAXG|tf5 | 2 | 0.0% | 0.926x | 0.922x |
| SOL|tf1 | 28 | 46.4% | 1.100x | 1.057x |
| SOL|tf2 | 19 | 57.9% | 1.099x | 1.071x |
| SOL|tf3 | 10 | 60.0% | 1.221x | 1.204x |
| SOL|tf4 | 4 | 75.0% | 1.020x | 1.014x |
| SOL|tf5 | 2 | 100.0% | 1.116x | 1.113x |

Read `as-charged` as the flattering number a run before 2026-11-29 printed; `fut_full_rt` is the number to quote; `1m_stress` is the 1-minute-execution downside. WRs were measured on 1h bars — a true 1m-candle replay also changes the TRADES (windows are 40–360 minutes live, 40–360 hours on this tape), not just the costs.
