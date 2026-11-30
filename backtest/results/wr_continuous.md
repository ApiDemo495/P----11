# Continuous trading — trade after trade after trade

4663 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

* **chain** = strict continuous: a trade runs until TP/SL or its window close, and the next trade enters the very next bar — never out of the market.
* **slot** = one trade per window slot, back to back (a trade closed early sits flat until the next slot).

Sides are the app's PUBLISHED calls (`res["direction"]`, mandate mask included) at each entry bar. First-touch TP/SL, SL wins same-bar ties, unresolved -> sign at window close (tie = loss).

## Data & cost model — read before quoting an equity number

* **Bars**: real Binance Vision **1h** klines (the KevinSherry2016/Crypto mirror) — an HOURLY stand-in for the app's native **1m** candles (`app/feed.py`: REST interval=1m + `@kline_1m`). One bar = one hour, so the TF windows below are W bars = 40/60/130/247/360 HOURS here vs 40-360 MINUTES live. Not yet verified on 1m candles: set `WR_INTERVAL=1m` once 1m klines are in the mirror to run the same harness at live cadence.
* **Settlement**: first-touch inside each bar's high/low; if both TP and SL fit inside the same bar the SL is assumed first (conservative).
* **Friction**: FULL round trip per trade (taker fee + measured slippage, both legs) = 12/12/14/14/20 bps of entry for BTC/ETH/BNB/SOL/PAXG on the app's real order path (Binance USDⓈ-M MARKET, `/fapi/v1/order`). Runs before 2026-11-29 charged half a round trip; `backtest/wr_costs.py` re-prices those under honest 1m-execution costs.

## Pooled win rate (break-even: 50% at 1:1, 40% at 1.5:1, 33.3% at 2:1)

| model | scope | R | trades | WR | cumulative bps | equity x |
|---|---|---|---|---|---|---|
| chain | all | 1.0:1 | 904 | 52.3% | +1955 | 0.683x |
| chain | all | 1.5:1 | 827 | 50.9% | +10577 | 1.529x |
| chain | all | 2.0:1 | 787 | 51.0% | +17681 | 3.102x |
| chain | test | 1.0:1 | 387 | 53.0% | +7328 | 1.538x |
| chain | test | 1.5:1 | 342 | 50.9% | +14456 | 3.080x |
| chain | test | 2.0:1 | 309 | 50.5% | +13524 | 2.884x |
| slot | all | 1.0:1 | 715 | 48.4% | -23541 | 0.064x |
| slot | all | 1.5:1 | 715 | 47.4% | -18006 | 0.103x |
| slot | all | 2.0:1 | 715 | 47.3% | -16315 | 0.117x |
| slot | test | 1.0:1 | 270 | 50.4% | -7096 | 0.419x |
| slot | test | 1.5:1 | 270 | 48.5% | -3182 | 0.595x |
| slot | test | 2.0:1 | 270 | 48.1% | -2742 | 0.612x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 27 | 44.4% | 41.9% | 55.6% | +337 | 1.026x |
| BNB|tf2 | 19 | 52.0% | 54.2% | 42.1% | +720 | 1.062x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1409 | 1.135x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1272 | 1.126x |
| BNB|tf5 | 2 | 50.0% | 50.0% | 50.0% | +980 | 1.098x |
| BTC|tf1 | 29 | 39.4% | 50.0% | 48.3% | -611 | 0.934x |
| BTC|tf2 | 21 | 59.1% | 38.1% | 57.1% | +293 | 1.019x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1577 | 1.160x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +997 | 1.091x |
| BTC|tf5 | 2 | 100.0% | 100.0% | 100.0% | +1807 | 1.181x |
| ETH|tf1 | 29 | 48.5% | 37.9% | 44.8% | -265 | 0.959x |
| ETH|tf2 | 19 | 43.5% | 47.4% | 42.1% | +589 | 1.045x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1690 | 1.172x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2248 | 1.221x |
| ETH|tf5 | 2 | 33.3% | 33.3% | 50.0% | +1485 | 1.140x |
| PAXG|tf1 | 26 | 64.3% | 71.4% | 50.0% | -26 | 0.995x |
| PAXG|tf2 | 16 | 57.1% | 55.0% | 62.5% | +927 | 1.095x |
| PAXG|tf3 | 8 | 85.7% | 37.5% | 37.5% | -762 | 0.923x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +115 | 1.011x |
| PAXG|tf5 | 2 | 0.0% | 0.0% | 0.0% | -743 | 0.926x |
| SOL|tf1 | 30 | 56.1% | 44.1% | 43.3% | +1170 | 1.093x |
| SOL|tf2 | 21 | 50.0% | 47.8% | 33.3% | -1682 | 0.822x |
| SOL|tf3 | 10 | 33.3% | 50.0% | 40.0% | -2017 | 0.802x |
| SOL|tf4 | 4 | 33.3% | 75.0% | 75.0% | +881 | 1.071x |
| SOL|tf5 | 2 | 50.0% | 66.7% | 100.0% | +1133 | 1.116x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 56.0% | 56.0% | 56.0% | +851 | 1.077x |
| BNB|tf2 | 17 | 35.3% | 29.4% | 29.4% | -1945 | 0.817x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1839 | 1.192x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1252 | 1.127x |
| BNB|tf5 | 2 | 50.0% | 50.0% | 50.0% | -58 | 0.991x |
| BTC|tf1 | 25 | 52.0% | 48.0% | 48.0% | -144 | 0.977x |
| BTC|tf2 | 17 | 23.5% | 23.5% | 23.5% | -2640 | 0.764x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +689 | 1.063x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1047 | 0.898x |
| BTC|tf5 | 2 | 50.0% | 50.0% | 50.0% | -839 | 0.916x |
| ETH|tf1 | 25 | 56.0% | 52.0% | 52.0% | -401 | 0.948x |
| ETH|tf2 | 17 | 47.1% | 47.1% | 47.1% | -1503 | 0.854x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1435 | 1.142x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +873 | 1.087x |
| ETH|tf5 | 2 | 50.0% | 50.0% | 50.0% | -268 | 0.971x |
| PAXG|tf1 | 25 | 60.0% | 60.0% | 60.0% | -602 | 0.939x |
| PAXG|tf2 | 17 | 35.3% | 35.3% | 35.3% | -534 | 0.946x |
| PAXG|tf3 | 7 | 57.1% | 42.9% | 42.9% | -69 | 0.990x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -879 | 0.914x |
| PAXG|tf5 | 2 | 100.0% | 100.0% | 100.0% | +415 | 1.042x |
| SOL|tf1 | 25 | 52.0% | 48.0% | 48.0% | +344 | 1.007x |
| SOL|tf2 | 17 | 47.1% | 47.1% | 47.1% | +1861 | 1.176x |
| SOL|tf3 | 7 | 42.9% | 42.9% | 42.9% | -1152 | 0.873x |
| SOL|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1835 | 0.820x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1614 | 1.155x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| formula-lean | 129 | 53.5% | +3992 |
| mandate:fade_prev | 36 | 36.1% | -1092 |
| impulse-rescue | 35 | 60.0% | +8768 |
| brain-consensus | 24 | 29.2% | -3823 |
| forward-rescue | 23 | 47.8% | -3697 |
| tape-coherence | 22 | 59.1% | +5013 |
| mandate:hold:mom43200 | 13 | 69.2% | +4047 |
| fused-score | 7 | 57.1% | +1152 |
| mandate:hold:mom525600 | 6 | 83.3% | +1518 |
| noise-gate fallback | 5 | 0.0% | -2838 |
| weak-fused-score | 4 | 0.0% | -734 |
| mandate:hold:mom7200 | 2 | 100.0% | +317 |
| mandate:hold:mom10080 | 2 | 50.0% | +655 |
| mandate:hold:mom129600 | 1 | 100.0% | +246 |
