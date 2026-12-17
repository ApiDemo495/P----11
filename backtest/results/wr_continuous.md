# Continuous trading — trade after trade after trade

4640 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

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
| chain | all | 1.0:1 | 894 | 54.7% | +39848 | 30.574x |
| chain | all | 1.5:1 | 812 | 53.8% | +52094 | 93.256x |
| chain | all | 2.0:1 | 789 | 51.7% | +45810 | 47.287x |
| chain | test | 1.0:1 | 387 | 60.2% | +33198 | 20.914x |
| chain | test | 1.5:1 | 337 | 58.2% | +36525 | 28.043x |
| chain | test | 2.0:1 | 313 | 55.6% | +28798 | 13.213x |
| slot | all | 1.0:1 | 715 | 53.6% | +21676 | 5.971x |
| slot | all | 1.5:1 | 715 | 52.6% | +33640 | 17.396x |
| slot | all | 2.0:1 | 715 | 52.4% | +37704 | 24.228x |
| slot | test | 1.0:1 | 270 | 54.4% | +13592 | 3.362x |
| slot | test | 1.5:1 | 270 | 53.3% | +23038 | 8.096x |
| slot | test | 2.0:1 | 270 | 53.0% | +24832 | 9.385x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 29 | 67.6% | 59.4% | 58.6% | +1295 | 1.125x |
| BNB|tf2 | 20 | 57.7% | 54.2% | 60.0% | +3097 | 1.342x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1409 | 1.135x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1272 | 1.126x |
| BNB|tf5 | 3 | 75.0% | 100.0% | 66.7% | +605 | 1.054x |
| BTC|tf1 | 31 | 39.4% | 37.5% | 41.9% | +593 | 1.046x |
| BTC|tf2 | 20 | 59.1% | 38.1% | 60.0% | +639 | 1.056x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1577 | 1.160x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +997 | 1.091x |
| BTC|tf5 | 2 | 66.7% | 100.0% | 100.0% | +126 | 1.013x |
| ETH|tf1 | 31 | 72.7% | 72.4% | 64.5% | +2885 | 1.304x |
| ETH|tf2 | 19 | 65.2% | 78.9% | 52.6% | +1658 | 1.163x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1690 | 1.172x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2248 | 1.221x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +677 | 1.069x |
| PAXG|tf1 | 27 | 50.0% | 57.1% | 48.1% | -509 | 0.948x |
| PAXG|tf2 | 18 | 50.0% | 55.6% | 27.8% | -1430 | 0.865x |
| PAXG|tf3 | 7 | 57.1% | 71.4% | 57.1% | -49 | 0.992x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +115 | 1.011x |
| PAXG|tf5 | 2 | 33.3% | 0.0% | 0.0% | -743 | 0.926x |
| SOL|tf1 | 29 | 45.0% | 47.1% | 48.3% | +1800 | 1.168x |
| SOL|tf2 | 18 | 67.9% | 70.0% | 55.6% | +1242 | 1.106x |
| SOL|tf3 | 10 | 84.6% | 55.6% | 70.0% | +4135 | 1.454x |
| SOL|tf4 | 3 | 66.7% | 60.0% | 66.7% | +2337 | 1.239x |
| SOL|tf5 | 2 | 100.0% | 100.0% | 100.0% | +1133 | 1.116x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 56.0% | 56.0% | 56.0% | +2289 | 1.244x |
| BNB|tf2 | 17 | 64.7% | 58.8% | 58.8% | +2326 | 1.247x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1839 | 1.192x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1252 | 1.127x |
| BNB|tf5 | 2 | 100.0% | 100.0% | 100.0% | +1129 | 1.116x |
| BTC|tf1 | 25 | 52.0% | 48.0% | 48.0% | +1737 | 1.176x |
| BTC|tf2 | 17 | 23.5% | 23.5% | 23.5% | -2640 | 0.764x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +689 | 1.063x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1047 | 0.898x |
| BTC|tf5 | 2 | 0.0% | 0.0% | 0.0% | -949 | 0.906x |
| ETH|tf1 | 25 | 64.0% | 64.0% | 64.0% | +3168 | 1.348x |
| ETH|tf2 | 17 | 52.9% | 52.9% | 52.9% | +1682 | 1.171x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1435 | 1.142x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +873 | 1.087x |
| ETH|tf5 | 2 | 50.0% | 50.0% | 50.0% | -268 | 0.971x |
| PAXG|tf1 | 25 | 44.0% | 44.0% | 44.0% | -947 | 0.907x |
| PAXG|tf2 | 17 | 47.1% | 47.1% | 47.1% | -173 | 0.980x |
| PAXG|tf3 | 7 | 42.9% | 28.6% | 28.6% | -388 | 0.959x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -879 | 0.914x |
| PAXG|tf5 | 2 | 100.0% | 100.0% | 100.0% | +415 | 1.042x |
| SOL|tf1 | 25 | 56.0% | 56.0% | 56.0% | +3089 | 1.322x |
| SOL|tf2 | 17 | 58.8% | 58.8% | 58.8% | +4098 | 1.465x |
| SOL|tf3 | 7 | 71.4% | 71.4% | 71.4% | +2446 | 1.243x |
| SOL|tf4 | 3 | 66.7% | 66.7% | 66.7% | +2041 | 1.207x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1614 | 1.155x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| brain-consensus | 148 | 53.4% | +12679 |
| mandate:fade_prev | 36 | 55.6% | +2142 |
| forward-rescue | 32 | 53.1% | +1705 |
| impulse-rescue | 29 | 62.1% | +6573 |
| PA rejection (anti-trap fade) | 24 | 62.5% | +1230 |
| tape-coherence | 16 | 50.0% | +1673 |
| fused-score | 8 | 75.0% | +673 |
| tape-drift-fade | 6 | 83.3% | +389 |
| weak-fused-score | 5 | 40.0% | +1716 |
| noise-gate fallback | 4 | 25.0% | +334 |
| mandate:hold:mom43200 | 2 | 50.0% | -577 |
| mandate:hold:mom525600 | 1 | 100.0% | +575 |
| mandate:hold:mom129600 | 1 | 100.0% | +246 |
| mandate:hold:mom10080 | 1 | 0.0% | -559 |
