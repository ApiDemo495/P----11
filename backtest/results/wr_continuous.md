# Continuous trading — trade after trade after trade

4662 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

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
| chain | all | 1.0:1 | 894 | 51.1% | -7529 | 0.260x |
| chain | all | 1.5:1 | 832 | 49.2% | +8697 | 1.270x |
| chain | all | 2.0:1 | 791 | 50.4% | +18059 | 3.239x |
| chain | test | 1.0:1 | 379 | 53.6% | +1303 | 0.833x |
| chain | test | 1.5:1 | 345 | 49.6% | +7121 | 1.486x |
| chain | test | 2.0:1 | 314 | 50.6% | +9330 | 1.910x |
| slot | all | 1.0:1 | 715 | 45.6% | -21215 | 0.079x |
| slot | all | 1.5:1 | 715 | 45.2% | -14102 | 0.151x |
| slot | all | 2.0:1 | 715 | 45.0% | -13470 | 0.157x |
| slot | test | 1.0:1 | 270 | 49.3% | -4956 | 0.518x |
| slot | test | 1.5:1 | 270 | 48.9% | +1497 | 0.944x |
| slot | test | 2.0:1 | 270 | 48.5% | +2934 | 1.062x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 29 | 48.6% | 48.5% | 44.8% | -1064 | 0.891x |
| BNB|tf2 | 19 | 52.0% | 54.2% | 42.1% | +720 | 1.062x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1409 | 1.135x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1272 | 1.126x |
| BNB|tf5 | 2 | 66.7% | 50.0% | 50.0% | +349 | 1.034x |
| BTC|tf1 | 30 | 42.4% | 37.5% | 43.3% | -421 | 0.947x |
| BTC|tf2 | 21 | 59.1% | 38.1% | 57.1% | +293 | 1.019x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1577 | 1.160x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +997 | 1.091x |
| BTC|tf5 | 3 | 66.7% | 66.7% | 66.7% | -84 | 0.987x |
| ETH|tf1 | 29 | 51.5% | 44.8% | 44.8% | +864 | 1.072x |
| ETH|tf2 | 19 | 47.8% | 52.6% | 47.4% | +625 | 1.049x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1690 | 1.172x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2248 | 1.221x |
| ETH|tf5 | 4 | 0.0% | 0.0% | 0.0% | -2992 | 0.731x |
| PAXG|tf1 | 27 | 60.7% | 37.9% | 55.6% | -293 | 0.969x |
| PAXG|tf2 | 18 | 70.0% | 57.9% | 61.1% | +184 | 1.016x |
| PAXG|tf3 | 6 | 57.1% | 42.9% | 16.7% | -1084 | 0.896x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +115 | 1.011x |
| PAXG|tf5 | 2 | 50.0% | 50.0% | 50.0% | -583 | 0.941x |
| SOL|tf1 | 29 | 58.5% | 50.0% | 51.7% | +1654 | 1.150x |
| SOL|tf2 | 20 | 39.1% | 63.6% | 40.0% | +159 | 0.987x |
| SOL|tf3 | 10 | 45.5% | 50.0% | 50.0% | -321 | 0.946x |
| SOL|tf4 | 4 | 33.3% | 75.0% | 75.0% | +881 | 1.071x |
| SOL|tf5 | 2 | 25.0% | 33.3% | 100.0% | +1133 | 1.116x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 48.0% | 48.0% | 48.0% | -163 | 0.975x |
| BNB|tf2 | 17 | 35.3% | 29.4% | 29.4% | -1945 | 0.817x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1839 | 1.192x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1252 | 1.127x |
| BNB|tf5 | 2 | 0.0% | 0.0% | 0.0% | -1767 | 0.830x |
| BTC|tf1 | 25 | 32.0% | 32.0% | 32.0% | -1430 | 0.859x |
| BTC|tf2 | 17 | 23.5% | 23.5% | 23.5% | -2640 | 0.764x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +689 | 1.063x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1047 | 0.898x |
| BTC|tf5 | 2 | 50.0% | 50.0% | 50.0% | -839 | 0.916x |
| ETH|tf1 | 25 | 40.0% | 40.0% | 40.0% | -786 | 0.912x |
| ETH|tf2 | 17 | 47.1% | 47.1% | 47.1% | -1503 | 0.854x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1435 | 1.142x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +873 | 1.087x |
| ETH|tf5 | 2 | 0.0% | 0.0% | 0.0% | -1004 | 0.902x |
| PAXG|tf1 | 25 | 60.0% | 60.0% | 60.0% | -105 | 0.987x |
| PAXG|tf2 | 17 | 58.8% | 58.8% | 58.8% | +163 | 1.014x |
| PAXG|tf3 | 7 | 57.1% | 57.1% | 57.1% | +271 | 1.024x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -879 | 0.914x |
| PAXG|tf5 | 2 | 100.0% | 100.0% | 100.0% | +415 | 1.042x |
| SOL|tf1 | 25 | 60.0% | 60.0% | 60.0% | +3400 | 1.363x |
| SOL|tf2 | 17 | 52.9% | 52.9% | 52.9% | +3078 | 1.321x |
| SOL|tf3 | 7 | 71.4% | 71.4% | 71.4% | +3111 | 1.332x |
| SOL|tf4 | 3 | 66.7% | 66.7% | 66.7% | -1098 | 0.883x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1614 | 1.155x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| fused-score | 117 | 46.2% | -6171 |
| formula-lean | 64 | 51.6% | +1276 |
| mandate:fade_prev | 38 | 47.4% | +823 |
| tape-coherence | 28 | 64.3% | +6400 |
| impulse-rescue | 16 | 43.8% | +3767 |
| weak-fused-score | 13 | 46.2% | -57 |
| mandate:hold:mom43200 | 11 | 54.5% | +1319 |
| brain-consensus | 10 | 50.0% | +509 |
| forward-rescue | 8 | 62.5% | -64 |
| mandate:hold:mom525600 | 5 | 80.0% | +1358 |
| mandate:hold:mom7200 | 2 | 100.0% | +317 |
| mandate:hold:mom129600 | 1 | 100.0% | +44 |
| mandate:hold:mom10080 | 1 | 0.0% | -192 |
