# Continuous trading — trade after trade after trade

4666 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

* **chain** = strict continuous: a trade runs until TP/SL or its window close, and the next trade enters the very next bar — never out of the market.
* **slot** = one trade per window slot, back to back (a trade closed early sits flat until the next slot).

Sides are the app's PUBLISHED calls (`res["direction"]`, mandate mask included) at each entry bar. First-touch TP/SL, SL wins same-bar ties, unresolved -> sign at window close (tie = loss). Friction per trade.

## Pooled win rate (break-even: 50% at 1:1, 40% at 1.5:1, 33.3% at 2:1)

| model | scope | R | trades | WR | cumulative bps | equity x |
|---|---|---|---|---|---|---|
| chain | all | 1.0:1 | 899 | 50.7% | -2607 | 0.421x |
| chain | all | 1.5:1 | 826 | 49.4% | -1072 | 0.485x |
| chain | all | 2.0:1 | 796 | 49.4% | +576 | 0.553x |
| chain | test | 1.0:1 | 380 | 50.8% | +2650 | 0.952x |
| chain | test | 1.5:1 | 338 | 50.3% | +7892 | 1.597x |
| chain | test | 2.0:1 | 320 | 50.3% | +8564 | 1.668x |
| slot | all | 1.0:1 | 715 | 45.9% | -26434 | 0.046x |
| slot | all | 1.5:1 | 715 | 45.2% | -23301 | 0.060x |
| slot | all | 2.0:1 | 715 | 45.0% | -23360 | 0.059x |
| slot | test | 1.0:1 | 270 | 47.4% | -9531 | 0.322x |
| slot | test | 1.5:1 | 270 | 46.3% | -6160 | 0.439x |
| slot | test | 2.0:1 | 270 | 45.9% | -6049 | 0.439x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 31 | 41.2% | 51.5% | 38.7% | -1846 | 0.823x |
| BNB|tf2 | 20 | 52.0% | 52.4% | 50.0% | +904 | 1.082x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1472 | 1.142x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1307 | 1.130x |
| BNB|tf5 | 2 | 66.7% | 100.0% | 100.0% | +1297 | 1.133x |
| BTC|tf1 | 30 | 36.4% | 40.6% | 40.0% | -687 | 0.922x |
| BTC|tf2 | 22 | 54.5% | 33.3% | 54.5% | -215 | 0.970x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1625 | 1.165x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +1021 | 1.094x |
| BTC|tf5 | 2 | 66.7% | 100.0% | 50.0% | +1812 | 1.181x |
| ETH|tf1 | 30 | 45.5% | 36.7% | 40.0% | -1848 | 0.819x |
| ETH|tf2 | 20 | 47.8% | 45.0% | 45.0% | +292 | 1.014x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1732 | 1.177x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2272 | 1.223x |
| ETH|tf5 | 2 | 66.7% | 66.7% | 50.0% | +1497 | 1.141x |
| PAXG|tf1 | 26 | 58.6% | 57.7% | 57.7% | +265 | 1.025x |
| PAXG|tf2 | 18 | 70.0% | 66.7% | 61.1% | +333 | 1.032x |
| PAXG|tf3 | 7 | 28.6% | 57.1% | 57.1% | +330 | 1.032x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +145 | 1.014x |
| PAXG|tf5 | 2 | 0.0% | 0.0% | 0.0% | -723 | 0.928x |
| SOL|tf1 | 29 | 53.7% | 53.1% | 48.3% | +862 | 1.066x |
| SOL|tf2 | 21 | 52.0% | 50.0% | 57.1% | -54 | 0.969x |
| SOL|tf3 | 11 | 18.2% | 18.2% | 18.2% | -5482 | 0.562x |
| SOL|tf4 | 4 | 16.7% | 75.0% | 75.0% | +909 | 1.074x |
| SOL|tf5 | 3 | 50.0% | 33.3% | 66.7% | +1342 | 1.090x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 52.0% | 52.0% | 52.0% | +106 | 1.002x |
| BNB|tf2 | 17 | 29.4% | 23.5% | 23.5% | -2873 | 0.746x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1888 | 1.198x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1273 | 1.129x |
| BNB|tf5 | 2 | 0.0% | 0.0% | 0.0% | -1753 | 0.832x |
| BTC|tf1 | 25 | 32.0% | 32.0% | 32.0% | -750 | 0.919x |
| BTC|tf2 | 17 | 29.4% | 29.4% | 29.4% | -1944 | 0.820x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +731 | 1.067x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1029 | 0.899x |
| BTC|tf5 | 2 | 50.0% | 50.0% | 50.0% | -827 | 0.917x |
| ETH|tf1 | 25 | 36.0% | 36.0% | 36.0% | -1248 | 0.870x |
| ETH|tf2 | 17 | 47.1% | 47.1% | 47.1% | -1401 | 0.863x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1477 | 1.147x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +891 | 1.089x |
| ETH|tf5 | 2 | 50.0% | 50.0% | 50.0% | +232 | 1.021x |
| PAXG|tf1 | 25 | 64.0% | 64.0% | 64.0% | +742 | 1.074x |
| PAXG|tf2 | 17 | 58.8% | 58.8% | 58.8% | +333 | 1.031x |
| PAXG|tf3 | 7 | 71.4% | 57.1% | 57.1% | +584 | 1.057x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -849 | 0.917x |
| PAXG|tf5 | 2 | 100.0% | 100.0% | 100.0% | +435 | 1.044x |
| SOL|tf1 | 25 | 44.0% | 40.0% | 40.0% | -1106 | 0.875x |
| SOL|tf2 | 17 | 47.1% | 47.1% | 47.1% | +1599 | 1.144x |
| SOL|tf3 | 7 | 42.9% | 42.9% | 42.9% | +593 | 1.038x |
| SOL|tf4 | 3 | 66.7% | 66.7% | 66.7% | -1077 | 0.885x |
| SOL|tf5 | 2 | 0.0% | 0.0% | 0.0% | -2077 | 0.798x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| fused-score | 136 | 48.5% | -737 |
| formula-lean | 70 | 48.6% | +2317 |
| mandate:fade_prev | 42 | 54.8% | +2768 |
| forward-rescue | 22 | 40.9% | -3660 |
| impulse-rescue | 15 | 53.3% | +4456 |
| weak-fused-score | 13 | 38.5% | -1009 |
| mandate:hold:mom43200 | 11 | 72.7% | +3028 |
| mandate:hold:mom525600 | 6 | 66.7% | +946 |
| mandate:hold:mom7200 | 2 | 100.0% | +329 |
| mandate:hold:mom129600 | 2 | 100.0% | +310 |
| mandate:hold:mom10080 | 1 | 0.0% | -186 |
