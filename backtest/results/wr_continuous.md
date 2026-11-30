# Continuous trading — trade after trade after trade

4661 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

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
| chain | all | 1.0:1 | 896 | 54.9% | +21549 | 4.825x |
| chain | all | 1.5:1 | 823 | 54.3% | +36341 | 19.839x |
| chain | all | 2.0:1 | 797 | 52.4% | +28888 | 9.299x |
| chain | test | 1.0:1 | 382 | 55.2% | +7910 | 1.625x |
| chain | test | 1.5:1 | 341 | 54.0% | +20064 | 5.379x |
| chain | test | 2.0:1 | 316 | 50.6% | +13683 | 2.908x |
| slot | all | 1.0:1 | 715 | 51.0% | -350 | 0.649x |
| slot | all | 1.5:1 | 715 | 50.2% | +8061 | 1.352x |
| slot | all | 2.0:1 | 715 | 50.1% | +12155 | 1.894x |
| slot | test | 1.0:1 | 270 | 53.7% | -942 | 0.781x |
| slot | test | 1.5:1 | 270 | 52.2% | +3599 | 1.177x |
| slot | test | 2.0:1 | 270 | 51.9% | +5445 | 1.375x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 29 | 54.3% | 48.3% | 48.3% | -796 | 0.915x |
| BNB|tf2 | 19 | 52.0% | 54.2% | 42.1% | +720 | 1.062x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1409 | 1.135x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1272 | 1.126x |
| BNB|tf5 | 3 | 50.0% | 50.0% | 66.7% | +605 | 1.054x |
| BTC|tf1 | 29 | 45.5% | 51.5% | 37.9% | -206 | 0.970x |
| BTC|tf2 | 20 | 59.1% | 38.1% | 60.0% | +639 | 1.056x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1577 | 1.160x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +997 | 1.091x |
| BTC|tf5 | 2 | 66.7% | 33.3% | 50.0% | +38 | 1.004x |
| ETH|tf1 | 29 | 54.5% | 44.8% | 55.2% | +2405 | 1.245x |
| ETH|tf2 | 19 | 45.5% | 52.6% | 52.6% | +2002 | 1.200x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1690 | 1.172x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2248 | 1.221x |
| ETH|tf5 | 2 | 66.7% | 33.3% | 50.0% | +1485 | 1.140x |
| PAXG|tf1 | 27 | 53.6% | 67.9% | 48.1% | -800 | 0.921x |
| PAXG|tf2 | 17 | 66.7% | 73.7% | 58.8% | +252 | 1.024x |
| PAXG|tf3 | 8 | 71.4% | 57.1% | 37.5% | -102 | 0.987x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +115 | 1.011x |
| PAXG|tf5 | 2 | 33.3% | 0.0% | 0.0% | -743 | 0.926x |
| SOL|tf1 | 32 | 62.5% | 46.9% | 43.8% | -919 | 0.889x |
| SOL|tf2 | 21 | 40.0% | 52.2% | 38.1% | -2374 | 0.768x |
| SOL|tf3 | 11 | 41.7% | 70.0% | 54.5% | +1477 | 1.124x |
| SOL|tf4 | 4 | 50.0% | 50.0% | 75.0% | +881 | 1.071x |
| SOL|tf5 | 2 | 50.0% | 66.7% | 50.0% | -189 | 0.978x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 60.0% | 60.0% | 60.0% | +814 | 1.074x |
| BNB|tf2 | 17 | 35.3% | 29.4% | 29.4% | -1945 | 0.817x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1839 | 1.192x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1252 | 1.127x |
| BNB|tf5 | 2 | 50.0% | 50.0% | 50.0% | -581 | 0.935x |
| BTC|tf1 | 25 | 48.0% | 48.0% | 48.0% | +103 | 1.001x |
| BTC|tf2 | 17 | 23.5% | 23.5% | 23.5% | -2640 | 0.764x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +689 | 1.063x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1047 | 0.898x |
| BTC|tf5 | 2 | 0.0% | 0.0% | 0.0% | -949 | 0.906x |
| ETH|tf1 | 25 | 60.0% | 56.0% | 56.0% | +2132 | 1.217x |
| ETH|tf2 | 17 | 47.1% | 47.1% | 47.1% | -1503 | 0.854x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1435 | 1.142x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +873 | 1.087x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +956 | 1.098x |
| PAXG|tf1 | 25 | 56.0% | 56.0% | 56.0% | -743 | 0.926x |
| PAXG|tf2 | 17 | 58.8% | 58.8% | 58.8% | +118 | 1.010x |
| PAXG|tf3 | 7 | 85.7% | 71.4% | 71.4% | +743 | 1.074x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -879 | 0.914x |
| PAXG|tf5 | 2 | 100.0% | 100.0% | 100.0% | +415 | 1.042x |
| SOL|tf1 | 25 | 64.0% | 60.0% | 60.0% | +875 | 1.069x |
| SOL|tf2 | 17 | 35.3% | 35.3% | 35.3% | -2045 | 0.795x |
| SOL|tf3 | 7 | 57.1% | 57.1% | 57.1% | +2342 | 1.230x |
| SOL|tf4 | 3 | 66.7% | 66.7% | 66.7% | +1576 | 1.152x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1614 | 1.155x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| forward-rescue | 101 | 51.5% | -2824 |
| weak-fused-score | 43 | 53.5% | +433 |
| mandate:fade_prev | 39 | 51.3% | +739 |
| impulse-rescue | 35 | 54.3% | +8522 |
| noise-gate fallback | 26 | 53.8% | +2283 |
| fused-score | 25 | 40.0% | +721 |
| tape-coherence | 18 | 38.9% | +1756 |
| mandate:hold:mom43200 | 10 | 60.0% | +629 |
| mandate:hold:mom525600 | 4 | 50.0% | +513 |
| brain-consensus | 4 | 25.0% | +133 |
| mandate:hold:mom7200 | 3 | 66.7% | -427 |
| physics-consensus | 3 | 66.7% | +1357 |
| mandate:hold:mom129600 | 2 | 50.0% | +72 |
| tape-drift-fade | 2 | 50.0% | -34 |
| mandate:hold:mom10080 | 1 | 0.0% | -192 |
