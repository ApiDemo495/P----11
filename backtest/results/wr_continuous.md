# Continuous trading — trade after trade after trade

4634 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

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
| chain | all | 1.0:1 | 894 | 54.7% | +36936 | 23.064x |
| chain | all | 1.5:1 | 816 | 54.4% | +43263 | 39.756x |
| chain | all | 2.0:1 | 779 | 52.2% | +42401 | 35.322x |
| chain | test | 1.0:1 | 386 | 55.4% | +24890 | 9.105x |
| chain | test | 1.5:1 | 337 | 52.8% | +26366 | 10.237x |
| chain | test | 2.0:1 | 304 | 53.0% | +27959 | 12.135x |
| slot | all | 1.0:1 | 715 | 51.9% | +7903 | 1.485x |
| slot | all | 1.5:1 | 715 | 50.8% | +15667 | 2.916x |
| slot | all | 2.0:1 | 715 | 50.6% | +19004 | 3.827x |
| slot | test | 1.0:1 | 270 | 52.2% | +4632 | 1.368x |
| slot | test | 1.5:1 | 270 | 50.7% | +10361 | 2.302x |
| slot | test | 2.0:1 | 270 | 50.4% | +11887 | 2.606x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 27 | 44.4% | 41.9% | 55.6% | +337 | 1.026x |
| BNB|tf2 | 19 | 52.0% | 54.2% | 42.1% | +720 | 1.062x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1409 | 1.135x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1272 | 1.126x |
| BNB|tf5 | 2 | 50.0% | 50.0% | 50.0% | +980 | 1.098x |
| BTC|tf1 | 29 | 39.4% | 50.0% | 48.3% | -611 | 0.934x |
| BTC|tf2 | 20 | 59.1% | 38.1% | 60.0% | +639 | 1.056x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1577 | 1.160x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +997 | 1.091x |
| BTC|tf5 | 2 | 100.0% | 100.0% | 100.0% | +1807 | 1.181x |
| ETH|tf1 | 30 | 66.7% | 58.6% | 53.3% | +3344 | 1.366x |
| ETH|tf2 | 19 | 40.9% | 47.4% | 47.4% | +1966 | 1.196x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1690 | 1.172x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2248 | 1.221x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +677 | 1.069x |
| PAXG|tf1 | 29 | 30.0% | 30.0% | 31.0% | -1653 | 0.845x |
| PAXG|tf2 | 16 | 60.0% | 68.4% | 62.5% | +927 | 1.095x |
| PAXG|tf3 | 7 | 57.1% | 57.1% | 28.6% | -1166 | 0.888x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +115 | 1.011x |
| PAXG|tf5 | 2 | 0.0% | 0.0% | 0.0% | -743 | 0.926x |
| SOL|tf1 | 28 | 56.1% | 45.5% | 46.4% | +1190 | 1.100x |
| SOL|tf2 | 17 | 64.3% | 70.0% | 58.8% | +2070 | 1.204x |
| SOL|tf3 | 10 | 76.9% | 66.7% | 70.0% | +4697 | 1.530x |
| SOL|tf4 | 3 | 83.3% | 80.0% | 66.7% | +2337 | 1.239x |
| SOL|tf5 | 2 | 100.0% | 66.7% | 100.0% | +1133 | 1.116x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 60.0% | 60.0% | 60.0% | +1437 | 1.143x |
| BNB|tf2 | 17 | 35.3% | 29.4% | 29.4% | -1945 | 0.817x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1839 | 1.192x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1252 | 1.127x |
| BNB|tf5 | 2 | 50.0% | 50.0% | 50.0% | -58 | 0.991x |
| BTC|tf1 | 25 | 56.0% | 52.0% | 52.0% | +206 | 1.013x |
| BTC|tf2 | 17 | 23.5% | 23.5% | 23.5% | -2640 | 0.764x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +689 | 1.063x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1047 | 0.898x |
| BTC|tf5 | 2 | 0.0% | 0.0% | 0.0% | -949 | 0.906x |
| ETH|tf1 | 25 | 64.0% | 60.0% | 60.0% | +2311 | 1.237x |
| ETH|tf2 | 17 | 47.1% | 47.1% | 47.1% | -1503 | 0.854x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1435 | 1.142x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +873 | 1.087x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +956 | 1.098x |
| PAXG|tf1 | 25 | 48.0% | 48.0% | 48.0% | -276 | 0.970x |
| PAXG|tf2 | 17 | 35.3% | 35.3% | 35.3% | -534 | 0.946x |
| PAXG|tf3 | 7 | 42.9% | 42.9% | 42.9% | -313 | 0.966x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -879 | 0.914x |
| PAXG|tf5 | 2 | 0.0% | 0.0% | 0.0% | -495 | 0.951x |
| SOL|tf1 | 25 | 60.0% | 56.0% | 56.0% | +1330 | 1.112x |
| SOL|tf2 | 17 | 58.8% | 58.8% | 58.8% | +4098 | 1.465x |
| SOL|tf3 | 7 | 71.4% | 71.4% | 71.4% | +2446 | 1.243x |
| SOL|tf4 | 3 | 66.7% | 66.7% | 66.7% | +2041 | 1.207x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1614 | 1.155x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| formula-lean | 126 | 54.8% | +4302 |
| brain-consensus | 61 | 52.5% | +11654 |
| impulse-rescue | 37 | 51.4% | +4736 |
| mandate:fade_prev | 35 | 40.0% | -149 |
| tape-coherence | 19 | 57.9% | +4198 |
| mandate:hold:mom43200 | 9 | 66.7% | +2001 |
| mandate:hold:mom525600 | 6 | 83.3% | +1518 |
| tape-drift-fade | 5 | 60.0% | +907 |
| mandate:hold:mom7200 | 2 | 50.0% | -505 |
| forward-rescue | 2 | 0.0% | -389 |
| mandate:hold:mom129600 | 1 | 100.0% | +246 |
| mandate:hold:mom10080 | 1 | 0.0% | -559 |
