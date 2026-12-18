# Continuous trading — trade after trade after trade

4639 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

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
| chain | all | 1.0:1 | 899 | 54.9% | +43841 | 46.025x |
| chain | all | 1.5:1 | 810 | 56.2% | +55019 | 126.895x |
| chain | all | 2.0:1 | 785 | 54.1% | +50999 | 80.412x |
| chain | test | 1.0:1 | 389 | 61.2% | +38457 | 35.296x |
| chain | test | 1.5:1 | 331 | 58.3% | +36628 | 28.532x |
| chain | test | 2.0:1 | 311 | 56.6% | +30484 | 15.639x |
| slot | all | 1.0:1 | 715 | 53.4% | +25084 | 8.310x |
| slot | all | 1.5:1 | 715 | 52.7% | +39428 | 30.531x |
| slot | all | 2.0:1 | 715 | 52.6% | +43373 | 41.991x |
| slot | test | 1.0:1 | 270 | 56.7% | +19512 | 6.092x |
| slot | test | 1.5:1 | 270 | 55.9% | +30458 | 16.951x |
| slot | test | 2.0:1 | 270 | 55.6% | +32070 | 19.297x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 29 | 67.6% | 59.4% | 58.6% | +1295 | 1.125x |
| BNB|tf2 | 19 | 57.7% | 52.2% | 57.9% | +2435 | 1.259x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1409 | 1.135x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1272 | 1.126x |
| BNB|tf5 | 3 | 75.0% | 100.0% | 66.7% | +605 | 1.054x |
| BTC|tf1 | 30 | 51.5% | 58.1% | 60.0% | +2486 | 1.264x |
| BTC|tf2 | 18 | 50.0% | 50.0% | 44.4% | +1900 | 1.198x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1577 | 1.160x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +997 | 1.091x |
| BTC|tf5 | 2 | 66.7% | 100.0% | 100.0% | +126 | 1.013x |
| ETH|tf1 | 31 | 72.7% | 72.4% | 64.5% | +2885 | 1.304x |
| ETH|tf2 | 19 | 65.2% | 77.8% | 52.6% | +1658 | 1.163x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1690 | 1.172x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2248 | 1.221x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +677 | 1.069x |
| PAXG|tf1 | 28 | 42.9% | 40.7% | 46.4% | -744 | 0.926x |
| PAXG|tf2 | 18 | 47.4% | 33.3% | 38.9% | -1003 | 0.902x |
| PAXG|tf3 | 7 | 42.9% | 57.1% | 42.9% | -503 | 0.949x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +115 | 1.011x |
| PAXG|tf5 | 2 | 33.3% | 0.0% | 0.0% | -743 | 0.926x |
| SOL|tf1 | 30 | 58.5% | 48.5% | 46.7% | +904 | 1.065x |
| SOL|tf2 | 18 | 67.9% | 70.0% | 61.1% | +1594 | 1.146x |
| SOL|tf3 | 10 | 84.6% | 66.7% | 70.0% | +4135 | 1.454x |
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
| BTC|tf1 | 25 | 68.0% | 64.0% | 64.0% | +2343 | 1.249x |
| BTC|tf2 | 17 | 47.1% | 47.1% | 47.1% | +1461 | 1.148x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +689 | 1.063x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1047 | 0.898x |
| BTC|tf5 | 2 | 50.0% | 50.0% | 50.0% | +835 | 1.083x |
| ETH|tf1 | 25 | 64.0% | 64.0% | 64.0% | +3168 | 1.348x |
| ETH|tf2 | 17 | 52.9% | 52.9% | 52.9% | +1682 | 1.171x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1435 | 1.142x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +873 | 1.087x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +956 | 1.098x |
| PAXG|tf1 | 25 | 36.0% | 36.0% | 36.0% | -945 | 0.908x |
| PAXG|tf2 | 17 | 35.3% | 35.3% | 35.3% | -1200 | 0.885x |
| PAXG|tf3 | 7 | 42.9% | 42.9% | 42.9% | -313 | 0.966x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -879 | 0.914x |
| PAXG|tf5 | 2 | 0.0% | 0.0% | 0.0% | -495 | 0.951x |
| SOL|tf1 | 25 | 64.0% | 64.0% | 64.0% | +4474 | 1.518x |
| SOL|tf2 | 17 | 58.8% | 58.8% | 58.8% | +4098 | 1.465x |
| SOL|tf3 | 7 | 71.4% | 71.4% | 71.4% | +2446 | 1.243x |
| SOL|tf4 | 3 | 66.7% | 66.7% | 66.7% | +2041 | 1.207x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1614 | 1.155x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| formula-lean | 131 | 55.7% | +10308 |
| brain-consensus | 62 | 62.9% | +11749 |
| mandate:fade_prev | 32 | 50.0% | +2591 |
| impulse-rescue | 30 | 56.7% | +5939 |
| PA rejection (anti-trap fade) | 25 | 56.0% | +137 |
| tape-coherence | 20 | 55.0% | +1218 |
| tape-drift-fade | 6 | 66.7% | +177 |
| mandate:hold:mom43200 | 2 | 50.0% | -577 |
| mandate:hold:mom10080 | 1 | 0.0% | -559 |
| mandate:hold:mom129600 | 1 | 100.0% | +246 |
| mandate:hold:mom7200 | 1 | 0.0% | -745 |
