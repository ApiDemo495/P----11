# Continuous trading — trade after trade after trade

4638 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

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
| chain | all | 1.0:1 | 887 | 53.4% | +32980 | 15.640x |
| chain | all | 1.5:1 | 816 | 50.7% | +34097 | 15.543x |
| chain | all | 2.0:1 | 790 | 50.9% | +33284 | 13.830x |
| chain | test | 1.0:1 | 382 | 54.5% | +19280 | 5.229x |
| chain | test | 1.5:1 | 342 | 49.4% | +17800 | 4.268x |
| chain | test | 2.0:1 | 319 | 49.2% | +13028 | 2.713x |
| slot | all | 1.0:1 | 715 | 49.7% | +8618 | 1.600x |
| slot | all | 1.5:1 | 715 | 48.7% | +18271 | 3.741x |
| slot | all | 2.0:1 | 715 | 48.5% | +22920 | 5.529x |
| slot | test | 1.0:1 | 270 | 51.5% | +4539 | 1.361x |
| slot | test | 1.5:1 | 270 | 49.6% | +10575 | 2.356x |
| slot | test | 2.0:1 | 270 | 49.3% | +12729 | 2.836x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 31 | 50.0% | 48.4% | 48.4% | +1815 | 1.179x |
| BNB|tf2 | 19 | 52.0% | 54.2% | 42.1% | +720 | 1.062x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1409 | 1.135x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1272 | 1.126x |
| BNB|tf5 | 2 | 66.7% | 66.7% | 50.0% | +349 | 1.034x |
| BTC|tf1 | 31 | 36.4% | 40.6% | 41.9% | +508 | 1.037x |
| BTC|tf2 | 20 | 59.1% | 38.1% | 60.0% | +639 | 1.056x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1577 | 1.160x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +997 | 1.091x |
| BTC|tf5 | 2 | 100.0% | 100.0% | 100.0% | +126 | 1.013x |
| ETH|tf1 | 30 | 54.5% | 48.3% | 53.3% | +3128 | 1.334x |
| ETH|tf2 | 19 | 45.5% | 52.6% | 52.6% | +2002 | 1.200x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1690 | 1.172x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2248 | 1.221x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +677 | 1.069x |
| PAXG|tf1 | 26 | 46.4% | 50.0% | 50.0% | -577 | 0.941x |
| PAXG|tf2 | 18 | 52.6% | 22.2% | 27.8% | -1577 | 0.852x |
| PAXG|tf3 | 7 | 71.4% | 42.9% | 14.3% | -1337 | 0.873x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +115 | 1.011x |
| PAXG|tf5 | 2 | 33.3% | 0.0% | 0.0% | -743 | 0.926x |
| SOL|tf1 | 31 | 56.1% | 47.1% | 48.4% | +30 | 0.975x |
| SOL|tf2 | 21 | 48.1% | 50.0% | 38.1% | -2081 | 0.788x |
| SOL|tf3 | 12 | 61.5% | 63.6% | 50.0% | +40 | 0.966x |
| SOL|tf4 | 4 | 83.3% | 50.0% | 50.0% | +190 | 1.003x |
| SOL|tf5 | 2 | 66.7% | 66.7% | 50.0% | -189 | 0.978x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 44.0% | 44.0% | 44.0% | +1385 | 1.136x |
| BNB|tf2 | 17 | 35.3% | 29.4% | 29.4% | -1945 | 0.817x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1839 | 1.192x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1252 | 1.127x |
| BNB|tf5 | 2 | 100.0% | 100.0% | 100.0% | +1129 | 1.116x |
| BTC|tf1 | 25 | 52.0% | 48.0% | 48.0% | +1278 | 1.123x |
| BTC|tf2 | 17 | 23.5% | 23.5% | 23.5% | -2640 | 0.764x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +689 | 1.063x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1047 | 0.898x |
| BTC|tf5 | 2 | 0.0% | 0.0% | 0.0% | -949 | 0.906x |
| ETH|tf1 | 25 | 64.0% | 60.0% | 60.0% | +2496 | 1.260x |
| ETH|tf2 | 17 | 47.1% | 47.1% | 47.1% | -1503 | 0.854x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1435 | 1.142x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +873 | 1.087x |
| ETH|tf5 | 2 | 100.0% | 100.0% | 100.0% | +956 | 1.098x |
| PAXG|tf1 | 25 | 44.0% | 44.0% | 44.0% | -446 | 0.954x |
| PAXG|tf2 | 17 | 52.9% | 52.9% | 52.9% | +306 | 1.029x |
| PAXG|tf3 | 7 | 42.9% | 28.6% | 28.6% | -388 | 0.959x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -879 | 0.914x |
| PAXG|tf5 | 2 | 50.0% | 50.0% | 50.0% | +51 | 1.005x |
| SOL|tf1 | 25 | 64.0% | 60.0% | 60.0% | +1472 | 1.131x |
| SOL|tf2 | 17 | 47.1% | 47.1% | 47.1% | +1728 | 1.158x |
| SOL|tf3 | 7 | 71.4% | 71.4% | 71.4% | +2446 | 1.243x |
| SOL|tf4 | 3 | 66.7% | 66.7% | 66.7% | +1576 | 1.152x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1614 | 1.155x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| brain-consensus | 148 | 47.3% | +12861 |
| mandate:fade_prev | 38 | 55.3% | +304 |
| impulse-rescue | 38 | 63.2% | +8304 |
| forward-rescue | 30 | 40.0% | -2668 |
| weak-fused-score | 21 | 42.9% | -2706 |
| tape-coherence | 19 | 47.4% | +773 |
| noise-gate fallback | 8 | 37.5% | -1145 |
| tape-drift-fade | 4 | 100.0% | +93 |
| fused-score | 4 | 50.0% | -789 |
| mandate:hold:mom7200 | 2 | 50.0% | -505 |
| mandate:hold:mom525600 | 2 | 0.0% | -907 |
| mandate:hold:mom129600 | 2 | 50.0% | +72 |
| mandate:hold:mom10080 | 2 | 0.0% | -751 |
| mandate:hold:mom43200 | 1 | 100.0% | +92 |
