# Continuous trading — trade after trade after trade

> **⚠ COST & DATA AUDIT (2026-11-29, post-run — read first).**
> (1) **Candles**: this run traded real Binance Vision **1h** klines — an
> hourly stand-in, **not** the app's native **1m** candles
> (`app/feed.py` polls `interval=1m` / `@kline_1m`). One bar = one hour
> here, so TF windows are 40–360 **hours** on this tape vs 40–360
> **minutes** live; WRs and trade counts describe the hourly cadence.
> (2) **Friction**: the tables below charged **half a round trip** per
> completed trade. Re-priced exactly by `backtest/wr_costs.py`
> (`backtest/results/wr_costs.md`): chain test 2:1 equity is
> **5.74x** at the app's real order-path cost (Binance USDⓈ-M taker,
> 12–20 bps round trip) and **3.67x** under a 1m-execution stress
> (spot taker + doubled slippage) — vs the 7.18x printed below. WR is
> cost-independent; the win rates stand. The generator now charges the
> full round trip and prints this provenance itself.

4658 trades over the real tape — **no abstention**: every window that ends is followed by another trade.

* **chain** = strict continuous: a trade runs until TP/SL or its window close, and the next trade enters the very next bar — never out of the market.
* **slot** = one trade per window slot, back to back (a trade closed early sits flat until the next slot).

Sides are the app's PUBLISHED calls (`res["direction"]`, mandate mask included) at each entry bar. First-touch TP/SL, SL wins same-bar ties, unresolved -> sign at window close (tie = loss). Friction per trade.

## Pooled win rate (break-even: 50% at 1:1, 40% at 1.5:1, 33.3% at 2:1)

| model | scope | R | trades | WR | cumulative bps | equity x |
|---|---|---|---|---|---|---|
| chain | all | 1.0:1 | 897 | 53.2% | +18849 | 3.680x |
| chain | all | 1.5:1 | 824 | 49.4% | +25479 | 6.533x |
| chain | all | 2.0:1 | 792 | 49.4% | +31211 | 11.728x |
| chain | test | 1.0:1 | 381 | 54.1% | +15167 | 3.352x |
| chain | test | 1.5:1 | 341 | 49.6% | +16495 | 3.663x |
| chain | test | 2.0:1 | 315 | 51.7% | +22804 | 7.181x |
| slot | all | 1.0:1 | 715 | 46.6% | -18189 | 0.107x |
| slot | all | 1.5:1 | 715 | 45.9% | -11991 | 0.185x |
| slot | all | 2.0:1 | 715 | 45.7% | -11292 | 0.194x |
| slot | test | 1.0:1 | 270 | 50.0% | -4257 | 0.555x |
| slot | test | 1.5:1 | 270 | 49.3% | +1438 | 0.938x |
| slot | test | 2.0:1 | 270 | 48.9% | +2060 | 0.979x |

## Per asset x tf — chain model (strict continuous), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 31 | 52.9% | 45.5% | 38.7% | -1412 | 0.859x |
| BNB|tf2 | 20 | 52.0% | 52.4% | 50.0% | +904 | 1.082x |
| BNB|tf3 | 9 | 61.5% | 60.0% | 66.7% | +1472 | 1.142x |
| BNB|tf4 | 5 | 71.4% | 60.0% | 80.0% | +1307 | 1.130x |
| BNB|tf5 | 2 | 66.7% | 0.0% | 50.0% | +363 | 1.036x |
| BTC|tf1 | 30 | 36.4% | 40.6% | 36.7% | -694 | 0.921x |
| BTC|tf2 | 22 | 54.5% | 33.3% | 54.5% | -215 | 0.970x |
| BTC|tf3 | 8 | 75.0% | 72.7% | 75.0% | +1625 | 1.165x |
| BTC|tf4 | 4 | 80.0% | 50.0% | 75.0% | +1021 | 1.094x |
| BTC|tf5 | 2 | 100.0% | 100.0% | 50.0% | +1812 | 1.181x |
| ETH|tf1 | 30 | 48.5% | 50.0% | 43.3% | +554 | 1.040x |
| ETH|tf2 | 20 | 43.5% | 40.0% | 40.0% | +257 | 1.010x |
| ETH|tf3 | 7 | 70.0% | 54.5% | 57.1% | +1732 | 1.177x |
| ETH|tf4 | 4 | 33.3% | 75.0% | 50.0% | +2272 | 1.223x |
| ETH|tf5 | 2 | 66.7% | 33.3% | 50.0% | +1497 | 1.141x |
| PAXG|tf1 | 28 | 59.3% | 48.1% | 50.0% | +242 | 1.020x |
| PAXG|tf2 | 17 | 70.0% | 72.2% | 70.6% | +938 | 1.096x |
| PAXG|tf3 | 6 | 42.9% | 42.9% | 33.3% | -611 | 0.939x |
| PAXG|tf4 | 3 | 66.7% | 66.7% | 66.7% | +145 | 1.014x |
| PAXG|tf5 | 2 | 0.0% | 0.0% | 0.0% | -723 | 0.928x |
| SOL|tf1 | 28 | 53.7% | 42.4% | 64.3% | +3366 | 1.372x |
| SOL|tf2 | 18 | 50.0% | 50.0% | 55.6% | +2552 | 1.255x |
| SOL|tf3 | 11 | 61.5% | 70.0% | 63.6% | +3035 | 1.303x |
| SOL|tf4 | 4 | 50.0% | 60.0% | 50.0% | +218 | 1.005x |
| SOL|tf5 | 2 | 50.0% | 66.7% | 100.0% | +1147 | 1.118x |

## Per asset x tf — slot model (one per window), test trades

| cell | n | WR 1:1 | WR 1.5:1 | WR 2:1 | cum bps @2:1 | equity x @2:1 |
|---|---|---|---|---|---|---|
| BNB|tf1 | 25 | 48.0% | 48.0% | 48.0% | +12 | 0.992x |
| BNB|tf2 | 17 | 29.4% | 23.5% | 23.5% | -2873 | 0.746x |
| BNB|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1888 | 1.198x |
| BNB|tf4 | 3 | 100.0% | 100.0% | 66.7% | +1273 | 1.129x |
| BNB|tf5 | 2 | 0.0% | 0.0% | 0.0% | -1753 | 0.832x |
| BTC|tf1 | 25 | 40.0% | 40.0% | 40.0% | +287 | 1.019x |
| BTC|tf2 | 17 | 29.4% | 29.4% | 29.4% | -1944 | 0.820x |
| BTC|tf3 | 7 | 57.1% | 57.1% | 57.1% | +731 | 1.067x |
| BTC|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1029 | 0.899x |
| BTC|tf5 | 2 | 50.0% | 50.0% | 50.0% | -827 | 0.917x |
| ETH|tf1 | 25 | 56.0% | 52.0% | 52.0% | +1961 | 1.196x |
| ETH|tf2 | 17 | 47.1% | 47.1% | 47.1% | -1401 | 0.863x |
| ETH|tf3 | 7 | 71.4% | 71.4% | 71.4% | +1477 | 1.147x |
| ETH|tf4 | 3 | 66.7% | 66.7% | 66.7% | +891 | 1.089x |
| ETH|tf5 | 2 | 50.0% | 50.0% | 50.0% | +232 | 1.021x |
| PAXG|tf1 | 25 | 56.0% | 56.0% | 56.0% | +17 | 0.999x |
| PAXG|tf2 | 17 | 64.7% | 64.7% | 64.7% | +911 | 1.093x |
| PAXG|tf3 | 7 | 71.4% | 71.4% | 71.4% | +659 | 1.065x |
| PAXG|tf4 | 3 | 33.3% | 33.3% | 33.3% | -849 | 0.917x |
| PAXG|tf5 | 2 | 100.0% | 100.0% | 100.0% | +435 | 1.044x |
| SOL|tf1 | 25 | 52.0% | 52.0% | 52.0% | +911 | 1.068x |
| SOL|tf2 | 17 | 47.1% | 47.1% | 47.1% | +1061 | 1.082x |
| SOL|tf3 | 7 | 42.9% | 42.9% | 42.9% | +177 | 0.995x |
| SOL|tf4 | 3 | 33.3% | 33.3% | 33.3% | -1814 | 0.822x |
| SOL|tf5 | 2 | 50.0% | 50.0% | 50.0% | +1628 | 1.157x |

## By published source — chain model, 2:1, test trades

| source | n | WR | cum bps |
|---|---|---|---|
| fused-score | 131 | 52.7% | +10879 |
| formula-lean | 62 | 46.8% | +1253 |
| mandate:fade_prev | 43 | 51.2% | +1078 |
| impulse-rescue | 26 | 57.7% | +7094 |
| brain-consensus | 15 | 53.3% | +1162 |
| weak-fused-score | 15 | 40.0% | -1223 |
| mandate:hold:mom43200 | 13 | 61.5% | +2246 |
| mandate:hold:mom525600 | 6 | 66.7% | +781 |
| forward-rescue | 2 | 50.0% | -526 |
| mandate:hold:mom7200 | 1 | 100.0% | +246 |
| mandate:hold:mom10080 | 1 | 0.0% | -186 |
