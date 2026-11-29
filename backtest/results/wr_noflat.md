# Win rate WITHOUT abstention — the never-flat policy

Decision points: **2550** → trades: **2550** → abstentions: **0**

Replay = app/sidechain.resolve exactly as shipped (per-cell chains). First-touch TP/SL, SL wins same-bar ties, unresolved settles on sign at window close (tie = loss).

## Never-flat win rates (all windows traded)

| scope | 1:1 | 1.5:1 | 2:1 |
|---|---|---|---|
| test (n=1025) | 55.6% | 55.2% | 55.1% |
| all (n=2550) | 54.7% | 54.3% | 54.2% |

## Win rate by deciding tier (test rows)

| deciding tier | n (2:1) | 1:1 | 1.5:1 | 2:1 |
|---|---|---|---|---|
| edge-model | 554 | 52.9% | 52.9% | 52.9% |
| fused-score | 248 | 56.5% | 55.6% | 55.6% |
| brain-consensus | 161 | 66.5% | 65.2% | 64.6% |
| weak-fused-score | 62 | 48.4% | 48.4% | 48.4% |

## Cost of the no-abstention rule (test rows)

| R | strict evidence only | weak tail (score sign) | forced (lock/last) | never-flat (the rule) |
|---|---|---|---|---|
| 1.0:1 | 56.1% (n=963) | 48.4% (n=62) | — (n=0) | 55.6% |
| 1.5:1 | 55.7% (n=963) | 48.4% (n=62) | — (n=0) | 55.2% |
| 2.0:1 | 55.6% (n=963) | 48.4% (n=62) | — (n=0) | 55.1% |

## Forced-row fallback sensitivity (test rows)

| R | current rule | swapped rule |
|---|---|---|
| 1.0:1 | — (n=0) | — (n=0 side-swapped) |
| 1.5:1 | — (n=0) | — (n=0 side-swapped) |
| 2.0:1 | — (n=0) | — (n=0 side-swapped) |

## Per cell (shipped chains, test rows, every window traded)

| cell | 1:1 | 1.5:1 | 2:1 |
|---|---|---|---|
| BNB|tf1 | 56.1% | 56.1% | 56.1% |
| BNB|tf2 | 63.4% | 63.4% | 63.4% |
| BNB|tf3 | 46.3% | 46.3% | 46.3% |
| BNB|tf4 | 29.3% | 29.3% | 29.3% |
| BNB|tf5 | 34.1% | 34.1% | 34.1% |
| BTC|tf1 | 65.9% | 65.9% | 65.9% |
| BTC|tf2 | 75.6% | 75.6% | 75.6% |
| BTC|tf3 | 70.7% | 70.7% | 70.7% |
| BTC|tf4 | 65.9% | 65.9% | 65.9% |
| BTC|tf5 | 48.8% | 48.8% | 48.8% |
| ETH|tf1 | 46.3% | 43.9% | 41.5% |
| ETH|tf2 | 51.2% | 51.2% | 51.2% |
| ETH|tf3 | 61.0% | 58.5% | 58.5% |
| ETH|tf4 | 63.4% | 63.4% | 63.4% |
| ETH|tf5 | 80.5% | 80.5% | 80.5% |
| PAXG|tf1 | 63.4% | 63.4% | 63.4% |
| PAXG|tf2 | 43.9% | 43.9% | 43.9% |
| PAXG|tf3 | 58.5% | 56.1% | 56.1% |
| PAXG|tf4 | 61.0% | 61.0% | 61.0% |
| PAXG|tf5 | 51.2% | 51.2% | 51.2% |
| SOL|tf1 | 51.2% | 51.2% | 51.2% |
| SOL|tf2 | 46.3% | 43.9% | 43.9% |
| SOL|tf3 | 41.5% | 41.5% | 41.5% |
| SOL|tf4 | 51.2% | 51.2% | 51.2% |
| SOL|tf5 | 63.4% | 63.4% | 63.4% |
