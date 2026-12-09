# Win rate WITHOUT abstention — the never-flat policy

Decision points: **2550** → trades: **2550** → abstentions: **0**

Replay = app/sidechain.resolve exactly as shipped (per-cell chains). First-touch TP/SL, SL wins same-bar ties, unresolved settles on sign at window close (tie = loss).

## Never-flat win rates (all windows traded)

| scope | 1:1 | 1.5:1 | 2:1 |
|---|---|---|---|
| test (n=1025) | 58.2% | 57.9% | 57.8% |
| all (n=2550) | 56.4% | 56.1% | 56.1% |

## Win rate by deciding tier (test rows)

| deciding tier | n (2:1) | 1:1 | 1.5:1 | 2:1 |
|---|---|---|---|---|
| brain-consensus | 556 | 61.5% | 60.8% | 60.6% |
| edge-model | 431 | 53.6% | 53.6% | 53.6% |
| tape-coherence | 38 | 63.2% | 63.2% | 63.2% |
| fused-score | 0 | — | — | — |

## Cost of the no-abstention rule (test rows)

| R | strict evidence only | weak tail (score sign) | forced (lock/last) | never-flat (the rule) |
|---|---|---|---|---|
| 1.0:1 | 58.1% (n=987) | — (n=0) | 63.2% (n=38) | 58.2% |
| 1.5:1 | 57.6% (n=987) | — (n=0) | 63.2% (n=38) | 57.9% |
| 2.0:1 | 57.5% (n=987) | — (n=0) | 63.2% (n=38) | 57.8% |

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
| BNB|tf2 | 65.9% | 65.9% | 65.9% |
| BNB|tf3 | 46.3% | 46.3% | 46.3% |
| BNB|tf4 | 29.3% | 29.3% | 29.3% |
| BNB|tf5 | 97.6% | 97.6% | 97.6% |
| BTC|tf1 | 61.0% | 61.0% | 61.0% |
| BTC|tf2 | 75.6% | 75.6% | 75.6% |
| BTC|tf3 | 70.7% | 70.7% | 70.7% |
| BTC|tf4 | 75.6% | 75.6% | 75.6% |
| BTC|tf5 | 48.8% | 48.8% | 48.8% |
| ETH|tf1 | 46.3% | 43.9% | 41.5% |
| ETH|tf2 | 58.5% | 56.1% | 56.1% |
| ETH|tf3 | 63.4% | 61.0% | 61.0% |
| ETH|tf4 | 73.2% | 73.2% | 73.2% |
| ETH|tf5 | 87.8% | 87.8% | 87.8% |
| PAXG|tf1 | 39.0% | 39.0% | 39.0% |
| PAXG|tf2 | 46.3% | 46.3% | 46.3% |
| PAXG|tf3 | 41.5% | 41.5% | 41.5% |
| PAXG|tf4 | 34.1% | 34.1% | 34.1% |
| PAXG|tf5 | 29.3% | 29.3% | 29.3% |
| SOL|tf1 | 48.8% | 48.8% | 48.8% |
| SOL|tf2 | 53.7% | 51.2% | 51.2% |
| SOL|tf3 | 48.8% | 48.8% | 48.8% |
| SOL|tf4 | 75.6% | 75.6% | 75.6% |
| SOL|tf5 | 82.9% | 82.9% | 82.9% |
