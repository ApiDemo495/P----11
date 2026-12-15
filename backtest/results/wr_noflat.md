# Win rate WITHOUT abstention — the never-flat policy

Decision points: **2550** → trades: **2550** → abstentions: **0**

Replay = app/sidechain.resolve exactly as shipped (per-cell chains). First-touch TP/SL, SL wins same-bar ties, unresolved settles on sign at window close (tie = loss).

## Never-flat win rates (all windows traded)

| scope | 1:1 | 1.5:1 | 2:1 |
|---|---|---|---|
| test (n=1025) | 60.0% | 59.3% | 59.2% |
| all (n=2550) | 56.8% | 56.5% | 56.4% |

## Win rate by deciding tier (test rows)

| deciding tier | n (2:1) | 1:1 | 1.5:1 | 2:1 |
|---|---|---|---|---|
| brain-consensus | 724 | 61.9% | 60.9% | 60.8% |
| edge-model | 187 | 54.5% | 54.5% | 54.5% |
| PA rejection (anti-trap fade) | 76 | 53.9% | 53.9% | 53.9% |
| tape-coherence | 38 | 63.2% | 63.2% | 63.2% |
| fused-score | 0 | — | — | — |

## Cost of the no-abstention rule (test rows)

| R | strict evidence only | weak tail (score sign) | forced (lock/last) | never-flat (the rule) |
|---|---|---|---|---|
| 1.0:1 | 60.4% (n=911) | — (n=0) | 57.0% (n=114) | 60.0% |
| 1.5:1 | 59.6% (n=911) | — (n=0) | 57.0% (n=114) | 59.3% |
| 2.0:1 | 59.5% (n=911) | — (n=0) | 57.0% (n=114) | 59.2% |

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
| BNB|tf2 | 46.3% | 46.3% | 46.3% |
| BNB|tf3 | 46.3% | 46.3% | 46.3% |
| BNB|tf4 | 80.5% | 78.0% | 78.0% |
| BNB|tf5 | 90.2% | 90.2% | 90.2% |
| BTC|tf1 | 51.2% | 48.8% | 48.8% |
| BTC|tf2 | 56.1% | 51.2% | 51.2% |
| BTC|tf3 | 75.6% | 75.6% | 75.6% |
| BTC|tf4 | 65.9% | 65.9% | 65.9% |
| BTC|tf5 | 70.7% | 70.7% | 70.7% |
| ETH|tf1 | 53.7% | 53.7% | 51.2% |
| ETH|tf2 | 68.3% | 65.9% | 65.9% |
| ETH|tf3 | 65.9% | 63.4% | 63.4% |
| ETH|tf4 | 70.7% | 70.7% | 70.7% |
| ETH|tf5 | 78.0% | 78.0% | 78.0% |
| PAXG|tf1 | 39.0% | 39.0% | 39.0% |
| PAXG|tf2 | 48.8% | 48.8% | 48.8% |
| PAXG|tf3 | 41.5% | 41.5% | 41.5% |
| PAXG|tf4 | 39.0% | 39.0% | 39.0% |
| PAXG|tf5 | 31.7% | 31.7% | 31.7% |
| SOL|tf1 | 48.8% | 48.8% | 48.8% |
| SOL|tf2 | 61.0% | 58.5% | 58.5% |
| SOL|tf3 | 56.1% | 56.1% | 56.1% |
| SOL|tf4 | 78.0% | 78.0% | 78.0% |
| SOL|tf5 | 80.5% | 80.5% | 80.5% |
