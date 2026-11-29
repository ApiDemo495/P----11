# Win-rate matrix — real Binance 1h tape, app engine, per chain

Out-of-sample for the CHOICE: chains selected on the first 60 %
of each cell's decision points, win rates from the last 40 %.
`current` = the chain the code effectively applied before this study.
`oracle` = best variant ever on test (in-sample ceiling, labelled).

**WIRED (2026-11-29):** the app's side chain (app/sidechain.py) now runs
the CHOSEN column per cell — one resolver, one contract, per-cell
precedence as data (CHAIN_ORDERS / CELL_CHAIN, like the nature factors).
Cells default to the pooled-OOS winner `score -> impulse -> forward ->
brain -> trend_fade` (53.3% WR pooled at 2:1 vs 49.3% for the old order;
+121 bps EV). The edge model's raw side is reported but no longer vetoes
the chain (its calibrated weight stays inside the fused score). Each
cell's choice was made on its TRAIN timeline (first 60 %); the test
numbers above are the honest out-of-sample result of those choices
(53.9% pooled vs 53.3% for one global chain). The oracle column is the
in-sample ceiling — it shows where selection noise still hides.

| cell | R | n(test) | current WR | chosen variant | chosen WR | chosen EV bps | oracle WR |
|---|---|---|---|---|---|---|---|
| BNB|tf1 | 1.0:1 | 41 | 56.1% | current@f0.05/i0.15 | 56.1% | +21.1 | 58.5% |
| BNB|tf1 | 1.5:1 | 41 | 56.1% | current@f0.05/i0.15 | 56.1% | +41.2 | 58.5% |
| BNB|tf1 | 2.0:1 | 41 | 56.1% | current@f0.05/i0.15 | 56.1% | +55.6 | 58.5% |
| BNB|tf2 | 1.0:1 | 41 | 63.4% | current@f0.05/i0.15 | 63.4% | +48.1 | 63.4% |
| BNB|tf2 | 1.5:1 | 41 | 63.4% | current@f0.05/i0.15 | 63.4% | +55.0 | 63.4% |
| BNB|tf2 | 2.0:1 | 41 | 63.4% | current@f0.05/i0.15 | 63.4% | +70.9 | 63.4% |
| BNB|tf3 | 1.0:1 | 41 | 46.3% | current@f0.05/i0.15 | 46.3% | -64.9 | 46.3% |
| BNB|tf3 | 1.5:1 | 41 | 46.3% | current@f0.05/i0.15 | 46.3% | -32.8 | 46.3% |
| BNB|tf3 | 2.0:1 | 41 | 46.3% | current@f0.05/i0.15 | 46.3% | -7.9 | 46.3% |
| BNB|tf4 | 1.0:1 | 41 | 29.3% | current@f0.05/i0.15 | 29.3% | -338.7 | 51.2% |
| BNB|tf4 | 1.5:1 | 41 | 29.3% | current@f0.05/i0.15 | 29.3% | -290.4 | 48.8% |
| BNB|tf4 | 2.0:1 | 41 | 29.3% | current@f0.05/i0.15 | 29.3% | -231.9 | 48.8% |
| BNB|tf5 | 1.0:1 | 41 | 34.1% | current@f0.05/i0.15 | 34.1% | -232.0 | 58.5% |
| BNB|tf5 | 1.5:1 | 41 | 34.1% | current@f0.05/i0.15 | 34.1% | -128.3 | 58.5% |
| BNB|tf5 | 2.0:1 | 41 | 34.1% | current@f0.05/i0.15 | 34.1% | -165.3 | 58.5% |
| BTC|tf1 | 1.0:1 | 41 | 65.9% | current@f0.05/i0.15 | 65.9% | +84.1 | 65.9% |
| BTC|tf1 | 1.5:1 | 41 | 65.9% | current@f0.05/i0.15 | 65.9% | +101.8 | 65.9% |
| BTC|tf1 | 2.0:1 | 41 | 65.9% | current@f0.05/i0.15 | 65.9% | +104.2 | 65.9% |
| BTC|tf2 | 1.0:1 | 41 | 75.6% | current@f0.05/i0.15 | 75.6% | +108.3 | 75.6% |
| BTC|tf2 | 1.5:1 | 41 | 75.6% | current@f0.05/i0.15 | 75.6% | +127.5 | 75.6% |
| BTC|tf2 | 2.0:1 | 41 | 75.6% | current@f0.05/i0.15 | 75.6% | +134.8 | 75.6% |
| BTC|tf3 | 1.0:1 | 41 | 70.7% | current@f0.05/i0.15 | 70.7% | +123.6 | 70.7% |
| BTC|tf3 | 1.5:1 | 41 | 70.7% | current@f0.05/i0.15 | 70.7% | +122.8 | 70.7% |
| BTC|tf3 | 2.0:1 | 41 | 70.7% | current@f0.05/i0.15 | 70.7% | +142.9 | 70.7% |
| BTC|tf4 | 1.0:1 | 41 | 48.8% | rescue_first@f0.05/i0.15 | 61.0% | +146.1 | 61.0% |
| BTC|tf4 | 1.5:1 | 41 | 48.8% | rescue_first@f0.05/i0.15 | 61.0% | +257.9 | 61.0% |
| BTC|tf4 | 2.0:1 | 41 | 48.8% | rescue_first@f0.05/i0.15 | 61.0% | +342.5 | 61.0% |
| BTC|tf5 | 1.0:1 | 41 | 48.8% | current@f0.05/i0.15 | 48.8% | -140.0 | 61.0% |
| BTC|tf5 | 1.5:1 | 41 | 48.8% | current@f0.05/i0.15 | 48.8% | -79.5 | 61.0% |
| BTC|tf5 | 2.0:1 | 41 | 48.8% | current@f0.05/i0.15 | 48.8% | -22.5 | 61.0% |
| ETH|tf1 | 1.0:1 | 41 | 53.7% | rescue_first@f0.05/i0.15 | 51.2% | +25.1 | 53.7% |
| ETH|tf1 | 1.5:1 | 41 | 53.7% | rescue_first@f0.05/i0.15 | 48.8% | +34.1 | 53.7% |
| ETH|tf1 | 2.0:1 | 41 | 53.7% | rescue_first@f0.05/i0.15 | 46.3% | +27.8 | 53.7% |
| ETH|tf2 | 1.0:1 | 41 | 51.2% | current@f0.05/i0.15 | 51.2% | -7.8 | 51.2% |
| ETH|tf2 | 1.5:1 | 41 | 51.2% | current@f0.05/i0.15 | 51.2% | -22.7 | 51.2% |
| ETH|tf2 | 2.0:1 | 41 | 51.2% | current@f0.05/i0.15 | 51.2% | -11.3 | 51.2% |
| ETH|tf3 | 1.0:1 | 41 | 39.0% | rescue_first@f0.05/i0.15 | 58.5% | +158.0 | 58.5% |
| ETH|tf3 | 1.5:1 | 41 | 39.0% | rescue_first@f0.05/i0.15 | 56.1% | +112.9 | 56.1% |
| ETH|tf3 | 2.0:1 | 41 | 39.0% | rescue_first@f0.05/i0.15 | 56.1% | +146.6 | 56.1% |
| ETH|tf4 | 1.0:1 | 41 | 34.1% | rescue_first@f0.05/i0.15 | 63.4% | +276.2 | 63.4% |
| ETH|tf4 | 1.5:1 | 41 | 34.1% | rescue_first@f0.05/i0.15 | 63.4% | +394.5 | 63.4% |
| ETH|tf4 | 2.0:1 | 41 | 34.1% | rescue_first@f0.05/i0.15 | 63.4% | +519.8 | 63.4% |
| ETH|tf5 | 1.0:1 | 41 | 26.8% | rescue_first@f0.05/i0.15 | 73.2% | +534.7 | 73.2% |
| ETH|tf5 | 1.5:1 | 41 | 26.8% | rescue_first@f0.05/i0.15 | 73.2% | +668.7 | 73.2% |
| ETH|tf5 | 2.0:1 | 41 | 26.8% | rescue_first@f0.05/i0.15 | 73.2% | +834.0 | 73.2% |
| PAXG|tf1 | 1.0:1 | 41 | 51.2% | rescue_first@f0.05/i0.15 | 61.0% | +19.3 | 65.9% |
| PAXG|tf1 | 1.5:1 | 41 | 51.2% | rescue_first@f0.05/i0.15 | 58.5% | +13.3 | 63.4% |
| PAXG|tf1 | 2.0:1 | 41 | 51.2% | rescue_first@f0.05/i0.15 | 58.5% | +12.9 | 63.4% |
| PAXG|tf2 | 1.0:1 | 41 | 43.9% | current@f0.05/i0.15 | 43.9% | -8.1 | 63.4% |
| PAXG|tf2 | 1.5:1 | 41 | 43.9% | current@f0.05/i0.15 | 43.9% | +1.7 | 63.4% |
| PAXG|tf2 | 2.0:1 | 41 | 43.9% | current@f0.05/i0.15 | 43.9% | -3.4 | 63.4% |
| PAXG|tf3 | 1.0:1 | 41 | 43.9% | record_first@f0.05/i0.15 | 53.7% | +51.8 | 58.5% |
| PAXG|tf3 | 1.5:1 | 41 | 41.5% | record_first@f0.05/i0.15 | 51.2% | +44.6 | 56.1% |
| PAXG|tf3 | 2.0:1 | 41 | 41.5% | record_first@f0.05/i0.15 | 51.2% | +46.7 | 56.1% |
| PAXG|tf4 | 1.0:1 | 41 | 58.5% | record_first@f0.05/i0.15 | 61.0% | +78.3 | 61.0% |
| PAXG|tf4 | 1.5:1 | 41 | 58.5% | record_first@f0.05/i0.15 | 61.0% | +118.6 | 61.0% |
| PAXG|tf4 | 2.0:1 | 41 | 58.5% | record_first@f0.05/i0.15 | 61.0% | +80.4 | 61.0% |
| PAXG|tf5 | 1.0:1 | 41 | 58.5% | rescue_first@f0.05/i0.15 | 61.0% | +147.1 | 61.0% |
| PAXG|tf5 | 1.5:1 | 41 | 58.5% | rescue_first@f0.05/i0.15 | 61.0% | +87.5 | 61.0% |
| PAXG|tf5 | 2.0:1 | 41 | 58.5% | rescue_first@f0.05/i0.15 | 61.0% | +83.4 | 61.0% |
| SOL|tf1 | 1.0:1 | 41 | 51.2% | current@f0.05/i0.15 | 51.2% | -59.4 | 56.1% |
| SOL|tf1 | 1.5:1 | 41 | 51.2% | current@f0.05/i0.15 | 51.2% | -41.5 | 56.1% |
| SOL|tf1 | 2.0:1 | 41 | 51.2% | current@f0.05/i0.15 | 51.2% | -15.3 | 56.1% |
| SOL|tf2 | 1.0:1 | 41 | 51.2% | rescue_first@f0.05/i0.15 | 53.7% | +9.8 | 53.7% |
| SOL|tf2 | 1.5:1 | 41 | 48.8% | rescue_first@f0.05/i0.15 | 51.2% | +13.5 | 51.2% |
| SOL|tf2 | 2.0:1 | 41 | 48.8% | rescue_first@f0.05/i0.15 | 51.2% | +25.9 | 51.2% |
| SOL|tf3 | 1.0:1 | 41 | 48.8% | record_first@f0.05/i0.15 | 34.1% | -300.9 | 48.8% |
| SOL|tf3 | 1.5:1 | 41 | 48.8% | record_first@f0.05/i0.15 | 34.1% | -294.0 | 48.8% |
| SOL|tf3 | 2.0:1 | 41 | 48.8% | record_first@f0.05/i0.15 | 34.1% | -285.7 | 48.8% |
| SOL|tf4 | 1.0:1 | 41 | 46.3% | rescue_first@f0.05/i0.15 | 43.9% | -206.5 | 46.3% |
| SOL|tf4 | 1.5:1 | 41 | 46.3% | rescue_first@f0.05/i0.15 | 43.9% | -90.4 | 46.3% |
| SOL|tf4 | 2.0:1 | 41 | 46.3% | rescue_first@f0.05/i0.15 | 43.9% | -9.3 | 46.3% |
| SOL|tf5 | 1.0:1 | 41 | 39.0% | rescue_first@f0.05/i0.15 | 51.2% | -65.1 | 51.2% |
| SOL|tf5 | 1.5:1 | 41 | 39.0% | rescue_first@f0.05/i0.15 | 51.2% | +102.5 | 51.2% |
| SOL|tf5 | 2.0:1 | 41 | 39.0% | rescue_first@f0.05/i0.15 | 51.2% | +291.3 | 51.2% |
