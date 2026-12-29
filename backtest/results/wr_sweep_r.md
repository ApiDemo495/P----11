# Part-3 R:R routing sweep (train-selected, test read once)

Selection rule: best pooled **train** WR at 1:1 (the binding gate), tie-break 1.5:1 then 2:1.  Test columns are OUT OF SAMPLE and were read only after the selection.  Settlement: first-touch, SL wins same-bar ties (wr_matrix.settle).

| variant | train 1:1 | train 1.5 | train 2:1 | test 1:1 | test 1.5 | test 2:1 |
|---|---|---|---|---|---|---|
| mask+greedy+brain:0.07 | 55.1% | 54.8% | 54.8% | 59.3% | 58.5% | 58.4% |
| mask+greedy(8 cells) | 55.0% | 54.7% | 54.7% | 59.3% | 58.5% | 58.4% |
| mask+greedy+brain:0.05 | 54.2% | 54.1% | 54.1% | 59.0% | 58.7% | 58.6% |
| mask+greedy+brain:0.03 | 54.2% | 54.1% | 54.1% | 59.0% | 58.7% | 58.6% |
| base | 54.1% | 54.0% | 54.0% | 59.0% | 58.7% | 58.6% |
| mask+greedy+sell:1.0 | 54.1% | 54.0% | 54.0% | 59.0% | 58.7% | 58.6% |
| mask+greedy+sell:1.25 | 54.1% | 54.0% | 54.0% | 59.0% | 58.7% | 58.6% |
| mask+greedy+conf:0.1 | 54.1% | 54.0% | 54.0% | 59.0% | 58.7% | 58.6% |
| mask+greedy+conf:0.12 | 54.1% | 54.0% | 54.0% | 59.0% | 58.7% | 58.6% |
| mask+greedy+ebb+brain:0.07 | 53.8% | 53.5% | 53.5% | 59.7% | 59.0% | 58.8% |
| mask+greedy+ebb+brain:0.05 | 53.8% | 53.5% | 53.5% | 59.7% | 59.0% | 58.8% |
| mask+greedy+ebb+brain:0.03 | 53.8% | 53.5% | 53.5% | 59.7% | 59.0% | 58.8% |
| edge-below-brain | 53.6% | 53.4% | 53.4% | 59.7% | 59.0% | 58.8% |
| mask+greedy+ebb(8 cells) | 53.6% | 53.4% | 53.4% | 59.7% | 59.0% | 58.8% |

**Selected by the rule: `mask+greedy+brain:0.07`**
