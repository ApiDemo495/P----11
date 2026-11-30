# Policy sweep (wr_matrix_capture decision points)

Selection rule: best pooled **train** WR at 2:1, tie-break 1:1. Test numbers are OUT OF SAMPLE and only read after the choice. Settlement: first-touch 1:1 / 1.5:1 / 2:1, SL wins same-bar ties.

| variant | train WR 2:1 | train bps 2:1 | train WR 1:1 | test WR 2:1 | test bps 2:1 | test WR 1:1 |
|---|---|---|---|---|---|---|
| sell:1.0+score-below-trend_fade | 53.3% | +88851 | 53.7% | 55.3% | +191870 | 55.8% |
| sell:1.0+score-below-brain | 53.3% | +88851 | 53.7% | 55.3% | +191870 | 55.8% |
| sell:1.5+score-below-trend_fade | 53.2% | +87747 | 53.6% | 55.4% | +195183 | 55.9% |
| sell:1.5+score-below-brain | 53.2% | +87747 | 53.6% | 55.4% | +195183 | 55.9% |
| sell:2.0 | 52.9% | +86492 | 53.5% | 54.4% | +163993 | 54.8% |
| sell:1.5 | 52.2% | +76258 | 52.9% | 54.6% | +158334 | 55.0% |
| sell:1.5+score-below-lean | 52.2% | +76258 | 52.9% | 54.6% | +158334 | 55.0% |
| sell:1.0 | 52.1% | +71115 | 52.8% | 53.8% | +143002 | 54.1% |
| sell:1.0+score-below-lean | 52.1% | +71115 | 52.8% | 53.8% | +143002 | 54.1% |
| sell:1.2 | 52.0% | +71289 | 52.7% | 54.2% | +154803 | 54.6% |

**Selected by the rule: `sell:1.0+score-below-trend_fade`**
