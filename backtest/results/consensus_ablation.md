# Part-2 consensus ablation — Mean / Median / KDE Mode

Walk-forward: rolling OOS-IC weights (expanding, burn-in 30), 10% trimmed mean, weighted median, non-neutral KDE mode; every direction settled at 1:1 / 1.5:1 / 2:1 with the capture's measured stop.  TRAIN selects (1:1 primary, tie 1.5 then 2:1); TEST read once.  Neutral combos (|d| = 0) are not trades (never-flat applies to the ladder reference).

| combination | train 1:1 | train 1.5 | train 2:1 | test 1:1 | test 1.5 | test 2:1 | test n (1:1) |
|---|---|---|---|---|---|---|---|
| mean **← locked** | 49.7 | 49.1 | 48.9 | 51.6 | 50.9 | 50.8 | 1023 |
| median | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| kde | 49.7 | 49.1 | 48.9 | 51.6 | 50.9 | 50.8 | 1023 |
| mean+median | 49.7 | 49.1 | 48.9 | 51.6 | 50.9 | 50.8 | 1023 |
| mean+median+kde | 49.7 | 49.1 | 48.9 | 51.6 | 50.9 | 50.8 | 1023 |
| shipped-ladder | 54.1 | 54.0 | 54.0 | 59.0 | 58.7 | 58.6 | 1025 |

**Locked default: `sidechain.CONSENSUS_STAT = 'mean'`** — wired as `sidechain.consensus_direction(signals, weights)` (the default combination for any caller that needs a statistic-based side; the tier ladder stays the engine's resolver).
