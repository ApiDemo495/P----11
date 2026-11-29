# 1:1 minimum-floor change: historical impact check

## Rule under test

At lock/seal time, keep the stop fixed. If TP:SL is below 1:1, move only TP to exactly 1:1. Preserve pairs already at or above 1:1. This check makes no claim that the rule improves win rate.

## Paired check on the committed real-trade artifact

Input: [`results/mode_a_trades_real_1h.csv`](results/mode_a_trades_real_1h.csv), 206 historical trades. The pairing is direct: apply the new geometry rule to each row's existing entry/TP/SL and retain that row's recorded outcome. This isolates whether the floor would have changed any geometry in this sample; it does not resimulate hypothetical sub-1:1 trades.

- TP:SL range: 1.99999990–2.00000012
- Below 1:1: 0 trades; exactly 1:1: 0; above 1:1: 206
- Changed by the floor: 0 trades
- Net-positive outcomes (`r_net > 0`): 82/206 = **39.81%** before and after; paired delta **0.00 percentage points**
- 95% Wilson interval for that observed rate: **33.37%–46.62%**
- Recorded exits: 8 TP, 40 SL, 158 timeout

The observed win rate is therefore unchanged on this sample because every recorded pair was already above the floor. It is not evidence that 1:1 repairs improve win rate. The artifact contains no sub-1:1 trade geometries, so the effect on such trades cannot be estimated from this pairing; re-pricing them requires the corresponding historical OHLC path, which is not present in the checked-in backtest cache for this run.

## Interpretation

This is a geometry-preservation audit, not a performance claim for a new strategy. The lower target on a sub-1:1 trade moves farther away when raised to 1:1, so its win probability may fall; only an outcome-level backtest with the original stop and suitable historical bars can quantify that trade-off. No win-rate improvement is claimed.
