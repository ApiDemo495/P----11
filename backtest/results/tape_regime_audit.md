# Fade vs chase, conditioned on the tape regime

861 settled windows (per_tf_full_engine_real.csv), trend = sign of the entry move over the last 2 settled windows (the trend_gate_audit definition). Each row is labelled by the CAUSAL tape regime (app/tape_regime.py over the 1h mirror closes at or before entry).

Pooled: chase **43.2%** vs fade **56.8%** (the 56.8% fade is the figure trend_gate's docstring quotes as its measured edge).

## By tape regime

| regime | n | chase WR | fade WR | winner |
|---|---|---|---|---|
| fluctuating | 592 | 41.7% | 58.3% | fade |
| quiet | 113 | 46.0% | 54.0% | fade |
| trend_down | 49 | 32.7% | 67.3% | fade |
| trend_up | 107 | 53.3% | 46.7% | chase |

## By efficiency-ratio bucket

| er_bucket | n | chase WR | fade WR | winner |
|---|---|---|---|---|
| ER 0.20-0.35 | 204 | 43.1% | 56.9% | fade |
| ER 0.35-0.50 | 138 | 42.0% | 58.0% | fade |
| ER<0.20 | 470 | 41.9% | 58.1% | fade |
| ER>=0.50 | 49 | 59.2% | 40.8% | chase |

## Policy the table supports

* clear `trend_up`/`trend_down` → **follow the tape** (chase); no fade, no oversold flip, no mandate flip against it;
* `fluctuating` → the measured **fade** applies;
* `quiet` → the measured chain runs unchanged.
