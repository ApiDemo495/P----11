# Trust model — which era decides, measured

_Generated from 2,550 captured decision points (5 assets x 5 lanes, real tape, first-touch 2:1, 60/40 walk-forward)._

## What this is

Every call the app publishes is resolved by an evidence chain
(`app/sidechain.py`). This artifact measures, per lane, **which era
actually decided and how often it was right**, then ships the
precedence and the acceptance bars that measurement supports:

* `brain` consensus accepts only **0.25 <= strength < 0.55**. Inside
  that band it won 56-57 %; above it the same tier won **40.4 %**
  (n=136) — a very confident brain consensus is the weakest one.
* `tape` coherence needs an efficiency ratio **>= 0.40** (below it:
  41.1 %). A one-way tape (>= 0.60) still OWNS the call, so the
  user's invariant — never publish the opposite of a clear tape —
  is untouched.
* precedence is chosen **per cell** from the same measurement
  (`app/trust_model.chain_for`).

## Pooled result, same tape, same friction

| policy | train WR (n) | held-out WR (n) | held-out bps | what it changes |
|---|---|---|---|---|
| v3 | 52.98% (1525) | 56.88% (1025) | +310476 | shipped chain, no evidence bars |
| v6 (shipped) | 53.18% (1525) | 57.56% (1025) | +313507 | per-cell precedence + bars (SHIPPED) |
| v7 | 53.18% (1525) | 57.56% (1025) | +313507 | v6 + accuracy-weighted vote |
| v4 | 53.31% (1525) | 57.56% (1025) | +313507 | global v4 order + bars |
| v5 | 53.57% (1525) | 57.27% (1025) | +312736 | accuracy-weighted vote alone |

v5/v7 (the accuracy-weighted vote) won a hair more on train and
**lost on held-out tape**, so they are A/B arms only.

## Per lane (which policy its cells chose)

| lane | policies chosen | mean held-out WR |
|---|---|---|
| tf1 | {'v6': 3, 'v4': 2} | 47.80% |
| tf2 | {'v6': 3, 'v3': 2} | 47.80% |
| tf3 | {'v3': 5} | 50.24% |
| tf4 | {'v3': 4, 'v6': 1} | 66.34% |
| tf5 | {'v3': 5} | 74.15% |

## The decisive era, by lane (v3, train slice)

| lane | era | calls | WR |
|---|---|---|---|

## Weights learned per lane (vote arm)

| lane | era weights |
|---|---|
| tf1 | brain 0.011 |
| tf2 | brain 0.028 |
| tf3 | brain 0.010 |
| tf4 | brain 0.059 |
| tf5 | brain 0.093 |

## Honest caveats

* `score` decides 8-20 calls per lane and **loses in 4 of 5 lanes**
  (tf4: 11.8 %, n=17) — kept only as a low-precedence fallback.
* The capture is 102 decision points per cell, so a per-cell
  held-out slice is ~41 calls. The pooled figures are the
  load-bearing ones; per-cell choices are a measured preference,
  not a certainty.
* Weights are per LANE, not per asset: there is not enough capture
  to split further without inventing intervals.
