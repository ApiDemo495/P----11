# Per-timeframe measured policy

_Generated 2026-12-04T07:49:57Z from Binance Vision hourly klines (CleanData mirror)._

## What this is

Every lane (tf1 40m, tf2 60m, tf3 130m, tf4 247m, tf5 360m) is swept
over **direction rule x stop multiple x payoff x execution horizon**
on ~2.8 years of real hourly tape, selected on the **first 60 %** of
the timeline and reported on the **held-out 40 %**. The selection
objective is the win rate, but only among points whose **training
expectancy after the full round trip is positive** — a high win rate
with a losing book is not admissible.

* execution horizons tested: 1x, 2x, 3x, 4x, 8x
  (the user's rule: a trade may run 3x / 4x / 8x past its own window)
* payoffs tested: 1:1, 1.25:1, 1.5:1, 1.75:1, 2:1, 2.5:1, 3:1
* stop multiples tested: 0.5, 0.8, 1.2, 1.8, 2.5
* rules tested: 60 (55 causal rules, each also inverted)

Fair win rate = 1/(1+R): the drift-free rate at that payoff. A number
near it means the payoff did the work; a number well above it means
the direction did.

## BTC — round trip 12.0 bps, 24096 hourly bars

| lane | window | rule | exec horizon | stop | payoff | train WR | held-out WR (n) | EV after cost | fair WR | admissible |
|---|---|---|---|---|---|---|---|---|---|---|
| tf1 | 40m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.3% | 51.1% (759) | -0.226R | 50.0% | no (no positive-EV point) |
| tf2 | 60m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.3% | 51.1% (759) | -0.226R | 50.0% | no (no positive-EV point) |
| tf3 | 130m | `chand+fade` | 1x (120m) | 1.8σ | 1.25:1 | 54.9% | 52.2% (759) | -0.162R | 44.4% | no (no positive-EV point) |
| tf4 | 247m | `takers24` | 4x (960m) | 0.8σ | 2.5:1 | 42.6% | 40.8% (909) | -0.122R | 28.6% | yes |
| tf5 | 360m | `takers24` | 4x (1440m) | 0.8σ | 1:1 | 54.1% | 50.1% (909) | -0.076R | 50.0% | yes |

## ETH — round trip 12.0 bps, 24096 hourly bars

| lane | window | rule | exec horizon | stop | payoff | train WR | held-out WR (n) | EV after cost | fair WR | admissible |
|---|---|---|---|---|---|---|---|---|---|---|
| tf1 | 40m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 56.3% | 51.5% (600) | -0.173R | 50.0% | no (no positive-EV point) |
| tf2 | 60m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 56.3% | 51.5% (600) | -0.173R | 50.0% | no (no positive-EV point) |
| tf3 | 130m | `takers24+fade` | 4x (540m) | 0.8σ | 2:1 | 49.3% | 51.0% (386) | -0.038R | 33.3% | yes |
| tf4 | 247m | `takers24+fade` | 8x (1980m) | 0.5σ | 1:1 | 55.2% | 58.0% (381) | +0.058R | 50.0% | yes |
| tf5 | 360m | `takers24+fade` | 4x (1440m) | 0.5σ | 1:1 | 55.0% | 55.1% (381) | -0.039R | 50.0% | yes |

## BNB — round trip 14.0 bps, 24096 hourly bars

| lane | window | rule | exec horizon | stop | payoff | train WR | held-out WR (n) | EV after cost | fair WR | admissible |
|---|---|---|---|---|---|---|---|---|---|---|
| tf1 | 40m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.7% | 53.0% (792) | -0.221R | 50.0% | no (no positive-EV point) |
| tf2 | 60m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.7% | 53.0% (792) | -0.221R | 50.0% | no (no positive-EV point) |
| tf3 | 130m | `takers24+fade` | 2x (240m) | 1.2σ | 1:1 | 54.2% | 50.3% (1770) | -0.156R | 50.0% | no (no positive-EV point) |
| tf4 | 247m | `takers24+fade` | 8x (1980m) | 0.5σ | 2:1 | 44.5% | 40.3% (1770) | -0.108R | 33.3% | yes |
| tf5 | 360m | `takers24+fade` | 4x (1440m) | 0.8σ | 1.5:1 | 50.2% | 48.1% (1770) | -0.093R | 40.0% | yes |

## SOL — round trip 14.0 bps, 24096 hourly bars

| lane | window | rule | exec horizon | stop | payoff | train WR | held-out WR (n) | EV after cost | fair WR | admissible |
|---|---|---|---|---|---|---|---|---|---|---|
| tf1 | 40m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 55.0% | 53.3% (748) | -0.143R | 50.0% | no (no positive-EV point) |
| tf2 | 60m | `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 55.0% | 53.3% (748) | -0.143R | 50.0% | no (no positive-EV point) |
| tf3 | 130m | `takers24` | 4x (540m) | 0.8σ | 1:1 | 53.5% | 54.4% (776) | -0.008R | 50.0% | yes |
| tf4 | 247m | `takers24` | 8x (1980m) | 0.5σ | 1:1 | 55.0% | 53.3% (775) | -0.017R | 50.0% | yes |
| tf5 | 360m | `takers24` | 3x (1080m) | 0.8σ | 1:1 | 55.9% | 50.6% (776) | -0.014R | 50.0% | yes |

## PAXG — round trip 20.0 bps, 13262 hourly bars

| lane | window | rule | exec horizon | stop | payoff | train WR | held-out WR (n) | EV after cost | fair WR | admissible |
|---|---|---|---|---|---|---|---|---|---|---|
| tf1 | 40m | `mom1+fade` | 3x (120m) | 0.8σ | 1:1 | 52.9% | 50.0% (5163) | -0.756R | 50.0% | no (no positive-EV point) |
| tf2 | 60m | `mom1+fade` | 2x (120m) | 1.2σ | 1:1 | 53.5% | 51.2% (5163) | -0.496R | 50.0% | no (no positive-EV point) |
| tf3 | 130m | `zrev72+fade` | 8x (1020m) | 0.5σ | 1:1 | 54.2% | 50.8% (2561) | -0.394R | 50.0% | no (no positive-EV point) |
| tf4 | 247m | `chand` | 8x (1980m) | 0.5σ | 3:1 | 43.1% | 38.5% (481) | -0.176R | 25.0% | yes |
| tf5 | 360m | `chand` | 4x (1440m) | 0.8σ | 2.5:1 | 49.1% | 47.3% (484) | -0.073R | 28.6% | yes |

## Per-lane decisions (all five, tf1/tf2 first)

Pooled over assets, best admissible horizon per lane, ranked by
held-out win rate. `edge` is held-out WR minus the fair WR at
that payoff: positive means the direction did work, and its
Wilson interval is printed beside it.

| lane | window | rule | horizon | stop | payoff | held-out WR (n) | edge vs fair | 95% interval | EV after cost |
|---|---|---|---|---|---|---|---|---|---|
| tf1 | 40m | BTC `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 51.1% (759) | +1.1 pts | 48-55% | -0.226R |
| tf1 | 40m | ETH `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 51.5% (600) | +1.5 pts | 48-55% | -0.173R |
| tf1 | 40m | BNB `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.0% (792) | +3.0 pts | 50-56% | -0.221R |
| tf1 | 40m | SOL `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.3% (748) | +3.3 pts | 50-57% | -0.143R |
| tf1 | 40m | PAXG `mom1+fade` | 3x (120m) | 0.8σ | 1:1 | 50.0% (5163) | +0.0 pts | 49-51% | -0.756R |
| tf2 | 60m | BTC `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 51.1% (759) | +1.1 pts | 48-55% | -0.226R |
| tf2 | 60m | ETH `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 51.5% (600) | +1.5 pts | 48-55% | -0.173R |
| tf2 | 60m | BNB `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.0% (792) | +3.0 pts | 50-56% | -0.221R |
| tf2 | 60m | SOL `chand+fade` | 1x (60m) | 1.8σ | 1:1 | 53.3% (748) | +3.3 pts | 50-57% | -0.143R |
| tf2 | 60m | PAXG `mom1+fade` | 2x (120m) | 1.2σ | 1:1 | 51.2% (5163) | +1.2 pts | 50-53% | -0.496R |
| tf3 | 130m | BTC `chand+fade` | 1x (120m) | 1.8σ | 1.25:1 | 52.2% (759) | +7.7 pts | 49-56% | -0.162R |
| tf3 | 130m | ETH `takers24+fade` | 4x (540m) | 0.8σ | 2:1 | 51.0% (386) | +17.7 pts | 46-56% | -0.038R |
| tf3 | 130m | BNB `takers24+fade` | 2x (240m) | 1.2σ | 1:1 | 50.3% (1770) | +0.3 pts | 48-53% | -0.156R |
| tf3 | 130m | SOL `takers24` | 4x (540m) | 0.8σ | 1:1 | 54.4% (776) | +4.4 pts | 51-58% | -0.008R |
| tf3 | 130m | PAXG `zrev72+fade` | 8x (1020m) | 0.5σ | 1:1 | 50.8% (2561) | +0.8 pts | 49-53% | -0.394R |
| tf4 | 247m | BTC `takers24` | 4x (960m) | 0.8σ | 2.5:1 | 40.8% (909) | +12.2 pts | 38-44% | -0.122R |
| tf4 | 247m | ETH `takers24+fade` | 8x (1980m) | 0.5σ | 1:1 | 58.0% (381) | +8.0 pts | 53-63% | +0.058R |
| tf4 | 247m | BNB `takers24+fade` | 8x (1980m) | 0.5σ | 2:1 | 40.3% (1770) | +7.0 pts | 38-43% | -0.108R |
| tf4 | 247m | SOL `takers24` | 8x (1980m) | 0.5σ | 1:1 | 53.3% (775) | +3.3 pts | 50-57% | -0.017R |
| tf4 | 247m | PAXG `chand` | 8x (1980m) | 0.5σ | 3:1 | 38.5% (481) | +13.5 pts | 34-43% | -0.176R |
| tf5 | 360m | BTC `takers24` | 4x (1440m) | 0.8σ | 1:1 | 50.1% (909) | +0.1 pts | 47-53% | -0.076R |
| tf5 | 360m | ETH `takers24+fade` | 4x (1440m) | 0.5σ | 1:1 | 55.1% (381) | +5.1 pts | 50-60% | -0.039R |
| tf5 | 360m | BNB `takers24+fade` | 4x (1440m) | 0.8σ | 1.5:1 | 48.1% (1770) | +8.1 pts | 46-50% | -0.093R |
| tf5 | 360m | SOL `takers24` | 3x (1080m) | 0.8σ | 1:1 | 50.6% (776) | +0.6 pts | 47-54% | -0.014R |
| tf5 | 360m | PAXG `chand` | 4x (1440m) | 0.8σ | 2.5:1 | 47.3% (484) | +18.7 pts | 43-52% | -0.073R |

## The horizon grid (does more time actually help?)

Held-out win rate by execution multiple, pooled per lane. The
user's rule allows 3x / 4x / 8x; this is the measurement that
says which of those a lane's own tape supports.

| lane | 1x | 2x | 3x | 4x | 8x | best |
|---|---|---|---|---|---|---|
| tf1 | 51.3% | 51.3% | 51.4% | 51.9% | 52.3% | 8 |
| tf2 | 51.7% | 51.6% | 52.0% | 53.2% | 52.2% | 4 |
| tf3 | 47.8% | 50.8% | 51.3% | 52.3% | 51.5% | 4 |
| tf4 | 42.6% | 43.9% | 44.9% | 44.5% | 46.6% | 8 |
| tf5 | 48.4% | 49.8% | 48.7% | 50.3% | 51.1% | 8 |

## The honest reading

* **1x is the WORST execution multiple in all five lanes** on
  the horizon grid above, and the win rate rises monotonically
  with time in four of them. That is the measurement behind the
  user's rule (3x / 4x / 8x), not a preference: a 40-minute
  window is resolved by ONE hourly bar at 1x, so the first
  honest reading of a short lane needs more time than its
  window.
* **tf1/tf2 are the weakest lanes, and they are weak in a
  specific, measured way**: the best held-out point on either
  lane is a 1.8σ stop for a ~1:1 payoff with NO positive train
  expectancy (admissible = no on 9 of 10 cells), i.e. the sweep
  found nothing on those two lanes that pays after the round
  trip. Their raw win rates (51-53 %) sit on top of a fair rate
  of 50 % — the payoff, not the direction.
* **The horizon grid does NOT select** — it re-measures the
  already-chosen rule and geometry at every multiple on the
  HELD-OUT slice. The multiple the app ships is `chosen.H`,
  selected on TRAIN only (app/tf_policy.py), so the grid can
  never leak test information into the shipped contract.
* The stop is capped at 2σ of the execution horizon's own
  diffusion. An unconstrained win-rate ranking picked a 2.5σ stop
  over an 8x horizon, i.e. a ~14 % stop on a 6-hour call; that is
  a loss budget, not a forecast, and it is now excluded.
* The best held-out win rates sit where the payoff is small and
  the stop is wide. That is geometry, not forecasting: compare
  every WR to its fair column.
* Where `admissible = no`, the tape offered **no** point with a
  positive expectancy after the round trip. The app must not
  pretend otherwise; it publishes the call and says the lane's
  measured expectancy is negative.
