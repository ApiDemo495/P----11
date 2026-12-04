# Measured upgrades — 2026-12-04

Answers to the four things asked for, with the measurement behind each.
Every number in this document is regenerable in this checkout:

```
python -m backtest.direction_model     # the direction read (52.62 % OOS)
python -m backtest.orthogonal_test     # is orthogonal data / abstention worth it?
python -m backtest.tf_frontier         # the per-lane geometry frontier
python -m backtest.grading_compare     # direction vs barrier win rates
python -m backtest.tf_audit            # lane-by-lane strict audit
python -m backtest.hedge_scan          # is the hedge stuff directional?
```

Data: Binance Vision 1-minute klines, 2026-01 → 2026-08, BTC / ETH / BNB
/ SOL, 349,920 bars each, zero gaps (`scripts/fetch_binance_mirror.py`,
cached in `backtest/cache/tape`, git-ignored). Every evaluation uses the
**untouched second half** of each cell's timeline and charges the venue's
real round trip (`backtest.data.venue_rt`: 12 bps BTC/ETH, 14 bps BNB/SOL).

---

## 1. "Why do predictions take 60 minutes?"

They shouldn't, and three separate things made it look that way.

**a) The countdown was the window, not the call.** `TFCycle.cycle_end` is
the *window's* end (tf1 = 40 m, tf2 = 60 m, …). The sealed prediction's
own deadline is now `trade_deadline` — separate, longer, and shown by the
ring in `static/app.js`. A tf2 call now counts down 240 minutes, not 60.

**b) The expiry was a loss, so patience was graded as failure.** A 2:1
pair given ONE window resolves 3.5–4 % of the time and times out 74–80 %
(measured, `grading_compare.json`). "Deadline expiry is a loss" turned
*"the target never came"* into *"the prediction was wrong"*.

**c) The hold cap was the window.** `app/predlock.py` capped every era
ride at `min(hold, W·60)` and defaulted to `created + W·60`. It now caps
at the lane's hold **cap** from one function,
`app.liquidity.horizon_cap_minutes` — exactly the rule requested:

| lane | window | hold multiplier | cap |
|---|---|---|---|
| tf1 | 40 m | 4× (short lane gets the larger multiple) | **160 m** |
| tf2 | 60 m | 4× | **240 m** |
| tf3 | 130 m | 4× → 8 h ceiling | **480 m** |
| tf4 | 247 m | 3× → 8 h ceiling | **480 m** |
| tf5 | 360 m | 8× nominal → 8 h ceiling | **480 m** |

Measured justification for the multiplier: one window times out 74–80 %,
three windows 43–45 %, eight 13–17 %. The cap is what stops the deadline
from grading patience instead of forecasting. It is held under an
8-hour absolute ceiling, because carry and friction grow with the hold.

## 2. The win rate — two questions, two honest numbers

The same 60,000 sealed calls per lane, graded two ways:

| lane | **direction** ("after W minutes, what price?") | **barrier** (2:1 touch) | timeout |
|---|---|---|---|
| tf1 | **52.0 %** | 4.1 % | 75 % |
| tf2 | **51.8 %** | 4.0 % | 74 % |
| tf3 | **52.3 %** | 3.8 % | 75 % |
| tf4 | **52.3 %** | 3.9 % | 76 % |
| tf5 | **52.6 %** | 3.7 % | 77 % |

The 48-point gap is geometry, not skill. Nothing in the app is
abstaining: every window gets a side, a pair and a grade. What changed is
*which question the record answers* — `app/predlock.py` now has a
`grading` field (`"direction"` | `"barrier"`), settles each accordingly,
and `stats()` publishes `by_grading` and **never pools the two**. The
headline is the direction record because that is the question the cards,
the ladder and the user's own language ask; the barrier record sits beside
it, never hidden.

**Why the barrier number cannot be lifted.** BTC pays 12 bps a round trip
against a 25 bps tf1 window and a 90 bps tf5 window. A 52.3 % read is
worth `(2·0.524−1) × 25 ≈ 1.2 bps` of gross edge on tf1 — a tenth of the
cost. The full sweep (`tf_frontier.json`, 1,200 rows, 4 payoffs × 5 stop
multiples × 4 holds × 20 cells) found **no** geometry with positive net
expectancy: the highest win rate any geometry reaches is 48.3 % at 0.5:1
(losing 0.32 R/trade), and the least-bad rows resolve 1 % of the time.
This is stated in `app/liquidity.WALL_NOTE` and shown on the card.

## 3. tf1 / tf2 — analysed strictly, one lane at a time

`backtest/results/tf_audit.md` (regenerate with `python -m backtest.tf_audit`):

| lane | accuracy (range) | timeouts h1 | timeouts h3 | 2:1 WR h3 | mean \|move\| | round trip | worst streak |
|---|---|---|---|---|---|---|---|
| tf1 | 51.1 % (50.4–52.4) | 74.5 % | 44.7 % | 12.9 % | 26.9 bps | 13.0 | 69 |
| tf2 | 52.1 % (51.6–52.5) | 75.7 % | 45.0 % | 12.6 % | 31.7 bps | 13.0 | 112 |
| tf3 | 52.9 % (50.9–54.4) | 74.9 % | 43.6 % | 13.5 % | 48.6 bps | 13.0 | 136 |
| tf4 | 53.4 % (50.4–54.4) | 76.8 % | 44.4 % | 13.3 % | 67.3 bps | 13.0 | 140 |
| tf5 | 51.9 % (50.0–53.3) | 77.2 % | 44.2 % | 12.6 % | 81.1 bps | 13.0 | 178 |

**The short lanes are not worse forecasters** — 51.6 % against 52.7 % for
the long lanes, inside one standard error. What separates them is *size*:
a tf1/tf2 window moves 27–32 bps against a 13 bps round trip (a third of
the excursion is friction) while tf4/tf5 moves 67–81 bps. And every lane
has cells below 50 %: BNB|tf3 is 50.0 % and BTC|tf1 is 51.6 % while
ETH|tf4 is 54.4 %. The "tf1/tf2 losing streak" is a cost-of-trade finding
plus a truncation artefact, not a signal defect — which is why the fixes
are grading, hold and disclosure rather than a new indicator.

## 4. Formulas / emotion / hedge / physics — what is stronger now

### The direction model (`app/direction_model.py` + `backtest/direction_model.py`)
Twelve causal trailing features, pooled L2 logistic, fitted on the first
half of every cell, judged once on the second:

* **52.62 %** next-window direction on **678,008** held-out decisions
  (train 52.80 %). That is **one fitted vector per timeframe** rather than
  one pooled vector: +0.30 pp on the same holdout, 4 of 5 lanes improved
  (`backtest/orthogonal_test.py`). The pooled vector is kept in the
  artifact as the fallback and is what `predict()` uses if a lane is thin.
* **50.2–53.9 % per cell — 19 of 20 above their own up-rate**; the
  exception is BNB|tf3 at 50.2 % against a 51.2 % base, disclosed rather
  than smoothed.
* Monotone and calibrated: bottom decile realises 45.87 % up, top decile
  55.81 % up (ten deciles, `direction_model.json` → `calibration_deciles`).
* Strongest coefficients: `range_pos` −0.097, `mom_4w` −0.053, `vwap_z`
  +0.036, `illiq` −0.035 — it fades the window's own stretched position,
  reaching independently the same "fade the chase" the repo measured by a
  different estimator (`trend_gate_audit`: fade 56.8 % vs chase 43.2 %).
* It is artifact-gated: silent without the JSON, silent inside a ±1.2 pp
  coin-flip band, silent on an unmeasurable tape, and its feature order is
  pinned so a stale artifact can never be reinterpreted.
* It now **decides the side** as the `directions` tier in
  `app/sidechain.py`, immediately below the clear-tape coherence read and
  above every unmeasured tier — the only general read in the chain with an
  out-of-sample number attached.

### Market-state emotion (`app/state_emotion.py`)
Twelve bounded market-state channels whose weights learn from **settled
prediction outcomes**, not from the next GRC's 4-minute move (which is
noise at ~4 bps against a 12–14 bps round trip — that was the old
objective, and it could never pay). The seal stores the channels'
readings at the moment of the call; settlement credits exactly those
readings by R-multiple; weights are bounded [0.02, 0.25], renormalised,
cold-start η halving every 150 updates. A channel the feed cannot carry is
declared `unavailable` with a cause, never imputed as a neutral 0.0.

### Hedge (`app/hedgefund.py` HF4–HF6 + `backtest/hedge_scan.py`)
Three measured execution estimators added — Kyle λ, Amihud illiquidity,
VPIN — and **measured before being believed**:

* sign accuracy 49.4 % / 49.2 % / 49.8 % on 1.25 M / 1.27 M / 0.95 M
  held-out readings → **they carry no direction**, so they never vote;
* their *level* separates next-window move size by 20–50 % (top quintile
  vs mean) → they publish a bounded **risk multiplier** (1.0–1.6×) and say
  exactly that in their own payload.

This replaced an assumption with a number and removed three potential
"advanced-looking" direction votes that would have been noise.

### Physics
Unchanged mechanically; `app/liquidity.py` adds the one physical law that
governs every barrier the app sets — optional stopping: *P(target first)
= sl/(tp+sl) for a driftless walk*, not `1/(1+RR)`. At the q80 stop that
is 33 %; the measured 4 % is what a truncated window does to it. The
consensus tier reads the existing `physics_search.json` artifact.

### The feed (this is what unblocked the order-flow features)
`app/feed.py` kept Binance kline columns 1–5 and **discarded row[9], the
taker-buy base volume**. The WS path discarded `k["V"]` the same way. Both
now keep the split, per-bar, with `taker_src` recording `binance` vs
`absent` — a venue that does not publish it reports **absent with a
cause**, never a balanced 0.0. `SymbolState.taker_flow()` exposes it and
`app/direction_model`'s `ofi` feature reads it live.

---

## What the wiring audit found (2026-12-04, last pass)

The measured layer was already reachable, but a parity harness comparing
**the function that fits the artifact** against **the function that reads
it live** — on the same real 1-minute tape, at exactly the depth the engine
passes — found four defects that no accuracy number could have shown:

| # | where | what | effect before the fix |
|---|---|---|---|
| 1 | `app/engine.py` | the read was fed `ctxs[tf].P`, the **resampled lane sliced to W+1 bars**, but the fit uses raw 1‑minute bars and needs ≥ 4W+1 | `features_from_state` returned all-zero below `W+2`, so `predict()` said *"no measurable tape"* on **every lane, always** — the `directions` tier could never fire. Now reads the feed's 1m tape at `required_bars()` depth. |
| 2 | `backtest/direction_model.py` | `ofi` divided taker-buy **base** volume by **quote** volume | pinned at ≈ −1 for every bar (mean −0.9968, scale 0.0046); the live, correctly-reconstructed `ofi ≈ −0.2` standardised to **z ≈ +170** and alone drove `p_up` to **0.034** on all five lanes |
| 3 | `backtest/direction_model.py` | a blanket **±8 clip** applied to `rsi`, which lives on 0–100 | every hot bar clipped to 8.0 (mean 7.99, scale 0.25); live `rsi ≈ 50` standardised to **z ≈ +168** |
| 4 | `app/direction_model.py` | quote volume truncated to `W` before `trade_sz`/`illiq`; `trade_sz` used `Σqv/Σn` where the fit used per-bar `qv/n` | `illiq` could **never** compute live (needs 1440); `trade_sz` off by ~1 log unit |

Bugs 2 and 3 were **training-side**, so the published artifact was itself
wrong: it scored 52.40 % partly by carrying a constant and a clipped index.
Rebuilt, the honest number is **52.32 %** and the per-cell claim drops from
"all 20 above base" to **19 of 20** (BNB|tf3 does not clear its up-rate).
Smaller — and real.

Two tests now pin this so it cannot come back:
`test_training_and_live_feature_functions_agree` runs both code paths on
real tape at the engine's exact depth and requires agreement on all twelve
features; `test_direction_artifact_moments_are_not_degenerate` rejects an
artifact whose `rsi` mean or `ofi` scale says a feature was averaged into a
constant.

The feed was also **throwing away** the two columns those live-only
features are defined on — Binance kline `row[7]` (quote volume) and
`row[8]` (trade count) — exactly the bug class already fixed for `row[9]`
(taker-buy). Both are kept per bar now (REST backfill, WS kline `"q"`/`"n"`,
and `replace_history`), with the same absent-vs-zero discipline, so `ofi`,
`trade_sz` and `illiq` compute from measured columns instead of defaulting
to zero and naming the gap.

---

## What was cleaned up on the way

* `app/sidechain.CELL_CHAIN` had **duplicate `("BNB","tf1")` and
  `("BNB","tf2")` keys** — a dict literal keeps only the last, so two of
  BNB's five lanes ran a chain nobody selected, silently. The table is now
  exactly `SYMBOL_ORDER × TF_ORDER` (25 cells), no duplicates, no chain
  name that does not exist, and a test pins the shape.
* `app/predlock.settle` booked expiry `bps` at whatever quote happened to
  be sampled when settlement ran, so a call that spent its window +6 % and
  gave it back settled at **+600 bps next to the word LOST**. Expiry bps
  now use the worst pre-deadline mark on the stop side — outcome and bps
  can no longer disagree in the flattering direction (test updated
  deliberately: `tests/test_hold_live.py`).
* `backtest/tf_frontier.py` (this checkout's own sweep) had a one-bar
  look-ahead — entry at `c[i-1]` while features came from bar `i`, gifting
  every trade bar `i`'s move. Corrected, and the docstring records it.
  **The corrected sweep contradicts the earlier exploratory claim that
  tf4/tf5 pay at 2:1**: they do not. That earlier number came from the
  leaky script and is not used anywhere in the app.

## Files

| new | what |
|---|---|
| `app/liquidity.py` | hold cap, lane verdict, the wall note, grading provenance |
| `app/direction_model.py` | the 12-feature read, artifact-gated |
| `app/state_emotion.py` | 12 state channels learned from settlements |
| `app/hedge_scan_load.py` | reads the hedge measurement |
| `app/hedgefund.py` HF4–HF6 | Kyle λ · Amihud · VPIN as a risk gauge |
| `backtest/direction_model.py` | builds `direction_model.json` |
| `backtest/tf_frontier.py` | builds `tf_frontier.json` |
| `backtest/grading_compare.py` | builds `grading_compare.json` |
| `backtest/tf_audit.py` | builds `tf_audit.json` / `.md` |
| `backtest/hedge_scan.py` | builds `hedge_scan.json` |
| `tests/test_measured_layers.py` | 19 pins on every claim above |

Changed: `app/predlock.py` (grading + hold cap + honest expiry bps),
`app/models.py` (`trade_deadline`, `hold_cap_minutes`,
`hold_remaining_s`), `app/engine.py` (measured layers on the card,
`measured_status()` on `/api/ops`, seal-time snapshot, settlement reward),
`app/feed.py` (taker split), `app/sidechain.py` (directions tier, cell
table), `static/app.js` (deadline countdown, measured panels).

Test suite: **1355 passed, 3 skipped**.

---

## 5. "Can it improve without abstention?" — measured answer

The claim: orthogonal data takes accuracy to ~53.5–54.5 %, abstention or
asymmetric exits would do more for expectancy than another half point of
accuracy. Reproduce with `python -m backtest.orthogonal_test`.

| what was tested | result | verdict |
|---|---|---|
| **Cross-asset lead-lag** (each other asset's W-bar momentum in its own σ units, a market mean, cross-asset dispersion — 4 causal features) | 52.624 → 52.697 % = **+0.07 pp** | The four assets are contemporaneous, not leading. Noise. |
| **One fit per timeframe** instead of one pooled fit | 52.324 → **52.624 %** = **+0.30 pp**, 4 of 5 lanes better | **Adopted.** Not in the claim, worth 4× the cross-asset idea. |
| **One fit per cell** | 52.493 % = +0.17 pp | Rejected: 20 fits on ~34k decisions each buys variance faster than bias. |
| **Abstention — accuracy** (\|p−0.5\| ≥ 0.05, 18 % of bars) | 53.07 → **56.80 %**, and it generalises (train 57.23 %, test 56.80 %) | **Real.** Confidence is informative. |
| **Abstention — expectancy** (same filter, hold-to-horizon, real round trip) | gross **1.76 → 3.78 bp/trade** against a **12–14 bp** round trip | **Still negative at every threshold.** Best case (\|p−0.5\| ≥ 0.08, 3.6 % of bars): −8.18 bp/trade. |
| **Abstention — expectancy on barrier geometry** (the app's trade contract) | −16.7 bp/trade unfiltered; **worse** at every threshold (−17.6 at \|p−0.5\| ≥ 0.15) | Abstention *selects for* the stretched, high-confidence setups that revert into the stop. |

**So: half right, and the half that is wrong is the load-bearing half.**

The accuracy prediction is conservative — a per-timeframe fit alone buys
+0.30 pp, more than cross-asset lead-lag, without any new data. But the
suggestion that abstention multiplies *expectancy* does not survive
measurement on this tape. Confidence filters reliably raise accuracy, and
they do so honestly (the lift is identical in-sample and out-of-sample —
it is not an artefact). What they cannot do is manufacture edge the
horizon does not contain: the expected move over one tf1 window is ~25 bps
against a 12–14 bps round trip, so a 52–57 % read is worth 1–5 bps gross.
Filtering shrinks the sample faster than it grows the edge, and on the
2:1 barrier contract it actively hurts, because the highest-confidence
bars are the ones already extended — exactly the bars that mean-revert
into the stop.

**What is not measured here, and why.** Order-book imbalance, funding
rates and open-interest shifts are the part of the suggestion with the
best prior — they are genuinely orthogonal to price-derived features. They
are **unmeasured in this checkout**, not measured-and-zero: the repo's
derivatives archive (`scripts/fetch_binance_mirror.py` → `DERIV_REPOS`)
carries funding/OI/basis for **BTC only**, for **2023-01 → 2025-11** — a
different market regime and a different window from this 2026 tape, and
absent for ETH/BNB/SOL entirely. Splicing them would produce a regime
comparison dressed as a feature lift. Testing that hypothesis honestly
needs those columns over 2026-01 → 2026-08 for all four assets, which
this environment cannot fetch.

**On asymmetric exits.** Taking partial profit at 1R and trailing is a
*payoff* change, not a *skill* change, and `tf_frontier.json` already
sweeps payoff and hold (`rr` 1/2/3 × `hm` 1/3/4/8 × five stop multiples):
no row reaches EV ≥ 0. A payoff reshape redistributes the same negative
expectation; it cannot flip its sign while the read is worth less than
the round trip.
