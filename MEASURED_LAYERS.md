# Measured layers — the 2026-12-04 request, answered with numbers

The request, in the user's words:

> "make all formulas, emotions, hedge and physics more advanced … they are not
> letting me push to more winrate without abstention … I realised tf1 and tf2
> are mostly getting me into losing streak, analyse them more strictly, but you
> have to analyse each tf … and I realised 60 minutes prediction last days
> why? maximum time a prediction can [live] for execution is maximum 3x into
> its original tf or 4x or 8x depending on situation."

This file lists what was **built, wired, tested and measured**, what the tape
said, and where the numbers live so any claim can be re-derived.

---

## 1. Why 60-minute predictions appeared

`app/predlock.py` used to stamp `expires_at = created_at + window` and nothing
else. tf2's window **is** 60 minutes, so a 60-minute prediction was the correct
*window* with no *horizon* at all — the rule the user asked for did not exist.
That is now implemented (§3).

## 2. The rule is now code, not a note

`app/predlock.py: horizon_for()` → `app/tf_policy.py: rule_horizon()`.

| lane | window | what the rule allows | what ships |
|---|---|---|---|
| tf1 | 40 m | 8× (very short) | **8×** = 320 m |
| tf2 | 60 m | 8× (very short) | **8×** = 480 m |
| tf3 | 130 m | 4× (medium) | **4×** = 520 m |
| tf4 | 247 m | 3×, or 4× if that lane measured 4× | **3×/4×** |
| tf5 | 360 m | 3×, or 4× if that lane measured 4× | **3×/4×** |

* 1× and 2× are **never** a legal life. The held-out horizon grid measured 1×
  as the **worst** multiple on all five lanes.
* 8× is **not** available to the long lanes — that is the user's exposure
  limit, stated on the card (`rule_verdict`), never silently overridden.
* The seal stores `window_minutes`, `horizon_mult`, `measured_mult`,
  `horizon_minutes`, `horizon_why` and `rule_verdict`, so a row always reads
  "60-minute call, 8× life = 480 minutes" and never as "8-hour prediction".
* The **window key is unchanged** (one lock per window): a longer life never
  creates a second lock for the same window.
* Tests: `tests/test_horizon_rule.py` (3×/4×/8×, the cap, the requested-hold
  clamp, the expiry reason naming the horizon, the one-lock-per-window rule).

## 3. Every timeframe analysed, tf1/tf2 strictly

`backtest/results/tf_policy.md` — 5 assets × 5 lanes, 55 causal rules (each also
inverted) × 5 stops × 7 payoffs × 5 horizons, selected on the first 60 % of
~2.8 years of real hourly tape, reported on the held-out 40 %, after venue
friction (12–20 bps round trip).

What the tape said:

* **1× is the worst multiple on every lane**, and the win rate rises with time
  in four of five. That is the measurement behind the user's rule, not a
  preference.
* **tf1 and tf2 are weak in a specific, measured way**: the best held-out point
  on either lane is a 1.8σ stop for a ~1:1 payoff with **no positive train
  expectancy** (admissible = no on 9 of 10 cells). Their 51–53 % win rates sit
  on a fair rate of 50 % — the payoff, not the direction.
* Every winning cell needs 3×–8× its nominal window; payoffs collapse to ≈1:1.
  That is geometry, and the report prints the fair rate beside every WR so it
  cannot be read as skill.
* The stop is capped at 2σ of the execution horizon's own diffusion. Without
  that constraint the ranking chose a 2.5σ stop over an 8× horizon — a ~14 %
  stop on a six-hour call, a loss budget rather than a forecast.

## 4. The decision chain now carries measured evidence bars

`app/trust_model.py` + `app/sidechain.py`, artifact
`backtest/results/trust_model.{json,md}` (2,550 real decision points):

| lane | calls decided by | measured WR |
|---|---|---|
| tf1 / tf2 | brain consensus (inside its band) | 48.9 % / 50.3 % |
| tf3 / tf4 / tf5 | brain consensus | 50.8 % / 60.5 % / 65.4 % |

* `brain` accepts only **0.25 ≤ strength < 0.55**: inside the band 56–57 %,
  above it **40.4 %** (n = 136). A very confident brain consensus is the
  weakest one, and the chain now passes instead of publishing it.
* `tape` coherence needs efficiency **≥ 0.40** (below: 41.1 %; 0.4+: 48.5 %;
  0.5+: 66.7 %). A one-way tape (≥ 0.60) still **owns** the call, so the
  user's invariant — never the opposite of a clear tape — is untouched (and
  covered by `tests/test_tape_regime.py`).
* Precedence is chosen **per cell** from the same walk-forward
  (`chain_for`). Pooled on held-out tape: **56.88 % → 57.56 %**, +313.5k bps.
* The accuracy-weighted vote was measured too: it won on train (53.57 %) and
  **lost held-out** (57.27 %), so it is an A/B arm only. Nothing in the app
  ships a preference the held-out slice did not confirm.

## 5. Formulas, emotions and physics: the missing mathematics

New module `app/adv_stats.py` (pure functions, NumPy only, every one refuses
thin samples with a reason instead of inventing a number):

| estimator | the question it answers |
|---|---|
| variance ratio (Lo–MacKinlay, robust z) | trending, random walk or reverting? |
| Hurst (corrected R/S) | long memory vs a coin flip |
| permutation drift test | does the move survive sign-flipping? |
| entropy rate / Shannon / mutual information | how much structure exists at all |
| transfer entropy | does one asset lead another? |
| effective n, Wilson interval | how many independent observations a window really holds |
| Kelly, deflated Sharpe, PBO, block bootstrap | does the edge justify size — or is it the best of N? |

Wired in as **diagnostics beside** the existing aggregates (never inside them,
so no existing weight, gate or test changes):

* **emotion** — `measured` block: regime memory (follow vs fade), move
  credibility (permutation p), information content (predictable bits). Shown on
  the emotion panel.
* **physics** — `measured` block beside the UFP: VR(z), Hurst, sign entropy,
  effective n, and one derived `regime`. Shown on the physics panel.
* **hedge** — HF4 Kyle λ + Amihud impact, HF5 footprint credibility, HF6
  Herfindahl volume concentration, plus `combined_measured` (the same signal
  scaled by its own credibility — it can shrink a footprint, never flip the
  call). Shown on the wiring panel.
* Duplicate `FG_WEIGHTS` / `FG_MISSING` / `PROTOTYPES` declarations in
  `app/emotion.py` were removed: the first copies shadowed the second, so an
  edit to either could change nothing at runtime.

## 6. No abstention anywhere

Nothing added here can silence a call or refuse a side. The bars decide *which
era speaks*, not *whether the app speaks* — every path still ends on a sealed
lock or the last bar. The new statistics only scale how much a reading is
believed, and they say so in the payload (`credibility`, `predictable_bits`,
`effective_signal`).

## 7. How to reproduce

```bash
.venv/bin/python -m backtest.tflab.build_policy     # ~2–15 min: tf_policy.{json,md}
.venv/bin/python -m backtest.tflab.chain            # ~1 s: trust_model.{json,md}
.venv/bin/python -m pytest tests/ -q                # 1,381 tests
```

Endpoints: `GET /api/measured` (lanes, trust, statistics), `GET /api/systems`
(per-lane `lane`, `emotion.measured`, `physics.measured`, `hedge.measured`).

## 8. What this does NOT claim

* It does not claim a win rate. Where the tape offered no positive-EV point the
  artifact says `admissible = no`; 21 of 25 lane/asset cells were negative
  after the round trip before the sane-stop constraint, and the survivors are
  named individually in `tf_policy.md`.
* It does not claim tf1/tf2 are "fixed". They are measured as the weakest
  lanes, their life is set to the rule's 8×, and their expectancy is published
  as negative where it is negative.
* Per-cell chain choices rest on ~41 held-out calls each; the pooled figures
  (n = 1,025) are the load-bearing ones.
