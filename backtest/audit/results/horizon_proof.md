# Horizon proof — two scopes, clearly separated

## A. Audited lanes (ALL ablation / engine / gate numbers)

`backtest/audit/tape.py::TF_MINUTES` — identical to `app/config.py::TIMEFRAMES`:

| lane | window | execution tape | max observed hold |
|---|---|---|---|
| tf1 | 40 min | BTC/ETH/BNB 1m + PAXG 1h | 320m = 8x40 (asserted ≤8x, 0 violations) |
| tf2 | 60 min | BTC/ETH/BNB 1m + PAXG 1h | 480m = 8x60 (asserted ≤8x, 0 violations) |
| tf3 | 130 min | BTC/ETH/BNB 1m + PAXG 1h | 1040m = 8x130 (asserted ≤8x, 0 violations) |
| tf4 | 247 min | BTC/ETH/BNB 1m + PAXG 1h | 1952m = 8x247 (asserted ≤8x, 0 violations) |
| tf6 | 360 min | BTC/ETH/BNB 1m + PAXG 1h | 2880m = 8x360 (asserted ≤8x, 0 violations) |

Bar math: `cap_bars = floor(cap_mult * tf_minutes / bar_minutes)` — minutes are never used as bar counts anywhere in the audit engine; every trade re-checked by `assert_trade`.

## B. Legacy scripts patched by this audit (their OWN window constants)

`backtest/per_tf_real.py:52` and `backtest/mandate.py:60` carry the historical 22m/44m walk windows (repo test `test_gross_edge_gate.py` states: "Current 40m, 60m and 360m lanes do not match the source walk's 22m, 44m"). `physics_search.py` already used 40/60/130/247/360. These are the files with the minutes-as-bars bug:

| script window | min | OLD graded (`bars[t+W]` on 1h tape) | NEW (`bars_for(W)`) |
|---|---|---|---|
| per_tf_real/mandate tf1 | 22 | **22 h** (0.9 d) | 1 bar = 1 h |
| per_tf_real/mandate tf2 | 44 | **44 h** (1.8 d) | 1 bar = 1 h |
| per_tf_real/mandate tf3 | 130 | **130 h** (5.4 d) | 2 bar = 2 h |
| per_tf_real/mandate tf4 | 247 | **247 h** (10.3 d) | 4 bar = 4 h |
| physics_search W=40 | 40 | **40 h** (1.7 d) | 1 bar(s) = 1 h |
| physics_search W=60 | 60 | **60 h** (2.5 d) | 1 bar(s) = 1 h |
| physics_search W=130 | 130 | **130 h** (5.4 d) | 2 bar(s) = 2 h |
| physics_search W=247 | 247 | **247 h** (10.3 d) | 4 bar(s) = 4 h |
| physics_search W=360 | 360 | **360 h** (15.0 d) | 6 bar(s) = 6 h |

Wall-clock cap of the audited engine: standard 3x/4x `tf_duration`; 8x only when ATR percentile < 0.25 with causal past-drift check; `assert_trade` raises otherwise — 0 exceptions in 326,917 trades (225,869 IS + 101,048 OOS).