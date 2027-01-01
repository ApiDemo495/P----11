# P----11 Engineering & Quant Honesty Rules

## Safety & Git
- Work strictly on the active session branch (never open PRs or force-push unless requested).
- Never run `pkill -f`; stop servers by explicit PID, process group, or task ID only.
- Never commit `data/`, `models/`, `backtest/cache/`, `backtest/out/`, or `data/reports/`.
- Keep `start.py` non-destructive: no auto `git pull`, no silent `git checkout --`, no editor extension installs unless explicitly enabled via env flag.

## Runtime Subsystems & PAXG Policy
- Keep all UI tabs intact in the DOM; skip runtime compute for zero-weighted subsystems by default (override via `P11_COMPUTE_ZERO_WEIGHT=1`) and use `flywire.flywire_enabled()` (ON automatically in live/Codespace runtime to restore/download the real FlyWire v783 connectome, OFF by default inside pytest or when `P11_ENABLE_FLYWIRE=0`).
- `PAXG` is active and auto-routed strictly to `spot_generic` (long-only, no funding, `market='spot'`, `20 bp` RT taker / `15 bp` w/ BNB discount + slip) — never `binance_usdm` or `futures_um`.
- Keep `PAXG` excluded from crypto-beta peer baskets (`pairs_vote`, `lead_lag_vote`), while preserving PAXG/gold/bullion/XAU news terms. Keep `PAXG_tsmom_30_60_LO` honestly badged `EXPERIMENTAL (PAPER-ONLY)` until fresh forward/OOS sample justifies promotion.

## Single Source of Truth (No Drift)
- Confidence floor, live symbol list (`PAXG` policy), fee/slippage model (`VenueProfile`), and LLM roster each live in ONE canonical constant/module — never duplicate hardcoded values in docstrings, tests, or sibling files.
- Persist mutable JSON state atomically (`tmp` file + `os.replace()`). Never swallow exceptions silently in watchdogs or market-data loops (`log.warning` with context).
- Never add `F821` per-file ignores in `ruff.toml`; extract shared helpers explicitly into an importable module (`app/engine_shared.py`).

## Time, Market Scope & Concurrency
- Never mix `time.time()` arrival timestamps with exchange `ts_ms` event timestamps in the same calculation.
- Always key per-symbol counters/snapshots/caches by `symbol` (and `tf` when horizon-dependent).
- Every SQL query against `bars` or `funding` MUST specify explicit `market='futures_um'` for crypto perps and `market='spot'` for `PAXG` (or explicit `market=?`).
- Guard `np.std` / `math.log` / division against `NaN`/`Inf`/zero and test literal `0.0` inputs (never `val or default` for signed numeric features).

## Quant Honesty & Backtest Integrity
- Backtests MUST use true concurrent mark-to-market equity with an explicit gross leverage cap, causal `close[t-1] -> open[t]` fills, gap-slipped SL-first tie-breaking, exact `8h` funding (perps only), and realistic taker/maker fees.
- Never fit barrier multipliers, scalers, or selection masks across future folds; never score a Wilson lower bound as a point probability in Brier.
- Label reused holdouts, survivorship-biased coin baskets, `n_trials_total` DSR caveats, and capital/min-notional constraints (`$10` paper vs exchange `MIN_NOTIONAL`) explicitly in code and docs.
- Never fabricate live fills, TP hits, or win rates. On cross-asset fetch failure or symbol mismatch, clear stale numbers rather than displaying another asset's data.

## Verification & Maintenance
- Run `ruff check --select E9,F821 app/ scripts/ tests/`, targeted `python -m pytest`, `node --check static/app.js` AND `node --check static/orderflow_ui.js` (if present), verify `setInterval == 1` in `static/app.js`, bump `app.js?v=...` when JS changes, and run `git diff --check` before claiming completion.
- Update `HANDOFF.md` when superseding earlier benchmark numbers (never leave contradicted headline tables unmarked).
- Prefer fixing existing modules with clean regression tests over adding parallel duplicate modules.
