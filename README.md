# P----11 — Ultra-Lean Quant Core

A single-process FastAPI + pure-NumPy quant research and paper-trading app built on **100% real public Binance Vision data** (`data/market_store/lake.db`).

> **Legacy monolith permanently archived:** Branch `archive/legacy-monolith-2026-12-29` and tag `backup/pre-purge-2026-12-29` (`28e0434`).

## Architecture (40 tracked files, ~0.42 MB)
- `app/quant_core.py` — Strictly causal 8-feature pipeline (`tfi_4h`, `tfi_24h`, `funding_z`, `funding_reset`, `basis_z`, `oi_div`, `ls_crowding`, `ker_mom_24h`), exact 8h funding P&L, 2026 Binance VIP 0 fees, deterministic stressed maker test (drops top 30% wins + 2 bp slippage on losers), and strict promotion gate (`n >= 300`, `Brier < 0.25`, `DSR >= 0.95`, `maker_stressed_net_bp > 0`, `>= 2` positive calendar years).
- `app/alpha_lab.py` — Purged folds, SL-first symmetric triple-barrier evaluation, Spearman/Brier/isotonic helpers.
- `app/cost_gate.py` — Inlined 2026 Binance VIP 0 fee model (`venue_rt`) and honest out-of-fold cost gating.
- `app/data_lake.py` — Stdlib SQLite WAL market data lake (`bars`, `funding`, `metrics_daily`).
- `app/paper_book.py` — Persistent SQLite WAL local paper book (`data/paper_book.db`, default `$10` equity, Binance `$5 MIN_NOTIONAL` warning).
- `app/feed.py` — Minimal honest Binance Vision REST + `lake.db` fallback fetcher (zero simulated tape fabrication).
- `app/main.py` — Lean FastAPI API (`/api/health`, `/api/data/status`, `/api/data/bars`, `/api/quant/status`, `/api/quant/eval`, `/api/paper/*`, `/api/cost-gate`).
- `static/` — Clean 4-tab mobile-first UI (**Signals**, **Backtest**, **Paper**, **Data**).
- `scripts/ingest_massive_history.py` — Parallel 35-month real Binance Vision ingester (`2024-01..2026-11`).
- `scripts/run_quant_core_eval.py` — Runs strict 40-trial Model A (`3feat`) vs Model B (`8feat`) walk-forward eval into gitignored `backtest/out/hydrated/quant_core_eval.{json,md}`.

## Quick Start
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/ingest_massive_history.py   # downloads real Binance Vision data into lake.db
.venv/bin/python scripts/run_quant_core_eval.py      # runs strict 35-month walk-forward evaluation
python3 start.py --detach                            # boots server on http://127.0.0.1:8000
```

## Latest 35-Month Real-Data Verdict (`2024-01..2026-11`)
- **PROMOTED: `0 / 40`** futures cells under the strict gate (`n >= 300`, `Brier < 0.25`, `DSR >= 0.95`, stressed maker `> 0`, `>= 2` positive years).
- **Every tested cell scored `Brier > 0.250` (`0.2504..0.2637`).**
- **Auto-trading stays DISABLED.** Full table and recommended next pivot (low-turnover delta-neutral funding carry / multi-day cross-sectional trend) live in [HANDOFF.md](HANDOFF.md).

## Checks
```bash
ruff check .
node --check static/app.js
.venv/bin/python -m pytest -q
```
