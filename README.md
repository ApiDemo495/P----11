# P----11 — market analysis dashboard

A single-process FastAPI application for multi-asset market analysis, prediction tracking, paper execution, and research. Runtime state and generated market data remain local and gitignored.

## Current prediction contract

- **Assets:** BTC, PAXG, ETH, BNB, SOL. PAXG is restored. Results for any asset/timeframe without matching measured data remain explicitly unmeasured (`None`); no neighboring lane or asset's win rate is substituted.
- **Windows:** `tf1=40m`, `tf2=60m`, `tf3=130m`, `tf4=247m`, `tf5=360m` (360 minutes (six hours)). Each is a bounded prediction window, not merely a chart interval. A call that reaches its deadline without touching TP is recorded as a loss; a later move cannot change that settled result.
- **Levels:** the canonical target-to-stop ratio is 2:1 and remains the top rung of the easy ladder. The engine retains the measured stop distance and derives the target from it; the entry, target, stop, ratio, expiry, and sealed contract are published together. When a win-rate tier is selected, the tier's own ladder spans smaller ratios (easy 0.80–2.0, normal 0.55–1.3, ok 0.35–0.65, hard 0.20–0.40, extreme 0.10–0.22, sub-0.25R steps). This geometric rule is not a claim that a particular side or win rate is profitable.
- **Directional coverage:** every window retains a directional side, at full size. Confidence, evidence gaps, costs, and other risks should be shown as context, not silently turned into a missing side. This is not a guarantee of execution or a performance rate.
- **Prediction system:** the existing ladder/TP-SL system is the only active prediction system; there is no old/new model switch. The abstention tier gate (below) is an optional confidence gate on the same signals, off by default. AUTO-PREDICT is manual by default.
- **Analysis surface:** `/api/explain` provides explainability, and CONTRIBUTION TICKS identify participating formulas and components. The dashboard includes the bundled FlyWire connectome; `CONNECTOME_CACHE` configures its download/cache location.
- **Execution:** use paper/sim mode for development. Exchange execution additionally depends on verified exchange filters, connection, keys, and explicit arming. Simulated results are not exchange fills.

## Win-rate tiers and abstention

`POST /api/analyse/{symbol}?abstention=true&tier=<easy|normal|ok|hard|extreme>` enables the tier gate. `abstention=false` (default) is the continuous path: full-size directional coverage, no gating, no behavior change.

- **Win-rate floors:** easy ≥50%, normal ≥60%, ok ≥70%, hard ≥80%, extreme ≥90% realized OOS win rate.
- **Empirical cutoff solver** (`app/calib.py`): on walk-forward folds, candidate signals are ranked by composite edge score S and barrier ratio R; per tier the solver finds the minimum score τ_T and maximum ratio R_T whose calibration win rate clears the floor plus a 2.5pp margin, backed by a Wilson lower confidence bound (z=2.05, min 20 samples). Live trades gate on `score ≥ τ_T ∧ R ≤ R_T`. When a cell's own walk cannot certify, a frozen structure-only pool (`TIER_POOL_PATH`) supplies the cutoff; otherwise the cell honestly reports warm/wait instead of guessing.
- **Tier geometry** (`app/rr_geometry.py`, `app/barriers.py`): hard requires same-sign tf1/tf2/tf3 multi-timeframe alignment; extreme requires top-decile MTF agreement plus low VPIN toxicity (≤0.35). Hard and extreme targets must clear 2.2× the round-trip fee. Structure tiers select the tightest fee-clearable rung of their ladder (the win-rate contract), while EV tiers keep the widest rung whose model-free fair share clears the target.
- **Self-correcting controller** (`app/learning.py`): rolling settled live outcomes per tier; if the rolling win rate falls below the tier's floor, τ_T tightens upward and R_T steps down one rung until the floor recovers. State persists with the prediction ledger.
- **High-certainty window** (`app/horizon.py`): the ≥90% arrival display uses a p95 predictive survival quantile with Student-t variance scaling for small samples and slow-tape ATR inflation. The dashboard shows the Active Chart Window countdown with the 95% high-certainty timestamp for the current (symbol, tf), plus the earliest cell across all 25 (symbol, timeframe) lanes that meets or is closest to unlocking the selected tier.
- **Cell holds:** repeat analyses of the same (symbol, tf) cell are held for 40 minutes (`HOLD_CELL_LOCKS=0` disables; other cells are unaffected).

### Acceptance receipts

`backtest/tier_wf.py` (run as `.venv/bin/python -m backtest.tier_wf`, pool `backtest/results/tier_calibration_seed_v1.json`) writes `backtest/results/tier_wf.{json,md}`. Three consecutive deterministic runs all passed every floor per run: continuous 51.5% WR with 0 abstentions (n=270), easy 60.0, normal 64.3, ok 81.2, hard 100.0 (gated 16/16), extreme 100.0 (gated 5/5), p95 future-window coverage 92.8% on the n≥15 pooled band.

## Start the app

```bash
python3 start.py
```

For a direct development run, install `requirements.txt` in a virtual environment and start `uvicorn app.main:app --host 0.0.0.0 --port 8000`. The dashboard is served at `/`; interactive API docs are at `/docs`. See [API_SETUP.md](API_SETUP.md) for exchange, local-model, and FlyWire setup.

## Verify changes

```bash
.venv/bin/python -m pytest tests/ -q
node --check static/app.js
```

Focused checks can be run by file, for example `pytest tests/test_predlock.py -q`.

## Where things live

| Path | Purpose |
|---|---|
| `app/config.py` | Asset registry and canonical timeframe/duration map |
| `app/engine.py` | Analysis pipeline, contract assembly, lock and snapshot lifecycle |
| `app/moves_risk.py`, `app/barriers.py`, `app/contracts.py` | Target/stop geometry and shared contract helpers |
| `app/rr_geometry.py` | Per-tier reward ladders, fair-share geometry, fee clearance |
| `app/calib.py` | Walk-forward empirical cutoff solver and tier pool loading |
| `app/verdict.py` | Cutoff-gated verdict assembly (continuous path untouched) |
| `app/learning.py` | Rolling per-tier win-rate controller |
| `app/horizon.py` | p95 high-certainty arrival horizon and chart windows |
| `app/predlock.py` | Prediction ledger, deadline settlement, and history |
| `app/hold_policy.py` | Per-cell analyse holds and honest unmeasured states |
| `app/main.py` | HTTP and websocket API |
| `static/` | Dashboard UI |
| `backtest/` | Historical research tools and artifacts; not live guarantees |
| `tests/` | Runtime, math, API, and UI contracts |

Persistent app state is under `data/`; downloaded market data is under `backtest/cache/`; model files are under `models/`. These are intentionally excluded from Git. The checked-in FlyWire bundle is under `assets/`.

## API quick reference

- `GET /api/health`, `GET /api/snapshot`, `GET /api/ops`
- `POST /api/analyse/{symbol}`, `GET /api/analyse/status` — optional `tf`, `abstention=true`, `tier=` query parameters (see Win-rate tiers above)
- `GET /api/systems?symbol=BTC`, `GET /api/candles`
- `GET /api/predictions`, `GET /api/predictions/audit`
- `GET /api/backtest_report`, `GET /api/cost-model`
- `GET/PUT /api/settings`, `POST /api/feeds/connect`
- `POST /api/explain`, `GET /api/brain/status`

## Maintained project notes

- [2:1 geometry and measured limits](docs/TWO_TO_ONE.md)
- [Board integrity and level consistency](docs/BOARD_INTEGRITY.md)
- [Alpha research and evidence](docs/ALPHA_RESEARCH.md)
- [Executable-order safeguards](docs/EXECUTABLE_ORDERS.md)
- [Number, side, and reason](docs/NUMBER_SIDE_REASON.md)
- [Why the board says that](docs/WHY_THE_BOARD_SAYS_THAT.md)
- [Brain component](docs/BRAIN-REPORT.md)
- [Local agent alternatives](docs/LOCAL_AGENT_ALTERNATIVES.md)

`docs.html` is a generated, no-extension copy of this README and `API_SETUP.md`; regenerate it with `python scripts/make_docs_html.py`.
