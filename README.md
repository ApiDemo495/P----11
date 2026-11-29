# P----11 — market analysis dashboard

A single-process FastAPI application for multi-asset market analysis, prediction tracking, paper execution, and research. Runtime state and generated market data remain local and gitignored.

## Current prediction contract

- **Assets:** BTC, PAXG, ETH, BNB, SOL. PAXG is restored. Results for any asset/timeframe without matching measured data remain explicitly unmeasured (`None`); no neighboring lane or asset's win rate is substituted.
- **Windows:** `tf1=40m`, `tf2=60m`, `tf3=130m`, `tf4=247m`, `tf5=360m` (360 minutes (six hours)). Each is a bounded prediction window, not merely a chart interval. A call that reaches its deadline without touching TP is recorded as a loss; a later move cannot change that settled result.
- **Levels:** the canonical target-to-stop ratio is 2:1. The engine retains the measured stop distance and derives the target from it; the entry, target, stop, ratio, expiry, and sealed contract are published together. This geometric rule is not a claim that a particular side or win rate is profitable.
- **Directional coverage:** every window retains a directional side, at full size. Confidence, evidence gaps, costs, and other risks should be shown as context, not silently turned into a missing side. This is not a guarantee of execution or a performance rate.
- **Prediction system:** the existing ladder/TP-SL system is the only active prediction system; there is no old/new model switch. AUTO-PREDICT is manual by default.
- **Analysis surface:** `/api/explain` provides explainability, and CONTRIBUTION TICKS identify participating formulas and components. The dashboard includes the bundled FlyWire connectome; `CONNECTOME_CACHE` configures its download/cache location.
- **Execution:** use paper/sim mode for development. Exchange execution additionally depends on verified exchange filters, connection, keys, and explicit arming. Simulated results are not exchange fills.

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
| `app/predlock.py` | Prediction ledger, deadline settlement, and history |
| `app/hold_policy.py` | Historical hold evidence and honest unmeasured states |
| `app/main.py` | HTTP and websocket API |
| `static/` | Dashboard UI |
| `backtest/` | Historical research tools and artifacts; not live guarantees |
| `tests/` | Runtime, math, API, and UI contracts |

Persistent app state is under `data/`; downloaded market data is under `backtest/cache/`; model files are under `models/`. These are intentionally excluded from Git. The checked-in FlyWire bundle is under `assets/`.

## API quick reference

- `GET /api/health`, `GET /api/snapshot`, `GET /api/ops`
- `POST /api/analyse/{symbol}`, `GET /api/analyse/status`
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
