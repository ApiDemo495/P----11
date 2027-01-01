# API Setup Guide

## 1. Gemini API (Primary Agent)

1. Go to https://aistudio.google.com/app/apikey
2. Click "Create API Key"
3. Select your Google Cloud project (or create a new one)
4. Copy the generated API key
5. Paste it into the Settings tab → Gemini API Key field
6. Free tier: 15 requests per minute, 1 million tokens per day
7. The app uses approximately 15 requests per hour (one per GRC), well within free tier limits

## 2. Brain data — FlyWire v783 (opt-in via `P11_ENABLE_FLYWIRE=1`) + optional neuPrint

**Opt-in by default (no key needed).** To keep boot fast and low-RAM,
FlyWire v783 restore/load/download/heal is gated behind `P11_ENABLE_FLYWIRE=1`
(when unset, the brain pill honestly reads `brain disabled (opt-in)`).
When enabled, `Connectivity_783.parquet` (~96 MB) + neuron annotations
(~30 MB) are downloaded once from GitHub (with resume, size checks and a
curl fallback), built into `flywire_783.npz` in a worker process, and
cached outside the repo:

```
<repo>/data/connectome/     (override: $CONNECTOME_CACHE)
  Connectivity_783.parquet
  Supplemental_file1_neuron_annotations.tsv
  flywire_783.npz          ~192 MB, BUILD_VERSION inside — never committed
```

- Boot starts with the brain **absent** (fusion weight 0, brain pill reads
  `brain disabled (opt-in)` unless `P11_ENABLE_FLYWIRE=1`) and hot-swaps
  in when an enabled build finishes — first prediction is never blocked.
- `POST /api/brain/reconnect` re-runs the five-step verification and
  restarts a failed build; `GET /api/brain/status` shows each step,
  durations, counts and the chip.
- If a cached npz is from an older build (`BUILD_VERSION` mismatch) it
  is rebuilt automatically (error B-8).

**Optional neuPrint** (`NEUPRINT_URL` + `NEUPRINT_TOKEN`, Settings tab):
extra queries only — reach/auth/query steps appear in the verification
table; a 401 reads `invalid key`, a timeout reads `unreachable`, and the
key is held **in process memory only** (never `.env`, never a file —
a lint test greps the repo for token patterns). FlyWire works fully
without it.

There is **no fallback matrix of any size**: absent means absent.

## 3. NewsAPI (Live News Feed)

1. Go to https://newsapi.org
2. Click "Get API Key" and register for a free account
3. Copy the API key from your dashboard
4. Paste it into the Settings tab → NewsAPI Key field
5. Free tier: 100 requests per day, 1000 articles per request
6. The app makes one request every 4 minutes (360 per day), which exceeds the free tier. To stay within limits, the app caches news for 20 minutes and only fetches new articles every 20 minutes (3 requests per hour, 72 per day).
7. For full real-time news (every 4 minutes), upgrade to the Developer plan ($449/month) which allows unlimited requests.

Backup options for news:

- Backup 1: CryptoPanic API (https://cryptopanic.com/developers/api/) — free tier allows 50 requests per hour, crypto-specific news
- Backup 2: CoinGecko News API (https://www.coingecko.com/en/api) — free, no key required, limited to crypto news
- Backup 3: RSS feed aggregation (the app parses RSS feeds from CoinDesk, CoinTelegraph, and The Block directly, no API key needed, but less structured data)

**News lifecycle contract.** Each ingested item receives its category lifetime. After that lifetime it remains in the audit table with zero impact, but it cannot contribute to aggregate impact, NIV, timeframe impact, a critical-event trigger, or evaluation. Synthetic/seed items are always display-only. PAXG relevance includes PAXG, gold, bullion, and XAU terms. `/api/news/{symbol}` and the NEWS WHY card use the same published subsystem pass.

## 4. Price Data API (Live Market Data)

The app uses the Binance public API for real-time price and volume data. No API key is required for public market data endpoints.

Endpoints used:

- WebSocket: wss://data-stream.binance.vision:443/stream?streams=btcusdt@kline_1m (1-minute candlestick stream)
- REST: https://data-api.binance.vision/api/v3/ticker/24hr (24-hour statistics)

For PAXG: use PAXGUSDT pair
For ETH: use ETHUSDT pair
For BNB: use BNBUSDT pair

Backup price data sources:

- Backup 1: CoinGecko API (https://api.coingecko.com/api/v3/simple/price)
- Backup 2: Kraken WebSocket (wss://ws.kraken.com)
- Backup 3: Coinbase WebSocket (wss://ws-feed.exchange.coinbase.com)

The app automatically detects which price source has the lowest latency and uses it as primary, with the others as failover.

## 5. Local Model Dependencies (two independent local models)

No API key required for either.

### 5a. Local response agent — llama-cpp multi-model failover

Installed via `requirements-agents.txt` (`llama-cpp-python`, `huggingface-hub`);
local GGUF models live under gitignored `models/`:

- Primary: `google_gemma-3-1b-it-Q4_K_M.gguf`
- Failover: `qwen2.5-coder-3b-instruct-q4_k_m.gguf`

### 5b. Quant debugger + tab explainer — Ollama `gemma3:1b`

Used by `app/auditor.py` and `app/explainer.py` (with deterministic fallback
readout when Ollama is offline). Model/env overrides: `OLLAMA_URL` (default
`http://127.0.0.1:11434`), `OLLAMA_MODEL` (default `gemma3:1b`).

## 6. Environment quick reference

| Variable | Purpose |
|---|---|
| `FEED_MODE` | `auto` / `binance` / `sim` — tape source |
| `PORT` | HTTP port (default 8000) |
| `SKIP_SETUP=1` | skip bootstrap in `run.sh` |
| `OLLAMA_URL` / `OLLAMA_MODEL` | local Ollama endpoint / model tag (`gemma3:1b` default) |
| `P11_ENABLE_FLYWIRE=1` | opt in to FlyWire connectome restore/load/download/heal (default OFF) |
| `P11_COMPUTE_ZERO_WEIGHT=1` | opt in to running zero-weighted brain/emotion/physics/hf/tracer compute (default OFF) |
| `P11_AUTO_PULL=1` | opt in to `start.py` `git pull --ff-only` (default OFF) |
| `P11_INSTALL_VSCODE_EXTS=1` | opt in to `start.py` VS Code extension installs (default OFF) |
| `CONNECTOME_CACHE` | FlyWire download + npz cache dir |
| `NEUPRINT_URL` / `NEUPRINT_TOKEN` | optional extra brain queries (memory only) |
| `GEMINI_API_KEY` | primary cloud LLM agent |
| `NEWSAPI_KEY` | live news (optional; RSS feeds run without keys) |
| `PREDICT_SKIP_WARMUP=1` | verification only: skip optional warm-history replay |
| `PREDICT_NO_AUTO_AGENT=1` | verification only: disable automatic local-agent download attempts |
| `P11_ALLOW_SIM=1` | opt in to the labelled `SIMULATED TAPE` when no live venue/archive exists (never the default) |
| `P11_MAX_HIST_MONTHS` | ingest cap: months of history (positive int; overrides the ingest profile) |
| `P11_DISK_CAP_GB` | data-lake disk cap in GB (default `2.0`, floored at 64 MB) |

## 7. Market-data bridges, mirrors and the hydrate workflow (optional)

**Venue status.** `/api/health` → `market_venues` lists every public venue
the app can use (`binance-vision`, `binance`, `binance-futures`, `kraken`,
`coinbase`, `okx`, `bybit`, `kucoin`, `coingecko`) with the exact HTTP
status (or transport error) of the last probe. The probe is cached for 60 s
and never blocks the endpoint. No key is needed for any of them.

**Your own relay (opt-in).** If every exchange is blocked from your cloud IP,
run a relay you own (for example a Cloudflare Worker that forwards GET
requests) and set:

```bash
export P11_MARKET_PROXY_URL="https://your-relay.example.workers.dev/fetch"
```

Probes are then sent as `{P11_MARKET_PROXY_URL}?u=<url-encoded target>`.
The relay must return the upstream body unchanged. Standard
`HTTPS_PROXY` / `HTTP_PROXY` are honoured as well. No third-party public
proxy is ever used.

**Live-feed ladder (order).** The feed tries, in order: `data-api.binance.vision`,
Coinbase Exchange, Kraken, OKX, Bybit V5, KuCoin, and `api.binance.com` last. The
`/api/health` probe has a connect timeout of ≤4 s per venue; the feed backfill
uses a 20 s per-request client timeout. The Coinbase Advanced Trade fallback is
not implemented. `HTTPS_PROXY` / `HTTP_PROXY` apply to every
venue. `P11_MARKET_PROXY_URL` is your own relay and is used for probes and the
feed. The header shows `● LIVE · <venue>` for the first reachable venue.

**Offline (every venue blocked).** The default is OFFLINE: the banner reads
`NO LIVE VENUE`, each failed venue is listed, and no bars are fabricated —
cells abstain honestly. A simulated tape exists only when you opt in with
`P11_ALLOW_SIM=1`; it is labelled `SIMULATED TAPE` everywhere (never live),
anchored to the latest reachable REST snapshot, else the last real tape,
else the hydrated archive, else a static base, with the ±15 % band enforced.
News tiles badge `sim`/`seed`/`offline` on synthetic items — never `live`.

**Model downloads.** `scripts/download_models.py` tries `huggingface.co`,
then `hf-mirror.com`, then ModelScope, and prints the exact status of each.
Set `HF_ENDPOINT` to force a specific Hugging Face endpoint.

**Groq and OpenRouter (free tier).** Both are already OpenAI-compatible
provider slots in the agent settings (`https://api.groq.com/openai/v1`,
`https://openrouter.ai/api/v1`). Paste a free key; no card is needed.

**Archive hydration (GitHub-hosted runner).** `.github/workflows/hydrate_cache.yml`
is a manual `workflow_dispatch` job. It fetches 1h klines for
BTC/ETH/BNB/SOL/PAXG from the archive mirror, verifies
`test_audit_whitelist`, runs the offline backtests, and uploads the cache and
receipts as an artifact. GitHub only registers `workflow_dispatch` from the
default branch, so the workflow must be merged to the default branch before
it appears under *Actions → Run workflow*.

## Market feed: fallback rungs and tuning (Phase 2)

- **Coinbase Advanced Trade (`coinbase-adv`)** is the rung right after the classic Coinbase exchange rung. It reads public candles from `api.coinbase.com/api/v3/brokerage/market/products/{BASE-QUOTE}/candles` (no key). Responses are capped at 350 bars per request, newest first; the parser reads fields by name and returns ascending bars.
- **Kraken** returns at most the 720 most recent one-minute bars, so backfill from Kraken is capped at 720 bars regardless of `BACKFILL_BARS`.
- **`P11_BACKFILL_TIMEOUT_S`** sets the client timeout for historical backfill requests. Default `8` seconds; values are clamped to 2–60 s. Raise it only on slow proxies.
- Proxy and ladder variables are unchanged: `HTTPS_PROXY`, `HTTP_PROXY`, `P11_MARKET_PROXY_URL`.

## AI review (Stage 8) and the local model (Phase 2b)

- **Cloud keys** (Gemini / Groq / OpenRouter) are called synchronously with a 15 s wall. A slot reports its exact reason: `no key configured`, `http 429`, `http 503`, `ReadTimeout`, or the provider's error text. Keys are never echoed into status text or logs.
- **Local model** (embedded `llama_cpp` GGUF, or Ollama if running) runs **after** Stage 10 publishes. The Stage 8 card reads `pending (Ns)` every 2 s, then `done` with the backend name, or `error` with the reason (for example `local review timed out (150 s)`). The verdict never waits for it.
- Embedded `llama_cpp` defaults: `n_ctx=512`, `n_threads=os.cpu_count()`, `max_tokens=72`, `temperature=0.1`.
- While the embedded model is serving, the Ollama `:11434` row and the C/C++ compiler row are hidden from the Agents panel.
- The `local model` chip reads `loading model...` until the first load attempt finishes, then `local ON` or `local error`.
- `/api/think` is served from a 15 s cache with `X-Think-Stale` / `X-Think-Age-S` headers; a rebuild runs on the engine pool, never on the event loop.

## Operations and acceptance checks

Start the normal development server with:

```bash
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

For an isolated scheduled-GRC probe, the optional warm replay and agent downloader can be disabled without changing prediction math:

```bash
PREDICT_SKIP_WARMUP=1 PREDICT_NO_AUTO_AGENT=1 \
  .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`GET /api/health` is the operational source of truth. Watch `busy`, `clock.fired_count`, `clock.handler_ms`, `grc_ms`, `grc_profile`, and `loop_lag_s`. A nonzero lag is not hidden: ≥1.5 s emits a stack dump in the server log; treat that warning as real.

Useful offline gates:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .                    # debt-budgeted; nonzero until legacy findings are removed
node --check static/app.js
node --check static/LineChart.js
```

The P19 gauge regressions live in `tests/test_phase2c_perf.py`. Each registered formula is compared independently with a full formula pass under shift, scale, and numeraire transformations, and the selected-subset recompute (`compute_all(only=...)`, the fast path used by live compute) is checked identical to a full recompute. Callers that provide only the original full callback remain supported.

## 8. Data lake, ingest and FlyWire recovery (2026-12)

**The lake.** Downloaded history lands in a local SQLite WAL store at
`data/market_store/lake.db` (gitignored; never commit it). Every artefact
gets a manifest row (SHA-256, row counts, first/last UTC); downloads are
resumable (`.part` + atomic rename) and checksum-verified before anything
touches SQLite. `GET /api/data/status` reports bars, coverage, pending
gaps and disk use against the cap.

**Ingest.**

```bash
.venv/bin/python scripts/ingest_massive_history.py --dry-run                 # plan only, writes nothing
.venv/bin/python scripts/ingest_massive_history.py --profile standard        # 3 mo / 7 d
.venv/bin/python scripts/ingest_massive_history.py --profile deep --symbols BTCUSDT,ETHUSDT
.venv/bin/python scripts/ingest_massive_history.py --profile max --intervals 1m,1h --market spot
```

Profiles: `standard` 3 months + 7 daily days, `deep` 12 + 30, `max` 36 + 90.
Hard caps: `P11_MAX_HIST_MONTHS` (positive int, overrides the profile) and
`P11_DISK_CAP_GB` (default `2.0`, floored at 64 MB). `PAXGUSDT` has no
USDⓈ-M future: those rungs are recorded `n/a`, never silently omitted.
Offline the ingest prints `SKIP` per artefact with the transport error,
exits 0, and never fabricates a bar.

**data_mode (what the tape actually is).** `/api/data/status` and the feed
state are authoritative:

| Mode | Meaning |
|---|---|
| `LIVE` | binance mode + a named venue + a real tick ≤60 s old — the only state allowed to say "live" |
| `CONNECTING` | live tape adopted but ticks stale/absent — reconnecting, never shown as live |
| `CACHED_ARCHIVE` | disk archive bars (lake/cache), labelled as archive |
| `SIM_OPT_IN` | `P11_ALLOW_SIM=1` (or explicit `FEED_MODE=sim` in tests): on-screen label is exactly `SIMULATED TAPE` |
| `OFFLINE` | no venue, no archive: NO LIVE VENUE banner, cells abstain, nothing fabricated |

**FlyWire recovery.** The connectome downloads once into
`CONNECTOME_CACHE` (resumable, size-checked, curl fallback) and builds its
npz locally; a repo bundle, when present, restores without network. If the
cache file is corrupt or truncated, delete it and restart — the download
resumes and re-verifies. While the brain is absent its vote is withheld
(the DB BRAIN `STATUS` row says so) and the app runs keyless on formulas;
a fake vote is never substituted.

**Free LLM keys.** Gemini (AI Studio free tier) and Groq
(`console.groq.com`) keys are free — no card needed (see §7 for Groq /
OpenRouter). OpenAI / Anthropic slots are paid. The local Ollama /
llama.cpp models need no key at all. Keys pasted under Settings → Secrets
are stored masked and never echoed into status text or logs.

## 9. Master Rebuild Updates (2026-12-25)

- **Codespaces Auto-Start (No Permission Popup):** `.vscode/tasks.json` no
  longer sets `"runOn": "folderOpen"`. Codespaces auto-starts via
  `.devcontainer/devcontainer.json` calling `python3 start.py --detach`.
  Local VS Code users can run the task manually from the Command Palette.
- **Restored `SETTINGS` Navigation:** Top bar exposes `#btn-settings-top`
  (`⚙ SETTINGS`) and `#tabs` is compact and scrollable at `390×844` mobile
  width so all 11 tabs stay reachable. The initial boot overlay collapses
  into a non-blocking `#boot-chip` instead of blocking the dashboard.
- **Data Lake (`lake.db`, ≥30-day minimum):** `app/data_lake.py` tracks
  `MIN_30D_1M_BARS = 43200` per symbol across all 5 assets (`min_1m_per_symbol`,
  `has_30d`) and exposes `GET /api/data/bars` (native-TF resampler from `1m`
  with `1h` fallback). On non-pytest boot, when `has_30d` is false (and
  `P11_NO_AUTO_INGEST != "1"`), the app launches a non-blocking background
  ingest (`scripts/ingest_massive_history.py --profile standard --days 35`,
  including current-month daily klines).
- **Local Paper Trading Book (`$10` default) & TradingView Webhook:**
  `app/paper_book.py` persists SQLite WAL trades in `data/paper_book.db`
  (default `equity_usdt = 10.0`, Binance `$5` `MIN_NOTIONAL` warning, taker
  fees, slippage, `+1R` breakeven ratchet, TP/SL fills). Endpoints:
  `GET /api/paper/status`, `POST /api/paper/open`, `POST /api/paper/close`,
  `POST /api/integrations/tradingview/webhook`,
  `GET /api/integrations/tradingview/alerts`.
- **Individual Formula Files (`F01–F44`):** Every formula now lives in its
  own module (`app/formulas/f01_rpic.py` … `app/formulas/f44_hdg.py`), with
  thin re-export shims (`f01_f10.py`, `f11_f20.py`, `f22_f31.py`, `f32_f35.py`,
  `f36_f44.py`) declaring `__all__` for full backward compatibility.
- **News (Offline-First Real RSS):** `app/news.py` defaults to `source = "offline"`,
  gates simulated seeding behind `P11_ALLOW_SIM=1`, fetches public keyless RSS
  feeds (CoinDesk, CoinTelegraph, Decrypt, CryptoSlate, BitcoinMag), reconciles
  `total_dropped_count == relevance_dropped`, and exposes
  `brain_shock_inputs(symbol)`.
- **Agents & Local Failover Roster:** Gemini defaults to `gemini-2.5-flash`
  (`gemini-2.5-flash-lite`, `gemini-flash-latest`, `gemini-2.0-flash`).
  `scripts/download_models.py --all` fetches up to 5 CPU-friendly GGUF models
  (`Qwen2.5-Coder-3B`, `Qwen2.5-1.5B`, `Llama-3.2-1B`, `SmolLM2-1.7B`,
  `Qwen2.5-0.5B`) with mirror failover and SHA-256 verification.
- **Real Brain Provenance & Honey/Fire Protocol:** `app/real_brains.py`
  honestly reports disk provenance (`1 full FlyWire v783 CSR connectome`
  partitioned into 4 real functional sub-circuits + `1 Hemibrain v1.2`
  structural summary JSON) and `honey_fire_protocol` (`honey` = PAM/Profit,
  `fire` = PPL1/Loss, `flat` = neutral).
- **Real Walk-Forward Backtest Runner:** `scripts/run_real_backtest.py` reads
  `data/market_store/lake.db` and writes post-fix results strictly to
  gitignored `backtest/out/hydrated/real_backtest_summary.json` (preserving
  committed `backtest/results/`).
- **Runtime Toolchain:** Runs in `.venv/` (Python 3.12) with compiled Rust
  `p11_fast_core/_native.so` (`ctypes` parity preserved). `R` / Rattle is not
  installed in this environment.
- **Part 2 Updates (2026-12-25):**
  - `app/data_lake.py` normalizes Binance 2025/2026 16-digit microsecond spot
    kline timestamps (`_norm_epoch_ms`) and parses ISO `create_time` UTC strings
    in daily metrics; `scripts/ingest_massive_history.py` uses `zipfile` for
    funding/metrics zips and fixes the double `.zip.zip` metrics URL.
  - `app/report_export.py` ported cleanly with `GET /api/report/export`,
    `POST /api/report/run-and-export`, `GET /api/report/latest`, and
    `GET /api/report/latest/download` (`data/reports/` gitignored); wired to
    `↓ REPORT` in `DASH → SYSTEM` and `EXPORT ANALYSIS REPORT` in `SETTINGS`.
  - Default chart switched to `OWN` (`#chart-own`) with distinct `TF1–TF5`
    epoch/expiry countdowns, `.q-drift` DOM leak fix, `S.lastAnalyse` lock sync,
    `LOCAL PAPER BOOK` (`$10` default + opt-in auto-open on `▶ ANALYSE`),
    `news.brain_shock_inputs()` wired into `app/engine.py`, `P18` exact
    `scipy` `beta0` fallback, `Mind` `hedge-flow` withheld fix, `11px` PA
    overlay labels, multi-TF Emotion/Physics strips, Honey/Fire brain strip,
    and `GET /api/backtest/hydrated` serving `backtest/out/hydrated/`.
- **Macro, Liquidity & 15-Coin Data Maintenance (2027-01-01):**
  - `app/macro_data.py` stores keyless public real-world macro/liquidity series in gitignored `data/market_store/macro.db` (DefiLlama stablecoin supply + DeFi TVL, FRED `DTWEXBGS`, `DGS10`, `VIXCLS`, `BAMLH0A0HYM2`, `FEDFUNDS` with explicit publication lags, display-only Alternative.me Fear & Greed, and CoinGecko global dominance).
  - `scripts/backfill_basket_6y.py` populates full `2021-01 → 2027-01` 1h bars + 8h funding for all 15 USD-M perpetuals across `lake.db` + `research_basket.db`.
  - `scripts/maintain_data.py` audits freshness/staleness across all three databases (`--refresh` updates `macro.db` and tops up recent bars; `--json` outputs machine-readable health status).
  - Served live via `GET /api/macro/status` and the `MACRO` subtab in the Institutional Quant Desk.
