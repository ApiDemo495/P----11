# HANDOFF — P----11 Ultra-Lean Quant Core

Branch: **`arena/cd3d9df2-p-11`** (NO PR, NO force-push)  
Archive of legacy monolith: branch **`archive/legacy-monolith-2026-12-29`** & tag **`backup/pre-purge-2026-12-29`** (`28e0434de1e46ce3427c894c005cc1959de1d7ea`).

## Phase Checklist
- [x] **Phase 0:** Created & verified `archive/legacy-monolith-2026-12-29` and `backup/pre-purge-2026-12-29` on `origin`.
- [x] **Phase 1:** Hard-deleted 499 legacy files (`assets/`, `backtest/`, `p11_fast_core/`, `rust_core/`, `docs/`, `app/formulas/`, legacy brain/emotion/physics/news/agents/price_action/engine monoliths, ~170 legacy tests), trimmed `app/config.py`, `requirements.txt`, `.gitignore`, replaced `app/feed.py` (`9a11225`).
- [x] **Phase 2:** Rebuilt lean `app/main.py`, mobile-first 4-tab `static/{index.html,style.css,app.js}`, cleaned `ruff.toml` (0 findings), cleaned tests (`45/45` green in `10s`) (`c413d6b`).
- [x] **Phase 3:** Upgraded `app/quant_core.py` (exact 8h funding P&L, 2026 Binance VIP 0 fees, deterministic stressed maker test, strict `DSR >= 0.95` gate), ingested 35 months (`2024-01..2026-11`) real Binance Vision data (`455/455` monthly zips + `4,260/4,260` daily metrics zips), ran full 40-trial Model A (`3feat`) vs Model B (`8feat`) evaluation.
- [x] **Phase 4:** Hard verification complete (`ruff`, `node --check`, `pytest`, live `:8000` boot check, repo leanness audit).

## Before vs After Repo Stats
| Metric | Before (`28e0434`) | After (`arena/cd3d9df2-p-11`) | Change |
|---|---:|---:|---:|
| Tracked files | `538` | `40` | **-92.6%** |
| Total tracked size | `110.83 MB` (`110,833,451 B`) | `0.31 MB` (`329,746 B`) | **-99.7%** |
| Estimated tokens (Gitingest) | `28.4M` | `~82K` | **-99.7%** |
| Tracked `.npz*` / `.so` / `>250 KB` JSON | FlyWire 61.4 MB, `_native.so` 4 MB, 33+ MB JSON/JSONL | **0** | **100% purged** |
| `ruff check .` | `1,630` findings + `F821` ignores | **0 findings** | **Clean** |

## Real Data Coverage in Local Gitignored `data/market_store/lake.db` (`370 MB`)
| Table | Market / Interval | Symbols | Rows / Symbol | Date Range (UTC) |
|---|---|---|---:|---|
| `bars` | `spot` / `1h` | `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, PAXGUSDT` | `26,136` | `2024-01-01 → 2026-12-24` |
| `bars` | `futures_um` / `1h` | `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT` | `25,560` | `2024-01-01 → 2026-11-30` |
| `bars` | `spot` / `1m, 5m, 15m` | 5 symbols | `165,834 / 33,120 / 11,040` | `2026-09-01 → 2026-12-26` |
| `bars` | `futures_um` / `1m, 5m, 15m` | 4 symbols | `131,040 / 26,208 / 8,736` | `2026-09-01 → 2026-11-30` |
| `funding` | `futures_um` / `8h` | `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT` | `3,195` | `2024-01-01 → 2026-11-30` |
| `metrics_daily` | `futures_um` / `1h` sampled (`oi_usd`, `long_short`) | `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT` | `29,582` | `2024-01-01 → 2026-12-23` |

## Strict 35-Month OOF Evaluation (`2024-01..2026-11`, `n_trials = 40`)
Promotion gate: **`n >= 300`, `Brier < 0.25`, `DSR >= 0.95`, `maker_stressed_net_bp > 0`, `>= 2` positive calendar years.**  
Fees (2026 Binance VIP 0): Futures `10.0 bp` taker / `4.0 bp` maker (`9.0 / 3.6` BNB); Spot `20.0 bp` RT.  
Stressed maker: deterministically drops top **30%** winning fills + **2.0 bp** adverse slippage on every losing fill + exact 8h `funding_bp`.

**Result: `0 / 40` cells PROMOTED.** (Every single cell scored `Brier > 0.250`.)

| Asset | H | Model | n(mk) | Brier | Taker bp | Maker bp | Stressed bp | Fund bp | DSR | Yrs+ | Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BTC | 4h | 3feat | 1617 | 0.2510 | -7.85 | -3.86 | -33.71 | -0.04 | 0.000 | 0/3 | BLOCKED |
| BTC | 4h | 8feat | 2641 | 0.2507 | -7.18 | -3.31 | -34.19 | -0.09 | 0.000 | 0/3 | BLOCKED |
| BTC | 8h | 3feat | 1862 | 0.2545 | -8.68 | -5.79 | -45.53 | -0.11 | 0.000 | 0/3 | BLOCKED |
| BTC | 8h | 8feat | 1374 | 0.2515 | -10.18 | -5.21 | -48.62 | -0.36 | 0.000 | 0/3 | BLOCKED |
| BTC | 12h | 3feat | 925 | 0.2531 | -10.43 | -5.93 | -56.94 | +0.05 | 0.001 | 0/3 | BLOCKED |
| BTC | 12h | 8feat | 996 | 0.2518 | -1.30 | +4.26 | -49.63 | +0.01 | 0.069 | 0/3 | BLOCKED |
| BTC | 24h | 3feat | 501 | 0.2588 | -20.47 | -16.66 | -84.26 | +0.20 | 0.000 | 0/3 | BLOCKED |
| BTC | 24h | 8feat | 559 | 0.2571 | -7.01 | -4.03 | -74.45 | +0.02 | 0.005 | 0/3 | BLOCKED |
| BTC | 48h | 3feat | 375 | 0.2637 | -19.26 | -10.13 | -103.17 | +0.52 | 0.003 | 0/3 | BLOCKED |
| BTC | 48h | 8feat | 388 | 0.2605 | -27.56 | -27.45 | -120.85 | -1.02 | 0.000 | 0/3 | BLOCKED |
| ETH | 4h | 3feat | 1412 | 0.2518 | -18.37 | -14.22 | -54.18 | +0.23 | 0.000 | 0/3 | BLOCKED |
| ETH | 4h | 8feat | 1604 | 0.2506 | -15.23 | -10.73 | -53.78 | +0.05 | 0.000 | 0/3 | BLOCKED |
| ETH | 8h | 3feat | 1292 | 0.2508 | -16.57 | -12.31 | -68.08 | -0.28 | 0.000 | 0/3 | BLOCKED |
| ETH | 8h | 8feat | 1638 | 0.2508 | -16.48 | -13.55 | -71.23 | -0.20 | 0.000 | 0/3 | BLOCKED |
| ETH | 12h | 3feat | 998 | 0.2545 | -30.79 | -28.31 | -90.17 | +0.38 | 0.000 | 0/3 | BLOCKED |
| ETH | 12h | 8feat | 834 | 0.2512 | -27.13 | -24.41 | -94.28 | +0.09 | 0.000 | 0/3 | BLOCKED |
| ETH | 24h | 3feat | 661 | 0.2518 | -8.38 | -3.33 | -105.23 | -0.68 | 0.008 | 0/3 | BLOCKED |
| ETH | 24h | 8feat | 698 | 0.2528 | -21.43 | -17.01 | -113.24 | -0.21 | 0.000 | 0/3 | BLOCKED |
| ETH | 48h | 3feat | 352 | 0.2619 | -49.77 | -46.16 | -174.24 | +0.04 | 0.000 | 0/3 | BLOCKED |
| ETH | 48h | 8feat | 401 | 0.2574 | -38.51 | -44.09 | -171.72 | -0.33 | 0.000 | 0/3 | BLOCKED |
| BNB | 4h | 3feat | 2071 | 0.2510 | -8.10 | -6.29 | -40.26 | -0.03 | 0.000 | 0/3 | BLOCKED |
| BNB | 4h | 8feat | 1864 | 0.2504 | -9.06 | -6.53 | -41.78 | -0.04 | 0.000 | 0/3 | BLOCKED |
| BNB | 8h | 3feat | 1919 | 0.2513 | -8.84 | -5.17 | -48.03 | -0.08 | 0.000 | 0/3 | BLOCKED |
| BNB | 8h | 8feat | 1703 | 0.2519 | -7.08 | -3.37 | -48.18 | -0.05 | 0.001 | 0/3 | BLOCKED |
| BNB | 12h | 3feat | 1213 | 0.2520 | -11.88 | -11.54 | -63.08 | -0.15 | 0.000 | 0/3 | BLOCKED |
| BNB | 12h | 8feat | 1124 | 0.2520 | -12.60 | -9.18 | -60.11 | -0.21 | 0.000 | 0/3 | BLOCKED |
| BNB | 24h | 3feat | 681 | 0.2531 | -16.90 | -10.73 | -81.07 | -0.47 | 0.001 | 0/3 | BLOCKED |
| BNB | 24h | 8feat | 714 | 0.2538 | -14.03 | -11.16 | -80.38 | -0.48 | 0.001 | 0/3 | BLOCKED |
| BNB | 48h | 3feat | 360 | 0.2514 | -17.47 | -13.05 | -115.69 | -0.66 | 0.003 | 0/3 | BLOCKED |
| BNB | 48h | 8feat | 378 | 0.2519 | -28.19 | -28.84 | -124.08 | -1.13 | 0.000 | 0/3 | BLOCKED |
| SOL | 4h | 3feat | 595 | 0.2504 | -21.87 | -20.06 | -66.66 | +0.11 | 0.000 | 0/3 | BLOCKED |
| SOL | 4h | 8feat | 2082 | 0.2504 | -9.43 | -6.29 | -56.86 | +0.05 | 0.000 | 0/3 | BLOCKED |
| SOL | 8h | 3feat | 1478 | 0.2525 | -9.85 | -7.01 | -68.26 | +0.33 | 0.000 | 0/3 | BLOCKED |
| SOL | 8h | 8feat | 774 | 0.2506 | -3.31 | +0.62 | -68.91 | +0.35 | 0.017 | 0/3 | BLOCKED |
| SOL | 12h | 3feat | 944 | 0.2514 | -14.49 | -11.52 | -92.30 | +0.39 | 0.000 | 0/3 | BLOCKED |
| SOL | 12h | 8feat | 1102 | 0.2510 | -15.36 | -11.21 | -92.87 | +0.09 | 0.000 | 0/3 | BLOCKED |
| SOL | 24h | 3feat | 583 | 0.2552 | -13.72 | -11.52 | -117.89 | +0.71 | 0.002 | 0/3 | BLOCKED |
| SOL | 24h | 8feat | 637 | 0.2525 | +7.91 | +13.73 | -99.89 | +0.34 | 0.095 | 0/3 | BLOCKED |
| SOL | 48h | 3feat | 402 | 0.2555 | -18.33 | -16.95 | -183.73 | +0.66 | 0.003 | 0/3 | BLOCKED |
| SOL | 48h | 8feat | 389 | 0.2576 | +2.20 | +10.46 | -135.66 | +0.52 | 0.037 | 0/3 | BLOCKED |

**PAXG Spot-Only Benchmark (`20.0 bp` RT, excluded from crypto futures trials):**
- `24h`: `n=463`, `Brier=0.25207`, `taker=-23.97 bp`, `maker=-28.11 bp`, `stressed=-56.60 bp`, `DSR=0.000` -> `BLOCKED`
- `48h`: `n=286`, `Brier=0.25254`, `taker=-14.80 bp`, `maker=-18.05 bp`, `stressed=-60.30 bp`, `DSR=0.010` -> `BLOCKED`

## Key Lesson & Recommended Next Pivot
- The earlier 91-day sample (`2026-09..2026-11`) showed apparent positive EV on `ETH 24h` (`+70.7 bp`) and `SOL 12h` (`+45.7 bp`). Extending to **35 full months (`2024-01..2026-11`)** with exact 8h funding and OI/LS overlap **completely erased** both (`ETH 24h: -17.01 bp`, `SOL 12h: -11.21 bp`, `0/40` promoted).
- **Live auto-trade remains DISABLED.**
- **Recommended next research pivot:**
  1. **Delta-neutral continuous perp funding-carry** (low turnover: 1 entry + 1 exit, harvests real positive funding spreads across `BTC/ETH/BNB/SOL` without directional coin-flip noise).
  2. **Multi-day / weekly cross-sectional trend or Donchian breakout** (`7–30 day` hold periods where gross trend capture dwarfs `10–20 bp` fees).

## Autonomous Design Decisions Recorded
- Replaced `static/vendor/lightweight-charts.standalone.production.js` (160 KB) with a clean HTML5 `<canvas>` chart in `static/app.js` to stay well under the `<3 MB` / `<300K token` target.
- Kept local gitignored `data/market_store/lake.db` untouched and expanded it idempotently to 35 months (`2024-01..2026-11`).
- Inlined `venue_rt()` + 2026 Binance VIP 0 fees directly into `app/cost_gate.py` so `backtest/` could be deleted cleanly.
- Dropped `app/alpha_lab.py` tail functions (`_micro_row`, `build_matrix`, `evaluate_deep`, `evaluate_cascade`) that imported deleted `micro_alpha` / `ensemble` / `events`.
- Implemented `apply_maker_stress()` deterministically (dropping top 30% winning fills + 2.0 bp extra slippage on all losing fills) for reproducible stress testing.
