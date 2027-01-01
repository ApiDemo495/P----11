# Forward-Only Paper Scorecard (`2026-12-30+` — Sole Untouched OOS)

> **Rule:** Every backtest window through `2026-12-29` has already been inspected across prior research iterations. From **`2026-12-30`** onward, **only** sealed forward-paper fills recorded in `data/paper_book.db` and logged below count as untouched out-of-sample (OOS) evidence.

## Active Sleeves & Honest Status Badges
| Sleeve | Market / Venue Profile | Fee & Slip Model | Status Badge | Sample / DSR Caveat |
|---|---|---|---|---|
| `BO_stp_d20_s2.0_k0.18_LS` | `futures_um` (`binance_usdm`) | `12.0 bp` RT taker+slip + 8h funding | `LIVE PAPER (SELECTIVE TRIGGER)` | `n_trials = 52`; IS `DSR = 0.405`; 2026 OOS reused |
| `TSMOM_B9_TOP4_1X` | `futures_um` (`binance_usdm`) | `12.0 bp` RT taker+slip + 8h funding | `LIVE PAPER (HIGH-MDD TREND)` | 9-coin **2026-survivor basket**; **HIGH MDD `-49.0%` to `-67.5%`** (not low-risk) |
| `PAXG_tsmom_30_60_LO` | `spot` (`spot_generic`, long-only) | `22.0 bp` RT (`20 bp` fee + `1 bp`/side slip), no funding | **`EXPERIMENTAL (PAPER-ONLY)`** | `n_trials = 7`; OOS `n = 21`, `DSR = 0.523`; 6Y `$16.98` vs B&H `$20.76` |
| `C7_Donch20d_OF24z1.5_KER30` | `futures_um` (research candidate, **not live default**) | `12–14 bp` RT (`_venue_fee_bps`) + 8h funding | `CANDIDATE (FORWARD-TEST)` | `n_trials_total = 56`; 6Y `1:1`: `57.9%` (`n=457`, PF `1.30`, MDD `-17.4%`, DSR `0.538`); `2:1`: `42.8%` (`n=408`, PF `1.44`, MDD `-15.1%`, DSR `0.769`); 2025–26 reused |
| `C7_9c_2to1_SCAlign` | `futures_um` + DefiLlama stablecoin Δ30d (`lag=1d`) | `12–14 bp` RT (`_venue_fee_bps`) + 8h funding | `CANDIDATE (FORWARD-TEST)` | `n_trials_total = 72` (`cash+unreal` concurrent `1.0x`, `max_open=4`, `ATR24`); 6Y `n=186`, WR `49.5%`, **PF `1.97`**, Sh `1.42`, MDD `-12.4%`, DSR `0.857`, `6/6` green yrs |
| `C7_15c_2to1_SCDXY` | `futures_um` (15 coins incl. 6 untouched) + SC + FRED DXY (`lag=2d`) | `12–14 bp` RT (`_venue_fee_bps`) + 8h funding | `CANDIDATE (FORWARD-TEST)` | `n_trials_total = 72`; 6Y `n=244`, WR `46.7%`, PF `1.61`, OOS `25–26 +37.6%`, Sh `1.20` (`OOS 1.29`), MDD `-14.7%`, DSR `0.700`, `6/6` green yrs |
| **`SHIELD_75Carry_25C7r10`** | `spot`+`futures_um` (75% DN carry + 25% `C7_SC @ 1%`) | `32 bp` pair taker + `12–14 bp` `C7` + 8h funding | **`CANDIDATE (FORWARD-TEST · LOW-MDD)`** | `n_trials_total = 82`; 6Y `$10→$14.98`, OOS `+5.6%`, **MDD `-2.40%`**, Sh `2.71` (`OOS 1.27`), `6/6` green yrs (carry compressed `+0.3%` in 25–26 chop) |

## Realistic Capital Feasibility Table (Binance USD-M + Spot Filters)
| Equity (`USDT`) | 4-Slot Budget | Mode | Constraint Notes |
|---:|---:|---|---|
| **`$10`** | `$2.50` | `PAPER_ONLY` (perps) | `BTC` min `0.001 BTC` (~`$50–$98`), `ETH/BNB/SOL` min `$20`; `PAXG` spot min `$5`. Never round up past risk limits. |
| **`$100`** | `$25.00` | `LIMITED_LIVE` | `ETH/BNB/SOL` feasible for 1–2 concentrated slots; `BTC` requires `50–100%` of equity at `1x`. |
| **`$250`** | `$62.50` | `PARTIAL_BASKET_LIVE` | All 4 core assets fit at `1x` with tight `0.001` step rounding on `BTC`. |
| **`$500+`** | `$125.00+` | `FULL_BASKET_LIVE` | Recommended minimum for clean 4-slot vol-targeted sizing with minimal rounding drag. |

## Calibration & Probability Honesty Rule
- **Wilson lower confidence bounds** (`cell_certainty`, `apply_lcb`) are strictly conservative *lower bounds* for gating/display — they are **never** scored as point probabilities `p_cal` in Brier scoring.
- Brier scoring uses point estimates only (`p_target_raw`, `p_target_cal`, observed hit rate `h`).

## Forward Paper Log (`2026-12-30+` — Append Real Settled Trades Only)
| Close UTC | Sleeve | Asset | Venue Profile | Side | Entry | Exit | Qty | Net PnL (bps) | Funding (bps) | Net Equity (`$`) | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| *— pending first forward trade on/after `2026-12-30` —* | | | | | | | | | | `$10.00` | Baseline start |
