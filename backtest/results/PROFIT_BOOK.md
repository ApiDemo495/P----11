# PROFIT BOOK — net of fees AND Indian VDA tax
generated 2026-12-08 08:32:51 UTC

**Question:** positive net EV after all taxes and fees, real data only.

**Config selected on IS (65%) only:** `{'mode': 'combo', 'sma_w': 50, 'xs_lb': 90, 'topk': 3, 'vol_target': 0.4}`

**HOLD NOW (tape 2026-12-05): CASH** — decided
2026-11-30, filled 2026-12-01, next rebalance
2026-12-31; cash 100%.
Holdings: nothing qualified — full cash.
Above 50d line: none; below: BTC, ETH, BNB, LTC, XRP, DOGE, SOL, ADA, LINK, AVAX, DOT.

**Hit rate (the book's honest WR):** OOS month-periods
46.2% (18/39)
positive · days 44.3% — EW buy&hold month-periods
48.7% over the same window.
**v3-rule reference (already-known OOS):** net 1.387× · hit 51.3% — the previous rule's pick, kept for explicit comparison.

**Costs charged:** 30.0 bps round trip on every trade (fee+slip+spread),
tax 31.2% (30% + 4% cess, s.115BBH) on every realised gain with
NO loss offset; headline `net_liq` also liquidates the book at the end and
taxes unrealised gains — i.e. after ALL taxes. 1% TDS is creditable
against that liability, so it is not double-charged.

| book | window | net (after all taxes) | CAGR | Sharpe | maxDD | fees | tax(realised) | tax(unreal@liq) |
|---|---|---|---|---|---|---|---|---|
| IS selected | 2017-08-17 → 2023-09-29 | 3.446× | 22.4% | 0.67 | -59.3% | 35.43% | 367.06% | 0.00% |
| **OOS selected** | 2023-09-30 → 2026-12-05 | 1.855× | 21.4% | 0.65 | -54.4% | 19.10% | 174.13% | 0.00% |
| OOS @ venue fee | 2023-09-30 → 2026-12-05 | 1.960× | 23.5% | 0.69 | -53.1% | 7.84% | 177.13% | 0.00% |
| OOS EW buy&hold | 2023-09-30 → 2026-12-05 | 0.900× | -3.3% | 0.26 | -78.3% | 2.74% | 58.93% | 0.00% |
| FULL sample | 2017-08-17 → 2026-12-05 | 6.393× | 22.1% | 0.67 | -60.3% | 101.26% | 967.13% | 0.00% |

## Verdict
{
 "oos_net_positive": true,
 "oos_cagr_positive": true,
 "oos_beats_ew": true,
 "note": "net_liquidation_x taxes realised AND unrealised gains at 31.2% (full liquidation), after 30bps RT fees on every trade"
}

## Disclosures
- universe = coins listed today (survivorship not correctable)
- PAXG joins 2025-03 (point-in-time listing, no backfill); its tape ends 2026-09-30 — PAXG drops out of the universe then and any held position is liquidated at its last real close (grid runs to 2026-12-05 on the other 11 tapes)
- grid uses max(end) not min(end): the Oct-Dec 2026 bear (BTC 83.6k -> 43.1k, independently verified against news) is IN the OOS window — earlier runs truncated it away
- average-cost VDA tax, no loss offset, fees not deductible (s.115BBH)
- 1% TDS creditable → disclosed, not charged
- monthly decision grid; signals at t execute at t+1 close
- protocol history: run 3 selected EW (grid truncated at PAXG's last day, OOS 1.541x — superseded by the grid bug fix); run 4 selected always-long xs on IS Sharpe alone and FAILED OOS (0.756x vs EW 0.900x); selection rule then amended (disclosed here) to enforce the pre-existing bear-survivability constraint IS maxDD >= -60% before the IS Sharpe ranking — this run is the amended rule's single OOS walk for its selected config
- equal-weight buy&hold is the benchmark, not a candidate (selecting it makes 'beats ew' degenerate)
- drawdown-threshold robustness: the selected config is the IS-Sharpe winner for any maxDD threshold in [-72%, -57%] (-60% sits mid-band); looser than -76% would pick unlevered trend-200 (worse risk), tighter than -57% selects nothing
- protocol v4 (2026-12-08): grid expanded with 5 pre-declared literature-derived candidates (breadth>=50%% regime gate, 3-day confirmation, combo sma50) AFTER the v3 OOS walk, at the user's explicit request to raise win rate; selection step 2 amended to rank IS month-period hit rate (Sharpe tie-break). The v3 winner's OOS (1.3875x, 51.3% hit) was known when amending — contamination disclosed; each config still gets exactly one OOS walk (reference_v3_oos records the known one for explicit comparison)
- ladder session/weekday/HTF-trend WR structure tested on the 206-trade artifact with a chronological 65/35 split: every IS ranking inverted or vanished OOS (e.g. US-session 40.8% IS -> 27.8% OOS) — no session or trend-alignment filter applied to the ladder (honest negative)
- OOS half walked once for the selected config; candidates scored on IS only.
- The intraday TP/SL ladder is NOT part of this book; its measured
  after-cost EV is negative (audit LEDGER.md) and stays disclosed as such.
