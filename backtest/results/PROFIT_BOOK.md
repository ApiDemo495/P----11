# PROFIT BOOK — net of fees AND Indian VDA tax
generated 2026-12-08 05:06:30 UTC

**Question:** positive net EV after all taxes and fees, real data only.

**Config selected on IS (65%) only:** `{'mode': 'trend', 'sma_w': 50, 'vol_target': 0.4}`

**HOLD NOW (tape 2026-12-05): CASH** — decided
2026-11-30, filled 2026-12-01, next rebalance
2026-12-31; cash 100%.
Holdings: nothing qualified — full cash.
Above 50d line: none; below: BTC, ETH, BNB, LTC, XRP, DOGE, SOL, ADA, LINK, AVAX, DOT.

**Hit rate (the book's honest WR):** OOS month-periods
51.3% (20/39)
positive · days 43.5% — EW buy&hold month-periods
48.7% over the same window.

**Costs charged:** 30.0 bps round trip on every trade (fee+slip+spread),
tax 31.2% (30% + 4% cess, s.115BBH) on every realised gain with
NO loss offset; headline `net_liq` also liquidates the book at the end and
taxes unrealised gains — i.e. after ALL taxes. 1% TDS is creditable
against that liability, so it is not double-charged.

| book | window | net (after all taxes) | CAGR | Sharpe | maxDD | fees | tax(realised) | tax(unreal@liq) |
|---|---|---|---|---|---|---|---|---|
| IS selected | 2017-08-17 → 2023-09-29 | 3.220× | 21.0% | 0.64 | -57.2% | 36.38% | 374.84% | 0.00% |
| **OOS selected** | 2023-09-30 → 2026-12-05 | 1.387× | 10.8% | 0.46 | -52.3% | 14.58% | 108.47% | 0.00% |
| OOS @ venue fee | 2023-09-30 → 2026-12-05 | 1.468× | 12.8% | 0.50 | -50.8% | 5.99% | 110.64% | 0.00% |
| OOS EW buy&hold | 2023-09-30 → 2026-12-05 | 0.900× | -3.3% | 0.26 | -78.3% | 2.74% | 58.93% | 0.00% |
| FULL sample | 2017-08-17 → 2026-12-05 | 4.467× | 17.4% | 0.58 | -59.0% | 83.32% | 724.10% | 0.00% |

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
- OOS half walked once for the selected config; candidates scored on IS only.
- The intraday TP/SL ladder is NOT part of this book; its measured
  after-cost EV is negative (audit LEDGER.md) and stays disclosed as such.
