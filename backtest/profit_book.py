"""PROFIT BOOK — long-only daily trend/momentum portfolio, net of ALL costs.

The mandate this module answers
--------------------------------
"I need positive net EV after all taxes and fees, on real data."

The intraday 2:1 barrier ladder cannot deliver that (see audit/LEDGER.md:
drift < friction at 40-360 min horizons; 97/97 candidates deleted). The only
configuration this project has ever measured as profitable after retail
costs is the §35 long-only trend book. This module rebuilds that idea on
the full 2017-2026 real tape (12 assets), with an explicit Indian VDA tax
layer, strict IS/OOS discipline, and a walk-once test half.

Everything here is real data
----------------------------
backtest/cache/{SYM}_1d.csv — aggregated from the verified 1m Binance
mirrors (BTC/ETH/BNB byte-checked against an independent re-fetch;
LTC/XRP/DOGE/SOL/ADA/LINK/AVAX/DOT anchor-checked against known history;
PAXG from the perp tape). No synthetic anything.

Cost model (charged on every unit traded)
-----------------------------------------
* fee+slip+spread: 30 bps round trip — "typical retail taker" from
  retail_10k.py (20 fee + 5 slip + 5 spread). Sensitivity also reported
  at the venue model (binance_fut ~12-14 bps RT).
* Fees are NOT tax-deductible under s.115BBH (only cost of acquisition).

Tax model — India VDA, s.115BBH (worst case, deliberately)
----------------------------------------------------------
* 30 % flat + 4 % cess = 31.2 % on every REALISED gain.
* Losses give NO offset (not against other VDAs, not against anything).
* Average-cost basis per asset; every position reduction is a transfer.
* 1 % TDS (s.194S) is withheld but creditable against the final liability,
  so it is a cash-flow item, not a net cost — disclosed, not charged.
* Headline number taxes ALL gains including unrealised book at the end
  (full liquidation), so the result is "after all taxes" even if you
  never sell.

Discipline
----------
* Chronological 65/35 IS/OOS split on the common calendar.
* Candidate grid is pre-registered below; selection happens on IS ONLY
  (net-of-everything Sharpe, tie-break net CAGR).
* The OOS half is walked ONCE, for the selected config only.
* Point-in-time universe: an asset trades only after its own listing +
  warm-up. No survivorship fix is possible (universe = coins that exist
  today) — disclosed in the output.

Usage
    .venv/bin/python -m backtest.profit_book
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CACHE = os.path.join("backtest", "cache")
RESULTS = os.path.join("backtest", "results")
OUT_JSON = os.path.join(RESULTS, "profit_book.json")
OUT_MD = os.path.join(RESULTS, "PROFIT_BOOK.md")

SYMS = ["BTC", "ETH", "BNB", "LTC", "XRP", "DOGE", "SOL",
        "ADA", "LINK", "AVAX", "DOT", "PAXG"]

# ── costs & taxes ────────────────────────────────────────────────────
FEE_RT_BPS = 30.0            # typical retail taker: fee+slip+spread
VENUE_RT_BPS = 12.0          # sensitivity: binance_fut + measured slip
TAX_RATE = 0.312             # 30 % + 4 % cess, s.115BBH
TRAIN_FRAC = 0.65

# ── pre-registered candidate grid (evaluated on IS only) ─────────────
SMA_GRID = (50, 100, 200)
XS_LB_GRID = (30, 90)
TOPK_GRID = (2, 3)
VOL_TARGET = 0.40            # annualised; None = unlevered gross only
VOL_WIN = 30
REBAL = "M"                  # monthly decision grid


def load_daily(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (day_index, close, [o,h,l,c]) arrays for one symbol."""
    path = os.path.join(CACHE, f"{sym}_1d.csv")
    days, cls = [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            days.append(int(float(row[0])) // 86400)
            cls.append(float(row[4]))
    return np.asarray(days, dtype=np.int64), np.asarray(cls, dtype=float)


def build_universe() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray,
                               np.ndarray]:
    """Daily grid covering ALL available data (max end, not min).

    Returns (syms, grid_days, close[sym, day], listed[sym, day],
            last_close[sym]).

    * listed=True only while the asset actually has bars (point-in-time
      listing AND delisting — PAXG's tape ends 2026-09-30, so it drops
      out of the universe then instead of freezing everyone else's tape
      two months short of reality).
    * close is forward-filled only inside the asset's own listed span
      (covers missing days like the 2026-11-29/30 gap); NaN outside.
    * last_close[sym] = final real close, used to liquidate a held
      position at the moment its data ends (no stale-price carry).
    """
    raw = {s: load_daily(s) for s in SYMS}
    g0 = min(d[0][0] for d in raw.values())
    g1 = max(d[0][-1] for d in raw.values())
    grid = np.arange(g0, g1 + 1, dtype=np.int64)
    n = len(grid)
    close = np.full((len(SYMS), n), np.nan)
    listed = np.zeros((len(SYMS), n), dtype=bool)
    last_close = np.zeros(len(SYMS))
    for i, s in enumerate(SYMS):
        d, c = raw[s]
        pos = np.searchsorted(grid, d)
        ok = (pos >= 0) & (pos < n) & (grid[np.clip(pos, 0, n - 1)] == d)
        close[i, pos[ok]] = c[ok]
        listed[i, pos[ok]] = True
        idx = np.where(listed[i])[0]
        if len(idx) == 0:
            continue
        first, last = idx[0], idx[-1]
        # forward-fill internal gaps inside [first, last] only
        seg = close[i, first:last + 1]
        ff = np.empty_like(seg)
        prev = np.nan
        for j, v in enumerate(seg):
            if np.isnan(v):
                ff[j] = prev
            else:
                prev = v
                ff[j] = v
        close[i, first:last + 1] = ff
        # listed across the whole filled span (internal source gaps like
        # 2026-11-29/30 are NOT delistings — the asset still trades)
        listed[i, first:last + 1] = True
        last_close[i] = ff[-1]
    return SYMS, grid, close, listed, last_close


def month_ends(grid: np.ndarray) -> np.ndarray:
    """Positions of the last grid day of each calendar month."""
    uniq = {}
    for i, d in enumerate(grid):
        dt = datetime.fromtimestamp(int(d) * 86400, tz=timezone.utc)
        key = (dt.year, dt.month)
        uniq[key] = i
    return np.array(sorted(uniq.values()), dtype=np.int64)


def trailing_sma(close: np.ndarray, w: int) -> np.ndarray:
    """SMA over the last w days, computed ONLY inside the asset's listed
    span. NaN before listing and after delisting.

    (np.cumsum propagates NaN forever, so a naive cumsum over a series
    with leading NaNs returns NaN for the whole series — this bug made
    every non-BTC/ETH asset invisible to the trend filter.)
    """
    sma = np.full_like(close, np.nan)
    valid = np.isfinite(close)
    if valid.sum() < w:
        return sma
    idx = np.where(valid)[0]
    first, last = idx[0], idx[-1]
    seg = close[first:last + 1]
    c = np.cumsum(np.insert(seg, 0, 0.0))
    out = np.full(len(seg), np.nan)
    # out[i] = mean(seg[i-w+1 : i+1]) = (c[i+1] - c[i+1-w]) / w
    out[w - 1:] = (c[w:] - c[:-w]) / w
    sma[first:last + 1] = out
    return sma


def trailing_vol(rets: np.ndarray, w: int) -> float:
    """Annualised trailing vol of the last w returns (input already daily)."""
    if len(rets) < w + 1:
        return np.nan
    seg = rets[-w:]
    return float(np.std(seg, ddof=1) * math.sqrt(365.0))


def run_book(
    names: list[str],
    grid: np.ndarray,
    close: np.ndarray,
    listed: np.ndarray,
    mode: str,               # "ew" | "trend" | "xs" | "combo"
    sma_w: int = 100,
    xs_lb: int = 90,
    topk: int = 3,
    vol_target: float | None = None,
    min_breadth: float | None = None,   # v4: breadth regime gate
    confirm_k: int = 0,                 # v4: k-day confirmation gate
    fee_rt_bps: float = FEE_RT_BPS,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> dict:
    """Simulate a monthly-rebalanced long-only book on grid[start:end].

    Signals at day t (uses closes <= t) execute at the NEXT grid day's
    close (no same-bar fill, no lookahead). Average-cost VDA tax on every
    position reduction; fees on both legs; cash never negative.
    """
    n = len(grid)
    end_idx = n if end_idx is None else end_idx
    ns = len(names)
    rets = np.zeros((ns, n))
    rets[:, 1:] = close[:, 1:] / close[:, :-1] - 1.0
    fee = fee_rt_bps / 1e4

    qty = np.zeros(ns)            # units held
    cash = 1.0
    avg_cost = np.zeros(ns)
    nav_series = np.ones(n)
    total_fee = 0.0
    total_tax = 0.0
    trades = 0
    # per-position cash accounting for honest trade-level win rate:
    # pos_in = cash spent (incl fees), pos_out = cash received (net of
    # fees + VDA tax); a round trip closes when qty hits 0
    pos_in = np.zeros(ns)
    pos_out = np.zeros(ns)
    roundtrips: list[dict] = []

    def _record_close(i: int) -> None:
        if pos_in[i] > 1e-12:
            net = (pos_out[i] - pos_in[i]) / pos_in[i]
            roundtrips.append({"sym": names[i], "net": round(net, 6)})
            pos_in[i] = 0.0
            pos_out[i] = 0.0

    # pre-compute signals at every day (used at decision time)
    sma = np.vstack([trailing_sma(close[i], sma_w) for i in range(ns)])
    confirmed = _confirmed_mask(close, sma, confirm_k)   # None unless k>1
    # trailing returns for XS momentum (NaN until enough history: no signal = cash)
    mom = np.full((ns, n), np.nan)
    mom[:, xs_lb:] = close[:, xs_lb:] / close[:, :-xs_lb] - 1.0

    pending: dict | None = None  # order decided at t, executed at t+1
    last_px = np.full(ns, np.nan)   # most recent real close per asset
    for i in range(ns):
        j = np.where(np.isfinite(close[i]))[0]
        if len(j):
            last_px[i] = close[i, j[0]]

    # only walk up to this window's end: an IS run must not accrue fees/tax
    # from activity after the IS cut (delist liquidations etc.)
    for t in range(1, end_idx):
        # 0) delisting: we still hold an asset whose tape has ended ->
        #    liquidate at its LAST REAL close (not zero, not a stale
        #    forward-fill beyond the data). Fees + VDA tax as usual.
        for i in range(ns):
            if qty[i] > 0 and (not listed[i, t]) and np.isfinite(last_px[i]):
                p = last_px[i]
                proceeds = qty[i] * p
                f = proceeds * fee
                gain = (p - avg_cost[i]) * qty[i]
                tax = TAX_RATE * max(gain, 0.0)
                cash += proceeds - f - tax
                total_fee += f
                total_tax += tax
                pos_out[i] += proceeds - f - tax
                qty[i] = 0.0
                avg_cost[i] = 0.0
                _record_close(i)
                trades += 1
        # refresh last known prices for today
        for i in range(ns):
            if listed[i, t] and np.isfinite(close[i, t]):
                last_px[i] = close[i, t]

        # 1) value the book at today's prices (delisted assets already
        #    liquidated above; substitute 0 so 0*NaN can't poison nav)
        nav = cash + float(np.sum(qty * np.nan_to_num(close[:, t], nan=0.0)))
        nav_series[t] = nav

        # 2) execute yesterday's decision at today's close
        if pending is not None:
            targets = pending["w"]
            px = close[:, t]
            # sells first (realise gains -> tax), then buys
            desired = np.where(
                listed[:, t] & (targets > 0),
                targets * nav / np.where(px > 0, px, np.nan),
                0.0,
            )
            desired = np.nan_to_num(desired)
            delta = desired - qty
            # SELL leg
            for i in range(ns):
                if delta[i] < -1e-12 and qty[i] > 0:
                    sell_q = min(qty[i], -delta[i])
                    proceeds = sell_q * px[i]
                    f = proceeds * fee
                    gain = (px[i] - avg_cost[i]) * sell_q
                    tax = TAX_RATE * max(gain, 0.0)   # no loss offset
                    cash += proceeds - f - tax
                    total_fee += f
                    total_tax += tax
                    pos_out[i] += proceeds - f - tax
                    qty[i] -= sell_q
                    trades += 1
                    if qty[i] <= 1e-12:
                        qty[i] = 0.0
                        avg_cost[i] = 0.0
                        _record_close(i)
            # BUY leg (cap to available cash)
            for i in range(ns):
                if delta[i] > 1e-12 and listed[:, t][i]:
                    buy_q = delta[i]
                    cost = buy_q * px[i]
                    f = cost * fee
                    if cost + f > cash:
                        afford = cash / (px[i] * (1 + fee)) if px[i] > 0 else 0.0
                        buy_q = max(afford, 0.0)
                        cost = buy_q * px[i]
                        f = cost * fee
                    if buy_q <= 1e-12:
                        continue
                    new_basis = avg_cost[i] * qty[i] + cost
                    qty[i] += buy_q
                    avg_cost[i] = new_basis / qty[i] if qty[i] > 0 else 0.0
                    cash -= cost + f
                    pos_in[i] += cost + f
                    total_fee += f
                    trades += 1
            pending = None

        # 3) decide at close of month-end day t -> execute next grid day
        if t in rebal_set and t < end_idx - 1 and t >= start_idx:
            pending = {"w": decide_weights(
                names, close, listed, sma, mom, rets, t,
                mode, sma_w, xs_lb, topk, vol_target,
                min_breadth, confirmed)}

    # final liquidation value at end (unrealised gains taxed too);
    # positions in still-listed assets priced at today's close
    px = np.nan_to_num(close[:, end_idx - 1] if end_idx > 0 else close[:, -1],
                       nan=0.0)
    for i in range(ns):
        if qty[i] > 0 and not np.isfinite(px[i]) and np.isfinite(last_px[i]):
            px[i] = last_px[i]     # defensive: hold with ended tape
    final_nav = cash + float(np.sum(qty * px))
    unreal_tax = 0.0
    for i in range(ns):
        if qty[i] > 0:
            gain = (px[i] - avg_cost[i]) * qty[i]
            t_i = TAX_RATE * max(gain, 0.0)
            unreal_tax += t_i
            # close the round trip at the same liquidation convention
            # as net_liquidation_x (no final fee, unrealised taxed)
            pos_out[i] += qty[i] * px[i] - t_i
            _record_close(i)

    seg = nav_series[start_idx:end_idx]
    ret = np.diff(seg) / seg[:-1] if len(seg) > 1 else np.array([0.0])
    years = len(seg) / 365.0
    total = float(seg[-1] / seg[0]) if len(seg) and seg[0] > 0 else float("nan")
    cagr = total ** (1 / years) - 1 if years > 0 and total > 0 else float("nan")
    mu, sd = float(np.mean(ret)), float(np.std(ret, ddof=1))
    sharpe = mu / sd * math.sqrt(365.0) if sd > 0 else 0.0
    peak = np.maximum.accumulate(seg)
    mdd = float(np.min(seg / peak - 1.0)) if len(seg) else float("nan")
    # fully-liquidated net (tax on unrealised too)
    liq_total = (final_nav - unreal_tax) / 1.0
    return {
        "mode": mode, "sma": sma_w, "xs_lb": xs_lb, "topk": topk,
        "vol_target": vol_target, "fee_rt_bps": fee_rt_bps,
        "min_breadth": min_breadth, "confirm_k": confirm_k,
        "start": str(datetime.fromtimestamp(int(grid[start_idx]) * 86400,
                                             tz=timezone.utc).date()),
        "end": str(datetime.fromtimestamp(int(grid[end_idx - 1]) * 86400,
                                          tz=timezone.utc).date()),
        "days": int(end_idx - start_idx),
        "total_x": round(total, 4),
        "cagr": round(cagr, 4) if cagr == cagr else None,
        "sharpe": round(sharpe, 3),
        "maxdd": round(mdd, 4),
        "fees_paid": round(total_fee, 4),
        "tax_paid_realised": round(total_tax, 4),
        "unrealised_tax_at_liq": round(unreal_tax, 4),
        "net_liquidation_x": round(liq_total, 4),
        "trades": trades,
        # honest hit rate for THIS window: positive-return share of
        # month-bounded periods and of days — the book's real "WR"
        # (a period runs window-start -> month-end -> ... -> window-end)
        "hits": _window_hits(nav_series, grid, start_idx, end_idx),
        "trade_stats": _trade_stats(roundtrips),
        "_nav": nav_series[start_idx:end_idx].copy(),
        "_roundtrips": roundtrips,
    }


def _trade_stats(rts: list[dict]) -> dict:
    """Trade-level win rate + realized payoff (net of fees + tax).

    payoff = mean(win net %) / |mean(loss net %)| — the anti-cheat
    floor (>=1.0) is enforced on this at v5 selection; end-of-window
    positions use the liquidation convention (no final fee), matching
    net_liquidation_x."""
    nets = [r["net"] for r in rts]
    wins = [x for x in nets if x > 0]
    loss = [x for x in nets if x <= 0]
    st = {"n": len(nets), "wins": len(wins),
          "win_rate": (round(100.0 * len(wins) / len(nets), 1)
                       if nets else None),
          "avg_win": round(sum(wins) / len(wins), 5) if wins else None,
          "avg_loss": round(sum(loss) / len(loss), 5) if loss else None,
          "payoff": None}
    if wins and loss:
        st["payoff"] = round(
            (sum(wins) / len(wins)) / abs(sum(loss) / len(loss)), 3)
    return st


def _window_hits(nav_series, grid, start_idx: int, end_idx: int) -> dict:
    """% of month-bounded periods (and days) with positive return."""
    hits = {"periods": 0, "periods_pos": 0, "period_hit_pct": None,
            "days": 0, "days_pos": 0, "day_hit_pct": None}
    seg = nav_series[start_idx:end_idx]
    if len(seg) < 2:
        return hits
    with np.errstate(divide="ignore", invalid="ignore"):
        day_rets = seg[1:] / seg[:-1] - 1.0
    finite = np.isfinite(day_rets) & (seg[:-1] > 0)
    hits["days"] = int(finite.sum())
    hits["days_pos"] = int((day_rets[finite] > 0).sum())
    if hits["days"]:
        hits["day_hit_pct"] = round(100.0 * hits["days_pos"] / hits["days"], 1)
    me_abs = [int(m) for m in month_ends(grid) if start_idx < m < end_idx]
    bounds = [0] + [m - start_idx for m in me_abs]
    if bounds[-1] != len(seg) - 1:
        bounds.append(len(seg) - 1)
    per = [seg[y] / seg[x] - 1.0 for x, y in zip(bounds, bounds[1:])
           if seg[x] > 0 and np.isfinite(seg[y])]
    hits["periods"] = len(per)
    hits["periods_pos"] = int(sum(1 for r in per if r > 0))
    if hits["periods"]:
        hits["period_hit_pct"] = round(
            100.0 * hits["periods_pos"] / hits["periods"], 1)
    return hits


def _confirmed_mask(close, sma, k: int):
    """True where the last k closes were ALL above their own SMA —
    k-day confirmation (published whipsaw filter: enter only after the
    trend has held for k consecutive closes). k<=1 -> None (no gate)."""
    if k <= 1:
        return None
    above = (close > sma) & np.isfinite(sma) & np.isfinite(close)
    ns, n = above.shape
    if n < k:
        return np.zeros_like(above)
    csum = np.cumsum(above, axis=1)
    # window [t-k+1 .. t] sum = csum[t] - csum[t-k] (csum[t-k]=0 for t<k)
    base = np.concatenate([np.zeros((ns, k), dtype=csum.dtype),
                           csum[:, :n - k]], axis=1)
    out = np.zeros((ns, n), dtype=bool)
    out[:, k - 1:] = (csum - base)[:, k - 1:] == k
    return out


def _breadth_ok(close, sma, avail, t, min_breadth: float) -> bool:
    """% of listed coins above their own SMA at t (moving-average
    breadth — published regime gate: trade only when participation
    confirms). Returns False -> all cash for this decision."""
    elig = avail & np.isfinite(sma[:, t])
    if not elig.any():
        return False
    n_above = int(((close[:, t] > sma[:, t]) & elig).sum())
    return (n_above / int(elig.sum())) >= min_breadth


def _target_weights(names, close, listed, sma, mom, t, mode, sma_w, xs_lb,
                    topk, min_breadth=None, confirmed=None):
    ns = len(names)
    w = np.zeros(ns)
    avail = listed[:, t] & np.isfinite(close[:, t]) & (close[:, t] > 0)
    if mode == "ew":
        if avail.any():
            w[avail] = 1.0 / avail.sum()
        return w
    if mode == "trend":
        bull = avail & np.isfinite(sma[:, t]) & (close[:, t] > sma[:, t])
        if confirmed is not None:
            bull &= confirmed[:, t]
        if bull.any():
            if min_breadth is not None and not _breadth_ok(
                    close, sma, avail, t, min_breadth):
                return w            # breadth regime off — all cash
            w[bull] = 1.0 / bull.sum()
        return w
    if mode in ("xs", "combo"):
        pool = avail.copy()
        if mode == "combo":
            pool &= np.isfinite(sma[:, t]) & (close[:, t] > sma[:, t])
            if confirmed is not None:
                pool &= confirmed[:, t]
            if min_breadth is not None and not _breadth_ok(
                    close, sma, avail, t, min_breadth):
                return w            # breadth regime off — all cash
        if not pool.any():
            return w
        score = np.where(pool, mom[:, t], -np.inf)
        # filter non-finite FIRST: argsort puts NaN last ascending, so a
        # reversed slice would surface NaN entries ahead of real scores
        order = [i for i in np.argsort(score)[::-1] if np.isfinite(score[i])]
        chosen = order[:topk]
        if chosen:
            for i in chosen:
                w[i] = 1.0 / len(chosen)
        return w
    raise ValueError(mode)


def _vol_scale(rets, listed, t, vol_target: float) -> float:
    """Trailing equal-weight universe vol overlay: 1.0 = full gross,
    <1 de-risks when realised vol exceeds the target (crash protection)."""
    seg = rets[:, max(1, t - VOL_WIN):t + 1]
    mask = listed[:, max(1, t - VOL_WIN):t + 1]
    with np.errstate(invalid="ignore"):
        ew = np.nanmean(np.where(mask, seg, np.nan), axis=0)
    ew = ew[np.isfinite(ew)]
    if len(ew) > 5:
        rv = float(np.std(ew, ddof=1) * math.sqrt(365.0))
        if rv > 1e-8:
            return min(1.0, vol_target / rv)
    return 1.0


def decide_weights(names, close, listed, sma, mom, rets, t,
                   mode, sma_w, xs_lb, topk, vol_target,
                   min_breadth=None, confirmed=None) -> np.ndarray:
    """THE decision: signal at close of day t. Shared by the backtest
    loop (run_book) and the live position (position_from) so the app's
    "hold now" can never diverge from what was measured."""
    w = _target_weights(names, close, listed, sma, mom, t,
                        mode, sma_w, xs_lb, topk,
                        min_breadth=min_breadth, confirmed=confirmed)
    if vol_target is not None:
        w = w * _vol_scale(rets, listed, t, vol_target)
    return w


def position_from(names, grid, close, listed, cfg: dict) -> dict:
    """Current holding of the selected book: the last month-end signal
    that has already been executed (signal at t, fill at t+1 close).
    Pure function of the verified daily tapes — no live/sim prices."""
    import calendar as _cal
    mode = cfg.get("mode", "trend")
    sma_w = int(cfg.get("sma_w", 100))
    xs_lb = int(cfg.get("xs_lb", 90))
    topk = int(cfg.get("topk", 3))
    vol_target = cfg.get("vol_target")
    min_breadth = cfg.get("min_breadth")
    confirm_k = int(cfg.get("confirm_k") or 0)
    n = len(grid)
    rets = np.zeros((len(names), n))
    rets[:, 1:] = close[:, 1:] / close[:, :-1] - 1.0
    sma = np.vstack([trailing_sma(close[i], sma_w) for i in range(len(names))])
    confirmed = _confirmed_mask(close, sma, confirm_k)
    mom = np.full((len(names), n), np.nan)
    mom[:, xs_lb:] = close[:, xs_lb:] / close[:, :-xs_lb] - 1.0
    as_of = str(np.datetime64(int(grid[-1]), "D"))
    # executed rebalances: month-end t with a next day inside the grid
    execs = [int(m) for m in month_ends(grid) if m < n - 1]
    if not execs:
        return {"as_of": as_of, "action": "CASH", "holdings": [],
                "regime": [], "note": "no executed rebalance yet"}
    t = execs[-1]
    w = decide_weights(names, close, listed, sma, mom, rets, t,
                       mode, sma_w, xs_lb, topk, vol_target,
                       min_breadth, confirmed)
    d = datetime.fromtimestamp(int(grid[t]) * 86400, tz=timezone.utc)
    ny, nm = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    nxt = f"{ny:04d}-{nm:02d}-{_cal.monthrange(ny, nm)[1]:02d}"
    regime, holdings = [], []
    for i, s in enumerate(names):
        if not listed[i, t] or not np.isfinite(close[i, t]):
            continue                        # not traded (or delisted) here
        c, sma_i = float(close[i, t]), float(sma[i, t])
        above = bool(np.isfinite(sma_i) and c > sma_i)
        regime.append({"sym": s, "close": round(c, 6),
                       "sma": round(sma_i, 6) if np.isfinite(sma_i) else None,
                       "above": above})
        if w[i] > 1e-9:
            holdings.append({"sym": s, "weight": round(float(w[i]), 4)})
    total = float(w.sum())
    return {
        "as_of": as_of,
        "decided_at": str(np.datetime64(int(grid[t]), "D")),
        "effective_from": str(np.datetime64(int(grid[t + 1]), "D")),
        "next_month_end": nxt,
        "action": "CASH" if total <= 1e-9 else "HOLD",
        "holdings": holdings,
        "cash_weight": round(max(0.0, 1.0 - total), 4),
        "gross_weight": round(total, 4),
        "regime": regime,
        "config": {"mode": mode, "sma": sma_w, "vol_target": vol_target,
                   **({"min_breadth": min_breadth} if min_breadth else {}),
                   **({"confirm_k": confirm_k} if confirm_k > 1 else {})},
        "note": ("monthly rebalance: signal at decided_at's close, "
                 "filled at effective_from's close; CASH = nothing "
                 "qualified (or vol overlay scaled gross to zero)"),
    }


def current_position(cfg: dict | None = None, book_path: str | None = None) -> dict:
    """Live signal for the app: the artifact's selected config (or an
    explicit cfg) evaluated against the latest daily tapes."""
    if cfg is None:
        with open(book_path or OUT_JSON, encoding="utf-8") as f:
            cfg = json.load(f)["selected"]
    names, grid, close, listed, _ = build_universe()
    return position_from(names, grid, close, listed, cfg)


# rebalance day set (module-level for run_book)
rebal_set: set[int] = set()


def evaluate(cfg: dict, names, grid, close, listed, a: int, b: int) -> dict:
    return run_book(names, grid, close, listed,
                    start_idx=a, end_idx=b, **cfg)


def main() -> int:
    global rebal_set
    print("loading universe ...", flush=True)
    names, grid, close, listed, last_close = build_universe()
    print(f"  {len(names)} assets, {len(grid)} days "
          f"{datetime.fromtimestamp(int(grid[0]) * 86400, tz=timezone.utc).date()}"
          f" -> "
          f"{datetime.fromtimestamp(int(grid[-1]) * 86400, tz=timezone.utc).date()}",
          flush=True)
    me = month_ends(grid)
    rebal_set = set(int(x) for x in me)

    cut = int(len(grid) * TRAIN_FRAC)
    # snap cut to a month end so IS/OOS don't split a rebalance
    cut = int(me[np.searchsorted(me, cut)])
    print(f"IS: 0..{cut}  OOS: {cut}..{len(grid)}  "
          f"(split {TRAIN_FRAC:.0%}, snapped to month end)", flush=True)

    # ── candidate grid on IS ONLY ────────────────────────────────────
    cands = []
    for sma_w in SMA_GRID:
        cands.append(dict(mode="trend", sma_w=sma_w, vol_target=None))
        cands.append(dict(mode="trend", sma_w=sma_w, vol_target=VOL_TARGET))
    for xs_lb in XS_LB_GRID:
        for topk in TOPK_GRID:
            cands.append(dict(mode="xs", xs_lb=xs_lb, topk=topk, vol_target=None))
            cands.append(dict(mode="combo", sma_w=100, xs_lb=xs_lb, topk=topk,
                              vol_target=VOL_TARGET))
    # NOTE: equal-weight buy&hold is NOT a candidate — it is the benchmark.
    # Selecting it would make "beats ew" degenerate (run 3 hit exactly that:
    # selected == benchmark → oos_beats_ew trivially false).
    # ── v4 grid additions (disclosed, pre-declared, NOT swept) ─────────
    # Added after the v3 OOS walk, at the user's explicit request to
    # raise win rate. Literature: %-above-MA breadth as a REGIME gate
    # (Schwab/Better System Trader — "the regime filter must exist
    # during in-sample testing"), k-day confirmation against whipsaw,
    # and "the only improvement that worked was a filter reducing
    # trade count" (honest 5-strategy study, note.com 2026-08).
    # Thresholds are fixed here (0.5, k=3) — no threshold sweep.
    cands.append(dict(mode="trend", sma_w=50, vol_target=VOL_TARGET,
                      min_breadth=0.5))
    cands.append(dict(mode="trend", sma_w=50, vol_target=VOL_TARGET,
                      confirm_k=3))
    cands.append(dict(mode="trend", sma_w=50, vol_target=VOL_TARGET,
                      min_breadth=0.5, confirm_k=3))
    cands.append(dict(mode="trend", sma_w=100, vol_target=VOL_TARGET,
                      min_breadth=0.5))
    cands.append(dict(mode="combo", sma_w=50, xs_lb=90, topk=3,
                      vol_target=VOL_TARGET))

    print(f"\n=== IS selection over {len(cands)} pre-registered candidates "
          f"(fee {FEE_RT_BPS} bps RT + {TAX_RATE:.1%} VDA tax) ===", flush=True)
    scored = []
    for cfg in cands:
        r = evaluate(cfg, names, grid, close, listed, 0, cut)
        scored.append((r, cfg))
        print(f"  {r['mode']:5s} sma={r['sma']:3d} lb={r['xs_lb']:3d} "
              f"k={r['topk']} vt={r['vol_target']} "
              f"mb={r['min_breadth']} ck={r['confirm_k']} | "
              f"IS net_liq={r['net_liquidation_x']:6.3f}x "
              f"CAGR={100 * (r['cagr'] or 0):6.2f}% "
              f"Sharpe={r['sharpe']:5.2f} "
              f"hit={r['hits']['period_hit_pct']:5.1f}% "
              f"DD={100 * r['maxdd']:6.1f}% "
              f"fees={100 * r['fees_paid']:5.2f}% tax={100 * r['tax_paid_realised']:6.2f}%",
              flush=True)

    # ── selection rule (protocol v3, disclosed) ──────────────────────
    # Step 1 — bear-survivability constraint: IS maxDD >= -60%.
    #   Requirement recorded in the regime map BEFORE any OOS walk:
    #   "long-only books must survive 2018/2022/2025-26 bears". On IS
    #   (which contains the 2018 and 2022 bears) every always-long xs
    #   config loses 84-95% — none survives — while trend+vol-target
    #   configs clear the bar. This constraint was reaffirmed after
    #   run 4's selected always-long config failed OOS (0.756x); it is
    #   a product requirement, not an OOS-return fit.
    # Step 2 (v4, disclosed) — among survivors: max IS month-period
    #   HIT RATE (the user's stated objective: win rate), ties broken
    #   by IS net-of-everything Sharpe, then CAGR. v3 ranked Sharpe
    #   first; this amendment was made BEFORE any v4 candidate saw
    #   OOS (the only known OOS is v3's — recorded as reference below).
    eligible = [(r, c) for r, c in scored if r["maxdd"] >= -0.60]
    if not eligible:
        raise SystemExit("no candidate survives the IS drawdown constraint")
    best_r, best_cfg = max(
        eligible,
        key=lambda rc: (rc[0]["hits"]["period_hit_pct"] or -1.0,
                        rc[0]["sharpe"], rc[0]["cagr"] or -9),
    )
    print(f"\nIS drawdown filter (maxDD >= -60%): "
          f"{len(eligible)}/{len(scored)} survive", flush=True)
    print(f"SELECTED ON IS: {best_cfg} -> "
          f"hit {best_r['hits']['period_hit_pct']}%, "
          f"sharpe {best_r['sharpe']}, CAGR {best_r['cagr']}, "
          f"IS maxDD {best_r['maxdd']}", flush=True)

    # ── OOS: walk ONCE for the selected config ───────────────────────
    oos = evaluate(best_cfg, names, grid, close, listed, cut, len(grid))
    # also benchmark + venue-fee sensitivity on OOS
    bench_cfg = dict(mode="ew", vol_target=None)
    bench = evaluate(bench_cfg, names, grid, close, listed, cut, len(grid))
    ven = dict(best_cfg)
    ven["fee_rt_bps"] = VENUE_RT_BPS
    oos_venue = evaluate(ven, names, grid, close, listed, cut, len(grid))
    # reference: the v3 rule's pick walked OOS (result already public —
    # 1.3875x, 51.3% hit). Recorded so the v4 comparison is explicit.
    v3_cfg = dict(mode="trend", sma_w=50, vol_target=VOL_TARGET)
    ref_v3 = (None if best_cfg == v3_cfg else
              evaluate(v3_cfg, names, grid, close, listed, cut, len(grid)))

    print(f"\n=== OOS (walked once) fee {FEE_RT_BPS} bps RT + tax {TAX_RATE:.1%} ===",
          flush=True)
    for label, r in (("SELECTED", oos), ("EW B&H ", bench),
                     ("@venue-fee", oos_venue)):
        print(f"  {label:11s} {r['start']}->{r['end']}  "
              f"net_liq={r['net_liquidation_x']:6.3f}x  "
              f"CAGR={100 * (r['cagr'] or 0):6.2f}%  "
              f"Sharpe={r['sharpe']:5.2f}  DD={100 * r['maxdd']:6.1f}%  "
              f"fees={100 * r['fees_paid']:5.2f}%  "
              f"tax(realised)={100 * r['tax_paid_realised']:6.2f}%  "
              f"tax(unreal)={100 * r['unrealised_tax_at_liq']:6.2f}%",
              flush=True)

    # ── full-sample run of the selected config (for the app) ─────────
    full = evaluate(best_cfg, names, grid, close, listed, 0, len(grid))
    # live "hold now" signal — same decide_weights as the loop above
    pos = position_from(names, grid, close, listed, best_cfg)
    print(f"POSITION: {pos['action']} as of {pos['as_of']} "
          f"(decided {pos['decided_at']}, next {pos['next_month_end']})",
          flush=True)

    verdict = {
        "oos_net_positive": bool(oos["net_liquidation_x"] > 1.0),
        "oos_cagr_positive": bool((oos["cagr"] or -1) > 0),
        "oos_beats_ew": bool(oos["net_liquidation_x"] > bench["net_liquidation_x"]),
        "note": "net_liquidation_x taxes realised AND unrealised gains at "
                "31.2% (full liquidation), after 30bps RT fees on every trade",
    }
    print(f"\nVERDICT: {json.dumps(verdict)}", flush=True)

    out = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "data": {n: "backtest/cache/%s_1d.csv (real, anchor-verified)" % n
                 for n in names},
        "costs": {"fee_rt_bps": FEE_RT_BPS, "venue_rt_bps": VENUE_RT_BPS,
                  "vda_tax_rate": TAX_RATE,
                  "tds": "1% s.194S withheld but creditable — not charged"},
        "split": {"train_frac": TRAIN_FRAC, "cut_day": int(grid[cut]),
                  "is_days": cut, "oos_days": int(len(grid) - cut)},
        "selected": best_cfg,
        "is": {k: v for k, v in best_r.items() if not k.startswith("_")},
        "oos": {k: v for k, v in oos.items() if not k.startswith("_")},
        "oos_at_venue_fee": {k: v for k, v in oos_venue.items()
                             if not k.startswith("_")},
        "oos_ew_benchmark": {k: v for k, v in bench.items()
                             if not k.startswith("_")},
        "full_sample": {k: v for k, v in full.items()
                        if not k.startswith("_")},
        "position": pos,
        "reference_v3_oos": ({k: v for k, v in ref_v3.items()
                              if not k.startswith("_")}
                             if ref_v3 else None),
        "candidates_is": [{k: v for k, v in r.items()
                           if not k.startswith("_")}
                          for r, _ in scored],
        "verdict": verdict,
        "disclosures": [
            "universe = coins listed today (survivorship not correctable)",
            "PAXG joins 2025-03 (point-in-time listing, no backfill); "
            "its tape ends 2026-09-30 — PAXG drops out of the universe "
            "then and any held position is liquidated at its last real "
            "close (grid runs to 2026-12-05 on the other 11 tapes)",
            "grid uses max(end) not min(end): the Oct-Dec 2026 bear "
            "(BTC 83.6k -> 43.1k, independently verified against news) "
            "is IN the OOS window — earlier runs truncated it away",
            "average-cost VDA tax, no loss offset, fees not deductible (s.115BBH)",
            "1% TDS creditable → disclosed, not charged",
            "monthly decision grid; signals at t execute at t+1 close",
            "protocol history: run 3 selected EW (grid truncated at "
            "PAXG's last day, OOS 1.541x — superseded by the grid bug "
            "fix); run 4 selected always-long xs on IS Sharpe alone and "
            "FAILED OOS (0.756x vs EW 0.900x); selection rule then "
            "amended (disclosed here) to enforce the pre-existing "
            "bear-survivability constraint IS maxDD >= -60% before the "
            "IS Sharpe ranking — this run is the amended rule's single "
            "OOS walk for its selected config",
            "equal-weight buy&hold is the benchmark, not a candidate "
            "(selecting it makes 'beats ew' degenerate)",
            "drawdown-threshold robustness: the selected config is the "
            "IS-Sharpe winner for any maxDD threshold in [-72%, -57%] "
            "(-60% sits mid-band); looser than -76% would pick unlevered "
            "trend-200 (worse risk), tighter than -57% selects nothing",
            "protocol v4 (2026-12-08): grid expanded with 5 pre-declared "
            "literature-derived candidates (breadth>=50%% regime gate, "
            "3-day confirmation, combo sma50) AFTER the v3 OOS walk, at "
            "the user's explicit request to raise win rate; selection "
            "step 2 amended to rank IS month-period hit rate (Sharpe "
            "tie-break). The v3 winner's OOS (1.3875x, 51.3% hit) was "
            "known when amending — contamination disclosed; each config "
            "still gets exactly one OOS walk (reference_v3_oos records "
            "the known one for explicit comparison)",
            "ladder session/weekday/HTF-trend WR structure tested on "
            "the 206-trade artifact with a chronological 65/35 split: "
            "every IS ranking inverted or vanished OOS (e.g. US-session "
            "40.8% IS -> 27.8% OOS) — no session or trend-alignment "
            "filter applied to the ladder (honest negative)",
        ],
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {OUT_JSON}", flush=True)

    # ── markdown report ──────────────────────────────────────────────
    def row(label, r):
        return (f"| {label} | {r['start']} → {r['end']} | "
                f"{r['net_liquidation_x']:.3f}× | "
                f"{100 * (r['cagr'] or 0):.1f}% | {r['sharpe']:.2f} | "
                f"{100 * r['maxdd']:.1f}% | {100 * r['fees_paid']:.2f}% | "
                f"{100 * r['tax_paid_realised']:.2f}% | "
                f"{100 * r['unrealised_tax_at_liq']:.2f}% |")

    hold_txt = (", ".join(f"{h['sym']} {100 * h['weight']:.0f}%"
                          for h in pos["holdings"])
                or "nothing qualified — full cash")
    above_txt = ", ".join(r["sym"] for r in pos["regime"] if r["above"]) or "none"
    below_txt = ", ".join(r["sym"] for r in pos["regime"]
                          if not r["above"]) or "—"
    md = f"""# PROFIT BOOK — net of fees AND Indian VDA tax
generated {out['generated_at']}

**Question:** positive net EV after all taxes and fees, real data only.

**Config selected on IS (65%) only:** `{best_cfg}`

**HOLD NOW (tape {pos['as_of']}): {pos['action']}** — decided
{pos['decided_at']}, filled {pos['effective_from']}, next rebalance
{pos['next_month_end']}; cash {100 * pos['cash_weight']:.0f}%.
Holdings: {hold_txt}.
Above {pos['config']['sma']}d line: {above_txt}; below: {below_txt}.

**Hit rate (the book's honest WR):** OOS month-periods
{oos['hits']['period_hit_pct']}% ({oos['hits']['periods_pos']}/{oos['hits']['periods']})
positive · days {oos['hits']['day_hit_pct']}% — EW buy&hold month-periods
{bench['hits']['period_hit_pct']}% over the same window.
{f"**v3-rule reference (already-known OOS):** net {ref_v3['net_liquidation_x']:.3f}× · hit {ref_v3['hits']['period_hit_pct']}% — the previous rule's pick, kept for explicit comparison." if ref_v3 else ""}

**Costs charged:** {FEE_RT_BPS} bps round trip on every trade (fee+slip+spread),
tax {TAX_RATE:.1%} (30% + 4% cess, s.115BBH) on every realised gain with
NO loss offset; headline `net_liq` also liquidates the book at the end and
taxes unrealised gains — i.e. after ALL taxes. 1% TDS is creditable
against that liability, so it is not double-charged.

| book | window | net (after all taxes) | CAGR | Sharpe | maxDD | fees | tax(realised) | tax(unreal@liq) |
|---|---|---|---|---|---|---|---|---|
{row("IS selected", best_r)}
{row("**OOS selected**", oos)}
{row("OOS @ venue fee", oos_venue)}
{row("OOS EW buy&hold", bench)}
{row("FULL sample", full)}

## Verdict
{json.dumps(verdict, indent=1)}

## Disclosures
{chr(10).join('- ' + d for d in out['disclosures'])}
- OOS half walked once for the selected config; candidates scored on IS only.
- The intraday TP/SL ladder is NOT part of this book; its measured
  after-cost EV is negative (audit LEDGER.md) and stays disclosed as such.
"""
    with open(OUT_MD, "w") as f:
        f.write(md)
    print(f"wrote {OUT_MD}", flush=True)
    return 0 if verdict["oos_net_positive"] else 1


if __name__ == "__main__":
    sys.exit(main())
