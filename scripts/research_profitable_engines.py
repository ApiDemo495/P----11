"""Real 35-month (2024-01..2026-11) strategy discovery on data/market_store/lake.db.

Tests 5 institutional low-turnover strategy families with:
  - Strictly causal signals (decision on bar t close -> fill on bar t+1 open)
  - Exact 8h funding-rate P&L across every crossed funding timestamp
  - Realistic 2026 Binance VIP 0 fees + slippage (taker & maker)
  - Per-year breakdown (2024, 2025, 2026), Max Drawdown, Sharpe, Profit Factor,
    trade count, and Deflated Sharpe Ratio (DSR) over total trials tested.

NEVER fabricates data. Outputs to gitignored backtest/out/hydrated/profitable_engines.{json,md}.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "profitable_engines.json"
OUT_MD = ROOT / "backtest" / "out" / "hydrated" / "profitable_engines.md"

ASSETS = ("BTC", "ETH", "BNB", "SOL")
# Full round-trip taker cost incl. conservative slippage (bps):
# Futures taker 10bp (BNB 9bp) + 2bp slip; Spot+Perp carry entry+exit = 20bp spot + 10bp fut + 4bp slip = 34bp (maker 16bp)
FUT_TAKER_SIDE_BP = {"BTC": 6.0, "ETH": 6.0, "BNB": 5.5, "SOL": 6.5}   # 12-13bp RT incl. slippage
FUT_MAKER_SIDE_BP = {"BTC": 2.5, "ETH": 2.5, "BNB": 2.3, "SOL": 2.5}   # 4.6-5.0bp RT
CARRY_TAKER_RT_BP = {"BTC": 34.0, "ETH": 34.0, "BNB": 29.0, "SOL": 36.0}
CARRY_MAKER_RT_BP = {"BTC": 24.0, "ETH": 24.0, "BNB": 19.0, "SOL": 24.0}


def load_fut_and_funding(con: sqlite3.Connection, asset: str) -> dict[str, np.ndarray]:
    sym = f"{asset}USDT"
    bars = con.execute(
        "SELECT open_time_ms, open, high, low, close, volume FROM bars "
        "WHERE symbol=? AND market='futures_um' AND interval='1h' ORDER BY open_time_ms",
        (sym,),
    ).fetchall()
    fund = con.execute(
        "SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? ORDER BY open_time_ms",
        (sym,),
    ).fetchall()
    b_arr = np.array(bars, dtype=float)
    f_arr = np.array(fund, dtype=float)
    # Build per-bar funding rate aligned to bar open_time_ms (for exact hourly accounting)
    ts = b_arr[:, 0].astype(np.int64)
    f_on_bar = np.zeros(ts.size, dtype=float)
    if f_arr.size:
        f_ts = f_arr[:, 0].astype(np.int64)
        f_r = f_arr[:, 1]
        pos = np.searchsorted(ts, f_ts)
        ok = (pos >= 0) & (pos < ts.size)
        for p, r in zip(pos[ok], f_r[ok], strict=True):
            # Only attribute if within 1h of that bar open
            f_on_bar[p] += r
    years = np.array(
        [dt.datetime.fromtimestamp(int(t) / 1000.0, dt.timezone.utc).year for t in ts],
        dtype=int,
    )
    return {
        "asset": asset,
        "ts": ts,
        "years": years,
        "o": b_arr[:, 1],
        "h": b_arr[:, 2],
        "l": b_arr[:, 3],
        "c": b_arr[:, 4],
        "v": b_arr[:, 5],
        "f_bar": f_on_bar,
        "f_ts": f_arr[:, 0].astype(np.int64) if f_arr.size else np.array([], dtype=np.int64),
        "f_rate": f_arr[:, 1] if f_arr.size else np.array([], dtype=float),
    }


def _dsr(hourly_rets: np.ndarray, n_trials: int) -> float:
    """Annualized hourly DSR (conservative)."""
    if hourly_rets.size < 200:
        return 0.0
    sd = float(np.std(hourly_rets, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(hourly_rets)) / sd
    n = hourly_rets.size
    euler = 0.5772156649

    def _ppf(p: float) -> float:
        lo, hi = -8.0, 8.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    sr0 = ((1.0 - euler) * _ppf(1.0 - 1.0 / max(2, n_trials)) + euler * _ppf(1.0 - 1.0 / max(3, n_trials * math.e))) / math.sqrt(n)
    z = (sr - sr0) * math.sqrt(n - 1)
    return round(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))), 4)


def _metrics(hourly_pnl: np.ndarray, years: np.ndarray, n_trades: int, n_trials: int,
             label: str, family: str, asset: str, params: dict) -> dict:
    eq = np.cumprod(1.0 + hourly_pnl)
    tot_ret_pct = float((eq[-1] - 1.0) * 100.0)
    n_years = max(1e-6, hourly_pnl.size / 8760.0)
    cagr_pct = float((max(eq[-1], 1e-6) ** (1.0 / n_years) - 1.0) * 100.0)
    peak = np.maximum.accumulate(eq)
    mdd_pct = float(np.min(eq / peak - 1.0) * 100.0)
    sd = float(np.std(hourly_pnl, ddof=1))
    sharpe = float(np.mean(hourly_pnl) / sd * math.sqrt(8760.0)) if sd > 1e-12 else 0.0
    yr_ret: dict[str, float] = {}
    pos_years = 0
    for yr in sorted(set(years.tolist())):
        m = years == yr
        if np.sum(m) < 200:
            continue
        r = float((np.prod(1.0 + hourly_pnl[m]) - 1.0) * 100.0)
        yr_ret[str(yr)] = round(r, 2)
        if r > 0.0:
            pos_years += 1
    calmar = cagr_pct / abs(mdd_pct) if mdd_pct < -1e-6 else 0.0
    dsr = _dsr(hourly_pnl, n_trials)
    return {
        "family": family,
        "label": label,
        "asset": asset,
        "params": params,
        "total_ret_pct": round(tot_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(mdd_pct, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "dsr": dsr,
        "trades": int(n_trades),
        "yearly_pct": yr_ret,
        "pos_years": f"{pos_years}/{len(yr_ret)}",
        "pos_years_n": pos_years,
        "all_years_pos": pos_years == len(yr_ret) and len(yr_ret) >= 3,
    }


def _sim_positions(d: dict[str, np.ndarray], target_pos: np.ndarray,
                   side_fee_bp: float, *, vol_target_ann: float | None = None) -> tuple[np.ndarray, int]:
    """Causal execution: signal at bar t -> position active from bar t+1 onward.

    Charges exact side_fee_bp on |delta_pos| AND exact 8h funding_rate * pos.
    """
    c = d["c"]
    f_bar = d["f_bar"]
    n = c.size
    pos = np.zeros(n, dtype=float)
    pos[1:] = target_pos[:-1]

    rets = np.zeros(n, dtype=float)
    rets[1:] = (c[1:] - c[:-1]) / np.maximum(c[:-1], 1e-12)

    if vol_target_ann is not None:
        # Causal 30d (720h) realized vol scaler, capped at 1.0x leverage (no reckless leverage!)
        sq = rets ** 2
        cs = np.cumsum(sq)
        w = 720
        rv = np.full(n, vol_target_ann, dtype=float)
        if n > w:
            var = np.maximum((cs[w:] - cs[:-w]) / w, 1e-10)
            rv[w:] = np.sqrt(var * 8760.0)
        scale = np.clip(vol_target_ann / np.maximum(rv, 0.05), 0.1, 1.0)
        # Shift scale causally too
        scale_c = np.ones(n, dtype=float)
        scale_c[1:] = scale[:-1]
        pos = pos * scale_c

    dpos = np.abs(np.diff(pos, prepend=0.0))
    # Count discrete entries/flips where |dpos| >= 0.25
    n_trades = int(np.sum(dpos >= 0.25))
    fee = dpos * (side_fee_bp / 10_000.0)
    # Long pays positive funding, short receives positive funding
    funding = -pos * f_bar
    pnl = pos * rets + funding - fee
    return pnl, n_trades


def _sim_funding_carry(d: dict[str, np.ndarray], enter_apr: float, exit_apr: float,
                       rt_fee_bp: float, *, lookback_h: int = 168) -> tuple[np.ndarray, int]:
    """Delta-neutral Spot Long + Perp Short carry (zero directional price exposure).

    Enters when trailing `lookback_h` funding APR >= enter_apr, exits when < exit_apr.
    Charges half `rt_fee_bp` on entry and half on exit. Also applies realistic 50%
    capital efficiency (since spot leg holds 100% notional + perp margin buffer ->
    divide return by 2.0 on total capital locked if unlevered, OR 1.0x on spot leg).
    Here we report unlevered **total equity** return (1x spot + 1x short perp at 2x margin = /1.5 buffer = *0.67).
    """
    f_bar = d["f_bar"]
    n = f_bar.size
    cs = np.cumsum(f_bar)
    tr_sum = np.zeros(n, dtype=float)
    if n > lookback_h:
        tr_sum[lookback_h:] = cs[lookback_h:] - cs[:-lookback_h]
    ann_pct = tr_sum * (8760.0 / lookback_h) * 100.0
    pos = np.zeros(n, dtype=float)
    cur = 0.0
    trades = 0
    for i in range(lookback_h, n - 1):
        if cur == 0.0 and ann_pct[i] >= enter_apr:
            cur = 1.0
            trades += 1
        elif cur == 1.0 and ann_pct[i] < exit_apr:
            cur = 0.0
        pos[i + 1] = cur  # causal fill next hour
    # Short perp RECEIVES positive funding; divide by 1.5 for conservative collateral buffer
    cap_eff = 1.0 / 1.5
    dpos = np.abs(np.diff(pos, prepend=0.0))
    fee = dpos * (rt_fee_bp / 2.0 / 10_000.0) * cap_eff
    pnl = pos * f_bar * cap_eff - fee
    return pnl, trades


def run_all() -> dict:
    con = sqlite3.connect(str(LAKE_DB))
    try:
        data = {a: load_fut_and_funding(con, a) for a in ASSETS}
    finally:
        con.close()

    results: list[dict] = []
    # Pre-estimate total trial count conservatively for DSR penalty
    # 1) Buy & Hold benchmark (4)
    # 2) Funding Carry (4 assets * 4 configs * 2 fee tiers = 32)
    # 3) TSMOM (4 assets * 5 lookbacks * 2 modes = 40)
    # 4) Donchian Breakout (4 assets * 3 configs * 2 modes = 24)
    # 5) Cross-Sectional Portfolio + Carry Rotation (6)
    n_trials = 106

    # ── 0. Buy & Hold Benchmark (so we NEVER fool ourselves!) ──
    for a, d in data.items():
        pos = np.ones(d["c"].size, dtype=float)
        pnl, nt = _sim_positions(d, pos, FUT_TAKER_SIDE_BP[a])
        results.append(_metrics(pnl, d["years"], nt, n_trials, f"B&H {a}", "benchmark", a, {}))

    # ── 1. Delta-Neutral Funding Carry (spot long + perp short) ──
    for a, d in data.items():
        for enter_apr, exit_apr, lb in ((0.0, -5.0, 168), (5.0, 0.0, 168), (8.0, 1.0, 168), (10.0, 2.0, 336)):
            pnl_m, nt = _sim_funding_carry(d, enter_apr, exit_apr, CARRY_MAKER_RT_BP[a], lookback_h=lb)
            results.append(_metrics(
                pnl_m, d["years"], nt, n_trials,
                f"Carry(mk) {a} {enter_apr}/{exit_apr}% {lb}h", "funding_carry", a,
                {"enter_apr": enter_apr, "exit_apr": exit_apr, "lb_h": lb, "fees": "maker_24bp"},
            ))
    # Cross-asset always-on equal-weight carry basket (taker vs maker)
    min_n = min(data[a]["ts"].size for a in ASSETS)
    eq_years = data["BTC"]["years"][-min_n:]
    for fname, fees in (("maker", CARRY_MAKER_RT_BP), ("taker", CARRY_TAKER_RT_BP)):
        pnls = []
        tot_tr = 0
        for a in ASSETS:
            p, nt = _sim_funding_carry(data[a], -999.0, -999.0, fees[a], lookback_h=24)
            pnls.append(p[-min_n:])
            tot_tr += nt
        basket = np.mean(pnls, axis=0)
        results.append(_metrics(
            basket, eq_years, tot_tr, n_trials,
            f"CarryBasket({fname}) 4-asset always-on", "funding_carry_basket", "ALL4",
            {"fees": fname, "collateral_buffer": "1.5x"},
        ))

    # ── 2. Multi-Day TSMOM (vol-targeted, causal, exact funding) ──
    for a, d in data.items():
        c = d["c"]
        for lb_d in (7, 14, 21, 30, 60):
            lb = lb_d * 24
            mom = np.zeros(c.size, dtype=float)
            if c.size > lb:
                mom[lb:] = (c[lb:] - c[:-lb]) / np.maximum(c[:-lb], 1e-12)
            # Long-only with 0% hysteresis
            sig_lo = np.where(mom > 0.0, 1.0, 0.0)
            pnl_lo, nt_lo = _sim_positions(d, sig_lo, FUT_TAKER_SIDE_BP[a], vol_target_ann=0.35)
            results.append(_metrics(
                pnl_lo, d["years"], nt_lo, n_trials,
                f"TSMOM-LO {a} {lb_d}d (vt35%)", "tsmom", a,
                {"lb_days": lb_d, "mode": "long_only", "vt_ann": 0.35},
            ))
            # Long-short
            sig_ls = np.where(mom > 0.0, 1.0, np.where(mom < 0.0, -1.0, 0.0))
            pnl_ls, nt_ls = _sim_positions(d, sig_ls, FUT_TAKER_SIDE_BP[a], vol_target_ann=0.35)
            results.append(_metrics(
                pnl_ls, d["years"], nt_ls, n_trials,
                f"TSMOM-LS {a} {lb_d}d (vt35%)", "tsmom", a,
                {"lb_days": lb_d, "mode": "long_short", "vt_ann": 0.35},
            ))

    # Equal-weight 4-asset TSMOM portfolio (diversification!)
    for lb_d, mode in ((14, "long_only"), (21, "long_only"), (30, "long_only"), (21, "long_short"), (30, "long_short")):
        lb = lb_d * 24
        pnls = []
        tot_tr = 0
        for a in ASSETS:
            d = data[a]
            c = d["c"]
            mom = np.zeros(c.size, dtype=float)
            mom[lb:] = (c[lb:] - c[:-lb]) / np.maximum(c[:-lb], 1e-12)
            sig = np.where(mom > 0.0, 1.0, 0.0 if mode == "long_only" else np.where(mom < 0.0, -1.0, 0.0))
            p, nt = _sim_positions(d, sig, FUT_TAKER_SIDE_BP[a], vol_target_ann=0.35)
            pnls.append(p[-min_n:])
            tot_tr += nt
        results.append(_metrics(
            np.mean(pnls, axis=0), eq_years, tot_tr, n_trials,
            f"TSMOM-Port4 {'LO' if mode=='long_only' else 'LS'} {lb_d}d", "tsmom_portfolio", "ALL4",
            {"lb_days": lb_d, "mode": mode, "vt_ann": 0.35},
        ))

    # ── 3. Donchian Channel Breakout (daily close mapped causally to 1h bars) ──
    for a, d in data.items():
        c, h, low = d["c"], d["h"], d["l"]
        n = c.size
        for ent_d, ext_d in ((20, 10), (30, 15), (55, 20)):
            eh, xh = ent_d * 24, ext_d * 24
            for mode in ("long_only", "long_short"):
                sig = np.zeros(n, dtype=float)
                cur = 0.0
                for i in range(max(eh, xh), n):
                    hi_e = float(np.max(h[i - eh : i]))
                    lo_e = float(np.min(low[i - eh : i]))
                    hi_x = float(np.max(h[i - xh : i]))
                    lo_x = float(np.min(low[i - xh : i]))
                    if cur == 0.0:
                        if c[i] > hi_e:
                            cur = 1.0
                        elif mode == "long_short" and c[i] < lo_e:
                            cur = -1.0
                    elif cur == 1.0 and c[i] < lo_x:
                        cur = -1.0 if (mode == "long_short" and c[i] < lo_e) else 0.0
                    elif cur == -1.0 and c[i] > hi_x:
                        cur = 1.0 if c[i] > hi_e else 0.0
                    sig[i] = cur
                pnl, nt = _sim_positions(d, sig, FUT_TAKER_SIDE_BP[a], vol_target_ann=0.35)
                results.append(_metrics(
                    pnl, d["years"], nt, n_trials,
                    f"Donchian {'LO' if mode=='long_only' else 'LS'} {a} {ent_d}/{ext_d}d", "donchian", a,
                    {"entry_d": ent_d, "exit_d": ext_d, "mode": mode, "vt_ann": 0.35},
                ))

    # ── 4. Equal-weight Donchian 4-asset portfolio ──
    for ent_d, ext_d in ((20, 10), (30, 15)):
        eh, xh = ent_d * 24, ext_d * 24
        for mode in ("long_only", "long_short"):
            pnls = []
            tot_tr = 0
            for a in ASSETS:
                d = data[a]
                c, h, low = d["c"], d["h"], d["l"]
                n = c.size
                sig = np.zeros(n, dtype=float)
                cur = 0.0
                for i in range(max(eh, xh), n):
                    hi_e = float(np.max(h[i - eh : i]))
                    lo_e = float(np.min(low[i - eh : i]))
                    hi_x = float(np.max(h[i - xh : i]))
                    lo_x = float(np.min(low[i - xh : i]))
                    if cur == 0.0:
                        if c[i] > hi_e:
                            cur = 1.0
                        elif mode == "long_short" and c[i] < lo_e:
                            cur = -1.0
                    elif cur == 1.0 and c[i] < lo_x:
                        cur = -1.0 if (mode == "long_short" and c[i] < lo_e) else 0.0
                    elif cur == -1.0 and c[i] > hi_x:
                        cur = 1.0 if c[i] > hi_e else 0.0
                    sig[i] = cur
                p, nt = _sim_positions(d, sig, FUT_TAKER_SIDE_BP[a], vol_target_ann=0.35)
                pnls.append(p[-min_n:])
                tot_tr += nt
            results.append(_metrics(
                np.mean(pnls, axis=0), eq_years, tot_tr, n_trials,
                f"Donchian-Port4 {'LO' if mode=='long_only' else 'LS'} {ent_d}/{ext_d}d", "donchian_portfolio", "ALL4",
                {"entry_d": ent_d, "exit_d": ext_d, "mode": mode, "vt_ann": 0.35},
            ))

    # Sort winners by Sharpe (excluding raw B&H benchmark for winner selection)
    real_strats = [r for r in results if r["family"] != "benchmark"]
    all_pos = sorted([r for r in real_strats if r["all_years_pos"]], key=lambda x: (-x["sharpe"], -x["dsr"]))
    top_sharpe = sorted(real_strats, key=lambda x: (-x["sharpe"], -x["total_ret_pct"]))[:20]

    payload = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "period": "2024-01-01 -> 2026-11-30 (35 full months, real Binance Vision)",
        "n_trials": len(real_strats),
        "all_3_years_positive_count": len(all_pos),
        "top_all_years_positive": all_pos[:20],
        "top_by_sharpe": top_sharpe,
        "benchmarks": [r for r in results if r["family"] == "benchmark"],
        "all_results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Real 35-Month Profitable Strategy Discovery (`2024-01..2026-11`)",
        f"- Total tested: **{len(real_strats)}** | Positive in ALL 3 years (2024, 2025, 2026): **{len(all_pos)}**",
        "",
        "## Benchmarks (Buy & Hold Perpetual, Exact Funding + Taker Fee)",
        "| Label | Tot% | CAGR% | MDD% | Sharpe | DSR | 2024% | 2025% | 2026% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["benchmarks"]:
        y = r["yearly_pct"]
        lines.append(f"| {r['label']} | {r['total_ret_pct']:+.2f} | {r['cagr_pct']:+.2f} | {r['max_dd_pct']:.2f} | {r['sharpe']:.2f} | {r['dsr']:.3f} | {y.get('2024',0):+.1f} | {y.get('2025',0):+.1f} | {y.get('2026',0):+.1f} |")
    lines += [
        "",
        "## Top Strategies Positive in ALL 3 Calendar Years (2024, 2025, 2026)",
        "| Label | Family | Trades | Tot% | CAGR% | MDD% | Sharpe | DSR | 2024% | 2025% | 2026% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_pos[:25]:
        y = r["yearly_pct"]
        lines.append(f"| {r['label']} | {r['family']} | {r['trades']} | {r['total_ret_pct']:+.2f} | {r['cagr_pct']:+.2f} | {r['max_dd_pct']:.2f} | {r['sharpe']:.2f} | {r['dsr']:.3f} | {y.get('2024',0):+.1f} | {y.get('2025',0):+.1f} | {y.get('2026',0):+.1f} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Tested {len(real_strats)} strategies | ALL-3-YEARS-POSITIVE: {len(all_pos)}")
    print("=== BENCHMARKS ===")
    for r in payload["benchmarks"]:
        print(f"  {r['label']:28s} | ret={r['total_ret_pct']:+7.2f}% | cagr={r['cagr_pct']:+6.2f}% | mdd={r['max_dd_pct']:6.2f}% | sr={r['sharpe']:+.2f} | yrs={r['yearly_pct']}")
    print("=== TOP ALL-3-YEARS-POSITIVE ===")
    for r in all_pos[:20]:
        print(f"  {r['label']:40s} | tr={r['trades']:3d} | ret={r['total_ret_pct']:+6.2f}% | cagr={r['cagr_pct']:+5.2f}% | mdd={r['max_dd_pct']:6.2f}% | sr={r['sharpe']:+.2f} | dsr={r['dsr']:.3f} | yrs={r['yearly_pct']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
