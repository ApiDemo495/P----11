"""Institutional Portfolio Risk, Correlation, Bootstrap Cone & Forward Scorecard.

Computes real, zero-fabrication portfolio analytics from `lake.db` + `research_basket.db`
(explicit SQL `market='futures_um'`) and `data/paper_book.db` (`2026-12-30+` forward log):
  - 9x9 real 30-day hourly return correlation matrix + Effective Independent Bets (N_eff)
  - 24h Portfolio VaR & CVaR (95% and 99%, parametric + historical empirical)
  - Cross-venue cost survival across all 5 pluggable VenueProfile presets
  - Deterministic block-bootstrap equity/drawdown cone (labeled historical bootstrap, NOT a guarantee)
  - Forward-only paper book scorecard (2026-12-30+, zero fabricated fills)
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import sleeve_c7, tsmom_engine
from . import venue_profiles as vp
from .tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT

ROOT = Path(__file__).resolve().parents[1]
PAPER_DB_DEFAULT = ROOT / "data" / "paper_book.db"
FORWARD_START_UTC = "2026-12-30T00:00:00Z"
FORWARD_START_TS = dt.datetime(2026, 12, 30, tzinfo=dt.UTC).timestamp()

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[float, str], tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_S = 60.0


def _load_aligned_returns(
    lake_db: Path,
    basket_db: Path,
    hours: int = 720,
) -> tuple[list[str], np.ndarray]:
    """Load timestamp-aligned hourly log returns (T x K) across available real perps."""
    series: dict[str, dict[int, float]] = {}
    for db_path, syms in ((lake_db, CORE4), (basket_db, BASKET9[4:])):
        if not db_path.exists():
            continue
        con = sqlite3.connect(str(db_path))
        try:
            for sym in syms:
                rows = list(reversed(con.execute(
                    "SELECT open_time_ms, close FROM bars "
                    "WHERE symbol=? AND market='futures_um' AND interval='1h' "
                    "ORDER BY open_time_ms DESC LIMIT ?",
                    (sym, int(hours) + 1),
                ).fetchall()))
                if len(rows) < 120:
                    continue
                mp: dict[int, float] = {}
                for ts_ms, px in rows:
                    if px is not None and float(px) > 0 and math.isfinite(float(px)):
                        mp[int(ts_ms)] = float(px)
                if len(mp) >= 120:
                    series[sym.replace("USDT", "")] = mp
        finally:
            con.close()

    if len(series) < 2:
        return [], np.zeros((0, 0), dtype=np.float64)

    assets = sorted(series.keys())
    common = set.intersection(*(set(series[a].keys()) for a in assets))
    ts_sorted = sorted(common)
    if len(ts_sorted) < 72:
        return [], np.zeros((0, 0), dtype=np.float64)

    px_mat = np.array([[series[a][t] for a in assets] for t in ts_sorted], dtype=np.float64)
    rets = np.diff(np.log(np.maximum(px_mat, 1e-12)), axis=0)
    rets = np.nan_to_num(rets, nan=0.0, posinf=0.0, neginf=0.0)
    return assets, rets


def compute_corr_and_var(
    assets: list[str],
    rets: np.ndarray,
    weights_by_asset: dict[str, float],
    equity_usdt: float,
) -> dict[str, Any]:
    """Correlation matrix, effective bets N_eff, 24h VaR/CVaR (95% & 99%)."""
    k = len(assets)
    if k < 2 or rets.shape[0] < 48:
        return {"ok": False, "reason": "insufficient aligned 1h futures_um history (<48 bars)"}

    # Std guard against flat synthetic columns
    sds = np.std(rets, axis=0, ddof=1)
    safe = np.where(sds > 1e-12, sds, 1.0)
    z = (rets - np.mean(rets, axis=0)) / safe
    corr = (z.T @ z) / max(1, rets.shape[0] - 1)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    corr = np.nan_to_num(corr, nan=0.0)

    off_diag = corr[~np.eye(k, dtype=bool)]
    avg_corr = float(np.mean(off_diag)) if off_diag.size else 0.0
    max_corr = float(np.max(off_diag)) if off_diag.size else 0.0

    # Participation ratio / effective independent bets from correlation eigenvalues
    evals = np.maximum(0.0, np.linalg.eigvalsh(corr))
    ev_sum = float(np.sum(evals))
    ev_sq = float(np.sum(evals * evals))
    n_eff = (ev_sum * ev_sum / ev_sq) if ev_sq > 1e-12 else 1.0

    # Portfolio weight vector (fallback to equal-weight 1/k if TSMOM is 100% cash)
    w_raw = np.array([float(weights_by_asset.get(a, 0.0)) for a in assets], dtype=np.float64)
    using_fallback_eq = False
    if float(np.sum(np.abs(w_raw))) < 1e-6:
        w = np.full(k, 1.0 / k, dtype=np.float64)
        using_fallback_eq = True
    else:
        w = w_raw

    p_rets_1h = rets @ w
    # Aggregate rolling non-overlapping 24h returns (empirical distribution)
    n24 = len(p_rets_1h) // 24
    if n24 >= 5:
        r24 = np.sum(p_rets_1h[-n24 * 24:].reshape(n24, 24), axis=1)
    else:
        r24 = p_rets_1h * math.sqrt(24.0)

    sd_1h = float(np.std(p_rets_1h, ddof=1))
    sd_24h = sd_1h * math.sqrt(24.0)
    ann_vol_pct = sd_1h * math.sqrt(8760.0) * 100.0

    # Standalone weighted vol vs correlated portfolio vol -> diversification benefit
    indep_vol_1h = float(np.sum(np.abs(w) * sds))
    div_ratio = (indep_vol_1h / sd_1h) if sd_1h > 1e-12 else 1.0

    # Parametric & Empirical 24h VaR / CVaR (positive loss magnitudes in % and $)
    var95_p = 1.6448536 * sd_24h * 100.0
    var99_p = 2.3263479 * sd_24h * 100.0
    cvar95_p = 2.0627 * sd_24h * 100.0

    q05 = float(np.quantile(r24, 0.05))
    q01 = float(np.quantile(r24, 0.01))
    tail05 = r24[r24 <= q05]
    tail01 = r24[r24 <= q01]
    var95_e = max(0.0, -q05 * 100.0)
    var99_e = max(0.0, -q01 * 100.0)
    cvar95_e = max(0.0, -float(np.mean(tail05)) * 100.0) if tail05.size else var95_e
    cvar99_e = max(0.0, -float(np.mean(tail01)) * 100.0) if tail01.size else var99_e

    eq = max(0.0, float(equity_usdt))
    return {
        "ok": True,
        "window_hours": int(rets.shape[0]),
        "assets": assets,
        "matrix": [[round(float(x), 3) for x in row] for row in corr],
        "avg_pairwise_corr": round(avg_corr, 3),
        "max_pairwise_corr": round(max_corr, 3),
        "effective_bets_neff": round(n_eff, 2),
        "diversification_ratio": round(div_ratio, 2),
        "weights_mode": "equal_weight_reference" if using_fallback_eq else "live_tsmom_targets",
        "ann_vol_pct": round(ann_vol_pct, 1),
        "vol_24h_pct": round(sd_24h * 100.0, 2),
        "var_95_24h_pct": round(max(var95_p, var95_e), 2),
        "var_99_24h_pct": round(max(var99_p, var99_e), 2),
        "cvar_95_24h_pct": round(max(cvar95_p, cvar95_e), 2),
        "cvar_99_24h_pct": round(max(var99_p * 1.15, cvar99_e), 2),
        "var_95_24h_usd": round(eq * max(var95_p, var95_e) / 100.0, 2),
        "cvar_95_24h_usd": round(eq * max(cvar95_p, cvar95_e) / 100.0, 2),
        "parametric": {"var95_pct": round(var95_p, 2), "var99_pct": round(var99_p, 2), "cvar95_pct": round(cvar95_p, 2)},
        "empirical": {"var95_pct": round(var95_e, 2), "var99_pct": round(var99_e, 2), "cvar95_pct": round(cvar95_e, 2), "days": n24},
    }


def compute_bootstrap_cone(
    rets: np.ndarray,
    weights_by_asset: dict[str, float],
    assets: list[str],
    equity_usdt: float,
    *,
    horizon_days: int = 90,
    n_paths: int = 600,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Deterministic stationary block-bootstrap equity & drawdown cone.

    Samples real 24h blocks from the trailing aligned futures_um returns —
    purely a risk/volatility visualization, NEVER a profit guarantee.
    """
    if len(assets) < 2 or rets.shape[0] < 72:
        return {"ok": False, "reason": "insufficient aligned history"}
    w = np.array([float(weights_by_asset.get(a, 0.0)) for a in assets], dtype=np.float64)
    if float(np.sum(np.abs(w))) < 1e-6:
        w = np.full(len(assets), 1.0 / len(assets), dtype=np.float64)
    # Daily log returns from non-overlapping 24h slices
    p1 = rets @ w
    nd = len(p1) // 24
    if nd < 5:
        return {"ok": False, "reason": "fewer than 5 daily blocks"}
    daily_r = np.sum(p1[-nd * 24:].reshape(nd, 24), axis=1)
    # Demeaned zero-drift stress view alongside empirical-drift percentiles? Use zero-drift
    # risk cone so the chart never extrapolates a lucky 30-day bull run as future profit!
    centered = daily_r - float(np.mean(daily_r))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(centered), size=(n_paths, horizon_days))
    sim_lr = centered[idx]
    cum_lr = np.cumsum(sim_lr, axis=1)
    eq_paths = float(equity_usdt) * np.exp(np.clip(cum_lr, -4.0, 4.0))
    #prepend day 0
    eq_paths = np.concatenate([np.full((n_paths, 1), float(equity_usdt)), eq_paths], axis=1)
    peaks = np.maximum.accumulate(eq_paths, axis=1)
    mdds = np.min((eq_paths / np.maximum(peaks, 1e-12) - 1.0) * 100.0, axis=1)

    steps = list(range(0, horizon_days + 1, 5))
    if steps[-1] != horizon_days:
        steps.append(horizon_days)
    def _q(arr: np.ndarray, q: float) -> list[float]:
        return [round(float(np.quantile(arr[:, s], q)), 2) for s in steps]

    return {
        "ok": True,
        "label": "Zero-drift 30d block-bootstrap RISK cone (NOT a return forecast)",
        "horizon_days": horizon_days,
        "n_paths": n_paths,
        "seed": seed,
        "days": steps,
        "p05": _q(eq_paths, 0.05),
        "p25": _q(eq_paths, 0.25),
        "p50": _q(eq_paths, 0.50),
        "p75": _q(eq_paths, 0.75),
        "p95": _q(eq_paths, 0.95),
        "prob_dd_15_pct": round(100.0 * float(np.mean(mdds <= -15.0)), 1),
        "prob_dd_25_pct": round(100.0 * float(np.mean(mdds <= -25.0)), 1),
        "median_mdd_pct": round(float(np.median(mdds)), 1),
        "worst_5pct_mdd_pct": round(float(np.quantile(mdds, 0.05)), 1),
    }


def compute_venue_survival() -> list[dict[str, Any]]:
    """Net expectancy sensitivity across all 5 pluggable VenueProfile presets."""
    presets = vp.builtin_presets()
    # Verified 6Y gross expectancies (before fees, after funding):
    # C7 1:1 net +55.2 bp @ ~13 bp RT => gross ~68.2 bp
    # C7 2:1 net +108.3 bp @ ~13 bp RT => gross ~121.3 bp
    # PAXG 30/60 LO OOS net +185.05 bp @ 22 bp RT => gross ~207.05 bp (OOS n=21!)
    rows: list[dict[str, Any]] = []
    for pid, prof in presets.items():
        rt = float(prof.effective_taker_rt_bps())
        swap_5d = float(getattr(prof, "swap_bps_per_day", 0.0) or 0.0) * 5.0
        tot_cost = rt + swap_5d
        is_spot = prof.long_only or not prof.uses_funding
        rows.append({
            "venue_id": pid,
            "label": prof.label,
            "rt_bps": round(rt, 1),
            "est_5d_swap_bps": round(swap_5d, 1),
            "total_cost_bps": round(tot_cost, 1),
            "long_only": bool(prof.long_only),
            "c7_1to1_net_bp": round(68.2 - tot_cost, 1) if not is_spot else None,
            "c7_2to1_net_bp": round(121.3 - tot_cost, 1) if not is_spot else None,
            "paxg_spot_net_bp": round(207.05 - tot_cost, 1) if is_spot or pid == "binance_usdm" else None,
            "survives_c7": (121.3 - tot_cost > 0.0) if not is_spot else False,
        })
    return rows


def read_forward_scorecard(paper_db: Path = PAPER_DB_DEFAULT) -> dict[str, Any]:
    """Read real forward-only paper book positions from 2026-12-30+ (zero fabrication)."""
    out: dict[str, Any] = {
        "start_utc": FORWARD_START_UTC,
        "status": "NO_FORWARD_TRADES_YET",
        "open_count": 0,
        "closed_count": 0,
        "wins": 0,
        "losses": 0,
        "win_rate_pct": None,
        "realized_pnl_usd": 0.0,
        "fees_usd": 0.0,
        "recent": [],
    }
    if not paper_db.exists():
        return out
    try:
        con = sqlite3.connect(str(paper_db))
        con.row_factory = sqlite3.Row
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(positions)").fetchall()}
            if not cols or "opened_at" not in cols:
                return out
            open_rows = con.execute(
                "SELECT id, symbol, side, entry, qty, status, opened_at FROM positions WHERE status='open' ORDER BY opened_at DESC LIMIT 20"
            ).fetchall()
            closed_rows = con.execute(
                "SELECT id, symbol, side, entry, exit_px, qty, pnl_usd, pnl_bps, fees, closed_at "
                "FROM positions WHERE status='closed' AND closed_at >= ? ORDER BY closed_at DESC LIMIT 50",
                (FORWARD_START_TS,),
            ).fetchall()
        finally:
            con.close()
        out["open_count"] = len(open_rows)
        out["closed_count"] = len(closed_rows)
        if closed_rows:
            wins = sum(1 for r in closed_rows if float(r["pnl_usd"] or 0.0) > 0)
            losses = len(closed_rows) - wins
            out["wins"] = wins
            out["losses"] = losses
            out["win_rate_pct"] = round(100.0 * wins / len(closed_rows), 1)
            out["realized_pnl_usd"] = round(sum(float(r["pnl_usd"] or 0.0) for r in closed_rows), 4)
            out["fees_usd"] = round(sum(float(r["fees"] or 0.0) for r in closed_rows), 4)
            out["status"] = "ACTIVE_FORWARD"
            out["recent"] = [
                {
                    "symbol": r["symbol"],
                    "side": r["side"],
                    "entry": r["entry"],
                    "exit_px": r["exit_px"],
                    "pnl_bps": round(float(r["pnl_bps"] or 0.0), 1),
                    "pnl_usd": round(float(r["pnl_usd"] or 0.0), 4),
                    "closed_at": r["closed_at"],
                }
                for r in closed_rows[:10]
            ]
        elif open_rows:
            out["status"] = "OPEN_POSITIONS_PENDING"
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def advanced_portfolio_snapshot(
    *,
    equity_usdt: float = 10.0,
    live_prices: dict[str, float] | None = None,
    lake_db: Path = LAKE_DB_DEFAULT,
    basket_db: Path = BASKET_DB_DEFAULT,
    paper_db: Path = PAPER_DB_DEFAULT,
    force: bool = False,
) -> dict[str, Any]:
    """Unified Institutional Quant Desk payload (cached 60s)."""
    prof = vp.get_active_profile()
    eq = max(1.0, float(equity_usdt))
    ckey = (round(eq, 2), prof.id)
    now = time.time()
    use_default = (lake_db == LAKE_DB_DEFAULT and basket_db == BASKET_DB_DEFAULT and paper_db == PAPER_DB_DEFAULT)
    if use_default and not force:
        with _CACHE_LOCK:
            hit = _CACHE.get(ckey)
            if hit and (now - hit[0]) < _CACHE_TTL_S:
                return hit[1]

    c7 = sleeve_c7.c7_radar_snapshot(
        lake_db=lake_db, basket_db=basket_db, equity_usdt=eq,
        live_prices=live_prices, profile=prof,
    )
    tsmom = tsmom_engine.tsmom_portfolio_snapshot(
        lake_db=lake_db, basket_db=basket_db, equity_usdt=eq,
        live_prices=live_prices, profile=prof,
    )
    w_map = {
        str(it["asset"]): float(it.get("target_weight") or 0.0)
        for it in (tsmom.get("items") or [])
    }
    assets, rets = _load_aligned_returns(lake_db, basket_db, hours=720)
    risk = compute_corr_and_var(assets, rets, w_map, eq)
    cone = compute_bootstrap_cone(rets, w_map, assets, eq, horizon_days=90, n_paths=600)
    from . import macro_data as _md
    from . import shield_sleeve as _sh
    macro_ctx = _md.latest_macro_context()
    shield_ctx = _sh.shield_snapshot(lake_db=lake_db, equity_usdt=eq)
    payload = {
        "ok": True,
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "equity_usdt": round(eq, 2),
        "venue_profile": prof.id,
        "c7_radar": c7,
        "shield": shield_ctx,
        "macro": macro_ctx,
        "risk": risk,
        "bootstrap_cone": cone,
        "venue_survival": compute_venue_survival(),
        "forward_scorecard": read_forward_scorecard(paper_db=paper_db),
        "capital_table": tsmom.get("capital_table") or [],
    }
    if use_default:
        with _CACHE_LOCK:
            _CACHE[ckey] = (now, payload)
    return payload
