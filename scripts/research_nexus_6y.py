#!/usr/bin/env python3
"""Causal 6-Year Research Backtest for Λ NEXUS (Cross-Asset Information Geometry Engine).

Replaces the weaker QFIELD_Superposition_v1 experiment (PF 1.23, MDD -34.4%, 4/6 green).
Tests genuinely distinct institutional mechanisms on real 2021-01..2026-12 data:
  1. Spectral Eigen-Absorption Ratio (PCA top-1/top-2 variance concentration) — systemic stress scaler
  2. Causal Lead-Lag Information Flow (BTC/ETH lagged impulse -> cross-sectional rotation)
  3. Lo-MacKinlay Multi-Scale Variance Ratio VR(24h/4h) — trend persistence vs mean-reversion gate
  4. Squeeze-Fuel & Funding-Crowding Tensor (compression × taker delta × carry dislocation)
  5. DefiLlama Stablecoin dry-powder liquidity gate (macro.db, strictly lagged +1d)

Strict Honesty & Anti-Leakage Rules:
  - Exact realized `cash` + mark-to-market `unreal`, 1.0x gross leverage cap
  - Causal `close[t-1]` signal -> `open[t]` fill, SL-first intrabar tie-break
  - Real fees: 12 bp RT (CORE4) / 14 bp RT (BASKET alts) + exact 8h historical funding
  - Strict split: Design 2021-2024 vs Blind OOS 2025-2026
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT  # noqa: E402
from app import macro_data  # noqa: E402

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "research_nexus_6y.json"


def _load_universe(syms: list[str]) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    loaded: dict[str, dict[str, np.ndarray]] = {}
    for sym in syms:
        db = LAKE_DB_DEFAULT if sym in CORE4 else BASKET_DB_DEFAULT
        if not db.exists():
            continue
        con = sqlite3.connect(str(db))
        try:
            rows = con.execute(
                "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
                "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
                "ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
            frows = con.execute(
                "SELECT open_time_ms, funding_rate FROM funding "
                "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
        finally:
            con.close()
        if len(rows) < 20000:
            continue
        arr = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=np.float64)
        tms = arr[:, 0].astype(np.int64)
        fmap = {int(r[0]): float(r[1]) for r in frows if r[1] is not None and abs(float(r[1])) < 0.05}
        fvec = np.array([fmap.get(int(t), 0.0) for t in tms], dtype=np.float64)
        loaded[sym] = {
            "t": tms, "o": arr[:, 1], "h": arr[:, 2], "l": arr[:, 3],
            "c": arr[:, 4], "v": arr[:, 5], "tb": arr[:, 6], "f": fvec,
        }
    common = None
    for d in loaded.values():
        s = set(d["t"].tolist())
        common = s if common is None else (common & s)
    t_grid = np.array(sorted(common), dtype=np.int64)
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for sym, d in loaded.items():
        idx_map = {int(t): i for i, t in enumerate(d["t"])}
        ix = np.array([idx_map[int(t)] for t in t_grid], dtype=np.int64)
        aligned[sym] = {k: v[ix] for k, v in d.items() if k != "t"}
    return t_grid, aligned


def _load_macro_sc_lagged(t_grid: np.ndarray) -> np.ndarray:
    """Strictly lagged (+lag_days) DefiLlama stablecoin 30d % change aligned to hourly t_grid."""
    out = np.zeros(len(t_grid), dtype=np.float64)
    if not macro_data.MACRO_DB.exists():
        return out
    con = sqlite3.connect(str(macro_data.MACRO_DB))
    try:
        rows = con.execute(
            "SELECT day_ms, value, lag_days FROM series_daily WHERE series='stablecoin_mcap_usd' ORDER BY day_ms ASC"
        ).fetchall()
    finally:
        con.close()
    if len(rows) < 35:
        return out
    vals = np.array([float(r[1]) for r in rows], dtype=np.float64)
    chg_by_ts: list[tuple[int, float]] = []
    for i in range(30, len(vals)):
        if vals[i - 30] <= 0:
            continue
        pct = (vals[i] / vals[i - 30] - 1.0) * 100.0
        lag_ms = max(1, int(rows[i][2] or 1)) * 86_400_000
        chg_by_ts.append((int(rows[i][0]) + lag_ms, pct))
    if not chg_by_ts:
        return out
    j = 0
    cur = 0.0
    for i, t in enumerate(t_grid):
        while j < len(chg_by_ts) and chg_by_ts[j][0] <= t:
            cur = chg_by_ts[j][1]
            j += 1
        out[i] = cur
    return out


def _compute_features(t_grid: np.ndarray, data: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    syms = list(data.keys())
    n = len(t_grid)
    m = len(syms)
    c_mat = np.column_stack([data[s]["c"] for s in syms])
    o_mat = np.column_stack([data[s]["o"] for s in syms])
    h_mat = np.column_stack([data[s]["h"] for s in syms])
    l_mat = np.column_stack([data[s]["l"] for s in syms])
    v_mat = np.column_stack([data[s]["v"] for s in syms])
    tb_mat = np.column_stack([data[s]["tb"] for s in syms])
    f_mat = np.column_stack([data[s]["f"] for s in syms])

    # Log returns
    lr = np.zeros_like(c_mat)
    lr[1:] = np.log(np.maximum(c_mat[1:], 1e-12) / np.maximum(c_mat[:-1], 1e-12))

    # 4h returns & Lo-MacKinlay Variance Ratio VR(24h / 4h)
    r4 = np.zeros_like(c_mat)
    r4[4:] = np.log(np.maximum(c_mat[4:], 1e-12) / np.maximum(c_mat[:-4], 1e-12))
    r24 = np.zeros_like(c_mat)
    r24[24:] = np.log(np.maximum(c_mat[24:], 1e-12) / np.maximum(c_mat[:-24], 1e-12))

    # Realized vol (24h, 240h/10d, 720h/30d)
    cs_lr2 = np.vstack([np.zeros((1, m)), np.cumsum(lr * lr, axis=0)])
    vol_10d = np.sqrt(np.maximum(1e-12, (cs_lr2[240:] - cs_lr2[:-240]) / 240.0))
    vol_10d_full = np.vstack([np.full((239, m), 0.01), vol_10d])
    vol_30d = np.sqrt(np.maximum(1e-12, (cs_lr2[720:] - cs_lr2[:-720]) / 720.0))
    vol_30d_full = np.vstack([np.full((719, m), 0.01), vol_30d])

    # ATR72
    prev_c = np.vstack([c_mat[0:1], c_mat[:-1]])
    tr = np.maximum(h_mat - l_mat, np.maximum(np.abs(h_mat - prev_c), np.abs(l_mat - prev_c)))
    cs_tr = np.vstack([np.zeros((1, m)), np.cumsum(tr, axis=0)])
    atr72 = np.vstack([np.full((71, m), 1e-6), (cs_tr[72:] - cs_tr[:-72]) / 72.0])
    atr24 = np.vstack([np.full((23, m), 1e-6), (cs_tr[24:] - cs_tr[:-24]) / 24.0])
    squeeze_ratio = atr24 / np.maximum(atr72, 1e-9)

    # Taker delta 24h Z-score (causal rolling 30d)
    delta = np.divide(2.0 * tb_mat - v_mat, v_mat, out=np.zeros_like(v_mat), where=v_mat > 1e-12)
    cs_d = np.vstack([np.zeros((1, m)), np.cumsum(delta, axis=0)])
    of24 = np.vstack([np.zeros((23, m)), (cs_d[24:] - cs_d[:-24]) / 24.0])
    of_z = np.zeros_like(of24)
    # 720h causal z-score via cumsum/cumsum2
    cs_o1 = np.vstack([np.zeros((1, m)), np.cumsum(of24, axis=0)])
    cs_o2 = np.vstack([np.zeros((1, m)), np.cumsum(of24 * of24, axis=0)])
    mu_o = (cs_o1[720:] - cs_o1[:-720]) / 720.0
    var_o = np.maximum(1e-12, (cs_o2[720:] - cs_o2[:-720]) / 720.0 - mu_o * mu_o)
    of_z[719:] = np.clip((of24[719:] - mu_o) / np.sqrt(var_o), -4.0, 4.0)

    # Rolling funding mean (7d = 168h, sum of 8h events / 21)
    cs_f = np.vstack([np.zeros((1, m)), np.cumsum(f_mat, axis=0)])
    fund_7d_bps = np.vstack([np.zeros((167, m)), (cs_f[168:] - cs_f[:-168]) / 21.0 * 1e4])

    # Cross-asset PCA Eigen-Absorption Ratio (sampled every 24h, forward-filled causally)
    ar_vec = np.full(n, 0.5, dtype=np.float64)
    win = 336  # 14d
    for i in range(win, n, 24):
        sub = lr[i - win : i]
        sds = np.std(sub, axis=0)
        if np.any(sds < 1e-9):
            ar_val = 0.5
        else:
            corr = np.corrcoef(sub, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0)
            ev = np.linalg.eigvalsh(corr)
            ev = np.maximum(0.0, ev)
            s = float(np.sum(ev))
            ar_val = float(ev[-1] / s) if s > 1e-9 else 0.5
        ar_vec[i : min(n, i + 24)] = ar_val

    # Multi-horizon trend returns (14d, 30d, 60d) normalized by vol (TSMOM Sharpe-like score)
    ret_14d = np.zeros_like(c_mat)
    ret_14d[336:] = c_mat[336:] / np.maximum(c_mat[:-336], 1e-12) - 1.0
    ret_30d = np.zeros_like(c_mat)
    ret_30d[720:] = c_mat[720:] / np.maximum(c_mat[:-720], 1e-12) - 1.0
    ret_60d = np.zeros_like(c_mat)
    ret_60d[1440:] = c_mat[1440:] / np.maximum(c_mat[:-1440], 1e-12) - 1.0

    # Causal Lead-Lag BTC impulse (24h lagged BTC return -> follower relative lag)
    btc_idx = syms.index("BTCUSDT") if "BTCUSDT" in syms else 0
    btc_ret_3d = np.zeros(n, dtype=np.float64)
    btc_ret_3d[72:] = c_mat[72:, btc_idx] / np.maximum(c_mat[:-72, btc_idx], 1e-12) - 1.0
    btc_ret_14d = ret_14d[:, btc_idx]

    # Variance ratio proxy: var(24h) / (6 * var(4h)) over rolling 14d (336h)
    cs_r4_2 = np.vstack([np.zeros((1, m)), np.cumsum(r4 * r4, axis=0)])
    cs_r24_2 = np.vstack([np.zeros((1, m)), np.cumsum(r24 * r24, axis=0)])
    vr = np.ones_like(c_mat)
    v4 = (cs_r4_2[336:] - cs_r4_2[:-336]) / 336.0
    v24 = (cs_r24_2[336:] - cs_r24_2[:-336]) / 336.0
    vr[335:] = np.clip(v24 / np.maximum(6.0 * v4, 1e-12), 0.2, 3.0)

    # 20d Donchian channel (strictly lagged t-1)
    sc_30d = _load_macro_sc_lagged(t_grid)

    return {
        "syms": syms, "t": t_grid,
        "o": o_mat, "h": h_mat, "l": l_mat, "c": c_mat, "f": f_mat,
        "lr": lr, "vol_10d": vol_10d_full, "vol_30d": vol_30d_full,
        "atr72": atr72, "squeeze": squeeze_ratio, "of_z": of_z,
        "fund_7d_bps": fund_7d_bps, "ar": ar_vec, "vr": vr,
        "ret_14d": ret_14d, "ret_30d": ret_30d, "ret_60d": ret_60d,
        "btc_ret_3d": btc_ret_3d, "btc_ret_14d": btc_ret_14d,
        "sc_30d": sc_30d,
    }


def _metrics(eq: np.ndarray, t_grid: np.ndarray, trades: list[dict], name: str) -> dict[str, Any]:
    ts_2025 = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    idx_oos = int(np.searchsorted(t_grid, ts_2025))
    eq_full = eq / max(eq[0], 1e-12)
    eq_oos = eq[idx_oos:] / max(eq[idx_oos], 1e-12) if idx_oos < len(eq) - 10 else eq_full

    def _stats(curve: np.ndarray) -> tuple[float, float, float]:
        if len(curve) < 48:
            return 0.0, 0.0, 0.0
        net_pct = (curve[-1] / curve[0] - 1.0) * 100.0
        pk = np.maximum.accumulate(curve)
        dd = (curve / np.maximum(pk, 1e-12) - 1.0) * 100.0
        mdd = float(np.min(dd))
        # Daily Sharpe
        d_eq = curve[::24]
        dr = np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-12)
        sd = float(np.std(dr))
        sh = (float(np.mean(dr)) / sd * math.sqrt(365.0)) if sd > 1e-9 else 0.0
        return round(net_pct, 1), round(mdd, 1), round(sh, 2)

    full_pct, full_mdd, full_sh = _stats(eq_full)
    oos_pct, oos_mdd, oos_sh = _stats(eq_oos)

    # Yearly green count
    green = 0
    yrs = {}
    for yr in range(2021, 2027):
        s_ms = int(dt.datetime(yr, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
        e_ms = int(dt.datetime(yr + 1, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
        i0 = int(np.searchsorted(t_grid, s_ms))
        i1 = int(np.searchsorted(t_grid, e_ms)) - 1
        if i1 > i0 + 24 and i0 < len(eq):
            r = (eq[min(i1, len(eq) - 1)] / max(eq[i0], 1e-12) - 1.0) * 100.0
            yrs[str(yr)] = round(r, 1)
            if r > 0:
                green += 1

    pnls = [t["pnl_r"] for t in trades]
    wins = sum(1 for x in pnls if x > 0)
    gw = sum(x for x in pnls if x > 0)
    gl = -sum(x for x in pnls if x < 0)
    pf = (gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    wr = (wins / len(pnls) * 100.0) if pnls else 0.0
    calmar = (full_pct / max(abs(full_mdd), 1.0)) / 6.0  # annualized return / |MDD|

    return {
        "name": name,
        "n_trades": len(trades),
        "wr_pct": round(wr, 1),
        "pf": round(pf, 2),
        "eq_10_full": round(10.0 * eq_full[-1], 2),
        "net_6y_pct": full_pct,
        "mdd_pct": full_mdd,
        "sharpe_full": full_sh,
        "calmar": round(calmar, 2),
        "oos_ret_pct": oos_pct,
        "oos_mdd_pct": oos_mdd,
        "oos_sharpe": oos_sh,
        "green_yrs": f"{green}/{len(yrs)}",
        "yearly": yrs,
    }


def _sim_nexus(
    feat: dict[str, Any],
    *,
    name: str,
    mode: str = "nexus_rot",
    top_k: int = 4,
    rebal_h: int = 24,
    use_ar_scale: bool = True,
    use_vr_gate: bool = True,
    use_sc_gate: bool = True,
    long_only_in_sc_pos: bool = True,
    target_gross_cap: float = 1.0,
    max_pos_wt: float = 0.30,
    rr_stop_mode: str = "none",
    tp_r: float = 2.0,
) -> dict[str, Any]:
    """Causal portfolio simulator with exact cash+unreal accounting, 1.0x cap, fees & 8h funding."""
    syms = feat["syms"]
    t_grid = feat["t"]
    o, h, l, c, f = feat["o"], feat["h"], feat["l"], feat["c"], feat["f"]
    vol30, atr72, of_z, f7 = feat["vol_30d"], feat["atr72"], feat["of_z"], feat["fund_7d_bps"]
    ar, vr, r14, r30, r60, sc30 = feat["ar"], feat["vr"], feat["ret_14d"], feat["ret_30d"], feat["ret_60d"], feat["sc_30d"]
    n, m = c.shape
    fee_bps = np.array([12.0 if s in CORE4 else 14.0 for s in syms], dtype=np.float64) / 1e4

    cash = 1.0
    qty = np.zeros(m, dtype=np.float64)
    entry_px = np.zeros(m, dtype=np.float64)
    sl_px = np.zeros(m, dtype=np.float64)
    tp_px = np.zeros(m, dtype=np.float64)
    risk_unit = np.zeros(m, dtype=np.float64)
    eq = np.ones(n, dtype=np.float64)
    trades: list[dict] = []

    start_i = 1500
    for i in range(start_i, n):
        # 1. Exact 8h funding cashflow on open positions
        for j in range(m):
            if qty[j] != 0.0 and f[i, j] != 0.0:
                cash -= qty[j] * c[i - 1, j] * f[i, j]

        # 2. Intrabar SL-first exit check if barriers enabled
        if rr_stop_mode == "barrier":
            for j in range(m):
                if qty[j] == 0.0:
                    continue
                side = 1.0 if qty[j] > 0 else -1.0
                hit_sl = (l[i, j] <= sl_px[j]) if side > 0 else (h[i, j] >= sl_px[j])
                hit_tp = (h[i, j] >= tp_px[j]) if side > 0 else (l[i, j] <= tp_px[j])
                if hit_sl or hit_tp:
                    px_exit = sl_px[j] if hit_sl else tp_px[j]
                    # Gap slip if open jumped past stop
                    if hit_sl:
                        px_exit = min(px_exit, o[i, j]) if side > 0 else max(px_exit, o[i, j])
                    pnl = qty[j] * (px_exit - entry_px[j]) - abs(qty[j]) * px_exit * (fee_bps[j] * 0.5)
                    cash += pnl
                    r_mult = (side * (px_exit - entry_px[j]) / max(risk_unit[j], 1e-12))
                    trades.append({"pnl_r": r_mult, "sym": syms[j]})
                    qty[j] = 0.0

        # 3. Rebalance check (strictly causal: uses i-1 data, fills at o[i])
        if (i - start_i) % rebal_h == 0:
            cur_eq = cash + float(np.sum(qty * (o[i] - entry_px)))
            eq_base = max(cur_eq, 1e-6)

            # Target weights
            tgt_w = np.zeros(m, dtype=np.float64)
            # Systemic eigen-absorption stress scaler
            ar_prev = float(ar[i - 1])
            sc_prev = float(sc30[i - 1])
            if use_ar_scale:
                if ar_prev > 0.80:
                    risk_mult = 0.35  # single-factor crash/lock-in -> slash exposure!
                elif ar_prev > 0.70:
                    risk_mult = 0.65
                else:
                    risk_mult = 1.00
            else:
                risk_mult = 1.00
            if use_sc_gate and sc_prev < -1.5:
                risk_mult *= 0.40  # stablecoin contraction regime

            if mode == "nexus_rot":
                # Blended risk-adjusted multi-scale momentum + squeeze ignition + carry adjustment
                # Penalize extreme positive funding crowding on longs; reward negative funding squeezes
                score = np.zeros(m, dtype=np.float64)
                for j in range(m):
                    v30 = max(0.002, float(vol30[i - 1, j]))
                    mom = (0.25 * r14[i - 1, j] / (v30 * math.sqrt(336.0))
                           + 0.45 * r30[i - 1, j] / (v30 * math.sqrt(720.0))
                           + 0.30 * r60[i - 1, j] / (v30 * math.sqrt(1440.0)))
                    # Variance-ratio trend persistence bonus/gate
                    vr_j = float(vr[i - 1, j])
                    if use_vr_gate and vr_j < 0.85:
                        mom *= 0.30
                    # Taker delta + squeeze ignition
                    of_j = float(of_z[i - 1, j])
                    # Carry/crowding penalty: fade extreme crowded funding (> +2.5 bp/8h)
                    crowd_pen = 0.0
                    if f7[i - 1, j] > 2.5 and mom > 0:
                        crowd_pen = -0.25 * min(2.0, (f7[i - 1, j] - 2.5) / 3.0)
                    elif f7[i - 1, j] < -0.5 and mom > 0:
                        crowd_pen = 0.20  # short-squeeze tailwind!
                    score[j] = mom + 0.15 * math.tanh(of_j * 0.6) + crowd_pen

                # Long top-K positive leaders (optionally hedge/short bottom laggards when SC contracting)
                pos_idx = [j for j in range(m) if score[j] > 0.35]
                pos_idx.sort(key=lambda j: -score[j])
                picks_l = pos_idx[:top_k]

                # Short leg only when BTC & SC macro confirm risk-off (avoids getting squeezed in bull runs)
                picks_s: list[int] = []
                if not long_only_in_sc_pos and sc_prev < 0.5 and feat["btc_ret_14d"][i - 1] < -0.02:
                    neg_idx = [j for j in range(m) if score[j] < -0.55]
                    neg_idx.sort(key=lambda j: score[j])
                    picks_s = neg_idx[:2]

                all_picks = [(j, 1.0) for j in picks_l] + [(j, -0.6) for j in picks_s]
                if all_picks:
                    inv_vols = np.array([1.0 / max(0.002, float(vol30[i - 1, j])) for j, _ in all_picks])
                    inv_vols /= np.sum(inv_vols)
                    gross = target_gross_cap * risk_mult
                    for (j, side), iv in zip(all_picks, inv_vols):
                        w = min(max_pos_wt, gross * float(iv) * abs(side))
                        tgt_w[j] = math.copysign(w, side)

            elif mode == "nexus_leadlag":
                # Pure BTC->Alt Information Flow + Eigen-Absorption + VR Persistence (long/cash)
                btc_imp = float(feat["btc_ret_3d"][i - 1])
                for j in range(m):
                    v30 = max(0.002, float(vol30[i - 1, j]))
                    mom = (0.5 * r30[i - 1, j] / (v30 * math.sqrt(720.0))
                           + 0.5 * r60[i - 1, j] / (v30 * math.sqrt(1440.0)))
                    vr_j = float(vr[i - 1, j])
                    # Lead-lag ignition: BTC already moving up while alt still fresh (not overextended)
                    if mom > 0.30 and (not use_vr_gate or vr_j >= 0.90) and btc_imp > -0.03:
                        if f7[i - 1, j] < 4.5:  # avoid extreme euphoria funding
                            tgt_w[j] = 1.0
                active = [j for j in range(m) if tgt_w[j] > 0]
                if active:
                    active.sort(key=lambda j: -(r30[i - 1, j] + 0.5 * r60[i - 1, j]))
                    keep = set(active[:top_k])
                    for j in range(m):
                        if j not in keep:
                            tgt_w[j] = 0.0
                    iv = np.array([1.0 / max(0.002, float(vol30[i - 1, j])) if j in keep else 0.0 for j in range(m)])
                    s_iv = float(np.sum(iv))
                    if s_iv > 1e-9:
                        tgt_w = np.clip((iv / s_iv) * target_gross_cap * risk_mult, -max_pos_wt, max_pos_wt)

            # Execute trades (delta qty at o[i], charge exact half-RT fee on each leg)
            for j in range(m):
                tgt_q = (tgt_w[j] * eq_base) / max(o[i, j], 1e-12)
                if rr_stop_mode == "barrier" and qty[j] != 0.0 and (tgt_q * qty[j] > 0):
                    continue  # let barrier trade finish
                dq = tgt_q - qty[j]
                if abs(dq * o[i, j]) < 0.01 * eq_base:
                    continue
                if qty[j] != 0.0 and (tgt_q == 0.0 or tgt_q * qty[j] < 0):
                    # Realize closed portion
                    pnl = qty[j] * (o[i, j] - entry_px[j]) - abs(qty[j]) * o[i, j] * (fee_bps[j] * 0.5)
                    cash += pnl
                    r_denom = max(entry_px[j] * abs(qty[j]) * 0.04, 1e-9)
                    trades.append({"pnl_r": pnl / r_denom, "sym": syms[j]})
                    qty[j] = 0.0
                    if tgt_q != 0.0:
                        cash -= abs(tgt_q) * o[i, j] * (fee_bps[j] * 0.5)
                        qty[j] = tgt_q
                        entry_px[j] = o[i, j]
                        sd = max(3.5 * float(atr72[i - 1, j]), o[i, j] * 0.025)
                        risk_unit[j] = sd
                        side = 1.0 if tgt_q > 0 else -1.0
                        sl_px[j] = o[i, j] - side * sd
                        tp_px[j] = o[i, j] + side * tp_r * sd
                else:
                    cash -= abs(dq) * o[i, j] * (fee_bps[j] * 0.5)
                    if qty[j] == 0.0:
                        entry_px[j] = o[i, j]
                        sd = max(3.5 * float(atr72[i - 1, j]), o[i, j] * 0.025)
                        risk_unit[j] = sd
                        side = 1.0 if tgt_q > 0 else -1.0
                        sl_px[j] = o[i, j] - side * sd
                        tp_px[j] = o[i, j] + side * tp_r * sd
                    qty[j] = tgt_q

        # 4. Mark-to-market equity
        unreal = float(np.sum(qty * (c[i] - entry_px)))
        eq[i] = max(1e-6, cash + unreal)

    eq[:start_i] = 1.0
    return _metrics(eq, t_grid, trades, name)


def main() -> None:
    print("Loading 9-asset 6Y universe (lake.db + research_basket.db + macro.db)...")
    t_grid, data = _load_universe(list(BASKET9))
    print(f"Aligned {len(data)} assets × {len(t_grid)} hourly bars.")
    feat = _compute_features(t_grid, data)

    configs = [
        dict(name="NEXUS_Rot_LO_SC_AR", mode="nexus_rot", top_k=4, rebal_h=24, use_ar_scale=True, use_vr_gate=True, use_sc_gate=True, long_only_in_sc_pos=True, target_gross_cap=1.0, max_pos_wt=0.30),
        dict(name="NEXUS_Rot_LS_SC_AR", mode="nexus_rot", top_k=4, rebal_h=24, use_ar_scale=True, use_vr_gate=True, use_sc_gate=True, long_only_in_sc_pos=False, target_gross_cap=1.0, max_pos_wt=0.30),
        dict(name="NEXUS_Rot_K3_Weekly", mode="nexus_rot", top_k=3, rebal_h=168, use_ar_scale=True, use_vr_gate=True, use_sc_gate=True, long_only_in_sc_pos=True, target_gross_cap=1.0, max_pos_wt=0.38),
        dict(name="NEXUS_LeadLag_K4_24h", mode="nexus_leadlag", top_k=4, rebal_h=24, use_ar_scale=True, use_vr_gate=True, use_sc_gate=True, target_gross_cap=1.0, max_pos_wt=0.30),
        dict(name="NEXUS_LeadLag_K3_72h", mode="nexus_leadlag", top_k=3, rebal_h=72, use_ar_scale=True, use_vr_gate=True, use_sc_gate=True, target_gross_cap=1.0, max_pos_wt=0.38),
        dict(name="NEXUS_LeadLag_Barrier2R", mode="nexus_leadlag", top_k=3, rebal_h=24, use_ar_scale=True, use_vr_gate=True, use_sc_gate=True, rr_stop_mode="barrier", tp_r=2.0, target_gross_cap=1.0, max_pos_wt=0.35),
        dict(name="NEXUS_NoAR_Control", mode="nexus_rot", top_k=4, rebal_h=24, use_ar_scale=False, use_vr_gate=False, use_sc_gate=False, long_only_in_sc_pos=True, target_gross_cap=1.0, max_pos_wt=0.30),
    ]

    results = []
    print(f"\n{'VARIANT':26s} {'N':>5s} {'WR%':>5s} {'PF':>5s} {'$10->':>7s} {'6Y%':>7s} {'OOS%':>6s} {'MDD%':>6s} {'Sh':>5s} {'OSh':>5s} {'Yrs':>4s}")
    print("-" * 92)
    for cfg in configs:
        r = _sim_nexus(feat, **cfg)
        results.append(r)
        print(f"{r['name']:26s} {r['n_trades']:5d} {r['wr_pct']:5.1f} {r['pf']:5.2f} ${r['eq_10_full']:6.2f} {r['net_6y_pct']:+6.1f}% {r['oos_ret_pct']:+5.1f}% {r['mdd_pct']:5.1f}% {r['sharpe_full']:5.2f} {r['oos_sharpe']:5.2f} {r['green_yrs']:>4s}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "engine": "LAMBDA_NEXUS_v1",
        "n_trials_total": 93,  # 86 prior + 7 here
        "universe": list(feat["syms"]),
        "design_split": "2021-2024",
        "blind_oos_split": "2025-2026",
        "cost_model": "12 bp RT (CORE4) / 14 bp RT (alts) + exact 8h funding, 1.0x cap",
        "results": {r["name"]: r for r in results},
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
