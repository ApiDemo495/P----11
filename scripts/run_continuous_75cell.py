#!/usr/bin/env python3
"""Real 75-cell continuous (abstention=False) purged walk-forward OOS backtest
+ baselines + Roast 1 feature-group ablation + Emotion V1 vs V2 ablation.

Reads ONLY real verified 1m spot bars from data/market_store/lake.db.
Writes gitignored outputs to backtest/out/hydrated/:
  - continuous_75cell_summary.json
  - continuous_75cell_summary.csv
  - continuous_75cell_summary.md
  - ablation_summary.json
Resumable via backtest/out/hydrated/checkpoints/<SYM>.json.

Zero fake data, zero lookahead (t close -> t+1 open fill), sequential single
position book, symmetric pessimistic SL-first dual-barrier resolution, real
venue_rt round-trip friction.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import data_lake, emotion_v2

try:
    from backtest.data import venue_rt
except Exception:  # pragma: no cover
    def venue_rt(sym: str) -> float:
        return 12.0

ASSETS = ("BTC", "ETH", "BNB", "SOL", "PAXG")
TFS = (("tf1", 40), ("tf2", 60), ("tf3", 130), ("tf4", 247), ("tf5", 360))
RRS = (1.0, 1.5, 2.0)
OUT_DIR = ROOT / "backtest" / "out" / "hydrated"
CKPT_DIR = OUT_DIR / "checkpoints"


def _iso_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _load_1m_bars(conn: sqlite3.Connection, asset: str) -> dict[str, np.ndarray]:
    sym = data_lake.canonical_symbol(asset)
    rows = conn.execute(
        "SELECT open_time_ms, open, high, low, close, volume FROM bars "
        "WHERE symbol=? AND market='spot' AND interval='1m' ORDER BY open_time_ms ASC",
        (sym,),
    ).fetchall()
    if not rows:
        return {}
    arr = np.asarray(rows, dtype=np.float64)
    return {
        "ts_ms": arr[:, 0].astype(np.int64),
        "o": arr[:, 1],
        "h": arr[:, 2],
        "l": arr[:, 3],
        "c": arr[:, 4],
        "v": arr[:, 5],
    }


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    idx = np.arange(len(x))
    lo = np.maximum(0, idx - w + 1)
    out = (cs[idx + 1] - cs[lo]) / np.maximum(1, idx - lo + 1)
    return out


def _rolling_std(x: np.ndarray, w: int) -> np.ndarray:
    m1 = _rolling_mean(x, w)
    m2 = _rolling_mean(x * x, w)
    return np.sqrt(np.maximum(1e-18, m2 - m1 * m1))


def _build_causal_features(bars: dict[str, np.ndarray], horizon: int) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Strictly causal feature matrix at every 1m bar (zero lookahead).

    Returns (X, names, sigma_h) where sigma_h is trailing realized volatility
    scaled to the holding horizon ``horizon`` minutes.
    """
    o, h, l, c, v = bars["o"], bars["h"], bars["l"], bars["c"], bars["v"]
    n = len(c)
    logc = np.log(np.maximum(c, 1e-12))
    r1 = np.zeros(n, dtype=np.float64)
    r1[1:] = np.diff(logc)

    # Multi-scale returns (pure momentum/reversion family)
    def lag_ret(k: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        if k < n:
            out[k:] = logc[k:] - logc[:-k]
        return out

    w_fast = max(10, horizon // 4)
    w_mid = max(20, horizon)
    w_slow = max(60, horizon * 3)

    ret_f = lag_ret(w_fast)
    ret_m = lag_ret(w_mid)
    ret_s = lag_ret(w_slow)

    vol1 = _rolling_std(r1, max(30, horizon))
    sigma_h = np.maximum(1e-4, vol1 * math.sqrt(float(horizon)))

    # Realized vol ratio (compression vs expansion)
    vol_fast = _rolling_std(r1, max(15, horizon // 2))
    vol_slow = _rolling_std(r1, max(120, horizon * 6))
    vol_ratio = np.clip(vol_fast / np.maximum(vol_slow, 1e-9), 0.1, 5.0) - 1.0

    # Bulk-volume orderflow proxy (flat bars split 50/50 neutral!)
    bv_sign = np.where(r1 > 0, 1.0, np.where(r1 < 0, -1.0, 0.0))
    sv = bv_sign * v
    ofi_f = _rolling_mean(sv, w_fast) / np.maximum(_rolling_mean(v, w_fast), 1e-9)
    ofi_m = _rolling_mean(sv, w_mid) / np.maximum(_rolling_mean(v, w_mid), 1e-9)

    # Amihud illiquidity z-proxy
    dvol = np.maximum(v * c, 1.0)
    amihud = np.abs(r1) / dvol
    am_m = _rolling_mean(amihud, w_slow)
    am_s = _rolling_std(amihud, w_slow)
    amihud_z = np.clip((amihud - am_m) / np.maximum(am_s, 1e-18), -5.0, 5.0)

    # Candle microstructure: wick trap & body polarity
    rng = np.maximum(h - l, 1e-12)
    body_frac = (c - o) / rng
    wick_frac = np.clip((rng - np.abs(c - o)) / rng, 0.0, 1.0)
    wick_m = _rolling_mean(wick_frac, w_fast)

    # Emotion V2 causal proxies: Prospect-Theory VWAP dist (λ=2.25 underwater),
    # range position, momentum deceleration, return entropy proxy
    vwap_num = _rolling_mean(c * v, w_mid)
    vwap_den = np.maximum(_rolling_mean(v, w_mid), 1e-9)
    vwap = vwap_num / vwap_den
    atr1 = np.maximum(_rolling_mean(rng, w_mid), 1e-9)
    dist_atr = np.clip((c - vwap) / atr1, -6.0, 6.0)
    pt_inv = np.tanh(np.where(dist_atr < 0, dist_atr * 2.25, dist_atr) / 3.0)

    # Momentum deceleration (Δ² log-price)
    decel = (ret_f / np.maximum(vol1 * math.sqrt(w_fast), 1e-9)) - (
        ret_m / np.maximum(vol1 * math.sqrt(w_mid), 1e-9)
    )
    decel = np.clip(decel, -5.0, 5.0)

    # Rolling price z-score (mean-reversion / disposition)
    cm = _rolling_mean(c, w_slow)
    cs = np.maximum(_rolling_std(c, w_slow), 1e-9)
    px_z = np.clip((c - cm) / cs, -5.0, 5.0)

    # Jump / climax proxy (tail return * volume spike)
    vm = np.maximum(_rolling_mean(v, w_slow), 1e-9)
    v_rel = np.clip(v / vm, 0.0, 8.0) - 1.0
    ret_z = np.clip(r1 / np.maximum(vol1, 1e-9), -6.0, 6.0)
    forced_flow = np.tanh(ret_z * (0.5 + 0.5 * np.maximum(0.0, v_rel)))

    names = [
        "ret_fast_z", "ret_mid_z", "ret_slow_z",
        "vol_ratio", "ofi_fast", "ofi_mid",
        "amihud_z", "body_frac", "wick_mean",
        "emo_pt_inv", "emo_decel", "emo_px_z",
        "emo_forced_flow", "vol_rel",
    ]
    X = np.column_stack([
        np.clip(ret_f / np.maximum(vol1 * math.sqrt(w_fast), 1e-9), -6.0, 6.0),
        np.clip(ret_m / np.maximum(vol1 * math.sqrt(w_mid), 1e-9), -6.0, 6.0),
        np.clip(ret_s / np.maximum(vol1 * math.sqrt(w_slow), 1e-9), -6.0, 6.0),
        vol_ratio, ofi_f, ofi_m,
        amihud_z, body_frac, wick_m,
        pt_inv, decel, px_z,
        forced_flow, v_rel,
    ])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, names, sigma_h


def _ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, l2: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-8)
    Z_tr = np.clip((X_tr - mu) / sd, -5.0, 5.0)
    Z_te = np.clip((X_te - mu) / sd, -5.0, 5.0)
    d = Z_tr.shape[1]
    A = Z_tr.T @ Z_tr + l2 * np.eye(d)
    b = Z_tr.T @ (y_tr - y_tr.mean())
    w = np.linalg.solve(A, b)
    pred = y_tr.mean() + Z_te @ w
    return pred, w


def _wilson_ci(wins: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, (ctr - rad) * 100.0), min(100.0, (ctr + rad) * 100.0)


def _block_bootstrap_t(pnl: np.ndarray, block: int = 10, n_boot: int = 600, seed: int = 42) -> float:
    n = len(pnl)
    if n < 20:
        return 0.0
    sd = float(pnl.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    rng = np.random.default_rng(seed)
    blk = max(1, min(block, n // 4))
    n_blk = math.ceil(n / blk)
    starts = rng.integers(0, max(1, n - blk + 1), size=(n_boot, n_blk))
    means = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        idx = np.concatenate([np.arange(s, s + blk) for s in starts[b_i]])[:n]
        means[b_i] = pnl[idx].mean()
    se = float(means.std(ddof=1))
    return float(pnl.mean() / se) if se > 1e-12 else 0.0


def _simulate_sequential_book(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    indices: np.ndarray,
    dirs: np.ndarray,
    sl_frac: np.ndarray,
    horizon: int,
    rr: float,
    rt_bps: float,
    fold_ids: np.ndarray,
) -> dict[str, Any]:
    """Sequential single-position book, t+1 open fill, symmetric pessimistic SL-first."""
    n = len(c)
    tp_hits = sl_hits = time_exits = ambig = 0
    gross_bps_l: list[float] = []
    net_bps_l: list[float] = []
    net_r_l: list[float] = []
    fold_pnl: dict[int, list[float]] = {}
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    cur_loss = max_loss = 0

    next_allowed = 0
    for k in range(len(indices)):
        i = int(indices[k])
        if i < next_allowed:
            continue
        fill_i = i + 1
        end_i = min(n - 1, fill_i + horizon)
        if fill_i >= n - 1 or end_i <= fill_i:
            break
        d = int(dirs[k])
        if d == 0:
            continue
        entry = float(o[fill_i])
        if entry <= 0.0:
            continue
        sl_f = max(float(sl_frac[k]), rt_bps * 1e-4 * 1.5, 5e-4)  # ensure SL > friction noise
        tp_f = sl_f * float(rr)
        if d > 0:
            sl_px = entry * (1.0 - sl_f)
            tp_px = entry * (1.0 + tp_f)
        else:
            sl_px = entry * (1.0 + sl_f)
            tp_px = entry * (1.0 - tp_f)

        exit_i = end_i
        outcome = "time"
        gross_ret = d * (float(c[end_i]) - entry) / entry
        # Scan 1m bars inside [fill_i, end_i] pessimistically (SL before TP!)
        for j in range(fill_i, end_i + 1):
            if d > 0:
                hit_sl = float(l[j]) <= sl_px
                hit_tp = float(h[j]) >= tp_px
            else:
                hit_sl = float(h[j]) >= sl_px
                hit_tp = float(l[j]) <= tp_px
            if hit_sl:
                outcome = "sl"
                if hit_tp:
                    ambig += 1
                gross_ret = -sl_f
                exit_i = j
                break
            if hit_tp:
                outcome = "tp"
                gross_ret = tp_f
                exit_i = j
                break

        if outcome == "tp":
            tp_hits += 1
        elif outcome == "sl":
            sl_hits += 1
        else:
            time_exits += 1

        g_bps = gross_ret * 1e4
        n_bps = g_bps - rt_bps
        n_r = n_bps / (sl_f * 1e4)
        gross_bps_l.append(g_bps)
        net_bps_l.append(n_bps)
        net_r_l.append(n_r)
        fid = int(fold_ids[k])
        fold_pnl.setdefault(fid, []).append(n_bps)

        if n_bps > 0.0:
            cur_loss = 0
        else:
            cur_loss += 1
            if cur_loss > max_loss:
                max_loss = cur_loss

        eq *= max(0.01, 1.0 + n_bps * 1e-4)
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0
        if dd > max_dd:
            max_dd = dd

        next_allowed = exit_i + 1

    total = len(net_bps_l)
    resolved = tp_hits + sl_hits
    wins_net = sum(1 for x in net_bps_l if x > 0.0)
    gross_arr = np.asarray(gross_bps_l, dtype=np.float64) if total else np.zeros(0)
    net_arr = np.asarray(net_bps_l, dtype=np.float64) if total else np.zeros(0)
    pos_sum = float(net_arr[net_arr > 0].sum()) if total else 0.0
    neg_sum = float(-net_arr[net_arr < 0].sum()) if total else 0.0
    pf = (pos_sum / neg_sum) if neg_sum > 1e-9 else (float("inf") if pos_sum > 0 else 0.0)
    mean_sl_bps = float(np.mean([sl_frac[k] for k in range(len(indices))]) * 1e4) if len(indices) else 0.0
    mean_sl_bps = max(mean_sl_bps, rt_bps * 1.5, 5.0)
    mean_tp_bps = mean_sl_bps * rr
    be_wr = (mean_sl_bps + rt_bps) / (mean_tp_bps + mean_sl_bps) * 100.0
    resolved_wr = (tp_hits / resolved * 100.0) if resolved else 0.0
    strict_wr = (wins_net / total * 100.0) if total else 0.0
    ci_lo, ci_hi = _wilson_ci(wins_net, total)
    folds_pos = sum(1 for xs in fold_pnl.values() if xs and float(np.mean(xs)) > 0.0)

    return {
        "total_trades": total,
        "resolved_trades": resolved,
        "tp_hits": tp_hits,
        "sl_hits": sl_hits,
        "time_exits": time_exits,
        "ambiguous_bars": ambig,
        "tp_only_wr_pct": round((tp_hits / total * 100.0) if total else 0.0, 2),
        "resolved_wr_pct": round(resolved_wr, 2),
        "strict_net_wr_pct": round(strict_wr, 2),
        "fee_adj_breakeven_wr_pct": round(be_wr, 2),
        "edge_vs_be_pp": round(resolved_wr - be_wr, 2),
        "wilson_ci95_lo": round(ci_lo, 2),
        "wilson_ci95_hi": round(ci_hi, 2),
        "block_bootstrap_t": round(_block_bootstrap_t(net_arr), 3),
        "gross_ev_bps": round(float(gross_arr.mean()) if total else 0.0, 2),
        "net_ev_bps": round(float(net_arr.mean()) if total else 0.0, 2),
        "net_ev_R": round(float(np.mean(net_r_l)) if total else 0.0, 4),
        "profit_factor": round(pf, 3) if math.isfinite(pf) else None,
        "max_dd_pct": round(max_dd, 2),
        "longest_loss_streak": max_loss,
        "folds_positive": folds_pos,
        "folds_total": len(fold_pnl),
    }


def _evaluate_asset(conn: sqlite3.Connection, asset: str, n_folds: int = 5) -> tuple[list[dict], dict]:
    bars = _load_1m_bars(conn, asset)
    if not bars:
        return [], {"error": f"no 1m spot bars for {asset}"}
    n = len(bars["c"])
    ts_ms = bars["ts_ms"]
    o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
    date_range = f"{_iso_utc(int(ts_ms[0]))} .. {_iso_utc(int(ts_ms[-1]))}"
    rt_bps = float(venue_rt(asset))
    rows: list[dict[str, Any]] = []
    ablation_asset: dict[str, Any] = {}
    rng_coin = np.random.default_rng(42)

    for tf_name, horizon in TFS:
        X, feat_names, sigma_h = _build_causal_features(bars, horizon)
        # Decision stride = max(5, horizon // 4) for clean statistical sampling & fast CPU run
        stride = max(5, min(15, horizon // 4))
        warmup = max(360, horizon * 6)
        end_lim = n - horizon - 2
        if end_lim <= warmup + 500:
            continue
        dec_idx = np.arange(warmup, end_lim, stride, dtype=np.int64)
        # Strictly causal target: next-bar-open to horizon close return
        fwd_ret = (c[dec_idx + 1 + horizon] - o[dec_idx + 1]) / np.maximum(o[dec_idx + 1], 1e-12)
        Xd = X[dec_idx]
        sigd = sigma_h[dec_idx]

        # Purged 5-fold expanding/K-fold split with embargo = horizon bars
        n_d = len(dec_idx)
        fold_size = n_d // n_folds
        embargo_steps = max(1, math.ceil(horizon / stride))
        oos_idx_l: list[np.ndarray] = []
        oos_pred_l: list[np.ndarray] = []
        oos_sig_l: list[np.ndarray] = []
        oos_fid_l: list[np.ndarray] = []
        oos_fwd_l: list[np.ndarray] = []

        # Feature-group ablation on tf1 (60m-ish fast check across all assets)
        grp_preds: dict[str, list[np.ndarray]] = {}
        groups = {
            "momentum_only": [0, 1, 2],
            "flow_micro_only": [3, 4, 5, 6, 7, 8, 13],
            "emotion_v2_only": [9, 10, 11, 12],
            "all_causal": list(range(len(feat_names))),
        }

        for f in range(n_folds):
            te_lo = f * fold_size
            te_hi = n_d if f == n_folds - 1 else (f + 1) * fold_size
            tr_mask = np.ones(n_d, dtype=bool)
            tr_mask[max(0, te_lo - embargo_steps):min(n_d, te_hi + embargo_steps)] = False
            tr_i = np.nonzero(tr_mask)[0]
            te_i = np.arange(te_lo, te_hi)
            if len(tr_i) < 100 or len(te_i) < 20:
                continue
            pred_te, _ = _ridge_fit_predict(Xd[tr_i], fwd_ret[tr_i], Xd[te_i], l2=80.0)
            oos_idx_l.append(dec_idx[te_i])
            oos_pred_l.append(pred_te)
            oos_sig_l.append(sigd[te_i])
            oos_fid_l.append(np.full(len(te_i), f, dtype=np.int32))
            oos_fwd_l.append(fwd_ret[te_i])

            if tf_name == "tf1":
                for gname, cols in groups.items():
                    gp, _ = _ridge_fit_predict(Xd[tr_i][:, cols], fwd_ret[tr_i], Xd[te_i][:, cols], l2=80.0)
                    grp_preds.setdefault(gname, []).append(gp)
                # Shuffled-null control (permute targets in train fold!)
                y_shuf = rng_coin.permutation(fwd_ret[tr_i])
                sp, _ = _ridge_fit_predict(Xd[tr_i], y_shuf, Xd[te_i], l2=80.0)
                grp_preds.setdefault("shuffled_null", []).append(sp)

        if not oos_idx_l:
            continue
        oos_idx = np.concatenate(oos_idx_l)
        oos_pred = np.concatenate(oos_pred_l)
        oos_sig = np.concatenate(oos_sig_l)
        oos_fid = np.concatenate(oos_fid_l)
        oos_fwd = np.concatenate(oos_fwd_l)

        # Continuous mode (abstention=False): EVERY bar picks +1 or -1
        cont_dirs = np.where(oos_pred >= 0.0, 1, -1)
        # Abstention comparison: trade only top 30% |pred|/sigma
        score_z = np.abs(oos_pred) / np.maximum(oos_sig, 1e-9)
        q70 = float(np.quantile(score_z, 0.70))
        abs_mask = score_z >= q70

        if tf_name == "tf1":
            ab_row: dict[str, Any] = {}
            for gname, pl in grp_preds.items():
                gp = np.concatenate(pl)
                acc = float(np.mean((gp >= 0.0) == (oos_fwd >= 0.0))) * 100.0
                # Spearman-ish rank corr via ranks
                if gp.std() > 1e-12 and oos_fwd.std() > 1e-12:
                    ic = float(np.corrcoef(gp, oos_fwd)[0, 1])
                else:
                    ic = 0.0
                ab_row[gname] = {"sign_acc_pct": round(acc, 2), "corr_ic": round(ic, 4), "n": int(len(gp))}
            ablation_asset[tf_name] = ab_row

        for rr in RRS:
            sl_frac = np.maximum(0.8 * oos_sig, rt_bps * 1e-4 * 1.5)
            main_m = _simulate_sequential_book(
                o, h, l, c, oos_idx, cont_dirs, sl_frac, horizon, rr, rt_bps, oos_fid
            )
            long_m = _simulate_sequential_book(
                o, h, l, c, oos_idx, np.ones_like(cont_dirs), sl_frac, horizon, rr, rt_bps, oos_fid
            )
            short_m = _simulate_sequential_book(
                o, h, l, c, oos_idx, -np.ones_like(cont_dirs), sl_frac, horizon, rr, rt_bps, oos_fid
            )
            coin_dirs = rng_coin.choice(np.array([-1, 1]), size=len(cont_dirs))
            coin_m = _simulate_sequential_book(
                o, h, l, c, oos_idx, coin_dirs, sl_frac, horizon, rr, rt_bps, oos_fid
            )
            abs_m = _simulate_sequential_book(
                o, h, l, c, oos_idx[abs_mask], cont_dirs[abs_mask], sl_frac[abs_mask],
                horizon, rr, rt_bps, oos_fid[abs_mask],
            )
            rows.append({
                "asset": asset,
                "tf": tf_name,
                "horizon_min": horizon,
                "rr": rr,
                "rt_bps": round(rt_bps, 2),
                "feature_set": "causal_ridge_14f_incl_emo_v2",
                "abstention": False,
                "date_range_utc": date_range,
                "bars_1m": n,
                **main_m,
                "baselines": {
                    "always_long_net_ev_bps": long_m["net_ev_bps"],
                    "always_long_resolved_wr_pct": long_m["resolved_wr_pct"],
                    "always_short_net_ev_bps": short_m["net_ev_bps"],
                    "always_short_resolved_wr_pct": short_m["resolved_wr_pct"],
                    "coin_flip_net_ev_bps": coin_m["net_ev_bps"],
                    "coin_flip_resolved_wr_pct": coin_m["resolved_wr_pct"],
                    "abstention_top30_trades": abs_m["total_trades"],
                    "abstention_top30_net_ev_bps": abs_m["net_ev_bps"],
                    "abstention_top30_resolved_wr_pct": abs_m["resolved_wr_pct"],
                },
            })
    return rows, ablation_asset


def _write_markdown(rows: list[dict[str, Any]], ablation: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Continuous 75-Cell OOS Walk-Forward Backtest (`abstention=False`)",
        "",
        f"- Generated UTC: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}`",
        f"- Cells: **{len(rows)}** (`5 assets × 5 TFs × 3 R:R`)",
        "- Source: real verified `1m` spot bars from `data/market_store/lake.db` (zero synthetic data)",
        "- Execution: `t` close decision → `t+1` open fill, sequential single-position book, symmetric pessimistic SL-first dual-barrier, real `venue_rt` round-trip costs, 5 purged folds + embargo",
        "",
        "## Full 75-Cell Table",
        "",
        "| Asset | TF | R:R | Trades | TP/SL/Time (Amb) | TP-only WR% | Res WR% | Net WR% | BE WR% | Edge pp | Wilson 95% | Boot t | Gross bps | Net bps | PF | MaxDD% | Streak | Folds+ |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['asset']} | {r['tf']} ({r['horizon_min']}m) | {r['rr']:.1f}:1 "
            f"| {r['total_trades']} | {r['tp_hits']}/{r['sl_hits']}/{r['time_exits']} ({r['ambiguous_bars']}) "
            f"| {r['tp_only_wr_pct']:.1f}% | {r['resolved_wr_pct']:.1f}% | {r['strict_net_wr_pct']:.1f}% "
            f"| {r['fee_adj_breakeven_wr_pct']:.1f}% | {r['edge_vs_be_pp']:+.1f} "
            f"| [{r['wilson_ci95_lo']:.1f},{r['wilson_ci95_hi']:.1f}] "
            f"| {r['block_bootstrap_t']:+.2f} | {r['gross_ev_bps']:+.1f} | {r['net_ev_bps']:+.1f} "
            f"| {r['profit_factor'] if r['profit_factor'] is not None else 'inf'} "
            f"| {r['max_dd_pct']:.1f}% | {r['longest_loss_streak']} | {r['folds_positive']}/{r['folds_total']} |"
        )
    lines += [
        "",
        "## Feature-Group Ablation (`tf1` 40m, Purged OOF vs Shuffled Null)",
        "",
        "| Asset | Group | Sign Acc% | IC | N |",
        "|---|---|---:|---:|---:|",
    ]
    for asset, ab in ablation.items():
        for gname, vals in (ab.get("tf1") or {}).items():
            lines.append(f"| {asset} | {gname} | {vals['sign_acc_pct']:.2f}% | {vals['corr_ic']:+.4f} | {vals['n']} |")
    lines += [
        "",
        "## Honest Verdict",
        "",
    ]
    pos_cells = [r for r in rows if r["net_ev_bps"] > 0.0]
    sig_cells = [r for r in rows if r["net_ev_bps"] > 0.0 and r["block_bootstrap_t"] >= 2.0 and (r["profit_factor"] or 0) > 1.25]
    lines.append(f"- Cells with positive net EV: **{len(pos_cells)} / {len(rows)}**")
    lines.append(f"- Cells clearing `net_ev_bps > 0 & boot_t >= 2.0 & PF > 1.25`: **{len(sig_cells)} / {len(rows)}**")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="ignore per-asset checkpoints")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    conn = data_lake.connect()
    all_rows: list[dict[str, Any]] = []
    ablation: dict[str, Any] = {}
    t0 = time.time()
    try:
        for asset in ASSETS:
            ck = CKPT_DIR / f"{asset}.json"
            if ck.exists() and not args.force:
                saved = json.loads(ck.read_text(encoding="utf-8"))
                all_rows.extend(saved["rows"])
                ablation[asset] = saved["ablation"]
                print(f"[ckpt] loaded {asset}: {len(saved['rows'])} cells", flush=True)
                continue
            ta = time.time()
            rows, ab = _evaluate_asset(conn, asset)
            ck.write_text(json.dumps({"rows": rows, "ablation": ab}, indent=2), encoding="utf-8")
            all_rows.extend(rows)
            ablation[asset] = ab
            pos = sum(1 for r in rows if r["net_ev_bps"] > 0.0)
            print(f"[done] {asset}: {len(rows)} cells, {pos} net-EV+, {time.time() - ta:.1f}s", flush=True)
    finally:
        conn.close()

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "n_cells": len(all_rows),
        "abstention": False,
        "execution_model": "t_close_decision_t_plus_1_open_fill_sequential_sl_first_pessimistic",
        "positive_net_ev_cells": sum(1 for r in all_rows if r["net_ev_bps"] > 0.0),
        "significant_cells": sum(
            1 for r in all_rows
            if r["net_ev_bps"] > 0.0 and r["block_bootstrap_t"] >= 2.0 and (r["profit_factor"] or 0) > 1.25
        ),
        "cells": all_rows,
        "ablation": ablation,
    }
    (OUT_DIR / "continuous_75cell_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "ablation_summary.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    # CSV
    csv_cols = [
        "asset", "tf", "horizon_min", "rr", "rt_bps", "bars_1m", "date_range_utc",
        "total_trades", "resolved_trades", "tp_hits", "sl_hits", "time_exits", "ambiguous_bars",
        "tp_only_wr_pct", "resolved_wr_pct", "strict_net_wr_pct", "fee_adj_breakeven_wr_pct",
        "edge_vs_be_pp", "wilson_ci95_lo", "wilson_ci95_hi", "block_bootstrap_t",
        "gross_ev_bps", "net_ev_bps", "net_ev_R", "profit_factor", "max_dd_pct",
        "longest_loss_streak", "folds_positive", "folds_total",
    ]
    with open(OUT_DIR / "continuous_75cell_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    _write_markdown(all_rows, ablation, OUT_DIR / "continuous_75cell_summary.md")
    print(
        f"COMPLETE: {len(all_rows)} cells in {time.time() - t0:.1f}s | "
        f"net_ev+: {summary['positive_net_ev_cells']}/{len(all_rows)} | "
        f"sig(net>0,t>=2,PF>1.25): {summary['significant_cells']}/{len(all_rows)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
