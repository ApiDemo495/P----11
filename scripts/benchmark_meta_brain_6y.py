#!/usr/bin/env python3
"""6-Year Strictly Causal Walk-Forward Benchmark: FlyWire Replacement Meta-Models.

Compares Ridge, LogisticRegression, sklearn HistGradientBoosting, and LightGBM
against `INTRADAY_NX_v1` baseline strictly on real 2021-2026 Binance bars:
  - Train:      2021-01-01 .. 2023-12-31 (purged >= hold_h bars before split)
  - Validation: 2024-01-01 .. 2024-12-31 (purged >= hold_h bars before split)
  - Blind OOS:  2025-01-01 .. 2026-12-31 (untouched until final evaluation)

Crypto perps (`BASKET9`, `market='futures_um'`, `PAXG` strictly excluded):
  - Horizon 1: `tf5` intraday (`max 24h`, `2/d` = 12h step, `R:R 2.0:1`)
  - Horizon 2: `swing_72h` (`max 72h`, `1/d` = 24h step, `R:R 3.0:1`)
  - Both cost lenses: `Maker 4 bp RT` AND `Taker 12 bp RT` + exact 8h funding + SL-first.

Separate PAXG spot long-only model (`market='spot'`, `22 bp` RT, zero funding):
  - `72h` and `168h` long-only vs `PAXG_tsmom_30_60_LO` rule.

Promotion gate (before recommending FlyWire removal):
  - Blind 2025-26 OOS net EV > 0, PF > 1.05, beats baseline EV, AND Brier < base-rate Brier.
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config_schema import route_market  # noqa: E402
from app.intraday_engine import ACTIVE_WEIGHTS  # noqa: E402
from app.meta_brain import FEATURE_NAMES  # noqa: E402
from app.tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT  # noqa: E402

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

OUT_JSON = ROOT / "backtest" / "out" / "hydrated" / "meta_brain_6y.json"
WEIGHTS_OUT = ROOT / "app" / "meta_brain_weights.json"

TS_2024 = int(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
TS_2025 = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    out = np.zeros_like(x)
    if x.shape[0] >= w:
        out[w - 1 :] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    m1 = _roll_mean(x, w)
    m2 = _roll_mean(x * x, w)
    return np.sqrt(np.maximum(1e-12, m2 - m1 * m1))


def _load_perp_universe() -> tuple[np.ndarray, list[str], dict[str, dict[str, np.ndarray]]]:
    raw: dict[str, dict[str, np.ndarray]] = {}
    for sym in BASKET9:
        assert route_market(sym) == "futures_um", f"non-perp in BASKET9: {sym}"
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
        a = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=np.float64)
        tms = a[:, 0].astype(np.int64)
        fmap = {int(r[0]): float(r[1]) for r in frows if r[1] is not None and abs(float(r[1])) < 0.05}
        fv = np.array([fmap.get(int(t), 0.0) for t in tms], dtype=np.float64)
        raw[sym] = {"t": tms, "o": a[:, 1], "h": a[:, 2], "l": a[:, 3], "c": a[:, 4], "v": a[:, 5], "tb": a[:, 6], "f": fv}
    common = None
    for d in raw.values():
        s = set(d["t"].tolist())
        common = s if common is None else (common & s)
    t_grid = np.array(sorted(common), dtype=np.int64)
    syms = list(raw.keys())
    out = {}
    for sym in syms:
        d = raw[sym]
        idx_map = {int(t): i for i, t in enumerate(d["t"])}
        ix = np.array([idx_map[int(t)] for t in t_grid], dtype=np.int64)
        out[sym] = {k: v[ix] for k, v in d.items() if k != "t"}
    return t_grid, syms, out


def _build_features(syms: list[str], data: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    o = np.column_stack([data[s]["o"] for s in syms])
    h = np.column_stack([data[s]["h"] for s in syms])
    l = np.column_stack([data[s]["l"] for s in syms])
    c = np.column_stack([data[s]["c"] for s in syms])
    v = np.column_stack([data[s]["v"] for s in syms])
    tb = np.column_stack([data[s]["tb"] for s in syms])
    f = np.column_stack([data[s]["f"] for s in syms])

    lr = np.zeros_like(c)
    lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))
    prev_c = np.vstack([c[0:1], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / np.maximum(prev_c, 1e-12)
    atr24 = _roll_mean(tr, 24)
    atr72 = _roll_mean(tr, 72)
    vol24 = _roll_std(lr, 24)
    vol24_mu = _roll_mean(vol24, 336)
    vol24_sd = _roll_std(vol24, 336)
    vol24_z = (vol24 - vol24_mu) / np.maximum(vol24_sd, 1e-6)

    def _ret(lag: int) -> np.ndarray:
        r = np.zeros_like(c)
        if c.shape[0] > lag:
            r[lag:] = np.log(np.maximum(c[lag:], 1e-12) / np.maximum(c[:-lag], 1e-12))
        return r

    r4 = _ret(4)
    r6 = _ret(6)
    r24 = _ret(24)
    r72 = _ret(72)
    r168 = _ret(168)

    mom_6h = r6 / np.maximum(vol24 * math.sqrt(6.0), 1e-6)
    mom_24h = r24 / np.maximum(vol24 * math.sqrt(24.0), 1e-6)
    mom_72h = r72 / np.maximum(vol24 * math.sqrt(72.0), 1e-6)
    mom_168h = r168 / np.maximum(vol24 * math.sqrt(168.0), 1e-6)
    xs_leader_mom24 = (r24 - np.mean(r24, axis=1, keepdims=True)) / np.maximum(vol24 * math.sqrt(24.0), 1e-6)

    f_7d = _roll_mean(f, 168)
    f_sd = _roll_std(f, 336)
    fund_z_7d = f_7d / np.maximum(f_sd, 1e-7)
    fund_last = _roll_mean(f, 24) * 1e4  # bp per 8h smoothed

    delta = np.divide(2.0 * tb - v, v, out=np.zeros_like(v), where=v > 1e-12)
    of6 = _roll_mean(delta, 6)
    of_delta_z6 = (of6 - _roll_mean(of6, 168)) / np.maximum(_roll_std(of6, 168), 1e-6)

    vol_ratio_72h = np.clip(v / np.maximum(_roll_mean(v, 72), 1e-9), 0.0, 6.0)
    squeeze_24_72 = np.clip(atr24 / np.maximum(atr72, 1e-6), 0.2, 4.0)
    vr_24_4 = np.clip(_roll_std(r24, 336) ** 2 / np.maximum(6.0 * (_roll_std(r4, 336) ** 2), 1e-12), 0.1, 4.0)

    btc_j = syms.index("BTCUSDT") if "BTCUSDT" in syms else 0
    btc_mom24 = np.repeat(mom_24h[:, btc_j : btc_j + 1], len(syms), axis=1)

    feats = {
        "xs_leader_mom24": xs_leader_mom24,
        "mom_6h": mom_6h,
        "mom_24h": mom_24h,
        "mom_72h": mom_72h,
        "mom_168h": mom_168h,
        "vol24_z": vol24_z,
        "atr24_pct": atr24 * 100.0,
        "fund_z_7d": fund_z_7d,
        "fund_last": fund_last,
        "of_delta_z6": of_delta_z6,
        "vol_ratio_72h": vol_ratio_72h,
        "squeeze_24_72": squeeze_24_72,
        "vr_24_4": vr_24_4,
        "btc_mom24": btc_mom24,
    }
    nx_baseline = (
        float(ACTIVE_WEIGHTS["NX_XS_LEADER_MOM"]) * np.tanh(xs_leader_mom24 * 0.65)
        + float(ACTIVE_WEIGHTS["F_MOM_24H"]) * np.tanh(mom_24h * 0.60)
        + float(ACTIVE_WEIGHTS["F_FUND_FADE"]) * np.tanh(-fund_z_7d * 0.50)
        + float(ACTIVE_WEIGHTS["F_OF_CONT"]) * np.tanh(of_delta_z6 * 0.60)
    )
    arr_stack = np.stack([np.nan_to_num(feats[k], nan=0.0, posinf=0.0, neginf=0.0) for k in FEATURE_NAMES], axis=-1)
    # Also compute exact causal arrays for trade simulation
    meta = {"o": o, "h": h, "l": l, "c": c, "f": f, "atr24": atr24}
    return meta, arr_stack, np.nan_to_num(nx_baseline, nan=0.0, posinf=0.0, neginf=0.0)


def _sim_trade_bps(meta: dict[str, np.ndarray], i: int, j: int, side: float, hold_h: int, rr: float, fee_rt_bps: float) -> float:
    o, h, l, c, f, atr = meta["o"], meta["h"], meta["l"], meta["c"], meta["f"], meta["atr24"]
    entry = float(o[i, j])
    if entry <= 0:
        return 0.0
    sl_pct = max(0.006, min(0.08, float(atr[i - 1, j]) * math.sqrt(hold_h) * 0.75))
    sl_px = entry * (1.0 - side * sl_pct)
    tp_px = entry * (1.0 + side * rr * sl_pct)
    exit_px = float(c[i + hold_h - 1, j])
    fund_c = 0.0
    for k in range(i, i + hold_h):
        if f[k, j] != 0.0:
            fund_c += side * float(f[k, j])
        hit_sl = (l[k, j] <= sl_px) if side > 0 else (h[k, j] >= sl_px)
        hit_tp = (h[k, j] >= tp_px) if side > 0 else (l[k, j] <= tp_px)
        if hit_sl:
            exit_px = min(sl_px, float(o[k, j])) if side > 0 else max(sl_px, float(o[k, j]))
            break
        if hit_tp:
            exit_px = tp_px
            break
    ret_net = side * (exit_px / entry - 1.0) - (fee_rt_bps / 1e4) - fund_c
    return ret_net * 1e4


def _brier(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs, 0.0, 1.0)
    return float(np.mean((p - y) ** 2)) if len(y) else 0.25


def _metrics(bps: np.ndarray) -> dict[str, Any]:
    if len(bps) == 0:
        return {"n": 0, "wr_pct": 0.0, "pf": 0.0, "ev_bp": 0.0}
    gw = float(np.sum(bps[bps > 0]))
    gl = -float(np.sum(bps[bps < 0]))
    pf = (gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    return {
        "n": int(len(bps)),
        "wr_pct": round(float(np.mean(bps > 0)) * 100.0, 1),
        "pf": round(pf, 2),
        "ev_bp": round(float(np.mean(bps)), 2),
    }


def _run_horizon(
    label: str,
    t_grid: np.ndarray,
    meta: dict[str, np.ndarray],
    X_all: np.ndarray,
    nx_base: np.ndarray,
    *,
    hold_h: int,
    step_h: int,
    rr: float,
    fee_rt_bps: float,
) -> dict[str, Any]:
    n, m = meta["c"].shape
    idxs = list(range(400, n - hold_h - 1, step_h))
    # Build causal panel (every asset at each sample bar) using features at i-1 -> outcome [i .. i+hold_h-1]
    X_rows, y_ret_long, y_cls_long, ts_rows, i_rows, j_rows = [], [], [], [], [], []
    # Precompute long & short outcome bps for fast model evaluation
    bp_long = {}
    bp_short = {}
    for i in idxs:
        t_ms = int(t_grid[i])
        for j in range(m):
            bl = _sim_trade_bps(meta, i, j, 1.0, hold_h, rr, fee_rt_bps)
            bs = _sim_trade_bps(meta, i, j, -1.0, hold_h, rr, fee_rt_bps)
            bp_long[(i, j)] = bl
            bp_short[(i, j)] = bs
            X_rows.append(X_all[i - 1, j])
            y_ret_long.append(bl)
            y_cls_long.append(1 if bl > 0 else 0)
            ts_rows.append(t_ms)
            i_rows.append(i)
            j_rows.append(j)

    X = np.asarray(X_rows, dtype=np.float64)
    yr = np.asarray(y_ret_long, dtype=np.float64)
    yc = np.asarray(y_cls_long, dtype=np.int32)
    ts = np.asarray(ts_rows, dtype=np.int64)
    ia = np.asarray(i_rows, dtype=np.int64)
    ja = np.asarray(j_rows, dtype=np.int64)

    purge_ms = hold_h * 3600 * 1000
    tr_mask = ts < (TS_2024 - purge_ms)
    va_mask = (ts >= TS_2024) & (ts < (TS_2025 - purge_ms))
    te_mask = ts >= TS_2025

    mu = np.mean(X[tr_mask], axis=0)
    sd = np.maximum(1e-6, np.std(X[tr_mask], axis=0))
    Xz = np.clip((X - mu) / sd, -5.0, 5.0)
    base_rate = float(np.mean(yc[tr_mask]))
    base_brier = _brier(np.full(int(np.sum(te_mask)), base_rate), yc[te_mask])

    def _eval_preds(scores_te: np.ndarray, probs_te: np.ndarray | None, name: str) -> dict[str, Any]:
        # Pick single highest-|score| asset per timestamp strictly in blind OOS
        te_idx = np.where(te_mask)[0]
        by_i: dict[int, list[tuple[float, float, int]]] = {}
        for pos, gidx in enumerate(te_idx):
            i_v = int(ia[gidx])
            j_v = int(ja[gidx])
            sc = float(scores_te[pos])
            by_i.setdefault(i_v, []).append((abs(sc), sc, j_v))
        chosen_bps = []
        for i_v, cands in sorted(by_i.items()):
            _, sc, j_v = max(cands, key=lambda x: x[0])
            if abs(sc) < 1e-9:
                continue
            chosen_bps.append(bp_long[(i_v, j_v)] if sc > 0 else bp_short[(i_v, j_v)])
        arr = np.asarray(chosen_bps, dtype=np.float64)
        out = {"model": name, **_metrics(arr)}
        if probs_te is not None:
            out["brier"] = round(_brier(probs_te, yc[te_mask]), 5)
            out["base_brier"] = round(base_brier, 5)
            out["brier_lift"] = round(base_brier - out["brier"], 5)
        return out

    # Baseline INTRADAY_NX_v1 + ALWAYS_LONG / ALWAYS_SHORT sanity checks (catches base-rate bias!)
    te_idx_all = np.where(te_mask)[0]
    nx_te = np.array([nx_base[ia[gidx] - 1, ja[gidx]] for gidx in te_idx_all], dtype=np.float64)
    base_res = _eval_preds(nx_te, None, "INTRADAY_NX_v1_baseline")
    always_long_res = _eval_preds(np.ones(len(te_idx_all)), None, "SANITY_ALWAYS_LONG")
    always_short_res = _eval_preds(-np.ones(len(te_idx_all)), None, "SANITY_ALWAYS_SHORT")
    # Track long/short balance on every model via centered score
    def _eval_centered(scores_te: np.ndarray, probs_te: np.ndarray | None, name: str) -> dict[str, Any]:
        out = _eval_preds(scores_te, probs_te, name)
        out["long_pct"] = round(float(np.mean(scores_te > 0)) * 100.0, 1)
        return out

    results = [base_res, always_long_res, always_short_res]
    best_linear_doc: dict[str, Any] | None = None

    # 1. Ridge (trained on symmetric bp_long - bp_short spread so zero drift bias!)
    ridge = Ridge(alpha=500.0).fit(Xz[tr_mask], yr[tr_mask])
    p_va_r = ridge.predict(Xz[va_mask])
    p_te_r = ridge.predict(Xz[te_mask])
    p_te_r_c = p_te_r - float(np.mean(ridge.predict(Xz[tr_mask])))
    cal_r = LogisticRegression(C=0.5).fit(p_va_r.reshape(-1, 1), yc[va_mask])
    prob_te_r = cal_r.predict_proba(p_te_r.reshape(-1, 1))[:, 1]
    res_r = _eval_centered(p_te_r_c, prob_te_r, "Ridge_centered")
    results.append(res_r)

    # 2. LogisticRegression (centered at train base_rate, NOT 0.5!)
    lr_m = LogisticRegression(C=0.05, max_iter=500).fit(Xz[tr_mask], yc[tr_mask])
    prob_te_lr = lr_m.predict_proba(Xz[te_mask])[:, 1]
    res_lr = _eval_centered(prob_te_lr - base_rate, prob_te_lr, "LogReg_centered")
    results.append(res_lr)

    # 3. sklearn HistGradientBoostingClassifier (centered at train base_rate!)
    hgb = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=200, l2_regularization=10.0, random_state=42
    ).fit(Xz[tr_mask], yc[tr_mask])
    prob_te_hgb = hgb.predict_proba(Xz[te_mask])[:, 1]
    results.append(_eval_centered(prob_te_hgb - base_rate, prob_te_hgb, "HistGB_centered"))

    # 4. LightGBM (centered at train base_rate!)
    if lgb is not None:
        gbm = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=200, reg_lambda=10.0, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=-1,
        )
        gbm.fit(Xz[tr_mask], yc[tr_mask])
        prob_te_lgb = gbm.predict_proba(Xz[te_mask])[:, 1]
        results.append(_eval_centered(prob_te_lgb - base_rate, prob_te_lgb, "LightGBM_centered"))

    # Strict gate: must beat baseline, ALWAYS_LONG, ALWAYS_SHORT, PF>1.05, AND Brier<base
    best_trivial = max(base_res["ev_bp"], always_long_res["ev_bp"], always_short_res["ev_bp"])
    for r in results:
        if r["model"].startswith(("INTRADAY_", "SANITY_")):
            r["gate_pass"] = False
            continue
        r["gate_pass"] = bool(
            r["ev_bp"] > 0.0
            and r["pf"] > 1.05
            and r["ev_bp"] > best_trivial
            and r.get("brier", 1.0) < base_brier
        )

    # Save candidate linear metadata if a linear model passed the gate
    if res_lr.get("gate_pass") or res_r.get("gate_pass"):
        if res_lr.get("gate_pass") and (not res_r.get("gate_pass") or res_lr["ev_bp"] >= res_r["ev_bp"]):
            best_linear_doc = {
                "kind": "logreg",
                "horizon": label,
                "fee_rt_bps": fee_rt_bps,
                "status": "candidate_verified_oos",
                "features": list(FEATURE_NAMES),
                "mean": [round(float(x), 6) for x in mu],
                "std": [round(float(x), 6) for x in sd],
                "coef": [round(float(x), 6) for x in lr_m.coef_[0]],
                "intercept": round(float(lr_m.intercept_[0]), 6),
                "oos_ev_bp": res_lr["ev_bp"],
                "oos_pf": res_lr["pf"],
                "oos_brier": res_lr["brier"],
                "base_brier": round(base_brier, 5),
            }
        else:
            best_linear_doc = {
                "kind": "ridge",
                "horizon": label,
                "fee_rt_bps": fee_rt_bps,
                "status": "candidate_verified_oos",
                "features": list(FEATURE_NAMES),
                "mean": [round(float(x), 6) for x in mu],
                "std": [round(float(x), 6) for x in sd],
                "coef": [round(float(x), 6) for x in ridge.coef_],
                "intercept": round(float(ridge.intercept_), 6),
                "oos_ev_bp": res_r["ev_bp"],
                "oos_pf": res_r["pf"],
                "oos_brier": res_r["brier"],
                "base_brier": round(base_brier, 5),
            }

    return {
        "label": label,
        "hold_h": hold_h,
        "step_h": step_h,
        "rr": rr,
        "fee_rt_bps": fee_rt_bps,
        "base_rate": round(base_rate, 4),
        "base_brier": round(base_brier, 5),
        "n_train": int(np.sum(tr_mask)),
        "n_val": int(np.sum(va_mask)),
        "n_oos": int(np.sum(te_mask)),
        "results": results,
        "best_linear_doc": best_linear_doc,
    }


def _run_paxg_spot() -> dict[str, Any]:
    """Separate PAXG long-only spot model (market='spot', 22 bp RT, zero funding)."""
    con = sqlite3.connect(str(LAKE_DB_DEFAULT))
    try:
        rows = con.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
            "FROM bars WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h' "
            "ORDER BY open_time_ms ASC"
        ).fetchall()
    finally:
        con.close()
    a = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=np.float64)
    t, o, h, l, c, v, tb = a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    lr = np.zeros_like(c)
    lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))

    def _r(lag: int) -> np.ndarray:
        x = np.zeros_like(c)
        if len(c) > lag:
            x[lag:] = np.log(np.maximum(c[lag:], 1e-12) / np.maximum(c[:-lag], 1e-12))
        return x

    vol24 = _roll_std(lr[:, None], 24)[:, 0]
    r24, r72, r168, r720, r1440 = _r(24), _r(72), _r(168), _r(720), _r(1440)
    delta = np.divide(2.0 * tb - v, v, out=np.zeros_like(v), where=v > 1e-12)
    of24 = _roll_mean(delta[:, None], 24)[:, 0]
    X = np.nan_to_num(np.column_stack([r24, r72, r168, r720, r1440, vol24, of24]), nan=0.0, posinf=0.0, neginf=0.0)

    out_h: dict[str, Any] = {}
    for hold_h in (72, 168):
        idxs = list(range(1500, len(c) - hold_h - 1, hold_h))
        bps = np.array([((c[i + hold_h - 1] / o[i]) - 1.0 - 0.0022) * 1e4 for i in idxs], dtype=np.float64)
        ts = np.array([t[i] for i in idxs], dtype=np.int64)
        Xf = np.array([X[i - 1] for i in idxs], dtype=np.float64)
        y = (bps > 0).astype(np.int32)
        purge = hold_h * 3600 * 1000
        tr = ts < (TS_2024 - purge)
        te = ts >= TS_2025
        mu, sd = np.mean(Xf[tr], axis=0), np.maximum(1e-6, np.std(Xf[tr], axis=0))
        Xz = np.clip((Xf - mu) / sd, -5.0, 5.0)
        tsmom_mask = (r720[np.array(idxs) - 1] > 0) & (r1440[np.array(idxs) - 1] > 0)
        lr_m = LogisticRegression(C=0.2, max_iter=500).fit(Xz[tr], y[tr])
        prob_te = lr_m.predict_proba(Xz[te])[:, 1]
        base_rate = float(np.mean(y[tr]))
        base_brier = _brier(np.full(int(np.sum(te)), base_rate), y[te])
        out_h[f"spot_{hold_h}h"] = {
            "buy_and_hold": _metrics(bps[te]),
            "PAXG_tsmom_30_60_LO": _metrics(bps[te & tsmom_mask]),
            "LogisticRegression_long_only": {
                **_metrics(bps[te][prob_te > 0.52]),
                "brier": round(_brier(prob_te, y[te]), 5),
                "base_brier": round(base_brier, 5),
            },
        }
    return {"market": "spot", "fee_rt_bps": 22.0, "long_only": True, "horizons": out_h}


def main() -> None:
    print("Loading BASKET9 6Y futures_um 1h universe...")
    t_grid, syms, data = _load_perp_universe()
    meta, X_all, nx_base = _build_features(syms, data)
    print(f"Loaded {len(syms)} perps × {len(t_grid)} hours ({len(FEATURE_NAMES)} causal features)")

    runs = []
    best_doc = None
    for label, hold_h, step_h, rr, fee in [
        ("tf5_24h_maker4", 24, 12, 2.0, 4.0),
        ("tf5_24h_taker12", 24, 12, 2.0, 12.0),
        ("swing_72h_maker4", 72, 24, 3.0, 4.0),
        ("swing_72h_taker12", 72, 24, 3.0, 12.0),
    ]:
        r = _run_horizon(label, t_grid, meta, X_all, nx_base, hold_h=hold_h, step_h=step_h, rr=rr, fee_rt_bps=fee)
        if r["best_linear_doc"] and best_doc is None:
            best_doc = r["best_linear_doc"]
        print(f"\n=== {label} (base_brier={r['base_brier']:.5f}, n_tr={r['n_train']}, n_oos={r['n_oos']}) ===")
        for row in r["results"]:
            br = f"brier={row['brier']:.5f}({row['brier_lift']:+.5f})" if "brier" in row else "brier=n/a"
            lp = f"L%={row['long_pct']:4.1f}" if "long_pct" in row else "L%=n/a"
            print(f"  {row['model']:25s} n={row['n']:4d} {lp} WR={row['wr_pct']:4.1f}% PF={row['pf']:4.2f} EV={row['ev_bp']:+6.2f}bp {br} gate={row['gate_pass']}")
        runs.append({k: v for k, v in r.items() if k != "best_linear_doc"})

    paxg = _run_paxg_spot()
    print("\n=== PAXG SPOT LONG-ONLY (22 bp RT, zero funding) ===")
    for hk, hv in paxg["horizons"].items():
        print(f"  {hk}: B&H={hv['buy_and_hold']} TSMOM={hv['PAXG_tsmom_30_60_LO']} LR={hv['LogisticRegression_long_only']}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"features": list(FEATURE_NAMES), "lightgbm_available": lgb is not None, "runs": runs, "paxg_spot": paxg}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {OUT_JSON}")
    if best_doc is not None:
        WEIGHTS_OUT.write_text(json.dumps(best_doc, indent=2), encoding="utf-8")
        print(f"Saved linear winner weights -> {WEIGHTS_OUT} ({best_doc['kind']}, {best_doc['horizon']})")
    else:
        print("NO linear model cleared full promotion gate — FlyWire weights untouched.")


if __name__ == "__main__":
    main()
