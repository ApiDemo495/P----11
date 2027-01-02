"""Phase 9B non-physics frontier 6Y purged walk-forward benchmark.

Tests EVERY new non-physics alpha operator across REAL datasets:
  - lake.db (CORE4 futures_um + spot, 2021-2026, exact 8h funding, trades, taker_buy_base)
  - research_basket.db (11 liquid alt perps, 2021-2026)
  - macro.db (lagged DefiLlama stablecoin/TVL + FRED DXY/US10Y/VIX/HY)
  - phase9_ext.db (Deribit DVOL 1h, Bybit linear perp 1h, Binance 15m)

Strict anti-overfitting rules:
  - DESIGN:    2021-01-01 .. 2024-12-31
  - BLIND OOS: 2025-01-01 .. latest
  - Entry at bar open t+1, exit at bar close t+H (strictly causal)
  - Exact 8h historical funding P&L subtracted from longs / paid to shorts
  - Maker 4 bp RT AND Taker 12 bp RT reported side-by-side
  - Monthly win rate (% of calendar months net positive) reported
  - DSR adjusted for total trials tested
  - ALWAYS_LONG and ALWAYS_SHORT baselines included for every horizon
  - Promotion gate: OOS net EV > 0, PF >= 1.5, monthly WR >= 60%, DSR > 0.5
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.alpha_frontier import (
    fisher_rao_signed_velocity,
    hawkes_signed_intensity,
    path_signature_levy_area,
    rough_vol_vr_break,
    tda_h1_persistence_score,
    trade_complexity_signal,
    wasserstein1_signed_shift,
)

LAKE_DB = Path("data/market_store/lake.db")
BASKET_DB = Path("data/market_store/research_basket.db")
MACRO_DB = Path("data/market_store/macro.db")
EXT_DB = Path("data/market_store/phase9_ext.db")
OUT_JSON = Path("data/phase9_frontier_results.json")

CORE4 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
SPLIT_MS = 1735689600_000  # 2025-01-01 UTC
MKR_RT_BP = 4.0
TKR_RT_BP = 12.0


def _month_key(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m")


def _dsr(rets: np.ndarray, n_trials: int) -> float:
    if rets.size < 30:
        return 0.0
    sd = float(np.std(rets, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(rets)) / sd
    if n_trials <= 1:
        return float(norm.cdf(sr * math.sqrt(rets.size)))
    # Bailey & Lopez de Prado expected max SR under null
    gamma = 0.5772156649
    z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    sr0 = math.sqrt(1.0 / rets.size) * ((1.0 - gamma) * z1 + gamma * z2)
    z = (sr - sr0) * math.sqrt(rets.size - 1.0)
    return float(norm.cdf(max(-10.0, min(10.0, z))))


def eval_trades(
    gross_bp: np.ndarray,
    fund_bp: np.ndarray,
    ts_ms: np.ndarray,
    sides: np.ndarray,
    n_trials: int,
) -> dict[str, Any]:
    active = sides != 0
    if int(active.sum()) < 20:
        return {"n": int(active.sum()), "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "pf_tkr": 0.0, "mwr_mkr": 0.0, "mwr_tkr": 0.0, "dsr_mkr": 0.0, "dsr_tkr": 0.0}
    s = sides[active]
    pnl_gross = s * gross_bp[active] - s * fund_bp[active]
    mkr = pnl_gross - MKR_RT_BP
    tkr = pnl_gross - TKR_RT_BP
    t_act = ts_ms[active]

    def _pf(x: np.ndarray) -> float:
        g = float(x[x > 0].sum())
        l = float(-x[x < 0].sum())
        return round(g / l, 3) if l > 1e-9 else (9.99 if g > 0 else 0.0)

    def _mwr(x: np.ndarray) -> float:
        by_m: dict[str, float] = defaultdict(float)
        for tm, v in zip(t_act, x, strict=False):
            by_m[_month_key(int(tm))] += float(v)
        if not by_m:
            return 0.0
        return round(100.0 * sum(1 for v in by_m.values() if v > 0) / len(by_m), 1)

    return {
        "n": int(active.sum()),
        "wr": round(float((mkr > 0).mean()) * 100.0, 2),
        "mkr_bp": round(float(mkr.mean()), 2),
        "tkr_bp": round(float(tkr.mean()), 2),
        "pf_mkr": _pf(mkr),
        "pf_tkr": _pf(tkr),
        "mwr_mkr": _mwr(mkr),
        "mwr_tkr": _mwr(tkr),
        "dsr_mkr": round(_dsr(mkr, n_trials), 3),
        "dsr_tkr": round(_dsr(tkr, n_trials), 3),
    }


def load_core_panel() -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    lake = sqlite3.connect(LAKE_DB)
    ext = sqlite3.connect(EXT_DB)
    panel: dict[str, dict[str, Any]] = {}
    for sym in CORE4:
        bars = lake.execute(
            """SELECT open_time_ms, open, high, low, close, volume, trades, taker_buy_base
               FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms ASC""",
            (sym,),
        ).fetchall()
        arr = np.asarray(bars, dtype=np.float64)
        spot_map = dict(
            lake.execute(
                """SELECT open_time_ms, close FROM bars
                   WHERE symbol=? AND market='spot' AND interval='1h'""",
                (sym,),
            ).fetchall()
        )
        fund_map = dict(
            lake.execute(
                """SELECT open_time_ms, funding_rate FROM funding
                   WHERE symbol=? AND market='futures_um'""",
                (sym,),
            ).fetchall()
        )
        bybit_map = dict(
            ext.execute(
                """SELECT open_time_ms, close FROM bybit_bars
                   WHERE symbol=? AND interval='60'""",
                (sym,),
            ).fetchall()
        )
        dvol_cur = "ETH" if sym.startswith("ETH") else "BTC"
        dvol_map = dict(
            ext.execute(
                """SELECT open_time_ms, close FROM deribit_dvol WHERE currency=?""",
                (dvol_cur,),
            ).fetchall()
        )
        ts = arr[:, 0].astype(np.int64)
        cl = arr[:, 4]
        basis = np.array(
            [
                ((cl[k] / spot_map[int(ts[k])]) - 1.0) * 10_000.0
                if (int(ts[k]) in spot_map and spot_map[int(ts[k])] > 0)
                else 0.0
                for k in range(len(ts))
            ],
            dtype=np.float64,
        )
        xvenue = np.array(
            [
                ((bybit_map[int(ts[k])] / cl[k]) - 1.0) * 10_000.0
                if (int(ts[k]) in bybit_map and cl[k] > 0)
                else 0.0
                for k in range(len(ts))
            ],
            dtype=np.float64,
        )
        dvol = np.array([float(dvol_map.get(int(t0), np.nan)) for t0 in ts], dtype=np.float64)
        # Forward-fill dvol causally
        last = np.nan
        for k in range(len(dvol)):
            if np.isfinite(dvol[k]):
                last = dvol[k]
            else:
                dvol[k] = last
        fund_arr = np.array([float(fund_map.get(int(t0), 0.0)) for t0 in ts], dtype=np.float64)
        panel[sym] = {
            "ts": ts,
            "o": arr[:, 1],
            "h": arr[:, 2],
            "l": arr[:, 3],
            "c": cl,
            "v": arr[:, 5],
            "tr": arr[:, 6],
            "tb": arr[:, 7],
            "basis": basis,
            "xvenue": xvenue,
            "dvol": dvol,
            "fund": fund_arr,
        }
    lake.close()
    ext.close()

    # Macro context (strictly lagged day_ms + lag_days * 86400_000 <= ts)
    mac: dict[str, np.ndarray] = {}
    if MACRO_DB.exists():
        mc = sqlite3.connect(MACRO_DB)
        for name in ("stablecoin_mcap_usd", "dxy_broad", "us10y_yield", "vix"):
            rows = mc.execute(
                "SELECT day_ms + lag_days * 86400000 AS avail_ms, value FROM series_daily WHERE series=? ORDER BY avail_ms ASC",
                (name,),
            ).fetchall()
            if rows:
                mac[name] = np.asarray(rows, dtype=np.float64)
        mc.close()
    return panel, mac


def _macro_chg(mac: dict[str, np.ndarray], name: str, t_ms: int, lb_days: int = 30) -> float:
    arr = mac.get(name)
    if arr is None or len(arr) < lb_days + 2:
        return 0.0
    idx = int(np.searchsorted(arr[:, 0], t_ms, side="right")) - 1
    if idx < lb_days:
        return 0.0
    v0 = float(arr[idx - lb_days, 1])
    v1 = float(arr[idx, 1])
    if v0 <= 0 or not math.isfinite(v0) or not math.isfinite(v1):
        return 0.0
    return (v1 / v0) - 1.0


def build_feature_table(
    panel: dict[str, dict[str, Any]],
    mac: dict[str, np.ndarray],
    horizon_h: int = 24,
    stride_h: int = 12,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Build BTC close/ret lookup for leader Lévy area
    btc_ts = panel["BTCUSDT"]["ts"]
    btc_c = panel["BTCUSDT"]["c"]
    btc_lr = np.zeros_like(btc_c)
    btc_lr[1:] = np.log(np.maximum(btc_c[1:], 1e-12) / np.maximum(btc_c[:-1], 1e-12))
    btc_idx = {int(t0): k for k, t0 in enumerate(btc_ts)}

    feat_names = [
        "sig_levy_area", "w1_shift", "fisher_rao_vel", "vr_excess", "vol_roughness",
        "hawkes_intensity", "whale_size_z", "flow_imb_24h", "flow_accel",
        "basis_z", "xvenue_basis_z", "options_vrp", "dvol_chg_24h",
        "fund_cum_72h", "mom_72h", "mom_168h", "tda_h1", "macro_sc_30d", "macro_dxy_30d",
    ]
    rows_x: list[list[float]] = []
    rows_r: list[float] = []
    rows_f: list[float] = []
    rows_t: list[int] = []

    for sym in CORE4:
        d = panel[sym]
        ts, op, cl, vol, tr, tb = d["ts"], d["o"], d["c"], d["v"], d["tr"], d["tb"]
        basis, xvenue, dvol, fund = d["basis"], d["xvenue"], d["dvol"], d["fund"]
        lr = np.zeros_like(cl)
        lr[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))
        n = len(ts)
        # Precompute cumulative funding for O(1) window sum
        csum_f = np.concatenate([[0.0], np.cumsum(fund)])

        for i in range(200, n - horizon_h - 2, stride_h):
            t_ms = int(ts[i])
            entry = float(op[i + 1])
            ex = float(cl[i + horizon_h])
            if entry <= 0 or ex <= 0:
                continue
            r_bp = (ex / entry - 1.0) * 10_000.0
            f_bp = float(csum_f[i + horizon_h + 1] - csum_f[i + 1]) * 10_000.0

            rw = lr[i - 167 : i + 1]
            bi = btc_idx.get(t_ms, -1)
            lr_lead = btc_lr[bi - 47 : bi + 1] if (bi >= 48 and sym != "BTCUSDT") else rw[-48:]
            levy = path_signature_levy_area(lr_lead, rw[-48:])
            w1 = wasserstein1_signed_shift(rw[-24:], rw[:-24])
            fr = fisher_rao_signed_velocity(rw[-24:], rw)
            vr_ex, h_rv = rough_vol_vr_break(rw, vr_lag=6)
            hk = hawkes_signed_intensity(rw)
            tc = trade_complexity_signal(rw, vol[i - 71 : i + 1], tr[i - 71 : i + 1], tb[i - 71 : i + 1])
            # Causal z-scores for basis & cross-venue basis
            bw = basis[i - 167 : i + 1]
            bsd = float(np.std(bw[:-1]))
            basis_z = float(max(-5.0, min(5.0, (bw[-1] - np.mean(bw[:-1])) / bsd))) if bsd > 1e-9 else 0.0
            xw = xvenue[i - 167 : i + 1]
            xsd = float(np.std(xw[:-1]))
            xv_z = float(max(-5.0, min(5.0, (xw[-1] - np.mean(xw[:-1])) / xsd))) if (xsd > 1e-9 and abs(xw[-1]) > 0.0) else 0.0
            dv_now = float(dvol[i])
            dv_prev = float(dvol[i - 24])
            rv_ann = float(np.std(rw[-24:])) * math.sqrt(8760.0) * 100.0
            vrp = (dv_now - rv_ann) if (math.isfinite(dv_now) and dv_now > 0) else 0.0
            dvol_chg = ((dv_now / dv_prev) - 1.0) if (math.isfinite(dv_now) and math.isfinite(dv_prev) and dv_prev > 0) else 0.0
            f72 = float(csum_f[i + 1] - csum_f[max(0, i - 71)]) * 10_000.0
            m72 = (float(cl[i]) / max(float(cl[i - 72]), 1e-12) - 1.0)
            m168 = (float(cl[i]) / max(float(cl[i - 168]), 1e-12) - 1.0)
            # Only compute TDA every stride (fast on 42 pts!)
            tda = tda_h1_persistence_score(rw[-42:])
            sc30 = _macro_chg(mac, "stablecoin_mcap_usd", t_ms, 30)
            dxy30 = _macro_chg(mac, "dxy_broad", t_ms, 30)

            rows_x.append([
                levy, w1, fr, vr_ex, h_rv, hk, tc["whale_size_z"], tc["flow_imb_24h"],
                tc["flow_accel"], basis_z, xv_z, vrp, dvol_chg, f72, m72, m168, tda, sc30, dxy30,
            ])
            rows_r.append(r_bp)
            rows_f.append(f_bp)
            rows_t.append(t_ms)
    return (
        feat_names,
        np.asarray(rows_x, dtype=np.float64),
        np.asarray(rows_r, dtype=np.float64),
        np.asarray(rows_f, dtype=np.float64),
        np.asarray(rows_t, dtype=np.int64),
    )


def run_quarter_hour_15m_test() -> dict[str, Any]:
    """arXiv:2607.09426 test on real 15m Binance futures_um bars (last 365 days)."""
    ext = sqlite3.connect(EXT_DB)
    q_res: dict[str, Any] = {}
    for sym in CORE4:
        rows = ext.execute(
            """SELECT open_time_ms, open, close, volume, taker_buy_base
               FROM binance_15m WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC""",
            (sym,),
        ).fetchall()
        arr = np.asarray(rows, dtype=np.float64)
        ts, op, cl, vol, tb = arr[:, 0].astype(np.int64), arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
        # Next-1h (4 bars) return when quarter-hour imbalance bursts (|imb| > 0.15)
        rets_bp = np.zeros(len(ts))
        rets_bp[:-5] = (cl[4:-1] / np.maximum(op[1:-4], 1e-12) - 1.0) * 10_000.0
        imb = (2.0 * tb - vol) / np.maximum(vol, 1e-12)
        minute_mod = (ts // 60_000) % 60
        is_qh = (minute_mod == 0)
        sides = np.where(is_qh & (np.abs(imb) > 0.18), np.sign(imb), 0.0)
        # Non-overlapping: only fire at top of hour (:00) so 4-bar horizon never overlaps!
        res = eval_trades(rets_bp, np.zeros_like(rets_bp), ts, sides, n_trials=4)
        q_res[sym] = res
    ext.close()
    return q_res


def main() -> None:
    print("Loading CORE4 panel + Deribit DVOL + Bybit 1h + macro.db...", flush=True)
    panel, mac = load_core_panel()
    results: dict[str, Any] = {"quarter_hour_15m": run_quarter_hour_15m_test(), "horizons": {}}
    print("\n=== QUARTER-HOUR 15m EFFECT (arXiv:2607.09426, 365d, H=1h) ===", flush=True)
    for sym, r in results["quarter_hour_15m"].items():
        print(f"  {sym}: n={r['n']} WR={r['wr']}% Mkr={r['mkr_bp']:+.2f}bp Tkr={r['tkr_bp']:+.2f}bp PF_mkr={r['pf_mkr']} MWR={r['mwr_mkr']}%", flush=True)

    n_trials_total = 4 + 2 * (19 * 2 + 5)  # honest multiple-testing ledger

    for h, stride in ((6, 6), (24, 12)):
        print(f"\nBuilding feature matrix H={h}h (stride={stride}h)...", flush=True)
        fnames, X, r_bp, f_bp, ts = build_feature_table(panel, mac, horizon_h=h, stride_h=stride)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        is_m = ts < SPLIT_MS
        oos_m = ~is_m
        print(f"  Samples: IS={int(is_m.sum())}, BLIND OOS={int(oos_m.sum())}", flush=True)

        # Baselines first!
        al_oos = eval_trades(r_bp[oos_m], f_bp[oos_m], ts[oos_m], np.ones(int(oos_m.sum())), 1)
        as_oos = eval_trades(r_bp[oos_m], f_bp[oos_m], ts[oos_m], -np.ones(int(oos_m.sum())), 1)
        print(f"  BASELINE ALWAYS_LONG  OOS: n={al_oos['n']} Mkr={al_oos['mkr_bp']:+.2f}bp PF={al_oos['pf_mkr']} MWR={al_oos['mwr_mkr']}%", flush=True)
        print(f"  BASELINE ALWAYS_SHORT OOS: n={as_oos['n']} Mkr={as_oos['mkr_bp']:+.2f}bp PF={as_oos['pf_mkr']} MWR={as_oos['mwr_mkr']}%", flush=True)

        h_out: dict[str, Any] = {"always_long_oos": al_oos, "always_short_oos": as_oos, "signals": {}, "ml": {}}

        # Single-operator sign determined strictly on IS (never peeking OOS!)
        print(f"\n  --- SINGLE FRONTIER OPERATORS (H={h}h, 2021-24 sign -> blind 2025-26 OOS) ---", flush=True)
        print(f"  {'Feature':<18} {'Mode':<6} {'IS_Mkr':>7} {'IS_PF':>6} {'OOS_n':>6} {'OOS_WR':>6} {'OOS_Mkr':>8} {'OOS_Tkr':>8} {'OOS_PF':>6} {'MWR':>6} {'DSR':>5} {'GATE'}")
        for idx, fn in enumerate(fnames):
            col = X[:, idx]
            mu = float(np.mean(col[is_m]))
            sd = float(np.std(col[is_m]))
            if sd < 1e-12:
                continue
            z = (col - mu) / sd
            # Choose direction strictly on IS mean net return
            long_is = eval_trades(r_bp[is_m], f_bp[is_m], ts[is_m], np.sign(z[is_m]), n_trials_total)
            short_is = eval_trades(r_bp[is_m], f_bp[is_m], ts[is_m], -np.sign(z[is_m]), n_trials_total)
            sgn = 1.0 if long_is["mkr_bp"] >= short_is["mkr_bp"] else -1.0

            for mode, thr in (("all", 0.0), ("sel", 1.5)):
                s_all = np.where(np.abs(z) >= thr, sgn * np.sign(z), 0.0)
                r_is = eval_trades(r_bp[is_m], f_bp[is_m], ts[is_m], s_all[is_m], n_trials_total)
                r_oo = eval_trades(r_bp[oos_m], f_bp[oos_m], ts[oos_m], s_all[oos_m], n_trials_total)
                gate = (r_oo["mkr_bp"] > 0 and r_oo["pf_mkr"] >= 1.5 and r_oo["mwr_mkr"] >= 60.0 and r_oo["dsr_mkr"] > 0.5)
                h_out["signals"][f"{fn}_{mode}"] = {"dir": int(sgn), "is": r_is, "oos": r_oo, "pass": gate}
                if r_oo["mkr_bp"] > 0 or mode == "sel":
                    print(
                        f"  {fn:<18} {mode:<6} {r_is['mkr_bp']:+7.2f} {r_is['pf_mkr']:6.3f} {r_oo['n']:6d} "
                        f"{r_oo['wr']:5.1f}% {r_oo['mkr_bp']:+8.2f} {r_oo['tkr_bp']:+8.2f} {r_oo['pf_mkr']:6.3f} "
                        f"{r_oo['mwr_mkr']:5.1f}% {r_oo['dsr_mkr']:5.3f} {'PASS' if gate else '-'}"
                    )

        # ML models trained STRICTLY on IS (2021-2024), base-rate centered!
        mu_x = X[is_m].mean(axis=0)
        sd_x = np.where(X[is_m].std(axis=0) > 1e-9, X[is_m].std(axis=0), 1.0)
        Xs = np.clip((X - mu_x) / sd_x, -5.0, 5.0)
        y_is = (r_bp[is_m] > 0.0).astype(int)
        base_rate = float(y_is.mean())

        models: dict[str, tuple[np.ndarray, float]] = {}
        # Ridge predicting net bp
        rg = Ridge(alpha=500.0).fit(Xs[is_m], r_bp[is_m])
        models["Ridge_net"] = (rg.predict(Xs), 0.0)
        # LogisticRegression centered on train base_rate (prevents short bias!)
        lr_clf = LogisticRegression(C=0.05, max_iter=500).fit(Xs[is_m], y_is)
        models["LogReg_centered"] = (lr_clf.predict_proba(Xs)[:, 1], base_rate)
        # Regularized shallow LightGBM
        lgb = LGBMClassifier(
            n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03,
            subsample=0.7, colsample_bytree=0.7, min_child_samples=150,
            random_state=42, verbose=-1,
        ).fit(Xs[is_m], y_is)
        models["LightGBM_centered"] = (lgb.predict_proba(Xs)[:, 1], base_rate)

        print(f"\n  --- ML ENSEMBLE ON FRONTIER FEATURES (H={h}h, base_rate={base_rate:.3f}) ---", flush=True)
        for mname, (pred, ctr) in models.items():
            diff = pred - ctr
            sd_p = float(np.std(diff[is_m]))
            thr = 0.75 * sd_p if sd_p > 1e-9 else 0.0
            s_all = np.where(np.abs(diff) >= thr, np.sign(diff), 0.0)
            r_is = eval_trades(r_bp[is_m], f_bp[is_m], ts[is_m], s_all[is_m], n_trials_total)
            r_oo = eval_trades(r_bp[oos_m], f_bp[oos_m], ts[oos_m], s_all[oos_m], n_trials_total)
            gate = (r_oo["mkr_bp"] > 0 and r_oo["pf_mkr"] >= 1.5 and r_oo["mwr_mkr"] >= 60.0 and r_oo["dsr_mkr"] > 0.5)
            h_out["ml"][mname] = {"is": r_is, "oos": r_oo, "pass": gate}
            print(
                f"  {mname:<18} sel    {r_is['mkr_bp']:+7.2f} {r_is['pf_mkr']:6.3f} {r_oo['n']:6d} "
                f"{r_oo['wr']:5.1f}% {r_oo['mkr_bp']:+8.2f} {r_oo['tkr_bp']:+8.2f} {r_oo['pf_mkr']:6.3f} "
                f"{r_oo['mwr_mkr']:5.1f}% {r_oo['dsr_mkr']:5.3f} {'PASS' if gate else '-'}"
            )
        results["horizons"][f"H{h}h"] = h_out

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
