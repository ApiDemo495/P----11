#!/usr/bin/env python3
"""Phase 10B: Honest re-audit of all 25 surviving formulas (+ F20) with PROPER context
(HistoryStore, funding series, (ts, close) others tuples, real historical bookDepth),
PLUS combined EQWT_4FAM + Emotion+Hedge + 15-coin TP/SL vs fixed-horizon experiments.

Strict anti-overfitting split:
  - DESIGN (IS): 2021-01-01 .. 2024-12-31
  - BLIND OOS:   2025-01-01 .. latest
Every trade executes causally at open[t+1], pays exact 8h funding, and reports BOTH
Maker 4 bp RT and Taker 12 bp RT. Outputs gitignored data/phase10b_reaudit.json.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.formulas import DIRECTIONAL_FORMULAS, FORMULA_NAMES, compute_all
from app.history import HistoryStore
from app.models import FormulaContext

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
BASKET_DB = ROOT / "data" / "market_store" / "research_basket.db"
EXT_DB = ROOT / "data" / "market_store" / "phase9_ext.db"
BOOK_DB = ROOT / "data" / "market_store" / "orderbook_3src.db"
OUT_JSON = ROOT / "data" / "phase10b_reaudit.json"

CORE_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
SPLIT_MS = 1735689600_000  # 2025-01-01 00:00:00 UTC


def classify_tier(oos_mkr_bp: float, oos_pf: float, oos_wr: float, n_oos: int) -> str:
    """User-approved 4-tier formula classification (evaluated on blind OOS)."""
    if n_oos < 30:
        return "LOW_N"
    if oos_mkr_bp > 0 and oos_pf >= 1.50 and oos_wr >= 60.0:
        return "TIER1_PROMOTED"
    if oos_mkr_bp > 0 and oos_pf >= 1.30 and oos_wr >= 56.5:
        return "TIER2_MIDDLE"
    if oos_mkr_bp > 0 and oos_pf > 1.10 and oos_wr > 53.0:
        return "TIER3_BORDERLINE"
    if oos_mkr_bp > 0 and oos_pf >= 1.02 and oos_wr >= 49.5:
        return "TIER4_WATCHLIST"
    if oos_mkr_bp <= 0:
        return "DELETE"
    return "TIER4_WATCHLIST"


def _summarize(vals: list[float], rets_bp: list[float], fund_bp: list[float]) -> dict[str, Any]:
    if len(vals) < 40:
        return {"n": len(vals), "ic": 0.0, "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "std": 0.0}
    va = np.asarray(vals, dtype=np.float64)
    ra = np.asarray(rets_bp, dtype=np.float64)
    fa = np.asarray(fund_bp, dtype=np.float64)
    sd = float(np.std(va))
    if sd < 1e-12:
        return {"n": 0, "ic": 0.0, "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "std": 0.0}
    ic = float(spearmanr(va, ra).statistic)
    if not math.isfinite(ic):
        ic = 0.0
    nz = np.abs(va) > 1e-9
    n_nz = int(nz.sum())
    if n_nz < 30:
        return {"n": n_nz, "ic": round(ic, 4), "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "std": round(sd, 6)}
    sgn = np.sign(va[nz])
    gross = sgn * ra[nz] - sgn * fa[nz]
    mkr = gross - 4.0
    tkr = gross - 12.0
    gains = float(mkr[mkr > 0].sum())
    losses = float(-mkr[mkr < 0].sum())
    pf = gains / losses if losses > 1e-9 else (9.99 if gains > 0 else 0.0)
    return {
        "n": n_nz,
        "ic": round(ic, 4),
        "wr": round(float((mkr > 0).mean()) * 100.0, 2),
        "mkr_bp": round(float(mkr.mean()), 2),
        "tkr_bp": round(float(tkr.mean()), 2),
        "pf_mkr": round(pf, 3),
        "std": round(sd, 6),
    }


def _load_bars(con: sqlite3.Connection, sym: str, interval: str = "1h") -> tuple[np.ndarray, list[tuple[int, float]]]:
    rows = con.execute(
        """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
           FROM bars WHERE symbol=? AND market='futures_um' AND interval=?
           ORDER BY open_time_ms ASC""",
        (sym, interval),
    ).fetchall()
    f_rows = con.execute(
        """SELECT open_time_ms, funding_rate FROM funding
           WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC""",
        (sym,),
    ).fetchall()
    return np.asarray(rows, dtype=np.float64), [(int(t), float(r or 0.0)) for t, r in f_rows]


def reaudit_surviving_1h() -> dict[str, Any]:
    """Re-audit all 25 surviving directional formulas (+F20) with REAL HistoryStore,
    real funding list, and real (ts, close) others tuples."""
    con = sqlite3.connect(str(LAKE_DB))
    data = {s: _load_bars(con, s, "1h") for s in CORE_SYMS}
    con.close()
    close_maps = {s: {int(r[0]): float(r[4]) for r in data[s][0]} for s in CORE_SYMS}

    fids = list(DIRECTIONAL_FORMULAS)
    store: dict[int, dict[str, list[float]]] = {
        fid: {"is_v": [], "is_r": [], "is_f": [], "oos_v": [], "oos_r": [], "oos_f": []}
        for fid in fids
    }
    win = 260
    stride = 24
    horizon = 24

    for sym in CORE_SYMS:
        arr, flist = data[sym]
        n = len(arr)
        ts = arr[:, 0]
        op, hi, lo, cl, vol = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
        hist = HistoryStore()
        fi = 0
        f_ring: list[float] = []
        fmap = dict(flist)
        print(f"Re-auditing {sym} 1h (proper HistoryStore/funding/others): {n} bars...", flush=True)
        for i in range(win, n - horizon - 2, stride):
            t_ms = int(ts[i])
            while fi < len(flist) and flist[fi][0] <= t_ms:
                f_ring.append(flist[fi][1])
                if len(f_ring) > 24:
                    f_ring.pop(0)
                fi += 1
            ts_win = [float(int(x) // 1000) for x in ts[i - win + 1 : i + 1]]
            ts_ms_win = [int(x) for x in ts[i - win + 1 : i + 1]]
            others = {
                osym[:3]: (ts_win, [close_maps[osym].get(t0, 0.0) for t0 in ts_ms_win])
                for osym in CORE_SYMS if osym != sym
            }
            ctx = FormulaContext(
                symbol=sym[:3],
                tf="tf5",
                W=win,
                P=cl[i - win + 1 : i + 1].tolist(),
                V=vol[i - win + 1 : i + 1].tolist(),
                T=ts_win,
                O=op[i - win + 1 : i + 1].tolist(),
                H=hi[i - win + 1 : i + 1].tolist(),
                L=lo[i - win + 1 : i + 1].tolist(),
                funding=list(f_ring),
                others=others,
                hist=hist,
            )
            vals = compute_all(ctx, record=True)
            entry = float(op[i + 1])
            if entry <= 0:
                continue
            exit_px = float(cl[i + horizon])
            ret_bp = (exit_px / entry - 1.0) * 10_000.0
            f_bp = sum(fmap.get(int(ts[k]), 0.0) for k in range(i + 1, min(i + horizon + 1, n))) * 10_000.0
            bucket = "is" if t_ms < SPLIT_MS else "oos"
            for fid in fids:
                v = float(vals.get(fid, 0.0))
                if not math.isfinite(v):
                    v = 0.0
                store[fid][f"{bucket}_v"].append(v)
                store[fid][f"{bucket}_r"].append(ret_bp)
                store[fid][f"{bucket}_f"].append(f_bp)

    results: dict[str, Any] = {}
    for fid in fids:
        is_s = _summarize(store[fid]["is_v"], store[fid]["is_r"], store[fid]["is_f"])
        oos_s = _summarize(store[fid]["oos_v"], store[fid]["oos_r"], store[fid]["oos_f"])
        tier = classify_tier(oos_s["mkr_bp"], oos_s["pf_mkr"], oos_s["wr"], oos_s["n"])
        # If formula never fires on 1h bars, mark NEEDS_BOOK_1M
        if is_s["std"] < 1e-12 and oos_s["std"] < 1e-12:
            tier = "FLAT_NEEDS_BOOK"
        results[str(fid)] = {"fid": fid, "name": FORMULA_NAMES.get(fid, f"F{fid}"), "is": is_s, "oos": oos_s, "tier": tier}
        print(
            f"  F{fid:02d} {FORMULA_NAMES.get(fid,''):5s} | IS n={is_s['n']:4d} mkr={is_s['mkr_bp']:+6.2f} PF={is_s['pf_mkr']:.3f} | "
            f"OOS n={oos_s['n']:4d} WR={oos_s['wr']:5.1f}% mkr={oos_s['mkr_bp']:+6.2f} PF={oos_s['pf_mkr']:.3f} | {tier}",
            flush=True,
        )
    return results


def audit_bookdepth_formulas_1m() -> dict[str, Any]:
    """Audit orderbook imbalance F32 (DBI) and depth-change velocity on real 30d Binance 1m bookDepth."""
    if not BOOK_DB.exists():
        return {"ok": False, "reason": "orderbook_3src.db missing"}
    bcon = sqlite3.connect(str(BOOK_DB))
    lcon = sqlite3.connect(str(LAKE_DB))
    out: dict[str, Any] = {}
    for horizon_m in (15, 60, 240):
        vals_imb02: list[float] = []
        vals_imb1: list[float] = []
        vals_imb5: list[float] = []
        rets: list[float] = []
        for sym in CORE_SYMS:
            brows = bcon.execute(
                "SELECT ts_ms, imbalance_02, imbalance_1, imbalance_5 FROM book_depth_1m WHERE symbol=? ORDER BY ts_ms ASC",
                (sym,),
            ).fetchall()
            if len(brows) < 500:
                continue
            lrows = lcon.execute(
                "SELECT open_time_ms, open, close FROM bars WHERE symbol=? AND market='futures_um' AND interval='1m' ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
            pmap = {int(t): (float(o), float(c)) for t, o, c in lrows}
            # Stride by 15m to cut autocorrelation
            for idx in range(15, len(brows) - horizon_m - 2, 15):
                t0 = int(brows[idx][0])
                t_en = t0 + 60_000
                t_ex = t0 + horizon_m * 60_000
                if t_en not in pmap or t_ex not in pmap:
                    continue
                en = pmap[t_en][0]
                ex = pmap[t_ex][1]
                if en <= 0:
                    continue
                # 10-bar rolling mean matching f32_dbi (_BK_MIN = 10)
                w = brows[idx - 9 : idx + 1]
                vals_imb02.append(sum(float(x[1] or 0.0) for x in w) / 10.0)
                vals_imb1.append(sum(float(x[2] or 0.0) for x in w) / 10.0)
                vals_imb5.append(sum(float(x[3] or 0.0) for x in w) / 10.0)
                rets.append((ex / en - 1.0) * 10_000.0)
        z = [0.0] * len(rets)
        s02 = _summarize(vals_imb02, rets, z)
        s1 = _summarize(vals_imb1, rets, z)
        s5 = _summarize(vals_imb5, rets, z)
        out[f"H{horizon_m}m"] = {"DBI_0.2pct": s02, "DBI_1pct": s1, "DBI_5pct": s5}
        print(
            f"  bookDepth H={horizon_m:3d}m | DBI±0.2% n={s02['n']} IC={s02['ic']:+.4f} mkr={s02['mkr_bp']:+.2f}bp PF={s02['pf_mkr']:.3f} | "
            f"DBI±1% IC={s1['ic']:+.4f} mkr={s1['mkr_bp']:+.2f}bp | DBI±5% IC={s5['ic']:+.4f} mkr={s5['mkr_bp']:+.2f}bp",
            flush=True,
        )
    bcon.close()
    lcon.close()
    return {"ok": True, "horizons": out}


def _zscore_causal(arr: np.ndarray, win: int = 168) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float64)
    n = len(arr)
    for i in range(win, n):
        seg = arr[i - win : i]
        mu = float(np.mean(seg))
        sd = float(np.std(seg))
        if sd > 1e-12:
            out[i] = max(-3.0, min(3.0, (arr[i] - mu) / sd))
    return out


def _eval_portfolio_trades(
    trades: list[tuple[int, str, float, float, float]],
    label: str,
) -> dict[str, Any]:
    """trades = [(ts_ms, sym, gross_bp, fund_bp, risk_weight), ...]"""
    if not trades:
        return {"label": label, "n": 0}
    is_t = [t for t in trades if t[0] < SPLIT_MS]
    oos_t = [t for t in trades if t[0] >= SPLIT_MS]

    def stats(ts_list: list[tuple[int, str, float, float, float]]) -> dict[str, Any]:
        if not ts_list:
            return {"n": 0, "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "eq10": 10.0}
        mkr = np.array([(g - f - 4.0) * w for _, _, g, f, w in ts_list], dtype=np.float64)
        tkr = np.array([(g - f - 12.0) * w for _, _, g, f, w in ts_list], dtype=np.float64)
        gains = float(mkr[mkr > 0].sum())
        losses = float(-mkr[mkr < 0].sum())
        pf = gains / losses if losses > 1e-9 else 0.0
        # 1.0x unlevered equity path across trades
        eq = 10.0
        peak = 10.0
        mdd = 0.0
        for r in mkr:
            eq *= max(0.01, 1.0 + float(r) / 10_000.0)
            peak = max(peak, eq)
            mdd = min(mdd, (eq / peak - 1.0) * 100.0)
        return {
            "n": len(ts_list),
            "wr": round(float((mkr > 0).mean()) * 100.0, 2),
            "mkr_bp": round(float(mkr.mean()), 2),
            "tkr_bp": round(float(tkr.mean()), 2),
            "pf_mkr": round(pf, 3),
            "mdd_pct": round(mdd, 2),
            "eq10": round(eq, 2),
        }

    is_s, oos_s = stats(is_t), stats(oos_t)
    tier = classify_tier(oos_s["mkr_bp"], oos_s["pf_mkr"], oos_s["wr"], oos_s["n"])
    print(
        f"  {label:28s} | IS n={is_s['n']:4d} mkr={is_s['mkr_bp']:+6.2f} PF={is_s['pf_mkr']:.3f} | "
        f"OOS n={oos_s['n']:4d} WR={oos_s['wr']:5.1f}% mkr={oos_s['mkr_bp']:+6.2f} tkr={oos_s['tkr_bp']:+6.2f} "
        f"PF={oos_s['pf_mkr']:.3f} $10->{oos_s['eq10']:.2f} MDD={oos_s['mdd_pct']:.1f}% | {tier}",
        flush=True,
    )
    return {"label": label, "is": is_s, "oos": oos_s, "tier": tier}


def run_combo_experiments() -> list[dict[str, Any]]:
    """Combined EQWT_4FAM + Emotion+Hedge + 15-coin (fixed-horizon & TP/SL SL-first) backtests."""
    con = sqlite3.connect(str(LAKE_DB))
    econ = sqlite3.connect(str(EXT_DB))
    bcon = sqlite3.connect(str(BASKET_DB))

    # Preload Deribit DVOL 1h for BTC/ETH (proxy BTC DVOL for SOL/BNB)
    dvol_map: dict[str, dict[int, float]] = {}
    for cur in ("BTC", "ETH"):
        dvol_map[cur] = {
            int(t): float(c)
            for t, c in econ.execute("SELECT open_time_ms, close FROM deribit_dvol WHERE currency=? ORDER BY open_time_ms ASC", (cur,))
        }
    econ.close()

    # Helper to load sym from either lake.db or research_basket.db
    def load_any(sym: str) -> tuple[np.ndarray, dict[int, float], dict[int, float]]:
        c_use = con if sym in CORE_SYMS else bcon
        rows = c_use.execute(
            """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
               FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms ASC""",
            (sym,),
        ).fetchall()
        fmap = {
            int(t): float(r or 0.0)
            for t, r in c_use.execute(
                "SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um'",
                (sym,),
            )
        }
        smap = {
            int(t): float(c)
            for t, c in con.execute(
                "SELECT open_time_ms, close FROM bars WHERE symbol=? AND market='spot' AND interval='1h'",
                (sym,),
            )
        } if sym in CORE_SYMS else {}
        return np.asarray(rows, dtype=np.float64), fmap, smap

    basket_syms = [r[0] for r in bcon.execute("SELECT DISTINCT symbol FROM bars WHERE market='futures_um' AND interval='1h'").fetchall()]
    all_syms = list(CORE_SYMS) + [s for s in basket_syms if s not in CORE_SYMS]
    print(f"Running combo experiments across CORE4 + {len(all_syms) - 4} basket alts = {len(all_syms)} coins...", flush=True)

    # 1) CORE4: EQWT_4FAM (basis_z + dvol_chg + levy_area + w1_shift) + Emotion/Hedge funding fade
    core_trades_fixed: list[tuple[int, str, float, float, float]] = []
    core_trades_eh: list[tuple[int, str, float, float, float]] = []
    core_trades_tpsl: list[tuple[int, str, float, float, float]] = []
    core_trades_tpsl_15: list[tuple[int, str, float, float, float]] = []

    for sym in CORE_SYMS:
        arr, fmap, smap = load_any(sym)
        if len(arr) < 400:
            continue
        ts, op, hi, lo, cl, vol, tb = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
        n = len(arr)
        dvol_cur = "ETH" if sym == "ETHUSDT" else "BTC"
        dv = np.array([dvol_map[dvol_cur].get(int(t), np.nan) for t in ts], dtype=np.float64)
        # Forward-fill DVOL causally
        last_v = 0.0
        for i in range(n):
            if math.isfinite(dv[i]) and dv[i] > 0:
                last_v = dv[i]
            dv[i] = last_v
        dv_chg = np.zeros(n)
        for i in range(24, n):
            if dv[i - 24] > 0:
                dv_chg[i] = (dv[i] - dv[i - 24]) / dv[i - 24]

        basis = np.array([
            ((cl[i] / smap[int(ts[i])] - 1.0) * 10_000.0) if int(ts[i]) in smap and smap[int(ts[i])] > 0 else 0.0
            for i in range(n)
        ])
        basis_z = _zscore_causal(basis, 168)

        # Rolling funding 7d mean (21 8h prints) -> fade extreme crowded carry
        fund_arr = np.array([fmap.get(int(t), 0.0) for t in ts])
        fund_7d = np.convolve(fund_arr, np.ones(168) / 21.0, mode="full")[:n]
        fund_z = _zscore_causal(fund_7d, 720)

        # Orderflow imbalance (taker_buy / volume - 0.5)
        imb = np.where(vol > 1e-9, (tb / vol) - 0.5, 0.0)
        rets = np.zeros(n)
        rets[1:] = np.diff(np.log(np.maximum(cl, 1e-12)))

        # Non-overlapping H=24h evaluation (stride=24)
        for i in range(740, n - 26, 24):
            # Signal 1: DVOL chg (+1)
            s_dv = math.tanh(dv_chg[i] / 0.08)
            # Signal 2: Spot-perp basis z (-1 fade)
            s_bs = -math.tanh(basis_z[i] / 2.0)
            # Signal 3: Signature Levy area (ret vs flow 24h)
            x_r = np.cumsum(rets[i - 23 : i + 1])
            x_f = np.cumsum(imb[i - 23 : i + 1])
            levy = float(np.sum(x_r[:-1] * np.diff(x_f) - x_f[:-1] * np.diff(x_r)))
            s_lv = math.tanh(levy * 20.0)
            # Signal 4: Volatility-shift proxy (W1-like mean/abs-dev ratio)
            r_rec = np.abs(rets[i - 23 : i + 1]).mean()
            r_ref = np.abs(rets[i - 167 : i - 23]).mean() + 1e-9
            s_w1 = -math.tanh((r_rec / r_ref - 1.0) * 1.5)

            comp = 0.25 * (s_dv + s_bs + s_lv + s_w1)
            if abs(comp) < 0.20:
                continue
            side = 1.0 if comp > 0 else -1.0
            en = float(op[i + 1])
            if en <= 0:
                continue
            f_bp = sum(fmap.get(int(ts[k]), 0.0) for k in range(i + 1, i + 25)) * 10_000.0
            gross_fix = side * (float(cl[i + 24]) / en - 1.0) * 10_000.0
            core_trades_fixed.append((int(ts[i]), sym, gross_fix, side * f_bp, 1.0))

            # Emotion+Hedge overlay: tilt with H_FUND_FADE_7D (-tanh(fund_z/2))
            s_eh = -math.tanh(fund_z[i] / 2.0)
            comp_eh = 0.75 * comp + 0.25 * s_eh
            if abs(comp_eh) >= 0.20:
                sd_eh = 1.0 if comp_eh > 0 else -1.0
                g_eh = sd_eh * (float(cl[i + 24]) / en - 1.0) * 10_000.0
                core_trades_eh.append((int(ts[i]), sym, g_eh, sd_eh * f_bp, 1.0))

            # Real TP/SL bracket (ATR-24h based, pessimistic SL-first!)
            tr = np.maximum(hi[i - 23 : i + 1] - lo[i - 23 : i + 1], np.abs(hi[i - 23 : i + 1] - np.roll(cl[i - 23 : i + 1], 1)))
            atr = float(np.mean(tr[1:])) if len(tr) > 1 else en * 0.01
            atr = max(atr, en * 0.004)
            for rr, dest in ((2.0, core_trades_tpsl), (1.5, core_trades_tpsl_15)):
                sl_dist = 1.5 * atr
                tp_dist = rr * sl_dist
                sl_px = en - side * sl_dist
                tp_px = en + side * tp_dist
                exit_px = float(cl[i + 24])
                end_k = i + 24
                for k in range(i + 1, i + 25):
                    hit_sl = (lo[k] <= sl_px) if side > 0 else (hi[k] >= sl_px)
                    hit_tp = (hi[k] >= tp_px) if side > 0 else (lo[k] <= tp_px)
                    if hit_sl:
                        exit_px = sl_px
                        end_k = k
                        break
                    if hit_tp:
                        exit_px = tp_px
                        end_k = k
                        break
                fk = sum(fmap.get(int(ts[k]), 0.0) for k in range(i + 1, end_k + 1)) * 10_000.0
                gk = side * (exit_px / en - 1.0) * 10_000.0
                dest.append((int(ts[i]), sym, gk, side * fk, 1.0))

    # 2) 15-coin Funding-Carry + Volatility-Adjusted Reversion combo (H=24h)
    b15_trades: list[tuple[int, str, float, float, float]] = []
    for sym in all_syms:
        arr, fmap, _ = load_any(sym)
        if len(arr) < 800:
            continue
        ts, op, cl, vol, tb = arr[:, 0], arr[:, 1], arr[:, 4], arr[:, 5], arr[:, 6]
        n = len(arr)
        fund_arr = np.array([fmap.get(int(t), 0.0) for t in ts])
        fund_7d = np.convolve(fund_arr, np.ones(168) / 21.0, mode="full")[:n]
        fund_z = _zscore_causal(fund_7d, 720)
        rets = np.zeros(n)
        rets[1:] = np.diff(np.log(np.maximum(cl, 1e-12)))
        for i in range(740, n - 26, 24):
            r24 = (cl[i] / cl[i - 24] - 1.0)
            sc = -0.60 * math.tanh(fund_z[i] / 2.0) - 0.40 * math.tanh(r24 / 0.04)
            if abs(sc) < 0.35:
                continue
            side = 1.0 if sc > 0 else -1.0
            en = float(op[i + 1])
            if en <= 0:
                continue
            f_bp = sum(fmap.get(int(ts[k]), 0.0) for k in range(i + 1, i + 25)) * 10_000.0
            g_bp = side * (float(cl[i + 24]) / en - 1.0) * 10_000.0
            b15_trades.append((int(ts[i]), sym, g_bp, side * f_bp, 0.25))

    con.close()
    bcon.close()

    return [
        _eval_portfolio_trades(core_trades_fixed, "EQWT_4FAM_H24_FIXED"),
        _eval_portfolio_trades(core_trades_eh, "EQWT_4FAM+EH_H24_FIXED"),
        _eval_portfolio_trades(core_trades_tpsl, "EQWT_4FAM_TPSL_2to1"),
        _eval_portfolio_trades(core_trades_tpsl_15, "EQWT_4FAM_TPSL_1.5to1"),
        _eval_portfolio_trades(b15_trades, f"15COIN_FUND_REV_H24 ({len(all_syms)}c)"),
    ]


def main() -> int:
    print("=== PHASE 10B PART 1: Re-audit 25 surviving formulas (real HistoryStore/funding/others) ===", flush=True)
    f_res = reaudit_surviving_1h()
    print("\n=== PHASE 10B PART 2: Real 30d Binance 1m bookDepth audit (DBI) ===", flush=True)
    bd_res = audit_bookdepth_formulas_1m()
    print("\n=== PHASE 10B PART 3: Combined EQWT_4FAM + Emotion/Hedge + 15-coin (Fixed vs TP/SL) ===", flush=True)
    combo_res = run_combo_experiments()

    summary = {
        "surviving_1h": f_res,
        "bookdepth_1m": bd_res,
        "combos": combo_res,
        "tiers": {
            t: [v["fid"] for v in f_res.values() if v["tier"] == t]
            for t in ("TIER1_PROMOTED", "TIER2_MIDDLE", "TIER3_BORDERLINE", "TIER4_WATCHLIST", "DELETE", "FLAT_NEEDS_BOOK", "LOW_N")
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")
    print("Tier breakdown:", summary["tiers"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
