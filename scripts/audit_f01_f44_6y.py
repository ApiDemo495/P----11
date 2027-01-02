"""Causal 6Y audit of ALL 44 existing formulas (F01-F44) on lake.db futures_um 1h bars.

Strict anti-overfitting split:
  - DESIGN (IS): 2021-01-01 .. 2024-12-31
  - BLIND OOS:   2025-01-01 .. latest
Every signal evaluated at bar close t enters at bar open t+1 and exits at close t+H
with exact 8h funding from lake.db, Maker 4 bp RT, and Taker 12 bp RT side by side.
Writes full JSON receipt to gitignored data/phase9_f01_f44_audit.json.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.formulas import FORMULA_NAMES, compute_all
from app.models import FormulaContext

LAKE_DB = Path("data/market_store/lake.db")
OUT_JSON = Path("data/phase9_f01_f44_audit.json")
CORE_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
SPLIT_MS = 1735689600_000  # 2025-01-01 00:00:00 UTC


def load_sym(conn: sqlite3.Connection, sym: str) -> tuple[np.ndarray, dict[int, float]]:
    rows = conn.execute(
        """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
           FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
           ORDER BY open_time_ms ASC""",
        (sym,),
    ).fetchall()
    f_rows = conn.execute(
        """SELECT open_time_ms, funding_rate FROM funding
           WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC""",
        (sym,),
    ).fetchall()
    fmap = {int(t): float(r or 0.0) for t, r in f_rows}
    return np.asarray(rows, dtype=np.float64), fmap


def cum_funding(ts_arr: np.ndarray, fmap: dict[int, float], i0: int, i1: int) -> float:
    s = 0.0
    for k in range(i0, min(i1 + 1, len(ts_arr))):
        s += fmap.get(int(ts_arr[k]), 0.0)
    return s


def summarize(vals: list[float], rets_bp: list[float], fund_bp: list[float]) -> dict[str, float | int]:
    if len(vals) < 50:
        return {"n": len(vals), "ic": 0.0, "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "std": 0.0}
    va = np.asarray(vals, dtype=np.float64)
    ra = np.asarray(rets_bp, dtype=np.float64)
    fa = np.asarray(fund_bp, dtype=np.float64)
    sd = float(np.std(va))
    if sd < 1e-12:
        return {"n": len(vals), "ic": 0.0, "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "std": 0.0}
    ic = float(spearmanr(va, ra).statistic)
    if not np.isfinite(ic):
        ic = 0.0
    # Trade active non-zero readings: side = sign(val)
    nz = np.abs(va) > 1e-9
    if int(nz.sum()) < 30:
        return {"n": int(nz.sum()), "ic": round(ic, 4), "wr": 0.0, "mkr_bp": 0.0, "tkr_bp": 0.0, "pf_mkr": 0.0, "std": round(sd, 6)}
    sgn = np.sign(va[nz])
    gross = sgn * ra[nz] - sgn * fa[nz]
    mkr = gross - 4.0
    tkr = gross - 12.0
    gains = float(mkr[mkr > 0].sum())
    losses = float(-mkr[mkr < 0].sum())
    pf = gains / losses if losses > 1e-9 else (9.99 if gains > 0 else 0.0)
    return {
        "n": int(nz.sum()),
        "ic": round(ic, 4),
        "wr": round(float((mkr > 0).mean()) * 100.0, 2),
        "mkr_bp": round(float(mkr.mean()), 2),
        "tkr_bp": round(float(tkr.mean()), 2),
        "pf_mkr": round(pf, 3),
        "std": round(sd, 6),
    }


def main() -> None:
    conn = sqlite3.connect(LAKE_DB)
    # Use H=24h (tf5 max) and H=6h (tf2 max), striding every 6h for fast full-6Y coverage
    horizons = (6, 24)
    stride = 24
    win = 260
    store: dict[int, dict[int, dict[str, list[float]]]] = {
        fid: {
            h: {
                "is_v": [], "is_r": [], "is_f": [],
                "oos_v": [], "oos_r": [], "oos_f": [],
            }
            for h in horizons
        }
        for fid in range(1, 45)
    }

    # Preload all 4 symbols so `others` supplies real cross-asset closes
    data: dict[str, tuple[np.ndarray, dict[int, float]]] = {s: load_sym(conn, s) for s in CORE_SYMS}
    # Build ts -> close lookup for cross-asset `others`
    close_maps: dict[str, dict[int, float]] = {
        s: {int(r[0]): float(r[4]) for r in data[s][0]} for s in CORE_SYMS
    }

    for sym in CORE_SYMS:
        arr, fmap = data[sym]
        n = len(arr)
        ts = arr[:, 0]
        op, hi, lo, cl, vol = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
        print(f"Auditing {sym}: {n} 1h bars (stride={stride})...", flush=True)
        last_f = 0.0
        for i in range(win, n - 26, stride):
            t_ms = int(ts[i])
            if t_ms in fmap:
                last_f = fmap[t_ms]
            ow = op[i - win + 1 : i + 1].tolist()
            hw = hi[i - win + 1 : i + 1].tolist()
            lw = lo[i - win + 1 : i + 1].tolist()
            cw = cl[i - win + 1 : i + 1].tolist()
            vw = vol[i - win + 1 : i + 1].tolist()
            tw = [float(int(x) // 1000) for x in ts[i - win + 1 : i + 1]]
            ts_win = ts[i - win + 1 : i + 1]
            others = {
                osym[:3]: [close_maps[osym].get(int(t0), 0.0) for t0 in ts_win]
                for osym in CORE_SYMS if osym != sym
            }
            ctx = FormulaContext(
                symbol=sym[:3],
                tf="tf5",
                W=win,
                P=cw,
                V=vw,
                T=tw,
                O=ow,
                H=hw,
                L=lw,
                funding=last_f,
                others=others,
                hist={},
            )
            try:
                res = compute_all(ctx)
                vals = res if isinstance(res, dict) else (getattr(res, "values", None) or {})
            except (ValueError, TypeError, ZeroDivisionError, KeyError, IndexError, RuntimeError):
                continue
            bucket = "is" if t_ms < SPLIT_MS else "oos"
            entry = float(op[i + 1])
            if entry <= 0:
                continue
            for h in horizons:
                exit_px = float(cl[i + h])
                ret_bp = (exit_px / entry - 1.0) * 10_000.0
                f_bp = cum_funding(ts, fmap, i + 1, i + h) * 10_000.0
                for fid in range(1, 45):
                    v = vals.get(fid)
                    if v is None or not np.isfinite(float(v)):
                        continue
                    s = store[fid][h]
                    s[f"{bucket}_v"].append(float(v))
                    s[f"{bucket}_r"].append(ret_bp)
                    s[f"{bucket}_f"].append(f_bp)
    conn.close()

    report: dict[str, dict] = {}
    keep_list, replace_list = [], []
    print("\n=== F01-F44 6Y CAUSAL AUDIT (2021-2024 DESIGN vs 2025-2026 BLIND OOS, H=24h) ===")
    print(f"{'ID':>4} {'Name':<24} {'IS_IC':>7} {'IS_Mkr':>7} {'IS_PF':>6} {'OOS_IC':>7} {'OOS_Mkr':>7} {'OOS_WR':>6} {'OOS_PF':>6} {'VERDICT'}")
    for fid in range(1, 45):
        name = FORMULA_NAMES.get(fid, f"F{fid:02d}")[:24]
        s24 = store[fid][24]
        s6 = store[fid][6]
        is24 = summarize(s24["is_v"], s24["is_r"], s24["is_f"])
        oos24 = summarize(s24["oos_v"], s24["oos_r"], s24["oos_f"])
        is6 = summarize(s6["is_v"], s6["is_r"], s6["is_f"])
        oos6 = summarize(s6["oos_v"], s6["oos_r"], s6["oos_f"])
        # Strict design-only verdict: KEEP only if IS_Mkr > 0 and IS_PF > 1.02 at 24h or 6h
        keep = (float(is24["mkr_bp"]) > 0.0 and float(is24["pf_mkr"]) > 1.02) or (
            float(is6["mkr_bp"]) > 0.0 and float(is6["pf_mkr"]) > 1.02
        )
        verdict = "KEEP" if keep else "DELETE/REPLACE"
        (keep_list if keep else replace_list).append(f"F{fid:02d}")
        report[f"F{fid:02d}"] = {
            "id": fid, "name": FORMULA_NAMES.get(fid, ""),
            "h24_is": is24, "h24_oos": oos24, "h6_is": is6, "h6_oos": oos6,
            "verdict": verdict,
        }
        print(
            f"F{fid:02d}  {name:<24} {is24['ic']:+7.4f} {is24['mkr_bp']:+7.2f} {is24['pf_mkr']:6.3f} "
            f"{oos24['ic']:+7.4f} {oos24['mkr_bp']:+7.2f} {oos24['wr']:5.1f}% {oos24['pf_mkr']:6.3f} {verdict}"
        )

    summary = {"keep_count": len(keep_list), "replace_count": len(replace_list), "keep": keep_list, "replace": replace_list, "formulas": report}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSUMMARY: KEEP={len(keep_list)} {keep_list} | DELETE/REPLACE={len(replace_list)}")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
