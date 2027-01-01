#!/usr/bin/env python3
"""Rigorous 6-Year Causal Backtest for the KH-OT-TE Unified Operator.

Evaluates KH-OT-TE and every sub-operator honestly across 2021-2026 (BASKET9 futures_um,
PAXG excluded) on 24h (2/d, 2R), 72h (1/d, 3R), and 168h (1/2d, 3R):
  - Exact SL-first intrabar tie-break, exact 8h historical funding
  - BOTH Maker 4 bp RT AND Taker 12 bp RT cost lenses
  - Year-by-year breakdown (2021..2026) — strict gate checks 2025 AND 2026 separately!
  - Sanity checks: ALWAYS_LONG, ALWAYS_SHORT, INTRADAY_NX_v1
  - Also tests macro.db causal overlay (DXY/VIX/stablecoin, exact publication lags)
  - Also tests KH-OT-TE + W_1 regime risk sizing vs flat 1.0x sizing.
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

from app.intraday_engine import ACTIVE_WEIGHTS  # noqa: E402
from app.khot_operator import (  # noqa: E402
    MACRO_DB_DEFAULT,
    _safe_z,
    compute_hamiltonian_state,
    compute_koopman_metrics,
    compute_te_leader_matrix,
    compute_wasserstein_shift,
)
from app.tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT  # noqa: E402

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "khot_operator_6y.json"


def _load_universe() -> tuple[np.ndarray, list[str], dict[str, dict[str, np.ndarray]]]:
    raw: dict[str, dict[str, np.ndarray]] = {}
    for sym in BASKET9:
        db = LAKE_DB_DEFAULT if sym in CORE4 else BASKET_DB_DEFAULT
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
        ix_map = {int(t): i for i, t in enumerate(d["t"])}
        ix = np.array([ix_map[int(t)] for t in t_grid], dtype=np.int64)
        out[sym] = {k: v[ix] for k, v in d.items() if k != "t"}
    return t_grid, syms, out


def _load_macro_causal(t_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Return causal macro risk-on multiplier aligned strictly with publication lag."""
    out = {"stable_d30": np.zeros(len(t_grid)), "vix": np.full(len(t_grid), 20.0), "dxy_d30": np.zeros(len(t_grid))}
    if not MACRO_DB_DEFAULT.exists():
        return out
    con = sqlite3.connect(str(MACRO_DB_DEFAULT))
    try:
        for s_name, out_k, mode in [
            ("stablecoin_mcap_usd", "stable_d30", "pct30"),
            ("dxy_broad", "dxy_d30", "pct30"),
            ("vix", "vix", "level"),
        ]:
            rows = con.execute(
                "SELECT day_ms, value, lag_days FROM series_daily WHERE series=? ORDER BY day_ms ASC",
                (s_name,),
            ).fetchall()
            avail = [(int(r[0]) + int(r[2]) * 86_400_000, float(r[1])) for r in rows if r[1] is not None and float(r[1]) > 0]
            ai = 0
            hist: list[float] = []
            arr = np.zeros(len(t_grid), dtype=np.float64)
            for idx, t_ms in enumerate(t_grid):
                while ai < len(avail) and avail[ai][0] <= int(t_ms):
                    hist.append(avail[ai][1])
                    ai += 1
                if not hist:
                    arr[idx] = 20.0 if mode == "level" else 0.0
                elif mode == "level":
                    arr[idx] = hist[-1]
                else:
                    lb = min(len(hist) - 1, 21 if s_name == "dxy_broad" else 30)
                    arr[idx] = (hist[-1] / max(hist[-1 - lb], 1e-9)) - 1.0
            out[out_k] = arr
    finally:
        con.close()
    return out


def _metrics(bps: list[float], ts: list[int]) -> dict[str, Any]:
    if not bps:
        return {"n": 0, "wr_pct": 0.0, "pf": 0.0, "ev_bp": 0.0, "mdd_pct": 0.0, "by_year": {}}
    a = np.asarray(bps, dtype=np.float64)
    gw, gl = float(np.sum(a[a > 0])), -float(np.sum(a[a < 0]))
    pf = (gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    eq = np.cumprod(1.0 + np.clip(a / 1e4, -0.9, 2.0))
    pk = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    by_y: dict[str, list[float]] = {}
    for b, t_ms in zip(bps, ts):
        y = str(dt.datetime.fromtimestamp(t_ms / 1000.0, tz=dt.UTC).year)
        by_y.setdefault(y, []).append(b)
    y_summary = {y: round(float(np.mean(v)), 1) for y, v in sorted(by_y.items())}
    return {
        "n": int(len(a)),
        "wr_pct": round(float(np.mean(a > 0)) * 100.0, 1),
        "pf": round(pf, 2),
        "ev_bp": round(float(np.mean(a)), 1),
        "mdd_pct": round(mdd, 1),
        "by_year": y_summary,
    }


def _sim_trade(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, f: np.ndarray, atr: np.ndarray,
               i: int, j: int, side: float, hold_h: int, rr: float, fee_rt_bps: float) -> float:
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
    return (side * (exit_px / entry - 1.0) - fee_rt_bps / 1e4 - fund_c) * 1e4


def main() -> None:
    print("Loading BASKET9 6Y futures_um + macro.db...")
    t_grid, syms, data = _load_universe()
    macro = _load_macro_causal(t_grid)
    o = np.column_stack([data[s]["o"] for s in syms])
    h = np.column_stack([data[s]["h"] for s in syms])
    l = np.column_stack([data[s]["l"] for s in syms])
    c = np.column_stack([data[s]["c"] for s in syms])
    v = np.column_stack([data[s]["v"] for s in syms])
    tb = np.column_stack([data[s]["tb"] for s in syms])
    f = np.column_stack([data[s]["f"] for s in syms])

    n, m = c.shape
    lr = np.zeros_like(c)
    lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))
    prev_c = np.vstack([c[0:1], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / np.maximum(prev_c, 1e-12)
    cs_tr = np.vstack([np.zeros((1, m)), np.cumsum(tr, axis=0)])
    atr24 = np.zeros_like(c)
    atr24[23:] = (cs_tr[24:] - cs_tr[:-24]) / 24.0
    delta = np.divide(2.0 * tb - v, v, out=np.zeros_like(v), where=v > 1e-12)

    # Precompute z-scored columns once (strictly causal)
    ret_z = np.column_stack([_safe_z(lr[:, j], 168) for j in range(m)])
    del_z = np.column_stack([_safe_z(delta[:, j], 168) for j in range(m)])
    car_z = np.column_stack([_safe_z(-f[:, j], 336) for j in range(m)])
    vol_z = np.column_stack([_safe_z(np.abs(lr[:, j]), 168) for j in range(m)])
    cs_v = np.vstack([np.zeros((1, m)), np.cumsum(v, axis=0)])
    v_mu72 = np.ones_like(v)
    v_mu72[71:] = np.maximum((cs_v[72:] - cs_v[:-72]) / 72.0, 1e-9)
    v_ratio = v / v_mu72

    # Sample at 12h spacing (00:00, 12:00 UTC) so KH-OT-TE runs cleanly & fast over 6 full years (~4,300 bars)
    sample_bars = list(range(420, n - 170, 24))  # daily causal operator snapshots (~2,160 days)
    print(f"Computing causal KH-OT-TE snapshots on {len(sample_bars)} days (pure NumPy/SciPy)...")

    snap_by_i: dict[int, dict[str, Any]] = {}
    for i in sample_bars:
        idx = i - 1  # strictly causal
        _, te_imp, _ = compute_te_leader_matrix(lr[idx - 259 : idx + 1], syms, lag=4, window=240)
        r24s = np.log(np.maximum(c[idx], 1e-12) / np.maximum(c[idx - 24], 1e-12))
        mean_r24 = float(np.mean(r24s))
        vol24 = np.maximum(1e-5, np.std(lr[idx - 23 : idx + 1], axis=0))
        xs_z = (r24s - mean_r24) / (vol24 * math.sqrt(24.0))
        mom24 = r24s / (vol24 * math.sqrt(24.0))

        row_info = {}
        for j, sym in enumerate(syms):
            smat = np.column_stack([ret_z[idx - 179 : idx + 1, j], del_z[idx - 179 : idx + 1, j],
                                    car_z[idx - 179 : idx + 1, j], vol_z[idx - 179 : idx + 1, j]])
            kp = compute_koopman_metrics(smat, lags=3, reg=0.25)
            w1 = compute_wasserstein_shift(lr[idx - 319 : idx + 1, j], recent_w=48, base_w=240)
            ham = compute_hamiltonian_state(c[idx - 359 : idx + 1, j], w1_dist=w1["w1_dist"], koopman_rho=kp["rho"])
            del6 = float(np.mean(del_z[idx - 5 : idx + 1, j]))
            car7 = float(np.mean(car_z[idx - 167 : idx + 1, j]))
            nx_sc = (
                float(ACTIVE_WEIGHTS["NX_XS_LEADER_MOM"]) * math.tanh(float(xs_z[j]) * 0.65)
                + float(ACTIVE_WEIGHTS["F_MOM_24H"]) * math.tanh(float(mom24[j]) * 0.60)
                + float(ACTIVE_WEIGHTS["F_FUND_FADE"]) * math.tanh(car7 * 0.50)
                + float(ACTIVE_WEIGHTS["F_OF_CONT"]) * math.tanh(del6 * 0.60)
            )
            # Emotion continuation trigger (24h volume spike)
            em_cont = 0.0
            if abs(float(mom24[j])) > 1.5 and float(v_ratio[idx, j]) > 1.5:
                em_cont = 1.0 if float(mom24[j]) > 0 else -1.0
            khot_sc = (
                0.25 * math.tanh(kp["proj_ret"] * 0.9)
                + 0.25 * math.tanh(float(xs_z[j]) * 0.65)
                + 0.20 * math.tanh(car7 * 0.8)
                + 0.15 * math.tanh(float(te_imp[sym]) * 1.2)
                + 0.15 * math.tanh(del6 * 0.7)
            )
            row_info[j] = {
                "nx": nx_sc,
                "kp": kp["proj_ret"],
                "te": float(te_imp[sym]),
                "khot": 0.0 if ham["state"] == "SHOCK_ABSTAIN" else khot_sc,
                "khot_raw": khot_sc,
                "khot_em": (0.0 if ham["state"] == "SHOCK_ABSTAIN" else (0.75 * khot_sc + 0.25 * em_cont)),
                "risk": float(np.clip(w1["w1_risk_scale"] * kp["stability"] * (0.25 if ham["state"] == "SHOCK_ABSTAIN" else (1.0 if ham["state"] == "IMPULSE" else 0.65)), 0.0, 1.0)),
                "state": ham["state"],
                "carry": car7,
                "xs": float(xs_z[j]),
            }
        snap_by_i[i] = row_info

    ts_2025 = int(dt.datetime(2025, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    report: dict[str, Any] = {"universe": syms, "n_days": len(sample_bars), "runs": {}}

    for h_lbl, hold_h, rr in [("24h_2.0R", 24, 2.0), ("72h_3.0R", 72, 3.0), ("168h_3.0R", 168, 3.0)]:
        for fee_lbl, fee in [("maker4", 4.0), ("taker12", 12.0)]:
            key = f"{h_lbl}_{fee_lbl}"
            strat_names = [
                "SANITY_ALWAYS_LONG", "SANITY_ALWAYS_SHORT", "INTRADAY_NX_v1",
                "KOOPMAN_ONLY", "TE_LEADER_ONLY", "KHOT_UNIFIED", "KHOT_W1_SIZED",
                "KHOT_PLUS_EMOTION", "KHOT_MACRO_GATED",
            ]
            full_b: dict[str, list[float]] = {k: [] for k in strat_names}
            full_t: dict[str, list[int]] = {k: [] for k in strat_names}
            oos_b: dict[str, list[float]] = {k: [] for k in strat_names}
            oos_t: dict[str, list[int]] = {k: [] for k in strat_names}
            oos_longs: dict[str, int] = {k: 0 for k in strat_names}

            for i in sample_bars:
                info = snap_by_i[i]
                t_ms = int(t_grid[i])
                is_oos = t_ms >= ts_2025
                # Macro causal gate: cut size on VIX > 28 or rising DXY + contracting stablecoins
                vix_v = float(macro["vix"][i])
                dxy_v = float(macro["dxy_d30"][i])
                st_v = float(macro["stable_d30"][i])
                macro_scale = 0.4 if (vix_v > 28.0 or (dxy_v > 0.03 and st_v < 0.0)) else 1.0

                picks = {
                    "SANITY_ALWAYS_LONG": (0, 1.0, 1.0),
                    "SANITY_ALWAYS_SHORT": (0, -1.0, 1.0),
                    "INTRADAY_NX_v1": max(((j, info[j]["nx"], 1.0) for j in range(m)), key=lambda x: abs(x[1])),
                    "KOOPMAN_ONLY": max(((j, info[j]["kp"], 1.0) for j in range(m)), key=lambda x: abs(x[1])),
                    "TE_LEADER_ONLY": max(((j, info[j]["te"], 1.0) for j in range(m)), key=lambda x: abs(x[1])),
                    "KHOT_UNIFIED": max(((j, info[j]["khot"], 1.0) for j in range(m)), key=lambda x: abs(x[1])),
                    "KHOT_W1_SIZED": max(((j, info[j]["khot"], info[j]["risk"]) for j in range(m)), key=lambda x: abs(x[1])),
                    "KHOT_PLUS_EMOTION": max(((j, info[j]["khot_em"], info[j]["risk"]) for j in range(m)), key=lambda x: abs(x[1])),
                    "KHOT_MACRO_GATED": max(((j, info[j]["khot_em"], info[j]["risk"] * macro_scale) for j in range(m)), key=lambda x: abs(x[1])),
                }
                for sn, (j, sc, sz) in picks.items():
                    if abs(sc) < 1e-6:
                        continue
                    side = 1.0 if sc > 0 else -1.0
                    bp = _sim_trade(o, h, l, c, f, atr24, i, j, side, hold_h, rr, fee) * sz
                    full_b[sn].append(bp)
                    full_t[sn].append(t_ms)
                    if is_oos:
                        oos_b[sn].append(bp)
                        oos_t[sn].append(t_ms)
                        if side > 0:
                            oos_longs[sn] += 1

            summary = {}
            for sn in strat_names:
                fm = _metrics(full_b[sn], full_t[sn])
                om = _metrics(oos_b[sn], oos_t[sn])
                om["long_pct"] = round(oos_longs[sn] / max(1, om["n"]) * 100.0, 1)
                summary[sn] = {"full": fm, "oos": om}
            al_o = summary["SANITY_ALWAYS_LONG"]["oos"]["ev_bp"]
            as_o = summary["SANITY_ALWAYS_SHORT"]["oos"]["ev_bp"]
            nx_o = summary["INTRADAY_NX_v1"]["oos"]["ev_bp"]
            floor_ev = max(al_o, as_o, nx_o)
            print(f"\n=== {key} (gate > max(AL={al_o:+.1f}, AS={as_o:+.1f}, NX={nx_o:+.1f}) = {floor_ev:+.1f}bp) ===")
            for sn in strat_names:
                fm, om = summary[sn]["full"], summary[sn]["oos"]
                y25 = om["by_year"].get("2025", 0.0)
                y26 = om["by_year"].get("2026", 0.0)
                gate = (
                    not sn.startswith(("SANITY_", "INTRADAY_"))
                    and om["ev_bp"] > floor_ev and om["pf"] > 1.10 and y25 > 0 and y26 > 0
                )
                summary[sn]["gate_pass"] = gate
                mark = "PASS" if gate else "----"
                print(f"  {sn:20s} full={fm['ev_bp']:+5.1f}(PF {fm['pf']:.2f} DD {fm['mdd_pct']:5.1f}%) | oos={om['ev_bp']:+5.1f}(PF {om['pf']:.2f} L={om['long_pct']:4.1f}% 25={y25:+.1f} 26={y26:+.1f}) [{mark}]")
            report["runs"][key] = summary

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
