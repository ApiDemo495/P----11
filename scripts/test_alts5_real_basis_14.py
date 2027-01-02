#!/usr/bin/env python3
"""Step 14 (A3): Fair generalization test of HEDGE_MOE+CONF on 5 UNSEEN alts
(XRP, ADA, DOGE, AVAX, LINK) WITH real 6Y Binance Vision spot-perp basis!

Never touches CORE4 tuning — strictly evaluates the exact locked HEDGE_MOE+CONF
hyperparameters (eta=0.10, decay=0.990, thresh=0.20, min_edge_bp=9.0, SL=2.5x ATR).
Outputs gitignored data/step14_alts5_real_basis.json.
"""
from __future__ import annotations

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

from scripts.backtest_eqwt_eh_6y_mtm import CORE_SYMS, EXT_DB, _zscore_causal
from scripts.backtest_step12_mtm_6y import load_panel_with_experts
from scripts.research_step13_hedgemoe_matrix import EXTRA5, RB_DB, sim_portfolio

OUT_JSON = ROOT / "data" / "step14_alts5_real_basis.json"


def load_9coin_real_basis() -> tuple[list[int], dict[str, dict[str, np.ndarray]]]:
    ts_grid, panel = load_panel_with_experts()
    econ = sqlite3.connect(str(EXT_DB))
    btc_dvol = {int(t): float(c) for t, c in econ.execute("SELECT open_time_ms, close FROM deribit_dvol WHERE currency='BTC'")}
    econ.close()

    rcon = sqlite3.connect(str(RB_DB))
    raw: dict[str, dict[int, tuple[float, ...]]] = {}
    smaps: dict[str, dict[int, float]] = {}
    fmaps: dict[str, dict[int, float]] = {}
    common = set(ts_grid)
    for sym in EXTRA5:
        rows = rcon.execute(
            "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' ORDER BY open_time_ms ASC",
            (sym,),
        ).fetchall()
        raw[sym] = {int(r[0]): tuple(float(x or 0.0) for x in r[1:]) for r in rows}
        smaps[sym] = {
            int(t): float(c)
            for t, c in rcon.execute("SELECT open_time_ms, close FROM bars WHERE symbol=? AND market='spot' AND interval='1h'", (sym,))
        }
        common &= set(raw[sym].keys()) & set(smaps[sym].keys())
        fmaps[sym] = {
            int(t): float(r or 0.0)
            for t, r in rcon.execute("SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um'", (sym,))
        }
    rcon.close()

    ts9 = sorted(common)
    idx_map = {t: idx for idx, t in enumerate(ts_grid)}
    keep_idx = np.array([idx_map[t] for t in ts9], dtype=np.int64)
    p9: dict[str, dict[str, np.ndarray]] = {s: {k: v[keep_idx] for k, v in panel[s].items()} for s in CORE_SYMS}

    n = len(ts9)
    dv = np.zeros(n)
    lv = 0.0
    for i, t in enumerate(ts9):
        v = btc_dvol.get(t, 0.0)
        if v > 0 and math.isfinite(v):
            lv = v
        dv[i] = lv
    dv_chg = np.zeros(n)
    for i in range(24, n):
        if dv[i - 24] > 0:
            dv_chg[i] = (dv[i] - dv[i - 24]) / dv[i - 24]

    for sym in EXTRA5:
        op = np.array([raw[sym][t][0] for t in ts9], dtype=np.float64)
        hi = np.array([raw[sym][t][1] for t in ts9], dtype=np.float64)
        lo = np.array([raw[sym][t][2] for t in ts9], dtype=np.float64)
        cl = np.array([raw[sym][t][3] for t in ts9], dtype=np.float64)
        vol = np.array([raw[sym][t][4] for t in ts9], dtype=np.float64)
        tb = np.array([raw[sym][t][5] for t in ts9], dtype=np.float64)
        s_arr = np.array([smaps[sym][t] for t in ts9], dtype=np.float64)
        f_arr = np.array([fmaps[sym].get(t, 0.0) for t in ts9], dtype=np.float64)

        basis = np.where((s_arr > 0) & (cl > 0), (cl / np.maximum(s_arr, 1e-12) - 1.0) * 10_000.0, 0.0)
        basis_z = _zscore_causal(basis, 168)
        f_7d = np.convolve(f_arr, np.ones(168) / 21.0, mode="full")[:n]
        f_z = _zscore_causal(f_7d, 720)
        imb = np.where(vol > 1e-9, (tb / np.maximum(vol, 1e-12)) - 0.5, 0.0)
        rets = np.zeros(n)
        rets[1:] = np.diff(np.log(np.maximum(cl, 1e-12)))
        prev_c = np.roll(cl, 1)
        prev_c[0] = cl[0]
        tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
        atr24 = np.convolve(tr, np.ones(24) / 24.0, mode="full")[:n]
        experts = np.zeros((n, 5), dtype=np.float64)
        high_vol = np.zeros(n, dtype=np.float64)
        for i in range(740, n):
            s_dv = math.tanh(dv_chg[i] / 0.08)
            s_bs = -math.tanh(basis_z[i] / 2.0)  # REAL spot-perp basis!
            xr = np.cumsum(rets[i - 23 : i + 1])
            xf = np.cumsum(imb[i - 23 : i + 1])
            s_lv = math.tanh(float(np.sum(xr[:-1] * np.diff(xf) - xf[:-1] * np.diff(xr))) * 20.0)
            rr = float(np.abs(rets[i - 23 : i + 1]).mean())
            rf = float(np.abs(rets[i - 167 : i - 23]).mean()) + 1e-9
            s_w1 = -math.tanh((rr / rf - 1.0) * 1.5)
            s_eh = -math.tanh(f_z[i] / 2.0)
            experts[i] = (s_dv, s_bs, s_lv, s_w1, s_eh)
            high_vol[i] = 1.0 if rr > rf * 1.15 else 0.0
        p9[sym] = {
            "open": op, "high": hi, "low": lo, "close": cl,
            "fund": f_arr, "atr24": atr24, "experts": experts, "high_vol": high_vol,
        }
    return ts9, p9


def main() -> int:
    ts9, p9 = load_9coin_real_basis()
    print(f"Aligned 9-coin REAL spot-perp basis panel: {len(ts9)} hourly bars", flush=True)
    all9 = CORE_SYMS + EXTRA5
    res: list[dict[str, Any]] = []
    for label, syms, fee in [
        ("CORE4_REAL_BASIS_MKR4", CORE_SYMS, 4.0),
        ("CORE4_REAL_BASIS_TKR10", CORE_SYMS, 10.0),
        ("ALTS5_UNSEEN_REAL_BASIS_MKR4", EXTRA5, 4.0),
        ("ALTS5_UNSEEN_REAL_BASIS_TKR10", EXTRA5, 10.0),
        ("BASKET9_REAL_BASIS_MKR4", all9, 4.0),
        ("BASKET9_REAL_BASIS_TKR10", all9, 10.0),
    ]:
        res.append(sim_portfolio(ts9, p9, syms, fee_rt_bp=fee, label=label))
    OUT_JSON.write_text(json.dumps({"n_bars": len(ts9), "results": res}, indent=2))
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
