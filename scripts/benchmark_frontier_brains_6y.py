#!/usr/bin/env python3
"""Phase 11C: Causal 6Y benchmark of frontier lightweight meta-brains vs EQWT+EH baseline.

Tests strictly on 2021-2024 Design -> Blind 2025-2026 OOS (Maker 4 bp RT, exact 8h funding,
0.25x slot / 1.0x hard gross cap, causal close[t-1] -> open[t]):
  1. EQWT_5EXPERT (fixed equal weight: DVOL, Basis, Levy, W1, Funding-Fade)
  2. LinearRidgeControl (L2=200 linear baseline fitted strictly on 2021-2024)
  3. LiquidESNBrain (MIT CfC-inspired input-modulated leaky reservoir + Ridge readout)
  4. OnlineHedgeMoE (no-regret multiplicative weights across 5 orthogonal experts)
  5. OnlineHedgeMoE + AdaptiveConformalGate (regime-aware uncertainty abstention!)

Outputs gitignored data/phase11c_frontier_brains_6y.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.frontier_brains import (
    AdaptiveConformalGate,
    LinearRidgeControl,
    LiquidESNBrain,
    OnlineHedgeMoE,
)
from scripts.backtest_eqwt_eh_6y_mtm import (
    CORE_SYMS,
    EXT_DB,
    LAKE_DB,
    SPLIT_MS,
    _zscore_causal,
)

OUT_JSON = ROOT / "data" / "phase11c_frontier_brains_6y.json"


def build_feature_rows() -> dict[str, dict[str, np.ndarray]]:
    import sqlite3
    con = sqlite3.connect(str(LAKE_DB))
    econ = sqlite3.connect(str(EXT_DB))
    dvol_map = {
        cur: {int(t): float(c) for t, c in econ.execute("SELECT open_time_ms, close FROM deribit_dvol WHERE currency=?", (cur,))}
        for cur in ("BTC", "ETH")
    }
    econ.close()

    out: dict[str, dict[str, np.ndarray]] = {}
    for sym in CORE_SYMS:
        rows = con.execute(
            """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
               FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms ASC""",
            (sym,),
        ).fetchall()
        fmap = {
            int(t): float(r or 0.0)
            for t, r in con.execute("SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um'", (sym,))
        }
        smap = {
            int(t): float(c)
            for t, c in con.execute("SELECT open_time_ms, close FROM bars WHERE symbol=? AND market='spot' AND interval='1h'", (sym,))
        }
        arr = np.asarray(rows, dtype=np.float64)
        ts, op, cl, vol, tb = arr[:, 0], arr[:, 1], arr[:, 4], arr[:, 5], arr[:, 6]
        n = len(arr)
        dcur = "ETH" if sym == "ETHUSDT" else "BTC"
        dv = np.zeros(n)
        lv = 0.0
        for i in range(n):
            v = dvol_map[dcur].get(int(ts[i]), 0.0)
            if v > 0 and math.isfinite(v):
                lv = v
            dv[i] = lv
        dv_chg = np.zeros(n)
        for i in range(24, n):
            if dv[i - 24] > 0:
                dv_chg[i] = (dv[i] - dv[i - 24]) / dv[i - 24]

        basis = np.array([((cl[i] / smap[int(ts[i])] - 1.0) * 10_000.0) if int(ts[i]) in smap and smap[int(ts[i])] > 0 else 0.0 for i in range(n)])
        basis_z = _zscore_causal(basis, 168)
        f_arr = np.array([fmap.get(int(ts[i]), 0.0) for i in range(n)])
        f_7d = np.convolve(f_arr, np.ones(168) / 21.0, mode="full")[:n]
        f_z = _zscore_causal(f_7d, 720)
        imb = np.where(vol > 1e-9, (tb / np.maximum(vol, 1e-12)) - 0.5, 0.0)
        rets = np.zeros(n)
        rets[1:] = np.diff(np.log(np.maximum(cl, 1e-12)))

        # Non-overlapping daily samples (stride=24, H=24h)
        X_rows, y_rows, t_rows, f_rows, hv_rows = [], [], [], [], []
        for i in range(740, n - 26, 24):
            s_dv = math.tanh(dv_chg[i] / 0.08)
            s_bs = -math.tanh(basis_z[i] / 2.0)
            xr = np.cumsum(rets[i - 23 : i + 1])
            xf = np.cumsum(imb[i - 23 : i + 1])
            s_lv = math.tanh(float(np.sum(xr[:-1] * np.diff(xf) - xf[:-1] * np.diff(xr))) * 20.0)
            rr = float(np.abs(rets[i - 23 : i + 1]).mean())
            rf = float(np.abs(rets[i - 167 : i - 23]).mean()) + 1e-9
            s_w1 = -math.tanh((rr / rf - 1.0) * 1.5)
            s_eh = -math.tanh(f_z[i] / 2.0)
            en = float(op[i + 1])
            if en <= 0:
                continue
            raw_r = float(cl[i + 24] / en - 1.0)
            fund_r = float(np.sum(f_arr[i + 1 : i + 25]))
            X_rows.append([s_dv, s_bs, s_lv, s_w1, s_eh])
            y_rows.append(raw_r)
            t_rows.append(float(ts[i]))
            f_rows.append(fund_r)
            hv_rows.append(1.0 if rr > rf * 1.15 else 0.0)
        out[sym] = {
            "X": np.asarray(X_rows, dtype=np.float64),
            "y": np.asarray(y_rows, dtype=np.float64),
            "ts": np.asarray(t_rows, dtype=np.float64),
            "f": np.asarray(f_rows, dtype=np.float64),
            "hv": np.asarray(hv_rows, dtype=np.float64),
        }
    con.close()
    return out


def eval_scores(name: str, trades_is: list[float], trades_oos: list[float]) -> dict[str, Any]:
    def st(xs: list[float]) -> dict[str, Any]:
        if not xs:
            return {"n": 0, "wr": 0.0, "bp": 0.0, "pf": 0.0, "sh": 0.0, "mdd": 0.0}
        a = np.asarray(xs, dtype=np.float64)
        g = float(a[a > 0].sum())
        l = float(-a[a < 0].sum())
        pf = g / l if l > 1e-9 else 0.0
        sd = float(np.std(a))
        sh = (float(np.mean(a)) / sd * math.sqrt(365.0 / 1.0)) if sd > 1e-9 else 0.0
        # 0.25x slot scaling for realistic equity path
        eq = 10.0
        pk = 10.0
        mdd = 0.0
        for r in a:
            eq *= max(0.01, 1.0 + (float(r) * 0.25) / 10_000.0)
            pk = max(pk, eq)
            mdd = min(mdd, (eq / pk - 1.0) * 100.0)
        return {
            "n": len(xs),
            "wr": round(float((a > 0).mean() * 100.0), 2),
            "bp": round(float(a.mean()), 2),
            "pf": round(pf, 3),
            "sh_trade": round(sh, 2),
            "mdd_pct": round(mdd, 2),
            "eq10_025x": round(eq, 2),
        }

    is_s, oos_s = st(trades_is), st(trades_oos)
    print(
        f"  {name:26s} | IS n={is_s['n']:4d} bp={is_s['bp']:+6.2f} PF={is_s['pf']:.3f} | "
        f"OOS n={oos_s['n']:4d} WR={oos_s['wr']:5.1f}% bp={oos_s['bp']:+6.2f} PF={oos_s['pf']:.3f} MDD={oos_s['mdd_pct']:5.1f}% $10->{oos_s['eq10_025x']:.2f}",
        flush=True,
    )
    return {"name": name, "is": is_s, "oos": oos_s}


def main() -> int:
    print("Building aligned daily feature matrices for Phase 11C frontier brain benchmark...", flush=True)
    ds = build_feature_rows()
    fee_bp = 4.0  # Maker 4bp RT

    # Pool IS across all 4 coins for Ridge & LiquidESN (fit strictly < SPLIT_MS!)
    X_is_all = np.vstack([ds[s]["X"][ds[s]["ts"] < SPLIT_MS] for s in CORE_SYMS])
    y_is_all = np.concatenate([ds[s]["y"][ds[s]["ts"] < SPLIT_MS] for s in CORE_SYMS])

    ridge = LinearRidgeControl(alpha=200.0)
    ridge.fit(X_is_all, y_is_all)

    esn = LiquidESNBrain(n_inputs=5, n_reservoir=32, spectral_radius=0.85, ridge_alpha=150.0, seed=42)
    esn.fit(X_is_all, y_is_all)

    buckets: dict[str, tuple[list[float], list[float]]] = {
        "EQWT_5EXPERT": ([], []),
        "LINEAR_RIDGE_L2": ([], []),
        "LIQUID_ESN_CFC": ([], []),
        "ONLINE_HEDGE_MOE": ([], []),
        "HEDGE_MOE+CONFORMAL": ([], []),
    }

    for sym in CORE_SYMS:
        X, y, ts, f, hv = ds[sym]["X"], ds[sym]["y"], ds[sym]["ts"], ds[sym]["f"], ds[sym]["hv"]
        ridge_p = ridge.predict(X)
        esn.reset_state()
        esn_p = esn.predict_stream(X)
        moe = OnlineHedgeMoE(n_experts=5, eta=0.10, decay=0.990)
        cg = AdaptiveConformalGate(window=120, alpha=0.25)

        for i in range(len(X)):
            idx = 0 if ts[i] < SPLIT_MS else 1
            ret_bp = float(y[i]) * 10_000.0
            f_bp = float(f[i]) * 10_000.0
            high_vol = bool(hv[i] > 0.5)

            # 1) Equal weight 5 experts
            s_eq = float(np.mean(X[i]))
            if abs(s_eq) >= 0.20:
                sd = 1.0 if s_eq > 0 else -1.0
                buckets["EQWT_5EXPERT"][idx].append(sd * (ret_bp - f_bp) - fee_bp)

            # 2) Regularized Ridge
            pr_bp = float(ridge_p[i]) * 10_000.0
            if abs(pr_bp) >= 8.0:
                sd = 1.0 if pr_bp > 0 else -1.0
                buckets["LINEAR_RIDGE_L2"][idx].append(sd * (ret_bp - f_bp) - fee_bp)

            # 3) Liquid ESN (CfC-inspired)
            pe_bp = float(esn_p[i]) * 10_000.0
            if abs(pe_bp) >= 8.0:
                sd = 1.0 if pe_bp > 0 else -1.0
                buckets["LIQUID_ESN_CFC"][idx].append(sd * (ret_bp - f_bp) - fee_bp)

            # 4) Online Hedge MoE (causal — predict BEFORE update!)
            pm = moe.predict(X[i])
            if abs(pm) >= 0.20:
                sd = 1.0 if pm > 0 else -1.0
                buckets["ONLINE_HEDGE_MOE"][idx].append(sd * (ret_bp - f_bp) - fee_bp)

            # 5) Online Hedge MoE + Adaptive Conformal Abstention Gate
            pm_bp = pm * 45.0
            if abs(pm) >= 0.20 and cg.should_trade(pm_bp, high_vol, min_edge_bp=9.0):
                sd = 1.0 if pm > 0 else -1.0
                buckets["HEDGE_MOE+CONFORMAL"][idx].append(sd * (ret_bp - f_bp) - fee_bp)

            # Strictly causal update AFTER outcome realized
            moe.update(X[i], float(y[i] - f[i]))
            cg.update(pm_bp, ret_bp, high_vol)

    results = [eval_scores(k, v[0], v[1]) for k, v in buckets.items()]
    OUT_JSON.write_text(json.dumps({"results": results}, indent=2))
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
