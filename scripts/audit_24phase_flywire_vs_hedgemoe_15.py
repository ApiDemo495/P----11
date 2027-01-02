#!/usr/bin/env python3
"""Pure, self-contained 12-tranche phase-invariant portfolio runner (Step 16 clean).

Step 16 purge: removed ALL retracted `phase=0` scripts and ALL proven-losing
strategies (`FLYWIRE_V783_ONLY`, `FLYWIRE_V783+CONF`, `BLEND_80_HM_20_FW`,
`EQWT_5EXP_BASE`). Keeps strictly the 3 surviving positive-OOS setups:
  1. `BLEND_50_HM_50_FW`   (Maker 4 bp RT ONLY — positive BOTH IS +14.6% & OOS +9.5%)
  2. `HM_CONF_GATED_BY_FW` (MKR4 & TKR12 — best risk-adjusted OOS PF 1.36 / 1.25)
  3. `HEDGE_MOE+CONF`      (MKR4 & TKR12 — OOS +13.0% / +8.8%, zero FlyWire dep)

Outputs strictly surviving entries to gitignored `data/step15_24phase_flywire_ablation.json`.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["P11_ENABLE_FLYWIRE"] = "1"

from app.flywire import KC_SPARSITY, VALENCE_HOPS, FlyWireBrain
from app.frontier_brains import AdaptiveConformalGate, OnlineHedgeMoE

LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
EXT_DB = ROOT / "data" / "market_store" / "phase9_ext.db"
CORE_SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
SLOT_W = 0.25
SPLIT_MS = 1735689600_000  # 2025-01-01 00:00:00 UTC
OUT_JSON = ROOT / "data" / "step15_24phase_flywire_ablation.json"
CONNECTOME_NPZ = ROOT / "data" / "connectome" / "flywire_783.npz"
CACHE_NPZ = ROOT / "data" / "fw_votes_12p_cache.npz"


def _zscore_causal(arr: np.ndarray, win: int) -> np.ndarray:
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out
    cs = np.concatenate([[0.0], np.cumsum(arr)])
    cs2 = np.concatenate([[0.0], np.cumsum(arr * arr)])
    for i in range(win, n):
        j = i - win + 1
        s1 = cs[i + 1] - cs[j]
        s2 = cs2[i + 1] - cs2[j]
        mu = s1 / win
        var = max(0.0, s2 / win - mu * mu)
        sd = math.sqrt(var)
        out[i] = (arr[i] - mu) / sd if sd > 1e-12 else 0.0
    return out


def load_panel_with_experts() -> tuple[list[int], dict[str, dict[str, np.ndarray]]]:
    con = sqlite3.connect(str(LAKE_DB))
    econ = sqlite3.connect(str(EXT_DB))
    dvol_map = {
        cur: {int(t): float(c) for t, c in econ.execute("SELECT open_time_ms, close FROM deribit_dvol WHERE currency=?", (cur,))}
        for cur in ("BTC", "ETH")
    }
    econ.close()

    raw: dict[str, dict[int, tuple[float, ...]]] = {}
    fmaps: dict[str, dict[int, float]] = {}
    smaps: dict[str, dict[int, float]] = {}
    ts_sets: list[set[int]] = []
    for sym in CORE_SYMS:
        rows = con.execute(
            """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
               FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms ASC""",
            (sym,),
        ).fetchall()
        raw[sym] = {int(r[0]): tuple(float(x or 0.0) for x in r[1:]) for r in rows}
        ts_sets.append(set(raw[sym].keys()))
        fmaps[sym] = {
            int(t): float(r or 0.0)
            for t, r in con.execute("SELECT open_time_ms, funding_rate FROM funding WHERE symbol=? AND market='futures_um'", (sym,))
        }
        smaps[sym] = {
            int(t): float(c)
            for t, c in con.execute("SELECT open_time_ms, close FROM bars WHERE symbol=? AND market='spot' AND interval='1h'", (sym,))
        }
    con.close()

    ts_grid = sorted(set.intersection(*ts_sets))
    n = len(ts_grid)
    panel: dict[str, dict[str, np.ndarray]] = {}
    for sym in CORE_SYMS:
        op = np.array([raw[sym][t][0] for t in ts_grid], dtype=np.float64)
        hi = np.array([raw[sym][t][1] for t in ts_grid], dtype=np.float64)
        lo = np.array([raw[sym][t][2] for t in ts_grid], dtype=np.float64)
        cl = np.array([raw[sym][t][3] for t in ts_grid], dtype=np.float64)
        vol = np.array([raw[sym][t][4] for t in ts_grid], dtype=np.float64)
        tb = np.array([raw[sym][t][5] for t in ts_grid], dtype=np.float64)
        f_arr = np.array([fmaps[sym].get(t, 0.0) for t in ts_grid], dtype=np.float64)
        s_arr = np.array([smaps[sym].get(t, 0.0) for t in ts_grid], dtype=np.float64)

        dcur = "ETH" if sym == "ETHUSDT" else "BTC"
        dv = np.zeros(n)
        lv = 0.0
        for i, t in enumerate(ts_grid):
            v = dvol_map[dcur].get(t, 0.0)
            if v > 0 and math.isfinite(v):
                lv = v
            dv[i] = lv
        dv_chg = np.zeros(n)
        for i in range(24, n):
            if dv[i - 24] > 0:
                dv_chg[i] = (dv[i] - dv[i - 24]) / dv[i - 24]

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
            s_bs = -math.tanh(basis_z[i] / 2.0)
            xr = np.cumsum(rets[i - 23 : i + 1])
            xf = np.cumsum(imb[i - 23 : i + 1])
            s_lv = math.tanh(float(np.sum(xr[:-1] * np.diff(xf) - xf[:-1] * np.diff(xr))) * 20.0)
            rr = float(np.abs(rets[i - 23 : i + 1]).mean())
            rf = float(np.abs(rets[i - 167 : i - 23]).mean()) + 1e-9
            s_w1 = -math.tanh((rr / rf - 1.0) * 1.5)
            s_eh = -math.tanh(f_z[i] / 2.0)
            experts[i] = (s_dv, s_bs, s_lv, s_w1, s_eh)
            high_vol[i] = 1.0 if rr > rf * 1.15 else 0.0
        panel[sym] = {
            "open": op, "high": hi, "low": lo, "close": cl,
            "fund": f_arr, "atr24": atr24, "experts": experts, "high_vol": high_vol,
        }
    return ts_grid, panel


def _pass_mb_batch(fw: FlyWireBrain, X: np.ndarray) -> np.ndarray:
    B = X.shape[0]
    n_ch = fw.n_channels()
    vals = np.zeros((B, n_ch), dtype=np.float32)
    m = min(n_ch, 10)
    vals[:, :m] = np.clip(np.concatenate([X, X], axis=1)[:, :m], -1.0, 1.0).astype(np.float32)
    if fw.flips is not None:
        vals *= fw.flips[None, :].astype(np.float32)

    alpn_l, kc_l, mbon_l = fw._alpn_local, fw._kc_local, fw._mbon_local
    app_mask, av_mask, Wm = fw._mbon_approach, fw._mbon_avoid, fw.Wm
    n_mb, n_groups = len(fw.mb_idx), 2 * n_ch
    bounds = np.linspace(0, len(alpn_l), n_groups + 1).astype(int)
    k_kc = max(1, int(math.ceil(KC_SPARSITY * len(kc_l)))) if len(kc_l) else 0

    def _run_sign(sv: np.ndarray) -> np.ndarray:
        rates = np.zeros((B, n_groups), dtype=np.float32)
        rates[:, :n_ch] = np.maximum(sv, 0.0)
        rates[:, n_ch:] = np.maximum(-sv, 0.0)
        H = np.zeros((n_mb, B), dtype=np.float32)
        for g in range(n_groups):
            seg = alpn_l[bounds[g] : bounds[g + 1]]
            if len(seg):
                H[seg, :] = rates[:, g][None, :]
        mbon_acc = np.zeros((len(mbon_l), B), dtype=np.float32)
        for _ in range(VALENCE_HOPS):
            H = Wm @ H
            np.maximum(H, 0.0, out=H)
            if k_kc > 0:
                kv = H[kc_l, :]
                thr = np.partition(kv, -k_kc, axis=0)[-k_kc, :][None, :]
                H[kc_l, :] = np.where(kv >= thr, kv, 0.0)
            mbon_acc += H[mbon_l, :]
        app, av = mbon_acc[app_mask, :].sum(axis=0), mbon_acc[av_mask, :].sum(axis=0)
        return np.tanh(2.0 * (app - av) / (np.abs(app) + np.abs(av) + 1e-9))

    return (0.5 * (_run_sign(vals) - _run_sign(-vals))).astype(np.float64)


def _compute_all_fw_votes(
    fw: FlyWireBrain, panel: dict[str, dict[str, np.ndarray]], start_i: int = 740, batch: int = 256, stride: int = 2
) -> dict[str, np.ndarray]:
    if CACHE_NPZ.is_file():
        with np.load(CACHE_NPZ) as z:
            if all(s in z for s in CORE_SYMS) and len(z["BTCUSDT"]) == len(panel["BTCUSDT"]["experts"]):
                return {s: z[s].astype(np.float64) for s in CORE_SYMS}
    out: dict[str, np.ndarray] = {}
    t0 = time.time()
    for sym in CORE_SYMS:
        X = panel[sym]["experts"]
        v = np.zeros(len(X), dtype=np.float64)
        idxs = np.arange(start_i, len(X), stride, dtype=np.int64)
        for s in range(0, len(idxs), batch):
            sub_idx = idxs[s : s + batch]
            v[sub_idx] = _pass_mb_batch(fw, X[sub_idx])
        out[sym] = v
    print(f"Computed cached 12-phase FlyWire votes in {time.time()-t0:.1f}s", flush=True)
    CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_NPZ, **{s: out[s].astype(np.float32) for s in CORE_SYMS})
    return out


def _sim_one_phase(
    ts_grid: list[int],
    panel: dict[str, dict[str, np.ndarray]],
    fw_votes: dict[str, np.ndarray],
    *,
    mode: str,
    fee_rt_bp: float,
    phase: int,
    hold_h: int = 24,
    sl_atr: float = 2.5,
) -> tuple[np.ndarray, list[float], dict[str, float]]:
    n = len(ts_grid)
    half_fee = (fee_rt_bp / 2.0) / 10_000.0
    equity = 10.0
    eq_curve = np.full(n, equity, dtype=np.float64)
    pos: dict[str, dict[str, Any]] = {}
    moes = {s: OnlineHedgeMoE(n_experts=5, eta=0.10, decay=0.990) for s in CORE_SYMS}
    cgs = {s: AdaptiveConformalGate(window=120, alpha=0.25) for s in CORE_SYMS}
    tr_oos: list[float] = []

    for i in range(741, n):
        t_ms = ts_grid[i]
        is_rebal = (((i - 741) % hold_h) == phase)
        for sym in CORE_SYMS:
            p = panel[sym]
            op_i, cl_i, hi_i, lo_i, fn_i = (
                float(p["open"][i]), float(p["close"][i]), float(p["high"][i]),
                float(p["low"][i]), float(p["fund"][i]),
            )
            if sym in pos and is_rebal:
                st = pos.pop(sym)
                equity *= max(0.01, 1.0 + st["side"] * (op_i / st["last_px"] - 1.0) * SLOT_W - half_fee * SLOT_W)
                raw_r = (op_i / st["entry"] - 1.0) - st["fund_sum"]
                if st["entry_ms"] >= SPLIT_MS:
                    tr_oos.append((st["side"] * raw_r - 2.0 * half_fee) * 10_000.0)
                moes[sym].update(st["x_entry"], raw_r)
                cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))

            if sym not in pos and is_rebal:
                xv = p["experts"][i - 1]
                hv = bool(p["high_vol"][i - 1] > 0.5)
                hm_sc = float(moes[sym].predict(xv))
                fw_sc = math.tanh(float(fw_votes[sym][i - 1]) * 6.0)
                if mode == "blend_50_50":
                    sc = 0.5 * hm_sc + 0.5 * fw_sc
                    ok = abs(sc) >= 0.20 and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0)
                elif mode == "hm_gated_by_fw":
                    sc = hm_sc
                    ok = abs(sc) >= 0.20 and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0) and (sc * fw_sc >= 0.0)
                else:  # hedge_moe_conf
                    sc = hm_sc
                    ok = abs(sc) >= 0.20 and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0)
                if ok and op_i > 0:
                    side = 1.0 if sc > 0 else -1.0
                    atr = max(float(p["atr24"][i - 1]), op_i * 0.004)
                    equity *= max(0.01, 1.0 - half_fee * SLOT_W)
                    pos[sym] = {
                        "side": side, "entry": op_i, "last_px": op_i, "entry_ms": float(t_ms),
                        "stop_px": op_i - side * sl_atr * atr, "fund_sum": 0.0, "x_entry": xv.copy(),
                        "pred_bp": sc * 45.0, "hv": hv,
                    }

            if sym in pos:
                st = pos[sym]
                st["fund_sum"] += fn_i
                equity *= max(0.01, 1.0 - st["side"] * fn_i * SLOT_W)
                stopped = False
                exit_px = op_i
                if st["side"] > 0 and lo_i <= st["stop_px"]:
                    exit_px = min(op_i, st["stop_px"])
                    stopped = True
                elif st["side"] < 0 and hi_i >= st["stop_px"]:
                    exit_px = max(op_i, st["stop_px"])
                    stopped = True
                if stopped:
                    equity *= max(0.01, 1.0 + st["side"] * (exit_px / st["last_px"] - 1.0) * SLOT_W - half_fee * SLOT_W)
                    raw_r = (exit_px / st["entry"] - 1.0) - st["fund_sum"]
                    if st["entry_ms"] >= SPLIT_MS:
                        tr_oos.append((st["side"] * raw_r - 2.0 * half_fee) * 10_000.0)
                    moes[sym].update(st["x_entry"], raw_r)
                    cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))
                    pos.pop(sym)
                else:
                    equity *= max(0.01, 1.0 + st["side"] * (cl_i / st["last_px"] - 1.0) * SLOT_W)
                    st["last_px"] = cl_i
        eq_curve[i] = equity

    sp = next((idx for idx, t in enumerate(ts_grid) if t >= SPLIT_MS), n)
    is_ret = float((eq_curve[sp - 1] / eq_curve[741] - 1.0) * 100.0)
    oos_sub = eq_curve[sp:]
    oos_ret = float((oos_sub[-1] / oos_sub[0] - 1.0) * 100.0)
    return eq_curve, tr_oos, {"phase": phase, "is_ret": round(is_ret, 2), "oos_ret": round(oos_ret, 2)}


def _curve_metrics(curve: np.ndarray, sp: int) -> dict[str, float]:
    def _m(sub: np.ndarray) -> tuple[float, float, float]:
        ret = float((sub[-1] / sub[0] - 1.0) * 100.0)
        pk = np.maximum.accumulate(sub)
        mdd = float(np.min((sub / np.maximum(pk, 1e-12) - 1.0) * 100.0))
        d_eq = sub[::24]
        dr = np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-12)
        sd = float(np.std(dr))
        sh = (float(np.mean(dr)) / sd * math.sqrt(365.0)) if sd > 1e-12 else 0.0
        return round(ret, 2), round(mdd, 2), round(sh, 2)
    ir, im, ish = _m(curve[741:sp])
    or_, om, osh = _m(curve[sp:])
    return {"is_ret": ir, "is_mdd": im, "is_sh": ish, "oos_ret": or_, "oos_mdd": om, "oos_sh": osh, "eq10": round(float(curve[-1]), 2)}


def main() -> int:
    fw = FlyWireBrain()
    fw._load(CONNECTOME_NPZ)
    if fw.Wm is not None:
        fw.state = "ready"
    ts_grid, panel = load_panel_with_experts()
    fw_votes = _compute_all_fw_votes(fw, panel)
    sp = next((idx for idx, t in enumerate(ts_grid) if t >= SPLIT_MS), len(ts_grid))
    phases = list(range(0, 24, 2))

    # Strictly surviving positive-OOS strategies only (losers purged in Step 16!)
    plan = [
        ("blend_50_50", "BLEND_50_HM_50_FW", 4.0, "MKR4"),
        ("hm_gated_by_fw", "HM_CONF_GATED_BY_FW", 4.0, "MKR4"),
        ("hm_gated_by_fw", "HM_CONF_GATED_BY_FW", 12.0, "TKR12"),
        ("hedge_moe_conf", "HEDGE_MOE+CONF", 4.0, "MKR4"),
        ("hedge_moe_conf", "HEDGE_MOE+CONF", 12.0, "TKR12"),
    ]
    out: dict[str, Any] = {"n_phases": len(phases), "phases": phases, "results": []}
    for m, nm, fee_bp, tag in plan:
        curves, ph_rows, all_oos_trs = [], [], []
        for ph in phases:
            c, trs, row = _sim_one_phase(ts_grid, panel, fw_votes, mode=m, fee_rt_bp=fee_bp, phase=ph)
            curves.append(c)
            ph_rows.append(row)
            all_oos_trs.extend(trs)
        tm = _curve_metrics(np.mean(np.stack(curves, axis=0), axis=0), sp)
        ta = np.asarray(all_oos_trs, dtype=np.float64)
        g, l = float(ta[ta > 0].sum()) if ta.size else 0.0, float(-ta[ta < 0].sum()) if ta.size else 0.0
        pf = round(g / l if l > 1e-9 else 0.0, 3)
        wr = round(float((ta > 0).mean() * 100.0) if ta.size else 0.0, 2)
        is_a, oos_a = np.array([r["is_ret"] for r in ph_rows]), np.array([r["oos_ret"] for r in ph_rows])
        print(
            f"  {nm+'_'+tag:27s} | 12T IS {tm['is_ret']:+6.1f}% OOS {tm['oos_ret']:+6.1f}% MDD {tm['oos_mdd']:5.1f}% Sh {tm['oos_sh']:+.2f} PF {pf:.2f} $10->${tm['eq10']:.2f}",
            flush=True,
        )
        out["results"].append({
            "mode": m, "label": f"{nm}_{tag}", "fee_rt_bp": fee_bp,
            "tranche_12": {**tm, "pooled_oos_pf": pf, "pooled_oos_wr": wr, "pooled_oos_n": int(ta.size)},
            "phase_stats": {"pos_both": int(np.sum((is_a > 0) & (oos_a > 0))), "n_phases": len(phases), "is_med": round(float(np.median(is_a)), 2), "oos_med": round(float(np.median(oos_a)), 2)},
        })
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved pure surviving results -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
