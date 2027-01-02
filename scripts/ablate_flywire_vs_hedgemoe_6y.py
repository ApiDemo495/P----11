#!/usr/bin/env python3
"""Step 13 (A1): Matched 6Y 1.0x MTM ablation — FlyWire v783 vs HEDGE_MOE+CONF vs Blend.

Loads the REAL 138,639-neuron FlyWire v783 connectome (`data/connectome/flywire_783.npz`)
and feeds the EXACT same 5-expert standardized signal vector (mirrored to 10 inputs)
under identical causal rules:
  - 2021-2024 IS -> Blind 2025-2026 OOS
  - Hard 1.0x gross leverage cap (0.25x per coin slot across BTC/ETH/BNB/SOL)
  - Causal open[t] fills from close[t-1] signal, exact 8h historical funding, SL-first 2.5x ATR
  - Reports Maker 4 bp RT AND Taker 12 bp RT
Outputs gitignored data/step13_flywire_ablation.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["P11_ENABLE_FLYWIRE"] = "1"

from app.flywire import FlyWireBrain
from app.frontier_brains import AdaptiveConformalGate, OnlineHedgeMoE
from scripts.backtest_eqwt_eh_6y_mtm import CORE_SYMS, SLOT_W, SPLIT_MS
from scripts.backtest_step12_mtm_6y import load_panel_with_experts

OUT_JSON = ROOT / "data" / "step13_flywire_ablation.json"
CONNECTOME_NPZ = ROOT / "data" / "connectome" / "flywire_783.npz"


def _load_brain() -> FlyWireBrain | None:
    if not CONNECTOME_NPZ.is_file():
        print(f"MISSING {CONNECTOME_NPZ}", flush=True)
        return None
    fw = FlyWireBrain()
    t0 = time.time()
    fw._load(CONNECTOME_NPZ)
    if fw.Wm is not None:
        fw.state = "ready"
    print(
        f"Loaded REAL FlyWire v783: state={fw.state} n={len(fw.roots) if fw.roots is not None else '?'} "
        f"in {time.time()-t0:.2f}s",
        flush=True,
    )
    return fw if fw.state == "ready" else None


def _precompute_flywire_votes(
    fw: FlyWireBrain,
    ts_grid: list[int],
    panel: dict[str, dict[str, np.ndarray]],
    hold_h: int = 24,
) -> dict[str, np.ndarray]:
    """Compute real FlyWire v783 push-pull vote ONLY at rebalance bars (every 24h) for speed."""
    n = len(ts_grid)
    out: dict[str, np.ndarray] = {s: np.zeros(n, dtype=np.float64) for s in CORE_SYMS}
    t0 = time.time()
    calls = 0
    for i in range(741, n, hold_h):
        # Signal uses strictly bar i-1
        for sym in CORE_SYMS:
            xv = panel[sym]["experts"][i - 1]
            # Mirror 5 orthogonal experts into FlyWire's 10 sensory inputs
            vals10 = [float(x) for x in xv] + [float(x) for x in xv]
            res = fw.vote(vals10)
            out[sym][i - 1] = float(res.get("vote") or 0.0) if res.get("ok") else 0.0
            calls += 1
    dt_s = time.time() - t0
    print(f"Computed {calls} real FlyWire v783 push-pull votes in {dt_s:.1f}s ({dt_s/max(calls,1)*1000:.1f} ms/vote)", flush=True)
    for sym in CORE_SYMS:
        nz = out[sym][out[sym] != 0.0]
        print(f"  FW {sym}: nonzero={len(nz)} mean={float(nz.mean()) if nz.size else 0:+.4f} std={float(nz.std()) if nz.size else 0:.4f} max={float(np.max(np.abs(nz))) if nz.size else 0:.4f}")
    return out


def _sim(
    ts_grid: list[int],
    panel: dict[str, dict[str, np.ndarray]],
    fw_votes: dict[str, np.ndarray],
    *,
    mode: str,
    fee_rt_bp: float,
    label: str,
    hold_h: int = 24,
    sl_atr: float = 2.5,
) -> dict[str, Any]:
    n = len(ts_grid)
    half_fee = (fee_rt_bp / 2.0) / 10_000.0
    equity = 10.0
    eq_curve = np.full(n, equity, dtype=np.float64)
    pos: dict[str, dict[str, Any]] = {}
    moes = {s: OnlineHedgeMoE(n_experts=5, eta=0.10, decay=0.990) for s in CORE_SYMS}
    cgs = {s: AdaptiveConformalGate(window=120, alpha=0.25) for s in CORE_SYMS}
    tr_is: list[float] = []
    tr_oos: list[float] = []

    for i in range(741, n):
        t_ms = ts_grid[i]
        is_rebal = ((i - 741) % hold_h == 0)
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
                net_bp = (st["side"] * raw_r - 2.0 * half_fee) * 10_000.0
                (tr_is if st["entry_ms"] < SPLIT_MS else tr_oos).append(net_bp)
                moes[sym].update(st["x_entry"], raw_r)
                cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))

            if sym not in pos and is_rebal:
                xv = p["experts"][i - 1]
                hv = bool(p["high_vol"][i - 1] > 0.5)
                hm_sc = float(moes[sym].predict(xv))
                fw_raw = float(fw_votes[sym][i - 1])
                # Normalize FlyWire raw vote scale gently to comparable [-1, 1] tanh range
                fw_sc = math.tanh(fw_raw * 6.0)
                eq_sc = float(0.75 * np.mean(xv[:4]) + 0.25 * xv[4])

                if mode == "hedge_moe_conf":
                    sc = hm_sc
                    ok = abs(sc) >= 0.20 and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0)
                elif mode == "flywire_only":
                    sc = fw_sc
                    ok = abs(sc) >= 0.20
                elif mode == "flywire_conf":
                    sc = fw_sc
                    ok = abs(sc) >= 0.20 and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0)
                elif mode == "blend_50_50":
                    sc = 0.5 * hm_sc + 0.5 * fw_sc
                    ok = abs(sc) >= 0.20 and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0)
                elif mode == "blend_80_20":
                    sc = 0.8 * hm_sc + 0.2 * fw_sc
                    ok = abs(sc) >= 0.20 and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0)
                elif mode == "hm_gated_by_fw":
                    # Trade HEDGE_MOE+CONF only when FlyWire does NOT oppose
                    sc = hm_sc
                    ok = (
                        abs(sc) >= 0.20
                        and cgs[sym].should_trade(sc * 45.0, hv, min_edge_bp=9.0)
                        and (sc * fw_sc >= 0.0)
                    )
                else:  # eqwt_baseline
                    sc = eq_sc
                    ok = abs(sc) >= 0.20

                if ok and op_i > 0:
                    side = 1.0 if sc > 0 else -1.0
                    atr = max(float(p["atr24"][i - 1]), op_i * 0.004)
                    stop_px = op_i - side * sl_atr * atr
                    equity *= max(0.01, 1.0 - half_fee * SLOT_W)
                    pos[sym] = {
                        "side": side, "entry": op_i, "last_px": op_i, "entry_ms": float(t_ms),
                        "stop_px": stop_px, "fund_sum": 0.0, "x_entry": xv.copy(),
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
                    net_bp = (st["side"] * raw_r - 2.0 * half_fee) * 10_000.0
                    (tr_is if st["entry_ms"] < SPLIT_MS else tr_oos).append(net_bp)
                    moes[sym].update(st["x_entry"], raw_r)
                    cgs[sym].update(st["pred_bp"], raw_r * 10_000.0, bool(st["hv"]))
                    pos.pop(sym)
                else:
                    equity *= max(0.01, 1.0 + st["side"] * (cl_i / st["last_px"] - 1.0) * SLOT_W)
                    st["last_px"] = cl_i
        eq_curve[i] = equity

    def sl_m(a: int, b: int, trs: list[float]) -> dict[str, Any]:
        sub = eq_curve[a:b]
        d_eq = sub[::24]
        d_ret = np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-12)
        sd = float(np.std(d_ret))
        sh = (float(np.mean(d_ret)) / sd * math.sqrt(365.0)) if sd > 1e-12 else 0.0
        pk = np.maximum.accumulate(sub)
        mdd = float(np.min((sub / np.maximum(pk, 1e-12) - 1.0) * 100.0))
        ta = np.asarray(trs, dtype=np.float64)
        g = float(ta[ta > 0].sum()) if ta.size else 0.0
        l = float(-ta[ta < 0].sum()) if ta.size else 0.0
        return {
            "n": int(ta.size),
            "wr": round(float((ta > 0).mean() * 100.0) if ta.size else 0.0, 2),
            "pf": round(g / l if l > 1e-9 else 0.0, 3),
            "ret": round(float((sub[-1] / sub[0] - 1.0) * 100.0), 2),
            "mdd": round(mdd, 2),
            "sh": round(sh, 2),
        }

    sp = next((idx for idx, t in enumerate(ts_grid) if t >= SPLIT_MS), n)
    is_m, oos_m = sl_m(741, sp, tr_is), sl_m(sp, n, tr_oos)
    print(
        f"  {label:28s} | IS {is_m['ret']:+6.1f}% MDD {is_m['mdd']:5.1f}% Sh {is_m['sh']:+.2f} | "
        f"OOS n={oos_m['n']:3d} WR {oos_m['wr']:4.1f}% PF {oos_m['pf']:.2f} {oos_m['ret']:+6.1f}% MDD {oos_m['mdd']:5.1f}% Sh {oos_m['sh']:+.2f} | $10->{equity:.2f}",
        flush=True,
    )
    return {"label": label, "mode": mode, "fee_rt_bp": fee_rt_bp, "is": is_m, "oos": oos_m, "eq10": round(equity, 2)}


def main() -> int:
    fw = _load_brain()
    if fw is None:
        return 1
    ts_grid, panel = load_panel_with_experts()
    print(f"Loaded panel: {len(ts_grid)} bars across {CORE_SYMS}", flush=True)
    fw_votes = _precompute_flywire_votes(fw, ts_grid, panel, hold_h=24)

    # Also measure raw IC of FlyWire vs HEDGE_MOE on 24h forward returns across BTC/ETH/BNB/SOL
    ics: dict[str, dict[str, float]] = {}
    for sym in CORE_SYMS:
        p = panel[sym]
        fws, eqs, y24 = [], [], []
        for i in range(741, len(ts_grid) - 25, 24):
            fv = float(fw_votes[sym][i - 1])
            if fv == 0.0:
                continue
            r24 = float(p["open"][i + 24] / max(p["open"][i], 1e-12) - 1.0)
            xv = p["experts"][i - 1]
            fws.append(fv)
            eqs.append(float(0.75 * np.mean(xv[:4]) + 0.25 * xv[4]))
            y24.append(r24)
        ic_fw = float(np.corrcoef(fws, y24)[0, 1]) if len(fws) > 10 and np.std(fws) > 1e-12 else 0.0
        ic_eq = float(np.corrcoef(eqs, y24)[0, 1]) if len(eqs) > 10 and np.std(eqs) > 1e-12 else 0.0
        ics[sym] = {"n": len(fws), "ic_flywire": round(ic_fw, 4), "ic_eqwt": round(ic_eq, 4)}
        print(f"  24h IC {sym}: FlyWire={ic_fw:+.4f} vs EQWT_5exp={ic_eq:+.4f} (n={len(fws)})")

    results: list[dict[str, Any]] = []
    modes = [
        ("eqwt_baseline", "EQWT_5EXP_BASE"),
        ("hedge_moe_conf", "HEDGE_MOE+CONF"),
        ("flywire_only", "FLYWIRE_V783_ONLY"),
        ("flywire_conf", "FLYWIRE_V783+CONF"),
        ("blend_50_50", "BLEND_50_HM_50_FW"),
        ("blend_80_20", "BLEND_80_HM_20_FW"),
        ("hm_gated_by_fw", "HM_CONF_GATED_BY_FW"),
    ]
    for fee_bp, tag in ((4.0, "MKR4"), (12.0, "TKR12")):
        print(f"\n=== MATCHED 6Y 1.0x MTM ABLATION ({tag} RT) ===", flush=True)
        for m, nm in modes:
            results.append(_sim(ts_grid, panel, fw_votes, mode=m, fee_rt_bp=fee_bp, label=f"{nm}_{tag}"))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"ics": ics, "results": results, "note": "Real data/connectome/flywire_783.npz push-pull mirrored votes, zero-shot (no global retraining), 1.0x MTM cap"}, indent=2))
    print(f"\nSaved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
