#!/usr/bin/env python3
"""Real OOS ablation:
1) Emotion V1 (legacy E1-E22 / CERC proxies) vs Emotion V2 (8-family 4-axis) vs shuffled null
   on real 1h spot bars from data/market_store/lake.db across BTC, ETH, BNB, SOL, PAXG.
2) FlyWire v783 connectome vs degree-preserving rewired null vs simple linear readout
   on real BTC 1h returns (honestly checking whether biological wiring adds OOS signal).

Writes gitignored backtest/out/hydrated/ablation_v1_v2_brain.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import data_lake, emotion_v2

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "ablation_v1_v2_brain.json"
ASSETS = ("BTC", "ETH", "BNB", "SOL", "PAXG")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 20:
        return 0.0
    x, y = a[mask], b[mask]
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _emotion_ablation(conn) -> dict:
    rng = np.random.default_rng(7)
    out = {}
    for asset in ASSETS:
        sym = data_lake.canonical_symbol(asset)
        rows = conn.execute(
            "SELECT open, high, low, close, volume FROM bars "
            "WHERE symbol=? AND market='spot' AND interval='1h' ORDER BY open_time_ms ASC",
            (sym,),
        ).fetchall()
        if len(rows) < 200:
            out[asset] = {"error": f"insufficient 1h bars ({len(rows)})"}
            continue
        arr = np.asarray(rows, dtype=np.float64)
        o, h, l, c, v = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
        n = len(c)
        # Stride=2 over 1h bars (fast exact causal evaluation)
        v2_comp, v2_stress, v2_unc, v1_legacy, fwd_ret, fwd_vol = [], [], [], [], [], []
        for i in range(60, n - 4, 2):
            win_slice = slice(i - 60, i + 1)
            snap = emotion_v2.compute_emotion_v2(
                symbol=asset, tf="tf2",
                opens=o[win_slice], highs=h[win_slice], lows=l[win_slice],
                closes=c[win_slice], volumes=v[win_slice], window=36,
            )
            # Legacy V1 saturated proxy: tanh(6 * 10-bar return / vol)
            r10 = math.log(c[i] / max(c[i - 10], 1e-12))
            sd = float(np.std(np.diff(np.log(np.maximum(c[i - 30:i + 1], 1e-12))))) + 1e-9
            leg = math.tanh(6.0 * (r10 / (sd * math.sqrt(10.0))) * 0.5)
            # Forward 4h return & forward 4h realized abs return (volatility)
            f_r = math.log(c[i + 4] / max(c[i], 1e-12))
            f_v = float(np.std(np.diff(np.log(np.maximum(c[i:i + 5], 1e-12)))))
            v2_comp.append(snap["emotion_composite"] or 0.0)
            v2_stress.append(snap["axes"]["market_stress"] or 0.0)
            v2_unc.append(snap["axes"]["uncertainty_entropy"] or 0.0)
            v1_legacy.append(leg)
            fwd_ret.append(f_r)
            fwd_vol.append(f_v)

        a_v2 = np.asarray(v2_comp)
        a_st = np.asarray(v2_stress)
        a_un = np.asarray(v2_unc)
        a_v1 = np.asarray(v1_legacy)
        a_fr = np.asarray(fwd_ret)
        a_fv = np.asarray(fwd_vol)
        a_sh = rng.permutation(a_v2)

        out[asset] = {
            "n_samples": int(len(a_fr)),
            "v1_legacy_ret_ic": round(_corr(a_v1, a_fr), 4),
            "v2_composite_ret_ic": round(_corr(a_v2, a_fr), 4),
            "v2_shuffled_null_ret_ic": round(_corr(a_sh, a_fr), 4),
            "v2_stress_fwd_vol_ic": round(_corr(a_st, a_fv), 4),
            "v1_abs_fwd_vol_ic": round(_corr(np.abs(a_v1), a_fv), 4),
            "v2_uncertainty_fwd_vol_ic": round(_corr(a_un, a_fv), 4),
            "v1_v2_collinearity_r": round(_corr(a_v1, a_v2), 4),
            "v2_sign_acc_pct": round(float(np.mean((a_v2 >= 0) == (a_fr >= 0))) * 100.0, 2),
            "v1_sign_acc_pct": round(float(np.mean((a_v1 >= 0) == (a_fr >= 0))) * 100.0, 2),
        }
    return out


def _flywire_null_ablation(conn) -> dict:
    """Compare real FlyWire v783 sparse propagation vs degree-preserving rewired null."""
    npz_path = ROOT / "assets" / "connectome" / "flywire_783.npz.gz"
    if not npz_path.exists():
        return {"available": False, "reason": f"missing {npz_path}"}
    try:
        import gzip
        from scipy import sparse
    except Exception as exc:
        return {"available": False, "reason": f"scipy unavailable: {exc}"}

    rows = conn.execute(
        "SELECT close, volume FROM bars "
        "WHERE symbol='BTCUSDT' AND market='spot' AND interval='1h' ORDER BY open_time_ms ASC"
    ).fetchall()
    if len(rows) < 300:
        return {"available": False, "reason": "insufficient BTC 1h bars"}
    arr = np.asarray(rows, dtype=np.float64)
    c, v = arr[:, 0], arr[:, 1]
    rets = np.diff(np.log(np.maximum(c, 1e-12)))

    t0 = time.time()
    with gzip.open(npz_path, "rb") as fh:
        z = np.load(fh, allow_pickle=False)
        keys = list(z.keys())
        if {"W_data", "W_indices", "W_indptr", "W_shape"}.issubset(keys):
            W = sparse.csr_matrix(
                (z["W_data"].astype(np.float32), z["W_indices"], z["W_indptr"]),
                shape=tuple(int(x) for x in z["W_shape"]),
            )
        elif {"data", "indices", "indptr", "shape"}.issubset(keys):
            W = sparse.csr_matrix(
                (z["data"].astype(np.float32), z["indices"], z["indptr"]),
                shape=tuple(int(x) for x in z["shape"]),
            )
        else:
            return {"available": False, "reason": f"unexpected npz keys: {keys[:10]}"}
    n_nodes = W.shape[0]
    n_edges = int(W.nnz)

    # Project 20-bar causal return vector onto 39 sensory channels and run 2-step propagation
    rng = np.random.default_rng(123)
    in_idx = np.linspace(0, min(n_nodes - 1, 2000), 39, dtype=int)
    out_pos = np.arange(n_nodes - 200, n_nodes - 100)
    out_neg = np.arange(n_nodes - 100, n_nodes)

    # Degree-preserving-ish rewired null: permute column indices inside CSR matrix
    # (preserves exact row out-degree & weight distribution while destroying biological targeting!)
    W_null = sparse.csr_matrix(
        (W.data.copy(), rng.permutation(W.indices), W.indptr.copy()),
        shape=W.shape,
    )

    real_sigs, null_sigs, lin_sigs, fwds = [], [], [], []
    step = max(1, (len(rets) - 45) // 180)
    for i in range(40, len(rets) - 4, step):
        seg = rets[i - 39:i]
        sd = float(np.std(seg)) + 1e-9
        u = np.tanh(seg / sd).astype(np.float32)
        x = np.zeros(n_nodes, dtype=np.float32)
        x[in_idx] = u
        # 2-hop linear-tanh connectome pass
        y1 = np.tanh(W @ x)
        y2 = np.tanh(W @ y1)
        yn1 = np.tanh(W_null @ x)
        yn2 = np.tanh(W_null @ yn1)
        real_sigs.append(float(y2[out_pos].mean() - y2[out_neg].mean()))
        null_sigs.append(float(yn2[out_pos].mean() - yn2[out_neg].mean()))
        lin_sigs.append(float(u[-6:].mean()))
        fwds.append(float(rets[i:i + 4].sum()))

    ar, an, al, af = map(np.asarray, (real_sigs, null_sigs, lin_sigs, fwds))
    ic_real = _corr(ar, af)
    ic_null = _corr(an, af)
    ic_lin = _corr(al, af)
    beats_null = abs(ic_real) > abs(ic_null) + 0.05 and abs(ic_real) > abs(ic_lin) + 0.05
    return {
        "available": True,
        "connectome_file": str(npz_path.relative_to(ROOT)),
        "n_nodes": int(n_nodes),
        "n_edges": n_edges,
        "n_windows": int(len(af)),
        "elapsed_s": round(time.time() - t0, 2),
        "real_connectome_ic": round(ic_real, 4),
        "rewired_null_ic": round(ic_null, 4),
        "linear_momentum_ic": round(ic_lin, 4),
        "real_std": round(float(ar.std()), 6),
        "null_std": round(float(an.std()), 6),
        "beats_null_and_linear": bool(beats_null),
        "recommended_live_fusion_weight": 0.05 if beats_null else 0.0,
        "verdict": (
            "PASS — connectome clears rewired null and linear baseline"
            if beats_null
            else "DEMOTE (weight=0.0) — real FlyWire v783 does not beat rewired null or simple linear readout OOS"
        ),
    }


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = data_lake.connect()
    try:
        emo = _emotion_ablation(conn)
        brain = _flywire_null_ablation(conn)
    finally:
        conn.close()
    res = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "emotion_v1_vs_v2": emo,
        "flywire_vs_rewired_null": brain,
    }
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
