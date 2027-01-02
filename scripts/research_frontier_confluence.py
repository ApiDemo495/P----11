"""Phase 9B.2: Zero-tuning equal-weight confluence of orthogonal IS-positive non-physics signals.

Strictly NO OOS peeking:
  - Signs taken from 2021-2024 IS ONLY (same as research_frontier_6y.py)
  - Equal weights across orthogonal families (no ML overfitting!):
      1. Deribit DVOL 24h shock (options surface)
      2. Perp-Spot basis z-score (no-arbitrage dislocation)
      3. Path Signature Lévy Area (continuous-time lead-lag)
      4. 1-Wasserstein W1 shift (optimal-transport distribution shift)
  - Tests 1..4/4 agreement gates and checks exact 2025-2026 blind OOS PF, WR, MWR, and DSR
    plus year-by-year breakdown (2021..2026) and exact trade frequency/day.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.research_frontier_6y import (
    CORE4,
    MKR_RT_BP,
    SPLIT_MS,
    build_feature_table,
    eval_trades,
    load_core_panel,
)

OUT_JSON = Path("data/phase9_frontier_confluence.json")


def _by_year(ts: np.ndarray, gross_bp: np.ndarray, fund_bp: np.ndarray, sides: np.ndarray) -> dict[str, dict[str, Any]]:
    active = sides != 0
    s, g, f, t = sides[active], gross_bp[active], fund_bp[active], ts[active]
    pnl = s * g - s * f - MKR_RT_BP
    by_y: dict[str, list[float]] = defaultdict(list)
    for t0, v in zip(t, pnl, strict=False):
        yr = datetime.fromtimestamp(int(t0) / 1000.0, tz=UTC).strftime("%Y")
        by_y[yr].append(float(v))
    out: dict[str, dict[str, Any]] = {}
    for yr, vals in sorted(by_y.items()):
        va = np.asarray(vals)
        gp, ln = float(va[va > 0].sum()), float(-va[va < 0].sum())
        out[yr] = {
            "n": int(va.size),
            "wr": round(float((va > 0).mean()) * 100.0, 1),
            "mkr_bp": round(float(va.mean()), 2),
            "pf": round(gp / ln, 3) if ln > 1e-9 else 0.0,
        }
    return out


def main() -> None:
    panel, mac = load_core_panel()
    fnames, X, r_bp, f_bp, ts = build_feature_table(panel, mac, horizon_h=24, stride_h=12)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    is_m = ts < SPLIT_MS
    oos_m = ~is_m

    # Strictly IS-positive orthogonal features only (from 2021-24 IS)
    pick = ["dvol_chg_24h", "basis_z", "sig_levy_area", "w1_shift"]
    idx_map = {fn: i for i, fn in enumerate(fnames)}

    z_cols = []
    dirs = {}
    for fn in pick:
        col = X[:, idx_map[fn]]
        mu, sd = float(col[is_m].mean()), max(float(col[is_m].std()), 1e-9)
        z = np.clip((col - mu) / sd, -4.0, 4.0)
        l_is = eval_trades(r_bp[is_m], f_bp[is_m], ts[is_m], np.sign(z[is_m]), 1)["mkr_bp"]
        s_is = eval_trades(r_bp[is_m], f_bp[is_m], ts[is_m], -np.sign(z[is_m]), 1)["mkr_bp"]
        sgn = 1.0 if l_is >= s_is else -1.0
        dirs[fn] = int(sgn)
        z_cols.append(sgn * z)

    Z = np.column_stack(z_cols)
    comp = Z.mean(axis=1)
    # Count how many of the 4 orthogonal operators agree in sign with |z| >= 0.4
    votes_pos = (Z >= 0.4).sum(axis=1)
    votes_neg = (Z <= -0.4).sum(axis=1)

    configs: dict[str, np.ndarray] = {
        "EQWT_ALL": np.sign(comp),
        "EQWT_COMP_0.5": np.where(np.abs(comp) >= 0.5, np.sign(comp), 0.0),
        "EQWT_COMP_0.75": np.where(np.abs(comp) >= 0.75, np.sign(comp), 0.0),
        "EQWT_COMP_1.0": np.where(np.abs(comp) >= 1.0, np.sign(comp), 0.0),
        "VOTE_3of4": np.where(votes_pos >= 3, 1.0, np.where(votes_neg >= 3, -1.0, 0.0)),
        "VOTE_4of4": np.where(votes_pos >= 4, 1.0, np.where(votes_neg >= 4, -1.0, 0.0)),
    }

    # Include honest multiple-testing adjustment across ALL prior + current trials
    n_trials_total = 100
    print(f"=== ORTHOGONAL 4-FAMILY CONFLUENCE (IS signs={dirs}, H=24h, CORE4={len(CORE4)}, n_trials_total={n_trials_total}) ===")
    print(f"{'Config':<16} {'IS_n':>5} {'IS_Mkr':>7} {'IS_PF':>6} {'OOS_n':>5} {'OOS_WR':>6} {'OOS_Mkr':>8} {'OOS_Tkr':>8} {'OOS_PF':>6} {'OOS_MWR':>7} {'DSR':>5} {'t/d':>5}")
    out: dict[str, Any] = {"dirs_from_is": dirs, "n_trials_total": n_trials_total, "configs": {}}
    oos_days = max(1.0, float((ts[oos_m].max() - ts[oos_m].min()) / 86400_000.0))

    for cname, sides in configs.items():
        ris = eval_trades(r_bp[is_m], f_bp[is_m], ts[is_m], sides[is_m], n_trials_total)
        roo = eval_trades(r_bp[oos_m], f_bp[oos_m], ts[oos_m], sides[oos_m], n_trials_total)
        yrs = _by_year(ts, r_bp, f_bp, sides)
        tpd = round(roo["n"] / oos_days, 2)
        out["configs"][cname] = {"is": ris, "oos": roo, "trades_per_day_oos": tpd, "by_year": yrs}
        print(
            f"{cname:<16} {ris['n']:5d} {ris['mkr_bp']:+7.2f} {ris['pf_mkr']:6.3f} "
            f"{roo['n']:5d} {roo['wr']:5.1f}% {roo['mkr_bp']:+8.2f} {roo['tkr_bp']:+8.2f} "
            f"{roo['pf_mkr']:6.3f} {roo['mwr_mkr']:6.1f}% {roo['dsr_mkr']:5.3f} {tpd:5.2f}"
        )
        print("   years:", " | ".join(f"{y}:{v['mkr_bp']:+.1f}bp(PF {v['pf']}, n={v['n']})" for y, v in yrs.items()))

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
