"""Part 4 (2026-12-13) — EdgeNet + LightGBM stack, OOS dir_bce receipt.

Target: OOS dir_bce < 0.640 (current shipped walk-forward best0.6508).
Same protocol as scripts/train_edge_model.train_edgenet — expanding
walk-forward, 5 splits (folds 1..4), sel = 400 rng(7) test rows — so
the numbers are directly comparable:

  * nn   = the shipped EdgeNet path (_fit, EPOCHS, TRAIN_CAP);
  * lgbm = per-(side, rung) LightGBM on the SAME input information
    (last frame of the sequence + seq mean/std) — no extra columns;
  * blend = w * nn + (1-w) * lgbm, w swept on the temporal inner
    valid tail (last 20% of the train fold), evaluated ONCE on sel.

Receipt only — the shipping decision comes after the numbers.
Run: .venv/bin/python scripts/edgenet_stack_oos.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from train_edge_model import (
    EPOCHS,
    N_RUNGS,
    TRAIN_CAP,
    _fit,
    build_dataset,
    rung_labels,
)


def _bce(pr: np.ndarray, sel: np.ndarray, YD, MD) -> float:
    """Masked direction BCE for probs pr (n, 2, len(N_RUNGS))."""
    bd = nv = 0.0
    for i in sel:
        for s in (0, 1):
            for r in range(len(N_RUNGS)):
                if MD[i, s, r] > 0:
                    p = float(np.clip(pr[i, s, r], 1e-6, 1 - 1e-6))
                    bd += float(-(YD[i, s, r] * np.log(p)
                                  + (1 - YD[i, s, r]) * np.log(1 - p)))
                    nv += 1
    return bd / max(nv, 1)


def _lgbm_probs(Xtr, Ytr, Mtr, X_all) -> np.ndarray:
    """Per-(side, rung) LightGBM → full-length prob cube."""
    import lightgbm as lgb
    n = len(X_all)
    out = np.full((n, 2, len(N_RUNGS)), 0.5, dtype=np.float64)
    base = [X_all[:, -1, :], X_all.mean(axis=1), X_all.std(axis=1)]
    baset = [Xtr[:, -1, :], Xtr.mean(axis=1), Xtr.std(axis=1)]
    ft = np.concatenate(baset, axis=1)
    fa = np.concatenate(base, axis=1)
    for s in (0, 1):
        for r in range(len(N_RUNGS)):
            mask = Mtr[:, s, r] > 0
            if mask.sum() < 200:
                continue
            y = (Ytr[mask, s, r] > 0.5).astype(np.int64)
            if len(np.unique(y)) < 2:
                out[:, s, r] = float(y.mean())
                continue
            clf = lgb.LGBMClassifier(
                n_estimators=160, learning_rate=0.05, num_leaves=31,
                min_child_samples=60, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=1.0, random_state=7, verbose=-1)
            clf.fit(ft[mask], y)
            out[:, s, r] = clf.predict_proba(fa)[:, 1]
    return out


def main() -> None:
    from app import edge_model as em
    print("building dataset …", flush=True)
    X, YD, MD, YH = build_dataset()
    n = len(X)
    if n < 500:
        print("not enough rows — skipped")
        return
    folds = 5
    fold_n = n // folds
    rng = np.random.default_rng(7)
    net = em.EdgeNet(seed=7)
    rows = []
    t0 = time.time()
    for f in range(1, folds):
        lo, hi = f * fold_n, ((f + 1) * fold_n if f < folds - 1 else n)
        test = np.arange(lo, hi)
        train = np.arange(0, lo)
        if len(train) > TRAIN_CAP:
            train = rng.choice(train, TRAIN_CAP, replace=False)
        best_r = rung_labels(YD, MD, np.arange(0, lo))
        _fit(net, train, X, YD, MD, YH, EPOCHS, rng, best_r,
             tag=f"fold {f}")
        sel = rng.choice(test, min(400, len(test)), replace=False)

        # nn probs on sel (+ inner valid tail of train)
        nn_sel = np.full((len(sel), 2, len(N_RUNGS)), 0.5)
        for k, i in enumerate(sel):
            fdir = net.forward(X[i], train=False)
            nn_sel[k] = em._sigmoid(fdir["dir"]).reshape(2, len(N_RUNGS))
        # NOTE: _bce expects full-length pr indexed by original i — build
        # sparse-friendly version instead:
        def _bce_rows(pr_rows, idx):
            bd = nv = 0.0
            for k, i in enumerate(idx):
                for s in (0, 1):
                    for r in range(len(N_RUNGS)):
                        if MD[i, s, r] > 0:
                            p = float(np.clip(pr_rows[k, s, r], 1e-6, 1 - 1e-6))
                            bd += float(-(YD[i, s, r] * np.log(p)
                                          + (1 - YD[i, s, r]) * np.log(1 - p)))
                            nv += 1
            return bd / max(nv, 1)

        bce_nn = _bce_rows(nn_sel, sel)

        # lgbm on the same folds (full train cube → subset rows)
        lgbm_all = _lgbm_probs(X[train], YD[train], MD[train], X[sel])
        bce_lgbm = _bce_rows(lgbm_all, sel)

        # inner valid: temporal tail 20% of train for the blend weight
        cut = int(len(train) * 0.8)
        vi, fi = train[cut:], train[:cut]
        lgbm_vi = _lgbm_probs(X[fi], YD[fi], MD[fi], X[vi])
        nn_vi = np.full((len(vi), 2, len(N_RUNGS)), 0.5)
        for k, i in enumerate(vi):
            fdir = net.forward(X[i], train=False)
            nn_vi[k] = em._sigmoid(fdir["dir"]).reshape(2, len(N_RUNGS))
        best_w, best_v = 1.0, 1e9
        for w in np.linspace(0.0, 1.0, 11):
            v = _bce_rows(w * nn_vi + (1 - w) * lgbm_vi, vi)
            if v < best_v:
                best_v, best_w = v, float(w)
        blend_sel = best_w * nn_sel + (1 - best_w) * lgbm_all
        bce_blend = _bce_rows(blend_sel, sel)

        rec = {"fold": f, "w": round(best_w, 2),
               "nn": round(bce_nn, 4), "lgbm": round(bce_lgbm, 4),
               "blend": round(bce_blend, 4),
               "valid_nn": round(_bce_rows(nn_vi, vi), 4),
               "valid_blend": round(best_v, 4)}
        rows.append(rec)
        print(f"  fold {f}: {rec}", flush=True)

    summary = {k: round(float(np.mean([r[k] for r in rows])), 4)
               for k in ("nn", "lgbm", "blend")}
    best_fold = min(r["blend"] for r in rows)
    summary["blend_best_fold"] = best_fold
    summary["target"] = 0.640
    summary["pass_best"] = bool(best_fold < 0.640)
    summary["pass_mean"] = bool(summary["blend"] < 0.640)
    summary["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps({"folds": rows, "summary": summary}, indent=1))
    out = os.path.join(REPO, "backtest", "results",
                       "edgenet_stack_oos.json")
    with open(out, "w") as fh:
        json.dump({"folds": rows, "summary": summary}, fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
