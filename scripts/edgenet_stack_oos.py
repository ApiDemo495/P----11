"""Part 4 (2026-12-13) — EdgeNet + LightGBM stack, OOS dir_bce receipt.

Target: OOS dir_bce < 0.640 (current shipped walk-forward best0.6508).
Same protocol as scripts/train_edge_model.train_edgenet — expanding
walk-forward, 5 splits (folds 1..4), sel = 400 rng(7) test rows — so
the numbers are directly comparable:

  * nn   = 5-seed EdgeNet ensemble (seed 7 keeps the protocol rng
    order choice(train) -> _fit -> choice(sel); seeds 8..11 warm-start
    on their own rng streams and never touch the main one) — probs
    averaged;
  * lgbm = per-(side, rung) LightGBM on [last, mean, std, min, max]
    of the sequence (145 cols), 320 trees, fit on the temporal first
    80% of the fold (v1 capped at TRAIN_CAP with last/mean/std only);
  * calib= temperature + shrinkage-toward-cell-base-rate;
  * inner valid = the TEMPORAL last 20% of the fold rows
    [0.8*lo, lo) — v1's "tail" was a random slice of the random
    TRAIN_CAP subsample and the nn had already trained on it, so w/T
    were picked in-sample; v3 holds vi out of every fit;
  * blend= w * cal_nn + (1-w) * lgbm, w swept on that inner valid,
    evaluated ONCE on sel (the main-rng stream differs from v1/v2
    because _fit sees fewer rows — sel is a fresh rng(7) draw of the
    same protocol shape: 5 splits, 400 test rows).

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


def _bce_rows(pr_rows, idx, YD, MD) -> float:
    """Same, pr_rows indexed positionally against idx."""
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


def _lgbm_probs(Xtr, Ytr, Mtr, X_all) -> np.ndarray:
    """Per-(side, rung) LightGBM → prob cube over X_all rows."""
    import lightgbm as lgb
    n = len(X_all)
    out = np.full((n, 2, len(N_RUNGS)), 0.5, dtype=np.float64)

    def feats(A):
        return np.concatenate(
            [A[:, -1, :], A.mean(axis=1), A.std(axis=1),
             A.min(axis=1), A.max(axis=1)], axis=1)

    ft, fa = feats(Xtr), feats(X_all)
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
                n_estimators=320, learning_rate=0.05, num_leaves=63,
                min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=1.0, random_state=7, verbose=-1)
            clf.fit(ft[mask], y)
            out[:, s, r] = clf.predict_proba(fa)[:, 1]
    return out


def _nn_probs(net, X, idx) -> np.ndarray:
    from app import edge_model as em
    out = np.full((len(idx), 2, len(N_RUNGS)), 0.5)
    for k, i in enumerate(idx):
        f = net.forward(X[i], train=False)
        out[k] = em._sigmoid(f["dir"]).reshape(2, len(N_RUNGS))
    return out


def _calibrate(p, YD, MD, idx, pi):
    """Temperature + shrinkage toward cell base-rate pi on idx rows."""
    best = (1.0, 0.0)
    best_v = 1e9
    eps = 1e-6
    for T in np.exp(np.linspace(np.log(0.4), np.log(2.5), 12)):
        logit = np.log(np.clip(p, eps, 1 - eps)
                       / np.clip(1 - p, eps, 1 - eps)) / T
        pT = 1.0 / (1.0 + np.exp(-logit))
        for a in (0.0, 0.05, 0.10, 0.20, 0.30):
            pc = (1 - a) * pT + a * pi
            v = _bce_rows(pc, idx, YD, MD)
            if v < best_v:
                best_v, best = v, (float(T), float(a))
    T, a = best
    logit = np.log(np.clip(p, eps, 1 - eps)
                   / np.clip(1 - p, eps, 1 - eps)) / T
    pT = 1.0 / (1.0 + np.exp(-logit))
    return (1 - a) * pT + a * pi, best, best_v


def main() -> None:
    from app import edge_model as em
    print("building dataset …", flush=True)
    X, YD, MD, YH = build_dataset()
    n = len(X)
    if n < 500:
        print("  not enough rows — skipped")
        return
    folds = 5
    fold_n = n // folds
    rng = np.random.default_rng(7)
    # seeds 8/9 keep their own persistent streams (the main rng is
    # never touched by them — sel stays byte-identical to v1)
    seeds = (7, 8, 9, 10, 11)
    nets = [em.EdgeNet(seed=s) for s in seeds]
    side_rng = {s: np.random.default_rng(s) for s in seeds[1:]}
    rows = []
    t0 = time.time()
    for f in range(1, folds):
        lo, hi = f * fold_n, ((f + 1) * fold_n if f < folds - 1 else n)
        test = np.arange(lo, hi)
        # temporal split: fit on [0, cut), inner valid = [cut, lo)
        # — vi never enters any fit (nn, lgbm, or base rates)
        cut = int(0.8 * lo)
        vi = np.arange(cut, lo)
        drawn = np.arange(0, cut)
        if len(drawn) > TRAIN_CAP:
            drawn = rng.choice(drawn, TRAIN_CAP, replace=False)
        best_r = rung_labels(YD, MD, np.arange(0, cut))  # vi excluded
        _fit(nets[0], drawn, X, YD, MD, YH, EPOCHS, rng, best_r,
             tag=f"fold {f} s7")
        sel = rng.choice(test, min(400, len(test)), replace=False)
        for s in seeds[1:]:
            _fit(nets[s - 7], drawn, X, YD, MD, YH, EPOCHS, side_rng[s],
                 best_r, tag=f"fold {f} s{s}")

        nn_sel = sum(_nn_probs(net, X, sel) for net in nets) / len(nets)
        nn_vi = sum(_nn_probs(net, X, vi) for net in nets) / len(nets)

        lgbm_all = _lgbm_probs(X[drawn], YD[drawn], MD[drawn], X[sel])
        lgbm_vi = _lgbm_probs(X[drawn], YD[drawn], MD[drawn], X[vi])

        # cell base rates from the fit rows only (vi unseen)
        pi_all = np.full((len(sel), 2, len(N_RUNGS)), 0.5)
        pi_vi = np.full((len(vi), 2, len(N_RUNGS)), 0.5)
        for s in (0, 1):
            for r in range(len(N_RUNGS)):
                m = MD[drawn, s, r] > 0
                rate = float(YD[drawn[m], s, r].mean()) if m.sum() else 0.5
                pi_all[:, s, r] = rate
                pi_vi[:, s, r] = rate

        cal_vi, (T, a), _ = _calibrate(nn_vi, YD, MD, vi, pi_vi)
        # calibration params fitted on vi apply to sel probs
        eps = 1e-6
        logit = np.log(np.clip(nn_sel, eps, 1 - eps)
                       / np.clip(1 - nn_sel, eps, 1 - eps)) / T
        cal_sel = (1 - a) * (1.0 / (1.0 + np.exp(-logit))) + a * pi_all

        bce_nn = _bce_rows(nn_sel, sel, YD, MD)
        bce_cal = _bce_rows(cal_sel, sel, YD, MD)
        bce_lgbm = _bce_rows(lgbm_all, sel, YD, MD)

        # blend weight on the inner valid (calibrated nn vs lgbm)
        best_w, best_v = 1.0, 1e9
        for w in np.linspace(0.0, 1.0, 11):
            v = _bce_rows(w * cal_vi + (1 - w) * lgbm_vi, vi, YD, MD)
            if v < best_v:
                best_v, best_w = v, float(w)
        blend_sel = best_w * cal_sel + (1 - best_w) * lgbm_all
        bce_blend = _bce_rows(blend_sel, sel, YD, MD)

        rec = {"fold": f, "w": round(best_w, 2),
               "T": round(T, 2), "alpha": round(a, 2),
               "nn": round(bce_nn, 4), "cal": round(bce_cal, 4),
               "lgbm": round(bce_lgbm, 4),
               "blend": round(bce_blend, 4),
               "valid_nn": round(_bce_rows(nn_vi, vi, YD, MD), 4),
               "valid_blend": round(best_v, 4)}
        rows.append(rec)
        print(f"  fold {f}: {rec}", flush=True)

    summary = {k: round(float(np.mean([r[k] for r in rows])), 4)
               for k in ("nn", "cal", "lgbm", "blend")}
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
