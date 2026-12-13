"""Part 4 (2026-12-13) — meta-label OOS receipt: stacked LightGBM + MLP.

The mandate forbids filtering (0 abstentions in OFF mode), so this
stack never drops a trade: it may only FLIP the side when the stacked
model is confident the opposite side wins more often.  Every test
trade still executes — WR moves by side selection alone.

Protocol (no leakage):
  * features are entry-time only (tape window at t_in + the call's own
    published fields: side, R, model, source, sym, tf);
  * wr_continuous `train` flag is the temporal 60/40 split the receipt
    uses; the train half is cut again 80/20 (fit/valid) to choose the
    blend weight and flip margin — the test half is touched ONCE;
  * the gate subset is chain ∧ R=1.0 ∧ test (n=385, receipt 58.96%).

Writes data/meta_label_stack.joblib and prints the receipt.
Run: .venv/bin/python scripts/meta_label_oos.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

SYMS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
        "SOL": "SOLUSDT", "PAXG": "PAXGUSDT"}
TF_ID = {"tf1": 0, "tf2": 1, "tf3": 2, "tf4": 3, "tf5": 4}
DATA_ROOT = os.environ.get("CRYPTO_DATA") or "/tmp/crypto"


def _tape(pair: str):
    from backtest.per_tf_real import load_bars
    bars = load_bars(DATA_ROOT, pair, "1h")
    t = np.array([b.t for b in bars], dtype=np.int64)
    h = np.array([b.h for b in bars], dtype=np.float64)
    l = np.array([b.l for b in bars], dtype=np.float64)
    c = np.array([b.c for b in bars], dtype=np.float64)
    v = np.array([getattr(b, "v", 0.0) or 0.0 for b in bars], dtype=np.float64)
    return t, h, l, c, v


PHYS_W = 240          # trailing window (bars) for Reynolds/VPIN/FPT


def _phys_at(c: np.ndarray, v: np.ndarray, i: int):
    """Windowed physics scalars ending at bar i (entry-time only)."""
    from p11_fast_core import compute_physics_batch
    lo = max(0, i - PHYS_W + 1)
    cw, vw = c[lo:i + 1][None, :], v[lo:i + 1][None, :]
    out = compute_physics_batch(cw, vw, cw)
    return (float(np.asarray(out["reynolds"]).reshape(-1)[0]),
            float(np.asarray(out["vpin"]).reshape(-1)[0]),
            float(np.asarray(out["fpt"]).reshape(-1)[0]))


def _roll_max(a: np.ndarray, n: int) -> np.ndarray:
    """Trailing max over [i-n+1, i] (clamped at the head)."""
    out = np.empty_like(a)
    for i in range(len(a)):
        out[i] = a[max(0, i - n + 1):i + 1].max()
    return out


def _roll_min(a: np.ndarray, n: int) -> np.ndarray:
    """Trailing min over [i-n+1, i] (clamped at the head)."""
    out = np.empty_like(a)
    for i in range(len(a)):
        out[i] = a[max(0, i - n + 1):i + 1].min()
    return out


def pd_std(c: np.ndarray, n: int) -> np.ndarray:
    m = np.concatenate([[0.0], np.cumsum(c)])
    mm = np.concatenate([[0.0], np.cumsum(c * c)])
    out = np.zeros_like(c)
    for i in range(1, len(c)):
        lo = max(0, i - n + 1)
        k = i - lo + 1
        mean = (m[i + 1] - m[lo]) / k
        var = (mm[i + 1] - mm[lo]) / k - mean * mean
        out[i] = np.sqrt(max(var, 0.0))
    return out


def pd_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    tr = np.zeros_like(c)
    tr[1:] = np.maximum(h[1:] - l[1:],
                        np.maximum(np.abs(h[1:] - c[:-1]),
                                   np.abs(l[1:] - c[:-1])))
    out = np.zeros_like(c)
    acc = 0.0
    for i in range(1, len(c)):
        acc += tr[i]
        if i > n:
            acc -= tr[i - n]
        out[i] = acc / min(i, n)
    return out


def _prior(seen: dict, key: str, win: int) -> tuple[float, int]:
    """Walk-forward prior for `key` BEFORE this trade; then record it."""
    hits, n = seen.get(key, (0, 0))
    p = (hits / n) if n >= 5 else 0.5
    return p, n


def _features():
    """Build the entry-time feature matrix for every wr trade."""
    from app.rr_geometry import regime_family

    path = os.path.join(REPO, "backtest", "results", "wr_continuous.json")
    with open(path) as fh:
        d = json.load(fh)
    trades = d["trades"]
    tapes = {}
    for sym, pair in SYMS.items():
        t, h, l, c, v = _tape(pair)
        tapes[sym] = {
            "t": t, "h": h, "l": l, "c": c, "v": v,
            "ret10": np.concatenate([np.zeros(10), np.diff(c, 10)]),
            "ret20": np.concatenate([np.zeros(20), np.diff(c, 20)]),
            "vol20": pd_std(c, 20),
            "atr14": pd_atr(h, l, c, 14),
            "hi20": _roll_max(c, 20),
            "lo20": _roll_min(c, 20),
        }

    src_ids: dict = {}
    _src_seen: dict = {}
    _stf_seen: dict = {}
    X, ys, meta = [], [], []
    for tr in sorted(trades, key=lambda r: r["t_in"]):
        tp = tapes.get(tr["sym"])
        if tp is None:
            continue
        i = int(np.searchsorted(tp["t"], tr["t_in"], side="right")) - 1
        if i < 70:
            continue
        c = tp["c"]
        close = c[i]
        h_prev = tp["h"][i - 20:i]
        l_prev = tp["l"][i - 20:i]
        # sweep: prior 20-bar extreme taken then close back inside
        sw_hi = bool(h_prev.max() > c[i - 20:i].max()
                     and close < h_prev.max())
        sw_lo = bool(l_prev.min() < c[i - 20:i].min()
                     and close > l_prev.min())
        rng = (tp["hi20"][i] - tp["lo20"][i]) or 1.0
        pos = (close - tp["lo20"][i]) / rng
        _rey, _vpin, _fpt = _phys_at(tp["c"], tp["v"], i)
        # walk-forward priors: outcomes of STRICTLY EARLIER trades of
        # the same source (and sym|tf) — sorted by t_in, no future row
        _ps, _ns = _prior(_src_seen, tr["source"], tr["win"])
        _pt, _nt = _prior(_stf_seen, tr["sym"] + "|" + tr["tf"], tr["win"])
        src = tr["source"]
        if src not in src_ids:
            src_ids[src] = len(src_ids)
        row = [
            float(tr["side"]),
            float(tr["R"]),
            float(tr["model"] == "chain"),
            float(tr["fallback_sl"]),
            float(TF_ID.get(tr["tf"], 0)),
            float(list(SYMS).index(tr["sym"])),
            float(src_ids[src]),
            float(tp["ret10"][i] / close * 1e4),
            float(tp["ret20"][i] / close * 1e4),
            float((c[i] - c[i - 60]) / close * 1e4),
            float(tp["vol20"][i] / close * 1e4),
            float(tp["atr14"][i] / close * 1e4),
            float(pos),
            float(sw_hi),
            float(sw_lo),
            float(_rey),
            float(_vpin),
            float(_fpt),
            float({"range": 0, "trend": 1}.get(
                regime_family(c[max(0, i - 60):i + 1]), 2)),
            float((tr["t_in"] % 86400) // 3600),
            float(_ps),
            float(np.log1p(_ns)),
            float(_pt),
            float(np.log1p(_nt)),
            # Part 4 v3: the card's own numbers (captured additively
            # by wr_continuous) — primary-signal confidence + calibrated P
            float(tr.get("conf") or 0.0),
            float(tr.get("p_correct") or 0.0),
            float((tr.get("conf") or 0.0) * _ps),
        ]
        X.append(row)
        ys.append(int(tr["win"]))
        meta.append(tr)
        # record outcomes for FUTURE trades' priors
        for _d, _kk in ((_src_seen, src),
                        (_stf_seen, tr["sym"] + "|" + tr["tf"])):
            _h, _n = _d.get(_kk, (0, 0))
            _d[_kk] = (_h + int(tr["win"]), _n + 1)
    names = ["side", "R", "is_chain", "fallback_sl", "tf", "sym", "source",
             "ret10_bp", "ret20_bp", "ret60_bp", "vol20_bp", "atr14_bp",
             "range_pos", "sweep_hi", "sweep_lo", "reynolds", "vpin", "fpt",
             "regime", "hour", "src_prior", "src_n", "stf_prior", "stf_n",
             "conf", "p_correct", "conf_x_srcprior"]
    return (np.asarray(X, dtype=np.float64), names,
            np.asarray(ys, dtype=np.int64), meta)


def _stack_fit(Xf, yf):
    """LightGBM primary + MLP secondary on stacked inputs."""
    import lightgbm as lgb
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    clf = lgb.LGBMClassifier(
        n_estimators=240, learning_rate=0.05, num_leaves=31,
        min_child_samples=40, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, random_state=7, verbose=-1)
    clf.fit(Xf, yf)
    p_tr = clf.predict_proba(Xf)[:, 1]

    scaler = StandardScaler().fit(np.column_stack([p_tr, Xf]))
    mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3,
                        max_iter=400, early_stopping=True,
                        random_state=7)
    mlp.fit(scaler.transform(np.column_stack([p_tr, Xf])), yf)
    return clf, mlp, scaler


def _probs(X, clf, mlp, scaler, blend):
    """Side-aware stacked probabilities: p = P(win | side as given),
    q = P(win | side mirrored)."""
    p_main = clf.predict_proba(X)[:, 1]
    Xm = X.copy()
    Xm[:, 0] = -Xm[:, 0]
    p_flip = clf.predict_proba(Xm)[:, 1]

    def _blend(p):
        q = mlp.predict_proba(scaler.transform(
            np.column_stack([p, X])))[:, 1]
        return blend * p + (1 - blend) * q

    return _blend(p_main), _blend(p_flip)


def _evaluate(X, y, clf, mlp, scaler, margin, blend, subset=None):
    """Flip iff opposite side beats held side by `margin`; n unchanged."""
    from sklearn.metrics import roc_auc_score
    p, qf = _probs(X, clf, mlp, scaler, blend)
    # conservative rule (v2): flip only when the model actively
    # DISLIKES the taken side and prefers the mirror by margin
    flipped = (p < 0.5 - margin) & ((qf - p) > margin)
    # flipped trade wins iff the original lost (mirrored barriers)
    y_hat = np.where(flipped, 1 - y, y)
    mask = np.ones(len(y), bool) if subset is None else np.asarray(subset)
    res = {
        "n": int(mask.sum()),
        "wins_before": int(y[mask].sum()),
        "wins_after": int(y_hat[mask].sum()),
        "wr_before": float(y[mask].mean()),
        "wr_after": float(y_hat[mask].mean()),
        "flips": int(flipped[mask].sum()),
        "auc_side": (float(roc_auc_score(y, p))
                     if len(set(y.tolist())) > 1 else None),
        "bce": float(-np.mean(y * np.log(np.clip(p, 1e-6, 1))
                              + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))),
    }
    return res, flipped


def main() -> None:
    X, names, y, meta = _features()
    print(f"rows={len(y)} features={len(names)} base_wr={y.mean():.4f}")
    train = np.array([bool(t["train"]) for t in meta])
    test = ~train
    tr_idx = np.where(train)[0]
    cut = int(len(tr_idx) * 0.8)
    fit_i, val_i = tr_idx[:cut], tr_idx[cut:]

    clf, mlp, scaler = _stack_fit(X[fit_i], y[fit_i])

    # choose blend + margin on the temporal valid tail ONLY
    best = (-1.0, 0.5, 0.0)
    for blend in np.linspace(0.0, 1.0, 6):
        for margin in np.linspace(0.0, 0.30, 13):
            res, _ = _evaluate(X[val_i], y[val_i], clf, mlp, scaler,
                               margin, blend)
            if res["wr_after"] > best[0]:
                best = (res["wr_after"], float(blend), float(margin))
    wr_v, blend, margin = best
    print(f"valid sweep: wr_after={wr_v:.4f} blend={blend:.2f} "
          f"margin={margin:.3f}")

    gate = np.array([t["model"] == "chain" and t["R"] == 1.0
                     for t in meta]) & test
    res_gate, _ = _evaluate(X, y, clf, mlp, scaler, margin, blend,
                            subset=gate)
    res_all, _ = _evaluate(X, y, clf, mlp, scaler, margin, blend,
                           subset=test)
    print("GATE chain R1 test:", json.dumps(res_gate, indent=1))
    print("ALL test          :", json.dumps(res_all, indent=1))

    # sanity: never abstain — n unchanged everywhere
    assert res_gate["n"] == int(gate.sum())
    assert res_all["n"] == int(test.sum())

    import joblib
    os.makedirs(os.path.join(REPO, "data"), exist_ok=True)
    joblib.dump({"clf": clf, "mlp": mlp, "scaler": scaler,
                 "blend": blend, "margin": margin,
                 "features": names, "receipt": {"gate": res_gate,
                                                "all": res_all}},
                os.path.join(REPO, "data", "meta_label_stack.joblib"))
    print("saved data/meta_label_stack.joblib")


if __name__ == "__main__":
    main()
