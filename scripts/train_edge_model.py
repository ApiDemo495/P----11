"""Train the walk-forward-validated edge models and save them to data/models/.

Two artifacts:

1. ``edge_btc.joblib`` — the original HistGradientBoosting barrier
   classifier (unchanged contract; needs the /tmp/cryptomirror clone).
2. ``edge_net.npz`` — the Part-3 (2026-12) Residual Gated MLP +
   Temporal Attention network: pre-trained STRICTLY walk-forward on
   the cached 1h tapes with cosine annealing, dropout and L2 (AdamW),
   then saved for app.edge_model.load() + live online adaptation
   (app.learning.LiveOnlineNet, AdamW + PER + EWC).

Reproduce (GBT section needs the mirror; the NN section only needs
the cached tapes under CRYPTO_DATA or /tmp/crypto):

    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/KevinSherry2016/Crypto.git /tmp/cryptomirror
    cd /tmp/cryptomirror && git sparse-checkout set \
        marketData/unzipped/BTCUSDT marketData/unzipped/ETHUSDT \
        marketData/unzipped/BNBUSDT marketData/unzipped/PAXGUSDT

    .venv/bin/python scripts/train_edge_model.py

The GBT out-of-sample numbers are in backtest/TARGET_66_VERDICT.md and
`python -m backtest.edge_model`.  The NN walk-forward receipt is
printed below and stored in data/models/edge_net_meta.json.
"""
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

HZ = 96            # barrier horizon in 1h bars
N_RUNGS = (0.5, 1.0, 1.5, 2.0)
EPOCHS = int(os.environ.get("NN_EPOCHS", "8"))
BATCH = 64
TRAIN_CAP = int(os.environ.get("NN_TRAIN_CAP", "8000"))
LR = 3e-3
LR_MIN = 3e-4
WD = 1e-4          # L2 (decoupled, AdamW)
DROPOUT = 0.10
WARM = 130         # rows skipped so every rolling window is full


def train_gbt() -> None:
    """Original GBT artifact — best-effort (mirror may be absent)."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from backtest.target_66_real import load, atr  # noqa: F401
        from backtest.edge_model import build_features, resolve

        pair = "BTCUSDT"
        hz, k = 336, 4.0
        b = load(pair)
        n = len(b["c"])
        a = atr(b, 14)
        X, names = build_features(b)
        idx = np.arange(400, n - hz - 1)
        d = k * a[idx]
        ok = np.isfinite(d) & (d > 0)
        idx, d = idx[ok], d[ok]
        e = b["c"][idx]
        rl = resolve(b["h"], b["l"], b["c"], idx, np.ones(len(idx), np.int8),
                     e + 2.0 * d, e - d, hz)
        ys = np.full(len(idx), -1, np.int8)
        ys[rl == 1] = 1
        ys[rl == -1] = 0
        keep = ys >= 0
        idx, ys = idx[keep], ys[keep]
        m = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.06, max_depth=4,
            min_samples_leaf=60, l2_regularization=1.0, random_state=7)
        m.fit(X[idx], ys)
        import joblib
        os.makedirs("data/models", exist_ok=True)
        joblib.dump({"model": m, "features": names, "horizon": hz,
                     "stop_atr": k, "trained_on": pair, "bars": int(n)},
                    "data/models/edge_btc.joblib")
        print(f"GBT saved: {len(names)} features, {len(idx)} training rows")
    except Exception as exc:  # noqa: BLE001
        print(f"GBT section skipped ({type(exc).__name__}: {exc})")


# ═════════════════════════ EdgeNet walk-forward ═════════════════════
def load_1h(pair: str) -> dict | None:
    from backtest.per_tf_real import load_bars
    root = os.environ.get("CRYPTO_DATA") or "/tmp/crypto"
    try:
        bars = load_bars(root, pair, "1h")
    except Exception:  # noqa: BLE001
        return None
    if len(bars) < 2000:
        return None
    return {"t": np.array([b.t for b in bars], dtype=np.int64),
            "o": np.array([b.o for b in bars]),
            "h": np.array([b.h for b in bars]),
            "l": np.array([b.l for b in bars]),
            "c": np.array([b.c for b in bars]),
            "v": np.array([b.v for b in bars])}


def _roll(a: np.ndarray, w: int, op: str = "sum") -> np.ndarray:
    """Rolling op over the window ENDING at i → length n, NaN warmup."""
    n = len(a)
    cs = np.cumsum(np.insert(a, 0, 0.0))
    out = np.full(n, np.nan)
    if op == "sum":
        out[w - 1:] = cs[w:] - cs[:-w]
    elif op == "mean":
        out[w - 1:] = (cs[w:] - cs[:-w]) / w
    elif op == "var":
        cs2 = np.cumsum(np.insert(a * a, 0, 0.0))
        m = (cs[w:] - cs[:-w]) / w
        m2 = (cs2[w:] - cs2[:-w]) / w
        out[w - 1:] = np.maximum(m2 - m * m, 0.0)
    return out


def _roll_ext(a: np.ndarray, w: int, kind: str) -> np.ndarray:
    """Rolling max/min (window ENDING at i)."""
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(a)
    out = np.full(n, np.nan)
    if n < w:
        return out
    view = sliding_window_view(a, w)
    out[w - 1:] = view.max(axis=1) if kind == "max" else view.min(axis=1)
    return out


def _hurst(s: np.ndarray) -> float:
    """One mean RS value per window length — mirrors the fixed
    app.edge_model._hurst exactly (train/live parity)."""
    n = len(s)
    if n < 32:
        return 0.5
    labels: list[float] = []
    vals: list[float] = []
    for w in (16, 32, 64, 128):
        if n < 2 * w:
            continue
        acc: list[float] = []
        for i in range(0, n - w + 1, w):
            seg = s[i:i + w]
            r = float(seg.max() - seg.min())
            sd = float(seg.std())
            if sd > 1e-12 and r > 0:
                acc.append(np.log(r / sd))
        if acc:
            labels.append(float(w))
            vals.append(float(np.mean(acc)))
    if len(vals) < 2:
        return 0.5
    slope = float(np.polyfit(np.log(np.asarray(labels)),
                             np.asarray(vals), 1)[0])
    return float(np.clip(slope, 0.0, 1.0))


def batch_slots(b: dict) -> np.ndarray:
    """The 16 tape slots for EVERY bar — the semantics of
    app.edge_model.price_reading (same clip, windows and proxies)."""
    c, h, l, v = b["c"], b["h"], b["l"], b["v"]
    n = len(c)
    lr = np.concatenate([[0.0], np.diff(np.log(np.maximum(c, 1e-12)))])
    rng1 = np.maximum(np.abs(np.diff(np.concatenate([[c[0]], c]))), 1e-12)

    def mom_z(w: int) -> np.ndarray:
        s = _roll(lr, w)
        sd = np.sqrt(np.maximum(_roll(lr * lr, w, "var"), 0.0))
        return np.where(sd > 1e-12, s / np.maximum(sd, 1e-12), 0.0)

    mom3, mom12, mom48, mom72 = mom_z(3), mom_z(12), mom_z(48), mom_z(72)
    m24 = _roll(c, 24, "mean")
    sd24 = np.sqrt(np.maximum(_roll(c * c, 24, "var"), 0.0))
    rev24 = np.where(sd24 > 1e-12, (c - m24) / np.maximum(sd24, 1e-12), 0.0)
    bar_rng = np.maximum(h - l, 1e-12)
    clv = np.clip((2.0 * c - h - l) / bar_rng, -1.0, 1.0)
    clv12 = _roll(clv, 12, "mean")
    hi24 = _roll_ext(c, 24, "max")
    lo24 = _roll_ext(c, 24, "min")
    span = np.maximum(hi24 - lo24, 1e-12)
    pos24 = (c - lo24) / span - 0.5
    mv = np.maximum(_roll(v, 48, "mean"), 1e-12)
    volp = v / mv - 1.0
    accel = mom3 - mom72
    sd6 = np.sqrt(np.maximum(_roll(lr * lr, 6, "var"), 0.0))
    sd24lr = np.sqrt(np.maximum(_roll(lr * lr, 24, "var"), 0.0))
    vov = np.where(sd24lr > 1e-12, sd6 / np.maximum(sd24lr, 1e-12), 1.0)
    atrp = _roll(rng1, 14, "mean") / np.maximum(c, 1e-12) * 100.0
    range_pos = pos24 * 2.0
    # efficiency ratio over 30 bars
    w30 = 30
    er_den = _roll(rng1, w30)
    shifted = np.concatenate([np.full(w30, c[0]), c[:-w30]])
    er_num = np.abs(c - shifted)
    er = np.where(er_den > 0, np.clip(er_num / np.maximum(er_den, 1e-12),
                                      0.0, 1.0), 0.0)
    # simplified VPIN over 60 bars
    up = (np.diff(np.concatenate([[c[0]], c])) > 0).astype(float)
    buy = _roll(v * up, 60)
    sell = _roll(v * (1.0 - up), 60)
    tot = np.maximum(buy + sell, 1e-12)
    vpin = np.where(np.isfinite(tot), np.abs(buy - sell) / tot, 0.5)
    tape = np.where(er >= 0.20, 1.0, -1.0)
    # Hurst: per-row over the trailing ≤256 bars (same fit as live)
    hurst = np.full(n, np.nan)
    for i in range(WARM, n):
        hurst[i] = _hurst(c[max(0, i - 255):i + 1])
    slots = np.stack([
        np.clip(mom3, -8, 8), np.clip(mom12, -8, 8),
        np.clip(mom48, -8, 8), np.clip(rev24, -8, 8),
        clv, clv12, np.clip(pos24, -1, 1),
        np.clip(volp, -4, 4), np.clip(accel, -8, 8),
        np.clip(vov, 0, 4), np.clip(atrp, 0, 10),
        np.clip(range_pos, -1, 1), hurst,
        er, vpin, tape,
    ], axis=1).astype(np.float32)
    slots[~np.isfinite(slots)] = 0.0
    return slots


def build_dataset(pairs: tuple = ("BTCUSDT", "ETHUSDT", "BNBUSDT")):
    """Sequences (n,8,24), masked dir labels, rung EV fold (trainer),
    horizon label in [0,1]."""
    from app import edge_model as em
    from numpy.lib.stride_tricks import sliding_window_view as swv
    Xs, yd, md, yh = [], [], [], []
    for pair in pairs:
        b = load_1h(pair)
        if b is None:
            print(f"  {pair}: no tape — skipped")
            continue
        slots = batch_slots(b)
        n = len(slots)
        feats = np.zeros((n, em.FEAT_DIM), dtype=np.float32)
        feats[:, :16] = slots
        seq_view = swv(feats, (em.SEQ_LEN, em.FEAT_DIM))
        seqs = seq_view[:, 0, :, :]
        base = em.SEQ_LEN - 1

        c, h_, l_ = b["c"], b["h"], b["l"]
        atrp = np.maximum(_roll(rng1_of(c), 14, "mean"), 1e-12)
        y_dir = np.zeros((n, 2, len(N_RUNGS)), dtype=np.float32)
        m_dir = np.zeros((n, 2, len(N_RUNGS)), dtype=np.float32)
        m = n - HZ
        wh = swv(h_, HZ)[1:]
        wl = swv(l_, HZ)[1:]
        for s_idx, s in ((0, 1), (1, -1)):
            sl_px = c - s * atrp
            tp_px_matrix = [c + s * r * atrp for r in N_RUNGS]
            if s > 0:
                hit_sl_all = wl <= sl_px[:m, None]
            else:
                hit_sl_all = wh >= sl_px[:m, None]
            has_sl = hit_sl_all.any(axis=1)
            i_sl = np.where(has_sl, hit_sl_all.argmax(axis=1), HZ)
            for r_idx, tp_px in enumerate(tp_px_matrix):
                if s > 0:
                    hit_tp = wh >= tp_px[:m, None]
                else:
                    hit_tp = wl <= tp_px[:m, None]
                has_tp = hit_tp.any(axis=1)
                i_tp = np.where(has_tp, hit_tp.argmax(axis=1), HZ)
                win = has_tp & ((~has_sl) | (i_tp < i_sl))
                loss = has_sl & ((~has_tp) | (i_sl < i_tp))
                valid = (win | loss)
                rows = base + np.arange(len(valid) - base)
                y_dir[rows, s_idx, r_idx] = win[base:].astype(np.float32)
                m_dir[rows, s_idx, r_idx] = valid[base:].astype(np.float32)
        # horizon label: first touch at r=1.0 in the close direction
        y_h = np.ones(n, dtype=np.float32)
        sh = np.where(c[HZ:] >= c[:m], 1.0, -1.0)
        slp = c[:m] - sh * atrp[:m]
        tpp = c[:m] + sh * atrp[:m]
        hit_sl = np.where(sh[:, None] > 0, wl <= slp[:, None],
                          wh >= slp[:, None])
        hit_tp = np.where(sh[:, None] > 0, wh >= tpp[:, None],
                          wl <= tpp[:, None])
        any_hit = hit_sl | hit_tp
        has_any = any_hit.any(axis=1)
        i_any = np.where(has_any, any_hit.argmax(axis=1), HZ)
        y_h[base:m] = (i_any[base:] / HZ).astype(np.float32)
        Xs.append(seqs)
        yd.append(y_dir[base:])
        md.append(m_dir[base:])
        yh.append(y_h[base:])
        print(f"  {pair}: {n} bars → {len(seqs)} rows")
    X = np.concatenate(Xs, axis=0)
    YD = np.concatenate(yd, axis=0)
    MD = np.concatenate(md, axis=0)
    YH = np.concatenate(yh, axis=0)
    return X, YD, MD, YH


def rng1_of(c: np.ndarray) -> np.ndarray:
    return np.maximum(np.abs(np.diff(np.concatenate([[c[0]], c]))), 1e-12)


# ── full backward from the cached forward (dropout masks applied) ───
def _ln_back(dy, u, G):
    mu = float(u.mean())
    sd = float(u.std()) + 1e-6
    ub = (u - mu) / sd
    du = (G / sd) * (dy - dy.mean() - ub * float((dy * ub).mean()))
    return du, dy * ub, dy


def _gelu_grad(a: np.ndarray) -> np.ndarray:
    u = 0.7978845608 * (a + 0.044715 * a ** 3)
    th = np.tanh(u)
    du = 0.7978845608 * (1.0 + 3.0 * 0.044715 * a ** 2)
    return 0.5 * (1.0 + th) + 0.5 * a * (1.0 - th * th) * du


def backward_cached(net, g_dir, g_rung, g_hor: float) -> dict:
    """Gradients for EVERY parameter from net._last_cache (set by the
    train-mode forward the trainer just ran — same dropout masks)."""
    from app import edge_model as em
    p = net.p
    cache = net._last_cache
    x0 = cache["x0"]
    h = em.HIDDEN
    g = {k: np.zeros_like(v) for k, v in p.items()}
    m1, m2 = cache["masks"][0], cache["masks"][1]

    def apply_drop(du, mask):
        if mask is None:
            return du
        return du * mask / (1.0 - DROPOUT)

    gd = np.asarray(g_dir, dtype=np.float32).ravel()
    gr = np.asarray(g_rung, dtype=np.float32)
    x2 = cache["x2"]
    dx2 = (p["W_dir"] @ gd + p["W_rung"] @ gr
           + (p["W_hor"] * float(g_hor)).ravel())
    g["W_dir"] += np.outer(x2, gd)
    g["b_dir"] += gd
    g["W_rung"] += np.outer(x2, gr)
    g["b_rung"] += gr
    g["W_hor"] += np.outer(x2, np.array([float(g_hor)], np.float32))
    g["b_hor"] += np.array([float(g_hor)], np.float32)
    # LN3 → block 2
    du2, dG3, dB3 = _ln_back(dx2, cache["u2"], p["ln3_g"])
    g["ln3_g"] += dG3
    g["ln3_b"] += dB3
    du2r = apply_drop(du2, m2)
    g["W4"] += np.outer(cache["z2"], du2r)
    dz2 = du2r @ p["W4"].T
    a2, bs2 = cache["a2"], cache["bs2"]
    da2 = dz2 * bs2 * _gelu_grad(a2)
    db2 = dz2 * em._gelu(a2) * bs2 * (1 - bs2)
    g["W3"] += np.outer(cache["x1"], da2)
    g["Wg3"] += np.outer(cache["x1"], db2)
    dx1 = du2 + da2 @ p["W3"].T + db2 @ p["Wg3"].T
    # LN2 → block 1
    du1, dG2, dB2 = _ln_back(dx1, cache["u1"], p["ln2_g"])
    g["ln2_g"] += dG2
    g["ln2_b"] += dB2
    du1r = apply_drop(du1, m1)
    g["W2"] += np.outer(cache["z1"], du1r)
    dz1 = du1r @ p["W2"].T
    a1, bs1 = cache["a1"], cache["bs1"]
    da1 = dz1 * bs1 * _gelu_grad(a1)
    db1 = dz1 * em._gelu(a1) * bs1 * (1 - bs1)
    x = cache["x"]
    g["W1"] += np.outer(x, da1)
    g["Wg"] += np.outer(x, db1)
    dx = du1 + da1 @ p["W1"].T + db1 @ p["Wg"].T
    g["Wo"] += np.outer(cache["n1"], dx)
    dn1 = dx @ p["Wo"].T
    dp, dG1, dB1 = _ln_back(dn1, cache["pooled"], p["ln1_g"])
    g["ln1_g"] += dG1
    g["ln1_b"] += dB1
    att = cache["att"]
    v = x0 @ p["Wv"]
    datt = v @ dp
    dV = np.outer(att, dp)
    ds = att * (datt - float((datt * att).sum()))
    q = x0 @ p["Wq"]
    k = x0 @ p["Wk"]
    dq_last = (ds @ k) / np.sqrt(h)
    dK = np.outer(ds, q[-1]) / np.sqrt(h)   # (T, h)
    g["Wq"] += np.outer(x0[-1], dq_last)
    g["Wk"] += x0.T @ dK
    g["Wv"] += x0.T @ dV
    return g


def rung_labels(YD: np.ndarray, MD: np.ndarray,
                train_idx: np.ndarray) -> int:
    """Argmax-EV rung from TRAIN-fold win rates only (no leakage)."""
    ev = np.zeros(len(N_RUNGS))
    for r in range(len(N_RUNGS)):
        w = 0.0
        n = 0
        for s in (0, 1):
            m = MD[train_idx, s, r] > 0
            w += float(YD[train_idx, s, r][m].sum())
            n += int(m.sum())
        wr = w / max(n, 1)
        ev[r] = wr * N_RUNGS[r] - (1.0 - wr)
    return int(np.argmax(ev))


def _adamw(net, m, mt, vt, step_i, total, lr0=LR, lr1=LR_MIN) -> None:
    lr = lr1 + 0.5 * (lr0 - lr1) * (
        1 + np.cos(np.pi * min(step_i, total) / max(total, 1)))
    gn = float(np.sqrt(sum(float((m[k] ** 2).sum()) for k in m)))
    scale = (1.0 / gn) if gn > 1.0 else 1.0
    for k in net.p:
        grad = m[k] * scale
        mt[k] = 0.9 * mt[k] + 0.1 * grad
        vt[k] = 0.999 * vt[k] + 0.999 * (grad * grad)
        mh = mt[k] / (1 - 0.9 ** step_i)
        vh = vt[k] / (1 - 0.999 ** step_i)
        net.p[k] = net.p[k] - lr * (mh / (np.sqrt(vh) + 1e-8)
                                    + WD * net.p[k])


def _fit(net, rows, X, YD, MD, YH, epochs, rng, best_r, tag=""):
    """One bounded fit over `rows` (AdamW + cosine + dropout + L2)."""
    from app import edge_model as em
    mt = {k: np.zeros_like(v) for k, v in net.p.items()}
    vt = {k: np.zeros_like(v) for k, v in net.p.items()}
    steps_per = max(len(rows) // BATCH, 1)
    total = max(steps_per * epochs, 1)
    step_i = 0
    for ep in range(epochs):
        perm = rng.permutation(rows)
        for b0 in range(0, len(perm), BATCH):
            batch = perm[b0:b0 + BATCH]
            if len(batch) < 8:
                continue
            m = {k: np.zeros_like(v) for k, v in net.p.items()}
            n_tot = 0.0
            for i in batch:
                f = net.forward(X[i], train=True, rng=rng, dropout=DROPOUT)
                pr = em._sigmoid(f["dir"])
                g_dir = np.zeros((2, len(N_RUNGS)), np.float32)
                for s in (0, 1):
                    for r in range(len(N_RUNGS)):
                        if MD[i, s, r] > 0:
                            g_dir[s, r] = pr[s, r] - YD[i, s, r]
                g_rung = em._softmax(f["rung"])
                g_rung[best_r] -= 1.0
                g_hor = 0.5 * (f["hor"] - float(YH[i]))
                gg = backward_cached(net, g_dir, g_rung, g_hor)
                for k in m:
                    m[k] += gg[k]
                n_tot += 1.0
            if n_tot <= 0:
                continue
            step_i += 1
            for k in m:
                m[k] /= n_tot
            _adamw(net, m, mt, vt, step_i, total)
        if tag:
            print(f"    {tag} epoch {ep + 1}/{epochs} "
                  f"({step_i} steps)", flush=True)


def _oos(net, sel, X, YD, MD, YH, best_r) -> dict:
    from app import edge_model as em
    bd, nv, bh, br = 0.0, 0, 0.0, 0
    wins, decided = 0, 0
    for i in sel:
        f = net.forward(X[i], train=False)
        pr = em._sigmoid(f["dir"])
        for s in (0, 1):
            for r in range(len(N_RUNGS)):
                if MD[i, s, r] > 0:
                    bd += float(-(YD[i, s, r] * np.log(max(pr[s, r], 1e-6))
                                  + (1 - YD[i, s, r]) * np.log(
                                      max(1 - pr[s, r], 1e-6))))
                    nv += 1
        pred_r = int(np.argmax(em._softmax(f["rung"])))
        pred_s = 0 if pr[0].sum() >= pr[1].sum() else 1
        if MD[i, pred_s, pred_r] > 0:
            decided += 1
            wins += int(YD[i, pred_s, pred_r] > 0.5)
        bh += abs(f["hor"] - float(YH[i]))
        br += int(pred_r == best_r)
    return {"dir_bce": round(bd / max(nv, 1), 4),
            "rung_acc": round(br / max(len(sel), 1), 3),
            "hor_mae": round(bh / max(len(sel), 1), 3),
            "wr_at_pred": (round(wins / decided, 4) if decided else None),
            "decided": decided}


def train_edgenet() -> None:
    from app import edge_model as em
    print("EdgeNet walk-forward pre-train (cosine + dropout + L2):")
    X, YD, MD, YH = build_dataset()
    n = len(X)
    if n < 500:
        print("  not enough rows — skipped")
        return
    net = em.EdgeNet(seed=7)
    folds = 5
    fold_n = n // folds
    rng = np.random.default_rng(7)
    oos = []
    t0 = time.time()
    for f in range(1, folds):
        lo, hi = f * fold_n, ((f + 1) * fold_n if f < folds - 1 else n)
        test = np.arange(lo, hi)
        train = np.arange(0, lo)
        if len(train) > TRAIN_CAP:      # bounded per-fold sample
            train = rng.choice(train, TRAIN_CAP, replace=False)
        best_r = rung_labels(YD, MD, np.arange(0, lo))
        _fit(net, train, X, YD, MD, YH, EPOCHS, rng, best_r,
             tag=f"fold {f}")
        sel = rng.choice(test, min(400, len(test)), replace=False)
        rec = {"fold": f, "train_rows": int(len(train)),
               "best_rung": N_RUNGS[best_r], **_oos(net, sel, X, YD, MD,
                                                     YH, best_r)}
        oos.append(rec)
        print(f"  fold {f}: OOS {rec}", flush=True)
    # final artifact: one more short fit on everything
    best_r = rung_labels(YD, MD, np.arange(n))
    all_rows = np.arange(n)
    if len(all_rows) > TRAIN_CAP * 2:
        all_rows = rng.choice(all_rows, TRAIN_CAP * 2, replace=False)
    _fit(net, all_rows, X, YD, MD, YH, max(EPOCHS // 2, 2), rng, best_r,
         tag="final")
    path = net.save()
    meta = {"version": em.NET_VERSION, "rungs": list(N_RUNGS),
            "horizon_bars": HZ, "epochs": EPOCHS, "rows": int(n),
            "pairs": ["BTCUSDT", "ETHUSDT", "BNBUSDT"],
            "oos_walk_forward": oos, "trained_at": time.time(),
            "wall_s": round(time.time() - t0, 1),
            "note": ("expanding walk-forward; rung labels from TRAIN "
                     "folds only; engine slots zero at pre-train "
                     "(filled online)")}
    with open(os.path.join(os.path.dirname(path),
                           "edge_net_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"EdgeNet saved: {path} · {n} rows · "
          f"{round(time.time() - t0, 1)}s · OOS {oos}")


if __name__ == "__main__":
    train_gbt()
    train_edgenet()
