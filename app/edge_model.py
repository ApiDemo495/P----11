"""Live consumer of the walk-forward-validated directional edge model.

What this is
------------
`scripts/train_edge_model.py` fits a gradient-boosted classifier on causal
price features (momentum at nine horizons, mean-reversion z-scores, intrabar
close location, range position, volume pressure, acceleration, volatility
ratio, hour-of-day, day-of-week) to answer ONE question: at a stop of
4 x ATR(14) and a target of 2 x that stop over a 336-bar horizon, does the
next window go up or down?

Why it exists
-------------
`backtest/edge_model.py` measures it out-of-sample, walk-forward with purge:
BTCUSDT **39.9 %** at 2:1 (CI 38.8–41.1, n=7168), BNBUSDT **39.5 %**
(38.3–40.6), ETHUSDT 34.6 % — against a 33.33 % break-even. That is +0.20 R
per trade, the first POSITIVE expectancy this repo has measured at 2:1.

The same audit also settled what does NOT work: a model trained on the app's
own 44 formula outputs scores 36.2 % at 2:1, the generic features score
36.2 %, and a SHUFFLED copy of the physics values scores 37.1 %. The
formula stack carries no measurable directional signal, which is why this
module reads price directly.

Honesty rules baked in
----------------------
* The artifact is OPTIONAL. With no file the app is byte-identical to
  before; `available()` is False and nothing changes.
* `prob_up` is the model's own probability. `side` needs only a coin-flip
  threshold (0.5) and `confidence` is |p-0.5|, so a 0.42 is a SELL with
  modest conviction, not a withheld window.
* This NEVER abstains, and it never overrides the app's own risk gates: it
  is one more vote in `_direction_ladder`, published with its probability so
  a reader can see exactly what moved the side.
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

ARTIFACT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "models", "edge_btc.joblib")

_CACHE: dict[str, Any] = {"loaded": False, "model": None, "features": None,
                          "meta": {}}


def _load() -> dict[str, Any]:
    if _CACHE["loaded"]:
        return _CACHE
    _CACHE["loaded"] = True
    try:
        import joblib
        if not os.path.exists(ARTIFACT):
            return _CACHE
        blob = joblib.load(ARTIFACT)
        _CACHE["model"] = blob["model"]
        _CACHE["features"] = list(blob["features"])
        _CACHE["meta"] = {k: blob.get(k) for k in
                          ("horizon", "stop_atr", "trained_on", "bars")}
    except Exception:                       # a broken artifact is "absent"
        _CACHE["model"] = None
    return _CACHE


def available() -> bool:
    return _load()["model"] is not None


def meta() -> dict[str, Any]:
    return dict(_load()["meta"])


# ─────────────────────── features, identical to training ─────────────────
def _rmean(x, w):
    cs = np.cumsum(np.insert(x, 0, 0.0))
    o = np.full(len(x), np.nan)
    o[w:] = (cs[w + 1:] - cs[1:-w]) / w
    return o


def _rstd(x, w):
    cs = np.cumsum(np.insert(x, 0, 0.0))
    cs2 = np.cumsum(np.insert(x * x, 0, 0.0))
    o = np.full(len(x), np.nan)
    m = (cs[w + 1:] - cs[1:-w]) / w
    v = (cs2[w + 1:] - cs2[1:-w]) / w - m * m
    o[w:] = np.sqrt(np.maximum(v, 0.0))
    return o


def build_features(closes, highs, lows, volumes, times):
    """The EXACT training transform. Kept here (not imported from backtest/)
    so the live app never depends on the research tree at runtime, and a
    unit test pins the two implementations together."""
    import math
    c = np.asarray(closes, dtype=float)
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    v = np.asarray(volumes, dtype=float)
    t = np.asarray(times, dtype=np.int64)
    n = len(c)
    if n < 400:
        return None
    lr = np.concatenate([[0.0], np.diff(np.log(np.maximum(c, 1e-12)))])
    F = {}
    for w in (3, 6, 12, 24, 48, 72, 120, 168, 336):
        sd = _rstd(lr, w) * math.sqrt(w)
        F[f"mom{w}"] = np.where(sd > 0,
                                _rmean(lr, w) * w / np.maximum(sd, 1e-12), 0.0)
        F[f"vol{w}"] = _rstd(lr, w)
    for w in (12, 24, 48, 96, 240):
        m, sd = _rmean(c, w), _rstd(c, w)
        F[f"rev{w}"] = np.where(sd > 0, (c - m) / np.maximum(sd, 1e-12), 0.0)
    rng = np.maximum(h - l, 1e-12)
    clv = (2.0 * c - h - l) / rng
    F["clv"] = clv
    for w in (6, 12, 24):
        F[f"clv{w}"] = _rmean(clv, w)
    for w in (24, 96):
        hi_w = np.array([np.max(h[max(0, i - w):i + 1]) for i in range(n)])
        lo_w = np.array([np.min(l[max(0, i - w):i + 1]) for i in range(n)])
        span = np.maximum(hi_w - lo_w, 1e-12)
        F[f"pos{w}"] = (c - lo_w) / span - 0.5
    mv = _rmean(np.maximum(v, 0.0), 48)
    F["volp"] = np.where(mv > 0, v / np.maximum(mv, 1e-12) - 1.0, 0.0)
    F["accel"] = F["mom6"] - F["mom72"]
    F["vov"] = np.where(F["vol24"] > 0,
                        F["vol6"] / np.maximum(F["vol24"], 1e-12), 1.0)
    hod = (t // 3600) % 24
    dow = (t // 86400) % 7
    F["hod_sin"] = np.sin(2 * math.pi * hod / 24)
    F["hod_cos"] = np.cos(2 * math.pi * hod / 24)
    F["dow_sin"] = np.sin(2 * math.pi * dow / 7)
    F["dow_cos"] = np.cos(2 * math.pi * dow / 7)
    names = sorted(F)
    X = np.column_stack([np.nan_to_num(F[k], nan=0.0, posinf=0.0, neginf=0.0)
                         for k in names])
    return np.clip(X, -8.0, 8.0), names


def predict(closes, highs, lows, volumes, times) -> dict[str, Any] | None:
    """The last bar's probability. `None` when the artifact or tape is absent."""
    st = _load()
    if st["model"] is None:
        return None
    try:
        built = build_features(closes, highs, lows, volumes, times)
        if built is None:
            return None
        X, names = built
        want = st["features"]
        col = {n: i for i, n in enumerate(names)}
        Xa = np.column_stack([X[:, col[n]] if n in col else np.zeros(len(X))
                              for n in want])
        p = float(st["model"].predict_proba(Xa[-1:])[:, 1][0])
        return {
            "prob_up": round(p, 4),
            "side": 1 if p >= 0.5 else -1,
            "confidence": round(abs(p - 0.5), 4),
            "horizon_bars": st["meta"].get("horizon"),
            "stop_atr": st["meta"].get("stop_atr"),
            "trained_on": st["meta"].get("trained_on"),
            "source": "walk-forward GBM, 39.9% @ 2:1 out-of-sample (BTC)",
        }
    except Exception:
        return None


# ════════════════════════════════════════════════════════════════════
# Part 3 (2026-12 mandate): Residual Gated MLP + Temporal Attention —
# a CPU-native NumPy network that runs in milliseconds on 4 cores.
#
# Contract (same honesty rule as the GBM above):
#   * OPTIONAL — no artifact and no settled samples ⇒ nothing changes;
#   * it never abstains and never flips the certified side by itself —
#     it publishes barrier probabilities, an optimal-rung vote and
#     feature attributions that the engine consumes as ONE more signal;
#   * pre-trained strictly walk-forward (scripts/train_edge_model.py,
#     cosine annealing + dropout + L2) and then adapted online after
#     every settled trade (app.learning.LiveOnlineNet, AdamW + PER +
#     EWC anchors) so it tracks regime shift without forgetting.
#
# v2 (2026-12 final hardening): +5 multi-bar temporal summary slots
# (EMA slopes at 4/12/32/64 bars + a 4-vs-64 volatility ratio — the
# flat single-bar snapshot could not see the slope the tape was on)
# and a 3-EXPERT REGIME-GATED MoE head block (trend / mean-reversion /
# volatility-squeeze experts, gate softmax over the regime features)
# between the residual trunk and the dual heads. The joint rung head
# stays (TP-first probability per candidate R) — direction and rung
# are trained together, never one without the other.
# ════════════════════════════════════════════════════════════════════
NET_VERSION = "edgenet-v2"
RUNGS = (0.5, 1.0, 1.5, 2.0)
N_EXPERTS = 3
FEAT_DIM = 29
SEQ_LEN = 8
HIDDEN = 48
NET_FILE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "models", "edge_net.npz")

#: 21 tape slots — computable from OHLCV in BOTH the trainer and live.
PRICE_SLOTS = (
    "mom3z", "mom12z", "mom48z", "rev24z", "clv", "clv12", "pos24",
    "volp", "accel", "vov", "atr_ratio", "range_pos", "hurst",
    "reynolds_er", "vpin", "tape_state",
    # v2 temporal summaries (multi-bar, not single-snapshot)
    "slope4", "slope12", "slope32", "slope64", "volr4_64",
)
#: 8 engine slots — live readings only (0.0 at pre-train; the online
#: learner picks them up from settled trades — documented train skew).
ENGINE_SLOTS = (
    "conf", "score_s", "pa_score", "emotion", "physics", "brain_pol",
    "bgn_coh", "hold_wr",
)
FEATURE_NAMES = PRICE_SLOTS + ENGINE_SLOTS


def _gelu(x: np.ndarray) -> np.ndarray:
    return x * 0.5 * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(np.clip(x - float(np.max(x)), -30.0, 30.0))
    return e / max(float(e.sum()), 1e-12)


def _layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6) * g + b


def _ln_back(dy: np.ndarray, u: np.ndarray,
             G: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LayerNorm backward: returns (du, dG, dB)."""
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


class EdgeNet:
    """Residual gated MLP over a temporal-attention pooled sequence.

    forward(seq (T,24)) → dual heads:
      head 1 — (2, len(RUNGS)) sigmoid probabilities: P(TP-first |
                side, rung) for long/short at each candidate R:R rung;
      head 2 — rung logits (highest-expectancy rung for the regime) +
                a holding-horizon scalar in (0, 1) of the window.
    """

    def __init__(self, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        d, h, r = FEAT_DIM, HIDDEN, len(RUNGS)

        def w(fan_in: int, fan_out: int) -> np.ndarray:
            return (rng.normal(0.0, np.sqrt(2.0 / max(fan_in, 1)),
                               (fan_in, fan_out))).astype(np.float32)

        self.p: dict[str, np.ndarray] = {
            "Wq": w(d, h), "Wk": w(d, h), "Wv": w(d, h), "Wo": w(h, h),
            "ln1_g": np.ones(h, np.float32), "ln1_b": np.zeros(h, np.float32),
            "W1": w(h, h), "Wg": w(h, h), "W2": w(h, h),
            "ln2_g": np.ones(h, np.float32), "ln2_b": np.zeros(h, np.float32),
            "W3": w(h, h), "Wg3": w(h, h), "W4": w(h, h),
            "ln3_g": np.ones(h, np.float32), "ln3_b": np.zeros(h, np.float32),
            "W_dir": w(h, 2 * r), "b_dir": np.zeros(2 * r, np.float32),
            "W_rung": w(h, r), "b_rung": np.zeros(r, np.float32),
            "W_hor": w(h, 1), "b_hor": np.zeros(1, np.float32),
            # v2:3-expert regime-gated MoE (trend / mean-reversion /
            # squeeze) between the residual trunk and the dual heads
            "W_gate": w(h, N_EXPERTS),
            "b_gate": np.zeros(N_EXPERTS, np.float32),
            "ln4_g": np.ones(h, np.float32), "ln4_b": np.zeros(h, np.float32),
        }
        for _i in range(N_EXPERTS):
            self.p[f"W_E{_i}"] = w(h, h)
            self.p[f"W_G{_i}"] = w(h, h)
            self.p[f"W_O{_i}"] = w(h, h)

    # ── forward ────────────────────────────────────────────────────
    def forward(self, seq: np.ndarray, *, train: bool = False,
                rng: np.random.Generator | None = None,
                dropout: float = 0.1) -> dict[str, Any]:
        x0 = np.asarray(seq, dtype=np.float32)
        if x0.ndim != 2 or x0.shape[1] != FEAT_DIM:
            raise ValueError(f"seq must be (T,{FEAT_DIM})")
        p = self.p
        h = HIDDEN
        self._last_masks: list[np.ndarray | None] = []

        def drop(v: np.ndarray) -> np.ndarray:
            if not train or rng is None or dropout <= 0.0:
                self._last_masks.append(None)
                return v
            mask = (rng.random(v.shape) >= dropout).astype(np.float32)
            self._last_masks.append(mask)
            return v * mask / (1.0 - dropout)

        # temporal attention: what the newest reading attends to
        q, k, v = x0 @ p["Wq"], x0 @ p["Wk"], x0 @ p["Wv"]
        att = _softmax((q[-1] @ k.T) / np.sqrt(h))          # (T,)
        pooled = att @ v                                     # (h,)
        n1 = _layer_norm(pooled, p["ln1_g"], p["ln1_b"])
        x = n1 @ p["Wo"]
        # residual gated block 1
        a1, bs1 = x @ p["W1"], _sigmoid(x @ p["Wg"])
        z1 = _gelu(a1) * bs1
        raw1 = z1 @ p["W2"]
        u1 = x + drop(raw1)
        ub2 = ((u1 - u1.mean()) / (u1.std() + 1e-6))
        x1 = ub2 * p["ln2_g"] + p["ln2_b"]
        # residual gated block 2
        a2, bs2 = x1 @ p["W3"], _sigmoid(x1 @ p["Wg3"])
        z2 = _gelu(a2) * bs2
        raw2 = z2 @ p["W4"]
        u2 = x1 + drop(raw2)
        ub3 = ((u2 - u2.mean()) / (u2.std() + 1e-6))
        x2 = ub3 * p["ln3_g"] + p["ln3_b"]
        # ── v2: 3-expert regime-gated MoE ────────────────────────────
        # The gate softmax reads the trunk's regime features (hurst,
        # Reynolds, vol-ratio slots travel through x2), so trend,
        # mean-reversion and squeeze experts each own the bars their
        # regime produced; the residual keeps the shared trunk signal.
        gate_logits = x2 @ p["W_gate"] + p["b_gate"]       # (3,)
        g_mix = _softmax(gate_logits)
        experts, e_pre, a_e, b_e, sigb_e = [], [], [], [], []
        for _i in range(N_EXPERTS):
            a_i = x2 @ p[f"W_E{_i}"]
            b_i = x2 @ p[f"W_G{_i}"]
            s_i = _sigmoid(b_i)
            pre_i = _gelu(a_i) * s_i
            e_pre.append(pre_i)
            a_e.append(a_i)
            b_e.append(b_i)
            sigb_e.append(s_i)
            experts.append(pre_i @ p[f"W_O{_i}"])
        moe = sum(g_mix[_i] * experts[_i] for _i in range(N_EXPERTS))
        u3 = x2 + drop(moe)
        ub4 = ((u3 - u3.mean()) / (u3.std() + 1e-6))
        x3 = ub4 * p["ln4_g"] + p["ln4_b"]
        dir_logits = (x3 @ p["W_dir"] + p["b_dir"]).reshape(2, len(RUNGS))
        rung_logits = x3 @ p["W_rung"] + p["b_rung"]
        hor = float(_sigmoid(x3 @ p["W_hor"] + p["b_hor"])[0])
        # signed per-feature attribution: attention-weighted input
        attr = att @ x0                                       # (FEAT_DIM,)
        # cache for the trainer's backward pass (dropout masks too)
        self._last_cache = {
            "x0": x0, "att": att, "pooled": pooled, "n1": n1, "x": x,
            "a1": a1, "bs1": bs1, "z1": z1, "raw1": raw1, "u1": u1,
            "ub2": ub2, "x1": x1, "a2": a2, "bs2": bs2, "z2": z2,
            "raw2": raw2, "u2": u2, "ub3": ub3, "x2": x2,
            "gate_logits": gate_logits, "g_mix": g_mix,
            "e_pre": e_pre, "a_e": a_e, "b_e": b_e, "sigb_e": sigb_e,
            "moe": moe, "u3": u3, "x3": x3,
            "masks": list(self._last_masks),
            "dropout_applied": float(dropout if train else 0.0),
        }
        return {"dir": dir_logits, "rung": rung_logits, "hor": hor,
                "attr": attr, "att": att, "x": x3, "gate": g_mix}

    # ── the ONE backward (trainer + online learner share it) ─────────
    def backward(self, g_dir: Any, g_rung: Any,
                 g_hor: float) -> dict[str, np.ndarray]:
        """Full backward from the cached forward (dropout masks applied).

        Gradients for EVERY parameter, including the v2 MoE gate and
        experts. `scripts/train_edge_model.backward_cached` and
        `app.learning.LiveOnlineNet._backward` both delegate here so
        the walk-forward receipt and the live online step can never
        drift apart on the architecture's math.
        """
        p = self.p
        cache = self._last_cache
        g = {k: np.zeros_like(v) for k, v in p.items()}
        masks = cache.get("masks") or []
        m1 = masks[0] if len(masks) > 0 else None
        m2 = masks[1] if len(masks) > 1 else None
        m3 = masks[2] if len(masks) > 2 else None
        drop_p = float(cache.get("dropout_applied") or 0.0)

        def apply_drop(du: np.ndarray, mask: Any) -> np.ndarray:
            if mask is None or drop_p <= 0.0:
                return du
            return du * mask / (1.0 - drop_p)

        x0 = cache["x0"]
        h = HIDDEN
        gd = np.asarray(g_dir, dtype=np.float32).ravel()
        gr = np.asarray(g_rung, dtype=np.float32)
        x3 = cache["x3"]
        dx3 = (p["W_dir"] @ gd + p["W_rung"] @ gr
               + (p["W_hor"] * np.float32(float(g_hor))).ravel())
        g["W_dir"] += np.outer(x3, gd)
        g["b_dir"] += gd
        g["W_rung"] += np.outer(x3, gr)
        g["b_rung"] += gr
        g["W_hor"] += np.outer(x3, np.array([float(g_hor)], np.float32))
        g["b_hor"] += np.array([float(g_hor)], np.float32)
        # LN4 → MoE residual
        du3, dG4, dB4 = _ln_back(dx3, cache["u3"], p["ln4_g"])
        g["ln4_g"] += dG4
        g["ln4_b"] += dB4
        dmoe = apply_drop(du3, m3)
        dx2 = np.asarray(du3, dtype=np.float32).copy()   # unmasked residual x2+
        g_mix = np.asarray(cache["g_mix"], dtype=np.float32)
        e_pre = cache["e_pre"]
        d_g = np.array(
            [float(np.asarray(dmoe, dtype=np.float64)
                   @ np.asarray(e_pre[i] @ p[f"W_O{i}"],
                                dtype=np.float64))
             for i in range(N_EXPERTS)], dtype=np.float32)
        s_g = float((g_mix * d_g).sum())
        d_gl = g_mix * (d_g - s_g)                        # softmax Jacobian
        g["W_gate"] += np.outer(cache["x2"], d_gl)
        g["b_gate"] += d_gl
        dx2 = dx2 + p["W_gate"] @ d_gl
        for i in range(N_EXPERTS):
            de = np.float32(g_mix[i]) * np.asarray(dmoe, np.float32)
            dpre = de @ p[f"W_O{i}"].T
            g[f"W_O{i}"] += np.outer(e_pre[i], de)
            a_i = np.asarray(cache["a_e"][i], dtype=np.float32)
            s_i = np.asarray(cache["sigb_e"][i], dtype=np.float32)
            gel = _gelu(a_i)
            da = dpre * s_i * _gelu_grad(a_i)
            db = dpre * gel * s_i * (1.0 - s_i)
            g[f"W_E{i}"] += np.outer(cache["x2"], da)
            g[f"W_G{i}"] += np.outer(cache["x2"], db)
            dx2 = dx2 + p[f"W_E{i}"] @ da + p[f"W_G{i}"] @ db
        # ── residual trunk: LN3 → block 2 → LN2 → block 1 → attn ──
        du2, dG3, dB3 = _ln_back(dx2, cache["u2"], p["ln3_g"])
        g["ln3_g"] += dG3
        g["ln3_b"] += dB3
        du2r = apply_drop(du2, m2)
        g["W4"] += np.outer(cache["z2"], du2r)
        dz2 = du2r @ p["W4"].T
        a2, bs2 = cache["a2"], cache["bs2"]
        da2 = dz2 * bs2 * _gelu_grad(a2)
        db2 = dz2 * _gelu(a2) * bs2 * (1 - bs2)
        g["W3"] += np.outer(cache["x1"], da2)
        g["Wg3"] += np.outer(cache["x1"], db2)
        dx1 = du2 + da2 @ p["W3"].T + db2 @ p["Wg3"].T
        du1, dG2, dB2 = _ln_back(dx1, cache["u1"], p["ln2_g"])
        g["ln2_g"] += dG2
        g["ln2_b"] += dB2
        du1r = apply_drop(du1, m1)
        g["W2"] += np.outer(cache["z1"], du1r)
        dz1 = du1r @ p["W2"].T
        a1, bs1 = cache["a1"], cache["bs1"]
        da1 = dz1 * bs1 * _gelu_grad(a1)
        db1 = dz1 * _gelu(a1) * bs1 * (1 - bs1)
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
        dK = np.outer(ds, q[-1]) / np.sqrt(h)             # (T, h)
        g["Wq"] += np.outer(x0[-1], dq_last)
        g["Wk"] += x0.T @ dK
        g["Wv"] += x0.T @ dV
        return g

    def predict(self, seq: np.ndarray) -> dict[str, Any]:
        f = self.forward(seq, train=False)
        p_long = _sigmoid(f["dir"][0])
        p_short = _sigmoid(f["dir"][1])
        p_rung = _softmax(f["rung"])
        best = int(np.argmax(p_rung))
        gate_raw = f.get("gate")
        gate_arr = gate_raw if gate_raw is not None else np.zeros(N_EXPERTS)
        return {
            "p_tp_long": [round(float(x), 4) for x in p_long],
            "p_tp_short": [round(float(x), 4) for x in p_short],
            "p_rung": [round(float(x), 4) for x in p_rung],
            "rungs": list(RUNGS),
            "best_rung": RUNGS[best],
            "gate": [round(float(x), 4) for x in gate_arr],
            "horizon_frac": round(f["hor"], 4),
            "attributions": {
                FEATURE_NAMES[i]: round(float(f["attr"][i]), 5)
                for i in np.argsort(-np.abs(f["attr"]))[:8]
            },
            "version": NET_VERSION,
        }

    # ── persistence ────────────────────────────────────────────────
    def save(self, path: str | None = None) -> str:
        path = path or NET_FILE
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(
            path, _meta=np.array(json.dumps({
                "version": NET_VERSION, "rungs": list(RUNGS),
                "feat_dim": FEAT_DIM, "seq_len": SEQ_LEN,
                "hidden": HIDDEN, "features": list(FEATURE_NAMES)})),
            **self.p)
        return path

    @classmethod
    def load(cls, path: str | None = None) -> EdgeNet | None:
        path = path or NET_FILE
        if not os.path.exists(path):
            return None
        try:
            with np.load(path) as blob:
                net = cls()
                for key in list(net.p):
                    if key not in blob.files:
                        return None      # stale artifact (v1 → v2 architecture)
                    arr = np.asarray(blob[key], dtype=np.float32)
                    if arr.shape != net.p[key].shape:
                        return None      # shape mismatch = wrong architecture
                    net.p[key] = arr
                return net
        except Exception:
            return None


_NET_CACHE: dict[str, Any] = {"loaded": False, "net": None}


def load_net() -> EdgeNet | None:
    """Cached artifact loader — None when absent/broken (optional)."""
    if not _NET_CACHE["loaded"]:
        _NET_CACHE["loaded"] = True
        _NET_CACHE["net"] = EdgeNet.load()
    return _NET_CACHE["net"]


def net_available() -> bool:
    return load_net() is not None


def price_reading(closes: Any, volumes: Any = None, times: Any = None,
                  highs: Any = None, lows: Any = None) -> np.ndarray | None:
    """The 16 tape slots for the NEWEST bar — same transform the
    trainer uses, so live and pre-train speak one feature language."""
    try:
        c = np.asarray(closes, dtype=np.float64)
        n = len(c)
        if n < 80:
            return None
        v = (np.asarray(volumes, dtype=np.float64)
             if volumes is not None else np.ones(n))
        lr = np.concatenate([[0.0], np.diff(np.log(np.maximum(c, 1e-12)))])

        def rz(w: int) -> float:
            seg = lr[-w:]
            sd = float(seg.std())
            return float(seg.sum() / sd) if sd > 1e-12 else 0.0

        def rmean(a: np.ndarray, w: int) -> float:
            return float(a[-w:].mean())

        mom3z, mom12z, mom48z = rz(3), rz(12), rz(48)
        rev24z = 0.0
        m24, s24 = rmean(c, 24), float(c[-24:].std())
        if s24 > 1e-12:
            rev24z = (float(c[-1]) - m24) / s24
        # close-location value + smoothed — real candles when the
        # caller has them, close-to-close proxy otherwise (trainer
        # always feeds real candles, live passes the feed's H/L)
        rng1 = np.maximum(_hl_rng(closes), 1e-12)
        if (highs is not None and lows is not None
                and len(highs) == n and len(lows) == n):
            hh = np.asarray(highs, dtype=np.float64)
            ll = np.asarray(lows, dtype=np.float64)
        else:
            hh = c
            ll = c
        bar_rng = np.maximum(hh - ll, 1e-12)
        clv = float(np.clip((2.0 * c[-1] - hh[-1] - ll[-1])
                            / bar_rng[-1], -1.0, 1.0))
        clv12 = float(np.clip(np.mean(
            (2.0 * c[-12:] - hh[-12:] - ll[-12:]) / bar_rng[-12:]),
            -1.0, 1.0))
        hi24 = float(np.max(c[-24:]))
        lo24 = float(np.min(c[-24:]))
        span = max(hi24 - lo24, 1e-12)
        pos24 = (float(c[-1]) - lo24) / span - 0.5
        mv = max(rmean(v, 48), 1e-12)
        volp = float(v[-1]) / mv - 1.0
        accel = mom3z - rz(72 if n > 72 else 48)
        v6, v24 = float(np.std(lr[-6:])), float(np.std(lr[-24:]))
        vov = v6 / v24 if v24 > 1e-12 else 1.0
        atr_ratio = float(rng1[-14:].mean() / max(c[-1], 1e-12) * 100.0)
        range_pos = pos24 * 2.0
        hurst = _hurst(c)
        er = _reynolds(c)
        vpin = _vpin(closes, volumes)
        tape = 1.0 if er >= 0.20 else -1.0
        # v2 temporal summaries — EXACT same semantics as the trainer's
        # batch_slots (EMA step / price × w-bar return vol; the 4-vs-64
        # volatility ratio). Dimensionless, clipped identically.
        def _ema_slope(w: int) -> float:
            if n < w + 2:
                return 0.0
            alpha = 2.0 / (w + 1.0)
            acc = float(c[0])
            prev = acc
            for _i in range(1, n):
                prev = acc
                acc = alpha * float(c[_i]) + (1.0 - alpha) * acc
            sd_w = float(lr[-w:].std())
            den = float(c[-1]) * sd_w * float(w) ** 0.5
            if den <= 1e-12:
                return 0.0
            return float(np.clip((acc - prev) / den, -8.0, 8.0))

        slope4 = _ema_slope(4)
        slope12 = _ema_slope(12)
        slope32 = _ema_slope(32)
        slope64 = _ema_slope(64)
        sd4 = float(lr[-4:].std()) if n >= 4 else 0.0
        sd64 = float(lr[-64:].std()) if n >= 64 else 0.0
        if sd64 > 1e-12:
            volr4_64 = float(np.clip(sd4 / sd64, 0.0, 4.0))
        else:
            volr4_64 = 1.0
        out = np.array([
            np.clip(mom3z, -8, 8), np.clip(mom12z, -8, 8),
            np.clip(mom48z, -8, 8), np.clip(rev24z, -8, 8),
            clv, clv12, np.clip(pos24, -1, 1),
            np.clip(volp, -4, 4), np.clip(accel, -8, 8),
            np.clip(vov, 0, 4), np.clip(atr_ratio, 0, 10),
            np.clip(range_pos, -1, 1), float(np.clip(hurst, 0, 1)),
            float(np.clip(er, 0, 1)), float(np.clip(vpin, 0, 1)), tape,
            slope4, slope12, slope32, slope64, volr4_64,
        ], dtype=np.float32)
        return out
    except Exception:
        return None


def _hl_hi(closes: Any) -> np.ndarray:
    c = np.asarray(closes, dtype=np.float64)
    return c  # close-only fallback; highs==closes keeps clv in [-1,1]


def _hl_lo(closes: Any) -> np.ndarray:
    c = np.asarray(closes, dtype=np.float64)
    return c


def _hl_rng(closes: Any) -> np.ndarray:
    c = np.asarray(closes, dtype=np.float64)
    return np.maximum(np.abs(np.diff(np.concatenate([[c[0]], c]))), 1e-12)


def _hurst(c: np.ndarray) -> float:
    """Rescaled-range (R/S) Hurst exponent on log-returns (0..1).

    For a random walk, R/S scales as w**0.5 (H ~ 0.5). Earlier code ran
    (max-min)/std directly on raw price levels, where both scale as sqrt(w)
    so the ratio stayed flat and H collapsed toward 0.0.
    """
    try:
        s = np.asarray(c[-257:], dtype=np.float64)
        s = s[np.isfinite(s) & (s > 0)]
        if len(s) < 33:
            return 0.5
        lr = np.diff(np.log(s))
        n = len(lr)
        labels: list[float] = []
        vals: list[float] = []
        for w in (8, 16, 32, 64, 128):
            if n < 2 * w:
                continue
            acc: list[float] = []
            for i in range(0, n - w + 1, w):
                seg = lr[i:i + w]
                sd = float(seg.std(ddof=1)) if w > 1 else float(seg.std())
                if sd <= 1e-12:
                    continue
                dev = np.cumsum(seg - seg.mean())
                r = float(dev.max() - dev.min())
                if r > 0:
                    acc.append(np.log(r / sd))
            if acc:
                labels.append(float(w))
                vals.append(float(np.mean(acc)))
        if len(vals) < 2:
            return 0.5
        slope = float(np.polyfit(np.log(np.asarray(labels)),
                                 np.asarray(vals), 1)[0])
        return float(np.clip(slope, 0.0, 1.0))
    except Exception:
        return 0.5


def _reynolds(c: np.ndarray) -> float:
    """Efficiency ratio over the last 30 bars (0 turbulent .. 1 laminar)."""
    try:
        s = c[-31:]
        if len(s) < 31:
            return 0.0
        net = abs(float(s[-1] - s[0]))
        path = float(np.sum(np.abs(np.diff(s))))
        return float(np.clip(net / path, 0.0, 1.0)) if path > 0 else 0.0
    except Exception:
        return 0.0


def _vpin(closes: Any, volumes: Any) -> float:
    """Simplified volume-imbalance VPIN over the last 60 bars (0..1); flat bars split 50/50."""
    try:
        c = np.asarray(closes, dtype=np.float64)
        v = (np.asarray(volumes, dtype=np.float64)
             if volumes is not None else np.ones(len(c)))
        n = min(60, len(c) - 1)
        if n < 10:
            return 0.5
        diffs = np.diff(c[-(n + 1):])
        vv = v[-n:]
        buy = float(vv[diffs > 0].sum()) + 0.5 * float(vv[diffs == 0].sum())
        sell = float(vv[diffs < 0].sum()) + 0.5 * float(vv[diffs == 0].sum())
        tot = buy + sell
        return float(abs(buy - sell) / tot) if tot > 0 else 0.5
    except Exception:
        return 0.5


def make_reading(price16: np.ndarray | None,
                 engine8: Any = None) -> np.ndarray:
    """Assemble one 24-dim reading: 16 tape slots + 8 engine slots
    (missing engine readings are honest zeros — the online learner
    fills them in from settled trades, never from invented values)."""
    out = np.zeros(FEAT_DIM, dtype=np.float32)
    if price16 is not None:
        p = np.asarray(price16, dtype=np.float32).ravel()
        out[:min(len(p), len(PRICE_SLOTS))] = p[:len(PRICE_SLOTS)]
    if engine8 is not None:
        e = np.asarray(engine8, dtype=np.float32).ravel()
        out[len(PRICE_SLOTS):len(PRICE_SLOTS) + min(
            len(e), len(ENGINE_SLOTS))] = e[:len(ENGINE_SLOTS)]
    return out




def boot_reading(closes, volumes, times, highs=None,
                 lows=None) -> list:
    """The Part-2 boot fan-out reading: feed price16 + engine8 honest
    zeros (no analyse pass has run yet — 0.0 is the truth, never an
    invented value).  Returned as a one-element list so
    ``build_seq`` left-pads it to SEQ_LEN for on_settle(features=…).
    """
    p16 = price_reading(list(closes or []),
                        list(volumes or []) or None,
                        list(times or []) or None,
                        highs=list(highs or []) or None,
                        lows=list(lows or []) or None)
    return [make_reading(p16, [0.0] * 8)]

def build_seq(readings: Any) -> np.ndarray:
    """Deque/list of 24-dim readings → (T≤SEQ_LEN, 24) array, oldest
    first, left-padded with the earliest reading (temporal attention
    needs a sequence, not a single snapshot)."""
    rows = [np.asarray(r, dtype=np.float32).ravel()
            for r in (readings or []) if r is not None]
    rows = [r for r in rows if r.size == FEAT_DIM][-SEQ_LEN:]
    if not rows:
        return np.zeros((1, FEAT_DIM), dtype=np.float32)
    while len(rows) < SEQ_LEN:
        rows.insert(0, rows[0])
    return np.stack(rows, axis=0)
