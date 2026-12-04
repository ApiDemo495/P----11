"""Direction rules measured on real tape — all strictly causal.

Each rule returns a side in {-1,0,+1} for every bar index from information
that closed BEFORE the entry bar. Nine rules, one per evidence family the
board already publishes, so the per-cell selection is a comparison of
things the app can actually compute live:

    mom{L}      sign of the L-bar return (trend follow)
    fade{L}     -sign of the L-bar return (mean reversion)
    tape        Dow structure: higher-highs/lows vs lower-highs/lows
    zrev{L}     fade the L-bar z-score of price vs its own mean
    volbrk      volatility break-out: follow the last bar's direction only
                when its range is in the top quintile of the last 120 bars
    takers      taker buy-volume imbalance (aggressor side), 6-bar sum
    phys{L}     the shipped physics-block consensus (app/physics_blocks)
    drift       follow/fade the long-run drift (L = 720 bars = 30 days)
    chand       Chandelier breakout: follow a close beyond the 24-bar extreme

The selection is per (asset, timeframe) and walk-forward: the rule is picked
on the first 60 % of each cell's timeline and its win rate is reported on
the held-out 40 %. A rule that only wins in-sample is reported as such.
"""
from __future__ import annotations

import numpy as np

LOOKBACKS = (1, 2, 4, 6, 12, 24, 48, 72, 168, 720)
RULES = (
    tuple(f"mom{L}" for L in LOOKBACKS)
    + tuple(f"fade{L}" for L in LOOKBACKS)
    + ("tape", "zrev24", "zrev72", "volbrk", "takers", "takers24",
       "drift_follow", "drift_fade", "chand", "chand_fade")
)


def _roll_mean(x: np.ndarray, L: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if L <= 0:
        return out
    cs = np.cumsum(np.concatenate(([0.0], x)))
    idx = np.arange(len(x))
    ok = idx >= L
    out[ok] = (cs[idx[ok]] - cs[idx[ok] - L]) / L
    return out


def _roll_std(x: np.ndarray, L: int) -> np.ndarray:
    cs1 = np.cumsum(np.concatenate(([0.0], x)))
    cs2 = np.cumsum(np.concatenate(([0.0], x * x)))
    idx = np.arange(len(x))
    out = np.full(len(x), np.nan)
    ok = idx >= L
    m = (cs1[idx[ok]] - cs1[idx[ok] - L]) / L
    v = np.maximum((cs2[idx[ok]] - cs2[idx[ok] - L]) / L - m * m, 0.0)
    out[ok] = np.sqrt(v)
    return out


def build(d: dict) -> dict[str, np.ndarray]:
    """Every rule's side series. NaN/0 where a rule holds no view."""
    c = d["c"]
    n = len(c)
    logc = np.log(np.maximum(c, 1e-9))
    out: dict[str, np.ndarray] = {}
    for L in LOOKBACKS:
        r = np.full(n, np.nan)
        idx = np.arange(n)
        ok = idx >= L
        r[ok] = logc[idx[ok]] - logc[idx[ok] - L]
        s = np.where(np.isnan(r), 0, np.sign(r)).astype(np.int8)
        out[f"mom{L}"] = s
        out[f"fade{L}"] = (-s).astype(np.int8)
    out["drift_follow"] = out["mom720"]
    out["drift_fade"] = out["fade720"]

    # ── Dow structure on the last 6 bars ────────────────────────────────
    hi6 = np.full(n, np.nan)
    lo6 = np.full(n, np.nan)
    for k in range(6):
        sh = np.full(n, np.nan)
        sl = np.full(n, np.nan)
        sh[k:] = d["h"][: n - k] if k else d["h"]
        sl[k:] = d["l"][: n - k] if k else d["l"]
        hi6 = sh if k == 0 else np.fmax(hi6, sh)
        lo6 = sl if k == 0 else np.fmin(lo6, sl)
    prev_hi = np.full(n, np.nan)
    prev_lo = np.full(n, np.nan)
    prev_hi[6:] = hi6[:-6]
    prev_lo[6:] = lo6[:-6]
    up = (hi6 > prev_hi) & (lo6 > prev_lo)
    dn = (hi6 < prev_hi) & (lo6 < prev_lo)
    out["tape"] = np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)

    # ── z-score reversion ───────────────────────────────────────────────
    for L in (24, 72):
        m = _roll_mean(c, L)
        s = _roll_std(c, L)
        z = np.where((s > 0) & np.isfinite(s), (c - m) / np.maximum(s, 1e-12), np.nan)
        out[f"zrev{L}"] = np.where(np.abs(z) >= 1.0, -np.sign(z), 0).astype(np.int8)
        out[f"zrev{L}"][~np.isfinite(z)] = 0

    # ── volatility break-out: follow a top-quintile range bar ───────────
    rng = (d["h"] - d["l"]) / np.maximum(c, 1e-9)
    med = _roll_mean(rng, 120)
    q = np.full(n, np.nan)
    for i in range(120, n):
        q[i] = np.quantile(rng[i - 120:i], 0.8)
    big = (rng >= q) & np.isfinite(q)
    step = np.where(d["c"] > d["o"], 1, np.where(d["c"] < d["o"], -1, 0))
    out["volbrk"] = np.where(big, step, 0).astype(np.int8)

    # ── aggressor imbalance (taker buy share) ───────────────────────────
    tbv, v = d.get("tbv"), d.get("v")
    if tbv is not None and v is not None and np.isfinite(tbv).any():
        ratio = np.where(v > 0, tbv / np.maximum(v, 1e-12), 0.5)
        for L, name in ((6, "takers"), (24, "takers24")):
            m = _roll_mean(ratio, L)
            out[name] = np.where(np.abs(m - 0.5) > 0.02,
                                 np.sign(m - 0.5), 0).astype(np.int8)
    else:                                        # pragma: no cover
        out["takers"] = np.zeros(n, np.int8)
        out["takers24"] = np.zeros(n, np.int8)

    # ── Chandelier breakout: close beyond the 24-bar extreme ────────────
    hi24 = np.full(n, np.nan)
    lo24 = np.full(n, np.nan)
    for i in range(1, n):
        a, b = max(0, i - 24), i
        hi24[i] = d["h"][a:b].max()
        lo24[i] = d["l"][a:b].min()
    out["chand"] = np.where(c > hi24, 1, np.where(c < lo24, -1, 0)).astype(np.int8)
    out["chand_fade"] = (-out["chand"]).astype(np.int8)

    # ── physics-block consensus (the shipped app estimator) ─────────────
    try:
        from app import physics_blocks as PB
        ph = np.zeros(n, np.int8)
        for i in range(200, n):
            try:
                r = PB.vote(list(c[: i + 1]), list(d["h"][: i + 1]),
                            list(d["l"][: i + 1]), list(d["v"][: i + 1]), W=60)
                ph[i] = int(r.get("side") or 0)
            except Exception:
                ph[i] = 0
        out["phys"] = ph
    except Exception:                            # pragma: no cover
        out["phys"] = np.zeros(n, np.int8)
    return out
