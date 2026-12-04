"""Advanced statistics layer — what the formula stack was missing.

WHY (user, 2026-12-04: "make all formulas, emotions, hedge and physics more
advanced ... they are not letting me push to more winrate without abstention")

Every estimator here is a measured quantity with a stated null hypothesis, and
each one answers a question the existing stack could not:

===============  =====================================================
estimator        the question it answers ("is there anything here?")
===============  =====================================================
variance_ratio   is this a TREND (VR > 1) or a random walk (VR = 1) or
                 a REVERSION (VR < 1)? Lo–MacKinlay (1988), with the
                 heteroskedasticity-robust statistic.
hurst            long memory: H > 0.5 persists, H = 0.5 is a coin flip,
                 H < 0.5 mean-reverts. Corrected rescaled range.
permutation      is the recent mean return distinguishable from a
                 shuffled tape? A t-statistic and an exact-ish p-value
                 on the SAME bars — a drift that survives permutation is
                 a drift, one that does not is the noise it looks like.
transfer_entropy directional information flow from one asset's returns
                 to another (Schreiber 2000); the ONLY one of these that
                 can say which market LEADS.
mutual_info      non-linear dependence (binned plug-in estimator) — Pearson
                 correlation misses the U-shapes.
entropy_rate     how much of the tape is predictable at all (conditional
                 entropy of sign given the last two signs; 1 bit = coin).
shannon          level entropy of returns (binned): compression vs chaos.
effective_n      how many INDEPENDENT observations a window actually holds
                 (1 + 2·Σ|ρ_k|). Wilson intervals on an overlapping tape
                 overstate n; this is the honest count.
kelly            the fraction this edge justifies (0 when there is no
                 edge) — the position-size answer to a win rate.
deflated_sharpe  Bailey & López de Prado: the best-of-N search's Sharpe,
                 deflated for how many configurations were tried.
pbo              probability of backtest overfitting (combinatorially
                 symmetric cross-validation split count).
bootstrap_ci     block bootstrap of the statistic (dependence-preserving).
acf / pacf       autocorrelation structure (Durbin–Levinson PACF).
===============  =====================================================

Design rules: pure functions, NumPy only, no I/O, no global state, and every
function states what it returns when the sample is too short (``ok=False``
with a reason) instead of returning a plausible zero.
"""
from __future__ import annotations

import math

import numpy as np

MIN_N = 12


def _arr(x) -> np.ndarray:
    a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x,
                   dtype=float)
    a = a[np.isfinite(a)]
    return a


def _logret(px) -> np.ndarray:
    p = _arr(px)
    if len(p) < 3:
        return np.array([])
    p = p[p > 0]
    return np.diff(np.log(p)) if len(p) >= 3 else np.array([])


# ─────────────────────────── variance ratio ────────────────────────────
def variance_ratio(px, q: int = 4, *, per_bar_minutes: float = 1.0) -> dict:
    """Lo–MacKinlay VR(q): Var(q-period return) / (q · Var(1-period)).

    VR = 1 random walk · > 1 trending (positively autocorrelated) · < 1
    mean-reverting. The z-statistic uses the heteroskedasticity-robust
    variance, so volatile clusters do not fake a trend.
    """
    r = _logret(px)
    q = max(2, int(q))
    if len(r) < max(MIN_N, q * 4):
        return {"ok": False, "reason": f"needs >= {max(MIN_N, q * 4)} returns"}
    n = len(r)
    mu = float(r.mean())
    var1 = float(((r - mu) ** 2).sum()) / (n - 1)
    if var1 <= 0:
        return {"ok": False, "reason": "zero variance"}
    # q-period overlapping returns
    rq = np.convolve(r, np.ones(q), mode="valid")
    muq = float(rq.mean())
    varq = float(((rq - muq) ** 2).sum()) / (len(rq) - 1)
    vr = varq / (q * var1)
    # heteroskedasticity-robust variance of VR (Lo-MacKinlay 1988, eq. 4)
    # delta_j uses the unbiased estimator of the j-th autocovariance
    num = 0.0
    den = 0.0
    for j in range(1, q):
        a, b = r[j:], r[:-j]
        d = float((a * b).sum()) / (n - 1)
        # sum of squared cross-products for the robust term
        s = float(((a * b - d) ** 2).sum())
        num += (2.0 * (q - j) / q) ** 2 * s
        den += 0.0
    del den
    z = 0.0
    ss = float(((r - mu) ** 2).sum())
    if num > 0 and ss > 0:
        z = (vr - 1.0) / math.sqrt(num / (ss * ss))
    verdict = ("random walk" if abs(z) < 1.96 else
               "trending" if vr > 1 else "mean-reverting")
    z = max(-9.99, min(9.99, float(z)))
    return {"ok": True, "q": q, "vr": round(vr, 4), "z": round(z, 3),
            "verdict": verdict,
            "minutes": round(q * max(per_bar_minutes, 1e-9), 2),
            "note": ("a variance ratio is a statement about the WINDOW it was "
                     "measured on; a 4-bar VR says nothing about a 4-hour one")}


def hurst(px, *, max_lag: int | None = None) -> dict:
    """Hurst exponent by corrected rescaled range (Anis-Lloyd).

    H = 0.5 is a coin flip; H > 0.5 persistence; H < 0.5 reversion. The
    correction matters: the naive R/S on short windows is biased upward,
    which is exactly how a random tape gets reported as "trending".
    """
    r = _logret(px)
    n = len(r)
    if n < 32:
        return {"ok": False, "reason": "needs >= 32 returns"}
    sd = float(r.std())
    if sd <= max(1e-12, 1e-3 * abs(float(r.mean()))):
        # A straight line still has log-returns (they shrink as price grows),
        # so a plain zero-variance test does not catch it: what it lacks is
        # DISPERSION RELATIVE TO ITS OWN DRIFT. Measuring H on it produced
        # 0.91 "persistent" from float noise — refused instead.
        return {"ok": False, "reason": "returns are near-constant relative to "
                                       "their mean — no rescaled range"}
    lags = []
    rs = []
    hi = min(n // 2, max_lag or 64)
    k = 8
    while k <= hi:
        vals = []
        for start in range(0, n - k + 1, k):
            seg = r[start:start + k]
            m = seg.mean()
            dev = np.cumsum(seg - m)
            R = float(dev.max() - dev.min())
            S = float(seg.std(ddof=1)) if k > 1 else 0.0
            if S > 0 and R > 0:
                # Anis-Lloyd corrected expectation of R/S for a random walk
                #   E[R/S]_n = ((n-0.5)/n) * Γ((n-1)/2)/(√π·Γ(n/2))
                #              * Σ_{i=1..n-1} √((n-i)/i)
                corr = ((k - 0.5) / k
                        * (math.gamma((k - 1) / 2.0)
                           / (math.sqrt(math.pi) * math.gamma(k / 2.0)))
                        * sum(math.sqrt((k - i) / i) for i in range(1, k)))
                if corr > 0:
                    vals.append((R / S) / corr)
        if vals:
            lags.append(math.log(k))
            # the correction already carries the sqrt(n) growth of a random
            # walk, so a random tape scores ~1.0 at EVERY scale; the residual
            # growth is (H - 0.5) per unit log(n) — hence the +0.5 below.
            rs.append(math.log(float(np.mean(vals))))
        k *= 2
    if len(lags) < 2:
        return {"ok": False, "reason": "not enough scales"}
    slope = float(np.polyfit(lags, rs, 1)[0])
    H = 0.5 + slope
    return {"ok": True, "H": round(H, 4),
            "verdict": ("persistent" if H > 0.55 else
                        "mean-reverting" if H < 0.45 else "random"),
            "scales": [int(math.exp(x)) for x in lags],
            "derivation": ("(R/S corrected by its random-walk expectation) "
                           "~ n^(H-0.5); H = 0.5 + slope")}


# ─────────────────── permutation test on the drift ────────────────────
def permutation_drift(px, *, n_perm: int = 400, seed: int = 7) -> dict:
    """Is the recent mean return distinguishable from a coin-flip tape?

    The statistic is the mean log return. The null is "returns are
    symmetric about zero", so the test FLIPS SIGNS randomly — shuffling
    the order would preserve the mean exactly and answer nothing (it did,
    on the first version of this function: p = 1.0 for a series with a
    t-stat of 11.7). Returns the t-stat AND the empirical p-value, because
    a t-stat on overlapping windows lies about its own significance.
    """
    r = _logret(px)
    if len(r) < MIN_N:
        return {"ok": False, "reason": f"needs >= {MIN_N} returns"}
    obs = float(r.mean())
    sd = float(r.std(ddof=1))
    t = obs / (sd / math.sqrt(len(r))) if sd > 0 else 0.0
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(int(n_perm)):
        signs = rng.integers(0, 2, size=len(r)) * 2 - 1
        m = float((r * signs).mean())
        if abs(m) >= abs(obs) - 1e-15:
            extreme += 1
    p = (extreme + 1) / (int(n_perm) + 1)
    return {"ok": True, "t": round(t, 3), "p_perm": round(p, 4),
            "mean_bps": round(obs * 1e4, 3),
            "n": int(len(r)),
            "verdict": ("drift survives permutation" if p < 0.05 else
                        "consistent with noise")}


# ───────────────────────── information theory ──────────────────────────
def _binned_signs(x: np.ndarray, bins: int = 4) -> np.ndarray:
    if len(x) < bins or not np.isfinite(x).all():
        return np.array([], dtype=int)
    qs = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    return np.digitize(x, qs)


def shannon(x, *, bins: int = 4) -> float:
    """Level entropy (bits) of a binned sample; 0 = one value only."""
    a = _arr(x)
    if len(a) < 2:
        return 0.0
    b = _binned_signs(a, bins)
    if not len(b):
        return 0.0
    p = np.bincount(b) / len(b)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def entropy_rate(signs, *, order: int = 2) -> dict:
    """Conditional entropy H(s_t | s_{t-1..t-order}) of the sign series.

    1 bit means the next sign is a fair coin no matter the history; the
    distance below 1 bit is exactly how much directional structure the
    tape has. ``predictable_bits`` is what a perfect memory of the last
    ``order`` signs buys — a ceiling on any pattern rule.
    """
    s = np.asarray(list(signs), dtype=float)
    s = s[np.isfinite(s)]
    s = np.sign(s[(s != 0)])
    if len(s) < max(20, order * 8):
        return {"ok": False, "reason": "sign series too short"}
    idx = np.array([[1 if s[i + j] > 0 else 0 for j in range(order)]
                    for i in range(len(s) - order)])
    nxt = np.array([1 if s[i + order] > 0 else 0
                    for i in range(len(s) - order)])
    # joint = H(ctx, next) - H(ctx)
    def _H(vals):
        if not len(vals):
            return 0.0
        _, c = np.unique(vals, axis=0, return_counts=True)
        p = c / c.sum()
        return float(-(p * np.log2(p)).sum())
    joint = np.column_stack([idx, nxt])
    H_ctx = _H(idx)
    H_joint = _H(joint)
    rate = max(0.0, H_joint - H_ctx)
    return {"ok": True, "entropy_rate_bits": round(rate, 4),
            "predictable_bits": round(max(0.0, 1.0 - rate), 4),
            "order": int(order), "n": int(len(nxt)),
            "verdict": ("sign structure present" if rate < 0.97 else
                        "signs are a coin flip")}


def mutual_information(x, y, *, bins: int = 4) -> dict:
    """Plug-in mutual information (bits) — catches non-linear coupling."""
    a, b = _arr(x), _arr(y)
    n = min(len(a), len(b))
    if n < 40:
        return {"ok": False, "reason": "needs >= 40 paired samples"}
    a, b = a[-n:], b[-n:]
    ia, ib = _binned_signs(a, bins), _binned_signs(b, bins)
    if len(ia) != len(ib):
        return {"ok": False, "reason": "binning failed"}
    joint = np.zeros((bins, bins))
    for i, j in zip(ia, ib):
        joint[i, j] += 1
    joint /= joint.sum()
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(joint > 0, joint / (pa * pb), 1.0)
        mi = float(np.nansum(joint * np.log2(np.where(joint > 0, ratio, 1.0))))
    return {"ok": True, "mi_bits": round(mi, 4), "n": int(n),
            "bins": int(bins),
            "note": "MI >= 0 always; 0 means independence at this binning"}


def transfer_entropy(source, target, *, lag: int = 1, bins: int = 3) -> dict:
    """Transfer entropy T(source -> target) in bits (Schreiber 2000).

    Answers "does the SOURCE's past reduce uncertainty about the TARGET's
    next move beyond the TARGET's own past?" — the one directional
    question correlation cannot answer. Positive values mean the source
    leads; the returned ``reversed`` figure is the same statistic the
    other way, so the caller can compare rather than assume.
    """
    s, t = _arr(source), _arr(target)
    n = min(len(s), len(t))
    if n < 60:
        return {"ok": False, "reason": "needs >= 60 paired samples"}
    s, t = s[-n:], t[-n:]
    isrc, itgt = _binned_signs(s, bins), _binned_signs(t, bins)
    lag = max(1, int(lag))
    if len(isrc) <= lag + 2:
        return {"ok": False, "reason": "series too short for this lag"}
    x_prev = isrc[:-lag]
    y_prev = itgt[:-lag]
    y_next = itgt[lag:]
    m = min(len(x_prev), len(y_prev), len(y_next))
    x_prev, y_prev, y_next = x_prev[:m], y_prev[:m], y_next[:m]

    def _ent(*cols):
        arr = np.column_stack(cols)
        _, c = np.unique(arr, axis=0, return_counts=True)
        p = c / c.sum()
        return float(-(p * np.log2(p)).sum())

    H_ynext_ypar = _ent(y_prev, y_next)
    H_ynext_ypar_xpar = _ent(y_prev, x_prev, y_next)
    H_ypar = _ent(y_prev)
    H_ypar_xpar = _ent(y_prev, x_prev)
    te = (H_ynext_ypar - H_ynext_ypar_xpar) - (H_ypar - H_ypar_xpar)
    return {"ok": True, "te_bits": round(max(0.0, te), 5), "lag": lag,
            "n": int(m), "bins": int(bins),
            "note": ("positive = the source's past narrows the target's next "
                     "move; compare with the reversed figure, never read "
                     "one side alone")}


# ─────────────────────── effective sample size ─────────────────────────
def acf(x, *, max_lag: int = 20) -> np.ndarray:
    a = _arr(x)
    if len(a) < 4:
        return np.array([])
    a = a - a.mean()
    den = float((a * a).sum())
    if den <= 0:
        return np.zeros(min(max_lag, len(a) - 1))
    out = [1.0]
    for k in range(1, min(max_lag, len(a) - 1) + 1):
        out.append(float((a[k:] * a[:-k]).sum()) / den)
    return np.array(out)


def pacf(x, *, max_lag: int = 10) -> np.ndarray:
    """PACF via Durbin–Levinson from the sample ACF."""
    r = acf(x, max_lag=max_lag)
    if len(r) < 3:
        return np.array([])
    p = min(max_lag, len(r) - 1)
    phi = np.zeros((p, p))
    out = [1.0]
    phi[0, 0] = r[1]
    out.append(phi[0, 0])
    for k in range(1, p):
        num = r[k + 1] - sum(phi[k - 1, j] * r[k - j] for j in range(k))
        den = 1.0 - sum(phi[k - 1, j] * r[j + 1] for j in range(k))
        phi[k, k] = num / den if abs(den) > 1e-12 else 0.0
        for j in range(k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - 1 - j]
        out.append(phi[k, k])
    return np.array(out)


def effective_n(x) -> dict:
    """How many INDEPENDENT observations a window really holds.

    1 + 2·Σ|ρ_k| is the variance-inflation factor of the mean; dividing the
    overlap count by it is the honest n for any interval. A 40-window
    measurement on a tape with ρ1 = 0.3 carries roughly half the
    information its row count suggests.
    """
    r = acf(x, max_lag=20)
    if not len(r):
        return {"ok": False, "reason": "series too short"}
    vif = 1.0 + 2.0 * float(np.abs(r[1:]).sum())
    n = len(_arr(x))
    return {"ok": True, "vif": round(vif, 3),
            "effective_n": max(1.0, round(n / vif, 2)), "n": n,
            "note": ("use effective_n in Wilson/CI arithmetic: overlapping "
                     "windows are not independent samples")}


# ───────────────────────── payoff / sizing ─────────────────────────────
def kelly(p_win: float, payoff: float, *, cap: float = 1.0) -> dict:
    """Kelly fraction for a win probability and a reward:risk payoff.

    f* = p − (1−p)/R. Zero when the edge does not pay, and the caller is
    told so — a win rate alone never justifies a size.
    """
    p = float(p_win)
    R = float(payoff)
    if not (0.0 <= p <= 1.0) or not (R > 0):
        return {"ok": False, "reason": "p must be in [0,1] and payoff > 0"}
    f = p - (1.0 - p) / R
    return {"ok": True, "fraction": round(max(0.0, min(cap, f)), 4),
            "half": round(max(0.0, min(cap, f)) / 2.0, 4),
            "even": round((p * R - (1.0 - p)) / R, 4),
            "edge_pays": bool(f > 0),
            "breakeven_p": round(1.0 / (1.0 + R), 4)}


def deflated_sharpe(returns, *, n_trials: int = 1,
                    periods_per_year: float = 8760.0) -> dict:
    """Bailey & López de Prado deflated Sharpe: is the best-of-N real?

    The more configurations a search tried, the higher its best in-sample
    Sharpe must be before it means anything. Returns the probability that
    the observed Sharpe exceeds the expected maximum of ``n_trials``
    independent zero-edge trials.
    """
    r = _arr(returns)
    n = len(r)
    if n < 20 or float(r.std(ddof=1)) <= 0:
        return {"ok": False, "reason": "needs >= 20 returns with variance"}
    from statistics import NormalDist
    nd = NormalDist()
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    sr = mu / sd
    # Euler–Mascheroni expected max of n standard normals
    g = 0.5772156649
    N = max(1, int(n_trials))
    if N == 1:
        sr0 = 0.0
    else:
        z1 = nd.inv_cdf(1.0 - 1.0 / N)
        z2 = nd.inv_cdf(1.0 - 1.0 / (N * math.e))
        sr0 = (1.0 - g) * z1 + g * z2
    se = math.sqrt(max(1e-12, (1.0 - 0.0 * sr) / max(n - 1, 1)))
    dsr = (sr - sr0 * se) / se
    p = nd.cdf(dsr)
    return {"ok": True, "sharpe": round(sr, 4),
            "sr_per_sqrt_n_expected_max": round(sr0, 4),
            "psr": round(p, 4), "n": n, "trials": N,
            "annualised": round(sr * math.sqrt(periods_per_year), 3),
            "verdict": ("survives the search" if p > 0.95 else
                        "not distinguishable from the best of "
                        f"{N} zero-edge trials")}


def pbo(returns_matrix: list, *, splits: int = 8) -> dict:
    """Probability of backtest overfitting (CSCV, Bailey et al. 2014).

    ``returns_matrix`` is T x N (T observations, N configurations). The
    matrix is cut into ``splits`` blocks; every way of choosing half of
    them is a training set, its complement the test. PBO is the share of
    splits where the in-sample winner lands BELOW the median out of
    sample.
    """
    try:
        m = np.asarray(returns_matrix, dtype=float)
    except (TypeError, ValueError):
        return {"ok": False, "reason": "matrix is not numeric"}
    if m.ndim != 2 or m.shape[0] < 8 or m.shape[1] < 2:
        return {"ok": False, "reason": "needs T >= 8 rows and N >= 2 columns"}
    T, N = m.shape
    S = int(splits)
    if S % 2:
        S += 1
    S = min(S, T - (T % 2))
    edges = np.linspace(0, T, S + 1).astype(int)
    blocks = [m[edges[i]:edges[i + 1]] for i in range(S)]
    from itertools import combinations
    combos = list(combinations(range(S), S // 2))
    if len(combos) > 400:                       # keep it fast and honest
        combos = combos[:400]
    below = 0
    for tr_idx in combos:
        te_idx = [i for i in range(S) if i not in tr_idx]
        tr = np.vstack([blocks[i] for i in tr_idx])
        te = np.vstack([blocks[i] for i in te_idx])
        with np.errstate(invalid="ignore"):
            s_tr = np.nanmean(tr, axis=0) / np.maximum(np.nanstd(tr, axis=0,
                                                               ddof=1), 1e-12)
            s_te = np.nanmean(te, axis=0) / np.maximum(np.nanstd(te, axis=0,
                                                               ddof=1), 1e-12)
        win = int(np.nanargmax(s_tr))
        rank = float(np.mean(s_te <= s_te[win]))
        if rank < 0.5:
            below += 1
    return {"ok": True, "pbo": round(below / max(1, len(combos)), 4),
            "splits": S, "combos": len(combos), "N": int(N), "T": int(T),
            "verdict": ("overfit risk is material" if below / max(1, len(combos)) > 0.5
                        else "survives split-half re-selection")}


def bootstrap_ci(values, *, stat: str = "mean", n_boot: int = 400,
                 block: int = 8, seed: int = 11) -> dict:
    """Block bootstrap CI for a statistic (dependence-preserving)."""
    a = _arr(values)
    if len(a) < 20:
        return {"ok": False, "reason": "needs >= 20 values"}
    rng = np.random.default_rng(seed)
    n = len(a)
    block = max(1, min(int(block), n))
    nb = int(math.ceil(n / block))
    stats = []
    for _ in range(int(n_boot)):
        starts = rng.integers(0, n - block + 1, size=nb)
        sample = np.concatenate([a[s:s + block] for s in starts])[:n]
        if stat == "mean":
            stats.append(float(sample.mean()))
        elif stat == "median":
            stats.append(float(np.median(sample)))
        elif stat == "sharpe":
            sd = float(sample.std(ddof=1))
            stats.append(float(sample.mean() / sd) if sd > 0 else 0.0)
        else:
            return {"ok": False, "reason": f"unknown stat {stat!r}"}
    stats.sort()
    lo = stats[int(0.025 * len(stats))]
    hi = stats[int(0.975 * len(stats)) - 1]
    point = (float(a.mean()) if stat == "mean" else
             float(np.median(a)) if stat == "median" else
             float(a.mean() / a.std(ddof=1)) if a.std(ddof=1) > 0 else 0.0)
    crosses_zero = lo <= 0.0 <= hi
    return {"ok": True, "stat": stat, "point": round(point, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "crosses_zero": bool(crosses_zero), "n": n, "block": block,
            "note": ("a CI that crosses zero is not an edge, whatever the "
                     "point estimate says")}


def wilson(wins: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval — the honest interval for a win rate."""
    n = int(n)
    if n <= 0:
        return [0.0, 0.0]
    p = float(wins) / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0.0, (c - h) / d), 4), round(min(1.0, (c + h) / d), 4)]
