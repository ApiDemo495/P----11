"""Advanced mathematics layer (user-approved 2026-11-09, items 3-7,
9, 11-16, 20-21 of the research questionnaire).

Every module here was individually approved by the user after a
plain-language explanation. Design rules honoured throughout:

  * NOTHING is removed or silenced — every existing voter keeps its
    vote; these modules ADD votes / soft multipliers on top.
  * Soft gates only SCALE confidence/size in [0.45, 1.0]; they can
    never veto a side and never create one.
  * Causal only: every function reads bars up to 'now' — no future
    bar, no centred windows, no laggy symmetric smoothers.
  * Thin data => small weight, printed reason — never a fake number.

Modules (approval order):
  bocpd      Bayesian online changepoint (run-length posterior) —
             upgrades the _learners display clock into a voter:
             trend of the CURRENT regime segment; soft gate.
  fracdiff   fractional differentiation (1-B)^d feed + its voter.
  entropy    permutation entropy + Lempel-Ziv of signs + sign
             Markov voter; predictability soft gate.
  ou_hurst   Ornstein-Uhlenbeck half-life + DFA Hurst regime;
             fade/trend voter by regime; soft gate in the dead zone.
  kalman     level+velocity state-space filter; velocity voter.
  jumps      bipower variation / Lee-Mykland jump split; the
             post-jump retrace voter.
  pairs_ou   cointegration spread vs BTC with OU half-life voter.
  wavelet    MODWT (Haar, a-trous) scale votes.
  har_rv     HAR realised-vol forecast (30m / 4h / 24h intraday
             horizons, user-specified) — sizing layer, no direction.
  evt        POT/GPD tail quantiles — sizing dampener + honest
             catastrophic-stop scale, never a direction voter.
  rmt        random-matrix market mode (Marchenko-Pastur) — risk
             readout + capped residual voter (N=4 => modest).
  rqa        recurrence determinism — CONFIDENCE MULTIPLIER ONLY
             (user directive), never a signed vote.
  signature  truncated path signature (levels 1-2) — STRICT floor
             weight until >=500 walk-forward graded samples prove
             it (user directive); grading lives in the engine.
  conformal  adaptive conformal band state (ACI) — the engine owns
             the per-(asset,TF) state; helpers here update/read it.

`advanced_block()` is the single entry point the engine calls.
"""
from __future__ import annotations

import math

EPS = 1e-12


def _sign(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def _rets(P: list[float]) -> list[float]:
    return [(P[i] - P[i - 1]) / P[i - 1]
            for i in range(1, len(P)) if P[i - 1]]


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def _tanh(x: float) -> float:
    return math.tanh(max(-8.0, min(8.0, x)))


# ---------------------------------------------------------------- fracdiff
def fracdiff_weights(d: float, n: int, thresh: float = 1e-4) -> list[float]:
    w = [1.0]
    for k in range(1, min(n, 64)):       # fixed-width window (de Prado)
        wk = -w[-1] * (d - k + 1) / k
        if abs(wk) < thresh:
            break
        w.append(wk)
    return w


def fracdiff_series(P: list[float], d: float = 0.4) -> list[float]:
    """Stationary-with-memory transform of log price."""
    if len(P) < 30:
        return []
    lp = [math.log(p) if p > 0 else 0.0 for p in P]
    w = fracdiff_weights(d, len(lp))
    out = []
    for i in range(len(w) - 1, len(lp)):
        out.append(sum(w[k] * lp[i - k] for k in range(len(w))))
    return out


#: p11_fast_core (Part 2): compiled frac-diff when a native backend is
#: loaded; None keeps the original list implementation. Parity <1e-6 is
#: pinned by tests/test_fast_core_parity.py.
_FC = None


def _fracdiff_series_fast(P: list[float]) -> list[float]:
    """fracdiff_series via p11_fast_core (ctypes/pyo3), original as
    fallback — same de Prado weights, threshold and log-price math."""
    global _FC
    import os as _os
    if _os.environ.get("P11_FRACDIFF") == "0":
        return fracdiff_series(P)   # A/B knob: original python path
    if _FC is None:
        try:
            import p11_fast_core as _fc_mod
            _FC = _fc_mod if _fc_mod.BACKEND != "numpy" else False
        except Exception:
            _FC = False
    if not _FC:
        return fracdiff_series(P)
    try:
        import numpy as _np
        arr = _np.asarray(P, dtype=_np.float64)
        out = _FC.compute_physics_batch(
            arr[None, :], prices=arr[None, :],
            tf_minutes=_np.ones(1), sigma=_np.zeros(1))
        return out["fracdiff"][0].tolist()
    except Exception:
        return fracdiff_series(P)


def fracdiff_vote(P: list[float], horizon: int = 22) -> dict:
    fd = _fracdiff_series_fast(P)
    if len(fd) < 20:
        return {"vote": 0.0, "why": "thin"}
    # slope window matched to the forecast horizon (22 bars is the
    # neutral point; longer horizons read the slower drift)
    L = max(8, min(60, int(horizon)))
    seg = fd[-L:]
    slope = (seg[-1] - seg[0]) / (len(seg) - 1)
    sd = _std([seg[i] - seg[i - 1] for i in range(1, len(seg))]) or EPS
    return {"vote": round(_tanh(slope / sd * 2.0 * (L / 22.0) ** 0.5), 4),
            "d": 0.4, "n": len(fd), "win": L}


# ---------------------------------------------------------------- kalman
def kalman_vote(P: list[float], horizon: int = 1) -> dict:
    """Level+velocity Kalman filter; gain adapts via innovation
    variance ratio (q/r estimated online from the tape itself).
    The vote is the HORIZON-scaled drift SNR: expected drift over
    the forecast horizon (vel*h) vs its noise (sd*sqrt(h)) — so a
    22-minute and a 247-minute question get different answers from
    the same filter state."""
    if len(P) < 12:
        return {"vote": 0.0, "why": "thin"}
    lp = [math.log(p) if p > 0 else 0.0 for p in P[-(min(len(P), 300)):]]
    lvl, vel = lp[0], 0.0
    p11, p12, p22 = 1e-4, 0.0, 1e-4
    r = max(1e-10, _std([lp[i] - lp[i - 1] for i in range(1, len(lp))]) ** 2)
    q = r * 0.02
    innov_sd = 0.0
    vels: list[float] = []
    for x in lp[1:]:
        # predict
        lvl_p, vel_p = lvl + vel, vel
        p11p = p11 + 2 * p12 + p22 + q
        p12p = p12 + p22
        p22p = p22 + q * 0.1
        innov = x - lvl_p
        s = p11p + r
        k1, k2 = p11p / s, p12p / s
        lvl, vel = lvl_p + k1 * innov, vel_p + k2 * innov
        p11, p12, p22 = (1 - k1) * p11p, (1 - k1) * p12p, p22p - k2 * p12p
        innov_sd = 0.95 * innov_sd + 0.05 * abs(innov)
        vels.append(vel)
    sd = (innov_sd or EPS)
    h = max(1, int(horizon))
    # STAGE-2.1 ACCELERATION: constant-velocity extrapolation misses a
    # turning tape. Fit the velocity path's own slope (accel) over its
    # tail and carry the second-order term through the horizon:
    #   drift(h) = vel·h + ½·accel·h²
    # The slope is weighted by its own R² (how much of the velocity
    # variance is a clean linear trend): on chop the fit is noise and
    # acc self-mutes to ~0 — the test pins on trend/chop hold — while
    # a genuine turn (vel swinging steadily) keeps its full term.
    acc = 0.0
    if len(vels) >= 10:
        L = min(len(vels), max(10, len(vels) // 3))
        seg_v = vels[-L:]
        t_mean = (L - 1) / 2.0
        v_mean = sum(seg_v) / L
        cov_tv = sum((i - t_mean) * (v - v_mean)
                     for i, v in enumerate(seg_v)) / L
        var_t = sum((i - t_mean) ** 2 for i in range(L)) / L
        var_v = sum((v - v_mean) ** 2 for v in seg_v) / L
        if var_t > 1e-12 and var_v > 1e-18:
            slope = cov_tv / var_t
            r_sq = (cov_tv * cov_tv) / (var_t * var_v)   # fit quality
            acc = slope * min(1.0, r_sq * 2.0)
    acc_term = 0.5 * acc * h * h
    # final safety: the second-order term may never exceed the
    # filter's own innovation noise at this horizon
    bound = 0.75 * sd * (h ** 0.5)
    acc_term = max(-bound, min(bound, acc_term))
    drift = vel * h + acc_term
    snr = drift / (sd * (h ** 0.5) + EPS)
    return {"vote": round(_tanh(snr * 1.5), 4),
            "vel_bps_bar": round(vel * 1e4, 3), "horizon": h}


# ---------------------------------------------------------------- bocpd
def bocpd_vote(P: list[float], hazard: float = 1.0 / 60.0) -> dict:
    """Bayesian online changepoint detection (Adams & MacKay 2007)
    with the conjugate Normal-Inverse-Gamma posterior — unknown
    mean AND variance per segment, Student-t predictive. The vote
    is the posterior-weighted segment drift; the soft gate tightens
    when the changepoint probability (run length ~ 0) is high."""
    r = _rets(P[-170:])
    if len(r) < 25:
        return {"vote": 0.0, "gate": 1.0, "why": "thin"}
    MAXRL = 120
    # NIG prior: mu0=0, kappa0=1, alpha0=2, beta0 from global var
    var0 = (_std(r) ** 2) or 1e-8
    # per-run-length posterior params (lists, index = run length)
    mu = [0.0]; kap = [1.0]; alp = [2.0]; bet = [var0]
    post = [1.0]
    p_cp = 0.0
    exp_drift = 0.0
    for x in r:
        # Student-t predictive for each run length
        new_post = [0.0] * (min(len(post) + 1, MAXRL))
        nmu = [0.0] * len(new_post); nkap = [1.0] * len(new_post)
        nalp = [2.0] * len(new_post); nbet = [var0] * len(new_post)
        # changepoint: all mass -> run length 0, weighted by the
        # PRIOR predictive density of x (NIG prior: mu0=0, kap0=1,
        # alp0=2, bet0=var0) — omitting this factor (bare hazard
        # mass) massively overstates the break probability
        _nu0 = 4.0
        _sc0 = var0 * 2.0 / 2.0          # bet0(kap0+1)/(alp0 kap0)
        _z0 = (x - 0.0) ** 2 / (_nu0 * _sc0)
        _lp0 = (math.lgamma((_nu0 + 1) / 2) - math.lgamma(_nu0 / 2)
                - 0.5 * math.log(_nu0 * math.pi * _sc0)
                - (_nu0 + 1) / 2 * math.log1p(_z0))
        new_post[0] = sum(post) * hazard * math.exp(max(-30.0, _lp0))
        # run-length-0 segment has SEEN x: kap 1->2, alp 2->2.5,
        # bet += kap0 (x-mu0)^2 / (2 (kap0+1)) = x^2 / 4
        nmu[0], nkap[0], nalp[0] = x, 2.0, 2.5
        nbet[0] = var0 + (x * x) / 4.0
        growth_total = 0.0
        for rl in range(len(post)):
            if post[rl] <= 0:
                continue
            nu = 2 * alp[rl]
            scale2 = bet[rl] * (kap[rl] + 1) / (alp[rl] * kap[rl])
            # Student-t log pdf
            z = (x - mu[rl]) ** 2 / (nu * scale2)
            logp = (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)
                    - 0.5 * math.log(nu * math.pi * scale2)
                    - (nu + 1) / 2 * math.log1p(z))
            w = post[rl] * (1 - hazard) * math.exp(max(-30.0, logp))
            nrl = rl + 1
            if nrl >= MAXRL:
                nrl = MAXRL - 1
            new_post[nrl] += w
            growth_total += w
            # NIG update with this observation
            k_old = kap[rl]
            nkap[nrl] = k_old + 1
            nmu[nrl] = (k_old * mu[rl] + x) / (k_old + 1)
            nalp[nrl] = alp[rl] + 0.5
            nbet[nrl] = bet[rl] + (k_old * (x - mu[rl]) ** 2) / (2 * (k_old + 1))
        tot = sum(new_post) or EPS
        post = [v / tot for v in new_post]
        mu, kap, alp, bet = nmu, nkap, nalp, nbet
        p_cp = post[0] if post else 0.0
        exp_drift = sum(post[rl] * mu[rl] for rl in range(len(post)))
    sd = _std(r) or EPS
    vote = _tanh(exp_drift / (sd + EPS) * 8.0)
    gate = 1.0 - 0.5 * min(1.0, p_cp * 4.0)
    best_rl = max(range(len(post)), key=lambda k: post[k])
    return {"vote": round(vote, 4), "gate": round(gate, 3),
            "run_len": int(best_rl), "p_break": round(float(p_cp), 4)}


# ---------------------------------------------------------------- entropy
def _perm_entropy(r: list[float], m: int = 3) -> float:
    if len(r) < m + 5:
        return 1.0
    from itertools import permutations
    idx = {p: i for i, p in enumerate(permutations(range(m)))}
    counts = [0] * len(idx)
    for i in range(len(r) - m + 1):
        w = r[i:i + m]
        order = tuple(sorted(range(m), key=lambda j: w[j]))
        counts[idx[order]] += 1
    tot = sum(counts) or 1
    H = -sum((c / tot) * math.log(c / tot) for c in counts if c)
    return H / math.log(len(idx))


def _lz_complexity(signs: list[int]) -> float:
    s = "".join("1" if x > 0 else "0" for x in signs if x)
    n = len(s)
    if n < 10:
        return 1.0
    seen = set()
    i, c = 0, 0
    while i < n:
        j = i + 1
        while j <= n and s[i:j] in seen:
            j += 1
        seen.add(s[i:j] if j <= n else s[i:])
        c += 1
        i = j if j <= n else n
    return c * math.log2(n) / n if n else 1.0    # ~1 = incompressible


def entropy_block(P: list[float], horizon: int = 22) -> dict:
    """Predictability meter + sign-Markov voter. The voter: order-2
    Markov chain over return signs estimated inside the window —
    P(next = majority continuation) mapped to a vote. Entropy/LZ
    scale the SOFT GATE, never the side."""
    # horizon-step returns: tf1 reads 1-bar signs, tf4 reads ~11-bar
    # signs — the Markov question is asked at the TF's own clock
    step = max(1, int(round(horizon / 22.0))) if horizon else 1
    lp = [math.log(v) if v > 0 else 0.0 for v in P[-140 * step:]]
    r = [lp[i] - lp[i - step] for i in range(step, len(lp))]
    if len(r) < 40:
        return {"vote": 0.0, "gate": 1.0, "why": "thin"}
    signs = [_sign(x) for x in r]
    H = _perm_entropy(r)
    lz = _lz_complexity(signs)
    predictability = max(0.0, min(1.0, 1.0 - (H * 0.6 + lz * 0.4)))
    # order-2 sign Markov
    trans: dict[tuple, list[int]] = {}
    for i in range(2, len(signs)):
        trans.setdefault((signs[i - 2], signs[i - 1]), []).append(signs[i])
    hist = trans.get((signs[-2], signs[-1]), [])
    vote = 0.0
    if len(hist) >= 4:
        vote = _tanh((sum(hist) / len(hist)) * 1.6) * (0.35 + 0.65 * predictability)
    gate = 0.55 + 0.45 * predictability
    return {"vote": round(vote, 4), "gate": round(gate, 3),
            "perm_entropy": round(H, 3), "lz": round(lz, 3),
            "predictability": round(predictability, 3)}


# ---------------------------------------------------------------- ou/hurst
def _dfa_hurst(r: list[float]) -> float:
    n = len(r)
    if n < 64:
        return 0.5
    y = []
    m = sum(r) / n
    acc = 0.0
    for x in r:
        acc += x - m
        y.append(acc)
    scales = [s for s in (8, 16, 32, 64) if s <= n // 2]
    if len(scales) < 2:
        return 0.5
    Fs = []
    for s in scales:
        vals = []
        for st in range(0, n - s + 1, s):
            seg = y[st:st + s]
            # linear detrend
            xs = list(range(s))
            mx = (s - 1) / 2.0
            my = sum(seg) / s
            den = sum((x - mx) ** 2 for x in xs) or EPS
            slope = sum((xs[i] - mx) * (seg[i] - my) for i in range(s)) / den
            inter = my - slope * mx
            vals.append((sum((seg[i] - (slope * xs[i] + inter)) ** 2
                             for i in range(s)) / s) ** 0.5)
        Fs.append(sum(vals) / len(vals) if vals else EPS)
    # H = slope of log F vs log scale
    lx = [math.log(s) for s in scales]
    ly = [math.log(max(f, EPS)) for f in Fs]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    den = sum((x - mx) ** 2 for x in lx) or EPS
    H = sum((lx[i] - mx) * (ly[i] - my) for i in range(len(lx))) / den
    return max(0.05, min(0.95, H))


def ou_hurst_block(P: list[float], W: int) -> dict:
    r = _rets(P)
    if len(r) < 70:
        return {"vote": 0.0, "gate": 1.0, "why": "thin"}
    lp = [math.log(p) if p > 0 else 0.0 for p in P[-(min(len(P), 260)):]]
    # OU fit on the DEVIATION of log price from its window mean —
    # the stationary object. (AR(1) on raw log price pins b ~ 1,
    # the half-life explodes and z collapses to ~0: no signal.)
    _mlp = sum(lp) / len(lp)
    dev = [v - _mlp for v in lp]
    xs, ys = dev[:-1], dev[1:]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs) or EPS
    b = sum((xs[i] - mx) * (ys[i] - my) for i in range(len(xs))) / den
    b = min(0.999, max(-0.5, b))
    kappa = -math.log(b) if b > 0 else 5.0
    half_life = math.log(2) / kappa if kappa > EPS else 9999.0
    sd_dev = _std(dev) or EPS
    sd_lp = _std([lp[i] - lp[i - 1] for i in range(1, len(lp))]) or EPS
    z = dev[-1] / sd_dev
    H = _dfa_hurst(r[-160:])
    if H < 0.45:
        regime = "reverting"
        vote = -_tanh(z * 1.4) * min(1.0, W / max(half_life, 1.0))
        gate = 1.0
    elif H > 0.55:
        regime = "trending"
        vote = _tanh((lp[-1] - lp[-min(22, len(lp) - 1) - 1])
                     / (sd_lp * 10 + EPS))
        gate = 1.0
    else:
        regime = "dead-zone"
        vote = -_tanh(z) * 0.4
        gate = 0.6
    return {"vote": round(vote, 4), "gate": gate, "hurst": round(H, 3),
            "half_life_bars": round(half_life, 1), "z": round(z, 3),
            "regime": regime}


# ---------------------------------------------------------------- jumps
def jumps_vote(P: list[float]) -> dict:
    r = _rets(P[-130:])
    if len(r) < 40:
        return {"vote": 0.0, "why": "thin"}
    # bipower variation (robust to jumps) vs realised variance
    absr = [abs(x) for x in r]
    bv = (math.pi / 2) * sum(absr[i] * absr[i - 1]
                             for i in range(1, len(absr))) / len(r)
    rv = sum(x * x for x in r) / len(r)
    jump_share = max(0.0, (rv - bv) / rv) if rv > 0 else 0.0
    # Lee-Mykland style: last significant jump within 8 bars
    vote = 0.0
    found = ""
    for back in range(0, 8):
        i = len(r) - 1 - back
        if i < 5:
            break
        seg = absr[max(1, i - 20):i]
        # local bipower variation: jump-robust local sigma
        local = ((math.pi / 2) * sum(seg[k] * seg[k - 1]
                 for k in range(1, len(seg))) / max(1, len(seg))) ** 0.5 \
            if len(seg) > 3 else (absr[i - 1] if i else EPS)
        stat = abs(r[i]) / (local + EPS)
        if stat > 3.0:
            # jumps partially retrace, scaled by recency decay
            vote = -_sign(r[i]) * min(1.0, (stat - 3.0) / 3.0 + 0.4) \
                * (0.85 ** back)
            found = f"jump {back}b ago z={stat:.1f}"
            break
    return {"vote": round(vote, 4), "jump_share": round(jump_share, 3),
            "why": found}


# ---------------------------------------------------------------- pairs OU
def pairs_vote(symbol: str, P: list[float],
               others: dict[str, list[float]]) -> dict:
    """Cointegration fade vs the leave-one-out market basket.

    No asset is special: the reference for X is the equal-weight
    basket of every OTHER asset (log prices rebased to the window
    start, so levels never enter), and X is faded when its spread
    vs that basket stretches. BTC gets a pairs vote exactly like
    every other asset."""
    peers = []
    for s2, series in (others or {}).items():
        if s2 != symbol and series and len(series) >= 60:
            peers.append(series)
    if len(P) < 60 or not peers:
        return {"vote": 0.0, "why": "no peers"}
    n = min([len(P)] + [len(x) for x in peers] + [240])
    if n < 60:
        return {"vote": 0.0, "why": "thin"}

    def rebased(series):
        lp = [math.log(v) for v in series[-n:] if v > 0]
        return [v - lp[0] for v in lp]

    y = rebased(P)
    xs = [rebased(x) for x in peers]
    n = min([len(y)] + [len(x) for x in xs])
    if n < 60:
        return {"vote": 0.0, "why": "thin"}
    y = y[-n:]
    basket = [sum(x[i] for x in xs) / len(xs) for i in range(n)]
    x = basket
    mx = sum(x) / n
    my = sum(y) / n
    den = sum((v - mx) ** 2 for v in x) or EPS
    beta = sum((x[i] - mx) * (y[i] - my) for i in range(n)) / den
    alpha = my - beta * mx            # intercept — without it the
    spread = [y[i] - (alpha + beta * x[i]) for i in range(n)]
    # OU half-life of the spread
    sx, sy = spread[:-1], spread[1:]
    msx = sum(sx) / len(sx)
    msy = sum(sy) / len(sy)
    den2 = sum((v - msx) ** 2 for v in sx) or EPS
    b = sum((sx[i] - msx) * (sy[i] - msy) for i in range(len(sx))) / den2
    if b <= 0 or b >= 0.999:
        return {"vote": 0.0, "why": "spread not stationary"}
    hl = -math.log(2) / math.log(b)
    ms = sum(spread) / n
    sds = _std(spread) or EPS
    z = (spread[-1] - ms) / sds
    vote = -_tanh(z / 1.6) * min(1.0, 130.0 / max(hl, 1.0))
    return {"vote": round(vote, 4), "z": round(z, 2),
            "half_life_bars": round(hl, 1), "beta": round(beta, 3),
            "ref": f"basket({len(peers)} peers)"}


# ---------------------------------------------------------------- wavelet
def wavelet_vote(P: list[float], horizon: int = 22) -> dict:
    """A-trous Haar MODWT on log price: at each scale (2/4/8/16 bars)
    the approximation (smoothed price) slope over the last scale
    bars votes; coarse scales = slower trend, fine = fast trend.
    Agreement across scales stacks, conflict shrinks — printed."""
    if len(P) < 40:
        return {"vote": 0.0, "why": "thin"}
    cur = [math.log(v) if v > 0 else 0.0 for v in P[-140:]]
    sd = _std([cur[i] - cur[i - 1] for i in range(1, len(cur))]) or EPS
    votes = []
    step = 1
    for level in range(4):
        nxt = []
        for i in range(len(cur)):
            j = i - step
            prev = cur[j] if j >= 0 else cur[0]
            nxt.append((cur[i] + prev) / 2.0)
        k = min(len(nxt) - 1, max(2, step * 2))
        slope = (nxt[-1] - nxt[-1 - k]) / k
        votes.append(slope / (sd + EPS))
        cur = nxt
        step *= 2
    # scale weights tilt toward the forecast horizon: short TFs
    # weight fine scales, long TFs weight coarse scales
    tilt = max(0.0, min(2.0, (int(horizon) / 22.0) ** 0.5 - 1.0))
    wts = [(1.0 / (i + 1)) * (1.0 + tilt * i / 3.0) for i in range(4)]
    num = sum(v * w for v, w in zip(votes, wts))
    den = sum(wts)
    return {"vote": round(_tanh((num / den) * 1.6), 4),
            "scales": [round(float(v), 2) for v in votes]}


# ---------------------------------------------------------------- HAR-RV
def har_rv(Pfull: list[float]) -> dict:
    """Intraday HAR: RV over 30m / 4h / 24h lags forecasting the
    next-window per-bar sigma (bars are 1m on the live tape)."""
    r = _rets(Pfull[-1500:])
    if len(r) < 200:
        return {"sigma_bar": None, "why": "thin"}

    def rv(k):
        seg = r[-k:] if len(r) >= k else r
        return (sum(x * x for x in seg) / max(1, len(seg))) ** 0.5
    s30, s240, s1440 = rv(30), rv(240), rv(1440)
    sig = 0.45 * s30 + 0.35 * s240 + 0.20 * s1440
    calm = rv(1440) or sig or EPS
    size = max(0.45, min(1.0, (calm / (sig + EPS)) ** 0.5)) if sig else 1.0
    return {"sigma_bar": round(sig, 6),
            "rv30": round(s30, 6), "rv4h": round(s240, 6),
            "rv24h": round(s1440, 6), "size_mult": round(size, 3)}


# ---------------------------------------------------------------- EVT tail
def evt_tail(Pfull: list[float]) -> dict:
    """POT/GPD on |returns|: honest 1-in-100 window-move quantile +
    sizing dampener. Hill-style shape estimate on exceedances."""
    r = [abs(x) for x in _rets(Pfull[-1500:])]
    if len(r) < 300:
        return {"q99_bps": None, "why": "thin"}
    srt = sorted(r)
    thr = srt[int(0.95 * len(srt))]
    exc = [x - thr for x in r if x > thr]
    if len(exc) < 25:
        return {"q99_bps": None, "why": "thin tail"}
    # GPD fit by probability-weighted moments (Hosking & Wallis):
    # b0 = E[X], b1 = E[X * F(X)] over exceedances (ascending order)
    exc_s = sorted(exc)
    m = len(exc_s)
    if m < 2:
        return {"q99_bps": None, "why": "thin tail"}
    b0 = sum(exc_s) / m
    b1 = sum((i / (m - 1)) * exc_s[i] for i in range(m)) / m
    if b1 <= EPS or b0 <= EPS:
        return {"q99_bps": None, "why": "degenerate tail"}
    ratio = b0 / b1
    if abs(2.0 - ratio) < 1e-6:
        return {"q99_bps": None, "why": "degenerate tail"}
    k_hw = (4.0 - ratio) / (2.0 - ratio)     # Hosking shape (=-xi)
    xi = max(-0.2, min(0.6, -k_hw))          # EVT shape (fat tail > 0)
    beta = max(EPS, b0 * (1.0 - xi))   # GPD mean b0 = beta/(1-xi)
    # POT return level: P(X > thr + y) = (Nexc/n)(1 + xi y/beta)^(-1/xi)
    n_all, p_target = len(r), 0.01
    if abs(xi) > 1e-6:
        q = thr + (beta / xi) * (((len(exc) / n_all) / p_target) ** xi - 1)
    else:
        q = thr + beta * math.log((len(exc) / n_all) / p_target)
    median_r = srt[len(srt) // 2] or EPS
    size = max(0.4, min(1.0, (3.0 * median_r) / (q + EPS)))
    return {"q99_bps": round(q * 1e4, 1), "xi": round(xi, 3),
            "thr_bps": round(thr * 1e4, 2), "n_exc": len(exc),
            "size_mult": round(size, 3),
            "cat_stop_bps": round(q * 1e4 * 1.25, 1)}


# ---------------------------------------------------------------- RMT mode
def rmt_block(series: dict[str, list[float]]) -> dict:
    """Market mode from the 4-asset correlation matrix (equal-time
    returns). Marchenko-Pastur edge for N=4, T bars."""
    from .config import SYMBOL_ORDER
    syms = [s for s in SYMBOL_ORDER if s in series]
    if len(syms) < 3:
        return {"mode_share": None, "why": "thin"}
    rs = {}
    T = None
    for s in syms:
        r = _rets(series[s][-200:])
        rs[s] = r
        T = len(r) if T is None else min(T, len(r))
    if not T or T < 40:
        return {"mode_share": None, "why": "thin"}
    import numpy as _np
    M = _np.array([rs[s][-T:] for s in syms], dtype=float)
    M = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + EPS)
    C = (M @ M.T) / T
    ev = sorted(_np.linalg.eigvalsh(C).tolist(), reverse=True)
    lam_max = ev[0]
    share = lam_max / (sum(ev) + EPS)
    mp_edge = (1 + (len(syms) / T) ** 0.5) ** 2
    # market mode = first principal component direction (all-positive
    # loadings for a true market mode)
    mode_ret = M.mean(axis=0)
    out = {"mode_share": round(float(share), 3),
           "lambda_max": round(float(lam_max), 3),
           "mp_edge": round(float(mp_edge), 3),
           "residual_vote": {}}
    _mode_var = float(mode_ret @ mode_ret) or EPS
    for i, s in enumerate(syms):
        _beta = float(M[i] @ mode_ret) / _mode_var if T > 3 else 0.0
        resid = M[i] - _beta * mode_ret
        tail = resid[-22:]
        out["residual_vote"][s] = round(
            _tanh(float(tail.mean()) * 6.0), 4)
    return out


# ---------------------------------------------------------------- RQA

def _det_on(P: list[float]) -> float:
    """Raw diagonal determinism of delay-embedded returns (the estimator)."""
    r = _rets(P[-110:])
    if len(r) < 60:
        return 0.0
    m, tau = 3, 1
    pts = [tuple(r[i:i + m * tau:tau]) for i in range(len(r) - m * tau)]
    n = len(pts)
    if n < 40:
        return 0.0
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(max(abs(pts[i][k] - pts[j][k]) for k in range(m)))
    dists.sort()
    eps_r = dists[int(0.10 * len(dists))] or EPS
    rec = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and max(abs(pts[i][k] - pts[j][k])
                              for k in range(m)) <= eps_r:
                rec[i][j] = 1
    tot = sum(sum(row) for row in rec)
    det_pts = 0
    for d in range(-(n - 1), n):
        if d == 0:
            continue
        run = 0
        i0 = max(0, -d)
        i1 = min(n, n - d)
        for i in range(i0, i1):
            if rec[i][i + d]:
                run += 1
            else:
                if run >= 3:
                    det_pts += run
                run = 0
        if run >= 3:
            det_pts += run
    return det_pts / tot if tot else 0.0


def _measure_det_null(trials: int = 24) -> float:
    """What this estimator reports on a tape with NO structure at all.

    Seeded, deterministic (a fixed seed per trial) so the published rule is
    reproducible on any machine. Measured once per process and cached.
    """
    import random as _random
    vals: list[float] = []
    for t in range(trials):
        rng = _random.Random(1_000_003 + t)
        p = 100.0
        walk = [p]
        for _ in range(110):
            p *= math.exp(rng.gauss(0.0, 0.002))
            walk.append(p)
        d = _det_on(walk)
        if d > 0:
            vals.append(d)
    if not vals:
        return 0.0
    vals.sort()
    return vals[len(vals) // 2]


_DET_NULL = _measure_det_null()

def rqa_multiplier(P: list[float]) -> dict:
    """Recurrence determinism of delay-embedded returns (m=3, tau=1).

    CONFIDENCE MULTIPLIER ONLY — no signed vote (user directive).

    Bug fixed 2026-11-26 (the reason the board read confidence 0.009 on
    every lane). ``det`` is the share of recurrent points lying on diagonal
    lines; the old map was ``mult = 0.75 + 0.4 * det``, which on a REAL
    random-walk tape (no diagonal structure at all, det≈0) returns
    **0.75** — a silent 25 % confidence cut applied to every window on
    every asset, forever, purely for the crime of being ordinary noise.
    Measured on the live board: RQA alone accounted for the difference
    between a 0.27 published confidence and the 0.36 floor, i.e. the gate
    that is supposed to fire on DECISIVE structure fired on everything.

    The map is now what the docstring always claimed: a multiplier that is
    neutral (1.0) unless the tape shows MEASURED determinism, and bounded
    [0.85, 1.15] when it does. Being unremarkable is not a penalty — the
    same doctrine already applied to the 5-state regime classifier
    (``app/regime.py`` final fallback).
    """
    r = _rets(P[-110:])
    if len(r) < 60:
        return {"mult": 1.0, "why": "thin"}
    m, tau = 3, 1
    pts = [tuple(r[i:i + m * tau:tau]) for i in range(len(r) - m * tau)]
    n = len(pts)
    if n < 40:
        return {"mult": 1.0, "why": "thin"}
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(max(abs(pts[i][k] - pts[j][k]) for k in range(m)))
    dists.sort()
    eps_r = dists[int(0.10 * len(dists))] or EPS    # 10% recurrence rate
    rec = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and max(abs(pts[i][k] - pts[j][k])
                              for k in range(m)) <= eps_r:
                rec[i][j] = 1
    # determinism (Webber & Zbilut): share of recurrent points that
    # lie on DIAGONAL lines of length >= 3 (offsets d != 0), i.e.
    # trajectory segments that repeat in time
    tot = sum(sum(row) for row in rec)
    det_pts = 0
    for d in range(-(n - 1), n):
        if d == 0:
            continue
        run = 0
        i0 = max(0, -d)
        i1 = min(n, n - d)
        for i in range(i0, i1):
            if rec[i][i + d]:
                run += 1
            else:
                if run >= 3:
                    det_pts += run
                run = 0
        if run >= 3:
            det_pts += run
    det = det_pts / tot if tot else 0.0
    # ── CALIBRATE AGAINST THE ESTIMATOR'S OWN NULL (fixed 2026-11-26) ──
    # The first fix (1.0 + 0.4·det) swapped one constant for another: a raw
    # `det` on an ORDINARY tape is ≈0.43-0.46, not 0. That is the known
    # small-sample bias of diagonal recurrence determinism (a 10 % recurrence
    # threshold on ~107 embedded points finds diagonal runs by chance), so
    # 1.0 + 0.4·det landed on 1.15 — the CAP — on all 16 cells, every
    # window, forever. A multiplier that is the same constant everywhere
    # carries no information and silently inflates every published
    # confidence by 15 %; it is the same defect as the old −25 %, with the
    # sign flipped.
    #
    # The estimator therefore measures its own null on the SAME geometry: a
    # seeded random walk of the same length, pushed through this exact
    # function's null path. Only determinism IN EXCESS of that null counts.
    # Det is rescaled onto [0, 1] from the null up, so:
    #   det <= null            → 1.0  (unremarkable tape, no claim)
    #   det = 1 (fully recur.) → 1.15
    # and the multiplier cannot sit on a bound unless the tape really is at
    # that bound. ``det_excess`` is published so the panel can show both
    # numbers instead of one that looks decisive when it is not.
    null = _DET_NULL
    excess = (det - null) / (1.0 - null) if 1.0 > null else 0.0
    excess = max(0.0, min(1.0, excess))
    mult = 1.0 + 0.15 * excess
    return {"mult": round(mult, 3), "determinism": round(det, 3),
            "determinism_null": round(null, 3),
            "det_excess": round(excess, 3),
            "rule": ("1.0 while determinism is at or below the estimator's "
                     f"own null ({null:.2f} on a same-length random walk); "
                     "+0.15·(excess over null), capped 1.15")}


# ---------------------------------------------------------------- signature
def signature_vote(P: list[float], V: list[float]) -> dict:
    """Truncated signature (levels 1-2) of the (price, volume) path:
    displacement + Levy area. STRICT floor weight until the engine
    has >=500 walk-forward graded samples for it (user directive)."""
    n = min(len(P), len(V), 90)
    if n < 25:
        return {"vote": 0.0, "why": "thin"}
    p = [math.log(v) if v > 0 else 0.0 for v in P[-n:]]
    v = list(V[-n:])
    mv = sum(v) / len(v) or 1.0
    v = [x / mv for x in v]
    dp = [p[i] - p[i - 1] for i in range(1, n)]
    dv = [v[i] - v[i - 1] for i in range(1, n)]
    disp = p[-1] - p[0]
    # Levy area in CENTRED coordinates (relative to path start):
    # with raw log price (~11.5) the p*dv term adds a spurious
    # level x volume-change that is not a path property
    pc = [x - p[0] for x in p]
    vc = [x - v[0] for x in v]
    area = 0.0
    for i in range(len(dp)):
        area += 0.5 * (pc[i] * dv[i] - vc[i] * dp[i])
    sd = _std(dp) or EPS
    sdv = _std(dv) or EPS
    area_z = area / (sd * sdv * max(1, len(dp))) if sdv > 0 else 0.0
    vote = _tanh(disp / (sd * (n ** 0.5)) + 0.5 * area_z)
    return {"vote": round(vote, 4), "disp": round(disp, 5),
            "area": round(area, 3), "weight_cap": 0.15}


# ---------------------------------------------------------------- conformal
def conformal_update(state: dict, abs_ret: float, alpha: float = 0.2,
                     gamma: float = 0.02) -> dict:
    """ACI (Gibbs-Candes): adapt the band half-width q so the
    realised exceedance rate tracks alpha (80% band => alpha .2)."""
    q = float(state.get("q", 0.0))
    if q <= 0:
        q = max(abs_ret, 1e-4)
    exceeded = 1.0 if abs_ret > q else 0.0
    q = q * (1.0 + gamma * (exceeded - alpha))
    q = max(1e-5, min(0.25, q))
    return {"q": q, "n": int(state.get("n", 0)) + 1,
            "hits": int(state.get("hits", 0)) + (0 if exceeded else 1)}


# ---------------------------------------------------------------- composite
# Base weights from MEASURED walk-forward accuracy, pooled over
# ALL horizons (measured at 22/44/130/247 — no horizon is privileged) on
# real BTC 1m, formula w = clamp(1 + 20*(acc - 0.5), 0.5, 1.5):
#   ou_hurst .513 -> 1.26   jumps .498 -> 0.95 (sparse)
#   entropy .496 -> 0.92    wavelet .494 -> 0.88
#   bocpd .490 -> 0.80      kalman .490 -> 0.79
#   fracdiff .487 -> 0.73   signature .482 (floor-locked anyway)
#   pairs_ou: needs peers (basket) — unmeasurable on a BTC-only
#   tape -> neutral 0.80. These base weights are IDENTICAL for
#   every asset: each asset then earns its own signed scale per
#   (asset, TF) from its live adv_* rings — no asset's tape is
#   imposed on another. See REAL_RESULTS S8.
MODULE_WEIGHTS = {
    "ou_hurst": 1.26, "jumps": 0.95, "entropy": 0.92,
    "wavelet": 0.88, "bocpd": 0.80, "kalman": 0.79,
    "fracdiff": 0.73, "pairs_ou": 0.80, "rmt_residual": 0.35,
    "signature": 0.15,          # floor until validated (engine raises)
}


def advanced_block(symbol: str, tf: str, ctx, others: dict | None = None,
                   full_closes: list[float] | None = None,
                   sig_weight: float = 0.15,
                   rmt: dict | None = None,
                   weight_scales: dict | None = None,
                   minutes: int = 22) -> dict:
    """Single engine entry point. Returns votes, soft gates and
    sizing layers; every field safe to print in the UI/API."""
    P = list(ctx.P or [])
    V = list(ctx.V or [])
    W = int(getattr(ctx, "W", 22) or 22)
    others = others or {}
    # price-series modules run on the full tape (up to ~1500 bars of
    # 1m history), not just the W+1 window slice — fracdiff/Hurst/OU
    # on 23 bars would be numerology, and they say so ('thin') when
    # the tape itself is short
    tape = list(full_closes or P)[-280:]
    mods: dict[str, dict] = {}
    mods["kalman"] = kalman_vote(tape, horizon=minutes)
    mods["fracdiff"] = fracdiff_vote(tape, horizon=minutes)
    mods["bocpd"] = bocpd_vote(tape)
    mods["entropy"] = entropy_block(tape, horizon=minutes)
    mods["ou_hurst"] = ou_hurst_block(tape, W)
    mods["jumps"] = jumps_vote(tape)
    mods["pairs_ou"] = pairs_vote(symbol, tape, others)
    mods["wavelet"] = wavelet_vote(tape, horizon=minutes)
    mods["signature"] = signature_vote(P, V)
    rmt_res = 0.0
    if rmt and rmt.get("residual_vote"):
        rmt_res = float(rmt["residual_vote"].get(symbol, 0.0) or 0.0)
    mods["rmt_residual"] = {"vote": round(rmt_res, 4)}

    weights = dict(MODULE_WEIGHTS)
    weights["signature"] = min(float(sig_weight), 0.15) \
        if sig_weight <= 0.15 else min(float(sig_weight), 0.6)
    # walk-forward SIGNED grade scales (engine supplies, per
    # asset+TF from the adv_* rings): magnitude in [0.5, 1.5] by
    # measured accuracy; NEGATIVE when the module's raw sign was
    # anti-predictive there (acc < 50%) — it then votes flipped.
    # Same rule for every module, asset and horizon; arming needs
    # n>=40 graded samples (engine-side), before that scale is +1.
    for _k, _sc in (weight_scales or {}).items():
        if _k in weights:
            _s = max(-1.5, min(1.5, float(_sc)))
            if 0.0 < abs(_s) < 0.5:
                _s = 0.5 if _s > 0 else -0.5
            weights[_k] = weights[_k] * _s
    num = den = 0.0
    signs: dict[str, int] = {}
    for name, blk in mods.items():
        v = float(blk.get("vote", 0.0) or 0.0)
        w = weights.get(name, 0.5)
        num += w * v
        if v != 0.0:
            den += abs(w)     # abstentions do not dilute the mean
        signs[name] = _sign(v)
    vote = num / den if den else 0.0

    # ── THE SOFT GATE WAS A CONSTANT CEILING (fixed 2026-11-26) ────────
    # Three module "gates" were MULTIPLIED and then clamped at 0.45. A
    # product of three numbers in [0,1] is almost always below 0.45 on real
    # tape: measured live, 4 of 16 cells hit the floor exactly (0.450 with
    # entropy 0.58-0.62 and ou_hurst 0.60, i.e. nothing extraordinary) and
    # the rest sat at 0.57-0.62. So the "soft gate" published a −55 % to
    # −38 % confidence haircut to every window, every asset, every horizon —
    # justified by no measurement, and applied AFTER the confidence the
    # user is shown had already cleared its floor. That is the same defect
    # class as the RQA 0.75 (the very thing this module was fixed for), just
    # wearing three module names.
    #
    # A product also triple-counts one phenomenon: entropy, Hurst and BOCPD
    # all rise together when the tape gets unpredictable, so multiplying
    # them pays for the same uncertainty three times.
    #
    # The gate is now what the docstring always claimed — a bounded SCALE,
    # not a veto: the mean of the three module gates (one uncertainty
    # penalty, not three) mapped onto [0.85, 1.0]. It can still say "this
    # tape is harder than usual" (a 15 % confidence reduction, which is a
    # real, defensible amount) but it cannot quietly halve every call.
    # Every component still travels in `modules` so the panel shows the
    # arithmetic, and `soft_gate_raw` is published beside the applied value.
    _gates = [float(mods[n].get("gate", 1.0) or 1.0)
              for n in ("entropy", "ou_hurst", "bocpd")]
    gate_raw = math.prod(_gates) if _gates else 1.0
    gate_mean = (sum(_gates) / len(_gates)) if _gates else 1.0
    gate = 0.85 + 0.15 * max(0.0, min(1.0, gate_mean))

    full = full_closes or P
    har = har_rv(full)
    evt = evt_tail(full)
    rqa = rqa_multiplier(tape)
    size_mult = 1.0
    for blk in (har, evt):
        sm = blk.get("size_mult")
        if sm:
            size_mult *= float(sm)
    if rmt and rmt.get("mode_share"):
        # market mode dominant => fake diversification => dampen
        size_mult *= max(0.6, 1.15 - float(rmt["mode_share"]))
    size_mult = max(0.25, min(1.0, size_mult))

    return {
        "vote": round(vote, 4),
        "signs": signs,
        "modules": mods,
        "soft_gate": round(gate, 3),
        "soft_gate_raw": round(gate_raw, 3),
        "soft_gate_rule": ("0.85 + 0.15 × mean(entropy, ou_hurst, bocpd "
                           "gate) — one uncertainty penalty in [0.85, 1.0], "
                           "not a triple product clamped at 0.45"),
        "rqa_mult": float(rqa.get("mult", 1.0)),
        "rqa_det": rqa.get("determinism"),
        "rqa_null": rqa.get("determinism_null"),
        "rqa": rqa,
        "har_rv": har,
        "evt": evt,
        "rmt": rmt,
        "size_mult": round(size_mult, 3),
        "weights": weights,
    }


# ══════════════════════════════════════════════════════════════════════
# guide §7.5 — ten-module scoreboard for /api/history
# ══════════════════════════════════════════════════════════════════════
ADV_MODULES = ("kalman", "fracdiff", "bocpd", "entropy", "ou_hurst",
               "jumps", "pairs_ou", "wavelet", "rmt_residual", "signature")


def scoreboard(engine, symbols, tfs, ring_n: int = 600) -> dict:
    """Aggregate the ten advanced modules across every (symbol, tf) lane.

    Each module reports settled n / hit rate / adaptive scale plus the
    per-lane breakdown, so /api/history can print one honest table
    instead of ten separate ones. Never invents a rate at n == 0."""
    out: dict = {"modules": {}, "lanes": 0, "n_total": 0}
    for mod in ADV_MODULES:
        out["modules"][mod] = {"n": 0, "hits": 0, "acc": None,
                               "scales": [], "per": {}}
    for symbol in symbols:
        for tf in tfs:
            key_name = f"{symbol}:{tf}"
            used = False
            try:
                scales = engine._adv_weight_scales(symbol, tf)
            except Exception:
                scales = {}
            for mod in ADV_MODULES:
                try:
                    ring = list(engine.hist.ring(
                        engine.hist.tf_key(symbol, tf, f"adv_{mod}"), ring_n))
                except Exception:
                    ring = []
                if not ring:
                    continue
                used = True
                row = out["modules"][mod]
                row["n"] += len(ring)
                row["hits"] += sum(1 for v in ring if v > 0.5)
                sc = scales.get(mod)
                if isinstance(sc, (int, float)):
                    row["scales"].append(float(sc))
                row["per"][key_name] = {
                    "n": len(ring),
                    "acc": round(sum(ring) / len(ring), 4),
                    "scale": round(float(sc), 3) if isinstance(sc, (int, float)) else None,
                }
            if used:
                out["lanes"] += 1
    for mod, row in out["modules"].items():
        if row["n"]:
            row["acc"] = round(row["hits"] / row["n"], 4)
            out["n_total"] += row["n"]
        row["scale"] = (round(sum(row["scales"]) / len(row["scales"]), 3)
                        if row["scales"] else None)
        row["scales_n"] = len(row["scales"])
        del row["scales"]
        row["hits"] = int(row["hits"])
    out["count"] = len(ADV_MODULES)
    return out
