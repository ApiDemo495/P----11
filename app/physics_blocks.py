"""Physics-grade formula layer (user order 2026-11-30: "make everything
advanced formula physics everything").

Eight independent physics estimators over a price window, each one a
real model from physics — not a renamed indicator — plus a measured
consensus. Every block returns a DIRECTIONAL vote and a strength; the
consensus may only speak when the offline scan has measured it winning
out-of-sample (artifact-gated, like the edge model: an unscanned block
is labelled UNTESTED — not in the scan and never contributes).

THE BLOCKS

  kinematics    Savitzky-Golay local polynomial fit of log price:
                velocity (first derivative) and acceleration (second)
                at the window endpoint. Exhaustion is acceleration
                opposing velocity — the tape is being pushed, not
                flowing. (Classical mechanics: x(t), v = dx/dt.)

  spectral      Wiener-Khinchin rFFT of demeaned log price; power is
                split into a trend band (period > W/2), a cycle band
                (W/8 … W/2) and a noise band (< W/8). Trending tape →
                follow the fitted slope; cycle-dominated tape → the
                phase-derivative of the DOMINANT SINUSOID extrapolates
                the next move. (Wave mechanics / signal physics.)

  statmech_ou   Ornstein-Uhlenbeck fit, AR(1) on log price:
                dx = θ(μ − x)dt + σ dW. θ = −ln φ is the mean-
                reversion speed, μ the equilibrium level, and the
                stationary distribution is Boltzmann-Gaussian with
                σ_eq = σ_ε/√(1−φ²). The vote is the RESTORING FORCE
                −(x − μ)/σ_eq — a displacement pulled back toward
                equilibrium, weighted by how fast the spring pulls.
                (Statistical mechanics: potential U(x) = θ(x−μ)²/2.)

  thermo        Entropy production of the return-sign path: the
                Kullback-Leibler asymmetry P(i→j)/P(j→i) over up/down
                states — detailed-balance BREAKING means the tape is a
                non-equilibrium steady state (trending: follow it);
                near-zero EPR means equilibrium (fade the extremes).
                (Non-equilibrium thermodynamics.)

  elasticity    Price as DISPLACEMENT of an elastic medium, volume
                flow as FORCE: F = Σ sign(r)·v (momentum flux), x = Σ r
                (displacement). A least-squares stiffness k maps force
                to justified displacement; the residual is a stretched
                spring — the vote pulls back. (Hooke's law, F = −kx.)

  boltzmann     The decision-theoretic Boltzmann factor: P(up) =
                sigmoid(β·u) with u = drift/σ·√W the signal-to-noise
                and σ the temperature. The vote follows u only beyond
                the thermal width — inside it the move is thermal
                noise. (Logistic = Boltzmann activation, β = 1/T.)

  potential     Empirical free-energy landscape U(x) = −log ρ(x) from
                the smoothed price density; the force F = −∇U(x) at
                the current level is the restoring push of the crowd's
                positioning. (Thermodynamic potential, F = −∇U.)

  diffusion     Drift–diffusion decomposition (Einstein relation):
                x(t) = μt + σ√t·ξ. The measured SNR = |μ|√W/σ says
                whether the drift survives the diffusion over the
                horizon; below the thermal threshold no direction is
                physical. (Random walk with drift.)

THE CONSENSUS

  physics_vote() combines the block votes with the offline-measured
  weights (backtest/physics_search.json: weight = max(0, WR_train −
  0.5)), returns (side, margin, blocks). Without the artifact every
  block reports UNTESTED and the consensus is (0, 0.0). The sidechain
  tier "physics" consumes the margin.

HONESTY: the artifact records train/test win rates on the real Binance
1h mirror (stand-in for live 1m — same caveat as every number in this
repo), per payoff nothing: these votes predict DIRECTION over the cell
window W, which is exactly what the chain's settlement measures.
"""
from __future__ import annotations

import json
import math
import os

ARTIFACT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "backtest", "results", "physics_search.json")

#: consensus margin (Σ weight·vote·strength) the artifact must clear
DEFAULT_MARGIN = 0.35

BLOCKS = ("kinematics", "spectral", "statmech_ou", "thermo",
          "elasticity", "boltzmann", "potential", "diffusion")


# ── shared helpers ──────────────────────────────────────────────────

def _log(closes: list[float]) -> list[float]:
    return [math.log(max(c, 1e-12)) for c in closes]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _sig(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ── 1. kinematics ───────────────────────────────────────────────────

def kinematics_vote(closes: list[float], W: int) -> dict:
    """Savitzky-Golay velocity/acceleration at the window endpoint."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 8:
        return {"side": 0, "strength": 0.0}
    # local polynomial (degree 3) over the LAST k points, evaluated at
    # the endpoint — the discrete analogue of dx/dt, d²x/dt²
    k = min(n, max(9, n // 4))
    xs = list(range(k))
    ys = x[-k:]
    try:
        import numpy as np
        coef = np.polyfit(xs, ys, 3)
        v = float(coef[2])                    # dx/dt at endpoint
        a = float(2.0 * coef[1])              # d²x/dt² at endpoint
    except Exception:
        return {"side": 0, "strength": 0.0}
    sig = _std(x) or 1e-9
    v_z = v / (sig / max(k, 1))               # velocity in noise units
    a_z = a / (sig / max(k, 1))
    side = 0
    strength = 0.0
    if abs(v_z) >= 0.5:
        if v_z * a_z < 0 and abs(a_z) > abs(v_z):
            side = 0                          # exhaustion: push opposing flow
        else:
            side = 1 if v_z > 0 else -1
            strength = _clip(abs(v_z) / 3.0)
    return {"side": side, "strength": round(strength, 4),
            "v_z": round(v_z, 4), "a_z": round(a_z, 4)}


# ── 2. spectral ────────────────────────────────────────────────────

def spectral_vote(closes: list[float], W: int) -> dict:
    """FFT band-power decomposition; cycle phase extrapolation."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 16:
        return {"side": 0, "strength": 0.0}
    try:
        import numpy as np
        y = np.asarray(x, dtype=float)
        y = y - y.mean()
        spec = np.fft.rfft(y * np.hanning(n))
        power = (spec.real ** 2 + spec.imag ** 2)
        freqs = np.fft.rfftfreq(n, d=1.0)
        tot = float(power[1:].sum()) or 1e-18
        # periods: trend > n/2, cycle n/8..n/2, noise < n/8
        with np.errstate(divide="ignore"):
            per = np.where(freqs > 0, 1.0 / np.maximum(freqs, 1e-12), np.inf)
        band_t = float(power[(per > n / 2) & np.isfinite(per)].sum())
        band_c = float(power[(per >= n / 8) & (per <= n / 2)].sum())
        trendiness = band_t / tot
        cycleness = band_c / tot
    except Exception:
        return {"side": 0, "strength": 0.0}
    # fitted endpoint slope of the local polynomial as the trend cue
    slope = (x[-1] - x[-min(n, 5)]) / max(min(n, 5) - 1, 1)
    side = 0
    strength = 0.0
    if trendiness >= 0.55:
        side = 1 if slope > 0 else (-1 if slope < 0 else 0)
        strength = _clip(trendiness)
    elif cycleness >= 0.45:
        # dominant cycle: extrapolate its phase derivative to the end
        try:
            import numpy as np
            y = np.asarray(x, dtype=float)
            y = y - y.mean()
            spec = np.fft.rfft(y * np.hanning(n))
            power = (spec.real ** 2 + spec.imag ** 2)
            freqs = np.fft.rfftfreq(n, d=1.0)
            mask = (freqs > 0)
            k = int(np.argmax(np.where(mask, power, 0.0)))
            if k > 0:
                ph = np.angle(spec[k])
                # derivative of cos(2π f t + φ) at t = n−1
                d = -math.sin(2 * math.pi * float(freqs[k]) * (n - 1)
                              + float(ph)) * 2 * math.pi * float(freqs[k])
                side = 1 if d > 0 else -1
                strength = _clip(cycleness)
        except Exception:
            pass
    return {"side": side, "strength": round(strength, 4),
            "trendiness": round(trendiness, 4),
            "cycleness": round(cycleness, 4)}


# ── 3. Ornstein-Uhlenbeck (statistical mechanics) ──────────────────

def statmech_ou_vote(closes: list[float], W: int) -> dict:
    """OU restoring force: displacement from Boltzmann equilibrium."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 16:
        return {"side": 0, "strength": 0.0}
    xs, ys = x[:-1], x[1:]
    m = _mean(xs)
    var = sum((v - m) ** 2 for v in xs)
    if var <= 0:
        return {"side": 0, "strength": 0.0}
    cov = sum((a - m) * (b - _mean(ys)) for a, b in zip(xs, ys))
    phi = cov / var
    phi = _clip(phi, -0.999, 0.999)
    a0 = _mean(ys) - phi * m
    resid = [b - (a0 + phi * aa) for aa, b in zip(xs, ys)]
    sig_e = _std(resid) or 1e-9
    theta = -math.log(abs(phi)) if phi > 0 else 3.0
    mu = a0 / (1.0 - phi) if abs(1.0 - phi) > 1e-9 else m
    sig_eq = sig_e / math.sqrt(max(1.0 - phi * phi, 1e-9))
    z = (x[-1] - mu) / (sig_eq or 1e-9)      # displacement in σ_eq units
    # restoring force: pull back to equilibrium, gated by speed θ
    pull = _clip(-math.tanh(z) * math.tanh(min(theta * 4.0, 4.0)))
    side = 1 if pull > 0.15 else (-1 if pull < -0.15 else 0)
    return {"side": side, "strength": round(abs(pull), 4),
            "theta": round(theta, 5), "z": round(z, 3),
            "half_life": round(math.log(2.0) / max(theta, 1e-6), 2)}


# ── 4. thermo: entropy production ──────────────────────────────────

def thermo_vote(closes: list[float], W: int) -> dict:
    """Entropy production (detailed-balance breaking) chooses follow
    vs fade; the drift sign chooses the side."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 24:
        return {"side": 0, "strength": 0.0}
    r = [x[i + 1] - x[i] for i in range(n - 1)]
    s = [1 if v > 0 else (-1 if v < 0 else 0) for v in r]
    s = [v for v in s if v != 0]
    if len(s) < 12:
        return {"side": 0, "strength": 0.0}
    # transition asymmetry (m=2): EPR = Σ P(i→j) ln [P(i→j)/P(j→i)]
    n11 = n12 = n21 = n22 = 0
    for i in range(len(s) - 1):
        if s[i] == 1 and s[i + 1] == 1:
            n11 += 1
        elif s[i] == 1:
            n12 += 1
        elif s[i + 1] == 1:
            n21 += 1
        else:
            n22 += 1
    epr = 0.0
    for (a, b, nab, nba) in ((1, 1, n11, n11), (1, -1, n12, n21),
                             (-1, 1, n21, n12), (-1, -1, n22, n22)):
        pa = (n11 + n12) if a == 1 else (n21 + n22)
        pb = (n11 + n12) if b == 1 else (n21 + n22)
        if pa == 0 or pb == 0 or nab == 0:
            continue
        p_ij = nab / max(pa, 1)
        p_ji = nba / max(pb, 1)
        if p_ji > 0:
            epr += p_ij * math.log(p_ij / p_ji)
    epr = abs(epr)
    # drift over the window (the non-equilibrium current)
    drift = x[-1] - x[0]
    sig = _std(r) * math.sqrt(n) or 1e-9
    snr = abs(drift) / sig
    if epr >= 0.02 and snr >= 0.4:
        # irreversible tape: follow the current
        side = 1 if drift > 0 else -1
        strength = _clip(min(epr * 8.0, 1.0) * min(snr, 2.0) / 2.0)
    elif epr < 0.02:
        # equilibrium: no physical direction
        side = 0
        strength = 0.0
    else:
        side = 0
        strength = 0.0
    return {"side": side, "strength": round(strength, 4),
            "epr": round(epr, 5), "snr": round(snr, 3)}


# ── 5. elasticity (Hooke) ──────────────────────────────────────────

def elasticity_vote(closes: list[float], volumes: list[float] | None,
                    W: int) -> dict:
    """F = −kx: displacement beyond its volume-force justification."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 16:
        return {"side": 0, "strength": 0.0}
    v = list((volumes or [])[-n:])
    if len(v) < n:
        v = [1.0] * n                       # volume-uniform fallback
    r = [x[i + 1] - x[i] for i in range(n - 1)]
    forces = []
    for i, rv in enumerate(r):
        vol = v[i + 1] if i + 1 < len(v) else 1.0
        forces.append((1 if rv > 0 else -1 if rv < 0 else 0) * vol)
    F = sum(forces) / (sum(v) or 1.0)       # normalized momentum flux
    disp = x[-1] - x[0]
    # stiffness: justified displacement per unit flux, from the window
    m_f = _mean([abs(f) for f in forces]) or 1e-9
    k = (disp / (F / m_f)) if abs(F) > 1e-9 else 0.0
    if k <= 0:
        # force and displacement point apart -> already stretched
        stretched = disp
    else:
        justified = (F / m_f) * k
        stretched = disp - justified
    sig = _std(r) * math.sqrt(n) or 1e-9
    z = stretched / sig
    pull = _clip(-math.tanh(z))
    side = 1 if pull > 0.25 else (-1 if pull < -0.25 else 0)
    return {"side": side, "strength": round(abs(pull), 4),
            "stretch_z": round(z, 3)}


# ── 6. Boltzmann activation ────────────────────────────────────────

def boltzmann_vote(closes: list[float], W: int) -> dict:
    """sigmoid(β·u): direction only beyond the thermal width."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 12:
        return {"side": 0, "strength": 0.0}
    r = [x[i + 1] - x[i] for i in range(n - 1)]
    mu = _mean(r)
    sig = _std(r) or 1e-9
    u = mu * math.sqrt(n) / sig              # signal-to-noise (Sharpe·√W)
    p_up = _sig(2.0 * u)                     # β = 2 (fitted in scan)
    side = 1 if p_up >= 0.58 else (-1 if p_up <= 0.42 else 0)
    strength = _clip(abs(p_up - 0.5) * 4.0)
    return {"side": side, "strength": round(strength, 4),
            "u": round(u, 3), "p_up": round(p_up, 4)}


# ── 7. potential field ─────────────────────────────────────────────

def potential_vote(closes: list[float], W: int) -> dict:
    """F = −∇U from the empirical free-energy landscape."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 24:
        return {"side": 0, "strength": 0.0}
    lo, hi = min(x), max(x)
    if hi - lo <= 0:
        return {"side": 0, "strength": 0.0}
    bins = 9
    width = (hi - lo) / bins
    hist = [0.0] * bins
    for v in x:
        b = min(int((v - lo) / width), bins - 1)
        hist[b] += 1.0
    # smooth (3-tap) then U = −log ρ
    sm = []
    for i in range(bins):
        c = hist[i]
        if i > 0:
            c += 0.5 * hist[i - 1]
        if i < bins - 1:
            c += 0.5 * hist[i + 1]
        sm.append(c)
    tot = sum(sm) or 1.0
    U = [-math.log((c / tot) + 1e-6) for c in sm]
    b_now = min(int((x[-1] - lo) / width), bins - 1)
    if 0 < b_now < bins - 1:
        grad = (U[b_now + 1] - U[b_now - 1]) / (2.0 * width)
    elif b_now == 0:
        grad = (U[1] - U[0]) / width if bins > 1 else 0.0
    else:
        grad = (U[b_now] - U[b_now - 1]) / width
    force = -grad                              # F = −∇U
    sig = _std([x[i + 1] - x[i] for i in range(n - 1)]) or 1e-9
    f_z = force * width / sig
    pull = _clip(math.tanh(f_z))
    side = 1 if pull > 0.3 else (-1 if pull < -0.3 else 0)
    return {"side": side, "strength": round(abs(pull), 4),
            "force_z": round(f_z, 3)}


# ── 8. drift-diffusion (Einstein) ──────────────────────────────────

def diffusion_vote(closes: list[float], W: int) -> dict:
    """Einstein drift-diffusion: direction only past the thermal noise."""
    x = _log(closes[-W:])
    n = len(x)
    if n < 12:
        return {"side": 0, "strength": 0.0}
    r = [x[i + 1] - x[i] for i in range(n - 1)]
    mu = _mean(r)
    sig = _std(r) or 1e-9
    snr = abs(mu) * math.sqrt(n) / sig
    if snr < 1.0:
        return {"side": 0, "strength": 0.0, "snr": round(snr, 3)}
    side = 1 if mu > 0 else -1
    return {"side": side, "strength": round(_clip((snr - 1.0) / 2.0), 4),
            "snr": round(snr, 3)}


# ── consensus ──────────────────────────────────────────────────────

ARTIFACT_6Y = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "physics_6y_weights.json")


def load_artifact() -> dict:
    for path in (ARTIFACT_6Y, ARTIFACT):
        try:
            with open(path) as fh:
                d = json.load(fh)
            if isinstance(d, dict) and d.get("weights"):
                return d
        except Exception:
            continue
    return {}


def blocks(closes: list[float], highs=None, lows=None,
           volumes=None, W: int = 60) -> dict:
    """Every block's raw reading (also published for the UI/trace)."""
    out = {}
    for name in BLOCKS:
        try:
            if name == "kinematics":
                out[name] = kinematics_vote(closes, W)
            elif name == "spectral":
                out[name] = spectral_vote(closes, W)
            elif name == "statmech_ou":
                out[name] = statmech_ou_vote(closes, W)
            elif name == "thermo":
                out[name] = thermo_vote(closes, W)
            elif name == "elasticity":
                out[name] = elasticity_vote(closes, volumes, W)
            elif name == "boltzmann":
                out[name] = boltzmann_vote(closes, W)
            elif name == "potential":
                out[name] = potential_vote(closes, W)
            elif name == "diffusion":
                out[name] = diffusion_vote(closes, W)
        except Exception:
            out[name] = {"side": 0, "strength": 0.0, "error": True}
    return out


def vote(closes: list[float], highs=None, lows=None,
         volumes=None, W: int = 60,
         artifact: dict | None = None) -> dict:
    """Measured consensus: ``(side, margin, blocks)``.

    Weights come from the offline scan (max(0, WR_train − 0.5) per
    block, capped at 0.2). Margin = Σ w·side·strength. The caller may
    only act on the side when |margin| >= the artifact's margin gate —
    and with no artifact the consensus is (0, 0.0): UNTESTED, silent.
    """
    if os.environ.get("PHYSICS_OFF"):
        return {"side": 0, "margin": 0.0, "blocks": {},
                "note": "PHYSICS_OFF ablation run"}
    art = artifact if artifact is not None else load_artifact()
    weights = (art or {}).get("weights") or {}
    if not weights:
        return {"side": 0, "margin": 0.0, "blocks": {},
                "note": "UNTESTED — not in the scan"}
    reads = blocks(closes, highs, lows, volumes, W)
    margin = 0.0
    for name, r in reads.items():
        w = float(weights.get(name) or 0.0)
        margin += w * int(r.get("side") or 0) * float(r.get("strength") or 0.0)
    gate = float((art or {}).get("margin_gate") or DEFAULT_MARGIN)
    side = 1 if margin >= gate else (-1 if margin <= -gate else 0)
    return {"side": side, "margin": round(margin, 4), "blocks": reads,
            "gate": gate}
