"""Section 8 — Hedge Fund and Dark Pool formulas.

HF1  IFR  Institutional Flow Reconstruction  in [-1, +1]
HF2  DPAD Dark Pool Accumulation/Distribution in [-1, +1]
HF3  SMDI Smart Money Divergence Index      in [-1, +1]

The three feed the CCI through ONE combined component (id 101) whose initial
weight is exactly 0.08 — Section 8: "Their initial combined weight is 0.08
(8% of total CCI)".  The combination is the plain mean of the three bounded
signals (the spec fixes the combined weight but not the mixer; mean keeps the
result inside [-1, +1] and is documented in the README).
"""
from __future__ import annotations

import math

from .models import FormulaContext

EPS = 1e-12


def institutional_flow(ctx: FormulaContext) -> dict:
    """HF1 IFR.

    A minute is *institutional* when V(i) > 3 * avg(V) AND the price move is
    below 1 * avg(move) (large volume, controlled impact = algorithmic
    execution).  Classification: close > open with the close in the upper 30%
    of the range -> buy; close < open with the close in the lower 30% -> sell.
    V_inst(i) = V(i) * (1 - |close - open| / (high - low + eps)) with
    exp(-0.05 * age) recency weights.
    """
    n = min(len(ctx.P), len(ctx.V))
    out = {"value": 0.0, "buy": 0.0, "sell": 0.0, "total": 0.0, "events": 0}
    if n < 10:
        return out
    P, V = ctx.P[-n:], ctx.V[-n:]
    O, H, L = ctx.candles()
    O, H, L = O[-n:], H[-n:], L[-n:]
    vols = [v for v in V[:-1]]
    avg_v = sum(vols) / len(vols) if vols else 0.0
    moves = [abs(P[i] - P[i - 1]) for i in range(1, len(P))]
    avg_move = sum(moves) / len(moves) if moves else 0.0
    if avg_v <= 0:
        return out

    buy = sell = 0.0
    events = 0
    for i in range(1, len(P)):
        if V[i] <= 3.0 * avg_v or abs(P[i] - P[i - 1]) >= 1.0 * avg_move:
            continue
        rng = H[i] - L[i]
        if rng <= EPS:
            continue
        v_inst = V[i] * (1.0 - abs(P[i] - O[i]) / (rng + EPS))
        upper = P[i] >= L[i] + 0.7 * rng      # close in upper 30% of range
        lower = P[i] <= L[i] + 0.3 * rng      # close in lower 30% of range
        age = (len(P) - 1 - i)                # minutes ago
        w = math.exp(-0.05 * age)
        if P[i] > O[i] and upper:
            buy += v_inst * w
            events += 1
        elif P[i] < O[i] and lower:
            sell += v_inst * w
            events += 1
    total = buy + sell
    out.update({
        "value": math.tanh((buy - sell) / (total + EPS)),
        "buy": buy, "sell": sell, "total": total, "events": events,
    })
    return out


def dark_pool_flow(ctx: FormulaContext) -> dict:
    """HF2 DPAD.

    Dark-pool print: V(i) > 5 * avg(V) AND |r(i)| < 0.3 * sigma_returns.
    Classification uses the NEXT 3 minutes: cumulative return > 0 ->
    accumulation, < 0 -> distribution.  A_dark / D_dark = count * average
    volume of those events.
    """
    n = min(len(ctx.P), len(ctx.V))
    out = {"value": 0.0, "accumulation": 0.0, "distribution": 0.0,
           "prints": 0}
    if n < 12:
        return out
    P, V = ctx.P[-n:], ctx.V[-n:]
    vols = V[:-1]
    avg_v = sum(vols) / len(vols) if vols else 0.0
    rets = [(P[i] - P[i - 1]) / P[i - 1] for i in range(1, len(P))
            if abs(P[i - 1]) > EPS]
    if len(rets) < 6:
        return out
    mu = sum(rets) / len(rets)
    sigma = math.sqrt(sum((r - mu) ** 2 for r in rets) / len(rets))
    if avg_v <= 0 or sigma <= EPS:
        return out

    acc_vols: list[float] = []
    dist_vols: list[float] = []
    # ── NO LOOKAHEAD (fixed 2026-11-26) ────────────────────────────────
    # This used to classify every print by P[i + 3], i.e. by the price
    # THREE MINUTES IN THE FUTURE relative to the print being classified.
    # Whatever edge that produced was unearnable — the engine evaluates at
    # the last bar, where P[i + 3] does not exist — so the signal the LIVE
    # path could compute was a different (and, measured, near-inverted)
    # quantity from the one the walk-forward scorecard was grading.
    # Classification now uses only information available AT the print: the
    # prior 3 minutes' drift relative to the print's own size. It is a
    # weaker claim, and it is the only one the app can actually act on.
    for i in range(3, len(P) - 1):
        r = (P[i] - P[i - 1]) / P[i - 1] if abs(P[i - 1]) > EPS else 0.0
        if not (V[i] > 5.0 * avg_v and abs(r) < 0.3 * sigma):
            continue
        prior = (P[i] - P[i - 3]) / P[i - 3] if abs(P[i - 3]) > EPS else 0.0
        # a quiet print that followed a DOWN move is accumulation (the tape
        # was sold into without the price giving way), and vice versa
        if prior < 0:
            acc_vols.append(V[i])
        elif prior > 0:
            dist_vols.append(V[i])

    a_dark = (len(acc_vols) * (sum(acc_vols) / len(acc_vols))
              if acc_vols else 0.0)
    d_dark = (len(dist_vols) * (sum(dist_vols) / len(dist_vols))
              if dist_vols else 0.0)
    out.update({
        "value": math.tanh((a_dark - d_dark) / (a_dark + d_dark + EPS)),
        "accumulation": a_dark, "distribution": d_dark,
        "prints": len(acc_vols) + len(dist_vols),
    })
    return out


def smart_money_divergence(ifr: float, h_signal_avg: float) -> float:
    """HF3 SMDI = tanh((IFR - retail_flow) / 2) where retail_flow is the
    NEGATIVE of the average brain hormone signal (the brain simulates retail
    emotions and its hormone signal is contrarian)."""
    retail_flow = -h_signal_avg
    return math.tanh((ifr - retail_flow) / 2.0)


def combined_signal(ifr: float, dpad: float, smdi: float) -> float:
    """Single CCI component (id 101) = mean of the three bounded signals."""
    return max(-1.0, min(1.0, (ifr + dpad + smdi) / 3.0))


# ══════════════════════════════════════════════════════════════════════════
# HF4–HF6 — THE MEASURED ADDITIONS (2026-12-04)
# ══════════════════════════════════════════════════════════════════════════
# HF1–HF3 read the tape for footprints. None of them tells you whether the
# footprint is INFORMATIVE, and a mean of three bounded signals cannot either
# — on a random tape the mean of three near-zero numbers is still a number,
# and the CCI gives it 8 % of the vote. These three add the missing tests.
# All are diagnostic-first: they are published beside the combined signal and
# only ever *scale* it (never flip it), so no existing weight changes.

def kyle_lambda(P: list[float], V: list[float], *, lookback: int = 120) -> dict:
    """HF4 — price impact per unit of signed volume (Kyle 1985).

    λ = cov(Δp, signed flow)/var(signed flow); a LARGE λ on a tape means
    orders move price (thin book, informed flow), a small λ means the book
    absorbs size. ``amihud`` is the return-per-volume companion, and
    ``r2`` says how much of the return the flow actually explains — a
    footprint with low R² is a story, not a measurement.
    """
    n = min(len(P), len(V), int(lookback))
    if n < 24:
        return {"ok": False, "reason": f"needs >= 24 bars, had {n}"}
    p = [float(x) for x in P[-n:]]
    v = [float(x) for x in V[-n:]]
    rets, flow = [], []
    for i in range(1, n):
        if p[i - 1] <= 0:
            continue
        d = p[i] - p[i - 1]
        rets.append(d / p[i - 1])
        flow.append(math.copysign(v[i], d) if d else 0.0)
    if len(rets) < 20:
        return {"ok": False, "reason": "not enough usable bars"}
    mf = sum(flow) / len(flow)
    mr = sum(rets) / len(rets)
    var_f = sum((f - mf) ** 2 for f in flow) / len(flow)
    if var_f <= EPS:
        return {"ok": False, "reason": "zero flow variance"}
    cov = sum((flow[i] - mf) * (rets[i] - mr) for i in range(len(flow))) / len(flow)
    lam = cov / var_f
    b = lam
    resid = [rets[i] - (mr + b * (flow[i] - mf)) for i in range(len(rets))]
    var_r = sum((r - mr) ** 2 for r in rets) / len(rets)
    r2 = 1.0 - (sum(x * x for x in resid) / len(resid)) / var_r if var_r > EPS else 0.0
    gross = sum(abs(f) for f in flow)
    amihud = (sum(abs(rets[i]) for i in range(len(rets))) / gross * 1e9
              if gross > EPS else 0.0)
    # λ in bps of price per 1 % of average volume: readable, comparable
    avg_v = sum(v) / len(v) if v else 0.0
    lam_bps = lam * 1e4 * (0.01 * avg_v) if avg_v > 0 else 0.0
    return {"ok": True, "kyle_lambda": lam, "lambda_bps_per_1pct_vol": round(lam_bps, 6),
            "amihud": round(amihud, 6), "r2": round(max(0.0, min(1.0, r2)), 4),
            "n": len(rets),
            "reading": ("impactful book — size moves price" if lam_bps > 1.0
                        else "deep book — size is absorbed"),
            "derivation": ("λ = cov(Δp/p, signed V)/var(signed V); Amihud = "
                           "mean|r|/Σ|flow| × 1e9; R² of r ~ flow")}


def footprint_credibility(signal: float, P: list[float], V: list[float],
                          *, lookback: int = 120) -> dict:
    """HF5 — is the footprint's SIZE statistically distinguishable from 0?

    The same sign-flip permutation test the emotion layer uses, applied to
    the flow the footprint was built from. ``credibility`` in [0,1] scales
    the HF component (never flips it): 0 means the footprint is inside the
    noise, 1 means it survives.
    """
    try:
        from . import adv_stats as _st
    except Exception:                                   # pragma: no cover
        return {"ok": False, "reason": "adv_stats unavailable"}
    n = min(len(P), int(lookback))
    if n < 24:
        return {"ok": False, "reason": f"needs >= 24 bars, had {n}"}
    p = [float(x) for x in P[-n:]]
    test = _st.permutation_drift(p, n_perm=200)
    if not test.get("ok"):
        return {"ok": False, "reason": test.get("reason") or "unavailable"}
    pv = float(test.get("p_perm") or 1.0)
    cred = max(0.0, min(1.0, 1.0 - pv / 0.20))
    return {"ok": True, "p_perm": round(pv, 4), "credibility": round(cred, 4),
            "signal": round(float(signal), 6),
            "effective_signal": round(float(signal) * cred, 6),
            "reading": ("footprint survives the noise test" if cred > 0.5
                        else "footprint is inside the noise band"),
            "note": ("scales the HF component ONLY — the CCI sign is decided "
                     "by the chain, never by this")}


def flow_concentration(V: list[float], *, top: int = 3) -> dict:
    """HF6 — how much of the window's volume sits in its biggest bars.

    A footprint built from 3 prints out of 120 is a different claim from one
    built from 60, and the plain mean of HF1–HF3 cannot tell them apart.
    ``herfindahl`` = Σ(share²) (1 = one bar did everything), ``top_share`` =
    the largest ``top`` bars' share of the total.
    """
    v = [float(x) for x in (V or []) if x is not None and float(x) >= 0]
    if len(v) < 12:
        return {"ok": False, "reason": f"needs >= 12 bars, had {len(v)}"}
    tot = sum(v)
    if tot <= EPS:
        return {"ok": False, "reason": "zero volume in the window"}
    shares = sorted((x / tot for x in v), reverse=True)
    hhi = sum(s * s for s in shares)
    top_share = sum(shares[:max(1, int(top))])
    return {"ok": True, "herfindahl": round(hhi, 5),
            "top_share": round(top_share, 4), "bars": len(v),
            "effective_bars": round(1.0 / hhi, 2) if hhi > 0 else None,
            "reading": ("concentrated — a few prints own the window"
                        if hhi > 0.15 else "distributed — many bars contribute")}


def measured_block(ifr: float, dpad: float, smdi: float, combined: float,
                   P: list[float], V: list[float]) -> dict:
    """HF4–HF6 in one dict, plus the footprint-scaled combined signal.

    The scaled number is published as ``combined_measured``; nothing in the
    engine reads it unless a caller asks for it, so the shipped CCI weight
    and every existing test are unchanged.
    """
    lam = kyle_lambda(P, V)
    cred = footprint_credibility(combined, P, V)
    conc = flow_concentration(V)
    return {
        "kyle": lam,
        "credibility": cred,
        "concentration": conc,
        "combined": round(float(combined), 6),
        "combined_measured": cred.get("effective_signal"),
        "source": ("HF4 Kyle λ + Amihud, HF5 sign-permutation credibility, "
                   "HF6 Herfindahl volume concentration"),
    }
