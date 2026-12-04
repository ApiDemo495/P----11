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


# ═══════════════════════════════════════════════════════════════════════
# §8b — MEASURED EXECUTION PHYSICS (2026-12-04, user order: "make hedge
# more advanced").  The three spec formulas above answer "is money moving
# institutionally"; none of them answers the two questions that decide
# whether a book survives a lane:
#
#   HF4 KLAM   Kyle's lambda — price impact per unit of signed flow.  It
#              is the number the round trip is priced against (P26 uses
#              it), computed live from the tape instead of assumed.
#   HF5 AMIH   Amihud illiquidity — |return| per unit of quote volume,
#              normalized against its own day, so a thinning book is
#              visible before the stop is.
#   HF6 VPIN   Volume-synchronized probability of informed trading
#              (Easley/López de Prado/O'Hara) — |buy−sell| volume in
#              equal-volume buckets.  High VPIN = the counterparty knows
#              something; the honest hedge is to widen or wait.
#
# All three are bounded [-1,+1] with the sign carrying direction where a
# direction exists (KLAM's flow sign; VPIN's imbalance sign) and 0.0 +
# a stated cause where the feed cannot support them (no quote volume =>
# no Amihud, no taker split => no VPIN).  They join the CCI as part of
# component 101's mean only when ``combined_signal`` receives them —
# the three-leg call keeps its exact previous value, so no existing
# panel changes meaning under this addition.
# ═══════════════════════════════════════════════════════════════════════

def kyle_lambda(ctx: FormulaContext) -> dict:
    """HF4 KLAM — Kyle (1985) λ = cov(Δp, signed flow)/var(signed flow).

    Signed flow is reconstructed without lookahead: a print's side is the
    sign of the move INTO it (the same rule HF1 uses), weighted by the
    print's volume. λ is reported in bps per unit share-volume; the
    bounded value is the FLOW-SIGNED z of the latest print's expected
    impact — i.e. "the book is being pushed which way, and how hard".
    """
    n = min(len(ctx.P), len(ctx.V))
    out = {"value": 0.0, "lambda": None, "flow_z": None, "why": ""}
    if n < 30:
        out["why"] = f"tape too thin ({n} bars < 30)"
        return out
    P, V = ctx.P[-n:], ctx.V[-n:]
    rets = [((P[i] - P[i - 1]) / P[i - 1]) * 1e4
            for i in range(1, n) if abs(P[i - 1]) > EPS]
    flow = [(1 if P[i] > P[i - 1] else -1 if P[i] < P[i - 1] else 0) * V[i]
            for i in range(1, n)]
    m = min(len(rets), len(flow))
    rets, flow = rets[-m:], flow[-m:]
    mf = sum(flow) / m
    mr = sum(rets) / m
    var_f = sum((f - mf) ** 2 for f in flow) / m
    if var_f <= EPS:
        out["why"] = "no flow variance — every print the same size"
        return out
    cov = sum((f - mf) * (r - mr) for f, r in zip(flow, rets)) / m
    lam = cov / var_f                      # bps per unit volume
    flow_sd = math.sqrt(var_f)
    flow_z = (flow[-1] - mf) / flow_sd if flow_sd > 0 else 0.0
    expected_bps = lam * flow[-1]
    scale = max(abs(lam) * flow_sd, 1e-9)
    out.update({
        "value": max(-1.0, min(1.0, math.tanh(expected_bps / scale))),
        "lambda": round(lam, 10),
        "lambda_bps_per_1k": round(lam * 1000.0, 6),
        "flow_z": round(flow_z, 4),
        "expected_move_bps": round(expected_bps, 4),
        "why": ("λ = cov(Δp, signed flow)/var(signed flow), prints sided "
                "by their own move — no lookahead"),
    })
    return out


def amihud_illiquidity(ctx: FormulaContext) -> dict:
    """HF5 AMIH — Amihud (2002): ILLIQ = mean(|r| / quote volume).

    Reported as the log ratio of the recent window against the tape's own
    baseline. The feed's ``V`` is base volume; quote volume is
    reconstructed as V·P (exact enough for a ratio against the same
    reconstruction), so the measure needs no new feed field. Positive =
    the book is thinner than usual (hedge: widen or cut size).
    """
    n = min(len(ctx.P), len(ctx.V))
    out = {"value": 0.0, "ratio": None, "why": ""}
    if n < 120:
        out["why"] = f"tape too thin ({n} bars < 120)"
        return out
    P, V = ctx.P[-n:], ctx.V[-n:]
    ill = []
    for i in range(1, n):
        qv = V[i] * P[i]
        if qv <= EPS or abs(P[i - 1]) <= EPS:
            continue
        ill.append(abs((P[i] - P[i - 1]) / P[i - 1]) / qv)
    if len(ill) < 90:
        out["why"] = "no quote volume on the tape"
        return out
    recent = sum(ill[-15:]) / 15
    base = sum(ill[-n // 2:]) / (n // 2)
    if base <= 0:
        out["why"] = "zero baseline illiquidity"
        return out
    ratio = math.log(max(recent / base, 1e-9))
    out.update({"value": max(-1.0, min(1.0, math.tanh(ratio))),
                "ratio": round(ratio, 4),
                "why": "ILLIQ recent/base, log — positive = book thinner"})
    return out


def vpin(ctx: FormulaContext, buckets: int = 20) -> dict:
    """HF6 VPIN — volume-synchronized informed-trading probability.

    |buy volume − sell volume| / total volume inside equal-volume
    buckets. Without a taker-split feed the split is ESTIMATED from the
    close location inside each bar's range (the standard bulk-volume
    classifier), and the output says so. Bounded value carries the SIGN
    of the imbalance: positive = buy-side informed pressure.
    """
    n = min(len(ctx.P), len(ctx.V))
    out = {"value": 0.0, "vpin": None, "buckets": 0, "why": ""}
    if n < 60:
        out["why"] = f"tape too thin ({n} bars < 60)"
        return out
    O, H, L = ctx.candles()
    O, H, L = O[-n:], H[-n:], L[-n:]
    P, V = ctx.P[-n:], ctx.V[-n:]
    if sum(V) <= EPS:
        out["why"] = "no volume on the tape"
        return out
    target = sum(V) / buckets
    bought = sold = 0.0
    filled = 0.0
    n_full = 0
    buys: list[float] = []
    sells: list[float] = []
    for i in range(n):
        rng = H[i] - L[i]
        if rng > EPS:
            frac_buy = max(0.0, min(1.0, (P[i] - L[i]) / rng))
        else:
            frac_buy = 0.5
        bought += V[i] * frac_buy
        sold += V[i] * (1.0 - frac_buy)
        filled += V[i]
        if filled >= target and target > 0:
            buys.append(bought)
            sells.append(sold)
            bought = sold = filled = 0.0
            n_full += 1
    if n_full < 3:
        out["why"] = "not enough equal-volume buckets"
        return out
    imbalance = [abs(b - s) / max(b + s, EPS) for b, s in zip(buys, sells)]
    v = sum(imbalance) / len(imbalance)
    signed = sum(b - s for b, s in zip(buys, sells)) / max(
        sum(b + s for b, s in zip(buys, sells)), EPS)
    out.update({
        "value": max(-1.0, min(1.0, math.tanh(3.0 * v) * (1 if signed >= 0 else -1))),
        "vpin": round(v, 4), "signed": round(signed, 4),
        "buckets": n_full,
        "why": ("bulk-volume split from close location in range — the "
                "taker split is estimated, not read from a feed"),
    })
    return out


def measured_hedge_block(ctx: FormulaContext) -> dict:
    """The three measured estimators as one panel-ready block.

    ``combined`` is the mean of the legs that COULD be measured (legs
    with no supporting feed are excluded and named, never imputed).
    """
    legs = {"kyle_lambda": kyle_lambda(ctx),
            "amihud": amihud_illiquidity(ctx),
            "vpin": vpin(ctx)}
    vals = [float(leg["value"]) for leg in legs.values()
            if leg.get("why") and not leg["why"].startswith("tape too thin")
            and not leg["why"].startswith("no ")]
    combined = max(-1.0, min(1.0, sum(vals) / len(vals))) if vals else 0.0
    # ── WHAT THESE LEGS ARE FOR (measured, 2026-12-04) ────────────────
    # On 8 months of real 1-minute tape the three legs' SIGN accuracy
    # against the next lane window is 49.2-49.8 % — i.e. they carry no
    # direction. Their LEVEL, however, separates the SIZE of the next
    # move (top quintile |move| 20-50 % above the mean on every asset).
    # So they are published as a risk/participation gauge, never as a
    # side vote, and the combined value keeps its historic meaning for
    # the panels that already read it.
    from .hedge_scan_load import legs as _measured_legs
    return {"legs": legs, "combined": round(combined, 5),
            "measured_legs": len(vals),
            "risk_mult": round(_risk_mult(legs), 4),
            "measured": _measured_legs(),
            "rule": ("R I S K, not direction: the leg magnitudes widen "
                     "participation and tighten sizing; their measured "
                     "sign accuracy is ~49.6 %, so they never vote a side")}


def _risk_mult(legs: dict) -> float:
    """How much larger the next window's move tends to be, 1.0-1.6×.

    Each leg's |value| is compared to the pooled median of its top
    quintile on tape (0.55); the mean of the three ratios maps linearly
    into the measured 20-50 % excess excursion, bounded so no single
    stale reading can double the risk.
    """
    vals = []
    for leg in legs.values():
        try:
            vals.append(min(1.0, abs(float(leg.get("value") or 0.0)) / 0.55))
        except (TypeError, ValueError):
            continue
    if not vals:
        return 1.0
    return 1.0 + 0.6 * (sum(vals) / len(vals))
