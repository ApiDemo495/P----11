"""Bridge from the audit harness to the SHIPPED app modules.

Everything here runs the repository's own code (``app.formulas``,
``app.emotion``, ``app.hedgefund``, ``app.tracer``, ``app.physics``) on
real tape slices — no reimplementations, no synthetic inputs.  Missing
live-only state (news feed, order book, funding archive, brains) is
passed as honest empty/absent state, exactly as any kline replay must.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.models import FormulaContext


# ───────────────────────────── context builder ─────────────────────────
def build_ctx(symbol: str, tf: str, tape: Any, i: int, *, W: int,
              hist: Any, others_tapes: dict | None = None) -> FormulaContext:
    """FormulaContext over bars ``[i-W, i]`` of the real tape (causal)."""
    lo = max(0, i - W)
    T = tape.t[lo:i + 1]
    others: dict[str, tuple[list[int], list[float]]] = {}
    if others_tapes:
        for s2, ot in others_tapes.items():
            if s2 == symbol:
                continue
            idx = np.searchsorted(ot.t, T, side="right") - 1
            idx = np.clip(idx, 0, len(ot.t) - 1)
            others[s2] = (list(T), [float(x) for x in ot.c[idx]])
    return FormulaContext(
        symbol=symbol, tf=tf, W=int(W),
        P=[float(x) for x in tape.c[lo:i + 1]],
        V=[float(x) for x in tape.v[lo:i + 1]],
        T=[int(x) for x in T],
        hist=hist, others=others,
        O=[float(x) for x in tape.o[lo:i + 1]],
        H=[float(x) for x in tape.h[lo:i + 1]],
        L=[float(x) for x in tape.l[lo:i + 1]],
        funding=None,
    )


# ───────────────────────────── Math module ─────────────────────────────
def math_values(ctx: FormulaContext) -> dict[int, float]:
    """app.formulas.compute_all with GRC-style recording (causal rings)."""
    from app.formulas import compute_all
    return compute_all(ctx, record=True)


# ───────────────────────────── Hedge module ────────────────────────────
def hedge_values(ctx: FormulaContext) -> dict[str, float]:
    """HF1 IFR, HF2 DPAD, HF3 SMDI, and the combined CCI component 101.

    HF3 needs the brain's retail-hormone signal; on a kline replay no
    brain feed exists, so ``h_signal_avg = 0.0`` (honest zero, never an
    imputed value).
    """
    from app import hedgefund as HF
    out: dict[str, float] = {}
    try:
        r1 = HF.institutional_flow(ctx)
        ifr = float(r1.get("value", 0.0))
    except Exception:
        ifr = 0.0
    try:
        r2 = HF.dark_pool_flow(ctx)
        dpad = float(r2.get("value", 0.0))
    except Exception:
        dpad = 0.0
    try:
        smdi = float(HF.smart_money_divergence(ifr, 0.0))
    except Exception:
        smdi = 0.0
    out["IFR"] = ifr
    out["DPAD"] = dpad
    out["SMDI"] = smdi
    out["COMBINED"] = float(HF.combined_signal(ifr, dpad, smdi))
    return out


# ───────────────────────────── tracer (hedge rotation) ─────────────────
class _TracerState:
    __slots__ = ("closes", "volumes")

    def __init__(self, closes: list[float], volumes: list[float]):
        self.closes = closes
        self.volumes = volumes


class _TracerFeed:
    def __init__(self, states: dict):
        self.states = states


def tracer_value(tape: Any, others_tapes: dict, i: int) -> float | None:
    """Shipped hedge_flow_tracer on a replayed tape window (causal)."""
    from app.tracer import hedge_flow_tracer
    try:
        t_i = int(tape.t[i])
        states = {}
        all_tapes = {tape.symbol: tape}
        all_tapes.update(others_tapes)
        for s2, tp2 in all_tapes.items():
            idx = int(np.searchsorted(tp2.t, t_i, side="right")) - 1
            if idx < 0:
                continue
            lo = max(0, idx - 89)
            states[s2] = _TracerState(
                [float(x) for x in tp2.c[lo:idx + 1]],
                [float(x) for x in tp2.v[lo:idx + 1]])
        feed = _TracerFeed(states)
        val, _detail = hedge_flow_tracer(feed, tape.symbol, ref="BTC")
        return float(val)
    except Exception:
        return None


# ───────────────────────────── Physics module ──────────────────────────
def collect_physics(physics: Any, symbol: str, tf: str, ctx: FormulaContext,
                    *, atr: float, raws: dict[int, float], cci_ref: float,
                    long_closes: dict[str, list[float]],
                    hist: Any) -> dict[str, float]:
    """P1..P21 + UFP from the shipped PhysicsSystem.evaluate (record=True)."""
    from app.formulas import compute_all
    weights = physics._weights(symbol, tf)
    out = physics.evaluate(
        symbol, tf, ctx,
        atr=atr, raws=raws, cci_ref=cci_ref,
        long_closes=long_closes, news_minutes={},
        weights=weights,
        recompute=lambda cc: compute_all(cc, record=False),
        hist=hist, record=True,
    )
    res = {f"P{p}": float(v) for p, v in (out.get("values") or {}).items()}
    ufp = out.get("ufp") or {}
    res["UFP"] = float(ufp.get("value", 0.0))
    return res
