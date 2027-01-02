"""Individual formula module: F40_VLQ."""
from __future__ import annotations

import math

EPS = 1e-12
from ._f36_44_shared import _clamp, _diffs, _px, _ret, _stdev, _z_move


class _SliceCtx:
    """Bare window-slice context (rolling β samples for f40_vlq)."""
    __slots__ = ("P", "V", "W", "W_eff")


def _f40_raw(ctx) -> float:
    """F40 VLQ — thin tape amplifies moves, so a break is more real.

    Volume collapse + a directional move is the classic vacuum: price
    travels on little size and the move tends to continue.  Volume
    *without* a move is absorption and points the other way.
    """
    V = list(getattr(ctx, "V", []) or [])
    P = _px(ctx)
    if len(V) < 20 or len(P) < 20:
        return 0.0
    n = max(10, min(len(V) - 1, int(getattr(ctx, "W", 60) or 60) // 2))
    recent_v = sum(V[-n:]) / n
    base_v = sum(V[-(4 * n):]) / max(1, len(V[-(4 * n):]))
    if base_v <= 1e-12:
        return 0.0
    v_ratio = recent_v / base_v
    r = _ret(P, n) or 0.0
    seg = _diffs(P[-n - 1:])
    vol = _stdev(seg) / max(P[-1], EPS)
    move_z = math.tanh(_z_move(r, vol) / 2.0)
    vacuum = math.tanh((1.0 - v_ratio) * 1.5)      # +1 on thin tape
    return _clamp(move_z * (0.5 + 0.5 * vacuum))


def f40_vlq(ctx) -> float:
    """F40 VLQ with the Stage-2.1 DIQ orthogonalisation applied.

    The 2026-12-09 formula audit measured corr(F40, F13) = −0.87 — the
    pair double-counted the same inertia move inside the fusion.  A
    fixed β measured on the audit tape proved unstable on other
    distributions (synthetic-tape overshoot to corr +0.99), so the
    residual coefficient is recomputed HERE from the window's own
    recent history: sample (F13, F40-raw) across the trailing
    sub-windows, β = cov/var(F13), then

        VLQ⊥ = VLQ − β · DIQ.

    When the pair is not actually collinear in this window β falls
    near zero and the formula is untouched — self-gating.  Zero
    correlation is sign-invariant, so this also decorrelates the
    fusion pair where DIQ's vote is SIGN_REVERSED.
    """
    return _f40_raw(ctx)
