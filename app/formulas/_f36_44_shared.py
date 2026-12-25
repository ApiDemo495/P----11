"""Shared pure helpers for F36-F44 formulas."""
from __future__ import annotations
import math
EPS = 1e-12


def _px(ctx) -> list[float]:
    return list(getattr(ctx, "P", []) or [])


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if x != x:
        return 0.0
    return lo if x < lo else (hi if x > hi else x)


def _sma(xs: list[float], n: int) -> float | None:
    if n <= 0 or len(xs) < n:
        return None
    seg = xs[-n:]
    return sum(seg) / n


def _ret(xs: list[float], n: int) -> float | None:
    if n <= 0 or len(xs) <= n or xs[-n - 1] <= 0:
        return None
    return xs[-1] / xs[-n - 1] - 1.0


def _stdev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _diffs(xs: list[float]) -> list[float]:
    return [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]


def _z_move(r: float, vol: float) -> float:
    """Vol-normalised move, with an explicit zero-vol case.

    A perfectly linear tape has zero diff-stdev, and dividing by it
    silently returns 0 — which reads as "no signal" exactly when the
    signal is strongest.  With no noise, a non-zero move IS a trend, so
    map it to the +/-1 rail instead of to zero.
    """
    if vol > 1e-12:
        return r / vol
    if r > 1e-12:
        return 3.0
    if r < -1e-12:
        return -3.0
    return 0.0


def _minute_series(ctx, n: int) -> list[float]:
    """Resample the context to ~n evenly spaced samples (cheap + honest)."""
    P = _px(ctx)
    if len(P) <= n or n <= 1:
        return P
    step = len(P) / float(n)
    return [P[min(len(P) - 1, int(i * step))] for i in range(n)]

