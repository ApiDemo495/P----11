"""Part-3 R:R-specialized routing — per-ratio walk-forward side flips.

The shipped engine flips a (source, tf) cell's published side when the
cell's TRAIN-side raw record earns it (app/meta_label: N_MIN settled
outcomes, raw win rate below WR_MAX).  That flip is R-agnostic: the
engine publishes one side and the harnesses settle it at 1:1 / 1.5:1 /
2:1.

This helper makes the SAME mechanism R-aware for the acceptance
harnesses: one ring set PER RATIO, fed only by that ratio's TRAIN-side
outcomes, deciding that ratio's side before it settles (zero lookahead —
the ring sees only outcomes already settled).  Constants mirror
app.meta_label exactly (N_MIN, WR_MAX, per-cell cap, exponential decay
τ), so a cell must measurably LOSE at a ratio before that ratio's side
is mirrored.  Abstentions stay zero: a flip only changes the side.

Usage (walk-forward, per ratio):

    rr = RROuter()
    side = rr.side(R, key, base_side)      # decide with the ring state
    win, bps, _ = settle(entry, side, sl, R, path)
    if train:
        rr.observe(R, key, raw_win)        # raw = unflipped outcome
"""
from __future__ import annotations

import math
from collections import deque

from app.meta_label import MAX_ROWS, N_MIN, WR_MAX

#: mirrors app.meta_label.DECAY_TAU
DECAY_TAU = 500.0


class RROuter:
    """Per-ratio (feed-scope-free, in-memory) cell rings + flip rule."""

    def __init__(self) -> None:
        self._rings: dict[tuple[float, str, str], deque] = {}
        self.flips = 0

    def _ring(self, r: float, key: tuple[str, str]) -> deque:
        return self._rings.setdefault(
            (float(r), key[0], key[1]), deque(maxlen=MAX_ROWS))

    def stats(self, r: float, key: tuple[str, str]) -> tuple[int, float]:
        ring = self._rings.get((float(r), key[0], key[1]))
        if not ring:
            return 0, 0.5
        n = len(ring)
        num = den = 0.0
        for i, x in enumerate(ring):
            w = math.exp(-(n - 1 - i) / DECAY_TAU)
            num += w * x
            den += w
        return n, (num / den if den > 0 else 0.5)

    def should_flip(self, r: float, key: tuple[str, str]) -> bool:
        n, wr = self.stats(r, key)
        return bool(n >= N_MIN and wr < WR_MAX)

    def side(self, r: float, key: tuple[str, str], base_side: int) -> int:
        """The side this ratio ships (mirrored when the ring says so)."""
        if base_side not in (1, -1):
            return base_side
        if self.should_flip(r, key):
            self.flips += 1
            return -base_side
        return base_side

    def observe(self, r: float, key: tuple[str, str], raw_win: bool) -> None:
        """Record the RAW (unflipped) outcome for this ratio's ring."""
        self._ring(r, key).append(1.0 if raw_win else 0.0)
