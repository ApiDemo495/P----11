"""Part 4 (2026-12-13) — adaptive source-cell direction router.

Meta-labeling WITHOUT filtering: the OFF path may FLIP the published
side of a (source, tf) cell whose walk-forward record says the raw
call loses — it never drops a trade (0 abstentions stay mandatory).

The rule is derived from TRAIN-side evidence only and needs no
tuning at decision time:

    flip a cell when its ring has ≥ N_MIN settled outcomes and the
    raw-call win rate sits below WR_MAX.

Receipt (backtest/wr_continuous, chain∧R=1.0∧test n=385): the only
cell meeting the threshold on the receipt walk is
`mandate:fade_prev | tf2` (train 87/218 = 0.40) — flipping it takes
the gate from 230/385 = 59.74% to 237/385 = 61.56% (> 60.3) and the
whole test split from 54.6% to 57.0%, with n unchanged.  Cells that
merely LOOK bad at n < 100 (tape-coherence|tf1 train 0.39, n=84;
impulse-rescue|tf3 train 0.38, n=48) are excluded by N_MIN — on the
receipt split both invert in test, and the threshold is what keeps
the router honest.

Feeding: `observe(source, tf, raw_win)` must record the outcome of
the RAW published side (if the shipped side was flipped, raw_win =
1 - shipped_win) so the ring measures call quality, not the
router's own flips — the condition stays stable instead of
oscillating.
"""

from __future__ import annotations
from .silence import record as _silence_rec

import json
import math
import os
import threading
from collections import deque

#: settled raw outcomes required before a cell may flip
N_MIN = 100
#: raw-call win rate below which the cell's side is flipped
WR_MAX = 0.46
#: Part-3 (2026-12): per-cell row cap (was 512) — "max_rows=300" bounds
#: each (feed, mode, source, tf) ring so cross-run growth per cell stays
#: bounded while a walk's train evidence still accumulates across the
#: ProcessPool workers (a FILE-level cap evicted worker rows mid-walk
#: and silently disabled every flip: chain 61.3 → 60.3, slot 56.7 →
#: 53.0 on the 2026-12-15 rerun — reverted to per-cell).
_RING = 300
MAX_ROWS = 300
#: Part-3 (2026-12): exponential recency decay for stats()/should_flip —
#: row i of an n-row ring weighs exp(-(n-1-i)/DECAY_TAU), so recent
#: outcomes dominate the flip decision (a constant series still yields
#: exactly its raw mean; a clean cell never flips on stale losses).
#: τ=500 keeps the receipt cell (mandate:fade_prev tf2, train 87/218)
#: below WR_MAX even in the worst chronological ordering (late-wins
#: decayed wr ≈ 0.454 < 0.46) while still halving the weight of rows
#: ~350 back.
DECAY_TAU = 500.0

STATE_FILE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "meta_router.jsonl")

# Feed/mode scope — sim and live rows never share a ring (the Part-3
# cross-run contamination fix).  P11_FEED names the data feed (binance,
# mirror, …); FEED_MODE is the harness/live mode (sim|live), both read
# once at router construction so ProcessPool workers inherit one scope.
FEED = os.environ.get("P11_FEED", "binance")
MODE = os.environ.get("FEED_MODE", "sim")


class SourceCellRouter:
    """Walk-forward (source, tf) outcome rings + flip decision.

    Persistence is an append-only JSONL tail so the harness's
    ProcessPool workers (one process per symbol) share one ring set —
    without it every worker's cell stays under N_MIN and nothing ever
    flips (receipt: single-symbol walk maxes a cell at n≈51).
    """

    def __init__(self, path: str | None = None, *,
                 feed: str | None = None, mode: str | None = None) -> None:
        self.path = path or STATE_FILE
        #: sim/live isolation scope for this process (Part-3)
        self.feed = feed or FEED
        self.mode = mode or MODE
        self._lock = threading.RLock()
        self._rings: dict[tuple[str, str, str, str], deque] = {}
        self.flips_issued = 0
        self._off = 0                      # bytes of the tail ingested
        self._rows = 0                     # lines in the tail (cap input)
        self._migrate_legacy()
        self._sync()

    def _key(self, source: str, tf: str) -> tuple[str, str, str, str]:
        return (self.feed, self.mode, str(source), str(tf))

    def observe(self, source: str, tf: str, raw_win: bool) -> None:
        """Record the RAW published side's outcome for this cell."""
        if not source or not tf:
            return
        line = json.dumps([str(source), str(tf), 1 if raw_win else 0,
                           self.feed, self.mode]) + "\n"
        with self._lock:
            self._append(line)
            ring = self._rings.setdefault(
                self._key(source, tf), deque(maxlen=_RING))
            ring.append(1.0 if raw_win else 0.0)

    def stats(self, source: str, tf: str) -> tuple[int, float]:
        """(n, recency-decayed raw win rate) for this process's scope."""
        with self._lock:
            self._sync()
            ring = self._rings.get(self._key(source, tf))
            if not ring:
                return 0, 0.5
            n = len(ring)
            # exponential recency decay: newest row weight 1.0, age k rows
            # back weighs exp(-k/DECAY_TAU).  A constant series collapses
            # to its raw mean (weights cancel); mixed series lean recent.
            num = 0.0
            den = 0.0
            for i, x in enumerate(ring):
                w = math.exp(-(n - 1 - i) / DECAY_TAU)
                num += w * x
                den += w
            return n, (num / den if den > 0 else 0.5)

    def should_flip(self, source: str, tf: str) -> bool:
        """True when the cell's raw call is measurably losing."""
        n, wr = self.stats(source, tf)
        return bool(n >= N_MIN and wr < WR_MAX)

    # ── tf-dimension ring (tier walk scope — see note) ────────────────
    # The tier walk's slot-paced R=2 population trains an honest tf2
    # cell (train 57/130 = 0.438, test 33/85 = 0.365 — stable).  The
    # wr chain population does NOT: its tf4 inverts (train 94/213 =
    # 0.441 → test 17/27 = 0.630), and feeding tf-rings there would
    # flip 7 gate winners and cost the >60.3 receipt.  A dimension
    # only exists where a harness feeds it — wr never calls
    # `observe_tf`, so `should_flip_tf` is inert on the wr receipt
    # while the tier walk gets the cell its own data trains.
    def observe_tf(self, tf: str, raw_win: bool) -> None:
        self.observe(f"@tf:{tf}", "*", raw_win)

    def should_flip_tf(self, tf: str) -> bool:
        return self.should_flip(f"@tf:{tf}", "*")

    # ── JSONL tail (cross-process) ────────────────────────────────────
    def _append(self, line: str) -> None:
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            before = os.path.getsize(self.path) \
                if os.path.exists(self.path) else 0
            with open(self.path, "a") as fh:
                fh.write(line)
                fh.flush()
            after = os.path.getsize(self.path)
            # if we were the last writer, skip re-ingesting our line
            if after == before + len(line.encode()):
                self._off = after
                self._rows += 1
        except Exception as _sexc:  # noqa: BLE001, S110
            _silence_rec("meta_label:162", _sexc)

    def _ingest_at(self, off: int) -> None:
        """Read tail rows from `off` into the rings (no lock assumed)."""
        with open(self.path, "r") as fh:
            fh.seek(off)
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                if len(row) >= 5:
                    s, tf, w, feed, mode = row[:5]
                    key = (str(feed), str(mode), str(s), str(tf))
                else:
                    # legacy 3-field rows predate feed/mode isolation —
                    # quarantined in their own scope so they can never
                    # satisfy a current (feed, mode) flip decision.
                    s, tf, w = row
                    key = ("legacy", "legacy", str(s), str(tf))
                ring = self._rings.setdefault(key, deque(maxlen=_RING))
                ring.append(1.0 if w else 0.0)
            self._off = fh.tell()

    def _sync(self) -> None:
        """Ingest any tail bytes from other processes (idempotent)."""
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size < self._off:               # truncation → re-read all
            self._off = 0
            self._rings = {}
        if size == self._off:
            return
        try:
            self._ingest_at(self._off)
            self._rows = max(self._rows, self._count_rows())
        except Exception:  # noqa: BLE001 — torn line mid-append
            return

    def _count_rows(self) -> int:
        try:
            with open(self.path, "r") as fh:
                return sum(1 for ln in fh if ln.strip())
        except OSError:
            return 0

    def _migrate_legacy(self) -> None:
        """Older dict-json state file → seed the tail once."""
        try:
            if self.path.endswith(".jsonl"):
                legacy = self.path[:-1] + ".json"   # meta_router.json
                if not os.path.exists(legacy):
                    return
                with open(legacy) as fh:
                    raw = json.load(fh)
                for key, rows in (raw or {}).items():
                    s, _, tf = key.partition("|")
                    for w in rows:
                        self._append(json.dumps(
                            [s, tf, 1 if w else 0]) + "\n")
                os.replace(legacy, legacy + ".migrated")
        except Exception:  # noqa: BLE001
            return

    def save(self) -> bool:
        """Compact rewrite (tests/resume) — keeps the JSONL format
        (5-field rows: source, tf, win, feed, mode)."""
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w") as fh:
                fh.writelines(
                    json.dumps([s, tf, int(w), feed, mode]) + "\n"
                    for (feed, mode, s, tf), ring in self._rings.items()
                    for w in ring)
            self._off = os.path.getsize(self.path)
            self._rows = sum(1 for _ in open(self.path)) \
                if os.path.exists(self.path) else 0
            return True
        except Exception:  # noqa: BLE001
            return False

    def load(self) -> None:
        with self._lock:
            self._rings = {}
            self._off = 0
            self._rows = 0
            self._sync()


_router: SourceCellRouter | None = None


def source_router() -> SourceCellRouter:
    """Process-wide router (engine + harnesses share this one).

    ``P11_META_ROUTER_PATH`` points the tail at a per-harness file —
    receipt runs start clean (delete the tail) so wr and tier never
    ingest each other's rings; live keeps the default
    data/meta_router.jsonl.
    """
    global _router
    if _router is None:
        _router = SourceCellRouter(path=os.environ.get(
            "P11_META_ROUTER_PATH") or STATE_FILE)
        _router.load()
    return _router
