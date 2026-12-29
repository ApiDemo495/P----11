"""Real tape loading, resampling and IS/OOS splitting.

DATA RULES (anti-cheat):
  * Only real historical OHLCV from ``backtest/cache`` is loaded.
    ``sim_bars`` / synthetic generators are NEVER imported here.
  * The IS/OOS split is chronological: first 70 % in-sample, last 30 %
    out-of-sample.  Nothing is ever tuned on the OOS slice.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cache")

IS_FRACTION = 0.70

#: The five audited timeframes.  ``tf6`` is the 6-hour native lane
#: (repo config id ``tf5`` = 360 minutes): this repository ships
#: tf1..tf5, and the contract's fifth audited lane is the 6 h one.
AUDIT_TFS: tuple[str, ...] = ("tf1", "tf2", "tf3", "tf4", "tf6")
TF_MINUTES: dict[str, float] = {
    "tf1": 40.0,
    "tf2": 60.0,
    "tf3": 130.0,
    "tf4": 247.0,
    "tf6": 360.0,   # 6-hour lane (config tf5)
}
#: map audit name -> repo config id
TF_CONFIG_ID: dict[str, str] = {
    "tf1": "tf1", "tf2": "tf2", "tf3": "tf3", "tf4": "tf4", "tf6": "tf5",
}

SYMBOLS: tuple[str, ...] = ("BTC", "ETH", "BNB", "PAXG")


@dataclass
class Tape:
    """One asset's execution tape (numpy OHLCV, bar spacing ``bar_minutes``)."""
    symbol: str
    t: np.ndarray        # epoch seconds, bar OPEN, strictly increasing
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    bar_minutes: float
    tb: np.ndarray | None = None   # taker-buy volume (order-flow estimators)

    def __len__(self) -> int:
        return int(self.t.size)

    @property
    def span_minutes(self) -> float:
        return float((self.t[-1] - self.t[0]) / 60.0 + self.bar_minutes)


def _read_cache(path: str) -> tuple[np.ndarray, ...]:
    """Parse the CSV once, then cache the columns as ``.npz`` for speed."""
    npz = path + ".npz"
    if os.path.exists(npz):
        with np.load(npz) as z:
            return (z["t"], z["o"], z["h"], z["l"], z["c"], z["v"], z["tb"])
    t, o, h, l, c, v, tb = [], [], [], [], [], [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 6:
                continue
            t.append(int(float(row[0])))
            o.append(float(row[1]))
            h.append(float(row[2]))
            l.append(float(row[3]))
            c.append(float(row[4]))
            v.append(float(row[5]))
            tb.append(float(row[6]) if len(row) >= 7 else float(row[5]))
    out = (np.asarray(t, dtype=np.int64), np.asarray(o), np.asarray(h),
           np.asarray(l), np.asarray(c), np.asarray(v), np.asarray(tb))
    try:
        np.savez(npz, t=out[0], o=out[1], h=out[2], l=out[3], c=out[4],
                 v=out[5], tb=out[6])
    except OSError:
        pass
    return out


def load_1m(symbol: str) -> Tape:
    """Load the real 1-minute spot tape for BTC/ETH/BNB."""
    path = os.path.join(CACHE_DIR, f"{symbol}_1m.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing real tape {path} — bootstrap backtest/cache first")
    t, o, h, l, c, v, tb = _read_cache(path)
    return Tape(symbol, t, o, h, l, c, v, bar_minutes=1.0, tb=tb)


def load_hourly(symbol: str) -> Tape:
    """Load the real hourly tape (PAXG USD-M perp; also BTC/ETH/BNB perp)."""
    path = os.path.join(CACHE_DIR, f"{symbol}_1h.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing real tape {path} — bootstrap backtest/cache first")
    t, o, h, l, c, v, tb = _read_cache(path)
    return Tape(symbol, t, o, h, l, c, v, bar_minutes=60.0, tb=tb)


def resample(tape: Tape, bar_minutes: float) -> Tape:
    """Fixed-bucket OHLCV resample of a real tape (UTC-aligned, causal).

    A bucket is emitted only when it is *complete and gap-free*: it opens
    exactly on the epoch grid and contains every source bar of its span.
    Gaps (exchange outages) therefore split the resampled tape rather than
    being papered over.
    """
    if bar_minutes <= tape.bar_minutes:
        return tape
    if bar_minutes % tape.bar_minutes != 0:
        raise ValueError("bar_minutes must be a multiple of the source spacing")
    step = int(round(bar_minutes * 60))
    src = int(round(tape.bar_minutes * 60))
    n = tape.t.size
    if n == 0:
        raise ValueError("empty tape")
    bid = tape.t.astype(np.int64) // step
    change = np.flatnonzero(np.diff(bid)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    # complete + gap-free: first bar on the grid, correct span, every
    # internal dt equal to the source spacing
    first_ok = (tape.t[starts] % step) == 0
    span = ends - starts
    last_idx = ends - 1
    complete = (tape.t[last_idx] + src) == ((bid[starts] + 1) * step)
    internal_ok = np.ones(starts.size, dtype=bool)
    for i in range(starts.size):
        s, e = int(starts[i]), int(ends[i])
        if e - s > 1 and not np.all(np.diff(tape.t[s:e]) == src):
            internal_ok[i] = False
    keep = first_ok & complete & internal_ok & (span >= 1)
    if not np.any(keep):
        raise ValueError("no valid buckets")
    # aggregate over ALL buckets first (reduceat boundaries = starts), then
    # drop invalid ones — so a dropped bucket never leaks into a kept one
    hi_all = np.maximum.reduceat(tape.h, starts)
    lo_all = np.minimum.reduceat(tape.l, starts)
    v_all = np.add.reduceat(tape.v, starts)
    ks, ke = starts[keep], ends[keep]
    return Tape(
        symbol=tape.symbol,
        t=(tape.t[ks] // step * step).astype(np.int64),
        o=tape.o[ks],
        h=hi_all[keep],
        l=lo_all[keep],
        c=tape.c[ke - 1],
        v=v_all[keep],
        bar_minutes=float(bar_minutes),
    )


def load_execution_tape(symbol: str) -> Tape:
    """The tape the triple-barrier engine walks for this asset.

    BTC/ETH/BNB: real 1-minute spot (finest real data available).
    PAXG: real 1-hour USD-M perp (no sub-hour PAXG mirror exists — this
    is documented in docs/ALPHA_RESEARCH.md; nothing is synthesised).
    """
    if symbol == "PAXG":
        return load_hourly(symbol)
    return load_1m(symbol)


def load_reference_hourly(symbol: str) -> Tape | None:
    """Hourly perp tape when available (cross-checks only)."""
    path = os.path.join(CACHE_DIR, f"{symbol}_1h.csv")
    if not os.path.exists(path):
        return None
    return load_hourly(symbol)


@dataclass
class LightTape:
    """Reference-only view (timestamps + close + volume) for cross-asset
    series — keeps multi-tape cells inside the sandbox's 3 GB budget."""
    symbol: str
    t: np.ndarray
    c: np.ndarray
    v: np.ndarray
    bar_minutes: float


def load_light(symbol: str) -> LightTape:
    """Light loader: prefers the 1-minute tape, falls back to hourly."""
    for tf, minutes in (("1m", 1.0), ("1h", 60.0)):
        npz = os.path.join(CACHE_DIR, f"{symbol}_{tf}.csv.npz")
        csv_path = os.path.join(CACHE_DIR, f"{symbol}_{tf}.csv")
        if os.path.exists(npz):
            with np.load(npz) as z:
                return LightTape(symbol, z["t"], z["c"], z["v"], minutes)
        if os.path.exists(csv_path):
            t, o, h, l, c, v, tb = _read_cache(csv_path)
            return LightTape(symbol, t, c, v, minutes)
    raise FileNotFoundError(f"no real tape for {symbol} in {CACHE_DIR}")


def split_indices(n: int, frac: float = IS_FRACTION) -> tuple[int, int]:
    """Chronological IS/OOS boundary: IS = [0, cut), OOS = [cut, n)."""
    cut = int(n * frac)
    cut = max(1, min(cut, n - 1))
    return cut, n


def validate_tape(tape: Tape) -> dict:
    """Integrity checks — run before anything quotes a number."""
    n = len(tape)
    assert n > 100, f"{tape.symbol}: tape too short ({n})"
    step = int(round(tape.bar_minutes * 60))
    dts = np.diff(tape.t)
    assert np.all(dts > 0), f"{tape.symbol}: non-increasing timestamps"
    gaps = int(np.sum(dts > step))
    bad_ohlc = int(np.sum((tape.h < tape.l) | (tape.h < tape.o) |
                          (tape.h < tape.c) | (tape.l > tape.o) |
                          (tape.l > tape.c)))
    assert bad_ohlc == 0, f"{tape.symbol}: {bad_ohlc} malformed OHLC rows"
    assert np.all(tape.c > 0), f"{tape.symbol}: non-positive close"
    return {"symbol": tape.symbol, "bars": n, "bar_minutes": tape.bar_minutes,
            "gaps_gt_spacing": gaps,
            "from": int(tape.t[0]), "to": int(tape.t[-1])}
