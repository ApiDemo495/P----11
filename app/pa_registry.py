"""Price-action detector registry and runner (extracted from app/price_action.py)."""
from __future__ import annotations

from typing import Any

from .silence import record as _silence_rec

# ═══════════════════════════════════════════════════════════════════
# PART 2 MANDATE — the registered price-action detector registry
#   ≥150 named detectors across six pillars:
#     structure   ~30  HH/HL/LH/LL, BOS body/wick, CHoCH/MSS, IDM …
#     levels      ~38  multi-touch S/R, S/D blocks, sweeps, Fib OTE …
#     candles     ~46  every classic single/multi-candle name …
#     classical   ~26  double/H&S, wedges, flags, triangles, Wyckoff …
#     volatility  ~16  gaps, squeeze, climax, VSA, VWAP, IB …
#     mtf         ~11  1W/1D/4H/1H/15m alignment → pa_score/confluence
#   Each detector returns a list of events (0..3, latest match) that
#   ALWAYS carries a price anchor: `level`, `zone`, or `price` — never
#   a generic "PATTERN | —" row, never a 0.00 anchor.  The fast f64
#   primitives (pivots, ATR, candle anatomy, NR, FVG, engulfing) come
#   from rust_core/src/price_action.rs through p11_fast_core.pa_*
#   (Python reference fallback — parity-pinned in tests).
# ═══════════════════════════════════════════════════════════════════

PA_PILLARS = ("structure", "levels", "candles", "classical",
              "volatility", "mtf")

registered_pa_detectors: list[dict] = []


def pa_detector(name: str, pillar: str) -> object:
    """Register one named detector under its pillar."""
    if pillar not in PA_PILLARS:
        raise ValueError(f"unknown PA pillar {pillar!r}")

    def deco(fn):
        registered_pa_detectors.append(
            {"name": name, "pillar": pillar, "fn": fn})
        return fn
    return deco


def _k_pivots(hs: list[float], ls: list[float], left: int = 5,
              right: int = 5) -> tuple[list[int], list[int]]:
    """Swing pivots via p11_fast_core (Rust/NumPy) with local fallback."""
    try:
        from p11_fast_core import pa_pivots
        hi, lo = pa_pivots(hs, ls, left, right)
        return [int(i) for i in hi], [int(i) for i in lo]
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_registry:pivots", _exc)
        from .price_action import _pivots
        return _pivots(hs, ls, left, right)


def _k_atr(hs: list[float], ls: list[float], cs: list[float],
           period: int = 14) -> float:
    try:
        from p11_fast_core import pa_atr
        series = pa_atr(hs, ls, cs, period)
        return float(series[-1]) if len(series) else 0.0
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as _exc:
        _silence_rec("pa_registry:atr", _exc)
        from .price_action import _atr
        return _atr(hs, ls, cs, period)


def _pa_core_helpers() -> tuple[Any, Any, Any, Any]:
    from .price_action import _atr, _atr_roll, _pivots, resample
    return _atr, _atr_roll, _pivots, resample


class _PaRegCtx:
    """Shared pre-computed context handed to every registered detector."""

    __slots__ = (
        "_last",
        "_mtf",
        "atr",
        "bars",
        "base",
        "closes",
        "daily",
        "hi_p",
        "highs",
        "hs",
        "lo_p",
        "lows",
        "ls",
        "n",
        "opens",
        "ph",
        "pl",
        "price",
        "tf_minutes",
        "volumes",
        "win_n",
    )

    def __init__(self, bars: list[dict], daily: list[dict], price: float,
                 tf_minutes: int | None = None) -> None:
        _atr, _atr_roll, _pivots, resample = _pa_core_helpers()
        self.bars = bars
        self.daily = daily or []
        self.n = len(bars)
        self.opens = [float(b["o"]) for b in bars]
        self.highs = [float(b["h"]) for b in bars]
        self.lows = [float(b["l"]) for b in bars]
        self.closes = [float(b["c"]) for b in bars]
        self.volumes = [float(b.get("v") or 0.0) for b in bars]
        self._last = bars[-1] if bars else None
        self.price = float(price or (self.closes[-1] if self.closes else 0.0))
        self.tf_minutes = int(tf_minutes or 1)
        self.base = max(0, self.n - 120)
        self.win_n = self.n - self.base
        self.hs = self.highs[self.base:]
        self.ls = self.lows[self.base:]
        self.hi_p, self.lo_p = (([], []) if self.win_n < 30 else
                                _k_pivots(self.hs, self.ls, 5, 5))
        self.ph = [self.hs[i] for i in self.hi_p]
        self.pl = [self.ls[i] for i in self.lo_p]
        if self.win_n >= 30:
            self.atr = _atr_roll(self.hs, self.ls, self.closes[self.base:],
                                 14)[-1]
        else:
            self.atr = _atr(self.hs, self.ls, self.closes[self.base:], 14)
        self._mtf: dict[int, list[dict]] = {}

    # ── helpers every detector may use ────────────────────────────
    def bar(self, i: int) -> dict:
        return self.bars[i]

    def last_i(self) -> int:
        return max(0, self.n - 1)

    def window_i(self, i: int) -> int:
        """Window-local index for an absolute bar index."""
        return i - self.base

    def abs_i(self, i: int) -> int:
        return self.base + i

    def resampled(self, minutes: int) -> list[dict]:
        """Lazily resampled tape (15m/1H/4H/…) built from the 1m bars."""
        if minutes not in self._mtf:
            from .price_action import resample
            self._mtf[minutes] = (resample(self.bars, minutes)
                                  if minutes > 1 else list(self.bars))
        return self._mtf[minutes]

    def close_at(self, i: int) -> float:
        return self.closes[i] if 0 <= i < self.n else self.price


def _pev(ctx: _PaRegCtx, type_: str, direction: int = 0, *,
         level: float | None = None, zone: tuple | list | None = None,
         pattern: str | None = None, kind: str | None = None,
         detail: str = "", bar: int | dict | None = None,
         step1_kind: str = "geometry", **extra) -> dict:
    """Build one detector event with a guaranteed non-zero price anchor.

    `bar` may be an absolute index into ctx.bars or a bar dict; it
    defaults to the newest closed bar.  Every event carries at least
    one of level / zone / price > 0 (the mandate forbids blank rows).
    """
    if isinstance(bar, dict):
        bar_t = int(bar.get("t") or 0)
        close = float(bar.get("c") or 0.0)
    elif isinstance(bar, int):
        b = ctx.bars[bar] if 0 <= bar < ctx.n else ctx._last or {}
        bar_t = int(b.get("t") or 0)
        close = float(b.get("c") or 0.0)
    else:
        b = ctx._last or {}
        bar_t = int(b.get("t") or 0)
        close = float(b.get("c") or 0.0)
    ev: dict = {"type": type_, "direction": int(direction),
                "bar_t": bar_t, "detail": detail or (pattern or type_),
                "step1": {"geometry": True, "kind": step1_kind}}
    if pattern is not None:
        ev["pattern"] = pattern
    if kind is not None:
        ev["kind"] = kind
    if level is not None and float(level) != 0.0:
        ev["level"] = round(float(level), 8)
    if zone is not None:
        z0, z1 = float(zone[0]), float(zone[1])
        if z1 < z0:
            z0, z1 = z1, z0
        ev["zone"] = [round(z0, 8), round(z1, 8)]
    if "level" not in ev and "zone" not in ev:
        anchor = close if close > 0 else ctx.price
        ev["price"] = round(float(anchor), 8)
    ev.update(extra)
    return ev


def _sweep_ok(ctx: _PaRegCtx, level: float, direction: int,
              bars: list[dict] | None = None) -> dict | None:
    """Wick beyond `level` then close back inside (stop-hunt), latest bar."""
    src = bars if bars is not None else ctx.bars[-min(ctx.n, 20):]
    if not src or level <= 0:
        return None
    lb = src[-1]
    h, l, c = float(lb["h"]), float(lb["l"]), float(lb["c"])
    if direction < 0 and h > level and c < level:
        return lb
    if direction > 0 and l < level and c > level:
        return lb
    return None




# ── registry runner + detect_events integration ─────────────────────

# types the pinned core already emits: the registry may re-find the
# same geometry on a different bar/kind — one row per (type, level) so
# the PA table never prints the same wall twice.
_CORE_OVERLAP = frozenset({
    "BOS", "CHoCH", "FVG", "OrderBlock", "Breaker", "TRENDLINE",
    "ROLE_FLIP", "LIQUIDITY", "SWEEP", "ATR_COMPRESSION",
    "FAILED_BREAKOUT",
})


def _ev_dedupe_key(e: dict) -> tuple:
    """De-dup identity: PATTERN by name+bar; core-overlap types by
    level alone; everything else by (type, kind, bar, level)."""
    t = str(e.get("type") or "")
    bar = int(e.get("bar_t") or 0)
    if t == "PATTERN":
        return (t, str(e.get("pattern") or ""), bar)
    lv = e.get("level")
    if lv is None:
        z = e.get("zone")
        if isinstance(z, (list, tuple)) and len(z) == 2:
            lv = (float(z[0]) + float(z[1])) / 2.0
        else:
            lv = e.get("price") or 0.0
    lv = round(float(lv), 6)
    if t in _CORE_OVERLAP:
        return (t, lv)
    return (t, str(e.get("kind") or ""), bar, lv)


def run_pa_detectors(bars: list[dict], daily: list[dict], price: float,
                     tf_minutes: int | None = None) -> list[dict]:
    """Run every registered detector once; return de-duplicated events
    (newest-first) carrying price anchors."""
    if len(bars) < 30:
        return []
    ctx = _PaRegCtx(bars, daily, price, tf_minutes)
    out: list[dict] = []
    _ensure_registered()
    for entry in registered_pa_detectors:
        try:
            res = entry["fn"](ctx)
        except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, RuntimeError) as _exc:
            _silence_rec(f"pa_registry:{entry.get('name', '?')}", _exc)
            continue
        for ev in res or []:
            ev["_pillar"] = entry["pillar"]
            ev["_detector"] = entry["name"]
            out.append(ev)
    # de-duplicate against each other (two detectors may legitimately
    # find the same geometry — the newest first-seen row stays)
    seen: set[tuple] = set()
    uniq: list[dict] = []
    for ev in out:
        key = _ev_dedupe_key(ev)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(ev)
    uniq.sort(key=lambda e: (int(e.get("bar_t") or 0)), reverse=True)
    return uniq


def _ensure_registered() -> None:
    if registered_pa_detectors:
        return
    from .pa_detectors import candles, classical, levels, mtf, structure, volatility
    _ = (structure, levels, candles, classical, volatility, mtf)


def detect_events(bars: list[dict], daily: list[dict], price: float,
                  tf_minutes: int | None = None) -> list[dict]:
    """The Part-2 detector surface: the pinned core detectors (BOS,
    CHoCH, FVG, sweeps, classical geometry — tests/test_price_action.py
    pins their exact output) PLUS every registered six-pillar detector.
    Rows are de-duplicated on (type, pattern, bar, level) so the same
    geometry never prints twice, newest first, payload capped.
    """
    _ensure_registered()
    from .price_action import _detect_core
    core = _detect_core(bars, daily, price)
    reg = run_pa_detectors(bars, daily, price, tf_minutes)
    seen: set[tuple] = set()
    merged: list[dict] = []
    for ev in core:
        # the core rows are pinned by tests/test_price_action.py —
        # they are never dropped, only registered as "already found"
        seen.add(_ev_dedupe_key(ev))
        merged.append(ev)
    for ev in reg:
        key = _ev_dedupe_key(ev)
        if key in seen:
            continue
        seen.add(key)
        merged.append(ev)
    merged.sort(key=lambda e: int(e.get("bar_t") or 0), reverse=True)
    return merged[:120]
