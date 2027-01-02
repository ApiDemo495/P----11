"""Pillar 6: Multi-timeframe confluence detectors."""
from __future__ import annotations

from datetime import UTC, datetime

from ..pa_registry import _PaRegCtx, _pev, pa_detector
from .structure import _prevailing

# ── pillar 6: multi-timeframe confluence ────────────────────────────

def _tf_dir(ctx: _PaRegCtx, tape: list[dict], look: int = 20) -> int:
    """+1/-1/0: endpoint slope of the tape vs its own ATR (flat = 0)."""
    if len(tape) < 6:
        return 0
    closes = [float(b["c"]) for b in tape]
    highs = [float(b["h"]) for b in tape]
    lows = [float(b["l"]) for b in tape]
    k = min(look, len(closes))
    seg_c = closes[-k:]
    seg_h = highs[-k:]
    seg_l = lows[-k:]
    span = max(seg_h) - min(seg_l)
    move = seg_c[-1] - seg_c[0]
    if span <= 0:
        return 0
    if abs(move) < 0.3 * span / max(1, k ** 0.5):
        return 0
    return 1 if move > 0 else -1


def _weekly_tape(ctx: _PaRegCtx) -> list[dict]:
    if not ctx.daily:
        return []
    weeks: dict[int, dict] = {}
    for d in ctx.daily:
        t = int(d["t"])
        dt = (datetime.fromtimestamp(t / 1000.0, tz=UTC)
              if t > 10 ** 11 else
              datetime.fromtimestamp(t, tz=UTC))
        key = dt.isocalendar()[:2]
        w = weeks.get(key)
        if w is None:
            weeks[key] = {"t": t, "o": float(d["o"]), "h": float(d["h"]),
                          "l": float(d["l"]), "c": float(d["c"]),
                          "v": float(d.get("v") or 0.0)}
        else:
            w["h"] = max(w["h"], float(d["h"]))
            w["l"] = min(w["l"], float(d["l"]))
            w["c"] = float(d["c"])
            w["v"] = float(d.get("v") or 0.0)
    return [weeks[k] for k in sorted(weeks.keys())]


_MTF_TFS: tuple[tuple[str, int], ...] = (
    ("15m", 15), ("1H", 60), ("4H", 240), ("1D", 1440))


def _mtf_dirs(ctx: _PaRegCtx) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, minutes in _MTF_TFS:
        out[name] = _tf_dir(ctx, ctx.resampled(minutes))
    out["1W"] = _tf_dir(ctx, _weekly_tape(ctx), look=8)
    return out


def _mtf_score(ctx: _PaRegCtx) -> tuple[float, dict[str, int]]:
    dirs = _mtf_dirs(ctx)
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    return sum(vals) / len(vals), dirs


def _mtf_event(ctx: _PaRegCtx, name: str, d: int, score: float,
               dirs: dict[str, int]) -> list[dict]:
    c = ctx.price
    if c <= 0:
        return []
    agree = sum(1 for v in dirs.values() if v and v == d)
    return [_pev(ctx, "MTF", d, level=c, kind=f"{name} alignment",
                detail=f"{name} alignment {'bullish' if d > 0 else 'bearish'} "
                       f"— {agree}/5 TFs agree, score {score:+.2f}",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("15m Alignment", "mtf")
def _d_mtf_15m(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("15m", 0)
    return _mtf_event(ctx, "15m", d, score, dirs) if d else []


@pa_detector("1H Alignment", "mtf")
def _d_mtf_1h(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("1H", 0)
    return _mtf_event(ctx, "1H", d, score, dirs) if d else []


@pa_detector("4H Alignment", "mtf")
def _d_mtf_4h(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("4H", 0)
    return _mtf_event(ctx, "4H", d, score, dirs) if d else []


@pa_detector("1D Alignment", "mtf")
def _d_mtf_1d(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("1D", 0)
    return _mtf_event(ctx, "1D", d, score, dirs) if d else []


@pa_detector("1W Alignment", "mtf")
def _d_mtf_1w(ctx: _PaRegCtx) -> list[dict]:
    score, dirs = _mtf_score(ctx)
    d = dirs.get("1W", 0)
    return _mtf_event(ctx, "1W", d, score, dirs) if d else []


@pa_detector("MTF Confluence Stack", "mtf")
def _d_mtf_stack(ctx: _PaRegCtx) -> list[dict]:
    """≥3 of the5 TFs pointing the same way — the stacking count."""
    score, dirs = _mtf_score(ctx)
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    bulls = sum(1 for v in vals if v > 0)
    bears = sum(1 for v in vals if v < 0)
    c = ctx.price
    if c <= 0:
        return []
    if bulls >= 3 and bulls > bears:
        return [_pev(ctx, "MTF", 1, level=c, kind="confluence-stack",
                    detail=f"MTF stack: {bulls}/5 bullish TFs "
                           f"(score {score:+.2f})",
                    bar=ctx.last_i(), step1_kind="mtf",
                    confluence_count=bulls)]
    if bears >= 3 and bears > bulls:
        return [_pev(ctx, "MTF", -1, level=c, kind="confluence-stack",
                    detail=f"MTF stack: {bears}/5 bearish TFs "
                           f"(score {score:+.2f})",
                    bar=ctx.last_i(), step1_kind="mtf",
                    confluence_count=bears)]
    return []


@pa_detector("MTF Alignment Score", "mtf")
def _d_mtf_score_event(ctx: _PaRegCtx) -> list[dict]:
    """The aggregate 1W/1D/4H/1H/15m score as a priced event."""
    score, _dirs = _mtf_score(ctx)
    c = ctx.price
    if c <= 0 or abs(score) < 0.4:
        return []
    d = 1 if score > 0 else -1
    return [_pev(ctx, "MTF", d, level=c, kind="alignment-score",
                detail=f"MTF alignment score {score:+.2f} across "
                       "1W/1D/4H/1H/15m",
                bar=ctx.last_i(), step1_kind="mtf",
                alignment_score=round(score, 4))]


@pa_detector("MTF Momentum Shift", "mtf")
def _d_mtf_shift(ctx: _PaRegCtx) -> list[dict]:
    """Fast TF disagrees with the slow TF — fresh momentum turn."""
    _score, dirs = _mtf_score(ctx)
    fast, slow = dirs.get("15m", 0), dirs.get("4H", 0)
    if not fast or not slow or fast == slow:
        return []
    c = ctx.price
    if c <= 0:
        return []
    return [_pev(ctx, "MTF", fast, level=c, kind="momentum-shift",
                detail=f"MTF shift — 15m {'up' if fast > 0 else 'down'} "
                       f"against 4H {'up' if slow > 0 else 'down'}",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("MTF Range Compression", "mtf")
def _d_mtf_compression(ctx: _PaRegCtx) -> list[dict]:
    """Every TF flat — compression, expansion pending."""
    _score, dirs = _mtf_score(ctx)
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    c = ctx.price
    if c <= 0 or any(v != 0 for v in vals):
        return []
    lvl = (max(ctx.hs[-20:]) + min(ctx.ls[-20:])) / 2.0 if ctx.win_n \
        else c
    return [_pev(ctx, "MTF", 0, level=lvl, kind="compression",
                detail="MTF compression — all five TFs flat, "
                       "expansion pending",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("MTF Trend Continuation", "mtf")
def _d_mtf_continuation(ctx: _PaRegCtx) -> list[dict]:
    """All five TFs with the settled primary structure."""
    _score, dirs = _mtf_score(ctx)
    d = _prevailing(ctx)
    if not d:
        return []
    vals = [dirs[k] for k in ("1W", "1D", "4H", "1H", "15m")]
    if not all(v == d for v in vals):
        return []
    c = ctx.price
    if c <= 0:
        return []
    return [_pev(ctx, "MTF", d, level=c, kind="trend-continuation",
                detail=f"MTF continuation — all five TFs with the "
                       f"{'bullish' if d > 0 else 'bearish'} structure",
                bar=ctx.last_i(), step1_kind="mtf")]


@pa_detector("MTF Divergence", "mtf")
def _d_mtf_divergence(ctx: _PaRegCtx) -> list[dict]:
    """Fast TF prints a new extreme the slow TF has not confirmed."""
    _score, dirs = _mtf_score(ctx)
    fast, slow = dirs.get("15m", 0), dirs.get("1H", 0)
    if not fast or not slow or fast == slow:
        return []
    if len(ctx.hi_p) < 2 or len(ctx.lo_p) < 2:
        return []
    c = ctx.price
    if c <= 0:
        return []
    if fast > 0 and ctx.hs[ctx.hi_p[-1]] > ctx.hs[ctx.hi_p[-2]] \
            and slow < 0:
        return [_pev(ctx, "MTF", -1, level=ctx.hs[ctx.hi_p[-1]],
                    kind="divergence",
                    detail="MTF divergence — 15m higher high against a "
                           "falling 1H",
                    bar=ctx.last_i(), step1_kind="mtf")]
    if fast < 0 and ctx.ls[ctx.lo_p[-1]] < ctx.ls[ctx.lo_p[-2]] \
            and slow > 0:
        return [_pev(ctx, "MTF", 1, level=ctx.ls[ctx.lo_p[-1]],
                    kind="divergence",
                    detail="MTF divergence — 15m lower low against a "
                           "rising 1H",
                    bar=ctx.last_i(), step1_kind="mtf")]
    return []


