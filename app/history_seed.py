"""Retry-safe formulas-only replay of verified Binance 1m history.

No simulator data, fabricated minutes, future context or assumed OHLC
ordering is admitted. Incomplete coverage is reported to callers instead of
being presented as a complete 24-hour backtest.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import logging
import math
import os as _os
import time

from .cci import uniform_prior
from .config import SYMBOL_ORDER, TF_ORDER, TIMEFRAMES
from .feed import _family, _valid_ohlcv
from .formulas import compute_all
from .history import HistoryStore
from .models import FormulaContext

log = logging.getLogger("history_seed")
MIN_PRIOR_BARS = 60


def _sign(value: float) -> int:
    return 1 if value > 0 else (-1 if value < 0 else 0)


def _verified_tape(state, now: float) -> dict[str, list]:
    """Sorted, deduplicated, closed Binance OHLCV rows; never fill a gap."""
    limit = min(len(state.times), len(state.opens), len(state.highs),
                len(state.lows), len(state.closes), len(state.volumes),
                len(state.sources))
    rows: dict[int, tuple[float, float, float, float, float]] = {}
    duplicates: set[int] = set()
    current_minute = int(now // 60) * 60
    for i in range(limit):
        if _family(state.sources[i]) != "binance":
            continue
        try:
            raw_ts = float(state.times[i])
            o, high, low, close, volume = (
                float(state.opens[i]), float(state.highs[i]),
                float(state.lows[i]), float(state.closes[i]),
                float(state.volumes[i]))
        except (TypeError, ValueError, OverflowError, IndexError):
            continue
        if (not _valid_ohlcv(raw_ts, o, high, low, close, volume)
                or raw_ts >= current_minute):
            continue
        stamp = int(raw_ts)
        if stamp in rows:
            duplicates.add(stamp)
        else:
            rows[stamp] = (o, high, low, close, volume)
    ordered = sorted((stamp, bar) for stamp, bar in rows.items()
                     if stamp not in duplicates)
    return {
        "times": [stamp for stamp, _ in ordered],
        "opens": [bar[0] for _, bar in ordered],
        "highs": [bar[1] for _, bar in ordered],
        "lows": [bar[2] for _, bar in ordered],
        "closes": [bar[3] for _, bar in ordered],
        "volumes": [bar[4] for _, bar in ordered],
    }


def _coverage(tape: dict[str, list], now: float, hours: int = 24) -> dict:
    times = tape["times"]
    current = int(now // 60) * 60
    cutoff24 = current - 24 * 60 * 60
    requested_cutoff = current - max(0, int(hours)) * 3600
    recent24 = [stamp for stamp in times if cutoff24 <= stamp < current]
    requested = [stamp for stamp in times if requested_cutoff <= stamp < current]
    gaps24 = [b - a for a, b in zip(recent24, recent24[1:]) if b - a != 60]
    gaps_requested = [b - a for a, b in zip(requested, requested[1:])
                      if b - a != 60]
    expected = max(0, int(hours) * 60)
    requested_complete = (
        hours > 0 and len(requested) == expected
        and requested[0] == requested_cutoff
        and requested[-1] == current - 60
        and not gaps_requested)
    return {
        "bars": len(times),
        "from": times[0] if times else None,
        "to": times[-1] if times else None,
        "hours_available": round((times[-1] - times[0]) / 3600, 2)
                           if len(times) > 1 else 0.0,
        "last_24h_bars": len(recent24), "expected_24h_bars": 1440,
        "gaps_24h": len(gaps24),
        "largest_gap_minutes": max(gaps24, default=0) // 60,
        "continuous_last_24h": (
            len(recent24) == 1440 and recent24[0] == cutoff24
            and recent24[-1] == current - 60 and not gaps24),
        "requested_hours": int(hours),
        "requested_bars": len(requested),
        "expected_requested_bars": expected,
        "requested_complete": requested_complete,
        **({} if times else {"why": "no verified Binance-family OHLCV bars"}),
    }


def _contiguous(times: list[int], lo: int, hi: int) -> bool:
    return (lo >= 0 and hi < len(times) and lo <= hi
            and all(times[i] - times[i - 1] == 60
                    for i in range(lo + 1, hi + 1)))


def _others_at(tapes: dict[str, dict[str, list]], symbol: str,
               at_ts: int) -> dict[str, tuple[list[int], list[float]]]:
    """Cross-asset context contains only verified observations known then."""
    others = {}
    for other, tape in tapes.items():
        if other == symbol:
            continue
        end = 0
        while end < len(tape["times"]) and tape["times"][end] <= at_ts:
            end += 1
        others[other] = (tape["times"][:end], tape["closes"][:end])
    return others


def _classify_touch(side: int, entry: float, tp: float | None,
                    sl: float | None, highs: list[float], lows: list[float],
                    start_i: int, end_i: int) -> tuple[str, bool, bool]:
    """Classify chronological OHLC touches; same-bar hits are ambiguous."""
    if side not in (-1, 1) or tp is None or sl is None:
        return "unavailable", False, False
    try:
        entry, tp, sl = float(entry), float(tp), float(sl)
    except (TypeError, ValueError, OverflowError):
        return "unavailable", False, False
    if (not all(math.isfinite(value) for value in (entry, tp, sl))
            or entry <= 0 or tp <= 0 or sl <= 0
            or (side > 0 and not tp > entry > sl)
            or (side < 0 and not tp < entry < sl)
            or start_i < 0 or end_i >= min(len(highs), len(lows))
            or end_i <= start_i):
        return "unavailable", False, False
    for i in range(start_i + 1, end_i + 1):
        target = highs[i] >= tp if side > 0 else lows[i] <= tp
        stop = lows[i] <= sl if side > 0 else highs[i] >= sl
        if target and stop:
            return "ambiguous", True, True
        if target:
            return "target", True, False
        if stop:
            return "stop", True, False
    return "neither", True, False


def _record_learning(engine, symbol: str, tf: str, values: dict,
                     pack: dict, settle_price: float, entry: float,
                     touch: str, record_id: str | None = None) -> bool:
    move_sign = _sign(settle_price - entry)
    if not move_sign:
        return False
    signals = {int(fid): _sign(float(value)) for fid, value in values.items()
               if _sign(float(value))}
    try:
        engine.learning.record_micro(
            symbol, tf, move_sign, signals, {}, [],
            1 if touch == "target" else None,
            1 if touch == "stop" else None)
        conf = float(pack.get("confidence") or 0.0)
        cci = float(pack.get("cci_adjusted") or 0.0)
        if _sign(cci):
            engine.hist.ring(engine.hist.tf_key(symbol, tf, "calib_p"), 400).append(
                round(min(1.0, max(0.0, conf)) * 20) / 20.0)
            engine.hist.ring(engine.hist.tf_key(symbol, tf, "calib_h"), 400).append(
                1.0 if _sign(cci) == move_sign else 0.0)
            engine.score_hist.setdefault((symbol, tf), []).append(cci)
        try:
            engine.forward.record(
                symbol, tf, {int(k): float(v) for k, v in values.items()},
                entry, settle_price, record_id=record_id)
        except Exception:
            log.exception("seed forward-table update failed %s/%s", symbol, tf)
        return True
    except Exception:
        log.exception("seed learning update failed %s/%s", symbol, tf)
        return False


def seed_history(engine, hours: int = 2160, *, now: float | None = None) -> dict:
    """Replay complete, contiguous forecast windows from verified Binance bars.

    Rows are settled only after their entire future horizon is present. Stable
    record IDs make both ledger persistence and learning grading retry-safe.
    """
    mode = getattr(engine.feed, "mode", "unknown")
    if mode != "binance":
        return {"state": "skipped-sim" if mode == "sim" else "unavailable",
                "why": "verified Binance-family history is required; simulator bars are not replayed",
                "settled": 0, "new_settled": 0, "graded": 0,
                "symbols": {}, "coverage": {}}
    try:
        # 180-day ceiling (Part-5 mandate): the old 168 h/60 d caps
        # starved tf3–tf5 of settled windows (thin coverage).
        hours = max(0, min(4320, int(hours)))
    except (TypeError, ValueError, OverflowError):
        hours = 2160
    now = time.time() if now is None else float(now)
    if not math.isfinite(now) or now <= 0:
        return {"state": "unavailable", "why": "invalid replay timestamp",
                "settled": 0, "new_settled": 0, "graded": 0,
                "symbols": {}, "coverage": {}}
    current = int(now // 60) * 60
    cutoff = current - hours * 3600
    tapes = {symbol: _verified_tape(engine.feed.state(symbol), now)
             for symbol in SYMBOL_ORDER}
    coverage = {symbol: _coverage(tape, now, hours)
                for symbol, tape in tapes.items()}
    stats = {
        "state": "seeding", "hours": hours,
        "mode": "formulas-only walk-forward replay of verified Binance-family 1m OHLCV",
        "windows": 0, "settled": 0, "new_settled": 0, "graded": 0,
        "duplicates": 0, "target_first": 0, "stop_first": 0,
        "neither": 0, "unavailable": 0, "ambiguous": 0,
        "skipped_gap_windows": 0, "persistence_failures": 0,
        "learning_persisted": None, "coverage": coverage, "symbols": {},
    }
    # warm-seeded windows feed the live learners (2026-12 order): every
    # NEW graded row fans out to the online NN + brain mutator after the
    # replay, capped at the most recent 200 (bounded boot cost).
    import collections as _coll
    learner_fanout = _coll.deque(maxlen=200)
    if not any(tape["times"] for tape in tapes.values()):
        stats.update(state="unavailable",
                     why="no verified Binance-family closed candles")
        return stats

    local_hist = HistoryStore()
    for symbol in SYMBOL_ORDER:
        tape = tapes[symbol]
        times = tape["times"]
        opens, highs, lows = tape["opens"], tape["highs"], tape["lows"]
        closes, volumes = tape["closes"], tape["volumes"]
        per_tf = {}
        for tf in TF_ORDER:
            width = int(TIMEFRAMES[tf]["minutes"])
            expected = hours * 60 // width if width > 0 else 0
            row = {"expected_windows": expected, "available_windows": 0,
                   "windows": 0, "settled": 0, "new_settled": 0,
                   "graded": 0, "duplicates": 0, "target_first": 0,
                   "stop_first": 0, "neither": 0, "unavailable": 0,
                   "ambiguous": 0, "skipped_gaps": 0}
            if not hours or not width:
                per_tf[tf] = row
                continue
            starts = []
            start_i = len(times) - width - 1
            while start_i >= MIN_PRIOR_BARS and len(starts) < expected:
                if times[start_i] >= cutoff and times[start_i + width] < current:
                    starts.append(start_i)
                start_i -= width
            starts.reverse()
            row["available_windows"] = len(starts)

            for start_i in starts:
                end_i = start_i + width
                context_start = start_i - max(width, 60)
                if (context_start < 0 or
                        not _contiguous(times, context_start, end_i)):
                    row["skipped_gaps"] += 1
                    stats["skipped_gap_windows"] += 1
                    continue
                ctx_slice = slice(context_start, start_i + 1)
                ctx = FormulaContext(
                    symbol=symbol, tf=tf, W=width,
                    P=closes[ctx_slice], V=volumes[ctx_slice],
                    T=times[ctx_slice], hist=local_hist,
                    others=_others_at(tapes, symbol, times[start_i]),
                    O=opens[ctx_slice], H=highs[ctx_slice], L=lows[ctx_slice])
                try:
                    values = compute_all(ctx, record=True)
                    pack = engine.cci.compute(
                        symbol, tf, values,
                        float(values.get(20, 1.0) or 1.0),
                        raw_weights=uniform_prior())
                except Exception:
                    log.exception("seed compute failed %s/%s", symbol, tf)
                    row["skipped_gaps"] += 1
                    stats["skipped_gap_windows"] += 1
                    continue
                side = _sign(float(pack.get("cci_adjusted") or 0.0))
                confidence = float(pack.get("confidence") or 0.0)
                entry = closes[start_i]
                tp = sl = None
                if side in (-1, 1):
                    risk_floor = max(0, start_i - 1000)
                    risk_start = start_i
                    while (risk_start > risk_floor
                           and times[risk_start] - times[risk_start - 1] == 60):
                        risk_start -= 1
                    try:
                        from .moves_risk import risk_block
                        block = risk_block(
                            entry, side, width,
                            min(1.0, abs(float(pack.get("cci_adjusted") or 0.0)) / 0.35),
                            closes[risk_start:start_i + 1],
                            highs[risk_start:start_i + 1],
                            lows[risk_start:start_i + 1], atr=0.0,
                            bar_minutes=1.0)
                        tp, sl = block.get("tp"), block.get("sl")
                    except Exception:
                        log.exception("seed barrier calculation failed %s/%s", symbol, tf)
                touch, barriers, ambiguous = _classify_touch(
                    side, entry, tp, sl, highs, lows, start_i, end_i)
                settle_price = closes[end_i]
                record_id = f"seed-v1:{symbol}:{tf}:{times[start_i]}"
                result = engine.ledger.settle(
                    symbol, tf, entry, settle_price, side,
                    window_end=times[end_i], seeded=True, conf=confidence,
                    record_id=record_id, first_touch=touch,
                    barriers_available=barriers, ambiguous=ambiguous,
                    votes={f"F{fid}": float(v) for fid, v in values.items()
                           if isinstance(v, (int, float))})
                if not result.get("_persisted", True):
                    stats["persistence_failures"] += 1
                    continue
                stats["windows"] += 1
                stats["settled"] += 1
                row["windows"] += 1
                row["settled"] += 1
                touch_key = {"target": "target_first",
                             "stop": "stop_first"}.get(touch, touch)
                row[touch_key] += 1
                stats[touch_key] += 1
                if result.get("_duplicate"):
                    stats["duplicates"] += 1
                    row["duplicates"] += 1
                    continue
                stats["new_settled"] += 1
                row["new_settled"] += 1
                if result.get("result") in ("win", "loss"):
                    stats["graded"] += 1
                    row["graded"] += 1
                    learner_fanout.append(
                        (symbol, tf, result.get("result") == "win",
                         confidence,
                         (list(closes[ctx_slice]), list(volumes[ctx_slice]),
                          list(times[ctx_slice]), list(highs[ctx_slice]),
                          list(lows[ctx_slice]))))
                    _record_learning(engine, symbol, tf, values, pack,
                                     settle_price, entry, touch, record_id)
            per_tf[tf] = row
        stats["symbols"][symbol] = per_tf

    try:
        stats["learning_persisted"] = bool(engine.learning.save(engine))
    except Exception:
        stats["learning_persisted"] = False
        log.exception("seed learning state save failed")
    requested_complete = all(v.get("requested_complete")
                             for v in coverage.values())
    if stats["persistence_failures"] or stats["learning_persisted"] is False:
        stats["state"] = "persistence-failed"
        if stats["persistence_failures"]:
            stats["why"] = "some settlement rows could not be durably saved"
        else:
            stats["why"] = "learning state could not be durably saved"
    elif stats["settled"] == 0:
        stats["state"] = "insufficient-history"
        stats["why"] = "no complete contiguous context and future horizon windows"
    elif not requested_complete or stats["skipped_gap_windows"]:
        stats["state"] = "partial-history"
        stats["why"] = "verified history is partial or contains gaps; missing minutes were not filled"
    else:
        stats["state"] = "done"
    # guide §7.2: regrade every seeded row against its own arithmetic and
    # tally all active subjects.
    try:
        stats["hindsight"] = engine.ledger.hindsight_regrade()
        engine.hindsight = stats["hindsight"]
    except Exception as exc:
        stats["hindsight"] = {"error": repr(exc)}
        log.exception("hindsight regrade failed")
    # guide §3.1: warm every formula's baseline ring from the trailing
    # 100 bars before the first live window (cold rings = wall of 0.00).
    try:
        from .formulas.trace import seed_trace_rings
        buffers = {sym: dict(tape, hist=local_hist)
                   for sym, tape in (tapes or {}).items()}
        stats["trace_seed"] = seed_trace_rings(
            buffers, bars=int(_os.environ.get("P11_TRACE_SEED_BARS", 100) or 100))
    except Exception as exc:
        stats["trace_seed"] = {"error": repr(exc)}
        log.exception("trace ring seeding failed")
    # ── fan the warm windows into the LIVE learners ──────────────────
    # (online NN + per-trade mutator; best-effort, capped — a learner
    # failure never fails the seed). Hermetic under pytest unless the
    # test opts in with P11_LEARNER_FANOUT=1.
    _nn_fed = _mut_fed = 0
    _fanout_live = (not _os.environ.get("PYTEST_CURRENT_TEST")
                    or bool(_os.environ.get("P11_LEARNER_FANOUT")))
    if _fanout_live:
        try:
            from .brain import mutate_on_settle as _mos
            from .learning import live_nn as _lnn
            for _item in learner_fanout:
                _s, _tf, _won, _conf, _hist_slice = _item
                try:
                    # Causal historical slice ending AT start_i (no live tail leak)
                    from .edge_model import boot_reading as _boot_rd
                    _hc, _hv, _ht, _hh, _hl = _hist_slice
                    _rd_b = _boot_rd(
                        _hc, _hv, _ht,
                        highs=_hh, lows=_hl)
                    _lnn().on_settle(symbol=_s, tf=_tf, won=bool(_won),
                                     confidence=float(_conf or 0.0),
                                     p_hat=float(_conf or 0.0),
                                     features=_rd_b)
                    _nn_fed += 1
                    _on = True
                    try:
                        _on = bool(engine._tier_ctx(_s, _tf)[0])
                    except Exception:  # noqa: BLE001 - default to ON store
                        _on = True
                    _mos(symbol=_s, tf=_tf, won=bool(_won),
                         p_hat=float(_conf or 0.0),
                         confidence=float(_conf or 0.0), cont=not _on)
                    _mut_fed += 1
                except Exception:
                    log.exception("seed learner fan-out failed %s/%s",
                                  _s, _tf)
        except ImportError as _sexc:
            _silence_rec("history_seed:428", _sexc)
    stats["learner_fanout"] = {"nn_updates": _nn_fed,
                               "mutated": _mut_fed, "capped_at": 200,
                               "live": _fanout_live}
    stats["ts"] = time.time()
    log.info("history seed done: %s", stats)
    return stats


# ═══════════════════════════════════════════════════════════════════════
# REPLAY-SEEDED GRADING BUCKETS (tf2–tf5) from the hydrated cache
# ═══════════════════════════════════════════════════════════════════════
# The live forward table needs DAYS to grade tf3–tf5 (a 247-minute window
# settles ~6× a day). The repo's GitHub-mirror fetcher hydrates
# backtest/cache/{SYM}_1h.csv with real Binance Vision exports, so the
# FORMULA LAB can quote GRADED bucket statistics for tf2–tf5 immediately —
# tagged "replay-seeded" and stored in ForwardTables.rows_replay, which
# fusion never reads. Live-settled rows stay their own, higher-trust set.

REPLAY_HORIZON_BARS = {          # tf -> whole 1h bars to the settlement
    "tf1": 1.0,                  #  60 min = 1 bar exactly (1h)
    "tf2": 130.0 / 60.0,         # 130 min = 2 bars + 10 min (interpolated)
    "tf3": 247.0 / 60.0,         # 247 min = 4 bars + 7 min
    "tf4": 6.0,                  # 360 min = 6 bars exactly (6h)
    "tf5": 12.0,                 # 720 min = 12 bars exactly (12h)
}
# The real minute horizons are 60m/130m/247m/360m/720m (config.TIMEFRAMES)
# — strictly ascending; 40m was removed completely.
REPLAY_WINDOW_BARS = 240         # trailing context handed to the formulas
REPLAY_STRIDE_BARS = 24          # one lock point per day of 1h tape


def seed_replay_buckets(engine, symbols: tuple[str, ...] | None = None,
                        tfs: tuple[str, ...] = ("tf2", "tf3", "tf4", "tf5"),
                        window: int = REPLAY_WINDOW_BARS,
                        stride: int = REPLAY_STRIDE_BARS,
                        persist_every: int = 256) -> dict:
    """Walk the hydrated 1h cache forward and seed replay grading buckets.

    No future leakage: the formula context at anchor t0 ends AT t0, the
    outcome is the (bracketing-bar interpolated) close exactly
    TIMEFRAMES[tf][\"minutes\"] later, and rows land only when the full
    horizon exists in the file. Idempotent per (symbol, tf, anchor).
    """
    import math as _math

    from .config import SYMBOL_ORDER, TIMEFRAMES
    from .formulas import compute_all
    from .models import FormulaContext
    from .price_action import _cache_csv

    symbols = tuple(symbols or SYMBOL_ORDER)
    stats: dict = {"state": "seeding", "mode":
                   "replay-seeded grading from backtest/cache 1h bars",
                   "window": window, "stride": stride,
                   "windows": 0, "settled": 0, "skipped_short": [],
                   "per": {}}
    caches = {s: _cache_csv(s, "1h") for s in symbols}
    others_full = {s: ([b["t"] for b in bars], [b["c"] for b in bars])
                   for s, bars in caches.items()}
    unsaved = 0
    for sym in symbols:
        bars = caches.get(sym) or []
        if len(bars) < window + 8:
            stats["skipped_short"].append(sym)
            continue
        ts = [b["t"] for b in bars]
        cs = [b["c"] for b in bars]
        vs = [b["v"] for b in bars]
        os_, hs_, ls_ = ([b["o"] for b in bars], [b["h"] for b in bars],
                         [b["l"] for b in bars])
        from bisect import bisect_right as _br
        from .history import HistoryStore as _HS
        local_hist = _HS()
        for tf in tfs:
            spec = TIMEFRAMES.get(tf)
            if not spec:
                continue
            h_bars = REPLAY_HORIZON_BARS.get(
                tf, float(spec["minutes"]) / 60.0)
            h_last = _math.ceil(h_bars)
            n_set = 0
            for t0 in range(window, len(bars) - h_last - 1, stride):
                i = int(h_bars)
                f = h_bars - i
                settle = cs[t0 + i] * (1.0 - f) + cs[t0 + i + 1] * f
                entry = cs[t0]
                if entry <= 0:
                    continue
                anchor_ts = ts[t0]
                others_t0 = {}
                for _osym, (_ots, _ocs) in others_full.items():
                    if _osym == sym:
                        continue
                    _k = _br(_ots, anchor_ts)
                    if _k > 0:
                        others_t0[_osym] = (_ots[max(0, _k - window - 1):_k],
                                            _ocs[max(0, _k - window - 1):_k])
                ctx = FormulaContext(
                    symbol=sym, tf=tf, W=int(spec["minutes"]),
                    P=cs[t0 - window:t0 + 1],
                    V=vs[t0 - window:t0 + 1],
                    T=ts[t0 - window:t0 + 1],
                    hist=local_hist, others=others_t0, intermediates={},
                    O=os_[t0 - window:t0 + 1],
                    H=hs_[t0 - window:t0 + 1],
                    L=ls_[t0 - window:t0 + 1])
                try:
                    fv = compute_all(ctx, record=False)
                except Exception:          
                    log.exception("replay seed compute failed %s/%s@%d",
                                  sym, tf, t0)
                    continue
                try:
                    n = engine.forward.record_replay(
                        sym, tf, fv, entry, settle,
                        record_id=f"rep:{sym}:{tf}:{ts[t0]}",
                        persist=False)
                except Exception:          
                    log.exception("replay seed record failed %s/%s@%d",
                                  sym, tf, t0)
                    continue
                if n:
                    n_set += 1
                    unsaved += 1
                stats["windows"] += 1
                if unsaved >= persist_every:
                    try:
                        engine.forward.save()
                    except Exception:      
                        log.exception("replay seed persist failed")
                    unsaved = 0
            stats["per"][f"{sym}|{tf}"] = {"settled": n_set}
            stats["settled"] += n_set
    if unsaved:
        try:
            engine.forward.save()
        except Exception:                  
            log.exception("replay seed final persist failed")
    stats["state"] = "done" if stats["settled"] else "empty"
    stats["ts"] = time.time()
    log.info("replay-seeded grading buckets: %s", stats)
    return stats
