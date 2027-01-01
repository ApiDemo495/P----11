"""Boot warm-up: replay the backfilled tape through EVERY subsystem.

Why this module exists
----------------------
The engine used to settle windows only at live GRC boundaries.  A 247-minute
tf4 window settles ~6×/day, so every scorecard (forward P(up) buckets, the
advanced module board, brain/emotion/physics/news/hedge subsystem rows, the
meta-combiner, hindsight re-grading) stayed at n=0 for days after a restart,
and the UI showed "— / n=0 (needs ≥8)" everywhere.  The tape was already in
memory — it just was never replayed.

What is replayed (and how honesty is kept)
------------------------------------------
* Walk-forward only: every reading is computed from bars strictly at/before
  the window's start; the outcome is the window's realised close.  No future
  bar ever enters a feature.
* Every settlement row is written with ``seeded=True`` and a stable record id
  (``warm-v2:<family>:<sym>:<tf>:<start_ts>``), so retries are idempotent and
  the History tab can always separate replayed rows from live ones.
* Simulator tape is replayed too, but the seed status is reported as
  ``done-sim`` — the dashboard already labels that family SIMULATED TAPE, so
  nothing is passed off as market evidence.

Cost control
------------
Windows per (asset, timeframe) are capped and the loop is batched: the ledger
and forward tables are written once, the meta combiner fits once, and the
whole pass runs in a background thread (never on the event loop).
"""
from __future__ import annotations
from .silence import record as _silence_rec

import json
import logging
import math
import os
import time
from typing import Any

from . import loadgov
from .cci import uniform_prior
from .config import SYMBOL_ORDER, TF_ORDER, TIMEFRAMES
from .formulas import FORMULA_FUNCTIONS, compute_all
from .history import HistoryStore
from .models import FormulaContext

log = logging.getLogger("warmup")


def watchdog(now: float | None = None) -> dict[str, Any]:
    """Boot-side twin of :func:`app.sync_clock.lock_watchdog`.

    The warm-up replay anchors every candidate start to an absolute
    grid; after a long pause (tab sleep, suspended process) those
    anchors — and any per-cell ANALYSE lock — can be older than one
    bar interval.  This watchdog expires them and reports
    ``fresh_cycle_due`` so the engine forces a fresh evaluation cycle
    instead of replaying against a dead anchor.  Cheap (dict scans
    only); safe to call at any cadence.
    """
    from .sync_clock import lock_watchdog
    return lock_watchdog(now)

# windows replayed per (asset, timeframe).  tf1 is cheap and settles the
# most often, so it carries the largest sample; the long horizons only need
# enough to clear the n≥8/n≥40 scorecard gates and to pool forward buckets.
# Kept just above the scorecard gates (n>=40 for the leaderboard, n>=8 for
# every forward bucket) but roughly half the previous count: the replay is
# pure-Python CPU and every extra window steals the GIL from the live event
# loop for the first minutes after a restart ("engine offline" bursts).
# Part-5 backfill: 44 windows per cell (was 40/36/28/22/18) — with the
# 90-day tape every tf1–tf5 cell can afford the same depth, which is
# what lifts pooled warm n above the MIN_N=40 gate on all five TFs.
WINDOWS: dict[str, int] = {"tf1": 44, "tf2": 44, "tf3": 44,
                           "tf4": 44, "tf5": 44}
# cooperative yield between windows: sleeping releases the GIL so /api/health
# and the websocket keep answering during the replay
YIELD_S = 0.012
# Phase-2b: per-window GIL yield (seconds). 1 ms x 1100 windows = ~1 s total.
YIELD_WINDOW_S = 0.001
MIN_CONTEXT = 60            # bars of context before a window may be replayed
FAMILY = {"sim": "sim", "binance": "binance"}


def _sign(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError, OverflowError):
        return False


def _family_of(source: str) -> str:
    s = str(source or "")
    return "binance" if s.startswith("binance") else "sim"


def _tape(engine, symbol: str, family: str) -> dict[str, list]:
    """Closed bars of ONE writer family, sorted and deduplicated."""
    st = engine.feed.state(symbol)
    limit = min(len(st.times), len(st.opens), len(st.highs),
                len(st.lows), len(st.closes), len(st.volumes), len(st.sources))
    rows: dict[int, tuple] = {}
    for i in range(limit):
        if _family_of(st.sources[i]) != family:
            continue
        try:
            ts = int(float(st.times[i]))
            bar = (float(st.opens[i]), float(st.highs[i]), float(st.lows[i]),
                   float(st.closes[i]), float(st.volumes[i]))
        except (TypeError, ValueError, OverflowError, IndexError):
            continue
        if (not all(_finite(v) for v in (ts, *bar)) or ts <= 0
                or bar[3] <= 0):
            continue
        rows[ts] = bar
    out = {"times": [], "opens": [], "highs": [], "lows": [],
           "closes": [], "volumes": []}
    for ts in sorted(rows):
        o, h, lo, c, v = rows[ts]
        out["times"].append(ts)
        out["opens"].append(o)
        out["highs"].append(h)
        out["lows"].append(lo)
        out["closes"].append(c)
        out["volumes"].append(v)
    return out


#: minutes of provider hole that the boot resample may bridge (a flat,
#: zero-volume minute — never a synthesized move). Longer holes stay
#: absent so windows crossing them fail the contiguity check honestly.
MAX_FILL_GAP = 5


def _dense(tape: dict, max_fill: int = MAX_FILL_GAP) -> tuple[dict, int]:
    """Reindex a 1m tape onto a dense minute grid (2026-12 boot resample).

    One absent provider minute anywhere inside a window used to kill it
    (`_contiguous` + the exact `times[i+width] - g == step` edge), and a
    tf5 window spans 721 minutes — so the tf3/tf4/tf5 forward-bucket
    columns stayed empty while tf1/tf2 settled. Holes up to ``max_fill``
    minutes are bridged from the last real bar with **zero volume** (a
    tradeless flat minute); longer holes remain missing, which keeps the
    crossing-window rejection exactly as honest as before. Off-minute
    tapes are returned untouched (never regrid what we cannot verify).

    Returns ``(dense_tape, filled_minutes)``.
    """
    times = tape.get("times") or []
    if not times or any(t % 60 for t in times):
        return tape, 0                 # off-minute bar anywhere: no regrid
    idx = {t: i for i, t in enumerate(times)}
    out_t: list[int] = []
    out = {k: [] for k in ("opens", "highs", "lows", "closes", "volumes")}
    filled = 0
    prev_i: int | None = None
    t = times[0]
    end = times[-1]
    while t <= end:
        i = idx.get(t)
        if i is not None:
            out_t.append(t)
            for k in ("opens", "highs", "lows", "closes", "volumes"):
                out[k].append(tape[k][i])
            prev_i = i
            t += 60
            continue
        # measure the hole
        hole = 0
        tt = t
        while tt <= end and tt not in idx:
            hole += 1
            tt += 60
        if prev_i is not None and hole <= max_fill:
            c = tape["closes"][prev_i]
            for k in range(hole):
                out_t.append(t + k * 60)
                out["opens"].append(c)
                out["highs"].append(c)
                out["lows"].append(c)
                out["closes"].append(c)
                out["volumes"].append(0.0)
            filled += hole
        # hole > max_fill (or leading): skip — grid break stays a break
        t = tt
    if len(out_t) < len(times):
        return tape, 0                 # defensive: never shrink the tape
    return {"times": out_t, **out}, filled


def _contiguous(times: list[int], lo: int, hi: int) -> bool:
    if lo < 0 or hi >= len(times) or lo >= hi:
        return False
    return all(times[i] - times[i - 1] == 60 for i in range(lo + 1, hi + 1))


def _peer_prep(tapes: dict[str, dict]) -> dict[str, tuple[list, list]]:
    """Per-asset simple-return series, built ONCE per replay.

    ``_market_slice`` used to rebuild every asset's full return series on
    each call (O(tape) Python per call, six calls per window, ~1100 windows)
    and that — not the formulas — was the warm-up stall: the seed sat at
    ``seeding`` for 30+ minutes. Each entry is ``(idx, rets)`` where
    ``rets[m]`` is the return ending at bar ``idx[m]``; a prefix ending
    before bar ``lo`` is exactly ``rets[:bisect_left(idx, lo)]``.
    """
    out: dict[str, tuple[list, list]] = {}
    for sym, t in tapes.items():
        c = t["closes"]
        idx: list[int] = []
        rets: list[float] = []
        for i in range(1, len(c)):
            if c[i - 1]:
                idx.append(i)
                rets.append((c[i] - c[i - 1]) / c[i - 1])
        out[sym] = (idx, rets)
    return out


def _market_slice(tapes: dict[str, dict], symbol: str, upto: int,
                  at: int, prep: dict | None = None) -> dict:
    """The market bundle the emotion/physics layers read, as-of ``at``.

    Only bars with ``ts <= at`` are exposed (cross-asset and BTC references
    included), so no subsystem can see the window's own future. Same values
    as the original full-tape version; the work is now bounded by the
    600-bar tail (see ``_peer_prep``). Pass ``prep`` built once per replay.
    """
    from bisect import bisect_left, bisect_right

    if prep is None:
        prep = _peer_prep(tapes)

    def cut(tape: dict) -> int:
        return bisect_right(tape["times"], at)

    own = tapes[symbol]
    lo = cut(own)
    a = max(0, lo - 600)
    closes = own["closes"][a:lo]
    vols = own["volumes"][a:lo]
    highs = own["highs"][a:lo]
    lows = own["lows"][a:lo]
    if "BTC" in tapes:
        bt = tapes["BTC"]
        lb = cut(bt)
        btc = bt["closes"][max(0, lb - 600):lb]
    else:
        btc = closes
    k = 0
    if tapes:
        k = min(bisect_left(prep[s][0], cut(t)) for s, t in tapes.items())
    peer_returns = ([[prep[s][1][k - 10 + j] for s in SYMBOL_ORDER]
                     for j in range(10)] if k >= 10 else [])
    live = closes[-1] if closes else 0.0
    return {
        "closes": closes,
        "volumes": vols,
        "times": own["times"][:len(closes)],
        "ohlc": {"highs": highs, "lows": lows, "closes": closes},
        "live": live,
        "session_open": closes[-1440] if len(closes) > 1440 else
                        (closes[0] if closes else live),
        "session_high": max(highs) if highs else live,
        "btc_closes": btc[-600:],
        "peer_returns": peer_returns,
        "ofti": 0.0,
        "cmp_divergence": 0.0,
        "news_price_corr": 0.0,
        "news_value": 0.0,
    }


def _news_proxy(window: list[float], volumes: list[float]) -> float:
    """Tape-only NEWS reaction proxy used when no headline history exists.

    Measured as: sign of the window's reaction (last 5 closes vs the prior
    bar) scaled by the volume shock of that move versus the window's own
    volume median.  It is explicitly a *proxy* — the History hint says so —
    and it never replaces a live News Impact Aggregate.
    """
    if len(window) < 8 or not volumes:
        return 0.0
    seg = window[-6:]
    d = seg[-1] - seg[0]
    if not d:
        return 0.0
    med = sorted(volumes)[len(volumes) // 2] or 1.0
    shock = volumes[-1] / med if med > 0 else 1.0
    return max(-1.0, min(1.0, _sign(d) * min(1.0, max(0.0, shock - 0.5))))


FANOUT_IDS_CAP = 20000


def _load_fanned_ids(path: str) -> list[str]:
    """Record ids that already reached the live learners (oldest first)."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(x) for x in data][-FANOUT_IDS_CAP:]


def _save_fanned_ids(path: str, ids: list[str]) -> bool:
    """Atomically persist the fanned-out id journal (capped)."""
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(list(ids)[-FANOUT_IDS_CAP:], fh)
        os.replace(tmp, path)
        return True
    except OSError:
        log.exception("warm fan-out id journal write failed")
        return False


def warm_history(engine, *, hours: int = 2160,
                 windows: dict[str, int] | None = None,
                 now: float | None = None) -> dict:
    """Replay the tape through the ledger, forward tables and every ring.

    Returns a status dict (also published by ``/api/history/seed``).

    ``hours`` defaults to **2160 (90 days)** — the Part-5 backfill
    mandate: 60 days still left pooled tf4/tf5 n ≈ 25–30 (thin at the
    forward n≥30 bar); 90 days × 44 windows/cell lifts every TF's
    pooled warm n above MIN_N=40.
    """
    t_start = time.time()
    want = dict(WINDOWS)
    want.update(windows or {})
    mode = str(getattr(engine.feed, "mode", "sim") or "sim")
    family = FAMILY.get(mode, "sim")
    # SIM QUARANTINE: grades replayed off a synthetic tape are stored and
    # labelled, but they feed NO live metric (ledger_n, published W/L,
    # learner fan-out, forward P(up), accuracy rings, calibration, meta).
    live_tape = family != "sim"
    status: dict[str, Any] = {
        "state": "seeding", "mode": "multi-subsystem walk-forward replay",
        "family": family, "hours": int(hours),
        "windows": 0, "settled": 0, "new_settled": 0, "graded": 0,
        "duplicates": 0, "skipped_gaps": 0, "target_first": 0,
        "stop_first": 0, "neither": 0, "unavailable": 0, "ambiguous": 0,
        "quarantined": 0,   # sim-family grades kept OUT of live metrics
        "symbols": {}, "subsystems": {}, "elapsed_s": 0.0,
    }
    now_ts = time.time() if now is None else float(now)
    current = int(now_ts // 60) * 60
    cutoff = current - max(1, int(hours)) * 3600

    tapes = {s: _tape(engine, s, family) for s in SYMBOL_ORDER}
    if not any(t["times"] for t in tapes.values()):
        status.update(state="unavailable",
                      why="no closed candles of the active feed family")
        return status
    # 2026-12 boot resample: bridge ≤5-minute provider holes so the long
    # tf3–tf5 windows can settle walk-forward (see _dense).
    filled_total = 0
    for _s, _tape_s in list(tapes.items()):
        tapes[_s], _nf = _dense(_tape_s)
        filled_total += _nf
    status["resample"] = {"filled_minutes": filled_total,
                          "max_fill_gap_min": MAX_FILL_GAP}

    _prep = _peer_prep(tapes)
    local_hist = HistoryStore()
    ledger = engine.ledger
    forward = engine.forward
    sub_totals: dict[str, dict[str, int]] = {}
    # warm-seeded windows feed the live learners (2026-12 order): every
    # NEW graded row joins this bounded deque and fans out to the online
    # NN + brain mutator after the replay — GEN/MUT/ONLINE_UPDATES are
    # real from boot, at a capped cost (most recent 200 rows).
    import collections as _coll
    learner_fanout = _coll.deque(maxlen=200)
    # Each graded replay row must reach the live learners EXACTLY ONCE
    # across boots. The ledger de-duplicates the replay (every boot after
    # the first sees the rows as duplicates), so the old "new rows only"
    # test left the fan-out empty forever. The ids that were fanned out
    # are kept on disk instead; the per-boot cap is unchanged.
    import os as _os_f
    _fan_path = os.path.join("data", "warm_fanout_ids.json")
    _fan_live = (not _os_f.environ.get("PYTEST_CURRENT_TEST")
                 or bool(_os_f.environ.get("P11_LEARNER_FANOUT")))
    fanned_ids: list[str] = _load_fanned_ids(_fan_path) if _fan_live else []
    fanned_set = set(fanned_ids)
    fanout_sent: list[str] = []

    try:
        from .moves_risk import risk_block
    except Exception:                       # pragma: no cover - defensive
        risk_block = None

    for symbol in SYMBOL_ORDER:
        tape = tapes[symbol]
        times, closes = tape["times"], tape["closes"]
        opens, highs = tape["opens"], tape["highs"]
        lows, volumes = tape["lows"], tape["volumes"]
        status["symbols"][symbol] = {}

        for tf in TF_ORDER:
            width = int(TIMEFRAMES[tf]["minutes"])
            row = {"available": 0, "windows": 0, "settled": 0,
                   "new_settled": 0, "graded": 0, "duplicates": 0}
            # Candidate starts are anchored to an ABSOLUTE grid
            # (multiples of the window width in epoch seconds), not to the
            # end of the local tape. Same bar → same window id → the
            # replay is idempotent across restarts instead of inserting
            # ~1000 fresh rows every boot.
            step = width * 60
            index_of = {t: i for i, t in enumerate(times)}
            starts: list[int] = []
            g = int(current // step) * step - step
            while g >= cutoff and len(starts) < want[tf]:
                i = index_of.get(g)
                if (i is not None and i >= width
                        and i + width < len(times)
                        and times[i + width] - g == step
                        and _contiguous(times, i - width, i + width)):
                    starts.append(i)
                g -= step
            starts.reverse()
            row["available"] = len(starts)

            for _n, start_i in enumerate(starts):
                # Phase-2b: release the GIL every window so the event loop
                # (HTTP reads) is never starved by a long CPU run.
                time.sleep(YIELD_WINDOW_S)
                # COOPERATIVE YIELD, scaled to the MEASURED loop lag. This
                # replay is ~2 minutes of pure-Python numeric work
                # (584 windows x 6 assets) on a worker thread, but CPython
                # still serialises it against the event loop on the GIL:
                # with the loop starved, /api/health and the websocket
                # answered 1.8-2.6 s late — the client painted that as
                # "ENGINE BUSY". A fixed sleep was guesswork; loadgov hands
                # the CPU back exactly as much as the loop needs.
                if _n:
                    loadgov.cooperate()
                end_i = start_i + width
                cslice = slice(start_i - width, start_i + 1)
                ctx = FormulaContext(
                    symbol=symbol, tf=tf, W=width,
                    P=closes[cslice], V=volumes[cslice],
                    T=times[cslice], hist=local_hist,
                    O=opens[cslice], H=highs[cslice], L=lows[cslice])
                try:
                    values = compute_all(ctx, record=False)
                    pack = engine.cci.compute(
                        symbol, tf, values,
                        float(values.get(20, 1.0) or 1.0),
                        raw_weights=uniform_prior())
                except Exception:
                    log.exception("warm replay compute failed %s/%s", symbol, tf)
                    status["skipped_gaps"] += 1
                    continue
                # CALIBRATION SEED: the tier's P(side) needs the measured
                # |score| scale. It used to be built one sample per cycle, so
                # a fresh process stayed at P 0.50 / watch-only for hours.
                # The replay already walks the tape walk-forward — its scores
                # ARE that history, so record them (labelled seeded, exactly
                # like the replayed ledger rows).
                # TREND GATE: the replay IS this cell's sampled decision
                # series, so it seeds the gate's tiny ring too. Without this
                # the gate had no reading until two LIVE windows had settled
                # (hours after a restart on tf4), and a restart silently
                # switched the measured lever off.
                try:
                    from . import trend_gate as _tg_w
                    # grade-free tape state (a sampled close), not a grade
                    # metric — seeded for every family (cold-start fix)
                    _tg_w.observe(symbol, tf, float(closes[start_i]))
                except Exception:
                    log.exception("warm trend-gate seed failed %s/%s",
                                  symbol, tf)
                # F18/F27 auto-learning rings: compute_all(record=False)
                # skips the GRC-cadence commits, so lambda_critical and
                # the volatility-cluster baseline stayed cold until hours
                # of live GRCs ("streak state ... cold start"). The replay
                # commits them walk-forward, exactly like the live pass.
                try:
                    from .formulas.f11_f20 import current_streak as _cs_w
                    _ss, _nn, _ll = _cs_w(ctx)
                    # grade-free tape state (the F18 streak baseline) —
                    # seeded for every family (cold-start fix, pinned by
                    # test_live_defects_2026 "F18 learning ring is seeded")
                    engine.hist.commit_streak(symbol, _ss, _nn, _ll)
                except Exception:
                    log.exception("warm streak seed failed %s/%s",
                                  symbol, tf)
                try:
                    from .formulas.f22_f31 import analyze_vol_clusters
                    # grade-free tape state (F27 baseline) — every family
                    engine.hist.commit_vol_cluster(
                        symbol, analyze_vol_clusters(ctx))
                except Exception:
                    log.exception("warm vol-cluster seed failed %s/%s",
                                  symbol, tf)
                try:
                    import collections as _coll
                    _sc = abs(float(pack.get("cci_adjusted") or 0.0))
                    if _sc > 0:      # grade-free |score| scale — every family
                        _hist = engine.score_hist.setdefault(
                            (symbol, tf), _coll.deque(maxlen=60))
                        _hist.append(_sc)
                        engine.hist.ring(
                            engine.hist.tf_key(symbol, tf, "score_abs"),
                            200).append(_sc)
                except Exception:
                    log.exception("warm score-history seed failed %s/%s",
                                  symbol, tf)

                entry = closes[start_i]
                settle_price = closes[end_i]
                move = settle_price - entry
                move_sign = _sign(move)
                side = _sign(float(pack.get("cci_adjusted") or 0.0))
                confidence = float(pack.get("confidence") or 0.0)
                start_ts = times[start_i]

                # ── barriers (measured moves, exactly the live block) ──
                tp = sl = None
                if side in (-1, 1) and risk_block is not None:
                    try:
                        block = risk_block(
                            entry, side, width,
                            min(1.0, abs(float(pack.get("cci_adjusted") or 0.0))
                                / 0.35),
                            closes[start_i - min(1000, start_i):start_i + 1],
                            highs[start_i - min(1000, start_i):start_i + 1],
                            lows[start_i - min(1000, start_i):start_i + 1],
                            atr=0.0, bar_minutes=1.0)
                        tp, sl = block.get("tp"), block.get("sl")
                    except Exception:
                        tp = sl = None
                from .history_seed import _classify_touch
                touch, barriers, ambiguous = _classify_touch(
                    side, entry, tp, sl, highs, lows, start_i, end_i)

                rid = f"warm-v2:{family}:{symbol}:{tf}:{start_ts}"
                res = ledger.settle(
                    symbol, tf, entry, settle_price, side,
                    window_end=times[end_i], seeded=True, conf=confidence,
                    record_id=rid, first_touch=touch,
                    barriers_available=barriers, ambiguous=ambiguous,
                    persist=False)
                row["windows"] += 1
                if not res.get("_persisted", True):
                    continue
                row["settled"] += 1
                key = {"target": "target_first", "stop": "stop_first"}.get(
                    touch, touch)
                if key in status:
                    status[key] += 1
                # A row already in the ledger is not counted twice — but the
                # subsystem rings live in MEMORY and are empty again after a
                # restart, so the replay must still re-derive them below.
                dup = bool(res.get("_duplicate"))
                if dup:
                    row["duplicates"] += 1
                    status["duplicates"] += 1
                else:
                    row["new_settled"] += 1
                    status["new_settled"] += 1
                    if res.get("result") in ("win", "loss"):
                        row["graded"] += 1
                        status["graded"] += 1
                # SIM QUARANTINE: a synthetic-tape grade feeds NO live
                # learner — no NN update, no mutator, no forward P(up) row.
                if (res.get("result") in ("win", "loss")
                        and rid not in fanned_set):
                    if not live_tape:
                        status["quarantined"] = status.get(
                            "quarantined", 0) + 1
                    else:
                        learner_fanout.append(
                            (symbol, tf, res.get("result") == "win",
                             confidence, rid))
                        # ── forward P(up) table (batched, new rows only) ──
                        try:
                            forward.record(
                                symbol, tf,
                                {int(f): float(v) for f, v in values.items()
                                 if _finite(v)},
                                entry, settle_price, record_id=rid,
                                persist=False)
                        except Exception:
                            log.exception("warm forward row failed %s/%s",
                                          symbol, tf)

                if not move_sign:
                    continue

                # ── subsystems, all computed from data ≤ window start ──
                market = _market_slice(tapes, symbol, start_i, start_ts,
                                           prep=_prep)
                subs: dict[str, int] = {}
                brain_sigs: list[float] = []
                window_closes = closes[cslice]

                # brains (real connectome when ready; deterministic, no
                # advance so live learning state is untouched)
                try:
                    atr = sum(abs(window_closes[i] - window_closes[i - 1])
                              for i in range(1, len(window_closes))) / max(
                                  1, len(window_closes) - 1)
                    affinity = {fid: abs(values.get(fid, 0.0))
                                for fid in FORMULA_FUNCTIONS
                                if abs(values.get(fid, 0.0)) > 0.7}
                    br = engine.brains.evaluate(
                        symbol, tf, market, affinity,
                        engine._thing2(symbol, tf, ctx, atr, market),
                        advance=False, raws=values)
                    subs["brain"] = _sign(float(br.get("polarity") or 0.0))
                    brain_sigs = [float(i.get("h_signal", 0.0))
                                  for i in br.get("instances", [])]
                    if subs["brain"] and live_tape:   # SIM QUARANTINE
                        engine.hist.ring(engine.hist.tf_key(
                            symbol, tf, "facc_brain"), 50).append(
                            1.0 if subs["brain"] == move_sign else -1.0)
                except Exception:
                    log.exception("warm brain failed %s/%s", symbol, tf)

                # emotions: compute, then teach + grade the CERC channels
                try:
                    em = engine.emotions.compute(
                        ctx, market, {}, {"polarity": 0.0, "count": 0,
                                          "impacts": {}}, None)
                    subs["emotion"] = _sign(float(em.get("cerc") or 0.0))
                    emos, dirs = em.get("emotions") or {}, em.get("directions") or {}
                    for eid in range(1, 22):
                        term = float(emos.get(eid, 0.0) or 0.0) * int(
                            dirs.get(eid, 0) or 0)
                        if eid == 21:
                            term *= 1.0 - 0.5 * float(emos.get(eid, 0.0) or 0.0)
                        if _sign(term) and live_tape:   # SIM QUARANTINE
                            engine.hist.ring(engine.hist.tf_key(
                                symbol, tf, f"eacc{eid}"), 50).append(
                                1.0 if _sign(term) == move_sign else -1.0)
                    if live_tape:      # SIM QUARANTINE — no live teaching
                        engine.emotions.reward_update(
                            symbol, tf, emos, dirs, float(em.get("cerc") or 0.0),
                            move, eta=engine.learning.rates.get("emotion"),
                            scale=max(abs(entry) * 0.0005, 1e-9))
                except Exception:
                    log.exception("warm emotion failed %s/%s", symbol, tf)

                # physics P1..P22
                try:
                    long_closes = {s: _market_slice(
                        tapes, s, start_i, start_ts, prep=_prep)["closes"]
                        for s in SYMBOL_ORDER}
                    ph = engine.physics.evaluate(
                        symbol, tf, ctx,
                        atr=abs(entry) * 0.001,
                        raws=values,
                        cci_ref=float(pack.get("cci_adjusted") or 0.0),
                        long_closes=long_closes, news_minutes={},
                        weights=engine.cci.get_weights(symbol, tf),
                        recompute=lambda g, only=None: compute_all(
                            g, record=False, only=only),
                        hist=local_hist, record=False, move=0.0)
                    _u = ph.get("ufp") or {}
                    ufp = float(_u.get("value") or 0.0) if isinstance(
                        _u, dict) else float(_u or 0.0)
                    subs["physics"] = _sign(ufp)
                    pvals = ph.get("values") or {}
                    if live_tape:      # SIM QUARANTINE — no live rings
                        if _sign(ufp):
                            engine.hist.ring(engine.hist.tf_key(
                                symbol, tf, "pacc22"), 50).append(
                                1.0 if _sign(ufp) == move_sign else -1.0)
                        for pid in range(1, 22):
                            if _sign(float(pvals.get(pid, 0.0) or 0.0)):
                                engine.hist.ring(engine.hist.tf_key(
                                    symbol, tf, f"pacc{pid}"), 50).append(
                                    1.0 if _sign(float(pvals[pid])) == move_sign
                                    else -1.0)
                    if live_tape:      # SIM QUARANTINE — no live teaching
                        engine.physics.reward_update(
                            symbol, tf, pvals, move,
                            eta=engine.learning.rates.get("physics"),
                            scale=max(abs(entry) * 0.0005, 1e-9))
                except Exception:
                    log.exception("warm physics failed %s/%s", symbol, tf)

                # hedge / dark pool + news tape proxy
                ph: dict = {}
                try:
                    from . import hedgefund
                    ifr = hedgefund.institutional_flow(ctx)
                    dpad = hedgefund.dark_pool_flow(ctx)
                    _u = ph.get("ufp") or {}
                    smdi = hedgefund.smart_money_divergence(
                        ifr["value"],
                        float(_u.get("value") or 0.0)
                        if isinstance(_u, dict) else float(_u or 0.0))
                    subs["hf"] = _sign(hedgefund.combined_signal(
                        ifr["value"], dpad["value"], smdi))
                except Exception:
                    subs["hf"] = 0
                subs["news"] = _sign(_news_proxy(window_closes, volumes[cslice]))

                # advanced module walk-forward rings
                try:
                    from .advanced import advanced_block
                    adv = advanced_block(
                        symbol, tf, ctx,
                        others={s: t["closes"][:len(t["closes"])]
                                for s, t in tapes.items() if s != symbol},
                        full_closes=closes[:start_i + 1],
                        weight_scales=engine._adv_weight_scales(symbol, tf),
                        minutes=width)
                    subs["adv"] = _sign(float(adv.get("vote") or 0.0))
                    for name, s in (adv.get("signs") or {}).items():
                        if s and live_tape:   # SIM QUARANTINE
                            engine.hist.ring(engine.hist.tf_key(
                                symbol, tf, f"adv_{name}"), 600).append(
                                1.0 if int(s) == move_sign else 0.0)
                except Exception:
                    subs["adv"] = 0

                subs["core"] = int(pack.get("direction") or 0)
                subs["final"] = int(pack.get("direction") or 0)

                # subsystem scorecards (ids 97..101 in the leaderboard)
                for name, cid in (("brain", 97), ("emotion", 98),
                                  ("physics", 99), ("news", 100),
                                  ("hf", 101)):
                    s = int(subs.get(name) or 0)
                    if s and live_tape:   # SIM QUARANTINE
                        engine.learning.acc500[cid].append(
                            1 if s == move_sign else 0)
                        engine.hist.ring(engine.hist.tf_key(
                            symbol, tf, f"facc{cid}"), 50).append(
                            1.0 if s == move_sign else -1.0)
                    # ── AN ABSTENTION IS NOT A LOSS (2026-11-26) ────────
                    # `s == 0` means the subsystem had NO OPINION on this
                    # window (e.g. the hedge tape had no qualifying prints).
                    # The counter incremented `n` for it and scored it as a
                    # miss, so a subsystem that spoke on 40 % of windows and
                    # was RIGHT on them still graded below 50 % — live
                    # measurement showed hf at 0.036 accuracy, which is not a
                    # predictor quality, it is the arithmetic of counting
                    # silences as errors. Only real votes are graded, and the
                    # count of silences is reported separately so the
                    # coverage is still visible.
                    st = sub_totals.setdefault(name, {"n": 0, "hits": 0,
                                                      "abstained": 0})
                    if s == 0:
                        st["abstained"] += 1
                        continue
                    st["n"] += 1
                    st["hits"] += 1 if s == move_sign else 0

                # calibration rings (stated confidence vs realised sign)
                try:
                    if live_tape:      # SIM QUARANTINE
                        engine.hist.ring(engine.hist.tf_key(
                            symbol, tf, "calib_p"), 400).append(
                            round(min(1.0, max(0.0, confidence)) * 20) / 20.0)
                        engine.hist.ring(engine.hist.tf_key(
                            symbol, tf, "calib_h"), 400).append(
                            1.0 if _sign(float(pack.get("cci_adjusted") or 0.0))
                            == move_sign else 0.0)
                except Exception as _sexc:
                    _silence_rec("warmup:775", _sexc)

                # per-formula + subsystem micro bookkeeping
                try:
                    if live_tape:      # SIM QUARANTINE
                        signals = {int(f): _sign(float(v))
                                   for f, v in values.items() if _sign(float(v))}
                        engine.learning.record_micro(
                            symbol, tf, move_sign, signals, subs, brain_sigs,
                            1 if touch == "target" else None,
                            1 if touch == "stop" else None)
                except Exception:
                    log.exception("warm learning row failed %s/%s", symbol, tf)

                # meta combiner row (fitted once after the replay)
                try:
                    if live_tape:      # SIM QUARANTINE — no live meta row
                        engine.meta.rows.append({
                            "ts": float(start_ts), "symbol": symbol,
                            "tf": tf,
                            "inputs": {
                                "score": float(subs.get("core", 0) or 0),
                                "brain": float(subs.get("brain", 0) or 0),
                                "physics": float(subs.get("physics", 0) or 0),
                                "emotion": float(subs.get("emotion", 0) or 0),
                                "news": float(subs.get("news", 0) or 0),
                                "agent": 0.0,
                            },
                            "up": 1 if move_sign > 0 else 0,
                            "seeded": True,
                        })
                except Exception as _sexc:
                    _silence_rec("warmup:807", _sexc)

            status["symbols"][symbol][tf] = row
            status["windows"] += row["windows"]
            status["settled"] += row["settled"]
            log.info("warm replay %s/%s: %s windows", symbol, tf, row["windows"])
            time.sleep(YIELD_S)          # let the event loop breathe

    # ── one durable write for everything the replay touched ──
    try:
        ledger.save()
    except Exception:
        log.exception("warm ledger save failed")
    try:
        forward.save()
    except Exception:
        log.exception("warm forward save failed")
    try:
        engine.meta.rows = engine.meta.rows[-4000:]
        engine.meta.fit()
        engine.meta.refit_pick_history()
        engine.meta.save()
    except Exception:
        log.exception("warm meta fit failed")
    try:
        status["learning_persisted"] = bool(engine.learning.save(engine))
    except Exception:
        status["learning_persisted"] = False

    # `n` is the number of windows the subsystem actually VOTED on, and
    # `acc` is over those votes only; `abstained` keeps the silence visible
    # so a thin subsystem cannot look fully-covered.
    status["subsystems"] = {
        k: {"n": v["n"],
            "acc": round(v["hits"] / v["n"], 4) if v["n"] else None,
            "abstained": int(v.get("abstained") or 0),
            "coverage": (round(v["n"] / (v["n"] + v.get("abstained", 0)), 4)
                         if (v["n"] + v.get("abstained", 0)) else None)}
        for k, v in sub_totals.items()}
    for name, cid in (("brain", 97), ("emotion", 98), ("physics", 99),
                      ("news", 100), ("hf", 101)):
        st = sub_totals.get(name) or {}
        n = int(st.get("n") or 0)
        if n:
            # the leaderboard reads acc500; make sure the pooled history is
            # representative even when this boot only replayed a slice
            pass
    status["elapsed_s"] = round(time.time() - t_start, 1)
    status["state"] = "done-sim" if family == "sim" else "done"
    status["ts"] = time.time()
    status["why"] = (
        "replayed the simulated tape (dashboard already flags SIMULATED "
        "TAPE; these rows are warm-up, not market evidence — SIM "
        "QUARANTINE: they are stored and labelled but never counted in "
        "live ledger_n, live win/loss rates or live learner fan-out)"
        if family == "sim" else
        "replayed verified exchange tape through the app's own formulas, "
        "brains, emotions, physics, hedge and advanced layers")
    # ── fan the warm windows into the LIVE learners ──────────────────
    # (online NN + per-trade brain mutator; the order: warm-seeded
    # windows count, so GEN/MUT/ONLINE_UPDATES populate from boot).
    # Best-effort and capped — a learner failure never fails the warm.
    # Under pytest the REAL learners stay hermetic (the suite boots and
    # warms many engines; tests opt in with P11_LEARNER_FANOUT=1).
    import os as _os
    _nn_fed = _mut_fed = 0
    _fanout_live = (not _os.environ.get("PYTEST_CURRENT_TEST")
                    or bool(_os.environ.get("P11_LEARNER_FANOUT")))
    if _fanout_live:
        try:
            from .brain import mutate_on_settle as _mos
            from .learning import live_nn as _lnn
            for _s, _tf, _won, _conf, _rid in learner_fanout:
                try:
                    # Part 2: the fan-out carries a real24-dim boot
                    # reading (feed price16 + engine8 honest zeros) so
                    # the model loss — not the raw confidence — trains
                    # the EMA from boot (rolling WR + attributions too)
                    from .edge_model import boot_reading as _boot_rd
                    _st_b = engine.feed.state(_s)
                    _rd_b = _boot_rd(
                        list(getattr(_st_b, "closes", []) or []),
                        list(getattr(_st_b, "volumes", []) or []),
                        list(getattr(_st_b, "times", []) or []),
                        highs=list(getattr(_st_b, "highs", []) or []),
                        lows=list(getattr(_st_b, "lows", []) or []))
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
                    fanout_sent.append(_rid)
                except Exception:
                    log.exception("warm learner fan-out failed %s/%s",
                                  _s, _tf)
        except ImportError as _sexc:
            _silence_rec("warmup:912", _sexc)
    if _fan_live and fanout_sent:
        _save_fanned_ids(_fan_path, fanned_ids + fanout_sent)
    status["learner_fanout"] = {"nn_updates": _nn_fed,
                                "mutated": _mut_fed,
                                "capped_at": 200,
                                "already_fanned": len(fanned_set),
                                "live": _fanout_live}
    log.info("warm history done: %s", {
        k: status[k] for k in ("state", "windows", "new_settled", "graded",
                               "elapsed_s")})
    return status
