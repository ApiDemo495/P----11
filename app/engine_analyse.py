"""Extracted from app/engine.py (Part-1 modularisation,2026-12-13).

Cohesive cluster: analyse. Methods are re-attached
to PredictionEngine by app/engine.py at import time; module-level
globals from app.engine are injected there too (late binding — no
import cycle).
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time

from . import hedgefund
from . import loadgov as _gov
from .config import (
    CONFIDENCE_FLOOR,
    SYMBOL_ORDER,
    TF_ORDER,
    TIMEFRAMES,
    TWO_TO_ONE_LANE,
)
from .engine_shared import (
    _forward_pick,
    _metacog_block,
    _recheck_prediction,
    _trend_evidence,
    log,
    public_verdict,
    run_pass,
)
from .formulas import FORMULA_FUNCTIONS, compute_all
from .rlsys import damp_all


def _fnames_short(fid) -> str:
    """Short human name for a formula id (Phase-3: shown beside F101 etc.)."""
    try:
        from .formulas import FORMULA_NAMES
        n = FORMULA_NAMES.get(int(fid))
    except (TypeError, ValueError, ImportError):
        n = None
    return str(n)[:40] if n else f"F{fid}"


def start_analyse(self, symbol: str, tf: str = "tf1",
                  source: str = "manual",
                  request_id: str | None = None,
                  abstention: bool | None = None,
                  tier: str | None = None) -> dict:
    if symbol not in SYMBOL_ORDER:
        return {"ok": False, "error": "unknown symbol"}
    if tf not in TF_ORDER:
        return {"ok": False, "error": "unknown timeframe"}
    # Selective WAIT mode enforced globally (Continuous mode removed).
    eff_abst = True if abstention is None else bool(abstention)
    self._analyse_ctx[(symbol, tf)] = {
        "abstention": eff_abst, "tier": tier}
    # HOLD POLICY — per-cell ANALYSE timer (user requirement): one
    # click arms a tf-minute (40/60/130/247/360) background timer on
    # THIS (asset, tf) only.  While it runs the app refuses any
    # other prediction for the same cell; every other cell — and
    # this asset on other timeframes — stays free (5×5 = 25
    # independent predictions).  Only timer expiry re-enables the
    # cell.  The timer starts at the CLICK, before the stages run.
    from . import hold_policy as _hp
    _locks = _hp.cell_locks()
    # NEVER stall behind an expired or uncleared lock: sweep first
    # so a stale timer (crashed run, uncleared file) can only ever
    # have been removed — the refusal below is for a LIVE window.
    _locks.sweep()
    if _locks.locked(symbol, tf):
        _rem = _locks.remaining(symbol, tf)
        return {"ok": False, "error": "cell_locked", "locked": True,
                "symbol": symbol, "tf": tf,
                "locked_until": _locks.until(symbol, tf),
                "remaining_s": round(_rem, 1),
                "minutes_left": int(math.ceil(_rem / 60.0)),
                "why": (f"{symbol} {tf.upper()} is inside its "
                        f"{TIMEFRAMES[tf]['minutes']}-minute analysis "
                        f"window — retry when the countdown ends; other "
                        f"cells are unaffected")}
    # §1.1 stamping: every analyse_* event carries {asset, timeframe,
    # request_id} so the UI can atomically discard superseded work.
    # Latest-wins: a newer request_id for the same cell replaces the
    # queued one — the client never renders a stale analysis.
    rid = str(request_id) if request_id else None
    if rid:
        self._analyse_reqids[(symbol, tf)] = rid
    if self.analyse_job and self.analyse_job.get("status") == "running":
        same = (self.analyse_job.get("symbol") == symbol
                and self.analyse_job.get("tf") == tf)
        if same:
            if rid and not self.analyse_job.get("request_id"):
                self.analyse_job["request_id"] = rid
            return {"ok": True, "symbol": symbol, "tf": tf,
                    "started_at": self.analyse_job["started_at"],
                    "stages": list(self.ANALYSE_STAGES),
                    "already_running": True,
                    "request_id": self.analyse_job.get("request_id")}
        item = (symbol, tf)
        if item not in self._analyse_queue:
            self._analyse_queue.append(item)
        return {"ok": True, "symbol": symbol, "tf": tf,
                "queued": True, "queue_position": len(self._analyse_queue),
                "started_at": None,
                "stages": list(self.ANALYSE_STAGES),
                "request_id": rid}
    # Arm the per-cell window NOW — the job is actually starting.
    # (Queued requests must NOT pre-arm their own lock: the old
    # order locked the cell at ENQUEUE, so the drain refused every
    # queued item with cell_locked and the queue could never run.)
    _locks.start(symbol, tf)
    self.analyse_job = {
        "symbol": symbol, "tf": tf, "source": source,
        "started_at": time.time(), "stages": [],
        "status": "running", "result": None,
        "request_id": rid,
    }
    self._analyse_task = asyncio.create_task(
        self._run_analyse(self.analyse_job))
    return {"ok": True, "symbol": symbol, "tf": tf,
            "started_at": self.analyse_job["started_at"],
            "stages": list(self.ANALYSE_STAGES),
            "request_id": rid}

def _start_queued_analyse(self) -> None:
    """Start the next manual analysis once the running one is done."""
    while self._analyse_queue:
        symbol, tf = self._analyse_queue.pop(0)
        if (self.analyse_job
                and self.analyse_job.get("symbol") == symbol
                and self.analyse_job.get("tf") == tf):
            continue
        try:
            res = self.start_analyse(
                symbol, tf, source="queued",
                request_id=self._analyse_reqids.get((symbol, tf)))
            if isinstance(res, dict) and res.get("ok"):
                return
            # refused (cell locked by a newer manual run, unknown
            # cell, …): drain the NEXT item instead of stranding
            # the whole queue behind one refusal
            log.warning("queued analyse refused for %s|%s: %s",
                        symbol, tf,
                        (res or {}).get("error") if isinstance(res, dict)
                        else res)
        except Exception:
            log.exception("queued analyse failed for %s|%s", symbol, tf)


async def _emit_stage(self, job: dict, stage: str, status: str,
                      t0: float, t1: float, summary: str,
                      data: dict | None = None) -> None:
    entry = {"stage": stage, "status": status,
             "t_start_ms": int(t0 * 1000), "t_end_ms": int(t1 * 1000),
             "duration_ms": round((t1 - t0) * 1000, 1),
             "summary": summary}
    if data is not None:
        entry["data"] = data
    job["stages"].append(entry)
    await self.emit({"type": "analyse_stage", "symbol": job["symbol"],
                     "timeframe": job.get("tf"),
                     "request_id": job.get("request_id"),
                     "stage": entry})

async def _run_analyse(self, job: dict) -> None:
    """User budget: the whole analysis must never exceed 3 minutes.
    The body runs under a hard 175 s watchdog; on timeout the job is
    failed honestly (no silent hang, no partial result shown as done)."""
    try:
        await asyncio.wait_for(self._analyse_body(job), timeout=175.0)
    except TimeoutError:
        job["status"] = "error"
        job["error"] = "analysis exceeded the 175 s budget (3 min cap)"
        log.error("analysis for %s exceeded 175 s budget",
                  job.get("symbol"))
        await self.emit({"type": "analyse_done",
                         "symbol": job.get("symbol"),
                         "asset": job.get("symbol"),
                         "tf": job.get("tf"),
                         "timeframe": job.get("tf"),
                         "request_id": job.get("request_id"),
                         "result": None,
                         "error": "exceeded the 175 s budget "
                                  "(3 minute cap)"})
    except Exception as exc:
        # a crash used to vanish as an unhandled task exception —
        # the UI kept "queued" rows forever and the cell stayed
        # burned behind its timer although NO prediction existed
        job["status"] = "error"
        job["error"] = f"analysis failed: {exc!r}"[:300]
        log.exception("analyse body failed for %s|%s",
                      job.get("symbol"), job.get("tf"))
        await self.emit({"type": "analyse_done",
                         "symbol": job.get("symbol"),
                         "asset": job.get("symbol"),
                         "tf": job.get("tf"),
                         "timeframe": job.get("tf"),
                         "request_id": job.get("request_id"),
                         "result": None,
                         "error": job["error"]})
    finally:
        if job.get("status") == "running":      # defensive: never stuck
            job["status"] = "done" if job.get("result") else "error"
        try:
            self._journal_analyse(job)
        except Exception:
            log.exception("analyse journal write failed")
        # a FAILED analysis seals nothing — give the cell back
        # instead of burning its whole window behind a crash
        # ("it locked my eth for timer" with no usable prediction)
        if job.get("status") == "error":
            try:
                from . import hold_policy as _hp_rel
                _hp_rel.cell_locks().clear(job["symbol"], job["tf"])
            except Exception:
                pass
        self._start_queued_analyse()

def _journal_analyse(self, job: dict) -> None:
    """Issue 3 — durable memory of EVERY analysis: what was decided,
    what it learned (verdict/lock/hindsight) and, when the window
    settles, how it turned out. Append-only JSONL under data/, capped
    so the file cannot grow without bound."""
    path = os.environ.get("ANALYSE_JOURNAL_PATH",
                          os.path.join("data", "analyses.jsonl"))
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    res = job.get("result") or {}
    lock = res.get("prediction_lock") or {}
    rec = {
        "ts": time.time(),
        "started_at": job.get("started_at"),
        "symbol": job.get("symbol"),
        "tf": job.get("tf"),
        "source": job.get("source"),
        "status": job.get("status"),
        "error": job.get("error"),
        "signal": res.get("signal"),
        "confidence": res.get("confidence"),
        "verdict": res.get("verdict"),
        "gate_ok": res.get("gate_ok"),
        "issue_note": res.get("issue_note"),
        "lock_id": lock.get("id"),
        "locked": bool(lock.get("locked")),
        "lock_side": lock.get("side"),
        "recheck": (res.get("recheck") or {}).get("verdict"),
        "recheck_passed": (res.get("recheck") or {}).get("passed"),
        "elapsed_ms": res.get("elapsed_ms"),
    }
    # what it LEARNED to change: the AI correction + hindsight note,
    # when present, are the actionable "needs to change" record
    corr = res.get("ai_correction") or res.get("correction")
    if corr:
        rec["ai_correction"] = {
            "by": corr.get("by"), "direction": corr.get("direction"),
            "reason": (corr.get("reason") or "")[:400]}
    hz = res.get("hindsight") or {}
    if hz:
        rec["hindsight"] = {k: hz.get(k)
                            for k in ("outcome", "note", "rate", "n")
                            if k in hz}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    # cap: keep the newest 2000 records
    try:
        if os.path.getsize(path) > 4_000_000:
            with open(path, encoding="utf-8") as fh:
                lines = fh.readlines()
            with open(path, "w", encoding="utf-8") as fh:
                fh.writelines(lines[-2000:])
    except OSError:
        pass


def _realign_after_flips(_lv, direction, cyc, minutes, entry_used, sl,
                         ratio_used, tps, levels_source):
    """Side invariant: re-align a frozen level contract to the FINAL side.

    The PA-structure and counter-structure guards can flip ``direction``
    AFTER the first mirror pass, which left the card publishing a SELL
    headline over a BUY ladder (live defect 2026-12).  Called once, after
    the last possible direction mutation and before any level is read.

    Returns ``(lv, entry, sl, ratio, tps, levels_source)`` with the pair
    reflected about the entry at its FROZEN distances (``levels.mirror``)
    and the per-horizon rungs rebuilt for the new side.  A contract that
    cannot be mirrored drops to a one-rung preview on the final side —
    a wrong-side level is not a level at all.
    """
    if not _lv or int(direction or 0) not in (-1, 1):
        return _lv, entry_used, sl, ratio_used, tps, levels_source
    # NEVER TRUST THE LABEL: read the pair's own geometry.  A frozen
    # contract can carry `direction: +1` over a stop that sits ABOVE its
    # entry (live defect 2026-12-17: BUY entry 278,987.95 with SL
    # 279,883.78 and TP 280,779.61 → the ladder's stop was on the trade's
    # own side, so "risk" was a second target).  The old guard compared
    # the stored label to the final side and returned early when they
    # matched, which published exactly that pair.  Geometry decides.
    _d_lv = int(direction)
    try:
        _e_lv = float(_lv.get("entry") or 0.0)
        _tp_lv = float(_lv.get("tp") or 0.0)
        _sl_lv = float(_lv.get("sl") or 0.0)
    except (TypeError, ValueError):
        _e_lv = _tp_lv = _sl_lv = 0.0
    _geom_ok = (_e_lv > 0 and _tp_lv > 0 and _sl_lv > 0
                and (_tp_lv - _e_lv) * _d_lv > 0        # target ahead
                and (_e_lv - _sl_lv) * _d_lv > 0)       # stop behind
    if int(_lv.get("direction") or 0) == _d_lv and _geom_ok:
        return _lv, entry_used, sl, ratio_used, tps, levels_source
    if int(_lv.get("direction") or 0) == _d_lv and not _geom_ok:
        log.warning("analyse frozen contract on %s|%s claims side %+d but "
                    "its own ladder is entry %.8g / tp %.8g / sl %.8g — "
                    "re-deciding the side from the geometry",
                    getattr(cyc, "symbol", "?"), getattr(cyc, "tf", "?"),
                    _d_lv, _e_lv, _tp_lv, _sl_lv)
        # the stored pair is self-contradictory: let levels.mirror()
        # rebuild it about the entry so the published stop is behind it
        _lv = {**_lv, "direction": -_d_lv}
    try:
        from .levels import mirror as _lv_mirror
        _m = _lv_mirror(dict(_lv), int(direction))
    except (ImportError, TypeError, ValueError, AttributeError):
        _m = None
    _entry0 = float(entry_used or _lv.get("entry") or 0.0)
    _sl0 = float(sl or _lv.get("sl") or 0.0)
    _tp0 = float(_lv.get("tp") or 0.0)
    _mins = list(minutes or [])
    if not _m:
        _tps2 = ([{"k": 1,
                   "minutes": int(_mins[-1]) if _mins else 0,
                   "level": round(_entry0 + int(direction)
                                  * abs(_tp0 - _entry0), 6)}]
                 if _tp0 > 0 and _entry0 > 0 else [])
        _sl2 = (_entry0 - int(direction) * abs(_sl0 - _entry0)
                if _sl0 > 0 and _entry0 > 0 else _sl0)
        log.info("analyse contract %s could not mirror — dropped to a "
                 "one-rung preview on side %+d", "levels", int(direction))
        return (None, _entry0, _sl2, None, _tps2,
                ("preview only — frozen contract could not mirror onto "
                 "the final side"))
    _lv2 = {**_lv, **_m, "mirrored": True,
            "side": ("LONG" if int(direction) > 0 else "SHORT")}
    _entry2 = float(_lv2["entry"])
    _sl2 = float(_lv2["sl"])
    _tps2 = [{"k": t.k, "minutes": t.minutes,
              "level": round(float(_entry2 + int(direction)
                                   * abs(float(t.level) - _entry2)), 6)}
             for t in ((getattr(cyc, "targets", None) or [])
                       if cyc is not None else [])
             if getattr(t, "level", None)]
    if not _tps2:
        _tps2 = [{"k": 1, "minutes": int(_mins[-1]) if _mins else 0,
                  "level": round(float(_lv2["tp"]), 6)}]
    log.info("analyse levels re-aligned to final side %+d "
             "(contract was %+d)", int(direction),
             int(_lv.get("direction") or 0))
    return (_lv2, _entry2, _sl2, _lv2.get("ratio"), _tps2,
            str(levels_source or "") + " · mirrored onto the final side")


async def _analyse_body(self, job: dict) -> None:
    symbol, tf = job["symbol"], job["tf"]
    t_job0 = time.time()
    await self.emit({"type": "analyse_started", "symbol": symbol,
                     "asset": symbol, "tf": tf, "timeframe": tf,
                     "request_id": job.get("request_id"),
                     "started_at": job["started_at"],
                     "stages": list(self.ANALYSE_STAGES)})
    store: dict = {}
    try:
        # 1 ── formulas: every value, every timeframe, timed ----------
        t0 = time.time()
        raws, per_tf_ms = {}, {}
        # EVERY heavy stage of this job runs on a worker thread. The job
        # is auto-triggered every 45 s and is ~10-20 s of pure-CPU
        # analytics; inline in this async def it owned the event loop,
        # so /api/health, the websocket and the snapshot build all
        # stalled behind it. That is the "ENGINE BUSY" banner — measured
        # at clock.handler_ms ~10400 — not a slow network.
        def _stage_formulas():
            out, ms = {}, {}
            for t in TF_ORDER:
                _gov.cooperate()
                ctx = self.build_ctx(symbol, t)
                anoms: list = []
                f0 = time.perf_counter()
                out[t] = compute_all(ctx, record=False, anomalies=anoms)
                ms[t] = round((time.perf_counter() - f0) * 1000, 1)
            return out, ms

        raws, per_tf_ms = await run_pass(_stage_formulas)
        store["raws"] = raws
        # HARD GUARD (user order): a prediction may never seal
        # without formulas actually producing readings — the failed
        # run must fail loudly, not lock a timer on an empty brain
        if not raws or not any(raws.get(t) for t in TF_ORDER):
            raise RuntimeError(
                "formulas stage produced no readings — refusing to "
                "seal a prediction that never used the formulas")
        nz = sum(1 for t in TF_ORDER for v in raws[t].values()
                 if abs(v) > 1e-9)
        total = sum(len(v) for v in raws.values())
        top = sorted(
            ((v, t, fid) for t in TF_ORDER for fid, v in raws[t].items()),
            key=lambda r: -abs(r[0]))[:5]
        await self._emit_stage(
            job, "formulas", "done", t0, time.time(),
            f"{nz}/{total} readings non-zero · top: " + ", ".join(
                f"F{fid}@{t.upper()}={v:+.3f}" for v, t, fid in top),
            {"nonzero": nz, "total": total, "per_tf_ms": per_tf_ms})
        # 2 ── PRICE ACTION (Part-2 mandate: Stage 2 of 10) -----------
        # Six-pillar detector registry (≥150 named detectors) with
        # 2-step verification. This report is the ONE source the
        # sidechain fold, the structure guard and the RECHECK stage
        # consult (each stashes/reads it per (symbol, tf)).
        t0 = time.time()

        def _stage_price_action():
            from .config import TIMEFRAMES as _TF_pa
            from .price_action import analyze as _pa_an2
            from .price_action import read as _pa_rd2
            from .price_action import set_guard as _set_guard2
            from .price_action import stash_pa as _stash_pa2
            from .price_action import structure_guard as _struct_guard2
            _st = self.feed.state(symbol)
            _times = list(getattr(_st, "times", []) or [])
            _bars = [{"t": int(_times[i]), "o": float(_st.opens[i]),
                      "h": float(_st.highs[i]), "l": float(_st.lows[i]),
                      "c": float(_st.closes[i]), "v": float(_st.volumes[i])}
                     for i in range(len(_times)) if _times[i] > 0]
            _price = float(self.feed.prices().get(symbol, 0.0) or 0.0)
            _pa2: dict = {"direction": 0, "score": 0.0, "strong": False,
                          "reason": "price action unavailable", "atr": 0.0}
            _rep2 = None
            if _bars and _price > 0:
                _pa2 = _pa_rd2(
                    _times, list(_st.opens), list(_st.closes),
                    list(_st.highs), list(_st.lows), list(_st.volumes),
                    price=_price, now=time.time())
                _rep2 = _pa_an2(
                    symbol, tf, bars_1m=_bars, price=_price,
                    tf_minutes=int((_TF_pa.get(tf) or {}).get("minutes")
                                   or 40))
            if _rep2 is not None:
                _set_guard2(symbol, tf, _struct_guard2(
                    _rep2, _price, float(_pa2.get("atr") or 0.0)))
                _stash_pa2(symbol, tf, _rep2)
            else:
                _set_guard2(symbol, tf, {"block_bull": False,
                                         "block_bear": False,
                                         "reasons": [], "levels": []})
                _stash_pa2(symbol, tf, None)
            return {"pa": _pa2, "rep": _rep2}

        pa_pack = await run_pass(_stage_price_action)
        store["price_action_read"] = (pa_pack or {}).get("pa")
        store["price_action"] = (pa_pack or {}).get("rep")
        _pa_s2 = store["price_action"]
        if _pa_s2:
            _cnt_s2 = _pa_s2.get("counts") or {}
            _zone_s2 = _pa_s2.get("trigger_price_zone") or [0.0, 0.0]
            await self._emit_stage(
                job, "price_action", "done", t0, time.time(),
                f"pa_score {float(_pa_s2.get('pa_score') or 0):+.2f}"
                f" · confluence {_pa_s2.get('pa_confluence_count', 0)}"
                f" verified · {_pa_s2.get('detector_registry_size', 0)}"
                f" detectors · {_cnt_s2.get('total', 0)} events"
                f" · trigger {_zone_s2[0]:.6g}–{_zone_s2[1]:.6g}",
                {"pa_score": _pa_s2.get("pa_score"),
                 "pa_direction": _pa_s2.get("pa_direction"),
                 "confluence": _pa_s2.get("pa_confluence_count"),
                 "events": _cnt_s2.get("total"),
                 "registry": _pa_s2.get("detector_registry_size"),
                 "source_delta_bps": _pa_s2.get("source_delta_bps")})
        else:
            await self._emit_stage(
                job, "price_action", "skipped", t0, time.time(),
                "no closed tape yet — price-action stage had nothing "
                "to read", {"events": 0})
        # 3 ── emotions (brain consensus feeds them) -------------------
        t0 = time.time()
        market = self._build_market(symbol)
        news_agg = self.news.aggregate(symbol)
        def _stage_emotions():
            out = {}
            for t in TF_ORDER:
                _gov.cooperate()
                ctx = self.build_ctx(symbol, t)
                atr = self._atr(ctx)
                thing2 = self._thing2(symbol, t, ctx, atr, market)
                affinity = {fid: abs(v) for fid, v in raws[t].items()
                            if abs(v) > 0.7}
                br = self.brains.evaluate(symbol, t, market, affinity,
                                          thing2, advance=False,
                                          raws=raws[t])
                _gov.cooperate()   # brain pass is a long quantum
                em = self.emotions.compute(ctx, market, br, news_agg, None)
                _gov.cooperate()
                from .emotion import CHANNELS as _ECH
                _pe = (em.get("primary_emotion") or {})
                dom = _pe.get("name") or _ECH[
                    max(em["emotions"], key=em["emotions"].get)][1]
                # full pass kept for the §5 committee vote (the
                # contrarian agent reads cerc_vectors + raw channels)
                out[t] = {"_full": em,
                          "cerc": round(em["cerc"], 4),
                          "top_emotion": str(dom),
                          "fear_greed": (em.get("fear_greed") or {}).get("index"),
                          "valence": (em.get("core_affect") or {}).get("valence"),
                          "brain_state": br["dominant"],
                          "polarity": br["polarity"]}
            return out

        em_out = await run_pass(_stage_emotions)
        store["emotions"] = em_out
        e1 = em_out[tf]
        await self._emit_stage(
            job, "emotions", "done", t0, time.time(),
            f"CERC {e1['cerc']:+.4f} · top {e1['top_emotion']} · "
            f"brain {e1['brain_state']} ({e1['polarity']:+d})",
            em_out)
        # 3 ── physics (P1..P21 + UFP) --------------------------------
        t0 = time.time()
        long_closes = {sym: list(self.feed.state(sym).closes)
                       for sym in SYMBOL_ORDER}
        news_minutes = self.news.arrival_minutes_last(600)
        def _stage_physics():
            out = {}
            for t in TF_ORDER:
                _gov.cooperate()
                ctx = self.build_ctx(symbol, t)
                w = self.cci.get_weights(symbol, t)
                comp_core = {fid: raws[t].get(fid, 0.0)
                             for fid in FORMULA_FUNCTIONS}
                wsum = sum(w.get(fid, 0.0) for fid in comp_core) or 1.0
                cci_ref = sum(w.get(fid, 0.0) * v
                              for fid, v in comp_core.items()) / wsum

                def _recompute(c, only=None):
                    return compute_all(c, record=False, only=only)
                ph = self.physics.evaluate(
                    symbol, t, ctx, atr=self._atr(ctx), raws=raws[t],
                    cci_ref=cci_ref, long_closes=long_closes,
                    news_minutes=news_minutes, weights=w,
                    recompute=_recompute, hist=self.hist, record=False)
                mech = ph.get("mechanisms") or []
                out[t] = {
                    "ufp": round(ph["ufp"]["value"], 4),
                    "wfcp": round(ph["wfcp"], 4),
                    "drpt": round(ph["drpt"], 4),
                    "gspi": round(ph["gspi"], 4),
                    "mech_active": sum(1 for m in mech if m["active"]),
                    "mech_total": len(mech),
                }
            return out

        phys_out = await run_pass(_stage_physics)
        store["physics"] = phys_out
        pe = phys_out[tf]
        await self._emit_stage(
            job, "physics", "done", t0, time.time(),
            f"UFP {pe['ufp']:+.4f} · {pe['mech_active']}/{pe['mech_total']} "
            f"mechanisms active · WFCP {pe['wfcp']:.3f} DRPT {pe['drpt']:.3f}",
            phys_out)
        # 4 ── news ----------------------------------------------------
        t0 = time.time()
        await run_pass(self.news.refresh)
        agg = await run_pass(self.news.aggregate, symbol)
        news_out = {"value": agg["value"], "niv": agg["niv"],
                    "count": agg["count"],
                    "dropped": agg.get("relevance_dropped", 0),
                    "critical": agg.get("critical", {}).get("active", False),
                    "impacts": agg["impacts"]}
        store["news"] = news_out
        await self._emit_stage(
            job, "news", "done", t0, time.time(),
            f"NIV {news_out['niv']:+.3f} · {news_out['count']} items · "
            f"{news_out['dropped']} dropped by relevance gate"
            + (" · ⚠ CRITICAL" if news_out["critical"] else ""),
            news_out)
        # 5 ── hedge / dark-pool ---------------------------------------
        t0 = time.time()
        def _stage_hedge():
            out = {}
            for t in TF_ORDER:
                ctx = self.build_ctx(symbol, t)
                ifr = hedgefund.institutional_flow(ctx)
                dpad = hedgefund.dark_pool_flow(ctx)
                smdi = hedgefund.smart_money_divergence(
                    ifr["value"], store["emotions"][t]["polarity"])
                out[t] = {
                    "ifr": round(ifr["value"], 4),
                    "dpad": round(dpad["value"], 4),
                    "smdi": round(smdi, 4),
                    "combined": round(hedgefund.combined_signal(
                        ifr["value"], dpad["value"], smdi), 4),
                }
            return out

        hedge_out = await run_pass(_stage_hedge)
        store["hedge"] = hedge_out
        he = hedge_out[tf]
        await self._emit_stage(
            job, "hedge", "done", t0, time.time(),
            f"combined {he['combined']:+.4f} · IFR {he['ifr']:+.3f} · "
            f"dark-pool {he['dpad']:+.3f} · smart-money {he['smdi']:+.3f}",
            hedge_out)
        # 6 ── BRAIN RECHECK: the 4 brains recheck EVERY system, twice
        # (user order 2026-11-29: "each emotion each formula each
        # physics each hedge each news system gets rechecked by 4 brains
        # 2 times and then by ai agent offline one and then by ai api").
        # Two settle rounds over the live connectome — read-only
        # (`advance=False`: an analysis never trains anything) but each
        # round is a real second computation at a deeper settle depth.
        # Every brain votes agree/disagree with every system's own
        # directional reading; the consensus travels with the final call
        # as a voter and the disagreements are printed — never a silent
        # override, never hidden.
        t0 = time.time()

        def _system_dirs():
            try:
                _w = self.cci.get_weights(symbol, tf)
                _cc = sum(_w.get(fid, 0.0) * raws[tf].get(fid, 0.0)
                          for fid in FORMULA_FUNCTIONS)
            except Exception:
                _cc = 0.0

            def _sg(v):
                return 1 if float(v or 0) > 1e-9 else \
                    (-1 if float(v or 0) < -1e-9 else 0)
            return {
                "formulas": _sg(_cc),
                "emotions": _sg((em_out[tf] or {}).get("cerc")),
                "physics": _sg((phys_out[tf] or {}).get("ufp")),
                "news": _sg(news_out.get("niv")),
                "hedge": _sg((hedge_out[tf] or {}).get("combined")),
            }

        def _stage_brain_recheck():
            report: dict = {"rounds": [],
                            "systems": {n: {"agree": 0, "dispute": 0,
                                            "neutral": 0}
                                        for n in ("formulas", "emotions",
                                                  "physics", "news",
                                                  "hedge")},
                            "n_voters": 8}
            sig_total = 0
            for rnd, settle in ((1, 1), (2, 2)):
                _gov.cooperate()
                sys_dir = _system_dirs()
                ctx = self.build_ctx(symbol, tf)
                br = self.brains.evaluate(
                    symbol, tf, market,
                    {fid: abs(v) for fid, v in raws[tf].items()
                     if abs(v) > 0.7},
                    self._thing2(symbol, tf, ctx, self._atr(ctx), market),
                    advance=False, settle_steps=settle, raws=raws[tf])
                _gov.cooperate()
                inst_votes = []
                for inst in br.get("instances") or []:
                    sig = (1 if float(inst.get("signal") or 0) > 1e-6
                           else -1 if float(inst.get("signal") or 0)
                           < -1e-6 else 0)
                    sig_total += sig
                    row = {"brain": inst.get("id"), "signal": sig}
                    for name, sdir in _system_dirs().items():
                        if sig == 0 or sdir == 0:
                            report["systems"][name]["neutral"] += 1
                            row[name] = 0
                        elif sig == sdir:
                            report["systems"][name]["agree"] += 1
                            row[name] = 1
                        else:
                            report["systems"][name]["dispute"] += 1
                            row[name] = -1
                    inst_votes.append(row)
                report["rounds"].append({
                    "round": rnd, "settle_steps": settle,
                    "consensus": br.get("consensus"),
                    "polarity": br.get("polarity"),
                    "agreement": br.get("agreement"),
                    "systems": sys_dir,
                    "brains": inst_votes})
            for name, v in report["systems"].items():
                tot = v["agree"] + v["dispute"]
                v["agreement"] = (round(v["agree"] / tot, 4)
                                  if tot else None)
                v["disputed"] = bool(tot and v["dispute"] > v["agree"])
            report["consensus_direction"] = (
                1 if sig_total > 0 else -1 if sig_total < 0 else 0)
            report["consensus_strength"] = round(
                abs(sig_total) / 8.0, 4)
            return report

        br_recheck = await run_pass(_stage_brain_recheck)
        store["brain_recheck"] = br_recheck
        _disputed = [n for n, v in br_recheck["systems"].items()
                     if v.get("disputed")]
        _bd = br_recheck["consensus_direction"]
        await self._emit_stage(
            job, "brain_recheck", "done", t0, time.time(),
            "4 brains × 2 rounds over 5 systems · consensus "
            + ("BUY" if _bd > 0 else "SELL" if _bd < 0 else "split")
            + f" (strength {br_recheck['consensus_strength']:.2f})"
            + (f" · disputed: {', '.join(_disputed)}" if _disputed
               else " · all five systems confirmed"),
            br_recheck)
        # 7 ── AI review: offline agent first, then the optional API --
        await self._analyse_ai_review(job, store, tf)
        # 7 ── final: authoritative fusion + box ------------------------
        t0 = time.time()
        # Phase-2b: Stage-10 sub-timers (ms) — reported in the final stage data.
        _ft: dict[str, float] = {}
        _pp = time.perf_counter()
        res_pack = await run_pass(
            self.compute_asset, symbol, record=False, display=True)
        _ft["compute"] = round((time.perf_counter() - _pp) * 1000, 1)
        _pp = time.perf_counter()
        # FRESH-FIRST (user order 2026-11-29: "it calculates everything
        # after I click analysis" — the box used to serve the PREPARED
        # `last_result` and only fill gaps from this run, so the numbers
        # were computed before the click). The FRESH compute of THIS
        # click is the base; the cached card and the live cycle fill
        # only fields the fresh pass does not carry. The window lock
        # itself stays read-only (it changes only at the window
        # boundary) — but the answer in this box is computed NOW.
        _disp = getattr(self, "display_systems", {}).get((symbol, tf)) or {}
        _fresh = res_pack.get(tf) or {}
        _cyc_pre = self.cycles.get((symbol, tf))
        res = dict(_fresh)
        _cached = dict(self.last_result.get((symbol, tf)) or {})
        _fill = {
            "direction": (_fresh.get("direction")
                          or getattr(_cyc_pre, "direction", None)
                          or _disp.get("direction")),
            "confidence": (_fresh.get("confidence")
                           if _fresh.get("confidence") is not None
                           else getattr(_cyc_pre, "confidence", None)),
            "tier": (_fresh.get("tier") or _disp.get("tier")
                     or getattr(_cyc_pre, "tier", None)),
            "issue_note": (_fresh.get("issue_note")
                           or _disp.get("issue_note")
                           or getattr(_cyc_pre, "issue_note", None)),
            "gate_ok": (_fresh.get("gate_ok")
                        if _fresh.get("gate_ok") is not None
                        else getattr(_cyc_pre, "gate_ok", None)),
            "atr": _fresh.get("atr"),
            "ladder": _fresh.get("ladder") or _disp.get("ladder"),
            "tape_regime": (_fresh.get("tape_regime")
                            or _disp.get("tape_regime")),
        }
        for _src in (_fill, _cached):
            for _k, _v in _src.items():
                if res.get(_k) is None and _v is not None:
                    res[_k] = _v
        # what the SEALED WINDOW says, kept beside the fresh answer so
        # any divergence is NAMED (the blue worth-it box reads it)
        locked_call = None
        if _cyc_pre is not None and getattr(_cyc_pre, "direction", 0):
            locked_call = {
                "direction": int(_cyc_pre.direction),
                "confidence": getattr(_cyc_pre, "confidence", None),
                "entry": getattr(_cyc_pre, "entry", None),
                "contract_id": ((getattr(_cyc_pre, "level_contract",
                                         None) or {}).get("id")),
                "direction_source": getattr(_cyc_pre,
                                            "direction_source", None),
            }
        price = self.feed.prices().get(symbol, 0.0)
        atr = float(res.get("atr") or self._atr(self.build_ctx(symbol, tf)))
        # ── THE SIDE THE APP ACTUALLY PUBLISHES (live defect 2026-11-27)
        # The card said "BUY", the note said "side FLIPPED to SELL", and
        # the sealed TP/SL were the BUY ones. Cause: verdict.resolve() is
        # the one place the trend interaction resolves a side (it can
        # FLIP a chase), but this function took only three of its four
        # return values — `side_out` was discarded — and then published
        # `res["direction"]`, which no longer carried the flip because
        # the double-check pass had overwritten it afterwards. So the
        # note and the side described different trades. Resolve ONCE,
        # here, and publish that side with the levels priced from it.
        direction = int(res.get("direction") or 0)
        if direction == 0:
            # NEVER FLAT (user order 2026-11-29: "it either gives buy
            # or sell signal — it can't give hold or flat signals").
            # compute_asset's side chain always resolves a side; if a
            # caller hands this stage a raw pack with direction 0, the
            # SAME chain resolves it here — never the third fallback
            # ladder this used to be (another contradiction removed).
            from .sidechain import resolve as _chain_r2
            _fwf = _forward_pick(self, symbol, tf,
                                 (store.get("raws") or {}).get(tf) or {})
            _bd2 = store.get("brain_recheck") or {}
            try:
                from .price_action import pa_sidechain_evidence as _pa_ev2
                _pa_fold2 = _pa_ev2(symbol, tf)
            except Exception:  # noqa: BLE001 — PA fold optional
                _pa_fold2 = {}
            _side2, _src2, _tr2x = _chain_r2({
                "score": float(res.get("cci_adjusted") or 0.0),
                "gate": float((res.get("ladder") or {}).get("noise_floor")
                              or 0.02),
                "conf": float(res.get("confidence") or 0.0),
                "lock": int((locked_call or {}).get("direction") or 0),
                "fwd_side": int(_fwf.get("side") or 0),
                "fwd_edge": float(_fwf.get("edge") or 0.0),
                "brain_side": int(_bd2.get("consensus_direction") or 0),
                "brain_str": float(_bd2.get("consensus_strength") or 0.0),
                **_pa_fold2,
            })
            direction = int(_side2)
            res["direction"] = direction
            res["direction_source"] = str(_src2)
            res["direction_fallback"] = (
                "side chain tier '" + str(_src2) + "' resolved the "
                "missing side (analyse belt-and-braces; compute_asset "
                "should have resolved it)")
            res["side_chain_trace"] = _tr2x
        conf = float(res.get("confidence") or 0.0)
        _side_resolved = direction
        try:
            from .verdict import resolve as _v_resolve
            _ok_r, _vd_r, _nt_r, _side_r = _v_resolve(
                symbol, tf, direction, conf, res.get("tier"),
                res.get("issue_note"))
            if (int(_side_r or 0) in (-1, 1) and int(_side_r) != direction
                    and not (res.get("impulse_rescue") or {})
                    .get("applied")):
                _side_resolved = int(_side_r)
                res["direction_resolved_from"] = direction
                res["trend_flip"] = {
                    "applied": True, "from": direction,
                    "to": _side_resolved,
                    "why": str(_nt_r or ""),
                    "source": "verdict.resolve",
                }
                log.info("side resolved %s/%s %+d -> %+d by the verdict "
                         "rule", symbol, tf, direction, _side_resolved)
        except Exception:
            log.exception("side resolution failed %s/%s", symbol, tf)
            _side_resolved = direction
        # ── THE 2:1 SIDE LABEL (2026-11-28) ─────────────────────────
        # This block used to REVERSE the engine's side on the 2:1 lane.
        # It no longer does, and the reason is worth recording because
        # the statistic that motivated it is real and still true: on the
        # app's own 2:1 walk the shipped side landed target-first 8 times
        # out of 48 resolved (16.7 %, exact binomial p = 0.0081 against
        # the fair 1/3), and the reverse lands 40/48.
        #
        # But a flip cannot add money to a fixed 2:1 pair. A resolved
        # trade books +2R or -1R and nothing else, so reversing the side
        # moves P&L between the resolved book (-24.0R) and the time-out
        # book (+24.8R) and leaves the total at -0.82R either way. It
        # makes 83.3 % of RESOLVED trades "win" while the account does
        # not move — a loser's illusion. Acting on it would have placed
        # the user's trades on a side whose only justification is a
        # relabelled sample from one 2.5-month regime.
        #
        # So the finding is PUBLISHED as a label (`rr_geometry.
        # side_policy()`, size_authority 0.0) and the engine keeps its
        # own side. It is re-enabled only by a locked out-of-sample walk
        # on a new regime that shows profit, not just a race label.
        if tf == TWO_TO_ONE_LANE and _side_resolved in (-1, 1):
            from .rr_geometry import side_policy as _rr_side
            _sp = _rr_side()
            res["two_to_one_side_note"] = {
                "applied": False,
                "lane": tf,
                "side_kept": _side_resolved,
                "observed_rate": _sp["rate_observed"],
                "flipped_rate": _sp["rate_flipped"],
                "p_value": _sp["p_value"],
                "size_authority": _sp["size_authority"],
                "why": ("the 2:1 race is measurably one-sided in this "
                        "sample, but reversing it relabels the book "
                        "without changing P&L (-0.82R either way), so the "
                        "engine does not act on it"),
            }
        if _side_resolved != direction:
            # keep the pre-flip side visible for the UI's divergence note
            if res.get("direction_cci") is None:
                res["direction_cci"] = direction
            res["direction"] = _side_resolved
            res["signal"] = ("BUY" if _side_resolved > 0
                             else "SELL")
            direction = _side_resolved
        minutes = TIMEFRAMES[tf]["targets"]
        # ONE source of truth for levels (user: "which is real?"):
        # the LOCKED cycle levels — the same entry/TP/SL the chart,
        # calls table and (armed) trader use. The old finale mixed
        # confidence-projected TPs (conf~0 -> TP = entry) with a
        # borrowed SL from a possibly opposite cycle: the millions
        # of contradictions in one panel. No lock yet -> build ONE
        # direction-aware 2:1 block anchored at the analysis entry.
        cyc = self.cycles.get((symbol, tf))
        from .levels import freeze as _lv_freeze
        from .levels import from_cycle as _lv_from_cycle
        _lv = _lv_from_cycle(cyc) if cyc is not None else None
        # ── THE PUBLISHED SIDE OWNS THE PUBLISHED LEVELS (2026-11-29) ─
        # verdict.resolve may FLIP this call (the trend rule fades a
        # chase) and `_lv` is the frozen contract of the ORIGINAL side.
        # The card then printed "LOCKED CONTRACT TP" from `_lv`
        # unchanged — a target ABOVE the entry of a SELL (the user's
        # screenshot), while only the ratio line re-derived its own
        # target. Mirror the frozen pair onto the resolved side at its
        # own measured distances (app/levels.mirror) and disclose it;
        # a wrong-side level is not a level at all.
        if (_lv and int(direction or 0) in (-1, 1)
                and int(_lv.get("direction") or 0) != int(direction)):
            try:
                from .levels import mirror as _lv_mirror
                _m_lv = _lv_mirror(dict(_lv), int(direction))
            except Exception:
                _m_lv = None
            if _m_lv:
                _lv = {**_lv, **_m_lv, "mirrored": True,
                       "side": ("LONG" if int(direction) > 0
                                else "SHORT")}
                log.info("analyse levels %s/%s mirrored onto the "
                         "published side %+d", symbol, tf, int(direction))
            else:
                # a pair that cannot even be mirrored is not publishable
                # under this side — fall through to the preview ladder
                _lv = None
        if _lv:
            entry_used = float(_lv["entry"])
            tps = [{"k": t.k, "minutes": t.minutes,
                    "level": round(
                        float(entry_used + int(direction or _lv.get("direction") or 1)
                              * abs(float(t.level) - entry_used)), 6)}
                   for t in (cyc.targets or []) if t.level]
            if not tps:
                tps = [{"k": 1, "minutes": minutes[-1],
                        "level": round(float(_lv["tp"]), 6)}]
            sl = float(_lv["sl"])
            ratio_used = _lv.get("ratio")
            levels_source = ("locked contract — frozen entry/TP/SL"
                             + (" · mirrored onto the published side"
                                if _lv.get("mirrored") else ""))
        else:
            entry_used = price
            tps, sl, ratio_used = [], None, None
            if direction != 0 and price > 0:
                # EVERY horizon gets its own measured rung (25/50/75/100 %
                # of the TF window). The old preview built ONE rung at the
                # horizon, so all four TF cards showed an identical
                # TP/SL/entry ladder — the user's "should be different"
                # complaint. Each horizon has its own ATR-scaled distance,
                # and each TF has its own horizons.
                from .moves_risk import risk_block as _rb
                for _m in dict.fromkeys(minutes):
                    try:
                        _blk = _rb(price, direction, int(_m),
                                   min(1.0, conf), [], [], [], atr=atr)
                    except Exception:
                        _blk = None
                    _fin = _lv_freeze(price, direction, _blk) \
                        if _blk else None
                    if not _fin:
                        continue
                    tps.append({"k": len(tps) + 1, "minutes": int(_m),
                                "level": round(float(_fin["tp"]), 6)})
                    # the contract SL is the widest (horizon) rung's
                    if sl is None or int(_m) >= int(minutes[-1]):
                        sl = float(_fin["sl"])
                        ratio_used = _fin.get("ratio")
            levels_source = "preview only — measured levels, no lock, not executable"
        _t_re = time.time()
        # 6.5 ── RECHECK: every data source, every subsystem, then
        # and only then a prediction (user order). The analysis may
        # NOT contradict the locked call, may NOT issue on stale
        # data, broken levels, a split vote, or sub-floor confidence.
        _pa = {"direction": 0, "score": 0.0, "strong": False,
               "reason": "price action unavailable"}
        _rep = None
        try:
            from .price_action import read as _price_action_read
            _pa_state = self.feed.state(symbol)
            _pa = _price_action_read(
                list(getattr(_pa_state, "times", []) or []),
                list(getattr(_pa_state, "opens", []) or []),
                list(getattr(_pa_state, "closes", []) or []),
                list(getattr(_pa_state, "highs", []) or []),
                list(getattr(_pa_state, "lows", []) or []),
                list(getattr(_pa_state, "volumes", []) or []),
                price=float(price or 0.0), now=time.time())
            # Part 5: the full structure engine feeds the verdict /
            # NN context too (pa_score rides the price_action dict)
            from .config import TIMEFRAMES as _TF
            from .price_action import analyze as _pa_analyze
            _times = list(getattr(_pa_state, "times", []) or [])
            _bars_1m = [
                {"t": int(_times[i]),
                 "o": float(_pa_state.opens[i]),
                 "h": float(_pa_state.highs[i]),
                 "l": float(_pa_state.lows[i]),
                 "c": float(_pa_state.closes[i]),
                 "v": float(_pa_state.volumes[i])}
                for i in range(len(_times))
                if _times[i] > 0]
            if _bars_1m:
                _rep = _pa_analyze(
                    symbol, tf, bars_1m=_bars_1m,
                    price=float(price or 0.0),
                    tf_minutes=int((_TF.get(tf) or {}).get("minutes")
                                   or 40))
                _pa["pa_score"] = _rep.get("pa_score", 0.0)
                _pa["pa_direction"] = _rep.get("pa_direction", 0)
                _pa["pa_verified"] = (_rep.get("counts") or {}
                                      ).get("verified", 0)
        except Exception:
            log.exception("price-action read failed for %s|%s", symbol, tf)
        # Part-3: stash the verified-structure guard (or clear it when
        # this cycle produced no full report — fail-open) and apply the
        # side rule: never BULLISH into verified supply / bearish CHoCH.
        try:
            from .price_action import set_guard as _set_guard
            from .price_action import structure_guard as _struct_guard
            if _rep is not None:
                _set_guard(symbol, tf, _struct_guard(
                    _rep, float(price or 0.0),
                    float(_pa.get("atr") or 0.0)))
            else:
                _set_guard(symbol, tf, {"block_bull": False,
                                        "block_bear": False,
                                        "reasons": [], "levels": []})
            from .verdict import pa_structure_side as _pa_side
            _side_pa, _note_pa = _pa_side(symbol, tf,
                                          int(direction or 0))
            if _side_pa in (-1, 1) and _side_pa != int(direction or 0):
                direction = _side_pa
                _pa["structure_flipped"] = _note_pa
            # Part-4 (2): counter-trend/counter-structure guard — a
            # strong intraday own-move (LEVELS VS TAPE, own window
            # <= -150 bp) with the TREND RULE against the bullish call
            # and a verified negative pa_score blocks the opposite-side
            # BULLISH entry; the continuous call aligns with structure
            # (flip, never withhold — resolve() keeps grading it).
            if int(direction or 0) > 0:
                from . import lane_contract as _lcg2
                from .trend_gate import check as _tg_check
                _tape2 = _lcg2.tape_side(
                    tf, list(getattr(self.feed.state(symbol),
                                     "closes", []) or []),
                    bar_minutes=1.0)
                _mv2 = float(_tape2.get("move_bps")
                             if _tape2.get("ok") else 0.0 or 0.0)
                _tg2 = _tg_check(symbol, tf, int(direction or 0))
                _tr2 = int(_tg2.get("trend") or 0)
                _sc2 = float(_pa.get("pa_score") or 0.0)
                if (_tape2.get("ok") and _mv2 <= -150.0
                        and _tr2 == -1 and _sc2 < -0.05):
                    direction = -1
                    _pa["counter_structure_flip"] = True
                    _pa["counter_structure_note"] = (
                        f"own-move {_mv2:+.0f}bp + bearish TREND RULE "
                        f"+ pa_score {_sc2:+.2f} — BULLISH entry "
                        "blocked, aligned with structure")
        except Exception:
            log.exception("pa structure guard failed for %s|%s",
                          symbol, tf)
        # ── SIDE INVARIANT (user order 2026-12) ──────────────────────
        # direction can still flip AFTER the first mirror (the PA
        # structure guard and the counter-structure guard above run
        # later). Re-align the frozen contract to the FINAL side before
        # any level is published — a SELL card may never carry a BUY
        # ladder (live defect: headline SELL + TP above entry).
        (_lv, entry_used, sl, ratio_used, tps,
         levels_source) = _realign_after_flips(
             _lv, direction, cyc, minutes, entry_used, sl,
             ratio_used, tps, levels_source)
        _voters = {
            "fused": int(res.get("direction") or 0),
            "price_action": int(_pa.get("direction") or 0),
            "emotion": int((store.get("emotions") or {}).get(tf, {})
                           .get("polarity") or 0),
            "physics": (1 if (store.get("physics") or {}).get(tf, {})
                        .get("ufp", 0) > 0 else
                        -1 if (store.get("physics") or {}).get(tf, {})
                        .get("ufp", 0) < 0 else 0),
            "news": (1 if (store.get("news") or {}).get("niv", 0) > 0
                     else -1 if (store.get("news") or {}).get("niv", 0) < 0
                     else 0),
            "hedge": (1 if (store.get("hedge") or {}).get(tf, {})
                      .get("combined", 0) > 0 else
                      -1 if (store.get("hedge") or {}).get(tf, {})
                      .get("combined", 0) < 0 else 0),
            # cross-asset spillover / thesis-signed reversal voter:
            # measured IC +0.033 out-of-fold vs −0.036 for the old
            # momentum tilt (backtest/results/ALPHA_LAB.md)
            "spillover": int(((res.get("spillover") or {})
                              .get("direction")) or 0),
            # the 4-brain recheck consensus of THIS run (2 rounds)
            "brains": int((store.get("brain_recheck") or {})
                          .get("consensus_direction") or 0),
            # the settled forward-bucket record, when it has readings
            "forward": int((res.get("forward_pick") or {})
                           .get("side") or 0),
        }
        _st = self.feed.state(symbol)
        _age = (round(time.time() - float(_st.last_tick), 1)
                if getattr(_st, "last_tick", 0) else None)
        # ── PUBLISHED-SIDE INVARIANT (2026-12-17) ────────────────────
        # Whatever upstream produced — a frozen contract, a pre-flip risk
        # block, a level pack that ran before the last direction mutation
        # — the pair that gets PUBLISHED must obey the side it is
        # published under: SL < entry < TP for a BUY, TP < entry < SL for
        # a SELL. A stop on the trade's own side is not a stop; it is a
        # second target, and every risk number derived from it (R, PF,
        # the break-even ratchet, the chart lines) is fiction. Live
        # defect receipt: BTC tf1 published BUY entry 279,206.69 with
        # SL 280,133.94 above it.
        _d_inv = int(direction or 0)
        if _d_inv in (-1, 1) and entry_used:
            _e_inv = float(entry_used)
            if isinstance(_lv, dict) and _lv.get("tp") and _lv.get("sl"):
                try:
                    _ltp_inv = float(_lv["tp"])
                    _lsl_inv = float(_lv["sl"])
                except (TypeError, ValueError):
                    _ltp_inv = _lsl_inv = 0.0
                if _ltp_inv > 0 and _lsl_inv > 0 and (
                        (_ltp_inv - _e_inv) * _d_inv <= 0
                        or (_e_inv - _lsl_inv) * _d_inv <= 0):
                    from .levels import mirror as _lv_mirror2
                    _mir_inv = _lv_mirror2(dict(_lv), _d_inv)
                    if _mir_inv:
                        _lv = _mir_inv
                        log.warning(
                            "frozen contract for %s|%s was self-"
                            "contradictory — mirrored onto side %+d "
                            "(tp %.8g sl %.8g)", symbol, tf, _d_inv,
                            float(_lv["tp"]), float(_lv["sl"]))
            if sl:
                try:
                    _sl_inv = float(sl)
                except (TypeError, ValueError):
                    _sl_inv = 0.0
                if _sl_inv > 0 and (_e_inv - _sl_inv) * _d_inv <= 0:
                    sl = _e_inv - _d_inv * abs(_e_inv - _sl_inv)
                    log.warning(
                        "published stop for %s|%s sat on the trade's own "
                        "side (%.8g with entry %.8g, side %+d) — rebuilt "
                        "behind the entry at its own distance (%.8g)",
                        symbol, tf, _sl_inv, _e_inv, _d_inv, sl)
            if tps:
                _tps_fix = []
                for _t in tps:
                    try:
                        _lvl_inv = float((_t or {}).get("level") or 0.0)
                    except (TypeError, ValueError, AttributeError):
                        _tps_fix.append(_t)
                        continue
                    if _lvl_inv > 0 and (_lvl_inv - _e_inv) * _d_inv <= 0:
                        _t = {**_t,
                              "level": round(_e_inv + _d_inv
                                             * abs(_lvl_inv - _e_inv), 6)}
                    _tps_fix.append(_t)
                tps = _tps_fix
        _tp_lv = (float(_lv["tp"]) if _lv else
                  (tps[-1]["level"] if tps else None))
        # Published pair: keep the observed stop and derive the target
        # from the DYNAMIC ratio (user order 2026-12 — spans 1:1–4:1).
        # Structure wall → its runway; chop → tight 1.25:1; otherwise
        # the canonical 2:1 default. This is the same pair rechecked,
        # displayed, and sealed; no side panel gets its own ratio.
        _pub_tp = float(_tp_lv) if _tp_lv else None
        _pub_sl = round(float(sl), 6) if sl else None
        final_floor = {}
        _rr_dyn, _rr_why = 2.0, "canonical 2:1 default"
        if (_pub_sl and entry_used and int(direction or 0) in (-1, 1)):
            _entry_pair = float(entry_used)
            _stop_dist = abs(_entry_pair - float(_pub_sl))
            if _stop_dist > 0:
                _old_tp_dist = (abs(float(_pub_tp) - _entry_pair)
                                if _pub_tp else 0.0)
                try:
                    from .price_action import get_guard as _gr_dyn
                    from .rr_geometry import dynamic_rr as _drr
                    _g_dyn = _gr_dyn(symbol, tf) or {}
                    _c_dyn = list(getattr(
                        self.feed.state(symbol), "closes", []) or [])
                    _rr_dyn, _rr_why = _drr(
                        _entry_pair, int(direction), _stop_dist,
                        guard_levels=_g_dyn.get("levels"),
                        closes=_c_dyn)
                except Exception:
                    log.exception("dynamic_rr failed for %s|%s",
                                  symbol, tf)
                    _rr_dyn, _rr_why = 2.0, (
                        "canonical 2:1 default (dynamic_rr error)")
                _rr_dyn = float(min(4.0, max(1.0, float(_rr_dyn))))
                _pub_tp = round(_entry_pair + int(direction) * _rr_dyn
                                * _stop_dist, 6)
                if _old_tp_dist > 0:
                    final_floor = {"rr_before_floor": round(
                                       _old_tp_dist / _stop_dist, 4),
                                   "rr_published": round(_rr_dyn, 4),
                                   "rr_source": _rr_why}
        _ratio_canonical = (_rr_dyn if _pub_tp and _pub_sl
                            else ratio_used)
        # ── WR-TIER GATE (abstention ON): pick the widest net-EV
        # geometry that can reach the tier floor and publish THAT
        # pair instead of the fixed 2:1 when it differs.  ON-mode
        # only — OFF keeps the canonical 2:1 contract untouched.
        # VPIN toxicity for the hard/extreme confluence leg: the
        # micro panel already computed it when the tape carries an
        # aggressor split; absent → None (honest, never invented).
        _vpin_w: float | None = None
        try:
            _mic_w = res.get("micro")
            if isinstance(_mic_w, dict) \
                    and _mic_w.get("vpin") is not None:
                _vpin_w = float(_mic_w["vpin"])
        except (TypeError, ValueError):
            _vpin_w = None
        _tgate2 = self._tier_gate(
            symbol, tf, float(conf or 0.0),
            entry=entry_used, sl=_pub_sl,
            direction=int(direction or 0), pop=True,
            vpin=_vpin_w)
        if (_tgate2.get("enabled") and _tgate2.get("passed")
                and (_tgate2.get("geometry") or {}).get("feasible")):
            _r_sel2 = float(_tgate2["geometry"]["r"])
            if (_pub_sl and entry_used and direction in (-1, 1)
                    and abs(_r_sel2 - _ratio_canonical) > 1e-9):
                _sd2 = abs(float(entry_used) - float(_pub_sl))
                _pub_tp = round(float(entry_used)
                                + int(direction) * _r_sel2 * _sd2, 6)
                _ratio_canonical = _r_sel2
                _tgate2["published_rr"] = _r_sel2
        # Part-3 SL snap: the stop sits at verified structure before
        # the tier gate measures its ratio off it.
        try:
            from .price_action import get_guard as _get_guard
            from .price_action import snap_levels as _snap_lv
            _snap0 = _snap_lv(float(entry_used or 0.0),
                              int(direction or 0),
                              None, _pub_sl,
                              _get_guard(symbol, tf),
                              snap_sl=True, snap_tp=False)
            if _snap0.get("snapped_sl") and _snap0.get("sl"):
                _pub_sl = float(_snap0["sl"])
                _pa["level_snap_sl"] = True
        except Exception:
            log.exception("pa sl snap failed for %s|%s", symbol, tf)
        from .levels import valid as _lv_valid
        # Part-3 TP snap: never target THROUGH a nearer verified wall
        # — but the WR-tier geometry wins when it published its own r
        # (standing tier gates stay untouched).
        if not _tgate2.get("published_rr"):
            try:
                from .price_action import get_guard as _get_guard2
                from .price_action import snap_levels as _snap_lv2
                _snap1 = _snap_lv2(float(entry_used or 0.0),
                                   int(direction or 0),
                                   _pub_tp, _pub_sl,
                                   _get_guard2(symbol, tf),
                                   snap_sl=False, snap_tp=True)
                if _snap1.get("snapped_tp") and _snap1.get("tp"):
                    _pub_tp = float(_snap1["tp"])
                    _pa["level_snap_tp"] = True
            except Exception:
                log.exception("pa tp snap failed for %s|%s", symbol, tf)
        # ── Part-4 (1): 2.5× Net-Fee Clearance Floor — the OFF
        # continuous order path. An ON tier owns its rung clearance
        # (barriers.FEE_CLEAR_MULT at the certified geometry — never
        # touched here); an OFF pair whose gross TP distance cannot
        # clear 2.5× the round trip is widened to the tightest rung
        # that can, or the slot is routed to the highest positive
        # net-EV cell of the 25 (symbol, tf) matrix. Below the floor
        # with no clearing rung the pair is NEVER published raw.
        if (not _tgate2.get("enabled") and entry_used and _pub_tp
                and _pub_sl):
            try:
                from .cost_gate import _venue_fee_bps as _vf2
                from .cost_gate import best_net_ev_cell as _bnc2
                from .cost_gate import fee_floor as _ff2
                _e2 = float(entry_used)
                _d2 = 1 if direction > 0 else -1
                _rt2 = float(_vf2(symbol))
                _tp_bps2 = abs(float(_pub_tp) - _e2) / _e2 * 1e4
                _stop_bps2 = abs(float(_pub_sl) - _e2) / _e2 * 1e4
                _ff0 = _ff2(_tp_bps2, _rt2)
                _fee_ok2 = bool(_ff0["ok"])
                _fee_note2 = ""
                _route2 = None
                if not _ff0["ok"] and _stop_bps2 > 0:
                    # tightest rung (ascending r) whose gross distance
                    # clears the floor; a verified wall between entry
                    # and that rung caps the widening — the Part-3
                    # guard wins and the slot routes instead.
                    _wall_side2 = ("resistance" if _d2 > 0
                                   else "support")
                    _guard2 = _get_guard2(symbol, tf) or {}
                    _wall_px2 = None
                    for _lv2 in (_guard2.get("levels") or []):
                        try:
                            _lp2 = float(_lv2.get("price") or 0.0)
                        except (TypeError, ValueError):
                            continue
                        if ((_lv2.get("side") == _wall_side2
                             and ((_d2 > 0 and _lp2 > _e2)
                                 or (_d2 < 0 and _lp2 < _e2)))
                                and (_wall_px2 is None
                                     or abs(_lp2 - _e2)
                                     < abs(_wall_px2 - _e2))):
                            _wall_px2 = _lp2
                    _widened2 = None
                    for _r2 in (1.05, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
                        if _r2 * _stop_bps2 < _ff0["required_bps"]:
                            continue
                        _cand2 = _e2 + _d2 * _r2 * _stop_bps2 * _e2 / 1e4
                        if _wall_px2 is not None and (
                                (_d2 > 0 and _cand2 > _wall_px2)
                                or (_d2 < 0 and _cand2 < _wall_px2)):
                            break  # wall blocks every wider rung
                        _widened2 = _cand2
                        break
                    if _widened2 is not None:
                        _pub_tp = float(_widened2)
                        _tp_bps2 = abs(_pub_tp - _e2) / _e2 * 1e4
                        _ff0 = _ff2(_tp_bps2, _rt2)
                        _fee_ok2 = bool(_ff0["ok"])
                        _fee_note2 = (
                            f"fee floor: TP widened to {_tp_bps2:.1f}bp "
                            f"(>= {_ff0['required_bps']:.0f}bp = "
                            f"{_ff0['mult']:g}x{_rt2:g}bp round trip)")
                    if not _fee_ok2:
                        _route2 = _bnc2()
                        if _route2:
                            _fee_note2 = (
                                "fee floor: no clearing rung — slot "
                                f"routed to {_route2['symbol']}|"
                                f"{_route2['tf']} net "
                                f"{_route2['net_bp']:+.1f}bp (this pair "
                                "does not execute)")
                        else:
                            _fee_note2 = (
                                "fee floor: no clearing rung and no "
                                "positive net-EV cell — pair withheld "
                                "from live execution")
                _pa["fee_floor"] = {
                    "ok": _fee_ok2, "tp_bps": round(_tp_bps2, 2),
                    "required_bps": round(_ff0["required_bps"], 2),
                    "round_trip_bps": _rt2, "route": _route2,
                    "note": _fee_note2}
                if _fee_note2:
                    log.info("fee floor %s/%s: %s",
                             symbol, tf, _fee_note2)
            except Exception:
                log.exception("fee floor failed for %s/%s", symbol, tf)
        _levels_ok = bool(_lv_valid({
            "entry": entry_used, "tp": _pub_tp, "sl": _pub_sl,
            "direction": int(direction or 0)})
            if _pub_tp and _pub_sl else False)
        _lstats = {}
        try:
            _lstats = self.ledger.stats(symbol, tf) or {}
        except Exception:
            _lstats = {}
        recheck = _recheck_prediction(
            direction=direction, conf=conf,
            floor=float(res.get("asset_floor") or CONFIDENCE_FLOOR),
            feed_age_s=_age, voters=_voters, levels_ok=_levels_ok,
            ratio=_ratio_canonical,
            lock_dir=int(getattr(cyc, "direction", 0) or 0) if cyc else 0,
            tfs_computed=len(res_pack),
            exp_bps=(_lstats.get("exp_bps_recent")
                     if int(_lstats.get("exp_n_recent") or 0) >= 20
                     else _lstats.get("exp_bps")),
            exp_n=int(_lstats.get("exp_n_recent")
                      if int(_lstats.get("exp_n_recent") or 0) >= 20
                      else (_lstats.get("n") or 0)),
            exp_bps_all=_lstats.get("exp_bps"),
            exp_n_all=int(_lstats.get("exp_n_all")
                          or _lstats.get("n") or 0),
            exp_sd=_lstats.get("exp_sd_recent"),
            pa_conflict=bool(
                _pa.get("strong") and _pa.get("direction")
                and direction
                and int(_pa.get("direction")) != int(direction)),
            asymmetric_ok=bool(
                _tgate2.get("enabled") and _tgate2.get("passed")
                and float(_ratio_canonical or 2.0) < 1.0))
        await self._emit_stage(
            job, "recheck", "done" if recheck["passed"] else "blocked",
            _t_re, time.time(), recheck["verdict"],
            {"checks": recheck["checks"], "voters": _voters})
        # per-asset weightage — every asset runs its OWN weights
        wts = damp_all(self.cci.get_weights(symbol, tf))
        top_w = sorted(wts.items(), key=lambda kv: -abs(kv[1]))[:8]
        ai = job.get("ai") or {}
        final = {
            "signal": "BUY" if direction > 0 else ("SELL" if direction < 0 else "FLAT"),
            "direction": direction,
            "confidence": round(conf, 4),
            "issued": bool(res.get("issued")),
            "gate_ok": bool(res.get("gate_ok")),
            "issue_note": res.get("issue_note"),
            # STRENGTH (guide §2/§6): the hero printed 0.00 because the
            # systems payload never carried voter agreement at all. It
            # is the share of directional voters that agree with the
            # fused call, in [0,1]; 0 only when nobody voted.
            "strength": round(
                (sum(1 for v in _voters.values() if v == direction)
                 / max(1, sum(1 for v in _voters.values() if v != 0)))
                if direction and any(_voters.values()) else 0.0, 4),
            "voters": _voters,
            "price_action": _pa,
            "provisional": not bool(_lv),
            "price": price,
            "entry": round(entry_used, 6),
            "atr": round(atr, 6),
            "tps": tps,
            # Publish the canonical pair assembled above; the displayed
            # ratio, UI levels, recheck, and lock all use that derivation.
            "tp": _pub_tp,
            "sl": _pub_sl,
            "rr_floor": final_floor or None,
            "tp_source": (("canonical 2:1 contract"
                           if abs(float(_ratio_canonical or 2.0)
                                  - 2.0) < 1e-9 else
                           f"structure-adaptive "
                           f"{float(_ratio_canonical):g}:1 contract")
                          if _pub_tp and _pub_sl else
                          "unmeasured — no valid stop/target pair"),
            "tier": (res.get("tier")
                     or getattr(cyc, "tier", None) or "full"),
            "verdict_snapshot": {
                "verdict": (getattr(cyc, "verdict", None)
                            if cyc is not None else None),
                "gate_ok": (getattr(cyc, "gate_ok", None)
                            if cyc is not None else None),
                "issue_note": (getattr(cyc, "issue_note", None)
                               if cyc is not None else None),
            },
            "ratio": _ratio_canonical,
            "levels_source": levels_source,
            "contract_state": ("locked" if _lv and cyc and cyc.level_contract
                               else "legacy-locked" if _lv else "preview-only"),
            "contract_id": ((cyc.level_contract or {}).get("id")
                            if _lv and cyc else None),
            "level_contract": (dict(cyc.level_contract)
                               if _lv and cyc and cyc.level_contract else None),
            "contract_tp": float(_lv["tp"]) if _lv else None,
            "contract_sl": float(_lv["sl"]) if _lv else None,
            "execution_eligible": bool(
                _lv and cyc and cyc.execution_eligible and cyc.issued
                and cyc.tier != "watch-only" and not cyc.contract_tp_hit
                and not cyc.sl_observed and not cyc.pending_reset
                and getattr(self.feed, "mode", None) == "binance"),
            "raw_signal": ("BUY" if direction > 0 else
                           "SELL" if direction < 0 else "FLAT"),
            "recheck": recheck,
            # the fresh-vs-sealed comparison and the 4-brain recheck
            # trail — the blue worth-it box reads both
            "locked_call": locked_call,
            # where the SIDE came from — especially the never-FLAT
            # resolve labels (forward-bucket / brains / trend-fade /
            # last-bar), which must never look like a measured edge
            "direction_source": res.get("direction_source"),
            "direction_fallback": res.get("direction_fallback"),
            "brain_recheck": store.get("brain_recheck"),
            "forward_pick": res.get("forward_pick"),
            # the confidence audit trail, on the ANALYSE result too —
            # the CONFIDENCE CHAIN panel lives in this box and had no
            # way to name a stage that moved the number (2026-11-27)
            "conf_trace": res.get("conf_trace"),
            "confidence_chain": (res.get("confidence_chain")
                                 or res.get("published_chain")),
            "snr": res.get("snr"),
            "noise_floor": res.get("noise_floor"),
            "asset_floor": res.get("asset_floor"),
            "prediction": ({"direction": direction,
                            "confidence": round(conf, 4),
                            "entry": round(entry_used, 6),
                            "tp": _tp_lv, "sl": round(sl, 6) if sl else None,
                            "ratio": ratio_used,
                            "kind": "locked-contract" if _lv and cyc and cyc.level_contract else "analysis-preview",
                            "contract_id": ((cyc.level_contract or {}).get("id")
                                            if _lv and cyc else None),
                            "execution_eligible": bool(
                                _lv and cyc and cyc.execution_eligible and cyc.issued
                                and cyc.tier != "watch-only" and not cyc.contract_tp_hit
                                and not cyc.sl_observed and not cyc.pending_reset
                                and getattr(self.feed, "mode", None) == "binance")}
                           ),   # preview is never executable
            # Phase-3 (3): short names beside the ids (F101, F97, F102 …)
            "weightage": [{"id": str(k), "w": round(v, 5),
                           "name": _fnames_short(k)}
                          for k, v in top_w],
            "weightage_note": ("per-asset, per-timeframe weights — "
                               "every asset analyses with its own mix"),
            "ladder": res.get("ladder"),
            # the four brains and the affect model, verbatim from this
            # analysis' own tf — the panel must show what the decision
            # actually used, not a re-read of the last cycle
            "brains": res.get("brain"),
            "emotions": {k: v for k, v in (res.get("emotion") or {}).items()
                         if k != "emotions"} | {
                "channels": (res.get("emotion") or {}).get("emotions"),
                "directions": (res.get("emotion") or {}).get("directions"),
            },
            "ai": ai,
            "elapsed_ms": round((time.time() - t_job0) * 1000, 1),
            "calculation_period": {
                "started_at": job["started_at"],
                "finished_at": time.time(),
                "stages": [{"stage": e["stage"],
                            "at": e["t_start_ms"],
                            "ms": e["duration_ms"]}
                           for e in job["stages"]],
            },
        }
        # §5 — the four-agent board votes on EVERY analysis.  The
        # module existed but vote() had never been called (the
        # snapshot's committee block stayed {vote_count: 0, last:
        # null} for every prediction the engine ever made).  Inputs:
        # this run's market bundle + emotion pass, the tape regime
        # and the cell's metacognition status.  The contribution
        # block below reads COMMITTEE.last right after this vote.
        try:
            from .agent_committee import COMMITTEE
            from .metacognition import MC
            from .regime import classify_tape
            _mkt = self._build_market(symbol)
            _emf = ((store.get("emotions") or {}).get(tf) or {}) \
                .get("_full")
            _cl = list(_mkt.get("closes") or [])
            _regime = classify_tape(_cl[-480:]) if _cl else None
            _st = MC.status(symbol, tf)
            COMMITTEE.vote(_mkt, _emf, _regime, metacog_status=_st,
                           pillar_report=None,
                           allows_capital=MC.allows_capital(symbol, tf),
                           symbol=symbol)
        except Exception:
            pass
        try:
            final["committee"] = self._committee_contribution(
                symbol, tf, final)
        except Exception:
            pass
        try:
            final["metacog"] = _metacog_block()
        except Exception:
            pass
        if not recheck["passed"]:
            # advisory only: the call stands; the failed checks are
            # printed so the arithmetic can be audited (doc §1)
            final["recheck_advisory"] = recheck["verdict"]
        # The honest verdict: a side can be ISSUED for grading while
        # never clearing the issue floor. The UI and the sealed lock read
        # THIS field, so no panel can advertise "ISSUED" at conf 0.20.
        # REGIME CONFLICT (user order): the TF card's own 5-state
        # chip said IMPULSE_BULL/BEAR opposite to this cell's
        # certified side ("it said impulse bear but gave bullish").
        # The window record stays CONTINUOUS — the certified side is
        # still sealed and graded (no selective skipping) — but the
        # app must not advertise or route the opposite call:
        # gate_ok=False → verdict NO CALL, tier watch-only (below)
        # → no paper/live entry, and the reason names BOTH sides.
        _conflict = self.regime_conflict(symbol, int(direction or 0))
        if _conflict is not None:
            final["regime_conflict"] = _conflict
            # NOT A NO CALL ANY MORE (2026-11-26). This used to set
            # gate_ok=False, which forced verdict NO CALL and tier
            # watch-only: a window with a measured, sealed, graded side
            # was published as nothing at all. The user's standing
            # directive is "raise the win rate WITHOUT abstention", and
            # the disagreement it was reacting to is now handled where it
            # was MEASURED — the certified side that chases the recent
            # impulse is flipped by app/trend_gate.py (56.8 % vs 52.4 %
            # on 861 windows). A regime chip is a STATE, not a measured
            # predictor: flipping on it would invent 2y of evidence we do
            # not have, so this gate keeps its real job — it demotes
            # EXECUTION (no paper/live order) and says so in the note,
            # while the side, the levels, the contract and the grading
            # all stand. Silence was never the honest version of a
            # disagreement; a published, graded, explained side is.
            # ROUTING IS BLOCKED BY `execution_eligible`, WHICH IS THE
            # FIELD THE TRADER ACTUALLY READS — the published tier is a
            # SIZE HINT and stays as measured. Demoting the tier here as
            # well double-counted one decision into two visible fields
            # (the board read "watch-only" and stopped sizing a call it
            # also stopped routing: the same signal, said twice, and the
            # window read like a non-call).
            final["execution_eligible"] = False
            if cyc is not None:
                cyc.execution_eligible = False
            final["issue_note"] = (
                f"REGIME DISAGREEMENT — the 5-state chip reads "
                f"{_conflict['state']} (conf "
                f"{_conflict.get('regime_conf')}) while the certified "
                f"side is {'BUY' if direction > 0 else 'SELL'}. The side "
                f"stands and is graded; only ORDER ROUTING is held back "
                f"until the tape agrees with itself. A withheld call is "
                f"not a safer call — it is an ungraded one")
        # ── THE BLUE WORTH-IT BOX (user order 2026-11-29) ──────────
        # "Add a blue box below buy sell signal telling me is that
        # trade worth it or not ... since it either gives buy or sell
        # signal it can't give hold ... on blue box I need proper
        # reason." The signal always ships; this says whether to ACT
        # on it — every word from arithmetic or measured records.
        try:
            from . import hold_policy as _hp_w
            from .config import asset_issue_floor as _aif_w
            from .verdict import worth_the_trade_routed as _worth_fn
            _wr_row = {}
            try:
                _wr_row = _hp_w.summary(symbol, tf) or {}
            except Exception:
                _wr_row = {}
            _exp_bps_w = (_lstats.get("exp_bps_recent")
                          if int(_lstats.get("exp_n_recent") or 0) >= 20
                          else _lstats.get("exp_bps"))
            _exp_n_w = int(_lstats.get("exp_n_recent")
                           if int(_lstats.get("exp_n_recent") or 0) >= 20
                           else (_lstats.get("n") or 0))
            final["worth"] = _worth_fn(
                direction=int(direction or 0),
                confidence=float(conf or 0.0),
                conf_floor=float(_aif_w(symbol)),
                entry=float(entry_used or 0.0),
                tp=_pub_tp, sl=_pub_sl,
                ratio=_ratio_canonical,
                round_trip_bps=float(_wr_row.get("round_trip_bps") or 0.0),
                p_correct=res.get("p_correct"),
                p_correct_n=int(res.get("calib_n") or 0),
                winrate=(_wr_row.get("win_rate")
                         if isinstance(_wr_row.get("win_rate"),
                                       (int, float)) else None),
                winrate_n=int(_wr_row.get("winrate_n")
                              or _lstats.get("n") or 0),
                exp_bps=_exp_bps_w, exp_n=_exp_n_w,
                strength=final.get("strength"),
                gate_ok=bool(final.get("gate_ok")),
                regime_conflict=final.get("regime_conflict"),
                trend_flip=res.get("trend_flip"),
                impulse_rescue=res.get("impulse_rescue"),
                forward_rescue=res.get("forward_rescue"),
                brain_recheck=store.get("brain_recheck"),
                ai=ai,
                recheck_passed=bool(recheck.get("passed")),
                locked_call=locked_call,
                levels_ok=bool(_levels_ok),
                sleeve_evidence=self._sleeve_route_evidence(symbol,
                                                            tf),
                abstention_enabled=bool(_tgate2.get("enabled")),
                tier=str(_tgate2.get("tier") or "easy"),
                calibrated_p=_tgate2.get("p"),
                calibrated_n=int(_tgate2.get("base_n") or 0),
                cutoff_pass=_tgate2.get("cutoff_passed"),
                cutoff=_tgate2.get("cutoff"))
            # Phase-3 (1): ONE immutable lock snapshot for the whole card —
            # header, left column, WHY views, chart and position size all
            # read (lock_id, side, entry, tp, sl) from here; TP:SL is derived.
            try:
                from .lock_snapshot import LockSnapshot as _LSnap
                _snap_obj = (_LSnap.build(
                    lock_id=(locked_call or {}).get("lock_id"),
                    side=("BUY" if int(direction or 0) > 0 else "SELL"),
                    entry=entry_used, tp=_pub_tp, sl=_pub_sl,
                    minutes=TIMEFRAMES[tf]["minutes"])
                    if int(direction or 0) in (1, -1) else None)
                final["lock_snapshot"] = (_snap_obj.to_dict(spot=price)
                                          if _snap_obj is not None else None)
            except (TypeError, ValueError):
                final["lock_snapshot"] = None
            # Part-4 (1): stamp the ORDER-floor verdict for the
            # execution path (engine.execution_eligible). ON mode is
            # the tier's own certified clearance; OFF mode carries the
            # widen/route result computed above.
            try:
                _cyc_m = self.cycles.get((symbol, tf))
                if _cyc_m is not None:
                    _cyc_m.fee_floor_ok = bool(
                        True if _tgate2.get("enabled")
                        else (_pa.get("fee_floor") or {}).get(
                            "ok", True))
            except Exception:  # noqa: BLE001, S110 — advisory stamp
                pass
            _w2 = final.get("worth") or {}
            if _tgate2.get("enabled"):
                _w2["abstention"] = {
                    **(_w2.get("abstention") or {}),
                    **{k: _tgate2.get(k) for k in
                       ("tier", "tier_label", "target", "p",
                        "p_source", "p_base", "base_source",
                        "geometry", "passed", "reason",
                        "r_selected", "published_rr",
                        "confluence", "sub1", "lcb_z",
                        "bias_delta")}}
                if not _tgate2.get("passed"):
                    try:
                        _w2["forecast"] = self._tier_forecast(
                            symbol, tf, gate=_tgate2,
                            direction=int(direction or 0),
                            conf=float(conf or 0.0),
                            price=entry_used,
                            sigma=(res.get("sigma_cur")
                                   if isinstance(res, dict)
                                   else None))
                    except Exception:
                        log.exception("tier forecast failed %s/%s",
                                     symbol, tf)
                final["worth"] = _w2
        except Exception:
            log.exception("worth-the-trade failed %s/%s", symbol, tf)
            final["worth"] = {"worth": None, "label": "",
                              "score": None, "breakeven": None,
                              "why": ("the worth check failed — treat "
                                      "this call as unreviewed"),
                              "reasons": []}
        final["verdict"] = ("ISSUE" if (final.get("gate_ok")
                                        and recheck["passed"])
                            else "WATCH" if final.get("direction")
                            else "NO CALL")
        # SEAL THE PREDICTION. This is the user requirement: pressing
        # ANALYSE locks what the app just said, writes it to history and
        # lets settlement teach the learners. A refused lock is printed
        # with every failing check instead of silently doing nothing.
        # the thought trace is part of the evidence, so it is produced
        # BEFORE the seal and stored in the lock's evidence dict
        _cog = None
        try:
            _ft["middle"] = round((time.perf_counter() - _pp) * 1000, 1)
            _pp = time.perf_counter()
            _cog = self.cognitive(symbol, tf)
        except Exception:
            log.exception("cognition pre-compute failed for %s|%s",
                          symbol, tf)
        try:
            final["prediction_lock"] = self._seal_analysis_lock(
                symbol, tf, final, store, res, cyc,
                signature=(_cog or {}).get("signature"),
                target="measured TP/SL ladder")
            # ── STALE-ANCHOR RECOVERY (live defect 2026-11-27) ──────
            # The journal refuses a seal whose entry anchor is not the
            # live market (or whose barriers the market has already
            # passed). Re-anchoring is the repair the user asked for:
            # the SAME call, levels re-measured from the live price,
            # sealed immediately — never an unearned loss and never a
            # silenced window.
            _pl = final.get("prediction_lock") or {}
            if (not _pl.get("locked")
                    and not _pl.get("already")
                    and _pl.get("status") == "refused"
                    and any("anchor" in str(w) or "seal time" in str(w)
                            for w in (_pl.get("why") or []))
                    and cyc is not None):
                _re = None
                _live_r = 0.0
                try:
                    _live_r = float(self.feed.prices().get(symbol, 0.0)
                                    or 0.0)
                    _dir_r = int(final.get("direction") or 0)
                    _sl_bps_r = float((getattr(cyc, "risk", {}) or {})
                                      .get("sl_bps") or 0.0)
                    if _live_r > 0 and _dir_r in (-1, 1) and _sl_bps_r > 0:
                        from .moves_risk import risk_block as _risk_block_r
                        _fresh_r = _risk_block_r(
                            _live_r, _dir_r,
                            int(TIMEFRAMES[tf]["minutes"]),
                            min(1.0, abs(float(final.get("confidence")
                                               or 0.0)) / 0.35),
                            list(self.feed.state(symbol).closes or []),
                            list(self.feed.state(symbol).highs or []),
                            list(self.feed.state(symbol).lows or []),
                            atr=float(res.get("atr") or 0.0),
                            spread_bps=float(_pl.get("_spread") or 0.0),
                            bar_minutes=1.0)
                        _re = self.predlocks.seal(
                            symbol, tf,
                            direction=_dir_r,
                            entry=float(_fresh_r["entry"]),
                            tp=float(_fresh_r["tp"]),
                            sl=float(_fresh_r["sl"]),
                            confidence=float(final.get("confidence")
                                             or 0.0),
                            minutes=int(TIMEFRAMES[tf]["minutes"]),
                            gate_ok=bool(final.get("gate_ok")),
                            recheck_ok=(final.get("recheck") or {})
                            .get("passed"),
                            reason=(f"re-anchored on the live price "
                                    f"{_live_r:g} — {final.get('verdict')}"),
                            evidence={"reanchored_from": {
                                "why": _pl.get("why"),
                                "entry": float(
                                    (getattr(cyc, "level_contract", {})
                                     or {}).get("entry") or 0.0)}},
                            target="re-anchored on the live price",
                            source=str((self.analyse_job or {})
                                       .get("source") or "analyse"),
                            now_price=_live_r)
                except Exception:
                    log.exception("stale-anchor re-seal failed for %s|%s",
                                  symbol, tf)
                    _re = None
                if _re is not None:
                    _re["reanchored"] = True
                    _re["refused_before"] = _pl.get("why")
                    final["prediction_lock"] = _re
                    log.warning("lock re-anchored %s|%s on the live "
                                "price %g (was refused: %s)",
                                symbol, tf, _live_r,
                                "; ".join(_pl.get("why") or []))
        except Exception:
            log.exception("prediction lock failed for %s|%s", symbol, tf)
            final["prediction_lock"] = {
                "locked": False, "status": "refused",
                "why": ["the lock writer raised — see server log"]}
        _ft["cognition_and_lock"] = round((time.perf_counter() - _pp) * 1000, 1)
        _pp = time.perf_counter()
        # publish the same verdict + lock on the CYCLE CARD, so the hero
        # and the timeframe cards read one answer (not "ISSUED" + a lock
        # that says NO CALL)
        if cyc is not None:
            # ONE derivation for the GRC card and the ANALYSE card: the
            # analyse final and the cycle badge come from the same rule,
            # so the hero can never print a verdict its cycle contradicts.
            _ok_a, _verdict_a, _note_a = public_verdict(
                symbol, tf, int(final.get("direction") or 0),
                float(final.get("confidence") or 0.0),
                cyc.tier, final.get("issue_note") or cyc.issue_note)
            final["gate_ok"] = _ok_a
            final["issue_note"] = _note_a
            if _verdict_a != "ISSUE" and str(final.get("verdict")) == "ISSUE":
                final["verdict"] = _verdict_a
            cyc.verdict = str(final.get("verdict") or _verdict_a)
            cyc.gate_ok = bool(final.get("gate_ok"))
            cyc.issue_note = str(final.get("issue_note") or _note_a)
            cyc.trend_gate = _trend_evidence(
                symbol, tf, int(final.get("direction") or 0))
            cyc.regime_conflict = _conflict
            cyc.prediction_lock = dict(final.get("prediction_lock") or {})
            # the lane contract travels WITH the card, so a panel that
            # renders a cycle (not just an analysis) still has the
            # window's own σ and cannot recompute a different one
            cyc.lane_contract = (dict(final["lane_contract"])
                                 if final.get("lane_contract") else None)
            if _conflict is not None:
                # routing held on the next tick; the tier, the side and
                # the sealed contract are untouched (see the note above)
                cyc.execution_eligible = False
        _ft["verdict"] = round((time.perf_counter() - _pp) * 1000, 1)
        _pp = time.perf_counter()
        # COGNITION: produce and record the thinking trace for the call
        # that was just made (signature + metacognitive snapshot). Failure
        # here must never cost the user their analysis.
        try:
            self._think_and_record(symbol, tf, final, _cog)
        except Exception:
            log.exception("cognition record failed for %s|%s", symbol, tf)
        _ft["think_record"] = round((time.perf_counter() - _pp) * 1000, 1)
        _pp = time.perf_counter()
        job["result"] = final
        job["status"] = "done"
        # A FLAT call has no rungs by construction (`tps` stays empty
        # because the preview block only builds levels for a signed
        # direction), so `tps[0]` raised IndexError on every flat tape and
        # threw away an analysis that had already completed — the user saw
        # "analysis is not happening" while the engine had in fact
        # finished and discarded the result. A summary line must never be
        # able to destroy a result, so it degrades instead.
        _tp1 = (f"TP1 {float(tps[0]['level']):.2f}" if tps else
                "TP1 — (no levels: flat call)")
        _sl = (f"SL {float(final['sl']):.2f}" if final.get("sl") is not None
               else "SL —")
        _ft["publish_prep"] = round((time.perf_counter() - _pp) * 1000, 1)
        _pp = time.perf_counter()
        final["stage10_timing_ms"] = dict(_ft)
        await self._emit_stage(
            job, "final", "done", t0, time.time(),
            f"{final['signal']} · conf {final['confidence']:.3f} · "
            f"{_tp1} · {_sl} · "
            f"total {final['elapsed_ms']:.0f} ms", final)
        # Phase-2b: the queued LOCAL stage-8 answer runs only now — after
        # Stage 10 has published — so it never delays the verdict.
        _st8 = job.pop("_stage8_local", None)
        if _st8:
            _t8 = asyncio.get_running_loop().create_task(
                self._stage8_local_bg(job, _st8))
            _BG_TASKS.add(_t8)
            _t8.add_done_callback(_BG_TASKS.discard)
        # Phase-1: the calculation_period snapshot was taken BEFORE this
        # "final" stage was emitted, so the footer/row-heal never saw
        # Stage 10 (27 s of the run on screen). Rebuild it now that every
        # stage is on the job — the analyse_done payload carries the
        # complete, honest period.
        _fin_at = time.time()
        final["calculation_period"] = {
            "started_at": job["started_at"],
            "finished_at": _fin_at,
            "stages": [{"stage": e["stage"],
                        "at": e["t_start_ms"],
                        "ms": e["duration_ms"]}
                       for e in job["stages"]],
        }
        final["elapsed_ms"] = round(
            (_fin_at - float(job.get("started_at") or _fin_at)) * 1000, 1)
        await self.emit({"type": "analyse_done", "symbol": symbol,
                         "asset": symbol, "tf": tf, "timeframe": tf,
                         "request_id": job.get("request_id"),
                         "result": final})
    except Exception as exc:
        job["status"] = "error"
        job["error"] = repr(exc)
        log.exception("analysis failed for %s", symbol)
        await self.emit({"type": "analyse_done", "symbol": symbol,
                         "asset": symbol, "tf": tf, "timeframe": tf,
                         "request_id": job.get("request_id"),
                         "result": None,
                         "error": repr(exc)})

_BG_TASKS: set = set()

async def _analyse_ai_review(self, job: dict, store: dict,
                             tf: str) -> None:
    """Stage 8 (Phase-2b): AI review, split into two legs.

    * CLOUD (Gemini / Groq / OpenRouter keys): synchronous, 15 s wall. Every
      slot reports its exact reason ("no key configured", "http 429", ...).
    * LOCAL (llama_cpp GGUF / Ollama): ASYNC. A CPU Qwen answer takes
      ~108 s, so it is queued here and runs in ``_stage8_local_bg`` AFTER
      Stage 10 publishes. The card reads ``pending (Ns)`` and then
      ``done`` or ``error`` live. The verdict never waits for it.

    Review is advisory: a correction at confidence >= 0.60 is printed, but
    the deterministic ladder underneath is never overwritten.
    """
    from .agents import build_review_prompt
    t0 = time.time()
    symbol = job["symbol"]
    stub = {"direction": int((self.last_result.get((symbol, tf)) or {})
                             .get("direction") or 0)}
    # Deep sync: inject EVERY active individual feature (OrderFlow Footprint,
    # Λ NEXUS, High-Impact News, Macro, Trigger, TSMOM, Brain) + correlation dampener
    try:
        from . import sync_hub as _sh
        from . import deep_sync as _ds
        from . import orderflow_engine as _ofe
        from . import nexus_engine as _nx
        _bk = getattr(self.feed, "book", None)
        _us = _sh.build_unified_state(self, symbol, tf)
        _of_sig = _ofe.orderflow_signal(symbol, book_obj=_bk, max_age_s=15.0)
        _dp = _ds.compute_deep_sync(symbol, engine=self, book_obj=_bk, record=True)
        _nxs = _nx.nexus_snapshot(symbol=symbol)
        store = dict(store)
        store["orderflow"] = _us.get("orderflow") or {}
        store["orderflow_signal"] = _of_sig
        store["nexus"] = {
            "absorption_ratio": _nxs.get("absorption_ratio"),
            "ar_regime": _nxs.get("ar_regime"),
            "top_leader": _nxs.get("top_leader"),
            "focus": _nxs.get("focus"),
        }
        store["deep_sync"] = {
            "consensus_score": _dp.get("consensus_score"),
            "consensus_label": _dp.get("consensus_label"),
            "n_features_live": _dp.get("n_features_live"),
            "divergences": _dp.get("divergences"),
            "redundant_pairs": _dp.get("redundant_pairs"),
            "attribution": _dp.get("attribution"),
        }
        store["trigger"] = _us.get("trigger") or {}
        store["macro"] = (_us.get("subsystems") or {}).get("macro") or {}
        _lr = self.last_result.get((symbol, tf))
        if isinstance(_lr, dict):
            _lr["deep_sync"] = store["deep_sync"]
            _lr["orderflow_signal"] = _of_sig
            _lr["nexus_summary"] = store["nexus"]
    except Exception:
        pass
    try:
        review = await asyncio.wait_for(
            self.agents.review(symbol, tf, store, result=stub,
                               include_local=False),
            timeout=15.0)
    except TimeoutError:
        review = {"available": False, "backend": "", "reviews": {},
                  "correction": None,
                  "note": ("cloud AI exceeded the 15 s budget — skipped "
                           "(deterministic pipeline only)")}
    except Exception as exc:                     # never fail the stage
        log.exception("cloud AI review failed")
        review = {"available": False, "backend": "", "reviews": {},
                  "correction": None,
                  "note": f"cloud review error: {type(exc).__name__}"}
    reviews = _stage8_reviews(review.get("reviews") or {})
    if self.agents.settings.get("local_enabled", True):
        job["_stage8_local"] = {
            "symbol": symbol, "tf": tf, "t0": t0,
            "prompt": build_review_prompt(symbol, tf, store, stub),
            "cloud": reviews}
        await self._emit_stage(
            job, "ai_review", "pending", t0, time.time(),
            "pending (0s) — local agent queued after Stage 10"
            + (f" · {len(reviews)} cloud slot(s) answered"
               if reviews else ""),
            {"pending": True, "reviews": reviews})
        return
    await self._stage8_compose(job, reviews, review, t0, time.time())

def _stage8_reviews(raw: dict) -> dict[str, dict]:
    """Normalise agent review rows into the stage-8 shape."""
    out: dict[str, dict] = {}
    for name, rv in raw.items():
        if rv.get("ok"):
            fed = {"direction": rv.get("direction"),
                   "confidence": rv.get("confidence"),
                   "insight": rv.get("reason")}
            parsed = _parse_ai_review(rv.get("reason") or "", fed)
            parsed["errors"] = list(rv.get("errors") or [])
            parsed["backend"] = rv.get("backend") or name
            parsed["ok"] = True
            out[name] = parsed
        else:
            out[name] = {"ok": False,
                         "error": str(rv.get("error") or "failed")}
    return out

async def _stage8_compose(self, job: dict, reviews: dict, review: dict,
                          t0: float, t1: float) -> None:
    """Final stage-8 row: done with a verdict, or an honest error/skip that
    names the exact reason per slot (never a key, never a fake answer)."""
    ok = {k: v for k, v in reviews.items() if v.get("ok")}
    if not ok:
        bits = [f"{k}: {v.get('error', 'failed')}"
                for k, v in reviews.items()]
        if not any(k != "local" for k in reviews):
            bits.append("cloud: no key configured")
        note = ("no AI answered — " + "; ".join(bits)
                + ". The call above stands on formulas + brains + physics.")
        job["ai"] = {"available": False, "backend": "", "note": note,
                     "reviews": reviews, "correction": None}
        try:
            if isinstance(job.get("result"), dict):
                job["result"]["ai"] = dict(job["ai"])
            _sym = job.get("symbol")
            _tf = job.get("tf")
            if _sym and _tf and isinstance(self.last_result.get((_sym, _tf)), dict):
                self.last_result[(_sym, _tf)]["ai"] = dict(job["ai"])
        except Exception:
            pass
        await self._emit_stage(job, "ai_review",
                               "error" if reviews else "skipped",
                               t0, t1, note[:220],
                               {"backend": "", "reviews": reviews, "note": note})
        return
    correction = review.get("correction")
    if not correction:
        for name, rv in reviews.items():
            if (rv.get("ok") and abs(int(rv.get("direction") or 0)) == 1
                    and float(rv.get("confidence") or 0) >= 0.60):
                correction = {"by": name,
                              "direction": int(rv["direction"]),
                              "confidence": float(rv["confidence"]),
                              "reason": rv.get("reason", "")}
                break
    backend = next(iter(ok.values())).get("backend", "")
    model_used = next(iter(ok.values())).get("model", "")
    sw_from = next(iter(ok.values())).get("switched_from", "")
    job["ai"] = {"available": True, "backend": backend, "model": model_used,
                 "switched_from": sw_from,
                 "note": (f"reviewed by {', '.join(ok)} ({backend}"
                          + (f" · {model_used}" if model_used else "")
                          + (f" · switched from {sw_from}" if sw_from else "")
                          + ")"),
                 "reviews": reviews, "correction": correction}
    # Deep sync: keep job["result"]["ai"] and last_result[(sym, tf)]["ai"] in lockstep
    try:
        if isinstance(job.get("result"), dict):
            job["result"]["ai"] = dict(job["ai"])
        _sym = job.get("symbol")
        _tf = job.get("tf")
        if _sym and _tf and isinstance(self.last_result.get((_sym, _tf)), dict):
            self.last_result[(_sym, _tf)]["ai"] = dict(job["ai"])
    except Exception:
        pass
    bits = []
    for name, rv in reviews.items():
        if rv.get("ok"):
            n_err = len(rv.get("errors") or [])
            verdict = ("CORRECTS to " + ("BUY" if rv["direction"] > 0
                                         else "SELL")
                       if correction and correction.get("by") == name
                       else "concurs")
            bits.append(f"{name}: {n_err} issue(s), {verdict}")
        else:
            bits.append(f"{name}: {rv.get('error', 'failed')}")
    _tag = f"{backend or 'agent'}" + (f"/{model_used}" if model_used else "")
    await self._emit_stage(job, "ai_review", "done", t0, t1,
                           " · ".join(bits) + f" [{_tag}]",
                           job["ai"])

async def _stage8_local_bg(self, job: dict, st: dict) -> None:
    """Runs AFTER Stage 10 publishes. Streams `pending (Ns)` every 2 s to the
    card (WS events only, not appended to job stages), then the local answer."""
    started = time.time()
    t0 = st["t0"]
    symbol = st["symbol"]
    stop = asyncio.Event()

    async def _ticker() -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=2.0)
            except TimeoutError:
                pass
            if stop.is_set():
                break
            now = time.time()
            _lbl = (getattr(getattr(self.agents, "local", None), "model", None)
                    or getattr(self.agents, "local_model_label", None)
                    or "local model")
            await self.emit({
                "type": "analyse_stage", "symbol": symbol,
                "timeframe": job.get("tf"),
                "request_id": job.get("request_id"),
                "stage": {"stage": "ai_review", "status": "pending",
                          "t_start_ms": int(t0 * 1000),
                          "t_end_ms": int(now * 1000),
                          "duration_ms": round((now - t0) * 1000, 1),
                          "summary": f"pending ({int(now - started)}s) — "
                                     f"local agent ({_lbl}) answering"}})

    tick = asyncio.create_task(_ticker())
    try:
        _local_timeout = float(os.environ.get("P11_LOCAL_STAGE8_TIMEOUT_S", "45.0") or 45.0)
        res = await self.agents._call_local(
            st["prompt"], max_tokens=160, temperature=0.1, timeout=_local_timeout)
    except Exception as exc:                     # never fail the job
        log.exception("local stage-8 review failed")
        res = {"ok": False, "reason": f"local error: {type(exc).__name__}"}
    finally:
        stop.set()
        await tick
    reviews = dict(st["cloud"])
    if res.get("ok"):
        reviews["local"] = {"ok": True,
                            "reason": res.get("insight", ""),
                            "errors": res.get("errors") or [],
                            "direction": res.get("direction"),
                            "confidence": res.get("confidence"),
                            "backend": res.get("backend") or "local",
                            "model": res.get("model") or "",
                            "switched_from": res.get("switched_from") or ""}
    else:
        reviews["local"] = {"ok": False,
                            "error": str(res.get("reason") or "no answer")}
    await self._stage8_compose(job, reviews, {}, t0, time.time())

@staticmethod
def _parse_ai_review(text: str, fallback: dict) -> dict:
    out = {"ok": True, "errors": [], "fixes": [],
           "direction": int(fallback.get("direction") or 0),
           "confidence": float(fallback.get("confidence") or 0.0),
           "reason": str(fallback.get("insight") or "")[:300],
           "raw": str(text)[:600]}
    try:
        m = text[text.find("{"):text.rfind("}") + 1]
        data = json.loads(m)
        out["errors"] = [str(x) for x in (data.get("errors") or [])][:6]
        out["fixes"] = [str(x) for x in (data.get("fixes") or [])][:6]
        out["direction"] = int(data.get("direction") or 0)
        out["confidence"] = float(data.get("confidence") or 0.0)
        out["reason"] = str(data.get("reason") or out["reason"])[:300]
    except Exception:
        pass
    if not out["direction"]:
        out["direction"] = int(fallback.get("direction") or 0)
    if not out["confidence"]:
        out["confidence"] = float(fallback.get("confidence") or 0.0)
    return out

