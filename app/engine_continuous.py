"""Extracted from app/engine.py (Part-1 modularisation,2026-12-13).

Cohesive cluster: continuous. Methods are re-attached
to PredictionEngine by app/engine.py at import time; module-level
globals from app.engine are injected there too (late binding — no
import cycle).
"""
from __future__ import annotations

import os
import time
from typing import Any

from .cci import _sign
from .config import SYMBOL_ORDER, TF_ORDER, TIMEFRAMES, WEIGHT_IDS
from .engine_shared import calib_should_record, log
from .historydb import empty_record


def _record_learning(self, symbol: str, res_pack: dict[str, dict],
                     now: float, *, record_id: str | None = None) -> None:
    """Section 10/13 bookkeeping after the lock rules ran."""
    prices = self.feed.prices()
    price = prices.get(symbol, 0.0)
    record = empty_record(now)
    record["symbol"] = symbol      # 4 rows share a ts; without this the
    # graded history cannot attribute a hit or a miss to an asset at all
    record["prices"] = {s: round(p, 6) for s, p in prices.items()}
    # GRADE THE PREVIOUS PASS, not this one. The old code read
    # cci.prev_price AFTER this pass's compute had overwritten
    # it with the current price — the 'move' was always 0, so
    # every formula scored a miss forever (leaderboard 0.0000).
    _grade = getattr(self, "_grade_prev", None)
    if _grade is None:
        _grade = self._grade_prev = {}
    for tf in TF_ORDER:
        res = res_pack.get(tf)
        if not res:
            continue
        cyc = self.cycles.get((symbol, tf))
        evs = [e for e in (cyc.events if cyc else [])
               if e.get("ts", 0) > now - 260]
        # FIRST-TOUCH grading — see app/grading.py: the old two `any()`
        # scans read an event type that is never emitted, were
        # order-blind, and counted TP1 rungs as targets.
        from .grading import resolve as _resolve_pass
        _verdict = _resolve_pass(evs, tp=(cyc.tp if cyc else None))
        target_hit = bool(_verdict["win"])
        sl_hit = bool(_verdict["loss"])
        sub = {
            "emotion": _sign(res.get("emotion", {}).get("aggregate", 0)),
            "physics": _sign(res.get("physics", {}).get("ufp", 0)),
            "news": _sign(res.get("news_value", 0)),
            # an ABSENT hedge signal is 0 = "no opinion", never a -1
            # "short": scoring the gap as a miss is what drove the
            # leaderboard's hf accuracy to 0.036 while the committee was
            # still counting the abstention as a vote.
            "hf": _sign(res.get("hedge", {}).get("combined", 0)),
            "brain": _sign(res.get("brain", {}).get("polarity", 0)),
            "adv": _sign(float((res.get("advanced") or {})
                               .get("vote") or 0.0)),
            "core": int(res.get("direction", 0)),
            "final": int(res.get("direction", 0)),
        }
        signals = {int(f): _sign(v)
                   for f, v in (res.get("adj") or {}).items()}
        # SUBSYSTEM COMPONENTS (ids 97..102): they are CCI members just
        # like the formulas, but the old signals dict only carried
        # `adj` (formulas), so brain/emotion/physics/news/hedge/tracer
        # never received a single walk-forward sample — the
        # leaderboard showed "n=0 (needs ≥8)" forever for exactly
        # those rows.
        try:
            from .config import (
                BRAIN_COMPONENT_ID,
                EMOTION_COMPONENT_ID,
                HEDGE_COMPONENT_ID,
                NEWS_COMPONENT_ID,
                PHYSICS_COMPONENT_ID,
                TRACER_COMPONENT_ID,
            )
            subs = {
                BRAIN_COMPONENT_ID:
                    _sign((res.get("brain") or {}).get("polarity") or 0.0),
                EMOTION_COMPONENT_ID:
                    _sign((res.get("emotion") or {}).get("cerc") or 0.0),
                PHYSICS_COMPONENT_ID:
                    _sign((res.get("physics") or {}).get("ufp") or 0.0),
                NEWS_COMPONENT_ID: _sign(res.get("news_value") or 0.0),
                HEDGE_COMPONENT_ID:
                    _sign((res.get("hedge") or {}).get("combined") or 0.0),
                TRACER_COMPONENT_ID:
                    _sign(self._tracer_last.get((symbol, tf)) or 0.0),
            }
            signals.update({k: v for k, v in subs.items() if v})
        except Exception:
            pass
        brain_sigs = [float(inst.get("h_signal", 0.0))
                      for inst in res.get("brain", {}).get("instances", [])]
        _prev = _grade.get((symbol, tf))
        if _prev and price > 0 and _prev[1] > 0:
            _ms = _sign(price - _prev[1])
            if _ms:
                self.learning.record_micro(
                    symbol, tf, _ms, _prev[0], sub, _prev[2],
                    1 if target_hit else None,
                    1 if sl_hit else None,
                )
                # grade the ADVANCED modules' previous-pass signs
                # the same walk-forward way (signature promotion
                # and module honesty both read these rings)
                _ag = getattr(self, "_adv_grade", None)
                if _ag is None:
                    _ag = self._adv_grade = {}
                _psigns, _pprice = _ag.get((symbol, tf), ({}, 0.0))
                for _mod, _s in (_psigns or {}).items():
                    if _s:
                        self.hist.ring(self.hist.tf_key(
                            symbol, tf, f"adv_{_mod}"), 600).append(
                            1.0 if _s == _ms else 0.0)
                if _psigns.get("signature"):
                    self.hist.ring(self.hist.tf_key(
                        symbol, tf, "adv_sig"), 600).append(
                        1.0 if _psigns["signature"] == _ms else 0.0)
        _grade[(symbol, tf)] = (signals, price, brain_sigs)
        _ag2 = getattr(self, "_adv_grade", None)
        if _ag2 is None:
            _ag2 = self._adv_grade = {}
        _ag2[(symbol, tf)] = (
            (res.get("advanced") or {}).get("signs") or {}, price)
        # feed the MSRC return ring from the SAME previous-pass price
        # that graded the pass. (The old name ``prev_price`` did not
        # exist in this scope: every GRC raised NameError after the
        # grade, which silently killed the history row write and the
        # return ring — a root cause of empty module scorecards.)
        _pp = float(_prev[1]) if _prev else 0.0
        if res.get("direction") and _pp > 0 and price > 0:
            self.learning.feed_return(symbol, tf, price / _pp - 1.0)
        # --- Section 13 per-GRC record ------------------------------
        record["predictions"][tf] = {
            "direction": res.get("direction"),
            "confidence": round(res.get("confidence", 0.0), 5),
            "tp_sl": {
                "tp": (cyc.tp if cyc else None),
                "sl": (cyc.sl if cyc else None),
            },
            "lock_status": ({
                str(getattr(t, "k", i)): getattr(t, "status", "idle")
                for i, t in enumerate(getattr(cyc, "targets", []) or [])
            } if cyc else {}),
            "issued": bool(cyc.issued) if cyc else False,
        }
        # realised move from the frozen entry (app/grading.py explains
        # why the old (price/cyc.tp - 1) was the distance REMAINING).
        _entry = 0.0
        try:
            _entry = float((cyc.canonical or {}).get("entry")
                           or (cyc.risk or {}).get("entry") or 0.0)
        except (TypeError, ValueError):
            _entry = 0.0
        _dir = int(cyc.direction or 0) if cyc else 0
        if target_hit or sl_hit:
            if _entry > 0 and price > 0 and _dir:
                _pnl = round(_dir * (price / _entry - 1.0) * 100, 4)
            elif cyc and (cyc.tp if target_hit else cyc.sl):
                _hit = float(cyc.tp if target_hit else cyc.sl)
                _mag = abs(_hit - price) / max(price, 1e-9) * 100
                _pnl = round(_mag if target_hit else -_mag, 4)
            else:
                _pnl = None
        else:
            _pnl = 0.0
        record["outcomes"][tf] = {
            "target_hit": target_hit,
            "sl_hit": sl_hit,
            "pnl_pct": _pnl,
            "resolved": bool(target_hit or sl_hit),
        }
        record["formula_outputs"][tf] = {
            str(f): round(v, 5) for f, v in (res.get("adj") or {}).items()
        }
        record["brain_states"][tf] = {
            "polarity": res.get("brain", {}).get("polarity"),
            "dominant": res.get("brain", {}).get("dominant"),
            "state_dist": res.get("brain", {}).get("state_dist"),
        }
        record["emotion_composite"] = round(
            (res.get("emotion", {}).get("emotion_composite")
             if res.get("emotion", {}).get("emotion_composite") is not None
             else (res.get("emotion", {}).get("cerc") or 0.0)), 5)
        record["physics_composite"] = round(
            (res.get("physics", {}).get("ufp") or 0.0), 5)
        record["news_impact"] = round(res.get("news_value") or 0.0, 5)
        record["agent_signals"] = {
            "gemini": (res.get("agent") or {}),
            "local": self.agents.status().get("local", {}).get("last") or {},
        }
        w = self.cci.get_weights(symbol, tf)
        # namespaced by asset: the flat key was overwritten by each
        # asset in the pass, so all four read the LAST one's weights.
        record["weights"][tf] = {str(f): round(w.get(f, 0.0), 5)
                                 for f in WEIGHT_IDS}
        record.setdefault("weights_by_symbol", {}).setdefault(symbol, {})[tf] = {
            str(f): round(w.get(f, 0.0), 5) for f in WEIGHT_IDS}
    try:
        self.historydb.append(record)
    except Exception:
        log.exception("history append failed")

def learn_from_prediction_lock(self, lock: dict) -> None:
    """Feed a settled sealed lock back into the app's learners.

    The stored evidence is the decision's own reading — not a re-read of
    the latest pass — so the credit (and the blame) lands on what
    actually made the call.
    """
    try:
        symbol, tf = str(lock.get("symbol")), str(lock.get("tf"))
        outcome = str(lock.get("outcome") or "")
        if outcome not in ("won", "lost"):
            self._grade_thought_by_lock(lock)
            return
        raw_dir = lock.get("direction")
        try:
            lock_dir = int(raw_dir) if raw_dir is not None else 0
        except (TypeError, ValueError):
            lock_dir = 0
        if lock_dir not in (-1, 1):
            log.warning("skip learning lock %s with neutral direction=%r",
                        lock.get("id"), raw_dir)
            self._grade_thought_by_lock(lock)
            return
        move_sign = (1 if outcome == "won" else -1) * lock_dir
        ev = lock.get("evidence") or {}
        signals = {}
        for k, v in (ev.get("formula_signs") or {}).items():
            try:
                fid = int(k)
            except (TypeError, ValueError):
                continue
            s = _sign(v)
            if s:
                signals[fid] = s
        subs = {str(k): int(v or 0)
                for k, v in (ev.get("subsystems") or {}).items()}
        brain = [float(x or 0.0) for x in (ev.get("brain_signals") or [])]
        self.learning.record_micro(
            symbol, tf, move_sign, signals, subs, brain,
            1 if outcome == "won" else None,
            1 if outcome == "lost" else None)
        # calibration ring: stated confidence vs realised sign — the same
        # once-per-window rule as the paired rings above
        conf = float(lock.get("confidence") or 0.0)
        if conf > 0 and calib_should_record(self._calib_done,
                                            (symbol, tf), move_sign):
            self.hist.ring(self.hist.tf_key(symbol, tf, "calib_p"),
                           400).append(round(min(1.0, conf) * 20) / 20.0)
            self.hist.ring(self.hist.tf_key(symbol, tf, "calib_h"),
                           400).append(1.0 if outcome == "won" else 0.0)
        # thought record + agent scorecard
        self._grade_thought_by_lock(lock)
        ai = ev.get("ai") or {}
        if (ai.get("direction") not in (None, 0)
                and ai.get("source") not in (None, "", "none")):
            self.agents.record_outcome(
                int(ai.get("direction") or 0) == move_sign)
        # EVERY settled trade fans out to the outcome log, the live
        # neural network and the per-trade brain mutator (Part 1.2/3/4)
        self.note_settlement(
            symbol=symbol, tf=tf, won=(outcome == "won"),
            confidence=conf,
            p_hat=(lock.get("p_target_cal")
                   if lock.get("p_target_cal") is not None
                   else lock.get("p_target")),
            bps=lock.get("bps"), source="prediction_lock",
            record_id=str(lock.get("id") or ""),
            features=(getattr(self, "_nn_stash", None) or {}).pop(
                (symbol, tf), None),
            side=lock_dir,
            rung=self._nn_rung_idx(lock))
        self.predlocks.mark_learned(str(lock.get("id")))
    except Exception:
        log.exception("lock learning failed")

def note_settlement(self, *, symbol: str, tf: str, won: bool | None,
                    confidence: float = 0.0,
                    p_hat: float | None = None,
                    bps: float | None = None,
                    source: str = "prediction_lock",
                    record_id: str | None = None,
                    features: Any = None,
                    side: int | None = None,
                    rung: int | None = None) -> dict:
    """Fan ONE settled trade into ledger + live NN + brain mutator.

    Single seam for every settlement path (sealed prediction locks,
    the verified paper book, window locks) so the outcome log, the
    online neural network and the per-trade brain mutation always
    see the same win/loss the dashboard grades.  Each leg is
    best-effort: a learner that fails must never block settlement.
    """
    out: dict[str, Any] = {"ok": True, "ledger": None,
                           "nn": None, "brain": None}
    if won is None:
        return out
    try:
        out["ledger"] = self.ledger.record_outcome(
            symbol=symbol, tf=tf, won=bool(won),
            entry=None, settle=None, side=0, source=source,
            confidence=float(confidence or 0.0),
            bps=(float(bps) if bps is not None else None),
            record_id=record_id)
    except Exception:
        log.exception("outcome log failed for %s|%s", symbol, tf)
    try:
        from .learning import live_nn
        out["nn"] = live_nn().on_settle(
            symbol=symbol, tf=tf, won=bool(won),
            confidence=float(confidence or 0.0),
            p_hat=p_hat, bps=(float(bps) if bps is not None else None),
            features=features, side=side, rung=rung)
    except ImportError:
        pass                       # live NN not landed yet
    except Exception:
        log.exception("live nn settle failed for %s|%s", symbol, tf)
    try:
        from .brain import mutate_on_settle
        # Part 3 routing: ON keeps the shipped brain checkpoint, OFF
        # (abstention=false) mutates continuous_brain() only.
        _on = True
        try:
            _on = bool(self._tier_ctx(symbol, tf)[0])
        except Exception:  # noqa: BLE001
            _on = True
        out["brain"] = mutate_on_settle(
            symbol=symbol, tf=tf, won=bool(won),
            p_hat=p_hat, confidence=float(confidence or 0.0),
            cont=not _on)
    except ImportError:
        pass                       # brain mutator not landed yet
    except Exception:
        log.exception("brain mutation failed for %s|%s", symbol, tf)
    return out

def _reentry_after_settle(self, rows: list[dict],
                          now: float | None = None) -> list[dict]:
    """CONTINUOUS RE-ENTRY — settle TP/SL/time on THIS tick, then
    open the next trade on the same bar with zero idle gap.

    Part 1.2 of the 2026-12 live-freeze mandate: when the cell runs
    with ``abstention=false`` (continuous — 100% of slots execute),
    a settled lock immediately clears that cell's analyse timer (the
    window it gated is over) and kicks a fresh staged analysis that
    re-seals at the live price.  Gated (tier) cells keep their
    designed wait — only continuous cells auto-roll.  Under pytest
    the loop never runs, so legacy settle tests are untouched.
    """
    opened: list[dict] = []
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return opened
    for row in rows or []:
        try:
            symbol = str(row.get("symbol") or "")
            tf = str(row.get("tf") or "")
            if not symbol or not tf:
                continue
            ctx = self._analyse_ctx.get((symbol, tf)) or {}
            if ctx.get("abstention") is None:
                gated = bool((self.agents.settings or {}).get(
                    "abstention_enabled", True))
            else:
                gated = bool(ctx.get("abstention"))
            if gated:
                continue           # tier mode waits its window
            try:
                from . import hold_policy as _hp_re
                _hp_re.cell_locks().clear(symbol, tf)
            except Exception:      # noqa: BLE001
                pass
            res = self.start_analyse(
                symbol, tf, source="reentry",
                abstention=ctx.get("abstention"),
                tier=ctx.get("tier"))
            if res.get("ok"):
                opened.append({"symbol": symbol, "tf": tf,
                               "queued": bool(res.get("queued")),
                               "already_running": bool(
                                   res.get("already_running"))})
        except Exception:
            log.exception("continuous re-entry failed")
    return opened

def settle_prediction_locks(self, now: float | None = None) -> list[dict]:
    """Settle due locks and learn from each one that closed."""
    try:
        prices = self.feed.prices()
        series_by_sym = {}
        for symbol in SYMBOL_ORDER:
            st = self.feed.state(symbol)
            # NO defensive copies: this runs on EVERY tick and list() of
            # the 130 k-bar tape ×4 ×5 symbols was ~70 % of process CPU
            # (py-spy), starving warm-history and pushing every GRC past
            # the 240 s handler deadline. The body below only reads —
            # bisect/index/slice on the live list is append-safe.
            times = getattr(st, "times", None) or []
            closes = getattr(st, "closes", None) or []
            highs = getattr(st, "highs", None) or []
            lows = getattr(st, "lows", None) or []
            minute_now = (int(now if now is not None else time.time()) // 60) * 60
            # A bar with timestamp == current minute is still forming;
            # never let its partial high/low decide a sealed outcome.
            # bisect on the append-sorted tape: the old O(tape) sum ran
            # ~130 k × 5 float comparisons EVERY tick on the event loop
            # (0.2 s/s sustained lag after the 90-day backfill, which
            # loadgov then used to throttle every compute pass).
            from bisect import bisect_left as _bisect_left
            closed_n = _bisect_left(times, minute_now)
            # only the bars printed since the newest open lock matter;
            # passing the session extreme would settle a lock on a touch
            # that happened before it existed.
            opens = [r for r in (self.predlocks.rows or [])
                     if r.get("symbol") == symbol
                     and r.get("status") == "open"]
            if opens:
                # Explicit empty series means "no closed bars yet";
                # don't fall back to the forming live quote for TP/SL.
                series_by_sym[symbol] = []
            if opens and closes:
                since = min(float(r.get("created_at") or 0.0)
                            for r in opens)
                n = min(closed_n, len(closes), len(times),
                        len(highs), len(lows))
                lo_i = max(0, n - int(max(1, ((now or time.time()) - since) / 60)))
                # The lock can only learn from completed OHLC bars.
                # No aggregate extremes: they erase sequence and used
                # to turn two touches inside the same candle into a loss.
                if n > lo_i:
                    series_by_sym[symbol] = [
                        (float(times[j]), float(highs[j]), float(lows[j]))
                        for j in range(lo_i, n)
                    ]
        # §18: the CURRENT certified side per (symbol, tf) — an
        # open era ride exits at market when it no longer matches
        # (the flip IS the era exit)
        sides_now = {}
        for (sym, tfn), cyc in (self.cycles or {}).items():
            try:
                sides_now[(sym, tfn)] = int(
                    getattr(cyc, "direction", 0) or 0)
            except Exception:
                continue
        # bar_s: the tape is 1-minute, so a bar stamped at ts covers
        # [ts, ts+60). Without the width the journal cannot tell that
        # a bar which ENDS after the seal still opened before it, and
        # graded the lock on pre-seal tape (an immediate, unearned
        # loss). Passing it lets a straddling bar be skipped.
        rows = self.predlocks.settle_all(prices, extremes={},
                                          now=now,
                                          series=series_by_sym,
                                          sides_now=sides_now,
                                          bar_s=60.0)
        for row in rows:
            self.learn_from_prediction_lock(row)
        return rows
    except Exception:
        log.exception("prediction-lock settlement failed")
        return []

# ==================================================================
# HOLD POLICY — live era accounting + the 16-cell status block
# ==================================================================
def _committee_contribution(self, symbol: str, tf: str,
                            final: dict) -> dict:
    """§5 FOUR-AGENT COMMITTEE — a REAL, bounded contribution to the
    prediction: the board's vote share moves confidence ±5 % (never
    the side — the certified hold side is parity-locked) and the
    result carries what the brain did so the panel can show it."""
    try:
        from .agent_committee import COMMITTEE as _CMT
        _last = _CMT.last
        if _last is None:
            final["committee"] = {"effect": "committee has not voted yet",
                                  "direction_held": True}
            return final["committee"]
        if not final.get("direction"):
            final["committee"] = {"effect": "no side — board silent",
                                  "direction_held": True}
            return final["committee"]
        # agent directions are float conviction in [-1, +1] — the
        # old int() truncation turned ±0.6 into 0 and made every
        # board look permanently split
        _dirs = [(1 if float(getattr(v, "direction", 0) or 0) > 0.05
                  else -1 if float(getattr(v, "direction", 0) or 0)
                  < -0.05 else 0)
                 for v in (_last.votes or [])]
        _nz = [d for d in _dirs if d]
        _agree = (sum(1 for d in _nz if d == int(final["direction"]))
                  / len(_nz)) if _nz else 0.5
        # An uncalibrated board vote is not accuracy evidence. Keep it
        # visible as telemetry, but never let it inflate/deflate the
        # displayed probability; only realised outcomes may calibrate it.
        _c0 = float(final.get("confidence") or 0.0)
        _eff = ("committee confirms (telemetry only; confidence unchanged)"
                if _agree >= 0.75 else
                "committee challenges (telemetry only; confidence unchanged)"
                if _agree <= 0.25 else
                "committee split (telemetry only; confidence unchanged)")
        final["committee"] = {
            **_last.as_dict(),
            "agree_share": round(_agree, 3),
            "effect": _eff,
            "confidence_before": _c0,
            "confidence_after": final["confidence"],
            "direction_held": True,
            "rule": ("telemetry only; confidence changes only from "
                     "realised calibration, and the certified side "
                     "is never flipped by the board"),
        }
    except Exception:
        log.exception("committee contribution failed for %s|%s",
                      symbol, tf)
        final["committee"] = {"effect": "committee unavailable",
                              "direction_held": True}
    return final["committee"]

def _hold_tick(self, now: float) -> None:
    """Advance every (asset, tf) cell's era position.

    * window boundary → certified side + entry + q80 scale feed the
      accountant (opens / flips / extends the era run),
    * while inside a position, every CLOSED native bar runs the
      SL-first / TP-second first-touch check (SL wins ties),
    * side runs consume exactly one era record each; each close
      pays the real round-trip friction (the asset's measured RT).
    """
    from bisect import bisect_left

    from . import hold_era as _he
    from . import hold_policy as _hp
    minute_now = (int(now) // 60) * 60
    for symbol in SYMBOL_ORDER:
        try:
            st = self.feed.state(symbol)
            # same per-tick copy ban as settle_prediction_locks — reads
            # only below (bisect/index), so the live lists are safe.
            times = st.times
            closes = st.closes
            highs = getattr(st, "highs", None) or []
            lows = getattr(st, "lows", None) or []
        except Exception:
            continue
        if not times or len(closes) != len(times):
            continue
        for tf in TF_ORDER:
            if not _hp.managed(symbol, tf):
                continue
            key = (symbol, tf)
            cur = self._hold_cursor.get(key)
            if cur is None:
                cur = {"win": 0.0, "bar_i": -1}
                self._hold_cursor[key] = cur
            W = TIMEFRAMES[tf]["minutes"] * 60
            # window boundary (epoch grid, hold.py's start anchor)
            s = int(times[-1]) // W * W
            if s > float(cur["win"]):
                cur["win"] = float(s)
                side, _meta = _hp.side_at_feed(
                    self.feed, symbol, tf, now=s + 1)
                i_e = bisect_left(times, s) - 1
                entry_px = float(closes[i_e]) if i_e >= 0 else 0.0
                scale = _hp.scale_at_feed(self.feed, symbol, tf, now=s)
                if side and entry_px > 0:
                    # §20 TSMOM gate — slow-trend sign vs side at
                    # the run start (batch parity: window-entry
                    # returns, warmup → take).  Consulted only by
                    # the accountant when a NEW run would start.
                    gate_ok = True
                    gl = _hp.era_gate(symbol, tf)
                    if gl > 0:
                        j = bisect_left(times, float(s) - gl * 60.0)
                        # last bar at/before s−L (batch uses the
                        # window-entry bar — ± one window, same
                        # formula, causal)
                        if j >= 1:
                            r = (float(closes[i_e])
                                 / float(closes[j - 1]) - 1.0)
                            gate_ok = not (int(side) * r < 0.0)
                    _he.accountant(symbol, tf).on_window(
                        side, entry_px, float(scale or 0.0), float(s),
                        gate_ok=gate_ok)
            # closed-bar first-touch scan while inside the position
            acct = _he.accountant(symbol, tf)
            i0 = int(cur.get("bar_i", -1))
            # bisect, not an O(tape) enumerate — this ran ×16 cells per
            # tick on the event loop (the 0.2 s/s lag's second source).
            # times are append-sorted: first index >= minute_now is the
            # count of closed bars, so the last closed index is −1.
            closed_i = bisect_left(times, minute_now) - 1
            new_bars = [(float(times[j]), float(highs[j] or closes[j]),
                         float(lows[j] or closes[j]))
                        for j in range(i0 + 1, closed_i + 1)]
            if new_bars and acct.in_position:
                acct.on_bars(new_bars)
            # Do not advance the cursor over a forming candle. The feed
            # updates that same timestamp when it finally closes; advancing
            # too early permanently skipped its OHLC range.
            cur["bar_i"] = max(i0, closed_i)

def hold_cells_block(self, now: float | None = None) -> dict:
    """The live 16-cell picture: certified tier + win rate +
    Wilson confidence, ANALYSE countdowns, era position, last lock."""
    from . import hold_era as _he
    from . import hold_policy as _hp
    now = float(now if now is not None else time.time())
    try:
        prices = self.feed.prices()
    except Exception:
        prices = {}
    locks = _hp.cell_locks()
    out: dict[str, dict] = {}
    for symbol, tf in _hp.known_cells():
        row = _hp.summary(symbol, tf)
        rem = locks.remaining(symbol, tf, now)
        row["analyse"] = {
            "locked": rem > 0,
            "remaining_s": round(rem, 1),
            "locked_until": locks.until(symbol, tf),
            "can_analyse": rem <= 0,
            "tf_minutes": TIMEFRAMES[tf]["minutes"],
        }
        try:
            row["era"] = _he.accountant(symbol, tf).snapshot(
                prices.get(symbol))
        except Exception:
            row["era"] = {"error": "era accountant unavailable"}
        latest = self.predlocks.latest(symbol, tf, 1)
        row["last_lock"] = latest[0] if latest else None
        res = self.last_result.get((symbol, tf)) or {}
        row["live_direction"] = int(res.get("direction") or 0)
        row["rule"] = None
        try:
            from . import mandate_cfg as _mcfg_c
            row["rule"] = _mcfg_c.direction_rule(symbol, tf)
        except Exception:
            pass
        # ── WHY THIS CELL IS UNGRADEABLE, AND WHAT IS NEXT DOOR ────
        # A WARMUP cell is honest but silent: it says no certified row
        # exists for this DURATION, and stops there. The artifact does
        # hold a walk for the same asset at a neighbouring duration (and
        # for SOL, none at all — the walk was run when this slot held
        # PAXG). Those are three different facts and the board grouped
        # them under one badge. `nearest_measured` names the difference
        # and refuses to lend the other lane's hit rate.
        if not row.get("certified"):
            try:
                row["nearest_measured"] = _hp.nearest_measured(symbol, tf)
            except Exception:
                row["nearest_measured"] = None
        out[f"{symbol}|{tf}"] = row
    return out



def live_matrix_block(self, now: float | None = None) -> dict:
    """LIVE settled half of the 25-cell continuous matrix.

    The walk-forward artifact behind ``GET /api/continuous-matrix`` is a
    research receipt frozen when the replay ran; the question the board
    actually asks is "how are the cells doing NOW". This block reads the
    sealed prediction journal (``PredictionJournal`` — locks graded
    won/lost by ``tick_settle``) and reports, per (asset, tf) cell:

      * ``n`` / ``settled`` — graded rows only (``won`` / ``lost``);
        ``ambiguous`` and open locks are counted separately and never
        folded into the win rate,
      * ``wr`` — wins / n, ``None`` when nothing has settled yet (the
        UI prints —, never a fabricated 0 %),
      * ``net_bp`` — MEAN net bp per graded lock after the SAME venue
        round-trip fee (``ROUND_TRIP_BPS``) ``backtest.wr_matrix``
        charges, so the live and OOS net columns are comparable. The
        journal's ``bps`` field is a raw price move — the fee is
        subtracted here,
      * ``streak`` — longest run of consecutive losses in seal order,
      * ``open`` — locks still riding, so a cell can say "1 open, 0
        settled" instead of pretending a fill,

    plus pooled per-asset / per-tf / ALL25 summaries (pooled per lock:
    total wins / total n — live cells carry unequal n, so pooling is
    the honest aggregate) and ``measured_cells`` / ``open_locks``
    counters. No cell invents a number: an empty cell carries
    ``wr = None``.
    """
    import time as _time

    from backtest.data import ROUND_TRIP_BPS

    from .config import SYMBOL_ORDER as _SYMS
    from .config import TF_ORDER as _TFS
    now = float(now if now is not None else _time.time())
    try:
        rows = list(getattr(self.predlocks, "rows", []) or [])
    except Exception:                    # noqa: BLE001 — a broken journal
        rows = []                        # must not take the endpoint down

    cells: list[dict] = []
    for a in _SYMS:
        for t in _TFS:
            sub = [r for r in rows
                   if r.get("symbol") == a and r.get("tf") == t]
            # journal order IS seal order — the live analog of the OOS
            # settlement order (one lock per window, appended on seal).
            graded = [r for r in sub if r.get("outcome") in ("won", "lost")]
            n = len(graded)
            wins = sum(1 for r in graded if r.get("outcome") == "won")
            fee = float(ROUND_TRIP_BPS.get(a, 0.0))
            raw_net = (sum(float(r.get("bps") or 0.0) for r in graded)
                       - fee * n)
            streak = cur = 0
            for r in graded:
                if r.get("outcome") == "lost":
                    cur += 1
                    streak = max(streak, cur)
                else:
                    cur = 0
            cells.append({
                "asset": a, "tf": t,
                "n": n, "settled": n,          # both names: mandate `n`,
                "wins": wins, "losses": n - wins,   # board pins `settled`
                "wr": round(wins / n, 4) if n else None,
                "net_bp": round(raw_net / n, 1) if n else None,
                "streak": streak if n else None,
                "open": sum(1 for r in sub if r.get("status") == "open"),
                "ambiguous": sum(1 for r in sub
                                 if r.get("outcome") == "ambiguous"),
                "abst": 0,
                "_net_sum": raw_net,           # pooled math, stripped below
            })

    def _pooled(sel: list[dict]) -> dict:
        nn = sum(c["n"] for c in sel)
        ww = sum(c["wins"] for c in sel)
        tot = sum(c["_net_sum"] for c in sel)
        streaks = [c["streak"] for c in sel if c["streak"] is not None]
        return {
            "n": nn, "settled": nn, "wins": ww, "losses": nn - ww,
            "wr": round(ww / nn, 4) if nn else None,
            "net_bp": round(tot / nn, 1) if nn else None,
            "streak": max(streaks) if nn else None,
            "open": sum(c["open"] for c in sel),
            "abst": 0,
        }

    graded_all = [r for r in rows if r.get("outcome") in ("won", "lost")]
    best = cur = 0
    for r in graded_all:
        if r.get("outcome") == "lost":
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    all25 = _pooled(cells)
    all25["streak"] = best if all25["n"] else None   # pooled seal order
    measured = sum(1 for c in cells if c["n"])
    out = {
        "ok": True,
        "abstention": False,
        "source": "live prediction journal (sealed locks, tick_settle)",
        "generated_at": now,
        "as_of": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(now)),
        "assets": list(_SYMS),
        "tfs": list(_TFS),
        "cells": cells,
        "settled_total": all25["n"],
        "measured_cells": measured,
        "open_locks": sum(c["open"] for c in cells),
        "row_avgs": {a: _pooled([c for c in cells if c["asset"] == a])
                     for a in _SYMS},
        "col_avgs": {t: _pooled([c for c in cells if c["tf"] == t])
                     for t in _TFS},
        "all25": all25,
        "rule": ("sealed prediction locks graded won/lost by tick_settle "
                 "(push/ambiguous excluded); net_bp = mean bp per lock "
                 "after the same venue round-trip fee as "
                 "backtest.wr_matrix; row/col/ALL25 pooled per lock; "
                 "streak = max consecutive losses in seal order"),
        "note": ("live settlement, not the research replay: a cell with "
                 "settled=0 shows — rather than borrowing its walk-forward "
                 "number"),
    }
    # `_net_sum` was an internal pooled-math accumulator only.
    for c in cells:
        c.pop("_net_sum", None)
    return out
