"""PredictionEngine settlement, hindsight, explain & tick loop mixin."""
from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any

from .config import (
    SL_CONFIDENCE_PENALTY,
    SYMBOL_ORDER,
    TF_ORDER,
    TIMEFRAMES,
    TWO_TO_ONE_LANE,  # noqa: F401 (mirror-injected into engine_* satellites)
    WEIGHT_IDS,
)
from .silence import guard  # counted best-effort
from .silence import record as _silence_rec

# §2.10 non-directional components: never a direction vote (confidence /
# regime routing only). 97-101 are the brain/emotion/physics/news/hedge
# subsystem inputs to the CCI; 20 is DRHE the regime gauge.
NON_VOTING_IDS = frozenset({20, 97, 98, 99, 100, 101})
# NEW-mode target: signal-tilled multiple of the measured stop (tail
# units). Tuned on the 2y real-data mandate (backtest/mandate.py) —
# candidates {1.2, 1.6, 2.0}, selected on train, validated on holdout.
EMERGENCY_RELOCK_COOLDOWN_S = 900.0
EMERGENCY_RELOCK_MIN_MOVE_ATR = 3.0
#: WINDOW FREEZE (audit §1.3). A locked contract is immutable for the
#: duration of its window. The old gate (≥0.5 ATR, 60 s cooldown) fired
#: every 10–30 s — the UI's own ">1/HOUR = BUG (N=8)" banner was right.
#: Only a structural invalidation (>3 ATR away from the locked entry AND
#: at least 15 minutes since the lock) may re-anchor the contract.
RELOCK_MIN_MOVE_ATR = 3.0
RELOCK_MIN_AGE_S = 15 * 60.0
#: Lower bound on the advanced layer's confidence multiplier (soft_gate ×
#: RQA). Both are calibration factors with a documented band; multiplying
#: them unchecked produced a ×0.34 collapse on live tapes (gate 0.45 ×
#: RQA 0.75) AFTER the calibrated confidence had already cleared the floor —
#: every lane printed 0.009 against a 0.366 bar and nothing could issue.
#: 0.70 is deliberately wider than either factor's own lower bound would
#: produce on a normal tape, so the layer still damps a genuinely bad window
#: without being able to silence the board.
_ADV_CONF_FLOOR = 0.60


def np_var(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


AGENT_DEADLINE_S = 20.0        # agent budget is independent of lane expiry
from . import hedgefund, orderflow  # noqa: F401 (mirror-injected into engine_* satellites)
from . import levels as _levels
from .formulas._helpers import mean as _mean
from .formulas._helpers import std_pop as _std_pop
from .formulas.f01_f10 import abs_changes as _abs_changes  # noqa: F401 (mirror-injected)
from .historydb import HistoryDB, empty_record  # noqa: F401 (mirror-injected into engine_* satellites)

log = logging.getLogger("engine")

AlertEmitter = Callable[[dict[str, Any]], Awaitable[None]]

# Brain-3 dominant market state -> directional bias of the CCI component
STATE_DIRECTIONS = {
    "accumulation": 1,
    "markup": 1,
    "distribution": -1,
    "markdown": -1,
    "ranging": 0,
}


from .engine_geometry import (
    _committee_block as _committee_block,
)
from .engine_geometry import (
    _forward_pick as _forward_pick,
)
from .engine_geometry import (
    _lock_emotion_text as _lock_emotion_text,
)
from .engine_geometry import (
    _locks_path as _locks_path,
)
from .engine_geometry import (
    _metacog_block as _metacog_block,
)
from .engine_geometry import (
    _recheck_prediction as _recheck_prediction,
)
from .engine_geometry import (
    _reside_published_geometry as _reside_published_geometry,
)
from .engine_geometry import (
    _sync_block as _sync_block,
)
from .engine_geometry import (
    _trend_evidence as _trend_evidence,
)
from .engine_geometry import (
    _verdict_rule as _verdict_rule,
)
from .engine_geometry import (
    calib_should_record as calib_should_record,
)
from .engine_geometry import (
    public_verdict as public_verdict,
)
from .engine_geometry import (
    resolve_verdict as resolve_verdict,
)
from .engine_geometry import (
    run_pass as run_pass,
)
from .engine_shared import _calibration_delta as _calibration_delta


class EngineSettleMixin:
    _HINDSIGHT_CADENCE = {"tf1": 4 * 3600, "tf2": 4 * 3600,
                          "tf3": 24 * 3600, "tf4": 24 * 3600,
                          "tf5": 24 * 3600}   # 360-min horizon: daily, like 130/247
    HINDSIGHT_MIN_DECIDED = 8          # advice §8.3
    HINDSIGHT_INVERT_Z = -3.0          # invert only at z ≤ −3 …
    HINDSIGHT_INVERT_MIN_N = 16        # … with ≥ 16 decided windows
    PRED_AUDIT_TTL_S = 5.0
    BRANCH_TTL_S = 8.0

    @staticmethod
    def _grade_ring(ring: list[float]) -> dict | None:
        """Hits/misses/silent, bias, z of the signed edge — strict sign."""
        decided = [v for v in ring if v != 0]
        silent = len(ring) - len(decided)
        if not decided:
            return None
        hits = sum(1 for v in decided if v > 0)
        misses = len(decided) - hits
        n = len(decided)
        mean = sum(decided) / n
        var = sum((v - mean) ** 2 for v in decided) / max(1, n - 1)
        std = var ** 0.5
        z = (mean / (std / (n ** 0.5))) if std > 1e-9 else 0.0
        mult = max(0.25, min(1.5, 1.0 + 0.25 * z))
        inverted = z <= -3.0 and n >= 16
        if inverted:
            mult = -max(0.25, min(1.5, 1.0 + 0.25 * abs(z) * 0.5))
        return {"n": n, "hits": hits, "misses": misses, "silent": silent,
                "rate": round(hits / n, 3), "bias": round(mean, 4),
                "z": round(z, 3), "multiplier": round(mult, 3),
                "inverted": inverted}

    def hindsight(self) -> dict:
        """§8.3 re-grade of every formula AND system on the recent windows:
        hits/misses/silent, won rate, bias, z of the signed edge, multiplier
        clip(1 + 0.25·z, 0.25, 1.5); inversion only at z ≤ −3 with ≥ 16
        decided; MIN_DECIDED = 8 — below it the card says 'not enough
        windows', never a percentage (advice §0.5)."""
        per: dict[str, dict] = {}
        for symbol in SYMBOL_ORDER:
            for tf in TF_ORDER:
                for fid in list(WEIGHT_IDS) + ["agent", "brain", "micro"]:
                    if fid == "brain":
                        key_name = "facc_brain"
                    elif fid == "micro":
                        key_name = "facc_micro"
                    else:
                        key_name = (f"facc{fid}" if fid != "agent"
                                    else "facc_agent")
                    key = self.hist.tf_key(symbol, tf, key_name)
                    ring = list(self.hist.ring(key, 50))
                    label = (f"F{fid}"
                             if fid not in ("agent", "brain", "micro")
                             else fid)
                    g = self._grade_ring(ring)
                    decided_n = int(g.get("n") or 0) if g else 0
                    if decided_n < self.HINDSIGHT_MIN_DECIDED:
                        entry = {"label": label, "n": decided_n,
                                 "enough": False,
                                 "note": "not enough windows with decided outcomes to say "
                                         f"(need {self.HINDSIGHT_MIN_DECIDED})"}
                    else:
                        entry = {"label": label, "enough": True, **g}
                        entry["changes_note"] = (
                            f"damped {label} ×{g['multiplier']}: "
                            f"{g['hits']}/{g['n']}"
                            + (" · INVERTED" if g["inverted"] else ""))
                    entry["tf"] = tf          # F97/F98/brain repeat across TFs
                    k = f"{symbol}|{tf}|{label}"
                    prev = per.get(k)
                    if prev is None or entry.get("n", 0) >= prev.get("n", 0):
                        per[k] = entry
        top = sorted((e for e in per.values() if e.get("enough")),
                     key=lambda d: d["multiplier"])[:6]
        return {
            "per": per,
            "most_damped": top,
            "min_decided": self.HINDSIGHT_MIN_DECIDED,
            "cadence": {k: f"{v // 3600}h" for k, v in self._HINDSIGHT_CADENCE.items()},
            "last_review": {f"{s}|{t}": v
                            for (s, t), v in self._hindsight_last.items()},
            "changes": self.hindsight_changes[-8:],
            "rule": ("mult = clip(1 + 0.25·z, 0.25, 1.5) on the strict-sign "
                     "edge; invert only at z ≤ −3 with ≥16 decided; "
                     "MIN_DECIDED = 8; changes apply at the next boundary"),
        }

    def _maybe_review_hindsight(self, symbol: str, tf: str, now: float) -> None:
        """Called at every window boundary: re-grade if the cadence is due,
        publish the multiplier changes, apply at THIS boundary (advice §8.3:
        changes apply at the next boundary and the card prints them)."""
        period = self._HINDSIGHT_CADENCE.get(tf, 24 * 3600)
        ckey = (symbol, tf)
        last = self._hindsight_last.get(ckey, 0.0)
        snap = self.hindsight()                 # cheap: reads rings only
        enough_n = sum(1 for e in snap["per"].values() if e.get("enough"))
        reviewed_n = self._hindsight_reviewed_n.get(ckey, 0)
        # due by cadence, OR enough newly-decided entries that waiting out
        # the cadence would leave the card stale (cold-start refill)
        if last and now - last < period and enough_n <= reviewed_n + 4:
            return
        self._hindsight_last[ckey] = now
        self._hindsight_reviewed_n[ckey] = enough_n
        for key, entry in snap["per"].items():
            if not entry.get("enough"):
                continue
            sym, t, label = key.rsplit("|", 2)
            if label in ("agent", "micro"):
                continue                     # watch-only: no weight slot
            if label == "brain":
                # brain.md §6: the brain's own hindsight multiplier
                old_b = self._fw_hindsight.get((sym, t), 1.0)
                self._fw_hindsight[(sym, t)] = float(entry["multiplier"])
                # §7 rollback: if the brain got WORSE, revert its last
                # dopamine change (the vote's sign is never hand-edited)
                if (entry.get("z", 0.0) <= -1.0
                        and float(entry["multiplier"]) < old_b
                        and self.brains.fw.state == "ready"):
                    if self.brains.fw.rollback():
                        self.hindsight_changes.append({
                            "at": now, "symbol": sym, "tf": t,
                            "formula": "brain",
                            "from": round(old_b, 3),
                            "to": round(float(entry["multiplier"]), 3),
                            "reason": "RPE rollback (brain worse than "
                                      "before its last change)",
                        })
                continue
            try:
                fid = int(label[1:])
            except (ValueError, TypeError):
                continue
            old_m = self.hindsight_mult.get((sym, t, fid), 1.0)
            new_m = float(entry["multiplier"])
            if abs(old_m - new_m) > 1e-6:
                self.hindsight_changes.append({
                    "at": now, "symbol": sym, "tf": t, "formula": label,
                    "from": round(old_m, 3), "to": round(new_m, 3),
                    "reason": entry.get("changes_note", ""),
                })
            self.hindsight_mult[(sym, t, fid)] = new_m
        self.hindsight_changes = self.hindsight_changes[-40:]

    def _hindsight_factor(self, symbol: str, tf: str, fid: int) -> float:
        return self.hindsight_mult.get((symbol, tf, fid), 1.0)

    async def _apply_groq_synthesis(self, symbol: str,
                                   res_pack: dict[str, dict]) -> None:
        """Regime classification + bounded weight adjustments via Groq.

        Runs ONLY when a GROQ_API_KEY is configured, and only when the
        double-check came back mixed OR every 3rd GRC — keeps well under
        the free-tier 30 RPM cap. Pre-aggregates the formula summary
        (compact JSON) instead of shipping raw series.
        """
        return  # app/agents.py removed in Step 3 cleanup
        mixed = any((res_pack.get(tf) or {}).get("double_check", {})
                    .get("label") == "mixed" for tf in TF_ORDER)
        self._groq_n = getattr(self, "_groq_n", 0) + 1
        if not mixed and self._groq_n % 3 != 0:
            return
        syn = {}
        for tf in TF_ORDER:
            res = res_pack.get(tf)
            if res is None:
                continue
            res["synthesis"] = syn
            disp = self.display_systems.get((symbol, tf))
            if disp is not None:
                disp["synthesis"] = syn
            # bounded application: only high-conviction committee calls
            if (syn.get("ok") and syn.get("confidence_score", 0) >= 0.6
                    and syn.get("weight_adjustments")):
                w = self.cci.get_weights(symbol, tf)
                for k, mult in syn["weight_adjustments"].items():
                    try:
                        fid = int(k)
                    except (TypeError, ValueError):
                        continue
                    if fid in w:
                        w[fid] = max(1e-3, min(0.5, w[fid] * float(mult)))

    def _think_and_record(self, symbol: str, tf: str, final: dict,
                          payload: dict | None = None) -> None:
        """Store the trace and its signature against the call it produced."""
        try:
            payload = payload or self.cognitive(symbol, tf)
        except Exception:
            log.exception("cognition failed for %s|%s", symbol, tf)
            return
        key = f"{symbol}|{tf}"
        lock = final.get("prediction_lock") or {}
        # one thought per sealed prediction: re-analysing inside the same
        # locked window must not create an ungradeable duplicate trace
        if lock.get("locked") and lock.get("already"):
            # same full summary the unique path builds (the result box and
            # the tests read every field) — only the LEDGER write is skipped
            final["thinking"] = {
                "signature": payload.get("signature"),
                "n_steps": payload.get("n_steps"),
                "abstain": payload.get("abstain"),
                "trust": (payload.get("competence") or {}).get("trust"),
                "routes_agree": (payload.get("deliberation") or {})
                .get("routes_agree"),
                "consistency": payload.get("consistency"),
                "counterfactual": payload.get("counterfactual"),
                "failing_assumptions": [a["claim"] for a in
                                        payload.get("assumptions") or []
                                        if a.get("holds") is False],
                "duplicate_window": True,
                "note": "a lock already exists for this window; its original "
                        "thought trace is the one that gets graded",
            }
            return
        rec = {"ts": time.time(),
               "symbol": symbol, "tf": tf,
               "lock_id": (lock.get("id") if lock.get("locked") else None),
               "signature": payload.get("signature"),
               "confidence": float(final.get("confidence")
                                   or payload.get("steps", [{}])[0]
                                   .get("data", {}).get("confidence") or 0.0),
               "signal": final.get("signal"),
               "direction": int(final.get("direction") or 0),
               "abstain": bool((payload.get("abstain") or {}).get("abstain")),
               "consistency": bool((payload.get("consistency") or {}).get("ok")),
               "split": bool((payload.get("deliberation") or {}).get("split")),
               "outcome": None}
        self._thoughts.setdefault(key, []).append(rec)
        self._thoughts[key] = self._thoughts[key][-self.THOUGHT_KEEP:]
        self._save_thoughts()
        final["thinking"] = {
            "signature": payload.get("signature"),
            "n_steps": payload.get("n_steps"),
            "abstain": payload.get("abstain"),
            "trust": (payload.get("competence") or {}).get("trust"),
            "routes_agree": (payload.get("deliberation") or {}).get("routes_agree"),
            "consistency": payload.get("consistency"),
            "counterfactual": payload.get("counterfactual"),
            "failing_assumptions": [a["claim"] for a in
                                    payload.get("assumptions") or []
                                    if a.get("holds") is False],
        }

    def _grade_last_thought(self, symbol: str, tf: str, won: bool) -> None:
        """A settled window grades the thought that produced it.

        This is the feedback loop: without it the app could output a
        considered-looking trace for ever and never once learn whether its own
        reasoning was any good.
        """
        key = f"{symbol}|{tf}"
        items = self._thoughts.get(key) or []
        for rec in reversed(items):
            if rec.get("outcome") is None:
                # a trace bound to a sealed lock is graded by THAT lock's
                # settlement (exact id), never by whichever window boundary
                # happens to pass first
                if rec.get("lock_id"):
                    return
                # An ABSTAINED trace has no hit/miss to earn: grading it as a
                # win or a loss taught the competence estimate nothing and
                # inflated the sample with calls the app refused to make.
                rec["outcome"] = ("abstain" if rec.get("abstain")
                                  else ("win" if won else "loss"))
                rec["graded_at"] = time.time()
                self._save_thoughts()
                return

    def _grade_thought_by_lock(self, lock: dict) -> None:
        """Grade the trace that produced this exact lock (by lock id).

        Matching on the lock id is what keeps metacognition honest: the
        thought record can never be graded against a different window's
        outcome just because it happened to be the latest ungraded row.
        """
        lid = lock.get("id")
        if not lid:
            return
        for items in (self._thoughts or {}).values():
            for rec in reversed(items):
                if rec.get("lock_id") == lid and rec.get("outcome") is None:
                    outcome = str(lock.get("outcome") or "")
                    if rec.get("abstain"):
                        rec["outcome"] = "abstain"
                    elif outcome in ("won", "lost"):
                        rec["outcome"] = "win" if outcome == "won" else "loss"
                    else:
                        return          # push/ambiguous: nothing to grade
                    rec["graded_at"] = time.time()
                    rec["settled_bps"] = lock.get("bps")
                    self._save_thoughts()
                    return

    def _prediction_audit_cached(self) -> dict:
        """The journal's self-audit, rebuilt at most every few seconds.

        Never raises: a failed self-check reports its own failure, because
        a checker that can silently die is the very defect being fixed.
        """
        now = time.time()
        hit = getattr(self, "_pred_audit_cache", None)
        if hit and (now - hit[0]) < self.PRED_AUDIT_TTL_S:
            return hit[1]
        try:
            rep = self.predlocks.audit()
            rep["stamp"] = round(now, 3)
        except Exception as exc:
            rep = {"ok": False, "checked": 0, "issues": [],
                   "error": f"{type(exc).__name__}: {exc}",
                   "rule": ("the self-audit itself failed — that is itself "
                            "an error worth showing"),
                   "stamp": round(now, 3)}
        self._pred_audit_cache = (now, rep)
        return rep

    def _explain_lock_overlay(self, symbol: str, tf: str) -> dict:
        """Levels for the WHY panels: match the active cycle lock first so
        explain views and report card share ONE LockSnapshot (audit A1);
        fall back to newest manual predlock row, else periodic preview."""
        cyc = self.cycles.get((symbol, tf))
        if cyc is not None:
            c_en = float(getattr(cyc, "entry", 0.0) or 0.0)
            c_tp = float(getattr(cyc, "tp", 0.0) or 0.0) or None
            c_sl = float(getattr(cyc, "sl", 0.0) or 0.0) or None
            c_dir = int(getattr(cyc, "direction", 0) or 0)
            if c_en > 0 and c_tp and c_sl and c_dir in (-1, 1):
                c_lbl = "BUY" if c_dir > 0 else "SELL"
                return {
                    "source": "active cycle lock",
                    "lock_id": getattr(cyc, "lock_id", None) or getattr(cyc, "id", None),
                    "lock_status": "open",
                    "direction": c_dir, "direction_label": c_lbl,
                    "signal": c_lbl, "entry": c_en,
                    "tp": c_tp, "sl": c_sl,
                    "tps": [{"k": 1, "minutes": int(TIMEFRAMES[tf]["targets"][-1]),
                             "level": c_tp}],
                }
        rows = [r for r in self.predlocks.rows
                if r.get("symbol") == symbol and r.get("tf") == tf]
        if not rows:
            return {"source": "periodic preview — no lock"}
        lock = max(rows, key=lambda r: float(r.get("created_at") or 0.0))
        direction = int(lock.get("direction") or 0)
        entry = float(lock.get("entry") or 0.0)
        tp = float(lock.get("tp") or 0.0) or None
        sl = float(lock.get("sl") or 0.0) or None
        label = ("BUY" if direction > 0 else "SELL" if direction < 0
                 else "FLAT")
        return {
            "source": "analyse lock",
            "lock_id": lock.get("id"),
            "lock_status": str(lock.get("status") or ""),
            "direction": direction, "direction_label": label,
            "signal": label, "entry": entry or None,
            "tp": tp, "sl": sl,
            "tps": ([{"k": 1, "minutes": int(lock.get("minutes") or 0),
                      "level": tp}] if tp else []),
        }

    def explain_ctx(self, view: str, symbol: str, tf: str) -> dict:
        """Everything the tab explainer needs, built from live state.
        No computation of its own — it only READS the engine."""
        view_name = (view or "dashboard").lower()
        live_res = self.last_result.get((symbol, tf)) or {}
        disp = self.display_systems.get((symbol, tf)) or {}
        # Tab cards render ``display_systems`` — the coherent, timestamped
        # result of one completed cell pass.  A later preview may refresh
        # ``last_result`` without republishing that display block; mixing the
        # two made the WHY panel say SELL / CCI 0.0046 beside a FORMULAS card
        # that said BULL / CCI 0.0389.  Read the same published pass as each
        # subsystem tab.  Dashboard keeps its own latest-result semantics.
        tab_views = {"formulas", "emotion", "physics", "news",
                     "hedge", "hedgefund"}
        res = disp if view_name in tab_views and disp else live_res
        cyc = self.cycles.get((symbol, tf))
        price = self.feed.prices().get(symbol, 0.0)
        atr = float(res.get("atr") or 0.0)
        bd = res.get("breakdown") or {}
        # a preview/periodic result can carry no component list; the
        # display copy for the SAME window does. Read it (never invent one)
        # so the WHY panel's TOP CONTRIBUTORS is not "none this window"
        # while the Formula Lab lists 47 components for the same window.
        if not (bd.get("components") or []):
            _dbd = disp.get("breakdown") or {}
            if _dbd.get("components"):
                bd = _dbd
        # Phase-2: ONE tuple per call — entry/tp/sl come from the ACTIVE
        # analysis result, never from the cycle (an older call whose SL
        # sat on the wrong side of today's direction: "SL 284272.32 on
        # side long" printed under a BUY with a claimed ratio 2.0).
        entry = float(res.get("entry") or 0.0) or price
        ctx: dict = {
            "phase": "live" if self.phase == "live" else self.phase,
            "price": price, "entry": entry, "atr": atr,
            "direction": int(res.get("direction") or 0),
            "direction_label": ("BUY" if (res.get("direction") or 0) > 0
                                else "SELL" if (res.get("direction") or 0) < 0
                                else "FLAT"),
            "signal": ("BUY" if (res.get("direction") or 0) > 0
                       else "SELL" if (res.get("direction") or 0) < 0
                       else "FLAT"),
            "confidence": res.get("confidence"),
            "issued": bool(res.get("issued")),
            "reason": res.get("reason") or "",
            "cci_raw": res.get("cci_raw"),
            "cci_adjusted": res.get("cci_adjusted"),
            "votes": bd.get("votes") or {},
            "penalty_capped": bd.get("penalty_capped"),
            "penalty": bd.get("penalty"),
            "top": (bd.get("components") or [])[:6],
            # the ACTIVE call's own canonical pair; the claimed cyc
            # ratio is gone — the explainer prints the ACTUAL ratio
            "tp": (float(res.get("tp") or 0.0) or None),
            "sl": (float(res.get("sl") or 0.0) or None),
        }
        # the call's own ladder first; project only when there is none
        # (preview), and then project BOTH tp and sl from the same side
        # so the pair can never disagree with itself.
        tps = [dict(t) for t in (res.get("tps") or [])]
        direction = ctx["direction"] or (
            int(getattr(cyc, "direction", 0) or 0) if cyc is not None else 0)
        conf = abs(float(ctx["confidence"] or 0.0))
        minutes = TIMEFRAMES[tf]["targets"]
        if not tps and price and atr:
            for k, mins in enumerate(minutes, start=1):
                tps.append({
                    "k": k, "minutes": mins,
                    "level": round(self._project_level(
                        price, direction or 1, conf, atr, mins), 6)})
        ctx["tps"] = tps
        if not ctx.get("sl") and price and direction:
            ctx["sl"] = round(price - direction * atr, 6)
        # The WHY panels must show the SAME levels the user sees as the
        # active ANALYSE lock (user 2026-12: lock SELL vs panel BUY).  The
        # open lock for (asset, tf) wins; the periodic card is a preview
        # and is labelled as one when no lock exists.
        ctx.update(self._explain_lock_overlay(symbol, tf))
        view = view_name
        if view == "formulas":
            ctx["zero_reasons"] = (res.get("formula_zero_reasons")
                                   or disp.get("formula_zero_reasons") or {})
        elif view == "emotion":
            em = disp.get("emotion") or {}
            ctx.update(cerc=em.get("cerc"), aggregate=em.get("aggregate"),
                       zero_reasons=em.get("zero_reasons") or {},
                       flow=(em.get("narrative") or {}).get("headline")
                       if isinstance(em.get("narrative"), dict)
                       else (em.get("narrative") or ""))
        elif view == "physics":
            ph = disp.get("physics") or {}
            ctx.update(ufp=ph.get("ufp"), wfcp=ph.get("wfcp"),
                       drpt=ph.get("drpt"), gspi=ph.get("gspi"),
                       mechanisms=ph.get("mechanisms") or [])
        elif view == "news":
            nw = disp.get("news") or {}
            ctx.update(value=nw.get("value"), polarity=nw.get("polarity"),
                       count=nw.get("count"), coverage=nw.get("coverage"),
                       impacts=nw.get("impacts") or {})
        elif view in ("hedge", "hedgefund"):
            hf = disp.get("hedge") or {}
            ctx.update(hedge=hf)
        return ctx

    def calibration_factor(self) -> float | None:
        """Realised/stated hit-rate ratio from the calibration rings.

        Guards: needs n≥40 settled pairs (same floor as the panel) and a
        mean stated confidence ≥0.15 (below that the ratio is noise);
        clipped to [0.6, 1.4] so a bad sample can never wreck confidence.
        """
        try:
            ps: list[float] = []
            hs: list[float] = []
            for symbol in SYMBOL_ORDER:
                for tf in TF_ORDER:
                    pp = list(self.hist.ring(
                        self.hist.tf_key(symbol, tf, "calib_p"), 400))
                    hh = list(self.hist.ring(
                        self.hist.tf_key(symbol, tf, "calib_h"), 400))
                    n = min(len(pp), len(hh))
                    ps.extend(float(x) for x in pp[:n])
                    hs.extend(float(x) for x in hh[:n])
            if len(ps) < 40:
                return None
            stated = sum(ps) / len(ps)
            if stated < 0.15:
                return None
            realised = sum(hs) / len(hs)
            return round(max(0.6, min(1.4, realised / max(stated, 1e-9))), 3)
        except Exception:
            return None

    def branch_stats_cached(self, symbol: str, tf: str, d: dict,
                            price: float, now: float) -> dict | None:
        """branch_stats() memoised for a few seconds.

        The bar-by-bar first-touch replay is exact but expensive (tens of
        millions of comparisons per snapshot across 16 windows). Its inputs
        only change when a cycle rolls, a barrier moves or a new 1-minute
        bar closes, so cache on that signature with a short TTL and a price
        drift guard; the numbers themselves are untouched.
        """
        try:
            st = self.feed.state(symbol)
            sig = (d.get("cycle_start"), d.get("cycle_id"),
                   int(d.get("direction") or 0), d.get("tp"), d.get("sl"),
                   len(st.times))
        except Exception:
            return self.branch_stats(d, price, now, tf)
        key = (symbol, tf)
        # per-window jitter: without it all 16 windows recompute in the same
        # snapshot (a 1.9 s spike); spread over the TTL the board stays < 0.4 s
        ttl = self.BRANCH_TTL_S + (abs(hash(key)) % 7) * 0.9
        hit = self._branch_cache.get(key)
        if hit is not None:
            at, sig0, price0, out = hit
            if (sig0 == sig and now - at < ttl
                    and price0 > 0 and abs(price / price0 - 1.0) < 0.0025):
                return out
        out = self.branch_stats(d, price, now, tf)
        self._branch_cache[key] = (now, sig, price, out)
        if len(self._branch_cache) > 64:
            self._branch_cache.clear()
        if out is not None:
            self._branch_cache[key] = (now, sig, price, out)
        return out

    def branch_stats(self, d: dict, price: float, now: float,
                     tf: str) -> dict | None:
        from .engine_snapshot import branch_stats as _branch_stats
        return _branch_stats(self, d, price, now, tf)

    @staticmethod
    def _apply_resolved(out: dict, resolved: dict | None) -> dict:
        """Fold an already-observed barrier into the branch payload.

        The probabilities become the realised first-touch (1/0), the
        distribution stays visible for the remaining time, and the
        payload says in words that this window is decided.
        """
        if not resolved:
            return out
        out = dict(out)
        out["resolved"] = resolved
        out["method"] = "measured first-touch — barrier already observed"
        if resolved.get("tp_first"):
            out["p_target"] = 1.0
            out["p_stop"] = 0.0
            out["p_between"] = 0.0
            out["p_target_touch"] = 1.0
        elif resolved.get("sl_first"):
            out["p_target"] = 0.0
            out["p_stop"] = 1.0
            out["p_between"] = 0.0
            out["p_target_touch"] = 0.0
        out["note"] = (
            f"{resolved.get('barrier')} — this window is decided; the bands "
            "show where price can still travel before it closes")
        return out

    def brain_fusion_weight(self, symbol: str, tf: str) -> float:
        """brain.md §6: 0.25 start, hindsight moves it, 0 when the
        connectome is absent (absence contributes exactly nothing)."""
        if self.brains.fw.state != "ready":
            return 0.0
        mult = self._fw_hindsight.get((symbol, tf), 1.0)
        mult = max(0.25, min(1.5, float(mult)))
        return round(0.25 * mult, 6)

    def _rl_window_state(self, symbol: str, tf: str) -> tuple[str, str]:
        """Measured (Q-table state, bandit context) for this window from
        the tape itself: recent-vs-baseline vol and drift in sigma
        units. Thin tape -> the neutral state/context, never a guess."""
        from .rlsys import context_key, window_state
        try:
            closes = list(self.feed.state(symbol).closes or [])
        except Exception:
            closes = []
        if len(closes) < 30:
            state = "midvol-chop"
            return state, context_key(symbol, tf, state.split("-")[0])
        rets = [(closes[i] - closes[i - 1]) / closes[i - 1]
                for i in range(1, len(closes)) if closes[i - 1]]
        recent = rets[-20:]
        sig_r = _std_pop(recent) if recent else 0.0
        sig_b = _std_pop(rets) if rets else 0.0
        ratio = (sig_r / sig_b) if sig_b > 0 else 1.0
        drift = abs(sum(recent)) / (sig_r * (len(recent) ** 0.5)) \
            if sig_r > 0 else 0.0
        state = window_state(ratio, drift)
        return state, context_key(symbol, tf, state.split("-")[0])

    def _measured_winrate(self, symbol: str, tf: str,
                          conf: float) -> tuple[float | None, int]:
        """Measured strict-sign hit-rate of settled windows whose
        locked confidence sat in this call's bucket (±0.1). Returns
        (rate, n); (None, n) until n >= 10 — never invented."""
        try:
            ps = list(self.hist.ring(
                self.hist.tf_key(symbol, tf, "calib_p"), 400))
            hs = list(self.hist.ring(
                self.hist.tf_key(symbol, tf, "calib_h"), 400))
            pairs = [(p, h) for p, h in zip(ps, hs)
                     if abs(p - conf) <= 0.1]
            if len(pairs) < 10:
                return None, len(pairs)
            return round(sum(h for _, h in pairs) / len(pairs), 4), len(pairs)
        except Exception:
            return None, 0

    def _settle_and_lock(self, symbol: str, tf: str, now: float,
                         res: dict) -> None:
        """Settle the previous window in the ledger, then freeze the new
        signal. Mid-window refashes (same grid window) keep the lock.

        docs11 §4.9 halt = 'no NEW locks for30 s after an emergency
        re-lock' — it must NEVER block settling: a boundary landing
        inside the halt used to return before the ledger was written and
        that window was lost forever (the all-zero settlement history)."""
        prev = self.locks.get((symbol, tf))
        # TREND GATE bookkeeping: one sampled decision close per settled
        # window, recorded BEFORE the next window is priced, so the gate's
        # "trend" is the engine's own decision series (what the interaction
        # was measured on) and never a reading it has not yet seen.
        try:
            from . import trend_gate as _tg
            if prev is not None and float(prev.get("price") or 0.0) > 0:
                _tg.observe(symbol, tf, float(prev["price"]))
        except Exception:
            log.exception("trend-gate observe failed for %s|%s", symbol, tf)
        # Prediction, contract, probability audit and settlement all share
        # the same lock-anchored [start, end) interval (W from issuance).
        start = float(now)
        end = start + TIMEFRAMES[tf]["minutes"] * 60.0
        if prev is not None:
            _pending = prev.get("pending_settlement")
            if not isinstance(_pending, dict):
                try:
                    _prev_end = float(prev.get("window_end") or 0.0)
                except (TypeError, ValueError, OverflowError):
                    _prev_end = 0.0
                if _prev_end <= 0.0:
                    try:
                        _prev_start = float(prev.get("window_start") or 0.0)
                    except (TypeError, ValueError, OverflowError):
                        _prev_start = 0.0
                    if _prev_start > 0.0:
                        _prev_end = _prev_start + TIMEFRAMES[tf]["minutes"] * 60.0
                    else:
                        _locked = float(prev.get("locked_at") or now)
                        _prev_end = self._grid_window(tf, _locked)[1]
                if now < _prev_end:
                    return                  # lock holds for its full W horizon
            if isinstance(_pending, dict):
                # Freeze the first boundary's result across disk errors/restarts;
                # retries must not settle the same window at a later quote.
                try:
                    _side = int(_pending.get("side") or 0)
                except (TypeError, ValueError, OverflowError):
                    _side = 0
                _entry = float(_pending.get("entry") or 0.0)
                price = float(_pending.get("settle_price") or 0.0)
                _window_end = _pending.get("window_end")
                _touch = _pending.get("first_touch", "unavailable")
                _barriers = bool(_pending.get("barriers_available"))
                _ambiguous = bool(_pending.get("ambiguous"))
                _record_id = str(_pending.get("record_id") or "")
            else:
                price = self.feed.prices().get(symbol, 0.0)
                # First-touch grading is distinct from directional window
                # grading. Only a validated frozen level contract may establish
                # barriers; absent/invalid barriers are never called "neither".
                _touch, _barriers, _ambiguous = "unavailable", False, False
                _pc = self.cycles.get((symbol, tf))
                try:
                    _side = int(prev.get("side") or 0)
                except (TypeError, ValueError, OverflowError):
                    _side = 0
                if _pc is not None and _side in (-1, 1):
                    _contract = _pc.level_contract or {}
                    _barriers = _levels.contract_valid(
                        _contract, symbol=symbol, timeframe=tf,
                        cycle=_pc.cycle_id, side=_side,
                        revision=_pc.level_revision, lock_id=_pc.lock_id)
                    if _barriers:
                        _locked_at = float(prev.get("locked_at") or
                                           prev.get("computed_at") or 0.0)
                        _events = sorted(
                            (event for event in _pc.events
                             if event.get("type") in
                             ("target_hit", "tp_hit", "sl_crossed")
                             and float(event.get("ts") or 0.0) >= _locked_at),
                            key=lambda event: float(event.get("ts") or 0.0))
                        _first = _events[0] if _events else None
                        _touch = ("target" if _first and _first.get("type") in
                                  ("target_hit", "tp_hit") else
                                  "stop" if _first else "neither")
                        if _first:
                            _first_ts = float(_first.get("ts") or 0.0)
                            _same_time_types = {
                                event.get("type") for event in _events
                                if float(event.get("ts") or 0.0) == _first_ts
                            }
                            if ("sl_crossed" in _same_time_types and
                                    _same_time_types & {"target_hit", "tp_hit"}):
                                _touch, _ambiguous = "ambiguous", True
                _entry = float(prev.get("price") or 0.0)
                _window_end = prev.get("window_end")
                try:
                    _window_start = float(prev.get("window_start") or 0.0)
                    if not math.isfinite(_window_start) or _window_start <= 0:
                        _window_start = float(prev.get("locked_at") or now)
                except (TypeError, ValueError, OverflowError):
                    _window_start = float(prev.get("locked_at") or now)
                _record_id = str(prev.get("settlement_id") or
                                 f"live-v1:{symbol}:{tf}:"
                                 f"{int(_window_start * 1000)}")
                _pending = {
                    "record_id": _record_id, "entry": _entry,
                    "settle_price": price, "side": _side,
                    "window_end": _window_end, "first_touch": _touch,
                    "barriers_available": _barriers,
                    "ambiguous": _ambiguous,
                }
            _row = self.ledger.settle(
                symbol, tf, _entry, price, _side, window_end=_window_end,
                record_id=_record_id, first_touch=_touch,
                barriers_available=_barriers, ambiguous=_ambiguous)
            if not _row.get("_persisted", True):
                prev["pending_settlement"] = _pending
                self.locks[(symbol, tf)] = prev
                self._save_locks()
                return
            if _row.get("_duplicate"):
                # A crash may happen after the ledger fsync but before the
                # lock file is cleared. Continue from the committed row.
                _entry = float(_row.get("entry") or _entry)
                price = float(_row.get("settle") or price)
                _side = int(_row.get("side") or _side)
                _touch = _row.get("first_touch") or _touch
                _barriers = bool(_row.get("barriers_available", _barriers))
                _ambiguous = bool(_row.get("ambiguous", _ambiguous))
            prev.pop("pending_settlement", None)
            # feed the isotonic calibrator a (confidence, outcome) sample —
            # only settled, non-seeded rows, never the live window.
            # PART 3 routing: abstention=true keeps the shipped ON
            # stores (calib + tier_calib); abstention=false learns into
            # continuous_calib only (own store, tier-shaped rows too).
            try:
                if (not _row.get("seeded")) and _row.get("result") in ("win", "loss"):
                    _on = True
                    try:
                        _on = bool(self._tier_ctx(symbol, tf)[0])
                    except Exception:
                        _on = True
                    _ms = getattr(self, "_mode_seen", None)
                    if _ms is not None:
                        _ms["on" if _on else "off"] = True
                    _won = _row.get("result") == "win"
                    if _on:
                        self.calib.observe(symbol, tf, _row.get("conf"), _won)
                    else:
                        self.continuous_calib.observe(
                            symbol, tf, _row.get("conf"), _won)
                    # WR-tier lane: same settled row, observed against
                    # the geometry the passed gate actually ran at
                    try:
                        from .rr_geometry import regime_family as _rf
                        _fam = _rf(self.feed.state(symbol).closes[-60:])
                        _rr = self._tier_rr.get((symbol, tf), 2.0)
                        if _on:
                            self.tier_calib.observe(
                                symbol, tf, _rr, _row.get("conf"), _won,
                                fam=_fam,
                                s=(getattr(self, "_tier_s", None)
                                   or {}).get((symbol, tf)))
                        else:
                            self.continuous_calib.observe_tier(
                                symbol, tf, _rr, _row.get("conf"), _won)
                    except Exception as _sexc:
                        _silence_rec("engine:6191", _sexc)
                    _clk = getattr(self, "_calib_saved_at", 0.0)
                    if time.time() - _clk > 120:
                        self._calib_saved_at = time.time()
                        (self.calib if _on else self.continuous_calib).save()
            except Exception as _sexc:
                _silence_rec("engine:6197", _sexc)
            # LIVE NN + BRAIN MUTATION (Parts 3/4): window-lock settles
            # fan out exactly like prediction locks — every settled
            # trade teaches the online network and the mutator.
            if _row.get("result") in ("win", "loss"):
                try:
                    # p_hat + the sealed 24-dim feature stash: a window
                    # lock settles with the same evidence a prediction
                    # lock does, so rolling WR / loss EMA / attributions
                    # populate here too (they used to stay empty).
                    _wconf = float(_row.get("conf") or 0.0)
                    self.note_settlement(
                        symbol=symbol, tf=tf,
                        won=(_row.get("result") == "win"),
                        confidence=_wconf,
                        p_hat=(_wconf or None),
                        source="window_lock", record_id=_record_id,
                        features=(getattr(self, "_nn_stash", None)
                                  or {}).pop((symbol, tf), None))
                except Exception:
                    log.exception("window-lock settlement fan-out failed")
            # adaptive conformal state: learn this window's realised
            # |return| so the next band is honest (Gibbs-Candes ACI)
            try:
                _entry = float(prev.get("price") or 0.0)
                if _entry > 0 and price > 0:
                    from .advanced import conformal_update
                    _cf_all = getattr(self, "_conformal", None)
                    if _cf_all is None:
                        _cf_all = self._conformal = {}
                    _cf_all[(symbol, tf)] = conformal_update(
                        _cf_all.get((symbol, tf), {}),
                        abs(price / _entry - 1.0))
                    self.hist.ring(self.hist.tf_key(
                        symbol, tf, "conf_q"), 400).append(
                        float(_cf_all[(symbol, tf)]["q"]))
            except Exception as _sexc:
                _silence_rec("engine:6234", _sexc)
            # close the trading book for this asset if a position was
            # opened under the optional execution module.
            #
            # If the account is armed and has keys, the position is
            # flattened AT THE EXCHANGE first (reduce-only market + cancel
            # of the TP/SL brackets). Before this, settlement popped the
            # local book while the position stayed open on Binance with
            # orphaned brackets — the app said "closed", the exchange said
            # "open", and the one-position-per-symbol gate meant the app
            # could never manage it again. When the account is not live
            # there is nothing at the exchange to flatten, so the local
            # book is booked exactly as before.
            try:
                _cfg = getattr(self.trader, "cfg", {}) or {}
                _live = bool(_cfg.get("enabled") and _cfg.get("api_key")
                             and _cfg.get("api_secret"))
                _recon = (self.trader.reconcile(symbol, price)
                          if _live else None)
                _row_close = self.trader.close_position(
                    symbol, price, _row.get("result"))
                if _recon and _row_close is not None:
                    _row_close["exchange_closed"] = bool(_recon.get("closed"))
                    _row_close["exchange_why"] = _recon.get("why")
            except Exception:
                log.exception("settlement close failed for %s", symbol)
            # grade the probability forecast made for THAT window:
            # only windows where a barrier was actually decided count
            try:
                _pred = self._prob_pred.pop((symbol, tf), None)
                if (_pred and _pred.get("p_target") is not None
                        and abs(float(_pred.get("cycle_start") or 0)
                                - float(prev.get("window_start") or 0)) < 1.0
                        and _touch in ("target", "stop")):
                    _y = 1.0 if _touch == "target" else 0.0
                    _pa = self._prob_audit
                    _pa["n"] += 1
                    _pa["sum_pred"] += float(_pred["p_target"])
                    _pa["tp_first"] += int(_y)
                    _pa["brier_sum"] += (float(_pred["p_target"]) - _y) ** 2
                    if int(_pred.get("v") or 0) >= 2:
                        # post-fix rows carry the calibrated forecast
                        # (nearest graded barrier, P(target|touch)) —
                        # tracked separately so the legacy underconfident
                        # history cannot mask the new predictor
                        _pa["n_v2"] = int(_pa.get("n_v2") or 0) + 1
                        _pa["sum_pred_v2"] = (
                            float(_pa.get("sum_pred_v2") or 0.0)
                            + float(_pred["p_target"]))
                        _pa["tp_first_v2"] = (
                            int(_pa.get("tp_first_v2") or 0) + int(_y))
                        _pa["brier_sum_v2"] = (
                            float(_pa.get("brier_sum_v2") or 0.0)
                            + (float(_pred["p_target"]) - _y) ** 2)
                    if _pred.get("p_target_cal") is not None:
                        _pa["brier_cal_sum"] = (_pa.get("brier_cal_sum") or 0.0) + (float(_pred["p_target_cal"]) - _y) ** 2
                    self._save_prob_audit()
            except Exception as _sexc:
                _silence_rec("engine:6292", _sexc)
            # REINFORCEMENT loop on a settled window: score the issue
            # bandit, then run the error-finder over every reward ring
            try:
                _ctx = prev.get("rl_ctx")
                was_issued = (float(prev.get("confidence") or 0.0)
                              > self.rl.issue_threshold(_ctx))
                _won = (_row.get("result") == "win"
                        if _row.get("result") in ("win", "loss")
                        else None)
                self.rl.on_settle(issued=was_issued, won=_won, context=_ctx,
                                  confidence=float(
                                      prev.get("confidence") or 0.0))
                # METACOGNITION: grade the thought that produced this call, so
                # the app learns whether its own reasoning was good
                if _won is not None:
                    self._grade_last_thought(symbol, tf, _won)
                # Q-table: grade the mix this window actually traded
                # under — Stage-2.7 SHAPED reward (subsystem-7):
                # non-abstaining wr + net expectancy, missed
                # high-probability setups penalised, well-calibrated
                # probabilities rewarded (rlsys.shaped_reward).
                self.rl.q_on_settle(
                    prev.get("rl_state"), prev.get("rl_action"),
                    self.rl.shaped_reward(
                        _won, float(prev.get("confidence") or 0.0),
                        was_issued, prev.get("p_target_cal")))
                self.rl.audit(self)
            except Exception:
                log.exception("rl settle loop failed")
            # Hedge-Flow Tracer direction ring (grades component102 like
            # every other input: sign vs realised move)
            try:
                _tv = self._tracer_last.get((symbol, tf))
                if float(prev.get("price") or 0.0) > 0:
                    _move = price - float(prev.get("price") or 0.0)
                    if _tv is not None and abs(_tv) > 0.02 and _move != 0:
                        self.hist.ring(
                            self.hist.tf_key(symbol, tf, "facc_tracer"), 50
                        ).append(1.0 if ((_tv > 0) == (_move > 0)) else -1.0)
            except Exception as _sexc:
                _silence_rec("engine:6333", _sexc)
            # forward table: settle the PREVIOUS lock's frozen readings
            if prev.get("fv"):
                try:
                    with guard("settle.forward_record"):
                        self.forward.record(symbol, tf,
                                            {int(k): float(v)
                                             for k, v in prev["fv"].items()},
                                            float(prev.get("price") or 0.0),
                                            price, record_id=_record_id)
                except Exception as _sexc:
                    _silence_rec("engine:6344", _sexc)
            # meta-combiner + evidence ledger: settle the previous lock's
            # frozen subsystem inputs (advice §8.4/§8.5)
            if prev.get("inputs"):
                try:
                    up = price > float(prev.get("price") or 0.0)
                    with guard("settle.meta_learn"):
                        self.meta.note_pick(prev["inputs"], up)
                        self.meta.record(symbol, tf, prev["inputs"], up)
                except Exception as _sexc:
                    _silence_rec("engine:6354", _sexc)
            # graded exactly once — drop it so a halted pass below (or a
            # later GRC) can never double-grade the same window
            self.locks.pop((symbol, tf), None)
            try:
                self._save_locks()
            except Exception as _sexc:
                _silence_rec("engine:6361", _sexc)
        # docs11 §4.9: halt gates ONLY the new lock — history above is
        # always written first (settlement must never be skipped)
        if time.time() < float(getattr(self, "_halt_until", {})
                               .get(symbol, 0.0)):
            return
        _dom = ((res.get("emotion") or {}).get("dominant")
                or (res.get("brain") or {}).get("dominant"))
        dom = _lock_emotion_text(_dom)
        # freeze the formula readings with the lock (forward tables +
        # flat watch read these; the lock never repaints them)
        tr = self.last_traces.get((symbol, tf)) or {}
        fv = {str(fid): round(float(t["value"]), 5)
              for fid, t in tr.items() if isinstance(fid, int)}
        inputs = {
            "score": round(float(res.get("cci_adjusted") or 0.0), 5),
            "brain": int(((res.get("brain") or {}).get("polarity")) or 0),
            "physics": round(float(((res.get("physics") or {}).get("ufp"))
                                   if isinstance(res.get("physics"), dict) else 0.0) or 0.0, 5),
            "emotion": round(float((res.get("emotion") or {}).get("aggregate")
                                   if isinstance(res.get("emotion"), dict) else 0.0) or 0.0, 5),
            "news": round(float(res.get("news_value")
                               if "news_value" in res else
                               ((res.get("market") or {}).get("news_value")
                                if isinstance(res.get("market"), dict) else 0.0)) or 0.0, 5),
            "agent": int(((res.get("agent") or {}).get("direction")) or 0),
        }
        # docs11 §5 path 4 — LEARNED THEME INPUTS: the per-theme net
        # contribution from the evaluation layer folds into the news source
        # column, so meta fitting, the evidence ledger and hindsight all
        # learn from theme priors (same inputs dict, frozen at lock time).
        ti = (self.news.last_eval.get(symbol) or {}).get("theme_inputs") or {}
        if ti:
            net = sum(float(v) for v in ti.values())
            inputs["news"] = round(
                max(-1.0, min(1.0, float(inputs.get("news") or 0.0) + net)), 5)
        for fid, t in tr.items():
            if not isinstance(fid, int) or fid == 20:
                continue                    # 20 is a confidence gauge, not a vote
            dq = self.flat.setdefault((symbol, tf, fid),
                                      __import__("collections").deque(maxlen=50))
            dq.append(bool(abs(float(t.get("value") or 0.0)) <= 0.02))
        self.locks[(symbol, tf)] = {
            "symbol": symbol, "tf": tf,
            "side": int(res.get("direction") or 0),
            "confidence": round(float(res.get("confidence") or 0.0), 4),
            # entry price: live price, else the LAST CLOSE on the tape —
            # a lock created before the first tick had price0 and every
            # settlement of that window graded as 'skip' (entry missing)
            "price": round(
                self.feed.prices().get(symbol, 0.0)
                or (self.feed.state(symbol).closes[-1]
                    if self.feed.state(symbol).closes else 0.0), 6),
            "reason": str(res.get("reason") or "")[:500],
            "emotion": str(dom or ""),
            "locked_at": now, "computed_at": now,
            "window_start": start, "window_end": end,
            "relocks": 0, "relock_at": None,
            "fv": fv,
            "inputs": inputs,
        }
        # calibration: remember this window's confidence for the settle
        # pass at the NEXT boundary (paired with the realised move)
        self._calib_pending[(symbol, tf)] = round(
            float(res.get("confidence") or 0.0), 4)
        self._maybe_review_hindsight(symbol, tf, now)   # cadence-gated §8.3
        self._save_locks()

    def _event_result(self, symbol: str, tf: str) -> dict:
        pack = self.compute_asset(symbol, record=False, display=False)
        return pack[tf]

    async def _on_target_hit(self, symbol: str, tf: str, k: int, now: float) -> None:
        cyc = self.cycles.get((symbol, tf))
        if cyc is None:
            return
        t = cyc.target(k)
        if t.status != "locked":
            return
        t.status = "hit"
        t.hit_ts = now
        cyc.events.append({"ts": now, "type": "target_hit", "k": k, "level": t.level})
        if (cyc.tp is not None and t.level is not None
                and abs(float(t.level) - float(cyc.tp))
                <= max(1e-7, abs(float(cyc.tp)) * 1e-10)):
            _was_tp = bool(cyc.contract_tp_hit)
            cyc.contract_tp_hit = True
            cyc.execution_eligible = False
            if not _was_tp:
                self._tier_win_record(symbol, tf, True)  # settled WIN

        if k in (1, 2):
            # "The moment Tp1 is reached, immediately calculate and lock Tp2
            #  using all current data" (same for Tp2 -> Tp3)
            res = self._event_result(symbol, tf)
            self.last_result[(symbol, tf)] = res
            # Sub-target recalculation must not mutate the cycle side or its
            # entry-bound TP/SL contract after the barrier has been locked.
            nxt = cyc.target(k + 1)
            from .moves_risk import risk_block as _rb2
            _st2 = self.feed.state(symbol)
            nxt.level = _rb2(
                self.feed.prices().get(symbol, 0.0),
                cyc.direction, nxt.minutes,
                min(1.0, abs(float(res.get("confidence") or 0.0)) / 0.35),
                list(_st2.closes or []), list(_st2.highs or []),
                list(_st2.lows or []), atr=res.get("atr", 0.0))["tp"]
            nxt.direction = cyc.direction
            nxt.status = "locked"
            nxt.locked_at = now
            nxt.locked_cci = res["cci_adjusted"]
            cyc.active_k = k + 1
            cyc.confidence = res["confidence"]
            cyc.cci = res["cci_adjusted"]
            # the badge describes the number beside it — re-derive it here too
            cyc.gate_ok, cyc.verdict, cyc.issue_note = public_verdict(
                symbol, tf, int(cyc.direction or 0), cyc.confidence, cyc.tier,
                None)
            cyc.trend_gate = _trend_evidence(symbol, tf,
                                             int(cyc.direction or 0))
            self._apply_risk(symbol, tf, cyc, res)
            await self.emit({
                "type": "event",
                "kind": "target_locked",
                "symbol": symbol,
                "tf": tf,
                "k": k + 1,
                "level": nxt.level,
                "direction": nxt.direction,
                "ts": now,
            })
        elif k == 3:
            cyc.active_k = None       # all sequential sub-targets completed
        # k == 4: macro thesis hit — informational only
        self._save_cycle_lock_state(cyc)

    async def _on_sl_hit(self, symbol: str, tf: str, now: float) -> None:
        cyc = self.cycles.get((symbol, tf))
        if cyc is None or not cyc.issued:
            return
        original_direction = cyc.direction
        cyc.sl_observed = True
        cyc.execution_eligible = False
        self._tier_win_record(symbol, tf, False)   # settled LOSS → controller
        if not any(e.get("type") == "sl_crossed" for e in cyc.events):
            cyc.events.append({"ts": now, "type": "sl_crossed",
                               "sl": cyc.sl, "observed": True})
        # E2/E9 history: this cycle experienced an SL hit (both branches)
        self.hist.record_sl_hit(symbol)
        # FULL RECALCULATION EVENT: every formula across all subsystems,
        # from scratch, using the latest available data
        res = self._event_result(symbol, tf)
        self.last_result[(symbol, tf)] = res
        new_direction = res["direction"]
        # a recalc whose fused score sits INSIDE the noise floor has not
        # actually reversed — its side is a weak lean (the ladder says
        # so). Closing a position on a coin-flip recalc is wrong: treat
        # a sub-floor recalc as "no reversal" (SAFE branch).
        _floor = float((res.get("ladder") or {}).get("noise_floor") or 0.02)
        if new_direction != original_direction and \
                abs(float(res.get("cci_adjusted") or 0.0)) <= _floor:
            new_direction = original_direction

        if new_direction == original_direction:
            # SAFE — BE CAUTIOUS (amber): retain the sealed entry/TP/SL.
            # A reaction to a stop probe is risk context, not permission to
            # rewrite the contract already recorded in prediction history.
            cyc.safe_events += 1
            cyc.confidence = max(0.0, cyc.confidence - SL_CONFIDENCE_PENALTY)
            cyc.tier = "full"
            cyc.issue_note = (str(cyc.issue_note or "")
                              + "; SAFE penalty recorded; stop and size unchanged")
            # the penalty above changed the number; the badge follows it
            cyc.gate_ok, cyc.verdict, cyc.issue_note = public_verdict(
                symbol, tf, int(cyc.direction or 0), cyc.confidence, cyc.tier,
                None)
            cyc.trend_gate = _trend_evidence(symbol, tf,
                                             int(cyc.direction or 0))
            self._apply_risk(symbol, tf, cyc, res)
            cyc.refreshed_at = now
            cyc.safe_alert = True
            await self.emit({
                "type": "sl_event",
                "kind": "safe",
                "symbol": symbol,
                "tf": tf,
                # the toast used to read only the message — "SAFE" with
                # no clue WHICH trade.  The text now names the cell,
                # the side and the lock id; the raw fields are here too
                "side": "BUY" if original_direction > 0 else "SELL",
                "lock_id": str(getattr(cyc, "lock_id", "") or ""),
                "message": (
                    f"{symbol} {tf.upper()} — SAFE, BE CAUTIOUS "
                    f"(SL hit vs {'BUY' if original_direction > 0 else 'SELL'}"
                    f" · lock {str(getattr(cyc, 'lock_id', '') or '')[:10]})"),
                "confidence": cyc.confidence,
                "sl_tighten_pct": round((1.0 - cyc.sl_tighten) * 100, 1),
                "ts": now,
            })
        else:
            # CLOSE POSITION IMMEDIATELY (red): haptic + alert sound;
            # all remaining sub-targets AND Tp4 invalidated;
            # cycle resets with a new prediction after the next GRC
            for tgt in cyc.targets:
                if tgt.status in ("locked", "pending"):
                    tgt.status = "invalidated"
            cyc.active_k = None
            cyc.tier = "watch-only"   # side stays issued + graded (doc §3)
            cyc.pending_reset = True
            cyc.close_alert = True
            # Keep the frozen entry/TP/SL visible for audit; only execution
            # eligibility and the next-cycle state change after a barrier.
            cyc.execution_eligible = False
            cyc.refreshed_at = now
            await self.emit({
                "type": "sl_event",
                "kind": "close",
                "symbol": symbol,
                "tf": tf,
                # user complaint: "it told me to cancel trade but not
                # which one" — the toast must identify the position
                "side": "BUY" if original_direction > 0 else "SELL",
                "lock_id": str(getattr(cyc, "lock_id", "") or ""),
                "message": (
                    f"{symbol} {tf.upper()} — CLOSE POSITION IMMEDIATELY "
                    f"(SL hit vs {'BUY' if original_direction > 0 else 'SELL'}"
                    f" · lock {str(getattr(cyc, 'lock_id', '') or '')[:10]})"),
                "ts": now,
            })
        self._save_cycle_lock_state(cyc)

    def _pa_swings(self, symbol: str) -> list[float]:
        """Confirmed 15m/1H fractal swing prices for the trailing stop.

        Part-6: the 1m feed tape is bucket-resampled to 15m and 60m
        bars, fractal pivots are taken on CLOSED bars only (a pivot at
        index i needs `right` bars after it — already printed), and the
        last 40 levels are cached for 60 s per symbol so the per-tick
        trail never rebuilds them.
        """
        now = time.time()
        cache = getattr(self, "_swing_cache", None)
        if cache is None:
            cache = self._swing_cache = {}
        hit = cache.get(symbol)
        if hit is not None and now - hit[0] < 60.0:
            return hit[1]
        out: list[float] = []
        try:
            from .price_action import _pivots
            st = self.feed.state(symbol)
            times = list(getattr(st, "times", []) or [])
            highs = list(getattr(st, "highs", []) or [])
            lows = list(getattr(st, "lows", []) or [])
            if len(times) >= 40:
                for mins in (15, 60):
                    bucket: dict[int, list[float]] = {}
                    for t, h, l in zip(times, highs, lows):
                        k = int(t) // (mins * 60)
                        b = bucket.get(k)
                        if b is None:
                            bucket[k] = [float(h), float(l)]
                        else:
                            b[0] = max(b[0], float(h))
                            b[1] = min(b[1], float(l))
                    ks = sorted(bucket)
                    bh = [bucket[k][0] for k in ks]
                    bl = [bucket[k][1] for k in ks]
                    hi_p, lo_p = _pivots(bh, bl, left=2, right=2)
                    out.extend(bl[i] for i in lo_p)
                    out.extend(bh[i] for i in hi_p)
                out = out[-40:]
        except Exception:
            out = []
        cache[symbol] = (now, out)
        return out

    async def tick_settle(self, now: float) -> None:
        """Settle sealed predictions + advance hold/cycle state on THIS tick.

        Part-4 (2026-12): called from the feed's per-tick callback
        (~108/s) as well as the 1 Hz watchdog loop — the old 1 Hz-only
        cadence settled "1 while 3 active" and starved LiveOnlineNet,
        BrainMutator, Confidence Calibration and the live 25-cell
        matrix of their auto-settled trades. Overlapping calls skip
        (the next tick retries); non-live phases never settle here.
        """
        if self.phase != "live" or not self.locked:
            return
        lock = getattr(self, "_tick_settle_lock", None)
        if lock is None:
            lock = self._tick_settle_lock = asyncio.Lock()
        if lock.locked():
            return
        async with lock:
            prices = self.feed.prices()
            # SEALED PREDICTIONS settle on the live tape (TP touch, SL touch,
            # or strict sign at their own horizon), then teach the learners.
            try:
                settled = self.settle_prediction_locks(now)
                if settled:
                    await self.emit({"type": "prediction_settled",
                                     "locks": settled[-6:],
                                     "stats": self.predlocks.stats()})
                    # CONTINUOUS RE-ENTRY (Part 1.2): abstention=false
                    # cells settle TP/SL/time barrier on THIS tick and
                    # immediately open the next trade — zero idle gap.
                    try:
                        self._reentry_after_settle(settled, now)
                    except Exception:
                        log.exception("re-entry after settle failed")
            except Exception:
                log.exception("prediction-lock tick failed")
            # HOLD ERA ACCOUNTING: every cell advances its own
            # one-position-per-side-era state (window boundaries +
            # closed-bar first-touch checks, real round-trip friction)
            try:
                self._hold_tick(now)
            except Exception:
                log.exception("hold era tick failed")
            for symbol in SYMBOL_ORDER:
                price = prices.get(symbol, 0.0)
                if price <= 0:
                    continue
                for tf in TF_ORDER:
                    cyc = self.cycles.get((symbol, tf))
                    if cyc is None:
                        # SELF-HEAL: if the initial lock (or a rollover)
                        # failed, this lane would never show a contract.
                        # Retry at most every 30 s, off the lock path.
                        retry = getattr(self, "_cycle_retry", None)
                        if retry is None:
                            retry = self._cycle_retry = {}
                        _k = (symbol, tf)
                        if now - float(retry.get(_k, 0.0)) > 30.0:
                            retry[_k] = now
                            try:
                                _res = self._event_result(symbol, tf)
                                self.last_result[_k] = _res
                                self.fresh_cycle(symbol, tf, now, _res,
                                                 reason="self_heal")
                            except Exception:
                                log.exception("self-heal lock failed %s/%s",
                                              symbol, tf)
                        cyc = self.cycles.get((symbol, tf))
                    if cyc is None or cyc.pending_reset:
                        continue
                    # sub-target / TP / SL hit detection (event-driven locks)
                    if cyc.issued and cyc.active_k is not None:
                        # Part 6: DYNAMIC BREAK-EVEN PROTECTION — once the
                        # live price covers >=60% of entry→TP, the SL
                        # ratchets to entry + round-trip fee buffer
                        # (app.barriers.breakeven_ratchet) so a winner
                        # that reverses never books the full stop-out.
                        if (cyc.sl is not None and cyc.tp is not None
                                and not getattr(cyc, "be_ratcheted", False)):
                            try:
                                from .barriers import breakeven_ratchet
                                _ent_be = float(
                                    (cyc.canonical or {}).get("entry")
                                    or (cyc.risk or {}).get("entry")
                                    or (cyc.prediction_lock or {}).get("entry")
                                    or (cyc.prediction_lock or {}).get("price")
                                    or 0.0)
                                _rat = breakeven_ratchet(
                                    _ent_be, float(cyc.sl),
                                    float(cyc.tp), float(price),
                                    direction=int(cyc.direction or 0),
                                    round_trip_bps=12.0)
                                if (_rat.get("ratchet")
                                        and _rat.get("stop") is not None):
                                    cyc.sl = float(_rat["stop"])
                                    cyc.be_ratcheted = True
                                    cyc.events.append(
                                        {"ts": now, "type": "be_ratchet",
                                         "sl": cyc.sl,
                                         "progress": _rat.get("progress"),
                                         "note": _rat.get("note")})
                                    self._save_cycle_lock_state(cyc)
                            except Exception as _sexc:
                                _silence_rec("engine:7691", _sexc)
                        # PART-6 TRAILING STOPS — after the break-even
                        # ratchet, a 2:1–4:1 runner trails behind the
                        # confirmed 15m/1H PA swing just behind price
                        # (app.barriers.swing_trail; tighten-only, runs
                        # every tick so the trail keeps following).
                        if (cyc.sl is not None and cyc.tp is not None
                                and cyc.issued and cyc.active_k is not None):
                            try:
                                from .barriers import swing_trail
                                _sw = self._pa_swings(symbol)
                                _ent_tr = float(
                                    (cyc.canonical or {}).get("entry")
                                    or (cyc.risk or {}).get("entry")
                                    or (cyc.prediction_lock or {})
                                    .get("entry")
                                    or (cyc.prediction_lock or {})
                                    .get("price") or 0.0)
                                _trl = swing_trail(
                                    _ent_tr, float(cyc.sl), float(cyc.tp),
                                    price, direction=int(cyc.direction or 0),
                                    swings=_sw)
                                if (_trl.get("trail")
                                        and _trl.get("stop") is not None
                                        and float(_trl["stop"]) != cyc.sl):
                                    _prev_sl = cyc.sl
                                    cyc.sl = float(_trl["stop"])
                                    cyc.events.append(
                                        {"ts": now, "type": "swing_trail",
                                         "sl": cyc.sl, "prev": _prev_sl,
                                         "swing": _trl.get("swing"),
                                         "progress": _trl.get("progress"),
                                         "note": _trl.get("note")})
                                    self._save_cycle_lock_state(cyc)
                            except Exception as _sexc:
                                _silence_rec("engine:7726", _sexc)
                        t = cyc.target(cyc.active_k)
                        if t.status == "locked" and t.level is not None:
                            d = t.direction or cyc.direction
                            if (d > 0 and price >= t.level) or (
                                d < 0 and price <= t.level
                            ):
                                await self._on_target_hit(symbol, tf, t.k, now)
                                cyc = self.cycles.get((symbol, tf))
                        # THE STOP CANNOT BE THE ONLY BARRIER MEASURED. This
                        # block tested SL first (and `continue`d), then TP —
                        # so a tick that touched BOTH always booked the loss,
                        # and a contract TP could only be booked inside this
                        # branch. Resolve the pair, then dispatch; a genuine
                        # same-tick tie still goes to the stop (app/grading.py).
                        _sl_touched = cyc.sl is not None and not cyc.sl_observed and (
                            (price <= cyc.sl and cyc.direction > 0)
                            or (price >= cyc.sl and cyc.direction < 0))
                        _tp_touched = cyc.tp is not None and not cyc.contract_tp_hit and (
                            (price >= cyc.tp and cyc.direction > 0)
                            or (price <= cyc.tp and cyc.direction < 0))
                        if _sl_touched:
                            await self._on_sl_hit(symbol, tf, now)
                            # a resolved loss ends this lane's window: the TP
                            # of a dead contract must not be booked afterwards
                            continue
                        if _tp_touched:
                            cyc.contract_tp_hit = True
                            cyc.execution_eligible = False
                            self._tier_win_record(symbol, tf, True)
                            cyc.events.append(
                                {"ts": now, "type": "tp_hit", "tp": cyc.tp}
                            )
                            self._save_cycle_lock_state(cyc)
                    elif not cyc.issued:
                        # NOT issued (below the confidence floor): the
                        # locked TP/SL levels are still displayed, so
                        # track them observationally — price crossing
                        # TP1 while the card still said LOCK/open is
                        # exactly the "TP/SL in air" the user reported.
                        for t in cyc.targets:
                            if t.status == "locked" and t.level is not None:
                                d = t.direction or cyc.direction
                                if (d > 0 and price >= t.level) or (
                                        d < 0 and price <= t.level):
                                    t.status = "hit"
                                    t.hit_ts = now
                                    cyc.events.append(
                                        {"ts": now, "type": "target_hit",
                                         "k": t.k, "level": t.level,
                                         "observed": True})
                                    if cyc.tp is not None and abs(float(t.level) - float(cyc.tp)) <= max(1e-7, abs(float(cyc.tp)) * 1e-10):
                                        cyc.contract_tp_hit = True
                                        cyc.execution_eligible = False
                        if cyc.sl is not None and cyc.direction:
                            against = (price <= cyc.sl
                                       and cyc.direction > 0) or (
                                           price >= cyc.sl
                                           and cyc.direction < 0)
                            if against and not cyc.sl_observed:
                                cyc.sl_observed = True
                                cyc.events.append(
                                    {"ts": now, "type": "sl_crossed",
                                     "sl": cyc.sl, "observed": True})
                        if cyc.contract_tp_hit or cyc.sl_observed:
                            cyc.execution_eligible = False
                            self._save_cycle_lock_state(cyc)
                    # countdown reached zero -> immediate fresh cycle
                    if cyc.cycle_end and now >= cyc.cycle_end and not cyc.pending_reset:
                        self.last_window_ts = time.time()
                        res = self._event_result(symbol, tf)
                        self.last_result[(symbol, tf)] = res
                        self.fresh_cycle(symbol, tf, now, res, reason="rollover")
                        await self.emit({
                            "type": "event",
                            "kind": "rollover",
                            "symbol": symbol,
                            "tf": tf,
                            "cycle_end": self.cycles[(symbol, tf)].cycle_end,
                            "ts": now,
                        })

    async def _tick_loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(1.0)
            if self.phase != "live" or not self.locked:
                continue
            now = time.time()
            # LOCK/ANCHOR WATCHDOG (2026-12 live-freeze fix): every 5 s
            # expire per-cell ANALYSE locks and SyncClock anchors older
            # than one bar so a stale timer can never leave a cell
            # refuse-only; a freshly expired lock also re-arms the
            # auto-eval throttle so the next cycle runs immediately.
            if now - float(getattr(self, "_last_lock_wd", 0.0)) >= 5.0:
                self._last_lock_wd = now
                try:
                    from .sync_clock import lock_watchdog as _lwd
                    if _lwd(now).get("fresh_cycle_due"):
                        self._last_auto_analyse = 0.0
                except Exception:
                    log.exception("lock watchdog failed")
            # AUTO-PREDICT removed (user directive 2027-01-01):
            # analysis runs only on explicit manual trigger.
            # BRAIN SELF-HEAL: whatever flipped the connectome to
            # absent (failed build, dead worker, restart), retry the
            # load every 60 s without the user hunting for RECONNECT.
            try:
                if now - getattr(self, "_last_brain_watch", 0) > 60:
                    self._last_brain_watch = now
                    # heal() starts ensure() on a WORKER thread: the load is
                    # 8.5 s of CPU and running it here froze the event loop
                    # (health/WS dead -> the UI banner said "engine offline")
                    self.heal()
            except Exception as _sexc:
                _silence_rec("engine:7840", _sexc)
            await self.tick_settle(now)

