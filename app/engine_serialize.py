"""Extracted from app/engine.py (Part-1 modularisation,2026-12-13).

Cohesive cluster: serialize. Methods are re-attached
to PredictionEngine by app/engine.py at import time; module-level
globals from app.engine are injected there too (late binding — no
import cycle).
"""
from __future__ import annotations

import time

from .config import CONFIDENCE_FLOOR, WEIGHT_IDS
from .engine_shared import _calibration_delta
from .formulas import FORMULA_FUNCTIONS, FORMULA_NAMES
from .rlsys import damp_all


def ops_status(self) -> dict:
    """§12 ops row: degradation, vault last write, watchdog, uptime,
    build id vs remote."""
    now = time.time()
    # Live build id: re-read `git rev-parse --short HEAD` on a short TTL
    # so the SYSTEM → CODE row / watchdog ops panel can never show a stale
    # commit after a git pull (kept last-good on transient git failures).
    if (not self.build_id
            or now - float(getattr(self, "_build_id_at", 0.0) or 0.0) > 15.0):
        try:
            import subprocess
            _bid = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL, timeout=2).decode().strip()
            if _bid:
                self.build_id = _bid
        except Exception:
            if not self.build_id:
                self.build_id = "unknown"
        self._build_id_at = now
    wd = getattr(self, "_watchdog", {}) or {}
    return {
        "degrade": self.degrade_status(),
        "vault_last_write_ago_s": (round(time.time() - self.vault_last_write, 1)
                                   if self.vault_last_write else None),
        "watchdog": {"alert": bool(wd.get("alert")),
                     "seconds_since_window": wd.get("seconds_since_window")},
        "uptime_s": round(time.time() - self.started_at, 1),
        "build_id": self.build_id,
    }

def degrade_status(self) -> dict:
    """§9.4 honest degradation levels: every level with its reasons and
    which endpoint still serves what. L5 is explicit shutdown only."""
    reasons: list[str] = []
    level = 0
    if self.phase != "live":
        level = max(level, 3)
        reasons.append(f"analysis warmup (phase={self.phase}) — "
                       "formulas/physics/weights still warming")
    feed = self.feed.stats()
    if feed.get("simulated") or feed.get("label") == "SIMULATED TAPE":
        level = max(level, 1)
        reasons.append("live feed unavailable — simulated tape, "
                       "predictions are NOT market-real")
    if getattr(self, "_watchdog", {}).get("alert"):
        level = max(level, 4)
        reasons.append("watchdog: stalled window detected")
    subs = [k for k, v in self.readiness.items() if not v]
    if subs:
        level = max(level, 2)
        reasons.append(f"subsystems not ready: {', '.join(subs)}")
    if getattr(self, "_manual_stop", False):
        level = 5
        reasons.append("explicit manual shutdown (P0-P21 frozen)")
    levels = {
        0: "full — live feed, all subsystems warm",
        1: "feed degraded — simulated tape, UI flagged",
        2: "subsystem degraded — that path idle, core keeps running",
        3: "analysis warmup — no locks claimed from frozen values",
        4: "watchdog alert — stalled window shown on panel",
        5: "manual shutdown — P0-P21 frozen until restart",
    }
    return {"level": level, "name": levels[level], "reasons": reasons,
            "all_levels": levels,
            "endpoints": {
                "health": "/api/health (always served, never an "
                          "empty body)",
                "placeholder": "/placeholder (never-ready page)",
                "watchdog": "/api/watchdog",
                "secrets": "/api/secrets/status (no secrets in files)",
            }}

def formula_traces_payload(self, symbol: str, tf: str) -> dict:
    """§2 traces on demand — kept OUT of the broadcast snapshot (the
    600KB payload was re-parsed on every refresh and lagged the UI)."""
    t = self.last_traces.get((symbol, tf)) or {}
    return {str(k): v for k, v in t.items()}

def _flat_payload(self, cap: int = 8) -> dict:
    """§2.9 flat watch: share of the last 50 locks each formula spent
    inside ±0.02, with the zero reason when it had one. Offenders only."""
    out: dict[str, list] = {}
    for (symbol, tf, fid), dq in self.flat.items():
        if not dq:
            continue
        share = sum(dq) / len(dq)
        if share < 0.5:
            continue
        tr = (self.last_traces.get((symbol, tf)) or {}).get(fid) or {}
        out.setdefault(f"{symbol}|{tf}", []).append({
            "fid": fid, "share": round(share, 2), "n": len(dq),
            "zero_reason": tr.get("zero_reason"),
        })
    for key in out:
        out[key].sort(key=lambda r: -r["share"])
        out[key] = out[key][:cap]
    return out

def formula_history(self, symbol: str, tf: str) -> dict:
    """Sparklines (100 GRCs) + rolling accuracy (50 GRCs) for every
    core formula, emotion and physics formula of one (asset, timeframe)."""
    from .config import PHYSICS_NAMES as _P_NAMES

    def r(name: str, n: int) -> list[float]:
        return [round(x, 5) for x in
                self.hist.ring(self.hist.tf_key(symbol, tf, name), n)]

    core_ids = list(range(1, 36))              # F1..F35 panels (35)
    core = {str(f): r(f"fspark{f}", 100) for f in core_ids}
    core_acc = {str(f): r(f"facc{f}", 50)
                for f in list(FORMULA_FUNCTIONS) + [20, 28, 30]}
    emotion = {str(e): r(f"emospark{e}", 100) for e in range(1, 23)}
    emotion_acc = {str(e): r(f"eacc{e}", 50) for e in range(1, 23)}
    physics = {str(p): r(f"pspark{p}", 100) for p in range(1, 23)}
    physics_acc = {str(p): r(f"pacc{p}", 50) for p in range(1, 23)}
    return {
        "symbol": symbol, "tf": tf,
        "core": core, "core_accuracy": core_acc,
        "emotion": emotion, "emotion_accuracy": emotion_acc,
        "physics": physics, "physics_accuracy": physics_acc,
        "names": {
            "core": {str(f): FORMULA_NAMES[f] for f in core_ids},
            "physics": {str(p): _P_NAMES[p] for p in range(1, 23)},
        },
        "weights": {str(fid): round(damp_all(
            self.cci.get_weights(symbol, tf)).get(fid, 0.0), 5)
                    for fid in WEIGHT_IDS},
        "alpha": ({p: round(w, 5) for p, w in
                   self.physics._weights(symbol, tf).items()}
                  if self.physics.ready else {}),
        "alpha_accuracy": ({str(p): round(v, 4) for p, v in
                            self.physics._accuracy(symbol, tf).items()}
                           if self.physics.ready else {}),
    }

def brain_wiring(self, symbol: str = "BTC", tf: str = "tf1") -> dict:
    """§3.3 wiring table + polarity/odd-symmetry probes on live inputs."""
    ctx = self.build_ctx(symbol, tf)
    market = self._build_market(symbol)
    thing2 = self._thing2(symbol, tf, ctx, self._atr(ctx), market)
    return self.brains.wiring(symbol, tf, market, thing2)

def brain_geometry(self) -> dict:
    """Static connectome geometry for the 3D brain visualization."""
    return self.brains.geometry()

def brain_activations(self, symbol: str, tf: str) -> dict:
    """Per-instance unit activations (uint8 base64) for one pair."""
    return self.brains.activations(symbol, tf)

# ==================================================================
# cycle helpers
# ==================================================================
def _weight_profile(self, symbol: str, tf: str, res: dict) -> dict:
    """Section 14 Level 5 — sub-target relevance profiles (Tp1 fast:
    SATD/VAD/WRPP; Tp3: MSRC/DIQ; Tp4 slow: CLRE/DRHE/UFP)."""
    raw = res.get("raw") or {}
    return {
        "l3_tf": round(self.learning.performance_multiplier(21, "tf", tf), 4),
        "l4_sym": round(self.learning.performance_multiplier(21, "sym", symbol), 4),
        "l5": {
            "tp1": {"SATD": round(raw.get(1, 0.0), 4),      # F1 SATE
                    "VAD": round(raw.get(2, 0.0), 4),       # F2
                    "WRPP": round(raw.get(3, 0.0), 4)},     # F3
            "tp3": {"MSRC": round(raw.get(11, 0.0), 4),     # F11
                    "DIQ": round(raw.get(15, 0.0), 4)},     # F15
            "tp4": {"CLRE": round(raw.get(19, 0.0), 4),     # F19
                    "DRHE": round(res.get("drhe", 0.0), 4),
                    "UFP": round(res.get("physics", {}).get("ufp", 0.0), 4)},
        },
    }

def _dc_display(self, direction, confidence, pcv, brain_pol) -> dict | None:
    """Double-check verdict for DISPLAY before the GRC's authoritative
    `_apply_agents` pass (which also applies the mutations). Analyse
    windows never call `_apply_agents` — without this the seams panel
    showed a bare dash forever."""
    try:
        votes = {"pcv": 1 if pcv > 0 else (-1 if pcv < 0 else 0),
                 "agent": int((self.last_agent_signal or {}).get(
                     "direction") or 0),
                 "brain": int(brain_pol or 0)}
        return self.cci.double_check(int(direction or 0),
                                     float(confidence or 0.0), votes)
    except Exception:
        return None

def prob_audit_summary(self) -> dict:
    a = self._prob_audit
    n = int(a.get("n") or 0)
    if not n:
        return {"n": 0, "note": "no graded probability forecasts yet"}

    def _verdict(mp: float, rl: float) -> str:
        if abs(rl - mp) < 0.05:
            return "well calibrated"
        return ("OVERCONFIDENT — predicted more than realised"
                if mp > rl else
                "underconfident — realised more than predicted")

    mean_pred = a["sum_pred"] / n
    realised = a["tp_first"] / n
    out = {"n": n,
           "mean_predicted": round(mean_pred, 4),
           "realised_tp_first": round(realised, 4),
           "gap": round(realised - mean_pred, 4),
           "brier": round(a["brier_sum"] / n, 4),
           "brier_cal": (round(a["brier_cal_sum"] / n, 4) if a.get("brier_cal_sum") is not None else None),
           "calibration_delta": _calibration_delta(a),
           "verdict": _verdict(mean_pred, realised),
           "basis": "legacy (pre-fix rows dominate)"}
    n2 = int(a.get("n_v2") or 0)
    if n2:
        mp2 = float(a.get("sum_pred_v2") or 0.0) / n2
        rl2 = float(a.get("tp_first_v2") or 0.0) / n2
        out["post_fix"] = {"n": n2,
                           "mean_predicted": round(mp2, 4),
                           "realised_tp_first": round(rl2, 4),
                           "gap": round(rl2 - mp2, 4),
                           "brier": round(float(a.get("brier_sum_v2")
                                                or 0.0) / n2, 4),
                           "verdict": _verdict(mp2, rl2)}
        if n2 >= 10:
            # once the fixed predictor has enough rows of its own the
            # headline describes IT — the legacy block stays visible
            # above under `history` so nothing is hidden
            out["history"] = {"n": n, "mean_predicted": round(mean_pred, 4),
                              "realised_tp_first": round(realised, 4),
                              "brier": round(a["brier_sum"] / n, 4),
                              "verdict": out["verdict"]}
            out.update({"n": n2, "mean_predicted": round(mp2, 4),
                        "realised_tp_first": round(rl2, 4),
                        "gap": round(rl2 - mp2, 4),
                        "brier": round(float(a.get("brier_sum_v2")
                                             or 0.0) / n2, 4),
                        "verdict": _verdict(mp2, rl2),
                        "basis": "post-fix (v2, nearest graded barrier)"})
    return out

def thought_stats(self, ledger_only: bool = True,
                  symbol: str | None = None,
                  tf: str | None = None) -> dict:
    """Metacognition over the app's OWN thought record.

    Only *decided* traces (win/loss) enter the hit-rate. Abstained traces
    are counted separately — an app that refuses to call is not scored as
    if it had called. Traces still waiting for settlement are ``open``.
    With ``symbol``/``tf`` the estimate is scoped to that window; the
    global estimate remains available for context.
    """
    from .cognition import competence
    rows, open_n, abstained = [], 0, 0
    for key, items in (self._thoughts or {}).items():
        sym, _, tfk = key.partition("|")
        if symbol and sym != symbol:
            continue
        if tf and tfk != tf:
            continue
        for rec in items:
            if rec.get("outcome") is None:
                open_n += 1
            elif rec.get("outcome") == "abstain":
                abstained += 1
            elif rec.get("outcome") in ("win", "loss"):
                rows.append({"confidence": rec.get("confidence"),
                             "result": rec["outcome"],
                             "ts": rec.get("ts") or 0.0})
    # Canonical Settlement Ledger read (self.ledger.rows is dict[key -> list[row]]).
    # Reading it unconditionally when ledger_only=True guarantees Mind's graded
    # count, hit-rate, Brier, and skipped count always match the Ledger exactly.
    ledger_rows, ledger_skipped = [], 0
    if getattr(self, "ledger", None) is not None:
        try:
            raw_map = getattr(self.ledger, "rows", None) or {}
            for bucket_key, bucket in (raw_map.items() if isinstance(raw_map, dict) else [(None, raw_map)]):
                b_sym, _, b_tf = str(bucket_key or "").partition("|")
                for r in (bucket or []):
                    if not isinstance(r, dict):
                        continue
                    r_sym = r.get("symbol") or b_sym
                    r_tf = r.get("tf") or b_tf
                    if symbol and r_sym != symbol:
                        continue
                    if tf and r_tf != tf:
                        continue
                    res_raw = str(r.get("result") or r.get("outcome") or "").lower()
                    if res_raw in ("skip", "ungraded"):
                        ledger_skipped += 1
                        continue
                    if res_raw in ("win", "hit", "tp"):
                        res_norm = "win"
                    elif res_raw in ("loss", "miss", "sl"):
                        res_norm = "loss"
                    else:
                        continue
                    conf_v = r.get("confidence") if r.get("confidence") is not None else r.get("conf")
                    if conf_v is None:
                        continue
                    ledger_rows.append({"confidence": float(conf_v),
                                        "result": res_norm,
                                        "ts": r.get("settled_at") or r.get("ts") or 0.0})
        except Exception:
            pass
    source_note = ""
    if ledger_rows and (ledger_only or not rows):
        rows = ledger_rows
        source_note = " (from ledger)"
    rows.sort(key=lambda r: float(r.get("ts") or 0.0))
    claimed = [float(r["confidence"]) for r in rows
               if r.get("confidence") is not None]
    mean_claimed = (sum(claimed) / len(claimed)) if claimed else None
    out = competence(mean_claimed, rows)
    out.update({"open": open_n, "abstained": abstained,
                "skipped": ledger_skipped,
                "decided": len(rows),
                "wins": sum(1 for r in rows if r.get("result") == "win"),
                "losses": sum(1 for r in rows if r.get("result") == "loss"),
                "source": "ledger" if source_note else "thoughts",
                "scope": f"{symbol or 'all'}|{tf or 'all'}{source_note}",
                "rule": ("win/loss only measures the traces that actually "
                         "made a call; abstentions, skipped/ungraded, and open traces are "
                         "reported separately and never folded into the hit-rate")})
    return out


def canonical_cell_metrics(self, symbol: str, tf: str) -> dict:
    """Single authoritative metrics payload per (symbol, tf).

    Strict precedence: active lock_snapshot > last_result > display_systems.
    Ensures Dashboard periodic card, locked ANALYSE card, MIND, and Explain
    never disagree on confidence, calibrated WR, entry, TP, SL, or ratio.
    """
    def _num(v):
        if isinstance(v, dict):
            for k in ("p", "p_correct", "value", "wr", "rate"):
                if k in v:
                    v = v[k]
                    break
            else:
                return None
        try:
            f = float(v)
            return f if f == f else None
        except (TypeError, ValueError):
            return None

    last = self.last_result.get((symbol, tf)) or {}
    disp = self.display_systems.get((symbol, tf)) or {}
    cyc = self.cycles.get((symbol, tf))
    lock_snap = last.get("lock_snapshot") or disp.get("lock_snapshot") or {}
    pl = (dict(getattr(cyc, "prediction_lock", None) or {}) if cyc is not None else {}) or last.get("prediction_lock") or disp.get("prediction_lock") or {}
    src = last if last else disp
    conf = (_num(lock_snap.get("confidence"))
            if _num(lock_snap.get("confidence")) is not None
            else (_num(src.get("confidence")) if _num(src.get("confidence")) is not None else _num(disp.get("confidence"))))
    cal_wr = (_num(lock_snap.get("p_correct"))
              if _num(lock_snap.get("p_correct")) is not None
              else (_num(src.get("p_correct")) if _num(src.get("p_correct")) is not None
                    else (_num(src.get("calib_iso")) if _num(src.get("calib_iso")) is not None else _num(disp.get("p_correct")))))
    entry = _num(lock_snap.get("entry")) or _num(pl.get("entry")) or _num(getattr(cyc, "entry", None)) or _num(src.get("entry"))
    sl = _num(lock_snap.get("sl")) or _num(pl.get("sl")) or _num(getattr(cyc, "sl", None)) or _num(src.get("sl"))
    tp = _num(lock_snap.get("tp4")) or _num(lock_snap.get("tp")) or _num(pl.get("tp4")) or _num(pl.get("tp")) or _num(getattr(cyc, "tp", None))
    ratio = _num(lock_snap.get("contract_ratio")) or _num(lock_snap.get("ratio")) or _num(getattr(cyc, "ratio", None)) or _num(src.get("ratio"))
    if ratio is None and entry and sl and tp and abs(entry - sl) > 1e-12:
        ratio = round(abs(tp - entry) / abs(entry - sl), 2)
    return {
        "symbol": symbol,
        "tf": tf,
        "confidence": round(conf, 4) if conf is not None else None,
        "calibrated_wr": round(cal_wr, 4) if cal_wr is not None else None,
        "entry": entry,
        "tp": tp,
        "sl": sl,
        "ratio": round(ratio, 2) if ratio is not None else None,
        "verdict": (getattr(cyc, "verdict", None) if (cyc is not None and getattr(cyc, "verdict", None)) else src.get("verdict")),
        "source": "lock_snapshot" if lock_snap else ("last_result" if last else "display_systems"),
    }


def cognitive(self, symbol: str, tf: str) -> dict:
    """THE THINKING TRACE for a window (pure read, no state change).

    Every field is derived from the payload the engine already built, so
    this can never disagree with the numbers on the cards.
    """
    from .cognition import think
    canon = canonical_cell_metrics(self, symbol, tf)
    res = dict(self.last_result.get((symbol, tf))
               or self.display_systems.get((symbol, tf)) or {})
    if canon.get("confidence") is not None:
        res["confidence"] = canon["confidence"]
    if canon.get("calibrated_wr") is not None:
        res["p_correct"] = canon["calibrated_wr"]
    _cyc = self.cycles.get((symbol, tf))
    if _cyc is not None and _cyc.verdict:
        res["verdict"] = _cyc.verdict
    store = {
        "emotions": {tf: (res.get("emotion") or
                          (self.last_result.get((symbol, tf)) or {})
                          .get("emotion") or {})},
        "physics": {tf: res.get("physics") or {}},
        # a numeric news reading was passed as the dict itself, so a live
        # 0.0 was "withheld" and a live +0.4 became an unreadable float.
        # Wrap it with its own availability flag.
        "news": ({} if res.get("news_value") is None else
                 {"value": res.get("news_value"), "available": True}),
        "hedge": {tf: res.get("hedge") or {}},
        "feed": self.feed.stats(),
    }
    out = think(symbol=symbol, tf=tf, res=res, store=store,
                graded=self._graded_rows(symbol, tf),
                floor=float(CONFIDENCE_FLOOR))
    cyc = _cyc
    if cyc is not None:
        out["verdict"] = cyc.verdict
        out["prediction_lock"] = dict(cyc.prediction_lock or {})
        out["prediction_open"] = [
            r for r in self.predlocks.open_for(symbol, tf)]
    out["canonical"] = canon
    out["thought_stats"] = self.thought_stats(symbol=symbol, tf=tf)
    out["thought_stats_all"] = self.thought_stats()
    return out
