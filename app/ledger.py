"""Durable settlement ledger with retry-safe first-touch grading.

Window direction and barrier order are separate outcomes. Only verified
resolved TP/SL touches contribute to first-touch percentages; ambiguous,
unavailable and neither-touch windows stay visible but are not denominator
cases. Seed rows use stable IDs so replay can be retried safely.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time

from .silence import record as _silence_rec

LEDGER_FILE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "ledger.json")
MIN_N_RATE = 20
TOUCH_STATES = {"target", "stop", "neither", "unavailable", "ambiguous"}
TOUCH_LABELS = {"target": "TP first", "stop": "SL first",
                "neither": "neither", "unavailable": "unavailable",
                "ambiguous": "ambiguous"}
LEGACY_TOUCH = {"TP first": "target", "TP": "target", "target": "target",
                "SL first": "stop", "SL": "stop", "stop": "stop",
                "neither": "neither", "unavailable": "unavailable",
                "ambiguous": "ambiguous"}


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive(value) -> float | None:
    number = _finite(value)
    return number if number is not None and number > 0 else None


SIM_FAMILY = "sim"


def row_family(row: dict) -> str:
    """Writer family of a settled row — the SIM QUARANTINE boundary.

    Warmup replay rows carry ``record_id="warm-v2:<family>:..."`` (family =
    the tape the window was replayed from). Everything else is a live
    settle. A synthetic-tape (``sim``) grade is QUARANTINED: it is stored
    (labelled, never deleted) but never counted in live ledger_n, live
    win/loss rates or live learner fan-out — a simulated grade must not
    move a published live metric. Unknown warm-v2 families quarantine too
    (an unproven tape is not a live one).
    """
    rid = str((row or {}).get("record_id") or "")
    if rid.startswith("warm-v2:"):
        fam = rid.split(":", 2)[1]
        return fam if fam in ("sim", "binance", "archive") else SIM_FAMILY
    return "live"


def is_sim_row(row: dict) -> bool:  # public: the SIM QUARANTINE predicate
    return row_family(row) == SIM_FAMILY


class SettlementLedger:
    def __init__(self, path: str | None = None) -> None:
        if path is None and os.environ.get("PYTEST_CURRENT_TEST"):
            # Isolate test runs from the production ledger and from stale
            # rows left by an earlier pytest invocation.
            path = os.path.join(tempfile.gettempdir(),
                                f"predict4_test_ledger_{os.getpid()}.json")
        self.path = path or LEDGER_FILE
        self.rows: dict[str, list[dict]] = {}
        #: EVERY settled trade (prediction lock, paper book, window
        #: lock) as a flat outcome log — separate from the per-(symbol,
        #: tf) window buckets so feeding the live learners can never
        #: move a published win rate (2026-12 mandate, Part 1.2).
        self.outcomes: list[dict] = []
        self.settle_calls = 0
        self.last_settle_ts = 0.0
        self.last_settle: dict = {}
        self.totals = {"win": 0, "loss": 0, "skip": 0}
        #: SIM QUARANTINE: synthetic-tape grades counted here, never in
        #: `totals` (which is the LIVE counter every published metric reads).
        self.totals_sim = {"win": 0, "loss": 0, "skip": 0}
        self._lock = threading.RLock()
        self.load()

    @staticmethod
    def _key(symbol: str, tf: str) -> str:
        return f"{symbol}|{tf}"

    def load(self) -> None:
        with self._lock:
            try:
                with open(self.path, encoding="utf-8") as fh:
                    data = json.load(fh)
                raw = data.get("rows") if isinstance(data, dict) else None
                if not isinstance(raw, dict):
                    raw = {}
                oc = data.get("outcomes") if isinstance(data, dict) else None
                self.outcomes = ([dict(r) for r in oc
                                  if isinstance(r, dict)][-2000:]
                                 if isinstance(oc, list) else [])
                self.rows = {}
                for key, values in (raw or {}).items():
                    if not isinstance(values, list):
                        continue
                    valid_rows = []
                    for value in values:
                        if not isinstance(value, dict):
                            continue
                        row = dict(value)
                        if row.get("result") not in ("win", "loss", "skip"):
                            row["result"] = "skip"
                        valid_rows.append(row)
                    self.rows[str(key)] = valid_rows
            except (OSError, ValueError, TypeError):
                self.rows = {}
                self.outcomes = []
            self.settle_calls = 0
            self.last_settle_ts = 0.0
            self.last_settle = {}
            self.totals = {"win": 0, "loss": 0, "skip": 0}
            self.totals_sim = {"win": 0, "loss": 0, "skip": 0}
            last_row, last_key = {}, ""
            last_g, last_g_key, last_g_ts = {}, "", 0.0
            for key, values in self.rows.items():
                for row in values:
                    result = row.get("result", "skip")
                    bucket = (self.totals_sim if is_sim_row(row)
                              else self.totals)
                    bucket[result] = bucket.get(result, 0) + 1
                    self.settle_calls += 1
                    stamp = _finite(row.get("ts")) or 0.0
                    if stamp >= self.last_settle_ts:
                        self.last_settle_ts = stamp
                        last_row, last_key = row, key
                    # newest GRADED (win/loss) row — shown beside the newest
                    # settle, which may be an ungraded/skip row
                    if result in ("win", "loss") and stamp >= last_g_ts:
                        last_g_ts = stamp
                        last_g, last_g_key = row, key
            self.last_graded = {}
            if last_g:
                gs_, gt_ = (last_g_key.split("|") + [""])[:2]
                self.last_graded = {"symbol": gs_, "tf": gt_,
                                    "result": last_g.get("result"),
                                    "ago_s": round(time.time() - last_g_ts, 1)}
            if last_row:
                symbol, tf = (last_key.split("|") + [""])[:2]
                self.last_settle = {"symbol": symbol, "tf": tf,
                                    "result": last_row.get("result"),
                                    "side": last_row.get("side"),
                                    "entry": last_row.get("entry")}

    def _newest_graded(self) -> dict:
        """Newest win/loss row across every key, computed from the live rows
        (live settles bump `totals` but never went through the load-time scan,
        so the cached value stayed empty)."""
        best, best_key, best_ts = None, "", -1.0
        for key, values in self.rows.items():
            for row in values:
                if row.get("result") not in ("win", "loss"):
                    continue
                stamp = _finite(row.get("ts")) or 0.0
                if stamp >= best_ts:
                    best, best_key, best_ts = row, key, stamp
        if best is None:
            return {}
        sym, tf = (best_key.split("|") + [""])[:2]
        return {"symbol": sym, "tf": tf, "result": best.get("result"),
                "ago_s": round(time.time() - best_ts, 1)}

    def save(self) -> bool:
        tmp = None
        with self._lock:
            try:
                directory = os.path.dirname(self.path) or "."
                os.makedirs(directory, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump({"rows": self.rows,
                               "outcomes": self.outcomes[-2000:]},
                              fh, allow_nan=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, self.path)
                return True
            except (OSError, TypeError, ValueError):
                if tmp:
                    try:
                        os.remove(tmp)
                    except OSError as _sexc:
                        _silence_rec("ledger:197", _sexc)
                return False

    def settle(self, symbol: str, tf: str, entry: float, settle_price: float,
               side: int, window_end: float | None = None,
               level_outcome: str | None = None, seeded: bool = False,
               conf: float | None = None, record_id: str | None = None,
               first_touch: str | None = None,
               barriers_available: bool | None = None,
               ambiguous: bool = False,
               persist: bool = True,
               votes: dict | None = None) -> dict:
        """Record one settlement; ``record_id`` makes inserts idempotent.

        ``persist=False`` is for bulk warm-history replay: rows are added
        in memory and written once by the caller (``save()``). Without it
        a 500-window replay performed 500 fsyncs and boot stalled.

        ``votes`` carries the per-subject readings (F1–F35) with the row so
        a hindsight regrade can grade every formula, not just the side.
        """
        entry_value, settle_value = _positive(entry), _positive(settle_price)
        try:
            side_value = int(side)
        except (TypeError, ValueError, OverflowError):
            side_value = 0
        side_value = 1 if side_value > 0 else (-1 if side_value < 0 else 0)
        if side_value == 0 or entry_value is None or settle_value is None:
            result = "skip"
        else:
            move = settle_value - entry_value
            result = ("loss" if move == 0.0 else
                      "win" if (move > 0) == (side_value > 0) else "loss")

        if (not isinstance(first_touch, str) or first_touch not in TOUCH_STATES):
            first_touch = (LEGACY_TOUCH.get(level_outcome)
                           if isinstance(level_outcome, str) else None)
        # Bug fixed 2026-11-26: the caller's intent must be preserved.
        #
        #   barriers_available is None  -> the caller does not use barriers at
        #       all (plain directional window grading). The SIGN of the price
        #       move IS the outcome; grade it. This is the historical path and
        #       the majority of settlements.
        #   barriers_available is False -> the caller is in the barrier world
        #       and explicitly reports that NO validated barrier was
        #       available. Then a first-touch outcome does not exist, and
        #       recording "win"/"loss" put a window the app could not grade
        #       into `stats()`, which grades every win/loss row. That moved
        #       the published win rate using data the contract says is absent.
        #
        # Only the explicit False is withheld; it is recorded as "ungraded",
        # which no win rate counts, while the price move stays on the row.
        barrier_mode = barriers_available is not None
        if barriers_available is None:
            barriers_available = first_touch in {
                "target", "stop", "neither", "ambiguous"}
        barriers_available = bool(barriers_available)
        if barrier_mode and not barriers_available:
            result = "ungraded"
        if not barriers_available:
            first_touch, ambiguous = "unavailable", False
        elif ambiguous or first_touch == "ambiguous":
            first_touch, ambiguous = "ambiguous", True
        elif first_touch is None:
            first_touch = "unavailable"
        else:
            ambiguous = False
        level_outcome = TOUCH_LABELS[first_touch]
        end_value = _finite(window_end)
        try:
            confidence = float(conf) if conf is not None else None
            if confidence is not None and not math.isfinite(confidence):
                confidence = None
        except (TypeError, ValueError, OverflowError):
            confidence = None
        rid = str(record_id)[:240] if record_id else None
        row = {
            "ts": time.time(), "window_end": end_value,
            "entry": round(entry_value, 6) if entry_value is not None else None,
            "settle": round(settle_value, 6) if settle_value is not None else None,
            "side": side_value, "result": result, "seeded": bool(seeded),
            "conf": round(confidence, 4) if confidence is not None else None,
            "level_outcome": str(level_outcome)[:40] if level_outcome else None,
            "first_touch": first_touch,
            "barriers_available": bool(barriers_available),
            "ambiguous": bool(ambiguous),
        }
        if rid:
            row["record_id"] = rid
        if isinstance(votes, dict) and votes:
            # guide §7.2: per-subject readings ride with the row so a
            # hindsight regrade can grade F1–F35, not just the side.
            row["votes"] = {str(k)[:16]: round(float(v), 4)
                            for k, v in votes.items()
                            if isinstance(v, (int, float))}
        key = self._key(str(symbol), str(tf))
        with self._lock:
            old_rows = list(self.rows.get(key, []))
            if rid:
                existing = next((saved for saved in old_rows
                                 if saved.get("record_id") == rid), None)
                if existing is not None:
                    return {**existing, "_duplicate": True, "_persisted": True}
            bucket = self.rows.setdefault(key, [])
            bucket.append(row)
            if len(bucket) > 500:
                del bucket[:-500]
            if not persist:
                self.settle_calls += 1
                self.last_settle_ts = row["ts"]
                self.last_settle = {"symbol": str(symbol), "tf": str(tf),
                                    "result": result, "side": side_value,
                                    "entry": row["entry"]}
                _bucket = self.totals_sim if is_sim_row(row) else self.totals
                _bucket[result] = _bucket.get(result, 0) + 1
                return {**row, "_persisted": True, "_deferred": True}
            if not self.save():
                self.rows[key] = old_rows
                if not old_rows:
                    self.rows.pop(key, None)
                return {**row, "_persisted": False}
            self.settle_calls += 1
            self.last_settle_ts = row["ts"]
            self.last_settle = {"symbol": str(symbol), "tf": str(tf),
                                "result": result, "side": side_value,
                                "entry": row["entry"]}
            _bucket = self.totals_sim if is_sim_row(row) else self.totals
            _bucket[result] = _bucket.get(result, 0) + 1
            return {**row, "_persisted": True}

    def record_outcome(self, *, symbol: str, tf: str, won: bool,
                       entry: float | None = None,
                       settle: float | None = None, side: int = 0,
                       source: str = "prediction_lock",
                       confidence: float | None = None,
                       bps: float | None = None,
                       record_id: str | None = None) -> dict:
        """Append one settled trade to the outcome log (Part 1.2).

        Idempotent on ``record_id`` (a crash-replay never double-counts),
        capped at 2000 rows in memory and persisted with the window
        buckets.  Deliberately does NOT touch ``rows``/``stats()``: the
        published per-cell win rates stay exactly what the certified
        window contract computes.
        """
        rid = str(record_id)[:240] if record_id else None
        with self._lock:
            if rid and any(r.get("record_id") == rid
                           for r in self.outcomes):
                return {"_duplicate": True, "record_id": rid}
            row = {
                "ts": time.time(), "symbol": str(symbol)[:16],
                "tf": str(tf)[:16], "result": "win" if won else "loss",
                "source": str(source)[:32],
                "entry": _finite(entry), "settle": _finite(settle),
                "side": int(side or 0),
                "conf": (round(float(confidence), 4)
                         if confidence is not None else None),
                "bps": _finite(bps),
            }
            if rid:
                row["record_id"] = rid
            self.outcomes.append(row)
            if len(self.outcomes) > 2000:
                del self.outcomes[:-2000]
            self.save()
            return row

    def outcome_stats(self) -> dict:
        """Rolling counters over the outcome log (live NN/UI feed)."""
        with self._lock:
            graded = [r for r in self.outcomes
                      if r.get("result") in ("win", "loss")]
            wins = sum(1 for r in graded if r.get("result") == "win")
            return {
                "n": len(graded), "wins": wins,
                "losses": len(graded) - wins,
                "hit_rate": round(wins / len(graded), 4) if graded else None,
                "last_ts": (graded[-1].get("ts") if graded else None),
            }

    def stats(self, symbol: str, tf: str) -> dict:
        all_rows = self.rows.get(self._key(symbol, tf), [])
        # SIM QUARANTINE: a synthetic-tape grade is stored and labelled but
        # never enters a published live rate (win %, expectancy, streaks).
        rows = [r for r in all_rows if not is_sim_row(r)]
        sim_rows = [r for r in all_rows if is_sim_row(r)]
        graded = [r for r in rows if r.get("result") in ("win", "loss")]
        wins = sum(r.get("result") == "win" for r in graded)
        losses = len(graded) - wins
        # "skip" and "ungraded" are BOTH non-grades, and both must be
        # visible. A row is written "ungraded" when the barriers were not
        # available (see settle() above); it is deliberately excluded from
        # the win rate but it is still a window that was CLOSED, and a
        # caller checking "was this window settled at all?" was reading
        # skipped == 0 next to a row that plainly existed. Counting them
        # together answers that question without touching the win rate.
        skipped = sum(r.get("result") in ("skip", "ungraded") for r in rows)
        skipped_reasons: dict[str, int] = {}
        for r in rows:
            if r.get("result") not in ("skip", "ungraded"):
                continue
            try:
                _sd = int(r.get("side") or 0)
            except (TypeError, ValueError):
                _sd = 0
            if r.get("reason"):
                rk = str(r.get("reason"))
            elif _sd == 0:
                rk = "no_directional_call"
            elif r.get("ambiguous"):
                rk = "ambiguous"
            elif r.get("barriers_available") is False or (r.get("tp") is None and r.get("sl") is None and r.get("first_touch") == "unavailable"):
                rk = "missing_barriers"
            elif r.get("settle") is None:
                rk = "no_bar"
            else:
                rk = str(r.get("first_touch") or "ungraded_other")
            skipped_reasons[rk] = skipped_reasons.get(rk, 0) + 1
        resolved = []
        touch_counts = {state: 0 for state in TOUCH_STATES}
        for row in rows:
            touch = row.get("first_touch")
            if not isinstance(touch, str) or touch not in TOUCH_STATES:
                legacy = row.get("level_outcome")
                touch = LEGACY_TOUCH.get(legacy) if isinstance(legacy, str) else None
            if touch in TOUCH_STATES:
                touch_counts[touch] += 1
            if touch in ("target", "stop"):
                resolved.append(touch)
        best = cur = 0
        for row in reversed(graded):
            if row.get("result") == "win":
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        n = len(graded)
        bps = []
        for row in graded:
            entry_value, settle_value = _positive(row.get("entry")), _positive(row.get("settle"))
            try:
                side_value = int(row.get("side") or 0)
            except (TypeError, ValueError, OverflowError):
                continue
            if entry_value and settle_value and side_value:
                bps.append(side_value * (settle_value / entry_value - 1) * 1e4)
        wins_bps = [value for value in bps if value > 0]
        loss_bps = [-value for value in bps if value < 0]
        target_first = resolved.count("target")
        # REGIME-SCOPED EXPECTANCY. The all-time mean describes the whole
        # tape history — after a feed/model fix that history no longer
        # describes the tape in front of us, and a single all-time number
        # kept the gate shut forever ("always NO TRADE"). Report both: the
        # recent window (last 60 settled) for the live gate, all-time for
        # context, each with its own n.
        recent = bps[-60:]
        return {
            "exp_bps": round(sum(bps) / len(bps), 2) if bps else None,
            "exp_bps_recent": (round(sum(recent) / len(recent), 2)
                               if recent else None),
            "exp_n_recent": len(recent),
            "exp_sd_recent": (round((sum((x - sum(recent) / len(recent)) ** 2
                                        for x in recent) / len(recent)) ** 0.5, 2)
                              if len(recent) > 1 else None),
            "exp_n_all": len(bps),
            "payoff": (round((sum(wins_bps) / len(wins_bps)) /
                             (sum(loss_bps) / len(loss_bps)), 3)
                       if wins_bps and loss_bps else None),
            "tp_first_n": len(resolved),
            "tp_first_pct": round(target_first / len(resolved), 4)
                             if resolved else None,
            # Decision A3: dual honest grading — barrier-only WR vs full MTM expiry return
            "barrier_n": len(resolved),
            "barrier_wr": round(target_first / len(resolved), 4) if resolved else None,
            "mtm_n": len(bps),
            "mtm_wr": round(sum(1 for b in bps if b > 0) / len(bps), 4) if bps else None,
            "mtm_mean_bp": round(sum(bps) / len(bps), 2) if bps else None,
            "time_expiry_n": touch_counts.get("neither", 0),
            "time_expiry_pct": round(touch_counts.get("neither", 0) / max(1, n), 4) if n else None,
            "first_touch": touch_counts,
            "n": n, "wins": wins, "losses": losses,
            "ties": 0, "seeded": sum(bool(r.get("seeded")) for r in rows),
            "skipped": skipped,
            "skipped_reasons": skipped_reasons,
            "sim_rows": len(sim_rows),
            "sim_graded": sum(r.get("result") in ("win", "loss")
                              for r in sim_rows),
            "rate": round(wins / n, 4) if n else None,
            "enough": n >= MIN_N_RATE,
            "streak": cur, "best_streak": best,
            "last20": [r.get("result") for r in graded[-20:]],
        }

    def pooled(self, tf: str) -> dict:
        wins = losses = skipped = 0
        sim_rows = 0
        for key, rows in self.rows.items():
            if not key.endswith(f"|{tf}"):
                continue
            for row in rows:
                if is_sim_row(row):        # SIM QUARANTINE — live rates only
                    sim_rows += 1
                    continue
                if row.get("result") == "win":
                    wins += 1
                elif row.get("result") == "loss":
                    losses += 1
                else:
                    skipped += 1
        n = wins + losses
        return {"n": n, "wins": wins, "losses": losses, "skipped": skipped,
                "rate": round(wins / n, 4) if n else None,
                "enough": n >= MIN_N_RATE,
                "sim_rows": sim_rows}

    def reconciled_totals(self) -> dict:
        """ONE self-consistent pass over the rows that exist NOW.

        The history header used to print the cumulative counters (``totals``,
        ``settle_calls``) next to per-row counts. Those drift apart whenever
        old rows are trimmed out of a bucket (the cumulative counter keeps
        counting the trimmed rows) or when in-memory "ungraded" rows hide a
        fourth bucket key the header did not print — the user-visible symptom
        was ``144W/126L/0skip · 182 settles`` where 144 + 126 ≠ 182 and
        nobody could say which number was wrong. Every number returned here
        is computed from the SAME rows: win + loss + skip + ungraded ==
        rows (the LIVE block), always. The SIM-quarantined block is split
        out under ``sim``/``sim_rows``, and the all-families lifetime
        counter is labelled ``settled_lifetime``.
        """
        with self._lock:
            live = {"win": 0, "loss": 0, "skip": 0, "ungraded": 0}
            sim = {"win": 0, "loss": 0, "skip": 0, "ungraded": 0}
            rows_n = 0
            for values in self.rows.values():
                for row in values:
                    bucket = sim if is_sim_row(row) else live
                    result = row.get("result") or "skip"
                    if result not in bucket:
                        result = "skip"
                    bucket[result] += 1
                    rows_n += 1
            out = dict(live)
            out.update({
                # LIVE rows only — the top-level buckets sum to this
                "rows": sum(live.values()),
                "settled_lifetime": int(self.settle_calls),
                "sim": dict(sim),
                "sim_rows": sum(sim.values()),
            })
            return out

    def api_payload(self, symbols: list[str], tfs: list[str]) -> dict:
        per = {f"{symbol}|{tf}": self.stats(symbol, tf)
               for symbol in symbols for tf in tfs}
        pooled = {tf: self.pooled(tf) for tf in tfs}
        rows_total = sum(len(values) for values in self.rows.values())
        # A zero here is a FACT, not a neutral default: the MIND panel printed
        # "0 graded outcomes / not enough settled calls" and "0 settlements"
        # with no reason, which reads as "the app is broken" when it can also
        # mean "this process has not reached its first boundary yet". Name the
        # cause so zero is never unexplained (user report, §40).
        if rows_total:
            why_zero = ""
        elif not self.last_settle_ts:
            why_zero = ("no window has reached its boundary in THIS process "
                        "yet — the ledger is filled at the first settle, or "
                        "by the 24h warm-history seed on the History tab")
        else:
            why_zero = ("a settle ran but wrote no gradable row — see "
                        "ledger.settle_calls and the skip reasons")
        return {"per": per, "pooled": pooled, "min_n": MIN_N_RATE,
                "rule": "strict sign · tie = loss · skips never count as wins",
                "why_empty": why_zero,
                "settle_calls": self.settle_calls,
                "last_settle_ago_s": (round(time.time() - self.last_settle_ts, 1)
                                      if self.last_settle_ts else None),
                "last_settle": self.last_settle,
                "last_graded": self._newest_graded(),
                # ONE self-consistent pass (live + SIM-quarantined split) —
                # the cumulative `totals`/`settle_calls` drift apart under
                # bucket trimming and hid a fourth (ungraded) key.
                "totals": self.reconciled_totals(),
                "rows_total": rows_total}


# ══════════════════════════════════════════════════════════════════════
# guide §7.2 — hindsight regrade
#
# Seeded rows were written before the grading rules were unified, so a
# row could keep a stale `result`/`level_outcome` forever. A regrade
# recomputes every row from its own arithmetic (side vs settle), tallies
# all 41 subjects (F1–F35 + the six module lanes) and reports every
# correction it made instead of silently rewriting history.
# ══════════════════════════════════════════════════════════════════════
MODULE_SUBJECTS = ("BRAIN", "EMOTION", "PHYSICS", "NEWS", "HEDGE", "TRACER")


def _row_result(entry, settle, side) -> str:
    e, s = _positive(entry), _positive(settle)
    side = 1 if (side or 0) > 0 else (-1 if (side or 0) < 0 else 0)
    if side == 0 or e is None or s is None:
        return "skip"
    move = s - e
    if move == 0.0:
        return "loss"
    return "win" if (move > 0) == (side > 0) else "loss"


def hindsight_regrade(self, min_conf: float | None = None) -> dict:
    """Re-grade every settled row; returns per-subject tallies.

    Subject rows are F1–F35 (from `row["votes"]` when the seeder stored
    them) and the six module lanes (BRAIN/EMOTION/PHYSICS/NEWS/HEDGE/
    TRACER). A subject with no stored vote reports n=0 and says why —
    the panel must never print a fabricated 0.0 % win rate."""
    out: dict = {"rows": 0, "regraded": 0, "changed": 0, "scanned": 0,
                 "subjects": {}, "vintage": time.time()}
    for fid in range(1, 36):
        out["subjects"][f"F{fid}"] = {"n": 0, "hits": 0, "hit_rate": None,
                                      "why": "no stored vote for this row set"}
    for name in MODULE_SUBJECTS:
        out["subjects"][name] = {"n": 0, "hits": 0, "hit_rate": None,
                                 "why": "module lane not stored per row"}
    with self._lock:
        for key, rows in list(self.rows.items()):
            for row in rows:
                out["scanned"] += 1
                new_result = _row_result(row.get("entry"), row.get("settle"),
                                         row.get("side"))
                if new_result in ("win", "loss"):
                    out["rows"] += 1
                if new_result != row.get("result"):
                    row["result"] = new_result
                    row["regraded_at"] = time.time()
                    out["changed"] += 1
                touch = row.get("first_touch")
                if isinstance(touch, str) and touch in TOUCH_STATES:
                    row["level_outcome"] = TOUCH_LABELS[touch]
                if min_conf is not None:
                    try:
                        if float(row.get("conf") or 0.0) < float(min_conf):
                            continue
                    except (TypeError, ValueError):
                        continue
                out["regraded"] += 1
                votes = row.get("votes")
                if not isinstance(votes, dict):
                    continue
                for sid, val in votes.items():
                    try:
                        v = float(val)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(v) or abs(v) < 1e-9:
                        continue
                    lane = out["subjects"].get(str(sid))
                    if lane is None:
                        lane = out["subjects"][str(sid)] = {
                            "n": 0, "hits": 0, "hit_rate": None, "why": None}
                    if lane.get("why"):
                        lane["why"] = None
                    lane["n"] += 1
                    if (v > 0 and new_result == "win") or \
                       (v < 0 and new_result == "loss"):
                        lane["hits"] += 1
    for lane in out["subjects"].values():
        if lane["n"]:
            lane["hit_rate"] = round(lane["hits"] / lane["n"], 4)
    graded = [s for s in out["subjects"].values() if s["n"]]
    out["subjects_graded"] = len(graded)
    out["subjects_total"] = len(out["subjects"])
    self.save()
    return out


SettlementLedger.hindsight_regrade = hindsight_regrade


Ledger = SettlementLedger        # compatibility alias
