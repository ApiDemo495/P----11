"""Full-app diagnostic report exporter (downloadable audit bundle).

One tap on a phone downloads a single Markdown (default) or JSON file
containing EVERY tab's authoritative backend state: the final trade
contract with its exact confidence chain, all 44 formulas,
all 22 emotion channels, all 22 physics mechanisms, every news
headline, the full price-action event log, brain/agents/mind state,
every matrix, the system/data-store/venue rows and the recent runtime
log — plus a 12-point automated contradiction self-audit (§2).

Design rules (the report must never be the thing that lies):
  * Pull only from authoritative backend state — engine results,
    payload builders and status functions. Nothing is recomputed
    except pure derivations that are labelled as such.
  * Every section degrades to an honest "unavailable: <reason>" block
    instead of raising; a 0-bars OFFLINE boot still exports cleanly.
  * Secrets never leave: explicit allowlists for settings/env, plus a
    regex scrubber over the final document (audit check A12 counts
    what the scrubber had to remove BEFORE removal).
  * Pure stdlib + existing app modules. No new deps, no subprocess
    fan-out beyond two git probes, target generation well under 1 s
    on already-published state (heavy builders get time budgets and
    honest "withheld" notes instead of silent stalls).
"""
from __future__ import annotations

import collections
import json
import logging
import os
import re
import subprocess
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .report_audit import _check as _check
from .report_audit import _close as _close
from .report_audit import run_self_audit as run_self_audit
from .report_common import _SECRET_PATTERNS as _SECRET_PATTERNS
from .report_common import _SYMBOLS as _SYMBOLS
from .report_common import _TFS as _TFS
from .report_common import _num as _num
from .report_common import count_secrets as count_secrets
from .report_common import finite as finite
from .report_common import scrub_obj as scrub_obj
from .report_common import scrub_text as scrub_text
from .report_format import _cell_md as _cell_md
from .report_format import _json_block as _json_block
from .report_format import _kv as _kv
from .report_format import _table as _table
from .report_format import render_final as render_final
from .report_format import render_json as render_json
from .report_format import render_markdown as render_markdown
from .silence import record as _silence_rec

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "data" / "reports"
KEEP_NEWEST = 10
IST = timezone(timedelta(hours=5, minutes=30))

from .config import TIMEFRAMES as _CANON_TIMEFRAMES

TF_MINUTES: dict[str, int] = {k: int(v["minutes"]) for k, v in _CANON_TIMEFRAMES.items()}


# --------------------------------------------------------------------------
# §11 runtime-log ring buffer (installed by app/main.py at boot)
# --------------------------------------------------------------------------
class _RingHandler(logging.Handler):
    """Keeps the last 50 WARNING+ records (formatted, traceback-ready)."""

    def __init__(self, maxlen: int = 50) -> None:
        super().__init__(level=logging.WARNING)
        self.records: collections.deque = collections.deque(maxlen=maxlen)
        self.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append(self.format(record))
        except Exception as _sexc:
            _silence_rec("report_export:133", _sexc)


LOG_HANDLER = _RingHandler()


def install_log_ring() -> _RingHandler:
    """Attach the ring handler to the root logger exactly once."""
    root = logging.getLogger()
    if not any(isinstance(h, _RingHandler) for h in root.handlers):
        root.addHandler(LOG_HANDLER)
    return LOG_HANDLER


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _utc_ist(ts: float) -> tuple[str, str]:
    dt = datetime.fromtimestamp(float(ts), tz=UTC)
    return (dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
            dt.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST"))



def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=str(REPO_ROOT), capture_output=True,
            text=True, timeout=5, check=False)
        txt = (out.stdout or "").strip()
        return txt or None
    except Exception:
        return None


def _res(eng: Any, sym: str, tf: str) -> dict:
    found: dict = {}
    for store_name in ("last_result", "display_systems"):
        store = getattr(eng, store_name, None) or {}
        got = store.get((sym, tf)) if isinstance(store, dict) else None
        if not got:
            continue
        if not found:
            found = got
        # prefer the pass carrying a breakdown component list — a slim
        # preview pass can otherwise shadow the full display copy
        if ((got.get("breakdown") or {}).get("components")):
            return got
    return found


def _cycle(eng: Any, sym: str, tf: str) -> Any:
    cycles = getattr(eng, "cycles", None) or {}
    return cycles.get((sym, tf)) if isinstance(cycles, dict) else None


def _cell(snapshot: Any, sym: str, tf: str) -> dict | None:
    if not isinstance(snapshot, dict):
        return None
    cell = (((snapshot.get("assets") or {}).get(sym) or {})
            .get("tfs") or {}).get(tf)
    return cell if isinstance(cell, dict) else None


def _feed_stats(eng: Any) -> dict:
    feed = getattr(eng, "feed", None)
    try:
        st = feed.stats() if feed is not None and callable(
            getattr(feed, "stats", None)) else {}
        return st if isinstance(st, dict) else {}
    except Exception:
        return {}


def _data_mode(eng: Any, stats: dict) -> tuple[str | None, str | None]:
    mode = stats.get("data_mode")
    reason = stats.get("data_mode_reason")
    if not mode:
        fn = getattr(getattr(eng, "feed", None), "data_mode_state", None)
        if callable(fn):
            try:
                dm = fn() or {}
                mode = mode or dm.get("mode")
                reason = reason or dm.get("reason")
            except Exception as _sexc:
                _silence_rec("report_export:225", _sexc)
    return (str(mode) if mode else None,
            str(reason) if reason else None)


def _transport(stats: dict) -> str:
    tr = stats.get("transport")
    if tr:
        return str(tr)
    if stats.get("provider") or stats.get("active_venue"):
        return "WS (derived: live provider, stats carries no transport field)"
    return "none — no live venue this pass"


def _last_tick_phrase(stats: dict) -> str:
    age = _num(stats.get("real_age_s"))
    if age is None:
        age = _num(stats.get("last_delivery_age_s"))
    if age is None:
        return "never"
    return f"{int(age)}s ago"


def _lazy_main() -> Any | None:
    try:
        from . import main as _m
        return _m
    except Exception:
        return None


def _is_main_engine(eng: Any) -> bool:
    m = _lazy_main()
    return bool(m is not None and getattr(m, "engine", None) is eng)


def _bounded_call(fn, timeout_s: float, ref: Any) -> Any:
    """Run ``fn()`` in a worker thread with a hard wall-clock budget."""
    import concurrent.futures as _cf
    ex = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="report")
    try:
        return ex.submit(fn).result(timeout=timeout_s)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def _why(eng: Any, view: str, sym: str, tf: str) -> dict:
    """Deterministic WHY readout (explainer.fallback) + its ctx numbers.

    The explainer's LLM path is deliberately NOT consulted: a report
    must be byte-reproducible from backend state, and the fallback is
    built from the engine's own numbers. The ctx dict is kept because
    audit A1 compares lock geometry across views from these numbers.
    """
    out: dict[str, Any] = {"available": False, "text": None, "ctx": None}
    ctx_fn = getattr(eng, "explain_ctx", None)
    if not callable(ctx_fn):
        out["error"] = "engine has no explain_ctx()"
        return out
    try:
        ctx = ctx_fn(view, sym, tf) or {}
    except Exception as exc:
        out["error"] = f"explain_ctx failed: {exc!r}"
        return out
    out["ctx"] = {k: ctx.get(k) for k in
                  ("entry", "tp", "sl", "tps", "direction", "confidence",
                   "cci_raw", "cci_adjusted", "signal", "issued")}
    try:
        from . import explainer
        text = explainer.fallback(view, sym, tf, ctx)
        out["text"] = str(text) if text else None
        out["available"] = bool(text)
    except Exception as exc:
        out["error"] = f"explainer.fallback failed: {exc!r}"
    return out


def _ladder_levels(entry: float | None, direction: int,
                     tp: float | None, tf: str) -> list[dict]:
    """TP1..TP4 via the app's own contracts.build_ladder (labelled)."""
    if entry is None or tp is None or not direction:
        return []
    try:
        from .contracts import build_ladder
        mins = [15, 30, 45, TF_MINUTES.get(tf, 60)]
        return build_ladder(entry, direction, tp, mins) or []
    except Exception:
        return []


def _tf_minutes(tf: str) -> int:
    return TF_MINUTES.get(tf, 60)


# --------------------------------------------------------------------------
# §0 header & runtime metadata
# --------------------------------------------------------------------------
def _section_0(eng: Any, sym: str, tf: str, scope: str,
               snapshot: Any, fresh: dict | None, cell: dict | None,
               lock_id: str) -> dict:
    now = time.time()
    utc_s, ist_s = _utc_ist(now)
    stats = _feed_stats(eng)
    mode, reason = _data_mode(eng, stats)
    timings: dict[str, Any] = {}
    uptime = None
    m = _lazy_main()
    if m is not None and _is_main_engine(eng):
        boot = getattr(m, "_BOOT_TS", None)
        if boot:
            uptime = round(now - float(boot), 1)
        lag = getattr(m, "_loop_lag", None)
        if isinstance(lag, dict):
            timings["loop_lag_s"] = lag.get("s")
    if uptime is None:
        for attr in ("_started_at", "started_at", "_t0"):
            v = getattr(eng, attr, None)
            if _num(v) is not None:
                uptime = round(now - float(v), 1)
                break
    timings["uptime_s"] = uptime
    for key, names in (
            ("grc_ms", ("last_grc_ms", "grc_ms")),
            ("snapshot_ms", ("last_snapshot_ms", "snapshot_ms"))):
        for n in names:
            v = _num(getattr(eng, n, None))
            if v is not None:
                timings[key] = v
                break
    last_grc = _num(getattr(eng, "last_grc", None))
    timings["last_fired_age_s"] = (
        round(now - last_grc, 1) if last_grc else None)
    version = None
    grc_id = None
    if isinstance(snapshot, dict):
        version = snapshot.get("state_version")
        grc_id = (snapshot.get("grc") or {}).get("id")
    if version is None:
        version = getattr(eng, "_state_version", None)
    return {
        "exported_at_utc": utc_s,
        "exported_at_ist": ist_s,
        "exported_at_epoch": round(now, 3),
        "git_commit": _git("rev-parse", "--short", "HEAD") or "unknown",
        "git_branch": _git("branch", "--show-current") or "unknown",
        "asset": sym,
        "tf": tf,
        "scope": scope,
        "data_mode": mode,
        "data_mode_reason": reason,
        "active_venue": stats.get("active_venue") or stats.get("provider"),
        "transport": _transport(stats),
        "last_tick": _last_tick_phrase(stats),
        "analysis_run_id": (
            f"state_version={version} grc={grc_id}"
            if version is not None else "unavailable"),
        "lock_id": lock_id,
        "timings": timings,
        "fresh_compute": fresh or {"triggered": False},
        "generation_ms": None,   # filled by render_final()
        "bytes": None,           # filled by render_final()
        "self_audit_summary": None,  # filled after the audit runs
    }


# --------------------------------------------------------------------------
# §1 final result & trade contract
# --------------------------------------------------------------------------
def _lock_block(eng: Any, sym: str, tf: str, cell: dict | None,
                res: dict, ctx_tps: list | None) -> dict:
    cyc = _cycle(eng, sym, tf)
    canon = (cell or {}).get("canonical") or getattr(cyc, "canonical", {}) \
        or {}
    entry = _num((cell or {}).get("entry")) or _num(canon.get("entry"))
    tp4 = _num((cell or {}).get("tp")) or _num(canon.get("tp"))
    sl = _num((cell or {}).get("sl")) or _num(canon.get("sl"))
    direction = int((cell or {}).get("direction")
                    or getattr(cyc, "direction", 0) or res.get("direction")
                    or 0)
    if entry is None:
        entry = _num(res.get("entry"))
    # TP1..TP3: canonical contract first, else locked targets, else a
    # labelled derivation through the app's own ladder fractions.
    levels: dict[str, Any] = {}
    targets = (cell or {}).get("targets") or []
    tset = {int(t.get("k")): _num(t.get("level"))
            for t in targets if isinstance(t, dict) and t.get("k")}
    for k in (1, 2, 3):
        lv = _num(canon.get(f"tp{k}")) or tset.get(k)
        if lv is None and ctx_tps:
            for t in ctx_tps:
                if isinstance(t, dict) and int(t.get("k") or 0) == k:
                    lv = _num(t.get("level"))
                    break
        levels[f"tp{k}"] = lv
    if tp4 is None and ctx_tps:
        for t in ctx_tps:
            if isinstance(t, dict) and int(t.get("k") or 0) == 4:
                tp4 = _num(t.get("level"))
    derived = False
    if (levels["tp1"] is None or levels["tp2"] is None
            or levels["tp3"] is None) and entry and tp4 and direction:
        lad = _ladder_levels(entry, direction, tp4, tf)
        if lad:
            derived = True
            for row in lad:
                levels[f"tp{row['k']}"] = row["level"]
    lock_id = (getattr(cyc, "lock_id", None)
               or (cell or {}).get("contract_id")
               or canon.get("id") or "NO LOCK")
    minutes = TF_MINUTES.get(tf, 60)
    ratio4 = ratio1 = None
    contract_text = interim_text = None
    if entry and sl and tp4 and direction:
        risk = abs(entry - sl)
        if risk > 0:
            ratio4 = round(abs(tp4 - entry) / risk, 4)
            contract_text = (f"CONTRACT ratio TP4 ({minutes}m):SL "
                             f"= {ratio4:.2f}")
    if entry and sl and levels.get("tp1") and direction:
        risk = abs(entry - sl)
        if risk > 0:
            ratio1 = round(abs(levels["tp1"] - entry) / risk, 4)
            interim_text = f"TP1 (10m) interim R = {ratio1:.2f}"
    expiry_ts = _num((cell or {}).get("cycle_end")) \
        or _num(getattr(cyc, "cycle_end", None))
    exp_utc, exp_ist = _utc_ist(expiry_ts) if expiry_ts else (None, None)
    printed_ratio = _num((cell or {}).get("ratio")) \
        or _num(canon.get("ratio"))
    return {
        "lock_id": lock_id,
        "entry": entry,
        "sl": sl,
        "tp1": levels["tp1"], "tp2": levels["tp2"], "tp3": levels["tp3"],
        "tp4": tp4,
        "tp_levels_source": ("derived via contracts.build_ladder "
                             "(same fractions as the rungs)"
                             if derived else
                             "published contract/targets on the card"),
        "direction": direction,
        "contract_ratio_tp4": ratio4,
        "contract_ratio_text": contract_text,
        "tp1_interim_r": ratio1,
        "tp1_interim_text": interim_text,
        "printed_ratio": printed_ratio,
        "expiry_utc": exp_utc,
        "expiry_ist": exp_ist,
        "canonical": canon or None,
        "prediction_lock": (cell or {}).get("prediction_lock")
        or getattr(cyc, "prediction_lock", None),
    }


def _sizing_block(eng: Any, lock: dict) -> dict:
    equity = risk_pct = None
    source = "unavailable"
    try:
        from .trading import load_cfg
        cfg = load_cfg() or {}
        equity = _num(cfg.get("equity_usdt"))
        risk_pct = _num(cfg.get("risk_pct"))
        if equity is not None or risk_pct is not None:
            source = "app.trading config (load_cfg)"
    except Exception as _sexc:
        _silence_rec("report_export:489", _sexc)
    if equity is None:
        equity = _num(getattr(eng, "equity_usdt", None))
    entry, sl = lock.get("entry"), lock.get("sl")
    stop_distance = (round(abs(entry - sl), 8)
                     if entry is not None and sl is not None else None)
    risk_amount = size = None
    if equity is not None and risk_pct is not None:
        risk_amount = round(equity * risk_pct / 100.0, 8)
        if stop_distance:
            size = round(risk_amount / stop_distance, 8)
    return {
        "equity_usdt": equity,
        "risk_pct": risk_pct,
        "sizing_source": source,
        "stop_distance": stop_distance,
        "stop_distance_source": ("derived |entry − SL| from the published "
                                 "contract" if stop_distance is not None
                                 else "no published entry/SL pair"),
        "risk_amount": risk_amount,
        "size": size,
        "size_source": ("derived equity × risk% / stop_distance"
                        if size is not None else
                        "not computable — equity/risk% or stop missing"),
    }


def _section_1(eng: Any, sym: str, tf: str, scope: str,
               snapshot: Any, res: dict, cell: dict | None,
               lock: dict) -> dict:
    direction = lock.get("direction") or 0
    badge = (cell or {}).get("verdict") or res.get("verdict")
    side_label = ("BUY" if direction > 0 else
                  "SELL" if direction < 0 else "FLAT")
    verdict = "NO CALL" if badge == "NO CALL" else side_label
    # NO-DATA pass (audit Bug 2, merged Phase-1): the source gates set
    # direction 0 + confidence 0.0, but the display layer still shipped
    # the arithmetic behind a phantom 0.7865 (base/final/chain/breakdown)
    # and the window expiry that implies a call exists. On an
    # unmeasured tape §1 prints NO DATA and none of that machinery.
    no_data = (bool(res.get("insufficient_data"))
               or str(res.get("direction_source") or "") == "no-data"
               or bool((cell or {}).get("insufficient_data")))
    if no_data:
        verdict = "NO DATA"
        side_label = "FLAT"
        lock = {**lock, "expiry_utc": None, "expiry_ist": None}
    abstention = "OFF [Continuous]"
    try:
        st = (getattr(eng.agents, "settings", None) or {})
        if st.get("abstention_enabled"):
            abstention = "ON"
    except Exception as _sexc:
        _silence_rec("report_export:542", _sexc)
    bd = res.get("breakdown") or {}
    chain = [] if no_data else (res.get("confidence_chain") or [])
    # live ticker strip (all 5 assets, off the snapshot when available)
    ticker: dict[str, Any] = {}
    assets = (snapshot or {}).get("assets") or {}
    for s in _SYMBOLS:
        a = assets.get(s) or {}
        price = _num(a.get("price"))
        if price is None:
            try:
                price = _num((eng.feed.prices() or {}).get(s))
            except Exception:
                price = None
        ticker[s] = {"price": price, "mode": a.get("mode")}
    tf_rows = []
    for t in _TFS:
        c2 = _cell(snapshot, sym, t)
        r2 = _res(eng, sym, t)
        cyc2 = _cycle(eng, sym, t)
        d2 = int((c2 or {}).get("direction")
                 or getattr(cyc2, "direction", 0)
                 or r2.get("direction") or 0)
        _nd2 = (bool((r2 or {}).get("insufficient_data"))
                or str((r2 or {}).get("direction_source") or "") == "no-data"
                or bool((c2 or {}).get("insufficient_data")))
        _dl = getattr(cyc2, "deadline", None) or (c2 or {}).get("deadline") or (r2 or {}).get("deadline")
        _exp_utc = None
        if _dl:
            try:
                import datetime as _dt
                _exp_utc = _dt.datetime.fromtimestamp(float(_dl), _dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
            except Exception:
                _exp_utc = None
        _status = ("NO DATA" if _nd2 else
                   ("LOCKED" if (getattr(cyc2, "lock_id", None) or (c2 or {}).get("contract_id")) else
                    ("ARMED" if d2 != 0 else "WAIT")))
        tf_rows.append({
            "tf": t, "minutes": TF_MINUTES.get(t),
            "direction": 0 if _nd2 else d2,
            "side": ("NO DATA" if _nd2 else
                     "BUY" if d2 > 0 else "SELL" if d2 < 0 else "FLAT"),
            "verdict": ("NO DATA" if _nd2 else
                        (c2 or {}).get("verdict") or r2.get("verdict")),
            "confidence": _num((c2 or {}).get("confidence"))
            or _num(r2.get("confidence")),
            "tier": (c2 or {}).get("tier") or getattr(cyc2, "tier", None)
            or r2.get("tier"),
            "entry": None if _nd2 else _num((c2 or {}).get("entry")),
            "tp": None if _nd2 else _num((c2 or {}).get("tp")),
            "sl": None if _nd2 else _num((c2 or {}).get("sl")),
            "expiry_utc": _exp_utc,
            "status": _status,
            "lock_id": ("NO LOCK" if _nd2 else
                        getattr(cyc2, "lock_id", None)
                        or (c2 or {}).get("contract_id") or "NO LOCK"),
        })
    out: dict[str, Any] = {
        "available": bool(res or cell),
        "side_check": (cell or {}).get("side_check"),
        "window_tape": (cell or {}).get("window_tape"),
        "levels_trusted": (cell or {}).get("levels_trusted"),
        "levels_trust_note": (cell or {}).get("levels_trust_note"),
        "verdict": verdict,
        "side": side_label,
        "badge_verdict": badge,
        "tier": (cell or {}).get("tier") or res.get("tier"),
        "abstention_mode": abstention,
        # the source gate publishes 0.0 on an unmeasured tape; that is
        # the honest number and it prints as-is (never the 0.7865 the
        # pre-gate arithmetic produced)
        "confidence": _num(res.get("confidence"))
        or _num((cell or {}).get("confidence")),
        "lock_snapshot": lock,
        "confidence_chain": chain,
        "conf_trace": None if no_data else res.get("conf_trace"),
        # base/final/breakdown describe the arithmetic behind a call —
        # on NO DATA there was no call, so there is nothing to reconcile
        "base_confidence": (None if no_data else
                            _num(bd.get("base_confidence"))
                            or _num(res.get("base_confidence"))),
        "final_confidence": (None if no_data else
                             _num(bd.get("final_confidence"))
                             or _num(res.get("confidence"))),
        "breakdown_multipliers": (None if no_data
                                  else bd.get("multipliers")),
        "penalty": None if no_data else bd.get("penalty"),
        "penalty_capped": None if no_data else bd.get("penalty_capped"),
        "floor": None if no_data else bd.get("floor"),
        "no_data": no_data,
        "no_data_reason": (str(res.get("issue_note") or "")
                           if no_data else None),
        "sizing": _sizing_block(eng, lock),
        "ticker_strip": ticker,
        "tf_rows": tf_rows,
    }
    if scope == "all":
        matrix = []
        for s in _SYMBOLS:
            for t in _TFS:
                cs = _cell(snapshot, s, t)
                rs = _res(eng, s, t)
                cys = _cycle(eng, s, t)
                ds = int((cs or {}).get("direction")
                         or getattr(cys, "direction", 0)
                         or rs.get("direction") or 0)
                matrix.append({
                    "asset": s, "tf": t,
                    "side": ("BUY" if ds > 0 else
                             "SELL" if ds < 0 else "FLAT"),
                    "verdict": (cs or {}).get("verdict"),
                    "confidence": _num((cs or {}).get("confidence"))
                    or _num(rs.get("confidence")),
                    "entry": _num((cs or {}).get("entry")),
                    "tp": _num((cs or {}).get("tp")),
                    "sl": _num((cs or {}).get("sl")),
                    "lock_id": getattr(cys, "lock_id", None)
                    or (cs or {}).get("contract_id") or "NO LOCK",
                })
        out["all_assets_matrix"] = matrix
    return out


# --------------------------------------------------------------------------
# §3 formulas (F1–F44 + F21 CCI)
# --------------------------------------------------------------------------
def _formula_domain(fid: int, fn: Any) -> str:
    mod = getattr(fn, "__module__", "") or ""
    return mod.rsplit(".", 1)[-1] or "core"


def _section_3(eng: Any, sym: str, tf: str, res: dict,
               why_formulas: dict) -> dict:
    from .formulas import FORMULA_FUNCTIONS, FORMULA_NAMES
    try:
        from .formulas.trace import DOUBLE_CHECK
    except Exception:
        DOUBLE_CHECK = {}
    traces: dict[str, Any] = {}
    fn = getattr(eng, "formula_traces_payload", None)
    if callable(fn):
        try:
            traces = {str(k): v for k, v in (fn(sym, tf) or {}).items()}
        except Exception:
            traces = {}
    if not traces:
        lt = getattr(eng, "last_traces", None) or {}
        raw_t = lt.get((sym, tf)) if isinstance(lt, dict) else None
        traces = {str(k): v for k, v in (raw_t or {}).items()}
    bd = res.get("breakdown") or {}
    comps = {str(c.get("id")): c for c in (bd.get("components") or [])
             if isinstance(c, dict)}
    raws = {str(k): v for k, v in (res.get("raw") or {}).items()}
    adj = {str(k): v for k, v in (res.get("adj") or {}).items()}
    if not raws:
        disp = (getattr(eng, "display_formulas", None) or {}).get((sym, tf))
        if isinstance(disp, dict):
            raws = disp.get("raw") or {}
            adj = disp.get("adj") or {}
    weights: dict[str, Any] = {}
    cw = getattr(getattr(eng, "cci", None), "get_weights", None)
    if callable(cw):
        try:
            weights = {str(k): v for k, v in (cw(sym, tf) or {}).items()}
        except Exception:
            weights = {}
    acc_rings: dict[str, Any] = {}
    fh = getattr(eng, "formula_history", None)
    if callable(fh):
        try:
            acc_rings = (fh(sym, tf) or {}).get("core_accuracy") or {}
        except Exception:
            acc_rings = {}
    # per-TF raw readings (the per-formula P(up) these engines publish;
    # forward probabilities live at cell level and ship in the F21 block)
    per_tf_raw: dict[int, dict[str, Any]] = {}
    for t in _TFS:
        r_t = res if t == tf else _res(eng, sym, t)
        rt = {str(k): v for k, v in (r_t.get("raw") or {}).items()}
        at = {str(k): v for k, v in (r_t.get("adj") or {}).items()}
        for fid in range(1, 45):
            per_tf_raw.setdefault(fid, {})[t] = {
                "raw": rt.get(str(fid)), "adj": at.get(str(fid))}
    rows = []
    for fid in range(1, 45):
        tr = traces.get(str(fid)) if isinstance(traces, dict) else None
        tr = tr if isinstance(tr, dict) else {}
        comp = comps.get(str(fid)) or {}
        dc = tr.get("double_check") if isinstance(
            tr.get("double_check"), dict) else {}
        ring = acc_rings.get(str(fid)) if isinstance(acc_rings, dict) \
            else None
        acc_last = None
        if isinstance(ring, (list, tuple)) and ring:
            acc_last = _num(ring[-1])
        zero_reason = tr.get("zero_reason")
        if fid == 21:
            zero_reason = zero_reason or (
                "F21 is the CCI combiner itself — see the F21 summary "
                "above; it has no trace row by design")
        rows.append({
            "id": fid,
            "name": FORMULA_NAMES.get(fid, f"F{fid}"),
            "domain": _formula_domain(fid, FORMULA_FUNCTIONS.get(fid)),
            "expression": DOUBLE_CHECK.get(fid) or dc.get("identity"),
            "raw": _num(raws.get(str(fid))) if fid != 21
            else _num(res.get("cci_raw")),
            "bgn_adj": _num(adj.get(str(fid))) if fid != 21
            else _num(res.get("cci_adjusted")),
            "weight": _num(comp.get("weight"))
            if comp.get("weight") is not None
            else _num(weights.get(str(fid))),
            "contribution": _num(comp.get("contribution")),
            "tick": dc.get("label"),
            "verified": dc.get("ok"),
            "bars_span": tr.get("span"),
            "compute_us": tr.get("us"),
            "z": None,
            "z_note": "per-formula z not published by the trace payload",
            "accuracy_last": acc_last,
            "accuracy_source": ("formula_history core_accuracy ring, "
                                "last sample" if acc_last is not None
                                else "no accuracy ring samples this pass"),
            "per_tf": per_tf_raw.get(fid),
            "zero_reason": zero_reason,
            "zero_cause": tr.get("zero_cause"),
            "value": tr.get("value"),
        })
    extra_comps = [c for cid, c in comps.items()
                   if not (cid.isdigit() and 1 <= int(cid) <= 44)]
    top = (bd.get("components") or [])[:6]
    flat_n = sum(1 for r in rows
                 if r["id"] != 21 and (r["value"] or 0) == 0)
    f21 = {
        "cci_raw": _num(res.get("cci_raw")) or _num(res.get("cci")),
        "cci_adjusted_raw": _num(res.get("cci_adjusted_raw")),
        "cci_adjusted": _num(res.get("cci_adjusted")),
        "base_confidence": _num(bd.get("base_confidence"))
        or _num(res.get("base_confidence")),
        "final_confidence": _num(bd.get("final_confidence"))
        or _num(res.get("confidence")),
        "direction": res.get("direction"),
        "verdict": res.get("verdict"),
        "noise_floor": _num(res.get("noise_floor")),
        "top_contributors": [
            {"id": c.get("id"), "name": c.get("name"),
             "contribution": c.get("contribution")} for c in top],
        "sum_contributions": bd.get("sum_contributions"),
        "fusion_inputs": res.get("fusion_inputs"),
        "forward_probabilities": res.get("forward_probabilities"),
        "stuck_flat_check": {
            "zero_valued_formulas": flat_n,
            "of": 43,
            "all_flat": flat_n >= 43,
            "note": ("every scored formula read exactly 0.0 this pass"
                     if flat_n >= 43 else
                     f"{flat_n} of 43 scored formulas at exactly 0.0"),
        },
    }
    return {
        "available": bool(res or traces),
        "f21_summary": f21,
        "why_text": why_formulas.get("text"),
        "formulas": rows,
        "subsystem_components": extra_comps,
        "pass_us": traces.get("_pass_us") if isinstance(traces, dict)
        else None,
    }


# --------------------------------------------------------------------------
# §4 emotion (E1–E22 + Ekman prototype)
# --------------------------------------------------------------------------
def _emotion_tag(value: float | None, neutral: float,
                 abstained: bool) -> str:
    if abstained:
        return "ABSTAINED"
    if value is None:
        return "UNMEASURED"
    span = max(neutral, 1.0 - neutral, 1e-9)
    dev = abs(value - neutral) / span
    if dev > 0.35:
        return "EXTREME"
    if dev > 0.15:
        return "ELEVATED"
    return "NEUTRAL"


def _section_4(eng: Any, sym: str, tf: str, res: dict,
               why_emotion: dict) -> dict:
    emo = res.get("emotion") or {}
    model_meta = (emo.get("model") or {}).get("channels") or {}
    values = {str(k): v for k, v in (emo.get("emotions") or {}).items()}
    zero_reasons = {str(k): v
                    for k, v in (emo.get("zero_reasons") or {}).items()}
    zero_causes = {str(k): v
                   for k, v in (emo.get("zero_causes") or {}).items()}
    channels_meta: dict[int, tuple] = {}
    # The engine's emotion payload sets `available=False` when no tape
    # exists; every channel then ships its neutral default with a
    # zero_reason. Treat ALL non-null zero_reasons as abstentions —
    # otherwise event-channel defaults (0.0) look like EXTREME readings
    # against a state neutral (0.5) in the self-audit.
    declared_unmeasured = set(emo.get("unmeasured") or []) | {
        int(k) for k in zero_reasons if str(k).isdigit()}
    weights: list = []
    accuracy: list = []
    try:
        from .emotion import CHANNELS, EmotionEngine  # noqa: F401
        channels_meta = dict(CHANNELS)
    except Exception:
        channels_meta = {}
    # Prefer the channel metadata shipped with this exact analysis
    # payload (name, citation, declared neutral) over importing a
    # possibly newer CHANNELS table.
    for k, meta in model_meta.items():
        if isinstance(meta, dict) and str(k).isdigit():
            key = int(k)
            channels_meta[key] = (meta.get("key") or f"E{key}",
                                  meta.get("name") or f"E{key}",
                                  meta.get("cite") or "",
                                  meta.get("neutral", 0.5))
    emo_eng = getattr(eng, "emotions", None)
    if emo_eng is not None:
        wfn = getattr(emo_eng, "_weights", None)
        if callable(wfn):
            try:
                weights = list(wfn(sym, tf) or [])
            except Exception:
                weights = []
        afn = getattr(emo_eng, "_accuracy", None)
        if callable(afn):
            try:
                accuracy = list(afn(sym, tf) or [])
            except Exception:
                accuracy = []
    unmeasured_set = {str(x) for x in (emo.get("unmeasured") or [])}
    rows = []
    for eid in range(1, 23):
        meta = channels_meta.get(eid) or (f"E{eid}", f"E{eid}", "", 0.5)
        key, name, cite, neutral = meta[0], meta[1], meta[2], meta[3]
        val = _num(values.get(str(eid)))
        if eid == 22 and val is None and _num(emo.get("cerc")) is not None:
            # E22 is the CERC composite itself (EMO_IDS are 1..21; the
            # composite is published as cerc/aggregate, not a channel)
            val = _num(emo.get("cerc"))
        cause = zero_causes.get(str(eid))
        reason = zero_reasons.get(str(eid))
        # server `unmeasured` list is authoritative (audit Bug 1): an
        # abstained state channel now publishes 0.0, whose naive
        # deviation from its 0.5 neutral would read EXTREME
        # measured-flat channels (exactly at neutral, cause flat/equal)
        # are readings, not abstentions — the zero_reasons-derived
        # declared set must not swallow them unless the SERVER list
        # itself marks the channel unmeasured
        _meas_flat = (str(cause or "") in ("flat", "equal")
                      or "exactly at neutral" in str(reason or ""))
        abstained = (str(eid) in unmeasured_set
                     or (eid in declared_unmeasured and not _meas_flat)
                     or cause == "abstained" or (
                         reason is not None
                         and "abstain" in str(reason).lower()
                         and not _meas_flat))
        w = weights[eid - 1] if eid - 1 < len(weights) else None
        acc = accuracy[eid - 1] if eid - 1 < len(accuracy) else None
        src = ("aggTrade/tick" if cite and any(
            k in str(cite).lower()
            for k in ("aggtrade", "tick", "trade prints")) else
            "bar-proxy (tape bars)")
        rows.append({
            "id": eid, "key": key, "name": name,
            "value": val, "z": None,
            "z_note": ("E22 = CERC composite (channels are E1–E21; the "
                       "composite publishes as cerc/aggregate)"
                       if eid == 22 else
                       "channel z not published; value is the normalized "
                       "reading vs the channel neutral"),
            # E22 is the signed CERC composite (−1…+1): its neutral is
            # 0.0, not the state-channel 0.5 fallback — otherwise a
            # perfectly balanced cerc of 0.000 tags EXTREME (live
            # offline export showed exactly that).
            "neutral": (0.0 if eid == 22
                        else float(neutral or 0.5)),
            "state_tag": _emotion_tag(
                val, (0.0 if eid == 22 else float(neutral or 0.5)),
                abstained),
            "weight": _num(w), "accuracy": _num(acc),
            "n": emo.get("sample_n"),
            "input_source": src,
            "calculation_note": cite,
            "abstention_reason": reason,
            "zero_cause": cause,
            "unmeasured": abstained,
        })
    fg = emo.get("fear_greed") or {}
    fg_delta = None
    if _num(fg.get("index")) is not None and _num(
            fg.get("published_index")) is not None:
        fg_delta = round(float(fg["index"]) - float(fg["published_index"]), 2)
    ekman_rows = []
    for name, proto in (emo.get("ekman") or {}).items():
        if not isinstance(proto, dict):
            continue
        p = proto.get("prototype") or {}
        ekman_rows.append({
            "prototype": name, "display": proto.get("display"),
            "intensity": proto.get("intensity"),
            "distance": proto.get("distance"),
            "valence": p.get("valence"), "arousal": p.get("arousal"),
            "dominance": p.get("dominance"),
        })
    honest_zeros = [{"id": int(k) if k.isdigit() else k,
                     "reason": v, "cause": zero_causes.get(k)}
                    for k, v in sorted(zero_reasons.items())]
    return {
        "available": bool(emo),
        "dominant": emo.get("dominant"),
        "primary_emotion": emo.get("primary_emotion"),
        "core_affect": emo.get("core_affect"),
        "pad": emo.get("pad"),
        "fear_greed": {**fg, "model_minus_published": fg_delta},
        "action_tendency": emo.get("action_tendency"),
        "cerc": _num(emo.get("cerc")),
        "aggregate": _num(emo.get("aggregate")),
        "net_emotion": _num(emo.get("net_emotion")),
        "agreement": _num(emo.get("agreement")),
        "breadth": emo.get("breadth"),
        "rtp": _num(emo.get("rtp")),
        "tedr": _num(emo.get("tedr")),
        "tedr_to_p6": "TEDR feeds P6 (DRPT trend-decoherence) in physics",
        "retail": emo.get("retail"), "hedge": emo.get("hedge"),
        "directions": emo.get("directions"),
        "honest_zeros": honest_zeros,
        "why_text": why_emotion.get("text"),
        "ekman_prototypes": ekman_rows,
        "channels": rows,
    }


# --------------------------------------------------------------------------
# §5 physics (P1–P22 + estimators + BGN 5×5)
# --------------------------------------------------------------------------
def _mechanism_intermediates(m: dict) -> dict:
    out: dict[str, Any] = {}
    skip = {"id", "name", "active", "score", "why", "cause", "logic",
            "covered"}
    for k, v in (m or {}).items():
        if k in skip:
            continue
        if isinstance(v, list):
            out[k] = v[:6] + ([f"+{len(v) - 6} more"] if len(v) > 6 else [])
        elif isinstance(v, dict):
            out[k] = {kk: (vv[:6] if isinstance(vv, list) else vv)
                      for kk, vv in list(v.items())[:12]}
        else:
            out[k] = v
    return out


def _section_5(eng: Any, sym: str, tf: str, res: dict, snapshot: Any,
               why_physics: dict) -> dict:
    phy = res.get("physics") or {}
    values = {str(k): v for k, v in (phy.get("values") or {}).items()}
    alpha = {str(k): v for k, v in (phy.get("alpha") or {}).items()}
    accuracy: dict[str, Any] = {}
    afn = getattr(getattr(eng, "physics", None), "_accuracy", None)
    if callable(afn):
        try:
            accuracy = {str(k): v for k, v in (afn(sym, tf) or {}).items()}
        except Exception:
            accuracy = {}
    if not accuracy:
        accuracy = {str(k): v for k, v in
                    (phy.get("alpha_accuracy") or {}).items()}
    mechs = {}
    for m in phy.get("mechanisms") or []:
        if isinstance(m, dict) and m.get("id") is not None:
            mechs[int(m["id"])] = m
    names: dict[int, str] = {}
    try:
        from .config import PHYSICS_NAMES
        names = {int(k): v for k, v in dict(PHYSICS_NAMES).items()}
    except Exception:
        names = {}
    rows = []
    for pid in range(1, 23):
        m = mechs.get(pid) or {}
        val = _num(values.get(str(pid)))
        if pid == 22 and val is None:
            val = _num(phy.get("ufp"))
        rows.append({
            "id": pid,
            "name": m.get("name") or names.get(pid) or f"P{pid}",
            "value": val,
            "score": _num(m.get("score")) if m else val,
            "weight": _num(alpha.get(str(pid))),
            "accuracy": _num(accuracy.get(str(pid))),
            "active": m.get("active"),
            "intermediates": _mechanism_intermediates(m),
            "inactive_reason": (m.get("why") if m and not m.get("active")
                                else m.get("cause") if m else (
                                    "P22 UFP is published as the UFP "
                                    "component, not a mechanism row"
                                    if pid == 22 else
                                    "not emitted by this pass")),
        })
    bgn = None
    if isinstance(snapshot, dict):
        bgn = (snapshot.get("bgn") or {}).get(sym)
    if not bgn:
        mat = getattr(getattr(eng, "bgn", None), "last_matrix", None) or {}
        bgn = mat.get(sym) if isinstance(mat, dict) else None
    return {
        "available": bool(phy),
        "ufp_p22": _num(phy.get("ufp")),
        "wfcp": _num(phy.get("wfcp")),
        "drpt_raw_factor": {"drpt": _num(phy.get("drpt")),
                            "source": "res.physics_conf.drpt / physics.drpt"},
        "gspi_raw_factor": {"gspi": _num(phy.get("gspi")),
                            "source": "res.physics_conf.gspi / physics.gspi"},
        "tme_to_cci": {"tme": _num(phy.get("tme")),
                       "note": "P9 TME scales the physics component "
                               "inside CCI (app/cci.py compute)"},
        "alpha_mixing": alpha,
        "bgn_5x5": bgn,
        "estimators": phy.get("estimators"),
        "couplings": phy.get("couplings"),
        "why_text": why_physics.get("text"),
        "mechanisms": rows,
    }


# --------------------------------------------------------------------------
# §6 news
# --------------------------------------------------------------------------
def _section_6(eng: Any, sym: str, tf: str, why_news: dict) -> dict:
    news = getattr(eng, "news", None)
    out: dict[str, Any] = {"available": news is not None}
    if news is None:
        out["error"] = "engine has no news system"
        return out
    status: dict[str, Any] = {}
    if callable(getattr(news, "status", None)):
        try:
            status = news.status() or {}
        except Exception as exc:
            status = {"error": repr(exc)}
    tiles = status.get("sources")
    if not tiles and callable(getattr(news, "source_lines", None)):
        try:
            tiles = news.source_lines()
        except Exception:
            tiles = []
    keys_raw = status.get("keys")
    keys_count = keys_raw if isinstance(keys_raw, int) else (
        len(keys_raw) if isinstance(keys_raw, (list, tuple)) else None)
    items = list(getattr(news, "items", None) or [])
    now = time.time()
    tier_of = None
    try:
        from .news import source_tier as _st
        tier_of = _st
    except Exception:
        tier_of = None
    headline_rows = []
    n_live = n_sim = n_seed = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        synth = bool(it.get("synthetic"))
        ts = _num(it.get("ts")) or now
        u, i2 = _utc_ist(ts)
        rel = (it.get("relevance_by_asset") or {}).get(sym)
        age_min = max(0.0, (now - ts) / 60.0)
        dur = _num(it.get("duration"))
        if synth:
            if str(it.get("source")).lower() == "seed":
                n_seed += 1
            else:
                n_sim += 1
            scored = False
            why = "synthetic (sim/seed) — excluded from scoring"
        elif rel is not None and float(rel) == 0.0:
            scored = False
            why = f"relevance gate: 0 relevance for {sym}"
            n_live += 1
        elif dur is not None and age_min > dur:
            scored = False
            why = f"expired (age {age_min:.0f}m > lifetime {dur:.0f}m)"
            n_live += 1
        else:
            scored = True
            why = "scored"
            n_live += 1
        headline_rows.append({
            "ts_utc": u, "ts_ist": i2,
            "headline": str(it.get("headline") or "")[:300],
            "source": it.get("source"),
            "tier": it.get("tier") or (tier_of(it.get("source"))
                                       if tier_of else None),
            "category": it.get("category"),
            "sentiment": it.get("sentiment"),
            "impact": it.get("arrival_impact"),
            "age_min": round(age_min, 1),
            "lifetime_min": dur,
            "scored": scored,
            "exclusion_reason": why,
            "synthetic": synth,
        })
    coverage = status.get("coverage") or ""
    synthetic_only = ("coverage: synthetic" in str(coverage)) or (
        bool(items) and all(bool(it.get("synthetic"))
                            for it in items if isinstance(it, dict)))
    horizons = (status.get("horizons") or {}).get(sym) or {}
    agg = None
    if callable(getattr(news, "aggregate", None)):
        try:
            agg = news.aggregate(sym)
        except Exception:
            agg = None
    emergencies = []
    for r in status.get("emergency_history") or []:
        if isinstance(r, dict):
            u, i2 = _utc_ist(_num(r.get("ts")) or now)
            emergencies.append({**r, "ts_utc": u, "ts_ist": i2})
    out.update({
        "coverage": coverage,
        "plan": status.get("plan"),
        "keys_count": keys_count,
        "counts": {"live_items": n_live, "sim_items": n_sim,
                   "seed_items": n_seed, "total_items": len(items)},
        "synthetic_only": synthetic_only,
        "source_tiles": tiles or [],
        "per_horizon_indices": horizons,
        "aggregate": agg,
        "drop_counts": {
            "filtered_no_relevance": status.get("filtered"),
            "last_dropped_count": status.get("last_dropped_count"),
            "total_dropped_count": status.get("total_dropped_count"),
            "dropped_reasons": status.get("dropped_reasons"),
            "filtered_examples": status.get("filtered_examples"),
            "dupes": status.get("dupes"),
        },
        "emergency_history": emergencies,
        "why_text": why_news.get("text"),
        "headlines": headline_rows,
    })
    return out


# --------------------------------------------------------------------------
# §7 price action
# --------------------------------------------------------------------------
def _section_7(eng: Any, sym: str, tf: str, res: dict) -> dict:
    pa = None
    source = "unavailable"
    if _is_main_engine(eng):
        m = _lazy_main()
        builder = getattr(m, "_price_action_build", None) if m else None
        if callable(builder):
            try:
                pa = builder(sym, tf)
                source = "app.main._price_action_build (same payload as " \
                         "/api/price-action)"
            except Exception:
                pa = None
    if not pa:
        cand = res.get("price_action")
        if isinstance(cand, dict) and cand:
            pa, source = cand, "engine last_result.price_action"
    if not pa:
        fn = getattr(eng, "price_action_report", None) or getattr(
            eng, "price_action", None)
        if callable(fn):
            try:
                pa, source = fn(sym, tf), "engine.price_action()"
            except Exception:
                pa = None
    if not pa:
        return {"available": False,
                "error": "no price-action payload published this pass",
                "source": source}
    events = pa.get("events") or []
    top7 = pa.get("top7") or pa.get("formations")
    if not top7:
        pats = [e for e in events if isinstance(e, dict)
                and e.get("type") == "PATTERN"]
        pats.sort(key=lambda e: _num(e.get("bar_t")) or 0.0, reverse=True)
        top7 = pats[:7]
        top7_source = ("derived: 7 most recent PATTERN events by bar "
                       "(the payload carries no ranked formation list)")
    else:
        top7_source = "payload formations list"
    return {
        "available": True, "source": source,
        "swings": pa.get("swings"), "fib": pa.get("fib"),
        "intraday": pa.get("intraday"), "counts": pa.get("counts"),
        "verification_rule": pa.get("verification_rule"),
        "top7_formations": top7[:7], "top7_source": top7_source,
        "events": events,
        "projection": {
            "forecast": pa.get("forecast"),
            "projected_formation": pa.get("projected_formation"),
            "formation_at_utc": pa.get("formation_at_utc"),
            "formation_at_ist": pa.get("formation_at_ist"),
            "pa_score": pa.get("pa_score"),
            "pa_direction": pa.get("pa_direction"),
            "pa_alignment": pa.get("pa_alignment"),
            "trigger_price_zone": pa.get("trigger_price_zone"),
            "p_complete": pa.get("p_complete"),
            "p_complete_source": pa.get("p_complete_source"),
        },
        "chart_overlays": {
            "tape": pa.get("tape"), "swings": pa.get("swings"),
            "fib": pa.get("fib"),
            "detector_pillars": pa.get("detector_pillars"),
            "detector_registry_size": pa.get("detector_registry_size"),
        },
        "pa_src_agreement": pa.get("sources"),
        "generated_at": pa.get("generated_at"),
    }


# --------------------------------------------------------------------------
# §8 brain (hemibrain + FlyWire + live NN)
# --------------------------------------------------------------------------
def _section_8(eng: Any, snapshot: Any) -> dict:
    status: dict[str, Any] = {}
    brains = getattr(eng, "brains", None)
    if brains is not None and callable(getattr(brains, "status", None)):
        try:
            status = brains.status() or {}
        except Exception as exc:
            status = {"error": repr(exc)}
    mutation = None
    try:
        from .brain import continuous_brain
        from .brain import mutator as _mut
        try:
            on_tier = bool(eng._tier_ctx(_SYMBOLS[0], _TFS[0])[0])
        except Exception:
            on_tier = True
        store = _mut() if on_tier else continuous_brain()
        mutation = store.status()
        mutation["store"] = "on" if on_tier else "continuous"
    except Exception:
        mutation = None
    channel_map = None
    try:
        from .formulas import FORMULA_FUNCTIONS, FORMULA_NAMES
        fids = [f for f in sorted(FORMULA_FUNCTIONS) if f != 20]
        channel_map = [{"ch": i, "fid": fid,
                        "name": FORMULA_NAMES.get(fid, f"F{fid}")}
                       for i, fid in enumerate(fids)]
    except Exception:
        channel_map = None
    snap_brain = (snapshot or {}).get("brain") if isinstance(
        snapshot, dict) else None
    return {
        "available": bool(status),
        "status": status,
        "mutation": mutation,
        "channel_map": channel_map,
        "snapshot_brain_block": snap_brain,
    }


# --------------------------------------------------------------------------
# §9 agents, MIND & cognition
# --------------------------------------------------------------------------
def _section_9(eng: Any, sym: str, tf: str, snapshot: Any) -> dict:
    out: dict[str, Any] = {"available": True}
    agents_status = None
    agents_err = None
    ag = getattr(eng, "agents", None)
    if ag is not None and callable(getattr(ag, "status", None)):
        try:
            agents_status = _bounded_call(ag.status, 3.5, None)
        except Exception as exc:
            agents_err = f"agents.status withheld: {exc!r} (3.5s budget)"
    out["agents_status"] = agents_status
    out["agents_status_note"] = agents_err
    auditor_status = None
    aud = getattr(eng, "auditor", None)
    if aud is not None and callable(getattr(aud, "status", None)):
        try:
            auditor_status = _bounded_call(aud.status, 1.5, None)
        except Exception:
            auditor_status = None
    out["auditor_status"] = auditor_status
    out["agent_signal"] = getattr(eng, "last_agent_signal", None)
    committee = None
    if isinstance(snapshot, dict):
        committee = snapshot.get("committee")
    if committee is None and callable(getattr(eng, "_committee_block", None)):
        try:
            committee = eng._committee_block()
        except Exception:
            committee = None
    out["committee"] = committee
    metacog = None
    if isinstance(snapshot, dict):
        metacog = snapshot.get("metacog")
    if metacog is None and callable(getattr(eng, "_metacog_block", None)):
        try:
            metacog = eng._metacog_block()
        except Exception:
            metacog = None
    out["metacog"] = metacog
    cognition = None
    cog_note = None
    cog_fn = getattr(eng, "cognitive", None)
    if callable(cog_fn):
        try:
            cognition = _bounded_call(
                lambda: cog_fn(sym, tf), 2.5, None)
        except Exception as exc:
            cog_note = f"cognition trace withheld: {exc!r} (2.5s budget)"
    else:
        cog_note = "engine has no cognitive() trace"
    out["mind"] = {
        "cognition": cognition,
        "withheld": cognition is None,
        "withheld_reason": cog_note if cognition is None else None,
        "metacognition": metacog,
    }
    return out


# --------------------------------------------------------------------------
# §10 matrices / history / system / data store / venues
# --------------------------------------------------------------------------
def _matrices_via_main(eng: Any) -> tuple[Any, Any]:
    """Continuous-matrix + backtest payloads via the app's own routes.

    Both routes are async; running them here (route handlers run in a
    threadpool, tests on a plain thread) is safe and guarantees the
    report prints exactly what the tabs print. Only when ``eng`` IS
    the app engine — otherwise the routes would read a different
    process state than the caller asked about.
    """
    cm = bt = None
    if not _is_main_engine(eng):
        return cm, bt
    m = _lazy_main()
    if m is None:
        return cm, bt
    import asyncio as _aio
    for attr, slot in (("continuous_matrix", "cm"), ("backtest_report", "bt")):
        fn = getattr(m, attr, None)
        if not callable(fn):
            continue
        try:
            got = _aio.run(fn())
        except Exception:
            got = None
        if slot == "cm":
            cm = got
        else:
            bt = got
    return cm, bt


def _section_10(eng: Any, sym: str, tf: str, snapshot: Any,
                res: dict) -> dict:
    out: dict[str, Any] = {"available": True}
    cm, bt = _matrices_via_main(eng)
    cont = None
    live_cells = None
    if isinstance(cm, dict):
        cont = {"available": True, "all25": cm.get("all25"),
                "rows": cm.get("rows"),
                "row_avgs": cm.get("row_avgs"), "col_avgs": cm.get("col_avgs"),
                "meta": cm.get("meta"),
                "generated_at": cm.get("generated_at"),
                "artifact": cm.get("artifact")}
        live = cm.get("live") or {}
        live_cells = live.get("cells") if isinstance(live, dict) else None
    else:
        live_fn = getattr(eng, "live_matrix_block", None)
        if callable(live_fn):
            try:
                lb = live_fn() or {}
                live_cells = lb.get("cells") if isinstance(lb, dict) \
                    else None
            except Exception:
                live_cells = None
    out["continuous_wr_matrix_1h"] = cont or {
        "available": False,
        "note": "continuous-matrix payload unavailable (route/artifact)"}
    if live_cells is None:
        out["live_settled_matrix"] = {
            "available": False,
            "note": "live settled cells unavailable this pass"}
    else:
        out["live_settled_matrix"] = {"available": True, "cells": live_cells}
    out["backtest_intraday_ladder_15m"] = bt or {
        "available": False,
        "note": "backtest artifact payload unavailable"}
    # HX HISTORY — strictly separated buckets
    ledger_payload: dict[str, Any] = {}
    led = getattr(eng, "ledger", None)
    if led is not None and callable(getattr(led, "api_payload", None)):
        try:
            ledger_payload = led.api_payload(_SYMBOLS, _TFS) or {}
        except Exception as exc:
            ledger_payload = {"error": repr(exc)}
    totals = ledger_payload.get("totals") or {}
    recent = []
    rows_store = getattr(led, "rows", None) if led is not None else None
    if isinstance(rows_store, dict):
        flat = []
        for key, values in rows_store.items():
            for r in values or []:
                if isinstance(r, dict):
                    flat.append((str(key), r))
        def _rts(item):
            _k, r = item
            return _num(r.get("ts")) or _num(r.get("settled_ts")) or 0.0
        flat.sort(key=_rts, reverse=True)
        for key, r in flat[:10]:
            recent.append({
                "cell": key,
                "lock_id": r.get("lock_id"),
                "result": r.get("result") or r.get("outcome"),
                "side": r.get("side") or r.get("direction"),
                "family": r.get("family") or r.get("source"),
                "simulated": r.get("simulated"),
                "ts": r.get("ts") or r.get("settled_ts"),
            })
    fanout = None
    for attr in ("_seed_stats", "seed_stats", "history_stats"):
        v = getattr(eng, attr, None)
        if isinstance(v, dict) and "learner_fanout" in v:
            fanout = v.get("learner_fanout")
            break
    out["hx_history"] = {
        "live_bucket": {k: totals.get(k) for k in
                        ("win", "loss", "skip", "ungraded", "rows")},
        "replay_seeded": ledger_payload.get("why_empty"),
        "sim_quarantined": {"sim": totals.get("sim"),
                            "sim_rows": totals.get("sim_rows")},
        "settled_lifetime": totals.get("settled_lifetime"),
        "rows_total": ledger_payload.get("rows_total"),
        "last_settle": ledger_payload.get("last_settle"),
        "last_graded": ledger_payload.get("last_graded"),
        "why_empty": ledger_payload.get("why_empty"),
        "learner_fanout": fanout,
        "recent_locks": recent,
        "per_cell": ledger_payload.get("per"),
        "pooled": ledger_payload.get("pooled"),
    }
    out["_ledger_totals"] = totals
    out["_ledger_rows_total"] = ledger_payload.get("rows_total")
    # EXCHANGE PHYSICS + PROBABILITY BRANCHES
    micro = res.get("micro")
    if micro is None:
        mf = getattr(getattr(eng, "feed", None), "micro_status", None)
        if callable(mf):
            try:
                micro = mf(sym)
            except Exception:
                micro = None
    branches = None
    if isinstance(snapshot, dict):
        cell = _cell(snapshot, sym, tf)
        branches = cell.get("branches") if cell else None
    out["exchange_physics"] = {
        "micro": micro,
        "order_book": res.get("book"),
    }
    out["probability_branches"] = branches or {
        "available": False,
        "note": "no branch_stats published for this cell this pass"}
    # SYSTEM rows verbatim (the SYSTEM tab's own builder)
    sys_rows = None
    if _is_main_engine(eng):
        m = _lazy_main()
        fn = getattr(m, "system_status", None) if m else None
        if callable(fn):
            try:
                resp = fn()
                body = getattr(resp, "body", b"") or b""
                sys_rows = (json.loads(body) or {}).get("rows")
            except Exception:
                sys_rows = None
    out["system_rows"] = sys_rows or [
        {"label": "unavailable",
         "detail": "system_status builder not reachable from this engine"}]
    # DATA STORE
    ds = None
    try:
        from . import data_lake
        ds = data_lake.status_payload()
    except Exception as exc:
        ds = {"available": False, "error": repr(exc)}
    out["data_store"] = ds
    # SETTINGS flags (allowlist only — key fields never copied)
    settings: dict[str, Any] = {}
    try:
        raw_settings = getattr(getattr(eng, "agents", None), "settings",
                               None) or {}
        for k in ("abstention_enabled", "abstention_tier", "auto_predict",
                  "theme", "haptics", "sound", "assets", "timeframes",
                  "gemini_model", "openai_model", "anthropic_model"):
            if k in raw_settings:
                settings[k] = raw_settings[k]
    except Exception as _sexc:
        _silence_rec("report_export:1550", _sexc)
    try:
        from .trading import load_cfg
        cfg = load_cfg() or {}
        for k in ("sizing_mode", "equity_usdt", "risk_pct", "enabled",
                  "testnet", "max_order_usdt", "max_orders_day"):
            if k in cfg:
                settings[f"trading_{k}"] = cfg[k]
    except Exception as _sexc:
        _silence_rec("report_export:1559", _sexc)
    # Phase 2: the simulator was removed — P11_ALLOW_SIM is read by
    # NOTHING any more (kept as an inert env echo for provenance) and
    # the report states the removal as a fact.
    settings["sim_removed_phase2"] = True
    settings["env_P11_ALLOW_SIM"] = (
        os.environ.get("P11_ALLOW_SIM") == "1")   # legacy, inert
    settings["env_P11_AUTO_INSTALL_LOCAL_LLM"] = (
        os.environ.get("P11_AUTO_INSTALL_LOCAL_LLM") == "1")
    cap_gb = os.environ.get("P11_DISK_CAP_GB")
    settings["env_P11_DISK_CAP_GB"] = (
        float(cap_gb) if cap_gb and _num(cap_gb) is not None else None)
    mh = os.environ.get("P11_MAX_HIST_MONTHS")
    settings["env_P11_MAX_HIST_MONTHS"] = (
        int(mh) if mh and str(mh).isdigit() else None)
    settings["disk_cap_note"] = (
        "None = data_lake default (2.0 GB, floored at 64 MB)")
    out["settings_flags"] = settings
    # VENUES (9/9 probe rows via the app's own cached snapshot fn)
    venues = None
    m2 = _lazy_main()
    vfn = getattr(m2, "_venues_snapshot", None) if m2 else None
    if callable(vfn):
        try:
            venues = vfn()
        except Exception:
            venues = None
    out["venues"] = venues or {"available": False,
                               "note": "venue snapshot unavailable"}
    # feed.stats summary (allowlisted keys, verbatim values)
    stats = _feed_stats(eng)
    keep = ("source", "mode", "data_mode", "data_mode_reason", "provider",
            "active_venue", "bars", "bars_sim", "quote_prints",
            "real_age_s", "switches", "real_attempts", "real_attempts_ok",
            "real_error", "real_reason", "simulated", "updates",
            "ticks_per_s", "last_delivery_age_s")
    fs = {k: stats.get(k) for k in keep if k in stats}
    fs["transport"] = _transport(stats)
    out["feed_stats_summary"] = fs
    return out


# --------------------------------------------------------------------------
# build assembly
# --------------------------------------------------------------------------
def build_report(eng: Any, asset: str, tf: str, scope: str = "asset",
                 snapshot: Any = None,
                 fresh: dict | None = None) -> dict:
    """Collect the full report dict (pre-scrub), audit it, scrub it."""
    sym = (asset or "BTC").upper()
    tsel = tf or "tf1"
    res = _res(eng, sym, tsel)
    cell = _cell(snapshot, sym, tsel)
    # explain views first: their ctx feeds both §1 ladder and audit A1
    views: dict[str, Any] = {}
    for v in ("dashboard", "formulas", "emotion", "physics", "news"):
        views[v] = _why(eng, v, sym, tsel)
    ctx_tps = (views.get("formulas", {}).get("ctx") or {}).get("tps")
    lock = _lock_block(eng, sym, tsel, cell, res, ctx_tps
                       if isinstance(ctx_tps, list) else None)
    sections: dict[str, Any] = {}

    def _guard(key: str, fn) -> None:
        try:
            sections[key] = fn()
        except Exception as exc:
            sections[key] = {"available": False,
                             "error": f"collector failed: {exc!r}"}

    _guard("section_1_final_result",
           lambda: _section_1(eng, sym, tsel, scope, snapshot, res, cell,
                              lock))
    _guard("section_3_formulas",
           lambda: _section_3(eng, sym, tsel, res, views.get("formulas")
                              or {}))
    _guard("section_4_emotion",
           lambda: _section_4(eng, sym, tsel, res, views.get("emotion")
                              or {}))
    _guard("section_5_physics",
           lambda: _section_5(eng, sym, tsel, res, snapshot,
                              views.get("physics") or {}))
    _guard("section_6_news",
           lambda: _section_6(eng, sym, tsel, views.get("news") or {}))
    _guard("section_7_price_action",
           lambda: _section_7(eng, sym, tsel, res))
    _guard("section_8_brain", lambda: _section_8(eng, snapshot))
    _guard("section_9_agents_mind",
           lambda: _section_9(eng, sym, tsel, snapshot))
    _guard("section_10_matrices_system",
           lambda: _section_10(eng, sym, tsel, snapshot, res))
    # all breakdown components (F-rows + subsystem rows) for audit A9
    bd_comps = (res.get("breakdown") or {}).get("components") or []
    sections["section_3_formulas"]["_all_components"] = [
        {"id": c.get("id"), "value": c.get("value"),
         "weight": c.get("weight"), "contribution": c.get("contribution")}
        for c in bd_comps if isinstance(c, dict)]
    sections["section_11_runtime_log"] = {
        "available": True,
        "entries": list(LOG_HANDLER.records),
        "note": "last 50 WARNING+ records from the in-process ring "
                "buffer (secret-scrubbed)",
    }
    try:
        from .paper_book import LocalPaperBook
        _pb = LocalPaperBook()
        try:
            sections["local_paper_book"] = _pb.status()
        finally:
            _pb.close()
    except Exception as exc:
        sections["local_paper_book"] = {"available": False, "error": repr(exc)}
    sections["formula_layout"] = {
        "individual_modules": len(list((REPO_ROOT / "app" / "formulas").glob("f[0-9][0-9]_*.py"))),
        "default_equity_usdt": 10.0,
    }
    s0 = _section_0(eng, sym, tsel, scope, snapshot, fresh, cell,
                    str(lock.get("lock_id") or "NO LOCK"))
    report: dict[str, Any] = {
        "meta": {
            "kind": "P11 full-app diagnostic report",
            "asset": sym, "tf": tsel, "scope": scope,
            "note": "one file: every tab, every formula, every lock, "
                    "every headline, the 12-point self-audit and the "
                    "runtime log tail. Secrets are redacted.",
        },
        "section_0_header": s0,
        **sections,
        "_explain_views": {
            v: {"ctx": views[v].get("ctx")}
            for v in ("formulas", "emotion", "physics", "news")},
    }
    leaks = count_secrets(report)
    audit = run_self_audit(report, pre_scrub_leaks=leaks)
    report["self_audit"] = audit
    report["section_0_header"]["self_audit_summary"] = audit["summary"]
    clean = scrub_obj(report)
    # the audit's own evidence must survive scrubbing unchanged in
    # shape (it contains only numbers/class-names by construction)
    clean["self_audit"] = scrub_obj(audit)
    clean["section_0_header"]["self_audit_summary"] = audit["summary"]
    return clean


# --------------------------------------------------------------------------
# persistence: data/reports/ (gitignored), newest 10 kept
# --------------------------------------------------------------------------
def report_filename(asset: str, tf: str, fmt: str,
                    ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts or time.time(), tz=UTC)
    stamp = dt.strftime("%Y%m%d-%H%M%SZ")
    return (f"p11_report_{asset.upper()}_{tf}_{stamp}."
            f"{'json' if fmt == 'json' else 'md'}")


def save_report(data: bytes, filename: str) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    target = REPORT_DIR / filename
    tmp = REPORT_DIR / (filename + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    files = sorted(REPORT_DIR.glob("p11_report_*.*"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[KEEP_NEWEST:]:
        try:
            old.unlink()
        except OSError as _sexc:
            _silence_rec("report_export:3108", _sexc)
    return target


def latest_report() -> dict | None:
    """Metadata for the newest saved report (or None when none saved)."""
    if not REPORT_DIR.exists():
        return None
    files = [p for p in REPORT_DIR.glob("p11_report_*.*")
             if p.suffix in (".md", ".json")]
    if not files:
        return None
    newest = max(files, key=lambda p: p.stat().st_mtime)
    mtime = newest.stat().st_mtime
    u, i2 = _utc_ist(mtime)
    summary = None
    try:
        if newest.suffix == ".json":
            doc = json.loads(newest.read_text(encoding="utf-8"))
            summary = (doc.get("section_0_header") or {}).get(
                "self_audit_summary")
        else:
            txt = newest.read_text(encoding="utf-8", errors="ignore")
            m = (re.search(r"self_audit: PASS=(\d+) WARN=(\d+) FAIL=(\d+)",
                           txt)
                 or re.search(r"\| self_audit \| PASS=(\d+) WARN=(\d+) "
                              r"FAIL=(\d+) \|", txt)
                 or re.search(r"Summary: PASS=(\d+) WARN=(\d+) FAIL=(\d+)",
                              txt))
            if m:
                summary = {"PASS": int(m.group(1)),
                           "WARN": int(m.group(2)),
                           "FAIL": int(m.group(3))}
    except Exception:
        summary = None
    return {
        "filename": newest.name,
        "bytes": newest.stat().st_size,
        "mtime_utc": u,
        "mtime_ist": i2,
        "mtime_epoch": round(mtime, 3),
        "self_audit": summary,
        "download_url": "/api/report/latest/download",
        "saved_count": len(files),
        "kept_max": KEEP_NEWEST,
    }
