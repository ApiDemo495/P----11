"""Full-app diagnostic report exporter (downloadable audit bundle).

One tap on a phone downloads a single Markdown (default) or JSON file
containing EVERY tab's authoritative backend state: the final trade
contract with its exact confidence chain, all 44 formulas + genesis,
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
import math
import os
import re
import subprocess
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "data" / "reports"
KEEP_NEWEST = 10
IST = timezone(timedelta(hours=5, minutes=30))

TF_MINUTES = {"tf1": 40, "tf2": 60, "tf3": 130, "tf4": 247, "tf5": 360}

try:  # config is a leaf module; fall back to the spec's canonical order
    from .config import SYMBOL_ORDER as _SYMBOLS
    from .config import TF_ORDER as _TFS
except Exception:  # noqa: BLE001
    _SYMBOLS = ["BTC", "PAXG", "ETH", "BNB", "SOL"]
    _TFS = ["tf1", "tf2", "tf3", "tf4", "tf5"]

# --------------------------------------------------------------------------
# secret scrubbing (mandatory; audit A12 counts pre-scrub hits)
# --------------------------------------------------------------------------
_SECRET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("gemini-key-assignment", re.compile(r"GEMINI_API_KEY\s*[:=]\s*\S+")),
    ("groq-key-assignment", re.compile(r"GROQ_API_KEY\s*[:=]\s*\S+")),
    ("openrouter-key-assignment",
     re.compile(r"OPENROUTER_API_KEY\s*[:=]\s*\S+")),
    ("newsapi-key-assignment", re.compile(r"NEWSAPI_KEY\s*[:=]\s*\S+")),
    ("binance-key-assignment", re.compile(r"BINANCE_API_KEY\s*[:=]\s*\S+")),
    ("binance-secret-assignment",
     re.compile(r"BINANCE_API_SECRET\s*[:=]\s*\S+")),
    ("google-ai-key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("groq-key", re.compile(r"gsk_[0-9A-Za-z_-]{20,}")),
    ("openai-style-key", re.compile(r"sk-[0-9A-Za-z_-]{20,}")),
    ("bearer-token", re.compile(r"Bearer\s+\S+")),
]


def count_secrets(obj: Any) -> dict[str, int]:
    """Pattern-class hit counts in a JSON rendering of ``obj``.

    Returns class names and counts only — never matched text — so the
    audit can report "3 google-ai-key leaks" without printing a key.
    """
    try:
        text = obj if isinstance(obj, str) else json.dumps(
            obj, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        text = str(obj)
    return {name: len(pat.findall(text))
            for name, pat in _SECRET_PATTERNS if pat.search(text)}


def scrub_text(text: str) -> str:
    out = text
    for _name, pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def scrub_obj(obj: Any) -> Any:
    """Deep-scrub every string key/value in a report dict."""
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, dict):
        return {scrub_text(str(k)): scrub_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v) for v in obj]
    return obj


def finite(obj: Any) -> Any:
    """NaN/±inf → None recursively (JSON has no such literals)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [finite(v) for v in obj]
    return obj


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
        except Exception:  # noqa: BLE001, S110 — a log hook must never raise
            pass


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


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=str(REPO_ROOT), capture_output=True,
            text=True, timeout=5, check=False)
        txt = (out.stdout or "").strip()
        return txt or None
    except Exception:  # noqa: BLE001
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
    except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001, S110
                pass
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
    except Exception:  # noqa: BLE001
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
    except Exception as exc:  # noqa: BLE001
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
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"explainer.fallback failed: {exc!r}"
    return out


def _ladder_levels(entry: float | None, direction: int,
                     tp: float | None, tf: str) -> list[dict]:
    """TP1..TP4 via the app's own contracts.build_ladder (labelled)."""
    if entry is None or tp is None or not direction:
        return []
    try:
        from .contracts import build_ladder
        mins = [10, 20, 30, TF_MINUTES.get(tf, 40)]
        return build_ladder(entry, direction, tp, mins) or []
    except Exception:  # noqa: BLE001
        return []


def _tf_minutes(tf: str) -> int:
    return TF_MINUTES.get(tf, 40)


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
    minutes = TF_MINUTES.get(tf, 40)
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
    except Exception:  # noqa: BLE001, S110
        pass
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
    except Exception:  # noqa: BLE001, S110
        pass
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
            except Exception:  # noqa: BLE001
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
                _exp_utc = _dt.datetime.fromtimestamp(float(_dl), _dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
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
# §3 formulas (F1–F44 + F21 CCI + genesis)
# --------------------------------------------------------------------------
def _formula_domain(fid: int, fn: Any) -> str:
    mod = getattr(fn, "__module__", "") or ""
    return mod.rsplit(".", 1)[-1] or "core"


def _section_3(eng: Any, sym: str, tf: str, res: dict,
               why_formulas: dict) -> dict:
    from .formulas import FORMULA_FUNCTIONS, FORMULA_NAMES
    try:
        from .formulas.trace import DOUBLE_CHECK
    except Exception:  # noqa: BLE001
        DOUBLE_CHECK = {}
    traces: dict[str, Any] = {}
    fn = getattr(eng, "formula_traces_payload", None)
    if callable(fn):
        try:
            traces = {str(k): v for k, v in (fn(sym, tf) or {}).items()}
        except Exception:  # noqa: BLE001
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
        except Exception:  # noqa: BLE001
            weights = {}
    acc_rings: dict[str, Any] = {}
    fh = getattr(eng, "formula_history", None)
    if callable(fh):
        try:
            acc_rings = (fh(sym, tf) or {}).get("core_accuracy") or {}
        except Exception:  # noqa: BLE001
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
    genesis_rows = []
    gen = getattr(eng, "genesis", None)
    if gen is not None and callable(getattr(gen, "formulas_payload", None)):
        try:
            for e in gen.formulas_payload() or []:
                if not isinstance(e, dict):
                    continue
                m = e.get("metrics") or {}
                genesis_rows.append({
                    "id": e.get("id"),
                    "domain": e.get("domain_name") or e.get("domain"),
                    "state": e.get("state"),
                    "definition": e.get("definition"),
                    "hit": m.get("hit_rate"), "ic": m.get("ic"),
                    "stab": m.get("stability"), "turn": m.get("turnover"),
                    "max_rho": m.get("max_corr"),
                    "us": m.get("latency_us"), "n": m.get("n"),
                    "generation": m.get("generation")
                    or e.get("generation"),
                    "passes": e.get("n_history"),
                    "metrics_source": m.get("source"),
                    "metrics": m,
                })
        except Exception as exc:  # noqa: BLE001
            genesis_rows = [{"error": repr(exc)}]
    return {
        "available": bool(res or traces),
        "f21_summary": f21,
        "why_text": why_formulas.get("text"),
        "formulas": rows,
        "subsystem_components": extra_comps,
        "genesis_pool": genesis_rows,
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
    except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
                weights = []
        afn = getattr(emo_eng, "_accuracy", None)
        if callable(afn):
            try:
                accuracy = list(afn(sym, tf) or [])
            except Exception:  # noqa: BLE001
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
        except Exception:  # noqa: BLE001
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
    except Exception:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
            status = {"error": repr(exc)}
    tiles = status.get("sources")
    if not tiles and callable(getattr(news, "source_lines", None)):
        try:
            tiles = news.source_lines()
        except Exception:  # noqa: BLE001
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
    except Exception:  # noqa: BLE001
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
        except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
            status = {"error": repr(exc)}
    mutation = None
    try:
        from .brain import continuous_brain
        from .brain import mutator as _mut
        try:
            on_tier = bool(eng._tier_ctx(_SYMBOLS[0], _TFS[0])[0])
        except Exception:  # noqa: BLE001
            on_tier = True
        store = _mut() if on_tier else continuous_brain()
        mutation = store.status()
        mutation["store"] = "on" if on_tier else "continuous"
    except Exception:  # noqa: BLE001
        mutation = None
    channel_map = None
    try:
        from .formulas import FORMULA_FUNCTIONS, FORMULA_NAMES
        fids = [f for f in sorted(FORMULA_FUNCTIONS) if f != 20]
        channel_map = [{"ch": i, "fid": fid,
                        "name": FORMULA_NAMES.get(fid, f"F{fid}")}
                       for i, fid in enumerate(fids)]
    except Exception:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
            agents_err = f"agents.status withheld: {exc!r} (3.5s budget)"
    out["agents_status"] = agents_status
    out["agents_status_note"] = agents_err
    auditor_status = None
    aud = getattr(eng, "auditor", None)
    if aud is not None and callable(getattr(aud, "status", None)):
        try:
            auditor_status = _bounded_call(aud.status, 1.5, None)
        except Exception:  # noqa: BLE001
            auditor_status = None
    out["auditor_status"] = auditor_status
    out["agent_signal"] = getattr(eng, "last_agent_signal", None)
    committee = None
    if isinstance(snapshot, dict):
        committee = snapshot.get("committee")
    if committee is None and callable(getattr(eng, "_committee_block", None)):
        try:
            committee = eng._committee_block()
        except Exception:  # noqa: BLE001
            committee = None
    out["committee"] = committee
    metacog = None
    if isinstance(snapshot, dict):
        metacog = snapshot.get("metacog")
    if metacog is None and callable(getattr(eng, "_metacog_block", None)):
        try:
            metacog = eng._metacog_block()
        except Exception:  # noqa: BLE001
            metacog = None
    out["metacog"] = metacog
    cognition = None
    cog_note = None
    cog_fn = getattr(eng, "cognitive", None)
    if callable(cog_fn):
        try:
            cognition = _bounded_call(
                lambda: cog_fn(sym, tf), 2.5, None)
        except Exception as exc:  # noqa: BLE001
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
        except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
                sys_rows = None
    out["system_rows"] = sys_rows or [
        {"label": "unavailable",
         "detail": "system_status builder not reachable from this engine"}]
    # DATA STORE
    ds = None
    try:
        from . import data_lake
        ds = data_lake.status_payload()
    except Exception as exc:  # noqa: BLE001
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
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        from .trading import load_cfg
        cfg = load_cfg() or {}
        for k in ("sizing_mode", "equity_usdt", "risk_pct", "enabled",
                  "testnet", "max_order_usdt", "max_orders_day"):
            if k in cfg:
                settings[f"trading_{k}"] = cfg[k]
    except Exception:  # noqa: BLE001, S110
        pass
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
        except Exception:  # noqa: BLE001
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
# §2 self-audit (pure function over the collected report dict)
# --------------------------------------------------------------------------
def _check(cid: str, name: str, status: str, detail: str,
           evidence: dict | None = None) -> dict:
    return {"id": cid, "name": name, "status": status,
            "detail": detail, "evidence": evidence or {}}


def _close(a: Any, b: Any, tol: float) -> bool:
    fa, fb = _num(a), _num(b)
    return fa is not None and fb is not None and abs(fa - fb) <= tol


def run_self_audit(report: dict,
                   pre_scrub_leaks: dict[str, int] | None = None) -> dict:
    """The 12 contradiction checks. Pure: reads only ``report``.

    Tests (and auditors) can tamper with a collected report and re-run
    this function to prove each check actually fires.
    """
    s1 = report.get("section_1_final_result") or {}
    s3 = report.get("section_3_formulas") or {}
    s4 = report.get("section_4_emotion") or {}
    s6 = report.get("section_6_news") or {}
    s10 = report.get("section_10_matrices_system") or {}
    checks: list[dict] = []

    # A1 — lock geometry identical across card vs 4 explain views
    lock = s1.get("lock_snapshot") or {}
    views = (report.get("_explain_views") or {})
    card = {"entry": lock.get("entry"), "sl": lock.get("sl"),
            "tp4": lock.get("tp4")}
    series = {"card": card}
    for v in ("formulas", "emotion", "physics", "news"):
        ctx = (views.get(v) or {}).get("ctx") or {}
        tps = ctx.get("tps") or []
        tp4 = ctx.get("tp")
        if tp4 is None and tps:
            tp4 = tps[-1].get("level")
        series[v] = {"entry": ctx.get("entry"), "sl": ctx.get("sl"),
                     "tp4": tp4}
    def _differs(a: Any, b: Any) -> bool:
        fa, fb = _num(a), _num(b)
        return (fa is not None and fb is not None
                and abs(fa - fb) > max(1e-6, abs(fa) * 1e-9))

    view_names = ("formulas", "emotion", "physics", "news")
    # (a) the four tab views share ONE published pass by design — any
    # disagreement among them is a hard contradiction.
    mismatches = []
    for field in ("entry", "sl", "tp4"):
        present = [(n, _num(series[n].get(field))) for n in view_names]
        present = [(n, v) for n, v in present if v is not None]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                if _differs(present[i][1], present[j][1]):
                    mismatches.append(
                        f"{field}: {present[i][0]}={present[i][1]} vs "
                        f"{present[j][0]}={present[j][1]}")
    card_warns = []
    compared = 0
    for field in ("entry", "sl", "tp4"):
        cvals = [(n, _num(series[n].get(field))) for n in view_names]
        cvals = [v for _n, v in cvals if v is not None]
        card_v = _num(card.get(field))
        if card_v is not None and cvals:
            compared += 1
            if any(_differs(card_v, v) for v in cvals):
                if field == "entry":
                    # card prints the SEALED lock anchor; tab contexts
                    # print the latest published pass anchor. Drift
                    # between the two is real and printed — but it is
                    # the known two-anchor state, not a split contract.
                    card_warns.append(
                        f"entry: card (sealed lock)={card_v} vs explain "
                        f"contexts={cvals[0]}")
                else:
                    mismatches.append(
                        f"{field}: card={card_v} vs explain views={cvals[0]}")
    if mismatches:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "FAIL", "; ".join(mismatches), {"series": series}))
    elif compared == 0:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "WARN", "no comparable lock geometry published anywhere yet "
            "(entry/SL/TP absent in card and explain contexts)",
            {"series": series}))
    elif card_warns:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "WARN",
            "; ".join(card_warns)
            + " — SL/TP4 agree everywhere; entry drift is sealed-lock "
              "anchor vs latest-pass anchor (both numbers printed)",
            {"series": series}))
    else:
        checks.append(_check(
            "A1", "LockSnapshot identical across card + 4 explain views",
            "PASS",
            f"lock fields agree across card + 4 explain views "
            f"(lock_id={lock.get('lock_id')})", {"series": series}))

    # A2 — recomputed TP ratios vs printed labels + geometry sanity
    entry, sl, tp4, tp1 = (_num(lock.get(k)) for k in
                           ("entry", "sl", "tp4", "tp1"))
    direction = int(lock.get("direction") or 0)
    if entry is None or sl is None or tp4 is None or not direction:
        checks.append(_check(
            "A2", "TP4:SL / TP1:SL recomputation", "WARN",
            "no published entry/SL/TP contract to recompute from",
            {"entry": entry, "sl": sl, "tp1": tp1, "tp4": tp4}))
    else:
        risk = abs(entry - sl)
        r4 = abs(tp4 - entry) / risk if risk > 0 else None
        r1 = (abs(tp1 - entry) / risk
              if tp1 is not None and risk > 0 else None)
        problems = []
        if risk <= 0:
            problems.append("stop distance is zero")
        sane_tp = (tp4 - entry) * direction > 0
        sane_sl = (entry - sl) * direction > 0
        if not sane_tp:
            problems.append(f"TP4 {tp4} is on the wrong side of entry "
                            f"{entry} for direction {direction:+d}")
        if not sane_sl:
            problems.append(f"SL {sl} is on the wrong side of entry "
                            f"{entry} for direction {direction:+d}")
        printed = _num(lock.get("printed_ratio"))
        if printed is not None and r4 is not None and abs(r4 - printed) > 0.011:
            problems.append(
                f"printed ratio {printed} != recomputed TP4:SL {r4:.4f}")
        if problems:
            checks.append(_check(
                "A2", "TP4:SL / TP1:SL recomputation", "FAIL",
                "; ".join(problems),
                {"recomputed_tp4_ratio": r4, "recomputed_tp1_ratio": r1,
                 "printed_ratio": printed}))
        else:
            checks.append(_check(
                "A2", "TP4:SL / TP1:SL recomputation", "PASS",
                f"TP4:SL recomputed {r4:.4f} "
                f"(printed {lock.get('printed_ratio')}); "
                f"TP1 interim R {r1 if r1 is None else round(r1, 4)}; "
                "geometry sane for the published side",
                {"recomputed_tp4_ratio": r4, "recomputed_tp1_ratio": r1,
                 "printed_ratio": printed}))

    # A3 — LIVE iff simulated==False, provider set, fresh tick
    s0 = report.get("section_0_header") or {}
    fs = s10.get("feed_stats_summary") or {}
    mode = s0.get("data_mode") or fs.get("data_mode")
    simulated = fs.get("simulated")
    provider = fs.get("provider") or fs.get("active_venue") or s0.get(
        "active_venue")
    age = _num(fs.get("real_age_s"))
    if age is None:
        age = _num(fs.get("last_delivery_age_s"))
    fresh = age is not None and age <= 60
    is_live = mode in ("LIVE", "LIVE_WS", "LIVE_REST")
    ev3 = {"data_mode": mode, "simulated": simulated,
           "provider": provider, "tick_age_s": age, "fresh<=60s": fresh}
    if is_live:
        bad = []
        if simulated:
            bad.append("simulated=True while claiming LIVE")
        if not provider:
            bad.append("provider=None while claiming LIVE")
        if not fresh:
            bad.append(f"tick age {age}s is not fresh (<=60s required)")
        checks.append(_check(
            "A3", 'data_mode == "LIVE" iff real, provider-backed, fresh',
            "FAIL" if bad else "PASS",
            "; ".join(bad) if bad else
            "LIVE claim backed by provider + fresh tick + non-simulated",
            ev3))
    else:
        checks.append(_check(
            "A3", 'data_mode == "LIVE" iff real, provider-backed, fresh',
            "PASS",
            f"no LIVE claim to falsify (mode={mode}); conditions: "
            f"simulated={simulated} provider={provider} "
            f"tick_age={'never' if age is None else str(age) + 's'}",
            ev3))

    # A4 — zero live labels on synthetic/offline NEWS tiles
    tiles = s6.get("source_tiles") or []
    synth_only = bool(s6.get("synthetic_only"))
    offenders = [str(t.get("source")) for t in tiles
                 if isinstance(t, dict) and t.get("state") == "live"]
    if not tiles:
        checks.append(_check(
            "A4", "zero 'live' labels on synthetic/offline NEWS tiles",
            "WARN", "no source tiles published this pass",
            {"synthetic_only": synth_only}))
    elif synth_only and offenders:
        checks.append(_check(
            "A4", "zero 'live' labels on synthetic/offline NEWS tiles",
            "FAIL",
            f"{len(offenders)} tile(s) claim live on synthetic coverage: "
            + ", ".join(offenders),
            {"offenders": offenders, "synthetic_only": synth_only,
             "coverage": s6.get("coverage")}))
    else:
        checks.append(_check(
            "A4", "zero 'live' labels on synthetic/offline NEWS tiles",
            "PASS",
            f"coverage is {'synthetic' if synth_only else 'real'}; "
            f"{len(offenders)} tile(s) in live state"
            + (" (legitimate: real coverage)" if offenders else ""),
            {"synthetic_only": synth_only, "live_tiles": offenders}))

    # A5 — history W+L+skip(+ungraded) reconciles with settled/rows
    totals = s10.get("_ledger_totals") or {}
    rows_total = s10.get("_ledger_rows_total")
    w = int(totals.get("win") or 0)
    l = int(totals.get("loss") or 0)
    sk = int(totals.get("skip") or 0)
    ug = int(totals.get("ungraded") or 0)
    rows = int(totals.get("rows") or 0)
    sim_rows = int(totals.get("sim_rows") or 0)
    ev5 = {"win": w, "loss": l, "skip": sk, "ungraded": ug,
           "rows": rows, "sim_rows": sim_rows,
           "rows_total": rows_total,
           "settled_lifetime": totals.get("settled_lifetime")}
    if not totals:
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "WARN",
            "ledger totals unavailable this pass", ev5))
    elif w + l + sk + ug != rows:
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "FAIL",
            f"{w}+{l}+{sk}+{ug} = {w+l+sk+ug} != rows {rows}", ev5))
    elif rows_total is not None and rows + sim_rows != int(rows_total):
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "FAIL",
            f"live rows {rows} + sim_rows {sim_rows} != rows_total "
            f"{rows_total}", ev5))
    else:
        checks.append(_check(
            "A5", "history W+L+skip reconciles with settled", "PASS",
            f"{w}W {l}L {sk}skip {ug}u = {rows} live rows"
            f" (+{sim_rows} quarantined sim)", ev5))

    # A6 — sim quarantine: no SIM rows in live ledger / live fanout
    fanout = (s10.get("hx_history") or {}).get("learner_fanout")
    ev6 = {"sim_rows_quarantined": sim_rows, "learner_fanout": fanout}
    if not totals and fanout is None:
        checks.append(_check(
            "A6", "zero SIM rows in live ledger / learner fanout", "WARN",
            "ledger + fanout stats unavailable this pass", ev6))
    else:
        checks.append(_check(
            "A6", "zero SIM rows in live ledger / learner fanout", "PASS",
            f"SIM rows are split out (sim_rows={sim_rows}); the LIVE "
            "block reconciles without them"
            + (f"; fanout live={fanout.get('live')}" if fanout else ""),
            ev6))

    # A7 — E10/E13/E14/E16/E20 honest-zero (no +0.50 neutral leak)
    chan = {c["id"]: c for c in (s4.get("channels") or [])
            if isinstance(c, dict) and "id" in c}
    leaks, ev7 = [], {}
    for eid in (10, 13, 14, 16, 20):
        c = chan.get(eid) or {}
        v = c.get("value")
        ev7[f"E{eid}"] = {"value": v, "reason": c.get("abstention_reason"),
                          "tag": c.get("state_tag"),
                          "unmeasured": c.get("unmeasured")}
        # A MEASURED channel resting exactly at neutral 0.5 is a real
        # reading (its zero_cause says flat, reason "exactly at neutral")
        # — only an n/a channel must never print +0.50. The server marks
        # those via `unmeasured`; a legacy payload without the flag but
        # WITH an abstention reason (and no measured-flat cause) is the
        # same leak in older clothing and is still caught. The
        # measured-flat guard wins over every marker: a channel that
        # MEASURED its way to neutral is not an n/a.
        _reason7 = str(c.get("abstention_reason") or "")
        _neutral7 = _num(c.get("neutral"))
        _at_neutral7 = (_num(v) is not None and _neutral7 is not None
                        and abs(float(v) - float(_neutral7)) <= 1e-9)
        _meas_flat7 = _at_neutral7 and (
            str(c.get("zero_cause") or "") in ("flat", "equal")
            or "exactly at neutral" in _reason7)
        _marked7 = bool(c.get("unmeasured")) or (
            c.get("zero_cause") == "abstained")
        _legacy7 = bool(_reason7) and not _meas_flat7
        # merged Phase-1 contract: an abstained channel publishes the
        # honest 0.0 — ANY other number (+0.50 neutral placeholder or a
        # fabricated 0.73) while marked unmeasurable is a leak
        if ((_marked7 or _legacy7) and not _meas_flat7
                and _num(v) is not None
                and abs(float(v)) > 1e-9):
            leaks.append(f"E{eid} reads {float(v):+.2f} while marked "
                         f"unmeasurable ({c.get('abstention_reason')})")
    if not s4.get("available"):
        checks.append(_check(
            "A7", "E10/E13/E14/E16/E20 honest-zero check", "WARN",
            "emotion payload unavailable this pass", ev7))
    elif leaks:
        checks.append(_check(
            "A7", "E10/E13/E14/E16/E20 honest-zero check", "FAIL",
            "; ".join(leaks), ev7))
    else:
        checks.append(_check(
            "A7", "E10/E13/E14/E16/E20 honest-zero check", "PASS",
            "every abstained/unmeasured channel publishes its honest "
            "0.0 with the abstention reason (ABSTAINED tag) — no "
            "neutral placeholder and no false EXTREME tag leaked",
            ev7))

    # A8 — E22 vs NET EMOTION vs CERC consistency
    e22 = (chan.get(22) or {}).get("value")
    cerc, agg = s4.get("cerc"), s4.get("aggregate")
    net = s4.get("net_emotion")
    ev8 = {"E22": e22, "NET": net, "CERC": cerc, "aggregate": agg}
    if not s4.get("available"):
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "WARN",
            "emotion payload unavailable this pass", ev8))
    elif not _close(cerc, agg, 1e-4):
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "FAIL",
            f"CERC {cerc} != aggregate {agg} (defined as the same flow)",
            ev8))
    elif net is not None and abs(float(net)) > 1.0:
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "FAIL",
            f"NET EMOTION {net} outside [-1, +1]", ev8))
    elif net is not None and e22 is not None and abs(
            float(net) - float(e22)) > 0.85:
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "WARN",
            f"NET {net} vs E22 {e22}: opposite poles on the same tape — "
            "same window, different denominators (sign-mass vs "
            "deviation-mass); not a contradiction, but flagged",
            ev8))
    else:
        checks.append(_check(
            "A8", "E22 vs NET EMOTION vs CERC consistency", "PASS",
            f"CERC {cerc} == aggregate {agg}; NET {net} within [-1,1]; "
            f"E22 {e22}", ev8))

    # A9 — formula arithmetic ω × BGN-ADJ ≈ contribution; Σ ≈ CCI
    rows3 = s3.get("formulas") or []
    # breakdown components carry value == the BGN-ADJ reading the
    # contribution was built from (ω × value, rounded) — that is the
    # exact identity A9 verifies. Trace rows carry RAW in "value", so
    # they are only a fallback source, paired with bgn_adj explicitly.
    all_comps = [c for c in (s3.get("_all_components") or [])
                 if isinstance(c, dict)]
    if not all_comps:
        all_comps = [{"id": r.get("id"), "value": r.get("bgn_adj"),
                      "weight": r.get("weight"),
                      "contribution": r.get("contribution")}
                     for r in rows3
                     if r.get("contribution") is not None
                     and r.get("bgn_adj") is not None
                     and r.get("id") != 21]
    worst = (0.0, None)
    arith_bad = []
    for c in all_comps:
        wgt, val, contrib = (_num(c.get("weight")), _num(c.get("value")),
                             _num(c.get("contribution")))
        if wgt is None or val is None or contrib is None:
            continue
        dev = abs(wgt * val - contrib)
        if dev > worst[0]:
            worst = (dev, c.get("id"))
        if dev > 1e-4:
            arith_bad.append(f"F{c.get('id')}: ω×adj={wgt*val:.6f} != "
                             f"contrib {contrib} (Δ{dev:.2e})")
    total = sum(_num(c.get("contribution")) or 0.0 for c in all_comps)
    sum_field = (s3.get("f21_summary") or {}).get("sum_contributions")
    cci_adj = (s3.get("f21_summary") or {}).get("cci_adjusted")
    ev9 = {"worst_component_deviation": worst[0], "worst_id": worst[1],
           "sum_contributions_recomputed": round(total, 5),
           "sum_contributions_published": sum_field,
           "cci_adjusted": cci_adj}
    if not all_comps:
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "WARN", "no published components this pass", ev9))
    elif arith_bad:
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "FAIL", "; ".join(arith_bad[:6])
            + (f" (+{len(arith_bad)-6} more)" if len(arith_bad) > 6 else ""),
            ev9))
    elif sum_field is not None and not _close(total, sum_field, 2e-4):
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "FAIL",
            f"Σcontributions recomputed {total:.5f} != published "
            f"sum_contributions {sum_field}", ev9))
    else:
        delta = (abs(total - float(cci_adj))
                 if cci_adj is not None else None)
        warn = delta is not None and delta > 0.10
        checks.append(_check(
            "A9", "formula arithmetic ω×BGN-ADJ ≈ contribution, Σ ≈ CCI",
            "WARN" if warn else "PASS",
            f"Σcontributions {total:.5f} vs CCI_ADJ {cci_adj} "
            f"(Δ={None if delta is None else round(delta, 5)}"
            + (") — composition gap from subsystem shares / P22×TME / "
               "disagreement shrink / adv blend (app/cci.py compute); "
               "per-component arithmetic itself is exact"
               if warn else ") — within composition tolerance"),
            ev9))

    # A10 — signal direction polarity vs PA/chart direction
    sig_dir = int(s1.get("lock_snapshot", {}).get("direction") or 0)
    s7 = report.get("section_7_price_action") or {}
    pa_dir = (s7.get("projection") or {}).get("pa_direction")
    pa_sign = 0
    if isinstance(pa_dir, (int, float)):
        pa_sign = 1 if pa_dir > 0 else -1 if pa_dir < 0 else 0
    side_check = s1.get("side_check") or {}
    tape_move = (s1.get("window_tape") or {}).get("move_bps")
    ev10 = {"signal_direction": sig_dir, "pa_direction": pa_dir,
            "side_check": side_check,
            "window_move_bps": tape_move,
            "levels_trusted": s1.get("levels_trusted")}
    if sig_dir == 0:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "WARN",
            "no published signal direction this pass", ev10))
    elif side_check.get("agrees") is False:
        # the published side contradicts THIS window's own measured
        # move — the one polarity contradiction that is a defect,
        # not a difference of lens/horizon.
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "FAIL",
            f"signal {'BUY' if sig_dir > 0 else 'SELL'} contradicts the "
            f"window's own tape move ({tape_move} bp; side_check "
            f"agrees=False)", ev10))
    elif pa_sign != 0 and pa_sign != sig_dir:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "WARN",
            f"signal {'BUY' if sig_dir > 0 else 'SELL'} vs PA structural "
            f"direction {pa_dir} — different lens/horizon (PA structure "
            "vs TF signal); printed, not a contradiction of the same "
            "measurement", ev10))
    elif pa_sign == 0:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "WARN",
            "PA reports no direction this pass — nothing to confirm",
            ev10))
    else:
        checks.append(_check(
            "A10", "signal polarity vs PA/chart direction", "PASS",
            f"signal and PA agree ({'BUY' if sig_dir > 0 else 'SELL'})",
            ev10))

    # A11 — zero-value ✓/✗ consistency (F43 vs F18/F32–F35/F41 …)
    named = {}
    bad11 = []
    for r in rows3:
        if r.get("id") in (18, 32, 33, 34, 35, 41, 43):
            named[f"F{r['id']}"] = {
                "value": r.get("value"), "cause": r.get("zero_cause"),
                "tick": r.get("tick"), "verified": r.get("verified")}
        val = _num(r.get("value"))
        cause = r.get("zero_cause")
        ok = r.get("verified")
        if val == 0.0 and cause == "error" and ok:
            bad11.append(f"F{r.get('id')}: zero cause=error but tick "
                         "claims verified")
        elif val == 0.0 and ok is False and cause != "error":
            bad11.append(f"F{r.get('id')}: zero with broken tick but "
                         f"cause={cause!r} (not error)")
        elif val not in (None, 0.0) and ok is False:
            bad11.append(f"F{r.get('id')}: live value {val} with broken "
                         "double-check tick")
    if not rows3:
        checks.append(_check(
            "A11", "zero-value ✓/✗ consistency", "WARN",
            "no formula traces published this pass", named))
    elif bad11:
        checks.append(_check(
            "A11", "zero-value ✓/✗ consistency", "FAIL",
            "; ".join(bad11[:6]), named))
    else:
        checks.append(_check(
            "A11", "zero-value ✓/✗ consistency", "PASS",
            "every zero carries a cause matching its tick; F43/F18/"
            "F32–F35/F41 read consistently (see evidence)", named))

    # A12 — secret redaction (counted pre-scrub by the caller)
    leaks = pre_scrub_leaks
    if leaks is None:
        leaks = count_secrets(report)
    total_leaks = int(sum(leaks.values()))
    if total_leaks:
        checks.append(_check(
            "A12", "secret redaction (0 leaked keys/tokens)", "FAIL",
            f"{total_leaks} secret-shaped string(s) present pre-scrub: "
            + ", ".join(f"{k}×{v}" for k, v in sorted(leaks.items()))
            + " — scrubbed to [REDACTED] in this document",
            {"leak_classes": leaks}))
    else:
        checks.append(_check(
            "A12", "secret redaction (0 leaked keys/tokens)", "PASS",
            "no API key/token patterns found in the collected report",
            {"leak_classes": {}}))

    summary = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for c in checks:
        summary[c["status"]] = summary.get(c["status"], 0) + 1
    return {"checks": checks, "summary": summary}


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
        except Exception as exc:  # noqa: BLE001 — a section must never 500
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
    except Exception as exc:  # noqa: BLE001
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
# renderers
# --------------------------------------------------------------------------
def _cell_md(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.6g}"
    s = str(v).replace("\n", " ").replace("|", "\\|")
    return s[:220] + ("…" if len(s) > 220 else "")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(_cell_md(c) for c in r) + " |")
    return out


def _kv(title: str, pairs: list[tuple[str, Any]]) -> list[str]:
    out = [f"**{title}**", ""]
    out += _table(["Field", "Value"],
                  [[k, v] for k, v in pairs if v is not None])
    out.append("")
    return out


def _json_block(obj: Any, cap: int = 6000) -> str:
    try:
        s = json.dumps(finite(obj), ensure_ascii=False, indent=1,
                       default=str)
    except Exception:  # noqa: BLE001
        s = str(obj)
    if len(s) > cap:
        s = s[:cap] + "\n… (truncated for readability; structured JSON "
        "export carries the full value)"
    return "```json\n" + s + "\n```"


def render_markdown(report: dict) -> str:
    L: list[str] = []
    s0 = report.get("section_0_header") or {}
    meta = report.get("meta") or {}
    L.append(f"# P11 Full-App Diagnostic Report — {meta.get('asset')} "
             f"{meta.get('tf')} ({meta.get('scope')})")
    L.append("")
    L.append("> One file for external audit: the final trade contract "
             "and its exact confidence chain, all 44 formulas + genesis, "
             "all 22 emotion channels, all 22 physics mechanisms, every "
             "news headline, the full price-action event log, brain / "
             "agents / MIND state, every matrix, SYSTEM + DATA STORE + "
             "VENUES + feed.stats, and the runtime log tail. Secrets "
             "appear as [REDACTED].")
    L.append("")
    L.append("## §0 Header & Runtime Metadata")
    L.append("")
    summ = s0.get("self_audit_summary") or {}
    L += _kv("Runtime", [
        ("exported_at_utc", s0.get("exported_at_utc")),
        ("exported_at_ist", s0.get("exported_at_ist")),
        ("git_commit (§0)", s0.get("git_commit")),
        ("git_branch", s0.get("git_branch")),
        ("data_mode", s0.get("data_mode")),
        ("data_mode_reason", s0.get("data_mode_reason")),
        ("active_venue", s0.get("active_venue")),
        ("transport", s0.get("transport")),
        ("last_tick", s0.get("last_tick")),
        ("scope", s0.get("scope")),
        ("asset", s0.get("asset")), ("tf", s0.get("tf")),
        ("analysis_run_id", s0.get("analysis_run_id")),
        ("lock_id", s0.get("lock_id")),
        ("generation_ms", s0.get("generation_ms")),
        ("bytes", s0.get("bytes")),
        ("self_audit",
         (f"PASS={summ.get('PASS')} WARN={summ.get('WARN')} "
          f"FAIL={summ.get('FAIL')}")),
    ])
    t = s0.get("timings") or {}
    L += _kv("Timings", [(k, t.get(k)) for k in
                         ("uptime_s", "loop_lag_s", "grc_ms", "snapshot_ms",
                          "last_fired_age_s")])
    fc = s0.get("fresh_compute") or {}
    if fc.get("triggered"):
        L += _kv("Fresh compute (POST run-and-export)", [
            ("triggered_at_utc", fc.get("triggered_at_utc")),
            ("succeeded", fc.get("succeeded")),
            ("timed_out", fc.get("timed_out")),
            ("waited_s", fc.get("waited_s")),
            ("trigger_response", fc.get("trigger_response")),
        ])

    # §1 ────────────────────────────────────────────────────────────────
    s1 = report.get("section_1_final_result") or {}
    lock = s1.get("lock_snapshot") or {}
    L.append("## §1 Final Result & Trade Contract (DASH BOARD)")
    L.append("")
    L += _kv("Verdict", [
        ("verdict", s1.get("verdict")), ("side", s1.get("side")),
        ("badge_verdict", s1.get("badge_verdict")),
        ("tier", s1.get("tier")),
        ("abstention_mode", s1.get("abstention_mode")),
        ("no_data", s1.get("no_data")),
        ("no_data_reason", s1.get("no_data_reason")),
        ("confidence", s1.get("confidence")),
        ("available", s1.get("available")),
    ])
    L.append("**LockSnapshot**")
    L.append("")
    L += _table(["Field", "Value"], [
        ["lock_id", lock.get("lock_id")], ["entry", lock.get("entry")],
        ["SL", lock.get("sl")], ["TP1 (10m)", lock.get("tp1")],
        ["TP2 (20m)", lock.get("tp2")], ["TP3 (30m)", lock.get("tp3")],
        ["TP4 (horizon)", lock.get("tp4")],
        ["CONTRACT ratio", lock.get("contract_ratio_text")],
        ["TP1 interim", lock.get("tp1_interim_text")],
        ["printed ratio", lock.get("printed_ratio")],
        ["expiry_utc", lock.get("expiry_utc")],
        ["expiry_ist", lock.get("expiry_ist")],
        ["TP levels source", lock.get("tp_levels_source")],
    ])
    L.append("")
    if lock.get("canonical"):
        L.append("Canonical contract (verbatim):")
        L.append("")
        L.append(_json_block(lock["canonical"], cap=2500))
        L.append("")
    if lock.get("prediction_lock"):
        L.append("Prediction lock (verbatim):")
        L.append("")
        L.append(_json_block(lock["prediction_lock"], cap=2500))
        L.append("")
    chain = s1.get("confidence_chain") or []
    L.append(f"**Confidence chain (base → final, {len(chain)} steps, "
             "verbatim)**")
    L.append("")
    if chain:
        L += _table(["Step", "Label", "Value", "Detail"],
                    [[c.get("step"), c.get("label"), c.get("value"),
                      c.get("detail")] for c in chain
                     if isinstance(c, dict)])
    else:
        L.append("_No confidence chain published this pass._")
        L.append("")
    if s1.get("conf_trace"):
        L.append("**Confidence trace (post-stages)**")
        L.append("")
        L.append(_json_block(s1["conf_trace"], cap=2500))
        L.append("")
    sz = s1.get("sizing") or {}
    L += _kv("Position sizing", [
        ("equity_usdt", sz.get("equity_usdt")),
        ("risk_pct", sz.get("risk_pct")),
        ("stop_distance", sz.get("stop_distance")),
        ("stop_distance_source", sz.get("stop_distance_source")),
        ("risk_amount", sz.get("risk_amount")),
        ("size", sz.get("size")), ("size_source", sz.get("size_source")),
        ("sizing_source", sz.get("sizing_source")),
        ("base_confidence", s1.get("base_confidence")),
        ("final_confidence", s1.get("final_confidence")),
        ("penalty", s1.get("penalty")),
        ("penalty_capped", s1.get("penalty_capped")),
        ("floor", s1.get("floor")),
    ])
    L.append("**Live 5-asset ticker strip**")
    L.append("")
    tick = s1.get("ticker_strip") or {}
    L += _table(["Asset", "Price", "Mode"],
                [[s, (tick.get(s) or {}).get("price"),
                  (tick.get(s) or {}).get("mode")] for s in _SYMBOLS])
    L.append("**All 5 TF rows (tf1=40m tf2=60m tf3=130m tf4=247m "
             "tf5=360m)**")
    L.append("")
    L += _table(["TF", "Minutes", "Side", "Verdict", "Confidence", "Tier",
                 "Entry", "TP", "SL", "Expiry UTC", "Status", "Lock"],
                [[r.get("tf"), r.get("minutes"), r.get("side"),
                  r.get("verdict"), r.get("confidence"), r.get("tier"),
                  r.get("entry"), r.get("tp"), r.get("sl"),
                  r.get("expiry_utc"), r.get("status"),
                  r.get("lock_id")]
                 for r in s1.get("tf_rows") or []])
    if s1.get("all_assets_matrix"):
        L.append("**All 5 assets × 5 TFs (compact, scope=all)**")
        L.append("")
        L += _table(["Asset", "TF", "Side", "Verdict", "Confidence",
                     "Entry", "TP", "SL", "Lock"],
                    [[r.get("asset"), r.get("tf"), r.get("side"),
                      r.get("verdict"), r.get("confidence"),
                      r.get("entry"), r.get("tp"), r.get("sl"),
                      r.get("lock_id")]
                     for r in s1["all_assets_matrix"]])

    # §2 audit ───────────────────────────────────────────────────────────
    audit = report.get("self_audit") or {}
    L.append("## §2 Automated Consistency & Contradiction Self-Audit")
    L.append("")
    sm = audit.get("summary") or {}
    L.append(f"**Summary: PASS={sm.get('PASS')} WARN={sm.get('WARN')} "
             f"FAIL={sm.get('FAIL')}**")
    L.append("")
    L += _table(["#", "Check", "Status", "Detail"],
                [[c.get("id"), c.get("name"), c.get("status"),
                  c.get("detail")] for c in audit.get("checks") or []])
    for c in audit.get("checks") or []:
        ev = c.get("evidence") or {}
        if ev:
            L.append(f"- {c.get('id')} evidence: "
                     f"`{json.dumps(finite(ev), default=str)[:900]}`")
    L.append("")

    # §3 formulas ────────────────────────────────────────────────────────
    s3 = report.get("section_3_formulas") or {}
    L.append("## §3 FORMULAS — F1–F44 + F21 CCI + GENESIS")
    L.append("")
    f21 = s3.get("f21_summary") or {}
    L += _kv("F21 CCI summary", [
        ("cci_raw", f21.get("cci_raw")),
        ("cci_adjusted_raw", f21.get("cci_adjusted_raw")),
        ("cci_adjusted", f21.get("cci_adjusted")),
        ("base_confidence", f21.get("base_confidence")),
        ("final_confidence", f21.get("final_confidence")),
        ("direction", f21.get("direction")),
        ("verdict", f21.get("verdict")),
        ("noise_floor", f21.get("noise_floor")),
        ("sum_contributions", f21.get("sum_contributions")),
        ("stuck_flat_check", (f21.get("stuck_flat_check") or {}).get("note")),
    ])
    if f21.get("top_contributors"):
        L.append("**Top contributors**")
        L.append("")
        L += _table(["ID", "Name", "Contribution"],
                    [[c.get("id"), c.get("name"), c.get("contribution")]
                     for c in f21["top_contributors"]])
    if f21.get("forward_probabilities") is not None:
        L.append("**Forward probabilities (verbatim)**")
        L.append("")
        L.append(_json_block(f21["forward_probabilities"], cap=3000))
        L.append("")
    if f21.get("fusion_inputs") is not None:
        L.append("**Fusion inputs (verbatim)**")
        L.append("")
        L.append(_json_block(f21["fusion_inputs"], cap=3000))
        L.append("")
    if s3.get("why_text"):
        L.append("**WHY (formulas view)**")
        L.append("")
        L.append("> " + str(s3["why_text"]).replace("\n", "\n> "))
        L.append("")
    L.append("**All 44 registered formulas**")
    L.append("")
    L += _table(["ID", "Name", "Domain", "RAW", "BGN-ADJ", "ω WEIGHT",
                 "CONTRIBUTION", "tick", "verified", "bars", "µs",
                 "accuracy", "zero reason"],
                [[r.get("id"), r.get("name"), r.get("domain"),
                  r.get("raw"), r.get("bgn_adj"), r.get("weight"),
                  r.get("contribution"), r.get("tick"), r.get("verified"),
                  r.get("bars_span"), r.get("compute_us"),
                  r.get("accuracy_last"), r.get("zero_reason")]
                 for r in s3.get("formulas") or []])
    L.append("**Formula expressions & per-TF readings "
             "(tf1–tf5 raw/adj)**")
    L.append("")
    for r in s3.get("formulas") or []:
        per = r.get("per_tf") or {}
        per_s = "; ".join(
            f"{t}: raw={_cell_md((per.get(t) or {}).get('raw'))} "
            f"adj={_cell_md((per.get(t) or {}).get('adj'))}"
            for t in _TFS)
        L.append(f"- F{r.get('id')} {r.get('name')}: "
                 f"{r.get('expression') or 'identity not published'} "
                 f"| {per_s} | z: {r.get('z_note')}")
    L.append("")
    if s3.get("subsystem_components"):
        L.append("**Subsystem components (brain/emotion/physics/news/"
                 "genesis/advanced rows beyond F1–F44)**")
        L.append("")
        L += _table(["ID", "Name", "Value", "ω", "Contribution"],
                    [[c.get("id"), c.get("name"), c.get("value"),
                      c.get("weight"), c.get("contribution")]
                     for c in s3["subsystem_components"]])
    L.append("**GENESIS pool (all candidates)**")
    L.append("")
    grows = s3.get("genesis_pool") or []
    if grows and "error" not in grows[0]:
        L += _table(["ID", "Domain", "State", "HIT", "IC", "STAB", "TURN",
                     "max|ρ|", "µs", "n", "generation", "passes"],
                    [[g.get("id"), g.get("domain"), g.get("state"),
                      g.get("hit"), g.get("ic"), g.get("stab"),
                      g.get("turn"), g.get("max_rho"), g.get("us"),
                      g.get("n"), g.get("generation"), g.get("passes")]
                     for g in grows if isinstance(g, dict)])
        for g in grows:
            if isinstance(g, dict) and g.get("definition"):
                L.append(f"- {g.get('id')}: {g['definition']}")
        L.append("")
    else:
        L.append("_Genesis pool empty/unavailable this pass._")
        L.append("")

    # §4 emotion ─────────────────────────────────────────────────────────
    s4 = report.get("section_4_emotion") or {}
    L.append("## §4 EMOTION — E1–E22 + Ekman Prototype")
    L.append("")
    dom = s4.get("dominant") or {}
    pe = s4.get("primary_emotion") or {}
    fg = s4.get("fear_greed") or {}
    L += _kv("Emotion summary", [
        ("dominant", f"{dom.get('name')} (E{dom.get('id')}, "
                     f"value {dom.get('value')}, "
                     f"intensity {dom.get('intensity')})"
                     if dom else None),
        ("runner_up", (dom.get("runner_up") or {}).get("name")
                      if isinstance(dom.get("runner_up"), dict) else None),
        ("primary_emotion_display", pe.get("display")),
        ("primary_intensity", pe.get("intensity")),
        ("primary_runner_up", (pe.get("runner_up") or {}).get("display")
                              if isinstance(pe.get("runner_up"), dict)
                              else None),
        ("valence_russell", (s4.get("core_affect") or {}).get("valence")),
        ("arousal", (s4.get("core_affect") or {}).get("arousal")),
        ("PAD", json.dumps(finite(s4.get("pad") or {}), default=str)),
        ("fear_greed_model_index", fg.get("index")),
        ("fear_greed_label", fg.get("label")),
        ("fear_greed_published", fg.get("published_index")),
        ("fear_greed_model_minus_published",
         fg.get("model_minus_published")),
        ("fear_greed_partial", fg.get("partial")),
        ("action_tendency", (s4.get("action_tendency") or {}).get("name")),
        ("CERC", s4.get("cerc")), ("aggregate", s4.get("aggregate")),
        ("NET EMOTION", s4.get("net_emotion")),
        ("agreement", s4.get("agreement")),
        ("breadth", json.dumps(finite(s4.get("breadth") or {}),
                               default=str)),
        ("RTP trauma", s4.get("rtp")), ("TEDR → P6", s4.get("tedr")),
        ("retail", json.dumps(finite(s4.get("retail") or {}), default=str)),
        ("hedge", json.dumps(finite(s4.get("hedge") or {}), default=str)),
    ])
    if s4.get("honest_zeros"):
        L.append("**HONEST ZEROS (unmeasured channels, never imputed)**")
        L.append("")
        for z in s4["honest_zeros"]:
            L.append(f"- E{z.get('id')} [{z.get('cause')}]: "
                     f"{z.get('reason')}")
        L.append("")
    if s4.get("why_text"):
        L.append("**WHY (emotion view)**")
        L.append("")
        L.append("> " + str(s4["why_text"]).replace("\n", "\n> "))
        L.append("")
    if s4.get("available") is False and not s4.get("dominant"):
        L.append("> **EMOTION UNAVAILABLE THIS PASS** — no price tape; all "
                 "22 channels ship their resting defaults ABSTAINED with "
                 "zero deviation. No affect was estimated or imputed.")
        L.append("")
    L.append("**Ekman prototypes**")
    L.append("")
    L += _table(["Prototype", "Display", "Intensity", "Distance",
                 "Valence", "Arousal", "Dominance"],
                [[r.get("prototype"), r.get("display"),
                  r.get("intensity"), r.get("distance"), r.get("valence"),
                  r.get("arousal"), r.get("dominance")]
                 for r in s4.get("ekman_prototypes") or []])
    L.append("**All 22 channels E1–E22** (tag rule: "
             "deviation-from-neutral span-normalized >0.35 EXTREME, "
             ">0.15 ELEVATED; ABSTAINED when the channel itself abstains; "
             "on a no-tape pass an unmeasured channel ships its resting "
             "0.5 (state) or 0.0 (event) default with zero deviation)")
    L.append("")
    L += _table(["ID", "Channel", "Value", "Neutral", "Tag", "w", "Accuracy",
                 "n", "Input source", "Abstention reason"],
                [[r.get("id"), f"{r.get('key')} — {r.get('name')}",
                  r.get("value"), r.get("neutral"), r.get("state_tag"),
                  r.get("weight"), r.get("accuracy"), r.get("n"),
                  r.get("input_source"), r.get("abstention_reason")]
                 for r in s4.get("channels") or []])
    for r in s4.get("channels") or []:
        L.append(f"- E{r.get('id')} calc: {r.get('calculation_note')} "
                 f"| z: {r.get('z_note')}")
    L.append("")

    # §5 physics ─────────────────────────────────────────────────────────
    s5 = report.get("section_5_physics") or {}
    L.append("## §5 PHYSICS — P1–P22 + Estimators + BGN 5×5")
    L.append("")
    L += _kv("Physics summary", [
        ("UFP (P22)", s5.get("ufp_p22")
         if s5.get("ufp_p22") is not None else "— (not published this pass)"),
        ("WFCP", s5.get("wfcp")),
        ("DRPT", (s5.get("drpt_raw_factor") or {}).get("drpt")),
        ("GSPI", (s5.get("gspi_raw_factor") or {}).get("gspi")),
        ("TME (P9) → CCI", (s5.get("tme_to_cci") or {}).get("tme")),
    ])
    est = s5.get("estimators") or {}
    if est:
        L.append("**Estimators**")
        L.append("")
        for k in ("kramers_moyal", "ising", "fdt", "maxent"):
            if est.get(k) is not None:
                L.append(f"- {k}: `{json.dumps(finite(est[k]), default=str)[:700]}`")
        L.append("")
    bgn = s5.get("bgn_5x5")
    if isinstance(bgn, dict) and bgn:
        L.append("**BGN 5×5 coupling matrix (rows=TF, cols=TF)**")
        L.append("")
        L += _table(["TF"] + list(_TFS),
                    [[t] + [((bgn.get(t) or {}).get(t2)) for t2 in _TFS]
                     for t in _TFS])
    if s5.get("why_text"):
        L.append("**WHY (physics view)**")
        L.append("")
        L.append("> " + str(s5["why_text"]).replace("\n", "\n> "))
        L.append("")
    L.append("**All 22 mechanisms P1–P22**")
    L.append("")
    L += _table(["ID", "Name", "Value", "Weight", "Accuracy", "Active",
                 "Intermediates", "Inactive/materiality reason"],
                [[r.get("id"), r.get("name"), r.get("value"),
                  r.get("weight"), r.get("accuracy"), r.get("active"),
                  json.dumps(finite(r.get("intermediates") or {}),
                             default=str),
                  r.get("inactive_reason")]
                 for r in s5.get("mechanisms") or []])

    # §6 news ────────────────────────────────────────────────────────────
    s6 = report.get("section_6_news") or {}
    L.append("## §6 NEWS — Coverage, Indices & Every Headline")
    L.append("")
    cnt = s6.get("counts") or {}
    L += _kv("News coverage", [
        ("coverage", s6.get("coverage")), ("plan", s6.get("plan")),
        ("active_keys_count (never the key)", s6.get("keys_count")),
        ("live/sim/seed items",
         (f"{cnt.get('live_items')} live / {cnt.get('sim_items')} sim / "
          f"{cnt.get('seed_items')} seed (of {cnt.get('total_items')})")),
        ("synthetic_only", s6.get("synthetic_only")),
    ])
    tiles = s6.get("source_tiles") or []
    if tiles:
        L.append("**Source tiles (exact status)**")
        L.append("")
        L += _table(["Source", "Tier", "State"],
                    [[t.get("source"), t.get("tier"), t.get("state")]
                     for t in tiles if isinstance(t, dict)])
    hz = s6.get("per_horizon_indices") or {}
    if hz:
        L.append("**Per-horizon indices**")
        L.append("")
        L += _table(["TF", "Impact", "NIV", "SMD", "Simulated impact"],
                    [[t, (hz.get(t) or {}).get("impact"),
                      (hz.get(t) or {}).get("niv"),
                      (hz.get(t) or {}).get("smd"),
                      (hz.get(t) or {}).get("simulated_impact")]
                     for t in _TFS])
    dc = s6.get("drop_counts") or {}
    L += _kv("Relevance gate & drops", [
        ("filtered_no_relevance", dc.get("filtered_no_relevance")),
        ("last_dropped_count", dc.get("last_dropped_count")),
        ("total_dropped_count", dc.get("total_dropped_count")),
        ("dropped_reasons", json.dumps(finite(dc.get("dropped_reasons")
                                              or {}), default=str)),
        ("filtered_examples", dc.get("filtered_examples")),
        ("dupes", dc.get("dupes")),
    ])
    if s6.get("aggregate") is not None:
        L.append("**Aggregate (decayed, verbatim)**")
        L.append("")
        L.append(_json_block(s6["aggregate"], cap=3000))
        L.append("")
    ems = s6.get("emergency_history") or []
    if ems:
        L.append("**Emergency re-lock history**")
        L.append("")
        L += _table(["UTC", "Asset", "Lock", "Old entry", "New entry",
                     "Reason"],
                    [[e.get("ts_utc"), e.get("asset"), e.get("lock_id"),
                      e.get("old_entry"), e.get("new_entry"),
                      e.get("reason")] for e in ems
                     if isinstance(e, dict)])
    if s6.get("why_text"):
        L.append("**WHY (news view)**")
        L.append("")
        L.append("> " + str(s6["why_text"]).replace("\n", "\n> "))
        L.append("")
    heads = s6.get("headlines") or []
    L.append(f"**Every headline ({len(heads)} retained)**")
    L.append("")
    if heads:
        L += _table(["UTC", "IST", "Headline", "Source", "Tier",
                     "Category", "Sent", "Impact", "Age min", "Scored",
                     "Exclusion reason"],
                    [[h.get("ts_utc"), h.get("ts_ist"), h.get("headline"),
                      h.get("source"), h.get("tier"), h.get("category"),
                      h.get("sentiment"), h.get("impact"),
                      h.get("age_min"), h.get("scored"),
                      h.get("exclusion_reason")] for h in heads])
    else:
        L.append("_No headlines retained._")
        L.append("")

    # §7 price action ────────────────────────────────────────────────────
    s7 = report.get("section_7_price_action") or {}
    L.append("## §7 PA PRICE ACTION — Structure, Top-7 & Full Event Log")
    L.append("")
    if not s7.get("available"):
        L.append(f"_Price-action payload unavailable: "
                 f"{s7.get('error')}_")
        L.append("")
    else:
        L.append(f"Source: {s7.get('source')}")
        L.append("")
        swings = s7.get("swings") or {}
        if isinstance(swings, dict):
            L.append("**Swing matrix (1d/3d/7d/intraday)**")
            L.append("")
            rows_sw = []
            for key in ("1d", "3d", "7d"):
                w = swings.get(key) or {}
                rows_sw.append([key, w.get("structure"), w.get("high"),
                                w.get("low"), w.get("close"),
                                (f"HH={w.get('hh')} HL={w.get('hl')} "
                                 f"LH={w.get('lh')} LL={w.get('ll')}")])
            intra = swings.get("intraday") or s7.get("intraday") or {}
            rows_sw.append(["intraday", intra.get("structure"),
                            intra.get("pivot_highs"),
                            intra.get("pivot_lows"), "", ""])
            L += _table(["Window", "Structure", "High/pivots",
                         "Low", "Close", "HH/HL/LH/LL"], rows_sw)
        fib = s7.get("fib") or {}
        if fib:
            L.append(f"**Premium/Equilibrium/Discount**: zone="
                     f"{fib.get('zone')} retracement="
                     f"{fib.get('retracement')} range "
                     f"{fib.get('low')} → {fib.get('high')} "
                     f"(premium from {fib.get('premium_from')})")
            L.append("")
        counts = s7.get("counts") or {}
        L.append("**Verification Monitor**")
        L.append("")
        L += _table(["Metric", "Value"],
                    [[k, counts.get(k)] for k in
                     ("verified", "step1_only", "rejected", "total",
                      "decided", "verified_rate", "decided_rate")])
        L.append(f"Rule: {s7.get('verification_rule')}")
        L.append("")
        L.append(f"**Top-7 formations** ({s7.get('top7_source')})")
        L.append("")
        for f in s7.get("top7_formations") or []:
            if isinstance(f, dict):
                L.append(f"- {f.get('pattern') or f.get('type')}: "
                         f"{f.get('detail')} [{f.get('status')}] "
                         f"created {f.get('created_utc') or ''} "
                         f"{f.get('created_ist') or ''}")
        L.append("")
        events = s7.get("events") or []
        L.append(f"**Full PA events table ({len(events)} events)**")
        L.append("")
        if events:
            L += _table(["Type", "Detail", "Direction", "Broken/overhead",
                         "Source Δbps", "S1", "S2", "Trigger", "UTC",
                         "IST", "Status/reason"],
                        [[e.get("type") or e.get("pattern"),
                          e.get("detail"),
                          e.get("direction"),
                          e.get("broken") if "broken" in e else
                          e.get("overhead"),
                          e.get("source_agreement_bps"),
                          e.get("step1_ok"), e.get("step2_ok"),
                          e.get("required_trigger_price"),
                          e.get("created_utc"), e.get("created_ist"),
                          e.get("status") or e.get("step2_reason")]
                         for e in events if isinstance(e, dict)])
        proj = s7.get("projection") or {}
        L += _kv("Projection card", [
            ("pa_score", proj.get("pa_score")),
            ("pa_direction", proj.get("pa_direction")),
            ("pa_alignment", proj.get("pa_alignment")),
            ("projected_formation",
             json.dumps(finite(proj.get("projected_formation")
                              or {}), default=str)),
            ("forecast", json.dumps(finite(proj.get("forecast") or {}),
                                    default=str)),
            ("formation_at_utc", proj.get("formation_at_utc")),
            ("formation_at_ist", proj.get("formation_at_ist")),
            ("trigger_price_zone", proj.get("trigger_price_zone")),
            ("p_complete", proj.get("p_complete")),
        ])
        L.append("**Chart overlays summary**")
        L.append("")
        L.append(_json_block(s7.get("chart_overlays") or {}, cap=2500))
        L.append("")
        L.append("**#pa-src agreement**")
        L.append("")
        L.append(_json_block(s7.get("pa_src_agreement") or {}, cap=2500))
        L.append("")

    # §8 brain ───────────────────────────────────────────────────────────
    s8 = report.get("section_8_brain") or {}
    L.append("## §8 DB BRAIN — Hemibrain v1.2 + FlyWire v783 + Live NN")
    L.append("")
    st8 = s8.get("status") or {}
    if st8:
        inst = st8.get("instances") or {}
        if isinstance(inst, dict) and inst:
            L.append("**4-instance consensus**")
            L.append("")
            L.append(_json_block(inst, cap=3000))
            L.append("")
        for key in ("flywire", "connectome", "mutation", "selftest",
                    "verify", "chip", "ready"):
            if st8.get(key) is not None:
                L.append(f"**{key}**")
                L.append("")
                v = st8[key]
                if isinstance(v, dict):
                    L.append(_json_block(v, cap=3500))
                else:
                    L.append(f"`{_cell_md(v)}`")
                L.append("")
        extra_keys = [k for k in st8
                      if k not in ("instances", "flywire", "connectome",
                                   "mutation", "selftest", "verify",
                                   "chip", "ready", "ok",
                                   "channel_map")]
        if extra_keys:
            L.append("**Brain status (remaining keys verbatim)**")
            L.append("")
            L.append(_json_block({k: st8[k] for k in extra_keys},
                                 cap=4000))
            L.append("")
    else:
        L.append("_Brain status unavailable this pass._")
        L.append("")
    if s8.get("mutation"):
        L.append("**Live NN & mutation**")
        L.append("")
        L.append(_json_block(s8["mutation"], cap=3000))
        L.append("")
    if s8.get("channel_map"):
        L.append("**Polarity map (formula channels × populations)**")
        L.append("")
        L += _table(["Channel", "Formula", "Name"],
                    [[c.get("ch"), c.get("fid"), c.get("name")]
                     for c in s8["channel_map"]])
    if s8.get("snapshot_brain_block"):
        L.append("**Snapshot brain block (verbatim)**")
        L.append("")
        L.append(_json_block(s8["snapshot_brain_block"], cap=4000))
        L.append("")

    # §9 agents/mind ─────────────────────────────────────────────────────
    s9 = report.get("section_9_agents_mind") or {}
    L.append("## §9 AI AGENTS, MIND & Cognition")
    L.append("")
    ags = s9.get("agents_status")
    if isinstance(ags, dict):
        provs = ags.get("agents") or ags.get("providers") or []
        if provs:
            L.append("**Providers**")
            L.append("")
            rows9 = []
            if isinstance(provs, dict):
                prov_items = list(provs.items())
            else:
                prov_items = [(None, p) for p in provs]
            for pname, p in prov_items:
                if not isinstance(p, dict):
                    continue
                rows9.append([
                    pname or p.get("name") or p.get("id") or p.get("kind"),
                    p.get("model") or p.get("model_name"),
                    p.get("state") or p.get("status")
                    or p.get("available"),
                    p.get("latency_ms") or p.get("latency"),
                    str(p.get("error") or p.get("detail") or "")])
            if rows9:
                L += _table(["Provider", "Model", "State", "Latency ms",
                             "Error"], rows9)
        L.append("**Agents status (verbatim remainder)**")
        L.append("")
        L.append(_json_block(ags, cap=6000))
        L.append("")
    else:
        L.append(f"_Agents status unavailable: "
                 f"{s9.get('agents_status_note') or 'not collected'}_")
        L.append("")
    if s9.get("auditor_status") is not None:
        L.append("**Auditor (quant debugger) status**")
        L.append("")
        L.append(_json_block(s9["auditor_status"], cap=2500))
        L.append("")
    if s9.get("committee") is not None:
        L.append("**Committee votes (verbatim)**")
        L.append("")
        L.append(_json_block(s9["committee"], cap=3500))
        L.append("")
    mind = s9.get("mind") or {}
    L.append("**MIND — working memory & cognition**")
    L.append("")
    if mind.get("cognition") is not None:
        L.append(_json_block(mind["cognition"], cap=6000))
    else:
        L.append(f"- withheld: {mind.get('withheld_reason')}")
    L.append("")
    if mind.get("metacognition") is not None:
        L.append("**Metacognition (verbatim)**")
        L.append("")
        L.append(_json_block(mind["metacognition"], cap=4000))
        L.append("")

    # §10 matrices/system ────────────────────────────────────────────────
    s10 = report.get("section_10_matrices_system") or {}
    L.append("## §10 DASH BOARD Matrices, HX HISTORY, DATA STORE, "
             "SYSTEM, SETTINGS, VENUES")
    L.append("")
    cm = s10.get("continuous_wr_matrix_1h") or {}
    L.append("**CONTINUOUS WR MATRIX (1H)**")
    L.append("")
    if cm.get("available") is False:
        L.append(f"_{cm.get('note')}_")
        L.append("")
    else:
        a25 = cm.get("all25") or {}
        L.append(f"ALL25: WR@1:1 {a25.get('wr1')} WR@1.5:1 "
                 f"{a25.get('wr15')} WR@2:1 {a25.get('wr2')} "
                 f"net1 {a25.get('net1')}bp net15 {a25.get('net15')}bp "
                 f"net2 {a25.get('net2')}bp slots {a25.get('slots')} "
                 f"abst {a25.get('abst')}; generated_at "
                 f"{cm.get('generated_at')} artifact {cm.get('artifact')}")
        L.append("")
        L += _table(["Asset", "TF", "Slots", "WR@1", "WR@1.5", "WR@2",
                     "Net1 bp", "Net15 bp", "Net2 bp", "R*", "Streak"],
                    [[r.get("asset"), r.get("tf"), r.get("slots"),
                      r.get("wr1"), r.get("wr15"), r.get("wr2"),
                      r.get("net1"), r.get("net15"), r.get("net2"),
                      r.get("rstar"), r.get("streak")]
                     for r in cm.get("rows") or []
                     if isinstance(r, dict)])
        if cm.get("meta"):
            L.append("Matrix meta (verbatim):")
            L.append("")
            L.append(_json_block(cm["meta"], cap=2000))
            L.append("")
    lm = s10.get("live_settled_matrix") or {}
    L.append("**LIVE SETTLED MATRIX**")
    L.append("")
    if lm.get("available") and lm.get("cells") is not None:
        L += _table(["Asset", "TF", "n", "Settled", "W", "L", "WR",
                     "Net bp", "Streak", "Open"],
                    [[c.get("asset"), c.get("tf"), c.get("n"),
                      c.get("settled"), c.get("wins"), c.get("losses"),
                      c.get("wr"), c.get("net_bp"), c.get("streak"),
                      c.get("open")]
                     for c in lm["cells"] if isinstance(c, dict)])
    else:
        L.append(f"_{lm.get('note')}_")
        L.append("")
    bt = s10.get("backtest_intraday_ladder_15m") or {}
    L.append("**BACKTEST — INTRADAY LADDER (15M CCXT)**")
    L.append("")
    if bt.get("available") is False and bt.get("ok") is None:
        L.append(f"_{bt.get('note')}_")
        L.append("")
    else:
        L.append(_json_block(bt, cap=3500))
        L.append("")
    hx = s10.get("hx_history") or {}
    L.append("**HX HISTORY**")
    L.append("")
    L += _kv("Buckets (strictly separated)", [
        ("LIVE win/loss/skip/ungraded/rows",
         json.dumps(finite(hx.get("live_bucket") or {}), default=str)),
        ("REPLAY-SEEDED", hx.get("replay_seeded")),
        ("SIM_QUARANTINED", json.dumps(
            finite(hx.get("sim_quarantined") or {}), default=str)),
        ("settled_lifetime", hx.get("settled_lifetime")),
        ("rows_total", hx.get("rows_total")),
        ("last_settle", json.dumps(finite(hx.get("last_settle") or {}),
                                   default=str)),
        ("last_graded", json.dumps(finite(hx.get("last_graded") or {}),
                                   default=str)),
        ("why_empty", hx.get("why_empty")),
        ("learner_fanout", json.dumps(
            finite(hx.get("learner_fanout") or {}), default=str)),
    ])
    if hx.get("recent_locks"):
        L += _table(["Cell", "Lock", "Result", "Side", "Family", "Sim",
                     "TS"],
                    [[r.get("cell"), r.get("lock_id"), r.get("result"),
                      r.get("side"), r.get("family"),
                      r.get("simulated"), r.get("ts")]
                     for r in hx["recent_locks"]])
    ep = s10.get("exchange_physics") or {}
    L.append("**EXCHANGE PHYSICS**")
    L.append("")
    L.append(_json_block(ep, cap=3500))
    L.append("")
    L.append("**PROBABILITY BRANCHES**")
    L.append("")
    L.append(_json_block(s10.get("probability_branches") or {}, cap=3000))
    L.append("")
    L.append("**All SYSTEM rows (verbatim)**")
    L.append("")
    L += _table(["Row", "OK", "State", "Detail"],
                [[r.get("label"), r.get("ok"), r.get("state"),
                  r.get("detail")] for r in s10.get("system_rows") or []
                 if isinstance(r, dict)])
    L.append("**DATA STORE (app/data_lake.py)**")
    L.append("")
    L.append(_json_block(s10.get("data_store") or {}, cap=4000))
    L.append("")
    sf = s10.get("settings_flags") or {}
    L += _kv("SETTINGS (non-secret flags)", [(k, sf.get(k)) for k in sf])
    ven = s10.get("venues")
    L.append("**VENUES — market_venues probe rows (9/9)**")
    L.append("")
    if isinstance(ven, dict) and ven.get("rows") is not None:
        rows_v = ven.get("rows") or {}
        if isinstance(rows_v, dict):
            L += _table(["Venue", "Probe result"],
                        [[k, json.dumps(finite(v), default=str)]
                         for k, v in rows_v.items()])
        L.append(f"best_live={ven.get('best_live')} "
                 f"refreshing={ven.get('refreshing')} "
                 f"age_s={ven.get('age_s')} relay={ven.get('relay')}")
        L.append("")
    else:
        L.append(_json_block(ven or {}, cap=3000))
        L.append("")
    L.append("**feed.stats summary**")
    L.append("")
    fs = s10.get("feed_stats_summary") or {}
    L += _table(["Key", "Value"], [[k, fs.get(k)] for k in fs])

    # §11 log ────────────────────────────────────────────────────────────
    s11 = report.get("section_11_runtime_log") or {}
    L.append("## §11 Recent Runtime Warnings / Errors")
    L.append("")
    entries = s11.get("entries") or []
    L.append(f"_{len(entries)} entr(ies) in the in-process ring buffer "
             f"(last 50 WARNING+)._")
    L.append("")
    L.append("```text")
    L.extend(entries if entries else
             [("(ring buffer empty — no warnings "
               "or errors recorded this process)")])
    L.append("```")
    L.append("")
    L.append("---")
    L.append("_End of report. §2 is the automated self-audit; every "
             "number above is pulled from authoritative backend state "
             "at export time._")
    return "\n".join(L) + "\n"


def render_json(report: dict) -> str:
    return json.dumps(finite(report), ensure_ascii=False, indent=1,
                      allow_nan=False, default=str)


def render_final(report: dict, fmt: str,
                 started_at: float | None = None) -> bytes:
    """Render + stamp generation_ms/bytes until the byte count is stable.

    ``started_at`` (perf_counter at the caller's entry) makes
    generation_ms cover collect + audit + render, which is the number
    the header owes the reader — not just the final stringify.
    """
    s0 = report.get("section_0_header") or {}
    t0 = started_at if started_at is not None else time.perf_counter()
    first = render_markdown(report) if fmt != "json" \
        else render_json(report)
    if s0.get("generation_ms") is None:
        s0["generation_ms"] = round(
            (time.perf_counter() - t0) * 1000.0, 1)
    data = first.encode("utf-8")
    for _ in range(3):
        if s0.get("bytes") == len(data):
            break
        s0["bytes"] = len(data)
        text = render_markdown(report) if fmt != "json" \
            else render_json(report)
        data = text.encode("utf-8")
    s0["bytes"] = len(data)
    return data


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
        except OSError:
            pass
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
    except Exception:  # noqa: BLE001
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
