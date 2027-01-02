"""Inline FastAPI HTTP & WebSocket route definitions (registered before StaticFiles)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import threading
import time
from typing import Any

from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from .config import BACKFILL_BARS, SYMBOL_ORDER, SYMBOLS, TF_ORDER, TIMEFRAMES
from .engine_geometry import run_pass
from .feed import _family
from .formulas import FORMULA_NAMES
from .main_core import (
    SNAPSHOT_TTL_S,
    _ingest_job,
    _kick_snapshot_refresh,
    _snap_cache,
    _snap_lock,
    _snapshot_payload,
    app,
    engine,
    feed,
    log,
    manager,
)
from .silence import record as _silence_rec


@app.get("/api/snapshot")
async def snapshot() -> Response:
    # Phase-2: the last COMPLETED snapshot is served immediately, even when
    # it is past its TTL; a background rebuild refreshes it. Only the very
    # first request after boot (no snapshot yet) waits for a build. Readers
    # therefore never queue behind ANALYSE or warm-up CPU work.
    with _snap_lock:
        raw = _snap_cache["bytes"]
        age = time.time() - _snap_cache["at"]
    if raw:
        if age >= SNAPSHOT_TTL_S:
            _kick_snapshot_refresh()
        return Response(content=raw, media_type="application/json",
                        headers={"X-Snapshot-Age-S": f"{age:.2f}",
                                 "X-Snapshot-Stale": "1" if age >= SNAPSHOT_TTL_S else "0"})
    await run_pass(_snapshot_payload)
    with _snap_lock:
        raw = _snap_cache["bytes"]
    return Response(content=raw, media_type="application/json",
                    headers={"X-Snapshot-Age-S": "0.00", "X-Snapshot-Stale": "0"})


@app.get("/api/formula-traces")
async def formula_traces(symbol: str = "BTC", tf: str = "tf1") -> JSONResponse:
    """§2 per-formula trace (µs/span/guard/zero reason/double check) —
    fetched on demand by the formulas view, never broadcast."""
    return JSONResponse({"ok": True,
                         "traces": engine.formula_traces_payload(symbol, tf)})


@app.get("/api/formula-history")
async def formula_history(symbol: str = "BTC", tf: str = "tf1") -> JSONResponse:
    """Sparklines + accuracy rings for all 31 core / 22 emotion / 22
    physics formulas of one (asset, timeframe) — Section 9 panels."""
    if symbol not in SYMBOLS or tf not in TIMEFRAMES:
        return JSONResponse({"ok": False, "error": "unknown symbol/tf"},
                            status_code=400)
    return JSONResponse({"ok": True,
                         **engine.formula_history(symbol, tf)})


def _finite_json(obj):
    """Replace NaN/±inf (not valid JSON) with None, recursively."""
    import math as _m
    if isinstance(obj, float):
        return obj if _m.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_json(v) for v in obj]
    return obj


@app.get("/api/rl/status")
async def rl_status() -> JSONResponse:
    """Reinforcement-learning console: error-finder actions, active
    weight dampers, issue-threshold bandit, and the HONEST accuracy
    target tracker (real number + gap — never a faked90%)."""
    from .rlsys import get_rl
    rl = get_rl()
    payload = await asyncio.to_thread(rl.status)
    try:
        payload["target"] = await asyncio.to_thread(rl.target_status, engine.ledger)
    except Exception:
        payload["target"] = {"target": 0.90, "current": None, "n": 0,
                             "status": "ledger unavailable"}
    try:
        payload["settled_rows"] = sum(len(v) for v in
                                      (engine.ledger.rows or {}).values())
    except Exception:
        payload["settled_rows"] = 0
    return JSONResponse(_finite_json({"ok": True, **payload}))


@app.post("/api/explain")
async def explain_tab(body: dict) -> JSONResponse:
    """Plain-language readout for a tab (qwen2.5-coder local model,
    deterministic fallback when the model is not up yet)."""
    from . import explainer
    view = str(body.get("view") or "dashboard")
    symbol = str(body.get("symbol") or "BTC")
    tf = str(body.get("tf") or "tf1")
    if symbol not in SYMBOLS:
        return JSONResponse({"ok": False, "error": "unknown symbol"},
                            status_code=400)
    ctx = engine.explain_ctx(view, symbol, tf)

    async def _alt(prompt: str) -> dict:
        # loaded llama_cpp (or a configured cloud slot) via the agent —
        # review_text already offloads inference to a worker thread
        return {"ok": False, "reason": "app/agents.py removed in Step 3"}

    out = await explainer.explain(view, symbol, tf, ctx, alt=_alt)
    return JSONResponse(out)


# Phase-2b: /api/think used to call engine.cognitive() DIRECTLY inside an
# async route — the whole trace ran on the event loop (measured 81.6 s for
# one BTC/tf1 call, freezing every other request). Now the build runs on
# the engine pool and the last result is served from a cache with a stale
# flag (same stale-while-revalidate contract as /api/snapshot).
_think_cache: dict[tuple[str, str], dict] = {}
_think_busy: set[tuple[str, str]] = set()
THINK_TTL_S = 15.0


def _think_build(symbol: str, tf: str) -> bytes:
    body = engine.cognitive(symbol, tf)
    raw = json.dumps(body, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode("utf-8")
    with _snap_lock:
        _think_cache[(symbol, tf)] = {"at": time.time(), "bytes": raw}
    return raw


def _think_refresh(symbol: str, tf: str) -> None:
    key = (symbol, tf)
    with _snap_lock:
        if key in _think_busy:
            return
        _think_busy.add(key)

    def _run() -> None:
        try:
            _think_build(symbol, tf)
        except Exception:
            log.exception("think refresh failed for %s|%s", symbol, tf)
        finally:
            with _snap_lock:
                _think_busy.discard(key)
    threading.Thread(target=_run, name="think-refresh", daemon=True).start()


@app.get("/api/think")
async def think_trace(symbol: str = "BTC", tf: str = "tf1",
                      narrate: bool = False) -> Response:
    """The app's thought process for a window: six steps, its assumptions, the
    outcome it rejected, its falsifier, and what it thinks of its own
    competence. `narrate=1` adds a language-model retelling - the model may
    only re-tell the structured trace, and its output is checked against it.
    """
    if symbol not in SYMBOLS:
        return JSONResponse({"ok": False, "error": "unknown symbol"},
                            status_code=400)
    if narrate:
        out = await run_pass(engine.cognitive, symbol, tf)
        out["narration"] = await _narrate(out)
        return JSONResponse(out)
    key = (symbol, tf)
    with _snap_lock:
        ent = _think_cache.get(key)
    if ent is not None:
        age = time.time() - ent["at"]
        if age >= THINK_TTL_S:
            _think_refresh(symbol, tf)
        return Response(content=ent["bytes"], media_type="application/json",
                        headers={"X-Think-Age-S": f"{age:.2f}",
                                 "X-Think-Stale": "1" if age >= THINK_TTL_S else "0"})
    raw = await run_pass(_think_build, symbol, tf)
    return Response(content=raw, media_type="application/json",
                    headers={"X-Think-Age-S": "0.00", "X-Think-Stale": "0"})


async def _narrate(payload: dict) -> dict:
    """Ask the local model to re-tell the trace; verify it did not invent."""
    from .cognition import deterministic_narration, guard_narration
    fallback = deterministic_narration(payload)
    try:
        res = {"ok": False, "reason": "app/agents.py removed in Step 3"}
        text = (res.get("text") or "").strip() if res.get("ok") else ""
        if not text:
            return {"ok": True, "source": "deterministic", "text": fallback,
                    "why": res.get("reason") or "no model answered",
                    "guard": {"ok": True, "note": "no model text to check"}}
        guard = guard_narration(text, payload)
        if not guard["ok"]:
            # an invented figure is not a stylistic problem: publish the trace
            return {"ok": True, "source": "deterministic",
                    "rejected_model_text": text[:600],
                    "text": fallback, "guard": guard,
                    "why": "the model's retelling disagreed with the trace"}
        return {"ok": True, "source": res.get("backend") or "model",
                "text": text, "guard": guard}
    except Exception as exc:
        return {"ok": True, "source": "deterministic", "text": fallback,
                "why": f"narration failed: {type(exc).__name__}"}


@app.get("/api/think/history")
async def think_history(symbol: str = "BTC", tf: str = "tf1") -> JSONResponse:
    """The thought ledger: every recorded trace and how it turned out."""
    key = f"{symbol}|{tf}"
    items = list((engine._thoughts or {}).get(key) or [])
    graded = [r for r in items if r.get("outcome") in ("win", "loss")]
    wins = sum(1 for r in graded if r["outcome"] == "win")
    abstained = sum(1 for r in items if r.get("outcome") == "abstain")
    open_n = sum(1 for r in items if r.get("outcome") is None)
    return JSONResponse({
        "ok": True, "symbol": symbol, "tf": tf, "records": items[-40:],
        "n": len(items), "graded": len(graded), "wins": wins,
        "abstained": abstained, "open": open_n,
        # scope-first: the Mind tab for BTC/tf1 must describe BTC/tf1's
        # reasoning, not every scope's records pooled together
        "thought_stats": engine.thought_stats(symbol=symbol, tf=tf),
        "thought_stats_all": engine.thought_stats(),
        "rule": ("every analysis records a signature and its confidence; the "
                 "sealed prediction's settlement grades the thought that "
                 "produced it; abstentions are counted, never scored as wins"),
    })


@app.get("/api/explain/status")
async def explain_status() -> JSONResponse:
    from . import explainer
    # status() pings Ollama with a 2 s sync httpx call — off the loop (issue 1)
    return JSONResponse({"ok": True, **await asyncio.to_thread(explainer.status)})


@app.get("/api/brain/status")
def brain_status() -> JSONResponse:
    """§3.4 five-step startup verification with reasons."""
    out = dict(engine.brains.status())
    # brain.md: label the odour channels with the formulas they carry
    try:
        from .formulas import FORMULA_FUNCTIONS, FORMULA_NAMES
        fids = [f for f in sorted(FORMULA_FUNCTIONS) if f != 20]
        out.setdefault("flywire", {})["channel_map"] = [
            {"ch": i, "fid": fid,
             "name": FORMULA_NAMES.get(fid, f"F{fid}")}
            for i, fid in enumerate(fids)
        ]
    except Exception as _sexc:
        _silence_rec("main:1237", _sexc)
    # per-trade mutation & neuro-evolution (2026-12 Part 4): live
    # generation / mutations / dominant circuit / WR delta for the UI
    try:
        from .brain import continuous_brain
        from .brain import mutator as _brain_mutator
        # PART-5: report the store this engine ACTUALLY mutates. With
        # abstention=false (the default continuous path) every settle —
        # warm fan-out included — routes to the OFF checkpoint, so the
        # (idle) ON store kept printing GEN0 · MUT0 while the live
        # brain had already evolved; this field is the GEN/MUT gate.
        try:
            _on_tier = bool(
                engine._tier_ctx(SYMBOL_ORDER[0], TF_ORDER[0])[0])
        except Exception:
            _on_tier = True
        _mut_store = _brain_mutator() if _on_tier else continuous_brain()
        out["mutation"] = _mut_store.status()
        out["mutation"]["store"] = "on" if _on_tier else "continuous"
    except Exception as _sexc:
        _silence_rec("main:1257", _sexc)
    return JSONResponse({"ok": True, **out})


@app.get("/api/system/status")
def system_status() -> JSONResponse:
    """One glance: what is running, what is waiting, and why
    (old-app inspiration) — assembled from the subsystems' own state,
    never from configuration."""
    eng = engine
    rows: list[dict] = []

    def row(label, ok, detail, state="ok"):
        rows.append({"label": label, "ok": bool(ok), "state": state,
                     "detail": str(detail)[:220]})

    # TAPE — the authoritative data_mode, never "sim · … · live"
    try:
        st = eng.feed.state("BTC")
        age = int(time.time() - (st.times[-1] if st.times else 0)) \
            if st.times else -1
        bars = len(st.closes)
        dm = eng.feed.data_mode_state()
        mode = dm["mode"]
        live = mode in ("LIVE", "LIVE_WS", "LIVE_REST")
        # ok:true ONLY for a live real tape or a full cached archive — a
        # simulated or empty tape is never a healthy "ok" row.
        ok = live or (mode == "CACHED_ARCHIVE" and bars >= 30)
        row("tape", ok,
            f"{mode} · {bars} BTC bars · last tick {age}s ago"
            + (f" · {dm.get('venue')}" if dm.get("venue") else "")
            + (f" · {dm['reason']}" if not live else ""),
            "ok" if ok else ("warn" if mode != "OFFLINE" else "err"))
    except Exception as exc:
        row("tape", False, f"error: {exc}", "err")
    # FORMULAS
    try:
        tr = eng.last_traces.get(("BTC", "tf1")) or {}
        vals = [t for k, t in tr.items()
                if isinstance(t, dict) and "value" in t]
        nz = sum(1 for t in vals if abs(t.get("value") or 0) > 1e-9)
        us = tr.get("_pass_us")
        # 2026-12 mandate: the denominator is the REGISTRY length (F1–F44),
        # never the shape of whatever trace this particular window produced
        _nf = len(FORMULA_NAMES)
        row("formulas", nz > 0,
            f"{nz}/{_nf} non-zero this pass · F1–F{_nf}"
            + (f" · {us} µs" if us else ""),
            "ok" if nz else "warn")
    except Exception as exc:
        row("formulas", False, f"error: {exc}", "err")
    # EMOTIONS / PHYSICS (display systems)
    try:
        disp = eng.display_systems.get(("BTC", "tf1")) or {}
        em = disp.get("emotion") or {}
        row("emotions", eng.emotions.ready,
            f"CERC {em.get('cerc', '—')} · aggregate "
            f"{em.get('aggregate', '—')} · "
            f"{len(em.get('emotions') or {})} channels",
            "ok" if eng.emotions.ready else "warn")
        row("physics", False, "removed (Step 3 cleanup)", "ok")
    except Exception as exc:
        row("emotions/physics", False, f"error: {exc}", "err")
    # NEWS
    try:
        ns = eng.news.status()
        row("news", bool(ns.get("items")),
            f"{ns.get('items', 0)} items · source {ns.get('source')} · "
            f"dropped {ns.get('relevance_dropped', 0)}",
            "ok" if ns.get("items") else "warn")
    except Exception as exc:
        row("news", False, f"error: {exc}", "err")
    # BRAIN
    try:
        chip = eng.brains.status().get("chip") or {}
        row("brain", chip.get("kind") == "ok",
            chip.get("text", "—"),
            "ok" if chip.get("kind") == "ok" else
            ("warn" if chip.get("kind") == "build" else "err"))
    except Exception as exc:
        row("brain", False, f"error: {exc}", "err")
    # AGENTS (optional — keyless is fine)
    try:
        ag = eng.agents.status()
        slots = ag.get("slots") or []
        if isinstance(slots, dict):
            slot_list = list(slots.values())
        else:
            slot_list = list(slots)          # list-of-slots shape
        nconn = sum(1 for v in slot_list
                    if isinstance(v, dict) and v.get("status") == "connected")
        # local-agent download state belongs on this row: the user asked
        # for it to arrive by itself, so "is it downloading, and why not"
        # must be answerable without opening another tab
        try:
            _au = {"state": "removed"}
            _inst = ag.get("installer") or {}
            _backend = ag.get("backend") or _inst.get("backend") or ""
            # report the RUNTIME, not just the autoloader: "local agent
            # running" while nothing can answer was the misleading part
            _state = _inst.get("state") or _au.get("state")
            _loc = (f" · local agent {_state}"
                    + (f" via {_backend}" if _backend else "")
                    + (f", phase {_inst.get('phase')}"
                       if _inst.get("phase") else "")
                    + (f" (retry in {_au['next_try_in_s']}s)"
                       if _au.get("next_try_in_s") else "")
                    + (f": {(_inst.get('error') or _au.get('last_error'))[:90]}"
                       if (_inst.get("error") or _au.get("last_error"))
                       and _state == "failed" else ""))
        except Exception:
            _loc = ""
        row("agents", True,
            ("keyless mode — brain + formulas carry every vote"
             if not nconn else f"{nconn} slot(s) connected · "
             f"deadline {ag.get('deadline_s', '—')}s") + _loc,
            "ok")
    except Exception as exc:
        row("agents", False, f"error: {exc}", "err")
    # HINDSIGHT / AUTO
    try:
        changes = eng.hindsight_changes[-1] if eng.hindsight_changes             else None
        row("hindsight", bool(changes),
            (f"last change: {changes.get('formula')} "
             f"{changes.get('from')}→{changes.get('to')}"
             if changes else
             "waiting for enough graded windows (n≥8)"),
            "ok" if changes else "idle")
        row("auto-predict",
            False,
            "removed — manual ▶ ANALYSE only (auto-predict disabled by user directive)",
            "idle")
    except Exception as exc:
        row("hindsight", False, f"error: {exc}", "err")
    # HISTORY / SETTLEMENT — is the ledger actually grading windows?
    try:
        led = eng.ledger
        ago = (round(time.time() - led.last_settle_ts, 1)
               if led.last_settle_ts else None)
        # SIM QUARANTINE + self-consistent math: ONE pass over the rows
        # that exist NOW. The old header mixed the cumulative counters
        # (`totals`, `settle_calls`) with per-row counts, and those drift
        # apart under bucket trimming — the user-visible symptom was
        # "144W/126L/0skip · 182 settles" where 144 + 126 ≠ 182 and
        # neither number explained itself. Here win + loss + skip +
        # ungraded == rows, always; the lifetime counter is labelled.
        rt = led.reconciled_totals()
        sim_n = int(rt.get("sim_rows") or 0)
        life = int(rt.get("settled_lifetime") or 0)
        trimmed = life - int(rt.get("rows") or 0) - sim_n
        ls = led.last_settle or {}
        last_txt = (f"last {ago}s ago ({ls.get('tf', '')} "
                    f"{ls.get('result', '')})" if ago is not None
                    else "none yet — the first window boundary fills it "
                         "(tf1 = 40 m, windows are epoch-aligned)")
        row("history", bool(rt.get("rows")),
            f"{rt.get('win', 0)}W/{rt.get('loss', 0)}L/"
            f"{rt.get('skip', 0) + rt.get('ungraded', 0)}skip · "
            f"{rt.get('rows', 0)} rows settled"
            + (f" · {life} settles lifetime"
               + (" (older rows trimmed, 500/cell)" if trimmed > 0 else "")
               if life else "")
            + (f" · {sim_n} SIM grades QUARANTINED (outside live metrics)"
               if sim_n else "")
            + f" · {last_txt}",
            "ok" if led.last_settle_ts else "idle")
    except Exception as exc:
        row("history", False, f"error: {exc}", "err")
    # CODE — answers 'why is the app not updating': stale checkout?
    try:
        build = eng.ops_status().get("build_id", "?")
        upd = ""
        try:
            import subprocess as _sp
            cnt = _sp.check_output(
                ["git", "rev-list", "--count", "HEAD..@{u}"],
                stderr=_sp.DEVNULL, timeout=2).decode().strip()
            if cnt.isdigit() and int(cnt) > 0:
                upd = (f" · UPDATE PENDING — {cnt} commit(s) behind "
                       f"(pull, then python3 start.py --detach)")
        except Exception as _sexc:
            _silence_rec("main:1441", _sexc)
        row("code", not upd, f"build {build}{upd or ' · up to date'}",
            "warn" if upd else "ok")
    except Exception as exc:
        row("code", False, f"error: {exc}", "err")
    # OPS / WATCHDOG
    try:
        ops = eng.ops_status()
        wd = ops.get("watchdog") or {}
        alert = bool(wd.get("alert"))
        sw = wd.get("seconds_since_window")
        vw = ops.get("vault_last_write_ago_s")
        row("watchdog", not alert,
            f"last window {f'{sw}s ago' if sw is not None else '—'} · "
            f"uptime {int(ops.get('uptime_s') or 0)}s · "
            f"build {ops.get('build_id')} · "
            f"vault {f'{vw}s' if vw is not None else '—'}",
            "warn" if alert else "ok")
    except Exception as exc:
        row("watchdog", False, f"error: {exc}", "err")
    return JSONResponse({"ok": True, "rows": rows,
                         "ts": time.time()})


@app.get("/api/brain/wiring")
async def brain_wiring(symbol: str = "BTC", tf: str = "tf1") -> JSONResponse:
    """§3.3 formula → channel wiring + polarity/odd-symmetry probes."""
    return JSONResponse({"ok": True, **engine.brain_wiring(symbol, tf)})


@app.post("/api/brain/reconnect")
async def brain_reconnect() -> JSONResponse:
    """A-6: re-run verification on demand (never a stale ❌).

    rebuild() + initialize() can run the scipy connectome load (8.5s+
    CPU) — a worker thread, never the event loop (the loop-lag meter
    must stay flat while the brain loads).
    """
    return JSONResponse(
        {"ok": True, **await asyncio.to_thread(engine.brains.reconnect)})


# ── DATA LAKE (2026-12 mandate): status + background ingest ───────────
# (_ingest_job is imported from main_core so auto-bootstrap & routes share state.)


@app.get("/api/data/status")
async def data_status() -> JSONResponse:
    """DATA STORE card backbone: per-asset coverage, disk, gaps, caps, ingest job."""
    from . import data_lake
    payload = data_lake.status_payload()
    payload["ingest"] = dict(_ingest_job)
    try:
        payload["feed"] = engine.feed.stats()
    except Exception:
        payload["feed"] = {}
    return JSONResponse(payload)


@app.get("/api/data/bars")
async def data_bars(symbol: str = "BTC", interval: str = "1h",
                    limit: int = 300) -> JSONResponse:
    """Serve real resampled OHLCV bars straight from data/market_store/lake.db."""
    from . import data_lake
    sym = symbol.upper().strip()
    if sym not in SYMBOL_ORDER and sym.removesuffix("USDT") in SYMBOL_ORDER:
        sym = sym.removesuffix("USDT")
    try:
        conn = data_lake.connect()
        try:
            bars = data_lake.load_resampled_bars(
                conn, symbol=sym, interval=interval, limit=limit)
        finally:
            conn.close()
        return JSONResponse({"ok": True, "symbol": sym, "interval": interval,
                             "count": len(bars), "bars": bars,
                             "source": "lake.db" if bars else "empty"})
    except Exception as exc:
        return JSONResponse({"ok": False, "symbol": sym, "interval": interval,
                             "count": 0, "bars": [], "error": str(exc)[:160]})


# ── LOCAL PAPER TRADING BOOK (data/paper_book.db, default $10) ────────
_tv_alerts: list[dict[str, Any]] = []


@app.get("/api/paper/status")
async def paper_status() -> JSONResponse:
    """Local persistent paper trading ledger (independent of Binance keys)."""
    from .paper_book import get_paper_book
    pb = get_paper_book()
    prices = {s: float(engine.feed.state(s).live_price or 0.0) for s in SYMBOL_ORDER}
    pb.mark_and_settle(prices)
    return JSONResponse(pb.status(prices))


@app.post("/api/paper/open")
async def paper_open(req: Request) -> JSONResponse:
    """Open a paper trade from a sealed lock or explicit (symbol, tf, side, entry, tp, sl)."""
    from .paper_book import get_paper_book
    body = await req.json()
    sym = str(body.get("symbol") or "BTC").upper()
    tf = str(body.get("tf") or "tf1")
    side = str(body.get("side") or "").upper()
    entry = float(body.get("entry") or 0.0)
    tp = float(body.get("tp") or 0.0)
    sl = float(body.get("sl") or 0.0)
    if (not side or entry <= 0 or tp <= 0 or sl <= 0):
        # Pull directly from active live cell if omitted
        cell = (getattr(engine, "last_locks", {}) or {}).get((sym, tf)) or {}
        side = side or str(cell.get("side") or "").upper()
        entry = entry or float(cell.get("entry") or 0.0)
        tp = tp or float(cell.get("tp") or 0.0)
        sl = sl or float(cell.get("sl") or 0.0)
    res = get_paper_book().open_position(
        symbol=sym, tf=tf, side=side, entry=entry, tp=tp, sl=sl,
        notional=body.get("notional"),
        risk_pct=float(body.get("risk_pct") or 1.0),
        lock_id=body.get("lock_id"),
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post("/api/paper/close")
async def paper_close(req: Request) -> JSONResponse:
    from .paper_book import get_paper_book
    body = await req.json()
    pos_id = str(body.get("id") or "")
    sym = str(body.get("symbol") or "BTC").upper()
    px = float(body.get("price") or engine.feed.state(sym).live_price or 0.0)
    res = get_paper_book().close_position(pos_id, px, reason="manual")
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post("/api/integrations/tradingview/webhook")
async def tradingview_webhook(req: Request) -> JSONResponse:
    """Receive TradingView webhook alerts (optional P11_TV_WEBHOOK_SECRET check)."""
    secret_want = os.environ.get("P11_TV_WEBHOOK_SECRET", "").strip()
    try:
        body = await req.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid JSON"}, status_code=400)
    if secret_want and str(body.get("secret") or "") != secret_want:
        return JSONResponse({"ok": False, "error": "invalid webhook secret"}, status_code=403)
    rec = {
        "ts": time.time(),
        "symbol": str(body.get("symbol") or body.get("ticker") or "").upper()[:16],
        "action": str(body.get("action") or body.get("side") or "").upper()[:12],
        "price": body.get("price"),
        "tf": str(body.get("tf") or body.get("interval") or "")[:12],
        "note": str(body.get("note") or body.get("comment") or "")[:200],
    }
    _tv_alerts.append(rec)
    del _tv_alerts[:-50]
    return JSONResponse({"ok": True, "received": rec, "total_alerts": len(_tv_alerts)})


@app.get("/api/integrations/tradingview/alerts")
async def tradingview_alerts() -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "count": len(_tv_alerts),
        "alerts": list(reversed(_tv_alerts[-25:])),
        "note": "TradingView has no free retail execution REST API; use webhook alerts to compare signals.",
    })


@app.post("/api/data/ingest")
async def data_ingest(profile: str = "standard") -> JSONResponse:
    """Start the massive-history ingest worker (one run at a time)."""
    if _ingest_job.get("running"):
        return JSONResponse({"ok": False, "running": True,
                             "detail": "ingest already running"})
    prof = profile if profile in ("standard", "deep", "max") else "standard"

    def _work() -> None:
        import subprocess
        import sys as _sys
        _ingest_job["running"] = True
        _ingest_job["profile"] = prof
        try:
            out = subprocess.run(
                [_sys.executable,
                 os.path.join(os.path.dirname(os.path.dirname(
                     os.path.abspath(__file__))),
                    "scripts", "ingest_massive_history.py"),
                 "--profile", prof],
                capture_output=True, text=True, timeout=3600,
                check=False)   # rc is surfaced in the job status below
            _ingest_job["last"] = {
                "rc": out.returncode,
                "tail": (out.stdout or "")[-2000:],
                "at": time.time()}
        except Exception as exc:
            _ingest_job["last"] = {"rc": -1, "error": repr(exc)[:200],
                                   "at": time.time()}
        finally:
            _ingest_job["running"] = False

    threading.Thread(target=_work, name="data-ingest", daemon=True).start()
    return JSONResponse({"ok": True, "started": True, "profile": prof,
                         "detail": "background worker — poll "
                                   "GET /api/data/status"})


@app.get("/api/brain/explain")
async def brain_explain(symbol: str = "BTC", tf: str = "tf1") -> JSONResponse:
    """§3.5 show the wiring: activations, hormones, dominant state."""
    return JSONResponse({"ok": True,
                         "activations": engine.brain_activations(symbol, tf),
                         "status": engine.brains.status()})


@app.get("/api/brain-geometry")
async def brain_geometry() -> JSONResponse:
    """Static 3D connectome geometry for the WebGL brain visualization."""
    return JSONResponse({"ok": True, **engine.brain_geometry()})


@app.get("/api/brain-activations")
async def brain_activations(symbol: str = "BTC", tf: str = "tf1") -> JSONResponse:
    """Per-instance neuron activations for one (asset, timeframe)."""
    if symbol not in SYMBOLS or tf not in TIMEFRAMES:
        return JSONResponse({"ok": False, "error": "unknown symbol/tf"},
                            status_code=400)
    return JSONResponse({"ok": True, **engine.brain_activations(symbol, tf)})


def _candle_history_revision(bars: list[dict], *, mode: str = "",
                             source: str = "", switches: int = 0) -> str:
    """Revision for completed OHLC history, independent of list length/end time.

    A feed handover can replace every candle while keeping the same bucket
    timestamps and count. The browser must still replace its rendered series.
    The current partial candle is intentionally excluded; live ticks update it.
    """
    completed = bars[:-1]
    normalized = [[int(b["t"]), round(float(b["o"]), 8),
                   round(float(b["h"]), 8), round(float(b["l"]), 8),
                   round(float(b["c"]), 8), round(float(b.get("v") or 0), 8)]
                  for b in completed]
    payload = json.dumps({"mode": mode, "source": source,
                          "switches": int(switches), "bars": normalized},
                         sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]



@app.get("/api/tf-charts")
async def tf_charts(symbol: str = "BTC") -> JSONResponse:
    """guide §1 — all four mini-chart series in one payload.

    Each TF carries its own step, lookback, revision and epoch, so a card
    binds to the series the server publishes instead of re-aggregating a
    tf1 tape with its own private window."""
    if symbol not in SYMBOLS:
        return JSONResponse({"ok": False, "error": "unknown symbol"},
                            status_code=400)
    try:
        charts = engine.tf_charts(symbol)
    except Exception as exc:                     # never break the chart
        return JSONResponse({"ok": False, "error": repr(exc)},
                            status_code=500)
    return JSONResponse({
        "ok": True, "symbol": symbol, "charts": charts,
        "epochs": (getattr(engine, "epoch_start_tf", {}) or {}).get(symbol, {}),
        "server_time": int(time.time()),
    })


@app.get("/api/candles")
async def candles(symbol: str = "BTC", n: int = 180, tf: str = "tf1") -> JSONResponse:
    """OHLC bars (incl. the live partial minute), capped at 1000 source
    minutes for chart context. tf=tf1 → raw 1-minute bars; wider TFs
    aggregate using the configured horizon buckets."""
    if symbol not in SYMBOLS:
        return JSONResponse({"ok": False, "error": "unknown symbol"},
                            status_code=400)
    # §6 7-10-day warmup: serve the full backfill window (BACKFILL_BARS
    # = 7 days of 1m tape) — the old 1000-bar cap starved the main chart
    # to 16 h and left boot in WARMING_UP / n=0 states
    n = max(10, min(BACKFILL_BARS, n))
    st = engine.feed.state(symbol)
    active_family = _family(getattr(engine.feed, "mode", "unknown"))
    indices = st.indices_for_family(active_family)
    foreign_bars = len(st.times) - len(indices)
    count = len(indices)
    W = int(TIMEFRAMES.get(tf, {}).get("minutes", 1) or 1)
    if tf == "tf1":
        W = 1        # tf1 keeps raw 1-minute candles (the 22m window is the
                     # prediction horizon; traders watch 1m bars inside it)
    if W <= 1:
        start = max(0, count - n)
        bars = [
            {"t": st.times[i], "o": st.opens[i], "h": st.highs[i],
             "l": st.lows[i], "c": st.closes[i], "v": st.volumes[i]}
            for i in indices[start:]
        ]
        if st.live_price > 0 and active_family in ("sim", "binance"):
            # the live partial bar belongs to the CURRENT bucket: merge
            # into it when the tape already has it, else open it at the
            # previous close. (Was: appended at last_bar+60 — a future
            # candle whose close the chart then chased a minute late.)
            bkt = int(time.time() // 60) * 60
            bars = [b for b in bars if b["t"] <= bkt]      # never future
            if bars and bars[-1]["t"] == bkt:
                bars[-1]["h"] = max(bars[-1]["h"], st.live_high or 0, st.live_price)
                bars[-1]["l"] = min(bars[-1]["l"], st.live_low or bars[-1]["l"], st.live_price)
                bars[-1]["c"] = st.live_price
                bars[-1]["live"] = True
            else:
                prev_c = bars[-1]["c"] if bars else st.live_price
                bars.append({"t": bkt, "o": prev_c,
                             "h": max(st.live_high or 0, st.live_price, prev_c),
                             "l": min(st.live_low or st.live_price, st.live_price, prev_c),
                             "c": st.live_price, "v": st.live_volume, "live": True})
    else:
        # epoch-aligned buckets of W minutes
        bucket: dict[int, dict] = {}
        for i in indices:
            bkt = st.times[i] // (W * 60) * (W * 60)
            b = bucket.get(bkt)
            if b is None:
                bucket[bkt] = {"t": bkt, "o": st.opens[i], "h": st.highs[i],
                               "l": st.lows[i], "c": st.closes[i], "v": st.volumes[i]}
            else:
                b["h"] = max(b["h"], st.highs[i])
                b["l"] = min(b["l"], st.lows[i])
                b["c"] = st.closes[i]
                b["v"] += st.volumes[i]
        bars = list(bucket.values())[-n:]
        if st.live_price > 0 and active_family in ("sim", "binance"):
            bkt = int(time.time() // (W * 60)) * (W * 60)
            if bars and bkt == bars[-1]["t"]:
                bars[-1]["h"] = max(bars[-1]["h"], st.live_price, st.live_high or 0)
                bars[-1]["l"] = min(bars[-1]["l"], st.live_price, st.live_low or 1e18)
                bars[-1]["c"] = st.live_price
                bars[-1]["live"] = True
            else:
                bars.append({"t": bkt, "o": st.live_open or st.live_price,
                             "h": st.live_high or st.live_price,
                             "l": st.live_low or st.live_price,
                             "c": st.live_price, "v": st.live_volume, "live": True})
    fstats = engine.feed.stats()
    revision = _candle_history_revision(
        bars, mode=str(fstats.get("mode") or ""),
        source=str(fstats.get("source") or ""),
        switches=int(fstats.get("switches") or 0))
    from .chartlink import candle_tape_integrity
    integrity = candle_tape_integrity(
        bars, live_price=st.live_price, family=active_family,
        foreign_bars=foreign_bars, now=time.time(), bucket_minutes=W)
    return JSONResponse(
        {"ok": True, "symbol": symbol, "tf": tf,
         "bucket_minutes": W, "revision": revision,
         "bar_family": active_family, "excluded_foreign_bars": foreign_bars,
         "integrity": integrity,
         "feed": {
             "mode": fstats.get("mode"),
             "data_mode": fstats.get("data_mode"),
             "data_mode_reason": fstats.get("data_mode_reason"),
             "active_venue": fstats.get("active_venue"),
             "active_source": fstats.get("active_source"),
             "transport": fstats.get("transport"),
             "quote_ts": fstats.get("quote_ts"),
             "last_candle_ts": fstats.get("last_candle_ts"),
             "age_s": fstats.get("age_s"),
             "bar_count": fstats.get("bar_count"),
             "provenance_ok": fstats.get("provenance_ok"),
             "provenance_reason": fstats.get("provenance_reason"),
             "source": fstats.get("source"),
             "switches": fstats.get("switches"),
             "simulated": fstats.get("simulated"),
         },
         "bars": bars},
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/api/backtest")
async def backtest_report() -> dict:
    """Real-backtest results (written by scripts/run_backtest_once.sh
    where Binance is reachable). Honest empty state until a real run
    exists — never synthetic numbers dressed as results."""
    import csv as _csv
    import os as _os
    # ── THE ARTIFACT THIS CHECKOUT ACTUALLY HAS (2026-11-28) ─────────────
    # This endpoint read `backtest/out/mode_a_trades.csv`, a path no file in
    # this repository occupies, so it answered "no real backtest yet — it
    # runs automatically where Binance is reachable" forever. Meanwhile the
    # measured run sat in `backtest/results/mode_a_trades_real_1h.csv` (206
    # real trades, 4 assets) and the same numbers were being quoted by the
    # cost model, the 2:1 panel and the sleeve universe. A page that says
    # "no results" next to four pages that cite them is the exact
    # out-of-sync the user reported, and an empty state is worse than a
    # stale one because it reads as an honest negative.
    #
    # Both paths are still checked (the writer may land in `out/` on a
    # machine where the daily job runs), the FIRST existing one is used, and
    # the response names the file it read so a reader can verify it.
    _candidates = ("backtest/out/mode_a_trades.csv",
                   "backtest/results/mode_a_trades_real_1h.csv")
    path = next((p for p in _candidates if _os.path.exists(p)), None)
    if path is None:
        return {"ok": False, "reason": "no real backtest yet — it runs "
                "automatically (max daily) where Binance is reachable",
                "looked_for": list(_candidates)}
    from backtest.analytics import by_asset, metrics
    from backtest.runner import Trade
    raw = []
    with open(path, encoding="utf-8-sig") as f:
        for r in _csv.DictReader(f):
            raw.append(Trade(r["asset"], int(r["ts"]), r["direction"],
                             float(r["entry"]), float(r["sl"]),
                             float(r["tp"]), int(r["exit_ts"]),
                             r["exit_reason"], float(r["r_gross"]),
                             float(r["r_net"]), float(r["pnl"]),
                             r.get("tier", ""), r.get("source", "raw")))
    return {"ok": True, "source": "Binance 15m via CCXT",
            "artifact": path, "trades": len(raw),
            "per_asset": by_asset(raw), "combined": metrics(raw)}


@app.get("/api/continuous-matrix")
async def continuous_matrix() -> dict:
    """25-cell continuous non-abstaining WR matrix (Part-1).

    Serves BOTH halves the mandate asks for:

    * ``walk-forward OOS`` — the artifact written by
      `python -m backtest.wr_matrix --reuse-capture` — the SAME numbers
      the 25-row table in backtest/results/wr_matrix.md and the README
      carry (asset × TF slots, abstentions, WR @1:1/1.5:1/2:1, net EV bp
      after fees, tuned R*, R/trade, PF, max losing streak, row/col
      averages). Honest empty state when the artifact is absent — never
      synthesised at request time.
    * ``live`` — settled prediction-lock stats for the same 25 cells
      from the in-process journal (``engine.live_matrix_block``), so a
      reader can compare what the backtest measured with what the live
      engine has actually graded. Served on EVERY path, including when
      the OOS artifact is missing.
    """
    import json as _json
    import os as _os
    # LIVE half first: it must be served even when the OOS artifact is
    # missing (the board can still show this process's settlements).
    try:
        live = await asyncio.to_thread(engine.live_matrix_block)
    except Exception as e:
        # a broken journal must not take the endpoint down
        live = {"ok": False, "reason": f"live matrix unavailable: {e}",
                "cells": [], "abstention": False, "settled_total": 0}
    path = _os.path.join("backtest", "results", "wr_matrix.json")
    if not _os.path.exists(path):
        return {"ok": False, "reason": "no wr_matrix artifact yet — run "
                "`python -m backtest.wr_matrix --reuse-capture`",
                "looked_for": [path], "live": live}
    try:
        def _read() -> dict:
            with open(path, encoding="utf-8") as f:
                return _json.load(f)
        data = await asyncio.to_thread(_read)
    except (OSError, _json.JSONDecodeError) as e:
        return {"ok": False, "reason": f"wr_matrix.json unreadable: {e}",
                "looked_for": [path], "live": live}
    m = data.get("matrix") or {}
    if not m.get("rows"):
        return {"ok": False,
                "reason": "wr_matrix.json has no matrix summary — "
                          "re-run backtest.wr_matrix with the current code",
                "looked_for": [path], "live": live}
    return {"ok": True, "artifact": path, **m,
            "meta": data.get("meta") or {}, "live": live}


@app.get("/api/profit-book")
async def profit_book() -> dict:
    """THE profit mandate result: net-of-everything long-only daily book
    (30 bps RT retail fees + 31.2% Indian VDA tax, s.115BBH) written by
    `python backtest/profit_book.py` → `backtest/results/profit_book.json`.

    Serves the artifact verbatim (selected config, IS/OOS walks,
    benchmark, disclosures). Honest empty state when the run artifact is
    absent — never synthesise these numbers at request time."""
    import json as _json
    import os as _os
    path = _os.path.join("backtest", "results", "profit_book.json")
    if not _os.path.exists(path):
        return {"ok": False, "reason": "no profit_book run artifact yet — "
                "run `python backtest/profit_book.py` to generate it",
                "looked_for": [path]}
    try:
        with open(path, encoding="utf-8") as f:
            data = _json.load(f)
    except (OSError, _json.JSONDecodeError) as e:
        return {"ok": False, "reason": f"profit_book.json unreadable: {e}",
                "looked_for": [path]}
    out = {"ok": True, "artifact": path, **data}
    # live "hold now": artifact's selected config × latest daily tapes.
    # cached on (artifact mtime, tape mtimes) so it tracks re-fetched
    # tapes without recomputing on every poll; errors stay visible.
    try:
        import glob as _glob
        tapes = sorted(_glob.glob(_os.path.join("backtest", "cache",
                                                "*_1d.csv")))
        key = (_os.path.getmtime(path),
               tuple(_os.path.getmtime(t) for t in tapes))
        if _POS_CACHE.get("key") != key:
            from backtest.profit_book import current_position
            val = current_position(cfg=data.get("selected"))
            _POS_CACHE.clear()          # only cache a SUCCESSFUL compute
            _POS_CACHE["key"] = key
            _POS_CACHE["val"] = val
        out["position"] = _POS_CACHE["val"]
    except Exception as e:            # tapes absent / unreadable — say so
        out["position_error"] = f"{type(e).__name__}: {e}"
    return out


# cache for /api/profit-book position: {"key": mtimes, "val": dict}
_POS_CACHE: dict = {}


@app.get("/api/chart-link")
async def chart_link(symbol: str = "") -> JSONResponse:
    """NEW: measured chart<->price link per asset (docs11 Part D).
    The browser's Chart Link panel reads this; delta_bps is the
    server-side truth about whether candles end at the live price."""
    from .chartlink import all_reports, link_report
    if symbol:
        if symbol not in SYMBOLS:
            return JSONResponse({"ok": False, "error": "unknown symbol"},
                                status_code=400)
        return JSONResponse({"ok": True, **link_report(feed, symbol)})
    wd = getattr(app.state, "link_watchdog", None)
    out = all_reports(feed, SYMBOL_ORDER)
    out["watchdog"] = (wd.status() if wd else {"checks": 0, "incidents": []})
    return JSONResponse(out)


@app.get("/api/systems")
async def systems(symbol: str = "BTC") -> JSONResponse:
    """Per-timeframe display systems (brain/emotion/physics/news/hedge)."""
    if symbol not in SYMBOLS:
        return JSONResponse({"ok": False, "error": "unknown symbol"}, status_code=400)
    data = {f"{symbol}|{tf}": engine.display_systems.get((symbol, tf))
            for tf in TF_ORDER if (symbol, tf) in engine.display_systems}
    return JSONResponse({"ok": True, "symbol": symbol, "systems": data})


@app.post("/api/override/{symbol}/{tf}")
async def override(symbol: str, tf: str) -> JSONResponse:
    """Manual override: forces an immediate fresh cycle for one timeframe,
    canceling the current countdown and starting fresh."""
    ok = await engine.override(symbol, tf)
    if not ok:
        return JSONResponse({"ok": False, "error": "unknown symbol/tf or not live"},
                            status_code=400)
    return JSONResponse({"ok": True, "cycle": engine.cycles[(symbol, tf)].to_dict(time.time())})


# ---------------------------------------------------------------------------
# Part 4 — learning, history, agents, settings (Sections 10/11/13/15)
# ---------------------------------------------------------------------------
@app.get("/api/nn/status")
async def nn_status() -> JSONResponse:
    """Live neural network metrics (2026-12 mandate Part 3).

    nn_version / online_updates / rolling_nn_wr / loss_ema /
    feature_attributions — plus whether the walk-forward pre-train
    artifact is present (honest ``pretrained: false`` when it is not).
    """
    from . import edge_model as _em
    from .learning import live_nn
    try:
        metrics = live_nn().metrics()
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)},
                            status_code=500)
    return JSONResponse({
        "ok": True,
        **metrics,
        "artifact": {"pretrained_available": _em.net_available(),
                     "file": "data/models/edge_net.npz",
                     "architecture": "residual gated MLP + temporal "
                                     "attention (NumPy, CPU)",
                     "rungs": list(_em.RUNGS),
                     "features": list(_em.FEATURE_NAMES)},
        "trained_by": "scripts/train_edge_model.py (walk-forward)",
    })


# Price Action report cache: one completed report per (symbol, tf). A read
# returns the last report at once; past PA_TTL_S it also kicks a background
# rebuild. The build itself runs in a worker thread, never on the event loop.
_PA_CACHE: dict[tuple, tuple[float, dict]] = {}
_PA_BUILDING: set = set()
_PA_ERR: dict[tuple, str] = {}
_PA_LOCK = threading.Lock()
PA_TTL_S = 5.0


def _pa_kick(symbol: str, tf: str, qp_tf: str) -> None:
    key = (symbol, tf)
    with _PA_LOCK:
        if key in _PA_BUILDING:
            return
        _PA_BUILDING.add(key)

    def _run() -> None:
        try:
            rep = _price_action_build(symbol, tf)
            with _PA_LOCK:
                _PA_CACHE[key] = (time.time(), rep)
            _PA_ERR.pop(key, None)
        except Exception as exc:
            _PA_ERR[key] = repr(exc)[:200]
        finally:
            with _PA_LOCK:
                _PA_BUILDING.discard(key)

    threading.Thread(target=_run, name="pa-refresh", daemon=True).start()


def _price_action_build(symbol: str, tf: str) -> dict:
    """Pure build (runs in a worker thread): bars → analyze → report dict."""
    from . import price_action as pa_mod
    st = engine.feed.state(symbol)
    family = _family(getattr(engine.feed, "mode", "unknown"))
    indices = st.indices_for_family(family)
    bars_1m = [
        {"t": int(st.times[i]), "o": float(st.opens[i]),
         "h": float(st.highs[i]), "l": float(st.lows[i]),
         "c": float(st.closes[i]), "v": float(st.volumes[i])}
        for i in indices if st.times[i] > 0]
    if family != "sim" and len(bars_1m) < 6000:
        try:
            from . import data_lake as _dl_pa
            _dbp = _dl_pa.db_path()
            if os.path.exists(_dbp):
                _conn = _dl_pa.connect(_dbp)
                try:
                    _pair = _dl_pa.canonical_symbol(symbol)
                    _rows = list(reversed(_conn.execute(
                        "SELECT open_time_ms, open, high, low, close, volume FROM bars"
                        " WHERE symbol=? AND market='spot' AND interval='1m'"
                        " ORDER BY open_time_ms DESC LIMIT 8000",
                        (_pair,),
                    ).fetchall()))
                finally:
                    _conn.close()
                if _rows:
                    _first_live = bars_1m[0]["t"] if bars_1m else 10**18
                    _pre = [
                        {"t": int(r[0]) // 1000, "o": float(r[1]), "h": float(r[2]),
                         "l": float(r[3]), "c": float(r[4]), "v": float(r[5] or 0.0)}
                        for r in _rows if (int(r[0]) // 1000) < _first_live and r[1] and r[4]
                    ]
                    if _pre:
                        bars_1m = _pre + bars_1m
        except Exception as _sexc:
            _silence_rec("main:2236", _sexc)
    price = float(st.closes[indices[-1]]) if indices else \
        float(getattr(st, "live_price", 0.0) or 0.0)
    tf_minutes = int((TIMEFRAMES.get(tf) or {}).get("minutes") or 40)
    if family == "sim":
        basis = {"ok": False, "sim": True}
    else:
        try:
            from . import feed as _feed_mod
            basis = _feed_mod.secondary_basis(symbol)
        except Exception:
            basis = None
    rep = pa_mod.analyze(
        symbol, tf, bars_1m=bars_1m, price=price,
        tf_minutes=tf_minutes,
        daily=pa_mod._cache_csv(symbol, "1d"),
        second_basis=basis,
        now=time.time())
    rep["tape"] = {"simulated": bool(family == "sim"),
                   "family": family,
                   "minute_bars": len(bars_1m)}
    try:
        from . import malaysian_snr as _msnr
        from . import orderflow_engine as _ofe_pa
        _dbars = _ofe_pa._load_lake_delta_bars(symbol, limit=240)
        if len(_dbars) >= 24:
            _l24 = _dbars[-24:]
            _of_b = max(-1.0, min(1.0, (sum(x["delta"] for x in _l24) / max(sum(x["v"] for x in _l24), 1e-9)) * 5.0))
            rep["malaysian_snr"] = _msnr.detect_malaysian_snr(
                [x["o"] for x in _dbars], [x["h"] for x in _dbars],
                [x["l"] for x in _dbars], [x["c"] for x in _dbars],
                timestamps=[x["t"] for x in _dbars],
                orderflow_bias=_of_b,
            )
    except Exception as _sexc:
        _silence_rec("main:2271", _sexc)
    return rep


@app.get("/api/price-action/{symbol}")
async def price_action_report(symbol: str, request: Request) -> JSONResponse:
    """Price Action tab report (2026-12 mandate Part 5).

    Query: ``?tf=tf1`` or the bare mandate form ``?tf1`` (any of
    tf1..tf5 present).  Returns multi-day swings, fib zones, the
    verified-structure monitor (VERIFIED (2/2) / STEP-1 ONLY /
    REJECTED), the future-candle forecaster with candle-close-aligned
    UTC/IST timestamps and pa_score/pa_direction.
    """
    if symbol not in SYMBOLS:
        return JSONResponse({"ok": False, "error": "unknown symbol"},
                            status_code=400)
    qp = request.query_params
    tf = qp.get("tf") or next(
        (k for k in ("tf1", "tf2", "tf3", "tf4", "tf5") if k in qp),
        "tf1")
    if tf not in TIMEFRAMES:
        tf = "tf1"
    try:
        key = (symbol, tf)
        with _PA_LOCK:
            hit = _PA_CACHE.get(key)
        now = time.time()
        if hit is not None:
            age = now - hit[0]
            if age >= PA_TTL_S:
                _pa_kick(symbol, tf, tf)
            out = dict(hit[1])
            out["cache"] = {"age_s": round(age, 2),
                            "stale": age >= PA_TTL_S}
            return JSONResponse(out)
        # cold: build once, in a worker thread, off the event loop
        rep = await run_in_threadpool(_price_action_build, symbol, tf)
        with _PA_LOCK:
            _PA_CACHE[key] = (time.time(), rep)
        out = dict(rep)
        out["cache"] = {"age_s": 0.0, "stale": False}
        return JSONResponse(out)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)},
                            status_code=500)


@app.get("/api/history/days")
async def history_days() -> JSONResponse:
    # Phase-1 freeze: historydb.days() walks EVERY history_*.json plus
    # the weekly summaries — seconds of disk I/O on the event loop made
    # /api/history/days (and every other route behind it) hit the
    # client's 10 s timeout. Run it in the thread pool; the payload is
    # small so a TTL cache would only hide staleness.
    days = await asyncio.to_thread(engine.historydb.days)
    return JSONResponse({"ok": True, "days": days})


@app.get("/api/history")
async def history_console() -> JSONResponse:
    """guide §7.5 — the HX HISTORY console in one payload: ledger totals,
    the 41-subject hindsight grade, the ten-module advanced scoreboard and
    the 448-row meta grid."""
    from .advanced import scoreboard
    payload: dict = {"ok": True}
    try:
        payload["ledger"] = engine.ledger.api_payload(SYMBOL_ORDER, TF_ORDER)
    except Exception as exc:
        payload["ledger"] = {"error": repr(exc)}
    try:
        # engine.hindsight is a METHOD (the §8.3 re-grade builder).  The
        # old `getattr(engine, "hindsight", None) or …` returned the bound
        # METHOD object itself — a truthy callable — which is not JSON
        # serializable, so GET /api/history 500'd for every caller.
        hz = getattr(engine, "hindsight", None)
        if callable(hz):
            payload["hindsight"] = hz()
        else:
            payload["hindsight"] = hz or engine.ledger.hindsight_regrade()
    except Exception as exc:
        payload["hindsight"] = {"error": repr(exc)}
    try:
        payload["advanced"] = scoreboard(engine, SYMBOL_ORDER, TF_ORDER)
    except Exception as exc:
        payload["advanced"] = {"error": repr(exc)}
    try:
        from .meta import meta_payload
        payload["meta"] = meta_payload(engine)
    except Exception as exc:
        payload["meta"] = {"error": repr(exc)}
    payload["rows"] = sum(len(v) for v in engine.ledger.rows.values())
    # belt & braces: a stray non-JSON leaf (function, bytes, set…) in ANY
    # section becomes a named placeholder instead of a 500 for the whole
    # console — panels keep rendering, the placeholder is visible.
    def _safe(o):
        if isinstance(o, dict):
            return {str(k): _safe(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_safe(v) for v in o]
        try:
            json.dumps(o)
            return o
        except (TypeError, ValueError):
            return f"<{type(o).__name__} not serializable>"
    return JSONResponse(_safe(payload))


@app.get("/api/history/advanced")
async def history_advanced(symbol: str = "BTC",
                           tf: str = "tf1") -> JSONResponse:
    """Per-module walk-forward accuracy for the advanced layer.

    Accepts either the UI asset key (BTC) or the exchange symbol
    (BTCUSDT); the old defaults (BTCUSDT/tf3) never matched an engine key,
    so the scoreboard stayed on "Loading…" forever.
    """
    from .config import SYMBOLS, TIMEFRAMES
    sym = str(symbol or "").upper()
    if sym not in SYMBOLS:
        sym = str(symbol or "").upper().replace("USDT", "")
    if sym not in SYMBOLS:
        sym = "BTC"
    t = str(tf or "").lower()
    if t not in TIMEFRAMES:
        t = "tf1"
    return JSONResponse({"ok": True, **engine.advanced_history(sym, t)})


@app.get("/api/history/day")
async def history_day(date: str) -> JSONResponse:
    rows = engine.historydb.day(date)
    return JSONResponse({"ok": True, "date": date, "records": rows})


@app.get("/api/history/calibration")
async def history_calibration() -> JSONResponse:
    """Confidence calibration: for every settled window, the LOCKED
    confidence bucket vs the realised strict-sign hit. A well-calibrated
    engine's hit-rate rises with the stated confidence — the single
    best accuracy audit. Honest 'needs n' below MIN_N."""
    MIN_N = 40
    all_pairs: list[tuple[float, float]] = []
    for symbol in SYMBOLS:
        for tf in TF_ORDER:
            ps = list(engine.hist.ring(
                engine.hist.tf_key(symbol, tf, "calib_p"), 400))
            hs = list(engine.hist.ring(
                engine.hist.tf_key(symbol, tf, "calib_h"), 400))
            n = min(len(ps), len(hs))
            all_pairs.extend((float(ps[i]), float(hs[i])) for i in range(n))
    issued_pairs = [(p, h) for p, h in all_pairs if p > 0.001]
    standby_excluded = len(all_pairs) - len(issued_pairs)
    pairs = issued_pairs if issued_pairs else all_pairs
    buckets = {}
    for b, h in pairs:
        e = buckets.setdefault(int(round(b * 20)),
                               {"p": round(b, 2), "n": 0, "hits": 0})
        e["n"] += 1
        e["hits"] += h
    out = []
    for k in sorted(buckets):
        e = buckets[k]
        out.append({"conf": e["p"], "n": e["n"],
                    "hit_rate": round(e["hits"] / e["n"], 4)
                    if e["n"] else None})
    n = len(pairs)
    brier = (round(sum((b - h) ** 2 for b, h in pairs) / n, 4)
             if n else None)
    hit_all = (round(sum(h for _b, h in pairs) / n, 4) if n else None)
    return JSONResponse({
        "ok": True, "n": n, "standby_excluded": standby_excluded,
        "enough": n >= MIN_N, "min_n": MIN_N,
        "bins": out, "brier": brier, "hit_rate": hit_all,
        "note": ("issued windows only (standby 0% conf excluded); "
                 "hit-rate should RISE with stated confidence; "
                 "brier → 0 is perfect, 0.25 is a coin flip")})


@app.get("/api/history/replay")
async def history_replay(date: str, i: int = 0) -> JSONResponse:
    rows = engine.historydb.day(date)
    if not rows or i < 0 or i >= len(rows):
        return JSONResponse({"ok": False, "error": "no record"}, status_code=404)
    return JSONResponse({"ok": True, "date": date, "i": i,
                         "total": len(rows), "record": rows[i]})


@app.get("/api/history/leaderboard")
async def history_leaderboard() -> JSONResponse:
    """Formula accuracy leaderboard (rolling 500, Section 13)."""
    # ids97-101 are SUBSYSTEM components (not formulas) — never label
    # them F97…; show what they actually are
    from .config import (
        BRAIN_COMPONENT_ID,
        EMOTION_COMPONENT_ID,
        HEDGE_COMPONENT_ID,
        NEWS_COMPONENT_ID,
        PHYSICS_COMPONENT_ID,
        TRACER_COMPONENT_ID,
    )
    from .config import WEIGHT_IDS as _WIDS
    from .formulas import FORMULA_NAMES
    SUBSYS_NAMES = {
        TRACER_COMPONENT_ID: "hedge-flow tracer (subsystem)",
        BRAIN_COMPONENT_ID: "brain vote (subsystem)",
        EMOTION_COMPONENT_ID: "emotion CERC (subsystem)",
        PHYSICS_COMPONENT_ID: "physics UFP (subsystem)",
        NEWS_COMPONENT_ID: "news impact (subsystem)",
        HEDGE_COMPONENT_ID: "hedge HF (subsystem)",
    }
    rows = []
    for fid in _WIDS:
        acc = engine.learning.formula_accuracy(fid)
        n = len(engine.learning.acc500.get(fid) or [])
        # always list every formula — the UI renders accuracy=None as an
        # honest "— n=<n> (needs ≥8)" instead of a scary red 0.0000
        rows.append({"formula": fid,
                     "name": FORMULA_NAMES.get(fid)
                             or SUBSYS_NAMES.get(fid, f"F{fid}"),
                     "subsystem": fid in SUBSYS_NAMES,
                     "accuracy": round(acc, 4) if acc is not None else None,
                     "n": n})
    # undecided (accuracy=None, n<8) sink to the bottom — never crash sort
    rows.sort(key=lambda r: -(r["accuracy"]
                              if r["accuracy"] is not None else -1.0))
    return JSONResponse({"ok": True, "leaderboard": rows})


def _public_settings() -> dict:
    """Settings safe for the browser: secrets are never sent back.

    The old endpoint returned the live Gemini key in clear text on every
    dashboard poll path. A key belongs in the server's secret store, not in
    a JSON response (and not in a screenshot of the network tab).
    """
    from .settings_store import KEY_FIELDS
    out = {}
    for k, v in engine.agents.settings.items():
        if k in KEY_FIELDS:
            out[k] = ("•••• set" if v else "")
        else:
            out[k] = v
    return out


@app.get("/api/settings")
async def settings_get() -> JSONResponse:
    return JSONResponse({"ok": True, "settings": _public_settings()})


@app.put("/api/settings")
async def settings_put(body: dict) -> JSONResponse:
    from .settings_store import KEY_ALIASES, KEY_FIELDS
    rejected, applied = [], []
    for k, v in body.items():
        if k in ("feed_mode", "auto_predict"):
            rejected.append(k)      # feed_mode via /api/feeds/connect; auto_predict removed
        elif k in engine.agents.settings or k in KEY_ALIASES:
            # blank key field = keep: never reported as applied.
            # Phase-3: the GET mask ("•••• set") must also count as
            # blank — a client that round-tripped the mask could have
            # overwritten a real key (and the literal mask) into ANOTHER
            # slot. Any all-bullet string is a display artifact, never
            # a key.
            if (KEY_ALIASES.get(k, k) in KEY_FIELDS
                    and isinstance(v, str)
                    and (not v.strip()
                         or set(v.strip()) <= {"•", "·", "∗", "*"})):
                continue
            engine.agents.configure(**{k: v})
            applied.append(k)
        else:
            rejected.append(k)
    return JSONResponse({"ok": True, "settings": _public_settings(),
                         "applied": sorted(set(applied)),
                         "ignored": sorted(set(rejected)),
                         "note": ("feed_mode is applied with "
                                  "POST /api/feeds/connect"
                                  if rejected else "all keys applied")})


@app.get("/api/predictions")
async def predictions(symbol: str | None = None, tf: str | None = None,
                      limit: int = 50) -> JSONResponse:
    """Sealed prediction locks — the immutable record ANALYSE writes."""
    if symbol is not None and symbol not in SYMBOLS:
        return JSONResponse({"ok": False, "error": "unknown symbol"},
                            status_code=400)
    if tf is not None and tf not in TF_ORDER:
        return JSONResponse({"ok": False, "error": "unknown timeframe"},
                            status_code=400)
    return JSONResponse(engine.predlocks.payload(symbol, tf, limit))


@app.get("/api/predictions/stats")
async def prediction_stats(symbol: str | None = None,
                           tf: str | None = None) -> JSONResponse:
    return JSONResponse({"ok": True,
                         **engine.predlocks.stats(symbol, tf)})


@app.get("/api/predictions/audit")
async def prediction_audit() -> JSONResponse:
    """The sealed journal's SELF-EXAMINATION.

    The user's third report was that the app ships its own contradictions
    without noticing. This endpoint asks the record set whether it is
    coherent — wrong-side ladders, results recorded at a barrier the
    market had already passed, settlements younger than one bar — and
    names every break. ``ok: true`` with an empty ``issues`` list is the
    only state that means "nothing to report"; a populated list is the
    in-app error the page renders instead of hiding.
    """
    try:
        return JSONResponse({"ok": True, **engine.predlocks.audit()})
    except Exception as exc:                      # never take the page down
        return JSONResponse({"ok": False,
                             "error": f"{type(exc).__name__}: {exc}",
                             "issues": [], "checked": 0})


@app.get("/api/predictions/{lock_id}")
async def prediction_one(lock_id: str) -> JSONResponse:
    for row in engine.predlocks.rows:
        if row.get("id") == lock_id:
            return JSONResponse({"ok": True, "lock": row})
    return JSONResponse({"ok": False, "error": "unknown lock"}, status_code=404)


@app.get("/api/demo-sync/status")
async def demo_sync_status() -> JSONResponse:
    """Read-only account-link status; no-key mode is explicit and offline."""
    from . import demo_sync as _ds
    cfg = _ds.config()
    if not cfg.get("has_keys"):
        return JSONResponse(_ds.SERVICE.status())
    try:
        snapshot = await asyncio.to_thread(_ds.SERVICE.status)
        internal = engine.predlocks.latest(limit=100)
        snapshot["reconciliation"] = _ds.reconcile(internal, snapshot)
        snapshot["internal_locks"] = internal
        snapshot["read_only"] = True
        snapshot["badge"] = ("READ-ONLY BINANCE "
                             + ("TESTNET" if cfg["testnet"] else "MAINNET")
                             + f" {cfg['market'].upper()} LINKED")
        snapshot["orders_today"] = engine.trader.status().get("orders_today", 0)
        return JSONResponse(snapshot)
    except Exception as exc:
        # Avoid returning request URLs, signed query strings, or credentials.
        return JSONResponse({"ok": False, "linked": True,
                             "read_only": True, "market": cfg["market"],
                             "testnet": cfg["testnet"],
                             "error": f"account read failed: {type(exc).__name__}",
                             "reconciliation": []}, status_code=502)


@app.put("/api/demo-sync/config")
async def demo_sync_config(body: dict) -> JSONResponse:
    """Save separate, read-only sync credentials; never arms execution."""
    from .demo_sync import SERVICE, save_config
    try:
        result = save_config(
            api_key=str(body.get("api_key") or ""),
            api_secret=str(body.get("api_secret") or ""),
            testnet=bool(body.get("testnet", True)),
            market=str(body.get("market") or "futures"),
            clear_keys=bool(body.get("clear_keys")))
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    SERVICE.reset()
    return JSONResponse({"ok": True, "config": result,
                         "note": "GET-only account sync; order placement is not implemented"})


@app.get("/api/trading/status")
async def trading_status() -> JSONResponse:
    """Trader state PLUS the exchange filters every order must satisfy.

    The filters used to be invisible: the app sized orders with
    round(qty, 6) against a 25 USDT default and the exchange rejected
    them. Serving the constraints beside the config means a budget the
    broker will refuse is visible before an order is attempted, not after.
    """
    from .exchange_filters import min_order_usdt, refresh
    from .trading import DEFAULTS
    body = {"ok": True, **engine.trader.status()}
    try:
        # Phase-1 freeze: refresh() pulls exchangeInfo over urlopen with
        # an 8 s timeout — on the loop it painted Settings stuck at
        # "checking exchange minimums…" and starved every other route
        # into the 10 s "engine busy" timeout. Thread pool + the
        # module's own TTL cache; first call never blocks the loop.
        table = await asyncio.to_thread(refresh)
        floors = {sym: min_order_usdt(sym) for sym in SYMBOL_ORDER}
        budget = float((body.get("config") or {}).get("max_order_usdt")
                       or DEFAULTS["max_order_usdt"])
        body["exchange"] = {
            "symbols": {k: v.describe() for k, v in table.items()},
            "min_order_usdt": floors,
            "dearest_floor_usdt": max(floors.values()),
            "budget_usdt": budget,
            "budget_fillable": [s for s, f in floors.items() if budget >= f],
            "budget_refused": [s for s, f in floors.items() if budget < f],
            "rule": ("orders are rounded DOWN to stepSize / tickSize and "
                     "must clear minNotional; a budget under a symbol's "
                     "floor is refused with the number to raise it to"),
        }
    except Exception:                                  # pragma: no cover
        body["exchange"] = None
    return JSONResponse(body)


@app.put("/api/trading/config")
async def trading_config(body: dict) -> JSONResponse:
    from .trading import load_cfg, public_cfg, save_cfg
    cfg = load_cfg()
    for k in ("enabled", "testnet", "max_order_usdt", "max_orders_day",
              "sizing_mode", "equity_usdt", "risk_pct"):
        if k in body:
            cfg[k] = body[k]
    # blank key fields mean "keep the stored key" — never wipe by accident
    if body.get("api_key"):
        cfg["api_key"] = str(body["api_key"]).strip()
    if body.get("api_secret"):
        cfg["api_secret"] = str(body["api_secret"]).strip()
    if body.get("clear_keys"):
        cfg["api_key"] = cfg["api_secret"] = ""
        cfg["enabled"] = False
        cfg["armed_until"] = 0.0
    save_cfg(cfg)
    engine.trader.cfg = cfg
    return JSONResponse({"ok": True, "config": public_cfg(cfg)})


@app.post("/api/trading/arm")
async def trading_arm(body: dict) -> JSONResponse:
    import time as _t

    from .trading import load_cfg, public_cfg, save_cfg
    cfg = load_cfg()
    minutes = max(0, min(240, int(body.get("minutes") or 0)))
    cfg["armed_until"] = (_t.time() + minutes * 60) if minutes else 0.0
    save_cfg(cfg)
    engine.trader.cfg = cfg
    return JSONResponse({"ok": True, "config": public_cfg(cfg)})


@app.get("/api/agents/status")
async def agents_status() -> JSONResponse:
    # agents.status() probes Ollama (sync httpx, 2 s cap) and auditor.status()
    # pings the daemon — both off the event loop (issue 1)
    ag = await asyncio.to_thread(engine.agents.status)
    try:
        ag["auditor"] = await asyncio.to_thread(engine.auditor.status)
    except Exception:                              # the Agents tab span
        ag["auditor"] = {"available": False,       # on "checking daemon…"
                          "hint": "auditor status unavailable"}
    return JSONResponse({"ok": True, "agents": ag,
                         "signal": engine.last_agent_signal or {}})


@app.post("/api/feeds/connect")
async def feeds_connect() -> JSONResponse:
    """The CONNECT BINANCE button: try the real feed NOW and report the truth.

    It used to be a settings link, and `PUT /api/settings` dropped `feed_mode`
    entirely, so the header could not actually change the tape. This performs
    the switch and returns the measured outcome — success (with the source
    that delivered) or the real error, never a silent fallback.
    """
    out = await engine.feed.connect_real()
    out["feed"] = engine.feed.stats()
    return JSONResponse(out)


@app.get("/api/feeds/diagnose")
async def feeds_diagnose() -> JSONResponse:
    """§1.1: per-source honesty — delivery ages, rejected writes, tape mix."""
    st = engine.feed.stats()
    return JSONResponse({
        "ok": True,
        "feed": st,
        "sources": {
            "binance-ws": {"family": "binance",
                           "last_real_delivery_age_s": st.get("real_age_s")},
            "sim": {"family": "sim"},
        },
        "rules": {
            "single_writer": "only the active family may write; foreign "
                             "writes are rejected and counted",
            "grace_s": 120.0,
            "switch_policy": "adopt flushes synthetic bars; demote keeps "
                             "real history, chip goes SIMULATED TAPE",
        },
    })


@app.post("/api/analyse/{symbol}")
async def analyse_start(symbol: str, request: Request,
                        tf: str = "tf1",
                        request_id: str | None = None,
                        abstention: bool | None = None,
                        tier: str | None = None) -> JSONResponse:
    """Staged ANALYSE: formulas → emotions → physics → news → hedge →
    AI review (Gemini + local qwen2.5-coder) → final box (signal, four
    TPs, SL). Read-only — locks never change here.

    ``request_id`` (optional) is stamped onto every analyse_* event so
    the UI can discard superseded work atomically (latest-wins).

    Bare timeframe keys are accepted (``POST /api/analyse/BNB?tf3`` —
    the mandate form), same as the price-action endpoint: without this
    the bare ``?tf3`` fell through to the ``tf1`` default and silently
    analysed the wrong lane."""
    if request is not None and "tf" not in request.query_params:
        bare = next((k for k in TF_ORDER if k in request.query_params),
                    None)
        if bare:
            tf = bare
    # Continuous mode removed (Phase 1): always default to selective WAIT gating.
    out = engine.start_analyse(symbol, tf, request_id=request_id,
                               abstention=True if abstention is None else bool(abstention),
                               tier=tier)
    status = 200 if out.get("ok") else 409
    return JSONResponse(out, status_code=status)


@app.get("/api/analyse/status")
async def analyse_status() -> JSONResponse:
    job = engine.analyse_job or {"status": "idle"}
    return JSONResponse({"ok": True, "job": job})


@app.get("/api/backtest/hydrated")
def backtest_hydrated() -> JSONResponse:
    """Serve real post-fix walk-forward summary from gitignored backtest/out/hydrated/."""
    import json as _json
    base = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "backtest", "out", "hydrated",
    )
    p = os.path.join(base, "real_backtest_summary.json")
    p75 = os.path.join(base, "continuous_75cell_summary.json")
    if not os.path.exists(p) and os.path.exists(p75):
        with open(p75, encoding="utf-8") as fh:
            return JSONResponse({"ok": True, "continuous75": _json.load(fh)})
    if not os.path.exists(p):
        return JSONResponse(
            {"ok": False, "reason": "no hydrated backtest yet — run scripts/run_real_backtest.py"},
            status_code=200,
        )
    try:
        with open(p, encoding="utf-8") as fh:
            data = _json.load(fh)
        if os.path.exists(p75):
            with open(p75, encoding="utf-8") as fh75:
                c75 = _json.load(fh75)
            data["continuous75_meta"] = {
                "n_cells": c75.get("n_cells"),
                "positive_net_ev_cells": c75.get("positive_net_ev_cells"),
                "significant_cells": c75.get("significant_cells"),
                "generated_at_utc": c75.get("generated_at_utc"),
            }
        return JSONResponse(data)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/backtest/continuous75")
def backtest_continuous75() -> JSONResponse:
    """Serve real 75-cell continuous (abstention=False) OOS summary."""
    import json as _json
    p = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "backtest", "out", "hydrated", "continuous_75cell_summary.json",
    )
    if not os.path.exists(p):
        return JSONResponse(
            {"ok": False, "reason": "not computed yet — run scripts/run_continuous_75cell.py"},
            status_code=200,
        )
    try:
        with open(p, encoding="utf-8") as fh:
            return JSONResponse({"ok": True, **_json.load(fh)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/backtest/net-ev")
def backtest_net_ev() -> JSONResponse:
    """Serve real 368-trial 5-family Net-EV OOS research summary (with DSR)."""
    import json as _json
    p = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "backtest", "out", "hydrated", "net_ev_research.json",
    )
    if not os.path.exists(p):
        return JSONResponse(
            {"ok": False, "reason": "not computed yet — run scripts/run_net_ev_research.py"},
            status_code=200,
        )
    try:
        with open(p, encoding="utf-8") as fh:
            return JSONResponse({"ok": True, **_json.load(fh)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/quant/status")
def quant_core_status(asset: str = "BTC") -> JSONResponse:
    """Serve live causal 8-feature snapshot + honest walk-forward eval."""
    from . import quant_core as _qc
    sym = (asset or "BTC").upper().strip()
    if sym not in _qc.ALL_ASSETS:
        return JSONResponse({"ok": False, "error": f"unknown asset {sym!r}"}, status_code=400)
    try:
        snap = _qc.latest_feature_snapshot(asset=sym)
        ev = _qc.load_saved_eval()
        sizing = _qc.sizing_for_equity(equity_usdt=10.0, p_win=0.55, rr=1.5, stop_dist_pct=0.015)
        return JSONResponse({
            "ok": True,
            "mode": "lean_quant_core",
            "live_feature_snapshot": snap,
            "sizing_10usd": sizing,
            "eval_available": ev is not None,
            "eval": ev,
        })
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/profit-engines")
def profit_engines_endpoint(equity: float = 10.0) -> JSONResponse:
    """Serve live 35m-verified profitable engines (RealCarry, TSMOM-21d-LO, Donchian-20/10-LO, Hybrid 60/40)."""
    from . import profit_engines as _pe
    try:
        return JSONResponse(_pe.profit_engine_snapshot(equity_usdt=equity))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/profit-engines/block-check")
def profit_engines_block_check(
    asset: str = "BTC",
    minutes: int = 60,
    equity: float = 10.0,
    leverage: float = 1.0,
    ker_24h: float | None = None,
    expected_gross_bp: float | None = None,
    rungs: int = 1,
) -> JSONResponse:
    """Evaluate hard loss-blocker rules for a proposed trade setup."""
    from . import profit_engines as _pe
    return JSONResponse(_pe.loss_blocker_check(
        asset, minutes,
        equity_usdt=equity, leverage=leverage,
        ker_24h=ker_24h, expected_gross_bp=expected_gross_bp, rungs=rungs,
    ))


@app.get("/api/venue-profiles")
def venue_profiles_list(equity: float = 10.0) -> JSONResponse:
    """List all pluggable Execution Venue Profiles + per-asset eligibility badges."""
    from . import venue_profiles as _vp
    try:
        prices = {}
        for sym in SYMBOL_ORDER:
            st = engine.feed.state(sym)
            if st and getattr(st, "price", 0):
                prices[sym] = float(st.price)
    except Exception:
        prices = {}
    return JSONResponse(_vp.list_profiles(equity_usdt=equity, prices=prices))


@app.put("/api/venue-profiles/active")
async def venue_profiles_set_active(request: Request) -> JSONResponse:
    """Switch active Execution Venue Profile or edit its overrides (BNB discount, custom_cfd)."""
    from . import venue_profiles as _vp
    try:
        body = await request.json()
        pid = str(body.get("id") or body.get("active_id") or "")
        overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else None
        prof = _vp.set_active_profile(pid, overrides=overrides)
        return JSONResponse({"ok": True, "active": prof.to_dict()})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/triggers")
def triggers_endpoint(equity: float = 10.0, risk_pct: float = 1.0) -> JSONResponse:
    """Primary live 3-state WAIT / ARMED / ACTIVE Conditional Trigger Engine endpoint."""
    from . import paper_book as _pb
    from . import trigger_engine as _te
    try:
        prices = {}
        for sym in SYMBOL_ORDER:
            st = engine.feed.state(sym)
            if st and getattr(st, "price", 0):
                prices[sym] = float(st.price)
        pb = _pb.get_paper_book()
        if prices:
            pb.process_triggers(prices)
            pb.mark_and_settle(prices)
        pst = pb.status(prices)
        snap = _te.trigger_snapshot(
            equity_usdt=equity,
            risk_pct=risk_pct,
            live_prices=prices,
            open_positions=pst.get("open", []),
            closed_trades=pst.get("closed", []),
        )
        snap["pending_triggers"] = pst.get("pending", [])
        return JSONResponse(snap)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.post("/api/triggers/recalibrate")
def triggers_recalibrate(force: bool = False) -> JSONResponse:
    """Run rolling monthly recalibration using trailing past data only."""
    from . import trigger_engine as _te
    return JSONResponse({"ok": True, **_te.maybe_monthly_recalibrate(force=force)})


@app.post("/api/paper/arm-trigger")
async def paper_arm_trigger(request: Request) -> JSONResponse:
    """Arm a conditional trigger in the local SQLite WAL paper book (manual-first)."""
    from . import paper_book as _pb
    try:
        body = await request.json()
        res = _pb.get_paper_book().arm_trigger(
            symbol=str(body.get("symbol") or "BTC"),
            action=str(body.get("action") or "BUY_STOP"),
            side=str(body.get("side") or "BUY"),
            order_type=str(body.get("order_type") or "STOP"),
            trigger_price=float(body["trigger_price"]),
            invalidation_price=float(body["invalidation_price"]),
            sl=float(body["sl_price"]),
            tp=float(body["tp_price"]),
            tp1=float(body["tp1_price"]) if body.get("tp1_price") else None,
            tp2=float(body["tp2_price"]) if body.get("tp2_price") else None,
            tp3=float(body["tp3_price"]) if body.get("tp3_price") else None,
            tp4=float(body["tp4_price"]) if body.get("tp4_price") else None,
            rr_ratio=float(body.get("rr_ratio") or 1.5),
            expiry_hours=float(body.get("entry_expiry_hours") or 36.0),
            notional=float(body["notional"]) if body.get("notional") else None,
            risk_pct=float(body.get("risk_pct") or 1.0),
        )
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/paper/cancel-trigger")
async def paper_cancel_trigger(request: Request) -> JSONResponse:
    """Cancel an armed conditional trigger before entry."""
    from . import paper_book as _pb
    try:
        body = await request.json()
        res = _pb.get_paper_book().cancel_trigger(str(body["id"]), reason=str(body.get("reason") or "manual"))
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.get("/api/orderflow/{symbol}")
def orderflow_endpoint(symbol: str, limit: int = 96, tf: str = "1m") -> JSONResponse:
    """Real Volumetric Order Flow, Multi-Bar Bid×Ask Footprint, Bookmap heatmap & Malaysian SNR."""
    sym = (symbol or "BTC").upper().replace("USDT", "")
    if sym not in SYMBOLS:
        return JSONResponse({"ok": False, "error": f"unknown asset {sym!r}"}, status_code=400)
    from . import orderflow_engine as _ofe
    try:
        bk = getattr(engine.feed, "book", None)
        return JSONResponse(_ofe.orderflow_snapshot(
            sym, book_obj=bk, bar_limit=max(24, min(240, int(limit))), fp_tf=tf
        ))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/sync/state/{symbol}")
def unified_sync_state(symbol: str, tf: str = "tf1", equity: float = 10.0) -> JSONResponse:
    """Single deeply synced canonical state connecting every P----11 subsystem."""
    sym = (symbol or "BTC").upper().replace("USDT", "")
    if sym not in SYMBOLS:
        return JSONResponse({"ok": False, "error": f"unknown asset {sym!r}"}, status_code=400)
    from . import sync_hub as _sh
    try:
        return JSONResponse(_sh.build_unified_state(engine, sym, tf, equity_usdt=max(1.0, float(equity))))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/tsmom/portfolio")
def tsmom_portfolio_endpoint(equity: float = 10.0, top_k: int = 4, max_lev: float = 1.0) -> JSONResponse:
    """Live causal Basket-9 Volatility-Targeted TSMOM Top-K portfolio (6/6 green years, 1.0x unleveraged)."""
    from . import tsmom_engine as _tm
    try:
        _p = getattr(engine.feed, "prices", None)
        prices = dict(_p() if callable(_p) else (_p or {}))
        return JSONResponse(_tm.tsmom_portfolio_snapshot(
            equity_usdt=max(1.0, float(equity)),
            top_k=max(1, min(9, int(top_k))),
            max_lev=max(0.25, min(3.0, float(max_lev))),
            live_prices=prices,
        ))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/data/health")
def data_health_endpoint() -> JSONResponse:
    """Unified health report across lake.db, research_basket.db, and macro.db."""
    try:
        from scripts.maintain_data import audit_all
        return JSONResponse(audit_all())
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/hedge/sources")
def hedge_sources_endpoint(symbol: str = "BTC", force: bool = False) -> JSONResponse:
    """Pluggable multi-venue hedge sources (Binance lake, Deribit DVOL, Bybit, OKX, DefiLlama, optional CoinGlass)."""
    from . import hedge_sources as _hs
    return JSONResponse(_hs.fetch_hedge_sources(symbol=symbol, force=force))


@app.put("/api/hedge/sources/config")
async def hedge_sources_config_put(request: Request) -> JSONResponse:
    """Configure optional CoinGlass API key (masked everywhere; never logs secrets)."""
    from . import hedge_sources as _hs
    try:
        body = await request.json()
        return JSONResponse({"ok": True, "config": _hs.save_cfg(body if isinstance(body, dict) else {})})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.get("/api/ablation/v1-v2-brain")
def ablation_v1_v2_brain() -> JSONResponse:
    """Serve real Emotion V1-vs-V2 and FlyWire v783 vs rewired-null ablation."""
    import json as _json
    p = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "backtest", "out", "hydrated", "ablation_v1_v2_brain.json",
    )
    if not os.path.exists(p):
        return JSONResponse(
            {"ok": False, "reason": "not computed yet — run scripts/run_ablation_v1_v2_brain.py"},
            status_code=200,
        )
    try:
        with open(p, encoding="utf-8") as fh:
            return JSONResponse({"ok": True, **_json.load(fh)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/hedgefund/{symbol}")
def hedgefund_suite_endpoint(symbol: str) -> JSONResponse:
    """Serve 15 timeframe-specific institutional Hedge Fund formulas (3 per TF)."""
    sym = (symbol or "BTC").upper()
    if sym not in SYMBOLS:
        return JSONResponse({"ok": False, "error": f"unknown asset {sym!r}"}, status_code=400)
    from . import hedgefund as _hf
    try:
        st = engine.feed.state(sym)
        opens = list(getattr(st, "opens", ()) or ())
        highs = list(getattr(st, "highs", ()) or ())
        lows = list(getattr(st, "lows", ()) or ())
        closes = list(getattr(st, "closes", ()) or ())
        volumes = list(getattr(st, "volumes", ()) or ())
        book_st = None
        try:
            px = float(closes[-1]) if closes else 0.0
            book_st = engine.book.status(sym, px) if hasattr(engine, "book") and engine.book else None
        except Exception:
            book_st = None
        fut = None
        try:
            if hasattr(engine, "derivs") and engine.derivs and sym != "PAXG":
                d_st = engine.derivs.get(sym) if hasattr(engine.derivs, "get") else None
                if isinstance(d_st, dict):
                    fut = {
                        "funding_rate": d_st.get("funding_rate"),
                        "oi_usd": d_st.get("oi_usd"),
                        "long_short": d_st.get("long_short"),
                    }
        except Exception:
            fut = None
        if sym != "PAXG" and (not fut or fut.get("funding_rate") is None or fut.get("long_short") is None):
            try:
                from . import data_lake as _dl_f
                _snap_f = _dl_f.latest_futures_snapshot(sym)
                if _snap_f:
                    fut = {**(_snap_f), **{k: v for k, v in (fut or {}).items() if v is not None}}
            except Exception as _sexc:
                _silence_rec("main:3277", _sexc)
        _tb_vols = None
        try:
            from . import orderflow_engine as _ofe_hf
            _lb = _ofe_hf._load_lake_delta_bars(sym, limit=360)
            if len(_lb) >= 60:
                opens = [x["o"] for x in _lb]
                highs = [x["h"] for x in _lb]
                lows = [x["l"] for x in _lb]
                closes = [x["c"] for x in _lb]
                volumes = [x["v"] for x in _lb]
                _tb_vols = [x["buy_vol"] for x in _lb]
        except Exception:
            _tb_vols = None
        return JSONResponse(_hf.compute_hedgefund_suite(
            symbol=sym, opens=opens, highs=highs, lows=lows,
            closes=closes, volumes=volumes, taker_buy_vols=_tb_vols,
            futures_metrics=fut, book_state=book_st,
        ))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)


@app.get("/api/emotion/v2/{symbol}")
def emotion_v2_endpoint(symbol: str, tf: str = "tf1") -> JSONResponse:
    """Serve live causal Emotion Engine V2 snapshot + TF1..TF5 strip."""
    sym = (symbol or "BTC").upper()
    tf_k = (tf or "tf1").lower()
    if sym not in SYMBOLS:
        return JSONResponse({"ok": False, "error": f"unknown asset {sym!r}"}, status_code=400)
    if tf_k not in TF_ORDER:
        return JSONResponse({"ok": False, "error": f"unknown tf {tf_k!r}"}, status_code=400)
    from . import emotion_v2 as _ev2
    try:
        st = engine.feed.state(sym)
        opens = list(getattr(st, "opens", ()) or ())
        highs = list(getattr(st, "highs", ()) or ())
        lows = list(getattr(st, "lows", ()) or ())
        closes = list(getattr(st, "closes", ()) or ())
        volumes = list(getattr(st, "volumes", ()) or ())
        peer_rets: dict[str, list[float]] = {}
        for ps in SYMBOLS:
            if ps == sym:
                continue
            try:
                pc = list(getattr(engine.feed.state(ps), "closes", ()) or ())[-120:]
                if len(pc) >= 20:
                    peer_rets[ps] = [
                        math.log(pc[i] / pc[i - 1])
                        for i in range(1, len(pc))
                        if pc[i] > 0 and pc[i - 1] > 0
                    ]
            except Exception:
                continue
        book_st = None
        try:
            px = float(closes[-1]) if closes else 0.0
            book_st = engine.book.status(sym, px) if hasattr(engine, "book") and engine.book else None
        except Exception:
            book_st = None
        news_st = None
        try:
            if hasattr(engine, "news") and engine.news:
                ev = engine.news.last_eval.get(sym) or engine.news.evaluate(sym)
                hz = (ev.get("horizons") or {}).get(tf_k) or {}
                n_real = sum(
                    1 for it in (getattr(engine.news, "items", ()) or ())
                    if not it.get("synthetic") and sym in (it.get("symbols") or ())
                )
                news_st = {"niv": hz.get("niv"), "n_real": n_real, "synthetic": False}
        except Exception:
            news_st = None
        fut = None
        try:
            if hasattr(engine, "derivs") and engine.derivs and sym != "PAXG":
                d_st = engine.derivs.get(sym) if hasattr(engine.derivs, "get") else None
                if isinstance(d_st, dict):
                    fut = {
                        "funding_rate": d_st.get("funding_rate"),
                        "oi_usd": d_st.get("oi_usd"),
                        "long_short": d_st.get("long_short"),
                        "oi_change_pct": d_st.get("oi_change_pct"),
                    }
        except Exception:
            fut = None
        if sym != "PAXG" and (not fut or fut.get("funding_rate") is None or fut.get("oi_usd") is None):
            try:
                from . import data_lake as _dl_e
                _snap_e = _dl_e.latest_futures_snapshot(sym)
                if _snap_e:
                    if "oi_delta_pct" in _snap_e and "oi_change_pct" not in _snap_e:
                        _snap_e["oi_change_pct"] = _snap_e["oi_delta_pct"]
                    fut = {**(_snap_e), **{k: v for k, v in (fut or {}).items() if v is not None}}
            except Exception as _sexc:
                _silence_rec("main:3371", _sexc)
        _tb_e = None
        try:
            from . import orderflow_engine as _ofe_em
            _lbe = _ofe_em._load_lake_delta_bars(sym, limit=360)
            if len(_lbe) >= 60:
                opens = [x["o"] for x in _lbe]
                highs = [x["h"] for x in _lbe]
                lows = [x["l"] for x in _lbe]
                closes = [x["c"] for x in _lbe]
                volumes = [x["v"] for x in _lbe]
                _tb_e = [x["buy_vol"] for x in _lbe]
        except Exception:
            _tb_e = None
        main_snap = _ev2.compute_emotion_v2(
            symbol=sym, tf=tf_k,
            opens=opens, highs=highs, lows=lows, closes=closes, volumes=volumes,
            futures_metrics=fut, book_state=book_st, news_state=news_st,
            peer_returns=peer_rets, taker_buy_vols=_tb_e,
        )
        mtf = {}
        for t in TF_ORDER:
            s_t = _ev2.compute_emotion_v2(
                symbol=sym, tf=t,
                opens=opens, highs=highs, lows=lows, closes=closes, volumes=volumes,
                futures_metrics=fut, book_state=book_st, news_state=news_st,
                peer_returns=peer_rets, taker_buy_vols=_tb_e,
            )
            mtf[t] = {
                "emotion_composite": s_t["emotion_composite"],
                "market_stress": s_t["axes"]["market_stress"],
                "crowding_fragility": s_t["axes"]["crowding_fragility"],
                "uncertainty_entropy": s_t["axes"]["uncertainty_entropy"],
                "regime_label": s_t["regime_label"],
            }
        return JSONResponse({"ok": True, **main_snap, "mtf": mtf})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)



@app.get("/api/cells")
async def hold_cells() -> JSONResponse:
    """The certified hold policy's 16 live cells (4 assets × 4 TFs):
    tier badge (HOLD-OUT VERIFIED / IN-SAMPLE SHADOW / UNGRADEABLE ·
    WARMUP), measured win rate + Wilson confidence, the per-cell
    ANALYSE countdown (one click locks THAT cell for its tf minutes —
    the other cells stay free), the era position with real friction,
    and the last sealed lock."""
    from . import hold_policy as _hp
    cells = engine.hold_cells_block()
    return JSONResponse({
        "ok": True,
        "policy": "certified hold policy (backtest/results/hold_wr.json)",
        "cells": cells,
        "count": len(cells),
        "tiers": _hp.tier_counts(),
        "manual_default": True,       # only the user can enable auto
        "auto_predict": bool(engine.agents.settings.get(
            "auto_predict", False)),
        "rule": ("one ANALYSE click = one tf-minute lock on that cell "
                 "only; 4 predictions per asset, 16 total"),
    })


@app.get("/api/cost-model")
async def cost_model() -> JSONResponse:
    """What a round trip actually costs, and on which venue.

    Every EV figure in the app divides by this number, so it is served
    rather than buried: the venue the order path really executes on, the
    fee+slip breakdown per asset, and the tradability gate it implies.
    Editing ``data.py``'s VENUE_RT_BPS used to leave three modules
    disagreeing (28.87 / 24 / 12); this endpoint is the single truth the
    UI reads, so a stale copy shows up as a mismatch instead of a
    silently wrong EV.
    """
    from backtest.data import SLIPPAGE_BPS, VENUE_RT_BPS

    from .horizon import GATE_MULT, MARGINAL_MULT, asset_rt, classify, venue
    name = venue()
    fee = float(VENUE_RT_BPS.get(name, VENUE_RT_BPS["binance_fut"]))
    assets = []
    for sym in SYMBOL_ORDER:
        rt = asset_rt(sym)
        assets.append({
            "symbol": sym,
            "fee_bps_rt": fee,
            "slippage_bps_rt": 2.0 * float(SLIPPAGE_BPS.get(sym, 2.0)),
            "round_trip_bps": round(rt, 3),
            "per_side_bps": round(rt / 2.0, 3),
            "gate_required_bps": round(GATE_MULT * rt / 2.0, 2),
        })
    return JSONResponse({
        "ok": True,
        "venue": name,
        "fee_bps_round_trip": fee,
        "gate_multiplier": GATE_MULT,
        "marginal_multiplier": MARGINAL_MULT,
        "assets": assets,
        "venues_available": VENUE_RT_BPS,
        # ONE UNIT FOR THE GATE (2026-11-28): `asset_rt` is the FULL round
        # trip, so the gate compares σ against the full round trip — which is
        # what `horizon.classify` documents and what the lane contract, the
        # cost gate and the 2:1 panel all charge. This endpoint alone divided
        # it by two, so the same lane read "tradable" here and "not tradable"
        # on the card.
        "lanes": {tf: classify(m["sigma_bps"], asset_rt("BTC"))
                  for tf, m in __import__("app.horizon", fromlist=["x"])
                  .MEASURED.items()},
        "rule": ("cost = the venue app/trading.py actually posts to "
                 "(MARKET orders on /fapi/v1/order = Binance USDⓈ-M "
                 "futures taker), plus measured slippage; override with "
                 "VENUE=<key> or PENNY_VENUE=1"),
    })


@app.get("/api/rr-geometry")
async def rr_geometry_endpoint(symbol: str = "BTC") -> JSONResponse:
    """What a 2:1 barrier pair can actually achieve — and whether it pays.

    Three facts decide it, and the third one is the finding:

    1. THE RATIO. With no drift, P(hit +2b before -b) = 1/(1+R), so at 2:1
       the pair wins 1/3 of the windows it resolves. This is optional
       stopping on a mean-zero martingale — no distribution assumed.
    2. THE WINDOW. The unconditional rate is P(resolve)/(1+R). A short
       window truncates the race before either barrier is reached, which
       pulls the conditional rate BELOW 1/3 and can never push it above.
    3. THE ARITHMETIC DOES NOT CLOSE. achieved = P(resolve)/(1+R) and
       needed = (1+c/b)/(1+R) share the 1/(1+R) factor, so the sign of the
       edge is the sign of (P(resolve) - 1 - c/b), which is negative for
       every lane, every ratio and every stop. A zero-edge barrier pair
       cannot clear its own round trip. That is a theorem, not an estimate.

    So this endpoint publishes a MEASUREMENT, not a promise: the ceiling is
    33.3 %, the 6-hour lane achieves 18.0 %, and the shortfall is 18.2pp
    against a 36.2 % breakeven. Every lane is reported. Nothing withheld.
    """
    from .config import TIMEFRAMES, TWO_TO_ONE_LANE
    from .horizon import asset_rt
    from .rr_geometry import (
        CALIBRATION,
        P_TP_FIRST_FAIR,
        TWO_TO_ONE_EDGE,
        TWO_TO_ONE_EDGE_SHIPPED,
        TWO_TO_ONE_SIDE,
        ZERO_EDGE_THEOREM,
        best_lane,
        best_pair,
        race_summary,
        side_policy,
        vol_scale,
    )
    sym = str(symbol).upper()
    # THE STRICT ESTIMATOR FIRST, THE ALTERNATIVE SECOND, AND SAY WHICH.
    # SOL has no mode_a entry quotes (the table's own source), so before
    # 2026-11-28 this card answered "no measured volatility" for an asset the
    # app trades. The edge scan DID measure SOL; that estimate is used here,
    # named as a different estimator, and the strict answer travels beside it
    # so nobody has to guess which number they are reading.
    v, prov = vol_scale(sym)
    v_strict, prov_strict = v, prov
    used = "mode_a entry quotes" if v is not None else ""
    if v is None:
        v_alt, prov_alt = vol_scale(sym, allow_alt=True)
        if v_alt is not None:
            v, prov = v_alt, prov_alt
            used = "edge-scan realised estimate (alternative estimator)"
        else:
            prov = f"{prov} · {prov_alt}"
    rt = asset_rt(sym)
    lanes = {tf: float(m["minutes"]) for tf, m in TIMEFRAMES.items()}
    base = {
        "ok": True, "symbol": sym,
        "vol_bps_per_sqrt_hour": v, "vol_provenance": prov,
        "vol_estimator": used or None,
        "vol_strict": {"value": v_strict, "provenance": prov_strict},
        "round_trip_bps": rt,
        "two_to_one_lane": TWO_TO_ONE_LANE,
        "lane_minutes": lanes.get(TWO_TO_ONE_LANE),
        "two_to_one_side": TWO_TO_ONE_SIDE,
        "side_policy": side_policy(),
        "theorem": ZERO_EDGE_THEOREM,
        "fair_conditional_rate": round(P_TP_FIRST_FAIR, 4),
        "measured_race": race_summary(),
    }
    if v is None:
        # THE HONEST ANSWER FOR AN UNMEASURED ASSET. No volatility, no
        # resolution probability, no win rate — and saying so is the answer,
        # not a placeholder to be filled with a prior.
        base.update({
            "measured": False,
            "lanes": {}, "best": None,
            "verdict": ("no measured volatility for this asset in this "
                        "checkout, so no 2:1 win rate can be computed for "
                        "it. Publishing one from a prior is what produced "
                        "the 60.6 % figure that cannot exist."),
            "note": ZERO_EDGE_THEOREM["statement"],
        })
        return JSONResponse(base)
    res = best_lane(rt, v, lanes, TWO_TO_ONE_EDGE)
    shipped = best_lane(rt, v, lanes, TWO_TO_ONE_EDGE_SHIPPED)
    pair = best_pair(lanes.get(TWO_TO_ONE_LANE, 360.0), v, rt)
    base.update({
        "measured": True,
        "calibration": CALIBRATION,
        "as_corrected": res,
        "as_shipped": {"best": shipped["best"],
                       "best_detail": shipped["best_detail"]},
        "best_pair_in_lane": pair,
        **res,
        "verdict": (
            f"a 2:1 pair in the {lanes.get(TWO_TO_ONE_LANE)}-minute lane "
            f"resolves {100 * res['lanes'][TWO_TO_ONE_LANE]['resolve_probability']:.1f}% "
            "of the time, so its win rate is "
            f"{100 * res['lanes'][TWO_TO_ONE_LANE]['win_rate_unconditional']:.1f}% "
            "against a 36.2% breakeven. It is BELOW breakeven at every stop "
            "size, in every lane. That is arithmetic, not a measurement gap."),
        "note": ZERO_EDGE_THEOREM["statement"],
    })
    return JSONResponse(base)


@app.get("/api/analyses")
async def analyses_journal(limit: int = 100) -> JSONResponse:
    """Issue 3 — durable memory of every analysis run: what was decided,
    what it learned, what needs to change (ai_correction/hindsight), and
    the lock id that ties it to settlement."""
    import json as _json
    path = __import__("os").environ.get(
        "ANALYSE_JOURNAL_PATH", "data/analyses.jsonl")

    def _read_journal() -> list:
        out: list = []
        try:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            out.append(_json.loads(line))
                        except ValueError:
                            continue
        except OSError as _sexc:
            _silence_rec("main:3752", _sexc)
        return out

    # Phase-1 freeze: the journal grows with every run — parse it off
    # the event loop so a heavy read can never stall the other routes.
    rows: list = await asyncio.to_thread(_read_journal)
    n = max(1, min(500, int(limit)))
    return JSONResponse({"ok": True, "records": rows[-n:],
                         "total": len(rows),
                         "path": path,
                         "rule": ("every ANALYSE run is appended here — "
                                  "success, duplicate, queue or failure")})



@app.get("/api/ops")
async def ops() -> JSONResponse:
    """§12 ops row: degradation + vault + watchdog + uptime + build id."""
    return JSONResponse({"ok": True, **engine.ops_status()})


@app.get("/api/degrade")
async def degrade() -> JSONResponse:
    """§9.4 honest degradation levels with reasons + what still serves."""
    return JSONResponse({"ok": True, **engine.degrade_status()})


@app.get("/api/secrets/status")
async def secrets_status() -> JSONResponse:
    """§9.1 vault view: which secret SOURCES exist — values never shown,
    never written to any file in the repo (I-5)."""
    import os as _os

    from .settings_store import KEY_FIELDS, SECRETS_FILE, SETTINGS_FILE
    env_present = {k: bool(_os.environ.get(k)) for k in
                   ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY",
                    "ANTHROPIC_API_KEY", "NEWS_API_KEY", "NEUPRINT_TOKEN")}
    configured = {k: k in engine.agents.settings and
                  bool(engine.agents.settings.get(k)) for k in KEY_FIELDS}
    on_disk = False
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as _sfh:
            txt = _sfh.read()
        on_disk = any(f'"{k}"' in txt for k in KEY_FIELDS)
    except OSError as _sexc:
        _silence_rec("main:3796", _sexc)
    secrets_file = bool(_os.path.exists(SECRETS_FILE))
    # keyring probe runs agents.status() (sync Ollama ping) — off the loop
    keyring = (await asyncio.to_thread(engine.agents.status)).get(
        "keyring") or {}
    # Git-ignored, owner-only secret store. This is intentional and is NOT
    # "a leak": it is the only way a pasted key survives a restart without
    # putting it in a tracked file.
    return JSONResponse({
        "ok": True,
        "env": env_present,
        "settings_file_exists": _os.path.exists(SETTINGS_FILE),
        "secrets_file": secrets_file,
        "configured": configured,
        "keys_on_disk": on_disk,
        "keyring": keyring,
        "rule": ("tracked settings never contain a key; the local store "
                 "data/secrets.json is chmod 600 and git-ignored. "
                 "configured=true means the agent will try that key now."),
    })


@app.get("/placeholder")
async def placeholder() -> HTMLResponse:
    """§9/J-2: a real page (never an empty body) when the app is not
    ready — explains readiness level and links health/watchdog."""
    d = engine.degrade_status()
    rows = "".join(f"<li><b>L{k}</b> — {v}</li>"
                   for k, v in d["all_levels"].items())
    reasons = "".join(f"<li>{r}</li>" for r in d["reasons"]) or "<li>none</li>"
    return HTMLResponse(f"""<!doctype html><html><head><meta charset="utf-8">
<title>app not ready</title>
<style>body{{font:15px/1.6 system-ui;background:#0b0e14;color:#dfe6f0;
padding:40px;max-width:760px;margin:auto}} .chip{{display:inline-block;
border:1px solid #2c3542;border-radius:999px;padding:3px 10px;
font-size:12px}} a{{color:#5ad1ff}}</style></head><body>
<h1>System warming up — L{d['level']}: {d['name']}</h1>
<p class="chip">{engine.phase}</p>
<p>Reasons:</p><ul>{reasons}</ul>
<p>Never-ready page (advice J-2): health is always served at
<a href="/api/health">/api/health</a>, watchdog at <a href="/api/watchdog">/api/watchdog</a>,
degradation at <a href="/api/degrade">/api/degrade</a>.</p>
<p>Levels:</p><ul>{rows}</ul></body></html>""")


@app.get("/api/settings/effects")
async def settings_effects() -> JSONResponse:
    """§10.5 (D-5): which settings change data behaviour — the UI refetches
    when one of these changes instead of showing stale data."""
    return JSONResponse({
        "ok": True,
        "data_settings": ["feed_mode", "symbol", "tf", "focus_tf",
                          "news_enabled"],
        "cosmetic_settings": ["haptics", "chart_style"],
        "rule": ("data-affecting changes force a full refetch before the "
                 "next render; cosmetic changes apply immediately"),
        "feed_note": ("FEED_MODE=binance is strict (refuses sim); auto "
                      "graces 120s then falls back with the chip flagged"),
    })


@app.get("/api/forward")
async def forward_tables(symbol: str | None = None) -> JSONResponse:
    """§2.7 forward expectancy: P(up | reading bucket) per formula × horizon."""
    return JSONResponse({"ok": True, **engine.forward.payload(symbol)})


@app.get("/api/ledger")
async def ledger_api() -> JSONResponse:
    """Strict-sign settlement ledger — the ONLY accuracy source (G-1)."""
    from .config import SYMBOLS, TIMEFRAMES
    return JSONResponse({"ok": True,
                         **engine.ledger.api_payload(list(SYMBOLS),
                                                     list(TIMEFRAMES))})


@app.get("/api/auditor/status")
async def auditor_status() -> JSONResponse:
    """Local Ollama formula auditor (qwen2.5-coder:3b) status + reports."""
    return JSONResponse({"ok": True,
                         **await asyncio.to_thread(engine.auditor.status)})


@app.post("/api/agents/triage")
async def agents_triage(req: dict) -> JSONResponse:
    """Fast Groq (8B) sentiment triage of one news headline."""
    text = str(req.get("text", ""))[:500]
    if not text:
        return JSONResponse({"ok": False, "error": "empty text"}, status_code=400)
    return JSONResponse({"ok": False, "error": "app/agents.py removed in Step 3"}, status_code=410)


@app.get("/api/agents/catalog")
async def agents_catalog() -> JSONResponse:
    """Downloadable agent packs + auto-best scorecard."""
    return JSONResponse({"ok": False, "error": "app/agents.py removed in Step 3", "packs": [], "slots": []}, status_code=410)


@app.post("/api/agents/import")
async def agents_import(req: dict) -> JSONResponse:
    """Import a downloadable agent pack (paste the key once)."""
    out = {"ok": False, "error": "app/agents.py removed in Step 3"}
    return JSONResponse(out, status_code=200 if out.get("ok") else 400)


@app.get("/api/agents/pack/{pack_id}")
async def agents_pack(pack_id: str) -> JSONResponse:
    """Download an agent pack definition (JSON, key never included)."""
    pack = None
    if pack is None:
        return JSONResponse({"ok": False, "error": "unknown pack"},
                            status_code=404)
    return JSONResponse({"ok": True, "pack": pack})


@app.post("/api/agents/auto")
async def agents_auto(req: dict) -> JSONResponse:
    """Enable/disable best-of-best auto-routing."""
    return JSONResponse(engine.agents.set_auto(bool(req.get("enabled"))))


@app.get("/api/agents/local/install")
async def agents_local_install_status() -> JSONResponse:
    """In-app local-agent download: state, phase, plain-word error, log."""
    return JSONResponse({"ok": False, "install": {"state": "removed", "note": "app/agents.py removed in Step 3"}}, status_code=410)


@app.post("/api/agents/local/install")
async def agents_local_install_start() -> JSONResponse:
    """Start (or report) the background local-agent download.

    Runs on a daemon thread and reports a phase for every step (runtime →
    model → load). The runtime ladder is prebuilt wheel → reachable source
    build → Ollama, and the model download is independent of it, so a host
    that cannot compile llama.cpp still ends up with a usable agent.
    """
    return JSONResponse({"ok": False, "install": {"state": "removed", "note": "app/agents.py removed in Step 3"}}, status_code=410)


@app.get("/api/agents/local/endpoints")
async def agents_local_endpoints() -> JSONResponse:
    """Which local server is answering, and what else could run right now.

    This is the answer to a blocked GGUF download: no transfer is needed if
    the user already has Ollama / LM Studio / llama-server running, and this
    reports every port it probed plus the routes that need nothing at all.
    """
    return JSONResponse({"ok": False, "error": "app/agents.py removed in Step 3", "alternatives": []}, status_code=410)


@app.post("/api/agents/local/endpoints")
async def agents_local_endpoints_set(req: dict) -> JSONResponse:
    """Point the app at a running server (``{"endpoint": "http://host:port"}``).

    An empty endpoint clears the override and returns to autodetection. The
    value is kept in the environment of the running process AND reported, so
    the Agents tab can show exactly what is being probed.
    """
    return JSONResponse({"ok": False, "error": "app/agents.py removed in Step 3"}, status_code=410)


@app.post("/api/agents/local/retry")
async def agents_local_retry() -> JSONResponse:
    """Probe the runtime again WITHOUT re-downloading.

    Useful after `ollama serve` or a wheel has been installed outside the
    app: it drops the cached load state and re-runs the ladder's detection
    step only, which is seconds instead of a 2 GB download.
    """
    return JSONResponse({"ok": False, "error": "app/agents.py removed in Step 3", "install": {"state": "removed"}}, status_code=410)
    local = None  # unreachable legacy block removed in Step 3
    inst = None

    # PART-3 (2026-12): the whole probe runs OFF the event loop.
    # `inst.status()` → `_endpoint_status(force=True)` sweeps the
    # endpoint ports and SELF-PROBES this app's own :8000 — called
    # inline it cannot be answered while the loop is blocked and waits
    # the full 0.4 s timeout ×2 sweeps (~800 ms per click). In an
    # executor the self-probe is served normally: measured 17–21 ms.
    def _probe() -> dict:
        # PART-3 CACHED-STATE PATH (<300 ms): reset() drops an already
        # loaded GGUF and try_load(force) then re-reads ~400 MB — over
        # 2 s per click. Only a NOT-loaded runtime needs re-detection;
        # an available runtime answers from its loaded state.
        if not local.available:
            local.reset()
            local.try_load(True)
        if local.available:
            # The Agents panel immediately fetches its full status again
            # after this acknowledgement. Calling inst.status() here would
            # synchronously force-probe every optional endpoint twice and
            # pushed an otherwise warm retry above the 300 ms UI budget.
            return {"install": {"state": "done", "installed": True,
                                "backend": local.backend}}
        try:
            return {"install": inst.status()}
        except Exception:
            return {"install": {}}

    try:
        import asyncio as _a
        loop = _a.get_event_loop()
        extra = await loop.run_in_executor(None, _probe)
    except Exception:
        extra = {"install": {}}
    return JSONResponse({"ok": local.available,
                         "backend": local.backend,
                         "label": local.label,
                         "error": local.error,
                         **extra})


@app.post("/api/agents/test/{slot}")
async def agents_test(slot: str) -> JSONResponse:
    if slot not in ("gemini", "backup1", "backup2", "backup3", "local"):
        return JSONResponse({"ok": False, "error": "unknown slot"}, status_code=400)
    res = {"ok": False, "error": "app/agents.py removed in Step 3"}
    return JSONResponse({"ok": True, "slot": slot, "result": res})


@app.get("/api/state/export")
async def state_export() -> JSONResponse:
    """Full learned state as a downloadable JSON object."""
    data = engine.learning.state_dict(engine)
    data["agents_settings"] = {
        k: v for k, v in engine.agents.settings.items() if "key" not in k
    }
    return JSONResponse({"ok": True, "state": data})


@app.post("/api/state/import")
async def state_import(body: dict) -> JSONResponse:
    state = body.get("state") or {}
    try:
        import json as _json
        import os as _os
        _os.makedirs("data", exist_ok=True)
        with open("data/auto_learning_state.json", "w") as fh:
            _json.dump(state, fh)
        engine.learning.load_state(engine=engine, brains=engine.brains)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    return JSONResponse({"ok": True, "message": "state imported + reloaded"})


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    """Server -> client stream: snapshot / tick / phase / sl_event messages.
    Detection of a dead client happens on send (ping frames every 20s)."""
    await ws.accept()
    q = manager.connect()
    try:
        # initial state on connect
        # off the loop: building the snapshot is CPU, not I/O
        await ws.send_json(engine.last_snapshot
                           or await run_pass(engine.build_snapshot))
        if engine.phase == "analysis":
            await ws.send_json({
                "type": "phase",
                "phase": "analysis",
                "remaining_s": max(
                    0, int(engine.phase_deadline - time.time())
                ),
                "readiness": dict(engine.readiness),
                "warning": False,
            })
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=20.0)
                await ws.send_json(msg)
            except TimeoutError:
                await ws.send_json({"type": "ping", "ts": time.time()})
    except WebSocketDisconnect as _sexc:
        _silence_rec("main:4072", _sexc)
    except Exception:
        log.exception("websocket error")
    finally:
        manager.disconnect(q)


# ---------------------------------------------------------------------------
# /docs — in-app markdown viewer (README + API_SETUP). Works with ZERO
# editor extensions — fixes "markdown.showPreview not found" in any editor.
# ---------------------------------------------------------------------------
def _md(text: str) -> str:
    """Minimal safe markdown → HTML (headers, code, lists, tables, styles)."""
    import html as _h
    import re as _re
    out, in_code, in_ul, in_tbl = [], False, False, False

    def _close_lists():
        nonlocal in_ul, in_tbl
        if in_ul:
            out.append("</ul>"); in_ul = False
        if in_tbl:
            out.append("</table>"); in_tbl = False

    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if line.strip().startswith("```"):
            _close_lists()
            out.append("<pre><code>" if not in_code else "</code></pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(_h.escape(line)); continue
        if not line.strip():
            _close_lists(); continue
        esc = _h.escape(line)
        esc = _re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = _re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", esc)
        esc = _re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", esc)
        esc = _re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', esc)
        m = _re.match(r"^(#{1,6})\s+(.*)$", esc)
        if m:
            _close_lists(); lvl = min(len(m.group(1)) + 2, 6)
            out.append(f"<h{lvl}>{m.group(2)}</h{lvl}>"); continue
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(_re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            tag = "th" if not in_tbl and False else "td"
            if not in_tbl:
                out.append("<table>"); in_tbl = True
            out.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_tbl:
            out.append("</table>"); in_tbl = False
        m = _re.match(r"^\s*[-*+]\s+(.*)$", esc)
        if m:
            if not in_ul:
                out.append("<ul>"); in_ul = True
            out.append(f"<li>{m.group(1)}</li>"); continue
        if in_ul:
            out.append("</ul>"); in_ul = False
        out.append(f"<p>{esc}</p>")
    _close_lists()
    if in_code:
        out.append("</code></pre>")
    return "\n".join(out)


@app.get("/docs", response_class=HTMLResponse)
async def docs_page() -> HTMLResponse:
    """README + API_SETUP rendered in-app — no editor extension required."""
    import os as _os
    root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    parts = []
    for name in ("README.md", "API_SETUP.md"):
        fp = _os.path.join(root, name)
        try:
            with open(fp, encoding="utf-8", errors="replace") as fh:
                parts.append(f'<article><h1 class="doc-title">{name}</h1>{_md(fh.read())}</article>')
        except OSError:
            parts.append(f"<article><p>{name} not found</p></article>")
    page = """<!DOCTYPE html><html><head><meta charset="utf-8">
<title>PREDICT · docs</title><style>
body{background:#07070d;color:#d8d8e8;font:14px/1.6 -apple-system,"Segoe UI",sans-serif;
     max-width:900px;margin:0 auto;padding:40px 24px}
h1,h2,h3,h4,h5,h6{color:#c9a227;font-family:ui-monospace,monospace;letter-spacing:.5px;margin:1.4em 0 .5em}
h1.doc-title{border-bottom:1px solid #1d1d2e;padding-bottom:8px;font-size:20px}
pre{background:#0e0e18;border:1px solid #1d1d2e;border-radius:8px;padding:14px;overflow-x:auto}
code{font-family:ui-monospace,monospace;background:#12121f;padding:1px 5px;border-radius:3px;font-size:12.5px}
a{color:#00d4f0} table{border-collapse:collapse;margin:12px 0}
th,td{border:1px solid #1d1d2e;padding:6px 12px;font-size:12.5px} th{color:#6e6e8c}
ul{padding-left:22px} li{margin:4px 0} i{color:#9aa}
a.back{display:inline-block;margin-bottom:20px;color:#c9a227}
</style></head><body><a class="back" href="/">← back to app</a>""" + \
    "".join(parts) + "</body></html>"
    return HTMLResponse(page)


