"""Tab explainer — plain-language "why this value, what it means, what
the signal is, and how TP/SL are calculated".

Two sources, in order:
  1. the LOCAL model — Ollama + qwen2.5-coder:3b (same daemon the
     formula auditor uses). Auto-import: if the daemon is up but the
     model is missing, we start `ollama pull` once in the background
     (never blocks a request; the fallback explains in the meantime).
  2. a deterministic fallback composed from the engine's own numbers —
     every claim grounded in the payload, never invented.

Requests are temperature=0.1, capped ~260 tokens, cached per
(view, symbol, tf, payload-hash) for 10 minutes so a tab switch never
hammers the CPU.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import asyncio
import hashlib
import json
import subprocess
import threading
import time
from typing import Any

import httpx

from .auditor import OLLAMA_MODEL, OLLAMA_URL

PULL_COOLDOWN_S = 1800
CACHE_TTL_S = 600
_cache: dict[str, dict] = {}
_pull_state = {"started": 0.0, "running": False, "done": False,
               "error": "", "pid": None}
_lock = threading.Lock()

SYSTEM = ("You are the explainer of a multi-asset crypto prediction app. "
          "Given the engine's JSON for one tab, write a short, factual "
          "readout: (1) WHY these values came out this way, (2) WHAT they "
          "mean in plain words, (3) the current SIGNAL and why, (4) if TP/"
          "SL numbers are present, how they were calculated. Use ONLY the "
          "numbers in the JSON — never invent figures. Plain text, short "
          "lines, max 260 tokens.")


# ------------------------------------------------------------------ status
def status() -> dict[str, Any]:
    available = False
    models: list[str] = []
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2.0)
        if r.status_code == 200:
            models = [m.get("name", "") for m in (r.json() or {}).get("models") or []]
            available = any(OLLAMA_MODEL.split(":")[0] in m for m in models)
    except Exception as _sexc:
        _silence_rec("explainer:55", _sexc)
    pulling = _pull_state["running"]
    if not available and not pulling:
        _maybe_start_pull()
        pulling = _pull_state["running"]
    return {"available": available, "model": OLLAMA_MODEL, "url": OLLAMA_URL,
            "pulling": pulling, "pull_done": _pull_state["done"],
            "pull_error": _pull_state["error"],
            "source": ("qwen2.5-coder" if available else
                       "pulling model…" if pulling else
                       "local fallback (deterministic)"),
            "fallback_only": not available}


def _maybe_start_pull() -> None:
    """Auto-import: bring qwen2.5-coder:3b in when Ollama itself is up."""
    with _lock:
        now = time.time()
        if _pull_state["running"] or (
                _pull_state["started"]
                and now - _pull_state["started"] < PULL_COOLDOWN_S):
            return
        _pull_state["started"] = now
        _pull_state["running"] = True

    def _run() -> None:
        try:
            # daemon reachable? (model missing is why we are here)
            httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3.0).raise_for_status()
            proc = subprocess.Popen(
                ["ollama", "pull", OLLAMA_MODEL],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True)
            _pull_state["pid"] = proc.pid
            _, err = proc.communicate(timeout=1800)
            _pull_state["running"] = False
            if proc.returncode == 0:
                _pull_state["done"] = True
            else:
                _pull_state["error"] = (err or "").strip()[:300]
        except FileNotFoundError:
            _pull_state["running"] = False
            _pull_state["error"] = "ollama CLI not on PATH"
        except Exception as exc:
            _pull_state["running"] = False
            _pull_state["error"] = repr(exc)[:300]

    threading.Thread(target=_run, name="ollama-pull", daemon=True).start()


# ------------------------------------------------------------- fallbacks
def _clip(text: Any, n: int) -> str:
    """Phase-4: cut at a word boundary (never mid-word) and strip trailing
    punctuation so a joined list never prints '..'."""
    s = " ".join(str(text).split()).rstrip(" .;,")
    if len(s) <= n:
        return s
    cut = s[:n].rsplit(" ", 1)[0] or s[:n]
    return cut.rstrip(" .;,") + "…"


def _fmt(v: Any, d: int = 4) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    a = abs(f)
    if a == 0:
        return "0.00"
    if a >= 10 ** -d:
        return f"{f:.{d}f}"
    if a >= 1e-6:
        return f"{f:.6f}".rstrip("0")
    return f"{f:.1e}"


def _tp_sl_block(ctx: dict) -> str:
    """TP/SL math strictly from THIS call's own (side, entry, tp, sl).

    Phase-2: the block used to pair a live price with a cycle's stale SL
    and print the cycle's claimed ratio — "SL 284272.32 on side long",
    "ratio 2.0" over an actual ≈0.10. Now the numbers come from one
    tuple, the side invariant is asserted (SL < entry < TP for BUY,
    TP < entry < SL for SELL), and only the sealed CONTRACT pair's own
    measured ratio is printed — an inconsistent pair prints no ratio at
    all rather than a fiction.

    Naming (2026-12 mandate): the line is the CONTRACT ratio of the
    horizon rung against the stop — ``CONTRACT ratio TP4 (40m):SL = X.XX``
    — plus the first tracked rung's interim R — ``TP1 (10m) interim R =
    Y.YY``. Both numbers come from one ``LockSnapshot`` built from
    (lock_id, side, entry, tp, sl) — same number as the card header and
    the chart. The old "ACTUAL ratio TP:SL" wording is gone.

    Source (2026-12): when an analyse lock exists for the asset/tf,
    ctx carries the newest analyse lock's sealed levels (source == "analyse lock")
    and the block states that; otherwise it is the periodic preview.
    """
    atr = ctx.get("atr")
    entry = ctx.get("entry") or ctx.get("price")
    conf = ctx.get("confidence")
    direction = ctx.get("direction", 0)
    tps = ctx.get("tps") or []
    sl = ctx.get("sl")
    from_lock = ctx.get("source") == "analyse lock"
    side = "long (buy)" if direction > 0 else (
        "short (sell)" if direction < 0 else "flat")
    lines = []
    if from_lock and entry and (ctx.get("tp") or tps):
        lines.append(
            f"TP/SL MATH — analyse lock {ctx.get('lock_id')} "
            f"({ctx.get('lock_status') or 'status n/a'}): "
            f"side {side}, sealed entry {_fmt(entry, 2)}, "
            f"TP {_fmt(ctx.get('tp'), 2)}, SL {_fmt(sl, 2)} "
            f"(levels as sealed; ratio below is the sealed CONTRACT pair)")
    elif atr and entry and tps:
        lines.append(
            f"TP/SL MATH — side {side}: every sub-target is "
            f"TP_k = entry + dir × |conf| × ATR × √minutes_k × 0.5 "
            f"(TARGET_SCALE=0.5). With entry {_fmt(entry, 2)}, "
            f"conf {_fmt(conf, 3)}, ATR {_fmt(atr, 4)}:")
        for t in tps[:4]:
            lines.append(f"  TP{t.get('k')} · {t.get('minutes')}m → "
                         f"{_fmt(t.get('level'), 2)}")
    if (from_lock or (atr and entry and tps)) and direction and entry:
        if sl:
            try:
                sl_f = float(sl)
                entry_f = float(entry)
                tp_f = float(tps[-1].get("level") or ctx.get("tp") or 0.0)
            except (TypeError, ValueError, IndexError):
                sl_f = entry_f = tp_f = 0.0
            # Phase-3 (1): on a locked card the TP is the LOCK's own TP, not
            # a sub-target; the ratio comes from one LockSnapshot built from
            # (lock_id, side, entry, tp, sl) — same number as the card
            # header and the chart.
            if from_lock and ctx.get("tp"):
                tp_f = float(ctx.get("tp"))
            # horizon-window label minutes (40/60/130/247/360): the lock's
            # own window, else the ladder's horizon rung
            mins_h = None
            try:
                if from_lock and tps:
                    mins_h = int(tps[0].get("minutes") or 0) or None
                elif tps:
                    mins_h = int(tps[-1].get("minutes") or 0) or None
            except (TypeError, ValueError):
                mins_h = None
            from app.lock_snapshot import LockSnapshot as _LS
            _snap = _LS.build(lock_id=ctx.get("lock_id"),
                              side=("BUY" if direction > 0 else "SELL"),
                              entry=entry_f, tp=tp_f, sl=sl_f,
                              minutes=mins_h) if direction else None
            ordered = (sl_f < entry_f < tp_f if direction > 0
                       else tp_f < entry_f < sl_f if direction < 0
                       else None)
            if ordered and _snap is not None:
                tail = ("from the active lock's sealed levels" if from_lock
                        else "from this call's own entry/TP/SL")
                # TP1 interim R: from the projected ladder when the card
                # carries one (preview), else re-derived through the
                # contract ladder from the sealed pair (lock cards).
                _interim = ""
                try:
                    if (not from_lock) and len(tps) >= 2:
                        _interim = _snap.interim_r_text(
                            tp1_level=float(tps[0].get("level") or 0),
                            tp1_minutes=int(tps[0].get("minutes") or 0))
                    else:
                        _interim = _snap.interim_r_text()
                except (TypeError, ValueError):
                    _interim = ""
                lines.append(
                    f"  SL → {_fmt(sl_f, 2)}  (1 × ATR from entry, "
                    f"tightened by dynamic level placement when a "
                    f"fractal boundary sits closer) — "
                    f"{_snap.contract_ratio_text()} {tail} "
                    f"(not a claimed number)"
                    + (f"; {_interim}" if _interim else ""))
            else:
                lines.append(
                    f"  ⚠ levels do not bracket entry for side {side} "
                    f"(entry {_fmt(entry, 2)}, TP {_fmt(tp_f, 2)}, "
                    f"SL {_fmt(sl_f, 2)}) — no ratio printed; the pair "
                    f"is inconsistent with the active call")
        else:
            lines.append("  SL → not set for this call")
    return "\n".join(lines)


def fallback(view: str, symbol: str, tf: str, ctx: dict) -> str:
    """Deterministic readout — every sentence built from ctx numbers."""
    v = view or "dashboard"
    head = f"{symbol} · {tf.upper()} · {ctx.get('phase', 'live')} — "
    if ctx.get("source") == "periodic preview — no lock":
        head = f"{symbol} · {tf.upper()} · periodic preview — no lock — "
    if v == "formulas":
        top = (ctx.get("top") or [])[:5]
        zeros = (ctx.get("zero_reasons") or {})
        parts = [
            (head + f"CCI {_fmt(ctx.get('cci_adjusted'))} "
             f"(raw {_fmt(ctx.get('cci_raw'))}), direction "
             f"{ctx.get('direction_label', '—')}, confidence "
             f"{_fmt(ctx.get('confidence'))}."),
            ("WHAT IT MEANS: CCI is the weighted sum of every core formula "
             "outputs (ω × F adjusted); its sign is the lean, |CCI| vs the "
             "noise floor decides if the lean is real."),
            "TOP CONTRIBUTORS (why this value): " +
            ("; ".join(f"{c.get('name')} {_fmt(c.get('contribution'))} "
                       f"(ω {_fmt(c.get('weight'), 3)} × "
                       f"F {_fmt(c.get('value'))})" for c in top)
             or "no component list recorded for this window — the score had "
                "no formula ticks to attribute"),
        ]
        if zeros:
            parts.append(
                "HONEST ZEROS (not bugs): " +
                "; ".join(f"F{k}: {_clip(val, 120)}" for k, val in
                          list(zeros.items())[:4]))
        parts.append(_tp_sl_block(ctx))
        return "\n".join(parts)
    if v == "emotion":
        # REASONING dedup (2026-12): the emotion narrative (ctx.flow ==
        # em.narrative) is printed VERBATIM by the EMOTION tab's Reasoning
        # panel — repeating it here made the user read every sentence
        # twice. The WHY view keeps the numbers + the interpretation and
        # points at the Reasoning panel for the narrative itself.
        return "\n".join([
            (head + f"CERC {_fmt(ctx.get('cerc'))} (aggregate "
             f"{_fmt(ctx.get('aggregate'))})."),
            ("REASONING: the emotion narrative is in the EMOTION tab's "
             "Reasoning panel (not repeated here)."),
            ("WHAT IT MEANS: CERC is the net emotion flow — positive = "
             "greed/fomo side in control, negative = fear side. It "
             "modulates confidence ±15% and NEVER sets the direction."),
            "HONEST ZEROS: " + ("; ".join(
                f"E{k}: {_clip(val, 160)}" for k, val in
                list((ctx.get('zero_reasons') or {}).items())[:4])
                or "none — every channel has a reading"),
            _tp_sl_block(ctx),
        ])
    if v == "physics":
        active = [m for m in (ctx.get("mechanisms") or []) if m.get("active")]
        inactive = [m for m in (ctx.get("mechanisms") or []) if not m.get("active")]
        return "\n".join([
            head + f"UFP {_fmt(ctx.get('ufp'))} · WFCP "
            f"{_fmt(ctx.get('wfcp'))} · DRPT {_fmt(ctx.get('drpt'))} · "
            f"GSPI {_fmt(ctx.get('gspi'))} (confidence multipliers "
            f"steps 5-7).",
            f"WHAT IT MEANS: physics never sets direction — it scales "
            f"confidence. {len(active)}/{len(active) + len(inactive)} mechanisms active this "
            f"window: " + (", ".join(_clip(m.get('name', ''), 36)
                                     for m in active[:6]) or "none"),
            "INACTIVE WITH REASONS: " + ("; ".join(
                f"P{m.get('id')} {_clip(m.get('why', ''), 96)}"
                for m in inactive[:4]) or "none"),
            _tp_sl_block(ctx),
        ])
    if v == "news":
        _cnt = int(ctx.get("count") or 0)
        _cov = str(ctx.get("coverage") or "").strip()
        _src = str(ctx.get("news_source") or "").strip().lower()
        if _cnt == 0 and (_src == "sim" or "synthetic" in _cov.lower()
                          or not _cov or _cov.lower() == "none"):
            _nline = (f"SIM mode: synthetic news excluded from scoring "
                      f"(0 scored) · news value {_fmt(ctx.get('value'))}, "
                      f"polarity {_fmt(ctx.get('polarity'))}.")
        else:
            _nline = (f"news value {_fmt(ctx.get('value'))}, polarity "
                      f"{_fmt(ctx.get('polarity'))}, {_cnt} live "
                      f"items, coverage: {_clip(_cov or 'none', 140)}.")
        return "\n".join([
            (head + _nline),
            ("WHAT IT MEANS: each headline is scored for relevance/"
             "sentiment/impact; the aggregate enters as a subsystem vote "
             "and a theme prior — it never overrides the tape."),
            _tp_sl_block(ctx),
        ])
    # dashboard (default)
    parts = [
        head + f"SIGNAL {ctx.get('signal', '—')} · confidence "
        f"{_fmt(ctx.get('confidence'))} (floor 0.35) · "
        f"{ctx.get('reason', '')}",
        "WHY: " + "; ".join(
            f"{c.get('name')} {_fmt(c.get('contribution'))}"
            for c in (ctx.get("top") or [])[:5]),
        "VOTES (double-check): " + ", ".join(
            f"{k} {'▲' if v2 > 0 else '▼' if v2 < 0 else '·'}"
            for k, v2 in (ctx.get("votes") or {}).items()),
    ]
    cap = ctx.get("penalty_capped")
    if cap:
        parts.append(
            f"PENALTY CAP: RTP/PCV penalties ({_fmt(ctx.get('penalty'))}) "
            f"exceeded 90% of the available confidence — the residue is "
            f"kept so the number is never an exact 0.00.")
    parts.append(_tp_sl_block(ctx))
    return "\n".join(parts)


# ------------------------------------------------------------------ LLM
def _ctx_hash(view: str, symbol: str, tf: str, ctx: dict) -> str:
    raw = json.dumps(ctx, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


async def explain(view: str, symbol: str, tf: str,
                  ctx: dict, alt=None) -> dict[str, Any]:
    key = f"{view}|{symbol}|{tf}|{_ctx_hash(view, symbol, tf, ctx)}"
    hit = _cache.get(key)
    if hit and time.time() - hit["t"] < CACHE_TTL_S:
        return {**hit["body"], "cached": True}
    fb = fallback(view, symbol, tf, ctx)
    body: dict[str, Any] = {
        "ok": True, "view": view, "symbol": symbol, "tf": tf,
        "text": fb, "source": "local-fallback", "model": None,
        "cached": False,
    }
    # status() pings Ollama with a 2 s sync httpx call — never inline it
    # in this async path: it froze the event loop behind the busy banner
    st = await asyncio.to_thread(status)
    if st["available"]:
        try:
            # Phase-3: compact engine JSON — n_ctx is 768, and the old
            # 4000-char dump (~1000 tokens) overflowed the window.
            prompt = (f"Tab: {view} | {symbol}/{tf}\nEngine JSON:\n"
                      f"{json.dumps(ctx, default=str)[:1400]}\n\n"
                      f"{SYSTEM}")
            async with httpx.AsyncClient(timeout=45.0) as client:
                r = await client.post(
                    f"{OLLAMA_URL}/api/generate",
                    json={"model": OLLAMA_MODEL, "prompt": prompt,
                          "stream": False, "options": {
                              "temperature": 0.1, "num_predict": 260}})
            r.raise_for_status()
            text = ((r.json() or {}).get("response") or "").strip()
            if text:
                body.update(text=text, source="qwen2.5-coder",
                            model=OLLAMA_MODEL)
        except Exception as exc:
            body["llm_error"] = repr(exc)[:200]
    else:
        body["model_status"] = st["source"]
        # Ollama is down but the llama_cpp agent may be loaded — a real
        # model readout beats deterministic text (screenshot: the tab
        # said "LOCAL FALLBACK · LOCAL FALLBACK (DETERMINISTIC)" forever)
        if alt is not None:
            try:
                prompt = (f"Tab: {view} | {symbol}/{tf}\nEngine JSON:\n"
                          f"{json.dumps(ctx, default=str)[:1400]}\n\n"
                          f"{SYSTEM}")
                res = await asyncio.wait_for(alt(prompt), timeout=45.0)
                res = res if isinstance(res, dict) else {}
                text = ((res.get("text") or "").strip()
                        if res.get("ok") else "")
                if text:
                    body.update(
                        text=text, source="local-agent",
                        model=(res.get("model")
                               or res.get("backend") or "local"))
                    body.pop("model_status", None)
            except Exception as exc:
                body["llm_error"] = repr(exc)[:200]
    _cache[key] = {"t": time.time(), "body": body}
    if len(_cache) > 200:
        for k in [k for k, v in _cache.items()
                  if time.time() - v["t"] > CACHE_TTL_S][:50]:
            _cache.pop(k, None)
    return body
