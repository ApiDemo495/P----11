"""Deep Canonical Sync Hub — Single Source of Truth across every P----11 subsystem.

Instead of each tab, card, AI reviewer, and paper-book endpoint reading a
different cache or computing its own version of truth, ``build_unified_state``
assembles ONE coherent payload per ``(symbol, tf)`` from live engine state,
``lake.db``, Selective Trigger Engine, Order Flow/Footprint, Malaysian SNR,
Emotion V2, Physics 6y, Hedge Fund 6y, News v2 + Forex Factory macro calendar,
Mind/Ledger settlement stats, Stage-8 AI Review, and Paper Book.
"""
from __future__ import annotations

import datetime as dt
import math
import time
from typing import Any

from .silence import record as _silence_rec


def _sign(val: Any, eps: float = 1e-6) -> int:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0
    if math.isnan(f) or abs(f) <= eps:
        return 0
    return 1 if f > 0 else -1


def _num(val: Any) -> float | None:
    try:
        f = float(val)
        return f if not math.isnan(f) else None
    except (TypeError, ValueError):
        return None


def _live_prices(engine: Any) -> dict[str, float]:
    try:
        feed = getattr(engine, "feed", None)
        p = getattr(feed, "prices", None)
        raw = p() if callable(p) else (p or {})
        return {str(k).upper(): float(v) for k, v in dict(raw).items() if _num(v) and float(v) > 0}
    except Exception:
        return {}


def build_unified_state(
    engine: Any,
    symbol: str,
    tf: str = "tf1",
    *,
    equity_usdt: float = 10.0,
    risk_pct: float = 1.0,
) -> dict[str, Any]:
    """Assemble the deeply synced canonical state for ``(symbol, tf)``."""
    sym = (symbol or "BTC").upper().replace("USDT", "")
    tf_k = (tf or "tf1").strip().lower()
    now_utc = dt.datetime.now(dt.UTC).isoformat()
    t0 = time.perf_counter()

    # 1. Feed & Provenance
    feed_stats = {}
    try:
        feed_stats = engine.feed.stats() or {}
    except Exception:
        feed_stats = {}

    # 2. Canonical lock & metrics (strict lock_snapshot > last_result > display_systems)
    canon: dict[str, Any] = {}
    try:
        canon = engine.canonical_cell_metrics(sym, tf_k) or {}
    except Exception:
        canon = {"symbol": sym, "tf": tf_k}

    last = {}
    try:
        last = dict(engine.last_result.get((sym, tf_k))
                    or engine.display_systems.get((sym, tf_k)) or {})
    except Exception:
        last = {}

    ls = last.get("lock_snapshot") or {}
    pl = last.get("prediction_lock") or {}
    lock_levels = {
        "lock_id": ls.get("lock_id") or pl.get("id") or last.get("contract_id"),
        "side": ls.get("side") or last.get("signal") or "WAIT",
        "direction": _num(ls.get("direction")) or _num(pl.get("direction")) or _num(last.get("direction")) or 0,
        "entry": canon.get("entry") or _num(ls.get("entry")) or _num(last.get("entry")),
        "sl": canon.get("sl") or _num(ls.get("sl")) or _num(last.get("sl")),
        "tp1": _num(ls.get("tp1")) or _num(last.get("tp1")),
        "tp2": _num(ls.get("tp2")) or _num(last.get("tp2")),
        "tp3": _num(ls.get("tp3")) or _num(last.get("tp3")),
        "tp4": _num(ls.get("tp4")) or canon.get("tp") or _num(last.get("tp")),
        "ratio": canon.get("ratio") or _num(ls.get("contract_ratio")) or _num(last.get("ratio")),
        "confidence": canon.get("confidence"),
        "calibrated_wr": canon.get("calibrated_wr"),
        "verdict": canon.get("verdict"),
        "source": canon.get("source") or "none",
    }

    # 3. Order Flow / Footprint (real taker_buy_base + WS depth20 + aggTrades)
    of_summary: dict[str, Any] = {"ok": False}
    of_bias = 0.0
    try:
        from . import orderflow_engine as _ofe
        bk = getattr(engine.feed, "book", None)
        of_snap = _ofe.orderflow_snapshot(sym, book_obj=bk, bar_limit=48)
        g = of_snap.get("gauges") or {}
        of_bias = float(g.get("bar_24h_bias") or g.get("delta_bias") or 0.0)
        if abs(of_bias) > 1.5:
            of_bias = max(-1.0, min(1.0, of_bias / 100.0))
        of_summary = {
            "ok": bool(of_snap.get("ok", True)),
            "of_bias_24h": round(of_bias, 3),
            "footprint_delta": g.get("footprint_delta"),
            "book_imbalance_pct": g.get("book_imbalance_pct"),
            "poc_price": (of_snap.get("footprint") or {}).get("poc_price"),
            "imbalance_count": int((of_snap.get("footprint") or {}).get("imbalance_count") or 0),
            "stacked_buy": int(g.get("stacked_buy_count") or 0),
            "stacked_sell": int(g.get("stacked_sell_count") or 0),
            "gauges": g,
            "sources": of_snap.get("sources") or {},
            "msnr": of_snap.get("malaysian_snr"),
        }
    except Exception as exc:
        of_summary = {"ok": False, "error": type(exc).__name__}

    prices = _live_prices(engine)

    # 4. Paper Book status for this symbol
    pb_summary: dict[str, Any] = {"ok": False}
    open_pos_list: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    try:
        from . import paper_book as _pb
        st_pb = _pb.get_paper_book().status(prices)
        open_pos_list = st_pb.get("open") or []
        closed_trades = st_pb.get("closed") or []
        pb_summary = {
            "ok": True,
            "equity_usdt": st_pb.get("equity_usdt"),
            "cash_usdt": st_pb.get("cash_usdt"),
            "realized_usdt": st_pb.get("realized_usdt"),
            "unrealized_usdt": st_pb.get("unrealized_usdt"),
            "open_count": st_pb.get("open_count"),
            "closed_count": st_pb.get("closed_count"),
            "win_rate": st_pb.get("win_rate"),
            "symbol_open": [p for p in open_pos_list if str(p.get("symbol", "")).upper() == sym],
            "symbol_armed": [t for t in (st_pb.get("pending") or []) if str(t.get("symbol", "")).upper() == sym],
        }
    except Exception as exc:
        pb_summary = {"ok": False, "error": type(exc).__name__}

    # 5. Selective Trigger Engine (real 6y-verified dual-sleeve + venue profile)
    trig_item: dict[str, Any] = {"state": "WAIT", "reason": "unavailable"}
    trig_strategy = ""
    try:
        from . import trigger_engine as _te
        tsnap = _te.trigger_snapshot(
            equity_usdt=float(pb_summary.get("equity_usdt") or equity_usdt),
            risk_pct=risk_pct,
            live_prices=prices,
            open_positions=open_pos_list,
            closed_trades=closed_trades,
        )
        trig_strategy = str(tsnap.get("strategy") or "")
        for it in (tsnap.get("items") or []):
            if str(it.get("asset", "")).upper() == sym:
                trig_item = it
                break
    except Exception as exc:
        trig_item = {"state": "WAIT", "reason": f"trigger_error: {type(exc).__name__}"}

    # 5b. Live TSMOM Top-4 Portfolio Sleeve (6/6 green years, 1.0x unleveraged)
    tsmom_summary: dict[str, Any] = {"ok": False}
    try:
        from . import tsmom_engine as _tm
        tms = _tm.tsmom_portfolio_snapshot(equity_usdt=float(pb_summary.get("equity_usdt") or equity_usdt), live_prices=prices)
        mine = next((x for x in (tms.get("items") or []) if x.get("asset") == sym), None)
        tsmom_summary = {
            "ok": bool(tms.get("ok")),
            "strategy": tms.get("strategy"),
            "action": mine.get("action") if mine else "CASH",
            "score": mine.get("score") if mine else 0.0,
            "target_weight": mine.get("target_weight") if mine else 0.0,
            "target_notional_usdt": mine.get("target_notional_usdt") if mine else 0.0,
            "selected_top_k": bool(mine.get("selected_top_k")) if mine else False,
            "gross_exposure": tms.get("gross_exposure"),
        }
    except Exception as exc:
        tsmom_summary = {"ok": False, "error": type(exc).__name__}

    # 6. News v2 + Forex Factory macro calendar
    news_summary: dict[str, Any] = {}
    macro_summary: dict[str, Any] = {}
    try:
        agg = engine.news.aggregate(sym) or {}
        news_summary = {
            "niv": _num(agg.get("niv")) or 0.0,
            "value": _num(agg.get("value")) or 0.0,
            "count": int(agg.get("count") or 0),
            "critical": bool((agg.get("critical") or {}).get("active")),
        }
    except Exception as _sexc:
        _silence_rec("sync_hub:202", _sexc)
    try:
        from . import news_macro as _nm
        cal = _nm.fetch_macro_calendar(force=False) or {}
        evs = cal.get("events") or []
        hi_evs = [e for e in evs if str(e.get("impact", "")).lower() == "high"]
        macro_summary = {
            "status": cal.get("status") or "idle",
            "event_count": len(evs),
            "high_impact_count": len(hi_evs),
            "caution": bool(cal.get("caution") or cal.get("pre_event_caution")),
            "next_event": (hi_evs[0].get("title") if hi_evs else (evs[0].get("title") if evs else None)),
        }
    except Exception as _sexc:
        _silence_rec("sync_hub:216", _sexc)

    # 7. Mind / Settlement Ledger
    mind_summary: dict[str, Any] = {}
    try:
        ts = engine.thought_stats(ledger_only=True) or {}
        mind_summary = {
            "decided": int(ts.get("decided") or 0),
            "wins": int(ts.get("wins") or 0),
            "losses": int(ts.get("losses") or 0),
            "skipped": int(ts.get("skipped") or ts.get("ungraded") or 0),
            "win_rate": _num(ts.get("win_rate")),
            "brier": _num(ts.get("brier")),
            "trust_label": ts.get("trust_label") or ts.get("trust") or "warming",
        }
    except Exception as _sexc:
        _silence_rec("sync_hub:232", _sexc)

    # 8. Core / Emotion / Physics / Hedge readings for (sym, tf)
    em_block = last.get("emotion") or {}
    ph_block = last.get("physics") or {}
    hf_block = last.get("hedge") or {}
    ai_block = dict(last.get("ai") or {})
    if not ai_block:
        try:
            ag_loc = getattr(engine, "agents", None)
            if ag_loc is not None and getattr(ag_loc, "local", None) is not None:
                ai_block = {
                    "available": bool(ag_loc.local.available),
                    "backend": ag_loc.local.backend,
                    "model": ag_loc.local.model,
                    "note": "ready (runs on ANALYSE)" if ag_loc.local.available else (ag_loc.local.error or "not loaded"),
                }
        except Exception as _sexc:
            _silence_rec("sync_hub:250", _sexc)

    # 9. Cross-subsystem directional alignment (real signs only — no inflation)
    votes = {
        "trigger": (1 if trig_item.get("side") == "BUY" else -1 if trig_item.get("side") == "SELL" else 0)
                   if trig_item.get("state") in ("ARMED", "ACTIVE") else 0,
        "tsmom": (1 if tsmom_summary.get("action") == "LONG" else -1 if tsmom_summary.get("action") == "SHORT" else 0),
        "engine_tf": _sign(lock_levels.get("direction")),
        "orderflow": 1 if (trig_item.get("orderflow_bias_24h") or of_bias) > 0.12 else (
            -1 if (trig_item.get("orderflow_bias_24h") or of_bias) < -0.12 else 0),
        "emotion": _sign(em_block.get("cerc") if em_block.get("cerc") is not None else em_block.get("polarity")),
        "physics": _sign(ph_block.get("ufp")),
        "hedge": _sign(hf_block.get("combined")),
        "news": _sign(news_summary.get("niv"), eps=0.05),
    }
    n_buy = sum(1 for v in votes.values() if v > 0)
    n_sell = sum(1 for v in votes.values() if v < 0)
    n_flat = sum(1 for v in votes.values() if v == 0)
    dominant = "BUY" if n_buy > n_sell and n_buy >= 2 else ("SELL" if n_sell > n_buy and n_sell >= 2 else "WAIT")
    conflict = (votes["trigger"] != 0 and votes["engine_tf"] != 0 and votes["trigger"] != votes["engine_tf"])
    summary_line = (
        f"{sym} {tf_k.upper()} · Trigger {trig_item.get('state', 'WAIT')}"
        + (f" ({trig_item.get('action')})" if trig_item.get("action") else "")
        + f" · TSMOM {tsmom_summary.get('action', 'CASH')}"
        + f" · Align {n_buy}B/{n_sell}S/{n_flat}N → {dominant}"
        + (f" · OF {float(trig_item.get('orderflow_bias_24h') or of_bias):+.2f}" if of_summary.get("ok") else "")
        + (" · MACRO CAUTION" if macro_summary.get("caution") else "")
        + (" · AI OK" if ai_block.get("available") and ai_block.get("reviews") else "")
    )

    return {
        "ok": True,
        "symbol": sym,
        "tf": tf_k,
        "asof_utc": now_utc,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "feed": {
            "data_mode": feed_stats.get("data_mode") or "OFFLINE",
            "active_venue": feed_stats.get("active_venue") or feed_stats.get("provider"),
            "age_s": feed_stats.get("age_s"),
        },
        "lock": lock_levels,
        "trigger": {
            "strategy": trig_strategy,
            **trig_item,
        },
        "tsmom": tsmom_summary,
        "orderflow": of_summary,
        "malaysian_snr": trig_item.get("malaysian_snr") or of_summary.get("msnr"),
        "subsystems": {
            "emotion": {"cerc": em_block.get("cerc"), "dominant": em_block.get("dominant"), "polarity": em_block.get("polarity")},
            "physics": {"ufp": ph_block.get("ufp"), "mech_active": ph_block.get("mech_active")},
            "hedge": {"combined": hf_block.get("combined"), "ifr": hf_block.get("ifr"), "dpad": hf_block.get("dpad")},
            "news": news_summary,
            "macro": macro_summary,
            "mind": mind_summary,
        },
        "ai_review": ai_block,
        "paper_book": pb_summary,
        "alignment": {
            "votes": votes,
            "buy": n_buy,
            "sell": n_sell,
            "neutral": n_flat,
            "dominant": dominant,
            "conflict": conflict,
        },
        "summary_line": summary_line,
    }
