"""News & macro-calendar API routes (extracted from app/main.py)."""
from __future__ import annotations

import asyncio
from collections.abc import Collection
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from . import BroadcastFn, EngineGetter


def build_news_router(
    get_engine: EngineGetter,
    broadcast: BroadcastFn,
    symbols: Collection[str],
) -> APIRouter:
    router = APIRouter()

    @router.get("/api/news/status")
    async def news_status() -> JSONResponse:
        """docs11 §3.6/§7 — coverage string, per-source backoff lines,
        per-horizon indices and the emergency audit trail."""
        engine = get_engine()
        await asyncio.to_thread(engine.news.refresh)
        return JSONResponse({"ok": True, **engine.news.stats(), **engine.news.status()})

    @router.post("/api/news/poll")
    async def news_poll() -> JSONResponse:
        """docs11 §7 — manual poll NOW (rate-limit aware) + evaluate."""
        engine = get_engine()
        await asyncio.to_thread(engine.news.refresh)
        for sym in symbols:
            await asyncio.to_thread(engine.news.evaluate, sym)
        return JSONResponse({
            "ok": True,
            "items": len(engine.news.items),
            "coverage": engine.news.coverage_string(),
            "stats": engine.news.stats(),
        })

    @router.get("/api/news/feed")
    async def news_feed_items(asset: str = "BTC", limit: int = 30) -> JSONResponse:
        """docs11 §7 — newest-first feed with per-item coverage label."""
        ns = get_engine().news
        out = [{
            "ts": it.get("ts"),
            "headline": it.get("headline"),
            "source": it.get("source"),
            "tier": it.get("tier"),
            "theme": it.get("theme"),
            "relevance": (it.get("relevance_by_asset") or {}).get(asset, 0.0),
            "sentiment": it.get("sentiment"),
            "synthetic": bool(it.get("synthetic")),
            "coverage": "synthetic" if it.get("synthetic") else "live",
        } for it in list(reversed(ns.items))[:max(1, min(200, limit))]]
        return JSONResponse({
            "ok": True,
            "asset": asset,
            "items": out,
            "filtered": ns.filtered,
            "filtered_examples": ns.filtered_examples,
        })

    @router.get("/api/news/impact")
    async def news_impact(asset: str = "BTC", horizon: str = "tf1") -> JSONResponse:
        """docs11 §4 — per-horizon impact/NIV/SMD + top-4 drivers + theme
        inputs. Defined before /api/news/{symbol} so 'impact' never parses
        as a symbol."""
        return JSONResponse(get_engine().news.impact(asset, horizon))

    @router.post("/api/news/emergency")
    async def news_emergency(payload: dict[str, Any]) -> JSONResponse:
        """docs11 §4.9 — drill (no open lock) or live emergency re-lock."""
        symbol = str(payload.get("asset") or "BTC").upper()
        if symbol not in symbols:
            return JSONResponse({"ok": False, "error": "unknown asset"}, status_code=400)
        tf = str(payload.get("tf") or "tf1")
        reason = str(payload.get("reason") or "manual emergency drill")[:300]
        out = get_engine().emergency_relock(symbol, tf, reason)
        if out.get("ok"):
            await broadcast({"type": "news_emergency_ack", **out})
        return JSONResponse(out)

    @router.get("/api/news/macro-calendar")
    def news_macro_calendar(force: bool = False) -> JSONResponse:
        """Forex Factory USD High/Medium macro calendar (60m rate limit + 24h cache)."""
        from .. import news_macro as _nm
        return JSONResponse(_nm.fetch_macro_calendar(force=force))

    @router.get("/api/news/{symbol}")
    async def news_feed(symbol: str) -> JSONResponse:
        """Section-7 news feed: categories, aggregate, per-TF impacts, items."""
        if symbol not in symbols:
            return JSONResponse({"ok": False, "error": "unknown symbol"}, status_code=400)
        engine = get_engine()
        await asyncio.to_thread(engine.news.refresh)
        body: dict[str, Any] = {"ok": True, **engine.news.aggregate(symbol)}
        snap = (getattr(engine, "_news_snap", None) or {}).get(symbol)
        if snap:
            body["pass_snapshot"] = {
                "polarity": snap.get("polarity"),
                "value": snap.get("value"),
                "as_of": snap.get("as_of"),
            }
        return JSONResponse(body)

    return router
