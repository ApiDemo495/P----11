"""Learning control API routes (extracted from app/main.py)."""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from . import EngineGetter

log = logging.getLogger("routes.learning")

_LEARNING_ERRS = (OSError, ValueError, TypeError, KeyError, RuntimeError, ZeroDivisionError)


def build_learning_router(get_engine: EngineGetter) -> APIRouter:
    router = APIRouter()

    @router.get("/api/learning")
    async def learning_state() -> JSONResponse:
        engine = get_engine()
        snap = engine.last_snapshot or {}
        return JSONResponse({
            "ok": True,
            "learning": snap.get("learning", {}),
            "shares": engine.learning.subsystem_shares,
            "state_file": "data/auto_learning_state.json",
        })

    @router.post("/api/learning/macro")
    async def learning_macro() -> JSONResponse:
        """Manual/cron trigger for the macro learning cycle (15 GRCs)."""
        engine = get_engine()
        try:
            await asyncio.to_thread(engine.learning.macro_cycle, engine)
            await asyncio.to_thread(engine.learning.save, engine)
        except _LEARNING_ERRS as exc:
            log.exception("macro trigger failed")
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
        return JSONResponse({
            "ok": True,
            "macro_count": engine.learning.macro_count,
            "shares": engine.learning.subsystem_shares,
        })

    @router.post("/api/learning/deep")
    async def learning_deep() -> JSONResponse:
        """Manual trigger for the deep learning cycle (247 minutes)."""
        engine = get_engine()
        try:
            await asyncio.to_thread(engine.learning.deep_cycle, engine)
            await asyncio.to_thread(engine.learning.save, engine)
        except _LEARNING_ERRS as exc:
            log.exception("deep trigger failed")
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
        return JSONResponse({
            "ok": True,
            "deep_count": engine.learning.deep_count,
            "shares": engine.learning.subsystem_shares,
        })

    @router.post("/api/learning/reset")
    async def learning_reset() -> JSONResponse:
        """Reset ALL learned weights to the uniform prior (confirmation)."""
        engine = get_engine()
        engine.learning.reset(engine)
        engine.learning.save(engine)
        return JSONResponse({"ok": True, "message": "learning state reset"})

    return router
