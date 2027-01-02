"""FastAPI application entrypoint — composes main_core, main_routes, and modular routers."""
from __future__ import annotations

from fastapi.staticfiles import StaticFiles

from . import main_routes as _main_routes  # noqa: F401 (registers inline routes before StaticFiles!)
from .config import SYMBOLS, TF_ORDER
from .main_core import (
    _BOOT_TS,
    _COMMIT,
    _clean_json,
    _ensure_auth_token,
    _git_commit,
    _heal,
    _json_safe,
    _kick_snapshot_refresh,
    _snap_cache,
    _snapshot_payload,
    _venues_snapshot,
    app,
    clock,
    engine,
    feed,
    health,
    log,
    manager,
    prime_snapshot_cache,
    watchdog,
)
from .routes.learning import build_learning_router as _build_learning_router
from .routes.news import build_news_router as _build_news_router
from .routes.quant import build_quant_router as _build_quant_router
from .routes.report import build_report_router as _build_report_router

# ── Modular FastAPI APIRouters (must precede StaticFiles mount!) ──
app.include_router(_build_news_router(lambda: engine, manager.broadcast, SYMBOLS))
app.include_router(_build_learning_router(lambda: engine))
app.include_router(_build_quant_router(lambda: engine))
app.include_router(_build_report_router(
    lambda: engine,
    _snapshot_payload,
    lambda: _snap_cache,
    SYMBOLS,
    TF_ORDER,
))
app.mount("/", StaticFiles(directory="static", html=True), name="static")

__all__ = [
    "app",
    "clock",
    "engine",
    "feed",
    "health",
    "log",
    "manager",
    "prime_snapshot_cache",
    "watchdog",
    "_BOOT_TS",
    "_COMMIT",
    "_clean_json",
    "_ensure_auth_token",
    "_git_commit",
    "_heal",
    "_json_safe",
    "_kick_snapshot_refresh",
    "_snap_cache",
    "_snapshot_payload",
    "_venues_snapshot",
]
