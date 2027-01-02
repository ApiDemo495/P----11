"""FastAPI APIRouter modules extracted from app/main.py (Step 8).

Every router receives explicit runtime bindings (zero circular imports,
zero implicit globals, mypy --strict clean).
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

EngineGetter = Callable[[], Any]
BroadcastFn = Callable[[dict[str, Any]], Awaitable[None]]
SnapshotGetter = Callable[[], dict[str, Any]]
SnapCacheGetter = Callable[[], dict[str, Any]]

__all__ = ["BroadcastFn", "EngineGetter", "SnapCacheGetter", "SnapshotGetter"]
