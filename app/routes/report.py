"""Diagnostic report export API routes (extracted from app/main.py)."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Collection
from typing import Any

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from .. import report_export as _report_export
from . import EngineGetter, SnapCacheGetter, SnapshotGetter

log = logging.getLogger("routes.report")


def _report_validate(
    asset: str,
    tf: str,
    scope: str,
    fmt: str,
    symbols: Collection[str],
    tf_order: Collection[str],
) -> tuple[str, str, str, str] | JSONResponse:
    asset = (asset or "BTC").upper()
    tf = (tf or "tf1").lower()
    scope = (scope or "asset").lower()
    fmt = (fmt or "md").lower()
    if asset not in symbols:
        return JSONResponse({"ok": False, "error": f"unknown asset {asset!r}"}, status_code=400)
    if tf not in tf_order:
        return JSONResponse({"ok": False, "error": f"unknown tf {tf!r}"}, status_code=400)
    if scope not in ("asset", "all"):
        return JSONResponse({"ok": False, "error": f"unknown scope {scope!r}"}, status_code=400)
    if fmt not in ("md", "json"):
        return JSONResponse({"ok": False, "error": f"unknown format {fmt!r}"}, status_code=400)
    return asset, tf, scope, fmt


def build_report_router(
    get_engine: EngineGetter,
    get_snapshot_payload: SnapshotGetter,
    get_snap_cache: SnapCacheGetter,
    symbols: Collection[str],
    tf_order: Collection[str],
) -> APIRouter:
    router = APIRouter()

    def _report_respond(
        asset: str,
        tf: str,
        scope: str,
        fmt: str,
        fresh: dict[str, Any] | None = None,
    ) -> Response:
        _t0 = time.perf_counter()
        snap = get_snap_cache().get("body") if fresh is None else None
        if snap is None:
            snap = get_snapshot_payload()
        report = _report_export.build_report(
            get_engine(), asset, tf, scope, snapshot=snap, fresh=fresh
        )
        data = _report_export.render_final(report, fmt, started_at=_t0)
        filename = _report_export.report_filename(asset, tf, fmt)
        try:
            _report_export.save_report(data, filename)
        except OSError:
            log.exception("report auto-save failed (download still served)")
        media = "application/json" if fmt == "json" else "text/markdown; charset=utf-8"
        return Response(
            content=data,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @router.get("/api/report/export")
    def report_export(
        asset: str = "BTC",
        tf: str = "tf1",
        scope: str = "asset",
        format: str = "md",
    ) -> Response:
        """Downloadable full-app report for the current published analysis."""
        checked = _report_validate(asset, tf, scope, format, symbols, tf_order)
        if isinstance(checked, JSONResponse):
            return checked
        asset, tf, scope, format = checked
        return _report_respond(asset, tf, scope, format)

    @router.post("/api/report/run-and-export")
    async def report_run_and_export(
        asset: str = "BTC",
        tf: str = "tf1",
        scope: str = "asset",
        format: str = "md",
        wait_s: float = 120.0,
    ) -> Response:
        """Trigger a fresh ANALYSE pass, wait boundedly, then download report."""
        checked = _report_validate(asset, tf, scope, format, symbols, tf_order)
        if isinstance(checked, JSONResponse):
            return checked
        asset, tf, scope, format = checked
        engine = get_engine()
        t0 = time.time()
        trig_utc, _trig_ist = _report_export._utc_ist(t0)
        before_version = getattr(engine, "_state_version", None)
        try:
            trigger: dict[str, Any] = engine.start_analyse(asset, tf) or {}
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            trigger = {"ok": False, "error": repr(exc)}
        deadline = t0 + max(0.0, min(float(wait_s or 0.0), 300.0))
        timed_out = True
        job: dict[str, Any] = {}
        while time.time() < deadline:
            job = engine.analyse_job or {}
            running = (
                job.get("status") == "running"
                and job.get("symbol") == asset
                and job.get("tf") == tf
            )
            changed = (
                before_version is not None
                and getattr(engine, "_state_version", None) != before_version
            )
            if not running and (changed or job):
                timed_out = False
                break
            if not running and not job and trigger.get("ok") is False:
                timed_out = False
                break
            await asyncio.sleep(0.25)
        fresh: dict[str, Any] = {
            "triggered": True,
            "triggered_at_utc": trig_utc,
            "trigger_response": trigger,
            "waited_s": round(time.time() - t0, 2),
            "timed_out": timed_out,
            "succeeded": (
                not timed_out
                and job.get("status") != "error"
                and trigger.get("ok") is not False
            ),
            "job_status": job.get("status"),
        }
        return await run_in_threadpool(_report_respond, asset, tf, scope, format, fresh)

    @router.get("/api/report/latest")
    def report_latest() -> JSONResponse:
        """Metadata for the most recent auto-saved report in data/reports/."""
        meta = _report_export.latest_report()
        if meta is None:
            return JSONResponse(
                {"ok": False, "error": "no saved report yet — export one first (GET /api/report/export)"},
                status_code=404,
            )
        return JSONResponse({"ok": True, **meta})

    @router.get("/api/report/latest/download")
    def report_latest_download() -> Response:
        """The most recent auto-saved report file, as an attachment."""
        meta = _report_export.latest_report()
        if meta is None:
            return JSONResponse({"ok": False, "error": "no saved report yet"}, status_code=404)
        path = _report_export.REPORT_DIR / meta["filename"]
        try:
            data = path.read_bytes()
        except OSError as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)
        media = "application/json" if path.suffix == ".json" else "text/markdown; charset=utf-8"
        return Response(
            content=data,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{meta["filename"]}"'},
        )

    return router
