"""Ultra-lean FastAPI server for the P----11 Quant Core.

Exposes only real, auditable endpoints backed by `lake.db`, `paper_book.db`,
`quant_core`, `cost_gate`, and the minimal honest Binance Vision REST feed.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, cost_gate, quant_core
from .feed import MarketFeed
from .paper_book import LocalPaperBook

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
LAKE_DB = config.LAKE_DB_PATH
STARTED_AT = time.time()

feed = MarketFeed(timeout_s=6.0)
paper = LocalPaperBook(
    path=str(ROOT / "data" / "paper_book.db"),
    initial_equity=config.DEFAULT_EQUITY_USDT,
)
_EVAL_LOCK = threading.Lock()
_EVAL_STATE: dict[str, Any] = {"running": False, "last_rc": None, "last_run_at": None, "last_msg": ""}


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _lake_summary() -> dict[str, Any]:
    if not LAKE_DB.exists():
        return {"exists": False, "path": str(LAKE_DB), "size_mb": 0.0, "tables": {}}
    size_mb = round(LAKE_DB.stat().st_size / (1024 * 1024), 2)
    con = sqlite3.connect(str(LAKE_DB))
    try:
        tables: dict[str, Any] = {}
        rows = con.execute(
            "SELECT symbol, market, interval, COUNT(*), MIN(open_time_ms), MAX(open_time_ms) "
            "FROM bars GROUP BY symbol, market, interval ORDER BY symbol, market, interval"
        ).fetchall()
        tables["bars"] = [
            {"symbol": s, "market": m, "interval": iv, "count": c, "min_ms": mn, "max_ms": mx}
            for s, m, iv, c, mn, mx in rows
        ]
        frows = con.execute(
            "SELECT symbol, COUNT(*), MIN(open_time_ms), MAX(open_time_ms) FROM funding GROUP BY symbol ORDER BY symbol"
        ).fetchall()
        tables["funding"] = [{"symbol": s, "count": c, "min_ms": mn, "max_ms": mx} for s, c, mn, mx in frows]
        mrows = con.execute(
            "SELECT symbol, COUNT(*), MIN(day_ms), MAX(day_ms) FROM metrics_daily GROUP BY symbol ORDER BY symbol"
        ).fetchall()
        tables["metrics_daily"] = [{"symbol": s, "count": c, "min_ms": mn, "max_ms": mx} for s, c, mn, mx in mrows]
        return {"exists": True, "path": str(LAKE_DB), "size_mb": size_mb, "tables": tables}
    except Exception as exc:  # noqa: BLE001
        return {"exists": True, "path": str(LAKE_DB), "size_mb": size_mb, "error": str(exc), "tables": {}}
    finally:
        con.close()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    feed.hydrate_from_lake(str(LAKE_DB))
    if os.environ.get("P11_DISABLE_BG_FEED", "0") != "1":
        feed.start_background(interval_s=15.0)
    try:
        yield
    finally:
        feed.stop()


app = FastAPI(title="P----11 Lean Quant Core", lifespan=_lifespan)


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    fs = feed.stats()
    lk = _lake_summary()
    return {
        "ok": True,
        "service": "p11-lean-quant-core",
        "commit": _git_sha(),
        "uptime_s": round(time.time() - STARTED_AT, 1),
        "feed": fs,
        "lake_exists": lk["exists"],
        "lake_size_mb": lk["size_mb"],
        "eval": dict(_EVAL_STATE),
    }


@app.get("/api/data/status")
def api_data_status() -> dict[str, Any]:
    return {"ok": True, "feed": feed.stats(), "lake": _lake_summary()}


@app.get("/api/data/bars")
def api_data_bars(
    symbol: str = Query("BTC"),
    interval: str = Query("1h"),
    market: str = Query("spot"),
    limit: int = Query(120, ge=10, le=1000),
) -> JSONResponse:
    sym = symbol.upper().strip()
    pair = config.SYMBOLS.get(sym, sym if sym.endswith("USDT") else f"{sym}USDT")
    if LAKE_DB.exists():
        con = sqlite3.connect(str(LAKE_DB))
        try:
            rows = con.execute(
                "SELECT open_time_ms, open, high, low, close, volume FROM bars "
                "WHERE symbol=? AND market=? AND interval=? "
                "ORDER BY open_time_ms DESC LIMIT ?",
                (pair, market, interval, limit),
            ).fetchall()
        finally:
            con.close()
        if rows:
            bars = [
                {"t": int(t), "o": float(o), "h": float(h), "l": float(lo), "c": float(c), "v": float(v)}
                for t, o, h, lo, c, v in reversed(rows)
            ]
            return JSONResponse({"ok": True, "source": "lake.db", "symbol": pair, "interval": interval, "bars": bars})
    try:
        bars = feed.fetch_klines(sym, interval=interval, limit=limit)
        return JSONResponse({"ok": True, "source": "binance-vision", "symbol": pair, "interval": interval, "bars": bars})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc), "bars": []}, status_code=503)


@app.get("/api/quant/status")
def api_quant_status(asset: str = Query("BTC")) -> JSONResponse:
    sym = asset.upper().strip()
    if sym not in quant_core.ALL_ASSETS:
        return JSONResponse({"ok": False, "error": f"unknown asset {sym!r}"}, status_code=400)
    snap = quant_core.latest_feature_snapshot(db_path=LAKE_DB, asset=sym)
    ev = quant_core.load_saved_eval()
    sizing = quant_core.sizing_for_equity(
        equity_usdt=paper.status()["equity_usdt"], p_win=0.55, rr=1.5, stop_dist_pct=0.015
    )
    return JSONResponse({
        "ok": True,
        "mode": "lean_quant_core",
        "asset": sym,
        "live_feature_snapshot": snap,
        "sizing": sizing,
        "eval_available": ev is not None,
        "eval_state": dict(_EVAL_STATE),
        "eval": ev,
    })


@app.post("/api/quant/eval")
def api_quant_eval() -> JSONResponse:
    with _EVAL_LOCK:
        if _EVAL_STATE["running"]:
            return JSONResponse({"ok": True, "status": "already_running", "eval_state": dict(_EVAL_STATE)})
        _EVAL_STATE["running"] = True
        _EVAL_STATE["last_msg"] = "running scripts/run_quant_core_eval.py"

    def _run() -> None:
        script = str(ROOT / "scripts" / "run_quant_core_eval.py")
        try:
            proc = subprocess.run([sys.executable, script], cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            with _EVAL_LOCK:
                _EVAL_STATE["last_rc"] = proc.returncode
                _EVAL_STATE["last_run_at"] = time.time()
                _EVAL_STATE["last_msg"] = (proc.stdout or proc.stderr or "")[-400:]
        except Exception as exc:  # noqa: BLE001
            with _EVAL_LOCK:
                _EVAL_STATE["last_rc"] = -1
                _EVAL_STATE["last_run_at"] = time.time()
                _EVAL_STATE["last_msg"] = str(exc)
        finally:
            with _EVAL_LOCK:
                _EVAL_STATE["running"] = False

    threading.Thread(target=_run, name="p11-quant-eval", daemon=True).start()
    return JSONResponse({"ok": True, "status": "started", "eval_state": dict(_EVAL_STATE)})


class PaperOpenReq(BaseModel):
    symbol: str = "BTC"
    tf: str = "tf4"
    side: str = "BUY"
    entry: float
    tp: float
    sl: float
    notional: float | None = None
    risk_pct: float = 1.0


class PaperCloseReq(BaseModel):
    pos_id: str
    exit_price: float
    reason: str = "manual"


def _live_prices() -> dict[str, float]:
    return {sym: float(q["price"]) for sym, q in feed.stats()["quotes"].items()}


@app.get("/api/paper/status")
def api_paper_status() -> dict[str, Any]:
    prices = _live_prices()
    if prices:
        paper.mark_and_settle(prices, fee_bps=5.0, slip_bps=1.0)
    st = paper.status(prices)
    st["min_notional_usdt"] = config.MIN_NOTIONAL_USDT
    st["min_notional_warning"] = (
        f"Equity ${st['equity_usdt']:.2f} vs Binance ${config.MIN_NOTIONAL_USDT:.0f} MIN_NOTIONAL "
        "— partial TP rungs are impractical below $5/leg."
        if st["equity_usdt"] < 25.0
        else None
    )
    return st


@app.post("/api/paper/open")
def api_paper_open(req: PaperOpenReq) -> JSONResponse:
    sym = req.symbol.upper().strip()
    fee_side = config.TAKER_RT_BPS.get(sym, 10.0) / 2.0
    res = paper.open_position(
        symbol=sym,
        tf=req.tf,
        side=req.side,
        entry=req.entry,
        tp=req.tp,
        sl=req.sl,
        notional=req.notional,
        risk_pct=req.risk_pct,
        fee_bps=fee_side,
        slip_bps=1.0,
    )
    if res.get("ok") and float(res.get("notional", 0.0)) < config.MIN_NOTIONAL_USDT:
        res["min_notional_warning"] = (
            f"Notional ${res['notional']:.2f} is below Binance ${config.MIN_NOTIONAL_USDT:.0f} MIN_NOTIONAL"
        )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post("/api/paper/close")
def api_paper_close(req: PaperCloseReq) -> JSONResponse:
    res = paper.close_position(req.pos_id, req.exit_price, reason=req.reason, fee_bps=5.0, slip_bps=1.0)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.get("/api/cost-gate")
def api_cost_gate(asset: str = Query("BTC"), tf: str = Query("tf3")) -> dict[str, Any]:
    sym = asset.upper().strip()
    rt = cost_gate.venue_rt(sym)
    return {
        "ok": True,
        "gate": cost_gate.gate(sym, tf, rt),
        "best_cell": cost_gate.best_net_ev_cell(),
        "venue_rt_bps": {s: cost_gate.venue_rt(s) for s in config.SYMBOL_ORDER},
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
