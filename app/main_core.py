"""Core FastAPI application, lifecycle, background loops, and snapshot cache."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import threading
import time
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from .clock import MasterClock, seconds_to_next_grc
from .config import SYMBOL_ORDER, SYMBOLS, TF_ORDER, TIMEFRAMES
from .engine import PredictionEngine
from .feed import MarketFeed
from .ledger import is_sim_row as ledger_is_sim
from .silence import record as _silence_rec

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("main")


class ConnectionManager:
    def __init__(self) -> None:
        self.clients: set[asyncio.Queue] = set()

    def connect(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.clients.add(q)
        return q

    def disconnect(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    async def broadcast(self, msg: dict[str, Any]) -> None:
        for q in list(self.clients):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()      # drop oldest on slow consumers
                with contextlib.suppress(asyncio.QueueFull):
                    q.put_nowait(msg)


manager = ConnectionManager()
feed = MarketFeed()


from . import loadgov
from . import report_export as _report_export


async def engine_emit(msg: dict[str, Any]) -> None:
    await manager.broadcast(msg)


engine = PredictionEngine(feed, emit=engine_emit)
_report_export.install_log_ring()
clock = MasterClock(on_grc=engine.on_grc)

app = FastAPI(title="Crypto Prediction 4", version="1.0.0",
              docs_url="/api-docs", redoc_url="/api-redoc")

# §6 warmup: the 7-day candle payload is ~600 KB raw — gzip it for the
# boot fetch and every 30 s refresh (starlette built-in, 1 KB threshold)
from starlette.middleware.gzip import GZipMiddleware as _GZipMiddleware

app.add_middleware(_GZipMiddleware, minimum_size=1024)

# Roast 6 hardening: auto-provision owner-only (0600) bearer token at
# data/.auth_token. When P11_REQUIRE_AUTH=1 (recommended for any exposed port),
# every mutating /api/* call requires Authorization: Bearer <token> or
# X-P11-Token: <token>. Cross-origin mutating requests with mismatched Origin
# are also rejected when auth is enabled.
_AUTH_TOKEN_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", ".auth_token",
)


def _ensure_auth_token() -> str:
    env_tok = os.environ.get("P11_AUTH_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        if os.path.exists(_AUTH_TOKEN_PATH):
            with open(_AUTH_TOKEN_PATH, encoding="utf-8") as fh:
                existing = fh.read().strip()
            if existing:
                try:
                    os.chmod(_AUTH_TOKEN_PATH, 0o600)
                except OSError as _sexc:
                    _silence_rec("main:110", _sexc)
                return existing
        import secrets as _secrets
        os.makedirs(os.path.dirname(_AUTH_TOKEN_PATH), exist_ok=True)
        tok = _secrets.token_urlsafe(32)
        with open(_AUTH_TOKEN_PATH, "w", encoding="utf-8") as fh:
            fh.write(tok)
        try:
            os.chmod(_AUTH_TOKEN_PATH, 0o600)
        except OSError as _sexc:
            _silence_rec("main:120", _sexc)
        return tok
    except OSError:
        return ""


_AUTH_TOKEN = _ensure_auth_token()


@app.middleware("http")
async def _auth_csrf_guard(request, call_next):
    if (
        os.environ.get("P11_REQUIRE_AUTH") == "1"
        and request.method in ("POST", "PUT", "PATCH", "DELETE")
        and request.url.path.startswith("/api/")
        and not request.url.path.startswith("/api/webhook/")
    ):
        import hmac as _hmac
        from urllib.parse import urlparse as _urlparse
        origin = (request.headers.get("origin") or "").strip()
        host = (request.headers.get("host") or "").strip()
        if origin and host and _urlparse(origin).netloc.lower() != host.lower():
            return JSONResponse({"ok": False, "error": "cross-origin mutating request rejected (CSRF)"}, status_code=403)
        auth = request.headers.get("authorization") or ""
        tok_hdr = request.headers.get("x-p11-token") or ""
        supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else tok_hdr.strip()
        if not _AUTH_TOKEN or not supplied or not _hmac.compare_digest(supplied, _AUTH_TOKEN):
            return JSONResponse({"ok": False, "error": "unauthorized (missing/invalid bearer token)"}, status_code=401)
    return await call_next(request)


def _vault_save_all() -> None:
    engine.learning.save(engine)
    engine.cci.save()
    engine.forward.save()
    engine.vault_last_write = time.time()
    engine.hindsight()          # reads rings; keeps payload warm


async def _vault_loop() -> None:
    """§9 state vault (E-7): persist learned state every 30s — formula
    states, hindsight rows, meta/forward fits, outcomes, brain weights —
    so a restart never forgets the streak."""
    while True:
        try:
            await asyncio.sleep(30.0)
            # Phase-2b: the saves are blocking disk + JSON work — run them on a
            # worker thread, not the event loop (they froze reads for seconds).
            await asyncio.to_thread(_vault_save_all)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("vault save failed")


async def _startup_watchdog() -> None:
    """§9/J-5: under --supervise, exit 75 if readiness never lands within
    30s — supervisors see a real failure instead of a hung boot."""
    import asyncio as _a
    import os as _os
    if _os.environ.get("SUPERVISE") != "1":
        return
    # cold boots (bundled-brain restore + initial analysis phase)
    # take minutes on a 4-core Codespace; the old 30 s deadline
    # killed healthy boots and left the port answering 502
    for _i in range(20):
        await _a.sleep(30.0)
        if engine.phase == "live" and all(engine.readiness.values()):
            return
        # a busy-but-progressing boot is not a failure: report it instead of
        # exiting 75 (an exit here restarts the process, which replays the
        # warm history, which delays readiness again — a restart loop)
        print(f"startup watchdog: {30 * (_i + 1)}s phase={engine.phase} "
              f"readiness={engine.readiness} warmup={getattr(engine, 'seed_info', {}).get('state')}",
              flush=True)
    print("startup watchdog: not ready after 600s — exiting 75",
          flush=True)
    _os._exit(75)


_loop_lag = {"s": 0.0}
_selfheal_gate = {"at": 0.0}


_STALL_N = {"n": 0}
_ingest_job: dict[str, Any] = {"running": False, "last": None,
                               "started_at": 0.0, "profile": None}


def _dump_stacks(reason: str) -> None:
    """Write every thread's stack to the log when the loop goes silent.

    A lag number alone says "something is slow"; this says WHERE. Rate
    limited, and it never raises into the meter.
    """
    try:
        import faulthandler
        import sys as _sys
        if _STALL_N["n"] > 20:
            return
        _STALL_N["n"] += 1
        log.warning("event loop blocked (%s) — thread stacks follow", reason)
        faulthandler.dump_traceback(file=_sys.stderr, all_threads=True)
    except Exception as _sexc:
        _silence_rec("main:222", _sexc)


async def _lag_meter() -> None:
    """Event-loop lag: if sync work ever blocks the loop again, this
    number (in /api/health) says so instead of a silent 502."""
    import asyncio as _a
    while True:
        t0 = time.time()
        await _a.sleep(1.0)
        _loop_lag["s"] = round(max(0.0, time.time() - t0 - 1.0), 2)
        # tell the bulk workers how starved the loop is; they yield more
        loadgov.note_lag(_loop_lag["s"])
        if _loop_lag["s"] >= 1.5:
            _dump_stacks(f"lag {_loop_lag['s']}s")
        # SELF-HEAL every 5 s: a scheduler that died or went silent is
        # restarted here, and the brain is re-armed off the event loop.
        # Neither ever needs a manual restart again.
        try:
            if time.time() - _selfheal_gate["at"] > 5.0:
                _selfheal_gate["at"] = time.time()
                await clock.watchdog()
                # OFF the event loop: heal() can run the flywire scipy
                # connectome load (8.5s+ CPU) through supervise() on a
                # dead-build restart — on the loop that froze every route
                # ("engine offline" reports). Worker thread, exactly as
                # the docstring promises.
                _heal["last"] = await _a.to_thread(engine.heal)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("self-heal pass failed")


async def _boot() -> None:
    """Full engine boot, OFF the startup path: uvicorn serves the app
    shell + /api/health immediately and the boot overlay reports
    progress; a slow brain restore / feed backfill can no longer
    leave the port answering 502 (fresh-Codespace bug, 22 reports)."""
    try:
        await feed.start()
        await engine.start()
        _spawn_fast_lake_topup()
        _spawn_history_seed()
        _spawn_agent_autostart()
        await clock.start()
        log.info("application booted (feed=%s)", feed.mode)
    except Exception:
        log.exception("background boot failed — shell stays up")


def _spawn_fast_lake_topup() -> None:
    """Immediately ensure >=1,450 real 1h bars in both lake.db (incl. PAXG)
    and research_basket.db so fresh Codespaces unlock Trigger Engine (>=550)
    and TSMOM Top-4 (>=1,445) in seconds instead of waiting for warm-history."""
    import os as _os
    import threading as _th
    from pathlib import Path as _Path

    def _run_topup() -> None:
        if (_os.environ.get("PYTEST_CURRENT_TEST")
                or _os.environ.get("P11_NO_AUTO_INGEST") == "1"):
            return
        try:
            from . import data_lake as _dl
            from .tsmom_engine import BASKET9, BASKET_DB_DEFAULT

            now_ms = time.time() * 1000.0
            # 1) Core lake.db (BTC/ETH/BNB/SOL futures_um 1h + PAXG spot 1h)
            _c = _dl.connect()
            try:
                fut_min = min(
                    (_c.execute(
                        "SELECT COUNT(*) FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'",
                        (s,),
                    ).fetchone()[0] for s in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")),
                    default=0,
                )
                paxg_n = _c.execute(
                    "SELECT COUNT(*) FROM bars WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h'"
                ).fetchone()[0]
                fut_max_ms = _c.execute(
                    "SELECT MAX(open_time_ms) FROM bars WHERE market='futures_um' AND interval='1h'"
                ).fetchone()[0] or 0
                stale_fut = (now_ms - float(fut_max_ms)) > 6 * 3600 * 1000.0
            finally:
                _c.close()
            if fut_min < 1450 or paxg_n < 1450 or stale_fut:
                top = _dl.top_up_recent_lake(hours=1500)
                log.info("fast boot lake top-up: bars=%s funding=%s metrics=%s errors=%d",
                         top.get("bars_written", 0), top.get("funding_written", 0),
                         top.get("metrics_written", 0), len(top.get("errors") or []))

            # 2) Research basket (XRP/DOGE/ADA/AVAX/LINK futures_um 1h for TSMOM Top-4)
            b_syms = tuple(s for s in BASKET9 if s not in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"))
            b_path = _Path(BASKET_DB_DEFAULT)
            need_b = not b_path.exists()
            if not need_b:
                _bc = _dl.connect(path=str(b_path))
                try:
                    b_min = min(
                        (_bc.execute(
                            "SELECT COUNT(*) FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'",
                            (s,),
                        ).fetchone()[0] for s in b_syms),
                        default=0,
                    )
                    b_max_ms = _bc.execute(
                        "SELECT MAX(open_time_ms) FROM bars WHERE market='futures_um' AND interval='1h'"
                    ).fetchone()[0] or 0
                    need_b = b_min < 1450 or (now_ms - float(b_max_ms)) > 6 * 3600 * 1000.0
                finally:
                    _bc.close()
            if need_b:
                btop = _dl.top_up_recent_lake(
                    hours=1500, symbols=b_syms, db_path=str(b_path), include_spot=False)
                log.info("fast boot basket top-up: bars=%s funding=%s errors=%d",
                         btop.get("bars_written", 0), btop.get("funding_written", 0),
                         len(btop.get("errors") or []))
        except Exception:
            log.exception("fast boot lake top-up failed")

    _th.Thread(target=_run_topup, name="fast-lake-topup", daemon=True).start()


def _spawn_agent_autostart() -> None:
    """Arm the local-agent downloader so it arrives without a click.

    Runs in its own thread (the installer delays then retries with
    backoff), never under pytest, and can be switched off with
    PREDICT_NO_AUTO_AGENT=1 for constrained hosts.
    """
    import os as _os
    import threading as _th
    import time as _time

    def work() -> None:
        _time.sleep(20)                     # provisioning/settle first
        if _os.environ.get("PYTEST_CURRENT_TEST"):
            return
        if _os.environ.get("PREDICT_NO_AUTO_AGENT") == "1":
            log.info("agent auto-download disabled by PREDICT_NO_AUTO_AGENT")
            return
        try:
            st = {"state": "removed", "note": "app/agents.py deleted in Step 3"}
            log.info("agent auto-download armed: %s", st.get("state"))
        except Exception:
            log.exception("agent auto-download could not start")

    _th.Thread(target=work, name="agent-autostart", daemon=True).start()


def _spawn_history_seed() -> None:
    """Warm-history replay (app/warmup.py), in the background at boot.

    Every subsystem is replayed walk-forward over the backfilled tape so
    the ledger, forward P(up) buckets, advanced module board, subsystem
    scorecards, meta-combiner and calibration rings are populated on the
    first render instead of showing ``n=0 (needs ≥8)`` for days.  Runs once
    per boot (rings are in-memory) and once a day for the durable tables.
    """
    import os as _os
    import threading as _th
    import time as _time

    def work():
        # Wait for the FIRST LOCK before replaying. The replay is minutes of
        # CPU and used to start 8 s after boot — exactly when the initial
        # analysis pass runs — so the two fought for the same core and the
        # board sat on "ENGINE BUSY" during the one moment the user is
        # looking at it. Ring-based panels stay empty for a few seconds
        # longer; the lock is never delayed. Capped so a board that cannot
        # lock still gets its history.
        _deadline = _time.time() + 120.0
        while _time.time() < _deadline:
            if getattr(engine, "locked", False) or engine.phase == "live":
                break
            _time.sleep(0.5)
        _time.sleep(3)                      # let the first frames settle
        if _os.environ.get("PYTEST_CURRENT_TEST"):
            engine.seed_info = {"state": "skipped-test"}
            return
        if _os.environ.get("PREDICT_SKIP_WARMUP") == "1":
            engine.seed_info = {"state": "skipped-env"}
            return
        try:
            stamp = "data/.history_seed_stamp"
            fresh = (_os.path.exists(stamp)
                     and _time.time() - _os.path.getmtime(stamp) < 86400)
            # rings reset on restart, so the replay is always worth running;
            # only the durable ledger/forward write is skipped when fresh
            rows = sum(len(v) for v in engine.ledger.rows.values())
            engine.seed_info = {"state": "seeding"}
            from .warmup import warm_history
            # Fast cached-warmup guard (Step 13 A4): when durable ledger already has
            # >=200 rows and the seed stamp is <6h old, run a fast 10d (240h) ring
            # re-seed (~1-2s) instead of re-running 90d (2160h) CPU replay on boot.
            _force_full = _os.environ.get("P11_FORCE_FULL_WARMUP") == "1"
            _stamp_age = (_time.time() - _os.path.getmtime(stamp)) if _os.path.exists(stamp) else float("inf")
            _fast_warm = (not _force_full) and (_stamp_age < 21600.0) and (rows >= 200)
            _warm_hours = 240 if _fast_warm else 2160
            if _fast_warm:
                log.info("warm-history: fast cached boot guard (stamp_age=%.0fs, rows=%d, hours=%d)", _stamp_age, rows, _warm_hours)
            info = warm_history(engine, hours=_warm_hours)
            # 2026-12 tape race: the REST backfill lands SECONDS after
            # this first pass (the probe caught it at 0.6 s / 0 rows),
            # and tf3-tf5 windows span 261-721 minutes - with no re-warm
            # they stayed empty until a live lock settled hours later,
            # so the tf3/tf4/tf5 P(up) columns read "—" all day while
            # tf1/tf2 filled. When the first pass found no settled rows,
            # wait for the 1m tape to carry the long windows and replay
            # once: same grid anchors + record ids, so the ledger
            # duplicate guard and forward record-id dedup keep it
            # idempotent.
            try:
                if int(info.get("settled") or 0) == 0 and not _fast_warm:
                    from .config import TIMEFRAMES as _TF_W
                    _long = max(_TF_W[t]["minutes"]
                                for t in ("tf3", "tf4", "tf5")) * 2 + 1
                    for _attempt in range(12):
                        if min(len(engine.feed.state(s).closes)
                               for s in SYMBOL_ORDER) >= _long:
                            log.info("warm-history: tape arrived - "
                                     "re-warming the walk-forward "
                                     "buckets")
                            info = warm_history(engine, hours=2160)
                            break
                        _th.sleep(5.0)
            except Exception:
                log.exception("warm-history re-warm wait failed")
            if fresh and rows >= 200:
                info["state"] = ("fresh-sim" if info.get("family") == "sim"
                                 else "fresh")
                info["why"] = ("rings re-seeded on boot; durable tables "
                               "already fresh")
            engine.seed_info = info
            # REPLAY-SEEDED GRADING BUCKETS (Block-3): seed the FORMULA
            # LAB's tf2–tf5 forward table from the hydrated 1h cache
            # (backtest/cache/*_1h.csv). Skip redundant heavy replay when
            # fast boot guard is active unless P11_FORCE_FULL_WARMUP=1.
            if not _os.environ.get("PYTEST_CURRENT_TEST") and not _fast_warm:
                try:
                    from .history_seed import seed_replay_buckets
                    engine.replay_seed_info = seed_replay_buckets(engine)
                except Exception:
                    log.exception("replay bucket seeding failed")
            elif _fast_warm:
                engine.replay_seed_info = {"state": "skipped_fresh", "reason": "fast boot guard (<6h stamp, rows>=200)"}
            _os.makedirs("data", exist_ok=True)
            with open(stamp, "a"):
                pass
            if (not _os.environ.get("PYTEST_CURRENT_TEST")
                    and _os.environ.get("P11_NO_AUTO_INGEST") != "1"
                    and not _ingest_job.get("running")):
                try:
                    from . import data_lake as _dl
                    _c = _dl.connect()
                    try:
                        _need_30d = not _dl.has_minimum_30d(_c)
                        _fut_min = min(
                            (_c.execute(
                                "SELECT COUNT(*) FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'",
                                (s,),
                            ).fetchone()[0] for s in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT")),
                            default=0,
                        )
                        _fut_max_ms = _c.execute(
                            "SELECT MAX(open_time_ms) FROM bars WHERE market='futures_um' AND interval='1h'"
                        ).fetchone()[0] or 0
                        _stale_fut = (time.time() * 1000.0 - float(_fut_max_ms)) > 6 * 3600 * 1000.0
                    finally:
                        _c.close()
                    if _fut_min < 1450 or _stale_fut:
                        _top = _dl.top_up_recent_lake(hours=1500)
                        log.info("fast lake top-up: bars=%s funding=%s metrics=%s errors=%d",
                                 _top.get("bars_written", 0), _top.get("funding_written", 0),
                                 _top.get("metrics_written", 0), len(_top.get("errors") or []))
                    if _need_30d:
                        import subprocess as _sp
                        import sys as _sys
                        _ingest_job["running"] = True
                        _ingest_job["profile"] = "standard"
                        _ingest_job["started_at"] = time.time()
                        try:
                            _out = _sp.run(
                                [_sys.executable,
                                 _os.path.join(_os.path.dirname(_os.path.dirname(
                                     _os.path.abspath(__file__))),
                                     "scripts", "ingest_massive_history.py"),
                                 "--profile", "standard", "--days", "65"],
                                capture_output=True, text=True, timeout=1800,
                                check=False)
                            _ingest_job["last"] = {
                                "rc": _out.returncode,
                                "tail": (_out.stdout or "")[-2000:],
                                "at": time.time()}
                        finally:
                            _ingest_job["running"] = False
                except Exception:
                    log.exception("auto lake bootstrap failed")
        except Exception:
            log.exception("warm history replay failed")
            engine.seed_info = {"state": "failed"}

    _th.Thread(target=work, daemon=True, name="warm-history").start()

    # Part-3: Binance Vision candle cache (15m/1H/4H/1D/3D/7D→1w) —
    # refreshed on this background thread ONLY; /api/pa never waits on
    # the network, and when the mirror is unreachable the Swing Matrix
    # keeps its 1D/3D/7D rows from the tape resample (fail-open).
    def _vision_worker() -> None:
        from . import price_action as _pa_v
        while True:
            try:
                info = _pa_v.refresh_vision_cache(list(SYMBOLS))
                log.info("pa vision cache: %s", info)
            except Exception:
                log.exception("pa vision cache refresh failed")
            # threading has no .sleep — the old _th.sleep raised
            # AttributeError and killed this worker after its FIRST
            # refresh (the vision cache never rotated again).
            time.sleep(6 * 3600)

    _th.Thread(target=_vision_worker, daemon=True,
               name="pa-vision-cache").start()


@app.get("/api/history/seed")
async def history_seed_status() -> JSONResponse:
    return JSONResponse({"ok": True,
                         "seed": getattr(engine, "seed_info",
                                         {"state": "pending"}),
                         "ledger_rows": sum(
                             len(v) for v in engine.ledger.rows.values())})


@app.on_event("startup")
async def _startup() -> None:
    feed.on_tick = _on_feed_tick
    asyncio.create_task(_boot())
    asyncio.create_task(_lag_meter())
    global _learning_task
    _learning_task = asyncio.create_task(_hourly_learning_loop())
    asyncio.create_task(_startup_watchdog())
    # guide §8: bring the LOCAL agent up at boot — probe the daemon,
    # spawn `ollama serve` detached, kick the prebuilt wheel install and
    # refresh the status. Daemon thread: the event loop never waits.
    # (Never under pytest: TestClient boots the app, and the worker would
    # spawn a real installer thread mid-suite.)
    try:
        import os as _bw_os

        def start_boot_worker(*_a, **_kw): return {'state': 'removed'}
        if not _bw_os.environ.get("PYTEST_CURRENT_TEST"):
            start_boot_worker(getattr(engine, "agents", None))
    except Exception as _exc:                    # pragma: no cover
        print(f"agent boot worker skipped: {_exc}")
    from .chartlink import LinkWatchdog as _LW
    app.state.link_watchdog = _LW(feed, SYMBOL_ORDER)
    app.state.link_watchdog.start()
    app.state._vault_task = asyncio.create_task(_vault_loop())
    app.state._news_ticker = asyncio.create_task(_news_ticker())
    if not os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("P11_SKIP_AUTO_HYDRATE") != "1":
        import threading as _th
        def _auto_hydrate() -> None:
            import subprocess as _sp
            import sys as _sys
            root_d = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            py = _sys.executable
            try:
                if hasattr(engine, "rl") and hasattr(engine, "ledger"):
                    engine.rl.seed_from_ledger(engine.ledger)
                    engine.rl.audit(engine)
            except Exception as _sexc:
                _silence_rec("main:588", _sexc)
            try:
                from . import data_lake as _dl
                st_l = _dl.status_payload()
                if st_l.get("ok") and st_l.get("bars", 0) >= 43200:
                    # Auto-repair corrupted/missing oi_usd if metrics_daily is empty
                    c_l = _dl.connect()
                    try:
                        oi_nn = c_l.execute("SELECT COUNT(*) FROM metrics_daily WHERE oi_usd IS NOT NULL").fetchone()[0]
                    finally:
                        c_l.close()
                    if oi_nn == 0:
                        _sp.run([py, os.path.join(root_d, "scripts", "repair_metrics_oi.py")], cwd=root_d, timeout=180, check=False)
                    out_h = os.path.join(root_d, "backtest", "out", "hydrated")
                    if not os.path.exists(os.path.join(out_h, "continuous_75cell_summary.json")):
                        _sp.run([py, os.path.join(root_d, "scripts", "run_continuous_75cell.py")], cwd=root_d, timeout=600, check=False)
                    if not os.path.exists(os.path.join(out_h, "ablation_v1_v2_brain.json")):
                        _sp.run([py, os.path.join(root_d, "scripts", "run_ablation_v1_v2_brain.py")], cwd=root_d, timeout=240, check=False)
            except Exception as _he:
                log.warning("auto-hydrate skipped: %s", _he)
        _th.Thread(target=_auto_hydrate, name="p11-auto-hydrate", daemon=True).start()
    log.info("application shell up — engine booting in background")


@app.on_event("shutdown")
async def _shutdown() -> None:
    vt = getattr(app.state, "_vault_task", None)
    if vt is not None:
        vt.cancel()
    if _learning_task is not None:
        _learning_task.cancel()
    await clock.stop()
    await engine.stop()
    await feed.stop()


_last_tick_broadcast = 0.0

_learning_task: asyncio.Task | None = None


async def _news_ticker() -> None:
    """docs11 §6 — the 4-second publisher: pure evaluation per asset,
    emergency trigger, NEWS WS ticker (REST mirrors: /api/news/impact,
    /api/news/status)."""
    await asyncio.sleep(2.0)
    while True:
        try:
            # ingest pass every tick: sim keeps dripping (rate-aware for
            # the live source) so the News tab is a continuous stream.
            # OFF the event loop: refresh() may do a blocking httpx.get
            # (timeout=8s) when a live key is configured — inline it froze
            # the whole app behind the "ENGINE BUSY" banner (issue 1).
            await asyncio.to_thread(engine.news.refresh)
            tick: dict[str, Any] = {"type": "NEWS", "ts": time.time(),
                                    "count": len(engine.news.items),
                                    "latest": [{
                                        "ts": it.get("ts"),
                                        "headline": it.get("headline"),
                                        "source": it.get("source"),
                                        "synthetic": bool(it.get("synthetic")),
                                    } for it in list(engine.news.items)[-3:]],
                                    "assets": {}}
            for sym in SYMBOLS:
                ev = engine.news.evaluate(sym)
                tick["assets"][sym] = {
                    "coverage": engine.news.coverage_string(),
                    "horizons": {tf: {
                        "impact": h.get("impact"), "niv": h.get("niv"),
                        "smd": h.get("smd"), "n_items": h.get("n_items"),
                    } for tf, h in (ev.get("horizons") or {}).items()},
                    "top_theme": ((ev.get("horizons") or {})
                                  .get("tf1", {}).get("drivers") or [{}]
                                  )[0].get("theme"),
                    "critical": ev.get("critical_count", 0),
                }
                trig = ev.get("emergency_trigger")
                if trig:
                    out = engine.emergency_relock(
                        sym, "tf1", trig.get("reason") or "", automatic=True)
                    tick["assets"][sym]["emergency"] = out
            await manager.broadcast(tick)
        except asyncio.CancelledError:
            return
        except Exception:
            log.debug("news ticker error", exc_info=True)
        await asyncio.sleep(4.0)


async def _hourly_learning_loop() -> None:
    """Section 10 background safety net: guarantees the macro cycle fires
    at least once per wall-clock hour even if GRCs stall (the engine
    itself also triggers it every 15 GRCs).  in-process hourly loop
    without needing system cron."""
    while True:
        await asyncio.sleep(600)          # check every 10 minutes
        try:
            now = time.time()
            lm = engine.learning
            if now - (lm.last_macro_ts or 0.0) >= 3600.0:
                # off the loop: macro/deep cycles walk the whole ledger
                await asyncio.to_thread(lm.macro_cycle, engine)
                await asyncio.to_thread(lm.maybe_deep, engine)
                await asyncio.to_thread(lm.save, engine)
                log.info("hourly learning safety net fired "
                         "(macro=%d deep=%d)", lm.macro_count, lm.deep_count)
        except Exception:
            log.exception("hourly learning loop error")


async def _on_feed_tick(symbol: str, price: float, volume: float) -> None:
    """Per-tick settlement + 1 Hz-ish tick streaming for the UI.

    PART-4 (2026-12): the auto-settler runs on EVERY incoming tick
    (~108/s) BEFORE the 1 Hz broadcast gate — sealed predictions settle
    the moment price touches a barrier, feeding LiveOnlineNet, the
    BrainMutator, Confidence Calibration and the live 25-cell matrix
    (the old 1 Hz-only cadence reported "settled 1 while 3 active").
    The broadcast itself stays throttled to 1 Hz.
    """
    global _last_tick_broadcast
    now = time.time()
    try:
        await engine.tick_settle(now)
    except Exception:
        log.exception("tick settle failed")
    if now - _last_tick_broadcast < 1.0:
        return
    _last_tick_broadcast = now
    await manager.broadcast({
        "type": "tick",
        "ts": now,
        "prices": feed.prices(),
    })


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def _git_commit() -> str:
    """Live `git rev-parse --short HEAD`, TTL-cached (15 s) so a running
    server can never display a stale commit after a git pull — never a
    hardcoded or frozen string."""
    now = time.time()
    if _COMMIT_CACHE["v"] and now - _COMMIT_CACHE["at"] < 15.0:
        return _COMMIT_CACHE["v"]
    v = _COMMIT_CACHE["v"]
    try:
        import subprocess as _sp
        from pathlib import Path as _P
        v = (_sp.run(["git", "rev-parse", "--short", "HEAD"],
                     cwd=str(_P(__file__).parent.parent),
                     capture_output=True, text=True,
                     timeout=5).stdout.strip() or v or "?")
    except Exception:
        v = v or "?"
    _COMMIT_CACHE["v"], _COMMIT_CACHE["at"] = v, now
    return v


_COMMIT_CACHE: dict = {"v": None, "at": 0.0}
_COMMIT = _git_commit()


_BOOT_TS = time.time()
_heal: dict[str, Any] = {"last": None}


def _venues_snapshot() -> dict:
    from app import venues as _venues
    return _venues.snapshot()


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="6" fill="#0d0f18"/>'
        '<path d="M16 4l10 12-10 12L6 16z" fill="#e6b93d"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/health")
async def health() -> dict:
    import time as _t
    age = round(_t.time() - getattr(engine, "last_window_ts", _t.time()), 1)
    fw = getattr(getattr(engine, "brains", None), "fw", None)
    return {
        "ok": True,
        "commit": _COMMIT,
        "uptime_s": round(_t.time() - _BOOT_TS, 1),
        "loop_lag_s": _loop_lag["s"],
        # Phase-0 venue ladder: exact HTTP status per public venue (cached,
        # refreshed in the background, never blocks this endpoint)
        "market_venues": _venues_snapshot(),
        # scheduler liveness: a dead/silent GRC clock is the difference
        # between "live board" and "frozen board that still answers HTTP"
        "clock": clock.status(),
        "busy": bool(getattr(engine, "_busy", None) is not None
                     and engine._busy.locked()),
        "brain": {"state": getattr(fw, "state", None),
                  # Block 3: the authoritative BrainChip (pct/stalled/text)
                  # so the header pill reads ONE state — the per-(asset,tf)
                  # copies stay chart-only.
                  "chip": (fw.chip() if callable(getattr(fw, "chip", None))
                           else None),
                  "pass_age_s": (round(_t.time() - fw.last_pass_at, 1)
                                 if getattr(fw, "last_pass_at", 0) else None),
                  "load_ms": getattr(fw, "load_ms", None)},
        "snapshot_ms": _snap_cache["ms"],
        # full wall time of the last GRC pass (the clock's handler_ms only
        # sees the coroutine, and the CPU now lives on worker threads)
        "grc_ms": getattr(engine, "grc_ms", None),
        # per-stage cost of the last GRC: the banner is only ever as honest as
        # this breakdown is visible
        "grc_profile": getattr(engine, "grc_profile", {}),
        # visible proof that a stuck readiness dry-run backs off instead of
        # re-burning the CPU every GRC
        "readiness": {"flags": dict(engine.readiness),
                      "dry_run_tries": getattr(engine, "_readiness_tries", 0),
                      "next_dry_run_in_s": round(
                          max(0.0, getattr(engine, "_readiness_next_at", 0.0)
                              - _t.time()), 1),
                      "last_error": getattr(engine, "_readiness_error", "")},
        "warmup": getattr(engine, "seed_info", {}),
        "heal": _heal["last"],
        "phase": engine.phase,
        "feed": feed.mode,
        "feed_stats": feed.stats(),
        "grc_count": engine.grc_count,
        "seconds_to_grc": round(seconds_to_next_grc(), 1),
        # watchdog (advice 9): a stalled window must be visible
        "seconds_since_window": age,
        "stalled": age > (TIMEFRAMES[TF_ORDER[-1]]["minutes"] * 60 + 45),
        "locks": len(engine.locks),
        # SIM QUARANTINE: `ledger_n` is a LIVE metric — synthetic-tape
        # grades are counted separately (and never in the live number).
        "ledger_n": sum(1 for rows in engine.ledger.rows.values()
                        for r in rows
                        if r.get("result") in ("win", "loss")
                        and not ledger_is_sim(r)),
        "ledger_n_sim": sum(1 for rows in engine.ledger.rows.values()
                            for r in rows
                            if r.get("result") in ("win", "loss")
                            and ledger_is_sim(r)),
        "silence": _silence_report_health(),
    }


def _silence_report_health() -> dict:
    from .silence import report as _srep
    return _srep()


@app.get("/api/watchdog")
async def watchdog() -> JSONResponse:
    """§9/J-5 watchdog: stalled window detection with an explicit alert
    state (feeds /api/degrade L4)."""
    now = time.time()
    age = now - engine.last_window_ts
    stalled = age > (TIMEFRAMES[TF_ORDER[-1]]["minutes"] * 60 + 45)
    engine._watchdog = {
        "alert": stalled,
        "seconds_since_window": round(age, 1),
        "threshold_s": TIMEFRAMES[TF_ORDER[-1]]["minutes"] * 60 + 45,
        "last_window_ts": engine.last_window_ts,
        "checked_at": now,
    }
    return JSONResponse({
        "ok": True, "stalled": stalled,
        "seconds_since_window": round(age, 1),
        "threshold_s": engine._watchdog["threshold_s"],
        "alert": stalled,
        "action": ("window advance missed — L4 shown on the panel"
                   if stalled else "healthy"),
    })


def _clean_json(obj, bad: set[str] | None = None, path: str = ""):
    """Replace NaN/±Inf with None (JSON has no such literals).

    One stray NaN used to 500 the ENTIRE snapshot — every panel blank.
    A single unavailable number must degrade to "—", not take the page
    down; the offending path is logged once per boot so the cause is
    still visible instead of silently papered over.
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        if bad is not None:
            bad.add(path or "<root>")
        return None
    if isinstance(obj, dict):
        return {k: _clean_json(v, bad, f"{path}.{k}" if path else str(k))
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v, bad, f"{path}[{i}]") for i, v in enumerate(obj)]
    return obj


_NONFINITE_SEEN: set[str] = set()


def _json_safe(payload):
    bad: set[str] = set()
    out = _clean_json(payload, bad)
    new = {b.split(".")[:3].__str__() for b in bad} - _NONFINITE_SEEN
    if new:
        _NONFINITE_SEEN.update(new)
        log.warning("non-finite numbers replaced with null at: %s",
                    sorted(bad)[:8])
    return out


_snap_cache: dict[str, Any] = {"at": 0.0, "body": None, "bytes": b"",
                               "ms": 0.0, "building": False}
_snap_lock = threading.Lock()
# One build in flight, shared. When /api/snapshot and the GRC broadcast ask
# for a snapshot at the same moment, the second caller WAITS for the first
# result instead of starting a duplicate build (a 2.8 s build run twice is
# what starved /api/health into a 1.6 s round-trip).
_snap_flight: dict[str, Any] = {"owner": None, "done": None, "body": None,
                                "raw": b"", "ms": 0.0}
# The snapshot is rebuilt on EVERY GRC (4 min) and a few seconds after it, so
# the TTL only has to survive a burst of panel polls — not to be a refresh
# interval. It used to be 0.75 s against a 1.4 s build, i.e. every single REST
# poll started a rebuild under the lock, and every request queued behind it.
# That treadmill is the "ENGINE BUSY" stall: /api/health and the websocket
# waited on it. 3 s (still well under the 4-min contract) plus single-flight
# means a burst of polls costs ONE build.
SNAPSHOT_TTL_S = 3.0


def _snapshot_payload() -> dict:
    """Build (or reuse a ``SNAPSHOT_TTL_S``-young) snapshot, single-flight.

    Snapshot assembly is pure CPU (levels, charts, subsystems). Running it
    inline on the event loop stalled every other request — including /ws
    ticks and /api/health — for tens of seconds under load, and the UI
    banner then said "ENGINE OFFLINE" while the process was healthy. The
    route is a plain `def` (FastAPI runs it in its threadpool); the result
    is memoised and concurrent callers SHARE one in-flight build.
    """
    now = time.time()
    if (_snap_cache["body"] is not None
            and now - _snap_cache["at"] < SNAPSHOT_TTL_S):
        return _snap_cache["body"]
    # Single-flight: the first caller builds, later callers SHARE that build.
    # Before this they each started their own, so a GRC broadcast plus a panel
    # poll meant two full builds (and, with the old 0.75 s TTL, a chain of
    # them) competing with /api/health for the same core.
    with _snap_lock:
        if (_snap_flight["owner"] is not None
                and _snap_flight["owner"] != threading.get_ident()):
            done = _snap_flight["done"]
            _snap_lock.release()
            try:
                done.wait(timeout=10.0)
            finally:
                _snap_lock.acquire()
            if _snap_flight["raw"]:
                return _snap_flight["body"]
        owner = threading.get_ident()
        _snap_flight.update(owner=owner, done=threading.Event(),
                            body=None, raw=b"", ms=0.0)
        _snap_cache["building"] = True
    body = None
    raw = b""
    ms = 0.0
    try:
        t0 = time.perf_counter()
        body = _json_safe(engine.build_snapshot())
        raw = json.dumps(body, separators=(",", ":")).encode()
        ms = round((time.perf_counter() - t0) * 1000, 1)
    finally:
        with _snap_lock:
            _snap_cache["building"] = False
            if _snap_flight["owner"] == threading.get_ident():
                ev = _snap_flight["done"]
                _snap_flight.update(owner=None, body=body, raw=raw, ms=ms,
                                    done=None)
                if ev is not None:
                    ev.set()
    with _snap_lock:
        _snap_cache.update(at=time.time(), body=body, bytes=raw, ms=ms)
    return body


def prime_snapshot_cache(snap: dict) -> None:
    """Adopt a snapshot the engine just built for a broadcast.

    Called from ``engine._broadcast_full``. The GRC payload and the REST
    payload are the same object graph, so encoding it once here means the
    next panel poll is a memcpy instead of a second CPU build.
    """
    try:
        body = _json_safe(snap)
        raw = json.dumps(body, separators=(",", ":")).encode()
    except Exception:
        return
    with _snap_lock:
        # `ms` stays whatever the last REAL build cost — priming is an encode,
        # not a build. Writing it here made /api/health report a fake 0.0 ms
        # build time, i.e. a measurement that lied about itself.
        _snap_cache.update(at=time.time(), body=body, bytes=raw)


def _kick_snapshot_refresh() -> None:
    """Rebuild in the background; never blocks a reader (stale-while-revalidate)."""
    with _snap_lock:
        if _snap_cache["building"]:
            return
    threading.Thread(target=_snapshot_payload, name="snapshot-refresh",
                     daemon=True).start()




@app.middleware("http")
async def _no_store_ui(request, call_next):
    """Preview proxies must never serve a stale app.js (frozen 4:00 bug)."""
    resp = await call_next(request)
    if request.url.path in ("/", "/app.js", "/style.css", "/index.html"):
        resp.headers["Cache-Control"] = "no-store, must-revalidate"
    return resp

