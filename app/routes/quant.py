"""Quant Desk, Sleeves, NEXUS, Deep Sync, KH-OT-TE, Emotion/Hedge & Macro routes."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from . import EngineGetter

_QUANT_ERRS = (OSError, ValueError, TypeError, KeyError, RuntimeError, ZeroDivisionError)


def _live_prices(engine: object) -> dict[str, float]:
    feed = getattr(engine, "feed", None)
    px = getattr(feed, "prices", None)
    raw = px() if callable(px) else (px or {})
    return dict(raw)


def build_quant_router(get_engine: EngineGetter) -> APIRouter:
    router = APIRouter()

    @router.get("/api/sleeves/c7")
    def sleeve_c7_endpoint(equity: float = 10.0) -> JSONResponse:
        """Live C7_Donch20d_OF24z1.5_KER30 breakout radar across 9 real USD-M perps."""
        from .. import sleeve_c7 as _c7
        try:
            prices = _live_prices(get_engine())
            return JSONResponse(_c7.c7_radar_snapshot(
                equity_usdt=max(1.0, float(equity)),
                live_prices=prices,
            ))
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/portfolio/advanced")
    def portfolio_advanced_endpoint(equity: float = 10.0, force: bool = False) -> JSONResponse:
        """Unified Institutional Quant Desk payload."""
        from .. import portfolio_risk as _pr
        try:
            prices = _live_prices(get_engine())
            return JSONResponse(_pr.advanced_portfolio_snapshot(
                equity_usdt=max(1.0, float(equity)),
                live_prices=prices,
                force=bool(force),
            ))
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/sleeves/shield")
    def sleeve_shield_endpoint(equity: float = 10.0) -> JSONResponse:
        """Live SHIELD ultra-low-MDD sleeve (75% delta-neutral carry + 25% C7_SC)."""
        from .. import shield_sleeve as _sh
        try:
            return JSONResponse(_sh.shield_snapshot(equity_usdt=max(1.0, float(equity))))
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/nexus/state")
    @router.get("/api/field/state")
    def nexus_state_endpoint(symbol: str = "BTC") -> JSONResponse:
        """Λ NEXUS — Cross-Asset Information Geometry, Contagion Graph, Eigen-AR & 6Y Manifold."""
        from .. import nexus_engine as _nx
        try:
            return JSONResponse(_nx.nexus_snapshot(symbol=symbol))
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/sync/deep")
    def deep_sync_endpoint(symbol: str = "BTC") -> JSONResponse:
        """Deep individual-feature correlation matrix, redundancy dampener, divergences & attribution."""
        from .. import deep_sync as _ds
        try:
            engine = get_engine()
            bk = getattr(engine.feed, "book", None)
            return JSONResponse(_ds.compute_deep_sync(symbol=symbol, engine=engine, book_obj=bk))
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/meta/config")
    def meta_config_endpoint(equity: float = 10.0) -> JSONResponse:
        """Single source of truth for TIMEFRAMES, SYMBOLS, PAXG policy, VenueProfiles, and floors."""
        from ..config_schema import build_runtime_config
        try:
            return JSONResponse(build_runtime_config(equity_usdt=max(1.0, float(equity))))
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/intraday/state")
    def intraday_state_endpoint(tf: str = "tf5") -> JSONResponse:
        """Live 2-4 trades/day intraday engine powered by 6Y proven positive-expectancy components."""
        from .. import intraday_engine as _ie
        try:
            return JSONResponse(_ie.compute_intraday_rankings(tf=tf))
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/khot/state")
    def khot_state_endpoint(symbol: str = "BTC") -> JSONResponse:
        """Live KH-OT-TE unified dynamical-systems operator (Koopman, W_1 shift, Hamiltonian, TE)."""
        from .. import khot_operator as _ko
        try:
            return JSONResponse(_ko.khot_snapshot(symbol=symbol))
        except (OSError, ValueError, RuntimeError) as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/emotion-hedge/state")
    def emotion_hedge_state_endpoint(symbol: str = "BTC") -> JSONResponse:
        """Verified opt-in emotion + hedge edge signals."""
        from .. import emotion_hedge_edge as _eh
        try:
            return JSONResponse(_eh.compute_emotion_hedge_edge(symbol=symbol))
        except (OSError, ValueError, RuntimeError) as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/macro/status")
    def macro_status_endpoint() -> JSONResponse:
        """Real-world macro & crypto-liquidity snapshot from data/market_store/macro.db."""
        from .. import macro_data as _md
        try:
            return JSONResponse(_md.latest_macro_context())
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.post("/api/macro/refresh")
    def macro_refresh_endpoint() -> JSONResponse:
        """Refresh DefiLlama, FRED (lagged), Alternative.me, and CoinGecko global into macro.db."""
        from .. import macro_data as _md
        try:
            res = _md.refresh_macro_db()
            return JSONResponse({**res, "context": _md.latest_macro_context()})
        except _QUANT_ERRS as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/frontier/state")
    def frontier_state_endpoint(symbol: str = "BTC") -> JSONResponse:
        """Live Phase 9 non-physics 4-family orthogonal confluence (excludes PAXG)."""
        from .. import frontier_live as _fl
        try:
            return JSONResponse(_fl.frontier_live_state(symbol=symbol))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    @router.get("/api/paxg/gold-state")
    def paxg_gold_state_endpoint() -> JSONResponse:
        """Dedicated PAXG gold-only spot alpha (macro + technical; never used for crypto perps)."""
        from .. import frontier_live as _fl
        try:
            return JSONResponse(_fl.paxg_gold_live_state())
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": repr(exc)}, status_code=500)

    return router
