"""Pluggable Multi-Venue Crypto Derivatives & Macro Hedge Adapter.

Explicitly skips `capitaltraders.com` (no verified public crypto/hedge API).
Combines verified keyless public sources:
  - Binance USD-M derivatives (from local `lake.db`: funding, OI, L/S ratio)
  - Deribit public DVOL (BTC & ETH implied volatility index)
  - Bybit v5 public linear tickers (funding, OI, mark/index basis)
  - OKX v5 public SWAP open interest
  - DefiLlama public stablecoin market-cap supply (crypto dry powder)
  - Optional CoinGlass API key (configured via Settings / `COINGLASS_API_KEY`)
"""
from __future__ import annotations
from .silence import record as _silence_rec

import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from . import data_lake

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "data" / "hedge_sources.json"
CACHE_TTL_S = 180.0
_LOCK = threading.RLock()
_CACHE: dict[str, Any] = {"ts": 0.0, "payload": None}


def _load_cfg() -> dict[str, Any]:
    if CFG_PATH.exists():
        try:
            d = json.loads(CFG_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception as _sexc:  # noqa: BLE001
            _silence_rec("hedge_sources:37", _sexc)
    return {}


def save_cfg(updates: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        cur = _load_cfg()
        if "coinglass_api_key" in updates:
            val = str(updates["coinglass_api_key"] or "").strip()
            # Keep existing key if caller round-trips masked bullets
            if val and not set(val) <= {"•", "·", "*"}:
                cur["coinglass_api_key"] = val
            elif val == "":
                cur.pop("coinglass_api_key", None)
        if "enable_coinglass" in updates:
            cur["enable_coinglass"] = bool(updates["enable_coinglass"])
        CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CFG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        os.replace(tmp, CFG_PATH)
        _CACHE["ts"] = 0.0
        return public_cfg()


def public_cfg() -> dict[str, Any]:
    cfg = _load_cfg()
    has_key = bool(cfg.get("coinglass_api_key") or os.environ.get("COINGLASS_API_KEY"))
    return {
        "coinglass_configured": has_key,
        "enable_coinglass": bool(cfg.get("enable_coinglass", has_key)),
        "skipped_sources": ["capitaltraders.com (no verified public API)"],
    }


def _get_json(url: str, timeout_s: float = 6.0, headers: dict[str, str] | None = None) -> Any:
    hdrs = {"User-Agent": "P11-HedgeSources/1.0"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_hedge_sources(symbol: str = "BTC", *, force: bool = False) -> dict[str, Any]:
    """Return live multi-venue hedge/derivatives snapshot with per-source status."""
    sym = symbol.upper().replace("USDT", "")
    now = time.time()
    with _LOCK:
        if not force and _CACHE["payload"] is not None and (now - _CACHE["ts"]) < CACHE_TTL_S and _CACHE["payload"].get("symbol") == sym:
            return _CACHE["payload"]

        sources: dict[str, Any] = {}
        # 1) Binance local lake.db derivatives (funding, OI, L/S ratio)
        bn = data_lake.latest_futures_snapshot(f"{sym}USDT") if sym != "PAXG" else None
        sources["binance_lake"] = {
            "ok": bn is not None,
            "kind": "derivatives_perp",
            "lag": "live/cached",
            "data": bn,
        }

        # 2) Alternative.me Crypto Fear & Greed Index — DISPLAY-ONLY (0.0 directional vote weight)
        try:
            fj = _get_json("https://api.alternative.me/fng/?limit=2")
            frows = fj.get("data") or []
            cur_fng = int(frows[0]["value"]) if frows else None
            prev_fng = int(frows[1]["value"]) if len(frows) > 1 else cur_fng
            sources["fear_greed_index"] = {
                "ok": cur_fng is not None,
                "kind": "macro_sentiment",
                "lag": "live",
                "display_only": True,
                "vote_weight": 0.0,
                "value": cur_fng,
                "label": frows[0].get("value_classification") if frows else None,
                "delta_1d": (cur_fng - prev_fng) if (cur_fng is not None and prev_fng is not None) else None,
            }
        except Exception as exc:  # noqa: BLE001
            sources["fear_greed_index"] = {"ok": False, "display_only": True, "vote_weight": 0.0, "error": f"{type(exc).__name__}: {exc}"}

        # 2b) Deribit public historical volatility (DVOL endpoint disabled: error 13025)
        if sym in ("BTC", "ETH"):
            try:
                dj = _get_json(f"https://www.deribit.com/api/v2/public/get_historical_volatility?currency={sym}")
                rows = dj.get("result") or []
                latest_hv = float(rows[-1][1]) if rows else None
                prev_hv = float(rows[-24][1]) if len(rows) > 24 else latest_hv
                sources["deribit_hv"] = {
                    "ok": latest_hv is not None,
                    "kind": "options_realized_vol",
                    "lag": "live",
                    "hv_ann_pct": round(latest_hv, 2) if latest_hv is not None else None,
                    "hv_24h_delta": round(latest_hv - prev_hv, 2) if (latest_hv is not None and prev_hv is not None) else None,
                    "note": "DVOL unavailable (Deribit code 13025); using public/get_historical_volatility",
                }
            except Exception as exc:  # noqa: BLE001
                sources["deribit_hv"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # 3) Bybit v5 linear perp ticker (funding, OI, mark/index basis)
        if sym != "PAXG":
            try:
                bj = _get_json(f"https://api.bybit.com/v5/market/tickers?category=linear&symbol={sym}USDT")
                row = ((bj.get("result") or {}).get("list") or [{}])[0]
                mark = float(row["markPrice"]) if row.get("markPrice") else None
                idx = float(row["indexPrice"]) if row.get("indexPrice") else None
                basis_bp = round((mark - idx) / idx * 10_000.0, 2) if (mark and idx) else None
                sources["bybit_perp"] = {
                    "ok": bool(row),
                    "kind": "derivatives_perp",
                    "lag": "live",
                    "funding_rate": float(row["fundingRate"]) if row.get("fundingRate") not in (None, "") else None,
                    "oi_usd": float(row["openInterestValue"]) if row.get("openInterestValue") not in (None, "") else None,
                    "basis_bp": basis_bp,
                }
            except Exception as exc:  # noqa: BLE001
                sources["bybit_perp"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # 4) OKX v5 SWAP open interest
        if sym != "PAXG":
            try:
                oj = _get_json(f"https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId={sym}-USDT-SWAP")
                row = (oj.get("data") or [{}])[0]
                sources["okx_perp"] = {
                    "ok": bool(row),
                    "kind": "derivatives_perp",
                    "lag": "live",
                    "oi_ccy": float(row["oiCcy"]) if row.get("oiCcy") not in (None, "") else None,
                    "oi_usd": float(row["oiUsd"]) if row.get("oiUsd") not in (None, "") else None,
                }
            except Exception as exc:  # noqa: BLE001
                sources["okx_perp"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # 5) DefiLlama stablecoins supply (macro crypto dry powder)
        try:
            sj = _get_json("https://stablecoins.llama.fi/stablecoins?includePrices=false", timeout_s=8.0)
            pegged = sj.get("peggedAssets") or []
            total_b = 0.0
            for a in pegged:
                cur = ((a.get("circulating") or {}).get("peggedUSD")) or 0.0
                total_b += float(cur) / 1e9
            sources["defillama_stablecoins"] = {
                "ok": total_b > 0,
                "kind": "macro_liquidity",
                "lag": "live",
                "total_supply_usd_b": round(total_b, 2),
                "assets_counted": len(pegged),
            }
        except Exception as exc:  # noqa: BLE001
            sources["defillama_stablecoins"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # 6) Optional CoinGlass API key (never fails when absent)
        cfg = _load_cfg()
        cg_key = str(cfg.get("coinglass_api_key") or os.environ.get("COINGLASS_API_KEY") or "").strip()
        sources["coinglass_optional"] = {
            "ok": False,
            "configured": bool(cg_key),
            "status": "key_configured_ready" if cg_key else "optional_key_not_configured",
        }

        payload = {
            "ok": True,
            "symbol": sym,
            "generated_ts": now,
            "config": public_cfg(),
            "sources": sources,
            "live_count": sum(1 for v in sources.values() if v.get("ok")),
        }
        _CACHE["ts"] = now
        _CACHE["payload"] = payload
        return payload
