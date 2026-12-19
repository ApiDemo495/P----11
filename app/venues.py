"""Public market-data venue table + per-venue HTTP status probe.

Every venue here is a PUBLIC, keyless REST endpoint. The probe records the
exact HTTP status (or the transport error) per venue so /api/health and the
UI can show why a rung was skipped, instead of a silent fallback.

Relay / proxy (opt-in, user-owned only):
  * ``HTTPS_PROXY`` / ``HTTP_PROXY`` are honoured by httpx (trust_env).
  * ``P11_MARKET_PROXY_URL`` — a relay the user operates (e.g. their own
    Cloudflare Worker). When set, every probe is sent to
    ``{P11_MARKET_PROXY_URL}?u=<url-encoded target>``. The relay must
    forward GET requests and return the upstream body unchanged. No
    third-party public proxy is ever used.
"""
from __future__ import annotations

import os
import time
import urllib.parse
from typing import Any

import httpx

CONNECT_TIMEOUT_S = 3.5

# name -> (label shown in UI, probe URL). Probe URLs are tiny "server time"
# or ping endpoints; no key, no order placement.
VENUES: dict[str, tuple[str, str]] = {
    "binance-vision": ("binance-vision",
                       "https://data-api.binance.vision/api/v3/ping"),
    "binance": ("binance", "https://api.binance.com/api/v3/ping"),
    "binance-futures": ("binance-futures", "https://fapi.binance.com/fapi/v1/ping"),
    "kraken": ("kraken", "https://api.kraken.com/0/public/Time"),
    "coinbase": ("coinbase", "https://api.exchange.coinbase.com/time"),
    "okx": ("okx", "https://www.okx.com/api/v5/public/time"),
    "bybit": ("bybit", "https://api.bybit.com/v5/market/time"),
    "kucoin": ("kucoin", "https://api.kucoin.com/api/v1/timestamp"),
    "coingecko": ("coingecko", "https://api.coingecko.com/api/v3/ping"),
}

_CACHE: dict[str, Any] = {"at": 0.0, "rows": {}}
CACHE_TTL_S = 60.0


def relay_url(url: str) -> str:
    """Route ``url`` through the user's own relay when one is configured."""
    base = (os.environ.get("P11_MARKET_PROXY_URL") or "").strip()
    if not base:
        return url
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}u={urllib.parse.quote(url, safe='')}"


def _proxy_mode() -> str:
    if (os.environ.get("P11_MARKET_PROXY_URL") or "").strip():
        return "relay"
    if os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY"):
        return "proxy-env"
    return "direct"


def probe_one(name: str, url: str, *, timeout: float = CONNECT_TIMEOUT_S) -> dict:
    """One venue: exact status code, latency, and the transport error if any."""
    label, _ = VENUES.get(name, (name, url))
    target = relay_url(url)
    t0 = time.monotonic()
    row: dict[str, Any] = {"venue": name, "label": label, "url": url,
                           "via": _proxy_mode()}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as c:
            r = c.get(target)
        row["http_status"] = r.status_code
        row["ok"] = 200 <= r.status_code < 300
        row["error"] = None if row["ok"] else f"HTTP {r.status_code}"
    except httpx.TimeoutException:
        row.update(http_status="timeout", ok=False, error="timeout")
    except httpx.HTTPError as exc:  # connect refused / DNS / TLS
        code = "000"
        row.update(http_status=code, ok=False,
                   error=f"{type(exc).__name__}")
    row["ms"] = round((time.monotonic() - t0) * 1000.0, 1)
    return row


def probe_all(*, force: bool = False) -> dict:
    """Probe every venue; cached for CACHE_TTL_S so /api/health stays cheap."""
    now = time.monotonic()
    if not force and _CACHE["rows"] and now - _CACHE["at"] < CACHE_TTL_S:
        return {"rows": _CACHE["rows"], "age_s": round(now - _CACHE["at"], 1)}
    rows = {name: probe_one(name, url) for name, (_, url) in VENUES.items()}
    _CACHE.update(at=now, rows=rows)
    return {"rows": rows, "age_s": 0.0}


def best_live(rows: dict) -> str | None:
    """First reachable venue in ladder order (used for the live badge)."""
    for name in VENUES:
        if rows.get(name, {}).get("ok"):
            return name
    return None


_REFRESHING = {"on": False}


def snapshot() -> dict:
    """Non-blocking view for /api/health: the cached probe rows, plus a
    background refresh when the cache is stale. Never waits on the network."""
    import threading

    now = time.monotonic()
    stale = (not _CACHE["rows"]) or now - _CACHE["at"] >= CACHE_TTL_S
    if stale and not _REFRESHING["on"]:
        _REFRESHING["on"] = True

        def _run() -> None:
            try:
                probe_all(force=True)
            finally:
                _REFRESHING["on"] = False

        threading.Thread(target=_run, name="venue-probe", daemon=True).start()
    rows = _CACHE["rows"]
    return {
        "rows": rows,
        "refreshing": _REFRESHING["on"],
        "age_s": round(now - _CACHE["at"], 1) if rows else None,
        "best_live": best_live(rows) if rows else None,
        "relay": bool((os.environ.get("P11_MARKET_PROXY_URL") or "").strip()),
    }
