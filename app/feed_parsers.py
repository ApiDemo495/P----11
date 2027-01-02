"""Multi-venue REST kline/ticker parsers and secondary-source basis (extracted from app/feed.py)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .silence import record as _silence_rec

KRAKEN_PAIR: dict[str, str] = {
    "BTCUSDT": "XBTUSD", "ETHUSDT": "ETHUSD",
    "SOLUSDT": "SOLUSD", "PAXGUSDT": "PAXGUSD"}

# ═══════════════════ Part 2: independent second-exchange basis ═══════
# The Price Action panel's SOURCE Δ must be a REAL cross-exchange
# delta (primary Binance OHLCV vs an independent venue's public
# klines) — never a same-origin self-compare that always prints 0.
# Every path FAILS OPEN: an unreachable venue returns None and the
# caller reports "SINGLE-SOURCE (OFFLINE)".

SECONDARY_TIMEOUT_S = 1.5     # fail-open fast; the panel never waits
SECONDARY_TTL_S = 90.0        # per-symbol cross-quote cache
_SECONDARY_CACHE: dict[str, dict] = {}

# venue label -> (template URL, row parser). Parsers take the decoded
# JSON payload and return the newest close (float) or None.
_SECONDARY_VENUES: tuple[tuple[str, str, object], ...] = (
    ("bybit",
     "https://api.bybit.com/v5/market/kline?category=linear"
     "&symbol={sym}USDT&interval=1&limit=60",
     lambda d: float(d["result"]["list"][0][4])
     if d.get("result", {}).get("list") else None),
    ("okx",
     "https://www.okx.com/api/v5/market/candles?instId={sym}-USDT"
     "&bar=1m&limit=60",
     lambda d: float(d["data"][0][4]) if d.get("data") else None),
    ("coinbase",
     "https://api.exchange.coinbase.com/products/{sym}-USD"
     "/candles?granularity=60",
     lambda d: max((float(r[4]) for r in d if isinstance(r, list)
                    and len(r) >= 5 and float(r[4]) > 0),
                   default=None) if isinstance(d, list) else None),
)


def _default_opener(url: str, timeout: float):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "p11/1.0"})
    return urllib.request.urlopen(req, timeout=timeout)


def secondary_klines(symbol: str, *, opener=None, ttl: float = SECONDARY_TTL_S,
                     venues=None) -> dict | None:
    """Newest klines from an INDEPENDENT venue (Bybit → OKX → Coinbase).

    Returns ``{"venue", "close", "rows", "fetched_at"}`` or None when
    every venue is unreachable (sandbox allowlist / offline replay).
    ``opener(url, timeout) -> response-with-.read()`` is injectable so
    tests never touch the network.
    """
    sym = str(symbol or "").upper()
    if not sym:
        return None
    now = time.time()
    hit = _SECONDARY_CACHE.get(sym)
    if hit and now - float(hit.get("fetched_at") or 0) < ttl:
        return hit
    opener = opener or _default_opener
    for venue, tmpl, parse in (venues or _SECONDARY_VENUES):
        try:
            url = tmpl.format(sym=sym)
            resp = opener(url, SECONDARY_TIMEOUT_S)
            raw = resp.read() if hasattr(resp, "read") else resp
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8", "replace")
            data = json.loads(raw)
            close = float(parse(data) or 0.0)
            if close <= 0:
                continue
            out = {"venue": venue, "close": close, "ok": True,
                   "fetched_at": now}
            _SECONDARY_CACHE[sym] = out
            return out
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as _exc:
            _silence_rec(f"feed_parsers:secondary:{venue}", _exc)
            continue
    _SECONDARY_CACHE.pop(sym, None)
    return None


def secondary_basis(symbol: str, *, opener=None,
                    ttl: float = SECONDARY_TTL_S) -> dict | None:
    """Cross-exchange price basis for SOURCE Δ (Part 2 mandate)."""
    return secondary_klines(symbol, opener=opener, ttl=ttl)


# ═══════ Phase-1 fallback venues (2026-12-19) ═══════════════════════════
# Public REST adapters for the non-Binance ladder rungs. Parsers are
# pure (documented payload shapes, no I/O) so tests can pin them without
# a network; URLs build each venue's documented public endpoints.

def _okx_symbol(ex: str) -> str:          # BTCUSDT -> BTC-USDT
    return f"{ex[:-4]}-{ex[-4:]}" if len(ex) > 4 else ex


def _coinbase_symbol(ex: str) -> str:     # BTCUSDT -> BTC-USD
    return f"{ex[:-4]}-USD" if len(ex) > 4 else ex


def _iso_utc(ms: int) -> str:             # epoch ms -> ISO8601 UTC
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000.0))


def parse_bybit_klines(doc) -> list[tuple]:
    """Bybit v5 kline rows: newest-first [ts_ms, o, h, l, c, vol, turnover]."""
    out: list[tuple] = []
    for row in ((doc or {}).get("result") or {}).get("list") or []:
        try:
            stamp = int(row[0]) // 60000 * 60
            o, h, l, c, v = (float(row[1]), float(row[2]), float(row[3]),
                             float(row[4]), float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, o, h, l, c, v))
    return out


def parse_okx_klines(doc) -> list[tuple]:
    """OKX candles: newest-first [ts_ms, o, h, l, c, vol, ...]."""
    out: list[tuple] = []
    for row in (doc or {}).get("data") or []:
        try:
            stamp = int(row[0]) // 60000 * 60
            o, h, l, c, v = (float(row[1]), float(row[2]), float(row[3]),
                             float(row[4]), float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, o, h, l, c, v))
    return out


def parse_coinbase_klines(doc) -> list[tuple]:
    """Exchange candles: [time_s, low, high, open, close, volume]."""
    out: list[tuple] = []
    for row in doc if isinstance(doc, list) else []:
        try:
            stamp = int(row[0]) // 60 * 60
            low, high, op, close, vol = (float(row[1]), float(row[2]),
                                         float(row[3]), float(row[4]),
                                         float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_bybit_ticker(doc) -> dict:
    rows = ((doc or {}).get("result") or {}).get("list") or []
    row = rows[0] if rows else {}
    try:
        last = float(row.get("lastPrice") or 0)
    except (TypeError, ValueError):
        last = 0.0
    try:
        op = float(row.get("openPrice24h") or 0)
    except (TypeError, ValueError):
        op = 0.0
    if op <= 0 and last > 0:               # derive from the percent field
        try:
            op = last / (1.0 + float(row.get("price24hPcnt") or 0.0))
        except (TypeError, ValueError, ZeroDivisionError):
            op = 0.0
    return {"last": last, "open": op}


def parse_okx_ticker(doc) -> dict:
    rows = (doc or {}).get("data") or []
    row = rows[0] if rows else {}
    try:
        last = float(row.get("last") or 0)
    except (TypeError, ValueError):
        last = 0.0
    try:
        op = float(row.get("open24h") or 0)
    except (TypeError, ValueError):
        op = 0.0
    return {"last": last, "open": op}


def parse_coinbase_stats(doc) -> dict:
    doc = doc or {}
    try:
        last = float(doc.get("last") or 0)
    except (TypeError, ValueError):
        last = 0.0
    try:
        op = float(doc.get("open") or 0)
    except (TypeError, ValueError):
        op = 0.0
    return {"last": last, "open": op}


def parse_kraken_klines(doc) -> list[tuple]:
    """Kraken /0/public/OHLC: ``[time_s, o, h, l, c, vwap, vol, count]``.

    Verified against docs.kraken.com: strings for prices, time in seconds,
    ascending. The LAST entry is always the still-forming candle, so it is
    dropped — only completed minutes are emitted.
    """
    if not isinstance(doc, dict) or doc.get("error"):
        return []
    res = doc.get("result") or {}
    rows = next((v for k, v in res.items()
                 if k != "last" and isinstance(v, list)), [])
    out: list[tuple] = []
    for row in rows[:-1]:
        try:
            stamp = int(float(row[0])) // 60 * 60
            op, high, low, close, vol = (float(row[1]), float(row[2]),
                                         float(row[3]), float(row[4]),
                                         float(row[6]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_coinbase_adv_klines(doc) -> list[tuple]:
    """Coinbase Advanced Trade public candles (api.coinbase.com/api/v3/brokerage
    /market/products/{id}/candles): ``{"candles":[{"start","low","high","open",
    "close","volume"}]}``. Fields are read BY NAME (the API returns objects, not
    positional arrays); strings; ``start`` in seconds; newest first (re-sorted by
    the caller). At most 350 buckets per call."""
    rows = (doc or {}).get("candles") if isinstance(doc, dict) else None
    out: list[tuple] = []
    for row in rows if isinstance(rows, list) else []:
        try:
            stamp = int(float(row["start"])) // 60 * 60
            low, high = float(row["low"]), float(row["high"])
            op, close = float(row["open"]), float(row["close"])
            vol = float(row["volume"])
        except (KeyError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_kucoin_klines(doc) -> list[tuple]:
    """KuCoin /api/v1/market/candles: ``[time_s, open, CLOSE, high, low,
    volume, turnover]`` — close precedes high/low (docs.kucoin.com), strings,
    time in seconds, newest first. Re-sorted by the caller."""
    if not isinstance(doc, dict) or doc.get("code") != "200000":
        return []
    out: list[tuple] = []
    for row in doc.get("data") or []:
        try:
            stamp = int(float(row[0])) // 60 * 60
            op, close, high, low, vol = (float(row[1]), float(row[2]),
                                         float(row[3]), float(row[4]),
                                         float(row[5]))
        except (IndexError, TypeError, ValueError):
            continue
        out.append((stamp, op, high, low, close, vol))
    return out


def parse_kraken_ticker(doc) -> dict:
    """Kraken /0/public/Ticker: ``c[0]`` is the last trade. Kraken's ``o``
    is the UTC-day open, not a 24h open, so ``open`` stays 0 (absent)."""
    res = (doc or {}).get("result") or {}
    row = next(iter(res.values()), {}) if isinstance(res, dict) else {}
    try:
        last = float((row.get("c") or [0])[0])
    except (TypeError, ValueError, IndexError):
        last = 0.0
    return {"last": last, "open": 0.0}


def parse_kucoin_stats(doc) -> dict:
    """KuCoin /api/v1/market/stats: ``last`` and ``changePrice`` (24h change
    amount). 24h open is derived as last − changePrice."""
    data = (doc or {}).get("data") or {}
    try:
        last = float(data.get("last") or 0)
        chg = float(data.get("changePrice") or 0)
    except (TypeError, ValueError):
        return {"last": 0.0, "open": 0.0}
    return {"last": last, "open": (last - chg) if last > 0 else 0.0}


_ARCHIVE_DIR = Path(__file__).resolve().parent.parent / "backtest" / "cache"
_ARCHIVE_CACHE: dict[str, tuple | None] = {}


def _archive_anchor(sym: str) -> tuple[float, str] | None:
    """Last 1h close of the hydrated archive, as (price, 'YYYY-MM-DD HH:MM').

    Source: the git-ignored ``backtest/cache/{SYM}_1h.csv`` written by the
    hydrate step from data.binance.vision. It is stale by design and is only
    ever used to seed the SIM band — always labelled ARCHIVE-ANCHORED SIM.
    """
    if sym in _ARCHIVE_CACHE:
        return _ARCHIVE_CACHE[sym]
    out = None
    try:
        last = ""
        with open(_ARCHIVE_DIR / f"{sym}_1h.csv", encoding="utf-8") as fh:
            for line in fh:
                if line[:1].isdigit():
                    last = line
        parts = last.strip().split(",")
        close = float(parts[4])
        if close > 0 and math.isfinite(close):
            ts = time.strftime("%Y-%m-%d %H:%M",
                               time.gmtime(int(float(parts[0]))))
            out = (close, ts)
    except (OSError, IndexError, ValueError):
        out = None
    _ARCHIVE_CACHE[sym] = out
    return out


def _venue_symbol(provider: str, ex: str) -> str | None:
    """Binance-style symbol -> the venue's own symbol, or None if unlisted."""
    if provider == "kraken":
        return KRAKEN_PAIR.get(ex)
    if provider == "kucoin":
        return f"{ex[:-4]}-USDT" if len(ex) > 4 else None
    if provider == "coinbase-adv":
        return _coinbase_symbol(ex)
    return ex


# provider -> (url template, parser, window minutes per single request)
_PROVIDER_KLINE: dict[str, tuple] = {
    "coinbase-adv": (("https://api.coinbase.com/api/v3/brokerage/market/products/"
                      "{ex}/candles?granularity=ONE_MINUTE&start={w0s}&end={w1s}"),
                     parse_coinbase_adv_klines, 350),
    "kraken": ("https://api.kraken.com/0/public/OHLC?pair={ex}&interval=1",
               parse_kraken_klines, 720),
    "kucoin": (("https://api.kucoin.com/api/v1/market/candles?type=1min"
                "&symbol={ex}&startAt={w0s}&endAt={w1s}"),
               parse_kucoin_klines, 1500),
    "bybit": (("https://api.bybit.com/v5/market/kline?category=linear"
               "&symbol={ex}&interval=1&limit=1000&end={w1}"),
              parse_bybit_klines, 1000),
    "okx": (("https://www.okx.com/api/v5/market/candles?instId={ex}"
             "&bar=1m&limit=300&after={w1}"),
            parse_okx_klines, 300),
    "coinbase": (("https://api.exchange.coinbase.com/products/{ex}/candles"
                  "?granularity=60&start={w0iso}&end={w1iso}"),
                 parse_coinbase_klines, 300),
}

_PROVIDER_TICKER = {"bybit": parse_bybit_ticker,
                    "okx": parse_okx_ticker,
                    "coinbase": parse_coinbase_stats,
                    "coinbase-adv": parse_coinbase_stats,
                    "kraken": parse_kraken_ticker,
                    "kucoin": parse_kucoin_stats}


def _provider_kline_url(provider: str, path_fmt: str, ex: str,
                        w0_ms: int, w1_ms: int) -> str:
    venue_ex = _venue_symbol(provider, ex) or ex
    if provider == "okx":
        venue_ex = _okx_symbol(ex)
    elif provider in ("coinbase", "coinbase-adv"):
        venue_ex = _coinbase_symbol(ex)
    return path_fmt.format(ex=venue_ex, w0=w0_ms, w1=w1_ms,
                           w0s=w0_ms // 1000, w1s=w1_ms // 1000,
                           w0iso=_iso_utc(w0_ms), w1iso=_iso_utc(w1_ms))


def _provider_ticker_url(provider: str, ex: str) -> str:
    if provider == "bybit":
        return ("https://api.bybit.com/v5/market/tickers"
                f"?category=linear&symbol={ex}")
    if provider == "okx":
        return f"https://www.okx.com/api/v5/market/ticker?instId={_okx_symbol(ex)}"
    if provider == "kraken":
        return f"https://api.kraken.com/0/public/Ticker?pair={_venue_symbol(provider, ex)}"
    if provider == "kucoin":
        return ("https://api.kucoin.com/api/v1/market/stats?symbol="
                f"{_venue_symbol(provider, ex)}")
    return (f"https://api.exchange.coinbase.com/products/"
            f"{_coinbase_symbol(ex)}/stats")
