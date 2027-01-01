"""Forex Factory USD Macro Economic Calendar adapter.

Fetches `https://nfs.faireconomy.media/ff_calendar_thisweek.json` strictly at
>= 45 min intervals with a 24h disk cache (`data/ff_calendar_cache.json`) and
guards cleanly against non-JSON HTML "Request Denied" rate-limit pages.
Never fabricates calendar events when offline or rate-limited.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import datetime as dt
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "data" / "ff_calendar_cache.json"
FF_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
MIN_REFRESH_S = 60 * 60       # >= 60 min refresh (FF updates hourly & shares IP limit)
MAX_CACHE_AGE_S = 24 * 3600   # 24h disk cache fallback
PRE_EVENT_CAUTION_MIN = 90    # flag caution inside 90m of High-impact USD event

_KEY_MACRO_RE = re.compile(
    r"\b(cpi|fomc|non-?farm|nfp|ppi|federal funds|fed rate|fed chair|powell|gdp|jobless|unemployment|pce|retail sales)\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*([KMB%]?)", re.IGNORECASE)
_LOCK = threading.RLock()


def _parse_num(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "")
    if not s:
        return None
    m = _NUM_RE.search(s)
    if not m:
        return None
    val = float(m.group(1))
    suf = m.group(2).upper()
    if suf == "K":
        val *= 1e3
    elif suf == "M":
        val *= 1e6
    elif suf == "B":
        val *= 1e9
    return val


def _forecast_vs_previous(forecast: Any, previous: Any) -> float | None:
    """Relative shift of consensus forecast vs prior reading (no 'actual' in FF weekly JSON)."""
    f = _parse_num(forecast)
    p = _parse_num(previous)
    if f is None or p is None:
        return None
    return round(f - p, 4)


def _load_cache() -> dict[str, Any] | None:
    if not CACHE_PATH.exists():
        return None
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("raw_events"), list):
            return data
    except Exception as _sexc:  # noqa: BLE001
        _silence_rec("news_macro:71", _sexc)
    return None


def _save_cache(payload: dict[str, Any]) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, CACHE_PATH)
    except Exception as _sexc:  # noqa: BLE001
        _silence_rec("news_macro:82", _sexc)


def fetch_macro_calendar(*, force: bool = False, timeout_s: float = 8.0) -> dict[str, Any]:
    """Fetch & normalize USD High/Medium macro events with hourly rate limit & HTML guards."""
    now = time.time()
    with _LOCK:
        cached = _load_cache()
        cache_age = (now - float(cached.get("fetched_at", 0.0))) if cached else float("inf")
        raw_events: list[dict[str, Any]] = []
        source_status = "cache"
        error = ""

        need_fetch = force or cached is None or cache_age >= MIN_REFRESH_S
        if need_fetch:
            try:
                req = urllib.request.Request(FF_URL, headers={"User-Agent": "P11-MacroCalendar/1.0"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = resp.read().decode("utf-8", errors="replace").strip()
                if not body.startswith("[") or "request denied" in body[:200].lower():
                    raise ValueError("non-JSON / rate-limit HTML response from Forex Factory")
                parsed = json.loads(body)
                if not isinstance(parsed, list):
                    raise ValueError("unexpected Forex Factory JSON root")
                raw_events = parsed
                source_status = "live"
                _save_cache({"fetched_at": now, "raw_events": raw_events})
                cache_age = 0.0
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                if cached and cache_age <= MAX_CACHE_AGE_S:
                    raw_events = cached["raw_events"]
                    source_status = "cache_fallback"
                else:
                    raw_events = []
                    source_status = "unavailable"
        else:
            raw_events = cached["raw_events"] if cached else []

        events: list[dict[str, Any]] = []
        now_dt = dt.datetime.fromtimestamp(now, tz=dt.timezone.utc)
        next_high_min: float | None = None
        next_high_title: str | None = None
        for ev in raw_events:
            if not isinstance(ev, dict):
                continue
            country = str(ev.get("country") or "").upper()
            impact = str(ev.get("impact") or "").title()
            title = str(ev.get("title") or "").strip()
            if country != "USD" or impact not in ("High", "Medium"):
                continue
            date_s = str(ev.get("date") or "")
            try:
                ev_dt = dt.datetime.fromisoformat(date_s).astimezone(dt.timezone.utc)
                mins_until = round((ev_dt - now_dt).total_seconds() / 60.0, 1)
                ev_utc = ev_dt.strftime("%Y-%m-%d %H:%M UTC")
            except ValueError:
                mins_until = None
                ev_utc = date_s
            is_key = bool(_KEY_MACRO_RE.search(title))
            fvp = _forecast_vs_previous(ev.get("forecast"), ev.get("previous"))
            if impact == "High" and mins_until is not None and mins_until >= -15:
                if next_high_min is None or mins_until < next_high_min:
                    next_high_min = mins_until
                    next_high_title = title
            events.append({
                "title": title,
                "country": country,
                "impact": impact,
                "key_macro": is_key,
                "date_utc": ev_utc,
                "minutes_until": mins_until,
                "forecast": ev.get("forecast") or "",
                "previous": ev.get("previous") or "",
                "forecast_vs_previous": fvp,
                "tier": 1,
                "tier_label": "GOLD",
                "category": "macro",
            })

        events.sort(key=lambda e: (e["minutes_until"] is None, e["minutes_until"] if e["minutes_until"] is not None else 1e9))
        caution = next_high_min is not None and -15 <= next_high_min <= PRE_EVENT_CAUTION_MIN
        return {
            "ok": bool(events or source_status in ("live", "cache")),
            "source": "Forex Factory",
            "status": source_status,
            "cache_age_s": round(cache_age, 1) if cache_age != float("inf") else None,
            "refresh_interval_min": MIN_REFRESH_S // 60,
            "error": error or None,
            "pre_event_caution": caution,
            "next_high_event": next_high_title,
            "next_high_minutes": next_high_min,
            "count": len(events),
            "events": events,
        }
