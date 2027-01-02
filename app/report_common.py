"""Shared pure helpers for report_export, report_audit, and report_format."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .config import SYMBOL_ORDER as _SYMBOLS
from .config import TF_ORDER as _TFS

__all__ = [
    "_SECRET_PATTERNS",
    "_SYMBOLS",
    "_TFS",
    "_num",
    "count_secrets",
    "finite",
    "scrub_obj",
    "scrub_text",
]

# --------------------------------------------------------------------------
# secret scrubbing (mandatory; audit A12 counts pre-scrub hits)
# --------------------------------------------------------------------------
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("gemini-key-assignment", re.compile(r"GEMINI_API_KEY\s*[:=]\s*\S+")),
    ("groq-key-assignment", re.compile(r"GROQ_API_KEY\s*[:=]\s*\S+")),
    ("openrouter-key-assignment",
     re.compile(r"OPENROUTER_API_KEY\s*[:=]\s*\S+")),
    ("newsapi-key-assignment", re.compile(r"NEWSAPI_KEY\s*[:=]\s*\S+")),
    ("binance-key-assignment", re.compile(r"BINANCE_API_KEY\s*[:=]\s*\S+")),
    ("binance-secret-assignment",
     re.compile(r"BINANCE_API_SECRET\s*[:=]\s*\S+")),
    ("google-ai-key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("groq-key", re.compile(r"gsk_[0-9A-Za-z_-]{20,}")),
    ("openai-style-key", re.compile(r"sk-[0-9A-Za-z_-]{20,}")),
    ("bearer-token", re.compile(r"Bearer\s+\S+")),
]


def count_secrets(obj: Any) -> dict[str, int]:
    """Pattern-class hit counts in a JSON rendering of ``obj``.

    Returns class names and counts only — never matched text — so the
    audit can report "3 google-ai-key leaks" without printing a key.
    """
    try:
        text = obj if isinstance(obj, str) else json.dumps(
            obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError, OverflowError):
        text = str(obj)
    return {name: len(pat.findall(text))
            for name, pat in _SECRET_PATTERNS if pat.search(text)}


def scrub_text(text: str) -> str:
    out = text
    for _name, pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def scrub_obj(obj: Any) -> Any:
    """Deep-scrub every string key/value in a report dict."""
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, dict):
        return {scrub_text(str(k)): scrub_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_obj(v) for v in obj]
    return obj


def finite(obj: Any) -> Any:
    """NaN/±inf → None recursively (JSON has no such literals)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [finite(v) for v in obj]
    return obj



def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None
