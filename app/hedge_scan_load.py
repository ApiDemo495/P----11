"""Read the measured hedge artifact (``backtest/results/hedge_scan.json``).

The three measured hedge legs (Kyle λ, Amihud, VPIN) were scanned on 8
months of real tape: **their sign accuracy is 49.2-49.8 %** — they carry
no direction — while their level separates the next window's move size by
20-50 % (top quintile vs mean). ``app/hedgefund.measured_hedge_block``
therefore publishes them as a RISK gauge, never as a side vote, and quotes
this artifact so the claim is checkable.

Silent by default when the artifact is absent: the block still computes
the legs from the live tape (they are arithmetic on candles), it just
cannot cite a record.
"""
from __future__ import annotations

import json
import os

PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "hedge_scan.json")

_CACHE: dict = {"mtime": None, "doc": None}


def load() -> dict:
    try:
        mtime = os.path.getmtime(PATH)
    except OSError:
        _CACHE.update(mtime=None, doc=None)
        return {}
    if _CACHE["mtime"] == mtime:
        return _CACHE["doc"] or {}
    try:
        with open(PATH) as fh:
            doc = json.load(fh)
        _CACHE.update(mtime=mtime, doc=doc if isinstance(doc, dict) else {})
    except (OSError, ValueError):
        _CACHE.update(mtime=mtime, doc={})
    return _CACHE["doc"] or {}


def legs() -> dict:
    """Per-leg pooled record, or a declared absence."""
    doc = load()
    pooled = doc.get("pooled") or {}
    if not pooled:
        return {"available": False,
                "why": ("no backtest/results/hedge_scan.json in this "
                        "checkout — run `python -m backtest.hedge_scan`")}
    return {
        "available": True,
        "tape": doc.get("tape"),
        "legs": {k: {"n": v.get("n"), "sign_accuracy": v.get("sign_accuracy"),
                     "state": v.get("state")}
                 for k, v in pooled.items()},
        "reading": ("sign accuracy ~49-50 %: no direction. Level separates "
                    "the NEXT window's move size (top quintile 20-50 % "
                    "above mean) — a risk gauge, not a vote."),
    }
