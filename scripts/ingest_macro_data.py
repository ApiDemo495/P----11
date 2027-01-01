#!/usr/bin/env python3
"""Ingest/refresh real-world macro & crypto-liquidity data into data/market_store/macro.db."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.macro_data import latest_macro_context, refresh_macro_db


def main() -> int:
    res = refresh_macro_db()
    ctx = latest_macro_context()
    print(json.dumps({"ingest": res, "liquidity_regime": ctx.get("liquidity_regime"), "macro_regime": ctx.get("macro_regime")}, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
