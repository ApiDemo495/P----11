"""Minimal pytest configuration for the lean P----11 Quant Core."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("P11_DISABLE_BG_FEED", "1")
