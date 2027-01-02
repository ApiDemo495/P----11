"""Shared source-reading helpers for tests after Phase 10A modular splits."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"


def read_engine() -> str:
    """Return full PredictionEngine source across thin engine.py + all engine_*.py modules."""
    names = (
        "engine.py",
        "engine_core.py",
        "engine_cycle.py",
        "engine_locks.py",
        "engine_settle.py",
        "engine_features.py",
        "engine_tiers.py",
        "engine_analyse.py",
        "engine_serialize.py",
        "engine_continuous.py",
        "engine_snapshot.py",
        "engine_geometry.py",
    )
    return "".join((APP / n).read_text(encoding="utf-8") for n in names if (APP / n).is_file())


def read_main() -> str:
    """Return full FastAPI entrypoint source across main.py + main_core/routes + app/routes/."""
    parts = [
        (APP / n).read_text(encoding="utf-8")
        for n in ("main.py", "main_core.py", "main_routes.py")
        if (APP / n).is_file()
    ]
    rdir = APP / "routes"
    if rdir.is_dir():
        for rp in sorted(rdir.glob("*.py")):
            parts.append(rp.read_text(encoding="utf-8"))
    return "".join(parts)
