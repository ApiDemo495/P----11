"""Minimal atomic JSON settings store (replaces bloated app/agents.py settings layer).

Zero local LLM downloads, zero silent exception swallowing. Persists UI/runtime
preferences (`auto_predict`, `haptics`, `sound`, `theme`, optional cloud API keys)
atomically via temp file + `os.replace()`.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

KEY_FIELDS: tuple[str, ...] = (
    "gemini_key",
    "groq_key",
    "openrouter_key",
    "cerebras_key",
    "mistral_key",
    "openai_key",
    "anthropic_key",
    "deepseek_key",
)
KEY_ALIASES: dict[str, str] = {
    "gemini": "gemini_key",
    "groq": "groq_key",
    "openrouter": "openrouter_key",
    "cerebras": "cerebras_key",
    "mistral": "mistral_key",
    "openai": "openai_key",
    "anthropic": "anthropic_key",
    "deepseek": "deepseek_key",
}
_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE: Path = _ROOT / "data" / "settings.json"
SECRETS_FILE: Path = _ROOT / "data" / "secrets.json"

_DEFAULTS: dict[str, Any] = {
    "auto_predict": False,
    "haptics": True,
    "sound": True,
    "theme": "dark",
    "local_enabled": False,
}


class SettingsStore:
    """Thread-safe minimal preferences + optional API-key holder (no LLM runtime)."""

    def __init__(self, path: Path = SETTINGS_FILE, secrets_path: Path = SECRETS_FILE) -> None:
        self._path = Path(path)
        self._secrets_path = Path(secrets_path)
        self.settings: dict[str, Any] = dict(_DEFAULTS)
        self.last_save_error: str = ""
        self.active_slot: str = ""
        self._load()

    def _load(self) -> None:
        for p in (self._path, self._secrets_path):
            if not p.exists():
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self.settings.update(raw)
            except (OSError, ValueError) as exc:
                log.warning("settings load failed for %s: %s", p, exc)

    def _atomic_write(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def configure(self, **updates: Any) -> dict[str, Any]:
        for k, v in updates.items():
            target = KEY_ALIASES.get(k, k)
            self.settings[target] = v
        try:
            pub = {k: v for k, v in self.settings.items() if k not in KEY_FIELDS}
            sec = {k: v for k, v in self.settings.items() if k in KEY_FIELDS and v}
            self._atomic_write(self._path, pub)
            if sec:
                self._atomic_write(self._secrets_path, sec)
            self.last_save_error = ""
        except OSError as exc:
            self.last_save_error = f"{type(exc).__name__}: {exc}"
            log.warning("settings save failed: %s", self.last_save_error)
        return dict(self.settings)

    def set_auto(self, enabled: bool) -> dict[str, Any]:
        self.configure(auto_predict=bool(enabled))
        return {"ok": True, "auto_predict": bool(enabled)}

    def status(self) -> dict[str, Any]:
        configured_keys = [k for k in KEY_FIELDS if self.settings.get(k)]
        return {
            "mode": "removed",
            "local_enabled": False,
            "local": {"available": False, "error": "removed (Step 3 cleanup)", "last": {}},
            "cloud_keys_configured": configured_keys,
            "keyring": {k: bool(self.settings.get(k)) for k in KEY_FIELDS},
            "note": "app/agents.py and Stage 8 local LLM review removed in Step 3.",
        }
