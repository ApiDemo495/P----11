"""Read-only integrity checks for the 4 tiny committed runtime config JSONs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "backtest" / "results"

EXPECTED_CONFIGS: dict[str, tuple[type, int]] = {
    "hold_wr.json": (dict, 1),
    "mandate_configs.json": (dict, 1),
    "wr_rereg_5m.json": (list, 1),
    "tier_calibration_seed.json": (dict, 2),
}


def test_runtime_config_jsons_exist_and_parse() -> None:
    """Every runtime config JSON must exist, parse as valid JSON, and be non-empty."""
    for filename, (expected_type, min_len) in EXPECTED_CONFIGS.items():
        path = RESULTS / filename
        assert path.is_file(), f"missing runtime config JSON: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, expected_type), (
            f"{filename}: expected {expected_type.__name__}, got {type(data).__name__}"
        )
        assert len(data) >= min_len, f"{filename}: expected len >= {min_len}, got {len(data)}"


def test_mandate_configs_and_calibration_seed_keys() -> None:
    """Verify expected top-level keys remain intact."""
    mandate = json.loads((RESULTS / "mandate_configs.json").read_text(encoding="utf-8"))
    for sym in ("BTC", "ETH", "BNB", "PAXG"):
        assert sym in mandate, f"mandate_configs.json missing {sym}"

    seed = json.loads((RESULTS / "tier_calibration_seed.json").read_text(encoding="utf-8"))
    assert "lanes" in seed and "meta" in seed
