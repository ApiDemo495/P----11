"""Lightweight causal meta-model (`meta_brain`) — candidate replacement for FlyWire.

Zero connectome download (0 MB vs FlyWire's 61.4 MB). Uses pure NumPy inference
from compact calibrated coefficients JSON (`app/meta_brain_weights.json`) when a
linear model passes the strict blind 2025-2026 OOS gate, or falls back cleanly to
neutral (`status="unverified"`) until promoted.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

FEATURE_NAMES: tuple[str, ...] = (
    "xs_leader_mom24",
    "mom_6h",
    "mom_24h",
    "mom_72h",
    "mom_168h",
    "vol24_z",
    "atr24_pct",
    "fund_z_7d",
    "fund_last",
    "of_delta_z6",
    "vol_ratio_72h",
    "squeeze_24_72",
    "vr_24_4",
    "btc_mom24",
)

WEIGHTS_PATH = Path(__file__).resolve().parent / "meta_brain_weights.json"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def load_weights(path: Path = WEIGHTS_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError) as exc:
        log.warning("meta_brain weights load failed (%s): %s", path, exc)
        return None


def predict_linear(features: dict[str, float], model_doc: dict[str, Any]) -> dict[str, Any]:
    """Pure NumPy inference for standardized Ridge / LogisticRegression coefficients."""
    fnames = list(model_doc.get("features") or FEATURE_NAMES)
    mu = np.asarray(model_doc.get("mean") or [0.0] * len(fnames), dtype=np.float64)
    sd = np.maximum(1e-8, np.asarray(model_doc.get("std") or [1.0] * len(fnames), dtype=np.float64))
    coef = np.asarray(model_doc.get("coef") or [0.0] * len(fnames), dtype=np.float64)
    intercept = float(model_doc.get("intercept") or 0.0)

    x = np.array(
        [
            float(features[k]) if (k in features and math.isfinite(float(features[k]))) else 0.0
            for k in fnames
        ],
        dtype=np.float64,
    )
    xz = np.clip((x - mu) / sd, -5.0, 5.0)
    raw = float(np.dot(coef, xz) + intercept)
    kind = str(model_doc.get("kind") or "ridge")
    if kind == "logreg":
        p_up = _sigmoid(raw)
        score = 2.0 * p_up - 1.0
    else:
        p_up = _sigmoid(raw * 0.02)
        score = math.tanh(raw / 60.0)
    return {
        "ok": True,
        "kind": kind,
        "raw": round(raw, 5),
        "p_up": round(p_up, 5),
        "score": round(score, 5),
        "side": 1 if score > 0 else (-1 if score < 0 else 0),
    }


def status(path: Path = WEIGHTS_PATH) -> dict[str, Any]:
    doc = load_weights(path)
    if not doc:
        return {"ready": False, "status": "unverified", "model": None}
    return {
        "ready": True,
        "status": str(doc.get("status") or "candidate"),
        "model": str(doc.get("kind") or "unknown"),
        "horizon": str(doc.get("horizon") or ""),
        "oos_ev_bp": doc.get("oos_ev_bp"),
        "oos_pf": doc.get("oos_pf"),
        "oos_brier": doc.get("oos_brier"),
    }
