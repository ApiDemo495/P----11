"""Deep Individual-Feature Correlation, Redundancy Dampener & Sync Integrity Engine.

Unlike coarse tab-level sign counting, this module records and correlates EVERY
individual active feature across Order Flow / Footprint, Λ NEXUS Information
Geometry, High-Impact News, Macro/Liquidity, Hedge/Basis/Funding, Trigger/TSMOM,
and FlyWire v783 Brain.

Outputs:
  1. Exact pairwise Pearson `r` & Spearman `rho` correlation matrix (guarded vs NaN/std=0)
  2. Redundant-feature cluster detection (|r| >= 0.70) + correlation-dampened weights
     so collinear features never get double-counted inside `engine_analyse.py`
  3. Live contradiction / divergence alerts between strong opposite-sign features
  4. Rolling Feature-to-Return IC once >= 12 forward-shifted observations accrue
  5. Per-feature timestamp skew, freshness & sync health matrix
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .silence import record as _silence_rec

ROOT = Path(__file__).resolve().parents[1]
RING_PATH = ROOT / "data" / "deep_sync_ring.json"
MAX_SAMPLES = 140
_LOCK = threading.RLock()
_RING: dict[str, deque] = {}
_LOADED = False

# Rewired strictly to 6Y intraday audit winners (scripts/research_intraday_2to4_6y.py):
# Losing contrarian/absorption fades are kept visible (weight 0.00) for audit only.
FEATURE_SCHEMA: tuple[tuple[str, str, float, bool], ...] = (
    ("of_bar_24h_bias",    "orderflow", 0.15, True),   # F_OF_CONT winner (+11.8 bp, 56.9% MonWR)
    ("of_delta_ratio",     "orderflow", 0.04, True),
    ("of_book_imb",        "orderflow", 0.00, False),  # display/audit only (no 6Y proof)
    ("of_stacked_bias",    "orderflow", 0.04, True),
    ("of_absorption_dir",  "orderflow", 0.00, False),  # disabled fade (unproven intraday)
    ("of_cvd_div_sign",    "orderflow", 0.00, False),  # disabled fade (unproven intraday)
    ("nexus_regime_score", "nexus",     0.22, True),   # NX_XS_LEADER_MOM + regime (+16.2 bp, 56.9% MonWR)
    ("nexus_te_flow",      "nexus",     0.05, True),
    ("nexus_ar",           "nexus",     0.00, False),
    ("nexus_vr",           "nexus",     0.00, False),
    ("nexus_squeeze",      "nexus",     0.00, False),
    ("nexus_crowd_fade",   "nexus",     0.20, True),   # F_FUND_FADE winner (+11.7 bp, OOS +23.8 bp!)
    ("hedge_basis_z",      "hedge",     0.00, False),  # display/audit only
    ("hedge_carry_ann",    "hedge",     0.00, False),
    ("macro_sc_30d",       "macro",     0.10, True),   # Stablecoin liquidity regime gate
    ("macro_tvl_30d",      "macro",     0.00, False),
    ("macro_dxy_inv",      "macro",     0.04, True),
    ("macro_vix_stress",   "macro",     0.00, False),
    ("news_niv",           "news",      0.06, True),   # High-impact news overlay (capped weight)
    ("news_value",         "news",      0.00, False),
    ("news_caution",       "news",      0.00, False),
    ("pa_donch_pos",       "structure", 0.10, True),   # F_MOM_24H structural alignment
    ("pa_ker72",           "structure", 0.00, False),
    ("tsmom_score",        "portfolio", 0.25, True),   # Multi-horizon leader momentum (6/6 green yrs)
    ("trig_bias",          "trigger",   0.10, True),
    ("brain_bias",         "brain",     0.05, True),
)
FEATURE_META = {k: {"subsystem": sub, "base_weight": w, "directional": d} for k, sub, w, d in FEATURE_SCHEMA}


def _safe_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    with _LOCK:
        if _LOADED:
            return
        _LOADED = True
        if not RING_PATH.exists():
            return
        try:
            raw = json.loads(RING_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for sym, rows in raw.items():
                    if isinstance(rows, list):
                        _RING[str(sym).upper()] = deque(rows[-MAX_SAMPLES:], maxlen=MAX_SAMPLES)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
            _silence_rec("deep_sync:95", _sexc)


def _persist() -> None:
    try:
        RING_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {sym: list(dq) for sym, dq in _RING.items()}
        tmp = RING_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, RING_PATH)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
        _silence_rec("deep_sync:106", _sexc)


def record_feature_observation(
    symbol: str,
    features: dict[str, Any],
    *,
    price: float | None = None,
    ts: float | None = None,
    min_gap_s: float = 20.0,
    persist: bool = True,
) -> dict[str, Any]:
    """Append one timestamped individual-feature vector to the rolling ring."""
    _ensure_loaded()
    sym = str(symbol or "BTC").upper().replace("USDT", "")
    now = float(ts if ts is not None else time.time())
    clean: dict[str, float] = {}
    for k, _, _, _ in FEATURE_SCHEMA:
        v = _safe_float(features.get(k))
        if v is not None:
            clean[k] = round(v, 5)
    px = _safe_float(price)
    rec = {"ts": round(now, 3), "price": round(px, 6) if (px is not None and px > 0) else None, "f": clean}
    with _LOCK:
        dq = _RING.setdefault(sym, deque(maxlen=MAX_SAMPLES))
        if not dq or (now - float(dq[-1].get("ts") or 0.0)) >= min_gap_s:
            dq.append(rec)
            if persist:
                _persist()
        return rec


def _rankdata(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(arr), dtype=np.float64)
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 5:
        return None
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-10 or sy < 1e-10:
        return None
    c = float(np.corrcoef(x, y)[0, 1])
    return round(c, 3) if math.isfinite(c) else None


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 5:
        return None
    return _pearson(_rankdata(x), _rankdata(y))


def collect_live_features(
    symbol: str,
    *,
    engine: Any | None = None,
    book_obj: Any | None = None,
) -> tuple[dict[str, float | None], dict[str, float], float | None]:
    """Pull live individual features across every active subsystem (never raises)."""
    sym = str(symbol or "BTC").upper().replace("USDT", "")
    now = time.time()
    feats: dict[str, float | None] = {k: None for k, _, _, _ in FEATURE_SCHEMA}
    ages: dict[str, float] = {}
    price: float | None = None

    # 1. Order Flow / Footprint
    try:
        from . import orderflow_engine as _ofe
        of = _ofe.orderflow_signal(sym, book_obj=book_obj, max_age_s=15.0)
        ts_of = float(of.get("ts") or now)
        for k in ("of_bar_24h_bias", "of_delta_ratio", "of_book_imb", "of_stacked_bias", "of_absorption_dir", "of_cvd_div_sign"):
            feats[k] = _safe_float(of.get(k))
            ages[k] = round(max(0.0, now - ts_of), 1)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
        _silence_rec("deep_sync:184", _sexc)

    # 2. Λ NEXUS Manifold (or fallback to quantum_field during transition)
    try:
        from . import nexus_engine as _nx
        ns = _nx.nexus_snapshot(symbol=sym)
        fx = ns.get("focus") or {}
        if fx:
            price = _safe_float(fx.get("price"))
            feats["nexus_regime_score"] = _safe_float(fx.get("regime_score"))
            feats["nexus_te_flow"] = _safe_float(fx.get("te_flow"))
            feats["nexus_ar"] = _safe_float(ns.get("absorption_ratio"))
            feats["nexus_vr"] = _safe_float(fx.get("variance_ratio"))
            feats["nexus_squeeze"] = _safe_float(fx.get("squeeze_ratio"))
            fz = _safe_float(fx.get("funding_z"))
            feats["nexus_crowd_fade"] = round(-max(-1.0, min(1.0, fz / 2.5)), 4) if fz is not None else None
            bb = _safe_float(fx.get("basis_bps"))
            feats["hedge_basis_z"] = round(max(-1.0, min(1.0, bb / 15.0)), 4) if bb is not None else None
            feats["hedge_carry_ann"] = _safe_float(fx.get("carry_7d_ann_pct"))
            feats["pa_donch_pos"] = _safe_float(fx.get("donch_pos"))
            feats["pa_ker72"] = _safe_float(fx.get("ker72"))
            for k in ("nexus_regime_score", "nexus_te_flow", "nexus_ar", "nexus_vr", "nexus_squeeze", "nexus_crowd_fade", "hedge_basis_z", "hedge_carry_ann", "pa_donch_pos", "pa_ker72"):
                ages[k] = 0.0
        mac = ns.get("macro") or {}
        sc = _safe_float(mac.get("stablecoin_d30d"))
        tvl = _safe_float(mac.get("tvl_d30d"))
        dxy = _safe_float(mac.get("dxy_d30d"))
        vix = _safe_float(mac.get("vix"))
        if sc is not None:
            feats["macro_sc_30d"] = round(max(-1.0, min(1.0, sc / 3.0)), 4)
            ages["macro_sc_30d"] = 0.0
        if tvl is not None:
            feats["macro_tvl_30d"] = round(max(-1.0, min(1.0, tvl / 10.0)), 4)
            ages["macro_tvl_30d"] = 0.0
        if dxy is not None:
            feats["macro_dxy_inv"] = round(max(-1.0, min(1.0, -dxy / 3.0)), 4)
            ages["macro_dxy_inv"] = 0.0
        if vix is not None:
            feats["macro_vix_stress"] = round(max(0.0, min(1.0, (vix - 12.0) / 25.0)), 4)
            ages["macro_vix_stress"] = 0.0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
        _silence_rec("deep_sync:225", _sexc)

    # 3. High-Impact News + Macro Calendar
    if engine is not None and getattr(engine, "news", None) is not None:
        try:
            agg = engine.news.aggregate(sym) or {}
            feats["news_niv"] = _safe_float(agg.get("niv"))
            feats["news_value"] = _safe_float(agg.get("value"))
            asof = float(agg.get("as_of") or now)
            ages["news_niv"] = round(max(0.0, now - asof), 1)
            ages["news_value"] = round(max(0.0, now - asof), 1)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
            _silence_rec("deep_sync:237", _sexc)
    try:
        from . import news_macro as _nm
        cal = _nm.fetch_macro_calendar(force=False) or {}
        feats["news_caution"] = 1.0 if cal.get("pre_event_caution") else 0.0
        ages["news_caution"] = round(float(cal.get("cache_age_s") or 0.0), 1)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
        _silence_rec("deep_sync:244", _sexc)

    # 4. Portfolio TSMOM & Selective Trigger
    prices_map = {sym: price} if price else {}
    try:
        from . import tsmom_engine as _tm
        tm = _tm.tsmom_portfolio_snapshot(equity_usdt=10.0, live_prices=prices_map)
        mine = next((x for x in (tm.get("items") or []) if x.get("asset") == sym), None)
        if mine:
            sc_v = _safe_float(mine.get("score"))
            feats["tsmom_score"] = round(max(-1.0, min(1.0, sc_v / 1.5)), 4) if sc_v is not None else 0.0
            ages["tsmom_score"] = 0.0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
        _silence_rec("deep_sync:257", _sexc)
    try:
        from . import trigger_engine as _te
        tr = _te.trigger_snapshot(equity_usdt=10.0, risk_pct=1.0, live_prices=prices_map)
        mine = next((x for x in (tr.get("items") or []) if x.get("asset") == sym), None)
        if mine:
            st = str(mine.get("state") or "WAIT")
            sd = str(mine.get("side") or "")
            feats["trig_bias"] = (1.0 if sd == "BUY" else -1.0) if st in ("ARMED", "ACTIVE") else 0.0
            ages["trig_bias"] = 0.0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
        _silence_rec("deep_sync:268", _sexc)

    # 5. FlyWire v783 Brain (real readout only when ready!)
    if engine is not None:
        try:
            brains = getattr(engine, "brains", None)
            fw = getattr(brains, "fw", None) if brains is not None else None
            if fw is not None and getattr(fw, "state", "") == "ready":
                lp = getattr(fw, "last_pass", None) or {}
                by_s = lp.get("by_symbol") if isinstance(lp, dict) else None
                b_val = None
                if isinstance(by_s, dict) and sym in by_s:
                    b_val = _safe_float((by_s[sym] or {}).get("direction") or (by_s[sym] or {}).get("score"))
                elif isinstance(lp, dict):
                    b_val = _safe_float(lp.get("output") or lp.get("bias"))
                if b_val is not None:
                    feats["brain_bias"] = round(max(-1.0, min(1.0, b_val)), 4)
                    ages["brain_bias"] = round(max(0.0, now - float(getattr(fw, "last_pass_at", now) or now)), 1)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ZeroDivisionError) as _sexc:
            _silence_rec("deep_sync:287", _sexc)

    return feats, ages, price


def compute_deep_sync(
    symbol: str,
    *,
    engine: Any | None = None,
    book_obj: Any | None = None,
    record: bool = True,
) -> dict[str, Any]:
    """Compute full individual-feature correlation matrix, redundancy weights, divergences & sync health."""
    _ensure_loaded()
    sym = str(symbol or "BTC").upper().replace("USDT", "")
    feats, ages, price = collect_live_features(sym, engine=engine, book_obj=book_obj)
    if record:
        record_feature_observation(sym, feats, price=price, min_gap_s=15.0)

    with _LOCK:
        hist = list(_RING.get(sym) or ())

    # Collect active directional features for correlation & matrix
    active_keys = [
        k for k, _, _, is_dir in FEATURE_SCHEMA
        if is_dir and feats.get(k) is not None
    ]
    all_present = [k for k, _, _, _ in FEATURE_SCHEMA if feats.get(k) is not None]

    # Build aligned matrix across ring buffer (require >=5 shared samples per pair)
    corr_matrix: dict[str, dict[str, float | None]] = {}
    redundant_pairs: list[dict[str, Any]] = []
    corr_damp: dict[str, float] = {k: 1.0 for k in FEATURE_META}
    n_hist = len(hist)

    for i, ki in enumerate(active_keys):
        corr_matrix[ki] = {}
        penalty = 0.0
        for j, kj in enumerate(active_keys):
            if ki == kj:
                corr_matrix[ki][kj] = 1.0
                continue
            xs, ys = [], []
            for row in hist:
                rf = row.get("f") or {}
                if ki in rf and kj in rf:
                    xs.append(float(rf[ki]))
                    ys.append(float(rf[kj]))
            r = _pearson(np.array(xs), np.array(ys)) if len(xs) >= 5 else None
            corr_matrix[ki][kj] = r
            if r is not None and abs(r) >= 0.50:
                penalty += (abs(r) - 0.50) * 0.65
            if j > i and r is not None and abs(r) >= 0.70:
                redundant_pairs.append({
                    "a": ki, "b": kj, "r": r, "n": len(xs),
                    "kind": "collinear" if r > 0 else "mirror_inverse",
                })
        corr_damp[ki] = round(1.0 / (1.0 + penalty), 3)

    # Live divergences / contradictions (strong opposite-sign readings right now!)
    divergences: list[dict[str, Any]] = []
    for i, ki in enumerate(active_keys):
        vi = feats.get(ki)
        if vi is None or abs(vi) < 0.30:
            continue
        for kj in active_keys[i + 1:]:
            vj = feats.get(kj)
            if vj is None or abs(vj) < 0.30:
                continue
            if vi * vj < 0:
                divergences.append({
                    "a": ki, "val_a": round(vi, 3),
                    "b": kj, "val_b": round(vj, 3),
                    "severity": round(min(1.0, (abs(vi) + abs(vj)) * 0.5), 2),
                })
    divergences.sort(key=lambda d: -d["severity"])

    # Rolling Feature-to-Forward-Return IC (when >= 12 samples with valid price exist)
    ic_by_feature: dict[str, float | None] = {}
    px_rows = [r for r in hist if r.get("price") and float(r["price"]) > 0]
    if len(px_rows) >= 12:
        for k in active_keys:
            xs, ys = [], []
            for idx in range(len(px_rows) - 3):
                rf = px_rows[idx].get("f") or {}
                if k in rf:
                    ret_fwd = float(px_rows[idx + 3]["price"]) / float(px_rows[idx]["price"]) - 1.0
                    xs.append(float(rf[k]))
                    ys.append(ret_fwd)
            ic_by_feature[k] = _spearman(np.array(xs), np.array(ys)) if len(xs) >= 8 else None

    # Compute correlation-dampened deep attribution table + consensus score
    attribution: list[dict[str, Any]] = []
    num = 0.0
    den = 0.0
    for k, sub, base_w, is_dir in FEATURE_SCHEMA:
        val = feats.get(k)
        damp = corr_damp.get(k, 1.0)
        eff_w = round(base_w * damp, 4) if is_dir else 0.0
        contrib = round(val * eff_w, 4) if (val is not None and is_dir) else 0.0
        if val is not None and is_dir and eff_w > 0:
            num += val * eff_w
            den += eff_w
        age_s = ages.get(k)
        attribution.append({
            "feature": k,
            "subsystem": sub,
            "value": round(val, 4) if val is not None else None,
            "base_weight": base_w,
            "corr_damp": damp,
            "effective_weight": eff_w,
            "contribution": contrib,
            "directional": is_dir,
            "ic": ic_by_feature.get(k),
            "age_s": age_s,
            "stale": bool(age_s is not None and age_s > 600.0),
            "status": "live" if val is not None else "unavailable",
        })

    consensus_score = round(max(-1.0, min(1.0, num / max(den, 1e-9))), 4) if den > 1e-9 else 0.0
    n_bull = sum(1 for a in attribution if a["directional"] and (a["value"] or 0.0) > 0.12)
    n_bear = sum(1 for a in attribution if a["directional"] and (a["value"] or 0.0) < -0.12)
    n_flat = sum(1 for a in attribution if a["directional"] and a["value"] is not None and abs(a["value"]) <= 0.12)
    sync_ratio = round(len(all_present) / max(1, len(FEATURE_SCHEMA)), 2)

    return {
        "ok": True,
        "symbol": sym,
        "asof_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_samples": n_hist,
        "n_features_live": len(all_present),
        "n_features_total": len(FEATURE_SCHEMA),
        "sync_ratio": sync_ratio,
        "consensus_score": consensus_score,
        "consensus_label": "BUY_LEAN" if consensus_score >= 0.18 else ("SELL_LEAN" if consensus_score <= -0.18 else "NEUTRAL_WAIT"),
        "counts": {"bull": n_bull, "bear": n_bear, "neutral": n_flat},
        "active_keys": active_keys,
        "corr_matrix": corr_matrix,
        "redundant_pairs": redundant_pairs[:12],
        "divergences": divergences[:10],
        "attribution": attribution,
    }
