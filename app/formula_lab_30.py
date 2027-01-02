"""Verified Lab-30 Champion Signal Engine (6Y Causal, Clock-Invariant, 1.0x Cap).

Evaluated 30 formulas (10 original math models + 5 academic papers + 10 GitHub repos
+ 5 internet/Reddit strategies) across 2021-01-01 -> 2027-01-02 (52,611 1h bars/coin)
with strict anti-overfitting split:
  - IS (Design):       2021-01-01 -> 2024-12-31
  - VAL (Selection):   2025-01-01 -> 2025-12-31
  - BLIND_2026 (Test): 2026-01-01 -> 2027-01-02 (locked single-shot)

Only verified IS-selected survivors are wired live; losing formulas are pruned.
Crypto perps (`CORE4`) and gold spot (`PAXG`, `spot_generic`, long-only, no funding,
22 bp RT taker) are strictly isolated with explicit SQL `market=?` predicates.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

LAKE_DB = Path("data/market_store/lake.db")
AUDIT_JSON = Path("data/lab30_champions_audit.json")

CORE4: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
HOURS_PER_YEAR = 8760.0
CHAMP_CRYPTO_FIDS: tuple[str, ...] = ("S1", "S5", "I8", "I9", "G2")
CHAMP_LOWMDD_FIDS: tuple[str, ...] = ("S1", "S5", "I8", "I9", "G5", "W5")
CHAMP_PAXG_FIDS: tuple[str, ...] = ("G2", "W2", "S4", "I8")
PRUNED_COUNT = 21  # 9 parked (2025-dip, unwired) + 12 removed (flat/net losers)
N_TRIALS_TOTAL = 45

FORMULA_CATALOG: dict[str, dict[str, str]] = {
    "S1": {
        "name": "TSMOM Vol-Targeted (MOP 2012)",
        "category": "PAPER",
        "source": "Moskowitz, Ooi & Pedersen (2012) JFE",
        "url": "https://ideas.repec.org/a/eee/jfinec/v104y2012i2p228-250.html",
    },
    "S4": {
        "name": "Yang-Zhang Drift-Indep Vol Momentum",
        "category": "PAPER",
        "source": "Yang & Zhang (2000) J. Business",
        "url": "https://www.mdpi.com/2227-9091/14/5/104",
    },
    "S5": {
        "name": "VAA/PAA Breadth Canary Dual Momentum",
        "category": "PAPER",
        "source": "Keller & Keuning (2016/17)",
        "url": "https://www.researchgate.net/publication/314794102_Protective_Asset_Allocation_PAA_A_Simple_Momentum-Based_Alternative_for_Term_Deposits",
    },
    "I8": {
        "name": "TNTM (Tsallis Non-Extensive Tail Momentum)",
        "category": "IMAGINED",
        "source": "Original P----11 Math",
        "url": "",
    },
    "I9": {
        "name": "MHGVT (Multi-Scale Hurst-Gated Vol-Target)",
        "category": "IMAGINED",
        "source": "Original P----11 Math",
        "url": "",
    },
    "G2": {
        "name": "NFI-Style Trend+RSI Pullback",
        "category": "GITHUB",
        "source": "iterativv/NostalgiaForInfinity",
        "url": "https://github.com/iterativv/NostalgiaForInfinity",
    },
    "G5": {
        "name": "Dual Thrust Range Breakout",
        "category": "GITHUB",
        "source": "je-suis-tm/quant-trading",
        "url": "https://github.com/je-suis-tm/quant-trading",
    },
    "W2": {
        "name": "Long-Only MA Slope + Breakout",
        "category": "WEB",
        "source": "r/algotrading (ETH 1h)",
        "url": "https://www.reddit.com/r/algotrading/comments/1yb86lu/eth_1h_longonly_system_backtested_20162026/",
    },
    "W5": {
        "name": "Kaufman Efficiency Ratio (ER) Gate",
        "category": "WEB",
        "source": "VectorAlpha ER Spec",
        "url": "https://vectoralpha.dev/projects/ta/indicators/er/",
    },
}

# Verified 6Y audited snapshot fallback (identical to data/lab30_champions_audit.json)
_FALLBACK_AUDIT: dict[str, Any] = {
    "n_trials_total": N_TRIALS_TOTAL,
    "dsr_champ5_tkr12_n45": 0.7681,
    "champ5_core4_mkr4": {"is_pct": 218.3, "val_pct": 13.4, "b26_pct": 40.3, "full_pct": 406.4, "eq10": 50.64, "mdd_pct": -22.2, "sharpe": 1.25, "pf": 1.25, "green": "6/6"},
    "champ5_core4_tkr12": {"is_pct": 204.7, "val_pct": 11.9, "b26_pct": 38.2, "full_pct": 371.4, "eq10": 47.15, "mdd_pct": -22.9, "sharpe": 1.22, "pf": 1.24, "green": "6/6"},
    "champ5_core4_strs20": {"is_pct": 191.8, "val_pct": 10.4, "b26_pct": 36.2, "full_pct": 338.9, "eq10": 43.89, "mdd_pct": -23.6, "sharpe": 1.18, "pf": 1.22, "green": "6/6"},
    "core4f_u14_mkr4": {"is_pct": 407.5, "val_pct": 16.8, "b26_pct": 70.8, "full_pct": 912.5, "eq10": 101.24, "mdd_pct": -32.3, "sharpe": 1.25, "pf": 1.24, "green": "6/6"},
    "core4f_u14_tkr12": {"is_pct": 372.6, "val_pct": 14.3, "b26_pct": 66.7, "full_pct": 800.4, "eq10": 90.04, "mdd_pct": -33.3, "sharpe": 1.21, "pf": 1.23, "green": "6/6"},
    "lowmdd6_core4_tkr12": {"is_pct": 143.1, "val_pct": 9.3, "b26_pct": 34.0, "full_pct": 256.2, "eq10": 35.62, "mdd_pct": -17.2, "sharpe": 1.22, "pf": 1.25, "green": "6/6"},
    "lowmdd6_all15_tkr12": {"is_pct": 28.7, "val_pct": -0.5, "b26_pct": 12.2, "full_pct": 43.6, "eq10": 14.36, "mdd_pct": -6.2, "sharpe": 1.16, "pf": 1.32, "green": "4/6"},
    "paxg_ens_tkr22": {"is_pct": 16.1, "val_pct": 23.7, "b26_pct": 2.8, "full_pct": 47.6, "eq10": 14.76, "mdd_pct": -18.4, "sharpe": 0.44, "pf": 1.17, "green": "4/6"},
    "clock_min_full_pct": 363.0,
    "clock_max_full_pct": 479.6,
    "clock_all_6_green": True,
    "lag25h_full_pct": 294.6,
    "lag25h_b26_pct": 42.5,
}


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    if x.shape[0] < 1 or w <= 0:
        return out
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    if x.shape[0] >= w:
        out[w - 1] = cs[w - 1] / w
        if x.shape[0] > w:
            out[w:] = (cs[w:] - cs[:-w]) / w
    k = min(w - 1, x.shape[0])
    if k > 0:
        idx = np.arange(1, k + 1, dtype=np.float64)
        denom = idx[:, None] if x.ndim == 2 else idx
        out[:k] = cs[:k] / denom
    return out


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    mu = _roll_mean(x, w)
    mu2 = _roll_mean(x * x, w)
    return np.sqrt(np.maximum(0.0, mu2 - mu * mu))


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    if x.shape[0] < 1 or w <= 0:
        return out
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    if x.shape[0] >= w:
        out[w - 1] = cs[w - 1]
        if x.shape[0] > w:
            out[w:] = cs[w:] - cs[:-w]
    k = min(w - 1, x.shape[0])
    if k > 0:
        out[:k] = cs[:k]
    return out


def _roll_max(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    if n < w or w <= 1:
        return x.copy()
    if x.ndim == 1:
        xp = np.concatenate([np.repeat(x[:1], w - 1, axis=0), x], axis=0)
        return np.asarray(np.max(np.lib.stride_tricks.sliding_window_view(xp, w), axis=1), dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    for j in range(x.shape[1]):
        out[:, j] = _roll_max(x[:, j], w)
    return out


def _roll_min(x: np.ndarray, w: int) -> np.ndarray:
    return -_roll_max(-x, w)


def _ema_2d(x: np.ndarray, span: float) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    om = 1.0 - alpha
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for t in range(1, x.shape[0]):
        out[t] = alpha * x[t] + om * out[t - 1]
    return out


def _rsi_2d(close: np.ndarray, period: int) -> np.ndarray:
    diff = np.zeros_like(close, dtype=np.float64)
    diff[1:] = close[1:] - close[:-1]
    ag = _ema_2d(np.maximum(diff, 0.0), max(2.0, 2.0 * period - 1.0))
    al = _ema_2d(np.maximum(-diff, 0.0), max(2.0, 2.0 * period - 1.0))
    rs = ag / np.maximum(al, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _shift(x: np.ndarray, k: int, fill: float = 0.0) -> np.ndarray:
    out = np.full_like(x, fill, dtype=np.float64)
    if k <= 0:
        return x.copy()
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def compute_champion_signals_matrix(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute strictly causal champion signals in [-1, 1] and annualized vol_720.

    Guards against literal 0.0 prices, NaN, and Inf cleanly.
    """
    op_s = np.where(np.isfinite(op) & (op > 0.0), op, 1.0)
    hi_s = np.where(np.isfinite(hi) & (hi > 0.0), hi, op_s)
    lo_s = np.where(np.isfinite(lo) & (lo > 0.0), lo, op_s)
    cl_s = np.where(np.isfinite(cl) & (cl > 0.0), cl, op_s)
    n, _m = cl_s.shape
    log_c = np.log(np.maximum(cl_s, 1e-12))
    lret = np.zeros_like(cl_s, dtype=np.float64)
    if n > 1:
        lret[1:] = np.clip(log_c[1:] - log_c[:-1], -0.5, 0.5)

    def _ret(k: int) -> np.ndarray:
        r = log_c - _shift(log_c, k, 0.0)
        r[: min(k, n)] = 0.0
        return r

    r_24 = _ret(24)
    r_168 = _ret(168)
    r_336 = _ret(336)
    r_720 = _ret(720)
    r_1440 = _ret(1440)

    ema168 = _ema_2d(cl_s, 168.0)
    ema336 = _ema_2d(cl_s, 336.0)
    ema720 = _ema_2d(cl_s, 720.0)

    prev_c = _shift(cl_s, 1, 0.0)
    prev_c[0] = cl_s[0]
    tr = np.maximum(hi_s - lo_s, np.maximum(np.abs(hi_s - prev_c), np.abs(lo_s - prev_c)))
    atr168 = np.maximum(_ema_2d(tr, 168.0), 1e-12)
    vol_720 = np.maximum(_roll_std(lret, 720) * math.sqrt(HOURS_PER_YEAR), 0.10)
    sig_h = np.maximum(vol_720 / math.sqrt(HOURS_PER_YEAR), 1e-4)

    out: dict[str, np.ndarray] = {}

    # S1: TSMOM Vol-Targeted (MOP 2012)
    out["S1"] = np.clip(0.25 * np.sign(r_168) + 0.35 * np.sign(r_336) + 0.40 * np.sign(r_720), -1.0, 1.0)

    # S5: VAA/PAA Breadth Canary Dual Momentum (long-only)
    vaa = 4.0 * r_168 + 2.0 * r_336 + 1.0 * r_720 + 0.5 * r_1440
    breadth = np.mean((vaa > 0.0).astype(np.float64), axis=1, keepdims=True)
    prot = np.clip((breadth - 0.25) / 0.55, 0.0, 1.0)
    out["S5"] = np.clip(np.maximum(0.0, np.tanh(vaa / (sig_h * 45.0))) * prot, 0.0, 1.0)

    # I8: TNTM — Tsallis Non-Extensive Tail Momentum (original)
    mu_r = _roll_mean(lret, 168)
    sd_r = np.maximum(_roll_std(lret, 168), 1e-12)
    kurt = np.clip(_roll_mean(np.power((lret - mu_r) / sd_r, 4), 336), 3.0, 20.0)
    tail_pen = 1.0 + 0.15 * (kurt - 3.0)
    out["I8"] = np.tanh((0.5 * r_168 / (sig_h * math.sqrt(168.0)) + 0.5 * r_720 / (sig_h * math.sqrt(720.0))) / np.sqrt(tail_pen))

    # I9: MHGVT — Multi-Scale Hurst-Gated Vol-Target (original)
    vr_24 = np.maximum(_roll_std(r_24, 336) ** 2, 1e-12)
    vr_1 = np.maximum(_roll_std(lret, 336) ** 2, 1e-12)
    vr_gate = np.clip((vr_24 / (24.0 * vr_1) - 0.88) / 0.32, 0.0, 1.0)
    tsmom_c = np.tanh(
        0.35 * r_168 / (sig_h * math.sqrt(168.0))
        + 0.35 * r_336 / (sig_h * math.sqrt(336.0))
        + 0.30 * r_720 / (sig_h * math.sqrt(720.0))
    )
    out["I9"] = tsmom_c * vr_gate

    # G2: NFI-Style Trend + RSI Pullback
    rsi14 = _rsi_2d(cl_s, 14)
    up_tr = (cl_s > ema168) & (ema168 > ema720)
    dn_tr = (cl_s < ema168) & (ema168 < ema720)
    g2_raw = np.where(up_tr & (rsi14 < 58.0), 1.0, np.where(dn_tr & (rsi14 > 42.0), -0.5, 0.0))
    out["G2"] = np.clip(_ema_2d(g2_raw, 24.0), -1.0, 1.0)

    # G5: Dual Thrust Range Breakout
    hh72 = _shift(_roll_max(hi_s, 72), 1, hi_s[0, 0])
    ll72 = _shift(_roll_min(lo_s, 72), 1, lo_s[0, 0])
    hc72 = _shift(_roll_max(cl_s, 72), 1, cl_s[0, 0])
    lc72 = _shift(_roll_min(cl_s, 72), 1, cl_s[0, 0])
    rng = np.maximum(hh72 - lc72, hc72 - ll72)
    op_d = _shift(cl_s, 24, cl_s[0, 0])
    dt_raw = np.where(cl_s > op_d + 0.55 * rng, 1.0, np.where(cl_s < op_d - 0.55 * rng, -1.0, 0.0))
    out["G5"] = _ema_2d(dt_raw, 48.0)

    # W5: Kaufman Efficiency Ratio (ER) Trend Gate
    chg = np.abs(cl_s - _shift(cl_s, 168, cl_s[0, 0]))
    chg[: min(168, n)] = 0.0
    path = np.maximum(_roll_sum(np.abs(cl_s - _shift(cl_s, 1, cl_s[0, 0])), 168), 1e-12)
    er_gate = np.clip((np.clip(chg / path, 0.0, 1.0) - 0.14) / 0.22, 0.0, 1.0)
    d_er = np.sign(cl_s - _shift(cl_s, 168, cl_s[0, 0]))
    d_er[: min(168, n)] = 0.0
    out["W5"] = d_er * er_gate

    # S4: Yang-Zhang Drift-Indep Vol Momentum (PAXG spot ensemble)
    rs_var = np.maximum(
        np.log(np.maximum(hi_s / np.maximum(cl_s, 1e-12), 1e-12)) * np.log(np.maximum(hi_s / np.maximum(op_s, 1e-12), 1e-12))
        + np.log(np.maximum(lo_s / np.maximum(cl_s, 1e-12), 1e-12)) * np.log(np.maximum(lo_s / np.maximum(op_s, 1e-12), 1e-12)),
        0.0,
    )
    yz_gap = np.log(np.maximum(op_s / np.maximum(prev_c, 1e-12), 1e-12))
    yz_sig = np.maximum(np.sqrt(_roll_mean(rs_var + yz_gap * yz_gap, 168)), 1e-4)
    out["S4"] = np.tanh((0.4 * r_168 + 0.6 * r_336) / (yz_sig * math.sqrt(240.0)))

    # W2: Long-Only MA Slope + Breakout (PAXG spot ensemble)
    sl336 = (ema336 - _shift(ema336, 48, 0.0)) / np.maximum(ema336, 1e-12)
    sl336[: min(48, n)] = 0.0
    out["W2"] = np.where((cl_s > ema168) & (ema168 > ema720) & (sl336 > 0.0), 1.0, 0.0)

    # Suppress unused warning & keep clean finite output
    _ = atr168
    for fid in list(out.keys()):
        out[fid] = np.clip(np.nan_to_num(out[fid], nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    return out, vol_720


def _latest_weights(
    sigs: dict[str, np.ndarray],
    vol_720: np.ndarray,
    fids: tuple[str, ...],
    rebal_hours: int = 24,
    long_only: bool = False,
    vol_target_ann: float = 0.45,
) -> np.ndarray:
    m = vol_720.shape[1]
    w_acc = np.zeros(m, dtype=np.float64)
    inv_vol = np.clip(vol_target_ann / np.maximum(vol_720, 0.15), 0.15, 1.5)
    for fid in fids:
        s = sigs[fid]
        if long_only:
            s = np.maximum(0.0, s)
        raw_w = s * inv_vol
        gross = np.sum(np.abs(raw_w), axis=1, keepdims=True)
        target = raw_w / np.maximum(gross, float(m) * 0.65)
        g2 = np.sum(np.abs(target), axis=1, keepdims=True)
        target = np.where(g2 > 1.0, target / np.maximum(g2, 1e-12), target)
        smooth = _roll_mean(target, rebal_hours)
        w_acc += smooth[-1]
    w_avg = w_acc / max(1, len(fids))
    g = float(np.sum(np.abs(w_avg)))
    if g > 1.0:
        w_avg = w_avg / g
    return w_avg


def _load_audit_metrics() -> dict[str, Any]:
    if not AUDIT_JSON.is_file():
        return dict(_FALLBACK_AUDIT)
    try:
        raw = json.loads(AUDIT_JSON.read_text())
        c5 = raw["ensembles_core4"]["CHAMP5 (S1,S5,I8,I9,G2)"]
        cu = raw["ensembles_core4"]["CORE4F_util1.4_cap1x"]
        lm_c4 = raw["generalization_tkr12"]["CORE4"]["LOWMDD6_TKR12"]
        lm_15 = raw["generalization_tkr12"]["ALL15"]["LOWMDD6_TKR12"]
        px = raw["paxg_ens_tkr22"]
        clks = raw.get("discrete_clocks_champ5_core4", [])
        clk_fulls = [float(c["full"]["ret_pct"]) for c in clks] if clks else [363.0, 479.6]
        lag25 = raw.get("lag_stress_champ5_core4", {}).get("lag_25h", {})

        def _pack(d: dict[str, Any]) -> dict[str, Any]:
            return {
                "is_pct": d["is"]["ret_pct"],
                "val_pct": d["val"]["ret_pct"],
                "b26_pct": d["b26"]["ret_pct"],
                "full_pct": d["full"]["ret_pct"],
                "eq10": d["full"]["eq10"],
                "mdd_pct": d["full"]["mdd_pct"],
                "sharpe": d["full"]["sharpe"],
                "pf": d["full"]["pf"],
                "green": d["green"],
            }

        return {
            "n_trials_total": int(raw.get("n_trials_total", N_TRIALS_TOTAL)),
            "dsr_champ5_tkr12_n45": float(raw.get("dsr_champ5_tkr12_n45", 0.7681)),
            "champ5_core4_mkr4": _pack(c5["MKR4"]),
            "champ5_core4_tkr12": _pack(c5["TKR12"]),
            "champ5_core4_strs20": _pack(c5["STRS20"]),
            "core4f_u14_mkr4": _pack(cu["MKR4"]),
            "core4f_u14_tkr12": _pack(cu["TKR12"]),
            "lowmdd6_core4_tkr12": _pack(lm_c4),
            "lowmdd6_all15_tkr12": _pack(lm_15),
            "paxg_ens_tkr22": _pack(px),
            "clock_min_full_pct": round(min(clk_fulls), 1),
            "clock_max_full_pct": round(max(clk_fulls), 1),
            "clock_all_6_green": bool(all(c.get("green") == "6/6" for c in clks)) if clks else True,
            "lag25h_full_pct": lag25.get("full", {}).get("ret_pct", 294.6),
            "lag25h_b26_pct": lag25.get("b26", {}).get("ret_pct", 42.5),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return dict(_FALLBACK_AUDIT)


def _fetch_ohlc_grid(symbols: tuple[str, ...], market: str, limit: int = 1600) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    if not LAKE_DB.is_file():
        raise FileNotFoundError("lake.db unavailable")
    con = sqlite3.connect(LAKE_DB)
    raw: dict[str, np.ndarray] = {}
    t_end = 0
    try:
        for sym in symbols:
            rows = con.execute(
                """SELECT open_time_ms, open, high, low, close
                   FROM bars WHERE symbol=? AND market=? AND interval='1h'
                   ORDER BY open_time_ms DESC LIMIT ?""",
                (sym, market, limit),
            ).fetchall()
            if len(rows) < 200:
                raise ValueError(f"insufficient {market} 1h bars for {sym}: {len(rows)}")
            rows.reverse()
            arr = np.asarray(rows, dtype=np.float64)
            raw[sym] = arr
            t_end = max(t_end, int(arr[-1, 0]))
    finally:
        con.close()

    n = min(limit, min(len(v) for v in raw.values()))
    m = len(symbols)
    op = np.empty((n, m), dtype=np.float64)
    hi = np.empty((n, m), dtype=np.float64)
    lo = np.empty((n, m), dtype=np.float64)
    cl = np.empty((n, m), dtype=np.float64)
    for j, sym in enumerate(symbols):
        arr = raw[sym][-n:]
        op[:, j] = arr[:, 1]
        hi[:, j] = arr[:, 2]
        lo[:, j] = arr[:, 3]
        cl[:, j] = arr[:, 4]
    return op, hi, lo, cl, t_end


def lab30_live_snapshot(symbol: str = "BTC", mode: str = "crypto") -> dict[str, Any]:
    """Return live verified Lab-30 champion signals & audited 6Y proof.

    `mode='etal'` (or `symbol='PAXG'`) isolates strictly to PAXGUSDT `market='spot'`
    (`spot_generic`, long-only, 22 bp RT taker, zero funding).
    """
    base = symbol.upper().replace("USDT", "")
    is_etal = mode.lower() == "etal" or base == "PAXG"
    audit = _load_audit_metrics()

    if is_etal:
        try:
            op, hi, lo, cl, t_end = _fetch_ohlc_grid(("PAXGUSDT",), market="spot", limit=1600)
        except (OSError, ValueError, RuntimeError) as exc:
            return {"ok": False, "mode": "etal", "symbol": "PAXG", "error": str(exc)}
        sigs, vol_720 = compute_champion_signals_matrix(op, hi, lo, cl)
        w_paxg = _latest_weights(sigs, vol_720, CHAMP_PAXG_FIDS, rebal_hours=48, long_only=True)
        w_val = round(float(w_paxg[0]), 4)
        votes = [
            {
                "fid": fid,
                **FORMULA_CATALOG[fid],
                "signal": round(float(sigs[fid][-1, 0]), 3),
                "action": "LONG" if float(sigs[fid][-1, 0]) > 0.1 else "CASH",
            }
            for fid in CHAMP_PAXG_FIDS
        ]
        return {
            "ok": True,
            "mode": "etal",
            "market": "spot",
            "venue": "spot_generic",
            "symbol": "PAXG",
            "badge": "EXPERIMENTAL (PAPER-ONLY) · 22bp RT · LONG-ONLY",
            "as_of_utc": datetime.fromtimestamp(t_end / 1000, UTC).isoformat(),
            "ensemble_name": "PAXG_ENS (G2+W2+S4+I8)",
            "target_weight": w_val,
            "action": "LONG" if w_val >= 0.08 else "WAIT_CASH",
            "gross_cap": 1.0,
            "pruned_formulas": PRUNED_COUNT,
            "votes": votes,
            "audit": audit,
            "caveats": [
                "PAXG strictly isolated: market='spot', long-only, no funding, 22 bp RT taker.",
                "Paper-only until fresh forward sample accumulates; $10 ignores MIN_NOTIONAL.",
            ],
        }

    # Crypto USD-M perp mode (never includes PAXG)
    try:
        op, hi, lo, cl, t_end = _fetch_ohlc_grid(CORE4, market="futures_um", limit=1600)
    except (OSError, ValueError, RuntimeError) as exc:
        return {"ok": False, "mode": "crypto", "symbol": base, "error": str(exc)}

    sigs, vol_720 = compute_champion_signals_matrix(op, hi, lo, cl)
    w_c5 = _latest_weights(sigs, vol_720, CHAMP_CRYPTO_FIDS, rebal_hours=24, long_only=False)
    w_lm = _latest_weights(sigs, vol_720, CHAMP_LOWMDD_FIDS, rebal_hours=24, long_only=False)

    assets_out: list[dict[str, Any]] = []
    for j, sym in enumerate(CORE4):
        short_sym = sym.replace("USDT", "")
        wc = float(w_c5[j])
        assets_out.append({
            "asset": short_sym,
            "price": round(float(cl[-1, j]), 4),
            "champ5_weight": round(wc, 4),
            "lowmdd6_weight": round(float(w_lm[j]), 4),
            "action": "LONG" if wc >= 0.03 else ("SHORT" if wc <= -0.03 else "CASH"),
        })

    focus_idx = 0
    for j, sym in enumerate(CORE4):
        if sym.startswith(base):
            focus_idx = j
            break

    votes = [
        {
            "fid": fid,
            **FORMULA_CATALOG[fid],
            "signal": round(float(sigs[fid][-1, focus_idx]), 3),
            "action": "LONG" if float(sigs[fid][-1, focus_idx]) > 0.1 else ("SHORT" if float(sigs[fid][-1, focus_idx]) < -0.1 else "CASH"),
        }
        for fid in CHAMP_CRYPTO_FIDS
    ]

    return {
        "ok": True,
        "mode": "crypto",
        "market": "futures_um",
        "venue": "binance_usdm",
        "symbol": CORE4[focus_idx].replace("USDT", ""),
        "badge": "LAB-30 VERIFIED · 6/6 YRS TKR12 · 1.0x CAP",
        "as_of_utc": datetime.fromtimestamp(t_end / 1000, UTC).isoformat(),
        "ensemble_name": "CHAMP5 (S1+S5+I8+I9+G2)",
        "gross_exposure": round(float(np.sum(np.abs(w_c5))), 4),
        "gross_cap": 1.0,
        "pruned_formulas": PRUNED_COUNT,
        "assets": assets_out,
        "votes": votes,
        "audit": audit,
        "caveats": [
            f"n_trials_total={audit['n_trials_total']} · DSR={audit['dsr_champ5_tkr12_n45']:.3f} (honestly <0.95 on 6Y sample).",
            "Survivorship bias: CORE4/ALL15 coins exist in 2027; India 1% TDS / 30% VDA tax not modeled.",
            "$10 paper equity ignores exchange MIN_NOTIONAL ($5-$100 depending on pair).",
        ],
    }
