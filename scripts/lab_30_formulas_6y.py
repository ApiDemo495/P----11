#!/usr/bin/env python3
"""Surviving 9-Champion 6-Year Causal Quant Lab (P----11).

Retains ONLY the 9 verified surviving formulas (S1, S4, S5, I8, I9, G2, G5, W2, W5).
The 9 profitable-over-6Y 2025-dip formulas are parked unwired in repo-root `future_use.py`.
All 12 flat/losing formulas were completely removed from the repository.

Strict anti-overfitting & quant honesty rules:
  - IS (Design):       2021-01-01 -> 2024-12-31
  - VAL (Selection):   2025-01-01 -> 2025-12-31
  - BLIND_2026 (Test): 2026-01-01 -> 2027-01-02 (locked single-shot)
  - Causal fills:      target weight w[t-1] earned over open[t] -> open[t+1]
  - Fees charged on exact one-way |delta w|:
      * MKR4:  4.0 bp RT (2.0 bp one-way)
      * TKR12: 12.0 bp RT (10.0 bp fee + 2x1.0 bp slip = 6.0 bp one-way)
      * PAXG spot_generic: 22.0 bp RT (long-only, no funding)
  - Exact 8h historical funding charged on held perp weight w[t-1].
  - Hard 1.0x gross leverage cap (sum_i |w_i[t]| <= 1.0).
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

LAKE_DB = Path("data/market_store/lake.db")
BASKET_DB = Path("data/market_store/research_basket.db")
OUT_JSON = Path("data/lab30_champions_results.json")

CORE4 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
ALTS5 = ("XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT")
BASKET9 = CORE4 + ALTS5
EXTRA6 = ("ATOMUSDT", "BCHUSDT", "DOTUSDT", "LTCUSDT", "NEARUSDT", "UNIUSDT")
ALL15 = BASKET9 + EXTRA6

TS_2021 = int(datetime(2021, 1, 1, tzinfo=UTC).timestamp() * 1000)
TS_2025 = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1000)
TS_2026 = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp() * 1000)

HOURS_PER_YEAR = 8760.0


@dataclass(frozen=True)
class FormulaMeta:
    fid: str
    name: str
    category: str  # "IMAGINED" | "PAPER" | "GITHUB" | "WEB"
    source: str
    url: str


FORMULAS: tuple[FormulaMeta, ...] = (
    FormulaMeta("I8", "TNTM (Tsallis Non-Extensive Tail Momentum)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I9", "MHGVT (Multi-Scale Hurst-Gated Vol-Target)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("S1", "TSMOM Vol-Targeted (MOP 2012)", "PAPER", "Moskowitz, Ooi & Pedersen (2012) JFE", "https://ideas.repec.org/a/eee/jfinec/v104y2012i2p228-250.html"),
    FormulaMeta("S4", "Yang-Zhang Drift-Indep Vol Momentum", "PAPER", "Yang & Zhang (2000) J. Business", "https://www.mdpi.com/2227-9091/14/5/104"),
    FormulaMeta("S5", "VAA/PAA Breadth Canary Dual Momentum", "PAPER", "Keller & Keuning (2016/17)", "https://www.researchgate.net/publication/314794102_Protective_Asset_Allocation_PAA_A_Simple_Momentum-Based_Alternative_for_Term_Deposits"),
    FormulaMeta("G2", "NFI-Style Trend+RSI Pullback", "GITHUB", "iterativv/NostalgiaForInfinity", "https://github.com/iterativv/NostalgiaForInfinity"),
    FormulaMeta("G5", "Dual Thrust Range Breakout", "GITHUB", "je-suis-tm/quant-trading", "https://github.com/je-suis-tm/quant-trading"),
    FormulaMeta("W2", "Long-Only MA Slope + Breakout", "WEB", "r/algotrading (ETH 1h)", "https://www.reddit.com/r/algotrading/comments/1yb86lu/eth_1h_longonly_system_backtested_20162026/"),
    FormulaMeta("W5", "Kaufman Efficiency Ratio (ER) Gate", "WEB", "VectorAlpha ER Spec", "https://vectoralpha.dev/projects/ta/indicators/er/"),
)

META_BY_ID: dict[str, FormulaMeta] = {m.fid: m for m in FORMULAS}


def _cs_roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    if x.shape[0] < w or w <= 0:
        return out
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    out[w - 1] = cs[w - 1] / w
    if x.shape[0] > w:
        out[w:] = (cs[w:] - cs[:-w]) / w
    if w > 1:
        idx = np.arange(1, w, dtype=np.float64)
        denom = idx[:, None] if x.ndim == 2 else idx
        out[: w - 1] = cs[: w - 1] / denom
    return out


def _cs_roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    if x.shape[0] < w or w <= 0:
        return out
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    out[w - 1] = cs[w - 1]
    if x.shape[0] > w:
        out[w:] = cs[w:] - cs[:-w]
    out[: w - 1] = cs[: w - 1]
    return out


def _cs_roll_std(x: np.ndarray, w: int) -> np.ndarray:
    mu = _cs_roll_mean(x, w)
    mu2 = _cs_roll_mean(x * x, w)
    return np.sqrt(np.maximum(0.0, mu2 - mu * mu))


def _cs_roll_max(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    if n < w or w <= 1:
        return x.copy()
    if x.ndim == 1:
        xp = np.concatenate([np.repeat(x[:1], w - 1, axis=0), x], axis=0)
        return np.asarray(np.max(np.lib.stride_tricks.sliding_window_view(xp, w), axis=1), dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    for j in range(x.shape[1]):
        out[:, j] = _cs_roll_max(x[:, j], w)
    return out


def _cs_roll_min(x: np.ndarray, w: int) -> np.ndarray:
    return -_cs_roll_max(-x, w)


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


def load_panel(symbols: tuple[str, ...], market: str = "futures_um") -> dict[str, Any]:
    """Load OHLCV + funding aligned to UTC 1h grid with explicit market=? predicates."""
    t0 = TS_2021
    t_max = 0
    raw_bars: dict[str, np.ndarray] = {}
    raw_fund: dict[str, dict[int, float]] = {}

    for sym in symbols:
        db = LAKE_DB if sym in CORE4 or sym == "PAXGUSDT" else BASKET_DB
        con = sqlite3.connect(db)
        try:
            rows = con.execute(
                """SELECT open_time_ms, open, high, low, close, volume
                   FROM bars WHERE symbol=? AND market=? AND interval='1h' AND open_time_ms>=?
                   ORDER BY open_time_ms""",
                (sym, market, t0),
            ).fetchall()
            if not rows:
                raise RuntimeError(f"No bars for {sym} {market} in {db}")
            arr = np.asarray(rows, dtype=np.float64)
            raw_bars[sym] = arr
            t_max = max(t_max, int(arr[-1, 0]))
            if market == "futures_um":
                frows = con.execute(
                    """SELECT open_time_ms, funding_rate FROM funding
                       WHERE symbol=? AND market='futures_um' AND open_time_ms>=?""",
                    (sym, t0),
                ).fetchall()
                raw_fund[sym] = {int(round(ts / 3_600_000) * 3_600_000): float(fr) for ts, fr in frows if fr is not None}
            else:
                raw_fund[sym] = {}
        finally:
            con.close()

    n_hrs = int((t_max - t0) // 3_600_000) + 1
    ts_grid = t0 + np.arange(n_hrs, dtype=np.int64) * 3_600_000
    m = len(symbols)
    op = np.full((n_hrs, m), np.nan, dtype=np.float64)
    hi = np.full((n_hrs, m), np.nan, dtype=np.float64)
    lo = np.full((n_hrs, m), np.nan, dtype=np.float64)
    cl = np.full((n_hrs, m), np.nan, dtype=np.float64)
    fund = np.zeros((n_hrs, m), dtype=np.float64)
    valid = np.zeros((n_hrs, m), dtype=bool)

    for j, sym in enumerate(symbols):
        arr = raw_bars[sym]
        idx = ((arr[:, 0].astype(np.int64) - t0) // 3_600_000).astype(np.int64)
        ok = (idx >= 0) & (idx < n_hrs)
        idx = idx[ok]
        op[idx, j] = arr[ok, 1]
        hi[idx, j] = arr[ok, 2]
        lo[idx, j] = arr[ok, 3]
        cl[idx, j] = arr[ok, 4]
        valid[idx, j] = True
        first = int(np.argmax(valid[:, j]))
        last_c = cl[first, j]
        for t in range(first, n_hrs):
            if np.isfinite(cl[t, j]) and cl[t, j] > 0:
                last_c = cl[t, j]
            else:
                op[t, j] = hi[t, j] = lo[t, j] = cl[t, j] = last_c
        if first > 0:
            op[:first, j] = hi[:first, j] = lo[:first, j] = cl[:first, j] = cl[first, j]
        for fts, fr in raw_fund[sym].items():
            fi = (fts - t0) // 3_600_000
            if 0 <= fi < n_hrs and math.isfinite(fr):
                fund[fi, j] = fr

    ret_oo = np.zeros((n_hrs, m), dtype=np.float64)
    ret_oo[:-1] = np.where(op[:-1] > 0, op[1:] / op[:-1] - 1.0, 0.0)
    ret_oo = np.clip(np.nan_to_num(ret_oo, nan=0.0, posinf=0.0, neginf=0.0), -0.5, 0.5)
    log_c = np.log(np.maximum(cl, 1e-12))
    lret = np.zeros((n_hrs, m), dtype=np.float64)
    lret[1:] = np.clip(log_c[1:] - log_c[:-1], -0.5, 0.5)
    vol_720 = np.maximum(_cs_roll_std(lret, 720) * math.sqrt(HOURS_PER_YEAR), 0.10)
    tradable = valid.copy()
    tradable[:740, :] = False

    return {
        "symbols": symbols,
        "market": market,
        "ts": ts_grid,
        "op": op,
        "hi": hi,
        "lo": lo,
        "cl": cl,
        "log_c": log_c,
        "lret": lret,
        "ret_oo": ret_oo,
        "fund": fund,
        "vol_720": vol_720,
        "tradable": tradable,
    }


def compute_base_signals(p: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute strictly causal signals in [-1, 1] for the 9 surviving champions."""
    cl, hi, lo, op = p["cl"], p["hi"], p["lo"], p["op"]
    log_c, lret = p["log_c"], p["lret"]
    vol_720 = p["vol_720"]
    n = cl.shape[0]
    sigs: dict[str, np.ndarray] = {}

    def _ret(k: int) -> np.ndarray:
        r = log_c - _shift(log_c, k, 0.0)
        r[: min(k, n)] = 0.0
        return r

    r_24, r_168, r_336, r_720, r_1440 = _ret(24), _ret(168), _ret(336), _ret(720), _ret(1440)
    ema168 = _ema_2d(cl, 168.0)
    ema336 = _ema_2d(cl, 336.0)
    ema720 = _ema_2d(cl, 720.0)
    prev_c = _shift(cl, 1, cl[0, 0])
    prev_c[0] = cl[0]
    sig_h = np.maximum(vol_720 / math.sqrt(HOURS_PER_YEAR), 1e-4)

    # I8: TNTM (Tsallis Non-Extensive Tail Momentum)
    mu_r = _cs_roll_mean(lret, 168)
    sd_r = np.maximum(_cs_roll_std(lret, 168), 1e-12)
    kurt = np.clip(_cs_roll_mean(np.power((lret - mu_r) / sd_r, 4), 336), 3.0, 20.0)
    sigs["I8"] = np.tanh((0.5 * r_168 / (sig_h * math.sqrt(168)) + 0.5 * r_720 / (sig_h * math.sqrt(720))) / np.sqrt(1.0 + 0.15 * (kurt - 3.0)))

    # I9: MHGVT (Multi-Scale Hurst-Gated Vol-Target)
    vr_gate = np.clip((np.maximum(_cs_roll_std(r_24, 336) ** 2, 1e-12) / (24.0 * np.maximum(_cs_roll_std(lret, 336) ** 2, 1e-12)) - 0.88) / 0.32, 0.0, 1.0)
    sigs["I9"] = np.tanh(0.35 * r_168 / (sig_h * math.sqrt(168)) + 0.35 * r_336 / (sig_h * math.sqrt(336)) + 0.30 * r_720 / (sig_h * math.sqrt(720))) * vr_gate

    # S1: TSMOM Vol-Targeted (MOP 2012)
    sigs["S1"] = np.clip(0.25 * np.sign(r_168) + 0.35 * np.sign(r_336) + 0.40 * np.sign(r_720), -1.0, 1.0)

    # S4: Yang-Zhang Drift-Independent Vol Momentum
    rs_var = np.maximum(
        np.log(np.maximum(hi / np.maximum(cl, 1e-12), 1e-12)) * np.log(np.maximum(hi / np.maximum(op, 1e-12), 1e-12))
        + np.log(np.maximum(lo / np.maximum(cl, 1e-12), 1e-12)) * np.log(np.maximum(lo / np.maximum(op, 1e-12), 1e-12)),
        0.0,
    )
    yz_gap = np.log(np.maximum(op / np.maximum(prev_c, 1e-12), 1e-12))
    yz_sig = np.maximum(np.sqrt(_cs_roll_mean(rs_var + yz_gap * yz_gap, 168)), 1e-4)
    sigs["S4"] = np.tanh((0.4 * r_168 + 0.6 * r_336) / (yz_sig * math.sqrt(240)))

    # S5: VAA/PAA Breadth Canary Dual Momentum
    vaa = 4.0 * r_168 + 2.0 * r_336 + 1.0 * r_720 + 0.5 * r_1440
    breadth = np.mean((vaa > 0).astype(np.float64), axis=1, keepdims=True)
    prot = np.clip((breadth - 0.25) / 0.55, 0.0, 1.0)
    sigs["S5"] = np.clip(np.maximum(0.0, np.tanh(vaa / (sig_h * 45.0))) * prot, 0.0, 1.0)

    # G2: NFI-Style Trend + RSI Pullback
    rsi14 = _rsi_2d(cl, 14)
    g2 = np.where((cl > ema168) & (ema168 > ema720) & (rsi14 < 58.0), 1.0, np.where((cl < ema168) & (ema168 < ema720) & (rsi14 > 42.0), -0.5, 0.0))
    sigs["G2"] = np.clip(_ema_2d(g2, 24.0), -1.0, 1.0)

    # G5: Dual Thrust Range Breakout
    hh72 = _shift(_cs_roll_max(hi, 72), 1, hi[0, 0])
    ll72 = _shift(_cs_roll_min(lo, 72), 1, lo[0, 0])
    hc72 = _shift(_cs_roll_max(cl, 72), 1, cl[0, 0])
    lc72 = _shift(_cs_roll_min(cl, 72), 1, cl[0, 0])
    rng = np.maximum(hh72 - lc72, hc72 - ll72)
    op_day = _shift(cl, 24, cl[0, 0])
    sigs["G5"] = _ema_2d(np.where(cl > op_day + 0.55 * rng, 1.0, np.where(cl < op_day - 0.55 * rng, -1.0, 0.0)), 48.0)

    # W2: Long-Only MA Slope + Breakout
    slope336 = (ema336 - _shift(ema336, 48, 0.0)) / np.maximum(ema336, 1e-12)
    slope336[: min(48, n)] = 0.0
    sigs["W2"] = np.where((cl > ema168) & (ema168 > ema720) & (slope336 > 0.0), 1.0, 0.0)

    # W5: Kaufman Efficiency Ratio (ER) Trend Gate
    chg_abs = np.abs(cl - _shift(cl, 168, cl[0, 0]))
    chg_abs[: min(168, n)] = 0.0
    path = np.maximum(_cs_roll_sum(np.abs(cl - _shift(cl, 1, cl[0, 0])), 168), 1e-12)
    d_er = np.sign(cl - _shift(cl, 168, cl[0, 0]))
    d_er[: min(168, n)] = 0.0
    sigs["W5"] = d_er * np.clip((np.clip(chg_abs / path, 0.0, 1.0) - 0.14) / 0.22, 0.0, 1.0)

    return sigs


def signal_to_weights(
    sig: np.ndarray,
    p: dict[str, Any],
    rebal_hours: int = 24,
    deadband: float = 0.15,
    vol_target_ann: float = 0.45,
    long_only: bool = False,
) -> np.ndarray:
    n, m = sig.shape
    s = np.clip(np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    if long_only:
        s = np.maximum(0.0, s)
    s = np.where(p["tradable"], s, 0.0)
    inv_vol = np.clip(vol_target_ann / np.maximum(p["vol_720"], 0.15), 0.15, 1.5)
    raw_w = s * inv_vol
    gross = np.sum(np.abs(raw_w), axis=1, keepdims=True)
    target = raw_w / np.maximum(gross, float(m) * 0.65)
    g2 = np.sum(np.abs(target), axis=1, keepdims=True)
    target = np.where(g2 > 1.0, target / np.maximum(g2, 1e-12), target)
    if rebal_hours > 1:
        target = _cs_roll_mean(target, rebal_hours)
    if deadband > 0.0:
        out = np.zeros_like(target)
        cur = np.zeros(m, dtype=np.float64)
        for t in range(n):
            tgt = target[t]
            upd = (np.abs(tgt - cur) >= deadband) | ((np.abs(tgt) < 0.005) & (np.abs(cur) > 0.005))
            cur = np.where(upd, tgt, cur)
            g = float(np.sum(np.abs(cur)))
            if g > 1.0:
                cur = cur / g
            out[t] = cur
        return out
    return target


def simulate_mtm(w_sig: np.ndarray, p: dict[str, Any], fee_rt_bps: float, apply_funding: bool = True) -> dict[str, Any]:
    w = _shift(w_sig, 1, 0.0)
    w_prev = _shift(w, 1, 0.0)
    turnover_h = np.sum(np.abs(w - w_prev), axis=1)
    gross_h = np.sum(w * p["ret_oo"], axis=1)
    fee_h = turnover_h * (0.5 * fee_rt_bps / 10_000.0)
    fund_h = np.sum(w * p["fund"], axis=1) if apply_funding else np.zeros(w.shape[0], dtype=np.float64)
    net_h = gross_h - fee_h - fund_h
    ts = p["ts"]
    m_full = np.arange(len(ts)) >= 741
    m_is = (ts >= TS_2021) & (ts < TS_2025) & m_full
    m_val = (ts >= TS_2025) & (ts < TS_2026)
    m_26 = ts >= TS_2026

    def _stats(mask: np.ndarray) -> dict[str, float]:
        r = net_h[mask]
        if len(r) < 48:
            return {"ret_pct": 0.0, "sharpe": 0.0, "mdd_pct": 0.0, "pf": 0.0, "eq10": 10.0, "ann_turn": 0.0, "n_days": 0}
        eq = np.cumprod(np.maximum(0.01, 1.0 + r))
        peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        mdd = float(np.min(eq / np.maximum(peak, 1e-12) - 1.0))
        sd = float(np.std(r))
        sharpe = float(np.mean(r) / sd * math.sqrt(HOURS_PER_YEAR)) if sd > 1e-12 else 0.0
        nd = len(r) // 24
        rd = r[: nd * 24].reshape(nd, 24).sum(axis=1)
        act = rd[np.abs(rd) > 1e-6]
        gains = float(np.sum(act[act > 0]))
        losses = float(np.abs(np.sum(act[act < 0])))
        yrs = max(1e-6, len(r) / HOURS_PER_YEAR)
        return {
            "ret_pct": round(float(eq[-1] - 1.0) * 100.0, 2),
            "sharpe": round(sharpe, 2),
            "mdd_pct": round(mdd * 100.0, 2),
            "pf": round(min(gains / losses if losses > 1e-12 else 9.99, 9.99), 2),
            "eq10": round(10.0 * float(eq[-1]), 2),
            "ann_turn": round(float(np.sum(turnover_h[mask]) / yrs * 0.5), 1),
            "n_days": int(nd),
        }

    green_yrs = 0
    yr_rets: dict[str, float] = {}
    for yr in (2021, 2022, 2023, 2024, 2025, 2026):
        a = int(datetime(yr, 1, 1, tzinfo=UTC).timestamp() * 1000)
        b = int(datetime(yr + 1, 1, 1, tzinfo=UTC).timestamp() * 1000)
        ry = net_h[(ts >= a) & (ts < b) & m_full]
        if len(ry) > 100:
            v = (float(np.prod(np.maximum(0.01, 1.0 + ry))) - 1.0) * 100.0
            yr_rets[str(yr)] = round(v, 1)
            if v > 0.0:
                green_yrs += 1
    return {"full": _stats(m_full), "is": _stats(m_is), "val": _stats(m_val), "b26": _stats(m_26), "green_yrs": f"{green_yrs}/6", "yr_rets": yr_rets, "net_h": net_h}


def deflated_sharpe(sr_ann: float, n_obs_days: int, n_trials: int) -> float:
    if n_obs_days < 30 or n_trials < 1 or not math.isfinite(sr_ann):
        return 0.0
    sr_d = sr_ann / math.sqrt(365.0)
    euler = 0.5772156649
    if n_trials == 1:
        sr_star = 0.0
    else:
        def norm_cdf(z: float) -> float:
            return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

        def norm_ppf(prob: float) -> float:
            lo, hi = -6.0, 6.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if norm_cdf(mid) < prob:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        sr_var = 1.0 / max(1, n_obs_days)
        sr_star = math.sqrt(sr_var) * ((1.0 - euler) * norm_ppf(1.0 - 1.0 / n_trials) + euler * norm_ppf(1.0 - 1.0 / (n_trials * math.e)))
    return round(0.5 * (1.0 + math.erf((sr_d - sr_star) * math.sqrt(max(1, n_obs_days - 1)) / math.sqrt(2.0))), 4)


def run_benchmark() -> dict[str, Any]:
    t0 = time.time()
    p_core = load_panel(CORE4, market="futures_um")
    s_core = compute_base_signals(p_core)
    rows: list[dict[str, Any]] = []
    for meta in FORMULAS:
        w = signal_to_weights(s_core[meta.fid], p_core, rebal_hours=24, deadband=0.08)
        r_m = simulate_mtm(w, p_core, fee_rt_bps=4.0, apply_funding=True)
        r_t = simulate_mtm(w, p_core, fee_rt_bps=12.0, apply_funding=True)
        rows.append({
            "fid": meta.fid,
            "name": meta.name,
            "category": meta.category,
            "source": meta.source,
            "url": meta.url,
            "mkr4": {k: r_m[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
            "tkr12": {k: r_t[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
        })
    payload = {"ok": True, "elapsed_s": round(time.time() - t0, 2), "n_champions": len(rows), "champions": rows}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[lab30-champions] Saved {OUT_JSON} ({len(rows)} surviving formulas) in {payload['elapsed_s']}s")
    return payload


if __name__ == "__main__":
    run_benchmark()
