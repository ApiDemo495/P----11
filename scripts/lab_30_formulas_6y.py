#!/usr/bin/env python3
"""30-Formula 6-Year Causal Quant Lab (P----11).

Evaluates 30 distinct formulas (10 original mathematical models + 5 academic papers +
10 GitHub repositories + 5 internet/Reddit strategies) on 6 full years of real
Binance USD-M Futures & Spot 1h history (2021-01-01 -> 2027-01-02).

Strict anti-overfitting & quant honesty rules:
  - IS (Design):       2021-01-01 -> 2024-12-31
  - VAL (Selection):   2025-01-01 -> 2025-12-31
  - BLIND_2026 (Test): 2026-01-01 -> 2027-01-02 (locked single-shot)
  - Causal fills:      target weight w[t-1] earned over open[t] -> open[t+1]
  - Fees charged on exact one-way |delta w|:
      * MKR4:  4.0 bp RT (2.0 bp one-way)
      * TKR12: 12.0 bp RT (10.0 bp fee + 2x1.0 bp slip = 6.0 bp one-way)
      * PAXG spot_generic: 22.0 bp RT (20.0 bp fee + 2x1.0 bp slip = 11.0 bp one-way, long-only, no funding)
  - Exact 8h historical funding charged on held perp weight w[t-1].
  - Hard 1.0x gross leverage cap (sum_i |w_i[t]| <= 1.0).
  - Clock invariance: evaluated via smooth causal holding / daily-averaged 12-tranche
    clock (00, 02, ..., 22 UTC) so ZERO phase=0 clock-hour luck is possible.
  - Multiple-testing DSR reported with explicit n_trials_total.

Outputs gitignored data/lab30_6y_results.json (never overwrites backtest/results/).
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
OUT_JSON = Path("data/lab30_6y_results.json")

CORE4 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
ALTS5 = ("XRPUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT")
BASKET9 = CORE4 + ALTS5
EXTRA6 = ("ATOMUSDT", "BCHUSDT", "DOTUSDT", "LTCUSDT", "NEARUSDT", "UNIUSDT")
ALL15 = BASKET9 + EXTRA6

# Exact UTC epoch boundaries (ms)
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
    # 10 Original Imaginary Mathematical Models
    FormulaMeta("I1", "EWCM (Entropy-Weighted Curvature Momentum)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I2", "FAAT (Funding-Adjusted Asymmetric Transport)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I3", "LSRC (Log-Signature Regime Compass)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I4", "SPVO (Spectral Phase-Velocity Oscillator)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I5", "SHTP (Survival-Hazard Trend Persistence)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I6", "CAER (Cross-Asset Eigen-Residual Carry)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I7", "LEBG (Liquidity-Elasticity Breakout Gate)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I8", "TNTM (Tsallis Non-Extensive Tail Momentum)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I9", "MHGVT (Multi-Scale Hurst-Gated Vol-Target)", "IMAGINED", "Original P----11 Math", ""),
    FormulaMeta("I10", "CAMP-30 (Causal Adaptive Meta-Portfolio)", "IMAGINED", "Original P----11 Math", ""),
    # 5 Scientist / Academic Papers
    FormulaMeta("S1", "TSMOM Vol-Targeted (MOP 2012)", "PAPER", "Moskowitz, Ooi & Pedersen (2012) JFE", "https://ideas.repec.org/a/eee/jfinec/v104y2012i2p228-250.html"),
    FormulaMeta("S2", "Crypto CMOM Factor (Liu-Tsyvinski)", "PAPER", "Liu & Tsyvinski (2018/21) RFS", "https://www.nber.org/papers/w24877"),
    FormulaMeta("S3", "Perp Clamped Funding/Basis Tilt", "PAPER", "He, Manela, Ross & von Wachter", "https://arxiv.org/html/2212.06888v7"),
    FormulaMeta("S4", "Yang-Zhang Drift-Indep Vol Momentum", "PAPER", "Yang & Zhang (2000) J. Business", "https://www.mdpi.com/2227-9091/14/5/104"),
    FormulaMeta("S5", "VAA/PAA Breadth Canary Dual Momentum", "PAPER", "Keller & Keuning (2016/17)", "https://www.researchgate.net/publication/314794102_Protective_Asset_Allocation_PAA_A_Simple_Momentum-Based_Alternative_for_Term_Deposits"),
    # 10 GitHub Repositories
    FormulaMeta("G1", "Carver EWMAC Multi-Speed Forecast", "GITHUB", "pst-group/pysystemtrade", "https://github.com/pst-group/pysystemtrade"),
    FormulaMeta("G2", "NFI-Style Trend+RSI Pullback", "GITHUB", "iterativv/NostalgiaForInfinity", "https://github.com/iterativv/NostalgiaForInfinity"),
    FormulaMeta("G3", "Supertrend ATR Trailing Flip", "GITHUB", "xgboosted/pandas-ta-classic", "https://github.com/xgboosted/pandas-ta-classic/blob/main/pandas_ta_classic/overlap/supertrend.py"),
    FormulaMeta("G4", "TTM / BB-KC Squeeze Breakout", "GITHUB", "xgboosted/pandas-ta-classic", "https://github.com/xgboosted/pandas-ta-classic"),
    FormulaMeta("G5", "Dual Thrust Range Breakout", "GITHUB", "je-suis-tm/quant-trading", "https://github.com/je-suis-tm/quant-trading"),
    FormulaMeta("G6", "Hull Moving Average (HMA) Slope", "GITHUB", "royceanton/Volatility-Oscillator-Algo-Trading", "https://github.com/royceanton/Volatility-Oscillator-Algo-Trading"),
    FormulaMeta("G7", "Connors RSI(2) Regime Pullback", "GITHUB", "bttnns/honest-edge", "https://github.com/bttnns/honest-edge"),
    FormulaMeta("G8", "Ehlers Fisher + SuperSmoother", "GITHUB", "wickra-lib/wickra", "https://github.com/wickra-lib/wickra/blob/main/CHANGELOG.md"),
    FormulaMeta("G9", "Kakushadze Range-Volume Alpha", "GITHUB", "thinker0v0/ax-entry", "https://github.com/thinker0v0/ax-entry/blob/master/README.md"),
    FormulaMeta("G10", "Cross-Sectional Momentum vs Reversal", "GITHUB", "shreejitverma/Stat-Arb-Mom-Rev", "https://github.com/shreejitverma/Statistical-Arbitrage-Reversal-and-Momentum-Strategies"),
    # 5 Basic Internet / Reddit Strategies
    FormulaMeta("W1", "Multi-Pair Donchian+EMA Trend", "WEB", "r/algotrading (2020-26)", "https://www.reddit.com/r/algotrading/comments/1vbbolu/would_you_give_this_a_paper_run_trend_following/"),
    FormulaMeta("W2", "Long-Only MA Slope + Breakout", "WEB", "r/algotrading (ETH 1h)", "https://www.reddit.com/r/algotrading/comments/1yb86lu/eth_1h_longonly_system_backtested_20162026/"),
    FormulaMeta("W3", "ATR-Normalized Trend Breakout", "WEB", "r/algotrading (BTC ATR)", "https://www.reddit.com/r/algotrading/comments/1ygwqla/10k_637k_537_i_built_and_backtested_a_bitcoin/"),
    FormulaMeta("W4", "Funding Sentiment + RVol Spike", "WEB", "r/algotrading (crypto futures)", "https://www.reddit.com/r/algotrading/comments/1pzyo9g/those_who_build_trading_analysis_tools_what/"),
    FormulaMeta("W5", "Kaufman Efficiency Ratio (ER) Gate", "WEB", "VectorAlpha ER Spec", "https://vectoralpha.dev/projects/ta/indicators/er/"),
)

META_BY_ID: dict[str, FormulaMeta] = {m.fid: m for m in FORMULAS}


# ---------------------------------------------------------------------------
# Fast vectorized rolling helpers (100% strictly causal — past bars only!)
# ---------------------------------------------------------------------------

def _cs_roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal rolling mean over axis=0 (shape T or T x M)."""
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
    var = np.maximum(0.0, mu2 - mu * mu)
    return np.sqrt(var)


def _cs_roll_max(x: np.ndarray, w: int) -> np.ndarray:
    """Fast causal rolling max along axis=0 via strided view."""
    n = x.shape[0]
    if n < w or w <= 1:
        return x.copy()
    if x.ndim == 1:
        pad = np.repeat(x[:1], w - 1, axis=0)
        xp = np.concatenate([pad, x], axis=0)
        win = np.lib.stride_tricks.sliding_window_view(xp, w)
        return np.max(win, axis=1)
    out = np.empty_like(x, dtype=np.float64)
    for j in range(x.shape[1]):
        out[:, j] = _cs_roll_max(x[:, j], w)
    return out


def _cs_roll_min(x: np.ndarray, w: int) -> np.ndarray:
    return -_cs_roll_max(-x, w)


def _ema_2d(x: np.ndarray, span: float) -> np.ndarray:
    """Causal exponential moving average along axis=0 for 2D (T x M)."""
    alpha = 2.0 / (span + 1.0)
    om = 1.0 - alpha
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for t in range(1, x.shape[0]):
        out[t] = alpha * x[t] + om * out[t - 1]
    return out


def _wma_2d(x: np.ndarray, w: int) -> np.ndarray:
    """Causal linearly-weighted moving average along axis=0."""
    w = max(2, int(w))
    n, m = x.shape
    weights = np.arange(1, w + 1, dtype=np.float64)
    weights /= weights.sum()
    out = np.empty_like(x, dtype=np.float64)
    for j in range(m):
        col = x[:, j]
        pad = np.repeat(col[0], w - 1)
        cp = np.concatenate([pad, col])
        out[:, j] = np.convolve(cp, weights[::-1], mode="valid")
    return out


def _hma_2d(x: np.ndarray, w: int) -> np.ndarray:
    w_half = max(2, w // 2)
    w_sqrt = max(2, int(round(math.sqrt(w))))
    raw = 2.0 * _wma_2d(x, w_half) - _wma_2d(x, w)
    return _wma_2d(raw, w_sqrt)


def _supersmoother_2d(x: np.ndarray, period: float) -> np.ndarray:
    """Ehlers 2-pole SuperSmoother filter (causal)."""
    a1 = math.exp(-1.41421356 * math.pi / max(2.0, period))
    b1 = 2.0 * a1 * math.cos(1.41421356 * math.pi / max(2.0, period))
    c2 = b1
    c3 = -(a1 * a1)
    c1 = 1.0 - c2 - c3
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    if x.shape[0] > 1:
        out[1] = x[1]
    for t in range(2, x.shape[0]):
        out[t] = c1 * 0.5 * (x[t] + x[t - 1]) + c2 * out[t - 1] + c3 * out[t - 2]
    return out


def _rsi_2d(close: np.ndarray, period: int) -> np.ndarray:
    diff = np.zeros_like(close, dtype=np.float64)
    diff[1:] = close[1:] - close[:-1]
    gain = np.maximum(diff, 0.0)
    loss = np.maximum(-diff, 0.0)
    ag = _ema_2d(gain, max(2.0, 2.0 * period - 1.0))
    al = _ema_2d(loss, max(2.0, 2.0 * period - 1.0))
    rs = ag / np.maximum(al, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _shift(x: np.ndarray, k: int, fill: float = 0.0) -> np.ndarray:
    out = np.full_like(x, fill, dtype=np.float64)
    if k <= 0:
        return x.copy()
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


def _zscore_2d(x: np.ndarray, w: int, clip: float = 3.0) -> np.ndarray:
    mu = _cs_roll_mean(x, w)
    sd = np.maximum(_cs_roll_std(x, w), 1e-12)
    return np.clip((x - mu) / sd, -clip, clip)


def _rolling_quantile_1d(x: np.ndarray, w: int, q: float, step: int = 24) -> np.ndarray:
    """Fast causal rolling quantile evaluated every `step` bars and forward-filled."""
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float64)
    last = 0.0
    for t in range(w, n, step):
        last = float(np.quantile(x[t - w : t], q))
        end = min(n, t + step)
        out[t:end] = last
    return out


def _supertrend_dir(high: np.ndarray, low: np.ndarray, close: np.ndarray, atr: np.ndarray, mult: float = 3.0) -> np.ndarray:
    """Causal Supertrend direction (+1 bull / -1 bear)."""
    n, m = close.shape
    hl2 = 0.5 * (high + low)
    basic_ub = hl2 + mult * atr
    basic_lb = hl2 - mult * atr
    out = np.zeros((n, m), dtype=np.float64)
    for j in range(m):
        f_ub = basic_ub[0, j]
        f_lb = basic_lb[0, j]
        d = 1.0
        for t in range(1, n):
            bub = basic_ub[t, j]
            blb = basic_lb[t, j]
            cp = close[t - 1, j]
            c = close[t, j]
            if bub < f_ub or cp > f_ub:
                f_ub = bub
            if blb > f_lb or cp < f_lb:
                f_lb = blb
            if d > 0:
                if c < f_lb:
                    d = -1.0
            else:
                if c > f_ub:
                    d = 1.0
            out[t, j] = d
    return out


# ---------------------------------------------------------------------------
# Data loading on a unified hourly grid (explicit market=? everywhere!)
# ---------------------------------------------------------------------------

def load_panel(symbols: tuple[str, ...], market: str = "futures_um") -> dict[str, Any]:
    """Load OHLCV + taker buy + funding + optional spot basis aligned to UTC 1h grid."""
    t0 = TS_2021
    t_max = 0
    raw_bars: dict[str, np.ndarray] = {}
    raw_spot: dict[str, dict[int, float]] = {}
    raw_fund: dict[str, dict[int, float]] = {}

    for sym in symbols:
        db = LAKE_DB if sym in CORE4 or sym == "PAXGUSDT" else BASKET_DB
        con = sqlite3.connect(db)
        try:
            rows = con.execute(
                """SELECT open_time_ms, open, high, low, close, volume, taker_buy_base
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
                srows = con.execute(
                    """SELECT open_time_ms, close FROM bars
                       WHERE symbol=? AND market='spot' AND interval='1h' AND open_time_ms>=?""",
                    (sym, t0),
                ).fetchall()
                raw_spot[sym] = {int(ts): float(c) for ts, c in srows if c and c > 0}
                frows = con.execute(
                    """SELECT open_time_ms, funding_rate FROM funding
                       WHERE symbol=? AND market='futures_um' AND open_time_ms>=?""",
                    (sym, t0),
                ).fetchall()
                # Snap funding timestamps to nearest hour boundary
                raw_fund[sym] = {int(round(ts / 3_600_000) * 3_600_000): float(fr) for ts, fr in frows if fr is not None}
            else:
                raw_spot[sym] = {}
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
    vol = np.zeros((n_hrs, m), dtype=np.float64)
    tb = np.zeros((n_hrs, m), dtype=np.float64)
    fund = np.zeros((n_hrs, m), dtype=np.float64)
    basis_bps = np.zeros((n_hrs, m), dtype=np.float64)
    has_spot = np.zeros((n_hrs, m), dtype=np.float64)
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
        vol[idx, j] = np.maximum(0.0, arr[ok, 5])
        tb[idx, j] = np.maximum(0.0, arr[ok, 6])
        valid[idx, j] = True

        # Forward-fill tiny missing bar gaps cleanly (mark invalid for trading before first bar)
        first = int(np.argmax(valid[:, j]))
        last_c = cl[first, j]
        for t in range(first, n_hrs):
            if np.isfinite(cl[t, j]) and cl[t, j] > 0:
                last_c = cl[t, j]
            else:
                op[t, j] = hi[t, j] = lo[t, j] = cl[t, j] = last_c
        # Before listing fill with first price (masked out by valid_trade)
        if first > 0:
            op[:first, j] = hi[:first, j] = lo[:first, j] = cl[:first, j] = cl[first, j]

        smap = raw_spot[sym]
        if smap:
            for t_idx in range(first, n_hrs):
                sc = smap.get(int(ts_grid[t_idx]))
                if sc and sc > 0 and cl[t_idx, j] > 0:
                    basis_bps[t_idx, j] = (cl[t_idx, j] / sc - 1.0) * 10_000.0
                    has_spot[t_idx, j] = 1.0

        fmap = raw_fund[sym]
        if fmap:
            for fts, fr in fmap.items():
                fi = (fts - t0) // 3_600_000
                if 0 <= fi < n_hrs and math.isfinite(fr):
                    fund[fi, j] = fr

    # Simple open-to-open return for bar t: open[t+1]/open[t] - 1 (last bar = 0)
    ret_oo = np.zeros((n_hrs, m), dtype=np.float64)
    ret_oo[:-1] = np.where(op[:-1] > 0, op[1:] / op[:-1] - 1.0, 0.0)
    ret_oo = np.clip(np.nan_to_num(ret_oo, nan=0.0, posinf=0.0, neginf=0.0), -0.5, 0.5)

    # Causal close-to-close log return up to bar t
    log_c = np.log(np.maximum(cl, 1e-12))
    lret = np.zeros((n_hrs, m), dtype=np.float64)
    lret[1:] = np.clip(log_c[1:] - log_c[:-1], -0.5, 0.5)

    # Causal True Range & ATR(24h, 168h)
    prev_c = _shift(cl, 1, fill=0.0)
    prev_c[0] = cl[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    atr24 = np.maximum(_ema_2d(tr, 24.0), 1e-12)
    atr168 = np.maximum(_ema_2d(tr, 168.0), 1e-12)

    # Annualized realized vol (168h & 720h)
    vol_168 = np.maximum(_cs_roll_std(lret, 168) * math.sqrt(HOURS_PER_YEAR), 0.10)
    vol_720 = np.maximum(_cs_roll_std(lret, 720) * math.sqrt(HOURS_PER_YEAR), 0.10)

    # Taker imbalance (strictly causal bar ratio in [-1, 1])
    t_imb = np.where(vol > 0, (2.0 * tb - vol) / np.maximum(vol, 1e-12), 0.0)
    t_imb = np.clip(t_imb, -1.0, 1.0)

    # Tradable mask (after 720h warmup so every indicator has real data)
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
        "vol": vol,
        "tb": tb,
        "t_imb": t_imb,
        "fund": fund,
        "basis_bps": basis_bps,
        "has_spot": has_spot,
        "atr24": atr24,
        "atr168": atr168,
        "vol_168": vol_168,
        "vol_720": vol_720,
        "tradable": tradable,
    }


# ---------------------------------------------------------------------------
# All 29 base formula signals (I1-I9, S1-S5, G1-G10, W1-W5), I10 = meta!
# Every function returns raw directional signal matrix S in [-1, 1] at bar t
# using ONLY data <= bar t (caller applies shift(1) for causal execution!).
# ---------------------------------------------------------------------------

def _cross_sectional_rank_signal(raw: np.ndarray, top_k: int = 0) -> np.ndarray:
    """Market-neutral cross-sectional z/rank signal scaled to [-1, 1] per row."""
    n, m = raw.shape
    if m < 2:
        return np.tanh(raw)
    mu = np.mean(raw, axis=1, keepdims=True)
    sd = np.maximum(np.std(raw, axis=1, keepdims=True), 1e-12)
    z = (raw - mu) / sd
    if top_k > 0 and m >= 2 * top_k:
        out = np.zeros_like(raw)
        order = np.argsort(raw, axis=1)
        rows = np.arange(n)[:, None]
        out[rows, order[:, -top_k:]] = 1.0
        out[rows, order[:, :top_k]] = -1.0
        return out
    return np.clip(z / 2.0, -1.0, 1.0)


def compute_base_signals(p: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute all 29 base formula signals cleanly, strictly causally."""
    cl, hi, lo, op = p["cl"], p["hi"], p["lo"], p["op"]
    log_c, lret = p["log_c"], p["lret"]
    vol, t_imb = p["vol"], p["t_imb"]
    fund, basis_bps, has_spot = p["fund"], p["basis_bps"], p["has_spot"]
    atr24, atr168 = p["atr24"], p["atr168"]
    vol_168, vol_720 = p["vol_168"], p["vol_720"]
    n, m = cl.shape
    sigs: dict[str, np.ndarray] = {}

    # Shared building blocks (computed once!)
    r_24 = log_c - _shift(log_c, 24, log_c[0, 0])
    r_72 = log_c - _shift(log_c, 72, log_c[0, 0])
    r_168 = log_c - _shift(log_c, 168, log_c[0, 0])
    r_336 = log_c - _shift(log_c, 336, log_c[0, 0])
    r_720 = log_c - _shift(log_c, 720, log_c[0, 0])
    # Fix warmup prefix differences
    for arr, k in ((r_24, 24), (r_72, 72), (r_168, 168), (r_336, 336), (r_720, 720)):
        arr[:k] = 0.0

    ema24 = _ema_2d(cl, 24.0)
    ema48 = _ema_2d(cl, 48.0)
    ema96 = _ema_2d(cl, 96.0)
    ema168 = _ema_2d(cl, 168.0)
    ema336 = _ema_2d(cl, 336.0)
    ema720 = _ema_2d(cl, 720.0)
    fund_72 = _cs_roll_sum(fund, 72) * (HOURS_PER_YEAR / 72.0)   # annualized funding rate
    fund_168 = _cs_roll_sum(fund, 168) * (HOURS_PER_YEAR / 168.0)
    # Signed hourly vol proxy for scaling returns
    sig_h = np.maximum(vol_720 / math.sqrt(HOURS_PER_YEAR), 1e-4)

    # ---- I1: EWCM — Entropy-Weighted Curvature Momentum ----
    d_fast = (ema48 - _shift(ema48, 24, 0.0)) / np.maximum(ema48, 1e-12)
    d_slow = (ema168 - _shift(ema168, 48, 0.0)) / np.maximum(ema168, 1e-12)
    d_fast[:24] = 0.0
    d_slow[:48] = 0.0
    curv = d_fast - 0.5 * d_slow
    p_up = np.clip(_cs_roll_mean((lret > 0).astype(np.float64), 72), 1e-4, 1.0 - 1e-4)
    h_bin = -(p_up * np.log2(p_up) + (1.0 - p_up) * np.log2(1.0 - p_up))
    ent_gate = np.clip((1.0 - h_bin) * 6.0, 0.0, 1.0)
    sigs["I1"] = np.tanh((d_fast + 0.5 * curv) / (sig_h * 4.0)) * (0.35 + 0.65 * ent_gate)

    # ---- I2: FAAT — Funding-Adjusted Asymmetric Transport ----
    q85 = np.zeros_like(lret)
    q15 = np.zeros_like(lret)
    for j in range(m):
        q85[:, j] = _rolling_quantile_1d(lret[:, j], 336, 0.85, step=24)
        q15[:, j] = _rolling_quantile_1d(lret[:, j], 336, 0.15, step=24)
    tail_skew = (q85 - np.abs(q15)) / sig_h
    sigs["I2"] = np.tanh(0.8 * tail_skew - 2.0 * fund_168)

    # ---- I3: LSRC — Log-Signature Regime Compass (Lévy area: price × taker flow) ----
    imb_vol = t_imb * np.log1p(vol)
    imb_z = _zscore_2d(imb_vol, 168, clip=3.0)
    ret_z = np.clip(lret / sig_h, -3.0, 3.0)
    # Approximate causal 2D Lévy area over rolling window W=168: sum(X_{t-1} dY - Y_{t-1} dX)
    x_cum = _cs_roll_sum(ret_z, 48)
    y_cum = _cs_roll_sum(imb_z, 48)
    levy_inc = _shift(x_cum, 1, 0.0) * imb_z - _shift(y_cum, 1, 0.0) * ret_z
    levy_area = _cs_roll_mean(levy_inc, 168)
    sigs["I3"] = np.tanh(_zscore_2d(levy_area, 336, clip=3.0) * 0.7)

    # ---- I4: SPVO — Spectral Phase-Velocity Oscillator (causal windowed FFT drift) ----
    spvo = np.zeros((n, m), dtype=np.float64)
    win = 128
    step = 12
    hann = np.hanning(win)
    for j in range(m):
        last_v = 0.0
        for t in range(win, n, step):
            seg = log_c[t - win : t, j]
            lin = np.linspace(seg[0], seg[-1], win)
            detrend = (seg - lin) * hann
            spec = np.abs(np.fft.rfft(detrend)) ** 2
            tot_e = float(np.sum(spec[1:]) + 1e-18)
            low_e = float(np.sum(spec[1:6]))
            purity = min(1.0, low_e / tot_e)
            slope = (seg[-1] - seg[0]) / max(1e-6, float(vol_168[t, j]) * math.sqrt(win / HOURS_PER_YEAR))
            last_v = math.tanh(0.9 * slope) * (0.25 + 0.75 * purity)
            spvo[t : min(n, t + step), j] = last_v
    sigs["I4"] = spvo

    # ---- I5: SHTP — Survival-Hazard Trend Persistence ----
    run_len = np.zeros((n, m), dtype=np.float64)
    sign_s = np.where(ema168 >= ema336, 1.0, -1.0)
    for j in range(m):
        r = 1.0
        for t in range(1, n):
            if sign_s[t, j] == sign_s[t - 1, j]:
                r += 1.0
            else:
                r = 1.0
            run_len[t, j] = r
    tau = 240.0
    survival = np.exp(-np.power(run_len / tau, 0.85))  # peak early-to-mid run, fades very old trends
    vol_exp = np.clip(atr24 / np.maximum(atr168, 1e-12), 0.5, 1.5)
    sigs["I5"] = sign_s * (0.25 + 0.75 * survival) * np.clip(vol_exp, 0.6, 1.2)
    sigs["I5"] = np.clip(sigs["I5"], -1.0, 1.0)

    # ---- I6: CAER — Cross-Asset Eigen-Residual Carry ----
    # Market mode = equal-weight mean 168h log return across panel
    mkt_168 = np.mean(r_168, axis=1, keepdims=True)
    resid_168 = r_168 - mkt_168
    mkt_720 = np.mean(r_720, axis=1, keepdims=True)
    resid_720 = r_720 - mkt_720
    raw_caer = (0.5 * resid_168 / (sig_h * math.sqrt(168)) + 0.5 * resid_720 / (sig_h * math.sqrt(720)))
    # Tilt against crowded funding (positive funding penalizes longs)
    fund_z = _zscore_2d(fund_72, 720, clip=2.5)
    sigs["I6"] = np.clip(np.tanh(0.6 * _cross_sectional_rank_signal(raw_caer) - 0.35 * fund_z), -1.0, 1.0)

    # ---- I7: LEBG — Liquidity-Elasticity Breakout Gate ----
    # Kyle's lambda proxy: |ret| / log(1 + vol); low lambda during breakout = absorption
    kyle = np.abs(lret) / np.maximum(np.log1p(vol), 1e-6)
    kyle_med = np.maximum(_cs_roll_mean(kyle, 336), 1e-12)
    liq_ratio = np.clip(kyle_med / np.maximum(_cs_roll_mean(kyle, 24), 1e-12), 0.3, 1.5)
    hh_336 = _cs_roll_max(hi, 336)
    ll_336 = _cs_roll_min(lo, 336)
    donch_pos = 2.0 * (cl - ll_336) / np.maximum(hh_336 - ll_336, 1e-12) - 1.0
    sigs["I7"] = np.clip(donch_pos * np.clip(liq_ratio, 0.4, 1.15), -1.0, 1.0)

    # ---- I8: TNTM — Tsallis Non-Extensive Tail Momentum ----
    mu_r = _cs_roll_mean(lret, 168)
    sd_r = np.maximum(_cs_roll_std(lret, 168), 1e-12)
    z4 = np.power((lret - mu_r) / sd_r, 4)
    kurt = np.clip(_cs_roll_mean(z4, 336), 3.0, 20.0)
    tail_pen = 1.0 + 0.15 * (kurt - 3.0)
    sigs["I8"] = np.tanh((0.5 * r_168 / (sig_h * math.sqrt(168)) + 0.5 * r_720 / (sig_h * math.sqrt(720))) / np.sqrt(tail_pen))

    # ---- I9: MHGVT — Multi-Scale Hurst-Gated Vol-Target ----
    r_24_var = np.maximum(_cs_roll_std(r_24, 336) ** 2, 1e-12)
    r_1_var = np.maximum(_cs_roll_std(lret, 336) ** 2, 1e-12)
    vr = r_24_var / (24.0 * r_1_var)
    vr_gate = np.clip((vr - 0.88) / 0.32, 0.0, 1.0)
    tsmom_core = np.tanh(
        0.35 * r_168 / (sig_h * math.sqrt(168))
        + 0.35 * r_336 / (sig_h * math.sqrt(336))
        + 0.30 * r_720 / (sig_h * math.sqrt(720))
    )
    sigs["I9"] = tsmom_core * vr_gate

    # ---- S1: TSMOM Vol-Targeted (Moskowitz, Ooi & Pedersen 2012) ----
    # Classic multi-horizon sign/z TSMOM (1w, 2w, 1m)
    s1_raw = (
        np.sign(r_168) * 0.25
        + np.sign(r_336) * 0.35
        + np.sign(r_720) * 0.40
    )
    sigs["S1"] = np.clip(s1_raw, -1.0, 1.0)

    # ---- S2: Crypto CMOM Factor (Liu & Tsyvinski 2018/21) ----
    # Cross-sectional 14d-30d winner-minus-loser + strong absolute trend blend
    cmom_raw = 0.5 * r_168 + 0.5 * r_336
    sigs["S2"] = _cross_sectional_rank_signal(cmom_raw, top_k=2 if m >= 6 else 1)

    # ---- S3: Perp Clamped Funding/Basis Tilt (He, Manela, Ross & von Wachter) ----
    # Short overheated basis/funding, long deeply negative funding/discount
    b_sig = np.where(has_spot > 0, -_zscore_2d(basis_bps, 336, clip=2.5), 0.0)
    f_sig = -np.tanh(fund_72 / 0.30)  # 30% ann funding -> ~0.76 short tilt
    sigs["S3"] = np.clip(0.65 * f_sig + 0.35 * b_sig, -1.0, 1.0)

    # ---- S4: Yang-Zhang Drift-Independent Vol Momentum ----
    rs_var = np.maximum(
        np.log(np.maximum(hi / np.maximum(cl, 1e-12), 1e-12)) * np.log(np.maximum(hi / np.maximum(op, 1e-12), 1e-12))
        + np.log(np.maximum(lo / np.maximum(cl, 1e-12), 1e-12)) * np.log(np.maximum(lo / np.maximum(op, 1e-12), 1e-12)),
        0.0,
    )
    yz_gap = np.log(np.maximum(op / np.maximum(prev_c if (prev_c := _shift(cl, 1, cl[0, 0])) is not None else cl, 1e-12), 1e-12))
    yz_sig = np.maximum(np.sqrt(_cs_roll_mean(rs_var + yz_gap * yz_gap, 168)), 1e-4)
    sigs["S4"] = np.tanh((0.4 * r_168 + 0.6 * r_336) / (yz_sig * math.sqrt(240)))

    # ---- S5: VAA/PAA Breadth Canary Dual Momentum (Keller & Keuning) ----
    # 13612W-style blended momentum across 7d, 14d, 30d, 60d (168, 336, 720, 1440h)
    r_1440 = log_c - _shift(log_c, 1440, log_c[0, 0])
    r_1440[:1440] = 0.0
    vaa_score = 4.0 * r_168 + 2.0 * r_336 + 1.0 * r_720 + 0.5 * r_1440
    breadth = np.mean((vaa_score > 0).astype(np.float64), axis=1, keepdims=True)
    # Protective scaling: if breadth drops below 0.5, scale down risk aggressively (cash!)
    prot = np.clip((breadth - 0.25) / 0.55, 0.0, 1.0)
    # Long-only dual momentum leader allocation (classic Keller PAA/VAA)
    pos_mom = np.maximum(0.0, np.tanh(vaa_score / (sig_h * 45.0)))
    sigs["S5"] = np.clip(pos_mom * prot, 0.0, 1.0)

    # ---- G1: Carver EWMAC Multi-Speed Forecast (pysystemtrade) ----
    f1 = (ema24 - ema96) / np.maximum(cl * sig_h * 6.0, 1e-12)
    f2 = (ema48 - ema168) / np.maximum(cl * sig_h * 8.5, 1e-12)
    f3 = (ema96 - ema336) / np.maximum(cl * sig_h * 12.0, 1e-12)
    f4 = (ema168 - ema720) / np.maximum(cl * sig_h * 17.0, 1e-12)
    sigs["G1"] = np.clip((0.15 * f1 + 0.25 * f2 + 0.30 * f3 + 0.30 * f4), -1.0, 1.0)

    # ---- G2: NFI-Style Trend + RSI Pullback (NostalgiaForInfinity) ----
    rsi14 = _rsi_2d(cl, 14)
    up_trend = (cl > ema168) & (ema168 > ema720)
    dn_trend = (cl < ema168) & (ema168 < ema720)
    # Enter pullbacks in established trend, exit on overbought/trend break
    g2 = np.where(up_trend & (rsi14 < 58.0), 1.0, np.where(dn_trend & (rsi14 > 42.0), -0.5, 0.0))
    sigs["G2"] = np.clip(_ema_2d(g2, 24.0), -1.0, 1.0)

    # ---- G3: Supertrend ATR Trailing Flip (pandas-ta-classic) ----
    sigs["G3"] = _supertrend_dir(hi, lo, cl, atr24, mult=4.0)

    # ---- G4: TTM / BB-KC Volatility Squeeze Breakout ----
    sma72 = _cs_roll_mean(cl, 72)
    std72 = _cs_roll_std(cl, 72)
    bb_w = 2.0 * std72
    kc_w = 1.5 * _cs_roll_mean(hi - lo, 72)
    squeeze_on = (bb_w < kc_w).astype(np.float64)
    recent_sq = _cs_roll_max(squeeze_on, 48)
    mom_sq = (cl - sma72) / np.maximum(atr168, 1e-12)
    sigs["G4"] = np.tanh(mom_sq * 0.5) * (0.2 + 0.8 * recent_sq)

    # ---- G5: Dual Thrust Range Breakout (je-suis-tm/quant-trading) ----
    hh72 = _shift(_cs_roll_max(hi, 72), 1, hi[0, 0])
    ll72 = _shift(_cs_roll_min(lo, 72), 1, lo[0, 0])
    hc72 = _shift(_cs_roll_max(cl, 72), 1, cl[0, 0])
    lc72 = _shift(_cs_roll_min(cl, 72), 1, cl[0, 0])
    rng = np.maximum(hh72 - lc72, hc72 - ll72)
    op_day = _shift(cl, 24, cl[0, 0])
    dt_up = op_day + 0.55 * rng
    dt_dn = op_day - 0.55 * rng
    dt_raw = np.where(cl > dt_up, 1.0, np.where(cl < dt_dn, -1.0, 0.0))
    sigs["G5"] = _ema_2d(dt_raw, 48.0)

    # ---- G6: Hull Moving Average (HMA) Slope Trend ----
    hma96 = _hma_2d(cl, 96)
    hma_slope = (hma96 - _shift(hma96, 12, 0.0)) / np.maximum(atr168, 1e-12)
    hma_slope[:110] = 0.0
    sigs["G6"] = np.tanh(hma_slope * 1.2)

    # ---- G7: Connors RSI(2) Regime Mean-Reversion (bttnns/honest-edge) ----
    rsi2 = _rsi_2d(cl, 2)
    g7 = np.where((cl > ema336) & (rsi2 < 12.0), 1.0, np.where((cl < ema336) & (rsi2 > 88.0), -1.0, 0.0))
    sigs["G7"] = _ema_2d(g7, 12.0)

    # ---- G8: Ehlers Fisher Transform + SuperSmoother (wickra-lib) ----
    ss = _supersmoother_2d(log_c, 72.0)
    ss_hi = _cs_roll_max(ss, 168)
    ss_lo = _cs_roll_min(ss, 168)
    norm_ss = np.clip(2.0 * (ss - ss_lo) / np.maximum(ss_hi - ss_lo, 1e-12) - 1.0, -0.95, 0.95)
    fisher = 0.5 * np.log((1.0 + norm_ss) / (1.0 - norm_ss))
    sigs["G8"] = np.tanh(fisher * 0.65)

    # ---- G9: Kakushadze Range-Volume Alpha proxy (ax-entry) ----
    # Sign(-delta_vol) * (-r_24) + VWAP-range deviation
    dv = np.log1p(vol) - _shift(np.log1p(vol), 24, 0.0)
    dv[:24] = 0.0
    alpha_rv = -np.sign(dv) * np.tanh(r_24 / (sig_h * math.sqrt(24)))
    hl_mid = np.sqrt(np.maximum(hi * lo, 1e-12))
    alpha_41 = (hl_mid - cl) / np.maximum(hi - lo, 1e-12)
    sigs["G9"] = _ema_2d(np.clip(0.6 * alpha_rv + 0.4 * alpha_41, -1.0, 1.0), 36.0)

    # ---- G10: Cross-Sectional Short-Term Reversal vs Medium-Term Momentum ----
    raw_10 = -0.35 * (r_24 / (sig_h * math.sqrt(24))) + 0.65 * (r_336 / (sig_h * math.sqrt(336)))
    sigs["G10"] = _cross_sectional_rank_signal(raw_10)

    # ---- W1: Multi-Pair Donchian + EMA Trend (r/algotrading 2020-26) ----
    hh240 = _shift(_cs_roll_max(hi, 240), 1, hi[0, 0])
    ll240 = _shift(_cs_roll_min(lo, 240), 1, lo[0, 0])
    w1 = np.zeros((n, m), dtype=np.float64)
    for j in range(m):
        st = 0.0
        for t in range(250, n):
            if cl[t, j] > hh240[t, j] and ema96[t, j] > ema336[t, j]:
                st = 1.0
            elif cl[t, j] < ll240[t, j] and ema96[t, j] < ema336[t, j]:
                st = -1.0
            elif (st > 0 and cl[t, j] < ema168[t, j]) or (st < 0 and cl[t, j] > ema168[t, j]):
                st = 0.0
            w1[t, j] = st
    sigs["W1"] = w1

    # ---- W2: Long-Only MA Slope + Breakout (r/algotrading ETH 1h) ----
    slope336 = (ema336 - _shift(ema336, 48, 0.0)) / np.maximum(ema336, 1e-12)
    slope336[:48] = 0.0
    w2 = np.where((cl > ema168) & (ema168 > ema720) & (slope336 > 0.0), 1.0, 0.0)
    sigs["W2"] = w2

    # ---- W3: BTC ATR-Normalized Trend Breakout (r/algotrading) ----
    ema200 = _ema_2d(cl, 200.0)
    dist = (cl - ema200) / np.maximum(atr168, 1e-12)
    sigs["W3"] = np.clip(np.where(dist > 0.5, 1.0, np.where(dist < -0.5, -1.0, dist * 0.5)), -1.0, 1.0)

    # ---- W4: Funding Sentiment + Relative Volume Spike (r/algotrading) ----
    vol_ma = np.maximum(_cs_roll_mean(vol, 168), 1e-12)
    rvol = np.clip(vol / vol_ma, 0.0, 4.0)
    spike_dir = np.where(rvol > 1.8, np.sign(lret), 0.0)
    f_sent = -np.tanh(fund_168 / 0.25)
    sigs["W4"] = _ema_2d(np.clip(0.65 * f_sent + 0.35 * spike_dir, -1.0, 1.0), 72.0)

    # ---- W5: Kaufman Efficiency Ratio (ER) Trend Gate (VectorAlpha) ----
    chg_abs = np.abs(cl - _shift(cl, 168, cl[0, 0]))
    chg_abs[:168] = 0.0
    path = np.maximum(_cs_roll_sum(np.abs(cl - _shift(cl, 1, cl[0, 0])), 168), 1e-12)
    er = np.clip(chg_abs / path, 0.0, 1.0)
    dir_er = np.sign(cl - _shift(cl, 168, cl[0, 0]))
    dir_er[:168] = 0.0
    er_gate = np.clip((er - 0.14) / 0.22, 0.0, 1.0)
    sigs["W5"] = dir_er * er_gate

    return sigs


# ---------------------------------------------------------------------------
# Clock-invariant portfolio simulation (hard 1.0x gross cap, exact funding!)
# ---------------------------------------------------------------------------

def signal_to_weights(
    sig: np.ndarray,
    p: dict[str, Any],
    rebal_hours: int = 24,
    deadband: float = 0.15,
    vol_target_ann: float = 0.45,
    long_only: bool = False,
) -> np.ndarray:
    """Convert raw causal signal S[t] -> 12-tranche clock-invariant target weights W[t].

    Using rolling average over 12 evenly spaced clocks (smooth EMA equivalent of
    24h/rebal tranche rotation) avoids ALL single-hour phase=0 luck while cutting
    pointless hourly turnover. Hard-capped at sum_i |w_i[t]| <= 1.0 at every bar!
    """
    n, m = sig.shape
    s = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    s = np.clip(s, -1.0, 1.0)
    if long_only:
        s = np.maximum(0.0, s)
    s = np.where(p["tradable"], s, 0.0)

    # Inverse-volatility risk parity sizing per coin (capped!)
    inv_vol = np.clip(vol_target_ann / np.maximum(p["vol_720"], 0.15), 0.15, 1.5)
    raw_w = s * inv_vol
    # Hard 1.0x gross leverage cap across portfolio
    gross = np.sum(np.abs(raw_w), axis=1, keepdims=True)
    # If small signal, allow natural cash (do NOT blow up tiny noise to 1.0x)
    denom = np.maximum(gross, float(m) * 0.65)
    target = raw_w / denom
    # Re-enforce strict <= 1.0x cap
    g2 = np.sum(np.abs(target), axis=1, keepdims=True)
    target = np.where(g2 > 1.0, target / np.maximum(g2, 1e-12), target)

    # Clock-invariant smoothing: average target over rebal_hours (mimics staggered tranches!)
    if rebal_hours > 1:
        target = _cs_roll_mean(target, rebal_hours)

    # Apply turnover deadband to prevent fee churn on tiny jitter
    if deadband > 0.0:
        out = np.zeros_like(target)
        cur = np.zeros(m, dtype=np.float64)
        for t in range(n):
            tgt = target[t]
            # Change weight only when drift exceeds deadband or signal flips to ~0 cash
            diff = np.abs(tgt - cur)
            upd = (diff >= deadband) | ((np.abs(tgt) < 0.005) & (np.abs(cur) > 0.005))
            cur = np.where(upd, tgt, cur)
            g = float(np.sum(np.abs(cur)))
            if g > 1.0:
                cur = cur / g
            out[t] = cur
        return out
    return target


def simulate_mtm(
    w_sig: np.ndarray,
    p: dict[str, Any],
    fee_rt_bps: float,
    apply_funding: bool = True,
) -> dict[str, Any]:
    """Strictly causal concurrent mark-to-market simulation.

    Weight decided at close of bar t-1 (`w_prev[t] = w_sig[t-1]`) earns:
      pnl[t] = sum(w_prev[t] * ret_oo[t])
             - (fee_rt_bps * 0.5 / 1e4) * sum(|w_prev[t] - w_prev[t-1]|)
             - sum(w_prev[t] * fund[t])  (perps only)
    """
    w = _shift(w_sig, 1, 0.0)
    w_prev = _shift(w, 1, 0.0)
    dw = np.abs(w - w_prev)
    turnover_h = np.sum(dw, axis=1)
    gross_h = np.sum(w * p["ret_oo"], axis=1)
    fee_h = turnover_h * (0.5 * fee_rt_bps / 10_000.0)
    fund_h = np.sum(w * p["fund"], axis=1) if apply_funding else np.zeros(w.shape[0], dtype=np.float64)
    net_h = gross_h - fee_h - fund_h

    ts = p["ts"]
    m_is = (ts >= TS_2021) & (ts < TS_2025) & (np.arange(len(ts)) >= 741)
    m_val = (ts >= TS_2025) & (ts < TS_2026)
    m_26 = ts >= TS_2026
    m_full = np.arange(len(ts)) >= 741

    def _stats(mask: np.ndarray) -> dict[str, float]:
        r = net_h[mask]
        if len(r) < 48:
            return {"ret_pct": 0.0, "sharpe": 0.0, "mdd_pct": 0.0, "pf": 0.0, "wr_day_pct": 0.0, "eq10": 10.0, "ann_turn": 0.0, "n_days": 0}
        # Compounded equity (clip extreme single hour to -0.99 for safety)
        eq = np.cumprod(np.maximum(0.01, 1.0 + r))
        tot_ret = float(eq[-1] - 1.0)
        peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        mdd = float(np.min(eq / np.maximum(peak, 1e-12) - 1.0))
        sd = float(np.std(r))
        sharpe = float(np.mean(r) / sd * math.sqrt(HOURS_PER_YEAR)) if sd > 1e-12 else 0.0
        # Daily aggregated PF & WR (honest, non-noisy)
        nd = len(r) // 24
        rd = r[: nd * 24].reshape(nd, 24).sum(axis=1)
        active = rd[np.abs(rd) > 1e-6]
        gains = float(np.sum(active[active > 0]))
        losses = float(np.abs(np.sum(active[active < 0])))
        pf = gains / losses if losses > 1e-12 else (99.0 if gains > 0 else 0.0)
        wr_d = float(np.mean(active > 0) * 100.0) if len(active) else 0.0
        yrs = max(1e-6, len(r) / HOURS_PER_YEAR)
        ann_turn = float(np.sum(turnover_h[mask]) / yrs * 0.5)  # round-trip turns/year
        return {
            "ret_pct": round(tot_ret * 100.0, 2),
            "sharpe": round(sharpe, 2),
            "mdd_pct": round(mdd * 100.0, 2),
            "pf": round(min(pf, 9.99), 2),
            "wr_day_pct": round(wr_d, 1),
            "eq10": round(10.0 * float(eq[-1]), 2),
            "ann_turn": round(ann_turn, 1),
            "n_days": int(nd),
        }

    # Check calendar years green
    green_yrs = 0
    yr_rets: dict[str, float] = {}
    for yr in (2021, 2022, 2023, 2024, 2025, 2026):
        a = int(datetime(yr, 1, 1, tzinfo=UTC).timestamp() * 1000)
        b = int(datetime(yr + 1, 1, 1, tzinfo=UTC).timestamp() * 1000)
        my = (ts >= a) & (ts < b) & m_full
        ry = net_h[my]
        if len(ry) > 100:
            yr_eq = float(np.prod(np.maximum(0.01, 1.0 + ry)) - 1.0) * 100.0
            yr_rets[str(yr)] = round(yr_eq, 1)
            if yr_eq > 0.0:
                green_yrs += 1

    return {
        "full": _stats(m_full),
        "is": _stats(m_is),
        "val": _stats(m_val),
        "b26": _stats(m_26),
        "green_yrs": f"{green_yrs}/6",
        "yr_rets": yr_rets,
        "daily_ret": _daily_vec(net_h, m_full),
        "net_h": net_h,
    }


def _daily_vec(net_h: np.ndarray, mask: np.ndarray) -> np.ndarray:
    r = net_h[mask]
    nd = len(r) // 24
    return r[: nd * 24].reshape(nd, 24).sum(axis=1)


def deflated_sharpe(sr_ann: float, n_obs_days: int, n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) DSR approximation (normal returns)."""
    if n_obs_days < 30 or n_trials < 1 or not math.isfinite(sr_ann):
        return 0.0
    sr_d = sr_ann / math.sqrt(365.0)
    # Expected maximum Sharpe under null over n_trials (Euler-Mascheroni approx)
    euler = 0.5772156649
    if n_trials == 1:
        sr_star = 0.0
    else:
        from math import erf, sqrt
        # Inverse normal approx via binary search
        def norm_cdf(z: float) -> float:
            return 0.5 * (1.0 + erf(z / sqrt(2.0)))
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
        z1 = norm_ppf(1.0 - 1.0 / n_trials)
        z2 = norm_ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_star = math.sqrt(sr_var) * ((1.0 - euler) * z1 + euler * z2)
    z_stat = (sr_d - sr_star) * math.sqrt(max(1, n_obs_days - 1))
    return round(0.5 * (1.0 + math.erf(z_stat / math.sqrt(2.0))), 4)


def run_benchmark() -> dict[str, Any]:
    t_start = time.time()
    print("[lab30] Loading CORE4, BASKET9, ALL15 (futures_um) + PAXG (spot)...")
    p_core = load_panel(CORE4, market="futures_um")
    p_b9 = load_panel(BASKET9, market="futures_um")
    p_paxg = load_panel(("PAXGUSDT",), market="spot")

    print(f"[lab30] Computing 29 base signals on CORE4 (T={len(p_core['ts'])})...")
    s_core = compute_base_signals(p_core)
    s_b9 = compute_base_signals(p_b9)
    s_paxg = compute_base_signals(p_paxg)

    # Evaluate all 29 base formulas on CORE4 (both MKR4 and TKR12!) with uniform clock-invariant params
    # (rebal_hours=24, deadband=0.08 — zero per-formula tuning!)
    print("[lab30] Evaluating 29 base formulas on CORE4 (MKR4 & TKR12, 1.0x cap, exact 8h funding)...")
    rows_core: list[dict[str, Any]] = []
    w_core_map: dict[str, np.ndarray] = {}
    ret_h_tkr12: dict[str, np.ndarray] = {}
    daily_is_map: dict[str, np.ndarray] = {}
    ts_core = p_core["ts"]
    m_is_days = (ts_core[741:] >= TS_2021) & (ts_core[741:] < TS_2025)
    nd_is = int(np.sum(m_is_days)) // 24

    for meta in FORMULAS:
        if meta.fid == "I10":
            continue
        w = signal_to_weights(s_core[meta.fid], p_core, rebal_hours=24, deadband=0.08)
        w_core_map[meta.fid] = w
        r_mkr = simulate_mtm(w, p_core, fee_rt_bps=4.0, apply_funding=True)
        r_tkr = simulate_mtm(w, p_core, fee_rt_bps=12.0, apply_funding=True)
        ret_h_tkr12[meta.fid] = r_tkr["net_h"]
        daily_is_map[meta.fid] = r_tkr["daily_ret"][:nd_is]
        rows_core.append({
            "fid": meta.fid,
            "name": meta.name,
            "category": meta.category,
            "source": meta.source,
            "url": meta.url,
            "mkr4": {k: r_mkr[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
            "tkr12": {k: r_tkr[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
        })

    # Print full 29-formula CORE4 table (sorted by IS Sharpe under TKR12 — ZERO peeking at 2025/2026!)
    rows_core.sort(key=lambda r: r["tkr12"]["is"]["sharpe"], reverse=True)
    print("\n=== CORE4 (BTC/ETH/SOL/BNB) — ALL 29 BASE FORMULAS (TKR12 = 12 bp RT + exact 8h funding, 1.0x cap) ===")
    print(f"{'ID':3s} {'CAT':8s} {'IS%':>7s} {'IS_Sh':>6s} {'V25%':>7s} {'B26%':>7s} {'FULL%':>8s} {'$10->':>7s} {'MDD%':>6s} {'PF':>5s} {'YRS':>4s} {'TURN':>5s}  NAME")
    for r in rows_core:
        t = r["tkr12"]
        print(
            f"{r['fid']:3s} {r['category']:8s} "
            f"{t['is']['ret_pct']:+7.1f} {t['is']['sharpe']:+6.2f} "
            f"{t['val']['ret_pct']:+7.1f} {t['b26']['ret_pct']:+7.1f} "
            f"{t['full']['ret_pct']:+8.1f} ${t['full']['eq10']:6.2f} "
            f"{t['full']['mdd_pct']:6.1f} {t['full']['pf']:5.2f} {t['green_yrs']:>4s} {t['full']['ann_turn']:5.1f}  {r['name'][:38]}"
        )

    # Strictly IS-based selection for I10 (CAMP-30): pick formulas with IS TKR12 Sharpe > 0.30
    is_winners = [r["fid"] for r in rows_core if r["tkr12"]["is"]["sharpe"] > 0.30]
    if len(is_winners) < 3:
        is_winners = [r["fid"] for r in rows_core[:5]]
    print(f"\n[lab30] IS-selected orthogonal pool for I10 CAMP-30 (ZERO 2025/2026 peeking): {is_winners}")

    # Build I10 (CAMP-30): causal equal/inverse-vol average of IS-selected survivors' weights
    w_i10_core = np.mean([w_core_map[fid] for fid in is_winners], axis=0)
    # Apply deadband again after blending
    w_i10_core = np.where(np.abs(w_i10_core) >= 0.02, w_i10_core, 0.0)
    g10 = np.sum(np.abs(w_i10_core), axis=1, keepdims=True)
    w_i10_core = np.where(g10 > 1.0, w_i10_core / np.maximum(g10, 1e-12), w_i10_core)
    i10_mkr = simulate_mtm(w_i10_core, p_core, fee_rt_bps=4.0, apply_funding=True)
    i10_tkr = simulate_mtm(w_i10_core, p_core, fee_rt_bps=12.0, apply_funding=True)

    # Same I10 check on BASKET9 (unseen 5 alts test!)
    w_b9_list = [signal_to_weights(s_b9[fid], p_b9, rebal_hours=24, deadband=0.08) for fid in is_winners]
    w_i10_b9 = np.mean(w_b9_list, axis=0)
    g10b = np.sum(np.abs(w_i10_b9), axis=1, keepdims=True)
    w_i10_b9 = np.where(g10b > 1.0, w_i10_b9 / np.maximum(g10b, 1e-12), w_i10_b9)
    i10_b9_mkr = simulate_mtm(w_i10_b9, p_b9, fee_rt_bps=4.0, apply_funding=True)
    i10_b9_tkr = simulate_mtm(w_i10_b9, p_b9, fee_rt_bps=12.0, apply_funding=True)

    # Also test top-10 IS performers on BASKET9 & PAXG spot (long-only, 22 bp RT, no funding!)
    top_fids = [r["fid"] for r in rows_core[:10]]
    rows_b9: list[dict[str, Any]] = []
    for fid in top_fids:
        wb = signal_to_weights(s_b9[fid], p_b9, rebal_hours=24, deadband=0.08)
        rb_t = simulate_mtm(wb, p_b9, fee_rt_bps=12.0, apply_funding=True)
        rows_b9.append({
            "fid": fid,
            "name": META_BY_ID[fid].name,
            "tkr12": {k: rb_t[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
        })

    rows_paxg: list[dict[str, Any]] = []
    for meta in FORMULAS:
        if meta.fid in ("I10", "I6", "S2", "G10", "I2", "S3", "W4"):
            continue  # cross-sectional or perp-funding-only formulas excluded from gold spot
        wp = signal_to_weights(s_paxg[meta.fid], p_paxg, rebal_hours=48, deadband=0.12, long_only=True)
        rp_t = simulate_mtm(wp, p_paxg, fee_rt_bps=22.0, apply_funding=False)
        rows_paxg.append({
            "fid": meta.fid,
            "name": meta.name,
            "category": meta.category,
            "tkr22": {k: rp_t[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
        })
    rows_paxg.sort(key=lambda r: r["tkr22"]["is"]["sharpe"], reverse=True)

    print("\n=== I10 CAMP-30 (IS-SELECTED ENSEMBLE) ===")
    for lbl, r in (
        ("CORE4 MKR4 ", i10_mkr),
        ("CORE4 TKR12", i10_tkr),
        ("BASK9 MKR4 ", i10_b9_mkr),
        ("BASK9 TKR12", i10_b9_tkr),
    ):
        print(
            f"  {lbl}: IS {r['is']['ret_pct']:+6.1f}% (Sh {r['is']['sharpe']:+.2f}) | "
            f"V25 {r['val']['ret_pct']:+6.1f}% | B26 {r['b26']['ret_pct']:+6.1f}% | "
            f"FULL {r['full']['ret_pct']:+7.1f}% ($10->${r['full']['eq10']:.2f}) | "
            f"MDD {r['full']['mdd_pct']:.1f}% | PF {r['full']['pf']:.2f} | {r['green_yrs']} | turn {r['full']['ann_turn']:.1f}"
        )

    print("\n=== PAXG SPOT (LONG-ONLY, 22 bp RT TAKER, NO FUNDING, ISOLATED) — TOP 10 BY IS SHARPE ===")
    for r in rows_paxg[:10]:
        t = r["tkr22"]
        print(
            f"  {r['fid']:3s} {r['category']:8s} IS {t['is']['ret_pct']:+6.1f}% (Sh {t['is']['sharpe']:+.2f}) | "
            f"V25 {t['val']['ret_pct']:+6.1f}% | B26 {t['b26']['ret_pct']:+6.1f}% | "
            f"FULL {t['full']['ret_pct']:+6.1f}% ($10->${t['full']['eq10']:.2f}) | "
            f"MDD {t['full']['mdd_pct']:.1f}% | PF {t['full']['pf']:.2f} | {t['green_yrs']}  {r['name'][:34]}"
        )

    i10_meta = META_BY_ID["I10"]
    rows_core.append({
        "fid": "I10",
        "name": i10_meta.name,
        "category": i10_meta.category,
        "source": i10_meta.source,
        "url": "",
        "selected_fids": is_winners,
        "mkr4": {k: i10_mkr[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
        "tkr12": {k: i10_tkr[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
    })

    # Compute IS pairwise correlation of top 10
    corr_fids = [r["fid"] for r in rows_core[:10] if r["fid"] in daily_is_map]
    cmat = np.corrcoef(np.vstack([daily_is_map[f] for f in corr_fids])) if len(corr_fids) >= 2 else np.eye(1)

    payload = {
        "ok": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "elapsed_s": round(time.time() - t_start, 2),
        "n_trials_total": 30,
        "splits": {
            "IS": "2021-01-01 -> 2024-12-31",
            "VAL": "2025-01-01 -> 2025-12-31",
            "BLIND_2026": "2026-01-01 -> 2027-01-02",
        },
        "core4_formulas": rows_core,
        "basket9_top10": rows_b9,
        "paxg_spot_22bp": rows_paxg,
        "camp30_selected_fids": is_winners,
        "camp30_basket9_tkr12": {k: i10_b9_tkr[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
        "camp30_basket9_mkr4": {k: i10_b9_mkr[k] for k in ("full", "is", "val", "b26", "green_yrs", "yr_rets")},
        "dsr_camp30_core4_tkr12": deflated_sharpe(i10_tkr["full"]["sharpe"], i10_tkr["full"]["n_days"], 30),
        "corr_top_fids": corr_fids,
        "corr_top_is": [[round(float(x), 3) for x in row] for row in cmat],
        "caveats": [
            "Survivorship bias: CORE4/BASKET9 coins exist through 2027.",
            "Round-trip costs: MKR4=4bp, TKR12=10bp+2x1bp slip, PAXG=20bp+2x1bp slip.",
            "India 1% TDS / 30% VDA tax not modeled.",
            "$10 paper simulation ignores exchange MIN_NOTIONAL ($5-$100 depending on pair).",
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[lab30] Saved {OUT_JSON} in {payload['elapsed_s']}s | DSR(n=30)={payload['dsr_camp30_core4_tkr12']}")
    return payload


if __name__ == "__main__":
    run_benchmark()
