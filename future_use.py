"""Parked 2025-dip formulas for future research ONLY.

UNWIRED BY DESIGN:
  - Do NOT import this module from app/, static/, scripts/, or tests/.
  - None of these formulas are active in the backend API or frontend UI.
  - Holds ONLY the 9 Lab-30 candidates that were profitable over 6Y (2021-2026)
    under TKR12 (12 bp RT + exact 8h funding) but dipped negative in 2025 (V25 < 0).
  - Note: on a wide 15-coin basket (ALL15), blending a small 15-20% sleeve of these
    with CHAMP5 modestly improved Sharpe (+1.07 -> +1.12) and MDD (-8.6% -> -8.0%).
    On CORE4 (BTC/ETH/SOL/BNB), they lowered Sharpe and V25 because most have
    +0.69..+0.89 correlation to CHAMP5 (except I1 EWCM at +0.434).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

HOURS_PER_YEAR = 8760.0

PARKED_2025_DIP_META: dict[str, dict[str, Any]] = {
    "G1": {
        "name": "Carver EWMAC Multi-Speed Forecast",
        "category": "GITHUB",
        "source": "pst-group/pysystemtrade",
        "url": "https://github.com/pst-group/pysystemtrade",
        "core4_tkr12": {"is_pct": 134.0, "v25_pct": -18.9, "b26_pct": 64.0, "full_pct": 211.2, "eq10": 31.12, "mdd_pct": -40.6, "pf": 1.17, "green": "4/6", "corr_champ5": 0.894},
    },
    "I7": {
        "name": "LEBG (Liquidity-Elasticity Breakout Gate)",
        "category": "IMAGINED",
        "source": "Original P----11 Math",
        "url": "",
        "core4_tkr12": {"is_pct": 145.1, "v25_pct": -4.6, "b26_pct": 31.8, "full_pct": 208.3, "eq10": 30.83, "mdd_pct": -25.9, "pf": 1.15, "green": "5/6", "corr_champ5": 0.830},
    },
    "G8": {
        "name": "Ehlers Fisher + SuperSmoother",
        "category": "GITHUB",
        "source": "wickra-lib/wickra",
        "url": "https://github.com/wickra-lib/wickra/blob/main/CHANGELOG.md",
        "core4_tkr12": {"is_pct": 169.0, "v25_pct": -5.7, "b26_pct": 15.6, "full_pct": 193.3, "eq10": 29.33, "mdd_pct": -37.2, "pf": 1.12, "green": "5/6", "corr_champ5": 0.732},
    },
    "I10": {
        "name": "CAMP-30 (19-Formula Naive Blend)",
        "category": "IMAGINED",
        "source": "Original P----11 Math",
        "url": "",
        "core4_tkr12": {"is_pct": 129.9, "v25_pct": -1.4, "b26_pct": 27.4, "full_pct": 188.6, "eq10": 28.86, "mdd_pct": -19.7, "pf": 1.19, "green": "5/6", "corr_champ5": None},
    },
    "W1": {
        "name": "Multi-Pair Donchian+EMA Trend",
        "category": "WEB",
        "source": "r/algotrading (2020-26)",
        "url": "https://www.reddit.com/r/algotrading/comments/1vbbolu/would_you_give_this_a_paper_run_trend_following/",
        "core4_tkr12": {"is_pct": 152.6, "v25_pct": -18.4, "b26_pct": 27.4, "full_pct": 162.7, "eq10": 26.27, "mdd_pct": -45.8, "pf": 1.14, "green": "5/6", "corr_champ5": 0.813},
    },
    "I4": {
        "name": "SPVO (Spectral Phase-Velocity Oscillator)",
        "category": "IMAGINED",
        "source": "Original P----11 Math",
        "url": "",
        "core4_tkr12": {"is_pct": 112.3, "v25_pct": -12.6, "b26_pct": 41.0, "full_pct": 161.6, "eq10": 26.15, "mdd_pct": -46.0, "pf": 1.13, "green": "4/6", "corr_champ5": 0.724},
    },
    "I5": {
        "name": "SHTP (Survival-Hazard Trend Persistence)",
        "category": "IMAGINED",
        "source": "Original P----11 Math",
        "url": "",
        "core4_tkr12": {"is_pct": 64.7, "v25_pct": -4.5, "b26_pct": 42.9, "full_pct": 124.9, "eq10": 22.49, "mdd_pct": -39.9, "pf": 1.10, "green": "3/6", "corr_champ5": 0.836},
    },
    "W3": {
        "name": "ATR-Normalized Trend Breakout",
        "category": "WEB",
        "source": "r/algotrading (BTC ATR)",
        "url": "https://www.reddit.com/r/algotrading/comments/1ygwqla/10k_637k_537_i_built_and_backtested_a_bitcoin/",
        "core4_tkr12": {"is_pct": 64.4, "v25_pct": -21.6, "b26_pct": 11.1, "full_pct": 43.2, "eq10": 14.32, "mdd_pct": -44.7, "pf": 1.06, "green": "5/6", "corr_champ5": 0.686},
    },
    "I1": {
        "name": "EWCM (Entropy-Weighted Curvature Momentum)",
        "category": "IMAGINED",
        "source": "Original P----11 Math",
        "url": "",
        "core4_tkr12": {"is_pct": 41.8, "v25_pct": -2.3, "b26_pct": 2.2, "full_pct": 41.5, "eq10": 14.15, "mdd_pct": -13.2, "pf": 1.14, "green": "4/6", "corr_champ5": 0.434},
    },
}


def _shift(x: np.ndarray, k: int, fill: float = 0.0) -> np.ndarray:
    out = np.full_like(x, fill, dtype=np.float64)
    if k <= 0:
        return x.copy()
    if k < x.shape[0]:
        out[k:] = x[:-k]
    return out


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


def _roll_max(x: np.ndarray, w: int) -> np.ndarray:
    if x.shape[0] < w or w <= 1:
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


def _supersmoother_2d(x: np.ndarray, period: float) -> np.ndarray:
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


def compute_parked_2025_dip_signals(
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    vol: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal signals in [-1, 1] for the 8 individual parked 2025-dip formulas.

    Note: I10 (CAMP-30) is an equal-weight meta-blend recorded in PARKED_2025_DIP_META.
    """
    n, m = cl.shape
    cl_s = np.maximum(cl, 1e-12)
    log_c = np.log(cl_s)
    lret = np.zeros_like(cl_s, dtype=np.float64)
    if n > 1:
        lret[1:] = np.clip(log_c[1:] - log_c[:-1], -0.5, 0.5)

    prev_c = _shift(cl_s, 1, 0.0)
    prev_c[0] = cl_s[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    atr24 = np.maximum(_ema_2d(tr, 24.0), 1e-12)
    atr168 = np.maximum(_ema_2d(tr, 168.0), 1e-12)
    vol_168 = np.maximum(_roll_std(lret, 168) * math.sqrt(HOURS_PER_YEAR), 0.10)
    vol_720 = np.maximum(_roll_std(lret, 720) * math.sqrt(HOURS_PER_YEAR), 0.10)
    sig_h = np.maximum(vol_720 / math.sqrt(HOURS_PER_YEAR), 1e-4)

    ema24 = _ema_2d(cl_s, 24.0)
    ema48 = _ema_2d(cl_s, 48.0)
    ema96 = _ema_2d(cl_s, 96.0)
    ema168 = _ema_2d(cl_s, 168.0)
    ema200 = _ema_2d(cl_s, 200.0)
    ema336 = _ema_2d(cl_s, 336.0)
    ema720 = _ema_2d(cl_s, 720.0)

    out: dict[str, np.ndarray] = {}

    # I1: EWCM — Entropy-Weighted Curvature Momentum (lowest corr vs CHAMP5: +0.434)
    d_fast = (ema48 - _shift(ema48, 24, 0.0)) / np.maximum(ema48, 1e-12)
    d_slow = (ema168 - _shift(ema168, 48, 0.0)) / np.maximum(ema168, 1e-12)
    d_fast[: min(24, n)] = 0.0
    d_slow[: min(48, n)] = 0.0
    curv = d_fast - 0.5 * d_slow
    p_up = np.clip(_roll_mean((lret > 0).astype(np.float64), 72), 1e-4, 1.0 - 1e-4)
    h_bin = -(p_up * np.log2(p_up) + (1.0 - p_up) * np.log2(1.0 - p_up))
    ent_gate = np.clip((1.0 - h_bin) * 6.0, 0.0, 1.0)
    out["I1"] = np.tanh((d_fast + 0.5 * curv) / (sig_h * 4.0)) * (0.35 + 0.65 * ent_gate)

    # I4: SPVO — Spectral Phase-Velocity Oscillator
    spvo = np.zeros((n, m), dtype=np.float64)
    win, step = 128, 12
    hann = np.hanning(win)
    for j in range(m):
        for t in range(win, n, step):
            seg = log_c[t - win : t, j]
            detrend = (seg - np.linspace(seg[0], seg[-1], win)) * hann
            spec = np.abs(np.fft.rfft(detrend)) ** 2
            purity = min(1.0, float(np.sum(spec[1:6])) / float(np.sum(spec[1:]) + 1e-18))
            slope = (seg[-1] - seg[0]) / max(1e-6, float(vol_168[t, j]) * math.sqrt(win / HOURS_PER_YEAR))
            spvo[t : min(n, t + step), j] = math.tanh(0.9 * slope) * (0.25 + 0.75 * purity)
    out["I4"] = spvo

    # I5: SHTP — Survival-Hazard Trend Persistence
    run_len = np.zeros((n, m), dtype=np.float64)
    sign_s = np.where(ema168 >= ema336, 1.0, -1.0)
    for j in range(m):
        r = 1.0
        for t in range(1, n):
            r = r + 1.0 if sign_s[t, j] == sign_s[t - 1, j] else 1.0
            run_len[t, j] = r
    survival = np.exp(-np.power(run_len / 240.0, 0.85))
    vol_exp = np.clip(atr24 / np.maximum(atr168, 1e-12), 0.6, 1.2)
    out["I5"] = np.clip(sign_s * (0.25 + 0.75 * survival) * vol_exp, -1.0, 1.0)

    # I7: LEBG — Liquidity-Elasticity Breakout Gate
    kyle = np.abs(lret) / np.maximum(np.log1p(np.maximum(vol, 0.0)), 1e-6)
    kyle_med = np.maximum(_roll_mean(kyle, 336), 1e-12)
    liq_ratio = np.clip(kyle_med / np.maximum(_roll_mean(kyle, 24), 1e-12), 0.4, 1.15)
    hh_336 = _roll_max(hi, 336)
    ll_336 = _roll_min(lo, 336)
    donch_pos = 2.0 * (cl_s - ll_336) / np.maximum(hh_336 - ll_336, 1e-12) - 1.0
    out["I7"] = np.clip(donch_pos * liq_ratio, -1.0, 1.0)

    # G1: Carver EWMAC Multi-Speed Forecast
    f1 = (ema24 - ema96) / np.maximum(cl_s * sig_h * 6.0, 1e-12)
    f2 = (ema48 - ema168) / np.maximum(cl_s * sig_h * 8.5, 1e-12)
    f3 = (ema96 - ema336) / np.maximum(cl_s * sig_h * 12.0, 1e-12)
    f4 = (ema168 - ema720) / np.maximum(cl_s * sig_h * 17.0, 1e-12)
    out["G1"] = np.clip(0.15 * f1 + 0.25 * f2 + 0.30 * f3 + 0.30 * f4, -1.0, 1.0)

    # G8: Ehlers Fisher Transform + SuperSmoother
    ss = _supersmoother_2d(log_c, 72.0)
    ss_hi = _roll_max(ss, 168)
    ss_lo = _roll_min(ss, 168)
    norm_ss = np.clip(2.0 * (ss - ss_lo) / np.maximum(ss_hi - ss_lo, 1e-12) - 1.0, -0.95, 0.95)
    out["G8"] = np.tanh(0.5 * np.log((1.0 + norm_ss) / (1.0 - norm_ss)) * 0.65)

    # W1: Multi-Pair Donchian + EMA Trend
    hh240 = _shift(_roll_max(hi, 240), 1, hi[0, 0])
    ll240 = _shift(_roll_min(lo, 240), 1, lo[0, 0])
    w1 = np.zeros((n, m), dtype=np.float64)
    for j in range(m):
        st = 0.0
        for t in range(min(250, n), n):
            if cl_s[t, j] > hh240[t, j] and ema96[t, j] > ema336[t, j]:
                st = 1.0
            elif cl_s[t, j] < ll240[t, j] and ema96[t, j] < ema336[t, j]:
                st = -1.0
            elif (st > 0 and cl_s[t, j] < ema168[t, j]) or (st < 0 and cl_s[t, j] > ema168[t, j]):
                st = 0.0
            w1[t, j] = st
    out["W1"] = w1

    # W3: ATR-Normalized Trend Breakout
    dist = (cl_s - ema200) / atr168
    out["W3"] = np.clip(np.where(dist > 0.5, 1.0, np.where(dist < -0.5, -1.0, dist * 0.5)), -1.0, 1.0)

    return out
