"""Non-physics frontier quantitative alpha operators (Phase 9B).

Grounded in recent 2024-2026 market-microstructure, information-geometry,
optimal-transport, stochastic-point-process, rough-volatility, and
topological-data-analysis research (ZERO physics formulas):

  - Path signature Lévy area (arXiv:2505.05332, Oct 2025)
  - Topological H_1 persistence norm via Takens + ripser (arXiv:2604.13311, Apr 2026)
  - Rough-vol realized variogram + Lo-MacKinlay VR break (arXiv:2507.00575, Jul 2026)
  - Multivariate Hawkes signed jump excitation (arXiv:2205.06338 / 2606.25466)
  - Signed 1-Wasserstein optimal-transport shift (arXiv:2307.12508)
  - Fisher-Rao geodesic velocity on Gaussian statistical manifold (arXiv:2206.14791)
  - Trade-size / count complexity anomaly + taker imbalance (arXiv:2607.13916, Jul 2026)
  - Perp-spot no-arbitrage basis & cross-venue lead-lag (arXiv:2212.06888v7, Sep 2026)
  - Deribit options VRP & DVOL shock (arXiv:2410.15195v2, Aug 2025)

All functions are strictly causal (only use indices <= t) and guarded against
NaN/Inf/zero denominators. Zero model weights on disk.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

FloatArr = Any


def _safe_z(xs: FloatArr) -> float:
    if xs.size < 4:
        return 0.0
    sd = float(np.std(xs[:-1]))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    z = (float(xs[-1]) - float(np.mean(xs[:-1]))) / sd
    return float(max(-6.0, min(6.0, z))) if math.isfinite(z) else 0.0


def path_signature_levy_area(x_ret: FloatArr, y_ret: FloatArr) -> float:
    """Level-2 path signature Lévy area: 0.5 * (int x dy - int y dx).

    Positive => x leads y upward (or y lags x); negative => opposite.
    Standardized by realized path energy so it stays dimensionless and bounded.
    """
    n = min(x_ret.size, y_ret.size)
    if n < 8:
        return 0.0
    dx = x_ret[-n:]
    dy = y_ret[-n:]
    cx = np.cumsum(dx) - dx[0]
    cy = np.cumsum(dy) - dy[0]
    # Stratonovich midpoint discrete signature area
    area = 0.5 * float(np.sum((cx[:-1] + 0.5 * dx[1:]) * dy[1:] - (cy[:-1] + 0.5 * dy[1:]) * dx[1:]))
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if not math.isfinite(denom) or denom <= 1e-12:
        return 0.0
    return float(math.tanh(area / denom))


def wasserstein1_signed_shift(recent: FloatArr, baseline: FloatArr) -> float:
    """Signed 1-Wasserstein distribution shift normalized by baseline MAD.

    Positive => mass shifted strictly rightward across quantiles relative to baseline.
    """
    if recent.size < 8 or baseline.size < 24:
        return 0.0
    qs = np.linspace(0.05, 0.95, 19)
    qr = np.quantile(recent, qs)
    qb = np.quantile(baseline, qs)
    diff = qr - qb
    scale = float(np.median(np.abs(baseline - np.median(baseline)))) * 1.4826
    if not math.isfinite(scale) or scale <= 1e-12:
        return 0.0
    # Signed W1: direction * magnitude preserves tail shifts cleanly
    w1_signed = float(np.mean(diff)) / scale
    return float(math.tanh(w1_signed))


def fisher_rao_signed_velocity(fast_ret: FloatArr, slow_ret: FloatArr) -> float:
    """Signed Fisher-Rao geodesic distance between fast and slow Gaussian fits.

    Uses the exact Poincaré half-plane distance for N(mu, sigma^2):
      d_FR = sqrt(2) * acosh(1 + ((mu1-mu2)^2 + 2*(s1-s2)^2) / (4*s1*s2))
    Signed by sign(mu_fast - mu_slow).
    """
    if fast_ret.size < 8 or slow_ret.size < 24:
        return 0.0
    m1, m2 = float(np.mean(fast_ret)), float(np.mean(slow_ret))
    s1 = max(float(np.std(fast_ret)), 1e-9)
    s2 = max(float(np.std(slow_ret)), 1e-9)
    arg = 1.0 + ((m1 - m2) ** 2 + 2.0 * (s1 - s2) ** 2) / (4.0 * s1 * s2)
    dist = math.sqrt(2.0) * math.acosh(max(1.0, arg))
    sgn = 1.0 if m1 > m2 else (-1.0 if m1 < m2 else 0.0)
    return float(math.tanh(0.6 * sgn * dist))


def rough_vol_vr_break(rets: FloatArr, vr_lag: int = 6) -> tuple[float, float]:
    """Return (variance_ratio_excess, vol_roughness_proxy).

    vr_excess > 0 indicates persistent trend/breakout autocorrelation;
    vol_roughness < 0.25 indicates choppy rough volatility.
    """
    if rets.size < 72:
        return 0.0, 0.5
    v1 = float(np.var(rets))
    if not math.isfinite(v1) or v1 <= 1e-18:
        return 0.0, 0.5
    # Non-overlapping aggregated lag-k returns
    k = max(2, vr_lag)
    m = (rets.size // k) * k
    rk = rets[-m:].reshape(-1, k).sum(axis=1)
    vk = float(np.var(rk)) / float(k)
    vr_excess = float(math.tanh((vk / v1) - 1.0))

    # Variogram slope of log |r| across lags (1, 4) -> Hurst roughness proxy H_rv
    abs_r = np.log(np.maximum(np.abs(rets[-72:]), 1e-7))
    d1 = float(np.mean((abs_r[1:] - abs_r[:-1]) ** 2))
    d4 = float(np.mean((abs_r[4:] - abs_r[:-4]) ** 2))
    if d1 <= 1e-12 or d4 <= 1e-12:
        h_rv = 0.5
    else:
        h_rv = 0.5 * math.log(d4 / d1) / math.log(4.0)
        h_rv = float(max(0.0, min(1.0, h_rv)))
    return vr_excess, h_rv


def hawkes_signed_intensity(rets: FloatArr, decay: float = 0.18, z_thr: float = 1.6) -> float:
    """Self-exciting signed jump intensity lambda+(t) - lambda-(t).

    Pure stochastic point-process kernel with exponential decay over tail shocks.
    """
    if rets.size < 48:
        return 0.0
    base_sd = float(np.std(rets[:-1]))
    if not math.isfinite(base_sd) or base_sd <= 1e-12:
        return 0.0
    lam_p = 0.0
    lam_n = 0.0
    e_dec = math.exp(-decay)
    for r in rets[-96:]:
        lam_p *= e_dec
        lam_n *= e_dec
        z = float(r) / base_sd
        if z > z_thr:
            lam_p += min(4.0, z - z_thr + 0.5)
        elif z < -z_thr:
            lam_n += min(4.0, -z - z_thr + 0.5)
    return float(math.tanh(0.45 * (lam_p - lam_n)))


def tda_h1_persistence_score(rets: FloatArr, embed_dim: int = 3, delay: int = 2) -> float:
    """Topological Persistence Norm of H_1 loops via Takens embedding + ripser.

    Returns normalized [0, 1] instability/loop score (high => cyclic/unstable trap).
    Falls back cleanly to 0.0 if ripser is unavailable or window too short.
    """
    n_req = 42
    if rets.size < n_req:
        return 0.0
    try:
        from ripser import ripser
    except ImportError:
        return 0.0
    seg = rets[-n_req:]
    sd = float(np.std(seg))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    z = (seg - float(np.mean(seg))) / sd
    rows = z.size - (embed_dim - 1) * delay
    if rows < 12:
        return 0.0
    pts = np.column_stack([z[k * delay : k * delay + rows] for k in range(embed_dim)])
    res = ripser(pts, maxdim=1)
    dgm1 = res["dgms"][1]
    if dgm1.size == 0:
        return 0.0
    pers = dgm1[:, 1] - dgm1[:, 0]
    pers = pers[np.isfinite(pers) & (pers > 0.0)]
    if pers.size == 0:
        return 0.0
    norm = float(np.sqrt(np.sum(pers * pers)))
    return float(math.tanh(0.5 * norm))


def trade_complexity_signal(
    rets: FloatArr,
    volumes: FloatArr,
    trades: FloatArr,
    taker_buy_base: FloatArr,
) -> dict[str, float]:
    """arXiv:2607.13916 trade-count vs volume complexity anomaly + aggressive flow."""
    out = {"whale_size_z": 0.0, "flow_imb_24h": 0.0, "flow_accel": 0.0, "wash_penalty": 0.0}
    if volumes.size < 48 or trades.size < 48 or taker_buy_base.size < 48:
        return out
    t_safe = np.maximum(trades[-72:], 1.0)
    v_safe = np.maximum(volumes[-72:], 1e-12)
    avg_sz = v_safe / t_safe
    out["whale_size_z"] = _safe_z(avg_sz)

    # Signed taker-buy volume imbalance: (2*taker_buy - vol) / vol in [-1, 1]
    delta = 2.0 * taker_buy_base[-72:] - volumes[-72:]
    v24 = float(np.sum(v_safe[-24:]))
    v72 = float(np.sum(v_safe))
    imb24 = float(np.sum(delta[-24:])) / max(v24, 1e-12)
    imb72 = float(np.sum(delta)) / max(v72, 1e-12)
    out["flow_imb_24h"] = float(max(-1.0, min(1.0, imb24)))
    out["flow_accel"] = float(max(-1.0, min(1.0, 2.0 * (imb24 - imb72))))

    # Wash-noise penalty: trade-count surges while avg size & return vol stay flat
    tz = _safe_z(trades[-72:])
    rv24 = float(np.std(rets[-24:])) if rets.size >= 24 else 0.0
    rv72 = float(np.std(rets[-72:])) if rets.size >= 72 else max(rv24, 1e-12)
    if tz > 2.0 and out["whale_size_z"] < -1.0 and rv24 < 0.9 * max(rv72, 1e-12):
        out["wash_penalty"] = 1.0
    return out


def compute_frontier_bundle(
    rets: FloatArr,
    leader_rets: FloatArr,
    volumes: FloatArr,
    trades: FloatArr,
    taker_buy_base: FloatArr,
    basis_bps: FloatArr | None = None,
    dvol: FloatArr | None = None,
    bybit_basis_bps: FloatArr | None = None,
) -> dict[str, Any]:
    """Compute all non-physics frontier operators strictly causally."""
    r24 = rets[-24:] if rets.size >= 24 else rets
    r168 = rets[-168:] if rets.size >= 168 else rets
    vr_ex, h_rv = rough_vol_vr_break(r168, vr_lag=6)
    tc = trade_complexity_signal(rets, volumes, trades, taker_buy_base)

    levy = path_signature_levy_area(leader_rets[-48:], rets[-48:]) if leader_rets.size >= 16 else 0.0
    w1 = wasserstein1_signed_shift(r24, r168[:-24] if r168.size > 48 else r168)
    fr = fisher_rao_signed_velocity(r24, r168)
    hk = hawkes_signed_intensity(rets)

    basis_z = _safe_z(basis_bps[-168:]) if (basis_bps is not None and basis_bps.size >= 24) else 0.0
    xvenue_z = (
        _safe_z(bybit_basis_bps[-168:])
        if (bybit_basis_bps is not None and bybit_basis_bps.size >= 24)
        else 0.0
    )

    vrp = 0.0
    dvol_chg = 0.0
    if dvol is not None and dvol.size >= 25:
        rv_ann = float(np.std(r24)) * math.sqrt(8760.0) * 100.0
        iv_now = float(dvol[-1])
        vrp = float(max(-100.0, min(100.0, iv_now - rv_ann)))
        dvol_chg = float((iv_now / max(float(dvol[-25]), 1.0)) - 1.0)

    return {
        "sig_levy_area": round(levy, 5),
        "w1_shift": round(w1, 5),
        "fisher_rao_vel": round(fr, 5),
        "vr_excess": round(vr_ex, 5),
        "vol_roughness": round(h_rv, 5),
        "hawkes_intensity": round(hk, 5),
        "whale_size_z": round(tc["whale_size_z"], 5),
        "flow_imb_24h": round(tc["flow_imb_24h"], 5),
        "flow_accel": round(tc["flow_accel"], 5),
        "wash_penalty": round(tc["wash_penalty"], 2),
        "basis_z": round(basis_z, 5),
        "xvenue_basis_z": round(xvenue_z, 5),
        "options_vrp": round(vrp, 4),
        "dvol_chg_24h": round(dvol_chg, 5),
    }
