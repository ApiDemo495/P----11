"""Koopman-Hamiltonian Optimal-Transport + Transfer-Entropy Operator (`KH-OT-TE`).

Unified non-ML, non-connectome dynamical-systems operator (0 MB model weights,
pure NumPy/SciPy, strictly causal) designed to fulfill multi-job coordination:
  1. Hankel Delay-Embedded Exact DMD / Koopman Operator:
       Lifts each asset's multi-channel state [ret_z, delta_z, carry_z, vol_z] across
       delay lags and solves K = Y X^T (X X^T + reg I)^-1. Extracts:
         - dominant spectral radius & growth rate Re(log lambda_1)
         - coherent oscillation frequency |Im(log lambda_1)|
         - linear Koopman drift projection K x_t
  2. 1-Wasserstein Optimal-Transport Regime Shift (W_1):
       Measures earth-mover distance between the recent 48h standardized return
       distribution and the prior 240h baseline. Detects structural crashes / regime
       breaks faster than lagging ATR and outputs smooth `w1_risk_scale` in [0.25, 1.0].
  3. Phase-Space Hamiltonian Energy & Action (H = T + V):
       Conjugate coordinates (q = standardized price displacement, p = vol-norm mom)
       with empirical variance-ratio stiffness k_vr:
         - IMPULSE       : high kinetic energy T > V and rising energy dH/dt > 0
         - COIL          : compressed low-energy basin (ready for breakout)
         - DISSIPATION   : decaying energy / chop (stay cash / WAIT)
         - SHOCK_ABSTAIN : explosive W_1 break or unstable Koopman radius (> 1.18)
  4. Causal Directed Information-Flow (Lagged Lead-Lag TE Proxy):
       Identifies which perp is dynamically leading the 9-asset cross-section right
       now (never hardcoded to BTC) and projects signed leader impulse to followers.

PAXG is strictly excluded from crypto-beta futures (`market='futures_um'`).
"""
from __future__ import annotations

import datetime as dt
import logging
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

from .config_schema import is_spot_only
from .tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT

log = logging.getLogger(__name__)

MACRO_DB_DEFAULT = Path(__file__).resolve().parents[1] / "data" / "market_store" / "macro.db"


def _safe_z(arr: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling z-score with zero-std & NaN/Inf guards."""
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n < 4:
        return out
    w = min(window, n)
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    cs = np.concatenate(([0.0], np.cumsum(clean)))
    cs2 = np.concatenate(([0.0], np.cumsum(clean * clean)))
    idx = np.arange(n)
    starts = np.maximum(0, idx + 1 - w)
    cnt = np.maximum(1.0, (idx + 1 - starts).astype(np.float64))
    mu = (cs[idx + 1] - cs[starts]) / cnt
    var = np.maximum(0.0, (cs2[idx + 1] - cs2[starts]) / cnt - mu * mu)
    sd = np.sqrt(var)
    ok = (cnt >= 12.0) & (sd > 1e-8)
    out[ok] = np.clip((clean[ok] - mu[ok]) / sd[ok], -4.0, 4.0)
    return out


def compute_koopman_metrics(
    state_mat: np.ndarray,
    *,
    lags: int = 3,
    reg: float = 0.25,
) -> dict[str, float]:
    """Fit Tikhonov-regularized Exact DMD / Koopman matrix on delay-embedded observables.

    `state_mat` shape: `(T, d)` ordered oldest -> newest (strictly <= t-1).
    """
    T, d = state_mat.shape
    min_t = lags + 24
    if T < min_t or d < 1:
        return {
            "rho": 0.0,
            "growth": 0.0,
            "omega": 0.0,
            "proj_ret": 0.0,
            "stability": 0.0,
        }
    clean = np.nan_to_num(state_mat, nan=0.0, posinf=0.0, neginf=0.0)
    # Build Hankel snapshot columns: Z[:, k] = [s[k], s[k-1], ..., s[k-lags+1]]
    cols = []
    for k in range(lags - 1, T):
        vec = np.concatenate([clean[k - j] for j in range(lags)])
        cols.append(vec)
    Z = np.column_stack(cols)  # (lags*d, N_cols)
    if Z.shape[1] < 16:
        return {"rho": 0.0, "growth": 0.0, "omega": 0.0, "proj_ret": 0.0, "stability": 0.0}
    X = Z[:, :-1]
    Y = Z[:, 1:]
    m_dim = X.shape[0]
    gram = X @ X.T + float(reg) * np.eye(m_dim, dtype=np.float64)
    try:
        K = (Y @ X.T) @ np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        return {"rho": 0.0, "growth": 0.0, "omega": 0.0, "proj_ret": 0.0, "stability": 0.0}

    evals = np.linalg.eigvals(K)
    mags = np.abs(evals)
    dom_i = int(np.argmax(mags))
    rho = float(mags[dom_i]) if math.isfinite(float(mags[dom_i])) else 0.0
    dom_l = complex(evals[dom_i])
    growth = math.log(max(rho, 1e-6))
    omega = abs(math.atan2(dom_l.imag, dom_l.real))
    # 1-step & 6-step dampened operator propagation for return observable (index 0)
    z_now = Z[:, -1]
    z_1 = K @ z_now
    # Damped 4-step rollup prevents explosive extrapolation when rho > 1
    scale = 1.0 if rho <= 1.02 else (1.0 / rho)
    K_d = K * scale
    z_acc = np.zeros(m_dim, dtype=np.float64)
    cur = z_now
    for _ in range(4):
        cur = K_d @ cur
        z_acc += cur
    proj_ret = float(0.5 * z_1[0] + 0.5 * (z_acc[0] / 4.0))
    if not math.isfinite(proj_ret):
        proj_ret = 0.0
    stability = float(np.clip(1.0 - max(0.0, rho - 1.0) * 3.0, 0.0, 1.0))
    return {
        "rho": round(rho, 4),
        "growth": round(growth, 4),
        "omega": round(omega, 4),
        "proj_ret": round(max(-3.0, min(3.0, proj_ret)), 4),
        "stability": round(stability, 4),
    }


def compute_wasserstein_shift(
    returns: np.ndarray,
    *,
    recent_w: int = 48,
    base_w: int = 240,
) -> dict[str, float]:
    """Compute exact 1-Wasserstein distance between recent & baseline standardized returns."""
    n = len(returns)
    if n < recent_w + 60:
        return {"w1_dist": 0.0, "w1_risk_scale": 1.0, "regime_shift": 0.0}
    r = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
    base_start = max(0, n - recent_w - base_w)
    base = r[base_start : n - recent_w]
    rec = r[n - recent_w :]
    sd = float(np.std(base))
    if sd <= 1e-8:
        return {"w1_dist": 0.0, "w1_risk_scale": 1.0, "regime_shift": 0.0}
    # Combine signed shape shift + tail scale shift via standardized W_1
    rec_z = np.clip((rec - float(np.mean(base))) / sd, -6.0, 6.0)
    base_z = np.clip((base - float(np.mean(base))) / sd, -6.0, 6.0)
    w1 = float(wasserstein_distance(rec_z, base_z))
    if not math.isfinite(w1):
        w1 = 0.0
    # Typical stationary W1 ~ 0.12-0.30; > 0.65 indicates sharp distribution break
    shift = float(np.clip((w1 - 0.25) / 0.65, 0.0, 1.0))
    risk_scale = float(np.clip(1.0 - 0.75 * max(0.0, (w1 - 0.35) / 0.75), 0.25, 1.0))
    return {
        "w1_dist": round(w1, 4),
        "w1_risk_scale": round(risk_scale, 4),
        "regime_shift": round(shift, 4),
    }


def compute_hamiltonian_state(
    closes: np.ndarray,
    *,
    w1_dist: float = 0.0,
    koopman_rho: float = 0.9,
) -> dict[str, Any]:
    """Phase-space Hamiltonian energy H = T + V with empirical VR stiffness."""
    if len(closes) < 120:
        return {"T": 0.0, "V": 0.0, "H": 0.0, "dH": 0.0, "vr": 1.0, "state": "COIL"}
    c = np.maximum(np.nan_to_num(closes, nan=1.0, posinf=1.0, neginf=1.0), 1e-12)
    lr = np.diff(np.log(c))
    if len(lr) < 96:
        return {"T": 0.0, "V": 0.0, "H": 0.0, "dH": 0.0, "vr": 1.0, "state": "COIL"}
    vol24 = max(1e-6, float(np.std(lr[-24:])))
    vol_base = max(1e-6, float(np.std(lr[-168:])))
    # Displacement q (price vs 72h log-mean in vol units) & momentum p (24h return in vol units)
    q_now = float((math.log(c[-1]) - np.mean(np.log(c[-72:]))) / (vol_base * math.sqrt(72.0)))
    q_prev = float((math.log(c[-13]) - np.mean(np.log(c[-84:-12]))) / (vol_base * math.sqrt(72.0)))
    p_now = float(math.log(c[-1] / c[-25]) / (vol_base * math.sqrt(24.0)))
    p_prev = float(math.log(c[-13] / c[-37]) / (vol_base * math.sqrt(24.0)))
    # Lo-MacKinlay variance ratio proxy VR(24/4) over tail
    r4 = np.log(c[4:] / c[:-4])
    r24 = np.log(c[24:] / c[:-24])
    v4 = float(np.var(r4[-min(336, len(r4)):]))
    v24 = float(np.var(r24[-min(336, len(r24)):]))
    vr = float(np.clip(v24 / max(6.0 * v4, 1e-12), 0.25, 3.0))
    # Stiffness is high in mean-reverting regimes (low VR) and low in trending regimes (high VR)
    stiffness = float(np.clip(1.0 / vr, 0.35, 3.0))
    T_now = 0.5 * (p_now ** 2)
    V_now = 0.5 * stiffness * (q_now ** 2)
    H_now = T_now + V_now
    H_prev = 0.5 * (p_prev ** 2) + 0.5 * stiffness * (q_prev ** 2)
    dH = H_now - H_prev

    if w1_dist >= 0.85 or koopman_rho > 1.18:
        state = "SHOCK_ABSTAIN"
    elif (vol24 / vol_base) < 0.72 and H_now < 0.8:
        state = "COIL"
    elif T_now > V_now * 0.9 and dH > 0.05 and vr >= 0.95:
        state = "IMPULSE"
    else:
        state = "DISSIPATION"
    return {
        "T": round(T_now, 4),
        "V": round(V_now, 4),
        "H": round(H_now, 4),
        "dH": round(dH, 4),
        "vr": round(vr, 4),
        "state": state,
    }


def compute_te_leader_matrix(
    ret_mat: np.ndarray,
    syms: list[str],
    *,
    lag: int = 4,
    window: int = 240,
) -> tuple[dict[str, float], dict[str, float], list[dict[str, Any]]]:
    """Lagged partial-correlation transfer-entropy proxy across perp universe.

    Returns `(leader_scores, te_impulse_by_sym, top_edges)`.
    """
    T, m = ret_mat.shape
    if T < window + lag + 10 or m < 2:
        zeros = {s: 0.0 for s in syms}
        return zeros, zeros, []
    R = np.nan_to_num(ret_mat[-window - lag :], nan=0.0, posinf=0.0, neginf=0.0)
    src = R[:-lag]
    dst = R[lag:]
    src_mu = np.mean(src, axis=0, keepdims=True)
    dst_mu = np.mean(dst, axis=0, keepdims=True)
    src_sd = np.maximum(1e-8, np.std(src, axis=0, keepdims=True))
    dst_sd = np.maximum(1e-8, np.std(dst, axis=0, keepdims=True))
    src_z = (src - src_mu) / src_sd
    dst_z = (dst - dst_mu) / dst_sd
    # Lagged correlation matrix C[a, b] = corr(a_{t-lag}, b_t)
    C = (src_z.T @ dst_z) / float(src_z.shape[0])
    np.fill_diagonal(C, 0.0)
    # Current normalized shock vector (last 4h)
    cur_shock = np.sum(R[-lag:], axis=0) / (np.maximum(1e-8, np.std(R, axis=0)) * math.sqrt(lag))

    leader_scores: dict[str, float] = {}
    te_impulse: dict[str, float] = {}
    edges: list[dict[str, Any]] = []
    for a in range(m):
        out_strength = float(np.sum(np.abs(C[a, :]))) / max(1, m - 1)
        leader_scores[syms[a]] = round(out_strength, 4)
        for b in range(m):
            if a == b:
                continue
            r_val = float(C[a, b])
            if abs(r_val) >= 0.08:
                edges.append({
                    "from": syms[a].replace("USDT", ""),
                    "to": syms[b].replace("USDT", ""),
                    "r": round(r_val, 3),
                })
    for b in range(m):
        # Signed leader-lag projection into asset b from all other assets
        imp = float(np.dot(C[:, b], np.tanh(cur_shock * 0.7))) / max(1, m - 1)
        te_impulse[syms[b]] = round(max(-1.0, min(1.0, imp * 3.0)), 4)

    edges.sort(key=lambda e: -abs(e["r"]))
    return leader_scores, te_impulse, edges[:16]


def khot_asset_signal(
    *,
    closes: np.ndarray,
    volumes: np.ndarray,
    taker_buy: np.ndarray,
    funding: np.ndarray,
    te_impulse: float = 0.0,
    xs_leader_z: float = 0.0,
) -> dict[str, Any]:
    """Compute complete KH-OT-TE operator readout for a single futures_um asset."""
    n = len(closes)
    if n < 200:
        return {"ok": False, "reason": "insufficient_bars", "score": 0.0, "side": 0, "risk_scale": 0.0}
    c = np.maximum(np.nan_to_num(closes, nan=1.0, posinf=1.0, neginf=1.0), 1e-12)
    v = np.maximum(np.nan_to_num(volumes, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    tb = np.maximum(np.nan_to_num(taker_buy, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    f = np.nan_to_num(funding, nan=0.0, posinf=0.0, neginf=0.0)

    lr = np.zeros(n, dtype=np.float64)
    lr[1:] = np.log(c[1:] / c[:-1])
    delta = np.divide(2.0 * tb - v, v, out=np.zeros(n, dtype=np.float64), where=v > 1e-12)

    ret_z = _safe_z(lr, 168)
    delta_z = _safe_z(delta, 168)
    carry_z = _safe_z(-f, 336)
    vol_z = _safe_z(np.abs(lr), 168)

    state_mat = np.column_stack([ret_z[-180:], delta_z[-180:], carry_z[-180:], vol_z[-180:]])
    kp = compute_koopman_metrics(state_mat, lags=3, reg=0.25)
    w1 = compute_wasserstein_shift(lr[-320:], recent_w=48, base_w=240)
    ham = compute_hamiltonian_state(c[-360:], w1_dist=w1["w1_dist"], koopman_rho=kp["rho"])

    # Unified non-ML operator synthesis (all components bounded & causally aligned):
    #   - Koopman spectral projection (linear operator propagation)
    #   - Dynamic TE leader-lag contagion
    #   - Cross-sectional leader momentum (24h)
    #   - Funding crowding carry pressure (negated carry z)
    #   - Taker-delta continuation
    delta_6 = float(np.mean(delta_z[-6:])) if n >= 6 else 0.0
    carry_7d = float(np.mean(carry_z[-168:])) if n >= 168 else float(carry_z[-1])
    raw_score = (
        0.25 * math.tanh(kp["proj_ret"] * 0.9)
        + 0.25 * math.tanh(xs_leader_z * 0.65)
        + 0.20 * math.tanh(carry_7d * 0.8)
        + 0.15 * math.tanh(te_impulse * 1.2)
        + 0.15 * math.tanh(delta_6 * 0.7)
    )
    # Regime-gated risk scale (W_1 structural break + Koopman instability + Hamiltonian dissipation)
    state_mult = 0.25 if ham["state"] == "SHOCK_ABSTAIN" else (1.0 if ham["state"] == "IMPULSE" else 0.65)
    risk_scale = round(float(np.clip(w1["w1_risk_scale"] * kp["stability"] * state_mult, 0.0, 1.0)), 4)
    if ham["state"] == "SHOCK_ABSTAIN":
        score = 0.0
        side = 0
    else:
        score = round(max(-1.0, min(1.0, raw_score)), 4)
        side = 1 if score > 0.08 else (-1 if score < -0.08 else 0)
    return {
        "ok": True,
        "score": score,
        "raw_score": round(raw_score, 4),
        "side": side,
        "risk_scale": risk_scale,
        "koopman": kp,
        "wasserstein": w1,
        "hamiltonian": ham,
        "te_impulse": round(float(te_impulse), 4),
    }


def khot_snapshot(
    symbol: str = "BTC",
    *,
    lake_db: Path = LAKE_DB_DEFAULT,
    basket_db: Path = BASKET_DB_DEFAULT,
) -> dict[str, Any]:
    """Live KH-OT-TE readout across BASKET9 futures_um perps (PAXG excluded)."""
    req = str(symbol or "BTC").upper().replace("USDT", "")
    if is_spot_only(req):
        req = "BTC"
        paxg_note = "PAXG excluded from crypto-beta KH-OT-TE (spot_generic long-only); showing BTC anchor."
    else:
        paxg_note = ""

    series: dict[str, dict[str, np.ndarray]] = {}
    for sym in BASKET9:
        db = lake_db if sym in CORE4 else basket_db
        if not db.exists():
            continue
        try:
            con = sqlite3.connect(str(db))
            try:
                rows = list(reversed(con.execute(
                    "SELECT open_time_ms, close, volume, taker_buy_base FROM bars "
                    "WHERE symbol=? AND market='futures_um' AND interval='1h' "
                    "ORDER BY open_time_ms DESC LIMIT 400",
                    (sym,),
                ).fetchall()))
                frows = con.execute(
                    "SELECT open_time_ms, funding_rate FROM funding "
                    "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms DESC LIMIT 60",
                    (sym,),
                ).fetchall()
            finally:
                con.close()
        except (OSError, sqlite3.Error) as exc:
            log.warning("khot load failed for %s: %s", sym, exc)
            continue
        if len(rows) < 220:
            continue
        a = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=np.float64)
        tms = a[:, 0].astype(np.int64)
        fmap = {int(r[0]): float(r[1]) for r in frows if r[1] is not None and abs(float(r[1])) < 0.05}
        fv = np.array([fmap.get(int(t), 0.0) for t in tms], dtype=np.float64)
        series[sym] = {"c": a[:, 1], "v": a[:, 2], "tb": a[:, 3], "f": fv}

    if not series:
        return {"ok": False, "engine": "KH-OT-TE", "error": "no futures_um bars available", "items": []}

    syms = list(series.keys())
    min_len = min(len(series[s]["c"]) for s in syms)
    ret_mat = np.column_stack([
        np.diff(np.log(np.maximum(series[s]["c"][-min_len:], 1e-12)))
        for s in syms
    ])
    leader_scores, te_imp, edges = compute_te_leader_matrix(ret_mat, syms, lag=4, window=min(240, min_len - 10))
    r24s = {
        s: math.log(max(series[s]["c"][-1], 1e-12) / max(series[s]["c"][-25], 1e-12))
        for s in syms
    }
    mean_r24 = float(np.mean(list(r24s.values())))

    items = []
    focus_row = None
    for s in syms:
        c_arr = series[s]["c"]
        lr = np.diff(np.log(np.maximum(c_arr[-26:], 1e-12)))
        vol24 = max(1e-5, float(np.std(lr)))
        xs_z = (r24s[s] - mean_r24) / (vol24 * math.sqrt(24.0))
        sig = khot_asset_signal(
            closes=c_arr,
            volumes=series[s]["v"],
            taker_buy=series[s]["tb"],
            funding=series[s]["f"],
            te_impulse=te_imp.get(s, 0.0),
            xs_leader_z=xs_z,
        )
        asset = s.replace("USDT", "")
        row = {"symbol": s, "asset": asset, "leader_score": leader_scores.get(s, 0.0), **sig}
        items.append(row)
        if asset == req:
            focus_row = row

    items.sort(key=lambda r: -abs(float(r.get("score") or 0.0)))
    top_leader = max(leader_scores.items(), key=lambda kv: kv[1])[0].replace("USDT", "") if leader_scores else None
    return {
        "ok": True,
        "engine": "KH-OT-TE",
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "status_badge": "RESEARCH CANDIDATE (0 MB WEIGHTS)",
        "focus_asset": req,
        "paxg_note": paxg_note,
        "top_leader": top_leader,
        "focus": focus_row or (items[0] if items else None),
        "edges": edges[:8],
        "items": items,
    }
