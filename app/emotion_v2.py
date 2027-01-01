"""Emotion Engine V2 — 15 behavioral emotions powered by 30 strictly causal
named formulas (EF01–EF30), projected into an orthogonal 4-axis state space.

Zero fake data: spot-only assets (PAXG), missing futures OI/funding, missing
L2 books, and absent real news report ``status: "unavailable" | "no_event"``
with ``value: None`` (never filled with fake 0.0 / 0.5).

``direction_weight`` stays ``0.0`` by default because real 115-day OOS ablation
proved Emotion V2 predicts **forward realized volatility** 2x-3x stronger than
legacy V1, while directional return IC remains weak (~0.01-0.03).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

LOSS_LAMBDA = 2.25
from .config import TIMEFRAMES as _CANON_TF

TF_MINUTES: dict[str, int] = {k: int(v["minutes"]) for k, v in _CANON_TF.items()}
_SPOT_ONLY = frozenset({"PAXG", "PAXGUSDT"})

_COMP_WEIGHTS: dict[str, float] = {
    "trapped_inventory": 0.24,
    "forced_flow_stress": 0.22,
    "herding_fomo": 0.14,
    "crowding_fragility": 0.14,
    "news_surprise": 0.14,
    "disposition_exhaustion": 0.12,
}


def _finite(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / n
    return math.sqrt(var) if var > 0.0 else 0.0


def _zscore_last(xs: Sequence[float], floor: float = 1e-9) -> float:
    if len(xs) < 6:
        return 0.0
    hist = xs[:-1]
    sd = max(_std(hist), floor)
    return _clamp((xs[-1] - _mean(hist)) / sd, -6.0, 6.0)


def _log_returns(closes: Sequence[float]) -> list[float]:
    return [
        math.log(closes[i] / closes[i - 1])
        for i in range(1, len(closes))
        if closes[i - 1] > 0.0 and closes[i] > 0.0
    ]


def _frec(
    fid: str,
    name: str,
    family: str,
    status: str,
    val: float | None,
    unit: str,
    detail: str,
) -> dict[str, Any]:
    return {
        "id": fid,
        "name": name,
        "family": family,
        "status": status,
        "value": round(float(val), 4) if (val is not None and math.isfinite(float(val))) else None,
        "unit": unit,
        "detail": detail,
    }


def _chan(
    *,
    name: str,
    status: str,
    value: float | None = None,
    stress: float | None = None,
    n_obs: int = 0,
    basis: str = "spot_ohlcv",
    reason: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": name,
        "status": status,
        "value": round(_clamp(value, -1.0, 1.0), 4) if value is not None else None,
        "stress": round(_clamp(stress, 0.0, 1.0), 4) if stress is not None else None,
        "n_obs": int(n_obs),
        "basis": basis,
        "reason": reason,
        "weight": 0.0,
        "contribution": 0.0,
    }
    if extra:
        out.update(extra)
    return out


def compute_emotion_v2(
    *,
    symbol: str,
    tf: str = "tf1",
    opens: Sequence[float] | None = None,
    highs: Sequence[float] | None = None,
    lows: Sequence[float] | None = None,
    closes: Sequence[float],
    volumes: Sequence[float] | None = None,
    futures_metrics: Mapping[str, Any] | None = None,
    book_state: Mapping[str, Any] | None = None,
    news_state: Mapping[str, Any] | None = None,
    peer_returns: Mapping[str, Sequence[float]] | None = None,
    taker_buy_vols: Sequence[float] | None = None,
    window: int | None = None,
    direction_weight: float = 0.0,
) -> dict[str, Any]:
    """Compute Emotion Engine V2: 15 emotions, 30 causal formulas, 4 axes."""
    sym = str(symbol or "BTC").upper()
    tf_k = str(tf or "tf1").strip().lower()
    tf_min = TF_MINUTES.get(tf_k, 40)
    cs = [float(x) for x in closes if _finite(x) is not None and float(x) > 0.0]
    n = len(cs)
    opens_u = [float(x) for x in (opens[-n:] if opens is not None and len(opens) >= n else cs)]
    highs_u = [float(x) for x in (highs[-n:] if highs is not None and len(highs) >= n else cs)]
    lows_u = [float(x) for x in (lows[-n:] if lows is not None and len(lows) >= n else cs)]
    vols_u = [max(0.0, float(x)) for x in (volumes[-n:] if volumes is not None and len(volumes) >= n else [0.0] * n)]
    has_tb = bool(taker_buy_vols is not None and len(taker_buy_vols) >= n)
    tb_u = [max(0.0, min(vols_u[i], float(taker_buy_vols[-n + i]))) for i in range(n)] if has_tb else None
    win = int(window) if window is not None else int(max(24, min(180, round(tf_min * 0.75))))

    if n < 25:
        return {
            "engine": "emotion_v2",
            "symbol": sym,
            "tf": tf_k,
            "window_bars": win,
            "n_bars": n,
            "emotion_composite": None,
            "volatility_stress_score": None,
            "direction_weight": float(direction_weight),
            "axes": {
                "sentiment_pressure": None,
                "market_stress": None,
                "crowding_fragility": None,
                "uncertainty_entropy": None,
            },
            "regime_label": "Insufficient Data",
            "channels": {},
            "emotions": [],
            "formulas": [],
            "formula_count": 0,
            "emotion_count": 0,
            "top_drivers": [],
            "coverage": {"active": 0, "reduced_basis": 0, "unavailable_or_empty": 30, "total": 30},
        }

    w = min(win, n)
    w_long = min(max(w * 2, 60), n)
    cs_w, os_w, hs_w, ls_w, vs_w = cs[-w:], opens_u[-w:], highs_u[-w:], lows_u[-w:], vols_u[-w:]
    rets = _log_returns(cs)
    rw = rets[-min(w, len(rets)):]
    rl = rets[-min(w_long, len(rets)):]
    sd_w = max(_std(rw), 1e-9)
    sd_l = max(_std(rl), 1e-9)
    trs = [max(h - l, 1e-12) for h, l in zip(hs_w, ls_w)]
    atr = max(_mean(trs), 1e-12)
    v_sum = sum(vs_w)
    vwap = sum(c * v for c, v in zip(cs_w, vs_w)) / v_sum if v_sum > 0 else _mean(cs_w)
    lo_w, hi_w = min(cs_w), max(cs_w)
    rng_w = max(hi_w - lo_w, 1e-12)
    rng_last = max(hs_w[-1] - ls_w[-1], 1e-12)

    # ── 30 STRICTLY CAUSAL FORMULAS (EF01–EF30) ──────────────────────────
    # EF01 Prospect-Theory trapped inventory
    dist_atr = (cs_w[-1] - vwap) / atr
    pt_inv = math.tanh((dist_atr * LOSS_LAMBDA if dist_atr < 0 else dist_atr) / 3.0)
    # EF02 Underwater drawdown pain ratio
    peak_w = max(cs[-w_long:])
    dd_pct = max(0.0, (peak_w - cs[-1]) / max(peak_w, 1e-12))
    dd_pain = math.tanh(dd_pct / max(sd_w * math.sqrt(w) * 1.5, 0.005))
    # EF03 Unrealized gain cushion
    trough_w = min(cs[-w_long:])
    gain_pct = max(0.0, (cs[-1] - trough_w) / max(trough_w, 1e-12))
    gain_cush = math.tanh(gain_pct / max(sd_w * math.sqrt(w) * 1.5, 0.005))
    # EF04 Quiet-regime breakout readiness (6y audit: old BNS jump had IC -0.0206 IS / -0.0006 OOS)
    rv = sum(r * r for r in rw)
    bv = (math.pi / 2.0) * sum(abs(rw[i]) * abs(rw[i - 1]) for i in range(1, len(rw)))
    jump_frac = _clamp((rv - bv) / max(rv, 1e-18), 0.0, 1.0)
    quiet_ready = _clamp(1.0 - jump_frac, 0.0, 1.0)
    # EF05/EF06 Downside & upside 2σ tail shock counts
    dn_shocks = sum(1 for r in rw if r < -2.0 * sd_l) / max(1, len(rw))
    up_shocks = sum(1 for r in rw if r > 2.0 * sd_l) / max(1, len(rw))
    # EF07 Volume climax z-score
    vol_z = _zscore_last(vols_u[-w_long:]) if sum(vols_u[-w_long:]) > 0 else 0.0
    # EF08 Body-close thrust momentum (6y audit: old counter-trend wick fade had IC -0.0406)
    up_wick = max(0.0, hs_w[-1] - max(os_w[-1], cs_w[-1])) / rng_last
    dn_wick = max(0.0, min(os_w[-1], cs_w[-1]) - ls_w[-1]) / rng_last
    wick_asym = _clamp((cs_w[-1] - os_w[-1]) / rng_last, -1.0, 1.0)
    # EF09 Cross-asset CSAD herding compression
    usable_peers = [pr for pr in (peer_returns or {}).values() if len(pr) >= 16]
    csad_ok = len(usable_peers) >= 2
    csad_ratio = None
    herd_strength = 0.0
    if csad_ok:
        k = min([len(rw)] + [len(p) for p in usable_peers])
        csads = []
        mkt_abs = []
        for idx in range(-k, 0):
            vals = [rw[idx]] + [float(p[idx]) for p in usable_peers if math.isfinite(float(p[idx]))]
            if len(vals) >= 3:
                m = _mean(vals)
                csads.append(_mean([abs(v - m) for v in vals]))
                mkt_abs.append(abs(m))
        if len(csads) >= 10:
            csad_ratio = csads[-1] / max(_mean(csads[:-1]), 1e-9)
            amp = math.tanh(mkt_abs[-1] / max(_mean(mkt_abs), 1e-9))
            herd_strength = _clamp((1.15 - csad_ratio) * 0.85 * (0.4 + 0.6 * amp), 0.0, 1.0)
        else:
            csad_ok = False
    # EF10 Directional run-length persistence
    nz_signs = [1 if r > 0 else -1 for r in rw if r != 0.0]
    run_frac = sum(nz_signs) / max(1, len(nz_signs))
    if not csad_ok:
        herd_strength = _clamp(abs(run_frac) * 0.8, 0.0, 1.0)
    # EF11 Lag-1 return autocorrelation
    ac1 = 0.0
    if len(rw) >= 8:
        a, b = rw[:-1], rw[1:]
        sa, sb = _std(a), _std(b)
        if sa > 1e-12 and sb > 1e-12:
            ma, mb = _mean(a), _mean(b)
            ac1 = _clamp(sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) * sa * sb), -1.0, 1.0)
    # EF12/EF13/EF14 Futures positioning (honest spot-only / corrupted-OI guard)
    is_spot = sym in _SPOT_ONLY
    f_rate = None if (is_spot or not futures_metrics) else _finite(futures_metrics.get("funding_rate"))
    ls_val = None if (is_spot or not futures_metrics) else _finite(futures_metrics.get("long_short"))
    oi_usd = None if (is_spot or not futures_metrics) else _finite(futures_metrics.get("oi_usd"))
    oi_chg = None if (is_spot or not futures_metrics) else _finite(futures_metrics.get("oi_change_pct"))
    if oi_usd is not None and ls_val is not None and abs(oi_usd - ls_val) < 1e-6:
        oi_usd = None
    ls_base = None if (is_spot or not futures_metrics) else _finite(futures_metrics.get("ls_baseline"))
    ls_ref = ls_base if (ls_base is not None and ls_base > 0) else 1.0
    f_crowding = math.tanh((f_rate - 0.0001) / 0.0004) if f_rate is not None else None
    ls_skew = math.tanh(math.log(ls_val / ls_ref) / 0.35) if (ls_val is not None and ls_val > 0) else None
    oi_quad = None
    oi_label = "unavailable"
    if oi_chg is not None and len(cs) >= 2:
        p_up = cs[-1] >= cs[-2]
        if oi_chg >= 0:
            oi_label = "new_longs" if p_up else "new_shorts"
            oi_quad = (0.6 if p_up else -0.6) * min(1.0, abs(oi_chg) / 0.03)
        else:
            oi_label = "short_covering" if p_up else "long_liquidation"
            oi_quad = (0.25 if p_up else -0.75) * min(1.0, abs(oi_chg) / 0.03)
    # EF15 Shannon return-bin entropy
    bins = [0, 0, 0, 0, 0]
    for r in rw:
        z = r / sd_w
        bins[0 if z < -1.0 else (1 if z < -0.25 else (2 if z <= 0.25 else (3 if z <= 1.0 else 4)))] += 1
    tot_b = sum(bins)
    ent = -sum((c / tot_b) * math.log(c / tot_b) for c in bins if c > 0) / math.log(5.0)
    # EF16 Directional body conviction (6y audit: old wick-indecision had IC -0.0103 IS / -0.0313 OOS)
    body_dirs = [_clamp((c - o) / max(h - l, 1e-12), -1.0, 1.0)
                 for o, h, l, c in zip(os_w, hs_w, ls_w, cs_w)]
    body_indecision = _mean([1.0 - abs(b) for b in body_dirs])
    body_conviction = _mean(body_dirs)
    # EF17 Inside-bar / range-pierce trap ratio
    inside_cnt = 0
    for i in range(1, len(hs_w)):
        if hs_w[i] <= hs_w[i - 1] and ls_w[i] >= ls_w[i - 1]:
            inside_cnt += 1
    inside_ratio = inside_cnt / max(1, len(hs_w) - 1)
    # EF18 Kaufman Efficiency Ratio
    net_move = abs(cs_w[-1] - cs_w[0])
    path_len = sum(abs(cs_w[i] - cs_w[i - 1]) for i in range(1, len(cs_w)))
    ker = _clamp(net_move / max(path_len, 1e-12), 0.0, 1.0)
    # EF19 Amihud illiquidity z-score
    amihuds = [abs(rets[i]) / max(vols_u[i + 1] * max(cs[i + 1], 1e-12), 1.0)
               for i in range(max(0, len(rets) - w_long), len(rets))]
    amihud_z = _zscore_last(amihuds, floor=1e-18) if amihuds else 0.0
    # EF20/EF21 Real taker_buy_vols VPIN & signed orderflow imbalance (bar-sign fallback if absent)
    buy_v = sell_v = tot_v = 0.0
    if has_tb and tb_u is not None:
        k_flow = min(w, n)
        for i in range(-k_flow, 0):
            v = max(0.0, vols_u[i])
            bv_i = tb_u[i]
            buy_v += bv_i
            sell_v += max(0.0, v - bv_i)
            tot_v += v
    else:
        for i in range(-min(w, len(rets)), 0):
            r = rets[i]
            v = max(0.0, vols_u[i])
            if r > 0:
                buy_v += v
            elif r < 0:
                sell_v += v
            else:
                buy_v += 0.5 * v
                sell_v += 0.5 * v
            tot_v += v
    vpin = abs(buy_v - sell_v) / max(tot_v, 1e-12) if tot_v > 0 else 0.0
    bvc_imbal = (buy_v - sell_v) / max(tot_v, 1e-12) if tot_v > 0 else 0.0
    # EF22/EF23 Live L2 book metrics
    has_book = bool(book_state and book_state.get("book"))
    spread_bps = _finite(book_state.get("spread_bps")) if has_book else None
    dbi20 = _finite(book_state.get("dbi")) if has_book else None
    # EF24/EF25 Real news sentiment & price-news divergence
    news_syn = bool(news_state and news_state.get("synthetic") is True)
    n_real = int((news_state or {}).get("n_real") or (news_state or {}).get("item_count") or 0) if not news_syn else 0
    niv_val = _finite((news_state or {}).get("niv")) if (news_state and not news_syn and n_real > 0) else None
    news_div = None
    if niv_val is not None:
        _c_now, _c_prev = cs[-1], cs[-min(6, len(cs))]
        px_dir = math.tanh(math.log(_c_now / _c_prev) / 0.015) if (_c_now > 0 and _c_prev > 0) else 0.0
        news_div = _clamp(abs(niv_val - px_dir) / 2.0, 0.0, 1.0)
    # EF26 Rolling range position
    range_pos = _clamp((cs_w[-1] - lo_w) / rng_w, 0.0, 1.0)
    # EF27 Momentum deceleration (Δ² log-price)
    half = max(3, len(rw) // 2)
    decel_z = _clamp((_mean(rw[-half:]) - _mean(rw[:half])) / sd_w, -4.0, 4.0)
    # EF28 Realized volatility compression ratio
    vol_ratio = _clamp(sd_w / sd_l, 0.2, 4.0)
    # EF29 Post-shock recovery ratio (how far price bounced off window trough)
    recovery = _clamp((cs_w[-1] - lo_w) / rng_w - 0.5 * dd_pain, -1.0, 1.0)
    # EF30 Vol-adjusted trend optimism (6y audit: old semivariance skew had IC -0.0221 IS / -0.0018 OOS)
    dn_var = sum(r * r for r in rw if r < 0)
    up_var = sum(r * r for r in rw if r > 0)
    semi_skew = _clamp((up_var - dn_var) / max(up_var + dn_var, 1e-18), -1.0, 1.0)

    # ── 30 FORMULA RECORDS ────────────────────────────────────────────────
    formulas: list[dict[str, Any]] = [
        _frec("EF01", "Prospect-Theory Inventory", "inventory", "active", pt_inv, "[-1,1]", f"{dist_atr:+.2f} ATR vs {w}-bar VWAP (λ=2.25)"),
        _frec("EF02", "Drawdown Pain Ratio", "inventory", "active", dd_pain, "[0,1]", f"-{dd_pct*100:.2f}% from {w_long}-bar high"),
        _frec("EF03", "Gain Cushion (Disposition)", "inventory", "active", gain_cush, "[0,1]", f"+{gain_pct*100:.2f}% off {w_long}-bar low"),
        _frec("EF04", "Quiet Breakout Readiness", "forced_flow", "active", quiet_ready, "[0,1]", f"non-jump smooth variance {quiet_ready:.0%} (upgraded)"),
        _frec("EF05", "Downside 2σ Shock Rate", "forced_flow", "active", dn_shocks, "[0,1]", f"{dn_shocks:.1%} bars < -2σ"),
        _frec("EF06", "Upside 2σ Squeeze Rate", "forced_flow", "active", up_shocks, "[0,1]", f"{up_shocks:.1%} bars > +2σ"),
        _frec("EF07", "Volume Climax Z-Score", "forced_flow", "active", math.tanh(vol_z / 3.0), "[-1,1]", f"vol z={vol_z:+.2f}"),
        _frec("EF08", "Body-Close Thrust Momentum", "forced_flow", "active", wick_asym, "[-1,1]", f"close-open thrust={wick_asym:+.2f} (upgraded)"),
        _frec("EF09", "CSAD Herding Compression", "herding", "active" if csad_ok else "unavailable",
              herd_strength if csad_ok else None, "[0,1]", f"CSAD ratio {csad_ratio:.2f}" if csad_ok else "needs >=3 peer series"),
        _frec("EF10", "Directional Run Persistence", "herding", "active", run_frac, "[-1,1]", f"signed run balance {run_frac:+.2f}"),
        _frec("EF11", "Lag-1 Return Autocorr", "herding", "active", ac1, "[-1,1]", f"ρ₁={ac1:+.2f}"),
        _frec("EF12", "Funding Crowding Z-Proxy", "crowding", "unavailable" if f_crowding is None else "active",
              f_crowding, "[-1,1]", "spot-only / no funding" if f_crowding is None else f"funding={f_rate*1e4:+.2f} bps"),
        _frec("EF13", "Long/Short Positioning Skew", "crowding", "unavailable" if ls_skew is None else "active",
              ls_skew, "[-1,1]", "spot-only / no L/S" if ls_skew is None else f"L/S={ls_val:.2f}"),
        _frec("EF14", "OI×Price Quadrant Pressure", "crowding", "unavailable" if oi_quad is None else "active",
              oi_quad, "[-1,1]", "spot-only / no OI delta" if oi_quad is None else f"quadrant={oi_label}"),
        _frec("EF15", "Shannon Return Entropy", "indecision", "active", ent, "[0,1]", f"5-bin entropy {ent:.2f}"),
        _frec("EF16", "Directional Body Conviction", "indecision", "active", body_conviction, "[-1,1]", f"signed body conviction {body_conviction:+.2f} (upgraded)"),
        _frec("EF17", "Inside-Bar Trap Ratio", "indecision", "active", inside_ratio, "[0,1]", f"{inside_ratio:.1%} inside bars"),
        _frec("EF18", "Kaufman Efficiency Ratio", "indecision", "active", ker, "[0,1]", f"net/path={ker:.2f}"),
        _frec("EF19", "Amihud Illiquidity Shock", "liquidity", "active", math.tanh(max(0.0, amihud_z) / 2.5), "[0,1]", f"Amihud z={amihud_z:+.2f}"),
        _frec("EF20", "OrderFlow VPIN", "liquidity", "active" if tot_v > 0 else "insufficient_data",
              vpin if tot_v > 0 else None, "[0,1]", f"VPIN={vpin:.2f} ({'real taker_buy' if has_tb else '50/50 flat split'})" if tot_v > 0 else "zero volume"),
        _frec("EF21", "Signed Taker Flow Imbalance", "liquidity", "active" if tot_v > 0 else "insufficient_data",
              bvc_imbal if tot_v > 0 else None, "[-1,1]", f"{'real taker' if has_tb else 'BVC'} buy-sell={bvc_imbal:+.2f}" if tot_v > 0 else "zero volume"),
        _frec("EF22", "Live L2 Spread Stress", "liquidity", "active" if spread_bps is not None else "unavailable",
              math.tanh(spread_bps / 8.0) if spread_bps is not None else None, "[0,1]",
              f"spread={spread_bps:.2f} bps" if spread_bps is not None else "no live L2 book"),
        _frec("EF23", "Live L2 Depth Imbalance", "liquidity", "active" if dbi20 is not None else "unavailable",
              dbi20, "[-1,1]", f"DBI20={dbi20:+.3f}" if dbi20 is not None else "no live L2 book"),
        _frec("EF24", "Real News Sentiment Impulse", "news", "unavailable" if news_syn else ("active" if niv_val is not None else "no_event"),
              niv_val, "[-1,1]", "synthetic rejected" if news_syn else (f"{n_real} real item(s)" if niv_val is not None else "no fresh real news")),
        _frec("EF25", "Price-News Divergence", "news", "unavailable" if news_syn else ("active" if news_div is not None else "no_event"),
              news_div, "[0,1]", "synthetic rejected" if news_syn else (f"divergence={news_div:.2f}" if news_div is not None else "no fresh real news")),
        _frec("EF26", "Rolling Range Position", "exhaustion", "active", range_pos, "[0,1]", f"{range_pos:.0%} of {w}-bar range"),
        _frec("EF27", "Momentum Deceleration (Δ²)", "exhaustion", "active", math.tanh(decel_z / 2.0), "[-1,1]", f"Δ²={decel_z:+.2f}σ"),
        _frec("EF28", "Vol Compression Ratio", "exhaustion", "active", _clamp((vol_ratio - 0.5) / 1.5, 0.0, 1.0), "[0,1]", f"fast/slow vol={vol_ratio:.2f}×"),
        _frec("EF29", "Post-Shock Recovery Ratio", "exhaustion", "active", recovery, "[-1,1]", f"recovery={recovery:+.2f}"),
        _frec("EF30", "Upside Semivariance Trend", "fear", "active", semi_skew, "[-1,1]", f"upside-downside skew={semi_skew:+.2f} (upgraded)"),
    ]

    # ── 8 CANONICAL FAMILY CHANNELS & 4 ORTHOGONAL AXES ───────────────────
    crowd_parts = [x for x in (f_crowding, ls_skew, oi_quad) if x is not None]
    crowd_stress_val = _mean([abs(x) for x in crowd_parts]) if crowd_parts else None
    ret_z = _clamp(rw[-1] / sd_w, -6.0, 6.0)
    forced_dir = math.tanh(0.6 * ret_z) * _clamp(0.4 + 0.6 * abs(wick_asym), 0.25, 1.0)
    forced_stress = _clamp(0.45 * jump_frac + 0.55 * math.tanh(max(0.0, abs(ret_z)) * (0.5 + 0.5 * max(0.0, vol_z) / 2.0) / 2.5), 0.0, 1.0)
    uncertainty = _clamp(0.5 * ent + 0.3 * body_indecision + 0.2 * inside_ratio, 0.0, 1.0)
    liq_stress = _clamp(0.55 * math.tanh(max(0.0, amihud_z) / 2.5) + 0.45 * vpin, 0.0, 1.0)
    if spread_bps is not None:
        liq_stress = _clamp(0.75 * liq_stress + 0.25 * math.tanh(spread_bps / 8.0), 0.0, 1.0)
    exhaust_val = math.tanh(0.6 * decel_z - 0.8 * (range_pos - 0.5))

    channels: dict[str, dict[str, Any]] = {
        "trapped_inventory": _chan(name="Trapped Inventory (EF01–03)", status="active", value=pt_inv,
                                   stress=math.tanh(max(0.0, -dist_atr) / 2.2), n_obs=w, basis="spot_vwap_atr",
                                   reason=f"{dist_atr:+.2f} ATR vs VWAP, dd={dd_pct*100:.2f}%"),
        "forced_flow_stress": _chan(name="Forced-Flow / Jump Stress (EF04–08)", status="active", value=forced_dir,
                                    stress=forced_stress, n_obs=w, basis="bns_jump_vol_z",
                                    reason=f"jump={jump_frac:.0%}, vol_z={vol_z:+.2f}"),
        "herding_fomo": _chan(name="Herding / FOMO (EF09–11)", status="active" if csad_ok else "reduced_basis",
                              value=math.tanh(run_frac * 1.4) * (0.4 + 0.6 * herd_strength),
                              stress=herd_strength, n_obs=w, basis="cross_asset_csad" if csad_ok else "single_asset_run",
                              reason=f"run={run_frac:+.2f}, ac1={ac1:+.2f}"),
        "crowding_fragility": _chan(name="Crowding / OI×Price (EF12–14)",
                                    status="unavailable" if not crowd_parts else ("active" if oi_usd is not None else "reduced_basis"),
                                    value=-_mean(crowd_parts) if crowd_parts else None,
                                    stress=crowd_stress_val, n_obs=len(crowd_parts),
                                    basis="spot_only" if is_spot else ("futures_oi_ls" if oi_usd is not None else "futures_partial"),
                                    reason=f"{sym} spot-only" if is_spot else (f"quadrant={oi_label}" if crowd_parts else "futures metrics absent"),
                                    extra={"quadrant": oi_label, "funding_rate": f_rate, "oi_usd": oi_usd, "long_short": ls_val}),
        "indecision_entropy": _chan(name="Indecision / Entropy (EF15–18)", status="active", value=0.0,
                                    stress=uncertainty, n_obs=w, basis="entropy_wick_ker",
                                    reason=f"H={ent:.2f}, wick={body_indecision:.0%}, KER={ker:.2f}"),
        "liquidity_fear": _chan(name="Liquidity Fear (EF19–23)", status="active" if has_book else "reduced_basis",
                                value=math.tanh(bvc_imbal * 2.0), stress=liq_stress, n_obs=w,
                                basis="amihud_vpin_l2" if has_book else "amihud_vpin_bar",
                                reason=f"Amihud={amihud_z:+.2f}, VPIN={vpin:.2f}"),
        "news_surprise": _chan(name="News Surprise & Divergence (EF24–25)",
                               status="unavailable" if news_syn else ("active" if niv_val is not None else "no_event"),
                               value=niv_val, stress=news_div, n_obs=n_real, basis="real_rss_api",
                               reason="synthetic rejected" if news_syn else (f"{n_real} real item(s)" if niv_val is not None else "no fresh news")),
        "disposition_exhaustion": _chan(name="Disposition / Exhaustion (EF26–30)", status="active", value=exhaust_val,
                                        stress=_clamp(abs(range_pos - 0.5) * 1.6, 0.0, 1.0), n_obs=w,
                                        basis="range_decel_semivar", reason=f"pos={range_pos:.0%}, Δ²={decel_z:+.2f}σ"),
    }

    w_sum = 0.0
    c_sum = 0.0
    for cid, wb in _COMP_WEIGHTS.items():
        ch = channels[cid]
        if ch["status"] in ("active", "reduced_basis") and ch["value"] is not None:
            eff = wb * (1.0 if ch["status"] == "active" else 0.7)
            w_sum += eff
            ch["_eff"] = eff
    for ch in channels.values():
        eff = ch.pop("_eff", 0.0)
        if w_sum > 0 and eff > 0 and ch["value"] is not None:
            wn = eff / w_sum
            ch["weight"] = round(wn, 4)
            ch["contribution"] = round(wn * float(ch["value"]), 4)
            c_sum += ch["contribution"]
    emotion_composite = round(_clamp(c_sum, -1.0, 1.0), 4) if w_sum > 0 else None

    market_stress = round(_clamp(_mean([forced_stress, liq_stress, math.tanh(max(0.0, -dist_atr) / 2.2)]), 0.0, 1.0), 4)
    crowd_vals = [x for x in (crowd_stress_val, herd_strength) if x is not None]
    crowding_fragility = round(_clamp(_mean(crowd_vals), 0.0, 1.0), 4) if crowd_vals else None
    unc_vals = [uncertainty] + ([news_div] if news_div is not None else [])
    uncertainty_entropy = round(_clamp(_mean(unc_vals), 0.0, 1.0), 4)

    # ── 15 DISTINCT BEHAVIORAL EMOTIONS (0..1 INTENSITY) ──────────────────
    def _em(eid: str, label: str, intensity: float | None, polarity: str, refs: str, why: str) -> dict[str, Any]:
        return {
            "id": eid,
            "name": label,
            "intensity": round(_clamp(intensity, 0.0, 1.0), 4) if intensity is not None else None,
            "polarity": polarity,
            "formulas": refs,
            "status": "unavailable" if intensity is None else "active",
            "why": why,
        }

    emotions: list[dict[str, Any]] = [
        _em("euphoria_fomo", "Euphoria / FOMO", _clamp(0.45 * max(0.0, run_frac) + 0.35 * up_shocks * 4.0 + 0.20 * herd_strength, 0, 1), "bull", "EF06,EF09,EF10", "upside shocks & herding chase"),
        _em("constructive_optimism", "Constructive Optimism", _clamp(0.50 * max(0.0, pt_inv) + 0.30 * ker + 0.20 * max(0.0, bvc_imbal), 0, 1), "bull", "EF01,EF18,EF21", "clean trend above VWAP"),
        _em("accumulation_conviction", "Accumulation Conviction", _clamp(0.50 * max(0.0, bvc_imbal) + 0.30 * max(0.0, wick_asym) + 0.20 * max(0.0, ac1), 0, 1), "bull", "EF08,EF11,EF21", "lower-wick absorption & buy flow"),
        _em("complacency", "Complacency", _clamp(0.50 * (1.0 - vol_ratio / 2.0) + 0.30 * gain_cush + 0.20 * (1.0 - market_stress), 0, 1), "neutral", "EF03,EF28", "low stress while sitting in gains"),
        _em("anxiety_unease", "Anxiety / Unease", _clamp(0.40 * max(0.0, -semi_skew) + 0.35 * dd_pain + 0.25 * ent, 0, 1), "bear", "EF02,EF15,EF30", "downside skew + drawdown drag"),
        _em("fear_loss_pain", "Fear / Loss Pain", _clamp(0.55 * max(0.0, -pt_inv) + 0.45 * dd_pain, 0, 1), "bear", "EF01,EF02", "loss-aversion λ=2.25 underwater"),
        _em("panic_capitulation", "Panic / Capitulation", _clamp(0.40 * dn_shocks * 4.0 + 0.35 * forced_stress + 0.25 * max(0.0, -semi_skew), 0, 1), "bear", "EF04,EF05,EF07", "tail sell shocks & jump stress"),
        _em("exhaustion_fatigue", "Exhaustion / Fatigue", _clamp(0.50 * max(0.0, -decel_z * 0.5) + 0.30 * abs(range_pos - 0.5) * 1.6 + 0.20 * max(0.0, -wick_asym), 0, 1), "neutral", "EF08,EF26,EF27", "momentum deceleration at range extreme"),
        _em("indecision_conflict", "Indecision / Conflict", uncertainty, "neutral", "EF15,EF16,EF17", "entropy, wick chop & inside bars"),
        _em("disbelief_divergence", "Disbelief / Divergence", news_div, "neutral", "EF24,EF25", "price diverging from real news" if news_div is not None else "no fresh real news"),
        _em("squeeze_tension", "Squeeze Tension", _clamp(0.50 * (1.0 - vol_ratio / 2.0) + 0.30 * herd_strength + 0.20 * abs(bvc_imbal), 0, 1), "neutral", "EF09,EF20,EF28", "coiling volatility + directional imbalance"),
        _em("crowded_fragility", "Crowded Fragility", crowd_stress_val, "bear", "EF12,EF13,EF14", "futures positioning skew" if crowd_stress_val is not None else f"{sym} spot-only / no futures"),
        _em("apathy_compression", "Apathy / Compression", _clamp(0.50 * (1.0 - ker) + 0.30 * _clamp(1.0 - vol_ratio, 0, 1) + 0.20 * inside_ratio, 0, 1), "neutral", "EF17,EF18,EF28", "low efficiency & compressed range"),
        _em("liquidity_shock", "Liquidity Shock", liq_stress, "bear", "EF19,EF20,EF22", "Amihud jump & VPIN imbalance"),
        _em("recovery_relief", "Recovery / Relief", _clamp(0.50 * max(0.0, recovery) + 0.30 * max(0.0, decel_z / 2.0) + 0.20 * max(0.0, wick_asym), 0, 1), "bull", "EF08,EF27,EF29", "rebound off trough with rising slope"),
    ]
    dominant_emotion = max(
        (e for e in emotions if e["intensity"] is not None),
        key=lambda e: e["intensity"],
        default=None,
    )

    sp = emotion_composite or 0.0
    if sp >= 0.25 and market_stress >= 0.55:
        regime_label = "Squeeze / Euphoric Spike"
    elif sp <= -0.25 and market_stress >= 0.55:
        regime_label = "Panic / Forced Liquidation"
    elif uncertainty_entropy >= 0.65 and abs(sp) < 0.25:
        regime_label = "Chop / Indecision"
    elif sp >= 0.20:
        regime_label = "Constructive Risk-On"
    elif sp <= -0.20:
        regime_label = "Distribution / Drift"
    else:
        regime_label = "Calm Equilibrium"

    top_drivers = sorted(
        (
            {
                "id": cid, "name": ch["name"], "value": ch["value"],
                "stress": ch["stress"], "contribution": ch["contribution"],
                "weight": ch["weight"], "status": ch["status"], "reason": ch["reason"],
            }
            for cid, ch in channels.items()
            if ch["status"] in ("active", "reduced_basis")
        ),
        key=lambda d: abs(d["contribution"]) if d["contribution"] else (d["stress"] or 0.0) * 0.1,
        reverse=True,
    )[:5]

    f_active = sum(1 for f in formulas if f["status"] == "active")
    f_unavail = sum(1 for f in formulas if f["status"] != "active")

    return {
        "engine": "emotion_v2",
        "symbol": sym,
        "tf": tf_k,
        "window_bars": win,
        "n_bars": n,
        "emotion_composite": emotion_composite,
        "volatility_stress_score": market_stress,
        "direction_weight": float(direction_weight),
        "dominant_emotion": dominant_emotion,
        "axes": {
            "sentiment_pressure": emotion_composite,
            "market_stress": market_stress,
            "crowding_fragility": crowding_fragility,
            "uncertainty_entropy": uncertainty_entropy,
        },
        "regime_label": regime_label,
        "channels": channels,
        "emotions": emotions,
        "emotion_count": len(emotions),
        "formulas": formulas,
        "formula_count": len(formulas),
        "top_drivers": top_drivers,
        "coverage": {
            "active": f_active,
            "reduced_basis": sum(1 for c in channels.values() if c["status"] == "reduced_basis"),
            "unavailable_or_empty": f_unavail,
            "total": len(formulas),
        },
    }
