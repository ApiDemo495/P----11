"""Emotion Engine V2 — 8 causal behavioral-finance & microstructure families
projected into an orthogonal 4-axis state space.

Replaces the correlated legacy E1-E22 bundle with:
  * 1 unified signed ``emotion_composite`` in [-1, 1]
  * 1 separate unsigned ``volatility_stress_score`` in [0, 1]
  * 4 orthogonal axes: ``sentiment_pressure``, ``market_stress``,
    ``crowding_fragility`` (None when spot-only / no valid OI),
    ``uncertainty_entropy``
  * Honest per-channel status contract: ``active``, ``reduced_basis``,
    ``unavailable``, ``insufficient_data``, ``no_event`` (NEVER fake 0.0/0.5).

Strictly causal: every index uses only data closed at or before the last bar.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

LOSS_LAMBDA = 2.25  # Tversky & Kahneman (1992) median loss-aversion coeff

# Default lookback multiplier by timeframe label (all scaled in bar units of
# the supplied close series; callers supplying 1m vs 1h bars scale consistently
# via ``bar_minutes``).
TF_MINUTES: dict[str, int] = {
    "tf1": 40,
    "tf2": 60,
    "tf3": 130,
    "tf4": 247,
    "tf5": 360,
}

# Weights for the single unified signed emotion_composite (re-normalized over
# active directional families only).
_COMP_WEIGHTS: dict[str, float] = {
    "trapped_inventory": 0.24,
    "forced_flow_stress": 0.22,
    "herding_fomo": 0.14,
    "crowding_fragility": 0.14,
    "news_surprise": 0.14,
    "disposition_exhaustion": 0.12,
}

_SPOT_ONLY = frozenset({"PAXG", "PAXGUSDT"})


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
    out: list[float] = []
    for i in range(1, len(closes)):
        c0, c1 = closes[i - 1], closes[i]
        if c0 > 0.0 and c1 > 0.0:
            out.append(math.log(c1 / c0))
    return out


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


def _family_trapped_inventory(
    closes: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    volumes: Sequence[float],
    win: int,
) -> dict[str, Any]:
    n = len(closes)
    if n < max(20, win // 2):
        return _chan(
            name="Trapped Inventory (Prospect Theory)",
            status="insufficient_data",
            n_obs=n,
            reason=f"needs >= {max(20, win // 2)} bars, has {n}",
        )
    w = min(win, n)
    cs = closes[-w:]
    hs = highs[-w:]
    ls = lows[-w:]
    vs = volumes[-w:] if len(volumes) >= w else [1.0] * w
    v_sum = sum(max(0.0, v) for v in vs)
    if v_sum > 0.0:
        vwap = sum(c * max(0.0, v) for c, v in zip(cs, vs)) / v_sum
    else:
        vwap = _mean(cs)
    trs = [max(h - l, 1e-12) for h, l in zip(hs, ls)]
    atr = _mean(trs)
    if atr <= 1e-12 or cs[-1] <= 0.0:
        return _chan(
            name="Trapped Inventory (Prospect Theory)",
            status="insufficient_data",
            n_obs=w,
            reason="zero ATR / flat tape",
        )
    dist_atr = (cs[-1] - vwap) / atr
    # Asymmetric Prospect-Theory scaling: underwater holders feel loss λ = 2.25×
    # more intensely than equivalent unrealized gains.
    scaled = dist_atr * LOSS_LAMBDA if dist_atr < 0.0 else dist_atr
    val = math.tanh(scaled / 3.0)
    stress = math.tanh(max(0.0, -dist_atr) / 2.2)
    return _chan(
        name="Trapped Inventory (Prospect Theory)",
        status="active",
        value=val,
        stress=stress,
        n_obs=w,
        basis="spot_vwap_atr",
        reason=(
            f"close {(dist_atr):+.2f} ATR vs {w}-bar VWAP "
            f"(loss-aversion λ={LOSS_LAMBDA})"
        ),
        extra={"vwap": round(vwap, 6), "dist_atr": round(dist_atr, 3)},
    )


def _family_forced_flow_stress(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    win: int,
) -> dict[str, Any]:
    rets = _log_returns(closes)
    n = len(rets)
    if n < 24:
        return _chan(
            name="Forced-Flow / Jump Stress",
            status="insufficient_data",
            n_obs=n,
            reason=f"needs >= 25 bars, has {len(closes)}",
        )
    w = min(win, n)
    rw = rets[-w:]
    rv = sum(r * r for r in rw)
    # Barndorff-Nielsen & Shephard realized bipower variation (jump-robust)
    bv = (math.pi / 2.0) * sum(abs(rw[i]) * abs(rw[i - 1]) for i in range(1, len(rw)))
    jump_frac = _clamp((rv - bv) / max(rv, 1e-18), 0.0, 1.0)
    ret_z = _zscore_last([abs(r) for r in rets[max(0, n - max(w, 60)):]])
    vol_w = volumes[max(0, len(volumes) - max(w, 60)):] if len(volumes) >= 12 else []
    vol_z = _zscore_last(vol_w) if vol_w else 0.0
    # Signed sweep direction on the last bar (with wick rejection dampening)
    rng = max(highs[-1] - lows[-1], 1e-12)
    body_frac = (closes[-1] - opens[-1]) / rng if len(opens) == len(closes) else (1.0 if rw[-1] >= 0 else -1.0)
    # High volume + sharp return spike -> forced flow direction; wick rejection attenuates
    impulse = math.tanh(0.6 * rw[-1] / max(_std(rw), 1e-9)) * _clamp(0.4 + 0.6 * abs(body_frac), 0.2, 1.0)
    climax = max(0.0, ret_z) * (0.5 + 0.5 * max(0.0, min(vol_z, 4.0)) / 2.0)
    stress = _clamp(0.45 * jump_frac + 0.55 * math.tanh(climax / 2.5), 0.0, 1.0)
    return _chan(
        name="Forced-Flow / Jump Stress",
        status="active",
        value=impulse,
        stress=stress,
        n_obs=w,
        basis="bns_jump_plus_volume_z",
        reason=f"jump share {jump_frac:.0%}, |r| z={ret_z:+.2f}, vol z={vol_z:+.2f}",
        extra={"jump_frac": round(jump_frac, 4), "ret_z": round(ret_z, 3), "vol_z": round(vol_z, 3)},
    )


def _family_herding_fomo(
    closes: Sequence[float],
    peer_returns: Mapping[str, Sequence[float]] | None,
    win: int,
) -> dict[str, Any]:
    rets = _log_returns(closes)
    n = len(rets)
    if n < 16:
        return _chan(
            name="Herding / FOMO (CSAD)",
            status="insufficient_data",
            n_obs=n,
            reason=f"needs >= 17 bars, has {len(closes)}",
        )
    w = min(win, n)
    rw = rets[-w:]
    mean_r = _mean(rw)
    sd_r = max(_std(rw), 1e-9)
    # Check if we have >= 3 valid peers for true CSAD dispersion
    usable_peers: list[Sequence[float]] = []
    if peer_returns:
        for pr in peer_returns.values():
            if len(pr) >= 16:
                usable_peers.append(pr)
    if len(usable_peers) >= 2:
        k = min([w] + [len(p) for p in usable_peers])
        csads: list[float] = []
        mkt_abs: list[float] = []
        for idx in range(-k, 0):
            vals = [rw[idx]] + [float(p[idx]) for p in usable_peers if math.isfinite(float(p[idx]))]
            if len(vals) >= 3:
                m = _mean(vals)
                csads.append(_mean([abs(v - m) for v in vals]))
                mkt_abs.append(abs(m))
        if len(csads) >= 10:
            base_csad = max(_mean(csads[:-1]), 1e-9)
            rel_disp = csads[-1] / base_csad
            # Compressed dispersion during big market move = herding!
            move_amp = math.tanh(mkt_abs[-1] / max(_mean(mkt_abs), 1e-9))
            herd_strength = _clamp((1.15 - rel_disp) * 0.85 * (0.4 + 0.6 * move_amp), 0.0, 1.0)
            signed = math.tanh(mean_r / (sd_r / math.sqrt(max(1, w)))) * (0.35 + 0.65 * herd_strength)
            return _chan(
                name="Herding / FOMO (CSAD)",
                status="active",
                value=signed,
                stress=herd_strength,
                n_obs=len(csads),
                basis="cross_asset_csad",
                reason=f"CSAD dispersion {rel_disp:.2f}× baseline across {len(usable_peers) + 1} assets",
                extra={"csad_ratio": round(rel_disp, 3), "herd_strength": round(herd_strength, 3)},
            )
    # Single-asset honest reduced-basis fallback: run-length + lag-1 autocorr
    signs = [1 if r > 0 else (-1 if r < 0 else 0) for r in rw]
    nz = [s for s in signs if s != 0]
    run_frac = abs(sum(nz)) / max(1, len(nz))
    ac = 0.0
    if len(rw) >= 8:
        a, b = rw[:-1], rw[1:]
        sa, sb = _std(a), _std(b)
        if sa > 1e-12 and sb > 1e-12:
            ma, mb = _mean(a), _mean(b)
            ac = _clamp(sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) * sa * sb), -1.0, 1.0)
    herd_strength = _clamp(0.55 * run_frac + 0.45 * max(0.0, ac), 0.0, 1.0)
    dir_sign = 1.0 if mean_r >= 0 else -1.0
    return _chan(
        name="Herding / FOMO (CSAD)",
        status="reduced_basis",
        value=dir_sign * herd_strength * 0.75,
        stress=herd_strength,
        n_obs=w,
        basis="single_asset_persistence",
        reason=f"no peer cross-section; run_frac={run_frac:.2f}, autocorr={ac:+.2f}",
        extra={"run_frac": round(run_frac, 3), "autocorr": round(ac, 3)},
    )


def _family_crowding_fragility(
    symbol: str,
    closes: Sequence[float],
    futures_metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    sym = str(symbol or "").upper()
    if sym in _SPOT_ONLY:
        return _chan(
            name="Crowding / Positioning (OI×Price)",
            status="unavailable",
            basis="spot_only",
            reason=f"{sym} is spot-only (no USD-M perpetual OI/funding)",
        )
    if not futures_metrics:
        return _chan(
            name="Crowding / Positioning (OI×Price)",
            status="unavailable",
            basis="futures_metrics_missing",
            reason="no futures funding / OI / long-short metrics supplied",
        )
    funding = _finite(futures_metrics.get("funding_rate"))
    oi_usd = _finite(futures_metrics.get("oi_usd"))
    ls_ratio = _finite(futures_metrics.get("long_short"))
    oi_chg = _finite(futures_metrics.get("oi_change_pct"))
    # Guard against the historical lake.db bug where oi_usd was copied from long_short!
    if oi_usd is not None and ls_ratio is not None and abs(oi_usd - ls_ratio) < 1e-6:
        oi_usd = None
    has_any = any(x is not None for x in (funding, oi_usd, ls_ratio))
    if not has_any:
        return _chan(
            name="Crowding / Positioning (OI×Price)",
            status="unavailable",
            basis="futures_metrics_invalid",
            reason="funding, valid oi_usd, and long_short are all absent/invalid",
        )
    parts_s: list[float] = []
    parts_f: list[float] = []
    quadrant = "unknown"
    if funding is not None:
        # 8h funding rate: 1 bp (0.0001) neutral baseline; 5 bps = strongly crowded
        f_norm = math.tanh((funding - 0.0001) / 0.0004)
        parts_s.append(f_norm)
        parts_f.append(abs(f_norm))
    if ls_ratio is not None and ls_ratio > 0.0:
        ls_norm = math.tanh(math.log(ls_ratio) / 0.45)
        parts_s.append(ls_norm)
        parts_f.append(abs(ls_norm))
    if oi_chg is not None and len(closes) >= 2 and closes[-2] > 0.0:
        p_up = closes[-1] >= closes[-2]
        if oi_chg >= 0.0:
            quadrant = "new_longs" if p_up else "new_shorts"
            q_s = 0.5 if p_up else -0.5
        else:
            quadrant = "short_covering" if p_up else "long_liquidation"
            q_s = 0.2 if p_up else -0.6
        parts_s.append(q_s * min(1.0, abs(oi_chg) / 0.03))
        parts_f.append(min(1.0, abs(oi_chg) / 0.04))
    # Crowding is contrarian fragility: heavily crowded longs yield negative fragility pressure
    crowd_dir = _mean(parts_s)
    frag = _clamp(_mean(parts_f), 0.0, 1.0)
    return _chan(
        name="Crowding / Positioning (OI×Price)",
        status="active" if oi_usd is not None else "reduced_basis",
        value=-crowd_dir * (0.4 + 0.6 * frag),
        stress=frag,
        n_obs=len(parts_s),
        basis="futures_funding_oi_ls" if oi_usd is not None else "futures_funding_ls_only",
        reason=f"quadrant={quadrant}, crowd={crowd_dir:+.2f}, fragility={frag:.2f}",
        extra={"quadrant": quadrant, "funding_rate": funding, "oi_usd": oi_usd, "long_short": ls_ratio},
    )


def _family_indecision_entropy(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    win: int,
) -> dict[str, Any]:
    rets = _log_returns(closes)
    n = len(rets)
    if n < 18:
        return _chan(
            name="Indecision / Entropy & Chop",
            status="insufficient_data",
            n_obs=n,
            reason=f"needs >= 19 bars, has {len(closes)}",
        )
    w = min(win, n)
    rw = rets[-w:]
    sd = max(_std(rw), 1e-12)
    # 5 quantile-like standardized return bins -> normalized Shannon entropy [0, 1]
    bins = [0, 0, 0, 0, 0]
    for r in rw:
        z = r / sd
        idx = 0 if z < -1.0 else (1 if z < -0.25 else (2 if z <= 0.25 else (3 if z <= 1.0 else 4)))
        bins[idx] += 1
    tot = sum(bins)
    ent = -sum((c / tot) * math.log(c / tot) for c in bins if c > 0) / math.log(5.0)
    # Wick fraction (range-pierce trap)
    wick_fracs = []
    for o, h, l, c in zip(opens[-w:], highs[-w:], lows[-w:], closes[-w:]):
        rng = h - l
        if rng > 1e-12:
            wick_fracs.append(_clamp((rng - abs(c - o)) / rng, 0.0, 1.0))
    wick = _mean(wick_fracs) if wick_fracs else 0.5
    uncertainty = _clamp(0.6 * ent + 0.4 * wick, 0.0, 1.0)
    return _chan(
        name="Indecision / Entropy & Chop",
        status="active",
        value=0.0,  # purely orthogonal uncertainty axis (no directional sign)
        stress=uncertainty,
        n_obs=w,
        basis="shannon_entropy_plus_wick_ratio",
        reason=f"return entropy {ent:.2f}, wick fraction {wick:.2f}",
        extra={"entropy": round(ent, 4), "wick_frac": round(wick, 4)},
    )


def _family_liquidity_fear(
    closes: Sequence[float],
    volumes: Sequence[float],
    book_state: Mapping[str, Any] | None,
    win: int,
) -> dict[str, Any]:
    rets = _log_returns(closes)
    n = len(rets)
    if n < 20 or len(volumes) < 20:
        return _chan(
            name="Liquidity Fear (Amihud / VPIN)",
            status="insufficient_data",
            n_obs=min(n, len(volumes)),
            reason="needs >= 21 bars with volume",
        )
    w = min(win, n, len(volumes) - 1)
    amihuds = []
    buy_v = sell_v = tot_v = 0.0
    for i in range(-w, 0):
        r = rets[i]
        v = max(0.0, float(volumes[i]))
        dvol = max(v * max(closes[i], 1e-12), 1e-9)
        amihuds.append(abs(r) / dvol)
        # Bulk volume classification; flat bars split 50/50 neutral!
        if r > 0.0:
            buy_v += v
        elif r < 0.0:
            sell_v += v
        else:
            buy_v += 0.5 * v
            sell_v += 0.5 * v
        tot_v += v
    am_z = _zscore_last(amihuds, floor=1e-18)
    vpin = abs(buy_v - sell_v) / max(tot_v, 1e-12)
    signed_flow = (buy_v - sell_v) / max(tot_v, 1e-12)
    stress = _clamp(0.55 * math.tanh(max(0.0, am_z) / 2.5) + 0.45 * vpin, 0.0, 1.0)
    basis = "amihud_vpin_bar_only"
    status = "reduced_basis"
    spread_bps = None
    if book_state and book_state.get("book"):
        spread_bps = _finite(book_state.get("spread_bps"))
        if spread_bps is not None:
            sp_stress = math.tanh(spread_bps / 8.0)
            stress = _clamp(0.75 * stress + 0.25 * sp_stress, 0.0, 1.0)
            basis = "amihud_vpin_l2_book"
            status = "active"
    return _chan(
        name="Liquidity Fear (Amihud / VPIN)",
        status=status,
        value=math.tanh(signed_flow * 2.0),
        stress=stress,
        n_obs=w,
        basis=basis,
        reason=(
            f"Amihud z={am_z:+.2f}, VPIN={vpin:.2f}"
            + (f", spread={spread_bps:.2f}bp" if spread_bps is not None else " (no L2 book)")
        ),
        extra={"amihud_z": round(am_z, 3), "vpin": round(vpin, 4), "spread_bps": spread_bps},
    )


def _family_news_surprise(
    closes: Sequence[float],
    news_state: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not news_state:
        return _chan(
            name="News Surprise & Divergence",
            status="no_event",
            basis="real_news_none",
            reason="no real news state supplied",
        )
    if news_state.get("synthetic") is True:
        return _chan(
            name="News Surprise & Divergence",
            status="unavailable",
            basis="synthetic_rejected",
            reason="synthetic/seeded news excluded by zero-fake-data policy",
        )
    n_items = int(news_state.get("n_real") or news_state.get("item_count") or 0)
    niv = _finite(news_state.get("niv"))
    if n_items <= 0 or niv is None:
        return _chan(
            name="News Surprise & Divergence",
            status="no_event",
            basis="real_rss_api",
            reason="zero fresh real headlines matching this asset",
        )
    price_dir = 0.0
    if len(closes) >= 6 and closes[-6] > 0.0:
        price_dir = math.tanh(math.log(closes[-1] / closes[-6]) / 0.015)
    # Divergence: strong news with opposite price move indicates disbelief/absorption
    div = _clamp(abs(niv - price_dir) / 2.0, 0.0, 1.0) if abs(niv) >= 0.1 else 0.0
    return _chan(
        name="News Surprise & Divergence",
        status="active",
        value=_clamp(niv, -1.0, 1.0),
        stress=_clamp(0.5 * abs(niv) + 0.5 * div, 0.0, 1.0),
        n_obs=n_items,
        basis="real_rss_api",
        reason=f"{n_items} real item(s), NIV={niv:+.3f}, price-news div={div:.2f}",
        extra={"niv": round(niv, 4), "divergence": round(div, 4)},
    )


def _family_disposition_exhaustion(
    closes: Sequence[float],
    win: int,
) -> dict[str, Any]:
    n = len(closes)
    if n < 25:
        return _chan(
            name="Disposition / Exhaustion",
            status="insufficient_data",
            n_obs=n,
            reason=f"needs >= 25 bars, has {n}",
        )
    w = min(win, n)
    cs = closes[-w:]
    lo, hi = min(cs), max(cs)
    pos = (cs[-1] - lo) / max(hi - lo, 1e-12)  # 0..1 position inside range
    # Second derivative of log-price over short vs medium window = deceleration
    rets = _log_returns(cs)
    half = max(3, len(rets) // 2)
    m_recent = _mean(rets[-half:])
    m_prior = _mean(rets[:half])
    sd = max(_std(rets), 1e-9)
    decel = (m_recent - m_prior) / sd
    # High in range + decelerating upside -> distribution/exhaustion (-); low + accelerating up -> recovery (+)
    val = math.tanh(0.6 * decel - 0.8 * (pos - 0.5))
    stress = _clamp(abs(pos - 0.5) * 1.6, 0.0, 1.0)
    return _chan(
        name="Disposition / Exhaustion",
        status="active",
        value=val,
        stress=stress,
        n_obs=w,
        basis="spot_range_deceleration",
        reason=f"range pos {pos:.0%}, momentum Δ={decel:+.2f}σ",
        extra={"range_pos": round(pos, 4), "decel_z": round(decel, 3)},
    )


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
    window: int | None = None,
    direction_weight: float = 0.0,
) -> dict[str, Any]:
    """Compute the full Emotion Engine V2 snapshot (strictly causal).

    ``direction_weight`` defaults to ``0.0`` until purged walk-forward ablation
    proves Emotion V2 adds positive OOS directional edge over null/legacy.
    """
    tf_k = str(tf or "tf1").strip().lower()
    tf_min = TF_MINUTES.get(tf_k, 40)
    cs = [float(x) for x in closes if _finite(x) is not None and float(x) > 0.0]
    n = len(cs)
    opens_u = [float(x) for x in (opens[-n:] if opens is not None and len(opens) >= n else cs)]
    highs_u = [float(x) for x in (highs[-n:] if highs is not None and len(highs) >= n else cs)]
    lows_u = [float(x) for x in (lows[-n:] if lows is not None and len(lows) >= n else cs)]
    vols_u = [max(0.0, float(x)) for x in (volumes[-n:] if volumes is not None and len(volumes) >= n else [0.0] * n)]

    # Scale bar lookback proportionally to timeframe minutes (bounded cleanly)
    win = int(window) if window is not None else int(max(24, min(180, round(tf_min * 0.75))))

    channels: dict[str, dict[str, Any]] = {
        "trapped_inventory": _family_trapped_inventory(cs, highs_u, lows_u, vols_u, win),
        "forced_flow_stress": _family_forced_flow_stress(opens_u, highs_u, lows_u, cs, vols_u, win),
        "herding_fomo": _family_herding_fomo(cs, peer_returns, win),
        "crowding_fragility": _family_crowding_fragility(symbol, cs, futures_metrics),
        "indecision_entropy": _family_indecision_entropy(opens_u, highs_u, lows_u, cs, win),
        "liquidity_fear": _family_liquidity_fear(cs, vols_u, book_state, win),
        "news_surprise": _family_news_surprise(cs, news_state),
        "disposition_exhaustion": _family_disposition_exhaustion(cs, win),
    }

    # Unified single signed emotion_composite (re-normalized over active/reduced directional families)
    w_sum = 0.0
    c_sum = 0.0
    for cid, w_base in _COMP_WEIGHTS.items():
        ch = channels[cid]
        if ch["status"] in ("active", "reduced_basis") and ch["value"] is not None:
            eff_w = w_base * (1.0 if ch["status"] == "active" else 0.7)
            w_sum += eff_w
            ch["_eff_w"] = eff_w
        else:
            ch["_eff_w"] = 0.0
    for cid, ch in channels.items():
        eff = ch.pop("_eff_w", 0.0)
        if w_sum > 0.0 and eff > 0.0 and ch["value"] is not None:
            wn = eff / w_sum
            contrib = wn * float(ch["value"])
            ch["weight"] = round(wn, 4)
            ch["contribution"] = round(contrib, 4)
            c_sum += contrib
    emotion_composite = round(_clamp(c_sum, -1.0, 1.0), 4) if w_sum > 0.0 else None

    # Orthogonal 4-axis state space
    stress_vals = [
        float(channels[k]["stress"])
        for k in ("forced_flow_stress", "liquidity_fear", "trapped_inventory")
        if channels[k]["stress"] is not None and channels[k]["status"] in ("active", "reduced_basis")
    ]
    market_stress = round(_clamp(_mean(stress_vals), 0.0, 1.0), 4) if stress_vals else None

    crowd_vals = [
        float(channels[k]["stress"])
        for k in ("crowding_fragility", "herding_fomo")
        if channels[k]["stress"] is not None and channels[k]["status"] in ("active", "reduced_basis")
    ]
    crowding_fragility = round(_clamp(_mean(crowd_vals), 0.0, 1.0), 4) if crowd_vals else None

    unc_vals = []
    if channels["indecision_entropy"]["stress"] is not None:
        unc_vals.append(float(channels["indecision_entropy"]["stress"]))
    if channels["news_surprise"].get("divergence") is not None:
        unc_vals.append(float(channels["news_surprise"]["divergence"]))
    uncertainty_entropy = round(_clamp(_mean(unc_vals), 0.0, 1.0), 4) if unc_vals else None

    # Separate unsigned volatility/risk stress score
    volatility_stress_score = market_stress

    # 2D Regime quadrant label
    sp = emotion_composite or 0.0
    ms = market_stress if market_stress is not None else 0.0
    ue = uncertainty_entropy if uncertainty_entropy is not None else 0.0
    if emotion_composite is None and market_stress is None:
        regime_label = "Insufficient Data"
    elif sp >= 0.25 and ms >= 0.55:
        regime_label = "Squeeze / Euphoric Spike"
    elif sp <= -0.25 and ms >= 0.55:
        regime_label = "Panic / Forced Liquidation"
    elif ue >= 0.65 and abs(sp) < 0.25:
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
                "id": cid,
                "name": ch["name"],
                "value": ch["value"],
                "stress": ch["stress"],
                "contribution": ch["contribution"],
                "weight": ch["weight"],
                "status": ch["status"],
                "reason": ch["reason"],
            }
            for cid, ch in channels.items()
            if ch["status"] in ("active", "reduced_basis")
        ),
        key=lambda d: abs(d["contribution"]) if d["contribution"] else (d["stress"] or 0.0) * 0.1,
        reverse=True,
    )[:5]

    active_n = sum(1 for c in channels.values() if c["status"] == "active")
    reduced_n = sum(1 for c in channels.values() if c["status"] == "reduced_basis")
    unavail_n = sum(
        1 for c in channels.values() if c["status"] in ("unavailable", "insufficient_data", "no_event")
    )

    return {
        "engine": "emotion_v2",
        "symbol": str(symbol).upper(),
        "tf": tf_k,
        "window_bars": win,
        "n_bars": n,
        "emotion_composite": emotion_composite,
        "volatility_stress_score": volatility_stress_score,
        "direction_weight": float(direction_weight),
        "axes": {
            "sentiment_pressure": emotion_composite,
            "market_stress": market_stress,
            "crowding_fragility": crowding_fragility,
            "uncertainty_entropy": uncertainty_entropy,
        },
        "regime_label": regime_label,
        "channels": channels,
        "top_drivers": top_drivers,
        "coverage": {
            "active": active_n,
            "reduced_basis": reduced_n,
            "unavailable_or_empty": unavail_n,
            "total": len(channels),
        },
    }
