"""Section 8 — Hedge Fund & Dark Pool formulas + per-timeframe institutional suite.

Preserves original HF1/HF2/HF3/combined_signal contracts (used by engine/tests),
AND adds 15 timeframe-specific institutional formulas (3 distinct formulas per TF:
tf1=720m(12h), tf2=60m, tf3=130m, tf4=247m, tf5=360m) for the dedicated HEDGE tab.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .models import FormulaContext

EPS = 1e-12


def institutional_flow(ctx: FormulaContext) -> dict:
    """HF1 IFR — Institutional Flow Reconstruction in [-1, +1]."""
    n = min(len(ctx.P), len(ctx.V))
    out = {"value": 0.0, "buy": 0.0, "sell": 0.0, "total": 0.0, "events": 0}
    if n < 10:
        return out
    P, V = ctx.P[-n:], ctx.V[-n:]
    O, H, L = ctx.candles()
    O, H, L = O[-n:], H[-n:], L[-n:]
    vols = [v for v in V[:-1]]
    avg_v = sum(vols) / len(vols) if vols else 0.0
    moves = [abs(P[i] - P[i - 1]) for i in range(1, len(P))]
    avg_move = sum(moves) / len(moves) if moves else 0.0
    if avg_v <= 0:
        return out

    buy = sell = 0.0
    events = 0
    for i in range(1, len(P)):
        if V[i] <= 3.0 * avg_v or abs(P[i] - P[i - 1]) >= 1.0 * avg_move:
            continue
        rng = H[i] - L[i]
        if rng <= EPS:
            continue
        v_inst = V[i] * (1.0 - abs(P[i] - O[i]) / (rng + EPS))
        upper = P[i] >= L[i] + 0.7 * rng
        lower = P[i] <= L[i] + 0.3 * rng
        age = (len(P) - 1 - i)
        w = math.exp(-0.05 * age)
        if P[i] > O[i] and upper:
            buy += v_inst * w
            events += 1
        elif P[i] < O[i] and lower:
            sell += v_inst * w
            events += 1
    total = buy + sell
    out.update({
        "value": math.tanh((buy - sell) / (total + EPS)),
        "buy": buy, "sell": sell, "total": total, "events": events,
    })
    return out


def dark_pool_flow(ctx: FormulaContext) -> dict:
    """HF2 DPAD — strictly causal Dark Pool Accumulation/Distribution in [-1, +1]."""
    n = min(len(ctx.P), len(ctx.V))
    out = {"value": 0.0, "accumulation": 0.0, "distribution": 0.0, "prints": 0}
    if n < 12:
        return out
    P, V = ctx.P[-n:], ctx.V[-n:]
    vols = V[:-1]
    avg_v = sum(vols) / len(vols) if vols else 0.0
    rets = [(P[i] - P[i - 1]) / P[i - 1] for i in range(1, len(P)) if abs(P[i - 1]) > EPS]
    if len(rets) < 6:
        return out
    mu = sum(rets) / len(rets)
    sigma = math.sqrt(sum((r - mu) ** 2 for r in rets) / len(rets))
    if avg_v <= 0 or sigma <= EPS:
        return out

    acc_vols: list[float] = []
    dist_vols: list[float] = []
    for i in range(3, len(P) - 1):
        r = (P[i] - P[i - 1]) / P[i - 1] if abs(P[i - 1]) > EPS else 0.0
        if not (V[i] > 5.0 * avg_v and abs(r) < 0.3 * sigma):
            continue
        prior = (P[i] - P[i - 3]) / P[i - 3] if abs(P[i - 3]) > EPS else 0.0
        if prior < 0:
            acc_vols.append(V[i])
        elif prior > 0:
            dist_vols.append(V[i])

    a_dark = (len(acc_vols) * (sum(acc_vols) / len(acc_vols)) if acc_vols else 0.0)
    d_dark = (len(dist_vols) * (sum(dist_vols) / len(dist_vols)) if dist_vols else 0.0)
    out.update({
        "value": math.tanh((a_dark - d_dark) / (a_dark + d_dark + EPS)),
        "accumulation": a_dark, "distribution": d_dark,
        "prints": len(acc_vols) + len(dist_vols),
    })
    return out


def smart_money_divergence(ifr: float, h_signal_avg: float) -> float:
    """HF3 SMDI = tanh((IFR - retail_flow) / 2)."""
    retail_flow = -h_signal_avg
    return math.tanh((ifr - retail_flow) / 2.0)


def combined_signal(ifr: float, dpad: float, smdi: float) -> float:
    """Single CCI component (id 101) = mean of the three bounded signals."""
    return max(-1.0, min(1.0, (ifr + dpad + smdi) / 3.0))


# ── PER-TIMEFRAME INSTITUTIONAL SUITE (15 formulas: 3 per TF) ───────────
def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    return math.sqrt(v) if v > 0 else 0.0


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _rec(fid: str, tf: str, name: str, val: float | None, horizon: str, desc: str, status: str = "active") -> dict[str, Any]:
    return {
        "id": fid,
        "tf": tf,
        "horizon": horizon,
        "name": name,
        "value": round(_clamp(val), 4) if (val is not None and math.isfinite(val)) else None,
        "status": status if val is not None else ("unavailable" if status == "active" else status),
        "bias": ("BULL" if (val or 0) > 0.1 else ("BEAR" if (val or 0) < -0.1 else "NEUTRAL")) if val is not None else "N/A",
        "desc": desc,
    }


def compute_hedgefund_suite(
    *,
    symbol: str,
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    taker_buy_vols: Sequence[float] | None = None,
    futures_metrics: Mapping[str, Any] | None = None,
    book_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute 15 distinct TF-specialized institutional formulas (3 per TF).

    6-year audit (2021-2026) replaced losing HF-T2A (IFR -0.1081), HF-T2B
    (DPAD -0.1981), HF-T2C (Iceberg -0.0370), and HF-T3C (Funding fade -0.0436)
    with Turtle Donchian trend, Vol-Adjusted TSMOM, real taker-delta flow,
    and Funding crowding trend guard.
    """
    sym = str(symbol or "BTC").upper()
    n = min(len(closes), len(highs), len(lows), len(opens), len(volumes))
    if n < 30:
        return {"ok": True, "symbol": sym, "n_bars": n, "status": "insufficient_data", "timeframes": {}, "formulas": []}
    O, H, L, C, V = list(opens[-n:]), list(highs[-n:]), list(lows[-n:]), list(closes[-n:]), list(volumes[-n:])
    has_tb = bool(taker_buy_vols is not None and len(taker_buy_vols) >= n)
    TB = [max(0.0, min(V[i], float(taker_buy_vols[-n + i]))) for i in range(n)] if has_tb else None
    rets = [math.log(C[i] / C[i - 1]) for i in range(1, n) if C[i - 1] > 0 and C[i] > 0]
    sd = max(_std(rets[-60:]), 1e-9)
    avg_v = max(_mean(V[-60:]), 1e-9)
    is_spot = sym in ("PAXG", "PAXGUSDT")
    f_rate = None if (is_spot or not futures_metrics) else futures_metrics.get("funding_rate")
    ls_val = None if (is_spot or not futures_metrics) else futures_metrics.get("long_short")
    dbi = (book_state or {}).get("dbi") if (book_state and book_state.get("book")) else None
    lam = (book_state or {}).get("lambda") if (book_state and book_state.get("book")) else None

    def _window_stats(w: int):
        ww = min(w, n)
        c_w, o_w, h_w, l_w, v_w = C[-ww:], O[-ww:], H[-ww:], L[-ww:], V[-ww:]
        vs = sum(v_w)
        vwap = sum(c * v for c, v in zip(c_w, v_w)) / vs if vs > 0 else _mean(c_w)
        atr = max(_mean([max(h - l, 1e-12) for h, l in zip(h_w, l_w)]), 1e-12)
        if has_tb and TB is not None:
            tb_w = TB[-ww:]
            buy_v = sum(tb_w)
            sel_v = max(0.0, sum(v_w) - buy_v)
        else:
            buy_v = sum(v for r, v in zip([c_w[i] - o_w[i] for i in range(ww)], v_w) if r > 0)
            sel_v = sum(v for r, v in zip([c_w[i] - o_w[i] for i in range(ww)], v_w) if r < 0)
        imbal = (buy_v - sel_v) / max(buy_v + sel_v, 1e-9)
        drift = math.log(max(c_w[-1], 1e-12) / max(c_w[0], 1e-12)) / max(sd * math.sqrt(ww), 1e-9)
        return vwap, atr, imbal, drift, c_w, o_w, h_w, l_w, v_w

    # TF1 (12h) — Microstructure / Execution Sweeps (HF-T1B 6y winner: +0.0193 IS / +0.0107 OOS)
    vw1, atr1, imb1, dr1, c1, o1, h1, l1, v1 = _window_stats(40)
    kyle_num = sum(abs(math.log(max(c1[i], 1e-12) / max(c1[i - 1], 1e-12))) for i in range(1, len(c1)))
    kyle_den = max(sum(v1[i] * c1[i] for i in range(1, len(c1))), 1.0)
    kyle_dir = math.tanh(dr1 * 0.7) * min(1.0, (kyle_num / kyle_den) * 1e7)
    sweep_up = sum(1 for i in range(len(c1)) if v1[i] > 2.2 * avg_v and c1[i] > o1[i])
    sweep_dn = sum(1 for i in range(len(c1)) if v1[i] > 2.2 * avg_v and c1[i] < o1[i])
    sweep_score = math.tanh((sweep_up - sweep_dn) / 2.5)
    tf1_f = [
        _rec("HF-T1A", "tf1", "Kyle-λ Micro Impact Drift", kyle_dir, "12h", "price impact per dollar volume × short drift"),
        _rec("HF-T1B", "tf1", "Aggressive Sweep Imbalance", sweep_score, "12h", f"up={sweep_up} vs dn={sweep_dn} high-vol bars (>2.2×)"),
        _rec("HF-T1C", "tf1", "L2 Cancel Elasticity Λ", math.tanh(float(lam) / 2.0) if lam is not None else None, "12h",
             "live orderbook pull asymmetry" if lam is not None else "needs live L2 @depth20 stream",
             "active" if lam is not None else "unavailable"),
    ]

    # TF2 (60m) — 6y-Upgraded Trend & True Taker-Delta Flow (replaced losing IFR/DPAD/Iceberg)
    _, _, imb2, dr2, c2, _, h2, l2, v2 = _window_stats(min(168, n))
    hh2, ll2 = max(h2), min(l2)
    donch_pos = 2.0 * ((c2[-1] - ll2) / max(hh2 - ll2, 1e-12)) - 1.0
    lb_t = min(336, n - 1)
    tsmom_r = math.log(max(C[-1], 1e-12) / max(C[-lb_t - 1], 1e-12)) if lb_t >= 1 else 0.0
    tsmom_vol = math.tanh(tsmom_r / max(sd * math.sqrt(lb_t), 1e-6))
    # True taker-delta z-flow (uses real taker_buy_base when supplied)
    d_flow_series = [(2.0 * TB[i] - V[i]) for i in range(max(0, n - 60), n)] if (has_tb and TB is not None) else [
        ((1.0 if C[i] >= O[i] else -1.0) * V[i]) for i in range(max(0, n - 60), n)
    ]
    d_sd = max(_std(d_flow_series), 1e-9)
    d_z = math.tanh((_mean(d_flow_series[-6:]) - _mean(d_flow_series[:-6] or d_flow_series)) / d_sd)
    tf2_f = [
        _rec("HF-T2A", "tf2", "Turtle Donchian Trend Pos", donch_pos, "60m", f"channel pos={donch_pos:+.2f} (replaced IFR -0.1081)"),
        _rec("HF-T2B", "tf2", "Vol-Adjusted TSMOM Trend", tsmom_vol, "60m", f"{lb_t}b vol-scaled drift={tsmom_vol:+.2f} (replaced DPAD -0.1981)"),
        _rec("HF-T2C", "tf2", "Taker-Delta Z-Flow", d_z, "60m",
             f"{'real taker_buy' if has_tb else 'bar-signed'} z-flow={d_z:+.2f} (replaced Iceberg -0.0370)"),
    ]

    # TF3 (130m) — Multi-Hour Absorption & Funding Trend Guard
    vw3, atr3, imb3, dr3, c3, _, _, _, _ = _window_stats(130)
    vwap_z3 = math.tanh(((c3[-1] - vw3) / atr3) / 3.0)
    # 6y audit proved raw funding fade (HF-T3C -0.0436) loses in trends; guard ONLY extremes (>35% APR)
    if f_rate is not None:
        apr_est = float(f_rate) * 3.0 * 365.0 * 100.0
        if abs(apr_est) > 35.0:
            f_guard3 = -math.tanh((apr_est - math.copysign(35.0, apr_est)) / 40.0)
        else:
            f_guard3 = math.tanh(dr3 * 0.25) * 0.5  # uncrowded trend-aligned neutral/mild
    else:
        f_guard3 = None
    tf3_f = [
        _rec("HF-T3A", "tf3", "TWAP / VWAP Anchor Z", vwap_z3, "130m", f"close {(c3[-1]-vw3)/atr3:+.2f} ATR vs 130m VWAP"),
        _rec("HF-T3B", "tf3", "Multi-Hour Taker Imbalance", math.tanh(imb3 * 2.2), "130m",
             f"{'real taker' if has_tb else 'BVC'} vol imbalance {imb3:+.2f}"),
        _rec("HF-T3C", "tf3", "Funding Crowding Guard", f_guard3, "130m",
             f"funding={float(f_rate)*1e4:+.2f} bps (extreme-only guard)" if f_rate is not None else ("spot-only asset" if is_spot else "funding unavailable"),
             "active" if f_guard3 is not None else "unavailable"),
    ]

    # TF4 (247m) — Session Inventory & Positioning
    vw4, atr4, imb4, dr4, c4, _, h4, l4, _ = _window_stats(247)
    pos4 = (c4[-1] - min(l4)) / max(max(h4) - min(l4), 1e-12)
    ls_base4 = None if (is_spot or not futures_metrics) else futures_metrics.get("ls_baseline")
    ls_ref4 = float(ls_base4) if (ls_base4 is not None and float(ls_base4) > 0) else 1.0
    ls_fade4 = (-math.tanh(math.log(float(ls_val) / ls_ref4) / 0.35)) if (ls_val is not None and float(ls_val) > 0) else None
    tf4_f = [
        _rec("HF-T4A", "tf4", "Session Inventory Rebalance", math.tanh((0.5 - pos4) * 2.4), "247m", f"session range pos={pos4:.0%} (mean-reversion)"),
        _rec("HF-T4B", "tf4", "Session VWAP Drift", math.tanh(dr4 * 0.45), "247m", f"standardized drift={dr4:+.2f}σ"),
        _rec("HF-T4C", "tf4", "Retail L/S Crowd Fade", ls_fade4, "247m",
             f"L/S={float(ls_val):.2f}" if ls_val is not None else ("spot-only asset" if is_spot else "L/S unavailable"),
             "active" if ls_fade4 is not None else "unavailable"),
    ]

    # TF5 (360m) — Macro Trend & Regime Rotation (HF-T5B 6y winner: +0.0155 IS / +0.0294 OOS)
    vw5, atr5, imb5, dr5, c5, _, _, _, _ = _window_stats(360)
    net5 = abs(c5[-1] - c5[0])
    path5 = max(sum(abs(c5[i] - c5[i - 1]) for i in range(1, len(c5))), 1e-12)
    ker5 = net5 / path5
    trend_dir5 = math.tanh(dr5 * 0.5) * (0.4 + 0.6 * ker5)
    tf5_f = [
        _rec("HF-T5A", "tf5", "Macro Trend-Quality Carry", trend_dir5, "360m", f"drift={dr5:+.2f}σ × KER={ker5:.2f}"),
        _rec("HF-T5B", "tf5", "6h Flow Persistence", math.tanh(imb5 * 2.5), "360m",
             f"6h {'real taker' if has_tb else 'volume'} balance {imb5:+.2f}"),
        _rec("HF-T5C", "tf5", "Book Depth Macro Tilt", math.tanh(float(dbi) * 2.0) if dbi is not None else None, "360m",
             f"DBI20={float(dbi):+.3f}" if dbi is not None else "needs live L2 book",
             "active" if dbi is not None else "unavailable"),
    ]

    by_tf = {}
    for tk, lst in (("tf1", tf1_f), ("tf2", tf2_f), ("tf3", tf3_f), ("tf4", tf4_f), ("tf5", tf5_f)):
        vals = [x["value"] for x in lst if x["value"] is not None]
        comp = round(_mean(vals), 4) if vals else None
        by_tf[tk] = {"composite": comp, "formulas": lst, "active_n": len(vals), "total_n": len(lst)}

    all_f = tf1_f + tf2_f + tf3_f + tf4_f + tf5_f
    return {
        "ok": True,
        "symbol": sym,
        "n_bars": n,
        "status": "active",
        "formula_count": len(all_f),
        "timeframes": by_tf,
        "formulas": all_f,
    }
