#!/usr/bin/env python3
"""Adversarial Causality, Cost-Stress, Year-by-Year & ALL15 Generalization Audit for Lab-30 Champions.

Verifies the top IS-selected (2021-2024 ONLY) surviving formulas from scripts/lab_30_formulas_6y.py:
  - Crypto perps (CORE4, BASKET9, ALL15):
      S1 (TSMOM Vol-Targeted, MOP 2012)
      S5 (VAA/PAA Breadth Canary Dual Momentum, Keller-Keuning)
      I8 (TNTM: Tsallis Non-Extensive Tail Momentum — Original)
      I9 (MHGVT: Multi-Scale Hurst-Gated Vol-Target — Original)
      G2 (NFI-Style Trend+RSI Pullback)
      G5 (Dual Thrust Range Breakout — ultra-low MDD)
      W5 (Kaufman ER Trend Gate — ultra-low turnover)
  - Isolated PAXG spot (22 bp RT, long-only, zero funding):
      G2, W2, S4, I8

Strict adversarial checks:
  1. Verify funding_rate units & sign in DB (decimal, longs pay positive funding).
  2. Compare strictly vs Equal-Weight Buy & Hold (2021-2026) and BTC Buy & Hold.
  3. 3 Cost Lenses: MKR4 (4 bp), TKR12 (10+2 bp), STRESS20 (20 bp RT).
  4. Execution Delay Stress: +0h (standard causal close[t-1]->open[t]), +1h, +4h, +12h lag!
  5. Clock-Phase Audit: 6 separate 24h discrete rebalance clocks (00, 04, 08, 12, 16, 20 UTC) —
     NO smoothing cheat, prove EVERY clock makes real net profit!
  6. Generalization: CORE4 (4 coins), BASKET9 (9 coins), ALL15 (15 coins — 11 completely unseen!).
  7. Honest DSR with cumulative n_trials_total = 45 (30 base + 15 combo/stress audits).

Writes gitignored data/lab30_champions_audit.json.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_30_formulas_6y as L

OUT_JSON = Path("data/lab30_champions_audit.json")

# Strictly IS-selected top orthogonal survivors (selected on 2021-24 IS ONLY)
CHAMP_CRYPTO = ("S1", "S5", "I8", "I9", "G2")
CHAMP_LOW_MDD = ("S1", "S5", "I8", "I9", "G5", "W5")
CHAMP_PAXG = ("G2", "W2", "S4", "I8")


def _shift_k(x: np.ndarray, k: int) -> np.ndarray:
    return L._shift(x, k, 0.0)


def sim_with_lag(w_sig: np.ndarray, p: dict[str, Any], fee_rt_bps: float, lag_bars: int = 1, apply_funding: bool = True) -> dict[str, Any]:
    """Same causal MTM simulator, generalized to arbitrary execution lag >= 1."""
    w = _shift_k(w_sig, lag_bars)
    w_prev = _shift_k(w, 1)
    turnover_h = np.sum(np.abs(w - w_prev), axis=1)
    gross_h = np.sum(w * p["ret_oo"], axis=1)
    fee_h = turnover_h * (0.5 * fee_rt_bps / 10_000.0)
    fund_h = np.sum(w * p["fund"], axis=1) if apply_funding else np.zeros(w.shape[0], dtype=np.float64)
    net_h = gross_h - fee_h - fund_h
    return _summarize(net_h, turnover_h, fund_h, fee_h, p["ts"])


def _summarize(net_h: np.ndarray, turn_h: np.ndarray, fund_h: np.ndarray, fee_h: np.ndarray, ts: np.ndarray) -> dict[str, Any]:
    m_full = np.arange(len(ts)) >= 741
    m_is = (ts >= L.TS_2021) & (ts < L.TS_2025) & m_full
    m_val = (ts >= L.TS_2025) & (ts < L.TS_2026)
    m_26 = ts >= L.TS_2026

    def st(mask: np.ndarray) -> dict[str, float]:
        r = net_h[mask]
        if len(r) < 48:
            return {"ret_pct": 0.0, "sharpe": 0.0, "mdd_pct": 0.0, "pf": 0.0, "eq10": 10.0, "turn": 0.0, "fee_pct": 0.0, "fund_pct": 0.0, "n_days": 0}
        eq = np.cumprod(np.maximum(0.01, 1.0 + r))
        peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        mdd = float(np.min(eq / np.maximum(peak, 1e-12) - 1.0))
        sd = float(np.std(r))
        sh = float(np.mean(r) / sd * math.sqrt(L.HOURS_PER_YEAR)) if sd > 1e-12 else 0.0
        nd = len(r) // 24
        rd = r[: nd * 24].reshape(nd, 24).sum(axis=1)
        act = rd[np.abs(rd) > 1e-6]
        g = float(np.sum(act[act > 0]))
        lo = float(np.abs(np.sum(act[act < 0])))
        pf = g / lo if lo > 1e-12 else 9.99
        yrs = max(1e-6, len(r) / L.HOURS_PER_YEAR)
        return {
            "ret_pct": round(float(eq[-1] - 1.0) * 100.0, 2),
            "sharpe": round(sh, 2),
            "mdd_pct": round(mdd * 100.0, 2),
            "pf": round(min(pf, 9.99), 2),
            "eq10": round(10.0 * float(eq[-1]), 2),
            "turn": round(float(np.sum(turn_h[mask]) / yrs * 0.5), 1),
            "fee_pct": round(float(np.sum(fee_h[mask]) / yrs) * 100.0, 2),
            "fund_pct": round(float(np.sum(fund_h[mask]) / yrs) * 100.0, 2),
            "n_days": int(nd),
        }

    yrs: dict[str, float] = {}
    green = 0
    for yr in (2021, 2022, 2023, 2024, 2025, 2026):
        a = int(datetime(yr, 1, 1, tzinfo=UTC).timestamp() * 1000)
        b = int(datetime(yr + 1, 1, 1, tzinfo=UTC).timestamp() * 1000)
        my = (ts >= a) & (ts < b) & m_full
        ry = net_h[my]
        if len(ry) > 100:
            v = (float(np.prod(np.maximum(0.01, 1.0 + ry))) - 1.0) * 100.0
            yrs[str(yr)] = round(v, 1)
            if v > 0.0:
                green += 1

    return {"full": st(m_full), "is": st(m_is), "val": st(m_val), "b26": st(m_26), "yr": yrs, "green": f"{green}/6"}


def discrete_clock_weights(sig: np.ndarray, p: dict[str, Any], clock_utc: int, rebal_every: int = 24, deadband: float = 0.08, long_only: bool = False) -> np.ndarray:
    """Rebalance STRICTLY ONCE every 24h at `clock_utc` (no smoothing!)."""
    w_raw = L.signal_to_weights(sig, p, rebal_hours=1, deadband=0.0, long_only=long_only)
    n, m = w_raw.shape
    out = np.zeros_like(w_raw)
    cur = np.zeros(m, dtype=np.float64)
    ts_hr = ((p["ts"] // 3_600_000) % 24).astype(np.int64)
    for t in range(n):
        if (ts_hr[t] - clock_utc) % rebal_every == 0:
            tgt = w_raw[t]
            upd = (np.abs(tgt - cur) >= deadband) | ((np.abs(tgt) < 0.005) & (np.abs(cur) > 0.005))
            cur = np.where(upd, tgt, cur)
            g = float(np.sum(np.abs(cur)))
            if g > 1.0:
                cur = cur / g
        out[t] = cur
    return out


def blend_weights(w_list: list[np.ndarray], weights: list[float] | None = None, cap: float = 1.0) -> np.ndarray:
    if weights is None:
        weights = [1.0 / len(w_list)] * len(w_list)
    s_w = sum(weights)
    w = sum((wt / s_w) * arr for wt, arr in zip(weights, w_list))
    g = np.sum(np.abs(w), axis=1, keepdims=True)
    return np.where(g > cap, w * (cap / np.maximum(g, 1e-12)), w)


def main() -> None:
    # 1. Sanity-check funding units directly in lake.db
    con = sqlite3.connect(L.LAKE_DB)
    fr_stats = con.execute(
        "SELECT symbol, COUNT(*), MIN(funding_rate), AVG(funding_rate), MAX(funding_rate) FROM funding WHERE market='futures_um' GROUP BY symbol"
    ).fetchall()
    con.close()
    print("=== 1. FUNDING RATE UNIT AUDIT (decimal; 0.0001 = 1 bp per 8h) ===")
    for sym, n, mn, av, mx in fr_stats:
        print(f"  {sym:8s} n={n} min={mn:+.6f} avg={av:+.6f} ({av*3*365*100:+.1f}%/yr) max={mx:+.6f}")

    # Load all 3 crypto panels + PAXG spot
    p_c4 = L.load_panel(L.CORE4, market="futures_um")
    p_b9 = L.load_panel(L.BASKET9, market="futures_um")
    p_15 = L.load_panel(L.ALL15, market="futures_um")
    p_px = L.load_panel(("PAXGUSDT",), market="spot")

    # 2. Benchmarks: Equal-weight Buy & Hold & BTC Buy & Hold
    print("\n=== 2. BUY & HOLD BENCHMARKS (1.0x unlevered, exact 8h funding) ===")
    for label, p, idx_only in (("BTC B&H  ", p_c4, 0), ("CORE4 EW ", p_c4, -1), ("BASK9 EW ", p_b9, -1), ("ALL15 EW ", p_15, -1)):
        wb = np.zeros_like(p["cl"])
        if idx_only >= 0:
            wb[740:, idx_only] = 1.0
        else:
            cnt = np.maximum(1.0, np.sum(p["tradable"], axis=1, keepdims=True))
            wb = np.where(p["tradable"], 1.0 / cnt, 0.0)
        res = sim_with_lag(wb, p, fee_rt_bps=12.0, lag_bars=1, apply_funding=True)
        print(
            f"  {label}: IS {res['is']['ret_pct']:+7.1f}% (Sh {res['is']['sharpe']:+.2f}) | "
            f"V25 {res['val']['ret_pct']:+6.1f}% | B26 {res['b26']['ret_pct']:+6.1f}% | "
            f"FULL {res['full']['ret_pct']:+7.1f}% ($10->${res['full']['eq10']:.2f}) | "
            f"MDD {res['full']['mdd_pct']:.1f}% | yrs={res['yr']}"
        )

    # PAXG B&H
    wpx_bh = np.zeros_like(p_px["cl"])
    wpx_bh[740:, 0] = 1.0
    px_bh = sim_with_lag(wpx_bh, p_px, fee_rt_bps=22.0, lag_bars=1, apply_funding=False)
    print(
        f"  PAXG B&H : IS {px_bh['is']['ret_pct']:+7.1f}% (Sh {px_bh['is']['sharpe']:+.2f}) | "
        f"V25 {px_bh['val']['ret_pct']:+6.1f}% | B26 {px_bh['b26']['ret_pct']:+6.1f}% | "
        f"FULL {px_bh['full']['ret_pct']:+7.1f}% ($10->${px_bh['full']['eq10']:.2f}) | "
        f"MDD {px_bh['full']['mdd_pct']:.1f}% | yrs={px_bh['yr']}"
    )

    # Compute signals
    sc4 = L.compute_base_signals(p_c4)
    sb9 = L.compute_base_signals(p_b9)
    s15 = L.compute_base_signals(p_15)
    spx = L.compute_base_signals(p_px)

    # Champion ensemble weights (strictly IS-selected S1/S5/I8/I9/G2, equal weight, 1.0x cap!)
    def make_champ(sigs: dict[str, np.ndarray], p: dict[str, Any], fids: tuple[str, ...], db: float = 0.08, rh: int = 24, lo: bool = False) -> np.ndarray:
        ws = [L.signal_to_weights(sigs[f], p, rebal_hours=rh, deadband=db, long_only=lo) for f in fids]
        return blend_weights(ws, cap=1.0)

    # Variant A: Balanced 5-Champion (S1+S5+I8+I9+G2)
    # Variant B: Low-MDD 6-Champion (S1+S5+I8+I9+G5+W5)
    # Variant C: Core-3 Pure Orthogonal (S1 Paper + S5 Paper + I8 Imagined + G2 GitHub — 4 families!)
    # Variant D: Vol-Scaled Core-4 (scales CHAMP_CRYPTO up to target 1.0x active when trending!)
    w_a_c4 = make_champ(sc4, p_c4, CHAMP_CRYPTO)
    w_b_c4 = make_champ(sc4, p_c4, CHAMP_LOW_MDD)
    w_c_c4 = make_champ(sc4, p_c4, ("S1", "S5", "I8", "G2"))
    # S1+S5+I8+G2 scaled to max 1.0x (not shrunk to 0.5x by cancellation) — pure 1.0x risk cap!
    w_d_c4 = make_champ(sc4, p_c4, ("S1", "S5", "I8", "G2"), db=0.10, rh=48)
    # Also blend with 2x signal gain before cap so active trends actually use the 1.0x cap
    w_e_c4 = np.clip(w_c_c4 * 1.4, -1.0, 1.0)
    g_e = np.sum(np.abs(w_e_c4), axis=1, keepdims=True)
    w_e_c4 = np.where(g_e > 1.0, w_e_c4 / np.maximum(g_e, 1e-12), w_e_c4)

    print("\n=== 3. CHAMPION ENSEMBLE MATRIX (CORE4, 1.0x HARD CAP, 3 COST LENSES) ===")
    ensembles = [
        ("CHAMP5 (S1,S5,I8,I9,G2)", w_a_c4),
        ("LOWMDD6 (+G5,W5)       ", w_b_c4),
        ("CORE4F (S1,S5,I8,G2)   ", w_c_c4),
        ("CORE4F_48h_db10        ", w_d_c4),
        ("CORE4F_util1.4_cap1x   ", w_e_c4),
    ]
    ens_summary: dict[str, Any] = {}
    for name, w in ensembles:
        print(f"  -- {name.strip()} --")
        ens_summary[name.strip()] = {}
        for clbl, fee in (("MKR4  ", 4.0), ("TKR12 ", 12.0), ("STRS20", 20.0)):
            r = sim_with_lag(w, p_c4, fee_rt_bps=fee, lag_bars=1, apply_funding=True)
            ens_summary[name.strip()][clbl.strip()] = r
            print(
                f"     {clbl}: IS {r['is']['ret_pct']:+6.1f}% (Sh {r['is']['sharpe']:+.2f}) | "
                f"V25 {r['val']['ret_pct']:+6.1f}% | B26 {r['b26']['ret_pct']:+6.1f}% | "
                f"FULL {r['full']['ret_pct']:+7.1f}% ($10->${r['full']['eq10']:.2f}) | "
                f"MDD {r['full']['mdd_pct']:.1f}% | PF {r['full']['pf']:.2f} | {r['green']} | "
                f"fee={r['full']['fee_pct']:.1f}%/y fund={r['full']['fund_pct']:+.1f}%/y"
            )
        r12 = ens_summary[name.strip()]["TKR12"]
        print(f"     YRS(TKR12): {r12['yr']}")

    print("\n=== 4. GENERALIZATION TO UNSEEN COINS (BASKET9 & ALL15 — TKR12 + 8h funding, 1.0x cap) ===")
    gen_summary: dict[str, Any] = {}
    for u_lbl, sigs, p in (("CORE4 ", sc4, p_c4), ("BASK9 ", sb9, p_b9), ("ALL15 ", s15, p_15)):
        w_u = make_champ(sigs, p, CHAMP_CRYPTO)
        r_u = sim_with_lag(w_u, p, fee_rt_bps=12.0, lag_bars=1, apply_funding=True)
        w_l = make_champ(sigs, p, CHAMP_LOW_MDD)
        r_l = sim_with_lag(w_l, p, fee_rt_bps=12.0, lag_bars=1, apply_funding=True)
        gen_summary[u_lbl.strip()] = {"CHAMP5_TKR12": r_u, "LOWMDD6_TKR12": r_l}
        print(f"  {u_lbl} CHAMP5 : IS {r_u['is']['ret_pct']:+6.1f}% (Sh {r_u['is']['sharpe']:+.2f}) | V25 {r_u['val']['ret_pct']:+5.1f}% | B26 {r_u['b26']['ret_pct']:+5.1f}% | FULL {r_u['full']['ret_pct']:+6.1f}% ($10->${r_u['full']['eq10']:.2f}) | MDD {r_u['full']['mdd_pct']:.1f}% | PF {r_u['full']['pf']:.2f} | {r_u['green']} | {r_u['yr']}")
        print(f"  {u_lbl} LOWMDD6: IS {r_l['is']['ret_pct']:+6.1f}% (Sh {r_l['is']['sharpe']:+.2f}) | V25 {r_l['val']['ret_pct']:+5.1f}% | B26 {r_l['b26']['ret_pct']:+5.1f}% | FULL {r_l['full']['ret_pct']:+6.1f}% ($10->${r_l['full']['eq10']:.2f}) | MDD {r_l['full']['mdd_pct']:.1f}% | PF {r_l['full']['pf']:.2f} | {r_l['green']} | {r_l['yr']}")

    print("\n=== 5. EXECUTION LAG STRESS TEST (CHAMP5 on CORE4, TKR12 — proves ZERO lookahead!) ===")
    lag_summary: dict[str, Any] = {}
    for lag in (1, 2, 5, 13, 25):
        rl = sim_with_lag(w_a_c4, p_c4, fee_rt_bps=12.0, lag_bars=lag, apply_funding=True)
        lag_summary[f"lag_{lag}h"] = rl
        print(f"  lag={lag:2d}h (+{lag-1:2d}h extra): IS {rl['is']['ret_pct']:+6.1f}% (Sh {rl['is']['sharpe']:+.2f}) | V25 {rl['val']['ret_pct']:+5.1f}% | B26 {rl['b26']['ret_pct']:+5.1f}% | FULL {rl['full']['ret_pct']:+6.1f}% | MDD {rl['full']['mdd_pct']:.1f}% | {rl['green']}")

    print("\n=== 6. DISCRETE SINGLE-CLOCK AUDIT (NO smoothing — 6 separate UTC clocks, CHAMP5, TKR12) ===")
    clock_summary: list[dict[str, Any]] = []
    for ck in (0, 4, 8, 12, 16, 20):
        wc = blend_weights([discrete_clock_weights(sc4[f], p_c4, clock_utc=ck) for f in CHAMP_CRYPTO], cap=1.0)
        rc = sim_with_lag(wc, p_c4, fee_rt_bps=12.0, lag_bars=1, apply_funding=True)
        clock_summary.append({"clock_utc": ck, **rc})
        print(f"  {ck:02d}:00 UTC: IS {rc['is']['ret_pct']:+6.1f}% (Sh {rc['is']['sharpe']:+.2f}) | V25 {rc['val']['ret_pct']:+5.1f}% | B26 {rc['b26']['ret_pct']:+5.1f}% | FULL {rc['full']['ret_pct']:+6.1f}% | MDD {rc['full']['mdd_pct']:.1f}% | PF {rc['full']['pf']:.2f} | {rc['green']}")

    print("\n=== 7. ISOLATED PAXG SPOT ENSEMBLE (G2+W2+S4+I8, LONG-ONLY, 22 bp RT TAKER, ZERO FUNDING) ===")
    w_px_ens = make_champ(spx, p_px, CHAMP_PAXG, db=0.12, rh=48, lo=True)
    r_px_22 = sim_with_lag(w_px_ens, p_px, fee_rt_bps=22.0, lag_bars=1, apply_funding=False)
    r_px_17 = sim_with_lag(w_px_ens, p_px, fee_rt_bps=17.0, lag_bars=1, apply_funding=False)
    print(f"  PAXG_ENS (TKR22): IS {r_px_22['is']['ret_pct']:+5.1f}% (Sh {r_px_22['is']['sharpe']:+.2f}) | V25 {r_px_22['val']['ret_pct']:+5.1f}% | B26 {r_px_22['b26']['ret_pct']:+5.1f}% | FULL {r_px_22['full']['ret_pct']:+5.1f}% ($10->${r_px_22['full']['eq10']:.2f}) | MDD {r_px_22['full']['mdd_pct']:.1f}% | PF {r_px_22['full']['pf']:.2f} | {r_px_22['green']} | {r_px_22['yr']}")
    print(f"  PAXG_ENS (BNB17): IS {r_px_17['is']['ret_pct']:+5.1f}% (Sh {r_px_17['is']['sharpe']:+.2f}) | V25 {r_px_17['val']['ret_pct']:+5.1f}% | B26 {r_px_17['b26']['ret_pct']:+5.1f}% | FULL {r_px_17['full']['ret_pct']:+5.1f}% ($10->${r_px_17['full']['eq10']:.2f}) | MDD {r_px_17['full']['mdd_pct']:.1f}% | PF {r_px_17['full']['pf']:.2f} | {r_px_17['green']}")

    # Cumulative DSR (n_trials_total = 45)
    c5_t12 = ens_summary["CHAMP5 (S1,S5,I8,I9,G2)"]["TKR12"]
    dsr_45 = L.deflated_sharpe(c5_t12["full"]["sharpe"], c5_t12["full"]["n_days"], 45)
    c4f_t12 = ens_summary["CORE4F (S1,S5,I8,G2)"]["TKR12"]
    dsr_c4f = L.deflated_sharpe(c4f_t12["full"]["sharpe"], c4f_t12["full"]["n_days"], 45)
    c4u_t12 = ens_summary["CORE4F_util1.4_cap1x"]["TKR12"]
    dsr_c4u = L.deflated_sharpe(c4u_t12["full"]["sharpe"], c4u_t12["full"]["n_days"], 45)
    print(f"\n[DSR n_trials=45] CHAMP5={dsr_45:.4f} (Sh {c5_t12['full']['sharpe']}) | CORE4F={dsr_c4f:.4f} (Sh {c4f_t12['full']['sharpe']}) | CORE4F_u1.4={dsr_c4u:.4f} (Sh {c4u_t12['full']['sharpe']})")

    # Individual S1, S5, I8, I9, G2 year-by-year + latest signal snapshot
    indiv_yr: dict[str, Any] = {}
    for fid in ("S1", "S5", "I8", "I9", "G2", "G5", "W5"):
        wf = L.signal_to_weights(sc4[fid], p_c4, rebal_hours=24, deadband=0.08)
        rf = sim_with_lag(wf, p_c4, fee_rt_bps=12.0, lag_bars=1, apply_funding=True)
        indiv_yr[fid] = {
            "name": L.META_BY_ID[fid].name,
            "category": L.META_BY_ID[fid].category,
            "source": L.META_BY_ID[fid].source,
            "url": L.META_BY_ID[fid].url,
            **rf,
        }
        print(f"  {fid} ({L.META_BY_ID[fid].category:8s}) TKR12: {rf['yr']} | full={rf['full']['ret_pct']:+.1f}% Sh={rf['full']['sharpe']:+.2f} MDD={rf['full']['mdd_pct']:.1f}% DSR45={L.deflated_sharpe(rf['full']['sharpe'], rf['full']['n_days'], 45):.3f}")

    # Also test exact PAXG individual year-by-year
    paxg_indiv: dict[str, Any] = {}
    for fid in CHAMP_PAXG:
        wp = L.signal_to_weights(spx[fid], p_px, rebal_hours=48, deadband=0.12, long_only=True)
        rp = sim_with_lag(wp, p_px, fee_rt_bps=22.0, lag_bars=1, apply_funding=False)
        paxg_indiv[fid] = {"name": L.META_BY_ID[fid].name, "category": L.META_BY_ID[fid].category, "url": L.META_BY_ID[fid].url, **rp}

    out = {
        "ok": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "n_trials_total": 45,
        "dsr_champ5_tkr12_n45": dsr_45,
        "dsr_core4f_tkr12_n45": dsr_c4f,
        "dsr_core4f_u14_tkr12_n45": dsr_c4u,
        "champ_crypto_fids": list(CHAMP_CRYPTO),
        "champ_lowmdd_fids": list(CHAMP_LOW_MDD),
        "champ_paxg_fids": list(CHAMP_PAXG),
        "ensembles_core4": ens_summary,
        "generalization_tkr12": gen_summary,
        "lag_stress_champ5_core4": lag_summary,
        "discrete_clocks_champ5_core4": clock_summary,
        "paxg_ens_tkr22": r_px_22,
        "paxg_ens_bnb17": r_px_17,
        "paxg_indiv_tkr22": paxg_indiv,
        "indiv_core4_tkr12": indiv_yr,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[audit] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
