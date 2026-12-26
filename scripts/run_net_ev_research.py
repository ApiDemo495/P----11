#!/usr/bin/env python3
"""Honest OOS Net-EV Research Sweep across 5 orthogonal alpha families.

Writes outputs strictly to gitignored ``backtest/out/hydrated/net_ev_research.{json,md}``.
Zero fake data, zero lookahead (t close decision -> t+1 open fill), sequential
single-position book, symmetric pessimistic SL-first dual-barrier, 5 purged
folds + embargo, Deflated Sharpe Ratio (DSR) over total N_trials, bootstrap
t-stat, and conservative maker-fill simulation.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app import data_lake as dl  # noqa: E402

OUT_DIR = REPO / "backtest" / "out" / "hydrated"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ("BTC", "ETH", "BNB", "SOL", "PAXG")
CRYPTO_ASSETS = ("BTC", "ETH", "BNB", "SOL")
TAKER_RT_BPS = {"BTC": 12.0, "ETH": 12.0, "BNB": 14.0, "SOL": 14.0, "PAXG": 20.0}
MAKER_RT_BPS = 4.0
MIXED_RT_BPS = 8.0


def load_1h_bars(conn: sqlite3.Connection, asset: str) -> dict[str, np.ndarray]:
    pair = dl.canonical_symbol(asset)
    rows = conn.execute(
        "SELECT open_time_ms, open, high, low, close, volume FROM bars"
        " WHERE symbol=? AND market='spot' AND interval='1h'"
        " ORDER BY open_time_ms ASC",
        (pair,),
    ).fetchall()
    if not rows:
        return {}
    arr = np.asarray(rows, dtype=float)
    return {
        "t": arr[:, 0] / 1000.0,
        "o": arr[:, 1],
        "h": arr[:, 2],
        "l": arr[:, 3],
        "c": arr[:, 4],
        "v": arr[:, 5],
    }


def load_funding(conn: sqlite3.Connection, asset: str) -> np.ndarray:
    pair = dl.canonical_symbol(asset)
    rows = conn.execute(
        "SELECT open_time_ms, funding_rate FROM funding"
        " WHERE symbol=? AND ABS(funding_rate) < 0.5 ORDER BY open_time_ms ASC",
        (pair,),
    ).fetchall()
    if not rows:
        return np.empty((0, 2), dtype=float)
    return np.asarray(rows, dtype=float)


def ker_series(c: np.ndarray, w: int = 24) -> np.ndarray:
    out = np.zeros_like(c)
    if len(c) <= w:
        return out
    diff = np.abs(np.diff(c))
    csum = np.concatenate(([0.0], np.cumsum(diff)))
    path = csum[w:] - csum[:-w]
    net = np.abs(c[w:] - c[:-w])
    out[w:] = np.where(path > 1e-12, net / path, 0.0)
    return out


def atr_series(h: np.ndarray, l: np.ndarray, c: np.ndarray, w: int = 24) -> np.ndarray:
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    out = np.zeros_like(c)
    if len(tr) < w:
        return out
    csum = np.concatenate(([0.0], np.cumsum(tr)))
    out[w - 1:] = (csum[w:] - csum[:-w]) / float(w)
    return np.where(out > 0, out, c * 0.005)


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def deflated_sharpe(rets_bps: np.ndarray, n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (0..1)."""
    n = rets_bps.size
    if n < 10:
        return 0.0
    sd = float(np.std(rets_bps, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(np.mean(rets_bps)) / sd
    skew = float(np.mean(((rets_bps - np.mean(rets_bps)) / sd) ** 3))
    kurt = float(np.mean(((rets_bps - np.mean(rets_bps)) / sd) ** 4))
    # Expected max SR under null across n_trials
    nt = max(2, int(n_trials))
    emc = 0.5772156649
    # Inverse normal approximation for (1 - 1/nt)
    def _inv_norm(p: float) -> float:
        p = min(max(p, 1e-9), 1.0 - 1e-9)
        lo, hi = -6.0, 6.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if norm_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    sr_var = 1.0 / max(1.0, n - 1.0)
    sr0 = math.sqrt(sr_var) * ((1.0 - emc) * _inv_norm(1.0 - 1.0 / nt) + emc * _inv_norm(1.0 - 1.0 / (nt * math.e)))
    denom = math.sqrt(max(1e-9, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr))
    z = (sr - sr0) * math.sqrt(max(1.0, n - 1.0)) / denom
    return round(float(norm_cdf(z)), 4)


def bootstrap_t(rets_bps: np.ndarray, n_boot: int = 400, seed: int = 42) -> tuple[float, float, float]:
    n = rets_bps.size
    if n < 5:
        return 0.0, 0.0, 0.0
    sd = float(np.std(rets_bps, ddof=1))
    t_stat = (float(np.mean(rets_bps)) / (sd / math.sqrt(n))) if sd > 1e-12 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = rets_bps[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return round(t_stat, 3), round(float(lo), 2), round(float(hi), 2)


def summarize_trades(gross_bps: list[float], rt_bps: float, fold_ids: list[int],
                     n_trials: int, meta: dict) -> dict:
    g = np.asarray(gross_bps, dtype=float)
    n = g.size
    if n == 0:
        return {**meta, "n": 0, "status": "no_trades"}
    net = g - float(rt_bps)
    wins = net[net > 0]
    losses = net[net <= 0]
    wr = float(wins.size / n)
    avg_w = float(np.mean(wins)) if wins.size else 0.0
    avg_l = float(np.mean(np.abs(losses))) if losses.size else 0.0
    payoff = (avg_w / avg_l) if avg_l > 1e-12 else 0.0
    pf = (float(np.sum(wins)) / max(1e-9, float(np.sum(np.abs(losses))))) if losses.size else 9.99
    eq = np.cumsum(net)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd_bp = float(np.max(peak - eq)) if n else 0.0
    streak = cur = 0
    for x in net:
        if x <= 0:
            cur += 1
            streak = max(streak, cur)
        else:
            cur = 0
    t_stat, ci_lo, ci_hi = bootstrap_t(net)
    dsr = deflated_sharpe(net, n_trials)
    fids = np.asarray(fold_ids, dtype=int)
    folds_pos = 0
    folds_tot = 0
    for f in range(5):
        mf = fids == f
        if np.any(mf):
            folds_tot += 1
            if float(np.mean(net[mf])) > 0:
                folds_pos += 1
    return {
        **meta,
        "rt_bps": float(rt_bps),
        "n": int(n),
        "underpowered": bool(n < 100),
        "gross_bp": round(float(np.mean(g)), 2),
        "net_bp": round(float(np.mean(net)), 2),
        "wr_pct": round(wr * 100.0, 2),
        "payoff": round(payoff, 3),
        "pf": round(min(pf, 9.99), 3),
        "max_dd_bp": round(max_dd_bp, 1),
        "max_streak": int(streak),
        "boot_t": t_stat,
        "ci95_bp": [ci_lo, ci_hi],
        "folds_pos": f"{folds_pos}/{folds_tot}",
        "folds_pos_n": folds_pos,
        "folds_tot_n": folds_tot,
        "dsr": dsr,
    }


def sim_sequential_barrier(bars: dict[str, np.ndarray], signal_dir: np.ndarray,
                           horizon: int, rr: float, atr: np.ndarray,
                           maker_fill: bool = False) -> tuple[list[float], list[int]]:
    o, h, l, c = bars["o"], bars["h"], bars["l"], bars["c"]
    n = len(c)
    gross_bps: list[float] = []
    fold_ids: list[int] = []
    i = 50
    end_lim = n - horizon - 2
    while i < end_lim:
        d = int(signal_dir[i])
        if d == 0:
            i += 1
            continue
        if maker_fill:
            # Conservative limit fill: post at signal close; require bar i+1 to trade 2bp strictly through
            lim_px = c[i]
            if d > 0 and l[i + 1] > lim_px * (1.0 - 0.0002):
                i += 1
                continue
            if d < 0 and h[i + 1] < lim_px * (1.0 + 0.0002):
                i += 1
                continue
            entry = lim_px
            start_k = i + 2
        else:
            entry = o[i + 1]
            start_k = i + 1
        if entry <= 0:
            i += 1
            continue
        stop_dist = max(atr[i] * 1.2, entry * 0.003)
        tp_dist = stop_dist * rr
        sl = entry - d * stop_dist
        tp = entry + d * tp_dist
        exit_px = c[min(n - 1, i + horizon)]
        exit_k = min(n - 1, i + horizon)
        for k in range(start_k, min(n, i + horizon + 1)):
            hit_sl = (l[k] <= sl) if d > 0 else (h[k] >= sl)
            hit_tp = (h[k] >= tp) if d > 0 else (l[k] <= tp)
            # Symmetric pessimistic SL-first on dual touch
            if hit_sl:
                exit_px = sl
                exit_k = k
                break
            if hit_tp:
                exit_px = tp
                exit_k = k
                break
        ret_bp = d * (exit_px - entry) / entry * 1e4
        gross_bps.append(float(ret_bp))
        fold_ids.append(min(4, int(5 * i / max(1, n))))
        # Embargo: advance past exit bar + 1
        i = max(i + 1, exit_k + 1)
    return gross_bps, fold_ids


def run_all() -> dict:
    t0 = time.time()
    conn = dl.connect(dl.db_path())
    bars_map = {a: load_1h_bars(conn, a) for a in ASSETS}
    fund_map = {a: load_funding(conn, a) for a in CRYPTO_ASSETS}

    data_depth = {}
    for a in ASSETS:
        b = bars_map[a]
        if b:
            span_d = (b["t"][-1] - b["t"][0]) / 86400.0
            data_depth[a] = {"bars_1h": int(len(b["c"])), "span_days": round(span_d, 1),
                             "funding_rows": int(len(fund_map.get(a, [])))}

    raw_experiments: list[tuple[str, list[float], list[int], float, dict]] = []

    # ── Family A: Extended Horizon × KER Regime Gate × R:R (taker + maker sim) ──
    for a in ASSETS:
        b = bars_map[a]
        if not b or len(b["c"]) < 200:
            continue
        c, h, l = b["c"], b["h"], b["l"]
        atr = atr_series(h, l, c, 24)
        ker = ker_series(c, 24)
        for hz in (4, 8, 12, 24, 48):
            mom = np.zeros_like(c)
            mom[hz:] = c[hz:] - c[:-hz]
            for kt in (0.0, 0.25, 0.30, 0.35):
                sig = np.where((ker >= kt) & (mom != 0), np.sign(mom), 0.0)
                for rr in (1.0, 1.5, 2.0):
                    g_t, f_t = sim_sequential_barrier(b, sig, hz, rr, atr, maker_fill=False)
                    raw_experiments.append((
                        "A_horizon_ker_taker", g_t, f_t, TAKER_RT_BPS[a],
                        {"family": "A_horizon_ker", "asset": a, "horizon_h": hz, "ker_min": kt, "rr": rr, "exec": "taker"},
                    ))
                    if kt in (0.0, 0.30) and rr == 2.0 and hz in (12, 24, 48):
                        g_m, f_m = sim_sequential_barrier(b, sig, hz, rr, atr, maker_fill=True)
                        raw_experiments.append((
                            "A_horizon_ker_maker", g_m, f_m, MAKER_RT_BPS,
                            {"family": "A_horizon_ker_maker", "asset": a, "horizon_h": hz, "ker_min": kt, "rr": rr, "exec": "maker_strict"},
                        ))

    # ── Family B: TSMOM (24h/72h/168h/336h) with deadband ──
    for a in ASSETS:
        b = bars_map[a]
        if not b or len(b["c"]) < 400:
            continue
        c, h, l = b["c"], b["h"], b["l"]
        atr = atr_series(h, l, c, 24)
        for lb in (24, 72, 168, 336):
            ret_lb = np.zeros_like(c)
            ret_lb[lb:] = (c[lb:] - c[:-lb]) / np.maximum(c[:-lb], 1e-12)
            # Deadband 0.5%: reduce whipsaw turnover
            sig = np.where(np.abs(ret_lb) > 0.005, np.sign(ret_lb), 0.0)
            hz = min(48, max(12, lb // 4))
            g, f = sim_sequential_barrier(b, sig, hz, 2.0, atr, maker_fill=False)
            raw_experiments.append((
                "B_tsmom", g, f, TAKER_RT_BPS[a],
                {"family": "B_tsmom", "asset": a, "lookback_h": lb, "horizon_h": hz, "rr": 2.0, "exec": "taker"},
            ))

    # ── Family C: Cross-Sectional Relative Strength (BTC/ETH/BNB/SOL, excl. PAXG) ──
    min_len = min(len(bars_map[a]["c"]) for a in CRYPTO_ASSETS if bars_map[a])
    if min_len >= 200:
        cmat = np.vstack([bars_map[a]["c"][-min_len:] for a in CRYPTO_ASSETS])
        omat = np.vstack([bars_map[a]["o"][-min_len:] for a in CRYPTO_ASSETS])
        for lb in (12, 24, 48, 72):
            gross_cs: list[float] = []
            f_cs: list[int] = []
            i = lb
            while i < min_len - lb - 2:
                perf = (cmat[:, i] - cmat[:, i - lb]) / np.maximum(cmat[:, i - lb], 1e-12)
                best_k = int(np.argmax(perf))
                worst_k = int(np.argmin(perf))
                # Market-neutral: long top + short bottom (average leg return)
                rl = (omat[best_k, i + lb] - omat[best_k, i + 1]) / max(omat[best_k, i + 1], 1e-12) * 1e4
                rs = -(omat[worst_k, i + lb] - omat[worst_k, i + 1]) / max(omat[worst_k, i + 1], 1e-12) * 1e4
                gross_cs.append(0.5 * (rl + rs))
                f_cs.append(min(4, int(5 * i / max(1, min_len))))
                i += lb
            # 2-leg taker cost ~ 26 bp (avg) or maker ~ 8 bp
            raw_experiments.append((
                "C_xs_rs", gross_cs, f_cs, 26.0,
                {"family": "C_xs_rel_strength", "asset": "CRYPTO4", "lookback_h": lb, "exec": "taker_2leg"},
            ))
            raw_experiments.append((
                "C_xs_rs_maker", gross_cs, f_cs, 8.0,
                {"family": "C_xs_rel_strength_maker", "asset": "CRYPTO4", "lookback_h": lb, "exec": "maker_2leg"},
            ))

    # ── Family D: Delta-Neutral Funding Carry (real 6mo Binance Vision funding) ──
    for a in CRYPTO_ASSETS:
        fd = fund_map[a]
        if len(fd) < 30:
            continue
        rates = fd[:, 1]  # per 8h settlement
        # Hold spot long + perp short over rolling blocks when trailing 9-settlement (3d) mean > 0
        # 2-leg entry+exit taker cost = ~24 bp (or 8 bp maker)
        g_carry: list[float] = []
        f_carry: list[int] = []
        win = 9
        i = win
        while i < len(rates) - 1:
            if float(np.mean(rates[i - win:i])) > 0.00003:  # > 0.3 bp/8h (~3.3% APR hurdle)
                # Hold until mean flips <= 0
                j = i
                cum_bp = 0.0
                while j < len(rates) and float(np.mean(rates[max(0, j - win):j])) > 0.0:
                    cum_bp += float(rates[j]) * 1e4
                    j += 1
                g_carry.append(cum_bp)
                f_carry.append(min(4, int(5 * i / max(1, len(rates)))))
                i = max(i + 1, j + 1)
            else:
                i += 1
        if g_carry:
            raw_experiments.append((
                "D_funding_carry_taker", g_carry, f_carry, 24.0,
                {"family": "D_funding_carry", "asset": a, "exec": "taker_2leg"},
            ))
            raw_experiments.append((
                "D_funding_carry_maker", g_carry, f_carry, 8.0,
                {"family": "D_funding_carry_maker", "asset": a, "exec": "maker_2leg"},
            ))
        # Continuous hold spot-long / perp-short across full 6m (1 entry + 1 exit)
        tot_bp = float(np.sum(rates) * 1e4)
        ann_pct = tot_bp / 100.0 * (365.0 / max(1.0, len(rates) / 3.0))
        data_depth[a]["carry_6m_gross_bp"] = round(tot_bp, 1)
        data_depth[a]["carry_6m_ann_pct"] = round(ann_pct, 2)

    # ── Family E: Regularized Ridge Meta-Labeler on BTC/BNB 24h features (5 purged folds) ──
    for a in ("BTC", "BNB"):
        b = bars_map[a]
        if not b or len(b["c"]) < 600:
            continue
        c, h, l = b["c"], b["h"], b["l"]
        n = len(c)
        hz = 24
        ker = ker_series(c, 24)
        ret6 = np.zeros(n); ret6[6:] = (c[6:] - c[:-6]) / np.maximum(c[:-6], 1e-12)
        ret24 = np.zeros(n); ret24[24:] = (c[24:] - c[:-24]) / np.maximum(c[:-24], 1e-12)
        ret72 = np.zeros(n); ret72[72:] = (c[72:] - c[:-72]) / np.maximum(c[:-72], 1e-12)
        vol = atr_series(h, l, c, 24) / np.maximum(c, 1e-12)
        X = np.column_stack([ret6, ret24, ret72, ker, vol])
        fwd = np.zeros(n)
        fwd[:-hz] = (c[hz:] - c[:-hz]) / np.maximum(c[:-hz], 1e-12) * 1e4
        valid_idx = np.arange(80, n - hz - 2)
        # 5 purged folds
        preds = np.zeros(n)
        for f in range(5):
            lo = int(len(valid_idx) * f / 5)
            hi = int(len(valid_idx) * (f + 1) / 5)
            te = valid_idx[lo:hi]
            # Purge hz bars around test window
            tr_mask = (np.arange(len(valid_idx)) < max(0, lo - hz)) | (np.arange(len(valid_idx)) >= min(len(valid_idx), hi + hz))
            tr = valid_idx[tr_mask]
            if len(tr) < 100 or len(te) == 0:
                continue
            mu = X[tr].mean(axis=0)
            sd = np.maximum(X[tr].std(axis=0), 1e-8)
            Xtr = (X[tr] - mu) / sd
            Xte = (X[te] - mu) / sd
            ytr = fwd[tr]
            # Heavy L2 ridge
            A = Xtr.T @ Xtr + 500.0 * np.eye(Xtr.shape[1])
            w = np.linalg.solve(A, Xtr.T @ ytr)
            preds[te] = Xte @ w
        sig_ridge = np.where(np.abs(preds) > 8.0, np.sign(preds), 0.0)
        atr = atr_series(h, l, c, 24)
        g_r, f_r = sim_sequential_barrier(b, sig_ridge, hz, 2.0, atr, maker_fill=False)
        raw_experiments.append((
            "E_ridge_meta", g_r, f_r, TAKER_RT_BPS[a],
            {"family": "E_ridge_meta", "asset": a, "horizon_h": hz, "rr": 2.0, "exec": "taker"},
        ))

    conn.close()
    n_trials = len(raw_experiments)
    results = [summarize_trades(g, rt, f, n_trials, meta) for (_, g, f, rt, meta) in raw_experiments]
    valid = [r for r in results if r.get("n", 0) > 0]
    valid.sort(key=lambda r: r.get("net_bp", -9999.0), reverse=True)
    promoted = [
        r for r in valid
        if r.get("net_bp", -1) > 0
        and r.get("n", 0) >= 100
        and r.get("folds_pos_n", 0) >= 4
        and r.get("dsr", 0.0) > 0.5
    ]
    provisional = [
        r for r in valid
        if r.get("net_bp", -1) > 0
        and r.get("folds_pos_n", 0) >= 3
        and r not in promoted
    ]

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 2),
        "n_trials": n_trials,
        "data_depth": data_depth,
        "promoted_count": len(promoted),
        "provisional_count": len(provisional),
        "positive_net_ev_count": sum(1 for r in valid if r.get("net_bp", -1) > 0),
        "promoted": promoted[:10],
        "provisional": provisional[:10],
        "top_15": valid[:15],
        "bottom_5": valid[-5:] if len(valid) >= 5 else [],
        "all_results": valid,
    }
    (OUT_DIR / "net_ev_research.json").write_text(json.dumps(summary, indent=2))
    md = [
        "# Net-EV Research Sweep (5 Orthogonal Alpha Families)",
        f"- Generated UTC: `{summary['generated_at_utc']}` · elapsed `{summary['elapsed_s']}s`",
        f"- Total configs tested (`N_trials` for DSR): **`{n_trials}`**",
        f"- Promoted (`net_bp>0`, `n>=100`, `>=4/5 folds+`, `DSR>0.5`): **`{len(promoted)}`**",
        f"- Provisional (`net_bp>0`, `>=3/5 folds+`): **`{len(provisional)}`**",
        f"- Any `net_bp>0`: **`{summary['positive_net_ev_count']}/{len(valid)}`**",
        "",
        "## Data Depth (real `lake.db`, zero synthetic)",
        "| Asset | 1h Bars | Span (days) | Real Funding Rows | 6m Carry Gross bp | Est. APR% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, dd in data_depth.items():
        md.append(f"| {a} | {dd['bars_1h']} | {dd['span_days']} | {dd['funding_rows']} | {dd.get('carry_6m_gross_bp', '—')} | {dd.get('carry_6m_ann_pct', '—')} |")
    md += [
        "",
        "## Top 15 Configs (sorted by Net EV bp)",
        "| Family | Asset | Exec | RT bp | n | Gross bp | Net bp | WR% | Payoff | PF | MaxDD bp | Boot t | Folds+ | DSR |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in valid[:15]:
        md.append(
            f"| {r['family']} | {r['asset']} | {r.get('exec','')} | {r['rt_bps']} | {r['n']}{'*' if r.get('underpowered') else ''} "
            f"| {r['gross_bp']:+.2f} | {r['net_bp']:+.2f} | {r['wr_pct']:.1f}% | {r['payoff']:.2f} | {r['pf']:.2f} "
            f"| {r['max_dd_bp']:.0f} | {r['boot_t']:+.2f} | {r['folds_pos']} | {r['dsr']:.3f} |"
        )
    (OUT_DIR / "net_ev_research.md").write_text("\n".join(md) + "\n")
    print(json.dumps({
        "n_trials": n_trials,
        "elapsed_s": summary["elapsed_s"],
        "promoted": len(promoted),
        "provisional": len(provisional),
        "positive_any": summary["positive_net_ev_count"],
        "top_5": valid[:5],
        "data_depth": data_depth,
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_all()
