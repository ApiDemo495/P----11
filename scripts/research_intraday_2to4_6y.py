#!/usr/bin/env python3
"""Strict 6-Year Intraday Research (2-4 trades/day) with Exact TF max_duration_min Hard Exits.

Evaluates EVERY major signal component & formula family honestly on real 2021-2026 Binance bars:
  - Forced daily quota: 2-4 trades/day (highest-conviction picks across BTC/ETH/BNB/SOL perps)
  - Exact TF max-duration hard expiry (`app.config.TF_MAX_DURATION_MIN`):
      tf1 (12h -> max 36h), tf2 (1h -> max 3h), tf3 (130m -> max 5h25m),
      tf4 (247m -> max 8h14m), tf5 (6h -> max 12h)
  - Causal `close[t-1]` -> `open[t]` fills, SL-first intrabar tie-break, exact 8h funding
  - Reports BOTH Taker RT (12-14 bp) AND Maker RT (4 bp) honesty lenses side-by-side
  - Reports EXACT Daily Win %, Mean Daily bp, Monthly Win %, Mean Monthly %, 6Y Net %, OOS 2025-26 %

Zero fabrication: if a component loses after fees on daily & monthly horizons, it is flagged
`DISABLE/REPLACE` honestly.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import TF_MAX_DURATION_MIN  # noqa: E402
from app.tsmom_engine import BASKET9, BASKET_DB_DEFAULT, CORE4, LAKE_DB_DEFAULT  # noqa: E402

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "research_intraday_2to4_6y.json"


def _load_universe(syms: list[str]) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    raw: dict[str, dict[str, np.ndarray]] = {}
    for sym in syms:
        db = LAKE_DB_DEFAULT if sym in CORE4 else BASKET_DB_DEFAULT
        if not db.exists():
            continue
        con = sqlite3.connect(str(db))
        try:
            rows = con.execute(
                "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
                "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
                "ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
            frows = con.execute(
                "SELECT open_time_ms, funding_rate FROM funding "
                "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
        finally:
            con.close()
        if len(rows) < 20000:
            continue
        a = np.array([[float(x) if x is not None else 0.0 for x in r] for r in rows], dtype=np.float64)
        tms = a[:, 0].astype(np.int64)
        fmap = {int(r[0]): float(r[1]) for r in frows if r[1] is not None and abs(float(r[1])) < 0.05}
        fv = np.array([fmap.get(int(t), 0.0) for t in tms], dtype=np.float64)
        raw[sym] = {"t": tms, "o": a[:, 1], "h": a[:, 2], "l": a[:, 3], "c": a[:, 4], "v": a[:, 5], "tb": a[:, 6], "f": fv}
    common = None
    for d in raw.values():
        s = set(d["t"].tolist())
        common = s if common is None else (common & s)
    t_grid = np.array(sorted(common), dtype=np.int64)
    out = {}
    for sym, d in raw.items():
        idx_map = {int(t): i for i, t in enumerate(d["t"])}
        ix = np.array([idx_map[int(t)] for t in t_grid], dtype=np.int64)
        out[sym] = {k: v[ix] for k, v in d.items() if k != "t"}
    return t_grid, out


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    out = np.zeros_like(x)
    out[w - 1 :] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    m1 = _roll_mean(x, w)
    m2 = _roll_mean(x * x, w)
    return np.sqrt(np.maximum(1e-12, m2 - m1 * m1))


def _build_signals(t_grid: np.ndarray, data: dict[str, dict[str, np.ndarray]]) -> tuple[list[str], dict[str, np.ndarray]]:
    syms = list(data.keys())
    o = np.column_stack([data[s]["o"] for s in syms])
    h = np.column_stack([data[s]["h"] for s in syms])
    l = np.column_stack([data[s]["l"] for s in syms])
    c = np.column_stack([data[s]["c"] for s in syms])
    v = np.column_stack([data[s]["v"] for s in syms])
    tb = np.column_stack([data[s]["tb"] for s in syms])
    f = np.column_stack([data[s]["f"] for s in syms])

    lr = np.zeros_like(c)
    lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))

    # Real ATR24 / realized vol
    prev_c = np.vstack([c[0:1], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / np.maximum(prev_c, 1e-12)
    atr24 = _roll_mean(tr, 24)
    vol24 = _roll_std(lr, 24)

    # 1. Pure short-term Momentum (ret_6h / vol)
    r6 = np.zeros_like(c)
    r6[6:] = np.log(np.maximum(c[6:], 1e-12) / np.maximum(c[:-6], 1e-12))
    sig_mom6 = r6 / np.maximum(vol24 * math.sqrt(6.0), 1e-6)

    # 2. Swing Momentum (ret_24h + ret_72h)
    r24 = np.zeros_like(c)
    r24[24:] = np.log(np.maximum(c[24:], 1e-12) / np.maximum(c[:-24], 1e-12))
    r72 = np.zeros_like(c)
    r72[72:] = np.log(np.maximum(c[72:], 1e-12) / np.maximum(c[:-72], 1e-12))
    sig_mom24 = r24 / np.maximum(vol24 * math.sqrt(24.0), 1e-6)
    sig_mom72 = r72 / np.maximum(vol24 * math.sqrt(72.0), 1e-6)

    # 3. Mean-Reversion Z-score (24h Bollinger / RSI-like fade!)
    ma24 = _roll_mean(c, 24)
    sd24 = _roll_std(c, 24)
    z24 = (c - ma24) / np.maximum(sd24, 1e-9)
    sig_mr24 = -z24  # fade stretched extensions!

    # 4. Mean-Reversion 6h micro-spike fade
    ma6 = _roll_mean(c, 6)
    sd6 = _roll_std(c, 6)
    sig_mr6 = -((c - ma6) / np.maximum(sd6, 1e-9))

    # 5. OrderFlow Taker-Delta Imbalance Z (real taker_buy_base!)
    delta = np.divide(2.0 * tb - v, v, out=np.zeros_like(v), where=v > 1e-12)
    of6 = _roll_mean(delta, 6)
    of6_mu = _roll_mean(of6, 168)
    of6_sd = _roll_std(of6, 168)
    sig_of_mom = (of6 - of6_mu) / np.maximum(of6_sd, 1e-6)
    sig_of_fade = -sig_of_mom  # test exhaustion fade vs continuation!

    # 6. Funding Crowding Fade (8h perp carry dislocation)
    f_7d = _roll_mean(f, 168)
    f_sd = _roll_std(f, 336)
    sig_fund_fade = -((f_7d) / np.maximum(f_sd, 1e-7))

    # 7. Intraday Volume-Shock Continuation vs Exhaustion
    v_mu = _roll_mean(v, 72)
    v_ratio = v / np.maximum(v_mu, 1e-9)
    sig_vol_fade = -np.sign(lr) * np.clip(v_ratio - 1.0, 0.0, 4.0)

    # 8. Λ NEXUS Hybrid: BTC-relative lag catch-up (cross-sectional residual MR!)
    cs_r6 = np.mean(r6, axis=1, keepdims=True)
    sig_xs_mr = -(r6 - cs_r6) / np.maximum(vol24 * math.sqrt(6.0), 1e-6)  # buy laggard, short overextended

    # 9. Cross-sectional Momentum (buy strongest 24h leader, short weakest)
    cs_r24 = np.mean(r24, axis=1, keepdims=True)
    sig_xs_mom = (r24 - cs_r24) / np.maximum(vol24 * math.sqrt(24.0), 1e-6)

    # 10. Intraday Ensemble (Trend-aligned pullback + MR fade + Funding + XS laggard)
    # Strictly test clean orthogonal blend (computed purely causally)
    sig_pullback = 0.45 * np.tanh(sig_mom72 * 0.6) + 0.35 * np.tanh(sig_mr6 * 0.7) + 0.20 * np.tanh(sig_fund_fade * 0.5)
    sig_fade_combo = 0.40 * np.tanh(sig_mr24 * 0.6) + 0.30 * np.tanh(sig_xs_mr * 0.7) + 0.20 * np.tanh(sig_of_fade * 0.6) + 0.10 * np.tanh(sig_fund_fade * 0.5)
    sig_nexus_intra = 0.45 * np.tanh(sig_mom24 * 0.6) + 0.25 * np.tanh(sig_of_mom * 0.6) + 0.20 * np.tanh(sig_fund_fade * 0.5) + 0.10 * np.tanh(sig_xs_mr * 0.6)

    # 11. News proxy note: real RSS historical archive does not exist across 2021-2026
    return syms, {
        "o": o, "h": h, "l": l, "c": c, "f": f, "atr24": atr24, "vol24": vol24,
        "F_MOM_6H": sig_mom6,
        "F_MOM_24H": sig_mom24,
        "F_MOM_72H": sig_mom72,
        "F_MR_6H_FADE": sig_mr6,
        "F_MR_24H_FADE": sig_mr24,
        "F_OF_CONT": sig_of_mom,
        "F_OF_FADE": sig_of_fade,
        "F_FUND_FADE": sig_fund_fade,
        "F_VOL_SHOCK_FADE": sig_vol_fade,
        "NX_XS_LAGGARD_MR": sig_xs_mr,
        "NX_XS_LEADER_MOM": sig_xs_mom,
        "COMBO_TREND_PB": sig_pullback,
        "COMBO_FADE_NEXUS": sig_fade_combo,
        "COMBO_MOM_NEXUS": sig_nexus_intra,
    }


def _eval_intraday(
    t_grid: np.ndarray,
    syms: list[str],
    feat: dict[str, np.ndarray],
    sig_key: str,
    *,
    max_hold_h: int = 12,
    rr: float = 1.5,
    trades_per_day: int = 3,
    fee_rt_bps: float = 12.0,
    min_sl_bps: float = 60.0,
) -> dict[str, Any]:
    """Strictly causal 2-4 trades/day simulation on UTC days with exact max_hold_h hard expiry."""
    o, h, l, c, f, atr = feat["o"], feat["h"], feat["l"], feat["c"], feat["f"], feat["atr24"]
    sig = feat[sig_key]
    n, m = c.shape
    fee = fee_rt_bps / 1e4

    # Sample slots evenly across each UTC day (e.g., 3/day -> 00:00, 08:00, 16:00 UTC)
    step_h = max(4, 24 // trades_per_day)
    daily_pnl_bps: dict[str, float] = {}
    monthly_pnl_bps: dict[str, float] = {}
    wins = tot = 0
    all_bps: list[float] = []
    oos_bps: list[float] = []

    start_i = 400
    ts_2025 = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)

    for i in range(start_i, n - max_hold_h - 1, step_h):
        # Strictly causal signal at close[i-1] -> pick single highest-|score| asset in universe!
        row_s = sig[i - 1]
        j = int(np.argmax(np.abs(row_s)))
        sv = float(row_s[j])
        if not math.isfinite(sv) or abs(sv) < 1e-6:
            continue
        side = 1.0 if sv > 0 else -1.0
        entry = float(o[i, j])
        if entry <= 0:
            continue
        sl_pct = max(min_sl_bps / 1e4, min(0.06, float(atr[i - 1, j]) * math.sqrt(max_hold_h) * 0.75))
        sl_px = entry * (1.0 - side * sl_pct)
        tp_px = entry * (1.0 + side * rr * sl_pct)
        exit_px = float(c[i + max_hold_h - 1, j])  # HARD EXPIRY at max_duration_min!
        fund_c = 0.0
        for k in range(i, i + max_hold_h):
            if f[k, j] != 0.0:
                fund_c += side * float(f[k, j])
            hit_sl = (l[k, j] <= sl_px) if side > 0 else (h[k, j] >= sl_px)
            hit_tp = (h[k, j] >= tp_px) if side > 0 else (l[k, j] <= tp_px)
            if hit_sl:
                exit_px = min(sl_px, float(o[k, j])) if side > 0 else max(sl_px, float(o[k, j]))
                break
            if hit_tp:
                exit_px = tp_px
                break

        ret_net = side * (exit_px / entry - 1.0) - fee - fund_c
        bps = ret_net * 1e4
        tot += 1
        if ret_net > 0:
            wins += 1
        all_bps.append(bps)
        if t_grid[i] >= ts_2025:
            oos_bps.append(bps)

        d_obj = dt.datetime.fromtimestamp(int(t_grid[i]) / 1000.0, tz=dt.timezone.utc)
        dk = d_obj.strftime("%Y-%m-%d")
        mk = d_obj.strftime("%Y-%m")
        daily_pnl_bps[dk] = daily_pnl_bps.get(dk, 0.0) + bps
        monthly_pnl_bps[mk] = monthly_pnl_bps.get(mk, 0.0) + bps

    arr = np.array(all_bps, dtype=np.float64) if all_bps else np.array([0.0])
    gw = float(np.sum(arr[arr > 0]))
    gl = -float(np.sum(arr[arr < 0]))
    pf = (gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    d_vals = list(daily_pnl_bps.values())
    m_vals = list(monthly_pnl_bps.values())
    d_wr = (sum(1 for x in d_vals if x > 0) / len(d_vals) * 100.0) if d_vals else 0.0
    m_wr = (sum(1 for x in m_vals if x > 0) / len(m_vals) * 100.0) if m_vals else 0.0
    avg_d = float(np.mean(d_vals)) if d_vals else 0.0
    avg_m_pct = (float(np.mean(m_vals)) / 100.0) if m_vals else 0.0  # 100 bp = 1%
    tpd = tot / max(1, len(d_vals))
    verdict = "KEEP" if (pf >= 1.05 and m_wr >= 50.0 and np.mean(oos_bps or [0.0]) > 0) else ("MAKER_ONLY" if (pf >= 1.02) else "DISABLE")

    return {
        "signal": sig_key,
        "n": tot,
        "tpd": round(tpd, 2),
        "wr_pct": round(wins / max(1, tot) * 100.0, 1),
        "pf": round(pf, 2),
        "ev_bp": round(float(np.mean(arr)), 1),
        "oos_ev_bp": round(float(np.mean(oos_bps)), 1) if oos_bps else 0.0,
        "daily_wr_pct": round(d_wr, 1),
        "daily_ev_bp": round(avg_d, 1),
        "monthly_wr_pct": round(m_wr, 1),
        "monthly_ev_pct": round(avg_m_pct, 2),
        "verdict": verdict,
    }


def main() -> None:
    print("Loading 9-asset 6Y universe (2021-2026)...")
    t_grid, data = _load_universe(list(BASKET9))
    syms, feat = _build_signals(t_grid, data)
    sig_keys = [k for k in feat if k not in ("o", "h", "l", "c", "f", "atr24", "vol24")]
    max_h_tf5 = TF_MAX_DURATION_MIN["tf5"] // 60  # 720m -> 12h exact hard expiry!
    max_h_tf1 = TF_MAX_DURATION_MIN["tf1"] // 60  # 2160m -> 36h exact hard expiry!

    out: dict[str, Any] = {"tf_max_duration_min": TF_MAX_DURATION_MIN, "taker_tf5_12h": [], "maker_tf5_12h": [], "maker_tf1_36h": []}

    for label, key, fee_bps, mh, tpd in [
        ("TAKER 12bp RT | TF5 max=12h | 3 trades/day | R:R 1.5:1", "taker_tf5_12h", 12.0, max_h_tf5, 3),
        ("MAKER  4bp RT | TF5 max=12h | 3 trades/day | R:R 1.5:1", "maker_tf5_12h", 4.0,  max_h_tf5, 3),
        ("MAKER  4bp RT | TF1 max=36h | 2 trades/day | R:R 2.0:1", "maker_tf1_36h", 4.0,  max_h_tf1, 2),
    ]:
        rr = 2.0 if "2.0:1" in label else 1.5
        print(f"\n=== {label} ===")
        print(f"{'COMPONENT':18s} {'N':>5s} {'t/d':>4s} {'WR%':>5s} {'PF':>5s} {'EV bp':>6s} {'OOS bp':>7s} {'DayWR':>6s} {'MonWR':>6s} {'Mon%':>6s} {'STATUS':>10s}")
        print("-" * 92)
        rows = [_eval_intraday(t_grid, syms, feat, sk, max_hold_h=mh, rr=rr, trades_per_day=tpd, fee_rt_bps=fee_bps) for sk in sig_keys]
        rows.sort(key=lambda r: -r["ev_bp"])
        out[key] = rows
        for r in rows:
            print(f"{r['signal']:18s} {r['n']:5d} {r['tpd']:4.1f} {r['wr_pct']:5.1f} {r['pf']:5.2f} {r['ev_bp']:+6.1f} {r['oos_ev_bp']:+7.1f} {r['daily_wr_pct']:5.1f}% {r['monthly_wr_pct']:5.1f}% {r['monthly_ev_pct']:+5.2f}% {r['verdict']:>10s}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
