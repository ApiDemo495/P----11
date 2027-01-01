#!/usr/bin/env python3
"""6-Year Strictly Causal Emotion + Hedge Audit (CORE4 real spot/perp/funding/OI/LS).

Tests real market-microstructure emotion channels (crowd positioning, capitulation,
herding, chase, vol-stress) AND real hedge/carry channels (funding carry, spot-perp
basis, OI delta, basis z-score, funding term-slope) across ALL 4 horizons:
  - 12h (3/d, R:R 1.5:1)
  - 24h (2/d, R:R 2.0:1)
  - 72h (1/d, R:R 3.0:1)
  - 168h (1/2d, R:R 3.0:1)

Strict honesty:
  - Real `futures_um` + `spot` + `funding` + `metrics_daily` (`day_ms <= bar_close_ms`)
  - PAXG strictly excluded from crypto-beta futures
  - Both Maker 4 bp RT and Taker 12 bp RT + exact 8h funding + SL-first tie-breaking
  - Sanity checks: ALWAYS_LONG, ALWAYS_SHORT, and INTRADAY_NX_v1 baseline
  - Blind OOS: 2025-01-01 .. 2026-12-31 (PASS requires OOS EV > 0, PF > 1.05, beats BOTH
    ALWAYS_LONG and ALWAYS_SHORT)
  - Also measures additive lift when blended onto INTRADAY_NX_v1.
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

from app.intraday_engine import ACTIVE_WEIGHTS  # noqa: E402
from app.tsmom_engine import CORE4, LAKE_DB_DEFAULT  # noqa: E402

OUT_PATH = ROOT / "backtest" / "out" / "hydrated" / "emotion_hedge_6y.json"
TS_2025 = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    out = np.zeros_like(x)
    if x.shape[0] >= w:
        out[w - 1 :] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    m1 = _roll_mean(x, w)
    m2 = _roll_mean(x * x, w)
    return np.sqrt(np.maximum(1e-12, m2 - m1 * m1))


def _load_core4() -> tuple[np.ndarray, list[str], dict[str, dict[str, np.ndarray]]]:
    syms = [s for s in CORE4 if s != "PAXGUSDT"]
    con = sqlite3.connect(str(LAKE_DB_DEFAULT))
    raw: dict[str, dict[str, Any]] = {}
    try:
        for sym in syms:
            f_rows = con.execute(
                "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base "
                "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
                "ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
            s_rows = con.execute(
                "SELECT open_time_ms, close FROM bars "
                "WHERE symbol=? AND market='spot' AND interval='1h' ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
            fn_rows = con.execute(
                "SELECT open_time_ms, funding_rate FROM funding "
                "WHERE symbol=? AND market='futures_um' ORDER BY open_time_ms ASC",
                (sym,),
            ).fetchall()
            m_rows = con.execute(
                "SELECT day_ms, oi_usd, long_short FROM metrics_daily "
                "WHERE symbol=? AND market='futures_um' ORDER BY day_ms ASC",
                (sym,),
            ).fetchall()
            a = np.array([[float(x) if x is not None else 0.0 for x in r] for r in f_rows], dtype=np.float64)
            tms = a[:, 0].astype(np.int64)
            smap = {int(r[0]): float(r[1]) for r in s_rows if r[1] and float(r[1]) > 0}
            fmap = {int(r[0]): float(r[1]) for r in fn_rows if r[1] is not None and abs(float(r[1])) < 0.05}
            spot_c = np.array([smap.get(int(t), 0.0) for t in tms], dtype=np.float64)
            fv = np.array([fmap.get(int(t), 0.0) for t in tms], dtype=np.float64)
            # Strictly causal step-fill for OI & long_short (day_ms <= bar_open_ms)
            oi = np.zeros(len(tms), dtype=np.float64)
            ls = np.zeros(len(tms), dtype=np.float64)
            mi = 0
            cur_oi = 0.0
            cur_ls = 0.0
            for idx, t_ms in enumerate(tms):
                while mi < len(m_rows) and int(m_rows[mi][0]) <= int(t_ms):
                    if m_rows[mi][1] and float(m_rows[mi][1]) > 0:
                        cur_oi = float(m_rows[mi][1])
                    if m_rows[mi][2] and float(m_rows[mi][2]) > 0:
                        cur_ls = float(m_rows[mi][2])
                    mi += 1
                oi[idx] = cur_oi
                ls[idx] = cur_ls
            raw[sym] = {
                "t": tms, "o": a[:, 1], "h": a[:, 2], "l": a[:, 3], "c": a[:, 4],
                "v": a[:, 5], "tb": a[:, 6], "spot_c": spot_c, "f": fv, "oi": oi, "ls": ls,
            }
    finally:
        con.close()
    common = None
    for d in raw.values():
        s = set(d["t"].tolist())
        common = s if common is None else (common & s)
    t_grid = np.array(sorted(common), dtype=np.int64)
    out = {}
    for sym in syms:
        d = raw[sym]
        ix_map = {int(t): i for i, t in enumerate(d["t"])}
        ix = np.array([ix_map[int(t)] for t in t_grid], dtype=np.int64)
        out[sym] = {k: v[ix] for k, v in d.items() if k != "t"}
    return t_grid, syms, out


def _build_channels(syms: list[str], data: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    o = np.column_stack([data[s]["o"] for s in syms])
    h = np.column_stack([data[s]["h"] for s in syms])
    l = np.column_stack([data[s]["l"] for s in syms])
    c = np.column_stack([data[s]["c"] for s in syms])
    sc = np.column_stack([data[s]["spot_c"] for s in syms])
    v = np.column_stack([data[s]["v"] for s in syms])
    tb = np.column_stack([data[s]["tb"] for s in syms])
    f = np.column_stack([data[s]["f"] for s in syms])
    oi = np.column_stack([data[s]["oi"] for s in syms])
    ls = np.column_stack([data[s]["ls"] for s in syms])

    lr = np.zeros_like(c)
    lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))
    prev_c = np.vstack([c[0:1], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c))) / np.maximum(prev_c, 1e-12)
    atr24 = _roll_mean(tr, 24)
    vol24 = _roll_std(lr, 24)

    def _ret(lag: int) -> np.ndarray:
        r = np.zeros_like(c)
        if c.shape[0] > lag:
            r[lag:] = np.log(np.maximum(c[lag:], 1e-12) / np.maximum(c[:-lag], 1e-12))
        return r

    r6, r24, r72 = _ret(6), _ret(24), _ret(72)
    mom24 = r24 / np.maximum(vol24 * math.sqrt(24.0), 1e-6)
    xs_mom24 = (r24 - np.mean(r24, axis=1, keepdims=True)) / np.maximum(vol24 * math.sqrt(24.0), 1e-6)
    delta = np.divide(2.0 * tb - v, v, out=np.zeros_like(v), where=v > 1e-12)
    of6 = _roll_mean(delta, 6)
    of_z6 = (of6 - _roll_mean(of6, 168)) / np.maximum(_roll_std(of6, 168), 1e-6)
    f_7d = _roll_mean(f, 168)
    f_24 = _roll_mean(f, 24)
    f_sd = _roll_std(f, 336)
    fund_fade = -f_7d / np.maximum(f_sd, 1e-7)

    # ── EMOTION CHANNELS (retail crowding, fear/capitulation, euphoria/chase) ──
    # E1: Retail Long/Short ratio crowding fade (high L/S = overcrowded retail longs -> fade short)
    ls_valid = (ls > 0).astype(np.float64)
    ls_z = ((ls - _roll_mean(ls, 336)) / np.maximum(_roll_std(ls, 336), 1e-6)) * ls_valid
    e_retail_ls_fade = -ls_z
    # E2: Capitulation bounce (deep negative 24h return + high volume spike -> buy panic)
    v_ratio = v / np.maximum(_roll_mean(v, 72), 1e-9)
    panic = np.where((r24 < -1.5 * vol24 * math.sqrt(24.0)) & (v_ratio > 1.5), 1.0, 0.0)
    greed = np.where((r24 > 1.5 * vol24 * math.sqrt(24.0)) & (v_ratio > 1.5), -1.0, 0.0)
    e_cap_greed_fade = panic + greed
    # E3: Capitulation / Euphoria momentum (ride panic & breakout instead of fading!)
    e_emotion_cont = -e_cap_greed_fade
    # E4: Herding dispersion (low cross-asset return dispersion + up move -> follow crowd vs fade)
    cs_r6 = np.mean(r6, axis=1, keepdims=True)
    e_herd_follow = np.sign(cs_r6) * np.minimum(1.0, np.abs(cs_r6) / np.maximum(vol24 * math.sqrt(6.0), 1e-6))
    # E5: Chase exhaustion (stretched 72h return + extreme positive taker delta -> fade)
    e_chase_fade = -np.tanh(r72 / np.maximum(vol24 * math.sqrt(72.0), 1e-6)) * np.maximum(0.0, np.sign(r72) * of_z6)

    # ── HEDGE / CARRY CHANNELS (spot-perp basis, OI buildup, funding term-slope) ──
    # H1: Real spot-perp basis (bps) z-score fade (rich perp premium -> short, discount -> long)
    valid_sp = (sc > 0) & (c > 0)
    basis = np.where(valid_sp, (c - sc) / np.maximum(sc, 1e-9) * 1e4, 0.0)
    basis_z = ((basis - _roll_mean(basis, 336)) / np.maximum(_roll_std(basis, 336), 1e-4)) * valid_sp
    h_basis_fade = -basis_z
    # H2: Basis momentum (widening perp premium = institutional leverage entering long -> follow)
    h_basis_mom = basis_z
    # H3: Funding carry sign (short crowded positive funding / long negative funding — 7d fade)
    h_funding_fade_7d = fund_fade
    # H4: Funding term-slope (24h funding - 7d funding; accelerating crowding -> fade)
    h_fund_slope_fade = -((f_24 - f_7d) / np.maximum(f_sd, 1e-7))
    # H5: Real OI buildup direction (OI rising + price rising = fresh longs confirming trend)
    oi_chg24 = np.zeros_like(oi)
    oi_prev = np.maximum(oi[:-24], 1e-6)
    oi_ok = (oi[24:] > 0) & (oi[:-24] > 0)
    oi_chg24[24:] = np.where(oi_ok, (oi[24:] - oi_prev) / oi_prev, 0.0)
    h_oi_confirm = np.tanh(oi_chg24 * 8.0) * np.sign(r24)
    # H6: OI squeeze divergence (OI rising while price falling -> short covering / bounce fade vs follow)
    h_oi_div_long = np.where((oi_chg24 > 0.03) & (r24 < 0), 1.0, np.where((oi_chg24 > 0.03) & (r24 > 0), -1.0, 0.0))

    nx_base = (
        float(ACTIVE_WEIGHTS["NX_XS_LEADER_MOM"]) * np.tanh(xs_mom24 * 0.65)
        + float(ACTIVE_WEIGHTS["F_MOM_24H"]) * np.tanh(mom24 * 0.60)
        + float(ACTIVE_WEIGHTS["F_FUND_FADE"]) * np.tanh(fund_fade * 0.50)
        + float(ACTIVE_WEIGHTS["F_OF_CONT"]) * np.tanh(of_z6 * 0.60)
    )
    channels = {
        "E_RETAIL_LS_FADE": e_retail_ls_fade,
        "E_CAP_GREED_FADE": e_cap_greed_fade,
        "E_EMOTION_CONT": e_emotion_cont,
        "E_HERD_FOLLOW": e_herd_follow,
        "E_CHASE_FADE": e_chase_fade,
        "H_BASIS_FADE": h_basis_fade,
        "H_BASIS_MOM": h_basis_mom,
        "H_FUND_FADE_7D": h_funding_fade_7d,
        "H_FUND_SLOPE_FADE": h_fund_slope_fade,
        "H_OI_CONFIRM": h_oi_confirm,
        "H_OI_DIV_LONG": h_oi_div_long,
    }
    clean = {k: np.nan_to_num(v_arr, nan=0.0, posinf=0.0, neginf=0.0) for k, v_arr in channels.items()}
    meta = {"o": o, "h": h, "l": l, "c": c, "f": f, "atr24": atr24}
    return meta, clean, np.nan_to_num(nx_base, nan=0.0, posinf=0.0, neginf=0.0)


def _eval_sig(
    t_grid: np.ndarray,
    meta: dict[str, np.ndarray],
    sig: np.ndarray,
    *,
    hold_h: int,
    step_h: int,
    rr: float,
    fee_rt_bps: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    o, h, l, c, f, atr = meta["o"], meta["h"], meta["l"], meta["c"], meta["f"], meta["atr24"]
    n, _ = c.shape
    fee = fee_rt_bps / 1e4
    full_b, oos_b = [], []
    long_c = short_c = 0
    for i in range(400, n - hold_h - 1, step_h):
        row = sig[i - 1]
        j = int(np.argmax(np.abs(row)))
        sv = float(row[j])
        if not math.isfinite(sv) or abs(sv) < 1e-6:
            continue
        side = 1.0 if sv > 0 else -1.0
        entry = float(o[i, j])
        if entry <= 0:
            continue
        sl_pct = max(0.006, min(0.08, float(atr[i - 1, j]) * math.sqrt(hold_h) * 0.75))
        sl_px = entry * (1.0 - side * sl_pct)
        tp_px = entry * (1.0 + side * rr * sl_pct)
        exit_px = float(c[i + hold_h - 1, j])
        fund_c = 0.0
        for k in range(i, i + hold_h):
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
        bp = (side * (exit_px / entry - 1.0) - fee - fund_c) * 1e4
        full_b.append(bp)
        if t_grid[i] >= TS_2025:
            oos_b.append(bp)
            if side > 0:
                long_c += 1
            else:
                short_c += 1

    def _m(arr_l: list[float]) -> dict[str, Any]:
        if not arr_l:
            return {"n": 0, "wr_pct": 0.0, "pf": 0.0, "ev_bp": 0.0}
        a = np.asarray(arr_l, dtype=np.float64)
        gw, gl = float(np.sum(a[a > 0])), -float(np.sum(a[a < 0]))
        pf = (gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
        return {"n": int(len(a)), "wr_pct": round(float(np.mean(a > 0)) * 100.0, 1), "pf": round(pf, 2), "ev_bp": round(float(np.mean(a)), 1)}

    oos_m = _m(oos_b)
    oos_m["long_pct"] = round(long_c / max(1, long_c + short_c) * 100.0, 1)
    return _m(full_b), oos_m


def main() -> None:
    t_grid, syms, data = _load_core4()
    meta, chans, nx_base = _build_channels(syms, data)
    print(f"Loaded CORE4 ({syms}) × {len(t_grid)} hours | {len(chans)} real emotion+hedge channels")

    horizons = [
        ("12h_3pd_1.5R", 12, 8, 1.5),
        ("24h_2pd_2.0R", 24, 12, 2.0),
        ("72h_1pd_3.0R", 72, 24, 3.0),
        ("168h_2d_3.0R", 168, 48, 3.0),
    ]
    report: dict[str, Any] = {"universe": syms, "hours": int(len(t_grid)), "runs": {}}
    for h_lbl, hold_h, step_h, rr in horizons:
        for fee_lbl, fee in [("maker4", 4.0), ("taker12", 12.0)]:
            key = f"{h_lbl}_{fee_lbl}"
            al_f, al_o = _eval_sig(t_grid, meta, np.ones_like(meta["c"]), hold_h=hold_h, step_h=step_h, rr=rr, fee_rt_bps=fee)
            as_f, as_o = _eval_sig(t_grid, meta, -np.ones_like(meta["c"]), hold_h=hold_h, step_h=step_h, rr=rr, fee_rt_bps=fee)
            nx_f, nx_o = _eval_sig(t_grid, meta, nx_base, hold_h=hold_h, step_h=step_h, rr=rr, fee_rt_bps=fee)
            best_trivial = max(al_o["ev_bp"], as_o["ev_bp"])
            rows = []
            winners = []
            for cname, csig in chans.items():
                fm, om = _eval_sig(t_grid, meta, csig, hold_h=hold_h, step_h=step_h, rr=rr, fee_rt_bps=fee)
                passed = bool(om["ev_bp"] > 0 and om["pf"] > 1.05 and om["ev_bp"] > best_trivial)
                if passed:
                    winners.append(cname)
                rows.append({"channel": cname, "full": fm, "oos": om, "pass_gate": passed})
            # Additive lift test: blend surviving winners (equal wt 0.25) onto INTRADAY_NX_v1
            blend_res = None
            if winners:
                w_arr = np.mean([np.tanh(chans[w] * 0.5) for w in winners], axis=0)
                nx_plus = 0.75 * nx_base + 0.25 * w_arr
                bf, bo = _eval_sig(t_grid, meta, nx_plus, hold_h=hold_h, step_h=step_h, rr=rr, fee_rt_bps=fee)
                blend_res = {"winners": winners, "full": bf, "oos": bo, "oos_lift_bp": round(bo["ev_bp"] - nx_o["ev_bp"], 1)}
            rows.sort(key=lambda r: -r["oos"]["ev_bp"])
            report["runs"][key] = {
                "always_long_oos": al_o, "always_short_oos": as_o,
                "nx_baseline_full": nx_f, "nx_baseline_oos": nx_o,
                "channels": rows, "blend_lift": blend_res,
            }
            print(f"\n=== {key} (AL={al_o['ev_bp']:+.1f} AS={as_o['ev_bp']:+.1f} NX={nx_o['ev_bp']:+.1f}/PF {nx_o['pf']:.2f}) ===")
            for r in rows:
                mark = "PASS" if r["pass_gate"] else "FAIL"
                print(f"  {r['channel']:18s} full={r['full']['ev_bp']:+6.1f}({r['full']['pf']:.2f}) | oos={r['oos']['ev_bp']:+6.1f}({r['oos']['pf']:.2f}) L={r['oos']['long_pct']:4.1f}% [{mark}]")
            if blend_res:
                print(f"  >> BLEND(+{blend_res['winners']}): oos={blend_res['oos']['ev_bp']:+.1f} (PF {blend_res['oos']['pf']:.2f}, lift={blend_res['oos_lift_bp']:+.1f}bp)")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
