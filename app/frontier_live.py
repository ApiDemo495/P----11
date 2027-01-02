"""Live state builders for Phase 9 non-physics frontier confluence & PAXG gold-only signals.

Reads strictly causal trailing bars from gitignored local databases:
  - data/market_store/lake.db (futures_um & spot 1h bars)
  - data/market_store/phase9_ext.db (Deribit DVOL 1h, Bybit linear perp 1h)
  - data/market_store/macro.db (lagged FRED DXY/US10Y/VIX/HY for PAXG only)

PAXG is strictly isolated to `paxg_gold_live_state()` (`market='spot'`,
`venue='spot_generic'`, long-only, badged EXPERIMENTAL PAPER-ONLY).
"""
from __future__ import annotations

import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .alpha_frontier import compute_frontier_bundle
from .gold_only_alpha import gold_macro_score, gold_technical_regime

LAKE_DB = Path("data/market_store/lake.db")
EXT_DB = Path("data/market_store/phase9_ext.db")
MACRO_DB = Path("data/market_store/macro.db")

#: Locked 2021-2024 IS signs for the 4-family orthogonal non-physics confluence
#: (EQWT_COMP_0.5: 2.42 trades/day, +9.41 bp Mkr / +1.41 bp Tkr blind 2025-26 OOS).
FRONTIER_EQWT_DIRS: dict[str, float] = {
    "dvol_chg_24h": 1.0,
    "basis_z": -1.0,
    "sig_levy_area": 1.0,
    "w1_shift": -1.0,
}


def frontier_live_state(symbol: str = "BTC") -> dict[str, Any]:
    """Compute live EQWT_COMP_0.5 reading for one crypto perp (excludes PAXG)."""
    base = symbol.upper().replace("USDT", "")
    if base == "PAXG":
        return {
            "ok": False,
            "symbol": "PAXG",
            "reason": "PAXG is spot_generic gold-only; use /api/paxg/gold-state",
        }
    pair = f"{base}USDT"
    if not LAKE_DB.is_file():
        return {"ok": False, "symbol": base, "reason": "lake.db unavailable"}

    conn = sqlite3.connect(LAKE_DB)
    try:
        rows = conn.execute(
            """SELECT open_time_ms, close, volume, trades, taker_buy_base
               FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 220""",
            (pair,),
        ).fetchall()
        srows = conn.execute(
            """SELECT open_time_ms, close FROM bars
               WHERE symbol=? AND market='spot' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 220""",
            (pair,),
        ).fetchall()
        brows = conn.execute(
            """SELECT open_time_ms, close FROM bars
               WHERE symbol='BTCUSDT' AND market='futures_um' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 220"""
        ).fetchall()
    finally:
        conn.close()

    if len(rows) < 180:
        return {"ok": False, "symbol": base, "reason": f"need >=180 1h bars, got {len(rows)}"}
    rows.reverse()
    arr = np.asarray(rows, dtype=np.float64)
    ts = arr[:, 0].astype(np.int64)
    cl, vol, tr, tb = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    rets = np.zeros_like(cl)
    rets[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12))

    smap = {int(t0): float(c0) for t0, c0 in srows if c0}
    basis = np.array(
        [((cl[k] / smap[int(ts[k])]) - 1.0) * 10_000.0 if int(ts[k]) in smap else 0.0 for k in range(len(ts))],
        dtype=np.float64,
    )

    brows.reverse()
    bmap = {int(t0): float(c0) for t0, c0 in brows if c0}
    bcl = np.array([bmap.get(int(t0), cl[k]) for k, t0 in enumerate(ts)], dtype=np.float64)
    lead_rets = np.zeros_like(bcl)
    lead_rets[1:] = np.log(np.maximum(bcl[1:], 1e-12) / np.maximum(bcl[:-1], 1e-12))

    dvol_arr = None
    bybit_basis = None
    if EXT_DB.is_file():
        ec = sqlite3.connect(EXT_DB)
        try:
            dcur = "ETH" if base == "ETH" else "BTC"
            drows = ec.execute(
                "SELECT open_time_ms, close FROM deribit_dvol WHERE currency=? ORDER BY open_time_ms DESC LIMIT 220",
                (dcur,),
            ).fetchall()
            if len(drows) >= 25:
                dmap = {int(t0): float(v0) for t0, v0 in drows if v0}
                dvol_arr = np.array([dmap.get(int(t0), np.nan) for t0 in ts], dtype=np.float64)
                last = np.nan
                for k in range(len(dvol_arr)):
                    if math.isfinite(float(dvol_arr[k])):
                        last = float(dvol_arr[k])
                    else:
                        dvol_arr[k] = last
            xv_rows = ec.execute(
                "SELECT open_time_ms, close FROM bybit_bars WHERE symbol=? AND interval='60' ORDER BY open_time_ms DESC LIMIT 220",
                (pair,),
            ).fetchall()
            if len(xv_rows) >= 24:
                xmap = {int(t0): float(v0) for t0, v0 in xv_rows if v0}
                bybit_basis = np.array(
                    [((xmap[int(ts[k])] / cl[k]) - 1.0) * 10_000.0 if (int(ts[k]) in xmap and cl[k] > 0) else 0.0 for k in range(len(ts))],
                    dtype=np.float64,
                )
        finally:
            ec.close()

    bundle = compute_frontier_bundle(
        rets=rets,
        leader_rets=lead_rets,
        volumes=vol,
        trades=tr,
        taker_buy_base=tb,
        basis_bps=basis,
        dvol=dvol_arr,
        bybit_basis_bps=bybit_basis,
    )
    # Normalize all 4 orthogonal components to [-1, +1] before equal-weight averaging
    # (prevents raw basis_z z-scores from dominating tanh-bounded Levy/W1 and fractional dvol_chg).
    norm_vals = {
        "dvol_chg_24h": math.tanh(float(bundle["dvol_chg_24h"]) / 0.08),
        "basis_z": math.tanh(float(bundle["basis_z"]) / 2.0),
        "sig_levy_area": float(bundle["sig_levy_area"]),
        "w1_shift": float(bundle["w1_shift"]),
    }
    comp_parts = {
        k: round(sgn * norm_vals[k], 4)
        for k, sgn in FRONTIER_EQWT_DIRS.items()
    }
    comp_score = sum(comp_parts.values()) / len(comp_parts)
    action = "LONG" if comp_score >= 0.25 else ("SHORT" if comp_score <= -0.25 else "WAIT")

    # Step 12A: Live OnlineHedgeMoE + AdaptiveConformalGate (6Y MTM winner:
    # IS +54.4% / Blind OOS +35.4%, PF 1.50 Mkr / 1.38 Tkr, MDD -7.3%, Sh +1.74)
    from .frontier_brains import AdaptiveConformalGate, OnlineHedgeMoE
    moe = OnlineHedgeMoE(n_experts=5, eta=0.10, decay=0.990)
    cg = AdaptiveConformalGate(window=120, alpha=0.25)
    # Warm causally on trailing hourly bars inside window using real close-to-close outcomes
    s_dv_n = float(norm_vals["dvol_chg_24h"]) * FRONTIER_EQWT_DIRS["dvol_chg_24h"]
    s_bs_n = float(norm_vals["basis_z"]) * FRONTIER_EQWT_DIRS["basis_z"]
    s_lv_n = float(norm_vals["sig_levy_area"]) * FRONTIER_EQWT_DIRS["sig_levy_area"]
    s_w1_n = float(norm_vals["w1_shift"]) * FRONTIER_EQWT_DIRS["w1_shift"]
    s_eh_n = 0.0
    try:
        from .emotion_hedge_edge import compute_emotion_hedge_edge
        eh_d = compute_emotion_hedge_edge(base)
        hf_v = ((eh_d.get("signals") or {}).get("H_FUND_FADE_7D") or {}).get("value")
        if hf_v is not None and math.isfinite(float(hf_v)):
            s_eh_n = float(max(-1.0, min(1.0, float(hf_v))))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        s_eh_n = 0.0
    # Warm OnlineHedgeMoE + conformal gate causally on trailing 24h-resolved samples
    rr24 = float(np.mean(np.abs(rets[-24:]))) if rets.size >= 24 else 0.0
    rf144 = float(np.mean(np.abs(rets[-168:-24]))) + 1e-9 if rets.size >= 168 else max(rr24, 1e-9)
    high_vol = rr24 > rf144 * 1.15
    warm_updates = 0
    if rets.size >= 168:
        # Causal trailing window: compute each expert strictly using [:k], then score on [k:k+24]
        fund_map: dict[int, float] = {}
        try:
            fc = sqlite3.connect(LAKE_DB)
            try:
                frows = fc.execute(
                    """SELECT funding_time_ms, rate FROM funding
                       WHERE symbol=? AND market='futures_um'
                       ORDER BY funding_time_ms DESC LIMIT 200""",
                    (pair,),
                ).fetchall()
            finally:
                fc.close()
            frows.reverse()
            if frows:
                # Forward-fill causal funding rate onto bar timestamps
                fi = 0
                cur_f: list[float] = []
                for t0 in ts:
                    ti = int(t0)
                    while fi < len(frows) and int(frows[fi][0]) <= ti:
                        cur_f.append(float(frows[fi][1]))
                        fi += 1
                    if len(cur_f) >= 21:
                        fund_map[ti] = -math.tanh((float(np.mean(cur_f[-21:])) / 0.00025))
                    elif cur_f:
                        fund_map[ti] = -math.tanh((cur_f[-1] / 0.00025))
        except (sqlite3.Error, ValueError, TypeError):
            fund_map = {}

        for k in range(100, rets.size - 24, 12):
            b_k = compute_frontier_bundle(
                rets=rets[: k + 1],
                leader_rets=lead_rets[: k + 1],
                volumes=vol[: k + 1],
                trades=tr[: k + 1],
                taker_buy_base=tb[: k + 1],
                basis_bps=basis[: k + 1],
                dvol=(dvol_arr[: k + 1] if dvol_arr is not None else None),
                bybit_basis_bps=(bybit_basis[: k + 1] if bybit_basis is not None else None),
            )
            xv_k = np.array(
                [
                    FRONTIER_EQWT_DIRS["dvol_chg_24h"] * math.tanh(float(b_k["dvol_chg_24h"]) / 0.08),
                    FRONTIER_EQWT_DIRS["basis_z"] * math.tanh(float(b_k["basis_z"]) / 2.0),
                    FRONTIER_EQWT_DIRS["sig_levy_area"] * float(b_k["sig_levy_area"]),
                    FRONTIER_EQWT_DIRS["w1_shift"] * float(b_k["w1_shift"]),
                    float(fund_map.get(int(ts[k]), 0.0)),
                ],
                dtype=np.float64,
            )
            r24_frac = float(np.sum(rets[k + 1 : k + 25]))
            pred_bp_k = float(moe.predict(xv_k)) * 45.0
            cg.update(pred_bp_k, r24_frac * 10_000.0, abs(float(rets[k])) > rf144 * 1.15)
            moe.update(xv_k, r24_frac)
            warm_updates += 1

    x_live = np.array([s_dv_n, s_bs_n, s_lv_n, s_w1_n, s_eh_n], dtype=np.float64)
    moe_score = float(moe.predict(x_live))
    moe_pred_bp = moe_score * 45.0
    conf_pass = bool(abs(moe_score) >= 0.20 and cg.should_trade(moe_pred_bp, high_vol, min_edge_bp=9.0))
    moe_action = ("LONG" if moe_score > 0 else "SHORT") if conf_pass else "WAIT"
    exp_names = ("dvol_chg_24h", "basis_z", "sig_levy_area", "w1_shift", "funding_fade_7d")
    moe_w = {exp_names[i]: round(float(moe.weights()[i]), 4) for i in range(5)}
    hedge_moe_block: dict[str, Any] = {
        "strategy": "HEDGE_MOE+CONF_H24_SL2.5",
        "status": "PROMOTED (SHADOW + RESEARCH)",
        "score": round(moe_score, 4),
        "pred_bp": round(moe_pred_bp, 2),
        "conformal_pass": conf_pass,
        "high_vol_regime": high_vol,
        "warm_updates": warm_updates,
        "action": moe_action,
        "expert_weights": moe_w,
        "backtest_6y_mtm": "IS +54.4% / OOS +35.4% (PF 1.50 Mkr / 1.38 Tkr, MDD -7.3%, Sh +1.74, 1.0x cap)",
    }

    # Append-only shadow paper-trade journal (deduped by symbol + bar ts_ms)
    try:
        import json as _json
        log_p = Path("data/frontier_shadow_log.jsonl")
        log_p.parent.mkdir(parents=True, exist_ok=True)
        rec_key = f"{base}:{int(ts[-1])}"
        last_line = ""
        if log_p.is_file():
            with log_p.open("rb") as _fh:
                _fh.seek(0, 2)
                sz = _fh.tell()
                _fh.seek(max(0, sz - 512))
                lines = _fh.read().decode("utf-8", "replace").splitlines()
                last_line = lines[-1] if lines else ""
        if rec_key not in last_line:
            with log_p.open("a", encoding="utf-8") as _fh:
                _fh.write(_json.dumps({
                    "key": rec_key, "symbol": base, "as_of_ms": int(ts[-1]),
                    "eqwt_action": action, "eqwt_score": round(comp_score, 4),
                    "moe_action": moe_action, "moe_score": round(moe_score, 4),
                    "conformal_pass": conf_pass, "close": float(cl[-1]),
                }) + "\n")
    except OSError:
        pass

    return {
        "ok": True,
        "symbol": base,
        "strategy": "HEDGE_MOE+CONF_H24_SL2.5",
        "status": "CANDIDATE (FORWARD-TEST)",
        "market": "futures_um",
        "as_of_ms": int(ts[-1]),
        "composite_score": round(comp_score, 4),
        "action": action,
        "components_signed": comp_parts,
        "hedge_moe_conformal": hedge_moe_block,
        "features": bundle,
        "research_note": (
            "6Y 1.0x MTM HEDGE_MOE+CONF_H24_SL2.5: IS +54.4% / Blind OOS n=303, "
            "WR 49.8%, PF 1.50 Mkr (+35.4%, MDD -7.3%, Sh +1.74) / PF 1.38 Tkr (+27.4%)"
        ),
    }


def _macro_pair(conn: sqlite3.Connection, series: str, lb: int) -> tuple[float | None, float | None]:
    rows = conn.execute(
        "SELECT value FROM series_daily WHERE series=? ORDER BY day_ms DESC LIMIT ?",
        (series, lb + 2),
    ).fetchall()
    if len(rows) < lb + 1:
        return (float(rows[0][0]) if rows else None), None
    v1 = float(rows[0][0])
    v0 = float(rows[lb][0])
    if v0 <= 0 or not math.isfinite(v0) or not math.isfinite(v1):
        return (v1 if math.isfinite(v1) else None), None
    return v1, (v1 / v0) - 1.0


def paxg_gold_live_state() -> dict[str, Any]:
    """Dedicated PAXG spot-only gold alpha (NEVER used for crypto perps)."""
    if not LAKE_DB.is_file():
        return {"ok": False, "symbol": "PAXG", "reason": "lake.db unavailable"}

    conn = sqlite3.connect(LAKE_DB)
    try:
        rows = conn.execute(
            """SELECT open_time_ms, high, low, close, volume FROM bars
               WHERE symbol='PAXGUSDT' AND market='spot' AND interval='1h'
               ORDER BY open_time_ms DESC LIMIT 1500"""
        ).fetchall()
    finally:
        conn.close()

    if len(rows) < 1450:
        return {"ok": False, "symbol": "PAXG", "reason": f"need >=1450 1h spot bars, got {len(rows)}"}
    rows.reverse()
    arr = np.asarray(rows, dtype=np.float64)
    ts_last = int(arr[-1, 0])
    utc_hr = datetime.fromtimestamp(ts_last / 1000.0, tz=UTC).hour
    tech = gold_technical_regime(arr[:, 3], arr[:, 1], arr[:, 2], arr[:, 4], utc_hour=utc_hr)

    macro: dict[str, Any] = {"available": False}
    if MACRO_DB.is_file():
        mc = sqlite3.connect(MACRO_DB)
        try:
            _dv, dc = _macro_pair(mc, "dxy_broad", 20)
            _yv, yc = _macro_pair(mc, "us10y_yield", 20)
            vv, vc = _macro_pair(mc, "vix", 5)
            _hv, hc = _macro_pair(mc, "hy_spread", 20)
            macro = {"available": True, **gold_macro_score(dxy_chg_20d=dc, us10y_chg_20d=yc, vix_level=vv, vix_chg_5d=vc, hy_chg_20d=hc)}
        finally:
            mc.close()

    ms = float(macro.get("gold_macro_score", 0.0)) if macro.get("available") else 0.0
    aligned = bool(
        tech.get("ready")
        and tech.get("ma_fast_gt_slow")
        and float(tech.get("r30d", 0.0)) + float(tech.get("r60d", 0.0)) > 0.0
        and float(tech.get("vol_ratio_7d_60d", 9.0)) < 1.8
        and ms > 0.10
    )
    return {
        "ok": True,
        "symbol": "PAXG",
        "strategy": "GOLD_ALL_ALIGNED_336h",
        "badge": "EXPERIMENTAL (PAPER-ONLY)",
        "market": "spot",
        "venue": "spot_generic",
        "long_only": True,
        "as_of_ms": ts_last,
        "action": "LONG_SPOT_CANDIDATE" if aligned else "WAIT_CASH",
        "macro": macro,
        "technical": tech,
        "research_note": (
            "22 bp RT spot, zero funding: GOLD_ALL_ALIGNED 336h IS +14.2 bp (n=27, PF 1.16) "
            "| blind 2025-26 OOS +207.5 bp (n=15, WR 60.0%, PF 3.86, MWR 60.0%). "
            "Small OOS n=15 -> EXPERIMENTAL (PAPER-ONLY)."
        ),
    }
