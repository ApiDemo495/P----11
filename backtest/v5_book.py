"""v5 architecture — regime-routed dual-book (mandate §3, REAL_RESULTS §38).

Four pre-declared mechanisms, all fitted ONLY on the IS split by
``backtest/v5_research.py`` (grid -> lock -> ONE clean OOS walk):

  1. High-conviction abstention / cash gate
     gate ∈ {none, breadth>=0.5, conv>=trailP60, strict=conv AND
     expected-move >= 3x round-trip friction}. Conviction =
     breadth x median excess of bulls; percentile is causal
     (trailing 365d).
  2. Multi-timeframe confluence
     mtf: close > SMA50 (fast) AND close > SMA200 (slow) AND
     mom200 > 0 (macro momentum). The mandate's minute-lane stack
     (40/60/130/247) maps to fast/slow/macro at daily resolution —
     the intraday lanes belong to the ladder the six-gate audit
     measured negative-EV, so v5 runs on the daily substrate.
  3. Orthogonal dual-book regime router
     The repo's own physics estimator ``ou_hurst_block`` (DFA Hurst +
     OU half-life, app/advanced.py) runs causally on daily closes:
     trending -> trend sleeve, reverting/dead -> stop-protected
     mean-reversion sleeve (dip below SMA50-1.5*ATR, stop 1.2*ATR,
     target SMA50-at-entry, max hold 60d, close+high/low intrabar
     fills, pessimistic gap handling).
  4. Cross-asset / multi-family consensus
     consensus: >=2 of {price-trend family A, momentum family B,
     vol-state family C} + BTC beta gate (no alt long while BTC is
     below its own SMA50; PAXG exempt as the risk-off leg).

Costs identical to profit_book: 30 bps round trip + 31.2% VDA tax
(average cost, no loss offset, fees not deductible), sells-first,
delist liquidated at last real close, final liquidation taxes
unrealised gains. Trade-level win rate and realized payoff come from
per-position cash accounting (same convention as profit_book).
"""
from __future__ import annotations

import csv
import json
import math
import os
import warnings
from datetime import datetime, timezone

import numpy as np

from app.advanced import ou_hurst_block
from backtest.profit_book import (
    CACHE,
    FEE_RT_BPS,
    TAX_RATE,
    _confirmed_mask,
    _trade_stats,
    _vol_scale,
    _window_hits,
    build_universe,
    trailing_sma,
)

# ── pre-declared mechanics (fixed, NOT swept) ─────────────────────────
SMA_W = 50               # fast leg (v4 parity)
SMA_SLOW = 200           # slow leg for MTF confluence
MOM_MACRO = 200          # macro momentum window (days)
MOM_TOPK = 90            # top-k score window (v4 combo parity)
ATR_W = 20
ATR_MIN_OBS = 10
PHYSICS_W = 20           # ou_hurst_block W (daily bars)
PHYSICS_TAIL = 520       # causal price tail (all used data lives inside)
PHYSICS_WARM = 261       # days of history before physics is defined
MR_DIP_ATR = 1.5         # entry: close < SMA50 - 1.5*ATR20
MR_STOP_ATR = 1.2        # stop: entry - 1.2*ATR20 (payoff 1.5/1.2 = 1.25)
MR_MAX_HOLD = 60         # days
MR_SIZE = 0.25           # fraction of nav per MR position
MR_SLOTS = 2             # concurrent MR positions
CONV_PCT = 60            # conviction gate: trailing-365d percentile
VOL_PCT_LO, VOL_PCT_HI = 20, 90   # vol-state family C band (trailing 365d)
BREADTH_MIN = 0.5
FRICTION_MULT = 3        # strict gate: expected move >= 3x RT friction
DEAD_GATE = 0.6          # physics dead-zone scales trend sleeve (repo gate)

PHYS_CACHE = os.path.join(CACHE, "v5_physics.npz")


# ── universe with high/low (MR intrabar fills) ───────────────────────
def _load_daily_hl(sym: str):
    path = os.path.join(CACHE, f"{sym}_1d.csv")
    days, hi, lo = [], [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            days.append(int(float(row[0])) // 86400)
            hi.append(float(row[2]))
            lo.append(float(row[3]))
    return (np.asarray(days, dtype=np.int64),
            np.asarray(hi, dtype=float), np.asarray(lo, dtype=float))


def build_universe_v5():
    """(names, grid, close, high, low, listed) — close/listed identical
    to profit_book.build_universe; h/l forward-filled inside the listed
    span only (missing internal days become zero-range bars at last
    close: no fabricated range, no phantom stop hits)."""
    names, grid, close, listed, _last = build_universe()
    n = len(grid)
    high = np.full((len(names), n), np.nan)
    low = np.full((len(names), n), np.nan)
    for i, s in enumerate(names):
        d, h, l = _load_daily_hl(s)
        pos = np.searchsorted(grid, d)
        ok = (pos >= 0) & (pos < n) & (grid[np.clip(pos, 0, n - 1)] == d)
        high[i, pos[ok]] = h[ok]
        low[i, pos[ok]] = l[ok]
        idx = np.where(listed[i])[0]
        if not len(idx):
            continue
        first, last = idx[0], idx[-1]
        for mat in (high, low):
            seg = mat[i, first:last + 1]
            ff = np.empty_like(seg)
            prev = np.nan
            for j, v in enumerate(seg):
                if np.isnan(v):
                    ff[j] = prev
                else:
                    prev = v
                    ff[j] = v
            mat[i, first:last + 1] = ff
    return names, grid, close, high, low, listed


# ── causal physics precompute (config-independent, cached) ───────────
def precompute_physics(names, grid, close, listed, force: bool = False):
    """regime/z/hurst per asset per day + market (EW index) regime.

    ou_hurst_block only reads the last ~261 prices / 160 returns, so a
    520-day causal tail is bit-identical to the full-history call.
    Cached at CACHE/v5_physics.npz keyed on (n, syms, end, tail).
    """
    meta = {"n": int(len(grid)), "syms": list(names),
            "end": int(grid[-1]), "tail": PHYSICS_TAIL}
    if not force and os.path.exists(PHYS_CACHE):
        try:
            z = np.load(PHYS_CACHE, allow_pickle=False)
            if json.loads(str(z["meta"])) == meta:
                return {k: z[k] for k in z.files if k != "meta"}
        except Exception:
            pass
    ns, n = len(names), len(grid)
    reg = np.full((ns, n), -1, dtype=np.int8)   # -1 thin,0 rev,1 trend,2 dead
    zh = np.zeros((ns, n))
    hurst = np.full((ns, n), np.nan)
    for i in range(ns):
        row = close[i]
        for t in range(PHYSICS_WARM, n):
            if not listed[i, t]:
                continue
            seg = row[max(0, t - PHYSICS_TAIL + 1):t + 1]
            if not np.isfinite(seg).any() or len(seg) < PHYSICS_WARM:
                continue
            o = ou_hurst_block([float(x) for x in seg], PHYSICS_W)
            reg[i, t] = {"reverting": 0, "trending": 1,
                         "dead-zone": 2}.get(o.get("regime", ""), -1)
            zh[i, t] = o.get("z", 0.0)
            hurst[i, t] = o.get("hurst", np.nan)
    # market EW index (listed coins, equal weight) — the router input
    with np.errstate(invalid="ignore"):
        ew = np.nanmean(np.where(listed, close, np.nan), axis=0)
    ff = np.full(n, np.nan)
    lastv = np.nan
    for t in range(n):
        if np.isfinite(ew[t]):
            lastv = ew[t]
        ff[t] = lastv
    m_reg = np.full(n, -1, dtype=np.int8)
    m_hurst = np.full(n, np.nan)
    for t in range(PHYSICS_WARM, n):
        seg = ff[max(0, t - PHYSICS_TAIL + 1):t + 1]
        if not np.isfinite(seg).any() or len(seg) < PHYSICS_WARM:
            continue
        o = ou_hurst_block([float(x) for x in seg], PHYSICS_W)
        m_reg[t] = {"reverting": 0, "trending": 1,
                    "dead-zone": 2}.get(o.get("regime", ""), -1)
        m_hurst[t] = o.get("hurst", np.nan)
    out = {"reg": reg, "z": zh, "m_reg": m_reg, "m_hurst": m_hurst,
           "meta": np.array(json.dumps(meta))}
    os.makedirs(os.path.dirname(PHYS_CACHE), exist_ok=True)
    np.savez_compressed(PHYS_CACHE, **out)
    return out


def _signals(names, grid, close, high, low, listed):
    """Config-independent daily features (causal)."""
    ns, n = len(names), len(grid)
    sma50 = np.vstack([trailing_sma(close[i], SMA_W) for i in range(ns)])
    sma_slow = np.vstack([trailing_sma(close[i], SMA_SLOW) for i in range(ns)])
    mom_m = np.full((ns, n), np.nan)
    mom_t = np.full((ns, n), np.nan)
    mom_m[:, MOM_MACRO:] = close[:, MOM_MACRO:] / close[:, :-MOM_MACRO] - 1.0
    mom_t[:, MOM_TOPK:] = close[:, MOM_TOPK:] / close[:, :-MOM_TOPK] - 1.0
    # ATR20: trailing mean of true range (needs >= ATR_MIN_OBS obs)
    pc = np.concatenate([np.full((ns, 1), np.nan), close[:, :-1]], axis=1)
    with np.errstate(invalid="ignore"):
        tr = np.fmax(high - low,
                     np.fmax(np.abs(high - pc), np.abs(low - pc)))
    obs = np.isfinite(tr).astype(np.int64)
    trz = np.where(np.isfinite(tr), tr, 0.0)
    csum = np.cumsum(trz, axis=1)
    cnt = np.cumsum(obs, axis=1)
    w = ATR_W
    shift_c = np.concatenate([np.zeros((ns, w)), csum[:, :-w]], axis=1)
    shift_n = np.concatenate([np.zeros((ns, w), dtype=np.int64),
                              cnt[:, :-w]], axis=1)
    sum_w = csum - shift_c
    cnt_w = cnt - shift_n
    with np.errstate(invalid="ignore", divide="ignore"):
        atr = np.where(cnt_w >= ATR_MIN_OBS, sum_w / np.maximum(cnt_w, 1),
                       np.nan)
    # vol-state family C: ATR20/close within trailing-365d [p20, p90]
    vol_pct = atr / np.where(close > 0, close, np.nan)
    vol_ok = np.zeros((ns, n), dtype=bool)
    for i in range(ns):
        for t in range(365, n):
            win = vol_pct[i, t - 365:t]
            win = win[np.isfinite(win)]
            v = vol_pct[i, t]
            if len(win) >= 100 and np.isfinite(v):
                vol_ok[i, t] = (np.percentile(win, VOL_PCT_LO) <= v
                                <= np.percentile(win, VOL_PCT_HI))
    # market breadth + conviction (config-independent)
    with np.errstate(invalid="ignore"):
        has_sma = np.isfinite(sma50) & np.isfinite(close)
        bull = has_sma & (close > sma50)
        n_elig = has_sma.sum(axis=0).astype(float)
        n_bull = bull.sum(axis=0).astype(float)
        breadth = np.where(n_elig > 0, n_bull / np.maximum(n_elig, 1), 0.0)
        excess = np.where(bull, close / np.where(np.isfinite(sma50),
                                                 sma50, np.nan) - 1.0,
                          np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with np.errstate(invalid="ignore"):
                med_ex = np.nanmedian(np.where(np.isfinite(excess), excess,
                                               np.nan), axis=0)
    conv = breadth * np.maximum(np.where(np.isfinite(med_ex), med_ex, 0.0),
                                0.0)
    # per-asset daily returns — input to profit_book._vol_scale (the
    # exact v4 vol-targeting overlay: trailing-30d EW mean-of-returns)
    rets = np.full((ns, n), np.nan)
    rets[:, 1:] = close[:, 1:] / close[:, :-1] - 1.0
    # BTC beta series (BTC above own SMA50)
    btc_idx = list(names).index("BTC") if "BTC" in names else None
    btc_ok = (np.isfinite(sma50[btc_idx])
              & (close[btc_idx] > sma50[btc_idx])) if btc_idx is not None \
        else np.ones(n, dtype=bool)
    return {"sma50": sma50, "sma_slow": sma_slow, "mom_m": mom_m,
            "mom_t": mom_t, "atr": atr, "vol_ok": vol_ok,
            "breadth": breadth, "conv": conv, "btc_ok": btc_ok,
            "rets": rets}


def _trail_pctile(x: np.ndarray, t: int, pct: float, win: int = 365) -> float:
    lo = max(0, t - win)
    w = x[lo:t]
    w = w[np.isfinite(w)]
    if len(w) < 60:
        return -np.inf
    return float(np.percentile(w, pct))


def _month_end_flags(grid: np.ndarray) -> np.ndarray:
    # np.datetime64(int, "M") would read the int as MONTHS — cast via "D"
    months = np.array([np.datetime64(int(g), "D").astype("M8[M]")
                       for g in grid])
    flags = np.zeros(len(grid), dtype=bool)
    flags[:-1] = months[:-1] != months[1:]
    flags[-1] = True
    return flags


# ── the engine ───────────────────────────────────────────────────────
def run_v5(names, grid, close, high, low, listed, sig, phys,
           cfg: dict, start_idx: int = 0, end_idx: int | None = None,
           fee_rt_bps: float = FEE_RT_BPS) -> dict:
    """Dual-book monthly-trend + daily stop-protected mean-reversion.

    cfg: gate, consensus, mtf, router, weighting ("eq"|"topk"), vt.
    Same accounting contract as profit_book.run_book: fresh capital at
    start_idx, decisions at t fill at t+1 close, sells first, avg cost
    without loss offset, delist at last real close.
    """
    gate = cfg.get("gate", "none")
    consensus = bool(cfg.get("consensus", False))
    mtf = bool(cfg.get("mtf", False))
    # router_mode: off    = trend untouched, no MR sleeve
    #              cash   = physics abstention only (reverting -> cash,
    #                       dead/thin -> trend x 0.6), no MR sleeve
    #              full   = abstention + MR sleeve (the router)
    #              overlay= MR sleeve ON TOP of an untouched trend book
    router_mode = cfg.get("router_mode", "off")
    mr_on = router_mode in ("full", "overlay")
    weighting = cfg.get("weighting", "eq")
    vt = cfg.get("vt")
    k_confirm = int(cfg.get("k") or 1)
    fee = fee_rt_bps / 1e4

    ns, n = len(names), len(grid)
    end_idx = n if end_idx is None else end_idx
    is_rebal = _month_end_flags(grid)
    confirmed = _confirmed_mask(close, sig["sma50"], k_confirm)

    sma50, sma_slow = sig["sma50"], sig["sma_slow"]
    mom_m, mom_t, atr = sig["mom_m"], sig["mom_t"], sig["atr"]
    vol_ok, breadth, conv, btc_ok = (sig["vol_ok"], sig["breadth"],
                                     sig["conv"], sig["btc_ok"])
    rets = sig["rets"]
    reg, z = phys["reg"], phys["z"]
    m_reg = phys["m_reg"]

    qty = np.zeros(ns)
    cash = 1.0
    nav = 1.0
    avg_cost = np.zeros(ns)
    nav_series = np.ones(n)
    total_fee = 0.0
    total_tax = 0.0
    trades = 0
    pos_in = np.zeros(ns)
    pos_out = np.zeros(ns)
    roundtrips: list[dict] = []
    mr_meta: list[dict | None] = [None] * ns
    active_months: set[str] = set()

    def _stamp(t: int) -> None:
        active_months.add(
            str(np.datetime64(int(grid[t]), "D").astype("M8[M]")))

    def _record_close(i: int) -> None:
        if pos_in[i] > 1e-12:
            net = (pos_out[i] - pos_in[i]) / pos_in[i]
            roundtrips.append({"sym": names[i], "net": round(net, 6)})
            pos_in[i] = 0.0
            pos_out[i] = 0.0

    def _sell(i: int, px_q: float, q: float, t: int, tag: str) -> None:
        nonlocal cash, total_fee, total_tax, trades
        if not (np.isfinite(px_q) and px_q > 0) or q <= 1e-12:
            return
        proceeds = q * px_q
        f = proceeds * fee
        gain = (px_q - avg_cost[i]) * q
        tax = TAX_RATE * max(gain, 0.0)
        cash += proceeds - f - tax
        total_fee += f
        total_tax += tax
        pos_out[i] += proceeds - f - tax
        qty[i] -= q
        trades += 1
        _stamp(t)
        if qty[i] <= 1e-12:
            qty[i] = 0.0
            avg_cost[i] = 0.0
            _record_close(i)

    def _buy(i: int, px_q: float, q: float, t: int) -> None:
        nonlocal cash, total_fee, trades
        if not (np.isfinite(px_q) and px_q > 0) or q <= 1e-12:
            return
        cost = q * px_q
        f = cost * fee
        if cost + f > cash:
            q = cash / (px_q * (1 + fee)) if cash > 0 else 0.0
            cost = q * px_q
            f = cost * fee
        if q <= 1e-12:
            return
        new_basis = avg_cost[i] * qty[i] + cost
        qty[i] += q
        avg_cost[i] = new_basis / qty[i] if qty[i] > 0 else 0.0
        cash -= cost + f
        pos_in[i] += cost + f
        total_fee += f
        trades += 1
        _stamp(t)

    last_px = np.full(ns, np.nan)
    for i in range(ns):
        j = np.where(np.isfinite(close[i]))[0]
        if len(j):
            last_px[i] = close[i, j[0]]

    pending_trend: np.ndarray | None = None   # weights, decided t
    pending_mr: tuple[int, float] | None = None   # (asset, cash amount)

    def _trend_targets(t: int) -> np.ndarray:
        w = np.zeros(ns)
        avail = listed[:, t] & np.isfinite(close[:, t]) & (close[:, t] > 0)
        bull = avail & np.isfinite(sma50[:, t]) & (close[:, t] > sma50[:, t])
        if mtf:
            bull = (bull
                    & np.isfinite(sma_slow[:, t])
                    & (close[:, t] > sma_slow[:, t])
                    & np.isfinite(mom_m[:, t]) & (mom_m[:, t] > 0))
        if k_confirm > 1:
            bull = bull & confirmed[:, t]
        if consensus:
            famA = bull.copy()
            famB = np.isfinite(mom_m[:, t]) & (mom_m[:, t] > 0)
            famC = vol_ok[:, t]
            agree = famA.astype(np.int8) + famB.astype(np.int8) \
                + famC.astype(np.int8)
            bull = bull & (agree >= 2)
            if not btc_ok[t]:
                for i, s in enumerate(names):
                    if s not in ("BTC", "PAXG"):
                        bull[i] = False
        # MR-managed assets are unavailable to the trend sleeve
        for i in range(ns):
            if mr_meta[i] is not None:
                bull[i] = False
        if gate in ("breadth", "conv", "strict"):
            if breadth[t] < BREADTH_MIN:
                return w
        if gate in ("conv", "strict"):
            if conv[t] < _trail_pctile(conv, t, CONV_PCT):
                return w
        if gate == "strict":
            bulls = np.where(bull)[0]
            if len(bulls):
                moves = atr[bulls, t] / np.where(
                    close[bulls, t] > 0, close[bulls, t], np.nan)
                moves = moves[np.isfinite(moves)]
                med_move = float(np.median(moves)) if len(moves) else 0.0
                if med_move < FRICTION_MULT * fee:
                    return w
        if not bull.any():
            return w
        if weighting == "topk":
            score = np.where(bull, mom_t[:, t], -np.inf)
            order = [i for i in np.argsort(score)[::-1]
                     if np.isfinite(score[i]) and bull[i]]
            chosen = order[:3]
            if chosen:
                for i in chosen:
                    w[i] = 1.0 / len(chosen)
        else:
            w[bull] = 1.0 / bull.sum()
        if vt is not None:
            w = w * _vol_scale(rets, listed, t, vt)   # exact v4 overlay
        return w

    for t in range(1, end_idx):
        # 0) delist liquidation at last real close
        for i in range(ns):
            if qty[i] > 0 and (not listed[i, t]) and np.isfinite(last_px[i]):
                _sell(i, last_px[i], qty[i], t, "delist")
                mr_meta[i] = None
        # 1) mean-reversion exits: intrabar stop/target, pessimistic gaps
        for i in range(ns):
            m = mr_meta[i]
            if m is None or t <= m["entry_t"]:
                continue                        # entered at this close
            if qty[i] <= 0:
                mr_meta[i] = None
                continue
            h, l = high[i, t], low[i, t]
            if not (np.isfinite(h) and np.isfinite(l)):
                continue
            o = close[i, t]                     # daily bar: open ~ prev close
            exited = False
            if l <= m["stop"]:
                # resting stop: gap down through it fills at the open
                fill = o if (np.isfinite(o) and o <= m["stop"]) else m["stop"]
                _sell(i, fill, qty[i], t, "mr_stop")
                exited = True
            elif h >= m["target"]:
                # resting target: pessimistic fill = the limit price
                # (a gap above would fill better; we do not credit it)
                _sell(i, m["target"], qty[i], t, "mr_target")
                exited = True
            elif t - m["entry_t"] >= MR_MAX_HOLD:
                _sell(i, close[i, t], qty[i], t, "mr_timeout")
                exited = True
            if exited:
                mr_meta[i] = None
        # refresh last known prices
        for i in range(ns):
            if listed[i, t] and np.isfinite(close[i, t]):
                last_px[i] = close[i, t]
        # 2) value the book BEFORE today's fills (profit_book convention:
        #    nav recorded pre-trade, pendings sized with this nav;
        #    missing-but-listed days value at last real close, e.g.
        #    PAXG's 3-day tape tail — not at zero)
        val_px = np.where(np.isfinite(close[:, t]), close[:, t], last_px)
        nav = cash + float(np.sum(qty * np.nan_to_num(val_px, nan=0.0)))
        nav_series[t] = nav
        # 3) execute yesterday's decisions at today's close
        if pending_mr is not None:
            i, amount = pending_mr
            px = close[i, t]
            if (qty[i] <= 0 and mr_meta[i] is None and listed[i, t]
                    and np.isfinite(px) and px > 0 and amount > 1e-9):
                q = amount / (px * (1 + fee))
                _buy(i, px, q, t)
                a = atr[i, t] if np.isfinite(atr[i, t]) else 0.0
                mr_meta[i] = {"entry_t": t, "entry_px": px,
                              "stop": px - MR_STOP_ATR * a,
                              "target": sma50[i, t]}
            pending_mr = None
        if pending_trend is not None:
            px = close[:, t]
            targets = pending_trend
            desired = np.where(
                listed[:, t] & (targets > 0),
                targets * nav / np.where(px > 0, px, np.nan), 0.0)
            desired = np.nan_to_num(desired)
            delta = desired - qty
            for i in range(ns):                 # sells first
                if delta[i] < -1e-12 and qty[i] > 0 and np.isfinite(px[i]):
                    _sell(i, px[i], min(qty[i], -delta[i]), t, "trend")
            for i in range(ns):                 # then buys
                if (delta[i] > 1e-12 and listed[i, t]
                        and np.isfinite(px[i]) and px[i] > 0
                        and mr_meta[i] is None):
                    _buy(i, px[i], delta[i], t)
            pending_trend = None
        if t >= end_idx - 1:
            continue
        # 4) daily mean-reversion ENTRY signal (fill tomorrow's close)
        if mr_on and pending_mr is None and m_reg[t] in (0, 2):
            slots = sum(1 for m in mr_meta if m is not None)
            if slots < MR_SLOTS:
                cands = []
                for i in range(ns):
                    if (qty[i] <= 0 and mr_meta[i] is None
                            and listed[i, t] and reg[i, t] == 0
                            and np.isfinite(z[i, t]) and z[i, t] <= -1.5
                            and np.isfinite(close[i, t])
                            and np.isfinite(sma50[i, t])
                            and np.isfinite(atr[i, t])
                            and close[i, t] < sma50[i, t]
                            - MR_DIP_ATR * atr[i, t]):
                        cands.append(i)
                if cands:
                    i = min(cands, key=lambda k: z[k, t])
                    pending_mr = (i, MR_SIZE * nav)
        # 5) month-end trend decision (fill tomorrow's close)
        if is_rebal[t] and t >= start_idx:
            w = _trend_targets(t)
            if router_mode in ("cash", "full"):
                mr_ = m_reg[t]
                if mr_ == 0:            # reverting: trend to cash
                    w = np.zeros(ns)
                elif mr_ in (2, -1):    # dead-zone / thin: physics gate
                    w = w * DEAD_GATE
            pending_trend = w

    # final liquidation (same convention as profit_book)
    px = np.array(close[:, end_idx - 1], dtype=float, copy=True)
    bad = ~np.isfinite(px)
    px[bad] = last_px[bad]
    px = np.nan_to_num(px, nan=0.0)
    final_nav = cash + float(np.sum(qty * px))
    unreal_tax = 0.0
    for i in range(ns):
        if qty[i] > 0:
            gain = (px[i] - avg_cost[i]) * qty[i]
            t_i = TAX_RATE * max(gain, 0.0)
            unreal_tax += t_i
            pos_out[i] += qty[i] * px[i] - t_i
            _record_close(i)

    seg = nav_series[start_idx:end_idx]
    ret = np.diff(seg) / seg[:-1] if len(seg) > 1 else np.array([0.0])
    years = len(seg) / 365.0
    total = float(seg[-1] / seg[0]) if len(seg) and seg[0] > 0 else float("nan")
    cagr = total ** (1 / years) - 1 if years > 0 and total > 0 else float("nan")
    mu, sd = float(np.mean(ret)), float(np.std(ret, ddof=1))
    sharpe = mu / sd * math.sqrt(365.0) if sd > 0 else 0.0
    peak = np.maximum.accumulate(seg)
    mdd = float(np.min(seg / peak - 1.0)) if len(seg) else float("nan")
    liq_total = final_nav - unreal_tax
    months_total = max(
        1, len({str(np.datetime64(int(x), "D").astype("M8[M]"))
                for x in grid[start_idx:end_idx]}))
    return {
        "cfg": dict(cfg),
        "start": str(datetime.fromtimestamp(int(grid[start_idx]) * 86400,
                                            tz=timezone.utc).date()),
        "end": str(datetime.fromtimestamp(int(grid[end_idx - 1]) * 86400,
                                          tz=timezone.utc).date()),
        "days": int(end_idx - start_idx),
        "total_x": round(total, 4),
        "cagr": round(cagr, 4) if cagr == cagr else None,
        "sharpe": round(sharpe, 3),
        "maxdd": round(mdd, 4),
        "fees_paid": round(total_fee, 4),
        "tax_paid_realised": round(total_tax, 4),
        "unrealised_tax_at_liq": round(unreal_tax, 4),
        "net_liquidation_x": round(liq_total, 4),
        "trades": trades,
        "months_active_pct": round(100.0 * len(active_months) / months_total,
                                   1),
        "hits": _window_hits(nav_series, grid, start_idx, end_idx),
        "trade_stats": _trade_stats(roundtrips),
        "_nav": nav_series[start_idx:end_idx].copy(),
        "_roundtrips": roundtrips,
    }
