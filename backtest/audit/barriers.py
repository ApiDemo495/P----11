"""[AUDIT HARNESS — NOT LIVE ENGINE] Canonical live barriers live in `app/barriers.py`.
Retained for `backtest/audit/ablation.py` and `backtest/audit/engine.py`.

Triple-barrier execution engine — pessimistic, frictional, horizon-capped.

Execution contract (all enforced programmatically, see ``assert_trade``):

  * signal at bar ``t`` reads only bars ``<= t`` (caller's responsibility;
    this module only ever enters at ``Open[t+1]``),
  * entry at ``Open[t+1]`` — never at the signal bar's own price,
  * a bar crossing BOTH SL and TP settles as an SL loss (pessimistic),
  * round-trip taker fees + volatility-scaled slippage on every trade,
  * R:R strictly in {1.0, 1.3, 1.5, 2.0},
  * leverage sized so a TP win nets ``[+30 %, +100 %]`` of margin and
    ``sl_pct * L <= 0.80`` (liquidation can never fire before the SL),
  * vertical time barrier: ``3x``/``4x`` the native timeframe duration,
    ``8x`` ONLY when the ATR percentile at entry is < 0.25 AND the
    directional drift is intact; force-close at that bar's close.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ── friction (venue = the app's own order path, backtest/data.py) ──────
VENUE_FEE_RT_BPS = 10.0            # Binance USD-M taker/taker (binance_fut)
SLIP_BASE_BPS = {"BTC": 1.0, "ETH": 1.0, "BNB": 2.0, "PAXG": 5.0}

RR_SET = (1.0, 1.3, 1.5, 2.0)
MIN_TP_OVER_RT = 3.5               # TP_distance >= 3.5 x round-trip cost
NET_TARGET_CAP = 0.60              # TP win target (inside [+30 %, +100 %])
SL_MARGIN_LOCK = 0.80              # sl_pct * L must stay <= 80 % of margin
GATE5_LO, GATE5_HI = 0.30, 1.00


def round_trip_frac(symbol: str, vol_scale: float) -> float:
    """Round-trip cost as a fraction of NOTIONAL, vol-scaled slippage."""
    slip = SLIP_BASE_BPS.get(symbol, max(SLIP_BASE_BPS.values()))
    bps = VENUE_FEE_RT_BPS + 2.0 * slip * float(vol_scale)
    return bps / 1e4


@dataclass
class Trade:
    asset: str
    tf: str
    side: int                       # +1 / -1
    signal_idx: int                 # bar t (signal close)
    entry_idx: int                  # bar t+1 (entry open)
    entry_time: int
    entry_price: float
    sl: float
    tp: float
    rr_ratio: float
    sl_pct: float
    tp_pct: float
    leverage: float
    rt_frac: float
    atr_pct: float
    atr_percentile: float
    cap_minutes: float
    exit_idx: int
    exit_time: int
    exit_price: float
    reason: str                     # TP | SL | TIME
    duration_minutes: float
    margin_net: float               # net return on margin after friction
    margin_sl_loss: float           # sl_pct * L (liquidation lock)

    @property
    def is_win(self) -> bool:
        return self.margin_net > 0.0

    @property
    def rr_ok(self) -> bool:
        return self.rr_ratio in RR_SET and self.rr_ratio >= 1.0


def assert_trade(tr: Trade, tf_minutes: float) -> None:
    """GATE 1/4/5/6 assertions on every single trade."""
    # GATE 4 — R:R floor, exact set membership
    assert tr.rr_ratio in RR_SET, f"rr {tr.rr_ratio} not in {RR_SET}"
    assert tr.rr_ratio >= 1.0, "R:R below 1.0:1"
    assert tr.tp_pct / tr.sl_pct >= 1.0 - 1e-9, "geometry R:R < 1"
    # entry strictly AFTER the signal bar
    assert tr.entry_idx == tr.signal_idx + 1, "entry not at Open[t+1]"
    # GATE 5 — winning (TP) orders net inside [+30 %, +100 %]; liquidation lock
    if tr.reason == "TP":
        assert GATE5_LO - 1e-9 <= tr.margin_net <= GATE5_HI + 1e-9, \
            f"TP net {tr.margin_net:.4f} outside [0.30, 1.00]"
    assert tr.margin_sl_loss <= SL_MARGIN_LOCK + 1e-9, \
        f"SL margin loss {tr.margin_sl_loss:.4f} > 0.80 (liquidation risk)"
    # GATE 6 — horizon caps
    hard_cap = 8.0 * tf_minutes
    if tr.atr_percentile < 0.25:
        allowed = hard_cap
    else:
        allowed = 4.0 * tf_minutes          # standard caps are 3x/4x
    assert tr.duration_minutes <= allowed + 1e-9, \
        (f"duration {tr.duration_minutes} min exceeds "
         f"{allowed} (tf={tf_minutes})")
    assert tr.duration_minutes <= hard_cap + 1e-9, "duration exceeds 8x cap"


# ───────────────────────────── causal helpers ──────────────────────────
def atr_series(h: np.ndarray, l: np.ndarray, c: np.ndarray,
               n: int = 14) -> np.ndarray:
    """Simple ATR(n) — backward-looking only (first n-1 bars NaN)."""
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    out = np.full_like(c, np.nan)
    if c.size <= n:
        return out
    cs = np.concatenate(([0.0], np.cumsum(tr)))
    # ATR[i] = mean(TR[i-n+1 .. i]) for i >= n-1
    first = n - 1
    out[first:] = (cs[first + 1:] - cs[:c.size - first]) / n
    out[:first] = np.nan
    return out


def expanding_mean(x: np.ndarray) -> np.ndarray:
    cs = np.concatenate(([0.0], np.cumsum(np.nan_to_num(x))))
    idx = np.arange(1, x.size + 1)
    return cs[1:] / idx


def atr_percentile_series(atr: np.ndarray, window: int = 5000,
                          coarse: int = 100) -> np.ndarray:
    """Causal trailing percentile of ATR, forward-filled on a coarse grid.

    Element i uses only ATR values at indices <= i (the grid point at or
    before i), so no future bar ever enters the 8x-cap decision.
    """
    n = atr.size
    out = np.full(n, 0.5)
    # fill NaN warmup with the first finite value (rank vs itself = mid)
    a = atr.copy()
    first = np.flatnonzero(np.isfinite(a))
    if first.size == 0:
        return out
    a[:first[0]] = a[first[0]]
    idx_nan = ~np.isfinite(a)
    if np.any(idx_nan):
        # backward-fill within warmup only (still causal: warmup precedes)
        last = np.nan
        for i in range(n):
            if np.isfinite(a[i]):
                last = a[i]
            elif np.isfinite(last):
                a[i] = last
    pts = np.arange(0, n, coarse)
    vals = np.empty(pts.size)
    for j, i in enumerate(pts):
        lo = max(0, i - window + 1)
        hist = a[lo:i + 1]
        vals[j] = np.searchsorted(np.sort(hist), a[i]) / hist.size
    out = np.repeat(vals, coarse)[:n]
    return out


# ───────────────────────────── geometry / sizing ───────────────────────
def plan_geometry(atr_pct: float, rr: float, rt_frac: float,
                  noise_floor_pct: float) -> tuple[float, float]:
    """SL/TP distances as fractions of entry price.

    SL = max(ATR-based stop, spread/noise floor, fee-floor for this R:R);
    TP = rr * SL.  The fee floor guarantees TP >= 3.5 x round trip, which
    in turn guarantees a feasible margin sizing (see size_leverage).
    """
    fee_floor = (MIN_TP_OVER_RT * rt_frac) / rr
    sl_pct = max(atr_pct, noise_floor_pct, fee_floor)
    tp_pct = rr * sl_pct
    return sl_pct, tp_pct


def size_leverage(sl_pct: float, tp_pct: float,
                  rt_frac: float) -> tuple[float, float, float]:
    """Volatility-inverse leverage so a TP win nets NET_TARGET in margin.

    Returns (leverage, net_target, sl_margin_loss) with
      * net_target in [0.30, 0.60]  (GATE 5 on TP wins),
      * sl_pct * L <= 0.80          (liquidation lock),
      * sl_pct * L + rt * L <= 0.95 (margin still positive after the
        exit-leg fee, so the SL always completes before any wipeout).
    """
    edge = tp_pct - rt_frac
    assert edge > 0, "TP does not clear the round trip"
    net = min(NET_TARGET_CAP,
              SL_MARGIN_LOCK * edge / sl_pct,
              0.95 * edge / (sl_pct + rt_frac))
    assert net >= GATE5_LO - 1e-9, f"infeasible sizing net={net:.4f}"
    lev = net / edge
    sl_loss = sl_pct * lev
    assert sl_loss <= SL_MARGIN_LOCK + 1e-9, "liquidation lock violated"
    return lev, net, sl_loss


# ───────────────────────────── the engine ──────────────────────────────
@dataclass
class TFConfig:
    """Per-timeframe calibration (independent constants per TF)."""
    tf: str
    tf_minutes: float
    atr_mult: float = 1.0
    noise_floor_pct: float = 0.0
    rr_map: tuple = ()                    # regime-bucket -> rr, IS-calibrated
    cap_mult: int = 3                     # 3 or 4 (standard cap)
    warmup_bars: int = 600


@dataclass
class EngineResult:
    trades: list[Trade] = field(default_factory=list)
    decisions: int = 0
    signal_coverage: float = 1.0          # every bar carries a ±1 signal


def cap_bars_for(tf_minutes: float, bar_minutes: float, cap_mult: int,
                 atr_percentile: float, drift_ok: bool) -> tuple[int, float]:
    """Bars allowed before force-close, and the nominal cap in minutes.

    Standard regimes: ``cap_mult`` x tf_duration (3x or 4x).
    8x ONLY when ATR percentile < 0.25 AND directional drift intact.
    The bar count is FLOORED to the nominal minute cap so granularity
    can only ever tighten the hold — never stretch it.
    """
    std = max(1, int(math.floor(cap_mult * tf_minutes / bar_minutes)))
    hard = max(1, int(math.floor(8.0 * tf_minutes / bar_minutes)))
    if atr_percentile < 0.25 and drift_ok:
        bars = hard
    else:
        bars = std
    return bars, bars * bar_minutes


def segment_ids(t: np.ndarray, bar_minutes: float,
                gap_factor: float = 2.0) -> np.ndarray:
    """Contiguous-data segment id per bar.

    A timestamp jump larger than ``gap_factor`` bar spacings starts a new
    segment.  Positions never span segments: an exchange outage settles
    the position at the last observable close (documented data-integrity
    rule), which is what keeps every hold inside its wall-clock cap.
    """
    n = t.size
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    step = bar_minutes * 60.0
    seg = np.zeros(n, dtype=np.int64)
    if n == 1:
        return seg
    gaps = np.diff(t) > gap_factor * step
    seg[1:] = np.cumsum(gaps)
    return seg


def last_hold_bar(t: np.ndarray, i: int, entry_idx: int, cap_bars: int,
                  cap_minutes: float, bar_minutes: float,
                  seg_end: int) -> int:
    """Last bar index the trade may hold THROUGH (inclusive).

    Bounded by (a) the bar-count cap, (b) the wall-clock cap — the first
    bar whose end-of-bar elapsed time would exceed ``cap_minutes`` is
    excluded — and (c) the end of the contiguous-data segment.
    """
    n = t.size
    k_bar = min(n - 1, i + cap_bars, seg_end - 1)
    # wall-clock: t[k] + bar - t[entry] <= cap_minutes
    # (int needle: a float needle would force numpy to upcast the whole
    #  timestamp array on every call — measured at ~240 ms each)
    limit = int(t[entry_idx]) + int(cap_minutes * 60.0) - int(bar_minutes * 60.0)
    hi = int(np.searchsorted(t, limit, side="right")) - 1
    return max(entry_idx, min(k_bar, hi))


def execute_trade(
    tape_t: np.ndarray,
    tape_o: np.ndarray,
    tape_h: np.ndarray,
    tape_l: np.ndarray,
    tape_c: np.ndarray,
    i: int,
    side: int,
    *,
    asset: str,
    tf: str,
    tf_minutes: float,
    bar_minutes: float,
    atr_pct: np.ndarray,
    atr_pctile: np.ndarray,
    vol_scale: np.ndarray,
    rr: float,
    cfg: TFConfig,
    seg_end: int | None = None,
) -> Trade:
    """One triple-barrier trade from signal bar ``i`` (entry at Open[i+1])."""
    n = tape_t.size
    assert side in (-1, 1)
    assert rr in RR_SET, f"rr {rr} not in {RR_SET}"
    entry_idx = i + 1
    assert entry_idx < n, "no entry bar after the signal"
    entry = float(tape_o[entry_idx])
    assert entry > 0
    a_pct = float(atr_pct[i])
    assert np.isfinite(a_pct) and a_pct > 0, "ATR undefined at entry"
    rt_frac = round_trip_frac(asset, float(vol_scale[i]))
    sl_pct, tp_pct = plan_geometry(float(cfg.atr_mult) * a_pct, rr, rt_frac,
                                   cfg.noise_floor_pct)
    lev, net_t, sl_loss = size_leverage(sl_pct, tp_pct, rt_frac)
    sl = entry * (1.0 - side * sl_pct)
    tp = entry * (1.0 + side * tp_pct)

    # ── vertical time barrier (drift measured on PAST bars only) ───────
    pctl = float(atr_pctile[i])
    lb = max(1, int(round(tf_minutes / bar_minutes)))
    j0 = max(0, i - lb)
    past_drift = float(tape_c[i] - tape_c[j0])
    drift_ok = (side * past_drift) > 0.0
    cap_bars, cap_minutes = cap_bars_for(tf_minutes, bar_minutes,
                                         cfg.cap_mult, pctl, drift_ok)

    # ── scan forward (pessimistic intrabar: SL wins the tie) ───────────
    if seg_end is None:
        seg_end = n
    last_k = last_hold_bar(tape_t, i, entry_idx, cap_bars, cap_minutes,
                           bar_minutes, seg_end)
    exit_idx, exit_price, reason = -1, 0.0, ""
    k = entry_idx
    while k <= last_k:
        op, lo, hi = float(tape_o[k]), float(tape_l[k]), float(tape_h[k])
        if side > 0:
            hit_sl = lo <= sl
            hit_tp = hi >= tp
        else:
            hit_sl = hi >= sl
            hit_tp = lo <= tp
        if hit_sl:
            # a bar that opens beyond the stop fills at the OPEN — worse
            # than the stop price, pessimistic, never kind
            if (side > 0 and op <= sl) or (side < 0 and op >= sl):
                exit_price = op
            else:
                exit_price = sl
            exit_idx, reason = k, "SL"
            break
        if hit_tp:
            exit_price = tp           # gap beyond TP still fills at TP
            exit_idx, reason = k, "TP"
            break
        k += 1
    if reason == "":
        # hard force-close at the cap (or segment-end) bar's close
        exit_idx = last_k
        exit_price = float(tape_c[exit_idx])
        reason = "TIME"
        assert exit_idx >= entry_idx, "zero-length hold"

    duration = (tape_t[exit_idx] + bar_minutes * 60 - tape_t[entry_idx]) / 60.0
    gross = side * (exit_price / entry - 1.0)
    margin_net = gross * lev - rt_frac * lev

    tr = Trade(
        asset=asset, tf=tf, side=side, signal_idx=i,
        entry_idx=entry_idx, entry_time=int(tape_t[entry_idx]),
        entry_price=entry, sl=sl, tp=tp, rr_ratio=rr,
        sl_pct=sl_pct, tp_pct=tp_pct, leverage=lev, rt_frac=rt_frac,
        atr_pct=a_pct, atr_percentile=pctl, cap_minutes=cap_minutes,
        exit_idx=exit_idx, exit_time=int(tape_t[exit_idx]),
        exit_price=exit_price, reason=reason,
        duration_minutes=duration, margin_net=margin_net,
        margin_sl_loss=sl_loss,
    )
    assert_trade(tr, tf_minutes)
    return tr


def run_triple_barrier(
    tape_t: np.ndarray,
    tape_o: np.ndarray,
    tape_h: np.ndarray,
    tape_l: np.ndarray,
    tape_c: np.ndarray,
    signal: np.ndarray,
    *,
    asset: str,
    tf: str,
    tf_minutes: float,
    bar_minutes: float,
    atr_pct: np.ndarray,
    atr_pctile: np.ndarray,
    vol_scale: np.ndarray,
    rr_choice: np.ndarray,
    cfg: TFConfig,
    is_mask: np.ndarray | None = None,
) -> EngineResult:
    """Walk the tape; one non-overlapping position at a time.

    ``signal[i]`` must be in {+1,-1} for EVERY bar i (abstention=False).
    ``rr_choice[i]`` must be one of RR_SET.  Arrays are causal: element
    i may only depend on bars <= i.
    """
    n = tape_t.size
    assert signal.shape == (n,) and np.all(np.isin(signal, (-1, 1))), \
        "signal must be ±1 on every bar (abstention=False)"
    assert np.all(np.isin(np.round(rr_choice, 1),
                          [round(r, 1) for r in RR_SET])), "bad rr grid"

    grid = max(1, int(round(tf_minutes / bar_minutes)))
    seg = segment_ids(tape_t, bar_minutes)
    # segment boundaries (exclusive ends)
    seg_ends = np.flatnonzero(np.diff(seg)) + 1
    seg_bounds = [(0, int(seg_ends[j])) for j in range(seg_ends.size)]
    seg_bounds.append((int(seg_ends[-1]) if seg_ends.size else 0, n))

    res = EngineResult()
    for s0, s1 in seg_bounds:
        if s1 - s0 < cfg.warmup_bars + 2:
            continue                       # segment too short to trade
        i = s0 + cfg.warmup_bars
        if i % grid:
            i += grid - (i % grid)
        while i < s1 - 1:
            side = int(signal[i])
            a_pct = float(atr_pct[i])
            if not np.isfinite(a_pct) or a_pct <= 0:
                i += grid
                continue
            rr = float(np.round(rr_choice[i], 1))
            tr = execute_trade(
                tape_t, tape_o, tape_h, tape_l, tape_c, i, side,
                asset=asset, tf=tf, tf_minutes=tf_minutes,
                bar_minutes=bar_minutes, atr_pct=atr_pct, atr_pctile=atr_pctile,
                vol_scale=vol_scale, rr=rr, cfg=cfg, seg_end=s1,
            )
            res.trades.append(tr)
            res.decisions += 1

            # next decision: first grid point at/after the exit bar,
            # still inside this segment
            nxt = tr.exit_idx
            if nxt % grid:
                nxt += grid - (nxt % grid)
            i = nxt

    # signal coverage: ±1 on every bar by construction (asserted above)
    res.signal_coverage = 1.0
    return res


def summarise(trades: list[Trade], tf_minutes: float) -> dict:
    """Trade statistics in margin units (and R for reference)."""
    if not trades:
        return {"trades": 0}
    nets = np.array([t.margin_net for t in trades])
    wins = nets > 0
    n = len(nets)
    gross_win = float(nets[nets > 0].sum())
    gross_loss = float(-nets[nets < 0].sum())
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
    ev = float(nets.mean())
    sd = float(nets.std(ddof=1)) if n > 1 else 0.0
    tstat = ev / (sd / math.sqrt(n)) if sd > 0 else 0.0
    tp_wins = [t for t in trades if t.reason == "TP"]
    time_wins = [t for t in trades if t.reason == "TIME" and t.margin_net > 0]
    durs = [t.duration_minutes for t in trades]
    return {
        "trades": n,
        "win_rate": float(wins.mean()),
        "net_ev": ev,
        "profit_factor": pf,
        "t_stat": tstat,
        "avg_rr": float(np.mean([t.rr_ratio for t in trades])),
        "min_rr": float(np.min([t.rr_ratio for t in trades])),
        "max_rr": float(np.max([t.rr_ratio for t in trades])),
        "tp_wins": len(tp_wins),
        "tp_win_min": min((t.margin_net for t in tp_wins), default=None),
        "tp_win_max": max((t.margin_net for t in tp_wins), default=None),
        "time_wins": len(time_wins),
        "time_win_min": min((t.margin_net for t in time_wins), default=None),
        "time_win_max": max((t.margin_net for t in time_wins), default=None),
        "max_duration_min": max(durs),
        "max_duration_x_tf": max(durs) / tf_minutes,
        "reasons": {r: sum(1 for t in trades if t.reason == r)
                    for r in ("TP", "SL", "TIME")},
    }
