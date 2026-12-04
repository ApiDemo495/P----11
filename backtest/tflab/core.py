"""Tape access + settlement arithmetic for the per-timeframe lab.

Provenance
----------
Bars are real Binance Vision *hourly* klines (the
``CleanData/kline{SYM}USDT.csv`` mirror, 2024-01-01 .. 2026-09-30, zero
gaps). The app itself trades a 1-minute tape; an hourly bar is a coarser
stand-in and every table this package prints says so. A window of ``W``
minutes is a *time* window: on an hourly tape it spans ``W/60`` bars, and a
window shorter than one bar cannot be resolved from that tape at all
(``sub_bar=True``) — those cells are reported unmeasured, never simulated.

Settlement is first-touch with SL winning same-bar ties (the mandate rule)
and a residual sign settlement at the window close (ties are losses, the
ledger's strict-sign rule), exactly like ``backtest/wr_continuous.py``.
"""
from __future__ import annotations

import datetime as _dt
import os

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "cache")
ASSETS = ("BTC", "ETH", "BNB", "SOL", "PAXG")
BAR_MINUTES = 60.0


def _parse(s: str) -> int:
    return int(_dt.datetime.strptime(s, "%Y%m%d%H%M%S")
               .replace(tzinfo=_dt.timezone.utc).timestamp())


def load(sym: str) -> dict | None:
    """Real hourly bars for ``sym`` or None when the mirror has no file."""
    path = os.path.join(CACHE, f"{sym}_1h.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        head = fh.readline().strip().split(",")
        raw = np.loadtxt(fh, delimiter=",", ndmin=2)
    col = {name: i for i, name in enumerate(head)}
    o = raw[:, col["open"]]
    h = raw[:, col["high"]]
    low = raw[:, col["low"]]
    c = raw[:, col["close"]]
    v = raw[:, col["volume"]] if "volume" in col else np.zeros(len(c))
    tbv = (raw[:, col["taker_buy_volume"]]
           if "taker_buy_volume" in col else np.full(len(c), np.nan))
    qv = (raw[:, col["quote_volume"]]
          if "quote_volume" in col else np.zeros(len(c)))
    cnt = raw[:, col["count"]] if "count" in col else np.zeros(len(c))
    # open_time is a 14-digit UTC stamp; parse it in one pass
    times = raw[:, col["open_time"]].astype("int64")
    t = np.array([_parse(str(int(x))) for x in times], dtype="int64")
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = np.diff(t) > 0
    return {"t": t[keep], "o": o[keep], "h": h[keep], "l": low[keep],
            "c": c[keep], "v": v[keep], "tbv": tbv[keep],
            "qv": qv[keep], "cnt": cnt[keep]}


def bars_for(minutes: float) -> int:
    """How many hourly bars a ``minutes`` window spans (0 = sub-bar)."""
    return int(round(float(minutes) / BAR_MINUTES))


def sub_bar(minutes: float) -> bool:
    return float(minutes) < BAR_MINUTES * 0.5


# ───────────────────────────── settlement ──────────────────────────────
def settle(d: dict, i_in: np.ndarray, W: int, side: np.ndarray,
           sl_bps: np.ndarray, tp_bps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised first-touch settlement over ``W`` bars from each entry.

    Returns ``(win, R, kind)`` where ``kind`` is 0=neither (close), 1=SL,
    2=TP. Only entries with ``i_in + W < len`` are valid (caller filters).
    """
    n = len(i_in)
    entry = d["c"][i_in]
    closed = np.zeros(n, dtype=bool)
    won = np.zeros(n, dtype=bool)
    kind = np.zeros(n, dtype=np.int8)
    res = np.zeros(n)
    for k in range(1, W + 1):
        hi = d["h"][i_in + k]
        lo = d["l"][i_in + k]
        long_ = side > 0
        sl_p = entry * (1.0 - sl_bps / 1e4)
        tp_p = entry * (1.0 + tp_bps / 1e4)
        ss_p = entry * (1.0 + sl_bps / 1e4)
        st_p = entry * (1.0 - tp_bps / 1e4)
        hit_sl = np.where(long_, lo <= sl_p, hi >= ss_p)
        hit_tp = np.where(long_, hi >= tp_p, lo <= st_p)
        new_sl = hit_sl & ~closed
        new_tp = hit_tp & ~closed & ~new_sl      # SL wins the same-bar tie
        lost_r = -1.0
        gain_r = tp_bps / np.maximum(sl_bps, 1e-9)
        res = np.where(new_sl, lost_r, np.where(new_tp, gain_r, res))
        kind = np.where(new_sl, 1, np.where(new_tp, 2, kind)).astype(np.int8)
        won = won | new_tp
        closed = closed | new_sl | new_tp
    # residual: sign at the window close (strict; a tie is a loss)
    out_px = d["c"][i_in + W]
    mv = (out_px / entry - 1.0) * side
    resid = np.where(np.abs(mv) < 1e-12, 0.0, mv)
    r_close = resid * (sl_bps / np.maximum(sl_bps, 1e-9))   # in stop units
    r_close = (out_px / entry - 1.0) * side * 1e4 / np.maximum(sl_bps, 1e-9)
    res = np.where(closed, res, r_close)
    won = np.where(closed, won, r_close > 0)
    return won, res, kind


def net_r(res: np.ndarray, sl_bps: np.ndarray, rt_bps: float) -> np.ndarray:
    """Charge the full round trip, expressed in stop units."""
    return res - rt_bps / np.maximum(sl_bps, 1e-9)


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float(max(0.0, (centre - half) / d)),
            float(min(1.0, (centre + half) / d)))


# ─────────────────────── causal (tradable) geometry ────────────────────
def atr_bps(d: dict, lookback: int = 24) -> np.ndarray:
    """ATR over ``lookback`` bars ending at each bar's CLOSE (causal)."""
    hi, lo, cl = d["h"], d["l"], d["c"]
    prev = np.concatenate(([cl[0]], cl[:-1]))
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev), np.abs(lo - prev)))
    out = np.full(len(cl), np.nan)
    csum = np.cumsum(np.concatenate(([0.0], tr)))
    idx = np.arange(len(cl))
    ok = idx >= lookback
    out[ok] = (csum[idx[ok]] - csum[idx[ok] - lookback]) / lookback
    return out / np.maximum(cl, 1e-9) * 1e4


def geometry(d: dict, i_in: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """The LIVE causal stop/target (bps) the app would publish at ``i_in``.

    ``sl = 0.8 · σ_bar · √(W_min / 60)`` — the same diffusion scaling the
    provisional branch of ``app/moves_risk.risk_block`` uses when a window
    is shorter than its tape's bar spacing — with ``σ_bar`` measured from
    the bars that closed BEFORE the entry. Target = 2 × stop (the frozen
    2:1 contract). No future bar is read.
    """
    cl = d["c"]
    r = np.diff(np.log(np.maximum(cl, 1e-9)))
    vol = np.full(len(cl), np.nan)
    idx = np.arange(len(cl))
    L = 120
    c1 = np.cumsum(np.concatenate(([0.0], r)))
    c2 = np.cumsum(np.concatenate(([0.0], r * r)))
    ok = idx >= L + 1
    s1 = np.zeros(len(cl))
    s2 = np.zeros(len(cl))
    s1[ok] = c1[idx[ok] - 1] - c1[idx[ok] - L - 1]
    s2[ok] = c2[idx[ok] - 1] - c2[idx[ok] - L - 1]
    mu = s1 / L
    var = np.maximum(s2 / L - mu * mu, 0.0)
    vol[ok] = np.sqrt(var)
    scale = np.sqrt(max(W, 1) * BAR_MINUTES / BAR_MINUTES)
    sl = 0.8 * vol[i_in] * np.sqrt(max(W, 1)) * 1e4
    sl = np.where(np.isfinite(sl) & (sl > 0), sl, np.nan)
    return sl, 2.0 * sl
