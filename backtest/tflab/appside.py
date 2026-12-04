"""Contract uplift on the app's OWN published sides.

Answers one question with the shipped engine in the loop:

    holding the DIRECTION fixed (the engine's published call at each bar),
    what does the settled win rate become when the geometry, the payoff at
    which the lane is graded, and the execution horizon come from the
    measurement instead of the current 2:1 / own-window defaults?

The app's side is obtained from ``backtest/predictor.AppPredictor`` (the
real ``PredictionEngine.compute_asset`` path), on a *sampled* set of bars so
a sweep finishes in minutes rather than hours. Sampling is uniform over the
evaluation tape and every table says how many points it used; a cell with
fewer than ``MIN_POINTS`` samples is reported unmeasured.

Run:
    .venv/bin/python -m backtest.tflab.appside --assets BTC,ETH --samples 24
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import core as C
from . import sweep as S

MIN_POINTS = 12


def engine_sides(sym: str, minutes_by_tf: dict[str, float],
                 samples: int | None = None) -> dict[str, dict]:
    """Published sides for a sample of bars, per timeframe.

    Returns ``{tf: {"bars": ints, "side": ints}}``. Needs app + flywire to
    boot; failures are returned as an ``error`` key rather than raised so a
    table can still print what it has.
    """
    import asyncio

    os.environ.setdefault("FEED_MODE", "sim")
    from backtest.data import Bar
    from backtest.predictor import AppPredictor
    from backtest.slice import DataSlice

    d = C.load(sym)
    if d is None:
        return {"error": f"no tape for {sym}"}
    bars = [Bar(t=int(t), o=float(o), h=float(h), l=float(lo), c=float(c),
                v=float(v)) for t, o, h, lo, c, v in
            zip(d["t"], d["o"], d["h"], d["l"], d["c"], d["v"])]
    n = len(bars)
    lo_i = 1200                      # warmup for the longest lookback
    hi_i = n - 3
    step = max(1, (hi_i - lo_i) // (samples or 24))
    idx = list(range(lo_i, hi_i, step))
    pred = AppPredictor()
    pred.boot()
    ds = DataSlice(bars)
    out: dict[str, dict] = {tf: {"bars": [], "side": [], "source": [],
                                 "conf": []} for tf in minutes_by_tf}
    for i in idx:
        try:
            pack = pred.pack(ds.at(i), sym)
        except Exception as exc:                  # pragma: no cover
            out.setdefault("error", f"engine failed at bar {i}: {exc}")
            continue
        for tf in minutes_by_tf:
            r = pack.get(tf) or {}
            s = int(r.get("direction") or 0)
            if s not in (1, -1):
                continue
            out[tf]["bars"].append(i)
            out[tf]["side"].append(s)
            out[tf]["source"].append(str(r.get("direction_source") or "?"))
            out[tf]["conf"].append(float(r.get("confidence") or 0.0))
    return out


def score_sides(d: dict, idx: np.ndarray, side: np.ndarray, W: int,
                sl_bps: np.ndarray, Rm: float, rt_bps: float) -> dict:
    """Settle a fixed set of sides at one geometry/payoff/horizon."""
    keep = idx + W < len(d["c"])
    idx, side, sl_bps = idx[keep], side[keep], sl_bps[keep]
    if len(idx) == 0:
        return {"n": 0, "wr": 0.0, "ev": 0.0}
    ch, cl = S.window_extremes(d, idx, W)
    res = S.evaluate(d, idx, W, side, sl_bps, Rm, rt_bps, ch, cl)
    return res


def uplift(sym: str, sides: dict[str, dict], minutes_by_tf: dict[str, float],
           rt_bps: float) -> dict:
    """Per lane: the shipped contract vs the measured one, same sides."""
    d = C.load(sym)
    vol = S.vol_series(d["c"])
    out = {}
    for tf, rec in sides.items():
        idx = np.asarray(rec["bars"], dtype=np.int64)
        side = np.asarray(rec["side"], dtype=np.int64)
        if len(idx) < MIN_POINTS:
            out[tf] = {"ok": False, "why": f"{len(idx)} sampled calls "
                                           f"< {MIN_POINTS} — unmeasured"}
            continue
        mins = minutes_by_tf[tf]
        shipped = []
        for H, K in ((1, 0.8),):
            if C.sub_bar(mins * H):
                shipped = {"ok": False,
                           "why": (f"{mins:g}-minute lane is sub-bar on the "
                                   f"60-minute tape — the shipped 1x contract "
                                   f"is ungradeable here")}
                break
            W = max(1, C.bars_for(mins * H))
            sl = K * np.sqrt(W) * vol[idx] * 1e4
            ok = np.isfinite(sl) & (sl > 0)
            shipped.append({"H": H, "K": K, "W": W,
                            **score_sides(d, idx[ok], side[ok], W, sl[ok],
                                          2.0, rt_bps)})
        best = None
        grid = []
        for H in S.H_MULTS:
            W = max(1, C.bars_for(mins * H))
            if idx.max() + W >= len(d["c"]):
                continue
            base = np.sqrt(W) * vol[idx] * 1e4
            ok = np.isfinite(base) & (base > 0)
            if ok.sum() < MIN_POINTS:
                continue
            for K in S.K_GRID:
                for Rm in S.R_GRID:
                    r = score_sides(d, idx[ok], side[ok], W, K * base[ok],
                                    Rm, rt_bps)
                    r.update({"H": H, "K": K, "R": Rm, "W": W,
                              "minutes_exec": mins * H})
                    grid.append(r)
        adm = [g for g in grid if g["ev"] > 0]
        pool = adm or grid
        pool.sort(key=lambda g: (-round(g["wr"], 3), -g["ev"], g["cl"]))
        best = pool[0] if pool else None
        out[tf] = {"ok": True, "n": int(len(idx)),
                   "shipped": shipped,
                   "measured": best,
                   "admissible": bool(adm)}
    return out
