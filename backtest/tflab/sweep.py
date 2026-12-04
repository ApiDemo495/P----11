"""Per-lane sweep: direction rule x geometry x payoff x execution horizon.

The question this answers, cell by cell (5 assets x 5 lanes), is exactly the
one the board has never answered with a measurement:

    for THIS lane, which (direction rule, stop distance, payoff, execution
    horizon) maximises the settled win rate while keeping expectancy
    positive after the round trip — selected on the first 60 % of the
    timeline and reported on the held-out 40 %?

Constraints that are NOT searchable (they are contract, not preference):

  * payoff R >= 1.0  — the user's 1:1 floor (``tests/test_rr_never_below_one``)
  * a side is always published — no abstention, no skips
  * friction is the measured full round trip of the real order path
  * the execution horizon may extend past the lane's own window by at most
    8x (the user's rule: "3x, or 4x, or 8x depending on the situation")

Everything else — which rule decides, how far the stop sits, which payoff the
lane is graded at, and how far past its own window the trade is allowed to
run — is measured on the tape.
"""
from __future__ import annotations

import numpy as np

from . import core as C
from . import rules as R

#: execution-horizon multipliers, per the user's cap (never more than 8x)
H_MULTS: tuple[int, ...] = (1, 2, 3, 4, 8)
#: stop distance in units of sigma_bar*sqrt(W_bars)  (0.8 = the app's
#: provisional diffusion stop; the grid brackets it)
K_GRID: tuple[float, ...] = (0.5, 0.8, 1.2, 1.8, 2.5)
#: payoff grid — 1.0 is the contract floor, 3.0 the widest tested
R_GRID: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
MIN_TRAIN_N = 200
MIN_TEST_N = 100
TRAIN_FRAC = 0.60


def vol_series(c: np.ndarray, L: int = 120) -> np.ndarray:
    """Causal per-bar log-return sigma (bars BEFORE each index)."""
    r = np.diff(np.log(np.maximum(c, 1e-9)))
    acc = np.concatenate(([0.0], np.cumsum(r)))
    acc2 = np.concatenate(([0.0], np.cumsum(r * r)))
    n = len(c)
    idx = np.arange(n)
    out = np.full(n, np.nan)
    ok = idx >= L + 1
    s1 = acc[idx[ok] - 1] - acc[idx[ok] - L - 1]
    s2 = acc2[idx[ok] - 1] - acc2[idx[ok] - L - 1]
    m = s1 / L
    out[ok] = np.sqrt(np.maximum(s2 / L - m * m, 0.0))
    return out


def window_extremes(d: dict, idx: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative running max-high / min-low over the W bars after entry.

    Shape (len(idx), W): column k holds the extreme over bars 1..k+1. First
    touch of ANY barrier pair is then a comparison against these arrays, so a
    whole (K, R) grid costs one vectorised pass instead of one settlement
    loop per point.
    """
    hi = d["h"][idx[:, None] + np.arange(1, W + 1)[None, :]]
    lo = d["l"][idx[:, None] + np.arange(1, W + 1)[None, :]]
    return np.maximum.accumulate(hi, axis=1), np.minimum.accumulate(lo, axis=1)


def first_touch(entry: np.ndarray, side: np.ndarray, ch: np.ndarray,
                cl: np.ndarray, W: int, sl_bps: np.ndarray,
                tp_bps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(win, R, kind)`` by first touch, SL winning a same-bar tie.

    ``kind``: 0 = neither (settles on the close sign), 1 = SL, 2 = TP.
    """
    long_ = (side > 0)[:, None]
    tp_p = np.where(long_, entry[:, None] * (1 + tp_bps[:, None] / 1e4),
                    entry[:, None] * (1 - tp_bps[:, None] / 1e4))
    sl_p = np.where(long_, entry[:, None] * (1 - sl_bps[:, None] / 1e4),
                    entry[:, None] * (1 + sl_bps[:, None] / 1e4))
    hit_tp = np.where(long_, ch >= tp_p, cl <= tp_p)
    hit_sl = np.where(long_, cl <= sl_p, ch >= sl_p)
    i_tp = np.argmax(hit_tp, axis=1).astype(np.int64)
    has_tp = hit_tp.any(axis=1)
    i_sl = np.argmax(hit_sl, axis=1).astype(np.int64)
    has_sl = hit_sl.any(axis=1)
    i_tp = np.where(has_tp, i_tp, W)
    i_sl = np.where(has_sl, i_sl, W)
    tp_first = has_tp & (i_tp < i_sl)          # strict: a tie goes to the SL
    sl_first = has_sl & (i_sl <= i_tp)
    close_i = np.where(sl_first, i_sl, np.where(tp_first, i_tp, W - 1))
    return tp_first, sl_first, close_i


def evaluate(d: dict, idx: np.ndarray, W: int, side: np.ndarray,
             sl_bps: np.ndarray, Rm: float, rt_bps: float,
             ch: np.ndarray | None = None,
             cl: np.ndarray | None = None) -> dict:
    """Settled statistics for one (rule, geometry, payoff) point."""
    entry = d["c"][idx]
    if ch is None or cl is None:
        ch, cl = window_extremes(d, idx, W)
    tp_first, sl_first, close_i = first_touch(entry, side, ch, cl, W,
                                              sl_bps, Rm * sl_bps)
    close_px = np.take_along_axis(
        d["c"][idx[:, None] + np.arange(1, W + 1)[None, :]], close_i[:, None], 1)[:, 0]
    mov = (close_px / entry - 1.0) * side
    win_close = mov > 0
    win = np.where(tp_first, True, np.where(sl_first, False, win_close))
    r = np.where(tp_first, float(Rm),
                 np.where(sl_first, -1.0,
                          mov * 1e4 / np.maximum(sl_bps, 1e-9)))
    net = r - rt_bps / np.maximum(sl_bps, 1e-9)
    n = len(idx)
    return {"n": int(n), "wr": float(win.mean()) if n else 0.0,
            "ev": float(net.mean()) if n else 0.0,
            "tp": float(tp_first.mean()) if n else 0.0,
            "sl": float(sl_first.mean()) if n else 0.0,
            "cl": float((~(tp_first | sl_first)).mean()) if n else 0.0,
            "mdd": float(np.min(np.cumsum(net))) if n else 0.0}


def select_lane(d: dict, rule_sides: dict[str, np.ndarray], minutes: float,
                rt_bps: float, *, train_frac: float = TRAIN_FRAC,
                rule_names: tuple[str, ...] | None = None,
                h_mults: tuple[int, ...] = H_MULTS,
                max_stop_sigmas: float = 2.0,
                min_r: float = 1.0) -> dict:
    """Walk-forward selection for ONE lane.

    Every rule is also tested INVERTED (``rule+fade``): "the signal points one
    way and the tape paid the other" is a measurement the board should be
    allowed to use, not a footnote. Selection is on the first 60 % of the
    timeline; the held-out 40 % is computed only for the chosen point.
    """
    names = rule_names or R.RULES
    n = len(d["c"])
    vol = vol_series(d["c"])
    i0 = 300
    i1 = n - 10
    if C.sub_bar(minutes):
        return {"ok": False, "why": (f"a {minutes:g}-minute window is shorter "
                                    f"than the 60-minute tape's bar — the "
                                    f"lane cannot be measured on it"),
                "minutes": float(minutes)}
    split = i0 + int((i1 - i0) * train_frac)
    rows: list[dict] = []
    for H in h_mults:
        W = max(1, C.bars_for(minutes * H))
        base_tr = np.arange(i0, split)
        base_tr = base_tr[base_tr + W < n]
        if len(base_tr) < MIN_TRAIN_N:
            continue
        ch_tr, cl_tr = window_extremes(d, base_tr, W)
        vol_tr = np.sqrt(W) * vol[base_tr] * 1e4
        for name in names:
            s0 = rule_sides.get(name)
            if s0 is None:
                continue
            for mul, label in ((1, name), (-1, name + "+fade")):
                s_all = s0 * mul
                pos = np.where(s_all[base_tr] != 0)[0]
                ok = np.isfinite(vol_tr[pos]) & (vol_tr[pos] > 0)
                pos = pos[ok]
                if len(pos) < MIN_TRAIN_N:
                    continue
                itr = base_tr[pos]
                side_tr = s_all[itr]
                cht, clt = ch_tr[pos], cl_tr[pos]
                v = vol_tr[pos]
                for K in K_GRID:
                    for Rm in R_GRID:
                        tr = evaluate(d, itr, W, side_tr, K * v, Rm, rt_bps,
                                      cht, clt)
                        rows.append({"rule": label, "mul": mul, "H": H,
                                     "W_bars": W, "minutes_exec": W * 60.0,
                                     "K": K, "R": Rm, "train": tr})
    if not rows:
        return {"ok": False, "why": "no rule/geometry point had enough "
                                    "windows to be measured",
                "minutes": float(minutes)}
    # ── selection: win rate first, but never a losing book ──────────────
    # A point is admissible only when its TRAIN expectancy after the full
    # round trip is positive. Among admissible points the win rate decides;
    # ties break on expectancy, then on fewer close-settlements (a trade
    # that resolves tells you more than one that times out).
    # ── SANE-STOP CONSTRAINT ────────────────────────────────────────────
    # A stop may not sit further than `max_stop_sigmas` execution-window
    # standard deviations below the entry (K * sqrt(H) <= cap). Without it
    # the win-rate ranking happily picks a 2.5x stop stretched over an 8x
    # horizon — a 14 % stop on a six-hour call: a high win rate bought with
    # risk the user never asked for.
    def _sane(r0):
        return (r0["K"] * float(np.sqrt(r0["H"])) <= max_stop_sigmas + 1e-9
                and r0["R"] >= min_r - 1e-9)
    sane_rows = [r0 for r0 in rows if _sane(r0)]
    adm = [r0 for r0 in sane_rows if r0["train"]["ev"] > 0]
    # The constraint is a CONSTRAINT: when no admissible point exists the
    # fallback still may not pick a stop the user never asked for. Only when
    # the whole grid is insane (thin tape, no dispersion) does the last
    # resort go back to every row — and the record then says so.
    pool = (adm
            or [r0 for r0 in sane_rows if r0["R"] >= min_r - 1e-9]
            or sane_rows
            or rows)
    pool.sort(key=lambda r0: (-round(r0["train"]["wr"], 4),
                              -r0["train"]["ev"], r0["train"]["cl"]))
    best = pool[0]
    W = best["W_bars"]
    base_te = np.arange(split, i1)
    base_te = base_te[base_te + W < n]
    s_all = rule_sides[best["rule"].removesuffix("+fade")] * best["mul"]
    base_te = base_te[s_all[base_te] != 0]
    vol_te = np.sqrt(W) * vol[base_te] * 1e4
    ok = np.isfinite(vol_te) & (vol_te > 0)
    base_te, vol_te = base_te[ok], vol_te[ok]
    ch_te, cl_te = window_extremes(d, base_te, W)
    test = evaluate(d, base_te, W, s_all[base_te], best["K"] * vol_te,
                    best["R"], rt_bps, ch_te, cl_te)
    lo, hi = C.wilson(int(round(test["wr"] * test["n"])), test["n"])
    fair = 1.0 / (1.0 + best["R"])
    top = sorted(rows, key=lambda r0: -r0["train"]["wr"])[:5]

    # ── THE HORIZON GRID (user rule: 3x / 4x / 8x, chosen by situation) ──
    # The user asked whether more time actually helps a lane. The grid holds
    # the CHOSEN rule and geometry fixed and re-measures the held-out win
    # rate at every allowed multiple, so "3x or 4x or 8x" is a measured
    # choice instead of a preference. A multiple the tape cannot resolve
    # (sub-bar lanes at 1x) is recorded as None, never as zero.
    h_grid: dict[str, float | None] = {}
    for Hh in h_mults:
        key = str(Hh)
        if C.sub_bar(minutes * Hh):
            h_grid[key] = None
            continue
        Wh = max(1, C.bars_for(minutes * Hh))
        base_h = np.arange(split, i1)
        base_h = base_h[base_h + Wh < n]
        base_h = base_h[s_all[base_h] != 0]
        vol_h = np.sqrt(Wh) * vol[base_h] * 1e4
        okh = np.isfinite(vol_h) & (vol_h > 0)
        base_h, vol_h = base_h[okh], vol_h[okh]
        if len(base_h) < 30:
            h_grid[key] = None
            continue
        ch_h, cl_h = window_extremes(d, base_h, Wh)
        got = evaluate(d, base_h, Wh, s_all[base_h], best["K"] * vol_h,
                       best["R"], rt_bps, ch_h, cl_h)
        h_grid[key] = (round(got["wr"], 4) if got.get("n") else None)
    return {
        "ok": True, "minutes": float(minutes),
        "chosen": {**{k: best[k] for k in ("rule", "H", "W_bars",
                                          "minutes_exec", "K", "R")},
                   "train": best["train"]},
        "test": {**test, "wilson95": [round(lo, 4), round(hi, 4)],
                 "fair_wr_at_this_payoff": round(fair, 4),
                 "ev_after_round_trip": round(test["ev"], 4),
                 "rt_bps": rt_bps},
        "admissible": bool(adm), "n_points": len(rows),
        "sane_stop": bool(sane_rows), "h_grid": h_grid,
        "train_top": [{"rule": r0["rule"], "H": r0["H"], "K": r0["K"],
                       "R": r0["R"], "mins": r0["minutes_exec"],
                       "wr": round(r0["train"]["wr"], 4),
                       "ev": round(r0["train"]["ev"], 4),
                       "cl": round(r0["train"]["cl"], 4)} for r0 in top],
    }
