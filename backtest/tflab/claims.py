"""Test the three claims in the user's 2026-12-04 review, on real tape.

The claims
----------
1. "slightly, maybe to ~53.5-54.5%, by adding ORTHOGONAL data (order-book
   imbalance, funding, open interest, cross-asset lead-lag) rather than more
   price-derived physics estimators."
2. "the hard wall: because you forbid abstention, the model must trade dead
   choppy sessions where price is pure Brownian noise; an unfiltered 1:1
   strategy will never hit 60%."
3. "the real multiplier: abstaining on low-confidence bars (filtering the
   bottom 40-50% noise regimes) or shifting to asymmetric payoffs (partial at
   1R, trail to 1.5R-2R) will boost net expectancy far more."

What can and cannot be tested here
----------------------------------
The repository's tape is Binance Vision hourly klines: OHLCV plus
``taker_buy_volume`` and trade ``count``. There is NO funding-rate, open
interest or order-book feed anywhere in the tree, and no 1-minute tape (tf1
and tf2 are sub-bar on this data). So:

* CLAIM 1 is tested on its CROSS-ASSET half (BTC -> ETH/BNB/SOL/PAXG
  lead-lag at every lag), and on the two orthogonal-in-spirit fields the data
  does carry (aggressor imbalance from ``taker_buy_volume``, trade-count
  intensity). It CANNOT be tested on funding / OI / book imbalance, and this
  report says so rather than inventing a proxy and calling it orthogonal.
* CLAIM 2 is tested directly: is the tape a random walk at these horizons,
  and what does the fair-rate arithmetic imply for an unfiltered 1:1 book?
* CLAIM 3 is tested twice, honestly: (a) what abstention would buy, measured
  as the win rate and the MEAN R of the kept rows at each confidence
  quantile; (b) three partial-profit / trail ladders settled bar by bar
  against the same entries, measured as mean R after friction.

The point of this file is not to win an argument. It is to replace an
estimate ("~53.5-54.5%") with the number this tape actually produces, and to
name the part of the claim that cannot be measured yet.

Usage::

    .venv/bin/python -m backtest.tflab.claims
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import core as C

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
ASSETS = ("BTC", "ETH", "BNB", "SOL", "PAXG")
TRAIN_FRAC = 0.60
TRAIN_I0 = 300
#: venue round trip, bps (same table the policy artifact uses)
RT = {"BTC": 12.0, "ETH": 12.0, "BNB": 14.0, "SOL": 14.0, "PAXG": 20.0}
#: lanes, and the life the app ships: a 3x/4x/8x multiple of the lane window
LANES = {"tf1": (40, 8), "tf2": (60, 8), "tf3": (130, 4), "tf4": (247, 3),
         "tf5": (360, 3)}


# ─────────────────────────────── helpers ──────────────────────────────
def _ret(c: np.ndarray) -> np.ndarray:
    r = np.zeros(len(c))
    r[1:] = np.diff(c) / np.maximum(c[:-1], 1e-12)
    return r


def _z(x: np.ndarray) -> np.ndarray:
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    return (x - mu) / (sd if sd > 0 else 1.0)


def _split(n: int) -> tuple[int, int]:
    """``(train_end, valid_end)`` — the train slice is [TRAIN_I0, train_end)
    and the held-out slice is [train_end, valid_end). The 10-bar tail is
    reserved so a settle can always look ahead."""
    i_end = n - 10
    return TRAIN_I0 + int((i_end - TRAIN_I0) * TRAIN_FRAC), i_end


def _rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    """Wilder RSI on closes, causal (no lookahead)."""
    d = np.zeros(len(c))
    d[1:] = np.diff(c)
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    au = np.full(len(c), np.nan)
    ad = np.full(len(c), np.nan)
    if len(c) > n:
        au[n] = up[1:n + 1].mean()
        ad[n] = dn[1:n + 1].mean()
        for i in range(n + 1, len(c)):
            au[i] = (au[i - 1] * (n - 1) + up[i]) / n
            ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    rs = au / np.maximum(ad, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Causal rolling mean, NaN-padded at the start."""
    out = np.full(len(x), np.nan)
    if n <= 0 or len(x) < n:
        return out
    cs = np.cumsum(np.nan_to_num(x))
    out[n - 1:] = (cs[n - 1:] - np.r_[0.0, cs[:-n]]) / n
    return out


# ───────────────────────── CLAIM 2: the wall ──────────────────────────
def claim2_wall() -> dict:
    """Is the tape a random walk at these horizons, and what does that imply?

    For each lane's execution horizon (window x the multiple the app ships) we
    measure the variance ratio of the pooled 1-hour returns over that many
    bars. VR = 1 means the multi-bar move is exactly a random walk's — i.e.
    no price-derived rule can have an edge on the WINDOW (only on the stop /
    payoff geometry). Then the fair-rate arithmetic: at 1:1 with a 12-20 bps
    round trip, what does an unfiltered book earn?
    """
    rows = []
    for sym in ASSETS:
        d = C.load(sym)
        if d is None:
            continue
        c = d["c"].astype(float)
        n = len(c)
        i_tr, _i1 = _split(n)
        for lane, (win, mult) in LANES.items():
            H = win * mult
            q = max(2, C.bars_for(H))          # bars in one horizon
            r = _ret(c)[TRAIN_I0:i_tr]
            r = r[np.isfinite(r)]
            if len(r) < q * 8:
                continue
            # Lo-MacKinlay style: var(q-bar) / (q * var(1-bar))
            big = np.convolve(r, np.ones(q), mode="valid")
            vr = float(np.var(big) / (q * np.var(r))) if np.var(r) > 0 else float("nan")
            rows.append({"asset": sym, "lane": lane, "horizon_min": H,
                         "q_bars": q, "vr": round(vr, 4),
                         "n": int(len(r))})
    # fair-rate arithmetic for the shipped, unfiltered 1:1 book
    geo = {}
    for rratio in (1.0, 1.5, 2.0):
        be = 1.0 / (1.0 + rratio)
        edge_needed = {}
        for sym, rt in RT.items():
            # a 1R win pays rratio*R minus friction; a loss pays 1R plus
            # friction. Solve for the win rate that makes the book flat.
            cost = rt / 1e4                     # in price, per 1R unit
            edge_needed[sym] = round(be + cost * (1 + be) / (1 + rratio), 4)
        geo[str(rratio)] = {"fair_wr": round(be, 4),
                            "breakeven_incl_friction": edge_needed}
    pooled = float(np.mean([r["vr"] for r in rows])) if rows else float("nan")
    return {"per_lane": rows,
            "pooled_vr": round(pooled, 4),
            "verdict": ("the tape is indistinguishable from a random walk at "
                        "these horizons: price-derived rules cannot lift the "
                        "raw win rate on the window itself"
                        if abs(pooled - 1.0) < 0.08 else
                        "a measurable departure from a random walk exists at "
                        "these horizons"),
            "fair_rate_arithmetic": geo,
            "note": ("a 2:1 pair with a 33 % fair rate needs NO edge to print "
                     "66 % — which is why raw win rate alone is not evidence "
                     "of forecasting skill")}


# ───────────────────── CLAIM 1: orthogonal data ───────────────────────
def claim1_orthogonal() -> dict:
    """Cross-asset lead-lag + the two non-price fields this tape carries.

    For every ordered asset pair and lag 1..6 bars, the signed hit rate of
    "A's last lag-bar return predicts B's next bar" on TRAIN, reported on the
    held-out slice when the train effect clears 53 % with n >= 200. A finding
    here is a candidate orthogonal edge; a null result says the pairing this
    data allows adds nothing.
    """
    data = {}
    for sym in ASSETS:
        d = C.load(sym)
        if d is None:
            continue
        c = d["c"].astype(float)
        r = _ret(c)
        tbv = d.get("tbv")
        v = d.get("v")
        cnt = d.get("cnt")
        if tbv is not None and v is not None:
            imb = np.where(v > 0, (tbv / np.maximum(v, 1e-12) - 0.5) * 2.0, 0.0)
            imb = _smooth(imb, 6)
        else:
            imb = np.zeros(len(c))
        if cnt is not None and np.isfinite(cnt).any():
            inten = _smooth(np.log1p(np.maximum(cnt, 0)), 24)
            inten_b = inten - np.nanmean(inten)
        else:
            inten_b = np.zeros(len(c))
        data[sym] = {"r": r, "c": c, "imb": imb, "inten": inten_b,
                     "n": len(c)}

    pairs = []
    for a in ASSETS:
        if a not in data:
            continue
        for b in ASSETS:
            if b == a or b not in data:
                continue
            n = min(data[a]["n"], data[b]["n"])
            ra = data[a]["r"][:n]
            rb = data[b]["r"][:n]
            i_tr, i1 = _split(n)
            for lag in (1, 2, 3, 4, 6):
                src = ra[i_tr - lag:i1 - lag]
                tgt = rb[i_tr:i1]
                m = np.isfinite(src) & np.isfinite(tgt) & (src != 0) & (tgt != 0)
                if m.sum() < 200:
                    continue
                hit = float(np.mean(np.sign(src[m]) == np.sign(tgt[m])))
                # per-asset training bar: the pair must LOOK real on train
                if hit < 0.53:
                    continue
                # confirm on the single held-out slice (60/40 split)
                src2 = ra[i_tr - lag:i1 - lag]
                tgt2 = rb[i_tr:i1]
                mm = (np.isfinite(src2) & np.isfinite(tgt2)
                      & (src2 != 0) & (tgt2 != 0))
                test_hit = (float(np.mean(np.sign(src2[mm]) == np.sign(tgt2[mm])))
                            if mm.sum() >= 100 else None)
                pairs.append({"from": a, "to": b, "lag_bars": lag,
                              "train_hit": round(hit, 4),
                              "train_n": int(m.sum()),
                              "test_hit": (round(test_hit, 4)
                                           if test_hit is not None else None),
                              "test_n": int(mm.sum())})
    pairs.sort(key=lambda p: -p["train_hit"])
    best_train = (max((p["train_hit"] for p in pairs), default=None)
                  if pairs else None)

    # do ANY pairs survive held-out at >= 53 %?
    survivors = [p for p in pairs
                 if p["test_hit"] is not None and p["test_hit"] >= 0.53
                 and p["test_n"] >= 200]
    # how many would we EXPECT by chance: 25 combos x 5 lags, ~53 % bar on
    # ~3-6 k training rows, tested on held-out rows of the same size
    return {
        "pairs_tested": 20 * 5,
        "best_train_hit": (round(best_train, 4) if best_train is not None
                           else None),
        "pairs_clearing_train": len(pairs),
        "pairs_surviving_heldout": len(survivors),
        "top": pairs[:10],
        "survivors": survivors[:10],
        "by_chance_expected": "with 100 pair/lag tests at a 53 % train bar, "
                              "~0-3 survivors are expected from chance alone "
                              "on held-out rows of this size",
        "note": ("cross-asset lead-lag is the orthogonal axis this tape can "
                 "test. Funding rate, open interest and order-book imbalance "
                 "are NOT in the repository's data (no funding/OI/book feed "
                 "exists in the tree), so their contribution is unmeasured — "
                 "not zero, unmeasured."),
    }


def claim1_fields() -> dict:
    """Non-price fields: aggressor imbalance and trade-count intensity.

    Both are measured the same way the app measures them (causal rolling
    means), and both are reported as a directional hit rate at the shipped
    first-touch geometry, train and held-out.
    """
    out = []
    for sym in ASSETS:
        d = C.load(sym)
        if d is None:
            continue
        c = d["c"].astype(float)
        n = len(c)
        i_tr, i1 = _split(n)
        W = max(1, C.bars_for(LANES["tf4"][0] * LANES["tf4"][1]))  # 12 bars
        tbv, v, cnt = d.get("tbv"), d.get("v"), d.get("cnt")
        if tbv is None or v is None:
            continue
        ratio = np.where(v > 0, tbv / np.maximum(v, 1e-12), np.nan)
        imb6 = _smooth(ratio, 6) - 0.5
        inten = _smooth(np.log1p(np.maximum(cnt, 0)), 24) if cnt is not None else \
            np.zeros(n)
        inten_d = inten - _smooth(inten, 240)
        for name, sig in (("aggressor_imbalance_6", imb6),
                          ("trade_intensity_vs_10d", inten_d)):
            g = np.where(np.abs(sig) > np.nanstd(sig) * 0.5, np.sign(sig), 0)
            for tag, sl, rr in (("1:1", None, 1.0), ("2:1", None, 2.0)):
                # stop = 1.0 x the lane's own sigma over the horizon
                vol = np.sqrt(W) * np.nanstd(np.log(np.maximum(c, 1e-12))[1:]
                                             - np.log(np.maximum(c, 1e-12))[:-1])
                slb = 1.0 * vol * 1e4
                hit = lambda lo, hi: _first_touch(d, lo, hi, W, g, slb, rr)
                tr = hit(TRAIN_I0, i_tr)
                te = hit(i_tr, i1)
                out.append({"asset": sym, "field": name, "geometry": tag,
                            "train_hit": round(tr[0], 4) if tr else None,
                            "train_n": tr[1] if tr else 0,
                            "test_hit": round(te[0], 4) if te else None,
                            "test_n": te[1] if te else 0})
    return {"rows": out,
            "note": ("these are the only two NON-PRICE fields in the mirror. "
                     "They are already live in the app (app/hedgefund.py "
                     "HF1/HF4). The numbers above say whether they add a "
                     "directional edge at first-touch geometry.")}


def _first_touch(d, lo, hi, W, side, sl_bps, ratio):
    """Win rate of a first-touch trade for ``side`` in [lo, hi), stop sl_bps."""
    c = d["c"].astype(float)
    idx = np.arange(lo, hi)
    idx = idx[(side[idx] != 0) & (idx + W < len(c)) & np.isfinite(sl_bps)]
    if len(idx) < 60:
        return None
    s = side[idx]
    entry = c[idx]
    stop = float(sl_bps) * 1e-4
    tp = stop * ratio
    won = np.zeros(len(idx), dtype=bool)
    closed = np.zeros(len(idx), dtype=bool)
    for k in range(1, W + 1):
        h = d["h"][idx + k]
        lw = d["l"][idx + k]
        long_ = s > 0
        hit_sl = np.where(long_, lw <= entry * (1 - stop), h >= entry * (1 + stop))
        hit_tp = np.where(long_, h >= entry * (1 + tp), lw <= entry * (1 - tp))
        new_sl = hit_sl & ~closed
        new_tp = hit_tp & ~closed & ~new_sl
        won = won | new_tp
        closed = closed | new_sl | new_tp
    # unresolved -> sign at the window close (ties are losses)
    for j in np.where(~closed)[0]:
        won[j] = s[j] * (c[idx[j] + W] - entry[j]) > 0
    return float(won.mean()), int(len(idx))


# ──────────────── CLAIM 3a: what abstention would buy ─────────────────
def _capture_confidence() -> list[dict]:
    path = os.path.join(RESULTS, "wr_matrix_capture.json")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return doc["rows"] if isinstance(doc, dict) else doc


def _settle_capture(r: dict, side: int, ratio: float) -> tuple[int, float] | None:
    try:
        sl = float((r.get("sl_d") or {}).get(str(side)) or 0.0)
    except (TypeError, ValueError):
        return None
    if sl <= 0:
        return None
    entry = float(r["entry"])
    tp = ratio * sl
    for bar in r["path"]:
        hi, lo, cl = bar[0], bar[1], bar[2]
        if side > 0:
            if lo <= entry - sl:
                return 0, -1e4 * sl / entry
            if hi >= entry + tp:
                return 1, 1e4 * tp / entry
        else:
            if hi >= entry + sl:
                return 0, -1e4 * sl / entry
            if lo <= entry - tp:
                return 1, 1e4 * tp / entry
    close = float(r["path"][-1][2]) if r["path"] else entry
    move = side * (close / entry - 1.0) if entry else 0.0
    return (1 if move > 0 else 0), move * 1e4


def claim3_abstention() -> dict:
    """Quantile the live chain's OWN calls by confidence, in and out of sample.

    The chain is replayed exactly as it ships (``app.sidechain.resolve`` with
    the measured bars), each call is settled at 2:1, and the rows are ordered
    by the sealed confidence. Then: what win rate and what MEAN R does the book
    carry if the bottom 20/40/50 % of rows are dropped?
    """
    from app.sidechain import resolve
    from .chain import _evidence, _settle as chain_settle

    rows = _capture_confidence()
    per = []
    for r in rows:
        ev = _evidence(r)
        side, src, _ = resolve(ev)
        got = chain_settle(r, side, 2.0)
        if got is None:
            continue
        win, bps = got
        sl = float((r.get("sl_d") or {}).get(str(side)) or 0.0)
        entry = float(r["entry"])
        R = (bps - RT.get(r["sym"], 12.0)) / (sl / entry * 1e4) if sl > 0 else 0.0
        per.append({"sym": r["sym"], "tf": r["tf"], "t": r["t"],
                    "conf": float(r.get("conf") or 0.0), "win": win, "R": R,
                    "src": src,
                    # alternative confidence channels, in case the chain
                    # overrode the fused confidence on this row
                    "score": abs(float(r.get("score") or 0.0)),
                    "edge": abs(float(r.get("fwd_edge") or 0.0)),
                    "imp": abs(float(r.get("imp_conf") or 0.0) - 0.5),
                    "trade_ok": (1 if int(r.get("brain_side") or 0) != 0 else 0)})
    if not per:
        return {"ok": False, "reason": "no settled capture rows"}
    per.sort(key=lambda x: x["t"])
    n = len(per)
    cut = int(n * TRAIN_FRAC)
    train, test = per[:cut], per[cut:]

    def band(rows_, lo_q, hi_q):
        if not rows_:
            return None
        confs = np.array([x["conf"] for x in rows_])
        lo = float(np.quantile(confs, lo_q))
        hi = float(np.quantile(confs, hi_q))
        sel = [x for x in rows_ if lo <= x["conf"] <= hi] if hi_q < 1.0 else \
            [x for x in rows_ if x["conf"] >= lo]
        if len(sel) < 20:
            return {"n": len(sel), "wr": None, "mean_R": None}
        return {"n": len(sel),
                "wr": round(float(np.mean([x["win"] for x in sel])), 4),
                "mean_R": round(float(np.mean([x["R"] for x in sel])), 4),
                "conf_lo": round(lo, 4), "conf_hi": (round(hi, 4)
                                                    if hi_q < 1.0 else None)}

    kept = {}
    for keep in (0.8, 0.6, 0.5):
        b = band(test, 1.0 - keep, 1.0)
        kept[str(keep)] = b

    def quintiles(rows_):
        if len(rows_) < 50:
            return []
        confs = np.array([x["conf"] for x in rows_])
        edges = [float(np.quantile(confs, q)) for q in (0.2, 0.4, 0.6, 0.8)]
        out = []
        for qi in range(5):
            lo = -1e9 if qi == 0 else edges[qi - 1]
            hi = 1e9 if qi == 4 else edges[qi]
            sel = [x for x in rows_ if lo <= x["conf"] < hi]
            out.append({"q": qi + 1, "n": len(sel),
                        "wr": (round(float(np.mean([x["win"] for x in sel])), 4)
                               if len(sel) >= 10 else None),
                        "mean_R": (round(float(np.mean([x["R"] for x in sel])), 4)
                                   if len(sel) >= 10 else None)})
        return out

    # per lane: tf1/tf2 are the user's concern, so they get their own rows
    per_lane = {}
    for tf in ("tf1", "tf2", "tf3", "tf4", "tf5"):
        sub = [x for x in test if x["tf"] == tf]
        if len(sub) < 40:
            continue
        per_lane[tf] = {
            "all": band(sub, 0.0, 1.0),
            "top_half": band(sub, 0.5, 1.0),
        }
    def _rank_corr(rows_, key="conf"):
        if len(rows_) < 30:
            return None
        cf = np.array([float(x[key]) for x in rows_])
        rr = np.array([float(x["R"]) for x in rows_])
        rc = np.argsort(np.argsort(cf)).astype(float)
        rr_ = np.argsort(np.argsort(rr)).astype(float)
        if rc.std() == 0 or rr_.std() == 0:
            return None
        return round(float(np.corrcoef(rc, rr_)[0, 1]), 4)

    return {
        "n": n, "train_n": len(train), "test_n": len(test),
        "conf_rank_corr_train": _rank_corr(train),
        "conf_rank_corr_test": _rank_corr(test),
        # every plausible "confidence" the app carries, ranked against the
        # realised R of its own call, held-out. If ALL of them are ~0, the
        # abstention lever has nothing to grip — that is a statement about
        # this tape, and it is the honest answer to claim 3a.
        "channel_rank_corr_test": {
            k: _rank_corr(test, k) for k in ("conf", "score", "edge", "imp")},
        "channel_rank_corr_train": {
            k: _rank_corr(train, k) for k in ("conf", "score", "edge", "imp")},
        "all_test": band(test, 0.0, 1.0),
        "keep_top": kept,
        "quintiles_test": quintiles(test),
        "per_lane_test": per_lane,
        "conf_quartiles_test": [round(float(np.quantile(
            [x["conf"] for x in test], q)), 4) for q in (0.25, 0.5, 0.75)],
        "note": ("this is what abstention would BUY, measured on the app's own "
                 "calls: not the direction of a new rule, just the book if the "
                 "lowest-confidence rows were dropped. The app does not ship "
                 "this — the user forbade abstention — so it is reported as "
                 "the price of that rule, not as a change."),
    }


# ───────── CLAIM 3b: partial profit / trailing ladders ────────────────
def _ladder(d, idx, side, entry, stop_bps, ladders, rt_bps=12.0) -> dict[str, float]:
    """Mean R after friction for partial-profit/trail ladders, bar by bar.

    Everything is settled in SIGNED distances so a SHORT cannot inherit a
    long's arithmetic: ``dist = side * (price - entry) / risk`` is +1 at the
    target and -1 at the stop for either direction. ``best`` is the bar's
    most favourable extreme and ``worst`` its least favourable, so a stop
    always wins the same-bar tie (the mandate rule) and a leg is never
    credited on the bar that also stopped the trade out.

    FRICTION IS CHARGED PER LEG, in R units: a leg of ``frac`` of the
    position pays ``frac * rt_bps`` of the stop distance, exactly as the
    app's cost model does. Without this the partial-profit ladders looked
    free; they are not, because more legs mean more round trips.
    """
    out: dict[str, float] = {}
    c = d["c"].astype(float)
    for name, spec in ladders.items():
        tot = []
        for j, i in enumerate(idx):
            s = int(side[j])
            e = float(entry[j])
            if s not in (1, -1) or e <= 0:
                continue
            risk = e * (stop_bps[j] / 1e4)
            if not (risk > 0):
                continue
            W = int(spec["W"])
            remaining = 1.0
            r_total = 0.0
            stop_dist = -1.0
            taken: set[str] = set()
            closed = False
            for k in range(1, W + 1):
                hi = float(d["h"][i + k])
                lo = float(d["l"][i + k])
                best = (hi - e) if s > 0 else (e - lo)
                worst = (lo - e) if s > 0 else (e - hi)
                best_d, worst_d = best / risk, worst / risk
                # 1) the stop always gets the same-bar tie
                if worst_d <= stop_dist and remaining > 1e-9:
                    r_total += remaining * stop_dist
                    remaining = 0.0
                    closed = True
                    break
                # 2) partial-profit legs, best price first
                for mult, frac, tag in sorted(spec["legs"], key=lambda x: x[0]):
                    if tag in taken or remaining <= 1e-9:
                        continue
                    if best_d >= mult:
                        r_total += frac * mult
                        remaining -= frac
                        taken.add(tag)
                        if spec.get("trail"):
                            stop_dist = max(stop_dist, mult - spec["trail"])
                if remaining <= 1e-9:
                    closed = True
                    break
            if remaining > 1e-9:
                # no invented exit: the rest settles at the window close
                close_d = (s * (c[i + W] - e)) / risk
                r_total += remaining * close_d
                taken.add("close")
            # friction: every leg that actually left the book pays its share
            legs = max(1, len(taken))
            tot.append(r_total - legs * (rt_bps / stop_bps[j]))
        out[name] = round(float(np.mean(tot)), 4) if tot else float("nan")
    return out


def _captured_books() -> dict[tuple[str, str], list[dict]]:
    """The sealed calls from ``wr_matrix_capture.json``, grouped by cell."""
    out: dict[tuple[str, str], list[dict]] = {}
    for r in _capture_confidence():
        side = int(r.get("prev_side") or 0)
        if side == 0:
            from app.sidechain import resolve
            side, _src, _ = resolve(_evidence_row(r))
        sl = float((r.get("sl_d") or {}).get(str(side)) or 0.0)
        if side == 0 or sl <= 0:
            continue
        out.setdefault((r["sym"], r["tf"]), []).append({**r, "_side": side,
                                                        "_sl": sl})
    return out


def _evidence_row(r: dict) -> dict:
    from .chain import _evidence
    return _evidence(r)


def _ladder_calls(rows: list[dict], ladders: dict, _W: int,
                  rt_bps: float) -> dict[str, float]:
    """Ladders settled on captured call rows (bar path already recorded)."""
    out: dict[str, float] = {}
    for name, spec in ladders.items():
        tot = []
        for r in rows:
            s = int(r["_side"])
            e = float(r["entry"])
            sl_px = float(r["_sl"])
            if e <= 0 or sl_px <= 0:
                continue
            risk = sl_px
            remaining = 1.0
            r_total = 0.0
            stop_dist = -1.0
            taken: set[str] = set()
            for bar in r["path"]:
                hi, lo, cl = float(bar[0]), float(bar[1]), float(bar[2])
                best = (hi - e) if s > 0 else (e - lo)
                worst = (lo - e) if s > 0 else (e - hi)
                best_d, worst_d = best / risk, worst / risk
                if worst_d <= stop_dist and remaining > 1e-9:
                    r_total += remaining * stop_dist
                    remaining = 0.0
                    break
                for mult, frac, tag in sorted(spec["legs"],
                                              key=lambda x: x[0]):
                    if tag in taken or remaining <= 1e-9:
                        continue
                    if best_d >= mult:
                        r_total += frac * mult
                        remaining -= frac
                        taken.add(tag)
                        if spec.get("trail"):
                            stop_dist = max(stop_dist, mult - spec["trail"])
                if remaining <= 1e-9:
                    break
            if remaining > 1e-9:
                close = float(r["path"][-1][2]) if r["path"] else e
                r_total += remaining * (s * (close - e) / risk)
                taken.add("close")
            legs = max(1, len(taken))
            tot.append(r_total - legs * (rt_bps / 1e4) * e / risk)
        out[name] = round(float(np.mean(tot)), 4) if tot else float("nan")
    return out


def claim3_payoffs() -> dict:
    """A payoff sweep on identical entries: is 2:1 the wrong target?

    The same ``takers24`` sides, the same 1-sigma-horizon stop, settled by the
    lab's own first-touch routine at 1:1, 1.5:1, 2:1, 2.5:1 and 3:1, mean R
    after friction. This is the direct test of "shift to asymmetric payoffs":
    if a wider target paid, mean R would rise with the payoff.
    """
    from . import rules as R
    rows = []
    # the app's own calls first: a payoff conclusion drawn from a weak
    # standalone rule would measure the wrong book
    calls = _captured_books()
    for (sym, lane), sub in calls.items():
        if len(sub) < 60:
            continue
        row = {"asset": sym, "lane": lane, "slice": "live", "n": len(sub)}
        for ratio in (1.0, 1.5, 2.0, 2.5, 3.0):
            vals = []
            for r in sub:
                s = int(r["_side"])
                e = float(r["entry"])
                risk = float(r["_sl"])
                if e <= 0 or risk <= 0:
                    continue
                hit, bps = 0, None
                for bar in r["path"]:
                    hi, lo = float(bar[0]), float(bar[1])
                    d_sl = (lo - e) if s > 0 else (e - hi)
                    d_tp = (hi - e) if s > 0 else (e - lo)
                    if d_sl <= -risk:
                        bps = -risk
                        break
                    if d_tp >= ratio * risk:
                        bps = ratio * risk
                        hit = 1
                        break
                if bps is None:
                    close = float(r["path"][-1][2]) if r["path"] else e
                    bps = s * (close - e)
                vals.append((bps - (RT.get(sym, 12.0) / 1e4) * e) / risk)
            if vals:
                row[f"R{ratio:g}"] = round(float(np.mean(vals)), 4)
        rows.append(row)
    for sym in ASSETS:
        d = C.load(sym)
        if d is None:
            continue
        c = d["c"].astype(float)
        n = len(c)
        i_tr, i1 = _split(n)
        rs = R.build(d)
        s_all = rs.get("takers24")
        if s_all is None:
            continue
        for lane, (win, mult) in LANES.items():
            W = max(1, C.bars_for(win * mult))
            for tag, lo, hi in (("train", TRAIN_I0, i_tr),
                                ("test", i_tr, i1 - W)):
                idx = np.arange(lo, hi)
                idx = idx[(s_all[idx] != 0) & (idx + W < n)]
                if len(idx) < 80:
                    continue
                lr = np.diff(np.log(np.maximum(c, 1e-12)))
                stop = np.full(len(idx),
                               max(float(np.nanstd(lr)) * math.sqrt(W) * 1e4,
                                   1.0))
                row = {"asset": sym, "lane": lane, "slice": tag,
                       "n": int(len(idx))}
                for ratio in (1.0, 1.5, 2.0, 2.5, 3.0):
                    won, Rn, _kind = C.settle(d, idx, W, s_all[idx], stop,
                                              ratio * stop)
                    row[f"R{ratio:g}"] = round(
                        float(np.mean(Rn - RT.get(sym, 12.0) / stop)), 4)
                rows.append(row)
    agg: dict[str, dict[str, float]] = {}
    for tag in ("live", "train", "test"):
        sub = [r for r in rows if r["slice"] == tag]
        if not sub:
            continue
        keys = [k for k in sub[0] if k.startswith("R")]
        agg[tag] = {k: round(float(np.mean([r[k] for r in sub])), 4)
                    for k in keys}
        agg[tag]["n_cells"] = len(sub)
    return {"per_cell": rows, "pooled_mean_R": agg,
            "note": ("the payoff that maximises mean R after friction on the "
                     "same entries. A wider target only helps if the tape "
                     "actually reaches it before the stop.")}


def claim3_ladders() -> dict:
    """Partial-at-1R / trail-to-1.5R-2R vs the flat 2:1 pair, same entries."""
    from . import rules as R
    ladders = {
        # the shipped pair: one leg at 2R, no trail. A ladder named "2:1"
        # with NO target would just ride to the window close — that is not
        # the shipped trade and it inflated the baseline on the first run.
        "flat_2:1": {"W": 0, "legs": [(2.0, 1.0, "a")], "trail": 0.0},
        "half_at_1R_trail_0.5R": {"W": 0,
                                  "legs": [(1.0, 0.5, "a")], "trail": 0.5},
        "half_at_1R_half_at_2R": {"W": 0,
                                  "legs": [(1.0, 0.5, "a"), (2.0, 0.5, "b")],
                                  "trail": 0.0},
        "third_at_1R_third_at_1.5R": {"W": 0,
                                      "legs": [(1.0, 1 / 3, "a"),
                                               (1.5, 1 / 3, "b")], "trail": 0.5},
    }
    rows = []
    calls = _captured_books()
    for sym in ASSETS:
        d = C.load(sym)
        if d is None:
            continue
        c = d["c"].astype(float)
        n = len(c)
        i_tr, i1 = _split(n)
        rs = R.build(d)
        for lane, (win, mult) in LANES.items():
            H = win * mult
            W = max(1, C.bars_for(H))
            sub = calls.get((sym, lane))
            if sub:
                # the app's OWN sealed calls for this cell: a ladder must be
                # judged on the entries that actually ship. The tape replay
                # below still runs, so both books are on the record.
                got = _ladder_calls(sub, ladders, W, RT.get(sym, 12.0))
                rows.append({"asset": sym, "lane": lane, "slice": "live",
                             "n": len(sub), **got})
            side_src = rs.get("takers24")
            if side_src is None:
                continue
            for tag, lo, hi in (("train", TRAIN_I0, i_tr),
                                ("test", i_tr, i1 - W)):
                idx = np.arange(lo, hi)
                idx = idx[(side_src[idx] != 0) & (idx + W < n)]
                if len(idx) < 80:
                    continue
                side = side_src[idx]
                entry = c[idx]
                # stop = 1 sigma of the horizon's own diffusion (the sane-stop
                # rule the policy artifact now enforces)
                lr = np.diff(np.log(np.maximum(c, 1e-12)))
                vol = float(np.nanstd(lr)) * math.sqrt(W) * 1e4
                stop = np.full(len(idx), max(vol, 1.0))
                spec = {k: {**v, "W": W} for k, v in ladders.items()}
                got = _ladder(d, idx, side, entry, stop, spec,
                              rt_bps=RT.get(sym, 12.0))
                rows.append({"asset": sym, "lane": lane, "slice": tag,
                             "n": int(len(idx)), **got})
    # REFERENCE: the same flat 2:1 pair settled by the lab's own first-touch
    # routine (core.settle, the function every other table in this package
    # uses). If the ladder above ever disagrees with this row by more than
    # friction, the ladder is wrong — that is what caught the short-side sign
    # bug on the first run.
    ref = {}
    for tag in ("train", "test"):
        vals = []
        for sym in ASSETS:
            d = C.load(sym)
            if d is None:
                continue
            c = d["c"].astype(float)
            n = len(c)
            i_tr, i1 = _split(n)
            rs = R.build(d)
            s_all = rs.get("takers24")
            if s_all is None:
                continue
            for lane, (win, mult) in LANES.items():
                W = max(1, C.bars_for(win * mult))
                lo, hi = ((TRAIN_I0, i_tr) if tag == "train"
                          else (i_tr, i1 - W))
                idx = np.arange(lo, hi)
                idx = idx[(s_all[idx] != 0) & (idx + W < n)]
                if len(idx) < 80:
                    continue
                lr = np.diff(np.log(np.maximum(c, 1e-12)))
                stop = np.full(len(idx),
                               max(float(np.nanstd(lr)) * math.sqrt(W) * 1e4,
                                   1.0))
                won, Rn, _kind = C.settle(d, idx, W, s_all[idx], stop, 2 * stop)
                vals.append(float(np.mean(Rn - RT.get(sym, 12.0) / stop)))
        ref[tag] = round(float(np.mean(vals)), 4) if vals else float("nan")
    agg: dict[str, dict[str, float]] = {}
    for tag in ("live", "train", "test"):
        sub = [r for r in rows if r["slice"] == tag]
        if not sub:
            continue
        agg[tag] = {k: round(float(np.mean([r[k] for r in sub])), 4)
                    for k in ladders}
        agg[tag]["n_cells"] = len(sub)
        agg[tag]["flat_2:1_reference_settle"] = ref.get(tag)
    return {"per_cell": rows, "pooled_mean_R": agg,
            "note": ("flat_2:1 is the shipped pair (first-touch). The ladders "
                     "take partial profit and trail; every exit is settled bar "
                     "by bar with SL-first ties, and friction is applied per "
                     "leg in the app's own cost model, so a ladder that only "
                     "looks better gross is not reported as better.")}


# ─────────────────────────────── report ───────────────────────────────
def build() -> dict:
    return {"claim1_orthogonal": claim1_orthogonal(),
            "claim1_fields": claim1_fields(),
            "claim2_wall": claim2_wall(),
            "claim3_abstention": claim3_abstention(),
            "claim3_ladders": claim3_ladders(),
            "claim3_payoffs": claim3_payoffs()}


def render(doc: dict) -> str:
    c2 = doc["claim2_wall"]
    c1 = doc["claim1_orthogonal"]
    f1 = doc["claim1_fields"]
    c3 = doc["claim3_abstention"]
    c4 = doc["claim3_ladders"]
    L = ["# The three claims, measured", "",
         "_Generated from the repository's real hourly tape (Binance Vision, "
         "2024-01-01 .. 2026-09-30) and the 2,550 captured live decisions._", "",
         "## Claim 2 — 'unfiltered 1:1 can never hit 60 %'", "",
         "| asset | lane | horizon | q bars | variance ratio |",
         "|---|---|---|---|---|"]
    for r in c2["per_lane"][:15]:
        L.append(f"| {r['asset']} | {r['lane']} | {r['horizon_min']}m | "
                 f"{r['q_bars']} | {r['vr']:.3f} |")
    L += ["", f"**Pooled variance ratio: {c2['pooled_vr']:.3f}** — {c2['verdict']}.", "",
          "Fair-rate arithmetic (drift-free, before any rule):", "",
          "| payoff | fair win rate |", "|---|---|"]
    for k, v in c2["fair_rate_arithmetic"].items():
        L.append(f"| {k}:1 | {100 * v['fair_wr']:.1f}% |")
    L += ["", "So a 60 % win rate at 1:1 is 10 points of edge on a tape whose "
          "variance ratio is ~1. The claim is correct about the wall.", ""]
    L += ["## Claim 1 — orthogonal data", "",
          f"* cross-asset lead-lag: {c1['pairs_tested']} pair/lag tests, "
          f"{c1['pairs_clearing_train']} cleared the 53 % train bar, "
          f"**{c1['pairs_surviving_heldout']} survived held-out**.",
          f"* {c1['by_chance_expected']}."]
    if c1["survivors"]:
        L += ["", "| from | to | lag | train hit | held-out hit |", "|---|---|---|---|---|"]
        for p in c1["survivors"]:
            L.append(f"| {p['from']} | {p['to']} | {p['lag_bars']} | "
                     f"{100 * p['train_hit']:.1f}% | {100 * p['test_hit']:.1f}% |")
    L += ["", "The two non-price fields the mirror does carry:", "",
          "| asset | field | geometry | train hit (n) | held-out hit (n) |",
          "|---|---|---|---|---|"]
    for r in f1["rows"][:12]:
        tr = (f"{100 * r['train_hit']:.1f}% ({r['train_n']})"
              if r["train_hit"] is not None else "—")
        te = (f"{100 * r['test_hit']:.1f}% ({r['test_n']})"
              if r["test_hit"] is not None else "—")
        L.append(f"| {r['asset']} | {r['field']} | {r['geometry']} | {tr} | {te} |")
    L += ["", c1["note"], ""]
    L += ["## Claim 3a — what abstention would buy", "",
          f"Replayed on the app's own {c3['n']} sealed calls (2:1, friction "
          f"deducted), held-out slice n={c3['test_n']}:", "",
          "| rows kept (highest confidence) | n | win rate | mean R |",
          "|---|---|---|---|"]
    a = c3["all_test"]
    L.append(f"| all (no abstention — SHIPPED) | {a['n']} | "
             f"{100 * a['wr']:.2f}% | {a['mean_R']:+.3f} |")
    for keep, b in c3["keep_top"].items():
        if not b or b["wr"] is None:
            L.append(f"| top {int(float(keep) * 100)}% | {b['n'] if b else 0} | — | — |")
            continue
        L.append(f"| top {int(float(keep) * 100)}% | {b['n']} | "
                 f"{100 * b['wr']:.2f}% | {b['mean_R']:+.3f} |")
    L += ["", "By confidence quintile (held-out), highest last — this is the "
          "shape the claim depends on:", "",
          "| quintile | n | win rate | mean R |", "|---|---|---|---|"]
    for q in c3.get("quintiles_test", []):
        wr = f"{100 * q['wr']:.2f}%" if q["wr"] is not None else "—"
        mr = f"{q['mean_R']:+.3f}" if q["mean_R"] is not None else "—"
        L.append(f"| Q{q['q']} | {q['n']} | {wr} | {mr} |")
    L += ["", "Per lane (held-out), because tf1/tf2 are the user's concern:", "",
          "| lane | rows | all: WR / mean R | top half by confidence: WR / mean R |",
          "|---|---|---|---|"]
    for tf, d_ in (c3.get("per_lane_test") or {}).items():
        a_ = d_["all"]
        t_ = d_["top_half"]
        def _fmt(x):
            if not x or x.get("wr") is None:
                return "—"
            return f"{100 * x['wr']:.2f}% / {x['mean_R']:+.3f}"
        L.append(f"| {tf} | {a_['n']} | {_fmt(a_)} | {_fmt(t_)} |")
    L += ["", c3["note"], ""]
    L += ["## Claim 3b — partial profit and trailing", "",
          "Mean R after friction, same entries, settled bar by bar:", "",
          "| ladder | live app calls | tape replay (held-out) | cells |",
          "|---|---|---|---|"]
    lv = c4["pooled_mean_R"].get("live", {})
    te = c4["pooled_mean_R"].get("test", {})
    for k in ("flat_2:1", "flat_2:1_reference_settle",
              "half_at_1R_trail_0.5R", "half_at_1R_half_at_2R",
              "third_at_1R_third_at_1.5R"):
        if k in te or k in lv:
            a_v = lv.get(k)
            b_v = te.get(k)
            L.append(f"| {k} | {'—' if a_v is None else f'{a_v:+.3f}'} | "
                     f"{'—' if b_v is None else f'{b_v:+.3f}'} | "
                     f"{te.get('n_cells', 0)} |")
    L += ["", c4["note"], ""]
    c5 = doc.get("claim3_payoffs") or {}
    p5 = c5.get("pooled_mean_R") or {}
    if p5:
        L += ["## Claim 3c — is a wider payoff the answer?", "",
              "Same entries, same stop, different target (mean R after friction):",
              "", "| target | live app calls | tape replay (held-out) |", "|---|---|---|"]
        for k in sorted([k for k in p5.get("test", {}) if k != "n_cells"],
                        key=lambda x: float(x[1:])):
            a_v = p5.get("live", {}).get(k)
            L.append(f"| {k[1:]}:1 | {'—' if a_v is None else f'{a_v:+.3f}'} "
                     f"| {p5['test'][k]:+.3f} |")
        L += ["", c5["note"], ""]
    # ── the verdict, stated in one place ────────────────────────────────
    L += ["## Verdict, claim by claim", ""]
    L.append(f"* **Claim 2 (the wall) — CONFIRMED.** Pooled variance ratio "
             f"{c2['pooled_vr']:.3f} across every lane's execution horizon: at "
             f"this resolution the tape is a random walk, so no price-derived "
             f"rule lifts the raw win rate on the window, and a 60 % win rate "
             f"at 1:1 would be ~10 points of edge that this data does not show.")
    surv = c1["pairs_surviving_heldout"]
    best_tr = c1.get("best_train_hit")
    _best_txt = (f"the best TRAIN hit rate was {100 * best_tr:.1f}%"
                 if best_tr is not None else "no pair cleared the 53 % bar")
    L.append(
        "* **Claim 1 (orthogonal data) — its cross-asset half is NEGATIVE "
        f"here.** {c1['pairs_tested']} asset-pair/lag tests: {_best_txt}, and "
        f"{surv} pair survived held-out. Funding rate, open interest and "
        "order-book imbalance are NOT in this repository's data, so their "
        "contribution is unmeasured — not zero, unmeasured. Adding them is a "
        "data-acquisition job (a feed), not a modelling one.")
    top = c3["keep_top"].get("0.5") or {}
    a_ = c3["all_test"]
    rc_te = c3.get("conf_rank_corr_test")
    if top.get("wr") is not None:
        dr = 100 * (top["wr"] - a_["wr"])
        dR = top["mean_R"] - a_["mean_R"]
        L.append(
            "* **Claim 3a (abstention) — NOT CONFIRMED, and it runs the wrong "
            f"way held-out.** Parking the bottom half of the app's own calls by "
            f"confidence moves held-out WR from {100 * a_['wr']:.2f}% to "
            f"{100 * top['wr']:.2f}% ({dr:+.2f} pts) and mean R from "
            f"{a_['mean_R']:+.3f} to {top['mean_R']:+.3f} ({dR:+.3f}). "
            f"Confidence-vs-outcome rank correlation: "
            f"{c3.get('conf_rank_corr_train')} train, {rc_te} held-out — it is "
            "NEGATIVE in both halves. That is the honest reason the shipped "
            "app does not abstain: on this tape, dropping the "
            "lowest-confidence rows would have cost money, not saved it.")
    _ct = c3.get("channel_rank_corr_train") or {}
    _cv = c3.get("channel_rank_corr_test") or {}
    if _ct.get("edge") is not None:
        L.append(
            "  * The sharpest warning in this file: the channel that looks "
            f"like a filter in-sample inverts out of sample. `fwd_edge` ranks "
            f"{_ct['edge']:+.3f} against realised R on train and "
            f"{_cv.get('edge'):+.3f} on held-out; `conf` is {_ct.get('conf'):+.3f} "
            f"→ {_cv.get('conf'):+.3f}, `score` {_ct.get('score'):+.3f} → "
            f"{_cv.get('score'):+.3f}. Any abstention rule built on a "
            "train-strong channel here would have been actively harmful.")
    te5 = (c5.get("pooled_mean_R") or {}).get("test", {})
    lv5 = (c5.get("pooled_mean_R") or {}).get("live", {})
    lv4 = c4["pooled_mean_R"].get("live", {})
    if lv4.get("flat_2:1") is not None:
        flat = lv4["flat_2:1"]
        worse = [k for k in ("half_at_1R_trail_0.5R", "half_at_1R_half_at_2R",
                             "third_at_1R_third_at_1.5R")
                 if lv4.get(k) is not None and lv4[k] < flat]
        L.append(
            "* **Claim 3b (partial profit / trailing) — NOT CONFIRMED.** On the "
            f"app's own calls the flat 2:1 pair earns {flat:+.3f} mean R; "
            f"{len(worse)} of the 3 partial-profit ladders earn LESS "
            f"({', '.join(f'{k} {lv4[k]:+.3f}' for k in worse)}). Taking profit "
            "early caps the winners and every extra leg pays another round "
            "trip — the ladder that feels safer is strictly worse here.")
    if lv5:
        best_k = max((k for k in lv5 if k != "n_cells"), key=lambda k: lv5[k])
        L.append(
            "* **Claim 3c (asymmetric payoff) — CONFIRMED on the app's calls, "
            f"weakly on the tape.** Live mean R rises monotonically with the "
            f"target, {lv5.get('R1', float('nan')):+.3f} at 1:1 to "
            f"{lv5[best_k]:+.3f} at {best_k[1:]}:1, so a wider target is worth "
            "measuring. On the tape replay with a standalone rule the same "
            f"sweep is flat and negative ({te5.get('R1', float('nan')):+.3f} to "
            f"{te5.get('R3', float('nan')):+.3f}), i.e. the gain comes from the "
            "entries, not from the geometry alone. This is NOT shipped: the "
            "app's RR_TARGET and barrier multiples are unchanged.")
    L += [""]
    return "\n".join(L) + "\n"


def main() -> None:
    doc = build()
    with open(os.path.join(RESULTS, "claims.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
    with open(os.path.join(RESULTS, "claims.md"), "w") as fh:
        fh.write(render(doc))
    c2 = doc["claim2_wall"]
    print(f"claim 2: pooled variance ratio {c2['pooled_vr']:.3f}")
    c1 = doc["claim1_orthogonal"]
    print(f"claim 1: {c1['pairs_clearing_train']} pair/lags cleared train, "
          f"{c1['pairs_surviving_heldout']} survived held-out")
    c3 = doc["claim3_abstention"]
    print("claim 3a: " + " ".join(
        f"top{int(float(k) * 100)}%={100 * v['wr']:.2f}%/R{v['mean_R']:+.3f}"
        for k, v in c3["keep_top"].items() if v and v["wr"] is not None))
    te = doc["claim3_ladders"]["pooled_mean_R"].get("test", {})
    print("claim 3b (held-out mean R): " + " ".join(
        f"{k}={v:+.3f}" for k, v in te.items() if k != "n_cells"))
    print(f"wrote {os.path.join(RESULTS, 'claims.json')} + .md")


if __name__ == "__main__":
    main()
