"""Extracted from app/engine.py (Part-1 modularisation,2026-12-13).

Cohesive cluster: features. Methods are re-attached
to PredictionEngine by app/engine.py at import time; module-level
globals from app.engine are injected there too (late binding — no
import cycle).
"""
from __future__ import annotations

import math
import time

from . import orderflow
from .config import SYMBOL_ORDER, TIMEFRAMES
from .formulas._helpers import mean as _mean
from .formulas._helpers import std_pop as _std_pop
from .models import FormulaContext
from .formulas.f01_f10 import abs_changes as _abs_changes


def build_ctx(self, symbol: str, tf: str) -> FormulaContext:
    st = self.feed.state(symbol)
    W = TIMEFRAMES[tf]["minutes"]
    now_min = int(time.time() // 60) * 60

    times = list(st.times)
    closes = list(st.closes)
    volumes = list(st.volumes)
    opens = list(st.opens) if st.opens else list(st.closes)
    highs = list(st.highs) if st.highs else list(st.closes)
    lows = list(st.lows) if st.lows else list(st.closes)
    live = st.live_price or (closes[-1] if closes else 0.0)

    if times and times[-1] == now_min:
        closes[-1] = live
        volumes[-1] = max(volumes[-1], st.live_volume)
        highs[-1] = max(highs[-1], st.live_high or live, live)
        lows[-1] = min(lows[-1], st.live_low or live, live)
    else:
        times.append(now_min)
        closes.append(live)
        volumes.append(st.live_volume)
        o_live = st.live_open or (closes[-2] if len(closes) > 1 else live)
        opens.append(o_live)
        highs.append(max(st.live_high or live, live, o_live))
        lows.append(min(st.live_low or live, live, o_live))

    # window slice: exactly the timeframe's duration (W+1 samples)
    sl = slice(-(W + 1), None)
    P, V, T = closes[sl], volumes[sl], times[sl]
    O, H, L = opens[sl], highs[sl], lows[sl]
    # keep live candle fields coherent with the live price
    if len(P) and live:
        H[-1] = max(H[-1], live)
        L[-1] = min(L[-1], live)
    ctx = FormulaContext(
        symbol=symbol,
        tf=tf,
        W=W,
        P=P,
        V=V,
        T=T,
        hist=self.hist,
        others=self.feed.others_aligned(symbol),
        O=O,
        H=H,
        L=L,
        funding=self._funding_series(symbol),
    )
    self._attach_flow(ctx)
    return ctx

def _attach_flow(self, ctx) -> None:
    """Live order-book rings + liquidation flow for F32–F35.

    Cause-6 honesty: with no live feed the rings are empty and the
    flow is None → the formulas read0 and trace.py prints the
    'no live book / no live forceOrder' reason."""
    try:
        ctx.book = self.feed.book_view(ctx.symbol)
    except Exception:
        ctx.book = {"dbi_ring": [], "dev_ring": [],
                    "lambda_ring": [], "latest": {"book": False}}
    try:
        ctx.liq_flow = self.feed.micro_flow(ctx.symbol)
    except Exception:
        ctx.liq_flow = None

def _atr(self, ctx: FormulaContext) -> float:
    if ctx.W_eff < 1:
        return 0.0
    return _mean([abs(x) for x in _abs_changes(ctx.P)])

# ==================================================================
# Part-2 market/brain helpers
# ==================================================================
def _build_market(self, symbol: str) -> dict:
    """Long-context market bundle for brains & emotions (30/60-min stats,
    peer co-movement, order-flow seams).  Cached for 60s — event recomputes
    between GRCs share the same minute's context."""
    now = time.time()
    cached = self._market_cache.get(symbol)
    if cached is not None and now - self._market_cache_ts < 60.0:
        return cached

    def snap(sym: str) -> tuple[list, list, list, list, list]:
        st = self.feed.state(sym)
        return (
            list(st.closes), list(st.volumes), list(st.times),
            list(st.highs) if st.highs else list(st.closes),
            list(st.lows) if st.lows else list(st.closes),
        )

    closes, volumes, times, highs, lows = snap(symbol)
    live = self.feed.prices().get(symbol) or (closes[-1] if closes else 0.0)
    st = self.feed.state(symbol)
    session_open = st.day_open or (closes[0] if closes else live)
    session_high = max([x for x in (highs + closes + [live]) if x] or [live])

    # BTC closes for E10 absorption
    btc_closes = snap("BTC")[0] if "BTC" in SYMBOL_ORDER else closes

    # peer 1-minute returns (last 10 minutes) for HMC/CMP
    peer_series: dict[str, list[float]] = {}
    for sym in SYMBOL_ORDER:
        c = snap(sym)[0]
        peer_series[sym] = [
            (c[i] - c[i - 1]) / c[i - 1]
            for i in range(1, len(c))
            if c[i - 1]
        ]
    k = min(len(v) for v in peer_series.values()) if peer_series else 0
    peer_returns = [
        [peer_series[sym][k - 10 + j] for sym in SYMBOL_ORDER]
        for j in range(10)
    ] if k >= 10 else []

    # order-flow seams (Part 3 exact replacements live in app.orderflow)
    ofti_value = orderflow.ofti(closes, volumes, highs, lows)
    cmp_value = orderflow.cmp_divergence(peer_returns)
    price_rets = peer_series.get(symbol, [])
    corr = orderflow.news_price_corr(
        price_rets[-10:], list(self.news_polarity)[-10:]
    )

    # ── §3 emotion feeds ─────────────────────────────────────────
    # E11 herd synchronization: rolling correlation of this asset's
    # returns vs the peer mean (0.5 = uncorrelated baseline)
    herd_corr = None
    try:
        _mine = price_rets[-30:]
        _peer_means = []
        for j in range(len(price_rets)):
            _vals = [peer_series[s][j] for s in SYMBOL_ORDER
                     if s in peer_series and j < len(peer_series[s])]
            if _vals:
                _peer_means.append(sum(_vals) / len(_vals))
        _pm = _peer_means[-30:]
        _n = min(len(_mine), len(_pm))
        if _n >= 10:
            _a, _b = _mine[-_n:], _pm[-_n:]
            _ma, _mb = sum(_a) / _n, sum(_b) / _n
            _sa = sum((x - _ma) ** 2 for x in _a) ** 0.5
            _sb = sum((x - _mb) ** 2 for x in _b) ** 0.5
            if _sa > 1e-12 and _sb > 1e-12:
                _cov = sum((_a[i] - _ma) * (_b[i] - _mb)
                           for i in range(_n)) / _n
                herd_corr = max(-1.0, min(1.0, _cov / (_sa * _sb)))
    except Exception:
        herd_corr = None

    # E10 whale-vs-retail trade sizes: live WS micro ring first, the
    # fapi aggTrades seed ring next (feed.trade_sizes, 2026-12), the
    # data-lake bridge ring next (engine_ws, 2026-12 mandate), [] when
    # none reached — the honest zero_reason, never a fabricated size.
    trade_sizes: list[float] = []
    try:
        if hasattr(self.feed, "trade_sizes"):
            trade_sizes = list(self.feed.trade_sizes(symbol) or [])
        else:
            trade_sizes = list(
                getattr(self.feed, "micro", None)._qty.get(symbol)  # type: ignore[union-attr]
                 or [])
        if not trade_sizes:
            from . import engine_ws as _ews
            trade_sizes = list(_ews.trade_sizes(symbol) or [])
    except Exception:
        trade_sizes = []

    # E14/E16 headline stamps: newest live item relevant to this asset
    news_last_ts = 0.0
    news_tier = 1.0
    try:
        for it in self.news._live_items():
            if symbol in (it.get("symbols") or ()) or float(
                    it.get("macro_score") or 0) >= 0.6:
                _ts = float(it.get("ts") or 0.0)
                if _ts > news_last_ts:
                    news_last_ts = _ts
                    news_tier = float(1.0 / max(1, int(it.get("tier") or 1)))
    except Exception:
        news_last_ts = 0.0

    try:
        spread_bps = float((self.feed.book_status(symbol) or {})
                           .get("spread_bps") or 0.0)
    except Exception:
        spread_bps = 0.0

    bundle = {
        "closes": closes,
        "volumes": volumes,
        "times": times,
        "ohlc": {"highs": highs, "lows": lows, "closes": closes},
        "live": live,
        "session_open": session_open,
        "session_high": session_high,
        "btc_closes": btc_closes,
        "peer_returns": peer_returns,
        "ofti": ofti_value,
        "cmp_divergence": cmp_value,
        "news_price_corr": corr,
        "herd_corr": herd_corr,
        "trade_sizes": trade_sizes,
        "news_last_ts": news_last_ts,
        "news_tier": news_tier,
        "spread_bps": spread_bps,
    }
    self._market_cache[symbol] = bundle
    self._market_cache_ts = now
    return bundle

def _thing2(self, symbol: str, tf: str, ctx: FormulaContext,
            atr: float, market: dict) -> dict:
    """Per-(asset, timeframe) Thing 2 inputs for the four brain instances."""
    # B1: last 20 returns, z-score normalized
    seg = ctx.P[-21:]
    rets = [
        (seg[i] - seg[i - 1]) / seg[i - 1]
        for i in range(1, len(seg))
    ] if len(seg) > 1 else []
    rets = rets[-20:]
    mu = _mean(rets) if rets else 0.0
    sd = _std_pop(rets) if rets else 0.0
    norm = [((r - mu) / sd if sd > 1e-12 else 0.0) for r in rets]
    while len(norm) < 20:
        norm.insert(0, 0.0)

    # B2: current target distances (previous placement or ATR defaults)
    cyc = self.cycles.get((symbol, tf))
    tp_dist = cyc.tp_dist if (cyc and cyc.tp_dist) else atr * 3.0
    sl_dist = cyc.sl_dist if (cyc and cyc.sl_dist) else atr * 1.0

    # B3: five market-state summary statistics
    w = ctx.P
    lo, hi = (min(w), max(w)) if w else (0.0, 1.0)
    pdi = (w[-1] - lo) / (hi - lo) if hi > lo else 0.5
    vols = ctx.V
    vm = _mean(vols) if vols else 0.0
    vs = _std_pop(vols) if vols else 0.0
    volz = (vols[-1] - vm) / vs if (vols and vs > 1e-12) else 0.0
    moves = [(w[i] - w[i - 6]) for i in range(6, len(w))] if len(w) > 7 else []
    if len(moves) > 1:
        mm, msd = _mean(moves), _std_pop(moves)
        momz = (moves[-1] - mm) / msd if msd > 1e-12 else 0.0
    else:
        momz = 0.0
    mc = market["closes"]
    r50 = (mc[-1] / mc[-51] - 1.0) if len(mc) > 51 else 0.0
    peer = market.get("peer_returns") or []
    agree_fracs = []
    for row in peer:
        vals = [v for v in row if v != 0.0]
        if len(vals) >= 2:
            same = total = 0
            for a in range(len(vals)):
                for b in range(a + 1, len(vals)):
                    total += 1
                    if (vals[a] > 0) == (vals[b] > 0):
                        same += 1
            if total:
                agree_fracs.append(same / total)
    agree = _mean(agree_fracs) if agree_fracs else 0.5
    cc_inputs = [
        pdi,
        math.tanh(volz),
        math.tanh(momz),
        math.tanh(20.0 * r50),
        agree,
    ]

    return {
        "norm_returns20": norm,
        "tp_dist": tp_dist,
        "sl_dist": sl_dist,
        "cc_inputs": cc_inputs,
        "news_value": market.get("news_value", 0.0),
        **self.brains.performance_inputs(),
    }

def _spillover_for(self, symbol: str, tf: str, ctx) -> dict:
    """Cross-asset spillover + thesis-signed reversal for one lane.

    Inputs are the lane's own context (per-TF closes/highs/lows/volume)
    plus the LEADER's 1-minute tape, so the six-hour cross-asset term
    is measured in wall-clock hours regardless of the lane's bar size.
    Degrades to `available=False` rather than guessing.
    """
    try:
        from .config import TIMEFRAMES
        from .spillover import score as _sp_score
        bar_min = float((TIMEFRAMES.get(tf) or {}).get("minutes") or 22)
        closes = list(getattr(ctx, "P", None) or [])
        highs = list(getattr(ctx, "H", None) or [])
        lows = list(getattr(ctx, "L", None) or [])
        vols = list(getattr(ctx, "V", None) or [])
        taker = list(getattr(ctx, "TB", None) or [])
        market = None
        if symbol != "BTC":
            try:
                market = list(self.feed.state("BTC").closes or [])
            except Exception:
                market = None
        return _sp_score(closes, highs, lows, vols, taker,
                         market_closes=market, market="BTC",
                         bar_minutes=bar_min, market_bar_minutes=1.0)
    except Exception as e:  # never let telemetry break a decision
        return {"available": False, "score": 0.0, "direction": 0,
                "coverage": 0.0, "parts": {}, "error": str(e)[:120]}

def _apply_brain4(self, symbol: str, tf: str) -> None:
    """B4 Auto-Learning Controller: omega *= (1 + 0.01 * adj[fid]).

    adj is now the per-formula INPUT-DRIVEN delta of DB-4's DAN blocks
    (the population the input actually reaches). It used to be read off
    DN, which the input never touches, so every adjustment was 0.0 —
    a controller with no output. None = not informative this window.
    """
    adj = self.brain_weight_adj.get((symbol, tf))
    if not adj:
        return
    w = self.cci.get_weights(symbol, tf)
    for fid in list(w.keys()):
        a = adj.get(fid, 0.0)
        if a:
            w[fid] = w[fid] * (1.0 + 0.01 * a)
        w[fid] = max(0.005, min(0.15, w[fid]))
    total = sum(w.values())
    if total > 0:
        for fid in w:
            w[fid] /= total

# ==================================================================
# full computation pass (formulas -> Bgn -> brains/emotion/news/physics -> CCI)
# ==================================================================
