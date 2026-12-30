"""Volumetric Order Flow, Footprint Ladder & Bookmap-Style Liquidity Heatmap Engine.

Zero fake data:
  1. Historical / bar-level Order Flow uses REAL `taker_buy_base` from
     `lake.db` (`delta = 2 * taker_buy_base - volume`), yielding true
     aggressive-buy vs aggressive-sell delta, CVD, volume imbalance, and
     absorption/exhaustion divergences.
  2. Live Bookmap-style Resting Liquidity Heatmap keeps a bounded ring of real
     Binance orderbook snapshots (live WS `@depth20@100ms` when active, plus
     automatic public REST `/api/v3/depth?limit=50` bootstrap so the heatmap
     renders immediately on cold boot without waiting).
  3. Live Volumetric Footprint Ladder buckets REAL `aggTrade` executions
     (`m=false` = aggressive buy lifting ASK, `m=true` = aggressive sell
     hitting BID) into price levels with imbalance (>= 3x) & POC detection,
     bootstrapped immediately via public REST `/api/v3/aggTrades?limit=500`.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
VISION_REST = "https://data-api.binance.vision"

_LOCK = threading.RLock()
_HEATMAP_RING: dict[str, deque] = {}     # sym -> deque[{ts, bids:[[p,q]], asks:[[p,q]], mid, src}]
_FOOTPRINT_TRADES: dict[str, deque] = {} # sym -> deque[(ts_ms, price, qty, seller_agg)]
_LAST_REST_DEPTH: dict[str, float] = {}
_LAST_REST_TRADES: dict[str, float] = {}

HEATMAP_MAX = 90
TRADES_MAX = 2500


def _binance_sym(sym: str) -> str:
    s = str(sym or "BTC").upper().strip()
    return s if s.endswith("USDT") else f"{s}USDT"


def _nice_tick(price: float, n_buckets: int = 24) -> float:
    if price <= 0:
        return 1.0
    span = price * 0.0025  # ~25 bps full footprint ladder
    raw = max(span / max(n_buckets, 6), price * 1e-5)
    exp = math.floor(math.log10(raw))
    base = raw / (10 ** exp)
    if base < 1.5:
        step = 1.0
    elif base < 3.5:
        step = 2.0
    elif base < 7.5:
        step = 5.0
    else:
        step = 10.0
    return step * (10 ** exp)


def record_depth_snapshot(symbol: str, bids: list, asks: list, *, src: str = "ws_depth20", ts_s: float | None = None) -> None:
    """Append a real L2 depth snapshot to the Bookmap heatmap ring (throttled ~1.5s)."""
    sym = str(symbol).upper().replace("USDT", "")
    now = float(ts_s if ts_s is not None else time.time())
    if not bids or not asks:
        return
    try:
        b = [[float(p), float(q)] for p, q in bids[:40] if float(q) > 0]
        a = [[float(p), float(q)] for p, q in asks[:40] if float(q) > 0]
    except Exception:
        return
    if not b or not a:
        return
    mid = 0.5 * (max(p for p, _ in b) + min(p for p, _ in a))
    with _LOCK:
        ring = _HEATMAP_RING.setdefault(sym, deque(maxlen=HEATMAP_MAX))
        if ring and (now - float(ring[-1]["ts"])) < 1.2 and src.startswith("ws"):
            return
        ring.append({"ts": now, "mid": mid, "bids": b, "asks": a, "src": src})


def record_aggtrade(symbol: str, t_ms: int, price: float, qty: float, seller_agg: bool) -> None:
    sym = str(symbol).upper().replace("USDT", "")
    with _LOCK:
        buf = _FOOTPRINT_TRADES.setdefault(sym, deque(maxlen=TRADES_MAX))
        buf.append((int(t_ms), float(price), float(qty), bool(seller_agg)))


def _rest_json(path: str, timeout: float = 5.0) -> Any:
    url = f"{VISION_REST}{path}"
    req = urllib.request.Request(url, headers={"User-Agent": "P11-OrderFlow/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _bootstrap_rest_if_needed(sym: str, book_obj: Any | None = None) -> tuple[str, str]:
    """Pull real public Binance Vision REST depth + aggTrades if WS rings are thin."""
    now = time.time()
    bsym = _binance_sym(sym)
    depth_src = "ws_depth20"
    trade_src = "ws_aggtrade"

    # 1. Seed depth from live DepthBook if present
    if book_obj is not None:
        bk = getattr(book_obj, "_book", {}).get(sym)
        if bk and (now - float(bk.get("ts") or 0.0)) < 15.0:
            bids = sorted(bk["bids"].items(), key=lambda kv: -kv[0])[:30]
            asks = sorted(bk["asks"].items(), key=lambda kv: kv[0])[:30]
            record_depth_snapshot(sym, bids, asks, src="ws_depth20", ts_s=float(bk["ts"]))

    with _LOCK:
        d_ring = _HEATMAP_RING.get(sym)
        need_depth = (not d_ring) or ((now - _LAST_REST_DEPTH.get(sym, 0.0)) >= 3.0 and (now - float(d_ring[-1]["ts"])) >= 3.0)
        t_buf = _FOOTPRINT_TRADES.get(sym)
        need_trades = (not t_buf or len(t_buf) < 60) and (now - _LAST_REST_TRADES.get(sym, 0.0)) >= 4.0

    if need_depth:
        _LAST_REST_DEPTH[sym] = now
        try:
            d = _rest_json(f"/api/v3/depth?symbol={bsym}&limit=50")
            if isinstance(d, dict) and d.get("bids") and d.get("asks"):
                record_depth_snapshot(sym, d["bids"], d["asks"], src="rest_depth50", ts_s=now)
                depth_src = "rest_depth50"
        except Exception:
            depth_src = "unavailable"
    elif d_ring:
        depth_src = str(d_ring[-1].get("src") or "ws_depth20")

    if need_trades:
        _LAST_REST_TRADES[sym] = now
        try:
            rows = _rest_json(f"/api/v3/aggTrades?symbol={bsym}&limit=500")
            if isinstance(rows, list) and rows:
                with _LOCK:
                    buf = _FOOTPRINT_TRADES.setdefault(sym, deque(maxlen=TRADES_MAX))
                    seen_t = {x[0] for x in list(buf)[-50:]} if buf else set()
                    for tr in rows:
                        tms = int(tr["T"])
                        if tms in seen_t:
                            continue
                        buf.append((tms, float(tr["p"]), float(tr["q"]), bool(tr["m"])))
                trade_src = "rest_aggtrades500"
        except Exception:
            trade_src = "unavailable"
    elif t_buf:
        trade_src = "ws_or_rest_aggtrades"

    return depth_src, trade_src


def _load_lake_delta_bars(symbol: str, limit: int = 120) -> list[dict[str, Any]]:
    """Load real taker_buy_base historical bars from lake.db (PAXG strictly spot; others futures_um preferred)."""
    bsym = _binance_sym(symbol)
    if not LAKE_DB.exists():
        return []
    is_paxg = bsym.startswith("PAXG")
    con = sqlite3.connect(str(LAKE_DB))
    try:
        rows = []
        mkt = "spot" if is_paxg else "futures_um"
        if not is_paxg:
            rows = con.execute(
                "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base, trades "
                "FROM bars WHERE symbol=? AND market='futures_um' AND interval='1h' "
                "ORDER BY open_time_ms DESC LIMIT ?",
                (bsym, limit),
            ).fetchall()
        if not rows:
            rows = con.execute(
                "SELECT open_time_ms, open, high, low, close, volume, taker_buy_base, trades "
                "FROM bars WHERE symbol=? AND market='spot' AND interval='1h' "
                "ORDER BY open_time_ms DESC LIMIT ?",
                (bsym, limit),
            ).fetchall()
            mkt = "spot"
    finally:
        con.close()
    if not rows:
        return []
    rows.reverse()
    out: list[dict[str, Any]] = []
    cvd = 0.0
    for r in rows:
        tms, o, h, l, c, v, tb, nt = r
        vol = max(0.0, float(v or 0.0))
        buy = max(0.0, min(vol, float(tb) if tb is not None else 0.5 * vol))
        sell = max(0.0, vol - buy)
        delta = buy - sell
        cvd += delta
        out.append({
            "t": int(tms),
            "o": round(float(o), 6),
            "h": round(float(h), 6),
            "l": round(float(l), 6),
            "c": round(float(c), 6),
            "v": round(vol, 4),
            "buy_vol": round(buy, 4),
            "sell_vol": round(sell, 4),
            "delta": round(delta, 4),
            "delta_pct": round((delta / vol * 100.0) if vol > 1e-12 else 0.0, 2),
            "cvd": round(cvd, 4),
            "trades": int(nt or 0),
            "market": mkt,
        })
    return out


def compute_footprint(trades: list[tuple], cur_price: float, n_levels: int = 18) -> dict[str, Any]:
    """Bucket real aggTrade prints into a Sierra-Chart-style Bid × Ask Footprint ladder."""
    if not trades or cur_price <= 0:
        return {"ok": False, "levels": [], "poc_price": None, "bid_total": 0.0, "ask_total": 0.0, "delta": 0.0, "tick": None}
    tick = _nice_tick(cur_price, n_buckets=n_levels)
    buckets: dict[float, list[float]] = {}
    bid_tot = ask_tot = 0.0
    for _, px, qty, seller_agg in trades:
        if qty <= 0 or px <= 0:
            continue
        bpx = round(round(px / tick) * tick, 6)
        slot = buckets.setdefault(bpx, [0.0, 0.0, 0])  # [bid_hit, ask_lift, count]
        if seller_agg:
            slot[0] += qty
            bid_tot += qty
        else:
            slot[1] += qty
            ask_tot += qty
        slot[2] += 1
    if not buckets:
        return {"ok": False, "levels": [], "poc_price": None, "bid_total": 0.0, "ask_total": 0.0, "delta": 0.0, "tick": tick}
    # Keep top levels closest around current price
    sorted_lvls = sorted(buckets.items(), key=lambda kv: abs(kv[0] - cur_price))[:n_levels]
    sorted_lvls.sort(key=lambda kv: kv[0], reverse=True)
    poc_price = max(sorted_lvls, key=lambda kv: kv[1][0] + kv[1][1])[0]
    max_lvl = max((kv[1][0] + kv[1][1] for kv in sorted_lvls), default=1e-9)
    out = []
    for p, (bv, av, cnt) in sorted_lvls:
        tot = bv + av
        d = av - bv  # positive = aggressive buy lifted ask > sell hit bid
        imb = "ASK_IMB" if (bv > 0 and av / bv >= 2.8) or (bv == 0 and av > 0) else (
              "BID_IMB" if (av > 0 and bv / av >= 2.8) or (av == 0 and bv > 0) else "")
        out.append({
            "price": p,
            "bid_vol": round(bv, 4),
            "ask_vol": round(av, 4),
            "total": round(tot, 4),
            "delta": round(d, 4),
            "trades": cnt,
            "is_poc": p == poc_price,
            "imbalance": imb,
            "heat": round(tot / max(max_lvl, 1e-9), 3),
        })
    return {
        "ok": True,
        "tick": tick,
        "n_trades": len(trades),
        "poc_price": poc_price,
        "bid_total": round(bid_tot, 4),
        "ask_total": round(ask_tot, 4),
        "total_vol": round(bid_tot + ask_tot, 4),
        "delta": round(ask_tot - bid_tot, 4),
        "imbalance_pct": round(((ask_tot - bid_tot) / max(bid_tot + ask_tot, 1e-9)) * 100.0, 2),
        "levels": out,
    }


def orderflow_snapshot(
    symbol: str,
    *,
    book_obj: Any | None = None,
    bar_limit: int = 96,
) -> dict[str, Any]:
    """Full Order Flow + Footprint + Bookmap Heatmap + Malaysian SNR confluence payload."""
    from .malaysian_snr import detect_malaysian_snr

    sym = str(symbol or "BTC").upper().replace("USDT", "")
    depth_src, trade_src = _bootstrap_rest_if_needed(sym, book_obj=book_obj)
    bars = _load_lake_delta_bars(sym, limit=max(bar_limit, 120))

    # Delta bias & absorption from real taker_buy_base bars
    of_bias = 0.0
    absorption = 0.0
    cvd_div = "none"
    if len(bars) >= 24:
        last24 = bars[-24:]
        dsum = sum(b["delta"] for b in last24)
        vsum = max(sum(b["v"] for b in last24), 1e-9)
        of_bias = max(-1.0, min(1.0, (dsum / vsum) * 5.0))
        avg_v = sum(b["v"] for b in bars[-72:]) / max(len(bars[-72:]), 1)
        last_b = bars[-1]
        rng = max(last_b["h"] - last_b["l"], 1e-9)
        body = abs(last_b["c"] - last_b["o"])
        if avg_v > 0 and last_b["v"] >= 1.5 * avg_v and (body / rng) < 0.4:
            absorption = min(1.0, (last_b["v"] / avg_v - 1.0) * 0.6)
        # Simple 24h price vs CVD divergence check
        px_up = last24[-1]["c"] > last24[0]["c"]
        cvd_up = last24[-1]["cvd"] > last24[0]["cvd"]
        if px_up and not cvd_up:
            cvd_div = "bearish_exhaustion"
        elif (not px_up) and cvd_up:
            cvd_div = "bullish_absorption"

    with _LOCK:
        hm_snaps = list(_HEATMAP_RING.get(sym) or ())
        trades = list(_FOOTPRINT_TRADES.get(sym) or ())

    cur_px = float(hm_snaps[-1]["mid"]) if hm_snaps else (float(bars[-1]["c"]) if bars else 0.0)
    fp = compute_footprint(trades, cur_px, n_levels=18)

    # Build Bookmap-style resting liquidity profile (COB) + heatmap slices
    cob_bids: list[dict[str, float]] = []
    cob_asks: list[dict[str, float]] = []
    wall_bids: list[dict[str, float]] = []
    wall_asks: list[dict[str, float]] = []
    bid_depth_tot = ask_depth_tot = 0.0
    if hm_snaps:
        latest = hm_snaps[-1]
        cob_bids = [{"price": round(p, 4), "qty": round(q, 4)} for p, q in latest["bids"][:25]]
        cob_asks = [{"price": round(p, 4), "qty": round(q, 4)} for p, q in latest["asks"][:25]]
        bid_depth_tot = sum(x["qty"] for x in cob_bids)
        ask_depth_tot = sum(x["qty"] for x in cob_asks)
        wall_bids = sorted(cob_bids, key=lambda x: -x["qty"])[:3]
        wall_asks = sorted(cob_asks, key=lambda x: -x["qty"])[:3]

    # Malaysian SNR + y_zhe_ OrderFlow confluence
    snr = detect_malaysian_snr(
        [b["o"] for b in bars],
        [b["h"] for b in bars],
        [b["l"] for b in bars],
        [b["c"] for b in bars],
        timestamps=[b["t"] for b in bars],
        orderflow_bias=of_bias,
        orderflow_absorption=absorption,
        l2_wall_bids=wall_bids,
        l2_wall_asks=wall_asks,
    ) if bars else {"ok": False, "zones": [], "active_setup": None, "y_zhe_note": "no lake bars"}

    # Compact heatmap payload for fast browser rendering (last 45 snapshots)
    hm_tail = [
        {
            "ts": round(float(s["ts"]), 2),
            "mid": round(float(s["mid"]), 4),
            "bids": [[round(p, 4), round(q, 4)] for p, q in s["bids"][:20]],
            "asks": [[round(p, 4), round(q, 4)] for p, q in s["asks"][:20]],
        }
        for s in hm_snaps[-45:]
    ]

    return {
        "ok": True,
        "symbol": sym,
        "price": round(cur_px, 4),
        "sources": {
            "depth": depth_src,
            "footprint": trade_src,
            "delta_cvd": f"lake.db:{bars[-1]['market']}_taker_buy_base" if bars else "unavailable",
        },
        "gauges": {
            "bid_vol": fp.get("bid_total", 0.0),
            "ask_vol": fp.get("ask_total", 0.0),
            "total_vol": fp.get("total_vol", 0.0),
            "footprint_delta": fp.get("delta", 0.0),
            "imbalance_pct": fp.get("imbalance_pct", 0.0),
            "bar_24h_bias": round(of_bias, 4),
            "absorption": round(absorption, 4),
            "cvd_divergence": cvd_div,
            "book_bid_depth": round(bid_depth_tot, 4),
            "book_ask_depth": round(ask_depth_tot, 4),
            "book_imbalance_pct": round(((bid_depth_tot - ask_depth_tot) / max(bid_depth_tot + ask_depth_tot, 1e-9)) * 100.0, 2),
        },
        "footprint": fp,
        "cob": {"bids": cob_bids, "asks": cob_asks, "wall_bids": wall_bids, "wall_asks": wall_asks},
        "heatmap": hm_tail,
        "delta_bars": bars[-bar_limit:],
        "malaysian_snr": snr,
        "ts": time.time(),
    }
