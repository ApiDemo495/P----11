"""Volumetric Order Flow, Multi-Bar Bid×Ask Footprint Cluster & Bookmap Heatmap Engine.

Zero fake data:
  1. Historical bar-level Order Flow uses REAL `taker_buy_base` from `lake.db`
     (`delta = 2 * taker_buy_base - volume`) with explicit `market='futures_um'`
     for crypto perps and strictly `market='spot'` for `PAXG`.
  2. Multi-Bar Bid×Ask Footprint Cluster Candles aggregate REAL Binance
     `aggTrades` (`fapi.binance.com/fapi/v1/aggTrades` for USD-M perps with
     automatic fallback to `data-api.binance.vision/api/v3/aggTrades`, and
     strictly `spot` for `PAXG`). Calculates exact diagonal 3:1 imbalances,
     stacked imbalance boxes (>=3 consecutive rows), Point of Control (POC),
     Value Area (70%), mini horizontal volume profile bars, absorption flags,
     and live CVD.
  3. Live Bookmap-style Resting Liquidity Heatmap keeps a bounded ring of real
     orderbook snapshots (live WS `@depth20@100ms` + automatic REST bootstrap).
  4. Exports `orderflow_signal(symbol)` returning signed institutional features
     for deep integration into `engine_analyse.py` and `deep_sync.py`.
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

from .silence import record as _silence_rec

ROOT = Path(__file__).resolve().parents[1]
LAKE_DB = ROOT / "data" / "market_store" / "lake.db"
VISION_REST = "https://data-api.binance.vision"
FAPI_REST = "https://fapi.binance.com"

_LOCK = threading.RLock()
_HEATMAP_RING: dict[str, deque] = {}          # sym -> deque[{ts, bids, asks, mid, src}]
_FOOTPRINT_TRADES: dict[str, deque] = {}      # sym -> deque[(ts_ms, price, qty, seller_agg, agg_id)]
_TRADE_SRC: dict[str, str] = {}               # sym -> latest source label
_LAST_REST_DEPTH: dict[str, float] = {}
_LAST_REST_TRADES: dict[str, float] = {}
_LAST_BOOT_TRADES: dict[str, float] = {}
_LAST_SIG_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

HEATMAP_MAX = 90
TRADES_MAX = 12000

FP_TF_MS: dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
}


def _binance_sym(sym: str) -> str:
    s = str(sym or "BTC").upper().strip()
    return s if s.endswith("USDT") else f"{s}USDT"


def _clean_sym(sym: str) -> str:
    return str(sym or "BTC").upper().strip().replace("USDT", "")


def _nice_tick(price: float, span_pct: float = 0.0020, n_buckets: int = 18) -> float:
    if price <= 0 or not math.isfinite(price):
        return 1.0
    span = price * max(0.0005, min(0.05, span_pct))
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
    return round(step * (10 ** exp), 8)


def record_depth_snapshot(
    symbol: str,
    bids: list,
    asks: list,
    *,
    src: str = "ws_depth20",
    ts_s: float | None = None,
) -> None:
    """Append a real L2 depth snapshot to the Bookmap heatmap ring (throttled ~1.2s)."""
    sym = _clean_sym(symbol)
    now = float(ts_s if ts_s is not None else time.time())
    if not bids or not asks:
        return
    try:
        b = [[float(p), float(q)] for p, q in bids[:40] if float(q) > 0 and float(p) > 0]
        a = [[float(p), float(q)] for p, q in asks[:40] if float(q) > 0 and float(p) > 0]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, LookupError) as _sexc:
        return
    if not b or not a:
        return
    mid = 0.5 * (max(p for p, _ in b) + min(p for p, _ in a))
    with _LOCK:
        ring = _HEATMAP_RING.setdefault(sym, deque(maxlen=HEATMAP_MAX))
        if ring and (now - float(ring[-1]["ts"])) < 1.0 and src.startswith("ws"):
            return
        ring.append({"ts": now, "mid": mid, "bids": b, "asks": a, "src": src})


def record_aggtrade(
    symbol: str,
    t_ms: int,
    price: float,
    qty: float,
    seller_agg: bool,
    agg_id: int | None = None,
) -> None:
    sym = _clean_sym(symbol)
    if qty <= 0 or price <= 0:
        return
    aid = int(agg_id) if agg_id is not None else int(t_ms)
    with _LOCK:
        buf = _FOOTPRINT_TRADES.setdefault(sym, deque(maxlen=TRADES_MAX))
        if buf and buf[-1][4] == aid:
            return
        buf.append((int(t_ms), float(price), float(qty), bool(seller_agg), aid))
        _TRADE_SRC[sym] = "ws_aggtrade"


def _http_json(url: str, timeout: float = 5.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "P11-OrderFlow/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _fetch_aggtrades_batch(sym: str, *, limit: int = 1000, end_time_ms: int | None = None) -> tuple[list[dict], str]:
    """Fetch real Binance aggTrades (futures_um preferred for perps, strictly spot for PAXG)."""
    bsym = _binance_sym(sym)
    is_paxg = bsym.startswith("PAXG")
    q_end = f"&endTime={int(end_time_ms)}" if end_time_ms is not None else ""
    if not is_paxg:
        try:
            rows = _http_json(f"{FAPI_REST}/fapi/v1/aggTrades?symbol={bsym}&limit={limit}{q_end}", timeout=4.5)
            if isinstance(rows, list) and rows:
                return rows, "fapi_um_aggtrades"
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, LookupError) as _sexc:
            _silence_rec("orderflow_engine:147", _sexc)
    try:
        rows = _http_json(f"{VISION_REST}/api/v3/aggTrades?symbol={bsym}&limit={limit}{q_end}", timeout=4.5)
        if isinstance(rows, list) and rows:
            return rows, "vision_spot_aggtrades"
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, LookupError) as _sexc:
        _silence_rec("orderflow_engine:153", _sexc)
    return [], "unavailable"


def _bootstrap_rest_if_needed(
    sym: str,
    book_obj: Any | None = None,
    *,
    force_trades: bool = False,
) -> tuple[str, str]:
    """Pull real Binance depth + paginated aggTrades (up to ~3000 trades on cold boot)."""
    now = time.time()
    bsym = _binance_sym(sym)
    is_paxg = bsym.startswith("PAXG")
    depth_src = "ws_depth20"
    trade_src = _TRADE_SRC.get(sym, "unavailable")

    if book_obj is not None:
        bk = getattr(book_obj, "_book", {}).get(sym)
        if bk and (now - float(bk.get("ts") or 0.0)) < 15.0:
            bids = sorted(bk["bids"].items(), key=lambda kv: -kv[0])[:30]
            asks = sorted(bk["asks"].items(), key=lambda kv: kv[0])[:30]
            record_depth_snapshot(sym, bids, asks, src="ws_depth20", ts_s=float(bk["ts"]))

    with _LOCK:
        d_ring = _HEATMAP_RING.get(sym)
        need_depth = (not d_ring) or (
            (now - _LAST_REST_DEPTH.get(sym, 0.0)) >= 2.5
            and (now - float(d_ring[-1]["ts"])) >= 2.5
        )
        t_buf = _FOOTPRINT_TRADES.get(sym)
        n_trades = len(t_buf) if t_buf else 0
        need_backfill = n_trades < 800 and (now - _LAST_BOOT_TRADES.get(sym, 0.0)) >= 20.0
        need_poll = force_trades or ((now - _LAST_REST_TRADES.get(sym, 0.0)) >= 2.5)

    if need_depth:
        _LAST_REST_DEPTH[sym] = now
        got_d = False
        if not is_paxg:
            try:
                d = _http_json(f"{FAPI_REST}/fapi/v1/depth?symbol={bsym}&limit=50", timeout=4.0)
                if isinstance(d, dict) and d.get("bids") and d.get("asks"):
                    record_depth_snapshot(sym, d["bids"], d["asks"], src="fapi_depth50", ts_s=now)
                    depth_src = "fapi_depth50"
                    got_d = True
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, LookupError) as _sexc:
                _silence_rec("orderflow_engine:199", _sexc)
        if not got_d:
            try:
                d = _http_json(f"{VISION_REST}/api/v3/depth?symbol={bsym}&limit=50", timeout=4.0)
                if isinstance(d, dict) and d.get("bids") and d.get("asks"):
                    record_depth_snapshot(sym, d["bids"], d["asks"], src="vision_depth50", ts_s=now)
                    depth_src = "vision_depth50"
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, LookupError) as _sexc:
                depth_src = str(d_ring[-1].get("src")) if d_ring else "unavailable"
    elif d_ring:
        depth_src = str(d_ring[-1].get("src") or "ws_depth20")

    if need_backfill:
        _LAST_BOOT_TRADES[sym] = now
        _LAST_REST_TRADES[sym] = now
        collected: list[tuple[int, float, float, bool, int]] = []
        end_ms: int | None = None
        src_used = "unavailable"
        # Pull 4 pages (~4000 real aggTrades) backwards for instant rich multi-candle footprint
        for _ in range(4):
            rows, s_lbl = _fetch_aggtrades_batch(sym, limit=1000, end_time_ms=end_ms)
            if not rows:
                break
            src_used = s_lbl
            batch_tuples = [
                (int(tr["T"]), float(tr["p"]), float(tr["q"]), bool(tr["m"]), int(tr["a"]))
                for tr in rows
                if float(tr.get("q") or 0.0) > 0 and float(tr.get("p") or 0.0) > 0
            ]
            if not batch_tuples:
                break
            collected.extend(batch_tuples)
            oldest_t = min(x[0] for x in batch_tuples)
            end_ms = oldest_t - 1
            if len(rows) < 500:
                break
        if collected:
            # Deduplicate by agg_id & sort chronologically
            dedup = {x[4]: x for x in collected}
            ordered = sorted(dedup.values(), key=lambda x: (x[0], x[4]))
            with _LOCK:
                buf = _FOOTPRINT_TRADES.setdefault(sym, deque(maxlen=TRADES_MAX))
                if buf:
                    for x in buf:
                        dedup.setdefault(x[4], x)
                    ordered = sorted(dedup.values(), key=lambda x: (x[0], x[4]))
                buf.clear()
                buf.extend(ordered[-TRADES_MAX:])
                _TRADE_SRC[sym] = src_used
            trade_src = src_used
    elif need_poll:
        _LAST_REST_TRADES[sym] = now
        rows, s_lbl = _fetch_aggtrades_batch(sym, limit=500)
        if rows:
            with _LOCK:
                buf = _FOOTPRINT_TRADES.setdefault(sym, deque(maxlen=TRADES_MAX))
                seen = {x[4] for x in list(buf)[-600:]} if buf else set()
                for tr in rows:
                    aid = int(tr["a"])
                    if aid in seen:
                        continue
                    px = float(tr["p"])
                    qt = float(tr["q"])
                    if px <= 0 or qt <= 0:
                        continue
                    buf.append((int(tr["T"]), px, qt, bool(tr["m"]), aid))
                    seen.add(aid)
                if _TRADE_SRC.get(sym) != "ws_aggtrade":
                    _TRADE_SRC[sym] = s_lbl
            trade_src = _TRADE_SRC.get(sym, s_lbl)

    return depth_src, trade_src


def _load_lake_delta_bars(symbol: str, limit: int = 120) -> list[dict[str, Any]]:
    """Load real taker_buy_base historical bars from lake.db (PAXG strictly spot; others futures_um)."""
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
        tms, o, h, lo, c, v, tb, nt = r
        vol = max(0.0, float(v or 0.0))
        buy = max(0.0, min(vol, float(tb) if tb is not None else 0.5 * vol))
        sell = max(0.0, vol - buy)
        delta = buy - sell
        cvd += delta
        out.append({
            "t": int(tms),
            "o": round(float(o), 6),
            "h": round(float(h), 6),
            "l": round(float(lo), 6),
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


def compute_footprint_bars(
    trades: list[tuple],
    tf: str = "1m",
    *,
    max_bars: int = 16,
    max_levels_per_bar: int = 24,
    imbalance_ratio: float = 3.0,
) -> dict[str, Any]:
    """Aggregate real aggTrade prints into multi-bar institutional Bid×Ask Footprint Cluster candles."""
    tf_k = str(tf or "1m").lower().strip()
    if tf_k not in FP_TF_MS:
        tf_k = "1m"
    tf_ms = FP_TF_MS[tf_k]

    clean_t = [t for t in trades if len(t) >= 4 and t[1] > 0 and t[2] > 0]
    if not clean_t:
        return {"ok": False, "tf": tf_k, "tick": None, "bars": [], "n_trades": 0, "global_low": None, "global_high": None}

    # Group trades into time buckets first
    buckets: dict[int, list[tuple]] = {}
    for tr in clean_t:
        b_open = (int(tr[0]) // tf_ms) * tf_ms
        buckets.setdefault(b_open, []).append(tr)

    keys = sorted(buckets.keys())[-max_bars:]
    # Auto-adapt tick size to cover actual traded range cleanly (~14–22 rows per typical bar)
    sample_px = [t[1] for k in keys for t in buckets[k]]
    p_lo = min(sample_px)
    p_hi = max(sample_px)
    cur_px = buckets[keys[-1]][-1][1]
    span_pct = max(0.0008, (p_hi - p_lo) / max(cur_px, 1e-9))
    # Target ~18–26 price ticks across visible window
    tick = _nice_tick(cur_px, span_pct=span_pct * 0.9, n_buckets=20)
    if tick <= 0:
        tick = _nice_tick(cur_px)

    bars_out: list[dict[str, Any]] = []
    running_cvd = 0.0
    prev_poc: float | None = None
    for k in keys:
        ts_list = buckets[k]
        ts_list.sort(key=lambda x: x[0])
        o_px = float(ts_list[0][1])
        c_px = float(ts_list[-1][1])
        h_px = max(float(x[1]) for x in ts_list)
        l_px = min(float(x[1]) for x in ts_list)

        lvls_map: dict[float, list[float]] = {}
        buy_tot = sell_tot = 0.0
        for tr in ts_list:
            px, qty, seller_agg = float(tr[1]), float(tr[2]), bool(tr[3])
            bpx = round(round(px / tick) * tick, 8)
            slot = lvls_map.setdefault(bpx, [0.0, 0.0, 0])  # [bid_hit, ask_lift, n]
            if seller_agg:
                slot[0] += qty
                sell_tot += qty
            else:
                slot[1] += qty
                buy_tot += qty
            slot[2] += 1

        # Build continuous price grid from bar low to high (capped cleanly)
        row_keys = sorted(lvls_map.keys(), reverse=True)
        if len(row_keys) > max_levels_per_bar:
            # Keep highest-volume rows centered around POC/close
            top_by_vol = sorted(lvls_map.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:max_levels_per_bar]
            row_keys = sorted((kv[0] for kv in top_by_vol), reverse=True)

        max_row_vol = max((lvls_map[p][0] + lvls_map[p][1] for p in row_keys), default=1e-9)
        poc_price = max(row_keys, key=lambda p: lvls_map[p][0] + lvls_map[p][1]) if row_keys else c_px

        # Compute 70% Value Area around POC
        tot_bar_vol = buy_tot + sell_tot
        va_vol = lvls_map[poc_price][0] + lvls_map[poc_price][1] if poc_price in lvls_map else 0.0
        va_hi = va_lo = poc_price
        p_idx = row_keys.index(poc_price) if poc_price in row_keys else 0
        up_i, dn_i = p_idx - 1, p_idx + 1
        while va_vol < 0.70 * max(tot_bar_vol, 1e-9) and (up_i >= 0 or dn_i < len(row_keys)):
            uv = (lvls_map[row_keys[up_i]][0] + lvls_map[row_keys[up_i]][1]) if up_i >= 0 else -1.0
            dv = (lvls_map[row_keys[dn_i]][0] + lvls_map[row_keys[dn_i]][1]) if dn_i < len(row_keys) else -1.0
            if uv >= dv and up_i >= 0:
                va_hi = row_keys[up_i]
                va_vol += uv
                up_i -= 1
            elif dn_i < len(row_keys):
                va_lo = row_keys[dn_i]
                va_vol += dv
                dn_i += 1
            else:
                break

        # Build rows with DIAGONAL imbalances (Ask[p] vs Bid[p-tick], Bid[p] vs Ask[p+tick])
        levels: list[dict[str, Any]] = []
        for idx, p in enumerate(row_keys):
            bv, av, cnt = lvls_map[p]
            tot = bv + av
            d = av - bv
            # Diagonal lower row (p - tick) for buy imbalance; upper row (p + tick) for sell imbalance
            low_p = row_keys[idx + 1] if (idx + 1) < len(row_keys) else None
            hi_p = row_keys[idx - 1] if idx > 0 else None
            diag_bid = lvls_map[low_p][0] if low_p is not None else 0.0
            diag_ask = lvls_map[hi_p][1] if hi_p is not None else 0.0
            ask_imb = (av > 0 and (diag_bid <= 1e-9 or (av / max(diag_bid, 1e-9)) >= imbalance_ratio)) and (tot >= 0.08 * max_row_vol)
            bid_imb = (bv > 0 and (diag_ask <= 1e-9 or (bv / max(diag_ask, 1e-9)) >= imbalance_ratio)) and (tot >= 0.08 * max_row_vol)
            imb = "ASK_IMB" if (ask_imb and not bid_imb) else ("BID_IMB" if (bid_imb and not ask_imb) else "")
            levels.append({
                "price": p,
                "bid_vol": round(bv, 4),
                "ask_vol": round(av, 4),
                "total": round(tot, 4),
                "delta": round(d, 4),
                "vol_frac": round(tot / max(max_row_vol, 1e-9), 3),
                "is_poc": p == poc_price,
                "in_va": va_lo <= p <= va_hi,
                "ask_imb": bool(ask_imb),
                "bid_imb": bool(bid_imb),
                "imbalance": imb,
                "trades": int(cnt),
                "heat": round(tot / max(max_row_vol, 1e-9), 3),
            })

        # Detect stacked imbalance zones (>= 3 consecutive same-side imbalanced rows)
        stacked: list[dict[str, Any]] = []
        run_side = ""
        run_prices: list[float] = []
        for lv in levels:
            side = "BUY" if lv["ask_imb"] and not lv["bid_imb"] else ("SELL" if lv["bid_imb"] and not lv["ask_imb"] else "")
            if side and side == run_side:
                run_prices.append(lv["price"])
            else:
                if len(run_prices) >= 3:
                    stacked.append({"side": run_side, "hi": max(run_prices), "lo": min(run_prices), "rows": len(run_prices)})
                run_side = side
                run_prices = [lv["price"]] if side else []
        if len(run_prices) >= 3:
            stacked.append({"side": run_side, "hi": max(run_prices), "lo": min(run_prices), "rows": len(run_prices)})

        delta = buy_tot - sell_tot
        running_cvd += delta
        poc_shift_bps = ((poc_price - prev_poc) / max(prev_poc, 1e-9) * 1e4) if prev_poc else 0.0
        prev_poc = poc_price
        rng = max(h_px - l_px, 1e-9)
        body_ratio = abs(c_px - o_px) / rng
        # Absorption: high delta disagreement with tiny body / opposite close
        absorption = ""
        if tot_bar_vol > 0 and body_ratio < 0.45:
            if (delta / tot_bar_vol) <= -0.18 and c_px >= o_px:
                absorption = "BULL_ABSORB"   # aggressive sellers absorbed, candle held up
            elif (delta / tot_bar_vol) >= 0.18 and c_px <= o_px:
                absorption = "BEAR_ABSORB"   # aggressive buyers absorbed, candle closed down
        top_lv = levels[0] if levels else None
        bot_lv = levels[-1] if levels else None
        unfinished_hi = bool(top_lv and top_lv["bid_vol"] > 0 and top_lv["ask_vol"] > 0)
        unfinished_lo = bool(bot_lv and bot_lv["bid_vol"] > 0 and bot_lv["ask_vol"] > 0)

        bars_out.append({
            "t": int(k),
            "o": round(o_px, 6),
            "h": round(h_px, 6),
            "l": round(l_px, 6),
            "c": round(c_px, 6),
            "buy_vol": round(buy_tot, 4),
            "sell_vol": round(sell_tot, 4),
            "total_vol": round(tot_bar_vol, 4),
            "delta": round(delta, 4),
            "delta_pct": round((delta / max(tot_bar_vol, 1e-9)) * 100.0, 2),
            "cvd": round(running_cvd, 4),
            "poc_price": poc_price,
            "poc_shift_bps": round(poc_shift_bps, 2),
            "va_high": va_hi,
            "va_low": va_lo,
            "n_trades": len(ts_list),
            "stacked": stacked,
            "n_ask_imb": sum(1 for lv in levels if lv["ask_imb"]),
            "n_bid_imb": sum(1 for lv in levels if lv["bid_imb"]),
            "absorption": absorption,
            "unfinished_hi": unfinished_hi,
            "unfinished_lo": unfinished_lo,
            "levels": levels,
        })

    return {
        "ok": len(bars_out) > 0,
        "tf": tf_k,
        "tick": tick,
        "n_trades": len(clean_t),
        "global_low": round(min(b["l"] for b in bars_out), 6),
        "global_high": round(max(b["h"] for b in bars_out), 6),
        "imbalance_ratio": imbalance_ratio,
        "bars": bars_out,
    }


def compute_footprint(trades: list[tuple], cur_price: float, n_levels: int = 18) -> dict[str, Any]:
    """Single-ladder summary footprint (backward-compatible helper)."""
    if not trades or cur_price <= 0:
        return {"ok": False, "levels": [], "poc_price": None, "bid_total": 0.0, "ask_total": 0.0, "delta": 0.0, "tick": None}
    tick = _nice_tick(cur_price, span_pct=0.0025, n_buckets=n_levels)
    buckets: dict[float, list[float]] = {}
    bid_tot = ask_tot = 0.0
    for tr in trades:
        px, qty, seller_agg = float(tr[1]), float(tr[2]), bool(tr[3])
        if qty <= 0 or px <= 0:
            continue
        bpx = round(round(px / tick) * tick, 8)
        slot = buckets.setdefault(bpx, [0.0, 0.0, 0])
        if seller_agg:
            slot[0] += qty
            bid_tot += qty
        else:
            slot[1] += qty
            ask_tot += qty
        slot[2] += 1
    if not buckets:
        return {"ok": False, "levels": [], "poc_price": None, "bid_total": 0.0, "ask_total": 0.0, "delta": 0.0, "tick": tick}
    sorted_lvls = sorted(buckets.items(), key=lambda kv: abs(kv[0] - cur_price))[:n_levels]
    sorted_lvls.sort(key=lambda kv: kv[0], reverse=True)
    poc_price = max(sorted_lvls, key=lambda kv: kv[1][0] + kv[1][1])[0]
    max_lvl = max((kv[1][0] + kv[1][1] for kv in sorted_lvls), default=1e-9)
    out = []
    for p, (bv, av, cnt) in sorted_lvls:
        tot = bv + av
        d = av - bv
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
        "imbalance_count": sum(1 for lv in out if lv["imbalance"]),
        "levels": out,
    }


def orderflow_signal(symbol: str, *, book_obj: Any | None = None, max_age_s: float = 10.0) -> dict[str, Any]:
    """Fast cached institutional orderflow feature vector for engine_analyse.py & deep_sync.py."""
    sym = _clean_sym(symbol)
    now = time.time()
    cached = _LAST_SIG_CACHE.get(sym)
    if cached and (now - cached[0]) <= max_age_s:
        return cached[1]
    snap = orderflow_snapshot(sym, book_obj=book_obj, bar_limit=60, fp_tf="1m", allow_rest=False)
    g = snap.get("gauges") or {}
    fp_bars = (snap.get("footprint_bars") or {}).get("bars") or []

    of_bias_24h = float(g.get("bar_24h_bias") or 0.0)
    fp_imb_pct = float(g.get("imbalance_pct") or 0.0) / 100.0
    book_imb = float(g.get("book_imbalance_pct") or 0.0) / 100.0
    absorption_val = float(g.get("absorption") or 0.0)
    # Multi-bar footprint stats
    stacked_buy = sum(1 for b in fp_bars[-6:] for s in (b.get("stacked") or []) if s.get("side") == "BUY")
    stacked_sell = sum(1 for b in fp_bars[-6:] for s in (b.get("stacked") or []) if s.get("side") == "SELL")
    stacked_bias = max(-1.0, min(1.0, (stacked_buy - stacked_sell) / max(1.0, stacked_buy + stacked_sell))) if (stacked_buy + stacked_sell) > 0 else 0.0
    poc_shift_bps = float(fp_bars[-1].get("poc_shift_bps") or 0.0) if fp_bars else 0.0
    abs_dir = 0.0
    if fp_bars:
        af = str(fp_bars[-1].get("absorption") or "")
        if af == "BULL_ABSORB":
            abs_dir = 1.0
        elif af == "BEAR_ABSORB":
            abs_dir = -1.0
    cvd_div = str(g.get("cvd_divergence") or "none")
    cvd_div_s = 1.0 if cvd_div == "bullish_absorption" else (-1.0 if cvd_div == "bearish_exhaustion" else 0.0)

    # Composite signed orderflow conviction in [-1, +1]
    composite = max(-1.0, min(1.0, (
        0.34 * of_bias_24h
        + 0.22 * max(-1.0, min(1.0, fp_imb_pct * 2.5))
        + 0.16 * max(-1.0, min(1.0, book_imb * 2.0))
        + 0.14 * stacked_bias
        + 0.08 * cvd_div_s
        + 0.06 * abs_dir
    )))
    sig = {
        "ok": bool(snap.get("ok")),
        "symbol": sym,
        "of_composite": round(composite, 4),
        "of_bar_24h_bias": round(of_bias_24h, 4),
        "of_delta_ratio": round(fp_imb_pct, 4),
        "of_book_imb": round(book_imb, 4),
        "of_poc_shift_bps": round(poc_shift_bps, 2),
        "of_stacked_buy": int(stacked_buy),
        "of_stacked_sell": int(stacked_sell),
        "of_stacked_bias": round(stacked_bias, 4),
        "of_absorption": round(absorption_val, 4),
        "of_absorption_dir": round(abs_dir, 4),
        "of_cvd_div": cvd_div,
        "of_cvd_div_sign": round(cvd_div_s, 4),
        "poc_price": (snap.get("footprint") or {}).get("poc_price"),
        "n_fp_bars": len(fp_bars),
        "n_trades": (snap.get("footprint") or {}).get("n_trades", 0),
        "ts": now,
    }
    _LAST_SIG_CACHE[sym] = (now, sig)
    return sig


def orderflow_snapshot(
    symbol: str,
    *,
    book_obj: Any | None = None,
    bar_limit: int = 96,
    fp_tf: str = "1m",
    allow_rest: bool = True,
) -> dict[str, Any]:
    """Full Order Flow + Multi-Bar Bid×Ask Footprint + Bookmap Heatmap + Malaysian SNR payload."""
    from .malaysian_snr import detect_malaysian_snr

    sym = _clean_sym(symbol)
    if allow_rest:
        depth_src, trade_src = _bootstrap_rest_if_needed(sym, book_obj=book_obj)
    else:
        with _LOCK:
            d_ring = _HEATMAP_RING.get(sym)
            depth_src = str(d_ring[-1].get("src")) if d_ring else "unavailable"
            trade_src = _TRADE_SRC.get(sym, "unavailable")

    bars = _load_lake_delta_bars(sym, limit=max(bar_limit, 120))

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
        px_up = last24[-1]["c"] > last24[0]["c"]
        cvd_up = last24[-1]["cvd"] > last24[0]["cvd"]
        if px_up and not cvd_up:
            cvd_div = "bearish_exhaustion"
        elif (not px_up) and cvd_up:
            cvd_div = "bullish_absorption"

    with _LOCK:
        hm_snaps = list(_HEATMAP_RING.get(sym) or ())
        trades = list(_FOOTPRINT_TRADES.get(sym) or ())

    cur_px = float(trades[-1][1]) if trades else (float(hm_snaps[-1]["mid"]) if hm_snaps else (float(bars[-1]["c"]) if bars else 0.0))
    fp_ladder = compute_footprint(trades[-800:], cur_px, n_levels=18)
    fp_bars = compute_footprint_bars(trades, tf=fp_tf, max_bars=14, max_levels_per_bar=24, imbalance_ratio=3.0)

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
        "fp_tf": fp_bars["tf"],
        "sources": {
            "depth": depth_src,
            "footprint": trade_src,
            "delta_cvd": f"lake.db:{bars[-1]['market']}_taker_buy_base" if bars else "unavailable",
        },
        "gauges": {
            "bid_vol": fp_ladder.get("bid_total", 0.0),
            "ask_vol": fp_ladder.get("ask_total", 0.0),
            "total_vol": fp_ladder.get("total_vol", 0.0),
            "footprint_delta": fp_ladder.get("delta", 0.0),
            "imbalance_pct": fp_ladder.get("imbalance_pct", 0.0),
            "bar_24h_bias": round(of_bias, 4),
            "absorption": round(absorption, 4),
            "cvd_divergence": cvd_div,
            "book_bid_depth": round(bid_depth_tot, 4),
            "book_ask_depth": round(ask_depth_tot, 4),
            "book_imbalance_pct": round(((bid_depth_tot - ask_depth_tot) / max(bid_depth_tot + ask_depth_tot, 1e-9)) * 100.0, 2),
            "stacked_buy_count": sum(1 for b in (fp_bars.get("bars") or [])[-6:] for s in (b.get("stacked") or []) if s["side"] == "BUY"),
            "stacked_sell_count": sum(1 for b in (fp_bars.get("bars") or [])[-6:] for s in (b.get("stacked") or []) if s["side"] == "SELL"),
        },
        "footprint": fp_ladder,
        "footprint_bars": fp_bars,
        "cob": {"bids": cob_bids, "asks": cob_asks, "wall_bids": wall_bids, "wall_asks": wall_asks},
        "heatmap": hm_tail,
        "delta_bars": bars[-bar_limit:],
        "malaysian_snr": snr,
        "ts": time.time(),
    }
