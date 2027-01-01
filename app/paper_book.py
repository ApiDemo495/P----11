"""Persistent SQLite WAL local Paper Trading Engine (data/paper_book.db).

Fixes Dashboard #17:
* Actually paper-trades sealed `ANALYSE` calls (or manual API calls) using
  real live prices, realistic taker fees + slippage, TP/SL execution, and
  optional breakeven ratchet — defaulting to the user's real $10.00 equity.
* Never depends solely on Binance execution keys or halts permanently on a
  single 120s tape gap.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(ROOT, "data", "paper_book.db")
DEFAULT_EQUITY = 10.0
DEFAULT_FEE_BPS = 10.0      # per side (taker 0.10%)
DEFAULT_SLIP_BPS = 2.0      # per side adverse slippage

SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    equity      REAL    NOT NULL,
    cash        REAL    NOT NULL,
    realized    REAL    NOT NULL DEFAULT 0.0,
    fees_paid   REAL    NOT NULL DEFAULT 0.0,
    updated_at  REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    id          TEXT    PRIMARY KEY,
    symbol      TEXT    NOT NULL,
    tf          TEXT    NOT NULL,
    side        TEXT    NOT NULL,
    entry       REAL    NOT NULL,
    tp          REAL    NOT NULL,
    sl          REAL    NOT NULL,
    qty         REAL    NOT NULL,
    notional    REAL    NOT NULL,
    fee_open    REAL    NOT NULL,
    opened_at   REAL    NOT NULL,
    closed_at   REAL,
    exit_price  REAL,
    exit_reason TEXT,
    pnl_usdt    REAL,
    pnl_bps     REAL,
    be_armed    INTEGER NOT NULL DEFAULT 0,
    lock_id     TEXT,
    status      TEXT    NOT NULL DEFAULT 'open'
);
CREATE TABLE IF NOT EXISTS pending_triggers (
    id                 TEXT    PRIMARY KEY,
    symbol             TEXT    NOT NULL,
    action             TEXT    NOT NULL,
    side               TEXT    NOT NULL,
    order_type         TEXT    NOT NULL,
    trigger_price      REAL    NOT NULL,
    invalidation_price REAL    NOT NULL,
    sl                 REAL    NOT NULL,
    tp                 REAL    NOT NULL,
    rr_ratio           REAL    NOT NULL DEFAULT 1.5,
    notional           REAL,
    risk_pct           REAL    NOT NULL DEFAULT 1.0,
    armed_at           REAL    NOT NULL,
    expires_at         REAL    NOT NULL,
    resolved_at        REAL,
    cancel_reason      TEXT,
    position_id        TEXT,
    status             TEXT    NOT NULL DEFAULT 'armed'
);
"""


class LocalPaperBook:
    def __init__(self, path: str = DEFAULT_DB,
                 initial_equity: float = DEFAULT_EQUITY) -> None:
        self.path = path
        self.initial_equity = max(1.0, float(initial_equity))
        self._lock = threading.RLock()
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(self.path, timeout=15.0,
                                     check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        # Idempotent TP1-TP4 ladder + partial fill state migration (preserves existing history)
        for tbl in ("positions", "pending_triggers"):
            existing = {r[1] for r in self._conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            for col in ("tp1", "tp2", "tp3", "tp4"):
                if col not in existing:
                    self._conn.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} REAL")
        pos_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(positions)").fetchall()}
        for col in ("tp1_done", "tp2_done", "tp3_done", "tp4_done"):
            if col not in pos_cols:
                self._conn.execute(f"ALTER TABLE positions ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0")
        row = self._conn.execute("SELECT id FROM account WHERE id=1").fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO account (id, equity, cash, realized, fees_paid, updated_at)"
                " VALUES (1, ?, ?, 0.0, 0.0, ?)",
                (self.initial_equity, self.initial_equity, time.time()))
        self._conn.commit()

    @staticmethod
    def _resolve_costs(symbol: str, fee_bps: float, slip_bps: float) -> tuple[float, float]:
        if str(symbol or "").upper().startswith("PAXG") and fee_bps == DEFAULT_FEE_BPS:
            from . import venue_profiles as _vp
            _sp = _vp.builtin_presets()["spot_generic"]
            _act = _vp.get_active_profile()
            if _act.id == "spot_generic" and _act.bnb_discount_enabled:
                _sp.bnb_discount_enabled = True
            return _sp.fee_rt_bps_only(maker=False) / 2.0, _sp.slippage_bps
        return fee_bps, slip_bps

    def open_position(self, *, symbol: str, tf: str, side: str,
                      entry: float, tp: float, sl: float,
                      tp1: float | None = None, tp2: float | None = None,
                      tp3: float | None = None, tp4: float | None = None,
                      notional: float | None = None,
                      risk_pct: float = 1.0,
                      lock_id: str | None = None,
                      fee_bps: float = DEFAULT_FEE_BPS,
                      slip_bps: float = DEFAULT_SLIP_BPS) -> dict:
        side_u = str(side or "").upper()
        if side_u not in ("BUY", "SELL"):
            return {"ok": False, "error": "side must be BUY or SELL"}
        sym_u = str(symbol or "").upper()
        is_paxg = sym_u.startswith("PAXG")
        if is_paxg and side_u == "SELL":
            return {"ok": False, "error": "PAXG is spot_generic long-only (SELL opening rejected)"}
        fee_bps, slip_bps = self._resolve_costs(sym_u, fee_bps, slip_bps)
        e, t, s = float(entry or 0), float(tp or 0), float(sl or 0)
        if e <= 0 or t <= 0 or s <= 0:
            return {"ok": False, "error": "entry/tp/sl must be > 0"}
        if side_u == "BUY" and not (s < e < t):
            return {"ok": False, "error": "BUY requires SL < entry < TP"}
        if side_u == "SELL" and not (t < e < s):
            return {"ok": False, "error": "SELL requires TP < entry < SL"}
        sign = 1.0 if side_u == "BUY" else -1.0
        fill_entry = e * (1.0 + sign * slip_bps / 10_000.0)
        rdist = abs(fill_entry - s)
        _tp1 = float(tp1) if tp1 else round(fill_entry + sign * rdist * 1.0, 6)
        _tp2 = float(tp2) if tp2 else round(fill_entry + sign * rdist * 2.0, 6)
        _tp3 = float(tp3) if tp3 else round(fill_entry + sign * rdist * 3.5, 6)
        _tp4 = float(tp4) if tp4 else round(t, 6)
        with self._lock:
            from .config import INTRADAY_MAX_TRADES_PER_DAY
            cutoff_24h = time.time() - 86400.0
            n_today = int(self._conn.execute(
                "SELECT COUNT(*) FROM positions WHERE opened_at >= ?",
                (cutoff_24h,),
            ).fetchone()[0])
            if n_today >= INTRADAY_MAX_TRADES_PER_DAY:
                return {"ok": False, "error": f"intraday max trades/day reached ({n_today}/{INTRADAY_MAX_TRADES_PER_DAY})"}
            acct = dict(self._conn.execute(
                "SELECT * FROM account WHERE id=1").fetchone())
            cash = float(acct["cash"])
            if notional is None or notional <= 0:
                risk_usdt = max(0.05, float(acct["equity"]) * float(risk_pct) / 100.0)
                stop_frac = abs(e - s) / e
                notional = min(cash * 0.95, risk_usdt / max(stop_frac, 1e-4))
            notional = min(float(notional), max(0.0, cash))
            if notional < 0.25:
                return {"ok": False, "error": f"insufficient cash ({cash:.2f} USDT)"}
            qty = notional / fill_entry
            fee_open = notional * (fee_bps / 10_000.0)
            pid = f"pb-{uuid.uuid4().hex[:10]}"
            now = time.time()
            self._conn.execute(
                "INSERT INTO positions (id, symbol, tf, side, entry, tp, sl, qty,"
                " notional, fee_open, opened_at, lock_id, status, tp1, tp2, tp3, tp4)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'open',?,?,?,?)",
                (pid, symbol.upper(), tf, side_u, fill_entry, t, s, qty,
                 notional, fee_open, now, lock_id, _tp1, _tp2, _tp3, _tp4))
            self._conn.execute(
                "UPDATE account SET cash = ?, fees_paid = fees_paid + ?, updated_at = ? WHERE id=1",
                (max(0.0, cash - notional - fee_open), fee_open, now))
            self._conn.commit()
            return {"ok": True, "id": pid, "symbol": symbol.upper(), "tf": tf,
                    "side": side_u, "entry": round(fill_entry, 6),
                    "tp": t, "tp1": _tp1, "tp2": _tp2, "tp3": _tp3, "tp4": _tp4,
                    "sl": s, "qty": round(qty, 8),
                    "notional": round(notional, 4), "fee_open": round(fee_open, 6)}

    def mark_and_settle(self, prices: dict[str, float], *,
                        fee_bps: float = DEFAULT_FEE_BPS,
                        slip_bps: float = DEFAULT_SLIP_BPS,
                        partial_tp: bool = False) -> list[dict]:
        """Check open positions against live prices; optional 25%x4 partial TP1-TP4 scaling + BE ratchet."""
        events: list[dict] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM positions WHERE status='open'").fetchall()
            for r in rows:
                px = float(prices.get(r["symbol"]) or 0.0)
                if px <= 0:
                    continue
                side = r["side"]
                sign = 1.0 if side == "BUY" else -1.0
                entry, tp, sl = float(r["entry"]), float(r["tp"]), float(r["sl"])
                risk = abs(entry - sl)
                be_armed = int(r["be_armed"] or 0)
                qty_left = float(r["qty"])
                notional_left = float(r["notional"])
                fee_open_left = float(r["fee_open"])

                # Optional partial TP1..TP4 execution (25% of remaining slices)
                if partial_tp and qty_left > 1e-12:
                    rungs = [
                        (1, r["tp1"], int(r["tp1_done"] or 0)),
                        (2, r["tp2"], int(r["tp2_done"] or 0)),
                        (3, r["tp3"], int(r["tp3_done"] or 0)),
                    ]
                    for idx, lvl, done in rungs:
                        if done or not lvl:
                            continue
                        lvl_f = float(lvl)
                        hit = (px >= lvl_f) if side == "BUY" else (px <= lvl_f)
                        if not hit:
                            continue
                        frac = 0.25 if idx == 1 else (1.0 / 3.0 if idx == 2 else 0.5)
                        sell_qty = qty_left * frac
                        sell_not = notional_left * frac
                        open_fee_slice = fee_open_left * frac
                        # Partial TP uses resting-limit fill at rung level with adverse slip parity
                        fill_lvl = lvl_f * (1.0 - sign * (slip_bps / 10_000.0))
                        fee_close = sell_qty * fill_lvl * (fee_bps / 10_000.0)
                        gross = sign * (fill_lvl - entry) * sell_qty
                        net = gross - open_fee_slice - fee_close
                        now = time.time()
                        acct = dict(self._conn.execute("SELECT * FROM account WHERE id=1").fetchone())
                        new_cash = float(acct["cash"]) + sell_not + gross - fee_close
                        qty_left -= sell_qty
                        notional_left -= sell_not
                        fee_open_left -= open_fee_slice
                        self._conn.execute(
                            f"UPDATE positions SET qty=?, notional=?, fee_open=?, tp{idx}_done=1 WHERE id=?",
                            (qty_left, notional_left, fee_open_left, r["id"]),
                        )
                        self._conn.execute(
                            "UPDATE account SET cash=?, realized=realized+?, fees_paid=fees_paid+?, updated_at=? WHERE id=1",
                            (new_cash, net, fee_close, now),
                        )
                        if idx == 1 and not be_armed:
                            new_sl = entry * (1.0 + sign * (fee_bps * 2.1 / 10_000.0))
                            self._conn.execute("UPDATE positions SET sl=?, be_armed=1 WHERE id=?", (new_sl, r["id"]))
                            sl = new_sl
                            be_armed = 1
                        self._conn.commit()
                        events.append({
                            "ok": True, "id": r["id"], "symbol": r["symbol"], "side": side,
                            "exit_reason": f"TP{idx}_PARTIAL", "exit_price": round(fill_lvl, 6),
                            "pnl_usdt": round(net, 6),
                        })
                    # Refresh row slice values before checking SL / final TP
                    r = self._conn.execute("SELECT * FROM positions WHERE id=?", (r["id"],)).fetchone()

                # BE ratchet at +1R
                if not be_armed and risk > 0 and sign * (px - entry) >= risk:
                    new_sl = entry * (1.0 + sign * (fee_bps * 2.1 / 10_000.0))
                    self._conn.execute(
                        "UPDATE positions SET sl=?, be_armed=1 WHERE id=?",
                        (new_sl, r["id"]))
                    sl = new_sl
                    be_armed = 1
                reason = None
                if (side == "BUY" and px >= tp) or (side == "SELL" and px <= tp):
                    reason = "TP"
                elif (side == "BUY" and px <= sl) or (side == "SELL" and px >= sl):
                    reason = "BE" if be_armed else "SL"
                else:
                    from .config import TIMEFRAMES
                    _tf_meta = TIMEFRAMES.get(str(r["tf"] or "").strip().lower())
                    if _tf_meta and _tf_meta.get("hard_expiry") and r["opened_at"]:
                        _max_m = float(_tf_meta.get("max_duration_min") or _tf_meta["minutes"])
                        if time.time() >= float(r["opened_at"]) + _max_m * 60.0:
                            reason = "TF_EXPIRY"
                sym_fee_bps, sym_slip_bps = self._resolve_costs(r["symbol"], fee_bps, slip_bps)
                if reason:
                    events.append(self._close_locked(
                        r, px, reason, fee_bps=sym_fee_bps, slip_bps=sym_slip_bps))
        return events

    def close_position(self, pos_id: str, exit_price: float,
                       reason: str = "manual",
                       fee_bps: float = DEFAULT_FEE_BPS,
                       slip_bps: float = DEFAULT_SLIP_BPS) -> dict:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM positions WHERE id=? AND status='open'",
                (pos_id,)).fetchone()
            if r is None:
                return {"ok": False, "error": "open position not found"}
            sym_fee_bps, sym_slip_bps = self._resolve_costs(r["symbol"], fee_bps, slip_bps)
            return self._close_locked(r, float(exit_price), reason,
                                      fee_bps=sym_fee_bps, slip_bps=sym_slip_bps)

    def _close_locked(self, r, px: float, reason: str, *,
                      fee_bps: float, slip_bps: float) -> dict:
        sign = 1.0 if r["side"] == "BUY" else -1.0
        fill_exit = px * (1.0 - sign * slip_bps / 10_000.0)
        qty = float(r["qty"])
        entry = float(r["entry"])
        notional = float(r["notional"])
        fee_close = qty * fill_exit * (fee_bps / 10_000.0)
        gross = sign * (fill_exit - entry) * qty
        net = gross - float(r["fee_open"]) - fee_close
        bps = (net / max(notional, 1e-9)) * 10_000.0
        now = time.time()
        acct = dict(self._conn.execute("SELECT * FROM account WHERE id=1").fetchone())
        new_cash = float(acct["cash"]) + notional + gross - fee_close
        new_real = float(acct["realized"]) + net
        new_eq = new_cash
        self._conn.execute(
            "UPDATE positions SET status='closed', closed_at=?, exit_price=?,"
            " exit_reason=?, pnl_usdt=?, pnl_bps=? WHERE id=?",
            (now, fill_exit, reason, net, bps, r["id"]))
        self._conn.execute(
            "UPDATE account SET equity=?, cash=?, realized=?, fees_paid=fees_paid+?, updated_at=? WHERE id=1",
            (new_eq, new_cash, new_real, fee_close, now))
        self._conn.commit()
        return {"ok": True, "id": r["id"], "symbol": r["symbol"],
                "side": r["side"], "exit_reason": reason,
                "exit_price": round(fill_exit, 6),
                "pnl_usdt": round(net, 6), "pnl_bps": round(bps, 2)}

    def status(self, prices: dict[str, float] | None = None) -> dict:
        prices = prices or {}
        with self._lock:
            acct = dict(self._conn.execute("SELECT * FROM account WHERE id=1").fetchone())
            opens = [dict(x) for x in self._conn.execute(
                "SELECT * FROM positions WHERE status='open' ORDER BY opened_at DESC").fetchall()]
            closed = [dict(x) for x in self._conn.execute(
                "SELECT * FROM positions WHERE status='closed' ORDER BY closed_at DESC LIMIT 50").fetchall()]
            unreal = 0.0
            for p in opens:
                px = float(prices.get(p["symbol"]) or 0.0)
                if px > 0:
                    sign = 1.0 if p["side"] == "BUY" else -1.0
                    u = sign * (px - float(p["entry"])) * float(p["qty"])
                    p["mark_price"] = px
                    p["unrealized_usdt"] = round(u, 6)
                    unreal += u
            mtm_equity = float(acct["cash"]) + sum(float(p["notional"]) for p in opens) + unreal
            wins = sum(1 for c in closed if float(c.get("pnl_usdt") or 0) > 0)
            return {
                "ok": True,
                "db": self.path,
                "equity_usdt": round(mtm_equity, 4),
                "cash_usdt": round(float(acct["cash"]), 4),
                "realized_usdt": round(float(acct["realized"]), 4),
                "unrealized_usdt": round(unreal, 4),
                "fees_paid_usdt": round(float(acct["fees_paid"]), 6),
                "open_count": len(opens),
                "closed_count": len(closed),
                "win_count": wins,
                "win_rate": round(wins / len(closed), 4) if closed else None,
                "open": opens,
                "closed": closed,
                "pending": self.list_triggers(status="armed"),
            }

    def arm_trigger(
        self,
        *,
        symbol: str,
        action: str,
        side: str,
        order_type: str,
        trigger_price: float,
        invalidation_price: float,
        sl: float,
        tp: float,
        tp1: float | None = None,
        tp2: float | None = None,
        tp3: float | None = None,
        tp4: float | None = None,
        rr_ratio: float = 1.5,
        expiry_hours: float = 36.0,
        notional: float | None = None,
        risk_pct: float = 1.0,
        now_ts: float | None = None,
    ) -> dict:
        side_u = str(side or "").upper()
        otype_u = str(order_type or "STOP").upper()
        if side_u not in ("BUY", "SELL"):
            return {"ok": False, "error": "side must be BUY or SELL"}
        if str(symbol or "").upper().startswith("PAXG") and side_u == "SELL":
            return {"ok": False, "error": "PAXG is spot_generic long-only (SELL trigger rejected)"}
        if otype_u not in ("STOP", "LIMIT"):
            return {"ok": False, "error": "order_type must be STOP or LIMIT"}
        trig, inv, s, t = float(trigger_price), float(invalidation_price), float(sl), float(tp)
        if trig <= 0 or inv <= 0 or s <= 0 or t <= 0:
            return {"ok": False, "error": "prices must be > 0"}
        if side_u == "BUY" and not (s < trig < t):
            return {"ok": False, "error": "BUY trigger requires SL < trigger < TP"}
        if side_u == "SELL" and not (t < trig < s):
            return {"ok": False, "error": "SELL trigger requires TP < trigger < SL"}
        sign = 1.0 if side_u == "BUY" else -1.0
        rd = abs(trig - s)
        _tp1 = float(tp1) if tp1 else round(trig + sign * rd * 1.0, 6)
        _tp2 = float(tp2) if tp2 else round(trig + sign * rd * 2.0, 6)
        _tp3 = float(tp3) if tp3 else round(trig + sign * rd * 3.5, 6)
        _tp4 = float(tp4) if tp4 else round(t, 6)
        now = float(now_ts if now_ts is not None else time.time())
        tid = f"tr-{uuid.uuid4().hex[:10]}"
        exp_at = now + max(0.05, float(expiry_hours)) * 3600.0
        with self._lock:
            self._conn.execute(
                "INSERT INTO pending_triggers (id, symbol, action, side, order_type,"
                " trigger_price, invalidation_price, sl, tp, rr_ratio, notional, risk_pct,"
                " armed_at, expires_at, status, tp1, tp2, tp3, tp4)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'armed',?,?,?,?)",
                (tid, symbol.upper(), str(action), side_u, otype_u,
                 trig, inv, s, t, float(rr_ratio), notional, float(risk_pct), now, exp_at,
                 _tp1, _tp2, _tp3, _tp4),
            )
            self._conn.commit()
        return {"ok": True, "id": tid, "symbol": symbol.upper(), "action": action,
                "side": side_u, "order_type": otype_u, "trigger_price": trig,
                "invalidation_price": inv, "sl": s, "tp": t,
                "tp1": _tp1, "tp2": _tp2, "tp3": _tp3, "tp4": _tp4,
                "expires_at": exp_at}

    def cancel_trigger(self, trig_id: str, reason: str = "manual", now_ts: float | None = None) -> dict:
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            r = self._conn.execute(
                "SELECT id FROM pending_triggers WHERE id=? AND status='armed'", (trig_id,)
            ).fetchone()
            if r is None:
                return {"ok": False, "error": "armed trigger not found"}
            self._conn.execute(
                "UPDATE pending_triggers SET status='canceled', cancel_reason=?, resolved_at=? WHERE id=?",
                (reason, now, trig_id),
            )
            self._conn.commit()
        return {"ok": True, "id": trig_id, "status": "canceled", "reason": reason}

    def list_triggers(self, status: str | None = None) -> list[dict]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM pending_triggers WHERE status=? ORDER BY armed_at DESC", (status,)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM pending_triggers ORDER BY armed_at DESC LIMIT 50"
                ).fetchall()
            return [dict(x) for x in rows]

    def process_triggers(self, prices: dict[str, float], *, now_ts: float | None = None) -> list[dict]:
        """Evaluate armed triggers: cancel on invalidation/expiry, fill on touch (STOP taker) or strict penetration (LIMIT maker)."""
        from . import venue_profiles as vp
        prof = vp.get_active_profile()
        spot_prof = vp.builtin_presets()["spot_generic"]
        if prof.id == "spot_generic" and prof.bnb_discount_enabled:
            spot_prof.bnb_discount_enabled = True
        now = float(now_ts if now_ts is not None else time.time())
        events: list[dict] = []
        with self._lock:
            armed = self._conn.execute(
                "SELECT * FROM pending_triggers WHERE status='armed'"
            ).fetchall()
            for tr in armed:
                sym = str(tr["symbol"]).upper()
                px = float(prices.get(sym) or 0.0)
                if now >= float(tr["expires_at"]):
                    self.cancel_trigger(tr["id"], reason="expired", now_ts=now)
                    events.append({"id": tr["id"], "symbol": sym, "event": "expired"})
                    continue
                if px <= 0:
                    continue
                side = str(tr["side"]).upper()
                inv = float(tr["invalidation_price"])
                trig = float(tr["trigger_price"])
                inv_hit = (px <= inv) if side == "BUY" else (px >= inv)
                if inv_hit:
                    self.cancel_trigger(tr["id"], reason="invalidated", now_ts=now)
                    events.append({"id": tr["id"], "symbol": sym, "event": "invalidated", "price": px})
                    continue
                sym_prof = spot_prof if sym.startswith("PAXG") else prof
                otype = str(tr["order_type"]).upper()
                if otype == "LIMIT":
                    # Strict penetration required for post-only maker fills
                    hit = (px < trig) if side == "BUY" else (px > trig)
                    fee_side = sym_prof.fee_rt_bps_only(maker=True) / 2.0
                    slip_side = 0.0
                else:
                    # STOP crosses spread into momentum -> ALWAYS taker + slippage
                    hit = (px >= trig) if side == "BUY" else (px <= trig)
                    fee_side = sym_prof.fee_rt_bps_only(maker=False) / 2.0
                    slip_side = sym_prof.slippage_bps
                if not hit:
                    continue
                opened = self.open_position(
                    symbol=sym, tf="trigger", side=side,
                    entry=trig, tp=float(tr["tp"]), sl=float(tr["sl"]),
                    tp1=tr["tp1"], tp2=tr["tp2"], tp3=tr["tp3"], tp4=tr["tp4"],
                    notional=tr["notional"], risk_pct=float(tr["risk_pct"]),
                    lock_id=tr["id"], fee_bps=fee_side, slip_bps=slip_side,
                )
                if opened.get("ok"):
                    self._conn.execute(
                        "UPDATE pending_triggers SET status='filled', position_id=?, resolved_at=? WHERE id=?",
                        (opened["id"], now, tr["id"]),
                    )
                    self._conn.commit()
                    events.append({"id": tr["id"], "symbol": sym, "event": "filled", "position": opened})
        return events

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_GLOBAL_PAPER: LocalPaperBook | None = None


def get_paper_book() -> LocalPaperBook:
    global _GLOBAL_PAPER
    if _GLOBAL_PAPER is None:
        _GLOBAL_PAPER = LocalPaperBook()
    return _GLOBAL_PAPER
