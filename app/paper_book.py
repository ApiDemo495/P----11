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
        row = self._conn.execute("SELECT id FROM account WHERE id=1").fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO account (id, equity, cash, realized, fees_paid, updated_at)"
                " VALUES (1, ?, ?, 0.0, 0.0, ?)",
                (self.initial_equity, self.initial_equity, time.time()))
            self._conn.commit()

    def open_position(self, *, symbol: str, tf: str, side: str,
                      entry: float, tp: float, sl: float,
                      notional: float | None = None,
                      risk_pct: float = 1.0,
                      lock_id: str | None = None,
                      fee_bps: float = DEFAULT_FEE_BPS,
                      slip_bps: float = DEFAULT_SLIP_BPS) -> dict:
        side_u = str(side or "").upper()
        if side_u not in ("BUY", "SELL"):
            return {"ok": False, "error": "side must be BUY or SELL"}
        e, t, s = float(entry or 0), float(tp or 0), float(sl or 0)
        if e <= 0 or t <= 0 or s <= 0:
            return {"ok": False, "error": "entry/tp/sl must be > 0"}
        if side_u == "BUY" and not (s < e < t):
            return {"ok": False, "error": "BUY requires SL < entry < TP"}
        if side_u == "SELL" and not (t < e < s):
            return {"ok": False, "error": "SELL requires TP < entry < SL"}
        sign = 1.0 if side_u == "BUY" else -1.0
        fill_entry = e * (1.0 + sign * slip_bps / 10_000.0)
        with self._lock:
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
                " notional, fee_open, opened_at, lock_id, status)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'open')",
                (pid, symbol.upper(), tf, side_u, fill_entry, t, s, qty,
                 notional, fee_open, now, lock_id))
            self._conn.execute(
                "UPDATE account SET cash = ?, fees_paid = fees_paid + ?, updated_at = ? WHERE id=1",
                (max(0.0, cash - notional - fee_open), fee_open, now))
            self._conn.commit()
            return {"ok": True, "id": pid, "symbol": symbol.upper(), "tf": tf,
                    "side": side_u, "entry": round(fill_entry, 6),
                    "tp": t, "sl": s, "qty": round(qty, 8),
                    "notional": round(notional, 4), "fee_open": round(fee_open, 6)}

    def mark_and_settle(self, prices: dict[str, float], *,
                        fee_bps: float = DEFAULT_FEE_BPS,
                        slip_bps: float = DEFAULT_SLIP_BPS) -> list[dict]:
        """Check open positions against live prices; ratchet BE at +1R, fill TP/SL."""
        closed: list[dict] = []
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
                # BE ratchet at +1R
                if not r["be_armed"] and risk > 0 and sign * (px - entry) >= risk:
                    new_sl = entry * (1.0 + sign * (fee_bps * 2.1 / 10_000.0))
                    self._conn.execute(
                        "UPDATE positions SET sl=?, be_armed=1 WHERE id=?",
                        (new_sl, r["id"]))
                    sl = new_sl
                reason = None
                if (side == "BUY" and px >= tp) or (side == "SELL" and px <= tp):
                    reason = "TP"
                elif (side == "BUY" and px <= sl) or (side == "SELL" and px >= sl):
                    reason = "BE" if r["be_armed"] else "SL"
                if reason:
                    closed.append(self._close_locked(
                        r, px, reason, fee_bps=fee_bps, slip_bps=slip_bps))
        return closed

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
            return self._close_locked(r, float(exit_price), reason,
                                      fee_bps=fee_bps, slip_bps=slip_bps)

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
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_GLOBAL_PAPER: LocalPaperBook | None = None


def get_paper_book() -> LocalPaperBook:
    global _GLOBAL_PAPER
    if _GLOBAL_PAPER is None:
        _GLOBAL_PAPER = LocalPaperBook()
    return _GLOBAL_PAPER
