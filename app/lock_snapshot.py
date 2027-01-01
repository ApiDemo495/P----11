"""Phase 3 (1-2): one immutable trade snapshot for the whole card.

The card used to print TP:SL, R:R and P&L from several places, and they
could disagree (a hard-coded "2.00:1" beside a 1.61:1 pair). Everything
that shows a ratio, an R-multiple or a P&L must come from ONE
``LockSnapshot`` built from ``(lock_id, side, entry, tp, sl)``. The ratio
is recomputed from those three prices every time — it is never stored
or copied from a label.

Pure arithmetic only: no I/O, no network, no randomness.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import math
from dataclasses import dataclass

#: BTC lot used by the 0.01-BTC P&L preview (user order, Phase 3).
PREVIEW_QTY_BTC = 0.01
#: a target closer than this many R to the live spot is flagged
R_FLOOR = 1.0


def _finite_pos(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _side_sign(side) -> int:
    s = str(side or "").strip().upper()
    if s in ("BUY", "LONG", "1", "+1"):
        return 1
    if s in ("SELL", "SHORT", "-1"):
        return -1
    return 0


@dataclass(frozen=True)
class LockSnapshot:
    lock_id: str | None
    side: str            # "BUY" | "SELL"
    entry: float
    tp: float
    sl: float
    #: horizon (contract TP4) window length in minutes — 40/60/130/247/360;
    #: None when the caller has no timeframe. Labels only, never math.
    minutes: int | None = None

    # ── construction ────────────────────────────────────────────────
    @classmethod
    def build(cls, *, lock_id, side, entry, tp, sl,
              minutes=None) -> LockSnapshot | None:
        """Return a snapshot, or None when the levels do not form a valid
        trade (wrong side ordering, non-positive prices, zero risk)."""
        sign = _side_sign(side)
        e, t, s = _finite_pos(entry), _finite_pos(tp), _finite_pos(sl)
        if sign == 0 or e is None or t is None or s is None:
            return None
        if sign > 0 and not (t > e > s):
            return None
        if sign < 0 and not (s > e > t):
            return None
        try:
            m = int(minutes) if minutes else None
        except (TypeError, ValueError):
            m = None
        return cls(lock_id=(str(lock_id) if lock_id else None),
                   side="BUY" if sign > 0 else "SELL",
                   entry=e, tp=t, sl=s, minutes=m)

    # ── geometry (always from the three prices) ─────────────────────
    @property
    def sign(self) -> int:
        return 1 if self.side == "BUY" else -1

    @property
    def risk(self) -> float:
        return abs(self.entry - self.sl)

    def ratio(self) -> float:
        """Reward:risk of the full TP vs the stop, from (entry, tp, sl)."""
        return abs(self.tp - self.entry) / self.risk

    def ratio_label(self) -> str:
        """e.g. ``2.00:1`` — derived, never typed in."""
        return f"{self.ratio():.2f}:1"

    # ── contract wording (labels only; numbers stay derived) ─────────
    def contract_label(self) -> str:
        """``TP4 (40m)`` — the contract's horizon rung. Every timeframe
        carries 4 targets (TIMEFRAMES[*]["targets"]), so the sealed
        (entry, tp, sl) pair is always the TP4 trade; ``minutes`` names
        the horizon window (40/60/130/247/360)."""
        return f"TP4 ({int(self.minutes)}m)" if self.minutes else "TP4"

    def contract_ratio_text(self) -> str:
        """``CONTRACT ratio TP4 (40m):SL = 1.61`` — the sealed pair's own
        measured ratio, named for the contract rung it belongs to."""
        return (f"CONTRACT ratio {self.contract_label()}:SL = "
                f"{self.ratio():.2f}")

    def interim_r_text(self, tp1_level: float | None = None,
                       tp1_minutes: int | None = None) -> str:
        """``TP1 (10m) interim R = 0.53`` — the R multiple at the first
        tracked rung. With no explicit rung given, the TP1 level is
        re-derived from the sealed pair through the contract ladder
        (``contracts.build_ladder`` — the same fractions the rungs are
        sealed with), so the number matches the card's Rung 1 row."""
        level = _finite_pos(tp1_level)
        m1 = tp1_minutes
        if level is None:
            try:
                from .contracts import build_ladder
                targets = self._targets()
                if targets and len(targets) >= 2:
                    rungs = build_ladder(self.entry, self.sign, self.tp,
                                         targets)
                    if rungs:
                        level = float(rungs[0]["level"])
                        m1 = m1 or int(rungs[0].get("minutes") or 0)
            except Exception:                # noqa: BLE001 — label fallback
                level = None
        if level is None:
            return ""
        if not m1:
            try:
                targets = self._targets()
                m1 = int(targets[0]) if targets else None
            except Exception:                # noqa: BLE001 — label fallback
                m1 = None
        tag = f"TP1 ({int(m1)}m)" if m1 else "TP1"
        return f"{tag} interim R = {self.r_of(level):.2f}"

    def _targets(self) -> list[int]:
        """The contract's 4 target minutes for this horizon (pure lookup)."""
        if not self.minutes:
            return []
        try:
            from .config import TIMEFRAMES
            for spec in TIMEFRAMES.values():
                tg = list(spec.get("targets") or [])
                if tg and int(tg[-1]) == int(self.minutes):
                    return [int(x) for x in tg]
        except Exception as _sexc:  # noqa: BLE001, S110 — label lookup
            _silence_rec("lock_snapshot:146", _sexc)
        return []

    def r_of(self, price: float) -> float:
        """Signed R-multiple of ``price`` against the LOCKED stop distance."""
        return self.sign * (float(price) - self.entry) / self.risk

    def r_live(self, spot: float) -> float | None:
        """Locked TP distance expressed in R from the LIVE spot.

        Reward = the distance spot → TP, risk = the distance spot → SL. This is
        the R:R the trader would actually get entering at spot now."""
        sp = _finite_pos(spot)
        if sp is None:
            return None
        reward = self.sign * (self.tp - sp)
        risk = self.sign * (sp - self.sl)
        if risk <= 0:
            return None
        return reward / risk

    def drift_bp(self, spot: float) -> float | None:
        sp = _finite_pos(spot)
        if sp is None:
            return None
        return (sp - self.entry) / self.entry * 1e4

    def pnl_preview(self, spot: float | None, qty: float = PREVIEW_QTY_BTC) -> dict:
        """P&L of ``qty`` units if TP or SL is hit, from the LOCKED entry and
        from the LIVE spot (the entry the trader would really get)."""
        out = {"qty": qty}
        for key, px in (("locked", self.entry),
                        ("spot", _finite_pos(spot))):
            if px is None:
                out[key] = None
                continue
            tp_pnl = self.sign * (self.tp - px) * qty
            sl_pnl = self.sign * (self.sl - px) * qty
            out[key] = {"entry": px,
                        "tp_pnl": round(tp_pnl, 2),
                        "sl_pnl": round(sl_pnl, 2),
                        "tp_r": round(self.sign * (self.tp - px) / self.risk, 3),
                        "sl_r": round(self.sign * (self.sl - px) / self.risk, 3)}
        return out

    def to_dict(self, spot: float | None = None) -> dict:
        d = {"lock_id": self.lock_id, "side": self.side, "entry": self.entry,
             "tp": self.tp, "sl": self.sl, "ratio": round(self.ratio(), 4),
             "ratio_label": self.ratio_label(),
             "minutes": self.minutes,
             "contract_ratio_text": self.contract_ratio_text(),
             "interim_r_text": self.interim_r_text()}
        if spot is not None:
            d["spot"] = float(spot)
            d["r_live"] = (None if self.r_live(spot) is None
                           else round(self.r_live(spot), 3))
            d["drift_bp"] = (None if self.drift_bp(spot) is None
                             else round(self.drift_bp(spot), 2))
            d["warn_below_1R"] = bool(self.r_live(spot) is not None
                                      and self.r_live(spot) < R_FLOOR)
        return d


def tp_warnings(snap: LockSnapshot, spot: float | None,
                stale: bool = False) -> list[str]:
    """Plain-text drift warnings for the card (empty when all clear)."""
    out: list[str] = []
    if stale:
        out.append("STALE — the locked levels are older than the live tape")
    rl = snap.r_live(spot) if spot is not None else None
    if rl is not None and rl < R_FLOOR:
        out.append(f"drift: live spot leaves the TP only {rl:.2f}R away "
                   f"(< {R_FLOOR:.1f}R) — the locked pair still stands")
    return out
