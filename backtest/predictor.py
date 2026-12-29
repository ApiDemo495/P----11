"""The app's own prediction logic, adapted to a slice of history.

Direction: app/engine.py PredictionEngine.compute_asset (CCI fusion
+ direction ladder — the same code that issues live calls), run on a
MarketFeed whose tape is the slice. Levels: app/moves_risk.risk_block
(measured q80-MAE stop, TP = 2x stop — the app's frozen 2:1 block).
The series' bars are treated as 1-minute bars, matching the app's
native tape; the horizon is the app's TF1 window (22 bars).
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass

from .slice import SliceView
# Spacing of the tape this harness walks, in MINUTES. The TP/SL
# block measures a HOLDING PERIOD; without this it measured a
# BAR COUNT, so a 1h tape silently produced 22-HOUR stops for a
# 22-minute horizon (app/moves_risk.moves_stats, 2026-11-26).
_BAR_MINUTES = {"1m": 1.0, "5m": 5.0, "15m": 15.0, "30m": 30.0,
                "1h": 60.0, "2h": 120.0, "4h": 240.0}.get(
                    os.environ.get("BACKTEST_TF", "15m"), 15.0)

HORIZON = 22          # bars (app TF1 window)


@dataclass
class Signal:
    direction: int    # +1 long / -1 short
    entry: float
    sl: float
    tp: float
    confidence: float
    tier: str = ""


class AppPredictor:
    def __init__(self, tf: str = "tf1"):
        from app.engine import PredictionEngine
        from app.feed import MarketFeed

        async def _emit(_msg):
            pass

        self.feed = MarketFeed()
        self.engine = PredictionEngine(self.feed, _emit)
        self.tf = tf
        self._booted = False
        # BACKTEST_RECORD=1 replays the app's live learning too (CCI
        # weight updates, brain RPE, physics/emotion reward learning)
        self.record = os.environ.get("BACKTEST_RECORD") == "1"

    def boot(self) -> None:
        async def _b():
            await self.engine.start()
            for _ in range(200):
                if self.engine.phase == "live":
                    break
                await asyncio.sleep(0.05)
        asyncio.run(_b())
        # RECEIPT DETERMINISM: engine.start() launches the genesis
        # worker, whose first generation_pass races the walk (and every
        # 600 s of wall-clock afterwards rewrites the pool mid-run) —
        # two identical-code runs otherwise diverge. The harness owns
        # the environment: freeze the pool here; live keeps its worker.
        try:
            self.engine.genesis.stop()
        except Exception:  # noqa: BLE001, S110
            pass
        self._booted = True

    def pack(self, view: SliceView, symbol: str) -> dict:
        """Full engine result pack for every timeframe (one pass)."""
        if not self._booted:
            self.boot()
        st = self.feed.state(symbol)
        bars = view.bars
        st.times = [b.t for b in bars]
        st.opens = [b.o for b in bars]
        st.highs = [b.h for b in bars]
        st.lows = [b.l for b in bars]
        st.closes = [b.c for b in bars]
        st.volumes = [b.v for b in bars]
        st.sources = ["backtest"] * len(bars)
        st.live_price = bars[-1].c
        st.live_open, st.live_high = bars[-1].o, bars[-1].h
        st.live_low = bars[-1].l
        st.day_open = bars[0].o
        return self.engine.compute_asset(symbol, record=self.record,
                                         display=False)

    def predict(self, view: SliceView, symbol: str) -> Signal | None:
        res = self.pack(view, symbol)[self.tf]
        direction = int(res.get("direction") or 0)
        if direction == 0:
            return None
        from app.moves_risk import risk_block
        # `bars`/`st` used to be read here, but they are locals of pack()
        # — every predict() call died with NameError, which the CLI
        # swallowed as "no signal" (a silent zero-trade backtest).
        bars = list(view.bars)
        if not bars:
            return None
        entry = float(bars[-1].c)
        closes = [float(b.c) for b in bars]
        highs = [float(b.h) for b in bars]
        lows = [float(b.l) for b in bars]
        blk = risk_block(entry, direction, HORIZON,
                         float(res.get("confidence") or 0.0),
                         closes, highs, lows,
                         atr=float(res.get("atr") or 0.0),
                         bar_minutes=_BAR_MINUTES)
        if blk.get("tp") is None or blk.get("sl") is None:
            return None
        return Signal(direction, entry, float(blk["sl"]), float(blk["tp"]),
                      float(res.get("confidence") or 0.0),
                      str(res.get("tier") or ""))