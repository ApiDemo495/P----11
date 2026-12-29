"""Lean configuration for the P----11 Quant Core."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAKE_DIR = ROOT / "data" / "market_store"
LAKE_DB_PATH = LAKE_DIR / "lake.db"

SYMBOLS: dict[str, str] = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "BNB": "BNBUSDT",
    "SOL": "SOLUSDT",
    "PAXG": "PAXGUSDT",
}
SYMBOL_ORDER: tuple[str, ...] = ("BTC", "ETH", "BNB", "SOL", "PAXG")
CRYPTO_FUTURES_ASSETS: tuple[str, ...] = ("BTC", "ETH", "BNB", "SOL")

TIMEFRAMES: dict[str, dict] = {
    "tf1": {"label": "4h", "hours": 4, "minutes": 240},
    "tf2": {"label": "8h", "hours": 8, "minutes": 480},
    "tf3": {"label": "12h", "hours": 12, "minutes": 720},
    "tf4": {"label": "24h", "hours": 24, "minutes": 1440},
    "tf5": {"label": "48h", "hours": 48, "minutes": 2880},
}
TF_ORDER: tuple[str, ...] = ("tf1", "tf2", "tf3", "tf4", "tf5")
TWO_TO_ONE_LANE = "tf5"

GRC_INTERVAL_SECONDS = 240
BACKFILL_BARS = 500
DEFAULT_EQUITY_USDT = float(os.environ.get("P11_EQUITY_USDT", "10.0"))
MIN_NOTIONAL_USDT = 5.0

# 2026 Binance VIP 0 round-trip fees (bps).
MAKER_RT_BPS: dict[str, float] = {
    "BTC": 4.0,
    "ETH": 4.0,
    "BNB": 3.6,   # 10% BNB discount
    "SOL": 4.0,
    "PAXG": 20.0, # Spot-only (no USD-M future)
}
TAKER_RT_BPS: dict[str, float] = {
    "BTC": 10.0,
    "ETH": 10.0,
    "BNB": 9.0,   # 10% BNB discount
    "SOL": 10.0,
    "PAXG": 20.0, # Spot-only (0.10% / 0.10%)
}

BINANCE_VISION_REST = "https://data-api.binance.vision"
BINANCE_VISION_WS = "wss://data-stream.binance.vision:443/stream"
FEED_MODE = os.environ.get("FEED_MODE", "live").strip().lower()
