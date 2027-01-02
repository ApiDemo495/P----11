#!/usr/bin/env python3
"""Step 14/15 (A4): Standalone headless shadow logger for HEDGE_MOE+CONF.

Can be run via cron (`scripts/setup_shadow_cron.sh`), systemd timer, or GitHub Actions
(`.github/workflows/shadow_log.yml`) — even when the dashboard browser tab is closed.
If `data/market_store/lake.db` is absent (e.g., on a fresh GitHub runner), uses a
clean public Binance REST fetch (`data-api.binance.vision` spot + `fapi.binance.com`
perp/funding) into a temporary gitignored cache DB. Zero fake data.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import frontier_live as fl

CORE = ("BTC", "ETH", "SOL", "BNB")
TMP_DB = ROOT / "data" / ".shadow_live_cache.db"


def _get_json(url: str) -> list:
    req = urllib.request.Request(url, headers={"User-Agent": "P11-ShadowLogger/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return list(json.loads(resp.read().decode("utf-8", errors="replace")))


def _hydrate_temp_db(db_path: Path) -> bool:
    """Fetch last 240h public klines + funding into temp sqlite DB when lake.db is absent."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            """CREATE TABLE IF NOT EXISTS bars (
                symbol TEXT, market TEXT, interval TEXT, open_time_ms INTEGER,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                trades INTEGER, taker_buy_base REAL,
                PRIMARY KEY(symbol, market, interval, open_time_ms)
            )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS funding (
                symbol TEXT, market TEXT, open_time_ms INTEGER, funding_rate REAL,
                PRIMARY KEY(symbol, market, open_time_ms)
            )"""
        )
        for base in CORE:
            pair = f"{base}USDT"
            fut = _get_json(f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=1h&limit=240")
            spot = _get_json(f"https://data-api.binance.vision/api/v3/klines?symbol={pair}&interval=1h&limit=240")
            fnd = _get_json(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&limit=100")
            con.executemany(
                "INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(pair, "futures_um", "1h", int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), int(k[8]), float(k[9])) for k in fut],
            )
            con.executemany(
                "INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(pair, "spot", "1h", int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), int(k[8]), float(k[9])) for k in spot],
            )
            con.executemany(
                "INSERT OR REPLACE INTO funding VALUES (?,?,?,?)",
                [(pair, "futures_um", int(x["fundingTime"]), float(x["fundingRate"])) for x in fnd],
            )
        con.commit()
        return True
    except Exception as exc:
        print(f"WARN live fallback fetch unavailable: {type(exc).__name__}: {exc}", flush=True)
        return False
    finally:
        con.close()


def main() -> int:
    if not fl.LAKE_DB.is_file():
        print("lake.db absent — attempting public Binance REST fetch into temp cache...", flush=True)
        if not _hydrate_temp_db(TMP_DB):
            print("SKIP: no market database reachable in this environment.", flush=True)
            return 0
        fl.LAKE_DB = TMP_DB

    for sym in CORE:
        st = fl.frontier_live_state(sym)
        if not st.get("ok"):
            print(f"SKIP {sym}: {st.get('reason')}", flush=True)
            continue
        hm = st.get("hedge_moe_conformal") or {}
        print(
            f"LOG {sym}: action={hm.get('action')} score={hm.get('score')} "
            f"conf={hm.get('conformal_pass')} as_of_ms={st.get('as_of_ms')}",
            flush=True,
        )

    sc = fl.frontier_shadow_scorecard()
    print("SCORECARD:", json.dumps({
        "n_logged": sc.get("n_logged"),
        "n_signals": sc.get("n_signals"),
        "n_resolved": sc.get("n_resolved"),
        "n_pending": sc.get("n_pending"),
        "moe_stats": sc.get("moe_stats"),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
