#!/usr/bin/env python3
"""Single-command data-lake health check & maintenance tool.

Inspects `lake.db`, `research_basket.db`, and `macro.db` (all gitignored under
`data/market_store/`) for row counts, date span, staleness, and gaps.

Usage:
  .venv/bin/python scripts/maintain_data.py            # audit only (read-only)
  .venv/bin/python scripts/maintain_data.py --refresh  # refresh macro.db + top up recent klines
  .venv/bin/python scripts/maintain_data.py --json     # machine-readable report
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STORE_DIR = ROOT / "data" / "market_store"
LAKE_DB = STORE_DIR / "lake.db"
BASKET_DB = STORE_DIR / "research_basket.db"
MACRO_DB = STORE_DIR / "macro.db"


def _audit_ohlcv_db(path: Path, expected_market: str | None = None) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path), "symbols": {}}
    now_ms = int(time.time() * 1000)
    con = sqlite3.connect(str(path))
    try:
        where = "WHERE interval='1h'" + (f" AND market='{expected_market}'" if expected_market else "")
        rows = con.execute(
            f"SELECT symbol, market, COUNT(*), MIN(open_time_ms), MAX(open_time_ms) "
            f"FROM bars {where} GROUP BY symbol, market ORDER BY symbol, market"
        ).fetchall()
        syms: dict[str, Any] = {}
        stale_count = 0
        for sym, mkt, cnt, mn, mx in rows:
            age_h = round(max(0.0, (now_ms - int(mx)) / 3_600_000.0), 1) if mx else None
            is_stale = age_h is None or age_h > 48.0
            if is_stale:
                stale_count += 1
            syms[f"{sym}:{mkt}"] = {
                "bars_1h": int(cnt),
                "first_day": dt.datetime.fromtimestamp(int(mn) / 1000, dt.UTC).strftime("%Y-%m-%d") if mn else None,
                "last_day": dt.datetime.fromtimestamp(int(mx) / 1000, dt.UTC).strftime("%Y-%m-%d") if mx else None,
                "age_hours": age_h,
                "stale": is_stale,
            }
        fund_cnt = 0
        try:
            fund_cnt = int(con.execute("SELECT COUNT(*) FROM funding").fetchone()[0])
        except sqlite3.OperationalError:
            fund_cnt = 0
        return {
            "exists": True,
            "path": str(path),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 1),
            "symbol_count": len(syms),
            "stale_symbols": stale_count,
            "funding_rows": fund_cnt,
            "symbols": syms,
        }
    finally:
        con.close()


def audit_all() -> dict[str, Any]:
    from app.macro_data import latest_macro_context
    lake = _audit_ohlcv_db(LAKE_DB)
    basket = _audit_ohlcv_db(BASKET_DB, expected_market="futures_um")
    macro = latest_macro_context(MACRO_DB)
    macro_stale = [k for k, v in (macro.get("series") or {}).items() if v.get("stale")]
    return {
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "lake_db": lake,
        "research_basket_db": basket,
        "macro_db": {
            "exists": MACRO_DB.exists(),
            "size_mb": round(MACRO_DB.stat().st_size / (1024 * 1024), 2) if MACRO_DB.exists() else 0.0,
            "ok": bool(macro.get("ok")),
            "liquidity_regime": macro.get("liquidity_regime"),
            "macro_regime": macro.get("macro_regime"),
            "series_count": len(macro.get("series") or {}),
            "stale_series": macro_stale,
            "global": macro.get("global"),
        },
        "healthy": (
            lake.get("stale_symbols", 1) == 0
            and basket.get("stale_symbols", 1) == 0
            and bool(macro.get("ok"))
            and len(macro_stale) == 0
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit and maintain P----11 local data stores.")
    ap.add_argument("--refresh", action="store_true", help="Refresh macro.db and top up recent lake/basket bars.")
    ap.add_argument("--json", action="store_true", help="Print JSON output.")
    args = ap.parse_args()

    if args.refresh:
        from app.data_lake import top_up_recent_lake
        from app.macro_data import refresh_macro_db
        m_res = refresh_macro_db(MACRO_DB)
        print(f"macro refresh ok={m_res.get('ok')} errs={len(m_res.get('errors') or [])}")
        try:
            l_res = top_up_recent_lake(hours=240)
            print(f"lake top-up: {l_res}")
        except Exception as exc:
            print(f"lake top-up warning: {exc}")

    report = audit_all()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== P----11 DATA HEALTH ({report['asof_utc'][:19]}Z) | healthy={report['healthy']} ===")
        for label in ("lake_db", "research_basket_db"):
            d = report[label]
            print(f"[{label}] size={d.get('size_mb', 0)}MB syms={d.get('symbol_count', 0)} stale={d.get('stale_symbols', '?')} funding={d.get('funding_rows', 0)}")
            for k, v in (d.get("symbols") or {}).items():
                st = "STALE" if v["stale"] else "OK"
                print(f"  {k:22s} {st:5s} n={v['bars_1h']:6d}  {v['first_day']}..{v['last_day']} (age {v['age_hours']}h)")
        md = report["macro_db"]
        print(f"[macro_db] size={md['size_mb']}MB series={md['series_count']} stale={md['stale_series']} liq={md['liquidity_regime']} macro={md['macro_regime']}")
        if md.get("global"):
            g = md["global"]
            print(f"  CoinGecko global: BTC.D={g.get('btc_dominance_pct')}% ETH.D={g.get('eth_dominance_pct')}% Δ24h={g.get('mcap_change_24h_pct')}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
