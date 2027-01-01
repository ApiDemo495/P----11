"""Real-world macro & crypto-liquidity data store (`data/market_store/macro.db`).

Why this exists
---------------
Price-only indicators share the same tape and cannot distinguish an
expanding-liquidity bull trend from a dollar-squeeze macro selloff. This
module ingests and serves genuinely orthogonal, keyless public datasets:

- DefiLlama stablecoin supply (`stablecoin_mcap_usd`) — crypto liquidity
- DefiLlama total DeFi TVL (`defi_tvl_usd`) — on-chain risk appetite
- FRED Broad USD Index (`dxy_broad`, lagged 2d for publication honesty)
- FRED US 10Y Treasury Yield (`us10y_yield`, lagged 2d)
- FRED CBOE VIX (`vix`, lagged 1d)
- FRED High-Yield Credit Spread (`hy_spread`, lagged 2d)
- FRED Effective Fed Funds (`fedfunds`, lagged 30d monthly release)
- Alternative.me Fear & Greed (`fng_index`, display/research only)
- CoinGecko Global snapshot (`btc_dominance`, `eth_dominance`, total mcap/vol)

All data lands in gitignored `data/market_store/macro.db` (SQLite WAL,
idempotent `INSERT OR REPLACE`, manifest-tracked). On network error, existing
rows are preserved and staleness is surfaced explicitly — never fabricated.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MACRO_DB = ROOT / "data" / "market_store" / "macro.db"
_LOCK = threading.RLock()

USER_AGENT = "P11-QuantDashboard/1.0 (+https://github.com/ApiDemo495/P----11)"
HTTP_TIMEOUT_S = 20.0

# Publication lag (calendar days) enforced on causal backtest joins so no
# series is ever visible before its real-world release timestamp.
SERIES_META: dict[str, dict[str, Any]] = {
    "stablecoin_mcap_usd": {"label": "Stablecoin Supply (USD)", "source": "defillama", "lag_days": 1, "unit": "USD", "max_age_days": 4},
    "defi_tvl_usd": {"label": "Total DeFi TVL (USD)", "source": "defillama", "lag_days": 1, "unit": "USD", "max_age_days": 4},
    "dxy_broad": {"label": "Broad USD Index (DTWEXBGS)", "source": "fred", "lag_days": 2, "unit": "idx", "max_age_days": 10},
    "us10y_yield": {"label": "US 10Y Yield (DGS10)", "source": "fred", "lag_days": 2, "unit": "%", "max_age_days": 10},
    "vix": {"label": "CBOE VIX (VIXCLS)", "source": "fred", "lag_days": 1, "unit": "idx", "max_age_days": 8},
    "hy_spread": {"label": "US HY OAS (BAMLH0A0HYM2)", "source": "fred", "lag_days": 2, "unit": "%", "max_age_days": 10},
    "fedfunds": {"label": "Fed Funds Rate (FEDFUNDS)", "source": "fred", "lag_days": 30, "unit": "%", "max_age_days": 65},
    "fng_index": {"label": "Fear & Greed (Display Only)", "source": "alternative_me", "lag_days": 1, "unit": "0-100", "max_age_days": 4},
}

FRED_SERIES = {
    "dxy_broad": "DTWEXBGS",
    "us10y_yield": "DGS10",
    "vix": "VIXCLS",
    "hy_spread": "BAMLH0A0HYM2",
    "fedfunds": "FEDFUNDS",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS series_daily (
    series TEXT NOT NULL,
    day_ms INTEGER NOT NULL,
    value REAL NOT NULL,
    source TEXT NOT NULL,
    lag_days INTEGER NOT NULL DEFAULT 1,
    fetched_at_ms INTEGER NOT NULL,
    PRIMARY KEY (series, day_ms)
);
CREATE INDEX IF NOT EXISTS idx_series_day ON series_daily(series, day_ms);
CREATE TABLE IF NOT EXISTS global_snapshot (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    fetched_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS manifest (
    series TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    rows INTEGER NOT NULL,
    first_day TEXT,
    last_day TEXT,
    status TEXT NOT NULL,
    last_error TEXT,
    updated_at_ms INTEGER NOT NULL
);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    p = Path(db_path or MACRO_DB)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=30.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.executescript(SCHEMA_SQL)
    return con


def _http_get(url: str, timeout: float = HTTP_TIMEOUT_S) -> bytes:
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _day_str_to_ms(s: str) -> int:
    d = dt.datetime.strptime(s.strip(), "%Y-%m-%d").replace(tzinfo=dt.UTC)
    return int(d.timestamp() * 1000)


def _ms_to_day_str(ms: int | None) -> str | None:
    if ms is None:
        return None
    return dt.datetime.fromtimestamp(ms / 1000.0, dt.UTC).strftime("%Y-%m-%d")


def _upsert_series(
    con: sqlite3.Connection,
    series: str,
    rows: list[tuple[int, float]],
    status: str = "ok",
    err: str = "",
) -> int:
    meta = SERIES_META[series]
    now_ms = int(time.time() * 1000)
    clean = [
        (series, int(d_ms), float(val), str(meta["source"]), int(meta["lag_days"]), now_ms)
        for d_ms, val in rows
        if val is not None and math.isfinite(float(val))
    ]
    if clean:
        con.executemany(
            "INSERT OR REPLACE INTO series_daily "
            "(series, day_ms, value, source, lag_days, fetched_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            clean,
        )
    stat = con.execute(
        "SELECT COUNT(*), MIN(day_ms), MAX(day_ms) FROM series_daily WHERE series=?",
        (series,),
    ).fetchone()
    cnt, mn, mx = int(stat[0] or 0), stat[1], stat[2]
    con.execute(
        "INSERT OR REPLACE INTO manifest "
        "(series, source, rows, first_day, last_day, status, last_error, updated_at_ms) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (series, str(meta["source"]), cnt, _ms_to_day_str(mn), _ms_to_day_str(mx), status, err[:240], now_ms),
    )
    return len(clean)


def refresh_macro_db(db_path: Path | None = None, min_year: int = 2020) -> dict[str, Any]:
    """Fetch all public real-world macro/liquidity series into `macro.db`."""
    min_day_ms = _day_str_to_ms(f"{int(min_year)}-01-01")
    results: dict[str, Any] = {}
    errors: list[str] = []

    with _LOCK:
        con = _connect(db_path)
        try:
            # 1. DefiLlama stablecoin supply
            try:
                raw = json.loads(_http_get("https://stablecoins.llama.fi/stablecoincharts/all").decode("utf-8"))
                rows = []
                for item in raw:
                    ts_s = int(item.get("date") or 0)
                    d_ms = (ts_s // 86400) * 86400 * 1000
                    val = float((item.get("totalCirculatingUSD") or {}).get("peggedUSD") or 0.0)
                    if d_ms >= min_day_ms and val > 0:
                        rows.append((d_ms, val))
                n = _upsert_series(con, "stablecoin_mcap_usd", rows)
                results["stablecoin_mcap_usd"] = {"ok": True, "written": n}
            except Exception as exc:
                log.warning("macro fetch stablecoin_mcap_usd failed: %s", exc)
                _upsert_series(con, "stablecoin_mcap_usd", [], status="error", err=str(exc))
                results["stablecoin_mcap_usd"] = {"ok": False, "error": str(exc)}
                errors.append(f"stablecoin_mcap_usd: {exc}")

            # 2. DefiLlama DeFi TVL
            try:
                raw = json.loads(_http_get("https://api.llama.fi/v2/historicalChainTvl").decode("utf-8"))
                rows = []
                for item in raw:
                    ts_s = int(item.get("date") or 0)
                    d_ms = (ts_s // 86400) * 86400 * 1000
                    val = float(item.get("tvl") or 0.0)
                    if d_ms >= min_day_ms and val > 0:
                        rows.append((d_ms, val))
                n = _upsert_series(con, "defi_tvl_usd", rows)
                results["defi_tvl_usd"] = {"ok": True, "written": n}
            except Exception as exc:
                log.warning("macro fetch defi_tvl_usd failed: %s", exc)
                _upsert_series(con, "defi_tvl_usd", [], status="error", err=str(exc))
                results["defi_tvl_usd"] = {"ok": False, "error": str(exc)}
                errors.append(f"defi_tvl_usd: {exc}")

            # 3. FRED CSV macro series
            for series, fred_id in FRED_SERIES.items():
                try:
                    text = _http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}").decode("utf-8")
                    rows = []
                    reader = csv.reader(io.StringIO(text))
                    _hdr = next(reader, None)
                    for row in reader:
                        if len(row) < 2:
                            continue
                        ds, vs = row[0].strip(), row[1].strip()
                        if not vs or vs == ".":
                            continue
                        try:
                            d_ms = _day_str_to_ms(ds)
                            val = float(vs)
                        except ValueError:
                            continue
                        if d_ms >= min_day_ms and math.isfinite(val):
                            rows.append((d_ms, val))
                    n = _upsert_series(con, series, rows)
                    results[series] = {"ok": True, "written": n}
                except Exception as exc:
                    log.warning("macro fetch %s (%s) failed: %s", series, fred_id, exc)
                    _upsert_series(con, series, [], status="error", err=str(exc))
                    results[series] = {"ok": False, "error": str(exc)}
                    errors.append(f"{series}: {exc}")

            # 4. Alternative.me Fear & Greed (display/research only)
            try:
                raw = json.loads(_http_get("https://api.alternative.me/fng/?limit=2500").decode("utf-8"))
                rows = []
                for item in raw.get("data") or []:
                    ts_s = int(item.get("timestamp") or 0)
                    d_ms = (ts_s // 86400) * 86400 * 1000
                    val = float(item.get("value") or 0.0)
                    if d_ms >= min_day_ms:
                        rows.append((d_ms, val))
                n = _upsert_series(con, "fng_index", rows)
                results["fng_index"] = {"ok": True, "written": n}
            except Exception as exc:
                log.warning("macro fetch fng_index failed: %s", exc)
                _upsert_series(con, "fng_index", [], status="error", err=str(exc))
                results["fng_index"] = {"ok": False, "error": str(exc)}
                errors.append(f"fng_index: {exc}")

            # 5. CoinGecko global dominance snapshot
            try:
                raw = json.loads(_http_get("https://api.coingecko.com/api/v3/global").decode("utf-8"))
                data = raw.get("data") or {}
                mcap_pct = data.get("market_cap_percentage") or {}
                snap = {
                    "btc_dominance_pct": round(float(mcap_pct.get("btc") or 0.0), 2),
                    "eth_dominance_pct": round(float(mcap_pct.get("eth") or 0.0), 2),
                    "total_mcap_usd": float((data.get("total_market_cap") or {}).get("usd") or 0.0),
                    "total_vol_24h_usd": float((data.get("total_volume") or {}).get("usd") or 0.0),
                    "mcap_change_24h_pct": round(float(data.get("market_cap_change_percentage_24h_usd") or 0.0), 2),
                    "updated_at": data.get("updated_at"),
                }
                con.execute(
                    "INSERT OR REPLACE INTO global_snapshot (key, value_json, fetched_at_ms) VALUES (?, ?, ?)",
                    ("coingecko_global", json.dumps(snap), int(time.time() * 1000)),
                )
                results["coingecko_global"] = {"ok": True, "btc_dominance_pct": snap["btc_dominance_pct"]}
            except Exception as exc:
                log.warning("macro fetch coingecko_global failed: %s", exc)
                results["coingecko_global"] = {"ok": False, "error": str(exc)}
                errors.append(f"coingecko_global: {exc}")

            con.commit()
        finally:
            con.close()

    return {
        "ok": len(errors) < len(SERIES_META),
        "db_path": str(db_path or MACRO_DB),
        "fetched_utc": dt.datetime.now(dt.UTC).isoformat(),
        "results": results,
        "errors": errors,
    }


def load_causal_series(
    series: str,
    db_path: Path | None = None,
    lag_days_override: int | None = None,
) -> tuple[list[int], list[float]]:
    """Return sorted `(available_at_ms, value)` arrays shifted forward by `lag_days`.

    A backtest bar closing at `bar_close_ms` may only read points where
    `available_at_ms <= bar_close_ms` (via `bisect_right - 1`).
    """
    p = Path(db_path or MACRO_DB)
    if not p.exists():
        return [], []
    meta = SERIES_META.get(series) or {}
    lag_days = int(lag_days_override if lag_days_override is not None else meta.get("lag_days", 1))
    lag_ms = lag_days * 86_400_000
    con = sqlite3.connect(str(p))
    try:
        rows = con.execute(
            "SELECT day_ms, value FROM series_daily WHERE series=? ORDER BY day_ms ASC",
            (series,),
        ).fetchall()
    finally:
        con.close()
    ts_list = [int(d) + lag_ms for d, _ in rows]
    val_list = [float(v) for _, v in rows]
    return ts_list, val_list


def _pct_delta(rows: list[tuple[int, float]], lookback_days: int) -> float | None:
    if len(rows) < 2:
        return None
    latest_ms, latest_v = rows[-1]
    target_ms = latest_ms - lookback_days * 86_400_000
    prev_v = None
    for d_ms, v in reversed(rows[:-1]):
        if d_ms <= target_ms:
            prev_v = v
            break
    if prev_v is None or prev_v <= 0 or not math.isfinite(prev_v):
        return None
    return round((latest_v / prev_v - 1.0) * 100.0, 2)


def _abs_delta(rows: list[tuple[int, float]], lookback_days: int) -> float | None:
    if len(rows) < 2:
        return None
    latest_ms, latest_v = rows[-1]
    target_ms = latest_ms - lookback_days * 86_400_000
    for d_ms, v in reversed(rows[:-1]):
        if d_ms <= target_ms:
            return round(latest_v - v, 3)
    return None


def latest_macro_context(db_path: Path | None = None) -> dict[str, Any]:
    """Build live macro & liquidity context snapshot for API and Quant Desk."""
    p = Path(db_path or MACRO_DB)
    if not p.exists():
        return {
            "ok": False,
            "reason": "macro.db missing — run scripts/ingest_macro_data.py",
            "series": {},
            "global": None,
            "liquidity_regime": "UNKNOWN",
            "macro_regime": "UNKNOWN",
        }
    now_ms = int(time.time() * 1000)
    out_series: dict[str, Any] = {}
    con = sqlite3.connect(str(p))
    try:
        manifest_map = {
            r[0]: {"rows": r[1], "first_day": r[2], "last_day": r[3], "status": r[4], "last_error": r[5]}
            for r in con.execute(
                "SELECT series, rows, first_day, last_day, status, last_error FROM manifest"
            ).fetchall()
        }
        for series, meta in SERIES_META.items():
            rows = list(reversed(con.execute(
                "SELECT day_ms, value FROM series_daily WHERE series=? ORDER BY day_ms DESC LIMIT 120",
                (series,),
            ).fetchall()))
            if not rows:
                out_series[series] = {
                    "label": meta["label"],
                    "source": meta["source"],
                    "value": None,
                    "stale": True,
                    "manifest": manifest_map.get(series),
                }
                continue
            latest_ms, latest_v = int(rows[-1][0]), float(rows[-1][1])
            age_days = round(max(0.0, (now_ms - latest_ms) / 86_400_000.0), 1)
            use_abs = meta["unit"] in ("%", "0-100")
            d7 = _abs_delta(rows, 7) if use_abs else _pct_delta(rows, 7)
            d30 = _abs_delta(rows, 30) if use_abs else _pct_delta(rows, 30)
            out_series[series] = {
                "label": meta["label"],
                "source": meta["source"],
                "unit": meta["unit"],
                "lag_days": meta["lag_days"],
                "value": round(latest_v, 2) if meta["unit"] != "USD" else round(latest_v, 0),
                "asof_day": _ms_to_day_str(latest_ms),
                "age_days": age_days,
                "stale": age_days > float(meta["max_age_days"]),
                "delta_7d": d7,
                "delta_30d": d30,
                "delta_kind": "abs" if use_abs else "pct",
                "rows": int((manifest_map.get(series) or {}).get("rows") or len(rows)),
            }

        snap_row = con.execute(
            "SELECT value_json, fetched_at_ms FROM global_snapshot WHERE key='coingecko_global'"
        ).fetchone()
        global_snap = None
        if snap_row:
            try:
                global_snap = json.loads(snap_row[0])
                global_snap["age_min"] = round(max(0.0, (now_ms - int(snap_row[1])) / 60_000.0), 1)
            except (ValueError, TypeError):
                global_snap = None
    finally:
        con.close()

    # Transparent rule-based regime labels (no hidden black box)
    sc_30 = (out_series.get("stablecoin_mcap_usd") or {}).get("delta_30d")
    tvl_30 = (out_series.get("defi_tvl_usd") or {}).get("delta_30d")
    if sc_30 is None:
        liq_regime = "UNKNOWN"
    elif sc_30 >= 1.5 and (tvl_30 is None or tvl_30 >= -2.0):
        liq_regime = "EXPANDING"
    elif sc_30 <= -1.0:
        liq_regime = "CONTRACTING"
    else:
        liq_regime = "NEUTRAL"

    dxy_30 = (out_series.get("dxy_broad") or {}).get("delta_30d")
    vix_v = (out_series.get("vix") or {}).get("value")
    hy_v = (out_series.get("hy_spread") or {}).get("value")
    if dxy_30 is None and vix_v is None:
        macro_regime = "UNKNOWN"
    elif (vix_v is not None and vix_v >= 25.0) or (hy_v is not None and hy_v >= 4.5) or (dxy_30 is not None and dxy_30 >= 2.5):
        macro_regime = "RISK_OFF"
    elif (vix_v is None or vix_v < 18.0) and (dxy_30 is None or dxy_30 <= 0.5):
        macro_regime = "RISK_ON"
    else:
        macro_regime = "NEUTRAL"

    return {
        "ok": True,
        "asof_utc": dt.datetime.now(dt.UTC).isoformat(),
        "liquidity_regime": liq_regime,
        "macro_regime": macro_regime,
        "display_only_note": "fng_index is display/research context only (0.0 directional vote weight). FRED series carry explicit publication lags.",
        "series": out_series,
        "global": global_snap,
    }
