"""Run strict 24-36m forward walk-forward eval (Model A 3-feat vs Model B 8-feat).

Reads real `data/market_store/lake.db` only (zero synthetic bars).
Writes outputs to gitignored `backtest/out/hydrated/quant_core_eval.{json,md}`.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.quant_core import (  # noqa: E402
    CRYPTO_FUTURES_ASSETS,
    EVAL_JSON_DEFAULT,
    FEATURE_NAMES,
    LAKE_DB_DEFAULT,
    MODEL_A_3FEAT,
    MODEL_B_8FEAT,
    evaluate_asset_horizon,
    load_asset_frame,
    sizing_for_equity,
)

OUT_MD = EVAL_JSON_DEFAULT.with_suffix(".md")
HORIZONS = (4, 8, 12, 24, 48)


def _iso(ms: int | None) -> str | None:
    if not ms:
        return None
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d")


def main() -> int:
    if not LAKE_DB_DEFAULT.exists():
        print(f"ERROR: missing {LAKE_DB_DEFAULT}", file=sys.stderr)
        return 1

    frames = {a: load_asset_frame(LAKE_DB_DEFAULT, a) for a in CRYPTO_FUTURES_ASSETS}
    idx_3feat = [FEATURE_NAMES.index(n) for n in MODEL_A_3FEAT]
    idx_8feat = [FEATURE_NAMES.index(n) for n in MODEL_B_8FEAT]
    n_trials = len(CRYPTO_FUTURES_ASSETS) * len(HORIZONS) * 2  # 40 futures trials

    results: list[dict] = []
    for asset in CRYPTO_FUTURES_ASSETS:
        fr = frames[asset]
        if fr["fut_ts_ms"].size < 180:
            continue
        f_lo = int(max(int(fr["ts_ms"][0]), int(fr["fut_ts_ms"][0]))) if fr["ts_ms"].size else int(fr["fut_ts_ms"][0])
        f_hi = int(min(int(fr["ts_ms"][-1]), int(fr["fut_ts_ms"][-1]))) if fr["ts_ms"].size else int(fr["fut_ts_ms"][-1])
        for h in HORIZONS:
            for mname, fidx in (("3feat", idx_3feat), ("8feat", idx_8feat)):
                res = evaluate_asset_horizon(
                    fr,
                    asset,
                    h,
                    model_name=mname,
                    feature_indices=fidx,
                    n_folds=5,
                    n_trials=n_trials,
                    p_threshold=0.53,
                    start_ms=f_lo,
                    end_ms=f_hi,
                    use_futures_funding=True,
                )
                results.append(res)

    # PAXG spot-only benchmark (20 bp VIP0 spot RT, excluded from crypto futures trials)
    paxg_fr = load_asset_frame(LAKE_DB_DEFAULT, "PAXG")
    paxg_rows: list[dict] = []
    if paxg_fr["ts_ms"].size >= 240:
        for h in (24, 48):
            paxg_rows.append(
                evaluate_asset_horizon(
                    paxg_fr, "PAXG", h, model_name="spot_only",
                    n_folds=5, n_trials=2, p_threshold=0.54, use_futures_funding=False,
                )
            )

    promoted = [r for r in results if r.get("promoted")]
    coverage = {}
    for asset, fr in frames.items():
        coverage[asset] = {
            "spot_1h": int(fr["ts_ms"].size),
            "spot_range": f"{_iso(int(fr['ts_ms'][0]))} -> {_iso(int(fr['ts_ms'][-1]))}" if fr["ts_ms"].size else None,
            "futures_1h": int(fr["fut_ts_ms"].size),
            "futures_range": f"{_iso(int(fr['fut_ts_ms'][0]))} -> {_iso(int(fr['fut_ts_ms'][-1]))}" if fr["fut_ts_ms"].size else None,
            "funding_8h": int(fr["funding_ts_ms"].size),
            "funding_range": f"{_iso(int(fr['funding_ts_ms'][0]))} -> {_iso(int(fr['funding_ts_ms'][-1]))}" if fr["funding_ts_ms"].size else None,
            "metrics": int(fr["metrics_ts_ms"].size),
            "metrics_range": f"{_iso(int(fr['metrics_ts_ms'][0]))} -> {_iso(int(fr['metrics_ts_ms'][-1]))}" if fr["metrics_ts_ms"].size else None,
        }

    payload = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "data_source": "data/market_store/lake.db (100% real Binance Vision)",
        "n_trials": n_trials,
        "gate_spec": "n>=300, brier<0.25, DSR>=0.95, maker_stressed_net_bp>0, >=2 positive calendar years",
        "promoted_count": len(promoted),
        "coverage": coverage,
        "sizing_10usd": sizing_for_equity(equity_usdt=10.0, p_win=0.55, rr=1.5, stop_dist_pct=0.015),
        "results": results,
        "paxg_spot_only": paxg_rows,
        "note": "Exact 8h funding PnL included. Stressed maker drops top 30% wins + 2bp slippage on all losers.",
    }

    EVAL_JSON_DEFAULT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_JSON_DEFAULT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Strict Quant Core Evaluation (Model A 3-feat vs Model B 8-feat)",
        f"- Generated: {payload['generated_utc']}",
        f"- Trials: `{n_trials}` | Gate: `{payload['gate_spec']}`",
        f"- **PROMOTED: {len(promoted)} / {len(results)}**",
        "",
        "| Asset | H | Model | n(mk) | Brier | Taker bp | Maker bp | Stressed bp | Fund bp | DSR | Yrs+ | Gate |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        if r.get("status") != "ok":
            lines.append(f"| {r['asset']} | {r['horizon_h']}h | {r['model']} | - | - | - | {r['status']} | - | - | - | - | BLOCKED |")
            continue
        lines.append(
            f"| {r['asset']} | {r['horizon_h']}h | {r['model']} | {r['maker_n']} | {r['brier']} | "
            f"{r['taker_net_bp']} | {r['maker_net_bp']} | {r['maker_stressed_net_bp']} | {r['funding_bp']} | "
            f"{r['maker_dsr']} | {r['positive_years_count']}/{r['years_count']} | "
            f"{'PROMOTED' if r['promoted'] else 'BLOCKED'} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {EVAL_JSON_DEFAULT} and {OUT_MD}")
    print(f"PROMOTED: {len(promoted)}/{len(results)}")
    for r in results:
        if r.get("status") == "ok":
            print(
                f"  {r['asset']:4s} {r['horizon_h']:2d}h {r['model']:5s} | n={r['maker_n']:4d} "
                f"| brier={r['brier']:.4f} | tk={r['taker_net_bp']:+6.2f} "
                f"| mk={r['maker_net_bp']:+6.2f} | str={r['maker_stressed_net_bp']:+6.2f} "
                f"| fnd={r['funding_bp']:+5.2f} | dsr={r['maker_dsr']:.3f} "
                f"| yrs={r['positive_years_count']}/{r['years_count']} | {'PROMOTED' if r['promoted'] else 'BLOCKED'}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
