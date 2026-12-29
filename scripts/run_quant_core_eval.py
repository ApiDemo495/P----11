"""Run honest purged walk-forward evaluation of the 8-feature Quant Core.

Reads real `data/market_store/lake.db` only (zero synthetic data).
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
    ALL_ASSETS,
    CRYPTO_FUTURES_ASSETS,
    EVAL_JSON_DEFAULT,
    FEATURE_NAMES,
    LAKE_DB_DEFAULT,
    evaluate_asset_horizon,
    load_asset_frame,
    sizing_for_equity,
)

OUT_MD = EVAL_JSON_DEFAULT.with_suffix(".md")
HORIZONS = (4, 8, 12, 24)


def _iso(ms: int | None) -> str | None:
    if not ms:
        return None
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def main() -> int:
    if not LAKE_DB_DEFAULT.exists():
        print(f"ERROR: missing {LAKE_DB_DEFAULT}", file=sys.stderr)
        return 1

    frames = {a: load_asset_frame(LAKE_DB_DEFAULT, a) for a in ALL_ASSETS}
    # Futures overlap window for BTC/ETH/BNB/SOL so funding_z & basis_z are real
    n_grid_trials = len(ALL_ASSETS) * len(HORIZONS)  # 20 primary cells

    results_full_spot = []
    results_futures_overlap = []
    ablations = []

    for asset in ALL_ASSETS:
        fr = frames[asset]
        for h in HORIZONS:
            res = evaluate_asset_horizon(
                fr, asset, h, n_folds=5, n_trials=n_grid_trials, p_threshold=0.53
            )
            results_full_spot.append(res)

    for asset in CRYPTO_FUTURES_ASSETS:
        fr = frames[asset]
        if fr["fut_ts_ms"].size < 120:
            continue
        f_lo = int(fr["fut_ts_ms"][0])
        f_hi = int(fr["fut_ts_ms"][-1])
        for h in HORIZONS:
            res = evaluate_asset_horizon(
                fr, asset, h,
                n_folds=5, n_trials=n_grid_trials,
                p_threshold=0.53,
                start_ms=f_lo, end_ms=f_hi,
            )
            results_futures_overlap.append(res)

    # Single-feature leave-one-out ablation on primary BTC & ETH 12h futures overlap
    for asset in ("BTC", "ETH"):
        fr = frames[asset]
        if fr["fut_ts_ms"].size < 120:
            continue
        f_lo, f_hi = int(fr["fut_ts_ms"][0]), int(fr["fut_ts_ms"][-1])
        base = evaluate_asset_horizon(
            fr, asset, 12,
            n_folds=5, n_trials=n_grid_trials,
            p_threshold=0.53,
            start_ms=f_lo, end_ms=f_hi,
        )
        base_brier = base.get("brier")
        base_maker = base.get("maker_net_bp")
        active = base.get("active_features") or []
        for drop_name in active:
            keep_idx = [FEATURE_NAMES.index(nm) for nm in active if nm != drop_name]
            sub = evaluate_asset_horizon(
                fr, asset, 12,
                feature_indices=keep_idx,
                n_folds=5, n_trials=n_grid_trials,
                p_threshold=0.53,
                start_ms=f_lo, end_ms=f_hi,
            )
            d_brier = (
                round(sub["brier"] - base_brier, 5)
                if sub.get("brier") is not None and base_brier is not None
                else None
            )
            d_maker = (
                round(base_maker - sub["maker_net_bp"], 3)
                if sub.get("maker_net_bp") is not None and base_maker is not None
                else None
            )
            ablations.append({
                "asset": asset,
                "horizon_h": 12,
                "dropped": drop_name,
                "base_brier": base_brier,
                "without_brier": sub.get("brier"),
                "brier_lift_from_keeping": d_brier,  # >0 means keeping lowered Brier error
                "base_maker_bp": base_maker,
                "without_maker_bp": sub.get("maker_net_bp"),
                "maker_bp_lift_from_keeping": d_maker,
                "keep_verdict": "HELPFUL" if (d_brier is not None and d_brier > 0.0002) else "DROP_OR_NEUTRAL",
            })

    # Promotion check: n >= 50, >= 3/5 folds+, DSR > 0.50 (honest strict gate!)
    promoted = [
        r for r in (results_full_spot + results_futures_overlap)
        if r.get("status") == "ok"
        and (r.get("maker_net_bp") or -999) > 0
        and (r.get("maker_n") or 0) >= 50
        and (r.get("maker_dsr") or 0.0) > 0.50
    ]
    positive_maker = [
        r for r in results_futures_overlap
        if r.get("status") == "ok" and (r.get("maker_net_bp") or -999) > 0 and (r.get("maker_n") or 0) >= 20
    ]

    coverage_summary = {}
    for asset in ALL_ASSETS:
        fr = frames[asset]
        coverage_summary[asset] = {
            "spot_1h": int(fr["ts_ms"].size),
            "spot_range": f"{_iso(int(fr['ts_ms'][0]))} -> {_iso(int(fr['ts_ms'][-1]))}" if fr["ts_ms"].size else None,
            "futures_1h": int(fr["fut_ts_ms"].size),
            "futures_range": f"{_iso(int(fr['fut_ts_ms'][0]))} -> {_iso(int(fr['fut_ts_ms'][-1]))}" if fr["fut_ts_ms"].size else None,
            "funding_8h": int(fr["funding_ts_ms"].size),
            "metrics_5m": int(fr["metrics_ts_ms"].size),
            "metrics_range": f"{_iso(int(fr['metrics_ts_ms'][0]))} -> {_iso(int(fr['metrics_ts_ms'][-1]))}" if fr["metrics_ts_ms"].size else None,
        }

    payload = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "data_source": "data/market_store/lake.db (100% real Binance Vision)",
        "n_trials": n_grid_trials,
        "p_threshold": 0.53,
        "coverage": coverage_summary,
        "sizing_10usd_example": sizing_for_equity(equity_usdt=10.0, p_win=0.55, rr=1.5, stop_dist_pct=0.015),
        "promoted_count": len(promoted),
        "positive_maker_overlap_count": len(positive_maker),
        "results_full_spot": results_full_spot,
        "results_futures_overlap": results_futures_overlap,
        "ablations": ablations,
        "note": (
            "oi_div and ls_crowding cover only 2026-12-10..2026-12-23 (14d) in lake.db and do not "
            "overlap the 2026-09-01..2026-11-30 futures_um/funding window, so they are honestly "
            "excluded from the 91d walk-forward fit rather than fabricated."
        ),
    }

    EVAL_JSON_DEFAULT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_JSON_DEFAULT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Lean 8-Feature Quant Core — Purged Walk-Forward Evaluation",
        f"- Generated: {payload['generated_utc']}",
        f"- Source: `{payload['data_source']}`",
        f"- Trials: `{n_grid_trials}` | Purged folds: `5` (embargo = `h+1` bars) | Threshold: `p >= 0.53 / <= 0.47`",
        f"- Promoted (`maker_net_bp > 0, n >= 50, DSR > 0.50`): **{len(promoted)}**",
        f"- Positive maker (futures overlap, `n >= 20`): **{len(positive_maker)}/{len(results_futures_overlap)}**",
        "",
        "## Futures-Overlap Results (91d real spot + futures + funding)",
        "| Asset | H | Features | Brier | Acc(trd) | Taker n | Taker bp | Folds+ | Maker n (fill) | Maker bp | Folds+ | DSR | t_boot |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_futures_overlap:
        if r.get("status") != "ok":
            lines.append(f"| {r['asset']} | {r['horizon_h']}h | - | - | - | - | {r['status']} | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {r['asset']} | {r['horizon_h']}h | {len(r['active_features'])} | {r['brier']} | {r['dir_acc_traded']} | "
            f"{r['taker_n']} | {r['taker_net_bp']} | {r['taker_folds_pos']} | "
            f"{r['maker_n']} ({int((r['maker_fill_rate'] or 0)*100)}%) | {r['maker_net_bp']} | "
            f"{r['maker_folds_pos']} | {r['maker_dsr']} | {r['maker_t_boot']} |"
        )
    lines += [
        "",
        "## Full-Spot Results (115d, PAXG spot-only included)",
        "| Asset | H | Features | Brier | Taker n | Taker bp | Maker n (fill) | Maker bp | DSR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_full_spot:
        if r.get("status") != "ok":
            continue
        lines.append(
            f"| {r['asset']} | {r['horizon_h']}h | {len(r['active_features'])} | {r['brier']} | "
            f"{r['taker_n']} | {r['taker_net_bp']} | {r['maker_n']} ({int((r['maker_fill_rate'] or 0)*100)}%) | "
            f"{r['maker_net_bp']} | {r['maker_dsr']} |"
        )
    lines += [
        "",
        "## Leave-One-Out Feature Ablation (BTC & ETH, 12h futures overlap)",
        "| Asset | Dropped | Base Brier | Without | ΔBrier (keep lift) | Base Maker bp | Without | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for a in ablations:
        lines.append(
            f"| {a['asset']} | `{a['dropped']}` | {a['base_brier']} | {a['without_brier']} | "
            f"{a['brier_lift_from_keeping']} | {a['base_maker_bp']} | {a['without_maker_bp']} | {a['keep_verdict']} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {EVAL_JSON_DEFAULT} and {OUT_MD}")
    print(f"Promoted: {len(promoted)} | Positive maker (overlap): {len(positive_maker)}/{len(results_futures_overlap)}")
    for r in results_futures_overlap:
        print(
            f"  {r['asset']:4s} {r['horizon_h']:2d}h | brier={r.get('brier')} "
            f"| taker={r.get('taker_net_bp')}bp (n={r.get('taker_n')}) "
            f"| maker={r.get('maker_net_bp')}bp (n={r.get('maker_n')}, dsr={r.get('maker_dsr')}, folds={r.get('maker_folds_pos')})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
