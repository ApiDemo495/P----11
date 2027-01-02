#!/usr/bin/env python3
"""Step 14 (A4): Standalone headless shadow logger for HEDGE_MOE+CONF.

Can be run via cron, systemd timer, or GitHub Actions schedule — even when the
dashboard browser tab is closed. Appends strictly deduped hourly readings for
BTC, ETH, SOL, BNB to `data/frontier_shadow_log.jsonl` and prints the honest
resolved `+24h` scorecard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.frontier_live import frontier_live_state, frontier_shadow_scorecard

CORE = ("BTC", "ETH", "SOL", "BNB")


def main() -> int:
    logged = []
    for sym in CORE:
        st = frontier_live_state(sym)
        if not st.get("ok"):
            print(f"SKIP {sym}: {st.get('reason')}", flush=True)
            continue
        hm = st.get("hedge_moe_conformal") or {}
        rec = {
            "symbol": sym,
            "as_of_ms": st.get("as_of_ms"),
            "action": hm.get("action"),
            "score": hm.get("score"),
            "conformal_pass": hm.get("conformal_pass"),
            "warm_updates": hm.get("warm_updates"),
        }
        logged.append(rec)
        print(
            f"LOG {sym}: action={rec['action']} score={rec['score']} conf={rec['conformal_pass']} as_of_ms={rec['as_of_ms']}",
            flush=True,
        )

    sc = frontier_shadow_scorecard()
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
