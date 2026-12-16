"""Part-2 diagnosis: dump sidechain evidence snapshots from a short
wr_continuous-style walk so the SAME tape slice can be diffed between
two code trees (main vs the dbe6479 worktree).

Usage (from either tree's root, same env as the receipt protocol):
    PYTHONHASHSEED=0 FEED_MODE=sim CRYPTO_DATA=/tmp/crypto \
      .venv/bin/python scripts/p2_evidence_probe.py /tmp/probe_out.json
"""
from __future__ import annotations

import json
import os
import sys


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/probe_out.json"
    os.environ.setdefault("BACKTEST_TF", "1m")
    sys.path.insert(0, os.getcwd())

    from backtest.per_tf_real import load_bars
    from backtest.slice import DataSlice
    from backtest.predictor import AppPredictor
    from backtest.wr_continuous import (SYMS, TF_W, KEEP_BARS, EVAL_BARS,
                                        INTERVAL)

    data_root = os.environ.get("CRYPTO_DATA") or "/tmp/crypto"
    series = {}
    for s2, pair in SYMS.items():
        series[s2] = load_bars(data_root, pair, INTERVAL)[-KEEP_BARS:]
    sym = "BTC"
    bars = series[sym]
    t0 = len(bars) - EVAL_BARS
    ds = DataSlice(bars)

    pred = AppPredictor()
    try:
        pred.feed.ready.set()
    except Exception:  # noqa: BLE001
        pass
    pred.boot()
    eng = pred.engine
    try:
        eng.brains.fw.ensure()
    except Exception:  # noqa: BLE001
        pass
    eng.news.items = []
    import time as _time_mod
    _frozen_now = _time_mod.time()
    _time_mod.time = lambda: _frozen_now

    def set_state(sym2: str, bars2) -> None:
        st = pred.feed.state(sym2)
        st.times = [b.t for b in bars2]
        st.opens = [b.o for b in bars2]
        st.highs = [b.h for b in bars2]
        st.lows = [b.l for b in bars2]
        st.closes = [b.c for b in bars2]
        st.volumes = [b.v for b in bars2]
        st.sources = ["backtest"] * len(bars2)
        st.live_price = bars2[-1].c
        st.live_open, st.live_high = bars2[-1].o, bars2[-1].h
        st.live_low = bars2[-1].l
        st.day_open = bars2[0].o

    # ── spy on sidechain.resolve ────────────────────────────────
    import app.sidechain as sc
    _orig_resolve = sc.resolve
    snaps: list[dict] = []

    def spy(e: dict):
        try:
            snap = json.loads(json.dumps(e, default=str))
        except Exception:  # noqa: BLE001
            snap = {"_repr": repr(e)[:500]}
        snaps.append({"call": len(snaps), "evidence": snap})
        return _orig_resolve(e)

    sc.resolve = spy  # engine_tiers reads sidechain.resolve per call

    # ── walk a slice of published calls (tf1) ───────────────────
    for i in range(40):
        t = t0 + i * 5
        for s2, b2 in series.items():
            set_state(s2, b2[:t + 1])
        pack = pred.pack(ds.at(t), sym)
        r = pack.get("tf1") or {}
        snaps.append({
            "t": t,
            "direction": int(r.get("direction") or 0),
            "source": str(r.get("direction_source") or "?"),
            "confidence": float(r.get("confidence") or 0.0),
        })

    with open(out_path, "w") as fh:
        json.dump(snaps, fh, indent=1, default=str)
    print(f"wrote {out_path} ({len(snaps)} entries)")


if __name__ == "__main__":
    main()
