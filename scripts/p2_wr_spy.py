"""Part-2 diagnosis: run wr_continuous with a sidechain.resolve spy
that appends every evidence snapshot to per-symbol JSONL files, so the
full walk can be diffed between two trees to find the FIRST divergence.

Usage (from either tree's root, same env as the receipt protocol):
    PYTHONHASHSEED=0 FEED_MODE=sim CRYPTO_DATA=/tmp/crypto \
      .venv/bin/python scripts/p2_wr_spy.py /tmp/spy_out
"""
from __future__ import annotations

import json
import os
import sys


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/spy_out"
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        try:
            os.remove(os.path.join(out_dir, f))
        except OSError:
            pass
    sys.path.insert(0, os.getcwd())

    import app.sidechain as sc

    _orig = sc.resolve

    def spy(e: dict):
        out = _orig(e)
        try:
            cell = e.get("cell") or ("X", "tf?")
            key = f"{cell[0]}_{cell[1]}"
            rec = {"ev": json.loads(json.dumps(e, default=str)),
                   "side": out[0], "src": out[1]}
            # per-write O_APPEND (forked workers share fds; opening
            # fresh each time keeps whole lines intact)
            with open(os.path.join(out_dir, key + ".jsonl"), "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except Exception:  # noqa: BLE001 — spy must never break the walk
            pass
        return out

    sc.resolve = spy  # engine_tiers binds sidechain.resolve per call

    from backtest import wr_continuous
    wr_continuous.main()

    print("spy dumps in", out_dir)


if __name__ == "__main__":
    main()
