"""One-shot driver: Step 1A ablation -> Step 1B estimator ablation ->
purge ledger -> calibrated engine + six gates + raw proof table.

  .venv/bin/python -m backtest.audit.run_all

Every stage reads/writes only real tapes from ``backtest/cache`` and the
artifacts in ``backtest/audit/results/``.  Stages already completed are
skipped via their cell caches; delete a cache file to force a re-run.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PY = sys.executable


def _has_cells(name: str) -> bool:
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return False
    with open(p) as fh:
        return any(line.strip() for line in fh)


def run(mod: str, *args: str, allow_gate_fail: bool = False) -> None:
    cmd = [PY, "-m", mod, *args]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd)
    if rc == 0:
        return
    if allow_gate_fail and rc == 1:
        # rc=1 from the engine means "ran cleanly, gates did not all
        # pass" — engine_results.json was still written; report it.
        print(f"[{mod}] completed with gate failures (rc=1) — see "
              "results/engine_results.json", flush=True)
        return
    raise SystemExit(f"{mod} failed rc={rc}")


def main() -> int:
    os.makedirs(RESULTS, exist_ok=True)

    # Step 1A — shipped-formula ablation (20 cells)
    if not _has_cells("ablation.json.cells.jsonl"):
        run("backtest.audit.ablation", "--target", "4000")
    else:
        print("[skip] Step 1A ablation (cells cached)")

    # Step 1B — upgraded-estimator ablation (20 cells)
    if not _has_cells("estimators.json.cells.jsonl"):
        run("backtest.audit.ablation", "--estimators", "--target", "4000")
    else:
        print("[skip] Step 1B estimator ablation (cells cached)")

    # Purge ledger (deletion rules + retained set)
    run("backtest.audit.ledger")

    # Calibrated engine, six gates, raw proof table
    run("backtest.audit.engine", allow_gate_fail=True)

    with open(os.path.join(RESULTS, "engine_results.json")) as fh:
        res = json.load(fh)
    print(f"\nALL SIX GATES: {'PASS' if res.get('all_pass') else 'FAIL'}")
    return 0 if res.get("all_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
