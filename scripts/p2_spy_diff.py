"""Diff two p2_wr_spy dump dirs: find the FIRST (sym,tf) record where
evidence or the resolved side/source diverges."""
from __future__ import annotations

import json
import os
import sys


def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{p}.{k}"))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flat(v, f"{p}[{i}]"))
    else:
        out[p] = d
    return out


def main() -> None:
    da, db = sys.argv[1], sys.argv[2]
    files = sorted(f for f in os.listdir(da) if f.endswith(".jsonl"))
    first_global = None
    for fn in files:
        pa, pb = os.path.join(da, fn), os.path.join(db, fn)
        if not os.path.exists(pb):
            print(f"{fn}: MISSING in second dump")
            continue
        la = [json.loads(x) for x in open(pa) if x.strip()]
        lb = [json.loads(x) for x in open(pb) if x.strip()]
        n = min(len(la), len(lb))
        diverged = None
        for i in range(n):
            ra, rb = la[i], lb[i]
            if ra.get("side") != rb.get("side") or ra.get("src") != rb.get("src"):
                diverged = (i, "RESULT", ra.get("side"), rb.get("side"),
                            ra.get("src"), rb.get("src"))
                break
            fa, fb = flat(ra.get("ev") or {}), flat(rb.get("ev") or {})
            keys = set(fa) | set(fb)
            dk = sorted(k for k in keys if fa.get(k) != fb.get(k))
            if dk:
                diverged = (i, "EVIDENCE", dk,
                            {k: (fa.get(k), fb.get(k)) for k in dk[:12]})
                break
        if diverged is None:
            status = ("same-prefix" if len(la) == len(lb)
                      else f"prefix-same but len {len(la)} vs {len(lb)}")
            print(f"{fn}: no divergence in first {n} ({status})")
            continue
        print(f"{fn}: DIVERGES at record {diverged[0]}")
        print(f"   {json.dumps(diverged[1:], default=str)[:900]}")
        if first_global is None:
            first_global = (fn, diverged)
    if first_global:
        print("\nFIRST GLOBAL DIVERGENCE:", first_global[0],
              "record", first_global[1][0])
    else:
        print("\nno divergence found in overlapping records")


if __name__ == "__main__":
    main()
