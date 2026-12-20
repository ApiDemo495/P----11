"""Phase 4 §1-2 — pure JS helpers from static/app.js, executed under Node.

The functions are extracted from the shipped file (not copied), so the test
fails if the production code drifts.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "static" / "app.js"
NODE = shutil.which("node")


def _extract(name: str) -> str:
    src = APP.read_text(encoding="utf-8")
    m = re.search(rf"^function {name}\(.*?^}}", src, re.S | re.M)
    assert m, f"{name} not found in app.js"
    return m.group(0)


def _run(js: str) -> dict:
    code = js + "\nconsole.log(JSON.stringify(__out));"
    out = subprocess.run([NODE, "-e", code], capture_output=True, text=True,
                         timeout=30, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_standby_only_when_auto_off_and_no_manual_analyse():
    fn = _extract("isStandbyNow")
    js = f"""
const S = {{}};
{fn}
const out = {{}};
S.autoPredict = false; S.lastAnalyse = null; S.analyseRunning = false;
out.fresh = isStandbyNow();
S.lastAnalyse = {{direction: 1}};
out.afterAnalyse = isStandbyNow();
S.lastAnalyse = null; S.autoPredict = true;
out.autoOn = isStandbyNow();
S.autoPredict = false; S.analyseRunning = true;
out.running = isStandbyNow();
globalThis.__out = out;
"""
    got = _run(js)
    assert got == {"fresh": True, "afterAnalyse": False,
                   "autoOn": False, "running": False}


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_rung_r_labels_exact_for_buy_and_sell():
    fn = _extract("rungRLabel")
    js = f"""
{fn}
const out = {{}};
// BUY: entry 100, stop 99 (risk 1). TP1 100.78 -> 0.78R interim.
out.buyInterim = rungRLabel(100.78, 100, 99, 1, null, "interim");
out.buyFull = rungRLabel(102, 100, 99, 1, null, "full");
// SELL: entry 100, stop 101 (risk 1). TP at 98 -> 2.00R full.
out.sellFull = rungRLabel(98, 100, 101, -1, null, "full");
// wrong side: target above entry on a SELL -> no R at all
out.wrongSide = rungRLabel(102, 100, 101, -1, null, "interim");
// drifted spot 101 (BUY): live R to TP 102 over spot-to-stop 2 -> 0.50R
out.buyDrift = rungRLabel(102, 100, 99, 1, 101, "full");
globalThis.__out = out;
"""
    got = _run(js)
    assert got["buyInterim"] == "0.78R interim locked"
    assert got["buyFull"] == "2.00R full locked"
    assert got["sellFull"] == "2.00R full locked"
    assert got["wrongSide"] == ""
    assert got["buyDrift"] == "2.00R full locked · 0.50R live"
