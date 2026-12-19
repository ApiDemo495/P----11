"""Node harness: run the REAL functions from static/app.js on fixtures.

The functions are extracted from the source by name (no copies), so a
regression in app.js is caught here. Skipped when node is not installed.
Pixels are NOT checked — this is the rendering *logic* only.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")

HARNESS = r"""
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
function extract(name) {
  const i = src.indexOf("function " + name + "(");
  if (i < 0) throw new Error("missing " + name);
  let j = src.indexOf("{", i), depth = 0;
  for (; j < src.length; j++) {
    if (src[j] === "{") depth++;
    else if (src[j] === "}") { depth--; if (depth === 0) break; }
  }
  return src.slice(i, j + 1);
}
const names = ["esc", "_cmAvgVal", "_cmWrClass", "_cmFmtBp", "_cmFmtStreak",
  "_cmNetClass", "_cmStreakClass", "_cmGridHtml", "paAnatomySvg",
  "renderPaTop7"];
const code = names.map(extract).join("\n");
const fmt = (v, d = 2) => v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d);
const fmtSig = (v) => String(v);
const box = { innerHTML: "" };
const document = { getElementById: () => box };
const S = { prices: { BTC: 100 } };
const PA7_TF = {};
const api = new Function("fmt", "fmtSig", "S", "PA7_TF", "document",
  code + "\nreturn { _cmGridHtml, renderPaTop7, _cmAvgVal };")(
  fmt, fmtSig, S, PA7_TF, document);
const cases = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = {};
if (cases.wl_mesh) out.wl_no_avg = api._cmGridHtml(cases.wl_mesh, "wl",
  v => v == null ? "—" : v, () => "");
if (cases.streak_null) out.streak_all_null = api._cmGridHtml(cases.streak_null, "streak",
  v => String(v), () => "", { avgMetric: "streak" });
if (cases.streak_avg) out.streak_with_avg = api._cmGridHtml(cases.streak_avg, "streak",
  v => String(v), () => "", { avgMetric: "streak" });
if (cases.pa) api.renderPaTop7(cases.pa);
out.pa_html = box.innerHTML;
console.log(JSON.stringify(out));
"""


def _run_harness(cases: dict, tmp_path: Path) -> dict:
    h = tmp_path / "harness.js"
    h.write_text(HARNESS, encoding="utf-8")
    c = tmp_path / "cases.json"
    c.write_text(json.dumps(cases), encoding="utf-8")
    proc = subprocess.run([NODE, str(h), str(ROOT / "static" / "app.js"),
                           str(c)], check=False, capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def _grid(assets, tfs, rows, row_avgs=None, all25=None, col_avgs=None):
    return {"assets": assets, "tfs": tfs, "rows": rows,
            "row_avgs": row_avgs or {}, "all25": all25 or {},
            "col_avgs": col_avgs or {}}


def test_wl_grid_drops_blank_avg_column(tmp_path):
    assets, tfs = ["BTC", "ETH"], ["tf1", "tf2"]
    rows = [{"asset": a, "tf": t, "wl": "3/2"} for a in assets for t in tfs]
    out = _run_harness({"wl_mesh": _grid(assets, tfs, rows),
                        "streak_null": _grid(assets, tfs, []),
                        "streak_avg": _grid(assets, tfs, [],
                                            row_avgs={"BTC": {"streak": 4}},
                                            all25={"streak": 4})},
                       tmp_path)
    assert 'class="cm-avg"' not in out["wl_no_avg"]
    assert "cm-avg" not in out["wl_no_avg"]          # no blank avg cells
    assert ">avg<" not in out["wl_no_avg"]           # no avg header/footer


def test_streak_grid_with_no_averages_drops_avg(tmp_path):
    assets, tfs = ["BTC"], ["tf1"]
    out = _run_harness({"wl_mesh": _grid(assets, tfs, []),
                        "streak_null": _grid(assets, tfs, [],
                                             row_avgs={"BTC": {"streak": None}}),
                        "streak_avg": _grid(assets, tfs, [],
                                            row_avgs={"BTC": {"streak": 4}},
                                            all25={"streak": 4})},
                       tmp_path)
    assert "cm-avg" not in out["streak_all_null"]
    # a grid WITH averages keeps its avg column and value
    assert "cm-avg" in out["streak_with_avg"]
    assert ">4<" in out["streak_with_avg"]


def test_pa_top7_puts_pa_direction_agreeing_cards_first(tmp_path):
    ev = [
        {"pattern": "Descending Triangle", "direction": -1, "status": "VERIFIED",
         "step2_ok": True, "required_trigger_price": 99.0, "bar_t": 9},
        {"pattern": "Ascending Triangle", "direction": 1, "status": "VERIFIED",
         "step2_ok": True, "required_trigger_price": 101.0, "bar_t": 2},
    ]
    out = _run_harness({"pa": {"symbol": "BTC", "tf": "tf1",
                               "pa_direction": 1, "events": ev}}, tmp_path)
    html = out["pa_html"]
    # the bullish card (agrees with pa_direction +1) must render first
    assert html.index("Ascending Triangle") < html.index("Descending Triangle")
