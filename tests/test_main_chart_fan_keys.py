"""Regression (user screenshot): the OWN main chart rendered blank with
a 'NaN' crosshair. Cause: _drawOwn read fan keys q90/q10 while the
engine payload carries q05/q95 — undefined fanned into the price range
and NaN-poisoned every coordinate. Quads (no fan) were unaffected."""
from tests._src import read_engine as _read_eng

with open("static/app.js") as _fh:
    JS = _fh.read()
with open("static/LineChart.js") as _fh:
    LC = _fh.read()


def test_main_chart_uses_real_fan_keys():
    # 2026-12: the engine now emits p10/p90 alongside p05/p95, and the
    # probability chart reads the p10/p90 pair its legend always named
    # ("10th–90th percentile spread"). The original blank-chart bug was
    # JS reading keys the payload did not carry — pin both sides.
    assert "series(\"q50\")" in JS and "lo: p2.q10" in JS
    assert "p.q90" not in JS and "p.q10" not in JS   # `p.`-prefixed reads banned
    from pathlib import Path as _P
    eng = (_P(__file__).parent.parent / "app" / "engine_snapshot.py").read_text(encoding="utf-8")
    i = eng.index("def branch_stats(engine")
    seg = eng[i:i + 30000]
    assert "\"q10\"" in seg and "\"q90\"" in seg     # payload carries them
    assert "\"q05\"" in seg and "\"q95\"" in seg     # outer pair retained


def test_linechart_drops_non_finite_values():
    assert "Number.isFinite(p.p)" in LC          # points filtered
    assert "Number.isFinite(L.p)" in LC          # levels guarded
    assert "main.pts.length < 2" in LC           # never draws on NaN range
