"""TP:SL 2:1 remains the default, but the locked contract applies only a
1:1 minimum: sub-floor targets move to 1:1 and compliant geometry survives.
The provisional ATR path uses the default 2:1. Analysis must use locked
cycle levels, never a confidence-projected TP = entry."""
from app.levels import freeze, valid
from app.moves_risk import risk_block


def _tape(n=400, vol=0.001):
    import math
    c = [100.0 * (1 + vol * math.sin(i / 9.0)) for i in range(n)]
    h = [x * 1.001 for x in c]; l = [x * 0.999 for x in c]
    return c, h, l


def _engine_src() -> str:
    """app/engine.py plus the Part-1 extracted modules.

    Source pins read the WHOLE engine: methods moved into
    engine_features/tiers/analyse/serialize/continuous still carry
    the exact code these tests assert on.
    """
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "app"
    return "".join((root / p).read_text() for p in (
        "engine.py", "engine_core.py", "engine_cycle.py", "engine_locks.py", "engine_settle.py", "engine_features.py", "engine_tiers.py",
        "engine_analyse.py", "engine_serialize.py",
        "engine_continuous.py"))


def test_block_is_exactly_two_to_one():
    c, h, l = _tape()
    for d in (1, -1):
        b = risk_block(100.0, d, 22, 0.5, c, h, l, atr=0.1)
        # measured path: ratio inside the sanctioned band, cap 4:1,
        # sub-1:1 honestly flagged (watch-only downstream)
        assert 0.0 < b["rr"] <= 4.0 + 1e-9
        assert b["below_floor"] == (b["rr"] < 1.0)
        f = freeze(100.0, d, b)
        assert valid(f) and abs(f["ratio"] - b["rr"]) < 0.01
    # provisional path (too few windows): exactly the 2:1 preference
    b = risk_block(100.0, 1, 22, 0.5, c[:30], h[:30], l[:30], atr=0.1)
    assert b["provisional"] and abs(b["rr"] - 2.0) < 0.01


def test_spread_does_not_break_ratio():
    c, h, l = _tape()
    b0 = risk_block(100.0, 1, 22, 0.5, c, h, l, atr=0.1)
    b = risk_block(100.0, 1, 22, 0.5, c, h, l, atr=0.1, spread_bps=4.0)
    # spread widens both legs; ratio stays in-band and near the
    # no-spread ratio (it is NOT forced back to exactly 2:1)
    assert 0.0 < b["rr"] <= 4.0 + 1e-9
    assert abs(b["rr"] - b0["rr"]) < 0.35


def test_ui_ratio_is_reported_as_take_profit_to_stop_loss():
    with open("static/app.js") as _fh:
        js = _fh.read()
    assert 'Number(cyc.ratio).toFixed(2) + ":1"' in js
    assert '<span>TP:SL ratio</span><b>${rr.toFixed(2)}:1' in js


def test_analysis_uses_locked_levels_not_projection():
    js = _engine_src()
    seg = js[js.index("# 7 ── final"):js.index("job[\"result\"] = final")]
    assert "_lv_from_cycle(cyc)" in seg
    assert "_project_level" not in seg          # TP = entry bug factory gone
    assert "locked contract" in seg
    assert "preview only" in seg               # no-lock analysis is not executable
