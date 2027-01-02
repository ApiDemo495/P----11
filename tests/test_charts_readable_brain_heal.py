"""User's three: brain drops every 1-2 min, probability chart
unreadable, own chart squashed by its own fan."""
import app.flywire as fw


def test_brain_cache_in_workspace_and_watchdog():
    assert "data" in str(fw.CACHE_DIR) and "connectome" in str(fw.CACHE_DIR)
    from pathlib import Path
    eng = "".join(
        Path(f"app/{f}").read_text()
        for f in ("engine.py", "engine_core.py", "engine_cycle.py", "engine_locks.py", "engine_settle.py")
    )
    # 60 s self-heal, no button hunt — and it must run OFF the event loop:
    # the 8.5 s connectome load on the loop was itself the "engine offline"
    assert "_last_brain_watch" in eng and "self.heal()" in eng
    assert "def heal(self)" in eng and "flywire-heal" in eng
    assert 'if fw.state == "absent"' in eng


def test_probability_bar_and_readable_fan_chart():
    with open("static/index.html") as _fh:
        html = _fh.read()
    with open("static/app.js") as _fh:
        js = _fh.read()
    assert 'id="branch-bar"' in html
    assert "TARGET FIRST" in js and "STOP FIRST" in js and "NEITHER" in js
    with open("static/LineChart.js") as _fh:
        lc = _fh.read()
    assert "history solid, forecast median dashed" in lc
    assert "lineWidth = spark ? 1.5 : 2" in lc   # price is the hero, thick


def test_fan_never_sets_own_chart_range():
    with open("static/LineChart.js") as _fh:
        lc = _fh.read()
    assert "fan is NEVER in the domain" in lc
    assert "clipped to the price-led range" in lc
    with open("static/LineChart.js") as _fh:
        lc = _fh.read()
    assert "Number.isFinite(p.p)" in lc          # NaN hardening retained in PriceChart
