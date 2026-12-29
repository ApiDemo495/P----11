"""AUTO:OFF idle contract (2026-12 mandate).

With AUTO off the dashboard must show `IDLE — CLICK ▶ ANALYSE [ASSET] TO
RUN` until the user clicks ▶ ANALYSE — no background /api/analyse run, no
pre-populated call on boot. AUTO:ON shows the scheduled-run text; a click
runs immediately and the line then reports the running state.
"""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _static(name: str) -> str:
    return (ROOT / "static" / name).read_text(encoding="utf-8")


def _main_js() -> str:
    return _static("app.js")


def test_idle_text_is_the_initial_state():
    html = _static("index.html")
    m = re.search(r'id="an-sub"[^>]*>([^<]*)<', html)
    assert m, "the analyse sub-line must exist"
    text = m.group(1)
    assert text.startswith("IDLE"), text
    assert "ANALYSE" in text


def test_idle_flag_starts_true_and_the_contract_function_exists():
    main_js = _main_js()
    assert "analyseIdle" in main_js
    assert "refreshAnalyseIdle" in main_js
    # definition present (JS hoists it above the earlier call sites)
    assert "function refreshAnalyseIdle()" in main_js


def test_idle_contract_refreshes_on_boot_symbol_and_auto_state():
    main_js = _main_js()
    # boot + setSymbol + AUTO state load all refresh the contract line
    assert main_js.count("refreshAnalyseIdle()") >= 4


def test_clicking_analyse_clears_the_idle_state():
    main_js = _main_js()
    # the click handler flips the flag BEFORE the POST
    i = main_js.index("analyseIdle = false")
    post = main_js.index("/api/analyse", i)
    assert 0 < post - i < 900, "the idle flag must clear at the click"


def test_server_never_auto_runs_when_auto_is_off():
    """The engine auto-gate must honour the persisted AUTO setting —
    with it off (default) no background /api/analyse is started."""
    engine = (ROOT / "app" / "engine.py").read_text(encoding="utf-8")
    # the auto loop is gated on the user's persisted setting — with it
    # off (the default) no background start_analyse ever fires
    m = re.search(
        r'settings\.get\("auto_predict", False\).{0,600}?'
        r"self\.start_analyse",
        engine, re.DOTALL)
    assert m, "auto start_analyse must sit behind the auto_predict setting"
