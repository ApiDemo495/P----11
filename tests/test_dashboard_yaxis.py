"""Y-axis contract (2026-12 mandate): the OWN chart must autoscale to
the candles INSIDE the visible window plus the active Entry/TP/SL lines
when the probability fan is off — and never let an uninitialized or
zeroed quantile fan, or a level outside the window, stretch the domain.
"""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _src() -> str:
    return (ROOT / "static" / "LineChart.js").read_text(encoding="utf-8")


def test_ydomain_anchors_on_window_and_contract_levels():
    src = _src()
    # 1) only candles inside the visible window contribute
    assert "p.t < winT0 || p.t > winT1" in src
    # 2) Entry/TP/SL (contract flag) are scale anchors even off-window —
    #    the levels are built in app.js and read here by the flag
    app = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert app.count("contract: true") >= 3
    assert "contract" in src
    # 3) uninitialized/zeroed fan bands (mid/lo2/hi2) never stretch the Y
    assert '["lo2", "hi2"]' in src
    assert "f[k] > 0" in src


def test_fan_excluded_from_domain_when_off():
    src = _src()
    # the Y/X domain admits the fan only while it is drawn
    assert 'fanMode !== "none"' in src
    # setModel passes the fan switch (FAN on/off) into the domain
    assert "domainFan" in src


def test_app_passes_the_fan_switch_into_the_chart():
    app = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    # the branch chart hands its fan state to setModel's domain
    assert "domainFan" in app
    # q50 (fan median) contributes only when > 0 — a zeroed quantile
    # from a not-yet-running model must not pin the domain at 0
    assert "Number(p2.q50) > 0" in app


def test_contract_levels_are_the_branch_entry_tps_sl():
    """The three contract anchors are the branch's own Entry/TP/SL
    lines, not the PA overlay's generic levels (PA levels stay
    annotations-only at setModel :6010)."""
    app = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    # branch level payloads carry the contract flag
    assert "contract: true" in app


def test_main_chart_draws_pa_structure_and_fetches_the_right_asset():
    """Part-3: the MAIN LineChart gets S/R levels, FVG/OB zones,
    trendlines, sweeps and NAMED patterns from the cached PA report —
    and the PA fetch must follow S.symbol/S.focusTf (it used to read
    S.sym/S.tf, which are never assigned, so the tab always fetched
    ETH|tf1)."""
    app = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    # the fetch reads the live state fields
    assert 'S.sym || "ETH"' not in app
    assert 'const sym = S.symbol || "ETH"' in app
    assert 'const tf = S.focusTf || "tf1"' in app
    # the report is cached for the main chart and keyed per asset/tf
    assert "S.paReport = r" in app
    assert "S.paReportKey" in app
    # extras helper builds all four overlay kinds
    assert "function paMainChartExtras" in app
    for needle in ('label: "SWEEP"', "e.type === \"TRENDLINE\"",
                   "e.type === \"ROLE_FLIP\""):
        assert needle in app, needle
    # Phase-5 A contract: the PA overlay BUILDER stays (the PA panel's own
    # struct chart consumes it), but the branch cone deliberately draws
    # ONLY price + fan + the locked triplet — pattern badges live in the
    # PA panel, not on top of the measured outcome fan.
    assert "PA pattern badges belong in the PA panel, not the cone" in app
    assert "overlays: []," in app
    assert "paMainChartExtras" in app
    # symbol/tf switches invalidate the cached report
    assert "S.paReport = null; S.paReportKey = \"\"; S.paFetchAt = 0" in app
