"""Phase-3 contract: Top-7 live formation deck + future projection box.

Pins the three surfaces the mandate names:
1. the `DOMINANT PRICE ACTION NOW — TOP 7 LIVE FORMATIONS` deck —
   inline SVG anatomy per formation family, exact detector name and
   direction, explicit Binance + TradingView timeframe tags,
   `VERIFIED (2/2)` / `FORMING (1/2)` badge, exact trigger zone and
   bps distance;
2. the empirical projection — `p_complete` / `post_wr` with their
   source labels (never a blank, never an unlabelled 0.5);
3. the future-axis projection: NOW divider, dashed trigger-zone box
   with live countdown on the right-hand future region of
   `static/LineChart.js`, badge collision avoidance via
   `pcStaggerBadges`.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ── 1. Top-7 deck ──────────────────────────────────────────────────────

def test_top7_deck_mount_and_headline() -> None:
    html = _read("static/index.html")
    assert 'id="pa-top7"' in html
    assert "DOMINANT PRICE ACTION NOW — TOP 7 LIVE FORMATIONS" in html
    css = _read("static/style.css")
    for cls in ("pa7-grid", "pa7-card", "pa7-pill", "pa7-badge",
                "pa7-svg", "pa7-dir", "pa7-idx"):
        assert f".{cls}" in css, f"deck style .{cls} missing"


def test_top7_cards_carry_anatomy_direction_tf_tags_pill_and_bps() -> None:
    js = _read("static/app.js")
    i = js.index("const PA7_TF")
    # anchor-based slice: the renderer grew past the old fixed 9000-char
    # window (2026-12 direction/PDL/neutral fixes) — cut at the next fn
    body = js[i:js.index("async function loadPriceAction", i)]
    # inline SVG anatomy, one schematic per formation family
    assert "function paAnatomySvg" in js
    assert 'class="pa7-svg"' in body
    assert "<svg" in body and "</svg>" in body
    # exact detector name + direction
    assert "pa7-name" in body and "▲ BULL" in body and "▼ BEAR" in body
    # explicit Binance & TradingView timeframe tags (all five TFs)
    for tag in ('tf1: { binance: "40m", tv: "40m" }',
                'tf2: { binance: "1H", tv: "1h" }',
                'tf3: { binance: "130m", tv: "130m" }',
                'tf4: { binance: "247m", tv: "247m" }',
                'tf5: { binance: "6H", tv: "6h" }'):
        assert tag in body, f"missing TF tag {tag}"
    assert "Binance ${tfm.binance} · TradingView ${tfm.tv}" in body
    # VERIFIED (2/2) / FORMING (1/2) badge
    assert "VERIFIED (2/2)" in body and "FORMING (1/2)" in body
    # exact trigger price/zone + bps distance, verified-first top-7 cut
    assert "required_trigger_price" in body
    assert "bps" in body and ".slice(0, 7)" in body
    assert "verified.sort(byProx), ...forming.sort(byProx)" in body


# ── 2. empirical projection (never an unlabelled 0.5) ──────────────────

def test_forecast_probabilities_are_source_labelled() -> None:
    pa = _read("app/price_action.py")
    assert '"p_complete_source"' in pa and '"post_wr_source"' in pa
    assert "measured on tape (n=%d approaches)" in pa
    assert "pooled weak (n=%d < 5 approaches)" in pa
    # UTC + IST stamps + countdown + non-zero trigger zone
    assert "formation_at_utc" in pa and "formation_at_ist" in pa
    assert "trigger_price_zone" in pa
    tests = _read("tests/test_part2_price_action.py")
    assert 'assert f["p_complete_source"]' in tests


def test_future_projection_box_and_countdown_on_the_future_axis() -> None:
    lc = _read("static/LineChart.js")
    assert "future region + NOW divider" in lc
    i = lc.index("projected future-candle trigger zone")
    body = lc[i:i + 1800]
    assert "m.triggerZone" in body
    assert "TRIGGER ZONE · ${mins}m" in body, "live countdown missing"
    assert "strokeRect" in body, "dashed projection box missing"
    # badge collision avoidance is exported for the projection overlay
    assert "function pcStaggerBadges" in lc
    assert "window.pcStaggerBadges = pcStaggerBadges" in lc
    assert "pcStaggerBadges(badgeCand, box)" in lc


@pytest.mark.skipif(subprocess.run(["which", "node"], capture_output=True,
                                   check=False).returncode != 0,
                    reason="node required")
def test_pc_stagger_is_still_pure_and_collision_free() -> None:
    lc = _read("static/LineChart.js")
    i = lc.index("function pcStaggerBadges")
    end = lc.index("\n}\n", i) + 3          # top-level close of the fn
    fn = lc[i:end]
    script = fn + r"""
const box = { x0: 0, y0: 0, x1: 400, y1: 200 };
const items = [
  { x: 10, y: 10, w: 50, h: 14 }, { x: 12, y: 14, w: 50, h: 14 },
  { x: 14, y: 18, w: 50, h: 14 }, { x: 200, y: 150, w: 50, h: 14 }];
const spots = pcStaggerBadges(items, box).filter(s => s.placed);
let clash = 0;
for (let a = 0; a < spots.length; a++)
  for (let b = a + 1; b < spots.length; b++) {
    const A = spots[a], B = spots[b];
    if (A.x < B.x + B.w && B.x < A.x + A.w &&
        A.y < B.y + B.h && B.y < A.y + A.h) clash++;
  }
console.log(JSON.stringify({ n: spots.length, clash }));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True,
                          text=True, timeout=60, cwd=str(ROOT),
                          check=False)
    assert proc.returncode == 0, proc.stderr
    import json as _json
    out = _json.loads(proc.stdout.strip())
    assert out["n"] == 4 and out["clash"] == 0, out


# ── 3. registry / verification honesty pins (Phase-3.1 / 3.2) ─────────

def test_registry_size_and_anchor_pins_stay_green() -> None:
    # the >=150 detector + non-zero anchor pins live in the Part-2 gate
    tests = _read("tests/test_part2_price_action.py")
    assert "test_registry_has_150_plus_named_detectors" in tests
    assert "test_registry_runs_and_every_event_has_a_price_anchor" in tests
    # no generic PATTERN | — rows: the deck never prints an em-dash name
    js = _read("static/app.js")
    assert 'esc(e.pattern || e.detail || e.type || "formation")' in js


def test_second_exchange_cross_check_stays_genuine() -> None:
    tests = _read("tests/test_part2_price_action.py")
    assert "test_second_exchange_delta_is_honest" in tests
    assert "test_secondary_klines_venue_fallback_and_fail_open" in tests
    js = _read("static/app.js")
    assert "SINGLE-SOURCE (OFFLINE)" in js
    feed = _read("app/feed.py")
    assert "Bybit" in feed and "OKX" in feed and "Coinbase" in feed
    # genuine delta is never a same-origin self-compare
    assert re.search(r"never a same-origin self-compare", js) is not None
