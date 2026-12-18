"""Part 2 (2026-12) — Price Action acceptance gates.

Pins the five Part-2 deliverables that are pure contracts (the heavy
e2e lives in tests/test_advice_guards.py for the10-stage pipeline):

  1. the six-pillar detector registry (≥150 named detectors, every
     event carries a real price anchor, no "PATTERN | —" rows);
  2. Stage 2 of the ANALYSE pipeline is ``price_action``;
  3. the forecaster fields are always populated (named formation,
     both clocks, countdown, p(complete), post-WR, non-zero trigger
     zone) and SOURCE Δ is a real cross-exchange delta or an honest
     SINGLE-SOURCE (OFFLINE);
  4. the sidechain/verdict fold weights verified PA signals without
     becoming a decider;
  5. the fast f64 kernels (pivots/ATR/candle anatomy/NR/FVG/engulfing)
     match the Python reference bit-for-bit.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _tape(n: int = 600, trend: float = 0.03, start: float = 2000.0):
    bars = []
    base = 1700000000000
    for i in range(n):
        c = start + i * trend + ((i * 37) % 11 - 5) * (0.4 if trend else 0.01)
        bars.append({"t": base + i * 60000, "o": c - 0.4, "h": c + 1.2,
                     "l": c - 1.1, "c": c, "v": 4.0 + (i % 5)})
    return bars


# ── 1. registry: ≥150 named detectors across six pillars ────────────
def test_registry_has_150_plus_named_detectors():
    from app.price_action import PA_PILLARS, registered_pa_detectors

    assert len(registered_pa_detectors) >= 150, (
        f"Part-2 mandate needs ≥150 named detectors, got "
        f"{len(registered_pa_detectors)}")
    assert tuple(sorted({d['pillar'] for d in registered_pa_detectors})) \
        == tuple(sorted(PA_PILLARS))
    for pillar in PA_PILLARS:
        n = sum(1 for d in registered_pa_detectors if d["pillar"] == pillar)
        assert n >= 10, f"pillar {pillar} only has {n} detectors"
    for d in registered_pa_detectors:
        assert isinstance(d["name"], str) and d["name"].strip(), d
        assert callable(d["fn"]), d


def test_registry_runs_and_every_event_has_a_price_anchor():
    """Zero generic PATTERN rows, zero 0.00 anchors — on three tape
    shapes the detector surface must stay honest."""
    from app.price_action import analyze, detect_events

    for bars, daily in (
            (_tape(600, 0.03), list(_tape(1440, 0.02))[::1440][:20]),
            (_tape(600, -0.02, 3000.0), []),
            (_tape(400, 0.0), [])):
        evs = detect_events(bars, daily, bars[-1]["c"], tf_minutes=40)
        assert evs
        for e in evs:
            # no generic rows: every PATTERN carries its detail line
            if e.get("type") == "PATTERN":
                assert str(e.get("detail") or "").strip(), e
                assert str(e.get("pattern") or "").strip(), e
            # every event anchors to a NON-ZERO price
            anchors = [e.get("level"), e.get("price")]
            zone = e.get("zone")
            if isinstance(zone, (list, tuple)) and len(zone) == 2:
                anchors.extend([zone[0], zone[1]])
            vals = [float(a) for a in anchors
                    if isinstance(a, (int, float))]
            assert vals, f"event without any price anchor: {e}"
            assert all(v > 0 for v in vals), f"zero anchor: {e}"
            # never a blank detail on any row (the "—" column)
            assert str(e.get("detail") or "").strip(), e

    rep = analyze("ETH", "tf1", bars_1m=_tape(800), price=2100.0,
                  tf_minutes=40, daily=[], now=1700000000000 / 1000 + 600)
    assert rep["ok"]
    assert rep["detector_registry_size"] >= 150
    for e in rep["events"]:
        if e.get("type") == "PATTERN":
            assert e.get("detail") and e.get("pattern")


def test_pillars_cover_the_mandate_inventory():
    """Spot-check the six pillars carry their mandated families."""
    from app.price_action import registered_pa_detectors
    names = {d["name"] for d in registered_pa_detectors}
    # structure: primary pivots + BOS/CHoCH + sweeps + ranges
    for n in ("Primary HH Structure", "BOS Body Close Break",
              "CHoCH Bullish", "SFP Swing Failure Bull",
              "Weekly Range State"):
        assert n in names, n
    # levels: blocks, liquidity, sessions, fib
    for n in ("Order Block Bull", "Breaker Block Bear", "Equal Highs EQH",
              "Prior Week High PWH", "Asia Session Sweep", "Fib OTE Zone",
              "Round Number Resistance"):
        assert n in names, n
    # candles: the classic named set
    for n in ("Inverted Hammer", "Hanging Man", "Dragonfly Doji",
              "Piercing Line", "Tweezer Top", "Three White Soldiers",
              "NR7 Narrow Range", "Rising Three Methods",
              "Fakey False Break", "CLV Exhaustion"):
        assert n in names, n
    # classical / harmonic / Wyckoff
    for n in ("Ascending Triangle", "Cup and Handle",
              "Bull Trap Failed Breakout", "Wyckoff Spring",
              "Measured Move AB=CD"):
        assert n in names, n
    # volatility / volume
    for n in ("IFVG Inverse FVG", "Breakaway Gap", "ATR Squeeze",
              "Volume Climax", "VSA Effort vs Result", "VWAP Anchor",
              "Initial Balance Extension"):
        assert n in names, n
    # MTF confluence
    for n in ("15m Alignment", "1D Alignment", "1W Alignment",
              "MTF Confluence Stack", "MTF Alignment Score"):
        assert n in names, n


# ── 5. kernel parity: Python reference ≡ p11_fast_core ──────────────
def test_pa_kernels_match_the_python_reference():
    import random

    from app.price_action import _atr, _pivots
    from p11_fast_core import (
        pa_atr,
        pa_candle_stats,
        pa_engulfing,
        pa_fvg_scan,
        pa_nr_flags,
        pa_pivots,
    )

    rng = random.Random(7)
    n = 240
    closes = [100.0]
    for _ in range(n - 1):
        closes.append(closes[-1] * (1 + rng.uniform(-0.01, 0.01)))
    highs = [c * (1 + rng.uniform(0, 0.006)) for c in closes]
    lows = [c * (1 - rng.uniform(0, 0.006)) for c in closes]
    opens = [closes[i - 1] for i in range(n)]

    hi, lo = pa_pivots(highs, lows, 5, 5)
    ref_hi, ref_lo = _pivots(highs, lows, 5, 5)
    assert list(hi) == ref_hi and list(lo) == ref_lo

    atr = pa_atr(highs, lows, closes, 14)
    assert abs(float(atr[-1]) - _atr(highs, lows, closes, 14)) < 1e-12

    st = pa_candle_stats(opens, highs, lows, closes)
    for i in (0, 17, n - 1):
        assert abs(float(st["body"][i]) - abs(closes[i] - opens[i])) < 1e-12
        assert abs(float(st["rng"][i]) - (highs[i] - lows[i])) < 1e-12

    # NR4 flag: reference = smallest range of the trailing 4
    flags = pa_nr_flags(highs, lows, 4)
    for i in range(4, 30):
        r = highs[i] - lows[i]
        ref = all((highs[k] - lows[k]) >= r for k in range(i - 3, i))
        assert bool(int(flags[i])) == ref

    # FVG scan: reference geometry on a synthetic gap tape
    zh, zl, zf = pa_fvg_scan(highs, lows)
    for i in range(2, 40):
        if highs[i - 2] < lows[i]:
            assert int(zf[i]) == 1
            assert abs(float(zh[i]) - highs[i - 2]) < 1e-12
            assert abs(float(zl[i]) - lows[i]) < 1e-12
        elif lows[i - 2] > highs[i]:
            assert int(zf[i]) == -1

    # engulfing: reference strict definition
    eng = pa_engulfing(opens, closes)
    for i in range(1, 40):
        o1, c1, o2, c2 = opens[i - 1], closes[i - 1], opens[i], closes[i]
        b1, b2 = abs(c1 - o1), abs(c2 - o2)
        want = 0
        if b1 > 0 and b2 >= b1:
            if c2 > o2 and c1 < o1 and o2 <= c1 and c2 >= o1:
                want = 1
            elif c2 < o2 and c1 > o1 and o2 >= c1 and c2 <= o1:
                want = -1
        assert int(eng[i]) == want


# ── 3a. forecaster fields are never blank ───────────────────────────
def test_forecast_fields_always_populated():
    from app.price_action import analyze

    rep = analyze("ETH", "tf1", bars_1m=_tape(700, 0.02), price=2100.0,
                  tf_minutes=40, daily=[], now=1700000000000 / 1000 + 900)
    f = rep["forecast"]
    assert f["available"] is True
    # exact named pattern, both clocks, countdown minutes
    assert isinstance(f["projected_formation"], str)
    assert f["projected_formation"].strip()
    assert f["formation_at_utc"] and "UTC" in f["formation_at_utc"]
    assert f["formation_at_ist"] and "IST" in f["formation_at_ist"]
    assert isinstance(f["formation_in_minutes"], (int, float))
    assert f["formation_in_minutes"] > 0
    # p(complete) + post-WR: floats, never None / "—"
    assert isinstance(f["p_complete"], (int, float))
    assert isinstance(f["post_wr"], (int, float))
    assert 0.0 <= f["p_complete"] <= 1.0
    assert 0.0 <= f["post_wr"] <= 1.0
    assert f["p_complete_source"]
    # trigger zone: a non-zero INTERVAL, never [x, x]
    z = f["trigger_price_zone"]
    assert isinstance(z, list) and len(z) == 2
    assert float(z[1]) > float(z[0]), z
    assert float(z[0]) > 0
    # top-level aliases the UI reads directly
    for k in ("projected_formation", "formation_at_utc", "formation_at_ist",
              "formation_in_minutes", "p_complete", "post_wr",
              "trigger_price_zone", "pa_confluence_count"):
        assert k in rep, k


def test_forecast_flat_level_widens_to_an_interval():
    from app.price_action import forecast

    bars = _tape(300, 0.0)
    # a verified event pinned at a single price (zero-width zone)
    ev = [{"type": "FVG", "direction": 1, "zone": [2000.0, 2000.0],
           "bar_t": bars[-1]["t"], "status": "VERIFIED (2/2)"}]
    f = forecast(bars, 40, 2000.0, now=bars[-1]["t"] / 1000.0 + 600.0,
                 events=ev, daily=[])
    z = f["trigger_price_zone"]
    assert float(z[1]) > float(z[0]), z


# ── 3b. second-exchange SOURCE Δ: real delta or honest offline ──────
def test_second_exchange_delta_is_honest():
    from app.price_action import analyze

    bars = _tape(400, 0.01)
    price = bars[-1]["c"]
    # offline (no second venue): None + the honest label — never 0 bps
    r0 = analyze("ETH", "tf1", bars_1m=bars, price=price, tf_minutes=40,
                 daily=[], now=bars[-1]["t"] / 1000.0 + 600.0)
    assert r0["source_delta_bps"] is None
    assert "SINGLE-SOURCE (OFFLINE)" in r0["sources"]["second_source_kind"]
    # live second venue: a genuine cross-exchange delta > 0
    r1 = analyze("ETH", "tf1", bars_1m=bars, price=price, tf_minutes=40,
                 daily=[], now=bars[-1]["t"] / 1000.0 + 600.0,
                 second_basis={"venue": "bybit", "ok": True,
                               "close": price * (1 + 11e-5)})
    assert r1["source_delta_bps"] is not None
    assert r1["source_delta_bps"] > 0
    assert "bybit" in r1["sources"]["second_source_kind"]
    assert r1["sources"]["second_exchange_live"] is True


def test_secondary_klines_venue_fallback_and_fail_open():
    import json as _json

    from app import feed

    class _R:
        def __init__(self, payload):
            self._p = payload

        def read(self):
            return _json.dumps(self._p).encode()

    # bybit reachable
    def opener_bybit(url, timeout):
        if "bybit" in url:
            return _R({"result": {"list": [
                ["1700000000", "1", "1", "1", "68123.5", "1", "1"]]}})
        raise OSError("blocked")

    feed._SECONDARY_CACHE.clear()
    b = feed.secondary_basis("BTC", opener=opener_bybit, ttl=0)
    assert b and b["venue"] == "bybit" and b["close"] == 68123.5

    # bybit blocked → okx fallback
    def opener_okx(url, timeout):
        if "okx" in url:
            return _R({"data": [["1700000000000", "1", "1", "1",
                                 "68100.0", "1", "1", "1", "1"]]})
        raise OSError("blocked")

    feed._SECONDARY_CACHE.clear()
    b2 = feed.secondary_basis("BTC", opener=opener_okx, ttl=0)
    assert b2 and b2["venue"] == "okx" and b2["close"] == 68100.0

    # every venue unreachable → None (honest offline, fail-open)
    def opener_dead(url, timeout):
        raise OSError("sandbox allowlist")

    feed._SECONDARY_CACHE.clear()
    assert feed.secondary_basis("BTC", opener=opener_dead, ttl=0) is None


# ── 2. Stage 2 of the10-stage ANALYSE pipeline ──────────────────────
def test_stage_two_of_analyse_is_price_action():
    from app.engine_tiers import ANALYSE_STAGES

    assert len(ANALYSE_STAGES) == 10, ANALYSE_STAGES
    assert ANALYSE_STAGES[1] == "price_action", ANALYSE_STAGES
    assert ANALYSE_STAGES[0] == "formulas"
    # the stage emits through the shared _emit_stage seam
    src = (ROOT / "app" / "engine_analyse.py").read_text()
    assert 'job, "price_action", "done"' in src


# ── 4. sidechain / verdict fold: weighting, never a decider ─────────
def test_sidechain_pa_fold_weights_the_score_tier():
    from app.sidechain import SOURCE, resolve

    # a score JUST under the gate: without PA evidence it passes down
    # the chain, with verified PA evidence the fold lifts it over —
    # weighting through the EXISTING score tier, never a new decider
    base = {"score": 0.019, "gate": 0.02, "conf": 0.5, "lock": 0,
            "last_side": 1, "order": ("score", "lock", "last")}
    _side0, src0, trace0 = resolve(dict(base))
    assert src0 == SOURCE["last"]
    assert not any(t["tier"] == "pa_fold" for t in trace0)
    ev = dict(base)
    ev.update({"pa_score": 1.0, "pa_confluence": 5, "pa_wall_side": 0})
    side1, src1, trace1 = resolve(ev)
    assert any(t["tier"] == "pa_fold" for t in trace1)
    assert src1 == SOURCE["score"] and side1 == 1
    # a supply wall biases the other way (negative fold in the trace)
    ev2 = dict(base)
    ev2.update({"pa_score": 1.0, "pa_confluence": 5, "pa_wall_side": -1})
    _s2, _sc2, trace2 = resolve(ev2)
    fold = next(t for t in trace2 if t["tier"] == "pa_fold")
    fold_plain = next(t for t in trace1 if t["tier"] == "pa_fold")
    # the supply wall pulls the fold DOWN vs the wall-free reading
    assert fold["delta"] < fold_plain["delta"]


def test_verdict_pa_score_flip_is_confluence_gated():
    from app.price_action import pa_sidechain_evidence, set_guard, stash_pa
    from app.verdict import resolve as v_resolve
    symbol, tf = "ETH", "tf1"
    # isolate from any guard another test stashed for this cell
    set_guard(symbol, tf, {"block_bull": False, "block_bear": False,
                           "reasons": [], "levels": []})
    try:
        # no stash → fail-open, side untouched
        stash_pa(symbol, tf, None)
        assert pa_sidechain_evidence(symbol, tf) == {}
        _ok, _nt, _is, side = v_resolve(symbol, tf, -1, 0.6, "hot")
        assert side == -1
        # stashed strong bullish score + confluence ≥4 → the chasing
        # SELL flips LONG (the fold contract: flip, never withhold)
        stash_pa(symbol, tf, {"pa_score": 0.8, "pa_confluence_count": 5})
        _ok, _nt, _is, side2 = v_resolve(symbol, tf, -1, 0.6, "hot")
        assert side2 == 1, (side2, _nt)
        # low confluence never flips (the gate is real)
        stash_pa(symbol, tf, {"pa_score": 0.8, "pa_confluence_count": 2})
        _ok, _nt, _is, side3 = v_resolve(symbol, tf, -1, 0.6, "hot")
        assert side3 == -1
    finally:
        stash_pa(symbol, tf, None)
        set_guard(symbol, tf, {"block_bull": False, "block_bear": False,
                               "reasons": [], "levels": []})


# ── 5b. LineChart badge collision avoidance (node, pure function) ───
@pytest.mark.skipif(shutil.which("node") is None,
                    reason="node is needed for the LineChart tests")
def test_linechart_badges_never_overlap():
    src = (ROOT / "static" / "LineChart.js").read_text()
    i = src.index("function pcStaggerBadges")
    j = src.index("/* rounded-rect path")
    body = src[i:j]
    script = body + r"""
const box = { x0: 0, y0: 0, x1: 400, y1: 200 };
// worst case: six badges wanting the exact same pixel
const items = [];
for (let k = 0; k < 6; k++) items.push({ x: 100, y: 80, w: 60, h: 14 });
const out = pcStaggerBadges(items, box);
const eps = 0.5;
let placedCount = 0;
for (const r of out) {
  if (r.placed) {
    placedCount++;
    if (r.x < box.x0 || r.y < box.y0 || r.x + r.w > box.x1 || r.y + r.h > box.y1)
      throw new Error("outside box: " + JSON.stringify(r));
  }
}
if (placedCount < 4) throw new Error("only placed " + placedCount);
for (let a = 0; a < out.length; a++) {
  if (!out[a].placed) continue;
  for (let b = a + 1; b < out.length; b++) {
    if (!out[b].placed) continue;
    const A = out[a], B = out[b];
    const overlap = !(A.x + A.w <= B.x + eps || B.x + B.w <= A.x + eps
                   || A.y + A.h <= B.y + eps || B.y + B.h <= A.y + eps);
    if (overlap) throw new Error(`overlap ${a}-${b}`);
  }
}
// preferred position outside the box is clamped inside
const c = pcStaggerBadges([{ x: 9999, y: -999, w: 60, h: 14 }], box);
if (!c[0].placed || c[0].x + 60 > box.x1 || c[0].y < box.y0)
  throw new Error("clamp failed: " + JSON.stringify(c[0]));
// an impossible rect is dropped (placed:false), never drawn on top
const d = pcStaggerBadges([{ x: 0, y: 0, w: 500, h: 500 }], box);
if (d[0].placed) throw new Error("impossible rect placed");
// distinct spots pass through unchanged (modulo clamping)
const e = pcStaggerBadges(
  [{ x: 10, y: 10, w: 50, h: 14 }, { x: 200, y: 150, w: 50, h: 14 }], box);
if (!e[0].placed || !e[1].placed) throw new Error("distinct not placed");
console.log("ok");
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True,
                          text=True, timeout=60, cwd=str(ROOT),
                          check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="node is needed for the LineChart tests")
def test_linechart_badge_wiring_and_top6_selection():
    lc = (ROOT / "static" / "LineChart.js").read_text()
    assert "pcStaggerBadges" in lc
    assert "window.pcStaggerBadges" in lc
    assert "this.badges" in lc and "hoverBadge" in lc
    assert "pcRoundRect" in lc          # pill backgrounds
    js = (ROOT / "static" / "app.js").read_text()
    # top-6 highest-confluence selection replaces the old last-N slice
    assert "confluence: paConf" in js
    assert "i >= 6" in js
    assert "slice(-14)" not in js
    # SOURCE Δ renders the cross-exchange delta / honest offline label
    assert "SINGLE-SOURCE (OFFLINE)" in js
    assert "source_delta_bps" in js
    # forecast render reads the new always-populated keys
    assert "projected_formation" in js
    assert "p_complete" in js and "post_wr" in js


@pytest.mark.skipif(shutil.which("node") is None,
                    reason="node is needed for the Top-7 render test")
def test_pa_top7_deck_renders_from_payload():
    """Part-5 gap (g): ``renderPaTop7`` builds the live formation deck
    from a payload shaped like ``GET /api/price-action/{sym}`` — VERIFIED
    cards first, cap 7, Binance/TradingView badge, anatomy SVG, honest
    empty state. Executes the real ``app.js`` slice under node against a
    stub DOM (no browser in this sandbox)."""
    src = (ROOT / "static" / "app.js").read_text()
    i = src.index("const PA7_TF")
    j = src.index("async function loadPriceAction")
    body = src[i:j]
    script = r"""
const S = { prices: { TEST: 100 } };
function esc(x) { return String(x); }
function fmt(x) { return Number(x).toFixed(2); }
const box = { innerHTML: "loading..." };
const document = { getElementById: (id) => (id === "pa-top7" ? box : null) };
""" + body + r"""
const ev = (o) => Object.assign({
  status: "STEP-1 ONLY (PENDING CLOSE/FLOW)", step2_ok: false,
  direction: 1, price: 99, required_trigger_price: 101.5,
  zone: null, pattern: "Bullish FVG", type: "FVG",
  source_a: "feed tape", confirmed_utc: "2026-12-17T00:00:00Z",
  bar_t: 100,
}, o);
// 3 VERIFIED + 5 forming -> deck caps at 7, verified cards first
const payload = { symbol: "TEST", tf: "tf3", events: [
  ev({ status: "VERIFIED (2/2)", step2_ok: true, bar_t: 10 }),
  ev({ status: "VERIFIED (2/2)", step2_ok: true, bar_t: 20 }),
  ev({ status: "VERIFIED (2/2)", step2_ok: true, bar_t: 30 }),
  ev({ bar_t: 40 }), ev({ bar_t: 50 }), ev({ bar_t: 60 }),
  ev({ bar_t: 70 }), ev({ bar_t: 80 }),
]};
renderPaTop7(payload);
const html = box.innerHTML;
const cards = (html.match(/pa7-card /g) || []).length;
if (cards !== 7) throw new Error("expected 7 cards, got " + cards);
if (!html.includes("VERIFIED (2/2)")) throw new Error("missing VERIFIED pill");
if (!html.includes("FORMING (1/2)")) throw new Error("missing FORMING pill");
if (!html.includes("Binance 130m")) throw new Error("missing Binance badge");
if (!html.includes("TradingView 130m")) throw new Error("missing TV badge");
if (!html.includes("pa7-svg")) throw new Error("missing anatomy svg");
if (!html.includes("data-sym=\"TEST\"")) throw new Error("missing data-sym");
const vIdx = html.indexOf("VERIFIED"), fIdx = html.indexOf("FORMING");
if (vIdx < 0 || fIdx < 0 || vIdx > fIdx) throw new Error("verified not first");
// a forming-only payload still renders its single card
renderPaTop7({ symbol: "TEST", tf: "tf1", events: [ev({})] });
if (!box.innerHTML.includes("FORMING (1/2)")) throw new Error("forming deck failed");
// no events -> honest empty state, never a broken render
renderPaTop7({ symbol: "TEST", tf: "tf1", events: [] });
if (!box.innerHTML.includes("no live formations")) throw new Error("empty state failed");
console.log("ok");
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True,
                          text=True, timeout=60, cwd=str(ROOT),
                          check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
