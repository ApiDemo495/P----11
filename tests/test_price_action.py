"""Price-action input is closed-bar, strict, and context telemetry only."""
from app.price_action import _trigger, read


def test_strict_pin_requires_rejection_wick():
    direction, note = _trigger(100.0, 101.0, 95.0, 100.5,
                               100.0, 101.0, 99.0, 100.2)
    assert direction == 1
    assert "bullish pin" in note
    # A small wick cannot qualify as a pin.
    direction, _ = _trigger(100.0, 100.4, 99.8, 100.2,
                            100.0, 100.3, 99.8, 100.1)
    assert direction == 0


def test_strict_engulfing_requires_full_body_and_close_beyond():
    direction, note = _trigger(99.0, 102.0, 98.0, 101.0,
                               101.0, 102.0, 99.0, 100.0)
    assert direction == 1 and "engulfing" in note
    direction, _ = _trigger(100.0, 100.8, 99.8, 100.5,
                            101.0, 102.0, 99.0, 100.0)
    assert direction == 0


def test_price_action_never_reads_forming_bar():
    # Exactly 60 minutes of bars, with the final timestamp in the current
    # minute: only 59 are closed, so the result must be neutral.
    minute_now = 20_000 * 60
    times = [minute_now - (59 - i) * 60 for i in range(60)]
    values = [100.0 + i * 0.01 for i in range(60)]
    out = read(times, values, values, [x + 0.1 for x in values],
               [x - 0.1 for x in values], [1.0] * 60,
               price=values[-1], now=minute_now + 10)
    assert out["direction"] == 0 and out["score"] == 0
    assert out["strong"] is False


def test_price_action_is_neutral_on_insufficient_closed_history():
    out = read(None, [100.0] * 59, [100.0] * 59, [101.0] * 59,
               [99.0] * 59, [1.0] * 59)
    assert out["direction"] == 0 and out["score"] == 0


def test_analyze_full_report_two_step():
    """2026-12 Part 5: analyze() emits the full report shape."""
    from app.price_action import analyze
    bars = []
    base = 1700000000000
    for i in range(4000):
        c = 2000 + i * 0.05 + ((i * 37) % 11 - 5)
        bars.append({"t": base + i * 60000, "o": c - 0.4,
                     "h": c + 1.2, "l": c - 1.1, "c": c, "v": 5.0})
    rep = analyze("ETH", "tf1", bars_1m=bars, price=bars[-1]["c"],
                  tf_minutes=40, daily=list(bars[::1440])[:40],
                  now=bars[-1]["t"] / 1000.0 + 840.0)
    assert rep["ok"] is True
    assert rep["symbol"] == "ETH"
    assert rep["generated_at"] > 0
    assert isinstance(rep["counts"], dict) and rep["counts"]["total"] >= 1
    assert rep["pa_score"] <= 1.0 and rep["pa_score"] >= -1.0
    assert rep["pa_direction"] in (-1, 0, 1)
    for key in ("intraday", "swings", "fib", "forecast", "events"):
        assert key in rep, key
    assert rep["counts"]["total"] == len(rep["events"])


def test_counts_carry_both_verified_denominators():
    """Part-3 honesty: counts publish BOTH bases for the VERIFIED share.

    `verified_rate` divides by EVERY event (pending aftermath included —
    it under-reads at the live edge); `decided_rate` divides by
    verified + fakeout only (events whose 3-bar aftermath actually
    printed). Neither may be quoted without its denominator, and the
    arithmetic must match the event list exactly.
    """
    from app.price_action import analyze
    bars = []
    base = 1700000000000
    for i in range(4000):
        c = 2000 + i * 0.05 + ((i * 37) % 11 - 5)
        bars.append({"t": base + i * 60000, "o": c - 0.4,
                     "h": c + 1.2, "l": c - 1.1, "c": c, "v": 5.0})
    rep = analyze("ETH", "tf1", bars_1m=bars, price=bars[-1]["c"],
                  tf_minutes=40, daily=list(bars[::1440])[:40],
                  now=bars[-1]["t"] / 1000.0 + 840.0)
    c = rep["counts"]
    for key in ("verified", "step1_only", "rejected", "total",
                "decided", "verified_rate", "decided_rate"):
        assert key in c, f"counts missing {key!r}"
    verified, step1, rejected = (c["verified"], c["step1_only"],
                                 c["rejected"])
    assert c["total"] == verified + step1 + rejected
    assert c["decided"] == verified + rejected
    if c["total"]:
        assert c["verified_rate"] == round(verified / c["total"], 4)
    else:
        assert c["verified_rate"] is None
    if c["decided"]:
        assert c["decided_rate"] == round(verified / c["decided"], 4)
    else:
        assert c["decided_rate"] is None
    # the two bases are genuinely different populations whenever any
    # event is still pending — that is the whole point of publishing both
    if step1 > 0:
        assert c["verified_rate"] != c["decided_rate"]


def test_intraday_report_and_event_status_vocab():
    """2026-12 Part 5: intraday matrix + 3-state verification vocab."""
    from app.price_action import analyze, detect_events, verify_events
    bars = []
    base = 1700000000000
    for i in range(600):
        c = 2000 + (i * 0.03 if i % 9 else -2.0)
        bars.append({"t": base + i * 60000, "o": c - 0.3,
                     "h": c + 0.9, "l": c - 0.8, "c": c, "v": 4.0})
    rep = analyze("BTC", "tf2", bars_1m=bars, price=bars[-1]["c"],
                  tf_minutes=60, daily=list(bars[::1440])[:20],
                  now=bars[-1]["t"] / 1000.0 + 3600.0)
    intra = rep["intraday"]
    assert intra["available"] is True
    assert isinstance(intra["structure"], str)
    assert intra["pivot_highs"] >= 0 and intra["pivot_lows"] >= 0
    events = detect_events(bars, list(bars[::1440])[:20],
                           bars[-1]["c"])
    assert events, "fixture must produce at least one structure event"
    vols = [float(b["v"]) for b in bars]
    verified = verify_events(events, bars, [], {"agree": True}, vols)
    allowed = {"VERIFIED (2/2)", "STEP-1 ONLY (PENDING CLOSE/FLOW)",
               "REJECTED (FAKEOUT)", "REJECTED (SOURCE MISMATCH)"}
    assert all(ev["status"] in allowed for ev in verified)


def test_pa_analysis_runs_offline_from_cache_only():
    """Part 5 e2e: full analysis on generated bars never touches network."""
    import json

    from app.price_action import analyze
    bars = []
    base = 1700000000000
    for i in range(1200):
        c = 3000 + i * 0.02
        bars.append({"t": base + i * 60000, "o": c, "h": c + 2,
                     "l": c - 2, "c": c, "v": 3.0})
    rep = analyze("ETH", "tf1", bars_1m=bars, price=bars[-1]["c"],
                  tf_minutes=40, now=bars[-1]["t"] / 1000.0 + 600.0)
    assert rep["ok"]
    payload = json.dumps(rep, default=str)
    assert "http" not in payload.lower() or "binance" not in payload.lower()
    assert rep["counts"]["total"] >= 1


# ── Part-3 (2026-12): Swing Matrix populated from the tape ──────────────
def test_daily_from_tape_groups_utc_days_seconds_and_ms():
    from app.price_action import _daily_from_tape
    # seconds tape: two UTC days, aggregation o/h/l/c/v
    bars = [
        {"t": 1700000000 - 1700000000 % 86400 + 3600, "o": 10, "h": 12,
         "l": 9, "c": 11, "v": 1},
        {"t": 1700000000 - 1700000000 % 86400 + 7200, "o": 11, "h": 15,
         "l": 10, "c": 14, "v": 2},
        {"t": 1700000000 - 1700000000 % 86400 + 86400 + 60, "o": 14,
         "h": 16, "l": 13, "c": 15, "v": 3},
    ]
    days = _daily_from_tape(bars)
    assert len(days) == 2
    assert days[0]["o"] == 10 and days[0]["h"] == 15
    assert days[0]["l"] == 9 and days[0]["c"] == 14
    assert days[0]["v"] == 3 and days[1]["c"] == 15
    # ms tape (tests feed ms) normalises to the same seconds slots
    ms = [{**b, "t": b["t"] * 1000} for b in bars]
    assert _daily_from_tape(ms) == days
    assert _daily_from_tape([]) == []


def test_swing_matrix_is_populated_from_tape_without_vision_cache():
    """1D/3D/7D must come alive from the local tape alone — the old
    code read only backtest/cache/{sym}_1d.csv and the PA chart then
    printed 'daily swing unavailable - intraday fallback'."""
    from app.price_action import analyze, swing_matrix
    base = 1700000000 - 1700000000 % 86400
    bars = []
    for i in range(9 * 1440):                 # 9 days of 1m bars
        c = 3000 + (i // 1440) * 5 + (i % 1440) * 0.01
        bars.append({"t": base + i * 60, "o": c, "h": c + 2,
                     "l": c - 2, "c": c, "v": 3.0})
    # empty Vision cache (fresh clone): daily=[] must NOT empty the matrix
    rep = analyze("ETH", "tf1", bars_1m=bars, price=bars[-1]["c"],
                  tf_minutes=40, daily=[], now=bars[-1]["t"] + 600.0)
    sw = rep["swings"]
    for key in ("1d", "3d", "7d"):
        assert sw[key]["available"], f"{key} swing missing from tape"
        assert sw[key]["high"] > sw[key]["low"]
        assert sw[key]["structure"]
    assert rep["fib"]["available"]
    # matrix direct call on the same tape agrees with the report
    from app.price_action import _daily_from_tape, resample
    sw2 = swing_matrix(_daily_from_tape(bars), resample(bars, 40))
    assert sw2["1d"]["available"] and sw2["7d"]["available"]
    # cross-TF block exists and is honest when no Vision cache is present
    xt = rep["sources"].get("cross_tf") or {}
    assert set(xt) >= {"15m", "1h", "4h", "1d", "3d", "1w"}
    for key, row in xt.items():
        assert row["status"] in ("compared", "no-overlap", "unavailable"), key


def test_ui_never_claims_daily_swing_fallback():
    import pathlib
    js = pathlib.Path(__file__).resolve().parent.parent / "static" / "app.js"
    src = js.read_text(encoding="utf-8")
    assert "daily swing unavailable" not in src


# ── Part-3 detection (2026-12): structure, names, classical ─────────────
def _mk_bars(spec: list[tuple]) -> list[dict]:
    """spec: list of (o, h, l, c) tuples → closed 1m bars."""
    return [{"t": 1700000000 + i * 60, "o": o, "h": h, "l": l, "c": c,
             "v": 5.0} for i, (o, h, l, c) in enumerate(spec)]


def _zigzag(n_leg: int = 8, amp: float = 1.2, start: float = 100.0,
            rising: bool = True, drift: float = 0.35) -> list[tuple]:
    """Accumulating zigzag OHLC: each leg shifts the centre by `drift`
    so tops/bottoms are strictly monotone (pivot-friendly), with an
    extra turn wick so the pivot test's strict inequality can fire."""
    spec: list[tuple] = []
    price = start
    up = rising
    d = drift * (1 if rising else -1)
    for _leg in range(10):
        for k in range(n_leg):
            step = amp / n_leg * (1 if up else -1)
            o = price
            price += step
            c = price
            turn = (k == n_leg - 1)
            if up:
                h = c + (0.3 if turn else 0.12)
                l = o - 0.12
            else:
                h = o + 0.12
                l = c - (0.3 if turn else 0.12)
            spec.append((o, h, l, c))
        price += d
        up = not up
    return spec


def test_bos_vs_choch_follows_the_prevailing_structure():
    """A break WITH the trend is BOS; the first break AGAINST a settled
    LH/LL structure is CHoCH — the verdict veto keys off the latter."""
    from app.price_action import detect_events
    # HH/HL zigzag + breakout above the last swing high → BOS +1
    spec = _zigzag(rising=True)
    o = spec[-1][3]
    for extra in (0.8, 0.9, 1.0):
        c = o + extra
        spec.append((o, c + 0.1, o - 0.1, c))
        o = c
    evs = detect_events(_mk_bars(spec), [], spec[-1][3])
    bos = [e for e in evs if e["type"] == "BOS"]
    assert bos and bos[0]["direction"] == 1
    assert bos[0]["strength"]["impulse_atr"] > 0
    assert "pullback_pct" in bos[0]["strength"]
    assert not any(e["type"] == "CHoCH" for e in evs)
    # LH/LL zigzag + rally through the last lower high → CHoCH +1
    spec = _zigzag(rising=False, start=140.0)
    o = spec[-1][3]
    for extra in (1.5, 1.8, 2.2, 2.6):
        c = o + extra
        spec.append((o, c + 0.1, o - 0.1, c))
        o = c
    evs = detect_events(_mk_bars(spec), [], spec[-1][3])
    choch = [e for e in evs if e["type"] == "CHoCH"]
    assert choch and choch[0]["direction"] == 1
    assert "against" in choch[0]["detail"]


def test_named_single_candle_patterns_use_their_classic_names():
    """Marubozu ≥90% body, doji ≤10%, hammer/shooting-star wick ≥2×
    body — and NO PATTERN event may ship without a detail line (the
    generic 'PATTERN | —' row is forbidden)."""
    from app.price_action import detect_events
    # bullish marubozu
    spec = [(100.0, 100.3, 99.8, 100.1)] * 30
    spec += [(100.1, 100.4, 99.9, 100.2),
             (100.2, 105.5, 100.1, 105.4),
             (105.4, 105.6, 105.2, 105.5)]
    evs = detect_events(_mk_bars(spec), [], 105.5)
    assert any(e.get("pattern") == "Bullish Marubozu" for e in evs)
    # doji
    spec = [(100.0, 100.3, 99.8, 100.1)] * 32
    spec += [(100.1, 101.1, 99.1, 100.15)]
    evs = detect_events(_mk_bars(spec), [], 100.15)
    assert any(e.get("pattern") == "Doji" for e in evs)
    # hammer: small body at the top of the range, long lower wick
    spec = [(100.0, 100.3, 99.8, 100.1)] * 34
    spec += [(103.5, 103.8, 103.2, 103.6),
             (103.6, 103.9, 103.3, 103.7),
             (103.5, 104.2, 102.0, 104.0)]
    evs = detect_events(_mk_bars(spec), [], 104.0)
    assert any(e.get("pattern") == "Hammer" for e in evs)
    # shooting star mirror
    spec = [(100.0, 100.3, 99.8, 100.1)] * 34
    spec += [(100.5, 100.8, 100.3, 100.6),
             (100.6, 100.9, 100.4, 100.7),
             (100.6, 103.0, 100.55, 100.7)]
    evs = detect_events(_mk_bars(spec), [], 100.7)
    assert any(e.get("pattern") == "Shooting Star" for e in evs)
    # every PATTERN event on a rich tape carries its detail line
    spec = _zigzag() + [(100.0, 100.3, 99.8, 100.1)] * 4
    evs = detect_events(_mk_bars(spec), [], spec[-1][3])
    pats = [e for e in evs if e["type"] == "PATTERN"]
    assert pats, "zigzag tape must produce patterns"
    for e in pats:
        assert e.get("detail"), f"pattern without detail: {e.get('pattern')}"


def test_classical_patterns_double_top_and_trendlines():
    from app.price_action import detect_events
    # double top: two peaks within tolerance, trough ≥1 ATR between
    spec: list[tuple] = []
    p = 100.0
    for k in range(20):
        o = p
        p += 0.9
        spec.append((o, p + (0.3 if k == 19 else 0.1), o - 0.1, p))
    for _ in range(8):
        o = p
        p -= 1.4
        spec.append((o, o + 0.1, p - (0.3 if _ == 7 else 0.12), p))
    for k in range(8):
        o = p
        p += 1.3375                    # peak2 ≈ peak1 (within 0.5·ATR)
        spec.append((o, p + (0.3 if k == 7 else 0.1), o - 0.1, p))
    for _ in range(6):
        o = p
        p -= 0.2
        spec.append((o, o + 0.1, p - 0.1, p))
    evs = detect_events(_mk_bars(spec), [], p)
    dt = [e for e in evs if e.get("pattern") == "Double Top"]
    assert dt and dt[0]["direction"] == -1
    assert dt[0]["level"] < 118.0              # neckline, not the peaks
    # trendlines through the last two pivot lows / highs
    spec = _zigzag(rising=True)
    evs = detect_events(_mk_bars(spec), [], spec[-1][3])
    tlines = [e for e in evs if e["type"] == "TRENDLINE"]
    assert len(tlines) >= 1
    kinds = {e["kind"] for e in tlines}
    assert "rising support trendline" in kinds
    line = tlines[0]["line"]
    assert line["m"] != 0 and line["t1"] > line["t0"]


def test_atr_compression_fires_when_volatility_collapses():
    import random

    from app.price_action import detect_events
    rng = random.Random(5)
    spec: list[tuple] = []
    p = 100.0
    for _ in range(40):                       # volatile phase
        step = rng.choice([-1, 1]) * rng.uniform(0.8, 1.6)
        o = p
        p += step
        spec.append((o, max(o, p) + 0.5, min(o, p) - 0.5, p))
    for _ in range(30):                       # tight phase
        step = rng.choice([-1, 1]) * rng.uniform(0.02, 0.06)
        o = p
        p += step
        spec.append((o, max(o, p) + 0.03, min(o, p) - 0.03, p))
    evs = detect_events(_mk_bars(spec), [], p)
    comp = [e for e in evs if e["type"] == "ATR_COMPRESSION"]
    assert comp and comp[0]["compression_ratio"] < 0.5


def test_fvg_fill_pct_and_role_flip_geometry():
    """FVG fill % survives the rewrite; a broken swing retested from
    the new side becomes a ROLE_FLIP (role reversal)."""
    from app.price_action import detect_events
    # FVG: bar0 high below bar2 low, then a partial retracement
    # (detect_events needs >= 30 closed bars)
    spec = [(100.0, 100.4, 99.7, 100.1)] * 26
    spec += [(100.1, 100.5, 100.0, 100.4),      # b0 high 100.5
             (100.4, 103.5, 100.4, 103.4),      # impulse
             (103.4, 104.0, 102.6, 103.8),      # b2 low 102.6 > 100.5
             (103.8, 103.9, 101.4, 101.6),      # retrace into the gap
             (101.6, 101.9, 101.5, 101.8)]
    evs = detect_events(_mk_bars(spec), [], 101.8)
    fvgs = [e for e in evs if e["type"] == "FVG" and e["direction"] == 1]
    assert fvgs, "bullish FVG must be detected"
    assert 0 < fvgs[0]["fill_pct"] <= 100
    assert "mitigated" in fvgs[0]
    # role flip: rising zigzag (pivot highs), impulse breaks the last
    # high, then a retest closes back above it
    spec = _zigzag(rising=True, start=110.0)
    o = spec[-1][3]
    for extra in (2.0, 2.5):                  # break above the pivot
        c = o + extra
        spec.append((o, c + 0.1, o - 0.1, c))
        o = c
    for extra in (-2.6, -2.4):                # retest the old top
        c = o + extra
        spec.append((o, c + 0.1, o - 0.1, c))
        o = c
    spec.append((o, o + 0.1, o - 0.3, o + 0.2))  # hold above on retest
    evs = detect_events(_mk_bars(spec), [], spec[-1][3])
    flips = [e for e in evs if e["type"] == "ROLE_FLIP"]
    assert flips, "broken-and-retested swing must emit ROLE_FLIP"
    assert flips[0]["direction"] in (-1, 1)
    assert "role reversal" in flips[0]["detail"]


# ── Part-3 verdict wiring: structure guard + TP/SL snap ─────────────────
def _ev(status, direction, level=None, zone=None, typ="BOS", detail="x"):
    e = {"type": typ, "direction": direction, "status": status,
         "detail": detail}
    if level is not None:
        e["level"] = level
    if zone is not None:
        e["zone"] = zone
    return e


def test_structure_guard_blocks_the_side_that_runs_into_the_wall():
    from app.price_action import structure_guard
    price, atr = 100.0, 1.0
    # verified bearish CHoCH overhead → bull blocked regardless of dist
    rep = {"events": [_ev("VERIFIED (2/2)", -1, level=130.0,
                          typ="CHoCH", detail="choch")]}
    g = structure_guard(rep, price, atr)
    assert g["block_bull"] and not g["block_bear"]
    # verified supply within 2×ATR above → bull blocked
    rep = {"events": [_ev("VERIFIED (2/2)", -1, level=101.5,
                          typ="ROLE_FLIP", detail="res")]}
    g = structure_guard(rep, price, atr)
    assert g["block_bull"]
    # the same wall 10×ATR away is NOT "into" it → no block
    rep = {"events": [_ev("VERIFIED (2/2)", -1, level=130.0,
                          typ="ROLE_FLIP", detail="far")]}
    g = structure_guard(rep, price, atr)
    assert not g["block_bull"]
    # STEP-1 ONLY never vetoes (verified only, per mandate)
    rep = {"events": [_ev("STEP-1 ONLY (PENDING CLOSE/FLOW)", -1,
                          level=101.0, typ="BOS", detail="pend")]}
    g = structure_guard(rep, price, atr)
    assert not g["block_bull"]
    # mirror: verified demand underneath blocks bearish
    rep = {"events": [_ev("VERIFIED (2/2)", +1, zone=[98.5, 99.0],
                          typ="OrderBlock", detail="demand")]}
    g = structure_guard(rep, price, atr)
    assert g["block_bear"] and not g["block_bull"]
    # liquidity pool overhead counts as resistance
    rep = {"events": [_ev("VERIFIED (2/2)", 0, level=101.2,
                          typ="LIQUIDITY", detail="eq highs")]}
    g = structure_guard(rep, price, atr)
    assert g["block_bull"]


def test_snap_levels_targets_verified_structure_within_risk_bounds():
    from app.price_action import snap_levels
    guard = {"atr": 1.0, "levels": [
        {"level": 97.0, "side": "support", "type": "ROLE_FLIP"},
        {"level": 104.0, "side": "resistance", "type": "LIQUIDITY"},
        {"level": 99.5, "side": "support", "type": "FVG"}]}
    # long: entry 100, intended stop 2.0 (sl=98), tp=106
    # nearest support within [0.5,1.5]×2 = [1.0,3.0]: 97.0 (dist 3.15
    # with buffer → outside) vs 99.5-0.15=99.35 (dist 0.65 <1.0 → out);
    # choose entries that qualify:
    out = snap_levels(100.0, 1, 106.0, 98.0, guard)
    # 99.5 wall → cand 99.35, dist 0.65 < min keep1.0 → not taken;
    # 97.0 → cand 96.85, dist 3.15 > 1.5×2=3.0 → not taken either
    assert not out["snapped_sl"]
    # widen the intended stop so 97.0 qualifies (intend=2.4 → band
    # [1.2, 3.6], dist 3.15 ✓): SL snaps to 97.0 − 0.15
    out = snap_levels(100.0, 1, 106.0, 97.6, guard)
    assert out["snapped_sl"] and abs(out["sl"] - 96.85) < 1e-9
    # TP: nearer verified wall at 104 (< 106) shortens the target and
    # keeps ≥1:1 (dist 4 ≥ intend 2.4)
    assert out["snapped_tp"] and out["tp"] == 104.0
    # a wall that would push the ratio below 1:1 is ignored
    out = snap_levels(100.0, 1, 106.0, 98.0,
                      {"atr": 1.0, "levels": [
                          {"level": 100.5, "side": "resistance",
                           "type": "LIQUIDITY"}]})
    assert not out["snapped_tp"] and out["tp"] == 106.0
    # part flags: SL-only pass never touches TP
    out = snap_levels(100.0, 1, 106.0, 97.6, guard, snap_tp=False)
    assert out["snapped_sl"] and not out["snapped_tp"]


def test_pattern_events_carry_the_bar_close_for_chart_markers():
    """Every PATTERN event ships a `price` (its bar's close) so the
    main LineChart can place a named marker without re-reading the
    tape — singles like Hammer have no level of their own."""
    from app.price_action import detect_events
    spec = [(100.0, 100.3, 99.8, 100.1)] * 30
    spec += [(100.1, 100.4, 99.9, 100.2),
             (100.2, 105.5, 100.1, 105.4),
             (105.4, 105.6, 105.2, 105.5)]
    evs = detect_events(_mk_bars(spec), [], 105.5)
    pats = [e for e in evs if e["type"] == "PATTERN"]
    assert pats
    for e in pats:
        assert isinstance(e.get("price"), (int, float))
        assert e["price"] > 0
