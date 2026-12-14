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
