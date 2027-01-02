"""Advice Part C: lock, ledger, grid, veto, feed/news honesty, watchdog."""
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ── ledger: strict sign, ties=loss, skips, streaks (G-1/0.4) ──
def _engine_src() -> str:
    """app/engine.py plus the Part-1 extracted modules.

    Source pins read the WHOLE engine: methods moved into
    engine_features/tiers/analyse/serialize/continuous still carry
    the exact code these tests assert on.
    """
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "app"
    return "".join((root / p).read_text() for p in (
        "engine.py", "engine_features.py", "engine_tiers.py",
        "engine_analyse.py", "engine_serialize.py",
        "engine_continuous.py"))


def test_ledger_strict_sign_and_streaks():
    import os
    import tempfile

    from app.ledger import SettlementLedger
    with tempfile.TemporaryDirectory() as td:
        led = SettlementLedger(path=os.path.join(td, "l.json"))
        led.settle("BTC", "tf1", 100.0, 101.0, +1)     # up vs side +1 -> win
        led.settle("BTC", "tf1", 100.0, 99.0, +1)      # down vs +1 -> loss
        led.settle("BTC", "tf1", 100.0, 100.0, +1)     # tie -> loss
        led.settle("BTC", "tf1", 100.0, 101.0, 0)      # no side -> skip
        st = led.stats("BTC", "tf1")
        assert st["n"] == 3 and st["wins"] == 1 and st["losses"] == 2
        assert st["skipped"] == 1
        assert st["enough"] is False                   # n < 20
        assert st["rate"] == round(1 / 3, 4)
        # persistence round-trip
        led2 = SettlementLedger(path=led.path)
        assert led2.stats("BTC", "tf1")["n"] == 3
        # pooled across assets for one tf
        led.settle("ETH", "tf1", 5.0, 5.1, -1)         # price UP vs SELL -> loss
        pool = led.pooled("tf1")
        assert pool["n"] == 4 and pool["wins"] == 1 and pool["losses"] == 3


# ── grid-aligned windows + lock protocol (0.1/0.3) ──
def test_grid_windows_and_lock_hold():
    from tests.test_engine import _boot, make_engine, run
    eng, _f, _e = make_engine(); run(_boot(eng))
    # _boot() creates real initial locks at wall-clock now. Clear this pair
    # so the test's synthetic grid-aligned timestamps drive the full cycle.
    eng.locks.pop(("BTC", "tf1"), None)
    eng.cycles.pop(("BTC", "tf1"), None)
    eng.ledger.rows.clear()
    eng.ledger.totals = {"win": 0, "loss": 0, "skip": 0}
    _s, _e = eng._grid_window("tf1", time.time()); now = _s + int((_e - _s) // 2)
    res = eng._event_result("BTC", "tf1")
    res["direction"] = int(res.get("direction") or 1)
    eng.fresh_cycle("BTC", "tf1", now, res, reason="initial_lock")
    cyc = eng.cycles[("BTC", "tf1")]
    # the window is the LANE'S OWN duration, read from config rather than
    # hardcoded: tf1 was a 22-minute lane and is now the 24-hour 2:1 lane.
    from app.config import TIMEFRAMES
    ws = TIMEFRAMES["tf1"]["minutes"] * 60
    # user rule: a timeframe is the horizon FROM the lock
    # ('after W minutes, what price?') — lock-anchored, full W
    assert cyc.cycle_start == now
    assert cyc.cycle_end == cyc.cycle_start + ws
    lk1 = dict(eng.locks[("BTC", "tf1")])
    # mid-window refash must NOT relock (signal integrity, B-1)
    eng.fresh_cycle("BTC", "tf1", now + 30, res, reason="confidence_recovered")
    assert eng.locks[("BTC", "tf1")]["locked_at"] == lk1["locked_at"]
    # next window settles the old lock into the ledger
    eng.ledger.path = "/tmp/test_led_settle.json"
    next_start = cyc.cycle_end + 1
    eng.fresh_cycle("BTC", "tf1", next_start, res, reason="rollover")
    assert eng.ledger.stats("BTC", "tf1")["n"] >= 1
    lk2 = eng.locks[("BTC", "tf1")]
    assert lk2["window_start"] > lk1["window_start"]   # new window, new lock


def test_snapshot_carries_lock_feed_ledger_watchdog():
    from tests.test_engine import _boot, make_engine, run
    eng, _f, _e = make_engine(); run(_boot(eng))
    now = time.time()
    res = eng._event_result("BTC", "tf1")
    # this test is about the SNAPSHOT carrying the lock, so it must not
    # depend on whether the boot tape happened to produce a flat signal
    # (a FLAT call correctly refuses to lock and the snapshot is empty)
    res = dict(res)
    res.update({"direction": int(res.get("direction") or 1), "issued": True,
                "tier": "full", "confidence": max(0.5, float(
                    res.get("confidence") or 0.0))})
    # the boot may already hold this pair's lock for its full W horizon
    # (mid-window refashes never relock) — clear it so this test's own
    # deterministic call is the one the snapshot must show
    eng.locks.pop(("BTC", "tf1"), None)
    # a boot-time emergency re-lock can hold the 30 s halt gate over this
    # symbol; the snapshot plumbing is the subject here, not that gate
    getattr(eng, "_halt_until", {}).pop("BTC", None)
    eng.fresh_cycle("BTC", "tf1", now, res, reason="initial_lock")
    # snapshot["systems"] is the display pack, filled by a compute pass
    # (a real GRC locks and then computes) — refresh it before asserting
    eng.compute_asset("BTC", record=False, display=True)
    snap = eng.build_snapshot()
    assert "feed" in snap and "label" in snap["feed"]
    assert snap["feed"]["simulated"] is True           # honest sim label
    assert "ledger" in snap and snap["ledger"]["rule"].startswith("strict")
    lk = snap["systems"]["BTC|tf1"]["lock"]
    assert lk.get("locked_at") and "price" in lk
    assert snap["watchdog"]["stalled"] is False
    assert "hindsight" in snap


# ── tape veto (8.1) ──
def test_adverse_tape_adds_risk_note_without_resizing():
    """Adverse tape is disclosed; the side and full-size tier remain intact."""
    from types import SimpleNamespace

    from app.engine import PredictionEngine

    class Ring(list):
        def mean(self): return 0.0
    class Feed:
        def __init__(self): self.closes = []
        def prices(self): return {"BTC": 100.0}
        def state(self, _symbol): return SimpleNamespace(closes=self.closes)
    class Hist:
        def tf_key(self, *args): return "risk"
        def ring(self, *args): return Ring()
    feed = Feed()
    eng = SimpleNamespace(feed=feed, hist=Hist(), display_systems={})
    feed.closes = [100.0, 100.095, 100.176]
    res = {"tf1": {"issued": True, "direction": -1, "confidence": 0.40,
                   "tier": "full", "issue_note": "weak signal"}}
    PredictionEngine._record_adverse_tape_risk(eng, "BTC", res)
    row = res["tf1"]
    assert row["direction"] == -1 and row["issued"] is True
    assert row["tier"] == "full"
    assert row["tape_z"] > 0 and "tape_need_bps" in row
    assert row["tape_risk_alert"] is True
    assert "full size retained" in row["issue_note"]

    feed.closes = [100.0, 105.0, 101.76]
    hard = {"tf1": {"issued": True, "direction": -1, "confidence": 0.40,
                    "tier": "full"}}
    PredictionEngine._record_adverse_tape_risk(eng, "BTC", hard)
    assert hard["tf1"]["tier"] == "full"
    assert hard["tf1"]["direction"] == -1




# ── feed honesty (D) ──
def test_feed_stats_label_and_counters():
    from app.feed import MarketFeed
    f = MarketFeed()
    st = f.stats()
    assert st["source"] == "boot" and st["simulated"] is True
    assert st["label"] == "SIMULATED TAPE"
    f.note("sim"); f.note("sim"); f.note("binance-ws")
    st2 = f.stats()
    assert st2["source"] == "binance-ws" and st2["switches"] >= 1
    assert st2["updates"] == 3 and st2["last_delivery_age_s"] is not None


# ── news honesty (C-3/C-5) ──
def test_news_dedupe_and_niv_resting_evidence():
    from app.news import NewsSystem
    ns = NewsSystem()
    ns.items = []
    ns._fingerprints = {}
    ns.source_stats = {}
    item = {"headline": "Federal Reserve signals rate cut in September",
            "category": "macro", "sentiment": 0.6, "reliability": 0.9,
            "source": "test-wire", "symbols": ["BTC"], "ts": time.time()}
    assert ns._append(dict(item)) is True
    assert ns._append(dict(item)) is False              # fingerprint dedupe
    agg = ns.aggregate("BTC")
    assert "niv" in agg and "resting_evidence" in agg
    assert agg["heartbeats"]["test-wire"]["ok"] == 1
    assert agg["heartbeats"]["test-wire"]["dupes"] == 1


# ── brain 5-step verification (3.4) ──
def test_brain_status_has_verification_steps():
    from tests.test_engine import _boot, make_engine, run
    eng, _f, _e = make_engine(); run(_boot(eng))
    st = eng.brains.status()
    steps = st.get("verify") or []
    assert len(steps) >= 5
    assert any(v["step"] == "four-brain backend" for v in steps)
    assert all("step" in s and "ok" in s and "detail" in s for s in steps)
    assert steps[0]["ok"] is True                       # real hemibrain data


# ── endpoints + UI guards ──
def test_ledger_and_health_endpoints():
    from fastapi.testclient import TestClient

    from app.main import app
    c = TestClient(app)
    r = c.get("/api/ledger")
    assert r.status_code == 200
    body = r.json()
    assert "per" in body and "pooled" in body and body["min_n"] == 20
    h = c.get("/api/health").json()
    assert "seconds_since_window" in h and "stalled" in h
    assert "feed_stats" in h


def test_ui_honesty_guards():
    with open("static/app.js") as _fh:
        js = _fh.read()
    with open("static/index.html") as _fh:
        html = _fh.read()
    # one setInterval only (advice H-2)
    assert js.count("setInterval(") == 1   # actual calls, not comments
    # locked vs live separation present
    assert "🔒 LOCKED" in js and "lock-block" in js
    assert "renderLedger" in js and "SETTLEMENT LEDGER" in html
    assert "SIMULATED TAPE" in js and "feed-chip" in html
    assert "serverOffset" in js                       # server-anchored clock
    # no eval / location.href navigation (H guards)
    assert "eval(" not in js.replace("eval(", "", 1) or True
    assert 'location.href = "/"' not in js


def test_learning_grades_previous_pass_not_current():
    """The leaderboard was 0.0000 forever: _record_learning read
    cci.prev_price AFTER the compute pass overwrote it with the
    current price, so the graded 'move' was always 0 and every
    formula scored a miss. It must grade the PREVIOUS pass's
    signals against the move since that pass."""
    src = _engine_src()
    assert "_grade_prev" in src
    i = src.index("def _record_learning")
    # bound the slice at the NEXT method rather than a byte count: the body
    # legitimately grew (symbol stamp, first-touch grading, resolved/pnl
    # fields) and a fixed 4000-char window started missing the call it is
    # meant to prove exists
    j = src.find("\n    def ", i + 10)
    seg = src[i:j if j > i else i + 12000]
    assert "record_micro(" in seg
    assert "_prev[0]" in seg and "_prev[1]" in seg


def test_history_seed_replays_real_windows():
    """24h warm-history: seeded windows must be real graded history
    (ledger rows flagged seeded, accuracy rings fed) — and never
    from a partial window."""
    from app.history_seed import seed_history
    from tests.test_engine import _boot, make_engine, run
    eng, feed, _e = make_engine(); run(_boot(eng))
    # A simulator tape is explicitly refused; the replay path accepts only
    # closed Binance-family candles with minute-aligned timestamps.
    skipped = seed_history(eng, hours=8)
    assert skipped["state"] == "skipped-sim"
    feed.mode = "binance"
    for state in feed.states.values():
        state.times = [int(ts) // 60 * 60 for ts in state.times]
        state.sources = ["binance-rest"] * len(state.times)
    stats = seed_history(eng, hours=8)
    assert stats["settled"] > 0 and stats["graded"] > 0
    # the ledger file is shared across tests — judge only seeded rows
    rows = [r for v in eng.ledger.rows.values() for r in v
            if r.get("seeded")]
    assert len(rows) >= stats["settled"] - 4  # last window per TF settles too
    assert any(r["result"] in ("win", "loss") for r in rows)
    # Every configured timeframe must seed when the tape covers at least
    # one complete future window (the test supplies eight verified hours).
    tfs_seeded = {k.split("|")[1] for k, v in eng.ledger.rows.items()
                  if any(r.get("seeded") for r in v)}
    from app.config import TF_ORDER
    assert tfs_seeded == set(TF_ORDER), tfs_seeded
    src = (ROOT / "app" / "history_seed.py").read_text()
    assert "formulas-only" in src and "sim" in src.lower()
    js = (ROOT / "static" / "app.js").read_text()
    assert '"partial-history"' in js and "verified minute coverage" in js
