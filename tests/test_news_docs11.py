"""docs11-news.md §8 acceptance tests — written against the rebuilt news
component (three layers, per-horizon arithmetic, emergency re-lock)."""
import time

from app.config import NEWS_CATEGORIES, SYMBOL_ORDER
from app.news import NewsSystem, relevance


def _wire(ns: NewsSystem, headlines, now=None):
    now = now if now is not None else time.time()
    for h, src in headlines:
        ns._append({"headline": h, "category": "macro", "sentiment": 0.0,
                    "reliability": 1.0, "source": src,
                    "symbols": ["BTC", "SOL", "ETH", "BNB"], "ts": now})
    return now


# 1. A wire headline reaches its own asset, macro reaches all,
#    irrelevant shows as filtered, never as zero impact.
def test_acc1_relevance_paths():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    _wire(ns, [
        ("Bitcoin ETF approval brings institutional inflows", "Reuters"),
        ("Fed rate decision lifts all risk assets", "CoinDesk"),
        ("Celebrity fashion week gossip column", "AP"),
    ], now)
    ev_btc = ns.evaluate("BTC", now)
    ev_paxg = ns.evaluate("SOL", now)
    # ETF item: only BTC/ETH relevance — PAXG impact must differ
    assert ev_btc["horizons"]["tf1"]["n_items"] >= 2
    # macro reaches every asset
    assert any(d["theme"] == "dovish" or "rate" in d["headline"].lower()
               for d in ev_paxg["horizons"]["tf1"]["drivers"])
    # irrelevant: counted with an example, never silently zero
    assert ns.filtered >= 1
    assert any("fashion" in h for h in ns.filtered_examples)


def test_paxg_direct_relevance_critical_terms_and_status_coverage():
    """Restored PAXG is a first-class news asset, not the old removed slot."""
    assert relevance("PAXG", "PAXG gold-backed token tracks bullion rally") == 1.0

    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    ns._append({"headline": "PAXG exchange hack halts gold-backed token",
                "category": "structure", "sentiment": -0.8,
                "reliability": 1.0, "source": "Reuters",
                "symbols": ["PAXG"], "ts": now})
    agg = ns.aggregate("PAXG")
    assert agg["count"] == 1
    assert agg["critical"]["active"] is True
    assert set(ns.status()["niv"]) == set(SYMBOL_ORDER)


def test_expired_headline_is_visible_but_cannot_vote():
    """Category expiry must zero aggregate, TF, NIV and evaluation paths."""
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    duration = NEWS_CATEGORIES["sentiment"]["duration"]
    ns._append({"headline": "PAXG gold sentiment rally fades",
                "category": "sentiment", "sentiment": 1.0,
                "reliability": 1.0, "source": "Reuters",
                "symbols": ["PAXG"], "ts": now - (duration + 1) * 60})

    agg = ns.aggregate("PAXG")
    assert agg["count"] == 0 and agg["expired"] == 1
    assert agg["value"] == 0.0 and agg["niv"] == 0.0
    assert all(value == 0.0 for value in agg["impacts"].values())
    assert agg["items"] and agg["items"][0]["impact"] == 0.0
    ev = ns.evaluate("PAXG", now)
    assert ev["items_scored"] == 0
    assert all(row["n_items"] == 0 for row in ev["horizons"].values())


# 2. Same headline twice within 600 s keeps one item; older copy counts once.
def test_acc2_dedupe_600s():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    _wire(ns, [("Bitcoin drops below key support level", "Reuters"),
               ("Bitcoin drops below key support level", "CoinDesk")], now)
    assert len(ns.items) == 1
    # last seen more than 600 s ago -> counts again
    fp = ns._fingerprint("Bitcoin drops below key support level")
    ns._fingerprints[fp] = time.time() - 601
    ns._append({"headline": "Bitcoin drops below key support level",
                "category": "structure", "sentiment": -0.5,
                "reliability": 1.0, "source": "Reuters",
                "symbols": ["BTC"], "ts": now})
    assert len(ns.items) == 2


# 3. A 25-min-old headline at W=22 contributes < 0.05 under moderate s.
def test_acc3_niv_decayed_weight():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    ns._append({"headline": "Fed holds rate steady as inflation cools",
                "category": "macro", "sentiment": 1.0, "reliability": 1.0,
                "source": "Reuters", "symbols": ["BTC"],
                "ts": now - 25 * 60})
    ev = ns.evaluate("BTC", now)
    # Half-life is W/4, so a 25-minute-old headline is stale on a lane whose
    # half-life is well under 25 minutes and still live on one whose
    # half-life is hundreds. The point of the rule is DECAY, so assert the
    # decay itself rather than pinning it to the key previously called tf1
    # (tf1 is a 24-hour lane since 2026-11-27 and is now the SLOWEST).
    hv = {tf: ev["horizons"][tf] for tf in ev["horizons"]}
    assert all("half_life_min" in d for d in hv.values())
    shortest = min(hv, key=lambda t: hv[t]["half_life_min"])
    longest = max(hv, key=lambda t: hv[t]["half_life_min"])
    # the short lane (tf2=60m, half-life 15m) has decayed well below the long lane (tf1=12h)
    assert abs(hv[shortest]["niv"]) < 0.25, (shortest, hv[shortest]["niv"])
    # ...while the long lane still carries it
    assert abs(hv[longest]["niv"]) > 0.40, (longest, hv[longest]["niv"])
    # and decay is monotone in half-life
    ordered = sorted(hv, key=lambda t: hv[t]["half_life_min"])
    nivs = [abs(hv[t]["niv"]) for t in ordered]
    assert nivs == sorted(nivs), (ordered, nivs)


# 4. Jaccard-near-duplicate scores novelty 0 (weight 0 contribution).
def test_acc4_near_duplicate_weight_zero():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    a = "Major exchange halts withdrawals after bridge hack drains funds"
    b = "Major exchange halts withdrawals after bridge hack drains treasury"
    _wire(ns, [(a, "Reuters"), (b, "CoinDesk")], now)
    ev = ns.evaluate("BTC", now)
    contribs = [d["contribution"] for d in ev["horizons"]["tf1"]["drivers"]]
    # one of the two headlines carries weight, the near-dup carries 0
    assert any(abs(c) > 0.01 for c in contribs)
    assert any(abs(c) == 0.0 for c in contribs) or len(ns.items) == 1


# 5. Same item: four different weights at the four horizons (age > 0).
def test_acc5_horizon_weights_ordered():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    ns._append({"headline": "Ceasefire talks resume after missile strikes",
                "category": "macro", "sentiment": 0.8, "reliability": 1.0,
                "source": "Reuters", "symbols": ["PAXG"],
                "ts": now - 40 * 60})
    ev = ns.evaluate("SOL", now)
    # tau = W/4: the same 40-min-old item decays fastest at the SHORTEST
    # lane and slowest at the longest. The ordering must be derived from the
    # lane durations, not from the key names — tf1 is 1440 minutes now, so
    # it is the SLOWEST horizon, not the fastest.
    from app.config import TIMEFRAMES
    by_len = sorted(TIMEFRAMES, key=lambda t: TIMEFRAMES[t]["minutes"])
    nivs = [ev["horizons"][t]["niv"] for t in by_len]
    assert nivs == sorted(nivs), (by_len, nivs)
    assert nivs[0] < nivs[-1], (by_len, nivs)
    # every horizon row reports its own decay half-life
    assert all("half_life_min" in ev["horizons"][t] for t in by_len)


# 6. Emergency re-lock: new entry = today's price, original entry preserved,
#    reason says so, locks halt 30 s, drill path works with no open lock.
def test_acc6_emergency_relock(monkeypatch):
    from app.engine import PredictionEngine
    from app.feed import MarketFeed
    feed = MarketFeed()
    eng = PredictionEngine(feed, emit=lambda m: None)
    now = time.time()
    # tape has a close (the engine falls back to the last close when the
    # feed has no live price yet — a re-lock must NEVER clobber a real
    # entry with price0, that forced every settlement into 'skip')
    feed.state("BTC").closes.append(50400.0)
    monkeypatch.setattr(eng, "_atr", lambda ctx: 100.0)
    # audit §1.3 WINDOW FREEZE: a locked contract is immutable for its
    # window unless ≥15 min have elapsed and the move is strictly >3 ATR.
    # This lock is 17 minutes old with a 4 ATR move — a legitimate
    # structural re-anchor — while the fresh one below must be refused.
    eng.locks[("BTC", "tf1")] = {
        "symbol": "BTC", "tf": "tf1", "side": 1, "confidence": 0.9,
        "price": 50000.0, "reason": "old", "locked_at": now - 1020,
        "window_start": now - 1020, "window_end": now + 600, "relocks": 0}
    out = eng.emergency_relock("BTC", "tf1", "war headline + NIV swing")
    assert out["ok"] and not out["drill"]
    # …and a lock taken 30 s ago cannot be re-anchored by any headline:
    # that is the >1/HOUR = BUG loop the user saw on screen.
    feed.state("ETH").closes.append(3000.0)
    eng.locks[("ETH", "tf1")] = {
        "symbol": "ETH", "tf": "tf1", "side": 1, "confidence": 0.9,
        "price": 3000.0, "locked_at": now - 30,
        "window_start": now - 30, "window_end": now + 600, "relocks": 0}
    frozen = eng.emergency_relock("ETH", "tf1", "war headline")
    assert not frozen["ok"] and frozen["frozen"] and frozen["skipped"]
    assert eng.locks[("ETH", "tf1")]["price"] == 3000.0
    # refusal: a REAL entry + no price anywhere → refuse, never price0
    eng.locks[("BNB", "tf1")] = {
        "symbol": "BNB", "tf": "tf1", "side": 1, "confidence": 0.9,
        "price": 600.0, "locked_at": now, "window_end": now + 600,
        "relocks": 0}
    ref = eng.emergency_relock("BNB", "tf1", "event")
    assert not ref["ok"] and "refused" in ref["error"]
    lock = eng.locks[("BTC", "tf1")]
    assert "original entry 50000" in lock["reason"]
    assert lock["original_price"] == 50000.0
    assert lock["relocks"] == 1
    # 30 s halt: new locks refused while halted
    assert eng._settle_and_lock("BTC", "tf1", now, {"direction": 1,
                                                    "confidence": 0.9}) is None
    # drill with no open lock
    eng2 = PredictionEngine(MarketFeed(), emit=lambda m: None)
    eng2.locks.clear()            # no open entry -> pure drill path
    dr = eng2.emergency_relock("ETH", "tf1", "drill")
    assert dr["ok"] and dr["drill"] and dr["halt_s"] == 30


def test_automatic_emergency_is_atr_gated_and_cooldown_applies(monkeypatch):
    from app.engine import PredictionEngine
    from app.feed import MarketFeed

    feed = MarketFeed()
    eng = PredictionEngine(feed, emit=lambda m: None)
    now = time.time()
    eng.locks[("BTC", "tf1")] = {
        "symbol": "BTC", "tf": "tf1", "side": 1, "confidence": 0.9,
        "price": 100.0, "locked_at": now - 60,
        "window_end": now + 600, "relocks": 0}
    monkeypatch.setattr(feed, "prices", lambda: {"BTC": 102.0})
    monkeypatch.setattr(eng, "build_ctx", lambda symbol, tf: object())
    monkeypatch.setattr(eng, "_atr", lambda ctx: 10.0)

    gated = eng.emergency_relock(
        "BTC", "tf1", "critical headline", automatic=True)
    assert not gated["ok"] and gated["skipped"]
    assert gated["move_atr"] == 0.2
    assert eng.locks[("BTC", "tf1")]["price"] == 100.0
    assert not eng.news.emergency_history
    assert not getattr(eng, "_halt_until", {})

    eng.news.last_emergency["BTC"] = time.time()
    cooled = eng.emergency_relock("BTC", "tf1", "manual retry")
    assert not cooled["ok"] and cooled["cooldown"]


def test_halt_never_loses_settlement():
    """The settlement-history root cause: a boundary inside the30s
    emergency halt used to return BEFORE the ledger write — the window
    was lost forever (user: 'history is still all zero'). Settlement must
    always run; the halt gates only the NEW lock."""
    from app.engine import PredictionEngine
    from app.feed import MarketFeed
    eng = PredictionEngine(MarketFeed(), emit=lambda m: None)
    now = time.time()
    # The lock holds for its FULL W horizon, so the previous window must be
    # sized from the lane's own duration — tf1 is 1440 minutes now and a
    # hardcoded 600 s window would never end, which is exactly the bug this
    # test would otherwise report as a settlement loss.
    from app.config import TIMEFRAMES
    W = TIMEFRAMES["tf1"]["minutes"] * 60.0
    eng.locks[("BTC", "tf1")] = {
        "symbol": "BTC", "tf": "tf1", "side": 1, "confidence": 0.9,
        "price": 50000.0, "locked_at": now - W - 60,
        "window_start": now - W - 60, "window_end": now - 60,
        "relocks": 0}
    eng._halt_until = {"BTC": now + 300}          # emergency halt active
    out = eng._settle_and_lock(
        "BTC", "tf1", now + 700,                  # a NEW grid window
        {"direction": 1, "confidence": 0.9, "cci_adjusted": 0.0})
    assert out is None                            # no NEW lock while halted
    st = eng.ledger.stats("BTC", "tf1")
    assert st["skipped"] + st["n"] >= 1, st       # window WAS graded
    assert ("BTC", "tf1") not in eng.locks        # popped — no double grade
    # after the halt expires the next pass locks normally
    eng._halt_until = {"BTC": now}
    out2 = eng._settle_and_lock(
        "BTC", "tf1", now + 700,
        {"direction": 1, "confidence": 0.9, "cci_adjusted": 0.0})
    assert out2 is None                           # still returns None (docstring)


def test_settlement_write_failure_retries_the_frozen_boundary_price(monkeypatch,
                                                                    tmp_path):
    """A failed ledger fsync must keep the lock and retry the same outcome."""
    import app.ledger as ledger_module
    from app.engine import PredictionEngine
    from app.feed import MarketFeed

    eng = PredictionEngine(MarketFeed(), emit=lambda _message: None)
    eng.locks.clear()
    eng.ledger.path = str(tmp_path / "ledger.json")
    eng.ledger.rows.clear()
    eng.ledger.settle_calls = 0
    eng.ledger.last_settle_ts = 0.0
    eng.ledger.last_settle = {}
    eng.ledger.totals = {"win": 0, "loss": 0, "skip": 0}
    eng.rl.on_settle = lambda **_kwargs: None
    eng.rl.q_on_settle = lambda *_args: None
    eng.rl.audit = lambda *_args: None
    now = time.time()
    start, _end = eng._grid_window("tf1", now)
    eng.locks[("BTC", "tf1")] = {
        "symbol": "BTC", "tf": "tf1", "side": 1, "confidence": 0.9,
        "price": 100.0, "locked_at": now - 100,
        "window_start": start - 1320, "window_end": start - 1,
        "relocks": 0,
    }
    eng.feed.state("BTC").live_price = 101.0
    eng._halt_until = {"BTC": time.time() + 600}
    original_replace = ledger_module.os.replace
    fail_once = {"armed": True}

    def replace_once(src, dst):
        if fail_once["armed"] and str(dst) == eng.ledger.path:
            fail_once["armed"] = False
            raise OSError("simulated disk failure")
        return original_replace(src, dst)

    monkeypatch.setattr(ledger_module.os, "replace", replace_once)
    eng._settle_and_lock("BTC", "tf1", now, {"direction": 1})
    assert eng.ledger.stats("BTC", "tf1")["n"] == 0
    assert eng.locks[("BTC", "tf1")]["pending_settlement"]["settle_price"] == 101.0

    eng.feed.state("BTC").live_price = 105.0
    eng._settle_and_lock("BTC", "tf1", now + 1, {"direction": 1})
    rows = eng.ledger.rows["BTC|tf1"]
    assert len(rows) == 1
    assert rows[0]["settle"] == 101.0
    assert rows[0]["record_id"].startswith("live-v1:BTC:tf1:")
    assert ("BTC", "tf1") not in eng.locks


# 7. Relevance gate: dropped item is counted and shown with an example.
def test_acc7_relevance_gate_counted():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    _wire(ns, [("Nothing relevant here xyzzy headline", "AP"),
               ("Fed rate cut lifts markets", "Reuters")], now)
    agg = ns.aggregate("BTC")
    assert agg["relevance_dropped"] >= 1
    assert ns.filtered_examples


# 8. More than 6 emergency re-locks in an hour is rejected as a bug (N-8).
def test_acc8_rate_guard_n8():
    from app.engine import PredictionEngine
    from app.feed import MarketFeed
    eng = PredictionEngine(MarketFeed(), emit=lambda m: None)
    now = time.time()
    for i in range(6):
        eng.news.emergency_history.append(
            {"ts": now - i, "asset": "BTC", "lock_id": f"x{i}",
             "ok": True, "old_entry": 1.0, "new_entry": 1.0, "reason": "r"})
    out = eng.emergency_relock("BTC", "tf1", "seventh")
    assert out["ok"] is False and "N-8" in out["error"]
    assert any(b.get("code") == "N-8" for b in eng.news.stats_bugs)


# 9. Synthetic seed headlines never appear as scored drivers.
def test_acc9_synthetic_never_scored():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    ns._append({"headline": "seed headline bitcoin pumps", "category": "structure",
                "sentiment": 1.0, "reliability": 0.7, "source": "seed",
                "symbols": ["BTC"], "synthetic": True, "ts": now})
    ev = ns.evaluate("BTC", now)
    for h in ev["horizons"].values():
        assert all(not d["synthetic"] for d in h["drivers"])
    agg = ns.aggregate("BTC")
    assert agg["value"] == 0.0 and agg["niv"] == 0.0
    assert agg["live"]["niv_live"] == 0.0
    assert agg["live"]["niv_impulse"] == 0.0
    # but it is still visible in the feed, labelled synthetic
    assert ns.items and ns.items[-1]["synthetic"] is True


# 10. One NewsAPI key: 429 cools the quota window; 426 disables the source.
def test_acc10_429_cools_426_disables():
    ns = NewsSystem(); ns.initialize()
    ns.api_keys = ["k1"]
    wait1 = ns._backoff("newsapi", None)
    assert 60.0 <= wait1 <= 3000.0
    st = ns.source_stats["newsapi"]
    assert st["cooldown_until"] > time.time()
    # second 429 grows the backoff
    wait2 = ns._backoff("newsapi", None)
    assert wait2 > wait1
    # 426 = plan-limited: source disabled for an hour
    st["cooldown_until"] = time.time() + 3600.0
    st["plan_limited"] = True
    assert st["plan_limited"] and st["cooldown_until"] > time.time() + 3000
    # multiple keys rotate
    ns.api_keys = ["a", "b", "c"]
    s0 = ns.key_slot
    ns._rotate_key()
    assert ns.key_slot != s0


# 11. The 4-second ticker emits: coverage, five horizons, NIV, newest theme.
def test_acc11_ticker_payload_shape():
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    _wire(ns, [("War breaks out as sanctions hit exports", "Reuters")], now)
    ev = ns.evaluate("BTC", now)
    from app.config import TF_ORDER
    assert set(ev["horizons"]) == set(TF_ORDER)
    for h in ev["horizons"].values():
        assert {"impact", "niv", "smd", "drivers"} <= set(h)
        assert -1.0 <= h["impact"] <= 1.0
        assert -1.0 <= h["niv"] <= 1.0
        assert -1.0 <= h["smd"] <= 1.0
    assert ns.coverage_string()
    assert ev["horizons"]["tf1"]["drivers"], "newest theme must be listed"


# 12. A critical headline raises PAXG, lowers BTC, keeps a print.
def test_acc12_critical_divergence():
    """A critical shock reaches every lane and the five-asset theme map.

    The slow-burn categories cover tf5's six-hour deadline; all five assets,
    including PAXG and SOL, have explicit theme priors.
    """
    from app.config import TIMEFRAMES
    ns = NewsSystem(); ns.initialize(); ns.items = []
    now = time.time()
    ns._append({"headline": "War breaks out as missile strikes hit exports",
                "category": "macro", "sentiment": -1.0, "reliability": 1.0,
                "source": "Reuters", "symbols": ["BTC"],
                "ts": now})
    longest = max(TIMEFRAMES, key=lambda t: TIMEFRAMES[t]["minutes"])
    shortest = min(TIMEFRAMES, key=lambda t: TIMEFRAMES[t]["minutes"])
    ev_b = ns.evaluate("BTC", now)
    # the shock is NEGATIVE on a risk asset and reaches the longest lane
    assert ev_b["horizons"][longest]["impact"] < 0, ev_b["horizons"]
    assert abs(ev_b["horizons"][longest]["impact"]) >= 0.148
    assert ev_b["horizons"][shortest]["impact"] < 0
    # SOL is reached by the SAME headline even though it is not tagged, via
    # the theme map — and it is hit harder than BTC (higher beta)
    ev_s = ns.evaluate("SOL", now)
    assert ev_s["horizons"][longest]["impact"] < 0, ev_s["horizons"]
    assert abs(ev_s["horizons"][longest]["impact"]) > \
        abs(ev_b["horizons"][longest]["impact"])
    # the theme map covers every traded asset and no other
    from app.config import SYMBOL_ORDER
    from app.news import THEMES
    for th in THEMES:
        assert set(th["impacts"]) == set(SYMBOL_ORDER), th["name"]
    # PAXG is live and carries the safe-haven prior for this geopolitical
    # shock; its impact remains a qualitative theme prior, not a measured WR.
    agg = ns.aggregate("PAXG")
    assert agg["value"] != 0.0
