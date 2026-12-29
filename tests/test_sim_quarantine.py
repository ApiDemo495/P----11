"""SIM QUARANTINE (2026-12 mandate): synthetic-tape (done-sim) warmup
grades are stored and labelled but NEVER counted in live metrics —
live ledger_n, live settled, live history W/L, live learner fan-out
(nn_updates / mutated), live forward P(up) rows, live accuracy rings.

The self-consistent history math lives here too: win + loss + skip +
ungraded == rows, always (the old header mixed cumulative counters with
per-row counts — "144W/126L/0skip · 182 settles" where 144+126 ≠ 182).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _boot_frozen_engine(monkeypatch, tmp_path):
    """Boot exactly like tests.test_engine.live_engine — plus two fixes
    that make the warmup assertions REAL instead of trivial:

    * a FRESH PRED_LOCKS_PATH: the session-shared lock file carries locks
      manufactured by earlier tests, and the engine boot settles them
      (55 inherited-lock settles wrote facc/calib rings + ledger wins
      into this test's engine — the conftest comment warns about exactly
      this leak);
    * a fresh ledger FILE (SettlementLedger's pytest default is per-PID,
      so two engines in one session share record ids and the second
      engine's replay rows all land ``_duplicate`` → graded == 0);
    * minute-aligned tape times: make_engine() anchors the tape with
      SECOND precision (``int(time.time())``), so no bar ever lands on
      warm_history's epoch grid and the window scan finds 0 windows —
      every fan-out assertion was passing trivially (graded == 0).
    """
    import asyncio
    import time as _time

    import app.ledger as _led
    from tests.test_engine import _boot, make_engine, run
    _orig_sl = _led.SettlementLedger
    monkeypatch.setattr(
        _led, "SettlementLedger",
        lambda path=None: _orig_sl(path or str(tmp_path / "ledger.json")))
    monkeypatch.setenv("PRED_LOCKS_PATH", str(tmp_path / "locks.json"))
    eng, f, e = make_engine()
    real = _time.time
    frozen = real()
    _time.time = lambda: frozen

    async def _frozen_boot():
        try:
            await _boot(eng)
        finally:
            _time.time = real
        for t in list(eng._tasks):
            t.cancel()
        await asyncio.gather(*eng._tasks, return_exceptions=True)
        eng._tasks.clear()

    run(_frozen_boot())
    for st in eng.feed.states.values():
        st.times[:] = [int(t // 60) * 60 for t in st.times]
    return eng, f, e


# ── ledger: reconciled totals + family split ──────────────────────────
def _row(result, ts, *, rid=None, tf="tf1"):
    r = {"result": result, "ts": ts, "side": 1, "entry": 100.0}
    if rid:
        r["record_id"] = rid
    return r


def test_reconciled_totals_are_self_consistent_and_split_families(tmp_path):
    from app.ledger import SettlementLedger

    led = SettlementLedger(path=str(tmp_path / "l.json"))
    # live rows (no warm-v2 prefix), a warm REAL-family row, sim rows and
    # an in-memory "ungraded" row (the hidden fourth bucket)
    led.rows = {
        "BTC|tf1": [
            _row("win", 1.0),
            _row("loss", 2.0),
            _row("skip", 3.0),
            _row("ungraded", 3.5),
            _row("win", 4.0, rid="warm-v2:binance:BTC:tf1:5"),
            _row("win", 5.0, rid="warm-v2:sim:BTC:tf1:5"),
            _row("loss", 6.0, rid="warm-v2:sim:BTC:tf1:6"),
        ],
    }
    led.settle_calls = 7
    rt = led.reconciled_totals()
    # ONE pass over the SAME rows: the live buckets sum to the live rows
    assert (rt["win"] + rt["loss"] + rt["skip"] + rt["ungraded"]
            == rt["rows"] == 5)
    # live block: plain win + warm-binance win + 1L + 1skip + 1ungraded
    assert rt["win"] == 2 and rt["loss"] == 1
    assert rt["skip"] == 1 and rt["ungraded"] == 1
    # sim block quarantined and labelled
    assert rt["sim_rows"] == 2
    assert rt["sim"] == {"win": 1, "loss": 1, "skip": 0, "ungraded": 0}
    # the lifetime counter is labelled separately — never mixed into W/L
    assert rt["settled_lifetime"] == 7 == rt["rows"] + rt["sim_rows"]


def test_sim_rows_never_move_live_stats_or_pooled(tmp_path):
    from app.ledger import SettlementLedger

    led = SettlementLedger(path=str(tmp_path / "l.json"))
    led.rows = {
        "BTC|tf1": [
            _row("win", 1.0),
            _row("loss", 2.0),
            _row("win", 3.0, rid="warm-v2:sim:BTC:tf1:3"),
            _row("win", 4.0, rid="warm-v2:sim:BTC:tf1:4"),
            _row("win", 5.0, rid="warm-v2:sim:BTC:tf1:5"),
        ],
    }
    st = led.stats("BTC", "tf1")
    # published W/L counts live rows ONLY (1W/1L), sim visible separately
    assert st["n"] == 2 and st["wins"] == 1 and st["losses"] == 1
    assert st["rate"] == 0.5
    assert st["sim_rows"] == 3 and st["sim_graded"] == 3
    pool = led.pooled("tf1")
    assert pool["n"] == 2 and pool["wins"] == 1
    assert pool["sim_rows"] == 3


def test_api_payload_totals_use_the_reconciled_pass(tmp_path):
    import json

    from app.ledger import SettlementLedger

    rows = {
        "BTC|tf2": [
            _row("win", 1.0),
            _row("loss", 2.0),
            _row("win", 3.0, rid="warm-v2:sim:BTC:tf2:3"),
        ],
    }
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"rows": rows, "outcomes": []}),
                    encoding="utf-8")
    led = SettlementLedger(path=str(path))
    p = led.api_payload(["BTC"], ["tf2"])
    t = p["totals"]
    # self-consistent: buckets sum to rows
    assert t["win"] + t["loss"] + t["skip"] + t.get("ungraded", 0) == t["rows"]
    # sim quarantined out of the live numbers, named in its own block
    assert t["win"] == 1 and t["loss"] == 1
    assert t["sim_rows"] == 1
    assert t["sim"]["win"] == 1
    # lifetime counter labelled separately (recounted from rows on load)
    assert t["settled_lifetime"] == t["rows"] + t["sim_rows"]


# ── warmup: sim grades feed NO live learner/forward/ring ──────────────
def test_sim_warmup_grades_are_quarantined_from_live_metrics(
        monkeypatch, tmp_path):
    from types import SimpleNamespace

    import app.brain as B
    import app.learning as L
    from app.warmup import warm_history

    monkeypatch.setenv("P11_LEARNER_FANOUT", "1")
    # hermetic fan-out dedup: the persistent id list must not decide the
    # counts here (a previous run's ids would silently skip the fan-out)
    import app.warmup as WU
    monkeypatch.setattr(WU, "_load_fanned_ids", lambda _p: [])
    monkeypatch.setattr(WU, "_save_fanned_ids", lambda _p, _ids: True)
    nn_calls: list[dict] = []
    mut_calls: list[dict] = []
    monkeypatch.setattr(
        L, "live_nn",
        lambda: SimpleNamespace(
            on_settle=lambda **kw: nn_calls.append(kw) or {"ok": True}))
    monkeypatch.setattr(
        B, "mutate_on_settle",
        lambda **kw: mut_calls.append(kw) or {"ok": True})

    eng, _f, _e = _boot_frozen_engine(monkeypatch, tmp_path)
    fwd_before = {k: dict(v) for k, v in eng.forward.rows.items()}
    rt0 = eng.ledger.reconciled_totals()
    sim_graded0 = rt0["sim"]["win"] + rt0["sim"]["loss"]
    # snapshot the guarded live-accuracy rings BEFORE the replay: the
    # ENGINE's own boot (_warmup_baselines / compute_asset settle path)
    # legitimately seeds some of these rings, and boot behavior is
    # read-only/protected — the quarantine contract is that the SIM
    # REPLAY adds NO live-ring values.
    _guard = ("facc", "eacc", "pacc", "calib_", "adv_")
    rings_pre = {k: len(v) for k, v in
                 (getattr(eng.hist, "_rings", {}) or {}).items()
                 if any(tag in str(k) for tag in _guard)}
    info = warm_history(eng, hours=24)
    graded = int(info.get("graded") or 0)
    assert graded > 0, (
        "the aligned harness tape must produce REAL graded windows — "
        "graded == 0 makes every quarantine assertion vacuous")
    ff = info.get("learner_fanout") or {}
    # SIM QUARANTINE: even with the fan-out opted IN, synthetic grades
    # teach nothing live
    assert ff.get("nn_updates", 0) == 0 and not nn_calls
    assert ff.get("mutated", 0) == 0 and not mut_calls
    # forward P(up) rows: the sim replay adds NOTHING (delta check — the
    # shared data/forward.json may carry rows from earlier tests)
    assert {k: dict(v) for k, v in eng.forward.rows.items()} == fwd_before
    # ledger: every sim grade is stored, labelled and OUT of live totals
    # (delta checks — the shared per-PID test ledger carries rows from
    # earlier tests in the same process)
    rt = eng.ledger.reconciled_totals()
    sim_graded = rt["sim"]["win"] + rt["sim"]["loss"]
    assert sim_graded - sim_graded0 == graded
    assert rt["win"] == rt0["win"] and rt["loss"] == rt0["loss"]
    assert info.get("quarantined", 0) == graded   # visible, never hidden
    # the SIM replay added NO value to any live accuracy ring (delta —
    # the engine boot legitimately seeds some rings itself; engine
    # behavior is read-only here, the contract is about the REPLAY)
    rings_post = {k: len(v) for k, v in
                  (getattr(eng.hist, "_rings", {}) or {}).items()
                  if any(tag in str(k) for tag in _guard)}
    grew = {k: n - rings_pre.get(k, 0) for k, n in rings_post.items()
            if n > rings_pre.get(k, 0)}
    assert not grew, f"sim replay leaked grades into live rings: {grew}"


def test_real_family_grades_still_feed_live_learners(monkeypatch, tmp_path):
    """The genesis contract preserved: warm-seeded REAL-family windows
    still fan out to the online NN + brain mutator (test fix root-caused
    to the quarantine contract — the old harness used a sim tape)."""
    from types import SimpleNamespace

    import app.brain as B
    import app.learning as L
    from app.warmup import warm_history

    monkeypatch.setenv("P11_LEARNER_FANOUT", "1")
    import app.warmup as WU
    monkeypatch.setattr(WU, "_load_fanned_ids", lambda _p: [])
    monkeypatch.setattr(WU, "_save_fanned_ids", lambda _p, _ids: True)
    nn_calls: list[dict] = []
    mut_calls: list[dict] = []
    monkeypatch.setattr(
        L, "live_nn",
        lambda: SimpleNamespace(
            on_settle=lambda **kw: nn_calls.append(kw) or {"ok": True}))
    monkeypatch.setattr(
        B, "mutate_on_settle",
        lambda **kw: mut_calls.append(kw) or {"ok": True})

    eng, _f, _e = _boot_frozen_engine(monkeypatch, tmp_path)
    # relabel the harness tape as REAL exchange bars (binance family)
    for st in eng.feed.states.values():
        st.sources[:] = ["binance-rest"] * len(st.sources)
    eng.feed.mode = "binance"
    rt0 = eng.ledger.reconciled_totals()
    info = warm_history(eng, hours=24)
    graded = int(info.get("graded") or 0)
    assert graded > 0, (
        "the aligned harness tape must produce REAL graded windows — "
        "graded == 0 makes the fan-out assertions vacuous")
    ff = info.get("learner_fanout") or {}
    expect = min(graded, 200)
    assert ff.get("nn_updates") == expect
    assert ff.get("mutated") == expect
    assert len(nn_calls) == expect and len(mut_calls) == expect
    assert all("won" in c and "p_hat" in c for c in nn_calls)
    # and the rows landed in the LIVE block of the ledger (delta — the
    # shared per-PID test ledger carries earlier tests' rows)
    rt = eng.ledger.reconciled_totals()
    assert (rt["win"] + rt["loss"]) - (rt0["win"] + rt0["loss"]) == graded
    assert rt["sim_rows"] == rt0["sim_rows"]


# ── system_status rows: honest math, honest labels ────────────────────
def test_history_row_uses_reconciled_math_and_true_horizons():
    src = (ROOT / "app" / "main.py").read_text()
    assert "reconciled_totals()" in src, (
        "the history row must print ONE self-consistent pass, never the "
        "drifting cumulative counters")
    assert "tf1 ≤22" not in src and "22 m" not in src, (
        "stale horizon literal — tf1 is 40m (40/60/130/247/360m)")
    assert "tf1 = 40 m" in src
    assert "SIM grades QUARANTINED" in src


def test_tape_row_never_claims_live_on_non_live_data():
    # Block-1 contract held: ok only for LIVE or CACHED_ARCHIVE with real
    # bars — a sim row can never print "sim · … · live"
    src = (ROOT / "app" / "main.py").read_text()
    assert 'mode == "CACHED_ARCHIVE" and bars >= 30' in src
    assert '"sim · "' not in src and 'sim · live' not in src


def test_ledger_n_is_live_only_with_a_visible_sim_split():
    src = (ROOT / "app" / "main.py").read_text()
    assert '"ledger_n_sim"' in src and "ledger_is_sim(" in src
