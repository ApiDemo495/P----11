"""Part 4 — adaptive source-cell direction router (app/meta_label.py).

Receipt-critical properties:
  * flip ONLY when the ring has ≥ N_MIN raw outcomes and raw WR < WR_MAX
    (the receipt walk's qualifying cell is mandate:fade_prev|tf2 —
    train n=218 ≥ 100, wr 0.40 < 0.46);
  * small-n cells never flip (tape-coherence|tf1 n=84 and
    impulse-rescue|tf3 n=48 invert in test — N_MIN is the guard);
  * `raw_win` records the UNFLIPPED call's outcome so the ring keeps
    measuring call quality, not the router's own flips;
  * compute_asset flips only in OFF mode (abstention=false) and marks
    `meta_flip` for audit — n never changes (no abstention, ever).
"""

from __future__ import annotations

import os

import pytest

from app import meta_label
from app.meta_label import N_MIN, WR_MAX, SourceCellRouter, source_router


@pytest.fixture(autouse=True)
def _fresh_process_router(tmp_path, monkeypatch):
    """source_router() is a process-wide singleton. Rings observed by other
    test modules leaked into compute_asset's 'healthy baseline' and flipped
    cells here (a full-suite-only failure). Give every test a fresh router on
    a private file, and drop it again afterwards."""
    monkeypatch.setenv("P11_META_ROUTER_PATH", str(tmp_path / "meta_router.jsonl"))
    monkeypatch.setattr(meta_label, "_router", None)
    yield
    monkeypatch.setattr(meta_label, "_router", None)


def _seed(router: SourceCellRouter, source: str, tf: str,
          wins: int, losses: int) -> None:
    for _ in range(wins):
        router.observe(source, tf, True)
    for _ in range(losses):
        router.observe(source, tf, False)


def test_flip_thresholds():
    r = SourceCellRouter(path=os.devnull)
    # just under N_MIN → never flips, whatever the WR
    _seed(r, "srcA", "tf1", 0, N_MIN - 1)
    assert r.should_flip("srcA", "tf1") is False
    # at N_MIN with wr below WR_MAX → flips
    _seed(r, "srcB", "tf1", 20, N_MIN)          # wr = 20/120 = 0.167
    assert r.should_flip("srcB", "tf1") is True
    # at N_MIN but wr above WR_MAX → no flip
    _seed(r, "srcC", "tf1", N_MIN - 10, 10)     # wr ≈ 0.92
    assert r.should_flip("srcC", "tf1") is False
    # boundary: wr just under WR_MAX flips, just over does not
    _seed(r, "srcD", "tf1", 54, 46)             # wr = 0.54 > 0.46
    assert r.should_flip("srcD", "tf1") is False
    r.observe("srcD", "tf1", False)
    _seed(r, "srcE", "tf1", 45, 55)             # wr = 0.45 < 0.46
    assert r.should_flip("srcE", "tf1") is True
    # unknown cell
    assert r.should_flip("nope", "tf9") is False


def test_receipt_cell_qualifies_and_small_n_does_not():
    """The receipt walk's numbers, pinned as the rule's contract."""
    r = SourceCellRouter(path=os.devnull)
    # mandate:fade_prev|tf2 — train 87/218 = 0.40 (n ≥ N_MIN, wr < WR_MAX)
    _seed(r, "mandate:fade_prev", "tf2", 87, 131)
    assert r.should_flip("mandate:fade_prev", "tf2") is True
    # tape-coherence|tf1 — train 33/84 = 0.39 but n = 84 < N_MIN
    _seed(r, "tape-coherence", "tf1", 33, 51)
    assert r.should_flip("tape-coherence", "tf1") is False
    # impulse-rescue|tf3 — train 18/48 = 0.375, n = 48 < N_MIN
    _seed(r, "impulse-rescue", "tf3", 18, 30)
    assert r.should_flip("impulse-rescue", "tf3") is False


def test_raw_outcome_inversion_keeps_ring_stable():
    """A flipped trade that WINS must feed raw_win=False (the raw call
    lost) — the ring stays a call-quality meter."""
    r = SourceCellRouter(path=os.devnull)
    # raw call loses100× → flip; the flipped side then wins — recorded
    # as raw losses, so the cell keeps flipping (stable, no oscillation)
    for _ in range(N_MIN):
        r.observe("s", "tf1", False)            # raw outcomes
    assert r.should_flip("s", "tf1") is True
    # harness feeds: shipped win with meta_flip → raw = not win
    shipped_win, meta_flip = True, True
    raw = (not shipped_win) if meta_flip else bool(shipped_win)
    r.observe("s", "tf1", raw)
    n, wr = r.stats("s", "tf1")
    assert n == N_MIN + 1
    assert wr < WR_MAX                          # still a losing raw cell


def test_engine_router_flips_off_and_spares_on():
    """compute_asset: OFF cells get the mirrored side + meta_flip;
    ON cells are untouched; a healthy cell is untouched."""
    from tests.test_engine import _boot, make_engine, run

    eng, _f, _e = make_engine()
    run(_boot(eng))
    router = eng._src_router
    assert router is source_router()            # shared singleton

    # healthy baseline: no seeded rings → no flips
    out0 = eng.compute_asset("BTC", record=False)
    assert all(not r.get("meta_flip") for r in out0.values()
               if isinstance(r, dict))

    # find a real (source, tf) this fixture publishes, then poison it
    src = tf = None
    for _tf, r in out0.items():
        if isinstance(r, dict) and r.get("direction") in (1, -1) \
                and r.get("direction_source"):
            src, tf = str(r["direction_source"]), _tf
            break
    assert src, "fixture produced no sourced direction"
    # reset rings, seed a hard-losing cell at N_MIN raw losses
    router._rings.clear()
    for _ in range(N_MIN):
        router.observe(src, tf, False)

    # OFF (default settings) → the published side must flip
    eng.agents.settings["abstention_enabled"] = False
    out1 = eng.compute_asset("BTC", record=False)
    assert out1[tf]["direction"] == -out0[tf]["direction"]
    assert out1[tf]["meta_flip"] is True
    # direction_source untouched (the router keys on the raw source)
    assert out1[tf]["direction_source"] == out0[tf]["direction_source"]

    # ON → the same poisoned cell must NOT flip (receipts frozen)
    eng.agents.settings["abstention_enabled"] = True
    try:
        out2 = eng.compute_asset("BTC", record=False)
        assert not out2[tf].get("meta_flip")
        assert out2[tf]["direction"] == out0[tf]["direction"]
    finally:
        eng.agents.settings["abstention_enabled"] = False
        router._rings.clear()


def test_observe_passthrough_and_save_roundtrip(tmp_path):
    from tests.test_engine import _boot, make_engine, run
    eng, _f, _e = make_engine()
    run(_boot(eng))
    p = str(tmp_path / "meta_router.json")
    eng._src_router.path = p
    eng.observe_source_outcome("cellSrc", "tf2", True)
    eng.observe_source_outcome("cellSrc", "tf2", False)
    n, wr = eng._src_router.stats("cellSrc", "tf2")
    # Part-3: stats() is recency-decayed (DECAY_TAU), so a 1/0 pair sits
    # a hair under the raw 0.5 — the count and the bounded deviation are
    # the contract.
    assert n == 2
    assert 0.49 <= wr <= 0.5
    assert eng._src_router.save() is True
    assert os.path.exists(p)
    # reload into a fresh router
    r2 = SourceCellRouter(path=p)
    r2.load()
    n2, _ = r2.stats("cellSrc", "tf2")
    assert n2 == 2
    eng._src_router._rings.clear()


def test_constants_match_receipt():
    assert N_MIN == 100
    assert WR_MAX == 0.46


def test_tf_dimension_ring_is_feed_scoped(tmp_path) -> None:
    """The tf-dimension flips only where a harness feeds it.

    Tier's walk trains an honest tf2 cell; the wr chain walk inverts
    on tf4 under the same constants, so wr never feeds tf-rings and
    `should_flip_tf` is inert there (receipt: wr chain gate 237/390).
    """
    r = SourceCellRouter(str(tmp_path / "cell_router.json"))
    r.load()
    r.observe_tf("tf2", False)          # one loss, n=1 < 100
    assert not r.should_flip_tf("tf2")
    for _ in range(99):
        r.observe_tf("tf2", False)       # n=100, wr=0.0 < 0.46
    assert r.should_flip_tf("tf2")
    r.observe_tf("tf4", True)
    assert not r.should_flip_tf("tf4")
    # wr-scope: no tf ring at all -> never flips tf4 there
    r2 = SourceCellRouter(str(tmp_path / "cell_router2.json"))
    r2.load()
    assert not r2.should_flip_tf("tf4")
