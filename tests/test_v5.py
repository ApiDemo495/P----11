"""v5 dual-book engine tests (IS-only — no OOS config is ever run here).

The critical invariant: with every v5 mechanism OFF, ``run_v5`` must
reproduce ``profit_book.run_book`` bit-for-bit on the IS split (v4
parity) — that anchors all v5 comparisons to the audited benchmark.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from backtest import profit_book as pb
from backtest.v5_book import (
    _load_daily_hl,
    _month_end_flags,
    build_universe_v5,
    precompute_physics,
    run_v5,
    _signals,
)
from backtest.v5_research import V4_PARITY, grid_configs

V4_PARITY_IS = {           # profit_book run 10, IS window (locked pins)
    "total_x": 3.4461,
    "hit": 43.2,
    "win_rate": 42.1,
    "payoff": 2.699,
    "trades": 210,
    "maxdd": -0.5928,
}


@pytest.fixture(scope="module")
def universe():
    return build_universe_v5()


@pytest.fixture(scope="module")
def phys(universe):
    names, grid, close, _h, _l, listed = universe
    return precompute_physics(names, grid, close, listed)


@pytest.fixture(scope="module")
def sig(universe):
    names, grid, close, high, low, listed = universe
    return _signals(names, grid, close, high, low, listed)


def _cut(grid):
    me = pb.month_ends(grid)
    return int(me[np.searchsorted(me, int(len(grid) * pb.TRAIN_FRAC))])


def test_universe_hl(universe):
    names, grid, close, high, low, listed = universe
    assert names == pb.build_universe()[0]
    assert np.allclose(grid, pb.build_universe()[1])
    assert np.allclose(close, pb.build_universe()[2], equal_nan=True)
    # high >= close >= low wherever both exist
    m = np.isfinite(high) & np.isfinite(close)
    assert np.all(high[m] >= close[m] - 1e-9)
    m2 = np.isfinite(low) & np.isfinite(close)
    assert np.all(low[m2] <= close[m2] + 1e-9)
    # h/l forward-filled inside the listed span only
    for i in range(len(names)):
        idx = np.where(listed[i])[0]
        if not len(idx):
            continue
        seg_h = high[i, idx]
        assert np.isfinite(seg_h).all(), names[i]


def test_load_daily_hl_matches_cache(universe):
    names, grid, *_ = universe
    d, h, l = _load_daily_hl(names[0])
    assert len(d) == len(h) == len(l)
    assert np.all(h >= l)


def test_month_end_flags_match_profit_book(universe):
    _n, grid, *_ = universe
    flags = _month_end_flags(grid)
    assert set(np.where(flags)[0].tolist()) == set(
        int(x) for x in pb.month_ends(grid))


def test_physics_cache_roundtrip(universe, phys):
    names, grid, close, _h, _l, listed = universe
    again = precompute_physics(names, grid, close, listed)
    assert np.array_equal(again["reg"], phys["reg"])
    assert np.array_equal(again["m_reg"], phys["m_reg"])
    # regime codes: -1 thin, 0 reverting, 1 trending, 2 dead-zone
    assert set(np.unique(phys["reg"]).tolist()) <= {-1, 0, 1, 2}
    # causal warmup: nothing before PHYSICS_WARM
    assert (phys["m_reg"][:261] == -1).all()


def test_grid_is_512_and_v4_parity_in_grid():
    cfgs = list(grid_configs())
    assert len(cfgs) == 512
    assert V4_PARITY in cfgs
    # router_mode vocabulary is exactly the four declared levels
    assert {c["router_mode"] for c in cfgs} == {"off", "cash", "full",
                                                "overlay"}


def test_v4_parity_is_exact(universe, phys, sig):
    """Mechanisms OFF == profit_book on IS, bit-for-bit (nav + stats)."""
    names, grid, close, high, low, listed = universe
    cut = _cut(grid)
    pb.rebal_set = set(int(x) for x in pb.month_ends(grid))
    ref = pb.run_book(names, grid, close, listed, "combo",
                      sma_w=50, xs_lb=90, topk=3, vol_target=0.4,
                      start_idx=0, end_idx=cut)
    got = run_v5(names, grid, close, high, low, listed, sig, phys,
                 dict(V4_PARITY), 0, cut)
    assert got["total_x"] == V4_PARITY_IS["total_x"] == ref["total_x"]
    assert got["hits"]["period_hit_pct"] == V4_PARITY_IS["hit"]
    assert got["trade_stats"]["win_rate"] == V4_PARITY_IS["win_rate"]
    assert got["trade_stats"]["payoff"] == V4_PARITY_IS["payoff"]
    assert got["trades"] == V4_PARITY_IS["trades"]
    assert got["maxdd"] == V4_PARITY_IS["maxdd"]
    assert np.allclose(np.asarray(got["_nav"]), np.asarray(ref["_nav"]),
                       rtol=0, atol=0)


def test_run_v5_smoke_and_anti_cheat(universe, phys, sig):
    names, grid, close, high, low, listed = universe
    cut = _cut(grid)
    cfg = dict(V4_PARITY, router_mode="cash")
    r = run_v5(names, grid, close, high, low, listed, sig, phys, cfg,
               0, cut)
    st = r["trade_stats"]
    assert st["n"] >= 60
    assert (st["payoff"] or 0) >= 1.0          # no TP/SL WR inflation
    assert r["maxdd"] >= -0.60
    assert 0 < r["months_active_pct"] <= 100
    assert len(r["_roundtrips"]) == st["n"]
    # no lookahead: result carries only window-bounded arrays
    assert len(r["_nav"]) == cut
    # metrics JSON-serialisable without private keys
    slim = {k: v for k, v in r.items() if not k.startswith("_")}
    json.dumps(slim)


def test_research_refuses_relock_after_oos(tmp_path, monkeypatch):
    from backtest import v5_research as vr
    monkeypatch.setattr(vr, "BOOK_PATH", str(tmp_path / "v5_book.json"))
    monkeypatch.setattr(vr, "LOCK_PATH", str(tmp_path / "v5_locked.json"))
    monkeypatch.setattr(vr, "IS_BOARD", str(tmp_path / "board.json"))
    (tmp_path / "v5_book.json").write_text("{}")
    assert vr.cmd_is() == 2                      # OOS seen -> lock frozen
    os.remove(tmp_path / "v5_book.json")
    assert not os.path.exists(tmp_path / "v5_locked.json")
    # --oos without a lock must refuse too
    assert vr.cmd_oos() == 2


def test_v4_parity_constant_matches_profit_book():
    assert V4_PARITY == {"gate": "none", "consensus": False, "mtf": False,
                         "router_mode": "off", "weighting": "topk",
                         "vt": 0.4, "k": 1}


def test_api_v5_serves_walk_artifact():
    """Dashboard contract: side-by-side rows + verdict, verbatim."""
    from fastapi.testclient import TestClient

    from app.main import app
    c = TestClient(app)
    j = c.get("/api/v5").json()
    assert j["ok"] is True
    assert j["promoted"] is False and j["winner"] == "v4"
    tags = [r["tag"] for r in j["rows"]]
    assert tags == ["v5-1", "v5-2", "v5-3", "v4", "v3", "ew"]
    by = {r["tag"]: r for r in j["rows"]}
    # mandated side-by-side columns exist on every row
    for r in j["rows"]:
        assert "win_rate" in r["trade_stats"]
        assert "period_hit_pct" in r["hits"]
        assert r["total_x"] is not None and r["cagr"] is not None
    # the clone invariant: v5-2 (mechanisms off) == v4 to the digit
    assert by["v5-2"]["total_x"] == by["v4"]["total_x"] == 1.8552
    assert by["v5-2"]["hits"]["period_hit_pct"] \
        == by["v4"]["hits"]["period_hit_pct"] == 46.2
    assert by["v5-2"]["trade_stats"]["win_rate"] \
        == by["v4"]["trade_stats"]["win_rate"]
    # pre-declared gates recorded, all honestly evaluated
    assert j["checks"]["oos_x"] is False and j["checks"]["material"] is True
    assert len(j["disclosures"]) >= 4
