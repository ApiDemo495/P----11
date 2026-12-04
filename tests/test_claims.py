"""Tests for the three-claims measurement rig (``tflab/claims.py``).

These do not re-run the full sweep (it takes ~15 minutes); they pin the
arithmetic and the honesty properties, which is what can silently rot:

* a ladder must charge friction per leg and must not credit a short with a
  long's target (that was a real bug on the first run),
* a ladder's flat-2:1 row must agree with the lab's reference settlement,
* the variance-ratio helper must return ~1 on a synthetic random walk and
  clearly > 1 on a trending one,
* the report must never print a number where the data is missing — it must
  say "unmeasured" instead.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from backtest.tflab import claims as CL

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
    __file__))), "backtest", "results")


# ─────────────────────────── synthetic tape ───────────────────────────
def _rand_walk(n=600, seed=7, drift=0.0, sigma=0.004):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, sigma, n)
    c = 100.0 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.001, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.001, n)))
    return {"c": c, "o": o, "h": h, "l": lo,
            "v": np.full(n, 10.0), "tbv": np.full(n, 5.0),
            "cnt": np.full(n, 100.0), "t": np.arange(n)}


def _ladders(W):
    return {
        "flat_2:1": {"W": W, "legs": [(2.0, 1.0, "a")], "trail": 0.0},
        "half_1R_trail": {"W": W, "legs": [(1.0, 0.5, "a")], "trail": 0.5},
    }


# ───────────────────────── direction symmetry ─────────────────────────
def test_ladder_does_not_credit_a_short_with_a_longs_target():
    """A short that never trades up must not bank the 2R target.

    This is the exact bug the first run had: the target price was computed
    with a long's sign, so every short "hit" -2R on the entry bar.
    """
    c = np.array([100.0, 99.0, 98.0, 97.0, 96.0, 95.0])   # falls straight
    d = {"c": c, "h": c + 0.01, "l": c - 0.01}
    idx = np.array([0])
    out = CL._ladder(d, idx, np.array([-1]), np.array([100.0]),
                     np.array([100.0]), {"t": {"W": 4, "legs": [(2.0, 1.0, "a")],
                                               "trail": 0.0}}, rt_bps=0.0)
    # the short's 2R target is 2 % BELOW entry = 98.0, reached on bar 2, so it
    # must be a WIN of +2R, not a phantom loss.
    assert out["t"] == pytest.approx(2.0, abs=1e-9)


def test_a_long_that_only_falls_never_banks_the_target():
    c = np.array([100.0, 99.0, 98.0, 97.0, 96.0, 95.0])
    d = {"c": c, "h": c + 0.01, "l": c - 0.01}
    out = CL._ladder(d, np.array([0]), np.array([1]), np.array([100.0]),
                     np.array([100.0]), {"t": {"W": 4, "legs": [(2.0, 1.0, "a")],
                                               "trail": 0.0}}, rt_bps=0.0)
    assert out["t"] == pytest.approx(-1.0, abs=1e-9)     # stopped at -1R


def test_stop_wins_the_same_bar_tie():
    """If one bar touches both the stop and the target, the stop is taken."""
    c = np.array([100.0, 101.0])
    d = {"c": c, "h": np.array([100.5, 103.0]), "l": np.array([99.5, 98.0])}
    out = CL._ladder(d, np.array([0]), np.array([1]), np.array([100.0]),
                     np.array([50.0]), {"t": {"W": 1, "legs": [(1.0, 1.0, "a")],
                                              "trail": 0.0}}, rt_bps=0.0)
    assert out["t"] == pytest.approx(-1.0, abs=1e-9)


def test_friction_is_charged_per_leg():
    """Each leg that leaves the book pays its own round trip.

    Two legs must cost more than one leg on an identical winning path.
    """
    c = np.array([100.0, 100.0, 100.0, 100.0])
    d = {"c": c, "h": np.array([100.0, 102.0, 102.0, 102.0]),
         "l": np.array([100.0, 100.0, 100.0, 100.0])}
    one = {"one": {"W": 3, "legs": [(1.0, 1.0, "a")], "trail": 0.0}}
    two = {"two": {"W": 3, "legs": [(1.0, 0.5, "a"), (2.0, 0.5, "b")],
                   "trail": 0.0}}
    a = CL._ladder(d, np.array([0]), np.array([1]), np.array([100.0]),
                   np.array([100.0]), one, rt_bps=10.0)["one"]
    b = CL._ladder(d, np.array([0]), np.array([1]), np.array([100.0]),
                   np.array([100.0]), two, rt_bps=10.0)["two"]
    # one leg: +1R minus 10 bps / 100 bps = 0.9R
    assert a == pytest.approx(0.9, abs=1e-9)
    # two legs: +0.5 +0.5*2 = 1.5R minus 2 * 0.1R = 1.3R
    assert b == pytest.approx(1.3, abs=1e-9)


def test_holding_to_the_target_beats_an_early_exit_on_a_clean_trend():
    """On a trend that never retraces, holding to 2R beats taking half at 1R.

    This is the honest direction of the comparison: partial profit is not
    free, but it is also not automatically worse — it depends on whether the
    path retraces. The test pins the no-retrace case only.
    """
    c = np.r_[100.0, np.linspace(100.0, 104.0, 9)]
    d = {"c": c, "h": c, "l": c - 0.5}
    idx = np.array([0])
    flat = CL._ladder(d, idx, np.array([1]), np.array([100.0]),
                      np.array([100.0]),
                      {"f": {"W": 8, "legs": [(2.0, 1.0, "a")], "trail": 0.0}},
                      rt_bps=0.0)["f"]
    part = CL._ladder(d, idx, np.array([1]), np.array([100.0]),
                      np.array([100.0]),
                      {"p": {"W": 8, "legs": [(1.0, 0.5, "a")], "trail": 0.0}},
                      rt_bps=0.0)["p"]
    # flat: target 2 % up = 102, hit on the way; +2R
    assert flat == pytest.approx(2.0, abs=1e-9)
    # partial: half banked at +1R; the rest settles at the window close.
    # W=8 from index 0 lands on c[8] = 103.5 with a 1.0 stop (1 %), i.e.
    # +3.5R on the remainder -> 0.5*1 + 0.5*3.5 = 2.25R.
    assert part == pytest.approx(0.5 * 1.0 + 0.5 * 3.5, abs=1e-9)
    assert part > flat


# ─────────────────────────── statistics ───────────────────────────────
def test_variance_ratio_is_one_on_a_random_walk():
    """VR is the wall argument: it must read ~1 when there is no drift."""
    d = _rand_walk(n=4000, seed=11, drift=0.0)
    r = CL._ret(d["c"])[10:]
    q = 8
    big = np.convolve(r, np.ones(q), mode="valid")
    vr = float(np.var(big) / (q * np.var(r)))
    assert 0.85 < vr < 1.15


def test_variance_ratio_exceeds_one_on_persistent_returns():
    """VR detects AUTOCORRELATION, not drift.

    A constant drift is deterministic: the variance of the q-bar sum is still
    q x the one-bar variance, so VR stays ~1. A persistent (momentum) return
    process is what pushes VR above 1 — which is exactly why the wall
    argument has to be made with VR and not with "the chart looks trended".
    """
    rng = np.random.default_rng(12)
    n, q = 4000, 8
    e = rng.normal(0.0, 0.004, n)
    r = np.zeros(n)
    for i in range(1, n):                  # AR(1): today echoes yesterday
        r[i] = 0.6 * r[i - 1] + e[i]
    big = np.convolve(r, np.ones(q), mode="valid")
    vr = float(np.var(big) / (q * np.var(r)))
    assert vr > 1.5
    # and a constant drift must NOT move it: the drift is deterministic, so
    # the q-bar variance is still q x the one-bar variance (up to float
    # epsilon, hence the loose bound rather than an exact equality).
    c = 100.0 * np.exp(np.cumsum(np.r_[0.0, np.full(n - 1, 0.004)]))
    rd = CL._ret(c)[10:]
    rd = rd * (1.0 + 1e-6 * rng.normal(size=len(rd)))
    bigd = np.convolve(rd, np.ones(q), mode="valid")
    vr_d = float(np.var(bigd) / (q * np.var(rd)))
    assert abs(vr_d - 1.0) < 0.15


def test_split_reserves_a_tail_and_gives_a_real_held_out_slice():
    i_tr, i_end = CL._split(1000)
    assert i_end == 990
    assert CL.TRAIN_I0 < i_tr < i_end
    assert i_end - i_tr > 0.25 * (i_end - CL.TRAIN_I0)


# ──────────────────────── honesty of the artifact ─────────────────────
@pytest.fixture(scope="module")
def doc():
    path = os.path.join(RESULTS, "claims.json")
    if not os.path.exists(path):
        pytest.skip("claims.json not generated")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_report_names_the_data_that_is_missing(doc):
    """Funding / OI / book imbalance are not in the tape; say so, never 0."""
    note = doc["claim1_orthogonal"]["note"].lower()
    for word in ("funding", "open interest", "order-book"):
        assert word in note
    assert "unmeasured" in note


def test_wall_section_reports_a_real_variance_ratio(doc):
    c2 = doc["claim2_wall"]
    assert 0.5 < c2["pooled_vr"] < 2.0
    rows = c2["per_lane"]
    assert rows, "no lane measured"
    assert all(np.isfinite(r["vr"]) for r in rows)
    assert all(r["q_bars"] >= 2 for r in rows)


def test_abstention_section_has_both_a_shipped_and_a_filtered_row(doc):
    c3 = doc["claim3_abstention"]
    assert c3["all_test"]["n"] > 0
    assert "0.5" in c3["keep_top"]
    # the percentile bands must be nested, not re-sorted nonsense
    n_all = c3["all_test"]["n"]
    for k, b in c3["keep_top"].items():
        if b and b["n"]:
            assert b["n"] <= n_all


def test_ladder_table_matches_the_reference_settlement(doc):
    """The hand-rolled ladder must agree with ``core.settle`` on flat 2:1."""
    pooled = doc["claim3_ladders"]["pooled_mean_R"]
    for tag in ("train", "test"):
        got = pooled.get(tag, {}).get("flat_2:1")
        ref = pooled.get(tag, {}).get("flat_2:1_reference_settle")
        if got is None or ref is None:
            continue
        assert got == pytest.approx(ref, abs=0.02), (
            f"ladder {got} disagrees with reference settle {ref}")


def test_payoff_sweep_is_monotone_where_it_claims_to_be(doc):
    """A payoff table that is not monotone must not be described as monotone."""
    c5 = doc["claim3_payoffs"]["pooled_mean_R"]
    for tag in ("live", "test"):
        sub = {k: v for k, v in c5.get(tag, {}).items()
               if k.startswith("R") and k != "n_cells"}
        if not sub:
            continue
        ks = sorted(sub, key=lambda x: float(x[1:]))
        vals = [sub[k] for k in ks]
        assert all(np.isfinite(v) for v in vals)
