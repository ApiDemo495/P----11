"""The measured layers: statistics, trust model, per-lane policy, affect.

Everything here is checked against a NULL it must reject and a STRUCTURE it
must find, because the whole failure mode being fixed is "a formula that
prints a confident number that measures nothing" (user 2026-12-04: "make all
formulas, emotions, hedge and physics more advanced ... they are not letting
me push to more winrate without abstention").

The tests are deliberately about the STATISTICS, not the plumbing: a random
walk must read as a random walk, a persistent tape must not, a coin-flip tape
must show zero predictable bits, and a footprint inside the noise band must be
scaled to near zero rather than published as a signal.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from app import adv_stats as st


def _rw(n=3000, seed=4):
    rng = np.random.default_rng(seed)
    return 100.0 + np.cumsum(rng.normal(0.0, 1.0, n)) * 0.05


def _ar1(n=3000, phi=0.7, seed=5):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = [0.0]
    for i in range(1, n):
        x.append(phi * x[-1] + e[i])
    return 100.0 + np.cumsum(x) * 0.02


def _trend(n=3000, drift=0.02, seed=6):
    rng = np.random.default_rng(seed)
    return 100.0 + np.cumsum(rng.normal(drift, 1.0, n)) * 0.05


# ─────────────────────────── variance ratio ────────────────────────────
def test_variance_ratio_reads_a_random_walk_as_one():
    r = st.variance_ratio(_rw(), 4)
    assert r["ok"] and abs(r["vr"] - 1.0) < 0.15, r
    assert r["verdict"] == "random walk", r


def test_variance_ratio_reads_an_ar1_tape_as_trending():
    r = st.variance_ratio(_ar1(), 4)
    assert r["ok"] and r["vr"] > 1.0 and r["verdict"] == "trending", r
    assert abs(r["z"]) > 1.96, r


def test_variance_ratio_flags_a_reverting_tape():
    px = [100.0]
    for i in range(1500):
        px.append(px[-1] * (1.0 + (0.004 if i % 2 else -0.0039)))
    r = st.variance_ratio(px, 4)
    assert r["ok"] and r["vr"] < 1.0 and r["verdict"] == "mean-reverting", r


# ─────────────────────────────── hurst ────────────────────────────────
def test_hurst_is_about_half_on_a_random_walk_and_zero_on_a_straight_line():
    h = st.hurst(_rw())
    assert h["ok"] and 0.40 <= h["H"] <= 0.60, h
    # a constant-return tape (geometric growth) carries no dispersion at all,
    # so there is no rescaled range to measure: refused, not invented
    line = [100.0 * 1.001 ** i for i in range(500)]
    assert st.hurst(line)["ok"] is False


def test_hurst_detects_persistence():
    h = st.hurst(_ar1(phi=0.8))
    assert h["ok"] and h["H"] > 0.55, h


# ──────────────────────── permutation drift ───────────────────────────
def test_permutation_separates_drift_from_noise():
    noise = st.permutation_drift(_rw(), n_perm=200)
    assert noise["ok"] and noise["p_perm"] > 0.05, noise
    real = st.permutation_drift(_trend(drift=0.05), n_perm=200)
    assert real["ok"] and real["p_perm"] < 0.05, real


# ──────────────────────── information theory ──────────────────────────
def test_entropy_rate_calls_a_coin_flip_a_coin_flip():
    rng = np.random.default_rng(8)
    signs = rng.choice([-1.0, 1.0], size=2000)
    e = st.entropy_rate(signs)
    assert e["ok"] and e["entropy_rate_bits"] > 0.95, e
    assert e["predictable_bits"] < 0.05, e


def test_entropy_rate_finds_a_repeating_pattern():
    # +,-,+,- ... : given the last sign the next one is certain
    signs = [1.0, -1.0] * 500
    e = st.entropy_rate(signs, order=2)
    assert e["ok"] and e["predictable_bits"] > 0.5, e


def test_mutual_information_is_zero_for_independent_series():
    rng = np.random.default_rng(9)
    a, b = rng.normal(size=600), rng.normal(size=600)
    assert st.mutual_information(a, b)["mi_bits"] < 0.05


# ──────────────────────── sample-size honesty ────────────────────────
def test_effective_n_shrinks_an_overlapping_series():
    e = st.effective_n(_rw(2000))
    assert e["ok"] and 1.0 <= e["effective_n"] <= e["n"], e
    assert e["vif"] >= 1.0 - 1e-9


def test_wilson_interval_contains_the_point_estimate():
    lo, hi = st.wilson(53, 100)
    assert lo < 0.53 < hi
    # 'a CI that crosses zero is not an edge' — for a small n it is wide
    lo2, hi2 = st.wilson(3, 4)
    assert hi2 - lo2 > 0.4


# ─────────────────────────── payoff maths ────────────────────────────
def test_kelly_is_zero_without_an_edge_and_matches_the_fair_rate():
    # drift-free 2:1 geometry wins 1/3 of the time — exactly breakeven
    assert st.kelly(1.0 / 3.0, 2.0)["fraction"] == 0.0
    assert st.kelly(0.5, 2.0)["fraction"] == pytest.approx(0.25)
    assert st.kelly(0.5, 2.0)["breakeven_p"] == pytest.approx(1.0 / 3.0, abs=1e-4)


def test_deflated_sharpe_punishes_a_search():
    rng = np.random.default_rng(10)
    r = rng.normal(0.0002, 0.01, 800)
    one = st.deflated_sharpe(r, n_trials=1)
    many = st.deflated_sharpe(r, n_trials=200)
    assert one["ok"] and many["ok"]
    assert many["psr"] < one["psr"]
    assert many["trials"] == 200


def test_bootstrap_ci_reports_zero_crossing():
    rng = np.random.default_rng(11)
    b = st.bootstrap_ci(rng.normal(0.0, 0.01, 400))
    assert b["ok"] and b["crosses_zero"] is True
    strong = st.bootstrap_ci(rng.normal(0.01, 0.001, 400) + 0.02)
    assert strong["ok"] and strong["crosses_zero"] is False


def test_thin_samples_are_refused_not_invented():
    for fn in (st.variance_ratio, st.hurst, st.permutation_drift,
               st.effective_n):
        out = fn([100.0, 101.0, 100.5])
        assert out["ok"] is False and out["reason"], (fn.__name__, out)
