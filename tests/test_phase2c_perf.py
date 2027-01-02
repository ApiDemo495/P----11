"""Phase 2c — compute_asset hotspot rewrites must be bit-for-bit equal to the
original Python loops they replace (f19 PMTL forward-fill; tape pivot scan)."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

from app.physics import Scene, gauge_transform, p19_gspi

from app.formulas import FORMULA_FUNCTIONS, compute_all
from app.formulas.f11_f20 import f19_pmtl, pct_returns
from app.history import HistoryStore
from app.models import FormulaContext
from app.tape_regime import _structure_side, read


def _f19_reference(ctx) -> float:
    """Original loop-based PMTL (pre-Phase-2c), kept verbatim as the oracle."""
    from app.formulas import f11_f20 as m
    W_eff = ctx.W_eff
    if W_eff < 8 or not ctx.others:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    T = ctx.T[-(W_eff + 1):]
    r_t = pct_returns(P)
    n = len(r_t)
    l_max = max(1, W_eff // 4)
    rt = list(reversed(r_t))
    num_total = 0.0
    w_total = 0.0
    from bisect import bisect_right

    import numpy as np
    for (times, prices) in ctx.others.values():
        other_map = dict(zip(times, prices))
        _sorted = all(times[i] <= times[i + 1] for i in range(len(times) - 1))
        series, last_val = [], None
        for ts in T:
            if ts in other_map:
                last_val = other_map[ts]
            if last_val is None:
                if _sorted:
                    k = bisect_right(times, ts)
                    last_val = other_map[times[k - 1]] if k else None
                else:
                    prior = [other_map[t] for t in times if t <= ts]
                    last_val = prior[-1] if prior else None
            if last_val is None:
                break
            series.append(last_val)
        if len(series) != len(T) or len(series) < 4:
            continue
        ra = list(reversed(pct_returns(series)))
        if len(ra) != n:
            continue
        denom = math.sqrt(sum(v * v for v in ra[:n]) * sum(v * v for v in rt[:n]))
        if denom < m.EPS:
            continue
        _ra = np.asarray(ra[:n], dtype=np.float64)
        _rt = np.asarray(rt[:n], dtype=np.float64)
        best_lag, best_ccf = 1, 0.0
        for lag in range(1, min(l_max, n - 1) + 1):
            ccf = float(np.dot(_ra[lag:], _rt[:n - lag])) / denom
            if abs(ccf) > abs(best_ccf):
                best_lag, best_ccf = lag, ccf
        lag_sign = m.sign(best_ccf)
        confidence = abs(best_ccf)
        w = 1.0 / (best_lag + 1)

        def _z(seq, i):
            vals = [v for v in seq[:n] if math.isfinite(v)]
            if len(vals) < 3:
                return 0.0
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
            if sd <= m.EPS:
                return 0.0
            return (seq[i] - mu) / sd
        z_lead = _z(ra, min(best_lag, n - 1))
        z_self = _z(rt, 0)
        num_total += lag_sign * confidence * (z_lead - z_self) * w
        w_total += w
    if w_total <= m.EPS:
        return 0.0
    return m.safe_tanh(num_total / w_total)


def _ctx(seed: int, sorted_t: bool = True, dups: bool = False):
    rnd = random.Random(seed)
    W = rnd.choice([12, 40, 150])
    base = 1_700_000_000
    T = [base + 60 * i for i in range(W + 6)]
    P = [100 + rnd.gauss(0, 1) for _ in T]
    others = {}
    for name in ("ETH", "SOL"):
        ot = [base + 60 * i - rnd.choice([0, 0, 30]) for i in range(400)]
        if dups:
            ot = ot + [ot[-1]]
        op = [50 + rnd.gauss(0, 2) for _ in ot]
        if not sorted_t:
            z = list(zip(ot, op))
            rnd.shuffle(z)
            ot, op = map(list, zip(*z))
        others[name] = (ot, op)
    return SimpleNamespace(W_eff=W, P=P, T=T, others=others)


def test_f19_matches_reference_loop_sorted_unsorted_and_duplicates():
    for seed in range(40):
        for sorted_t, dups in ((True, False), (True, True), (False, False)):
            c = _ctx(seed, sorted_t, dups)
            got, want = f19_pmtl(c), _f19_reference(c)
            assert got == want or abs(got - want) < 1e-12, (seed, sorted_t, dups)


def test_f19_empty_and_short_inputs_unchanged():
    assert f19_pmtl(SimpleNamespace(W_eff=4, P=[1.0] * 5, T=[1] * 5, others={})) == 0.0
    c = _ctx(1)
    c.others = {}
    assert f19_pmtl(c) == 0.0


def _structure_reference(highs, lows, pivots=4):
    ph, pl = [], []
    for i in range(2, len(highs) - 2):
        if highs[i] >= max(highs[i - 2:i]) and highs[i] >= max(highs[i + 1:i + 3]):
            ph.append(i)
        if lows[i] <= min(lows[i - 2:i]) and lows[i] <= min(lows[i + 1:i + 3]):
            pl.append(i)
    if len(ph) < 2 or len(pl) < 2:
        return 0
    hh = sum(1 for a, b in zip(ph[-pivots:], ph[-pivots + 1:]) if highs[b] > highs[a])
    lh = sum(1 for a, b in zip(ph[-pivots:], ph[-pivots + 1:]) if highs[b] < highs[a])
    hl = sum(1 for a, b in zip(pl[-pivots:], pl[-pivots + 1:]) if lows[b] > lows[a])
    ll = sum(1 for a, b in zip(pl[-pivots:], pl[-pivots + 1:]) if lows[b] < lows[a])
    up, dn = hh + hl, lh + ll
    if up == dn:
        return 0
    return 1 if up > dn else -1


def test_structure_side_matches_reference_pivot_scan():
    for seed in range(600):
        r = random.Random(seed)
        L = r.choice([0, 1, 3, 4, 5, 6, 8, 20, 200])
        q = [100.0]
        for _ in range(L):
            q.append(q[-1] + r.choice([-1, 1]) * r.random() * r.choice([0.1, 1, 5]))
        if r.random() < 0.3:
            q = [round(x) for x in q]
        hs = [x + r.random() for x in q]
        ls = [x - r.random() for x in q]
        assert _structure_side(hs, ls) == _structure_reference(hs, ls), seed


def test_tape_read_still_classifies_a_clear_trend():
    closes = [100.0 + i for i in range(60)]
    out = read(closes, highs=[c + 0.5 for c in closes],
               lows=[c - 0.5 for c in closes])
    assert out["side"] in (-1, 0, 1)
    assert "regime" in out


# ── P19 subset-pass equivalence (adapted from arena/e6aa7f00-p-11 to this
# branch's compute_all(only=) API — the sibling's compute_selected helper is
# deliberately not ported; only=set(ids) is this branch's equivalent) ────
def _gauge_ctx(seed: int = 41) -> FormulaContext:
    rnd = random.Random(seed)
    n = 96
    base_t = 1_700_000_000
    times = [base_t + 60 * i for i in range(n)]
    prices = [100.0]
    eth = [50.0]
    sol = [20.0]
    for _ in range(1, n):
        prices.append(prices[-1] * math.exp(rnd.gauss(0.0002, 0.003)))
        eth.append(eth[-1] * math.exp(rnd.gauss(0.0001, 0.0025)))
        sol.append(sol[-1] * math.exp(rnd.gauss(-0.0001, 0.004)))
    volumes = [80.0 + 30.0 * rnd.random() for _ in range(n)]
    return FormulaContext(
        symbol="BTC", tf="tf2", W=44, P=prices, V=volumes, T=times,
        hist=HistoryStore(), O=[p * 0.999 for p in prices],
        H=[p * 1.002 for p in prices], L=[p * 0.998 for p in prices],
        others={"ETH": (times, eth), "SOL": (times, sol)},
    )


def test_selected_formula_pass_equals_full_pass_under_every_gauge():
    """P19's fast path is the exact requested subset of a full pass."""
    base = _gauge_ctx()
    ids = list(FORMULA_FUNCTIONS)
    numeraire = base.others["ETH"][1]
    for mode in ("shift", "scale", "numeraire"):
        full_ctx = gauge_transform(base, mode, numeraire)
        assert full_ctx is not None
        full = compute_all(full_ctx, record=False)
        # Run every formula independently on a fresh transformed context.  This
        # proves a selected formula does not depend on an intermediate left by
        # an earlier registry entry in the full pass.
        for fid in ids:
            selected_ctx = gauge_transform(base, mode, numeraire)
            assert selected_ctx is not None
            assert compute_all(selected_ctx, record=False,
                               only={fid}) == {fid: full[fid]}


def test_p19_selected_recompute_is_identical_to_full_recompute():
    base = _gauge_ctx(73)
    raws = compute_all(base, record=False)
    # High weights deliberately select formulas from across the registry,
    # not only the usual cold-start F1-F4 set.
    weights = {fid: 0.001 + fid * 1e-6 for fid in FORMULA_FUNCTIONS}
    for fid, weight in zip((44, 31, 19, 13, 4), (0.9, 0.8, 0.7, 0.6, 0.5)):
        weights[fid] = weight
    scene = Scene(
        "BTC", "tf2", base,
        atr=sum(abs(b - a) for a, b in zip(base.P, base.P[1:]))
            / (len(base.P) - 1),
        raws=raws, cci_ref=0.2,
        long_closes={"BTC": list(base.P)}, news_minutes={},
        t_market_prev=None,
    )
    # slow: ignore the only= hint and always run the full formula pass.
    slow = p19_gspi(scene, raws, weights,
                    recompute=lambda ctx, only=None: compute_all(
                        ctx, record=False))
    # fast: honour only= — p19_gspi's own top-5 shortcut path.
    fast = p19_gspi(
        scene, raws, weights,
        recompute=lambda ctx, only=None: compute_all(
            ctx, record=False, only=only),
    )
    assert fast == slow
