"""Regressions for the defects found by auditing the LIVE payload.

Every test here pins a bug that was invisible to the suite because the code
ran without raising — it simply published a number that was wrong, or a
number that disagreed with the one printed next to it. The comments record
what the board actually showed, so the reason survives.
"""
from __future__ import annotations

import math
import random


# ── 1. levels must belong to the side that ships ───────────────────────────
def test_pdobv_units_and_sign_are_causal_and_stable():
    """F20/PDOBV compared a HARMONIC INDEX (~1..13) against a SPECTRAL POWER
    (~1e-3), so the contrast was always ~0.9999 and the published value was
    `tanh(0.9999 × sign_v)` = ±0.762, where sign_v is the slope of a
    TWO-POINT spectral difference — a coin flip.

    That value is DRHE, which the confidence chain uses as min(1, DRHE) and
    which is clamped to [0, 1]: a negative sign gave 0 and collapsed the
    published confidence to the 0.02 clip (live: PAXG tf4 at 0.0198 with a
    perfectly healthy SNR of 1.72), a positive sign gave 0.762. Users saw a
    confidence that jumped 25-fold between neighbouring windows.

    Both bands are now power DENSITY per mode (same units, bin-count
    neutral) and the sign comes from the balance itself.
    """
    import numpy as np
    from app.physics import p20_pdobv
    from app.physics import Scene

    def values(kind: str, seed: int = 3, n: int = 300) -> float:
        rng = random.Random(seed)
        prev = 0.0
        rets = []
        for _ in range(n):
            w = rng.gauss(0, 1.0)
            if kind == "persistent":
                x = 0.75 * prev + 0.55 * w      # power at LOW k
            elif kind == "alternating":
                x = -0.6 * prev + 0.6 * w       # power at HIGH k
            else:
                x = w                            # flat spectrum
            prev = x
            rets.append(x)
        sc = Scene.__new__(Scene)
        sc.rets = rets
        v, _d = p20_pdobv(sc)
        return v

    pers = [values("persistent", s) for s in range(10)]
    alt = [values("alternating", s) for s in range(10)]
    white = [values("white", s) for s in range(14)]
    # NOT a constant: the two tapes must be distinguished...
    assert sum(pers) / len(pers) > 0.6, pers
    assert sum(alt) / len(alt) < -0.5, alt
    # ...and a flat-spectrum tape must sit near neutral, not at a bound
    assert abs(sum(white) / len(white)) < 0.2, white
    # stable across seeds (the old sign bit flipped at random)
    assert max(pers) - min(pers) < 0.2
    assert max(alt) - min(alt) < 0.3


def test_levels_pair_is_repaired_onto_the_published_side():
    """9 of 16 live cells shipped a TP/SL on the WRONG side of their own
    entry (e.g. direction −1 with tp > entry > sl) because the pair was
    frozen for one side and stamped with the other. app/levels.mirror
    reflects it about the entry, preserving the measured distances, and
    refuses rather than inventing a wrong-side price."""
    from app.levels import mirror, valid
    buy = {"entry": 100.0, "tp": 101.0, "sl": 99.0, "direction": 1}
    sell = mirror(buy, -1)
    assert sell is not None
    assert sell["tp"] == 99.0 and sell["sl"] == 101.0
    assert sell["direction"] == -1
    # distances preserved, not re-invented
    assert abs(sell["tp_dist"] - 1.0) < 1e-9
    assert abs(sell["sl_dist"] - 1.0) < 1e-9
    assert sell["mirrored"] is True
    # already on the requested side -> returned unchanged, NOT mirrored
    same = mirror(buy, 1)
    assert same["tp"] == 101.0 and same["mirrored"] is False
    # refusals: no side, no pair
    assert mirror(buy, 0) is None
    assert mirror({"entry": 100.0, "direction": 1}, -1) is None
    # a skewed pair keeps ITS OWN ratio: the target distance is the
    # measurement, so reflecting must not turn 4:1 into 1:4. (The old
    # code swapped the two prices, which inverted the ratio — that is the
    # bug that published a certified 2:1 contract as exactly 1:1 after
    # the floor repaired it. Swapping is only equivalent for an equidistant
    # pair, which is why the 1:1 case above never caught it.)
    skew = mirror({"entry": 100.0, "tp": 104.0, "sl": 99.0,
                   "direction": 1}, -1)
    assert skew is not None
    assert skew["tp"] == 96.0 and skew["sl"] == 101.0   # 4 down, 1 up
    assert abs(skew["ratio"] - 4.0) < 1e-9, skew["ratio"]
    assert skew["tp"] < 100.0 < skew["sl"]              # a SELL
    # beyond MAX_RR the pair is refused rather than published
    assert mirror({"entry": 100.0, "tp": 120.0, "sl": 99.0,
                   "direction": 1}, -1) is None
    # and what it returns always validates
    assert valid(sell)
    assert valid(skew)


def test_mirror_preserves_ratio_across_a_flip():
    """A flip is a new SIDE, not a new risk profile.

    Live proof of the defect (2026-11-27, BTC tf1): the sealed contract
    carried ratio 1.9999, the card's published direction disagreed with
    the contract's side, the display mirrored it, and the screen showed
    exactly 1.0000. Switching sides must never change how much the trade
    stands to make relative to what it risks.
    """
    from app.levels import mirror
    buy = {"entry": 68270.019448, "tp": 69571.723909,
           "sl": 67619.133083, "direction": 1}
    sell = mirror(buy, -1)
    assert sell is not None
    assert abs(sell["ratio"] - 1.999895) < 1e-5, sell["ratio"]
    # the legs stay at their measured distances, just on the other side
    assert abs(sell["tp_dist"] - 1301.704461) < 1e-4
    assert abs(sell["sl_dist"] - 650.886365) < 1e-4
    # round trip: flipping back restores the original pair
    back = mirror(sell, 1)
    assert abs(back["tp"] - buy["tp"]) < 1e-4
    assert abs(back["sl"] - buy["sl"]) < 1e-4
    assert abs(back["ratio"] - 1.999895) < 1e-5


def test_engine_verifies_the_pair_before_freezing_a_contract():
    import inspect
    from app import engine as _eng
    src = inspect.getsource(_eng.PredictionEngine.fresh_cycle)
    assert "_pair_ok" in src
    assert "levels_repaired" in src
    # mirror first (distances preserved), re-measure only as the fallback
    assert src.index("_mirror(") < src.index("_repair = (\"re-measured")
    # and the display path carries its own guarantee
    assert "levels_mirrored" in inspect.getsource(_eng.PredictionEngine)


# ── 2. weak evidence cannot reduce the published size ─────────────────────
def test_weak_confidence_keeps_full_size_at_publish_time():
    """A below-floor confidence is shown as risk, never as a size cut."""
    import inspect
    from app import engine as _eng
    src = inspect.getsource(_eng.PredictionEngine._sync_display)
    assert "_dfloor" in src
    assert 'disp["tier"] = "full"' in src
    assert "full size retained, risk accepted" in src


def test_hold_policy_badge_is_not_rendered_as_a_size_tier():
    """`_hs['tier']` is the hold policy's CERTIFICATION ("ROWS VERIFIED ·
    SHIP GATE FAIL"), not full/half/quarter. It was printed as
    `hold policy [TIER]` inside the same field every panel reads as a size."""
    from tests.test_engine import make_engine
    engine, _f, _ = make_engine()
    # Use a MANAGED cell: the certification note is only appended for cells
    # the hold policy actually manages, and tf1 (a 1440-minute lane) is
    # uncertified — asserting on it would pass vacuously.
    from app import hold_policy as hp
    cells = [tf for tf in ("tf2", "tf3", "tf4") if hp.managed("BTC", tf)]
    assert cells, "no managed BTC cell to test the badge on"
    out = engine._tier_for("BTC", cells[0], 0.5, direction=1)
    rule = out.get("tier_rule") or ""
    assert "hold-policy certification" in rule, rule
    assert "hold policy [" not in rule


# ── 3. gauges that measure the wrong thing ────────────────────────────────
def test_hedge_flow_has_no_lookahead():
    """dark_pool_flow classified every print by P[i + 3] — the price THREE
    MINUTES IN THE FUTURE. The live path evaluates at the last bar, where
    that price does not exist, so the signal the app could actually compute
    was a different quantity from the one being graded."""
    import inspect
    from app import hedgefund
    import io
    import tokenize
    src = inspect.getsource(hedgefund.dark_pool_flow)
    # strip comments/docstrings: the BUG is a future-price INDEX, and the
    # paragraph explaining the fix legitimately names it
    code_only = "".join(l.split("#", 1)[0] for l in src.splitlines())
    assert "P[i + 3]" not in code_only
    # and it classifies on the PRIOR three minutes instead
    assert "i - 3" in code_only.replace("i-3", "i - 3")


def test_an_abstention_is_not_scored_as_a_miss():
    """Warmup counted a subsystem's silent window (signal 0) in `n` and
    scored it as wrong, so a subsystem that spoke on 40 % of windows and was
    right on them graded below 50 % — live hf accuracy was 0.036, which is
    arithmetic, not predictor quality."""
    import inspect
    from app import warmup
    src = inspect.getsource(warmup)
    assert 'st["abstained"] += 1' in src
    # and the silence stays visible in the published status
    assert '"abstained": int(v.get("abstained") or 0)' in src
    assert '"coverage":' in src


# ── 4. the units bug behind "tp 551 on BNB at market 556" ────────────────
def test_window_is_minutes_not_bars():
    """`moves_stats(window_min)` read its window as a BAR COUNT.

    Every in-repo backtest feeds a 1-HOUR tape (backtest/data.py). Reading
    tf1's 22 minutes as 22 BARS means measuring 22 HOURS of excursion for a
    22-minute horizon. Live proof from the project's own trade log
    (backtest/results/mode_a_trades_real_1h.csv): the median BTC stop was
    181 bps — exactly the 22-hour q80 excursion of that tape — while 22
    minutes of BTC moves ~32 bps. The stop was 5.7x too wide in distance,
    32x too wide in variance, and the trade could not resolve inside its own
    horizon: 158 of 206 real trades never touched either barrier.

    This builds an HOURLY-volatility tape and reads the same 22-minute
    window under both declarations. Declaring the truth (60-min bars) must
    give a SMALL excursion; declaring the historical 1-min default must
    inflate it by roughly sqrt(22) ≈ 4.7x.
    """
    import random
    from app.moves_risk import moves_stats

    rng = random.Random(4)
    # an HOURLY tape: 0.4 % per bar
    p, c, h, l = 100.0, [], [], []
    for _ in range(2000):
        p *= 1.0 + rng.gauss(0, 0.004)
        c.append(p)
        w = abs(rng.gauss(0, 0.004)) * p
        h.append(p + w)
        l.append(p - w)

    # declared truthfully: 22 minutes on 60-min bars is ONE bar
    honest = moves_stats(c, h, l, 22, bar_minutes=60.0)
    # declared as the old default (1-min): 22 BARS = 22 hours of excursion
    inflated = moves_stats(c, h, l, 22, bar_minutes=1.0)

    ratio = inflated["q80"] / max(honest["q80"], 1e-9)
    # sqrt(22) ≈ 4.69 — allow the sampling spread of a q80 estimate
    assert 3.0 < ratio < 7.0, f"expected ~sqrt(22)≈4.7x, got {ratio:.2f}x"
    # and in absolute terms, 22 minutes of a 0.4 %-per-hour tape is small
    assert honest["q80"] < 200.0, honest["q80"]
    assert inflated["q80"] > honest["q80"]


def test_a_window_shorter_than_the_bar_is_declared_provisional():
    """An unmeasurable window must SAY SO, not borrow a wider one.

    On 1h bars, 22 minutes and 44 minutes both collapse to a single bar,
    and a single bar is an HOUR of excursion. The block is returned
    provisional (and the note names the reason) so nothing can present an
    hour-wide stop as a 22-minute one.
    """
    import random
    from app.moves_risk import risk_block

    rng = random.Random(9)
    p, c, h, l = 100.0, [], [], []
    for _ in range(2000):
        p *= 1.0 + rng.gauss(0, 0.004)
        c.append(p)
        w = abs(rng.gauss(0, 0.003)) * p
        h.append(p + w)
        l.append(p - w)

    hourly = risk_block(100.0, 1, 22, 0.5, c, h, l, atr=1.0, bar_minutes=60.0)
    assert hourly["provisional"] is True
    assert "shorter than the tape's bar spacing" in hourly["note"]
    assert hourly["bar_minutes"] == 60.0 and hourly["window_min"] == 22
    # a window WIDER than the bar is a real measurement
    wide = risk_block(100.0, 1, 247, 0.5, c, h, l, atr=1.0, bar_minutes=60.0)
    assert wide["provisional"] is False


def test_atr_fallback_scales_volatility_by_sqrt_of_time():
    """The fallback scaled σ by sqrt(MINUTES) as if minutes were bar counts.

    σ_horizon = σ_bar · sqrt(horizon / bar). On a 60-minute tape a
    22-minute horizon is 0.37 of a bar, not 22 bars — the old code inflated
    the provisional stop by sqrt(60) ≈ 7.7x.
    """
    import random
    from app.moves_risk import risk_block

    rng = random.Random(3)
    c = [100.0]
    for _ in range(200):
        c.append(c[-1] * (1 + rng.gauss(0, 0.004)))
    h = [x * 1.001 for x in c]
    l = [x * 0.999 for x in c]
    # 22 minutes on a 60-minute tape: scale = sqrt(22/60) = 0.606
    block = risk_block(100.0, 1, 22, 0.5, c[:20], h[:20], l[:20],
                       atr=1.0, bar_minutes=60.0)
    # atr=1.0 on price 100 is 100 bps; 0.8 * 100 * sqrt(22/60) ≈ 48.5 bps
    assert 40.0 < block["sl_bps"] < 60.0, block["sl_bps"]
    # NOT the old sqrt(22)=4.69 inflation, which would give ~375 bps
    assert block["sl_bps"] < 100.0


def test_lane_barrier_geometry_is_exactly_two_to_one():
    """Every timeframe uses 2:1; an unaffordable floor never alters the stop."""
    from app.barriers import vol_scaled

    base = vol_scaled(10.0, tf="TF2", friction_bps=2.0)
    assert base["ratio"] == 2.0
    assert base["tp_bps"] == 2 * base["sl_bps"]
    costly = vol_scaled(1.0, tf="TF1", friction_bps=20.0)
    assert costly["ratio"] == 2.0
    assert costly["ok"] is False
    assert costly["tp_bps"] < costly["floor_bps"]
    assert costly["sl_bps"] == 1.0  # the measured stop is preserved


def test_the_initial_lock_survives_the_restore_guard():
    """A `symbol`/`tf` NameError in the restore guard killed EVERY lock.

    `_install_cycle_contract` takes no symbol/tf. Naming them in the new
    restore-refusal log line raised NameError each time, and the caller
    swallows it as "initial lock failed" — so no cycle was ever installed,
    the board fell back to preview ladders, and the published ratios became
    arbitrary (1:1 at 7 bps). Pinned here because the failure mode is
    entirely silent: the app boots, serves, and looks merely "wrong".
    """
    import inspect
    from app import engine as _eng
    fn = _eng.PredictionEngine._install_cycle_contract
    src = inspect.getsource(fn)
    # the function's own parameter names, straight from its code object
    assert "symbol" not in fn.__code__.co_varnames[:fn.__code__.co_argcount]
    assert "tf" not in fn.__code__.co_varnames[:fn.__code__.co_argcount]
    # so the log line must not name them bare
    assert "symbol, tf, _restored" not in src
    assert 'getattr(cyc, "symbol"' in src and 'getattr(cyc, "tf"' in src


def test_risk_block_honours_the_two_to_one_contract():
    """A measured block must come out at exactly RR_TARGET, not near it."""
    import random
    from app.moves_risk import RR_TARGET, risk_block

    rng = random.Random(12)
    p, c, h, l = 100.0, [], [], []
    for _ in range(1200):
        p *= 1.0 + rng.gauss(0, 0.0007)
        c.append(p)
        w = abs(rng.gauss(0, 0.0006)) * p
        h.append(p + w)
        l.append(p - w)
    for d in (1, -1):
        for win in (22, 44, 130, 247):
            b = risk_block(100.0, d, win, 0.5, c, h, l, atr=0.05,
                           bar_minutes=1.0)
            assert abs(b["rr"] - RR_TARGET) < 1e-6, (d, win, b["rr"])
            # and the levels are on the right side of the entry
            if d > 0:
                assert b["tp"] > b["entry"] > b["sl"]
            else:
                assert b["tp"] < b["entry"] < b["sl"]


# ── 5. the walk-forward edge model ───────────────────────────────────────
def test_edge_model_is_optional_and_never_abstains():
    """A missing artifact must leave the app byte-identical.

    The model is an EXTRA vote, not a dependency: no file means
    `available()` is False, `predict()` returns None and the engine skips the
    rung. When present it must always return a side (>= 0.5 is UP), never a
    withheld window, because the standing rule is that every window carries
    a tradeable side.
    """
    from app import edge_model

    import numpy as np
    if not edge_model.available():
        assert edge_model.predict([1.0] * 500, [1.0] * 500, [1.0] * 500,
                                  [1.0] * 500, list(range(500))) is None
        return
    rng = np.random.default_rng(3)
    n = 600
    p = 100.0
    c = []
    for _ in range(n):
        p *= 1.0 + rng.normal(0, 0.004)
        c.append(p)
    h = [x * 1.001 for x in c]
    l = [x * 0.999 for x in c]
    out = edge_model.predict(c, h, l, [1.0] * n, list(range(n)))
    assert out is not None
    assert out["side"] in (-1, 1)
    assert 0.0 <= out["prob_up"] <= 1.0
    assert out["side"] == (1 if out["prob_up"] >= 0.5 else -1)
    assert out["confidence"] == abs(out["prob_up"] - 0.5)


def test_live_and_training_feature_transforms_are_identical():
    """The live app must compute EXACTLY the features the model was fitted on.

    They are implemented twice on purpose (app/ must not import the research
    tree at runtime), so this test is the only thing keeping them in step. A
    silent drift here would make every live prediction meaningless while
    looking perfectly healthy.
    """
    import numpy as np
    from app import edge_model as live
    from backtest.edge_model import build_features as train_build

    rng = np.random.default_rng(11)
    n = 1200
    p = 100.0
    c = []
    for _ in range(n):
        p *= 1.0 + rng.normal(0, 0.003)
        c.append(p)
    c = np.array(c)
    w = np.abs(rng.normal(0, 0.004, n)) * c
    h = c + w
    l = c - w
    v = rng.random(n) * 1000
    t = np.arange(n, dtype=np.int64) * 3600
    a, na = train_build({"c": c, "h": h, "l": l, "v": v, "t": t})
    b, nb = live.build_features(c, h, l, v, t)
    assert na == nb
    assert a.shape == b.shape
    assert np.allclose(a, b, equal_nan=True, atol=1e-12)


def test_the_edge_model_is_reported_but_does_not_decide():
    """Contract updated 2026-11-29 by MEASUREMENT (backtest/wr_matrix.py,
    2,550 real decision points): the edge model's RAW side as a chain veto
    HURT win rate wherever it sat near the top (edge-first pooled OOS
    49.3% WR vs 53.3% without it at 2:1). So: it stays OPTIONAL
    (artifact-gated) and PUBLISHED with its probability, its calibrated
    weight stays inside the fused z (edge_beta in _score_z) — but the
    side chain decides the side, not the raw veto."""
    import inspect
    from app import engine as _eng
    src = inspect.getsource(_eng.PredictionEngine._direction_ladder)
    assert "edge_model as _em" in src
    assert "_em.available()" in src          # guard first — optional
    assert "return (_em_side," not in src     # it reports; the CHAIN decides
    # and the state is published with its probability
    pub = inspect.getsource(_eng.PredictionEngine)
    assert '"edge_model": self._edge_model' in pub


# ── 7. THE 1:1 FLOOR (USER RULE) ────────────────────────────────────────
def test_dynamic_level_placement_never_returns_below_1_to_1():
    """phi_tp and phi_sl are INDEPENDENT multipliers and nothing bound them.

    phi_tp falls to 0.85 when a fractal boundary sits in the target's path;
    phi_sl rises to 1.30 when a fresh barrier protects the stop. An intended
    1:1 therefore collapsed to 0.65:1, and lower with `tighten`. Live board
    2026-11-27: 7 of 16 cells shipped below 1:1 (BTC tf1/tf3 0.50, ETH tf1/tf2
    0.80, ETH tf3 0.545, PAXG tf2 0.543). The user's rule is that 1:1 is the
    floor, so this must hold across the whole input space.
    """
    from app.risk import dynamic_level_placement
    import itertools

    for ratio, drhe, ofti, tighten, side in itertools.product(
            (1.0, 1.5, 3.0), (0.0, 0.5, 1.0), (0.0, 0.5, 1.0),
            (1.0, 1.5, 2.0), (1, -1)):
        det: dict = {}
        # a boundary just inside the target path and one just beyond the SL
        below, above = [99.1], [100.9]
        tp, sl, tpd, sld = dynamic_level_placement(
            price=100.0, direction=side, ratio=ratio, atr=1.0,
            boundaries=(below, above), drhe=drhe, ofti_value=ofti,
            tighten=tighten, details=det)
        assert sld > 0
        assert tpd / sld >= 1.0 - 1e-9, (ratio, drhe, ofti, tighten, side,
                                         tpd / sld, det)
        # the floor must never be bought by shrinking the stop
        if det.get("floor_applied"):
            assert sld == 1.0 * 1.0 * det["phi_sl"] * tighten


def test_the_floor_widens_the_target_and_never_narrows_the_stop():
    """Buying a prettier ratio with a tighter stop raises the loss rate."""
    from app.risk import dynamic_level_placement
    det: dict = {}
    tp, sl, tpd, sld = dynamic_level_placement(
        price=100.0, direction=1, ratio=1.0, atr=1.0,
        boundaries=([99.1], [100.9]), drhe=0.0, ofti_value=1.0,
        tighten=2.0, details=det)
    assert det["floor_applied"] is True
    assert det["rr_before_floor"] < 1.0
    assert tpd == sld                      # target raised to meet the stop
    # the stop is still the one the placement measured
    assert abs(sld - 1.0 * det["phi_sl"] * 2.0) < 1e-9


def test_levels_floor_rr_is_the_last_line_of_defence():
    """Frozen cycles and legacy paths bypass construction, so from_cycle
    re-applies the invariant. Compliant pairs must pass through untouched."""
    from app.levels import floor_rr

    for side, tp, sl in (
            (1, 100.5, 99.0),          # legacy 0.5:1 long
            (-1, 99.2, 101.0),         # legacy 0.4:1 short
            (1, 100.2, 99.0),          # legacy 0.2:1 long
    ):
        out = floor_rr({"entry": 100.0, "tp": tp, "sl": sl,
                        "direction": side}, side)
        assert out["tp"] == 100.0 + side * abs(100.0 - sl)
        assert out["sl"] == sl, "the stop must never move"
        assert out["ratio"] == 1.0
        assert out["below_floor"] is False

    for ratio in (1.0, 1.2, 2.0, 3.5):
        compliant = {"entry": 100.0, "tp": 100.0 + ratio,
                     "sl": 99.0, "direction": 1}
        assert floor_rr(compliant) is compliant
        assert compliant["tp"] == 100.0 + ratio


def test_cycle_contract_floors_only_sub_one_to_one_geometry():
    """The stop stays measured; targets >= 1:1 are not normalized."""
    import inspect
    from app import engine as _eng
    src = inspect.getsource(_eng.PredictionEngine._install_cycle_contract)
    assert 'if old_ratio < 1.0:' in src
    assert 'tp_dist = sl_dist' in src
    assert 'cyc.ratio = tp_dist / sl_dist' in src


# ── boot resample + re-warm (2026-12: tf3/tf4/tf5 stayed "—" all day) ────
def test_dense_bridge_fills_short_holes_and_keeps_long_breaks():
    """A one-minute provider hole killed ANY window containing it —
    `times[i + width] - g == step` plus `_contiguous` both demand an
    exact 60-second spine — and a tf5 window spans 721 minutes, so the
    long lanes settled a fraction of what tf1/tf2 did. Holes up to 5
    minutes are now bridged from the last real bar with ZERO volume
    (a tradeless flat minute, never a synthesized move); a 6-minute
    hole still breaks the grid so windows crossing it stay excluded.
    """
    from app.warmup import _dense

    def tape_with(holes: set[int]) -> dict:
        times, closes = [], []
        for m in range(600):
            if m in holes:
                continue
            times.append(1_800_000_000 + m * 60)
            closes.append(100.0 + m * 0.01)
        n = len(times)
        return {"times": times,
                "opens": closes[:], "highs": [c + 1 for c in closes],
                "lows": [c - 1 for c in closes],
                "closes": closes, "volumes": [5.0] * n}

    # short hole: bridged, grid exact, volume honestly zero
    dense, filled = _dense(tape_with({120}))
    assert filled == 1
    assert dense["times"] == list(range(1_800_000_000,
                                        1_800_000_000 + 600 * 60, 60))
    i = dense["times"].index(1_800_000_000 + 120 * 60)
    assert dense["volumes"][i] == 0.0
    assert dense["closes"][i] == 100.0 + 119 * 0.01   # ffill, no move
    # long hole: left absent (the gap stays a gap)
    dense2, filled2 = _dense(tape_with({120, 121, 122, 123, 124, 125}))
    assert filled2 == 0
    assert 1_800_000_000 + 120 * 60 not in dense2["times"]
    # off-minute tape is never regridded
    odd = tape_with(set())
    odd["times"][10] += 7
    dense3, filled3 = _dense(odd)
    assert filled3 == 0 and dense3 is odd


def test_warm_resample_populates_tf3_tf5_through_provider_holes(monkeypatch):
    """End to end: a 24 h tape with three one-minute provider holes must
    settle the SAME tf3/tf4/tf5 walk-forward buckets as a clean tape —
    before the resample every hole crossing window was silently dropped
    and the Formula Lab tf3(130m)/tf4(247m)/tf5(360m) columns read '—'.
    The replay must also seed the F18 streak/lambda ring (compute_all
    runs with record=False, so lambda_critical used to stay cold until
    hours of live GRCs).
    """
    import sys
    import time as _time

    sys.path.insert(0, "tests")
    from tests.test_engine import _boot, make_engine, run

    def build(holes: set[int]):
        eng, _f, _e = make_engine()
        run(_boot(eng))
        now = int(_time.time() // 60) * 60
        t0 = now - 24 * 3600
        rng = random.Random(11)
        for sym in ("BTC", "PAXG"):
            st = eng.feed.states[sym]
            st.times.clear(); st.closes.clear(); st.opens.clear()
            st.highs.clear(); st.lows.clear(); st.volumes.clear()
            st.sources.clear()
            px = 68000.0 if sym == "BTC" else 3500.0
            for t in range(t0, now, 60):
                if (t - t0) // 60 in holes:
                    continue
                px *= math.exp(rng.gauss(0, 0.0007))
                st.times.append(t); st.opens.append(px)
                st.highs.append(px * 1.0004); st.lows.append(px * 0.9996)
                st.closes.append(px)
                st.volumes.append(abs(rng.gauss(12, 4)))
                st.sources.append("sim")
        return eng

    import app.warmup as _wu
    monkeypatch.setattr(_wu, "SYMBOL_ORDER", ("BTC", "PAXG"))

    # hole minutes chosen inside the long-lane windows (offsets 100/700/1300
    # sit inside tf5 windows anchored ~6 h apart)
    holes = {100, 700, 1300}
    clean = build(set())
    holed = build(holes)
    try:
        from app.warmup import warm_history
        info_clean = warm_history(clean, hours=24)
        info_holed = warm_history(holed, hours=24)
        assert info_holed["resample"]["filled_minutes"] >= 3
        for tf in ("tf3", "tf4", "tf5"):
            got = info_holed["symbols"]["BTC"][tf]["available"]
            want = info_clean["symbols"]["BTC"][tf]["available"]
            assert got == want, (
                f"{tf}: holed tape settled {got}, clean tape {want} — "
                "the boot resample must bridge provider holes")
            assert got > 0, f"{tf}: no walk-forward buckets settled"
        # F18 learning ring is seeded by the replay
        assert holed.hist.streak_lams.get("BTC")
        assert holed.hist.lambda_critical("BTC", 5) is not None
    finally:
        run(clean.stop())
        run(holed.stop())
