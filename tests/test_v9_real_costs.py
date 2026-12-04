"""§18 REAL-CONDITIONS v9 — the user's three demands, pinned.

1. ALL Binance costs counted (commission + slippage + half-Roll
   spread per side → 28.9–37.4 bps round trip).
2. The live trade is the GUARDED ERA RIDE (stop ≤ 3σ, exit at
   TP/SL/side-flip/max-hold) — never a window-boundary settle.
3. Confidence issues at a HIGHER bar (floors [0.366, 0.404]) and the
   tradability gate charges the real round trip.
"""
from __future__ import annotations

import os
import tempfile

import pytest


# ─────────────────────────── 1) the cost stack ──────────────────────
def test_the_shipped_cost_stack_is_the_executed_venue():
    """Pinned: the cost stack must be the one the ORDER PATH pays.

    This test used to assert the Binance SPOT stack (10 bps/side, plus
    half-Roll spread → 28.9 round trip).  That was never what the app
    spends: app/trading.py posts MARKET orders to /fapi/v1/order, i.e.
    USD-M futures at 5 bps/side.  The intent of the test — "every module
    bills the SAME stack, and that stack is real" — is preserved; the
    stale spot literal is what changed.
    """
    from backtest.data import (FRICTION_BPS, ROUND_TRIP_BPS,
                               SLIPPAGE_BPS, VENUE_RT_BPS)
    fee = VENUE_RT_BPS["binance_fut"]
    assert fee == 10.0
    for sym, rt in ROUND_TRIP_BPS.items():
        assert rt == pytest.approx(fee + 2.0 * SLIPPAGE_BPS[sym])
        assert rt == pytest.approx(2.0 * FRICTION_BPS[sym])
    # the harness and the app must bill the SAME stack
    from backtest import continuous as btc
    assert btc.FRICTION_BPS == FRICTION_BPS
    from app.horizon import asset_rt
    for sym, rt in ROUND_TRIP_BPS.items():
        assert asset_rt(sym) == pytest.approx(rt)
    # an unknown symbol must fail SAFE — never cheaper than a known one
    # the MOST expensive live asset is the fail-safe bound (PAXG, the dearer
    # asset, is not tradeable any more; SOL is now the widest spread)
    assert asset_rt("UNKNOWN") >= max(ROUND_TRIP_BPS.values())
    assert asset_rt("UNKNOWN") > ROUND_TRIP_BPS["BTC"]


def test_era_grid_is_guarded_and_rows_reach_deep_stops():
    from backtest.hold import K_ROW, M_ROW, K_ERA, M_ERA
    # §18.2: no unbounded rides in selection; rows may use deep stops
    # so the REAL win rate P(gross > RT) is reachable (probe5)
    assert 999.0 not in M_ERA
    assert max(M_ERA) == 3.0
    assert max(M_ROW) == 3.0
    assert min(M_ERA) >= 0.5
    assert K_ERA[0] == 0.6 and max(K_ERA) == 2.0
    # 2026-11-27: the row grid used to start at k=0.15, which let EVERY
    # shipped cell select a 0.27:1 first-touch geometry (k=0.15, m=0.55)
    # and certify a 74 % win rate that loses 0.030 R per trade. The user's
    # absolute rule is that reward:risk may never be below 1:1, so the grid
    # may not contain a lever that cannot pay for the smallest stop.
    from backtest.hold import rr_floor_ok
    assert K_ROW[0] == 0.5
    assert min(k / m for k in K_ROW for m in M_ROW if rr_floor_ok(k, m)) >= 1.0
    # and the guard agrees with the rule it enforces
    assert rr_floor_ok(0.15, 0.55) is False
    assert rr_floor_ok(1.0, 1.0) is True


# ─────────────────────── 2) the era-ride lock ───────────────────────
def _predlock(tmp_path):
    from app.predlock import PredictionJournal
    return PredictionJournal(os.path.join(tmp_path, "locks.json"))


def test_era_ride_is_capped_to_the_configured_window_and_flips(tmp_path):
    pl = _predlock(str(tmp_path))
    now = 1_700_000_000.0
    out = pl.seal("BTC", "tf2", direction=1, entry=100.0, tp=110.0,
                  sl=95.0, confidence=0.5, created_at=now,
                  max_hold_s=7 * 24 * 3600.0, gate_ok=True)
    assert out["locked"] is True and not out["already"]
    row = pl.rows[-1]
    assert row["settle_mode"] == "era_ride"
    # a requested week is capped to the lane's EXECUTION HORIZON (its 60-min
    # window x the measured multiple, app/tf_policy.py) — never to 60 min flat
    assert row["max_hold_s"] == row["horizon_minutes"] * 60.0
    assert row["expires_at"] == now + row["max_hold_s"]
    assert 60 * 60.0 <= row["max_hold_s"] <= 8 * 60 * 60.0

    # Before the configured deadline, with no barrier touch and the
    # certified side unchanged, the prediction remains open.
    later = now + 30 * 60
    settled = pl.settle("BTC", "tf2", 101.0, now=later, side_now=1)
    assert settled == []
    assert pl.rows[-1]["status"] == "open"

    # Before deadline, the certified side FLIPS → exit at market by sign
    settled = pl.settle("BTC", "tf2", 103.0, now=later + 60,
                        side_now=-1)
    assert len(settled) == 1
    r = settled[0]
    assert r["status"] == "won" and r["graded"] is True
    assert "flipped" in (r["settle_reason"] or "")
    assert r["bps"] == pytest.approx(300.0, abs=0.01)   # (103-100)/100


def test_era_ride_first_touch_beats_the_flip(tmp_path):
    pl = _predlock(str(tmp_path))
    now = 1_700_000_000.0
    pl.seal("ETH", "tf3", direction=1, entry=100.0, tp=110.0,
            sl=95.0, confidence=0.5, created_at=now,
            max_hold_s=7 * 24 * 3600.0, gate_ok=True)
    # SL touched AND side flipped in the same sample → first-touch
    # grades first (era_sim's barrier-before-boundary order)
    settled = pl.settle("ETH", "tf3", 94.0, high=101.0, low=94.5,
                        now=now + 60, side_now=-1)
    assert len(settled) == 1
    assert settled[0]["status"] == "lost"
    assert "SL touched" in (settled[0]["settle_reason"] or "")


def test_only_one_open_era_ride_per_symbol_tf(tmp_path):
    pl = _predlock(str(tmp_path))
    now = 1_700_000_000.0
    first = pl.seal("BTC", "tf2", direction=1, entry=100.0, tp=110.0,
                    sl=95.0, confidence=0.5, created_at=now,
                    max_hold_s=7 * 24 * 3600.0, gate_ok=True)
    assert first["locked"] and not first["already"]
    # capped at the lane's EXECUTION HORIZON — its 60-minute window times the
    # measured multiple (app/tf_policy.py), never a fixed 60 minutes
    assert first["expires_at"] == now + first["horizon_minutes"] * 60
    assert first["horizon_minutes"] >= 60
    assert first["window_minutes"] == 60
    second = pl.seal("BTC", "tf2", direction=1, entry=101.0, tp=111.0,
                     sl=96.0, confidence=0.5, created_at=now + 60,
                     max_hold_s=7 * 24 * 3600.0, gate_ok=True)
    assert second["locked"] is True and second["already"] is True
    assert any("already open" in w for w in second["why"])
    # a settled ride releases the slot — the next seal must come from
    # the NEXT window (one lock per window stays a rule)
    pl.settle("BTC", "tf2", 112.0, now=now + 120, side_now=1)
    W_S = 60 * 60
    nxt = float((int(now) // W_S + 1) * W_S + 10)
    third = pl.seal("BTC", "tf2", direction=1, entry=112.0, tp=120.0,
                    sl=108.0, confidence=0.5, created_at=nxt,
                    max_hold_s=7 * 24 * 3600.0, gate_ok=True)
    assert third["locked"] and not third["already"]


def test_window_locks_are_losses_at_their_configured_deadline(tmp_path):
    """A favorable mark without TP is still a loss at window expiry."""
    pl = _predlock(str(tmp_path))
    now = 1_700_000_000.0
    pl.seal("BTC", "tf1", direction=1, entry=100.0, tp=110.0,
            sl=95.0, confidence=0.5, created_at=now, gate_ok=True)
    row = pl.rows[-1]
    assert row["settle_mode"] == "window"
    # the lock lives for the lane's 40-minute window TIMES the measured
    # execution multiple (1..8x); the window itself never changes
    from app.config import TIMEFRAMES
    W = TIMEFRAMES["tf1"]["minutes"] * 60
    assert row["window_minutes"] * 60 == W
    assert row["expires_at"] == now + row["horizon_minutes"] * 60
    assert row["horizon_minutes"] % row["window_minutes"] == 0 or \
        row["horizon_mult"] == 1
    # settle PAST the horizon (W x the measured multiple): a window lock runs
    # for its whole execution horizon, and a flip never closes one early
    settled = pl.settle("BTC", "tf1", 101.0,
                        now=now + row["horizon_minutes"] * 60 + 60,
                        side_now=-1)
    assert len(settled) == 1
    assert settled[0]["status"] == "lost"    # unresolved expiry is a loss


# ───────────────────── 3) confidence + gates ────────────────────────
def test_issue_bar_raises_every_asset_floor():
    from app.config import (CONFIDENCE_FLOOR, ISSUE_BAR, ASSET_PROFILES,
                            asset_issue_floor)
    assert CONFIDENCE_FLOOR == 0.35 and ISSUE_BAR == 1.10
    floors = {sym: asset_issue_floor(sym) for sym in ASSET_PROFILES}
    # No unmeasured profile priors may raise or lower an asset's gate.
    assert all(fl == pytest.approx(0.385) for fl in floors.values())


def test_horizon_gate_charges_the_real_round_trip():
    from app.horizon import classify, asset_rt, DEFAULT_FRICTION_BPS
    from backtest.data import ROUND_TRIP_BPS
    assert DEFAULT_FRICTION_BPS == pytest.approx(ROUND_TRIP_BPS["BTC"])
    # σ must clear 3× the REAL round trip to be tradable
    btc_rt = asset_rt("BTC")
    assert classify(3 * btc_rt, btc_rt)["state"] == "tradable"
    assert classify(2.5 * btc_rt, btc_rt)["state"] == "marginal"
    assert classify(1.5 * btc_rt, btc_rt)["state"] == "untradable"
    # and pricing the SPOT stack would have lied in the other direction:
    # 40 bps of σ pays a futures round trip but cannot pay a spot one
    assert classify(40.0, btc_rt)["state"] == "tradable"
    assert classify(40.0, 28.872)["state"] == "untradable"


def test_v8_net_reference_is_pinned_before_v9():
    """Gate (ii)'s v8 reference — computed before the v9 run (§18.3)."""
    import json
    path = os.path.join(os.path.dirname(__file__), "..",
                        "backtest", "results", "v8_net_reference.json")
    ref = json.load(open(path))
    assert ref["n"] == 12
    assert ref["mean_row_wr_net"] == pytest.approx(0.0080, abs=1e-4)
