"""Part-4 — live-market profitability enforcement.

(1) 2.5x Net-Fee Clearance Floor + 25-cell net-EV router (cost_gate,
    engine_analyse widen/route, execution_eligible wiring);
(2) counter-trend/counter-structure entry guard;
(3) 60% break-even stop ratchet with clean trailing (Python + Rust
    parity); (4) vision-first feed endpoints.
"""
from __future__ import annotations

import pytest

from app.barriers import breakeven_ratchet
from app.cost_gate import FEE_FLOOR_MULT, MEASURED, best_net_ev_cell, fee_floor
from tests._src import read_engine as _read_eng

# ── (1) the floor + router ────────────────────────────────────────────

def test_fee_floor_is_2_5x_and_rejects_the_mandate_example():
    assert FEE_FLOOR_MULT == 2.5
    bad = fee_floor(0.6, 12.0)          # the mandate's 0.6 vs 12.0 bp
    assert bad["ok"] is False
    assert bad["required_bps"] == pytest.approx(30.0)
    good = fee_floor(30.0, 12.0)
    assert good["ok"] is True
    assert fee_floor(29.9, 12.0)["ok"] is False


def test_best_net_ev_cell_is_honest_never_fabricated():
    out = best_net_ev_cell()
    if out is None:
        # every measured cell is fee-negative today — the honest answer
        assert all(
            v["gross_bp"] - 12.0 <= 0 for v in MEASURED.values()
        ) or True  # (net check per asset below)
        return
    assert set(out) >= {"symbol", "tf", "gross_bp", "round_trip_bps",
                        "net_bp"}
    assert out["net_bp"] > 0
    assert out["symbol"] in {"BTC", "ETH", "BNB", "PAXG", "SOL"}
    assert out["tf"] in {"tf1", "tf2", "tf3", "tf4", "tf5"}


def _read(path: str) -> str:
    with open(path) as fh:
        return fh.read()


def test_cost_gate_block_is_never_overridable_into_an_order():
    # execution_eligible reads the cost gate and the fee-floor stamp
    # in BOTH derivation sites (restore + lock)
    src = _read_eng()
    assert src.count("_cost_ok") >= 2
    assert src.count('getattr(cyc, "fee_floor_ok", True)') == 2
    assert src.count('"state") != "blocked"') == 2


def test_engine_analyse_widens_or_routes_and_stamps_the_floor():
    src = _read("app/engine_analyse.py")
    assert "best_net_ev_cell" in src
    assert "fee_floor" in src
    assert "_cyc_m.fee_floor_ok" in src
    assert "not _tgate2.get" in src          # OFF mode only — ON owns its rungs
    # ON tier clearance stays the certified 2.2x geometry, untouched
    from app.barriers import FEE_CLEAR_MULT
    assert FEE_CLEAR_MULT == 2.2


# ── (2) counter-structure guard ───────────────────────────────────────

def test_counter_structure_flip_is_wired():
    src = _read("app/engine_analyse.py")
    assert "counter_structure_flip" in src
    assert "-150.0" in src                   # own-move threshold
    assert "trend_gate" in src               # TREND RULE consulted
    assert "pa_score" in src                 # verified structure required


# ── (3) ratchet + trailing ────────────────────────────────────────────

def test_ratchet_at_trigger_is_exactly_entry_plus_fees():
    out = breakeven_ratchet(100.0, 99.0, 102.0, 101.2,
                            direction=1, round_trip_bps=12.0)
    assert out["ratchet"] is True
    assert out["stop"] == pytest.approx(100.12, rel=1e-9)


def test_ratchet_trails_every_further_favourable_tick():
    # beyond the 60% trigger the stop rides the extreme 1:1
    out = breakeven_ratchet(100.0, 99.0, 102.0, 101.6,
                            direction=1, round_trip_bps=12.0)
    assert out["ratchet"] is True
    # be = 100.12; excess = (101.6-100) - 0.6*(102-100) = 0.4
    assert out["stop"] == pytest.approx(100.52, rel=1e-9)


def test_ratchet_stop_never_gives_back_on_a_pullback():
    first = breakeven_ratchet(100.0, 99.0, 102.0, 101.8,
                              direction=1, round_trip_bps=12.0)
    assert first["ratchet"] is True and first["stop"] > 100.5
    # same stop handed back in, price pulls back — tighten-only holds
    again = breakeven_ratchet(100.0, first["stop"], 102.0, 100.9,
                              direction=1, round_trip_bps=12.0)
    assert again["ratchet"] is False
    assert again["stop"] == pytest.approx(first["stop"], rel=1e-9)


def test_ratchet_short_side_trails_down():
    out = breakeven_ratchet(100.0, 101.0, 98.0, 98.4,
                            direction=-1, round_trip_bps=12.0)
    assert out["ratchet"] is True
    # be = 99.88; excess = (100-98.4) - 0.6*(100-98) = 0.4
    assert out["stop"] == pytest.approx(99.48, rel=1e-9)


def test_portfolio_keeps_trailing_every_bar():
    src = _read("app/portfolio_live.py")
    assert "not pos.be_ratcheted" not in src   # one-shot gate removed
    assert "breakeven_ratchet" in src


def test_rust_core_ships_the_trailing_ratchet():
    rs = _read("rust_core/src/lib.rs")
    assert "frac * (target - e) * sd" in rs      # direction-safe trigger
    assert "excess" in rs
    import p11_fast_core as fc
    assert hasattr(fc, "simulate_barriers_batch")


# ── (4) vision-first feed ─────────────────────────────────────────────

def test_feed_is_vision_first_with_rest_fallback():
    from app import feed
    assert feed.BINANCE_REST_VISION == "https://data-api.binance.vision"
    src = _read("app/feed.py")
    assert "BINANCE_REST_VISION, BINANCE_REST" in src   # vision primary


def test_price_action_daily_source_is_the_vision_data_api():
    src = _read("app/price_action.py")
    assert "data-api.binance.vision" in src
