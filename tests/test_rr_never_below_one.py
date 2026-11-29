"""Canonical 2:1 live geometry; historical measurements stay separate."""
from app import hold_policy as hp
from app import levels
from app.config import SYMBOL_ORDER, TF_ORDER
from app.moves_risk import RR_TARGET


def test_every_configured_lane_uses_the_same_two_to_one_barrier_pair():
    from app.barriers import MULTIPLES, vol_scaled

    assert RR_TARGET == 2.0
    assert set(MULTIPLES) == {tf.upper() for tf in TF_ORDER}
    for tf in TF_ORDER:
        block = vol_scaled(25.0, tf=tf.upper(), friction_bps=2.0)
        assert block["ratio"] == 2.0
        assert block["tp_bps"] == 2.0 * block["sl_bps"]
        assert block["sl_bps"] == 25.0  # measured stop distance unchanged


def test_friction_shortfall_does_not_rewrite_the_measured_stop():
    from app.barriers import vol_scaled

    block = vol_scaled(1.0, tf="TF1", friction_bps=20.0)
    assert block["ok"] is False
    assert block["sl_bps"] == 1.0
    assert block["tp_bps"] == 2.0
    assert block["ratio"] == 2.0
    assert "friction floor" in block["reason"]


def test_level_reader_normalizes_legacy_geometry_without_moving_stop():
    for side in (1, -1):
        entry, stop_dist = 100.0, 2.0
        raw = {"entry": entry,
               "tp": entry + side * 0.75,
               "sl": entry - side * stop_dist,
               "direction": side}
        fixed = levels.floor_rr(raw, side)
        assert fixed["sl"] == raw["sl"]
        assert abs(abs(fixed["tp"] - entry) / stop_dist - RR_TARGET) < 1e-9
        assert fixed["ratio"] == RR_TARGET


def test_contract_builder_and_validator_require_exact_canonical_rr():
    lock_id = "lock-test"
    raw = levels.freeze(100.0, 1, {"tp_bps": 50.0, "sl_bps": 100.0})
    contract = levels.make_contract(
        raw, symbol="BTC", timeframe="tf1", cycle="c1", side=1,
        revision=1, lock_id=lock_id)
    assert contract is not None
    assert contract["sl"] == 99.0
    assert contract["tp"] == 102.0
    assert contract["ratio"] == RR_TARGET
    assert levels.contract_valid(contract)
    forged = {**contract, "tp": 101.0, "tp_dist": 1.0, "ratio": 1.0}
    forged.pop("id")
    forged["id"] = "contract-" + levels._digest(
        {k: v for k, v in forged.items() if k != "id"})
    assert not levels.contract_valid(forged)


def test_live_rr_is_contract_metadata_not_a_claimed_win_rate():
    assert len(SYMBOL_ORDER) * len(TF_ORDER) == 25
    for symbol in SYMBOL_ORDER:
        for tf in TF_ORDER:
            assert hp.live_rr(symbol, tf) == RR_TARGET
            row = hp.summary(symbol, tf)
            assert row["live_rr"] == RR_TARGET
    # A historical sub-1:1 row remains visible as a separate reference, but
    # its hit rate is not described as the active 2:1 strategy's performance.
    legacy = hp.summary("BTC", "tf4")
    assert legacy["geometry_rr"] < 1.0
    assert legacy["live_rr"] == 2.0
    assert "does NOT certify that payoff" in legacy["geometry_note"]
    assert "LIVE 2:1" in hp.TIER_SUB1


def test_research_row_grid_never_selects_below_one_to_one():
    from backtest.hold import K_ROW, M_ROW, rr_floor_ok

    legal = [(k, m) for k in K_ROW for m in M_ROW if rr_floor_ok(k, m)]
    assert legal
    assert min(k / m for k, m in legal) >= 1.0 - 1e-9
    assert rr_floor_ok(0.15, 0.55) is False
