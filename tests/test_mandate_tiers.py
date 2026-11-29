"""Evidence is disclosed without withholding a directional prediction."""


def test_each_asset_lane_keeps_the_full_prediction_tier():
    from app.config import SYMBOL_ORDER, TF_ORDER
    from app.hold_policy import summary
    from tests.test_engine import make_engine

    engine, _, _ = make_engine()
    assert len(SYMBOL_ORDER) * len(TF_ORDER) == 25
    for symbol in SYMBOL_ORDER:
        for tf in TF_ORDER:
            verdict = engine._tier_for(symbol, tf, 0.5)
            assert verdict["tier"] == "full", (symbol, tf, verdict)
            # Existing matched-duration hold evidence may be surfaced, but
            # it does not change the current live geometry or invent data.
            policy = summary(symbol, tf)
            if policy["win_rate"] is None:
                assert policy["confidence"] is None
            if policy["certified"]:
                assert "hold-policy certification" in verdict["tier_rule"]
            assert "hold policy [" not in verdict["tier_rule"]


def test_unmeasured_lanes_stay_explicitly_unmeasured():
    from app.config import SYMBOL_ORDER
    from app.hold_policy import summary

    for symbol in SYMBOL_ORDER:
        for tf in ("tf1", "tf2", "tf5"):
            row = summary(symbol, tf)
            assert row["win_rate"] is None, (symbol, tf, row)
            assert row["confidence"] is None, (symbol, tf, row)


def test_restored_paxg_is_in_live_registry_and_has_no_borrowed_gross_edge():
    from app.config import SYMBOL_ORDER, TF_ORDER
    from app.hold_policy import gross_edge

    assert "PAXG" in SYMBOL_ORDER
    assert all(gross_edge("PAXG", tf) is None for tf in TF_ORDER)
