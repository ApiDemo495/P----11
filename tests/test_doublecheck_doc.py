"""Every directional window gets a side; quality gates disclose risk."""
import pathlib

ROOT = pathlib.Path(__file__).parent.parent
JS = (ROOT / "static" / "app.js").read_text()
def _engine_src() -> str:
    """app/engine.py plus the Part-1 extracted modules.

    Source pins read the WHOLE engine: methods moved into
    engine_features/tiers/analyse/serialize/continuous still carry
    the exact code these tests assert on.
    """
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "app"
    return "".join((root / p).read_text() for p in (
        "engine.py", "engine_core.py", "engine_cycle.py",
        "engine_locks.py", "engine_settle.py",
        "engine_features.py", "engine_tiers.py",
        "engine_analyse.py", "engine_serialize.py",
        "engine_continuous.py"))


ENG = _engine_src()


def test_no_no_trade_ui():
    assert "no trade" not in JS and "NO TRADE" not in JS


def test_issued_means_side_issued():
    assert 'fin["issued"] = True' in ENG
    assert 'fin["exec_ok"]' in ENG               # execution keeps its gate
    assert '"issued": bool(cyc.execution_eligible)' in ENG
    assert '"feed_simulated": getattr(self.feed, "mode", None) != "binance"' in ENG


def test_recheck_and_vetoes_are_advisory():
    assert 'final["signal"] = "NO TRADE"' not in ENG
    assert "recheck_advisory" in ENG
    assert 'res["direction"] = 0' not in ENG     # tape veto can't flatten
    assert 'res["tier"] = "full"' in ENG       # disagreement cannot resize
    assert "risk accepted" in ENG


def test_tier_math():
    assert "def _tier_for" in ENG
    assert 'floor_s = max(0.02, 0.5 * med)' in ENG   # floor in score units


def test_tier_thresholds_pure():
    # replicate the tier rule: P from |s|/median via logistic
    import math
    def p_side(s, med): return 1 / (1 + math.exp(-abs(s) / med)) if med > 0 else 0.5
    assert p_side(0.0, 0.1) == 0.5
    assert abs(p_side(0.1, 0.1) - 0.731) < 0.01   # typical score ≈ 0.73 (doc §4)
