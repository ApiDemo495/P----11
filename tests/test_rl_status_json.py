"""Regression: /api/rl/status returned 500 when the payload held NaN/inf
(json refuses them). The sanitiser must keep the body valid JSON."""
import json
import math

from app.main import _finite_json


def test_nan_and_inf_become_null_and_body_is_valid_json():
    payload = {"ok": True, "bandit": {"0.3": {"reward": float("nan")}},
               "target": {"current": float("inf"), "n": 0}, "xs": [1.5, float("-inf")]}
    clean = _finite_json(payload)
    assert clean["bandit"]["0.3"]["reward"] is None
    assert clean["target"]["current"] is None
    assert clean["xs"] == [1.5, None]
    json.dumps(clean, allow_nan=False)      # must not raise


def test_finite_values_untouched():
    assert _finite_json({"a": 0.25, "b": "x", "c": [1, 2.0]}) == {"a": 0.25, "b": "x", "c": [1, 2.0]}
    assert math.isfinite(_finite_json({"a": 1e300})["a"])
