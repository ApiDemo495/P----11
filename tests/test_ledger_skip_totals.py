"""HX ledger: SKIP totals are never 0 next to real skipped rows, and
`last_graded` never names an ungraded row as the newest grade.

Fixture (from the 2026-12 request): BTC|tf2 = 6W / 6L / 32 SKIP and
ETH|tf1 = 2W / 1L / 8 SKIP -> the header must say 40 skipped.
"""
from __future__ import annotations

import json

from app.ledger import SettlementLedger


def _row(result: str, ts: float, tf: str) -> dict:
    return {"result": result, "ts": ts, "side": 1, "entry": 100.0,
            "symbol": "BTC", "tf": tf}


def _fixture(tmp_path) -> SettlementLedger:
    rows: dict[str, list[dict]] = {"BTC|tf2": [], "ETH|tf1": []}
    t = 1_797_000_000.0
    for i in range(6):
        rows["BTC|tf2"].append(_row("win", t + i, "tf2"))
        rows["BTC|tf2"].append(_row("loss", t + 100 + i, "tf2"))
    for i in range(32):
        # half abstain ("skip"), half barrier-less ("ungraded")
        res = "skip" if i % 2 == 0 else "ungraded"
        rows["BTC|tf2"].append(_row(res, t + 200 + i, "tf2"))
    for i in range(2):
        rows["ETH|tf1"].append(_row("win", t + 300 + i, "tf1"))
    rows["ETH|tf1"].append(_row("loss", t + 310, "tf1"))
    for i in range(8):
        rows["ETH|tf1"].append(_row("skip", t + 320 + i, "tf1"))
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"rows": rows, "outcomes": []}),
                    encoding="utf-8")
    return SettlementLedger(path=str(path))


def test_header_totals_report_40_skip_not_zero(tmp_path):
    led = _fixture(tmp_path)
    payload = led.api_payload(["BTC", "ETH"], ["tf1", "tf2"])
    t = payload["totals"]
    assert t["skip"] + t.get("ungraded", 0) == 40
    assert t["win"] == 8 and t["loss"] == 7
    # the per-asset SKIP column sums to the same header number
    per = payload["per"]
    assert sum(v["skipped"] for v in per.values()) == 40
    assert per["BTC|tf2"]["skipped"] == 32
    assert per["ETH|tf1"]["skipped"] == 8


def test_last_graded_never_names_an_ungraded_row(tmp_path):
    led = _fixture(tmp_path)
    payload = led.api_payload(["BTC", "ETH"], ["tf1", "tf2"])
    lg = payload["last_graded"]
    # newest GRADED row is ETH|tf1 loss at t+310 (the later skips are not
    # grades, so they must not be named here)
    assert lg["result"] == "loss"
    assert lg["symbol"] == "ETH" and lg["tf"] == "tf1"
    assert "UNGRADED" not in json.dumps(lg).upper()


def test_last_graded_is_empty_only_when_no_grade_exists(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({"rows": {"BTC|tf2": [
        _row("skip", 1.0, "tf2")]}, "outcomes": []}), encoding="utf-8")
    led = SettlementLedger(path=str(path))
    payload = led.api_payload(["BTC"], ["tf2"])
    assert payload["last_graded"] == {}
    assert payload["totals"]["skip"] == 1
