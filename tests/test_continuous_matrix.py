"""Part-1 contract: the 25-cell continuous non-abstaining WR matrix.

Three surfaces must stay the SAME artifact:

1. `backtest/results/wr_matrix.{md,json}` — the walk-forward OOS receipt
   (5 assets × 5 TFs, Abstention OFF, 0 skipped slots by construction);
2. `GET /api/continuous-matrix` — serves that JSON verbatim (never
   synthesised at request time);
3. the Dashboard (`#cm-dash`) and History (`#cm-hist`) heatmaps — one
   click per cell, switching the app to that (asset, TF).

The numbers are pinned against the receipt this branch ships so a silent
re-run drift or a fabricated 0.5 prior fails here.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ASSETS = ("BTC", "PAXG", "ETH", "BNB", "SOL")
TFS = ("tf1", "tf2", "tf3", "tf4", "tf5")
REQUIRED_COLS = ("Slots", "Abst", "WR @1:1", "WR @1.5:1", "WR @2:1",
                 "NetEV bp @1/1.5/2", "R*", "R/trade", "PF",
                 "MaxLosingStreak")


def _md() -> str:
    return (ROOT / "backtest" / "results" / "wr_matrix.md").read_text()


def _json() -> dict:
    return json.loads(
        (ROOT / "backtest" / "results" / "wr_matrix.json").read_text())


def test_wr_matrix_md_has_25_zero_abstention_rows() -> None:
    text = _md()
    for col in REQUIRED_COLS:
        assert col in text, f"missing column {col!r} in wr_matrix.md"
    rows = re.findall(
        r"^\|\s*(BTC|PAXG|ETH|BNB|SOL)\s*\|\s*(tf[1-5])\s*\|(.+)\|\s*$",
        text, re.MULTILINE)
    assert len(rows) == 25, f"expected 25 data rows, got {len(rows)}"
    cells = {(a, tf) for a, tf, _ in rows}
    assert cells == {(a, tf) for a in ASSETS for tf in TFS}
    for a, tf, rest in rows:
        fields = [f.strip() for f in rest.split("|")]
        # Slots | Abst | WR@1:1 | WR@1.5:1 | WR@2:1 | NetEV | R* | ...
        assert fields[1] == "0", (
            f"{a}/{tf} abstained ({fields[1]}) — the matrix is "
            "non-abstaining by construction")
        for wr in fields[2:5]:
            assert wr.endswith("%"), f"{a}/{tf} WR not a percent: {wr!r}"


def test_wr_matrix_json_matrix_summary_is_complete() -> None:
    data = _json()
    m = data["matrix"]
    assert sorted(m["assets"]) == sorted(ASSETS)
    assert sorted(m["tfs"]) == sorted(TFS)
    rows = m["rows"]
    assert len(rows) == 25
    assert {(r["asset"], r["tf"]) for r in rows} == {
        (a, tf) for a in ASSETS for tf in TFS}
    for r in rows:
        assert r["abst"] == 0, f"{r['asset']}/{r['tf']} abst != 0"
        assert r["slots"] > 0
        # honest measured probabilities, never a fake 0.5 prior
        for key in ("wr1", "wr15", "wr2"):
            assert 0.0 <= r[key] <= 1.0
            assert r[key] != 0.5 or r["slots"] < 5, (
                f"{r['asset']}/{r['tf']} {key} is exactly 0.5 — "
                "suspected placeholder prior")
        assert r["pf"] > 0 and r["streak"] >= 0
    all25 = m["all25"]
    assert all25["slots"] == 1025 and all25["abst"] == 0
    assert set(m["row_avgs"]) == set(ASSETS)
    assert set(m["col_avgs"]) == set(TFS)
    assert data["meta"]["train_frac"] == 0.6


def test_continuous_matrix_endpoint_serves_the_artifact() -> None:
    from app.main import continuous_matrix

    payload = asyncio.run(continuous_matrix())
    assert payload.get("ok") is True, payload.get("reason")
    assert len(payload["rows"]) == 25
    assert payload["all25"]["abst"] == 0
    assert payload["all25"]["slots"] == 1025
    # byte-identical numbers to the on-disk receipt
    on_disk = _json()["matrix"]
    assert payload["rows"] == on_disk["rows"]
    assert payload["all25"] == on_disk["all25"]


def test_live_settled_stats_block_is_honest_and_complete() -> None:
    """Part-1.4: the endpoint carries BOTH walk-forward OOS and this
    process's live settled stats for all 25 cells (abstention=false)."""
    from app.main import continuous_matrix

    payload = asyncio.run(continuous_matrix())
    live = payload.get("live")
    assert isinstance(live, dict), "live settled stats block missing"
    assert live.get("ok") is True, live.get("reason")
    assert live.get("abstention") is False
    cells = live.get("cells") or []
    assert len(cells) == 25
    assert {(c["asset"], c["tf"]) for c in cells} == {
        (a, tf) for a in ASSETS for tf in TFS}
    total = 0
    for c in cells:
        assert c["settled"] >= 0 and c["wins"] >= 0 and c["losses"] >= 0
        assert c["wins"] + c["losses"] == c["settled"]
        total += c["settled"]
        if c["settled"] == 0:
            assert c["wr"] is None, "an empty cell must not invent a rate"
        else:
            assert 0.0 <= c["wr"] <= 1.0
    assert live["settled_total"] == total
    # the History grid renders the block with 1-click cells
    js = (ROOT / "static" / "app.js").read_text()
    assert "_cmLiveHtml" in js and "LIVE settled" in js
    assert js.count("data-cm-sym") >= 2


def test_dashboard_and_history_render_the_grid_with_one_click_cells() -> None:
    html = (ROOT / "static" / "index.html").read_text()
    js = (ROOT / "static" / "app.js").read_text()
    assert 'id="cm-dash"' in html, "Dashboard heatmap mount missing"
    assert 'id="cm-hist"' in html, "History heatmap mount missing"
    assert "/api/continuous-matrix" in js
    for token in ("renderContinuousMatrix", "_cmGridHtml",
                  "data-cm-sym", "data-cm-tf"):
        assert token in js, f"heatmap token {token!r} missing from app.js"
    # 1-click switching: the delegated handler flips symbol + focus TF
    assert "setSymbol(sym)" in js and "setFocusTf(tf)" in js
    # color coding is metric-driven, not a constant
    assert "cm-hot" in js and "cm-warm" in js and "cm-cold" in js


def test_readme_carries_the_same_all25_receipt() -> None:
    readme = (ROOT / "README.md").read_text()
    assert "ALL25" in readme
    m = _json()["matrix"]["all25"]
    assert f"{round(m['wr1'] * 100, 1)} %" in readme, (
        "README ALL25 WR does not match wr_matrix.json")
    assert "+30.0 bp" in readme, "README ALL25 net EV drifted"
