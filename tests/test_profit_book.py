"""Profit-mandate book: artifact integrity, endpoint honesty, and the
two data-layer bugs that silently made earlier runs wrong.

Pins (protocol v3, 2026-12-07):
  * grid runs to max(end) — the Oct-Dec 2026 bear is inside the OOS
    window (earlier runs truncated the universe at PAXG's tape end and
    walked an OOS that stopped2 months before the crash);
  * PAXG delists at its last real close instead of freezing everyone;
  * trailing_sma computes inside the listed span only (the naive cumsum
    NaN-poisoning bug made every late-listed asset invisible to the
    trend filter);
  * IS selection = bear-survivability filter (maxDD >= -60%) then IS
    Sharpe; EW buy&hold is benchmark, never a candidate;
  * verdict: OOS net-positive, CAGR-positive AND beats EW — all three
    after 30 bps RT fees and 31.2% Indian VDA tax.
"""
import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "backtest", "results", "profit_book.json")


# ── artifact integrity ──────────────────────────────────────────────────

@pytest.fixture(scope="module")
def book():
    if not os.path.exists(ART):
        pytest.skip("profit_book.json not generated in this checkout")
    with open(ART, encoding="utf-8") as f:
        return json.load(f)


def test_verdict_all_three_gates_true(book):
    v = book["verdict"]
    assert v["oos_net_positive"] is True
    assert v["oos_cagr_positive"] is True
    assert v["oos_beats_ew"] is True


def test_oos_is_net_positive_after_everything(book):
    oos = book["oos"]
    # headline number: after 30 bps RT fees AND 31.2% VDA tax on every
    # realised gain, plus full-liquidation tax on unrealised gains
    assert oos["net_liquidation_x"] > 1.0
    assert oos["cagr"] > 0
    assert oos["start"] < oos["end"]


def test_oos_window_includes_the_2026_crash(book):
    # the whole point of the max(end) grid fix: the OOS walk must reach
    # the tape's last day (2026-12-05), not stop at PAXG's 2026-09-30
    assert book["oos"]["end"] >= "2026-12-01"
    # and EW buy&hold — which rode the crash — must be in the record
    ew = book["oos_ew_benchmark"]
    assert ew["net_liquidation_x"] < 1.0          # crashed, honestly shown
    assert book["oos"]["net_liquidation_x"] > ew["net_liquidation_x"]


def test_selection_is_is_only_and_excludes_the_benchmark(book):
    assert book["selected"]["mode"] != "ew"
    # IS window strictly before OOS window (chronological honesty)
    assert book["is"]["end"] < book["oos"]["start"]
    # selected config must be one of the IS-scored candidates
    sel = book["selected"]
    assert any(
        c["mode"] == sel["mode"] and c["sma"] == sel.get("sma_w", c["sma"])
        and c["vol_target"] == sel["vol_target"]
        for c in book["candidates_is"]
    ), "selected config missing from IS candidate table"


def test_bear_survivability_filter_was_applied(book):
    # every IS-scored candidate the filter let through has maxDD >= -60%;
    # the selected one must be among them (looser thresholds pick
    # unlevered trend-200, tighter pick nothing — see disclosures)
    assert book["is"]["maxdd"] >= -0.60
    survivors = [c for c in book["candidates_is"] if c["maxdd"] >= -0.60]
    assert 1 <= len(survivors) < len(book["candidates_is"])


def test_costs_are_charged_not_waived(book):
    c = book["costs"]
    assert c["fee_rt_bps"] >= 30.0            # retail taker, not venue
    assert abs(c["vda_tax_rate"] - 0.312) < 1e-9   # 30% + 4% cess
    # fees and realised tax were actually paid on the OOS walk
    assert book["oos"]["fees_paid"] > 0
    assert book["oos"]["tax_paid_realised"] > 0


def test_disclosures_include_protocol_history(book):
    disc = " ".join(book["disclosures"]).lower()
    for needle in ("survivorship", "115bbh", "protocol history",
                   "grid uses max(end)", "benchmark"):
        assert needle in disc, f"missing disclosure: {needle}"


def test_full_sample_runs_to_tape_end(book):
    assert book["full_sample"]["end"] >= "2026-12-01"
    assert book["full_sample"]["net_liquidation_x"] > 1.0


# ── endpoint honesty ────────────────────────────────────────────────────

def test_profit_book_endpoint_serves_artifact():
    from app.main import profit_book
    import conftest
    d = conftest.run_sync(profit_book())
    if not os.path.exists(ART):
        assert d["ok"] is False and "no profit_book run artifact" in d["reason"]
        return
    assert d["ok"] is True
    assert d["artifact"].endswith("profit_book.json")
    assert d["verdict"]["oos_net_positive"] is True
    assert d["oos"]["net_liquidation_x"] > 1.0
    assert d["disclosures"], "disclosures must travel with the numbers"


def test_profit_book_endpoint_empty_state_is_honest(tmp_path, monkeypatch):
    from app.main import profit_book          # import BEFORE chdir
    monkeypatch.chdir(tmp_path)               # no backtest/ here
    import conftest
    d = conftest.run_sync(profit_book())
    assert d["ok"] is False and "no profit_book run artifact" in d["reason"]
    assert d["looked_for"] == [os.path.join("backtest", "results",
                                            "profit_book.json")]


# ── data-layer guards (the bugs that made earlier runs wrong) ──────────

def test_trailing_sma_survives_leading_nan():
    sys_path_done = False
    import sys
    if "backtest" not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "backtest"))
        sys_path_done = True
    import profit_book as pb
    c = np.array([np.nan] * 60 + [float(x) for x in range(1, 41)])  # lists day 60
    sma = pb.trailing_sma(c, 20)
    assert np.isnan(sma[:60]).all(), "no signal before listing"
    # first finite SMA = mean of first 20 real closes (1..20) = 10.5
    assert sma[79] == pytest.approx(10.5)
    # ...and NaN must NOT poison the whole series (the cumsum bug)
    assert np.isfinite(sma[79:]).all()
    if sys_path_done:
        sys.path.remove(os.path.join(ROOT, "backtest"))


def _missing_daily_tapes() -> list[str]:
    import sys
    if "backtest" not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "backtest"))
    import profit_book as pb
    cache = os.path.join(ROOT, "backtest", "cache")
    return [f"{s}_1d.csv" for s in pb.SYMS
            if not os.path.exists(os.path.join(cache, f"{s}_1d.csv"))]


def test_universe_grid_reaches_max_end_and_paxg_delists():
    missing = _missing_daily_tapes()
    if missing:
        pytest.skip(f"daily tapes absent: {', '.join(missing[:3])}"
                    + (f" (+{len(missing) - 3})" if len(missing) > 3 else ""))
    import profit_book as pb
    names, grid, close, listed, last_close = pb.build_universe()
    end = np.datetime64(int(grid[-1]), "D")
    assert str(end) >= "2026-12-01", (
        f"grid ends {end} — must use max(end), not min(end): truncating at "
        "PAXG's tape hid the Oct-Dec 2026 bear from the OOS walk")
    i = names.index("PAXG")
    paxg_last = np.datetime64(int(grid[np.where(listed[i])[0][-1]]), "D")
    assert str(paxg_last) == "2026-09-30"
    # PAXG is unlisted after its tape ends (no stale forward-fill carry)
    assert not listed[i, -1]
    # every other tape runs to the grid end
    j = names.index("BTC")
    assert listed[j, -1]


# ── live "hold now" signal (wired into /api/profit-book) ───────────────

def test_live_position_signal_from_endpoint():
    from app.main import profit_book
    import conftest
    if not os.path.exists(ART):
        pytest.skip("profit_book.json not generated in this checkout")
    missing = _missing_daily_tapes()
    if missing:
        pytest.skip(f"daily tapes absent: {', '.join(missing[:3])}"
                    + (f" (+{len(missing) - 3})" if len(missing) > 3 else ""))
    d = conftest.run_sync(profit_book())
    assert "position_error" not in d, d.get("position_error")
    p = d["position"]
    assert p["action"] in ("CASH", "HOLD")
    assert p["decided_at"] < p["as_of"]            # signal strictly past
    assert p["effective_from"] <= p["as_of"]       # fill already happened
    total = sum(h["weight"] for h in p["holdings"])
    assert abs(total - p["gross_weight"]) < 1e-6
    assert 0.0 <= total <= 1.0 + 1e-6
    assert (p["action"] == "CASH") == (total <= 1e-9)
    # tape-frozen pin: through the Oct–Dec 2026 crash the book sits in
    # cash — every listed asset below its 50-day line on 2026-11-30
    if p["as_of"] == "2026-12-05":
        assert p["decided_at"] == "2026-11-30"
        assert p["action"] == "CASH" and p["cash_weight"] == 1.0
        assert p["regime"] and not any(r["above"] for r in p["regime"])


def test_position_agrees_with_the_measured_oos_run():
    """Cross-check two code paths: run_book's loop (which produced the
    OOS numbers) ends with net == total_x only when it liquidated to
    cash; position_from on the same tape must then also say CASH."""
    if not os.path.exists(ART):
        pytest.skip("profit_book.json not generated in this checkout")
    missing = _missing_daily_tapes()
    if missing:
        pytest.skip(f"daily tapes absent: {', '.join(missing[:3])}"
                    + (f" (+{len(missing) - 3})" if len(missing) > 3 else ""))
    with open(ART, encoding="utf-8") as f:
        d = json.load(f)
    oos = d["oos"]
    p = d.get("position")
    if not p:
        pytest.skip("artifact carries no position")
    if oos["net_liquidation_x"] == oos["total_x"] and p["as_of"] == oos["end"]:
        assert p["action"] == "CASH", (
            "run_book ended flat but the live signal holds something — "
            "the two decision paths diverged")


def test_oos_numbers_pinned_for_this_tape():
    """Behaviour-preserving pin for protocol v4 on this exact tape:
    selected combo sma50/lb90/k3/vt0.4 — OOS 1.8552x (first walk),
    with the v3 rule's pick recorded as reference (1.3875x)."""
    if not os.path.exists(ART):
        pytest.skip("profit_book.json not generated in this checkout")
    with open(ART, encoding="utf-8") as f:
        d = json.load(f)
    if d["oos"]["end"] != "2026-12-05":
        pytest.skip("tape extended past the pinned window")
    assert d["oos"]["net_liquidation_x"] == pytest.approx(1.8552, abs=1e-3)
    assert d["is"]["net_liquidation_x"] == pytest.approx(3.446, abs=1e-3)
    assert d["oos_ew_benchmark"]["net_liquidation_x"] == pytest.approx(
        0.8997, abs=1e-3)
    # the previously deployed (v3-rule) config, same window — kept in
    # the artifact so the comparison is explicit, not implied
    ref = d.get("reference_v3_oos")
    assert ref, "reference_v3_oos must record the known v3 OOS walk"
    assert ref["net_liquidation_x"] == pytest.approx(1.3875, abs=1e-3)


def test_hit_rates_present_and_sane():
    """The book's honest win rate: % of month-bounded periods (and
    days) with positive return, for IS/OOS/full and the EW benchmark."""
    if not os.path.exists(ART):
        pytest.skip("profit_book.json not generated in this checkout")
    with open(ART, encoding="utf-8") as f:
        d = json.load(f)
    for k in ("is", "oos", "full_sample", "oos_ew_benchmark"):
        h = d[k]["hits"]
        assert h["periods"] > 0, k
        assert 0 <= h["periods_pos"] <= h["periods"]
        assert 0.0 <= h["period_hit_pct"] <= 100.0
        assert h["days"] > 0 and 0.0 <= h["day_hit_pct"] <= 100.0
    # tape-frozen pins (protocol v4): selected combo hit 46.2% (18/39),
    # v3 reference 51.3% (20/39), EW 48.7% (19/39) — all within one or
    # two months of each other (binomial noise at n=39); the
    # statistically meaningful gap is NET: 1.855x vs 1.387x vs 0.900x
    if d["oos"]["end"] == "2026-12-05":
        assert d["oos"]["hits"]["period_hit_pct"] == pytest.approx(
            46.2, abs=0.2)
        assert d["oos"]["hits"]["periods_pos"] == 18
        ref = d.get("reference_v3_oos") or {}
        assert ref.get("hits", {}).get("period_hit_pct") == pytest.approx(
            51.3, abs=0.2)
        assert d["oos_ew_benchmark"]["hits"]["period_hit_pct"] == (
            pytest.approx(48.7, abs=0.2))
