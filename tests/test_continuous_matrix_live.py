"""Phase-1: live settled stats on GET /api/continuous-matrix (P-11).

The endpoint must serve BOTH halves the mandate asks for: the
walk-forward OOS artifact AND a `live` section carrying all 25
(asset, TF) cells aggregated from the prediction-lock journal. Every
number must be honest: n=0 reports null WR (never a fabricated 0 %),
pushes/ambiguous are excluded, net_bp uses the same per-lock fee model
as backtest.wr_matrix's net1 column, and the live half is served even
when the OOS artifact is missing.
"""
from fastapi.testclient import TestClient

from app import main
from app.config import SYMBOL_ORDER, TF_ORDER
from app.predlock import PredictionJournal

FEE = {"BTC": 12.0, "ETH": 12.0, "BNB": 14.0, "SOL": 14.0, "PAXG": 20.0}


def _get(client) -> dict:
    r = client.get("/api/continuous-matrix")
    assert r.status_code == 200, r.text
    return r.json()


def _cell(d: dict, asset: str, tf: str) -> dict:
    hits = [c for c in d["live"]["cells"]
            if c["asset"] == asset and c["tf"] == tf]
    assert len(hits) == 1, f"no unique live cell for {asset}|{tf}"
    return hits[0]


def _seed(j: PredictionJournal) -> PredictionJournal:
    """Deterministic pattern across three cells.

    BTC|tf1  → win, loss, loss  (n=3, wr 1/3, streak 2)
    ETH|tf2  → one win          (n=1, wr 1.0)
    SOL|tf5  → one OPEN lock    (n=0, open 1 — graded nothing yet)
    Windows are spaced ≥ the tf length so each seal lands in its own
    one-lock-per-window bucket.
    """
    t = 1_000_000.0
    for i, (sym, tf, minutes, created, price, tp, sl) in enumerate([
        ("BTC", "tf1", 40, t,         103.0, 102.0, 99.0),   # won
        ("BTC", "tf1", 40, t + 2400,  98.0,  102.0, 99.0),   # lost
        ("BTC", "tf1", 40, t + 4800,  98.0,  102.0, 99.0),   # lost
        ("ETH", "tf2", 60, t,         105.0, 104.0, 99.0),   # won
        ("SOL", "tf5", 360, t,        None,  103.0, 98.0),   # stays open
    ]):
        out = j.seal(sym, tf, direction=1, entry=100.0, tp=tp, sl=sl,
                     confidence=0.6, minutes=minutes, created_at=created)
        assert out["locked"], f"seal {i} refused: {out.get('why')}"
        if price is not None:
            settled = j.settle(sym, tf, price, now=created + 60)
            assert settled, f"settle {i} graded nothing"
    return j


def test_live_section_shape_and_oos_untouched(tmp_path, monkeypatch):
    """Endpoint carries live (25 cells, pooled all25, rule) beside OOS."""
    monkeypatch.setattr(main.engine, "predlocks",
                        _seed(PredictionJournal(str(tmp_path / "l.json"))))
    d = _get(TestClient(main.app))
    assert d["ok"] is True and d["rows"], "OOS half must stay intact"
    assert len(d["rows"]) == 25
    live = d["live"]
    assert live["assets"] == list(SYMBOL_ORDER)
    assert live["tfs"] == list(TF_ORDER)
    assert len(live["cells"]) == 25
    # the 25 cells cover exactly the cartesian product, no dupes/omissions
    keys = [(c["asset"], c["tf"]) for c in live["cells"]]
    assert keys == [(a, t) for a in SYMBOL_ORDER for t in TF_ORDER]
    assert live["rule"] and "tick_settle" in live["rule"]
    assert live["as_of"]
    # row/col/all aggregates exist for every axis label
    assert set(live["row_avgs"]) == set(SYMBOL_ORDER)
    assert set(live["col_avgs"]) == set(TF_ORDER)
    assert live["all25"]["n"] == 4


def test_live_cell_math_matches_journal(tmp_path, monkeypatch):
    """Cell WR / net_bp / streak come from the graded journal rows —
    net_bp is per-lock mean after the wr_matrix venue fee."""
    j = _seed(PredictionJournal(str(tmp_path / "l.json")))
    monkeypatch.setattr(main.engine, "predlocks", j)
    d = _get(TestClient(main.app))

    btc = _cell(d, "BTC", "tf1")
    assert (btc["n"], btc["wins"], btc["losses"]) == (3, 1, 2)
    assert btc["wr"] == round(1 / 3, 4)
    assert btc["streak"] == 2
    gross = [r["bps"] for r in j.rows
             if r["symbol"] == "BTC" and r["tf"] == "tf1"
             and r.get("outcome") in ("won", "lost")]
    assert len(gross) == 3
    assert btc["net_bp"] == round(
        (sum(gross) - FEE["BTC"] * 3) / 3, 1)

    eth = _cell(d, "ETH", "tf2")
    assert (eth["n"], eth["wins"], eth["wr"]) == (1, 1, 1.0)
    assert eth["streak"] == 0
    g = [r["bps"] for r in j.rows
         if r["symbol"] == "ETH" and r["tf"] == "tf2"]
    assert eth["net_bp"] == round((sum(g) - FEE["ETH"]) / 1, 1)

    # an open lock is counted as open, never as a graded outcome
    sol = _cell(d, "SOL", "tf5")
    assert sol["n"] == 0 and sol["wr"] is None
    assert sol["net_bp"] is None and sol["streak"] is None
    assert sol["open"] == 1

    all25 = d["live"]["all25"]
    assert all25["n"] == 4 and all25["wins"] == 2
    assert all25["wr"] == 0.5
    assert all25["streak"] == 2      # the BTC run, pooled seal order
    assert all25["open"] == 1
    # pooled net = total net / total n (per lock, fee-netted)
    exp_total = sum(
        r["bps"] - FEE[r["symbol"]] for r in j.rows
        if r.get("outcome") in ("won", "lost"))
    assert all25["net_bp"] == round(exp_total / 4, 1)


def test_live_empty_journal_is_honest_nulls(tmp_path, monkeypatch):
    """No graded locks → n=0 and null WR/net/streak everywhere. A fresh
    journal is an honest empty, never a fabricated 0 % cell."""
    monkeypatch.setattr(main.engine, "predlocks",
                        PredictionJournal(str(tmp_path / "empty.json")))
    d = _get(TestClient(main.app))
    assert d["ok"] is True
    live = d["live"]
    assert all(c["n"] == 0 for c in live["cells"])
    assert all(c["wr"] is None for c in live["cells"])
    assert all(c["net_bp"] is None for c in live["cells"])
    a = live["all25"]
    assert a["n"] == 0 and a["wr"] is None and a["net_bp"] is None
    assert a["streak"] is None


def test_live_served_even_without_oos_artifact(tmp_path, monkeypatch):
    """OOS artifact missing → ok:false, but the live half is still there
    (cwd-chdir makes backtest/results/wr_matrix.json unfindable)."""
    monkeypatch.setattr(main.engine, "predlocks",
                        _seed(PredictionJournal(str(tmp_path / "l.json"))))
    monkeypatch.chdir(tmp_path)
    d = _get(TestClient(main.app))
    assert d["ok"] is False and d["reason"]
    assert len(d["live"]["cells"]) == 25
    assert _cell(d, "BTC", "tf1")["n"] == 3


def test_dashboard_renders_live_grids():
    """UI pin: both tabs render the LIVE settled grids beside the OOS
    ones, and every live cell keeps the 1-click data-cm-sym switch."""
    with open("static/app.js", encoding="utf-8") as fh:
        src = fh.read()
    # Dashboard: live WR grid + OOS grid share the same block
    assert "LIVE settled — WR%" in src
    # History: live W/L, net bp and streak blocks
    assert "LIVE settled — W/L (graded locks)" in src
    assert "LIVE settled — Net bp per lock after fees" in src
    assert "LIVE settled — Max losing streak (seal order)" in src
    # the live payload is read from the endpoint response
    assert "m.live" in src and "live.cells" in src
    # grids are built through _cmGridHtml → data-cm-sym cells → 1-click
    assert src.index("LIVE settled — WR%") > src.index("function _cmGridHtml")
