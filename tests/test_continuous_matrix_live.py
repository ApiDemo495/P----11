"""Unified contract — the LIVE half of the 25-cell continuous matrix.

`GET /api/continuous-matrix` serves BOTH halves the mandate asks for:
the walk-forward OOS artifact AND a `live` section aggregated from the
sealed prediction journal by `engine_continuous.live_matrix_block` (the
clean modular boundary both source branches converged on).

Every number must be honest:

* all 25 (asset, TF) cells always present; n=0 reports ``wr = None``
  (the board prints n/a — never a fabricated 0 %),
* pushes/ambiguous/open locks never enter the win rate,
* ``net_bp`` uses the SAME per-lock venue fee model as
  ``backtest.wr_matrix``'s net1 column (``ROUND_TRIP_BPS`` — the
  journal's raw ``bps`` is a price move, the fee is subtracted),
* row/col/ALL25 summaries are pooled PER LOCK (unequal live n makes
  pooling the honest aggregate), with streak over seal order,
* the live half is served even when the OOS artifact is missing,
* cells carry BOTH names for the same count: ``n`` (mandate) and
  ``settled`` (the board's pinned field).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import engine_continuous as ec
from app import main
from app.config import SYMBOL_ORDER, TF_ORDER
from app.predlock import PredictionJournal
from backtest.data import ROUND_TRIP_BPS

ROOT = Path(__file__).resolve().parent.parent
FEE = dict(ROUND_TRIP_BPS)          # BTC 12 · ETH 12 · BNB 14 · SOL 14 · PAXG 20


# ── block-level fixtures (fast, no HTTP) ──────────────────────────────
class _Journal:
    """Minimal stand-in for PredictionJournal (only `.rows` is read)."""

    def __init__(self, rows):
        self.rows = list(rows)


def _engine(rows):
    return SimpleNamespace(predlocks=_Journal(rows))


def _lock(sym, tf, outcome=None, bps=10.0, ts=1_700_000_000.0,
          status="settled", lid=None):
    return {"id": lid or f"{sym}-{tf}-{ts}-{outcome}",
            "symbol": sym, "tf": tf, "direction": 1,
            "entry": 100.0, "tp": 120.0, "sl": 90.0,
            "outcome": outcome, "bps": bps, "status": status,
            "created_at": ts, "settled_at": ts + 60 if outcome else None}


# ── 1. shape: every cell present, honest nulls on an empty journal ────
def test_every_cell_is_present_even_with_no_journal():
    block = ec.live_matrix_block(_engine([]))
    assert block["ok"] is True
    assert block["abstention"] is False
    assert block["assets"] == list(SYMBOL_ORDER)
    assert block["tfs"] == list(TF_ORDER)
    assert len(block["cells"]) == len(SYMBOL_ORDER) * len(TF_ORDER)
    keys = [(c["asset"], c["tf"]) for c in block["cells"]]
    assert keys == [(a, t) for a in SYMBOL_ORDER for t in TF_ORDER]
    for cell in block["cells"]:
        assert cell["n"] == 0 and cell["settled"] == 0
        assert cell["wr"] is None            # n/a on the board, never 0 %
        assert cell["net_bp"] is None
        assert cell["streak"] is None
        assert cell["open"] == 0 and cell["abst"] == 0
    assert block["all25"]["n"] == 0
    assert block["all25"]["wr"] is None
    assert block["all25"]["net_bp"] is None
    assert block["settled_total"] == 0
    assert block["measured_cells"] == 0
    assert block["rule"] and "tick_settle" in block["rule"]
    assert block["as_of"] and block["note"]


# ── 2. cell math: wins, fee-netted net_bp, seal-ordered streak ────────
def test_settled_rows_drive_wr_net_bp_and_streak():
    rows = [
        _lock("BTC", "tf1", "won", bps=24.0, ts=100.0),
        _lock("BTC", "tf1", "won", bps=26.0, ts=200.0),
        _lock("BTC", "tf1", "lost", bps=-12.0, ts=300.0),
        _lock("ETH", "tf3", "lost", bps=-14.0, ts=400.0),
        _lock("BNB", "tf2", None, bps=0.0, ts=500.0, status="open"),
    ]
    block = ec.live_matrix_block(_engine(rows))
    btc = next(c for c in block["cells"]
               if c["asset"] == "BTC" and c["tf"] == "tf1")
    assert (btc["n"], btc["settled"]) == (3, 3)
    assert btc["wins"] == 2 and btc["losses"] == 1
    assert btc["wr"] == 0.6667
    # net = mean gross bps AFTER the same venue fee as wr_matrix
    assert btc["net_bp"] == round((24 + 26 - 12 - FEE["BTC"] * 3) / 3, 1)
    assert btc["streak"] == 1
    assert btc["open"] == 0
    # ETH settles too; untouched cells stay unmeasured
    eth = next(c for c in block["cells"]
               if c["asset"] == "ETH" and c["tf"] == "tf3")
    assert eth["wr"] == 0.0 and eth["n"] == 1
    sol = next(c for c in block["cells"]
               if c["asset"] == "SOL" and c["tf"] == "tf5")
    assert sol["wr"] is None and sol["n"] == 0
    bnb = next(c for c in block["cells"]
               if c["asset"] == "BNB" and c["tf"] == "tf2")
    assert bnb["n"] == 0 and bnb["open"] == 1
    assert block["measured_cells"] == 2
    assert block["open_locks"] == 1
    # pooled ALL25: 4 graded, 2 wins, fee-netted mean, seal-order streak
    all25 = block["all25"]
    assert all25["n"] == 4 and all25["wins"] == 2 and all25["wr"] == 0.5
    gross = 24 + 26 - 12 - 14
    fee_total = FEE["BTC"] * 3 + FEE["ETH"]
    assert all25["net_bp"] == round((gross - fee_total) / 4, 1)
    assert all25["streak"] == 2          # BTC's two losses, journal order
    assert all25["open"] == 1
    assert block["settled_total"] == 4


def test_longest_losing_streak_is_seal_ordered():
    outcomes = ["lost", "lost", "lost", "won", "lost", "lost"]
    rows = [_lock("PAXG", "tf4", o, ts=1000.0 + i)
            for i, o in enumerate(outcomes)]
    block = ec.live_matrix_block(_engine(rows))
    cell = next(c for c in block["cells"]
                if c["asset"] == "PAXG" and c["tf"] == "tf4")
    assert cell["streak"] == 3
    assert block["all25"]["streak"] == 3


def test_open_and_ambiguous_rows_never_enter_the_win_rate():
    rows = [
        _lock("BNB", "tf2", None, bps=0.0, ts=10.0, status="open"),
        _lock("BNB", "tf2", "ambiguous", bps=0.0, ts=20.0),
        _lock("BNB", "tf2", "won", bps=30.0, ts=30.0),
    ]
    block = ec.live_matrix_block(_engine(rows))
    cell = next(c for c in block["cells"]
                if c["asset"] == "BNB" and c["tf"] == "tf2")
    assert cell["n"] == 1 and cell["wr"] == 1.0
    assert cell["open"] == 1
    assert cell["ambiguous"] == 1
    assert block["open_locks"] == 1
    assert block["all25"]["wr"] == 1.0
    # fee still charged on the single graded lock
    assert cell["net_bp"] == round((30 - FEE["BNB"]) / 1, 1)


def test_row_and_col_averages_are_pooled_per_lock():
    rows = [
        _lock("BTC", "tf1", "won", bps=12.0, ts=100.0),
        _lock("BTC", "tf2", "lost", bps=-12.0, ts=200.0),
        _lock("SOL", "tf1", "won", bps=14.0, ts=300.0),
    ]
    block = ec.live_matrix_block(_engine(rows))
    # BTC row: pooled per lock = 1 win / 2 graded
    btc = block["row_avgs"]["BTC"]
    assert btc["n"] == 2 and btc["wins"] == 1 and btc["wr"] == 0.5
    # ETH measured nothing at all → None, never 0
    assert block["row_avgs"]["ETH"]["wr"] is None
    assert block["row_avgs"]["ETH"]["n"] == 0
    # tf1 column: two locks, both wins → 1.0
    assert block["col_avgs"]["tf1"]["n"] == 2
    assert block["col_avgs"]["tf1"]["wr"] == 1.0
    assert block["col_avgs"]["tf5"]["wr"] is None
    assert "settled=0 shows" in block["note"]


def test_unknown_symbol_or_tf_rows_are_ignored():
    rows = [_lock("DOGE", "tf1", "won"), _lock("BTC", "tf9", "won")]
    block = ec.live_matrix_block(_engine(rows))
    assert block["all25"]["n"] == 0
    assert block["measured_cells"] == 0


# ── 3. endpoint integration (TestClient) ──────────────────────────────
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


def test_endpoint_serves_both_oos_and_live_halves(tmp_path, monkeypatch):
    monkeypatch.setattr(main.engine, "predlocks",
                        _seed(PredictionJournal(str(tmp_path / "l.json"))))
    d = _get(TestClient(main.app))
    assert d["ok"] is True and d["rows"], "OOS half must stay intact"
    assert len(d["rows"]) == 25
    live = d["live"]
    assert live["ok"] is True and live["abstention"] is False
    assert live["assets"] == list(SYMBOL_ORDER)
    assert live["tfs"] == list(TF_ORDER)
    assert len(live["cells"]) == 25
    # the 25 cells cover exactly the cartesian product, no dupes/omissions
    keys = [(c["asset"], c["tf"]) for c in live["cells"]]
    assert keys == [(a, t) for a in SYMBOL_ORDER for t in TF_ORDER]
    # both field names for the same count ride on every cell
    assert all(c["n"] == c["settled"] for c in live["cells"])
    assert live["rule"] and "tick_settle" in live["rule"]
    assert live["as_of"]
    assert set(live["row_avgs"]) == set(SYMBOL_ORDER)
    assert set(live["col_avgs"]) == set(TF_ORDER)
    assert live["all25"]["n"] == 4
    assert live["settled_total"] == 4


def test_live_cell_math_matches_journal_with_fee_model(tmp_path, monkeypatch):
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
    # pooled net = total net / total n (per lock, fee-netted, raw sums)
    exp_total = sum(
        r["bps"] - FEE[r["symbol"]] for r in j.rows
        if r.get("outcome") in ("won", "lost"))
    assert all25["net_bp"] == round(exp_total / 4, 1)


def test_live_empty_journal_is_honest_nulls(tmp_path, monkeypatch):
    monkeypatch.setattr(main.engine, "predlocks",
                        PredictionJournal(str(tmp_path / "empty.json")))
    d = _get(TestClient(main.app))
    assert d["ok"] is True
    live = d["live"]
    assert live["ok"] is True
    assert all(c["n"] == 0 for c in live["cells"])
    assert all(c["wr"] is None for c in live["cells"])
    assert all(c["net_bp"] is None for c in live["cells"])
    a = live["all25"]
    assert a["n"] == 0 and a["wr"] is None and a["net_bp"] is None
    assert a["streak"] is None
    assert live["settled_total"] == 0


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


# ── 4. UI pins: Dashboard + History both render the live grids ────────
def test_dashboard_and_history_render_the_live_grid():
    src = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    # the renderer exists and reads the endpoint payload
    assert "function _cmLiveHtml" in src
    assert "m.live" in src and "live.cells" in src
    # BOTH tabs call it: Dashboard (#cm-dash) and History (#cm-hist)
    assert src.count("_cmLiveHtml(m)") >= 2, "both tabs must render it"
    assert "LIVE settled" in src
    # 1-click cell switch: live cells carry the same data-cm-sym pins
    assert src.count("data-cm-sym") >= 2
    # pooled footer comes from the endpoint's summaries, not re-derived
    assert "live.all25" in src and "row_avgs" in src
    # an OOS-artifact outage still shows the live half (graceful path)
    assert "showing LIVE settled only" in src
