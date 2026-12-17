"""Part-1 contract — the LIVE half of the 25-cell continuous matrix.

`GET /api/continuous-matrix` used to serve only the walk-forward
artifact, so the board could say how a cell did in the research replay
but not how it is doing now. `engine_continuous.live_matrix_block` adds
the ledger half: per (asset, tf) settled count, wins/losses, win rate,
net bp, longest losing streak and open locks — measured from sealed
prediction locks only, never borrowed from the replay.

Every assertion here is about honesty rather than arithmetic alone: an
unsettled cell must report ``None`` (the UI prints —), ambiguous and
push rows must stay out of the win rate, and the aggregate must not
average cells that have no measurement.
"""
from __future__ import annotations

from types import SimpleNamespace

from app import engine_continuous as ec
from app.config import SYMBOL_ORDER, TF_ORDER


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


def test_every_cell_is_present_even_with_no_ledger():
    block = ec.live_matrix_block(_engine([]))
    assert block["ok"] is True
    assert block["abstention"] is False
    assert block["assets"] == list(SYMBOL_ORDER)
    assert block["tfs"] == list(TF_ORDER)
    # 5 assets x 5 timeframes, always rendered
    assert len(block["cells"]) == len(SYMBOL_ORDER) * len(TF_ORDER)
    for cell in block["cells"].values():
        assert cell["settled"] == 0
        assert cell["wr"] is None            # — on the board, never 0 %
        assert cell["net_bp"] is None
        assert cell["streak"] is None
        assert cell["abst"] == 0
    assert block["all25"]["settled"] == 0
    assert block["all25"]["wr"] is None
    assert block["measured_cells"] == 0


def test_settled_rows_drive_wr_and_net_bp():
    rows = [
        _lock("BTC", "tf1", "won", bps=24.0, ts=100.0),
        _lock("BTC", "tf1", "won", bps=26.0, ts=200.0),
        _lock("BTC", "tf1", "lost", bps=-12.0, ts=300.0),
        _lock("ETH", "tf3", "lost", bps=-14.0, ts=400.0),
    ]
    block = ec.live_matrix_block(_engine(rows))
    cell = block["cells"]["BTC|tf1"]
    assert cell["settled"] == 3
    assert cell["wins"] == 2 and cell["losses"] == 1
    assert cell["wr"] == 0.6667
    assert cell["net_bp"] == 12.67          # (24 + 26 - 12) / 3
    assert cell["streak"] == 1
    assert block["all25"]["settled"] == 4
    assert block["all25"]["wins"] == 2
    assert block["all25"]["wr"] == 0.5
    # ETH|tf3 settles too; untouched cells stay unmeasured
    assert block["cells"]["ETH|tf3"]["wr"] == 0.0
    assert block["cells"]["SOL|tf5"]["wr"] is None
    assert block["measured_cells"] == 2


def test_open_and_ambiguous_rows_never_enter_the_win_rate():
    rows = [
        _lock("BNB", "tf2", None, bps=0.0, ts=10.0, status="open"),
        _lock("BNB", "tf2", "ambiguous", bps=0.0, ts=20.0, status="settled"),
        _lock("BNB", "tf2", "won", bps=30.0, ts=30.0),
    ]
    block = ec.live_matrix_block(_engine(rows))
    cell = block["cells"]["BNB|tf2"]
    assert cell["settled"] == 1
    assert cell["wr"] == 1.0
    assert cell["open"] == 1
    assert cell["ambiguous"] == 1
    assert block["open_locks"] == 1
    assert block["all25"]["wr"] == 1.0


def test_longest_losing_streak_is_settlement_ordered():
    outcomes = ["lost", "lost", "lost", "won", "lost", "lost"]
    rows = [_lock("PAXG", "tf4", o, ts=1000.0 + i)
            for i, o in enumerate(outcomes)]
    block = ec.live_matrix_block(_engine(rows))
    assert block["cells"]["PAXG|tf4"]["streak"] == 3


def test_averages_only_cover_measured_cells():
    rows = [
        _lock("BTC", "tf1", "won", ts=100.0),
        _lock("BTC", "tf2", "lost", ts=200.0),
        _lock("SOL", "tf1", "won", ts=300.0),
    ]
    block = ec.live_matrix_block(_engine(rows))
    # BTC row average = mean(1.0, 0.0) over its two measured cells only
    assert block["row_avgs"]["BTC"]["wr"] == 0.5
    assert block["row_avgs"]["BTC"]["settled"] == 2
    # ETH measured nothing at all -> None, never 0
    assert block["row_avgs"]["ETH"]["wr"] is None
    assert block["col_avgs"]["tf1"]["wr"] == 1.0
    assert block["col_avgs"]["tf5"]["wr"] is None
    assert "settled=0 shows —" in block["note"]


def test_unknown_symbol_or_tf_rows_are_ignored():
    rows = [_lock("DOGE", "tf1", "won"), _lock("BTC", "tf9", "won")]
    block = ec.live_matrix_block(_engine(rows))
    assert block["all25"]["settled"] == 0
    assert block["measured_cells"] == 0
