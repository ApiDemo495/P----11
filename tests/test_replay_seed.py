"""Replay-seeded grading buckets: hydrated-cache walk-forward rows are
tagged and SEPARATE from live-settled rows (fusion never reads them)."""
from __future__ import annotations

from app.forward import ForwardTables


def test_record_replay_isolated_from_live_rows(tmp_path):
    path = str(tmp_path / "forward.json")
    t = ForwardTables(path)
    t.record("BTC", "tf2", {1: 0.4, 2: -0.2, 20: 0.9}, 100.0, 101.0,
             record_id="live-1", persist=False)
    live_rows = {k: dict(v) for k, v in t.rows.items()}
    t.record_replay("BTC", "tf2", {1: 0.4, 2: -0.2, 20: 0.9}, 100.0, 99.0,
                    record_id="rep-1", persist=False)
    # live rows byte-identical — the replay DOWN outcome moved nothing
    assert {k: dict(v) for k, v in t.rows.items()} == live_rows
    # replay rows exist with their own counts
    assert t.rows_replay[(1, "BTC", "tf2", 0.5)]["n"] == 1
    assert t.rows_replay[(1, "BTC", "tf2", 0.5)]["up"] == 0
    # idempotent
    assert t.record_replay("BTC", "tf2", {1: 0.4}, 100.0, 99.0,
                           record_id="rep-1", persist=False) == 0
    assert t.rows_replay[(1, "BTC", "tf2", 0.5)]["n"] == 1
    # payload tags both sets; fusion inputs untouched
    p = t.payload()
    assert p["buckets"]["F1 BTC tf2"][0]["src"] == "live-settled"
    rep = p["buckets_rep"]["F1 BTC tf2"][0]
    assert rep["src"] == "replay-seeded"
    assert rep["n"] == 1 and rep["up"] == 0
    # DRHE (fid 20) excluded from BOTH stores
    assert all(k[0] != 20 for k in t.rows_replay)


def test_record_replay_persists_and_reloads(tmp_path):
    path = str(tmp_path / "forward.json")
    t = ForwardTables(path)
    t.record_replay("ETH", "tf3", {3: -0.7}, 200.0, 198.0, record_id="r1")
    t2 = ForwardTables(path)
    assert t2.rows_replay[(3, "ETH", "tf3", -0.5)] == {"n": 1, "up": 0}
    assert "r1" in t2._replay_ids
    assert t2.rows == {}                      # live store still empty


def test_seed_replay_buckets_walks_cache_without_future_leakage(
        tmp_path, monkeypatch):
    import types

    import app.price_action as pa
    from app import history_seed as hs

    # 400 synthetic hourly bars, upward drift with deterministic wiggle
    n = 400
    bars = []
    p = 100.0
    for i in range(n):
        p *= 1.0 + (0.001 if i % 3 else -0.0004)
        bars.append({"t": 1_700_000_000 + i * 3600,
                     "o": p, "h": p * 1.001, "l": p * 0.999,
                     "c": p, "v": 10.0 + (i % 7)})
    monkeypatch.setattr(pa, "_cache_csv", lambda sym, tf: list(bars))

    class _Fwd:
        def __init__(self):
            self.calls = []

        def record_replay(self, sym, tf, fv, entry, settle,
                          record_id=None, persist=True):
            self.calls.append((sym, tf, entry, settle, record_id))
            return len(fv)

        def save(self):
            pass

    class _Hist:
        def ring(self, key, maxlen):
            return []

        def tf_key(self, s, tf, name):
            return f"{s}|{tf}|{name}"

    eng = types.SimpleNamespace(forward=_Fwd(), hist=_Hist())
    out = hs.seed_replay_buckets(eng, symbols=("BTC",),
                                tfs=("tf2", "tf5"), window=50, stride=25)
    assert out["state"] == "done"
    assert out["settled"] == len(eng.forward.calls) > 0
    for sym, tf, entry, settle, rid in eng.forward.calls:
        assert rid.startswith("rep:BTC:")
        # the settle price is a close that exists in the file at/after the
        # anchor's horizon — never a future-leaking value
        anchor_t = int(rid.rsplit(":", 1)[1])
        anchor_i = (anchor_t - bars[0]["t"]) // 3600
        h = hs.REPLAY_HORIZON_BARS[tf]
        i = int(h)
        f = h - i
        expect = bars[anchor_i + i]["c"] * (1 - f) + bars[anchor_i + i + 1]["c"] * f
        assert settle == expect
        assert entry == bars[anchor_i]["c"]
