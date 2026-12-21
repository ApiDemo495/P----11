"""P3 live-learning fan-out + genesis boot grading (user order 2026-12).

* warm-seeded windows (warm_history / seed_history) feed the online NN
  and the per-trade brain mutator — GEN/MUT/ONLINE_UPDATES are real from
  boot, at a capped cost;
* a window-lock settle consumes the sealed 24-dim feature stash and
  passes p_hat, so rolling WR / loss EMA / attributions populate there
  too;
* genesis walk-forward runs at boot vs the kline cache: HIT/IC/STAB/
  TURN/n per domain, candidate → ACTIVE on the OOS rule, net-negative
  actives retired with an autopsy.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


# ── warm-window learner fan-out ───────────────────────────────────────
def test_warm_history_fans_graded_windows_into_live_learners(monkeypatch):
    import app.brain as B
    import app.learning as L
    from app.warmup import warm_history
    from tests.test_engine import _boot, make_engine, run

    # opt in: the fan-out is hermetic under pytest by default
    monkeypatch.setenv("P11_LEARNER_FANOUT", "1")
    # the persistent fanned-id list must not decide this count (a prior
    # run's ids would silently skip the fan-out and flake the equality)
    import app.warmup as WU
    monkeypatch.setattr(WU, "_load_fanned_ids", lambda _p: [])
    monkeypatch.setattr(WU, "_save_fanned_ids", lambda _p, _ids: True)
    nn_calls: list[dict] = []
    mut_calls: list[dict] = []
    monkeypatch.setattr(
        L, "live_nn",
        lambda: SimpleNamespace(
            on_settle=lambda **kw: nn_calls.append(kw) or {"ok": True}))
    monkeypatch.setattr(
        B, "mutate_on_settle",
        lambda **kw: mut_calls.append(kw) or {"ok": True})

    eng, _f, _e = make_engine()
    run(_boot(eng))
    # SIM QUARANTINE (2026-12): the harness tape is synthetic, and a
    # synthetic grade must NOT teach the live learners. Relabel the tape
    # as REAL exchange bars so this test keeps proving the FAN-OUT
    # machinery; the quarantine itself is pinned by
    # tests/test_sim_quarantine.py (sim tape -> nn_updates == 0).
    for _st in eng.feed.states.values():
        _st.sources[:] = ["binance-rest"] * len(_st.sources)
    eng.feed.mode = "binance"
    info = warm_history(eng, hours=2)
    graded = int(info.get("graded") or 0)
    ff = info.get("learner_fanout") or {}
    if graded == 0:
        # nothing settled in this tape — the fan-out must then be silent
        assert ff.get("nn_updates") == 0 and not nn_calls
        return
    # every graded row (capped at 200) taught BOTH learners
    expect = min(graded, 200)
    assert ff.get("nn_updates") == expect
    assert ff.get("mutated") == expect
    assert len(nn_calls) == expect and len(mut_calls) == expect
    assert all("won" in c and "p_hat" in c for c in nn_calls)
    assert nn_calls[-1]["symbol"] and nn_calls[-1]["tf"]


def test_window_lock_settle_consumes_the_feature_stash():
    src = (ROOT / "app" / "engine.py").read_text()
    i = src.index("window-lock settlement fan-out")
    seg = src[max(0, i - 900):i]
    assert 'source="window_lock"' in seg
    assert "p_hat=(_wconf or None)" in seg
    assert '_nn_stash", None' in seg and ".pop((symbol, tf), None)" in seg


def test_seed_history_fans_out_too():
    src = (ROOT / "app" / "history_seed.py").read_text()
    assert "learner_fanout.append" in src
    assert "seed learner fan-out failed" in src
    assert 'from .learning import live_nn' in src


# ── genesis walk-forward at boot ──────────────────────────────────────
def test_boot_runs_genesis_walkforward_outside_pytest():
    src = (ROOT / "app" / "main.py").read_text()
    assert "evaluate_pool_walkforward" in src
    assert 'PYTEST_CURRENT_TEST' in src          # suite boots stay fast
    i = src.index("evaluate_pool_walkforward")
    assert src.rindex("warm_history", 0, i) > 0  # runs AFTER the warm


def _wf_env(monkeypatch, tmp_path, ic: float):
    """GenesisLayer + one synthetic domain/candidate, fixed OOS metrics."""
    import app.genesis as G
    g = G.GenesisLayer(path=str(tmp_path / "g.json"))
    monkeypatch.setattr(G, "DOMAINS",
                        {"t": {"gen": lambda feats: [("cand",
                                                      lambda f: 0.5)]}})
    monkeypatch.setattr(
        G, "fitness",
        lambda *a, **k: {"hit_rate": 0.55, "ic": ic, "stability": 0.7,
                         "turnover": 0.1, "max_corr": 0.2,
                         "latency_us": 10.0, "n": 100})
    bars = [{"c": str(100.0 + 0.01 * ((i * 37) % 11 - 5) * (i % 3))}
            for i in range(400)]
    return g, bars


def test_walkforward_promotes_a_clearing_candidate_straight_to_active(
        monkeypatch, tmp_path):
    g, bars = _wf_env(monkeypatch, tmp_path, ic=0.05)
    g.formulas["t:cand"] = {"state": "candidate"}
    rep = g.evaluate_pool_walkforward(bars, horizon=10)
    assert rep["ok"] and rep["promoted"] == 1
    assert g.formulas["t:cand"]["state"] == "active"
    wf = rep["per"]["t:cand"]
    for k in ("HIT", "IC", "STAB", "TURN", "n", "promoted"):
        assert k in wf
    assert wf["IC"] == 0.05 and wf["n"] == 100


def test_walkforward_retires_a_net_negative_active_with_an_autopsy(
        monkeypatch, tmp_path):
    g, bars = _wf_env(monkeypatch, tmp_path, ic=-0.05)
    g.formulas["t:cand"] = {"state": "active", "admitted": 1.0}
    rep = g.evaluate_pool_walkforward(bars, horizon=10)
    assert rep["ok"] and rep["retired"] == 1
    e = g.formulas["t:cand"]
    assert e["state"] == "retired"
    assert "net-negative" in e.get("autopsy", "")
    assert "admitted" not in e
