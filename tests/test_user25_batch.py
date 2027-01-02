"""Verification suite for the 25-point user request:
- Old separate bottom tabs restored + dedicated HEDGE tab (no .sub-tabs overlay)
- Emotion V2 expanded to 15 emotions & 30 causal formulas (EF01-EF30)
- Hedge Fund multi-TF suite (15 formulas: 3 per TF) + /api/hedgefund/{symbol}
- Gemma + fast lightweight local model roster
- RL seed_from_ledger() populating bandit/contexts/Q-table
- /api/history/calibration excluding 0% standby rows
"""
from __future__ import annotations

import pathlib

import numpy as np
from fastapi.testclient import TestClient

from app import agents, emotion_v2, hedgefund, rlsys
from app import main as app_main

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _ohlcv(n: int = 180, seed: int = 21):
    rng = np.random.default_rng(seed)
    c = 50000.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.004, size=n)))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.001, 0.001, size=n)))
    l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.001, 0.001, size=n)))
    v = rng.uniform(20.0, 200.0, size=n)
    return o, h, l, c, v


def test_separate_tabs_restored_with_hedge_tab():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")
    assert "sub-tabs-signals" not in html
    assert "sub-tabs-lab" not in html
    assert ".sub-tabs" not in css
    for v in ("dashboard", "formulas", "emotion", "physics", "hedge",
              "news", "priceaction", "brains", "agents", "mind", "history", "settings"):
        assert f'data-view="{v}"' in html, v
        assert f'id="view-{v}"' in html, v


def test_emotion_v2_15_emotions_and_30_formulas():
    o, h, l, c, v = _ohlcv(160)
    res = emotion_v2.compute_emotion_v2(
        symbol="BTC", tf="tf1", opens=o, highs=h, lows=l, closes=c, volumes=v,
        futures_metrics={"funding_rate": 0.0002, "oi_usd": 5e9, "long_short": 1.3, "oi_change_pct": 0.01},
    )
    assert res["emotion_count"] == 15 and len(res["emotions"]) == 15
    assert res["formula_count"] == 30 and len(res["formulas"]) == 30
    ids = [f["id"] for f in res["formulas"]]
    assert ids[0] == "EF01" and ids[-1] == "EF30"
    assert res["dominant_emotion"] is not None

    # PAXG spot-only stays honest unavailable
    paxg = emotion_v2.compute_emotion_v2(
        symbol="PAXG", tf="tf1", opens=o, highs=h, lows=l, closes=c, volumes=v,
        futures_metrics={"funding_rate": 0.0002, "oi_usd": 5e9, "long_short": 1.3},
    )
    fmap = {f["id"]: f for f in paxg["formulas"]}
    assert fmap["EF12"]["status"] == "unavailable"
    assert fmap["EF13"]["status"] == "unavailable"
    assert fmap["EF14"]["status"] == "unavailable"


def test_hedgefund_15_tf_specific_formulas_and_api():
    o, h, l, c, v = _ohlcv(400)
    suite = hedgefund.compute_hedgefund_suite(
        symbol="BTC", opens=o, highs=h, lows=l, closes=c, volumes=v,
        futures_metrics={"funding_rate": 0.00015, "long_short": 1.15},
    )
    assert suite["formula_count"] == 15
    for tk in ("tf1", "tf2", "tf3", "tf4", "tf5"):
        assert len(suite["timeframes"][tk]["formulas"]) == 3
    client = TestClient(app_main.app)
    r = client.get("/api/hedgefund/BTC")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_gemma_leads_fast_local_model_roster():
    labels = [row[3].lower() for row in agents.LOCAL_MODELS]
    assert "gemma-3-1b" in labels[0]
    assert "gemma-2-2b" in labels[1]
    assert "gemma3:1b" in agents.OLLAMA_TAGS[0]


def test_rl_seed_from_ledger_populates_bandit_contexts_q(tmp_path):
    rl = rlsys.RLSystem(path=str(tmp_path / "rl.json"))
    class _FakeLedger:
        rows = {
            ("BTC", "tf1"): [
                {"result": "win", "confidence": 0.40, "regime": "highvol"},
                {"result": "loss", "confidence": 0.30, "regime": "lowvol"},
                {"result": "skip", "confidence": 0.0},
            ],
            ("ETH", "tf2"): [
                {"result": "win", "confidence": 0.42, "regime": "midvol"},
            ],
        }
    n = rl.seed_from_ledger(_FakeLedger())
    assert n == 3
    assert len(rl.contexts) == 3
    assert len(rl.q) >= 2
    assert sum(int(v["n"]) for v in rl.bandit["stats"].values()) == 3
    # Idempotent
    assert rl.seed_from_ledger(_FakeLedger()) == 0


def test_history_calibration_excludes_standby_zero_conf():
    client = TestClient(app_main.app)
    r = client.get("/api/history/calibration")
    assert r.status_code == 200
    d = r.json()
    assert "standby_excluded" in d
