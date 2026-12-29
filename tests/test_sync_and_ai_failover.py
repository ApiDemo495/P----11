"""Regression tests for AI failover switching, Deep Canonical Sync Hub, TSMOM Top-4, and partial TP exits."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from app import agents, paper_book, sync_hub, tsmom_engine


def test_call_local_switches_model_on_invalid_json_or_error() -> None:
    mgr = agents.AgentManager()
    calls: list[str] = []

    class FakeLocal:
        available = True
        backend = "llama_cpp"
        path = "models/primary.gguf"
        switched_from = ""

        @property
        def model(self) -> str:
            return Path(self.path).name

        def try_load(self, force: bool = False) -> None:
            pass

        def ask(self, prompt: str, max_tokens: int = 200, temperature: float = 0.2) -> dict:
            calls.append(self.model)
            if self.model == "primary.gguf":
                return {"ok": True, "text": "not json garbage", "backend": "llama_cpp", "model": self.model}
            return {
                "ok": True,
                "text": '{"direction": 1, "confidence": 0.65, "insight": "Backup concurred.", "errors": []}',
                "backend": "llama_cpp",
                "model": self.model,
            }

        def switch_to_next(self, exclude_path: str = "", reason: str = "") -> bool:
            if self.path == "models/primary.gguf":
                self.switched_from = f"primary.gguf ({reason})"
                self.path = "models/backup.gguf"
                return True
            return False

    mgr.local = FakeLocal()  # type: ignore[assignment]
    res = asyncio.run(mgr._call_local(
        'You are the review agent. Answer with JSON only: {"direction": 1, "confidence": 0.5, "insight": "", "errors": []}\nAnalysis: {"symbol":"BTC"}',
        max_tokens=160,
        temperature=0.1,
        timeout=10.0,
    ))
    assert res["ok"] is True
    assert res["model"] == "backup.gguf"
    assert "primary.gguf" in res["switched_from"]
    assert res["direction"] == 1
    assert calls == ["primary.gguf", "backup.gguf"]


def test_list_installed_ggufs_discovers_real_models() -> None:
    models_dir = Path("models")
    if not models_dir.is_dir():
        return
    found = agents.list_installed_ggufs(16.0)
    names = [Path(p).name for p, _ in found]
    assert len(names) == len(set(names))
    if (models_dir / "google_gemma-3-1b-it-Q4_K_M.gguf").is_file():
        assert names[0] == "google_gemma-3-1b-it-Q4_K_M.gguf"


def test_tsmom_portfolio_snapshot_respects_leverage_and_real_lake() -> None:
    snap = tsmom_engine.tsmom_portfolio_snapshot(equity_usdt=10.0, top_k=4, max_lev=1.0)
    if not tsmom_engine.LAKE_DB_DEFAULT.exists():
        assert snap["ok"] is False
        return
    assert snap["ok"] is True
    assert snap["strategy"] == "TSMOM_B9_TOP4_1X"
    assert snap["gross_exposure"] <= 1.0001
    assert len(snap["items"]) >= 4
    assert all(x["action"] in ("LONG", "SHORT", "CASH") for x in snap["items"])


def test_paper_book_partial_tp_scaling_and_be_ratchet(tmp_path: Path) -> None:
    pb = paper_book.LocalPaperBook(path=str(tmp_path / "partial.db"), initial_equity=10.0)
    try:
        op = pb.open_position(
            symbol="SOL", tf="trigger", side="BUY",
            entry=100.0, sl=98.0, tp=112.0,
            tp1=102.0, tp2=104.0, tp3=107.0, tp4=112.0,
            notional=4.0, fee_bps=5.0, slip_bps=0.0,
        )
        assert op["ok"] is True
        ev1 = pb.mark_and_settle({"SOL": 102.5}, partial_tp=True, fee_bps=5.0, slip_bps=0.0)
        assert any(e["exit_reason"] == "TP1_PARTIAL" for e in ev1)
        st1 = pb.status({"SOL": 102.5})
        assert st1["open_count"] == 1
        assert abs(st1["open"][0]["notional"] - 3.0) < 0.05
        assert st1["open"][0]["be_armed"] == 1

        ev2 = pb.mark_and_settle({"SOL": 104.5}, partial_tp=True, fee_bps=5.0, slip_bps=0.0)
        assert any(e["exit_reason"] == "TP2_PARTIAL" for e in ev2)
        ev3 = pb.mark_and_settle({"SOL": 112.5}, partial_tp=True, fee_bps=5.0, slip_bps=0.0)
        assert any(e["exit_reason"] == "TP3_PARTIAL" for e in ev3)
        assert any(e["exit_reason"] == "TP" for e in ev3)
        st_end = pb.status()
        assert st_end["open_count"] == 0
        assert st_end["closed_count"] == 1
        assert st_end["equity_usdt"] > 10.2
    finally:
        pb.close()


def test_sync_hub_build_unified_state_shape() -> None:
    fake_eng = SimpleNamespace(
        feed=SimpleNamespace(stats=lambda: {"data_mode": "LIVE_WS", "active_venue": "binance", "age_s": 1}, prices={"BTC": 95000.0}, book=None),
        canonical_cell_metrics=lambda s, t: {"symbol": s, "tf": t, "entry": 95000.0, "sl": 94000.0, "tp": 97000.0, "ratio": 2.0, "confidence": 0.45, "calibrated_wr": 0.44, "source": "lock_snapshot"},
        last_result={("BTC", "tf1"): {"signal": "BUY", "direction": 1, "emotion": {"cerc": 0.12}, "physics": {"ufp": 0.08}, "hedge": {"combined": 0.05}, "ai": {"available": True, "backend": "llama_cpp", "model": "gemma"}}},
        display_systems={},
        news=SimpleNamespace(aggregate=lambda s: {"niv": 0.1, "value": 0.1, "count": 3, "critical": {"active": False}}),
        thought_stats=lambda ledger_only=True: {"decided": 10, "wins": 5, "losses": 5, "skipped": 2, "win_rate": 0.5, "brier": 0.24, "trust_label": "ok"},
    )
    out = sync_hub.build_unified_state(fake_eng, "BTC", "tf1", equity_usdt=10.0)
    assert out["ok"] is True
    assert out["symbol"] == "BTC"
    assert out["lock"]["ratio"] == 2.0
    assert "tsmom" in out and "trigger" in out and "orderflow" in out
    assert "alignment" in out and out["alignment"]["dominant"] in ("BUY", "SELL", "WAIT")
    assert "BTC TF1" in out["summary_line"]
