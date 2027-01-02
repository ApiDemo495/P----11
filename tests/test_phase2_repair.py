"""Phase-2 repair receipts (2026-12-19 bug-hunt).

Covers:
- 2A  WHY TP/SL MATH from one call tuple (in tests/test_feed_mirror_ladder)
- 2B  one immutable analysis snapshot + neutral hero while ▶ ANALYSE runs
- 2C  the confidence chain ends at the published number; the WHY panel
      renders the ENGINE's chain steps (no stale hardcoded ladder)
- 2D  MIND honesty: one FlyWire readiness flag, no "measured competence"
      claim on a zero sample, SELF-CHECK that can move, ledger bound to
      the active analysis with a HISTORICAL label, expanded step pills
"""
from __future__ import annotations

from pathlib import Path

from tests._src import read_engine as _read_eng

ROOT = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ── 2C engine: chain ends at the published number ────────────────────────
def test_published_chain_appends_the_publish_step():
    src = _read_eng()
    assert '"step": 9' in src
    assert "post-stages (emotion" in src
    # the shipped chain confidence is the SHIPPED number, not the
    # pre-post-stage calibration (0.932 vs a card printing 0.906)
    i = src.index('fin["published_chain_conf"] = round(\n'
                  '                                float(fin["confidence"]), 4)')
    assert i > 0


def test_chain_gap_audits_the_chain_end_not_the_pre_post_stage():
    src = _read_eng()
    i = src.index('fin["published_chain"] = list(')
    j = src.index("_gap = (float((fin.get(\"published_chain\") or [{}])[-1]")
    assert i < j, "the publish step must exist before the gap audit"


# ── 2C UI: engine steps, honest hint, labelled shares ───────────────────
def test_why_renders_the_engine_chain_steps():
    js = _read("static/app.js")
    assert "s.confidence_chain" in js
    # the stale hardcoded ladder with the wrong EQ constant is gone
    assert "0.7 + 0.3 × EQ" not in js
    assert "(0.90 + 0.10 · EQ)" not in js   # engine label lives server-side


def test_why_hint_separates_raw_sum_from_published_cci():
    js = _read("static/app.js")
    assert "Σ raw contributions" in js
    assert "CCI_ADJ published" in js
    assert "= CCI. ω weights" not in js


def test_who_decided_prints_one_decimal_and_sigma():
    js = _read("static/app.js")
    assert ".toFixed(1)}%</span>`" in js
    assert "Σ ${(whoTotal * 100).toFixed(1)}%" in js


def test_rqa_multiplier_is_labelled_neutral_at_one():
    js = _read("static/app.js")
    assert "neutral 1.00 · boost allowed with structure" in js


def test_subsystem_vote_names_the_four_brain_consensus():
    js = _read("static/app.js")
    assert '"brain(4)"' in js


# ── 2B UI: snapshot binding + neutral hero ───────────────────────────────
def test_every_card_can_bind_to_one_analysis_snapshot():
    js = _read("static/app.js")
    assert "function analysisBindingHtml" in js
    assert "function cellConflictHtml" in js
    assert "snapshot binding" in js
    assert "HISTORICAL preview" in js


def test_last_carry_an_immutable_analysis_id():
    js = _read("static/app.js")
    i = js.index("S.lastAnalyse = {")
    body = js[i:i + 400]
    assert "id: msg.request_id" in body


def test_hero_is_neutral_while_the_analysis_runs():
    js = _read("static/app.js")
    assert "S.analyseRunning = true" in js
    assert "S.analyseRunning = false" in js
    assert "card binds when ▶ ANALYSE finishes" in js
    # the pinned standby gate/strings must survive untouched
    i = js.index("PART-4 STANDBY")
    body = js[i:i + 3000]
    assert "!S.autoPredict && !_la" in body
    assert "STANDBY — CLICK ▶ ANALYSE" in body


def test_analyse_done_payload_carries_the_request_id():
    js = _read("static/app.js")
    assert js.count("request_id: job.request_id") == 2


# ── 2D cognition: honest reasons + one readiness flag ────────────────────
def test_abstain_never_claims_measured_competence_on_zero_sample():
    from app.cognition import competence, should_abstain

    out = should_abstain(0.5, competence(0.5, []), floor=0.21)
    assert out["abstain"] is False
    assert "no graded outcomes yet" in out["reason"]
    assert "within measured competence" not in out["reason"]


def test_working_memory_brain_flag_follows_the_flywire_dict():
    from app.cognition import think
    from tests.test_cognition import _res, _store

    out = think(symbol="BTC", tf="tf1",
                res=_res(brain={"flywire": {"ready": True, "vote": 0.2}}),
                store=_store())
    srcs = {w["source"] for w in out["working_memory"]["withheld"]}
    assert "brain" not in srcs, (
        "one readiness flag: flywire.ready=True must not withhold brain")
    psrcs = {p["source"] for p in out["working_memory"]["present"]}
    assert "brain" in psrcs


def test_self_check_flips_on_a_thin_sample_competence_claim():
    from app.cognition import self_check, think
    from tests.test_cognition import _res, _store

    out = think(symbol="BTC", tf="tf1",
                res=_res(confidence=0.5), store=_store())
    forged = dict(out)
    forged["abstain"] = {"abstain": False,
                         "reason": "confidence is within measured "
                                   "competence"}
    forged["competence"] = dict(out.get("competence") or {}, n=0,
                                state="unknown")
    res = self_check(forged)
    assert res["ok"] is False
    assert any("measured competence" in p for p in res["problems"])


def test_self_check_counts_warning_steps():
    from app.cognition import think
    from tests.test_cognition import _res, _store

    # below-floor confidence abstains → the check step carries warn
    out = think(symbol="BTC", tf="tf1", res=_res(confidence=0.10),
                store=_store())
    assert out["consistency"]["ok"] is True
    assert out["consistency"].get("warnings", 0) >= 1


# ── 2D UI: ledger binding, full step pills, three-state self-check ───────
def test_thought_ledger_is_bound_and_labelled_historical():
    js = _read("static/app.js")
    assert "rows below are HISTORICAL thoughts" in js
    assert "predates the active analysis" in js


def test_mind_spine_pills_spell_the_full_step_names():
    js = _read("static/app.js")
    assert 'String(s.step || "").toUpperCase()' in js
    assert '(s.step || "").slice(0, 4).toUpperCase()' not in js


def test_self_check_ui_has_three_states():
    js = _read("static/app.js")
    assert "holds · ${_wn} warning step(s)" in js
    assert "warning step(s)</span>" in js
