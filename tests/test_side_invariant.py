"""Side invariant + dynamic R:R + superseding locks (user order 2026-12).

Live defects pinned here:
  * a SELL headline publishing a BUY ladder (TP > entry > SL) — the
    contract must re-align to the FINAL side after every direction
    mutation, and a wrong-side pair must never reach a publication
    surface;
  * RECHECK failing 100 % on a side change ("AGREES WITH LOCKED CALL"
    hard rule) — a fresh user ANALYSE supersedes the open lock instead;
  * R:R hard-locked at 2.00:1 — the published pair may span 1:1–4:1
    (structure runway / chop tightening), defaulting to canonical 2:1;
  * a Gemini AQ. key pasted into the OpenAI slot firing HTTP 401 —
    refused by prefix before any network call.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

from app.engine import _recheck_prediction
from app.engine_analyse import _realign_after_flips
from app.predlock import PredictionJournal
from app.rr_geometry import dynamic_rr

GOOD = {"direction": 1, "conf": 0.42, "floor": 0.35, "feed_age_s": 2.0,
        "voters": {"fused": 1, "emotion": 1, "physics": 1, "news": -1,
                   "hedge": 1},
        "levels_ok": True, "ratio": 2.0, "lock_dir": 1, "tfs_computed": 5}


# ───────────────────────────── dynamic_rr ─────────────────────────────
def test_dynamic_rr_defaults_to_canonical_two():
    r, why = dynamic_rr(100.0, 1, 2.0)
    assert r == 2.0 and "2:1" in why
    # no stop distance / no side → default, never a crash
    assert dynamic_rr(100.0, 1, 0.0)[0] == 2.0
    assert dynamic_rr(100.0, 0, 2.0)[0] == 2.0
    assert dynamic_rr(0.0, 1, 2.0)[0] == 2.0


def test_dynamic_rr_uses_a_verified_structure_wall():
    # BUY from 100, stop 98 (1R = 2.0); wall at 106 → exactly 3R
    r, why = dynamic_rr(100.0, 1, 2.0,
                        guard_levels=[{"level": 106.0}])
    assert r == 3.0 and "structure wall" in why
    # nearest wall wins: 102.5 (1.25R) over 106 (3R)
    r2, _ = dynamic_rr(100.0, 1, 2.0,
                       guard_levels=[{"level": 106.0},
                                     {"level": 102.5}])
    assert r2 == 1.25
    # wall beyond 4R is out of contract → default 2:1
    r3, why3 = dynamic_rr(100.0, 1, 2.0,
                          guard_levels=[{"level": 120.0}])
    assert r3 == 2.0 and "structure wall" not in why3
    # SELL mirrors: wall at 94 (dist 6 below entry 100) → 3R
    r4, _ = dynamic_rr(100.0, -1, 2.0,
                       guard_levels=[{"level": 94.0}])
    assert r4 == 3.0
    # a level on the WRONG side of entry is never a target
    r5, _ = dynamic_rr(100.0, 1, 2.0, guard_levels=[{"level": 90.0}])
    assert r5 == 2.0


def test_dynamic_rr_chop_tightens_and_trend_keeps_default():
    # perfect zig-zag → ER ≈ 0.03 (< 0.10) → chop → 1.25:1
    chop = [100.0 + 0.05 * (i % 2) for i in range(80)]
    r, why = dynamic_rr(100.0, 1, 2.0, closes=chop)
    assert r == 1.25 and "chop" in why
    # a clean trend (ER ≥ 0.10) with no structure → canonical 2:1
    trend = [100.0 + i * 0.5 for i in range(80)]
    r2, why2 = dynamic_rr(100.0, 1, 2.0, closes=trend)
    assert r2 == 2.0 and "chop" not in why2
    # contract bounds hold under pathological inputs
    r3, _ = dynamic_rr(100.0, 1, 2.0, guard_levels=[{"level": 1e9}])
    assert 1.0 <= r3 <= 4.0


# ─────────────────────── contract side re-alignment ───────────────────
def _lv_buy():
    return {"direction": 1, "entry": 100.0, "tp": 104.0, "sl": 98.0,
            "ratio": 2.0}


def test_realign_flips_a_buy_contract_onto_a_sell_final_side():
    cyc = SimpleNamespace(targets=[SimpleNamespace(k=1, minutes=60,
                                                    level=104.0)])
    lv, entry, sl, _ratio, tps, src = _realign_after_flips(
        _lv_buy(), -1, cyc, [40, 60, 130, 247, 360],
        100.0, 98.0, 2.0, [{"k": 1, "minutes": 60, "level": 104.0}],
        "locked contract — frozen entry/TP/SL")
    assert lv is not None and lv["direction"] == -1
    assert lv["tp"] < entry < sl, "SELL ladder must read TP < entry < SL"
    assert math.isclose(lv["tp"], 96.0) and math.isclose(sl, 102.0)
    assert math.isclose(tps[0]["level"], 96.0), "rungs rebuilt for SELL"
    assert "mirrored onto the final side" in src


def test_realign_is_a_noop_when_the_side_already_matches():
    lv = _lv_buy()
    out = _realign_after_flips(lv, 1, None, [40],
                               100.0, 98.0, 2.0, ["x"], "src")
    assert out[0] is lv and out[5] == "src"


def test_realign_without_a_contract_returns_preview_inputs():
    lv, entry, _sl, _ratio, tps, _src = _realign_after_flips(
        None, -1, None, [60], 100.0, 98.0, 2.0, [], "src")
    assert lv is None and entry == 100.0 and tps == []


# ─────────────────────── RECHECK supersede (not veto) ─────────────────
def test_recheck_lock_mismatch_is_informational_and_named():
    r = _recheck_prediction(**{**GOOD, "direction": -1,
                               "voters": {"fused": -1, "emotion": -1,
                                          "physics": -1, "news": -1,
                                          "hedge": -1}})
    assert r["passed"], "a side change must not hard-fail RECHECK"
    chk = next(c for c in r["checks"]
               if c["name"] == "agrees with locked call")
    assert chk["hard"] is False and chk["ok"] is False
    assert "supersedes_prior_lock" in chk["detail"]
    assert "agrees with locked call" in r["failed"]  # still visible


# ───────────────────── predlock supersede on a side flip ──────────────
def _seal(j, direction, *, supersede=False, created_at=1_000):
    return j.seal("BTC", "tf1", direction=direction, entry=100.0,
                  tp=(104.0 if direction > 0 else 96.0),
                  sl=(98.0 if direction > 0 else 102.0),
                  confidence=0.5, minutes=60, created_at=created_at,
                  supersede=supersede)


def test_fresh_side_flip_supersedes_the_open_lock(tmp_path):
    j = PredictionJournal(str(tmp_path / "locks.json"))
    a = _seal(j, 1)
    assert a["locked"] and not a["already"]
    b = _seal(j, -1, supersede=True, created_at=2_000)
    assert b["locked"] and not b["already"], "fresh SELL must seal"
    assert b["direction"] == -1
    old = [r for r in j.rows if r["id"] == a["id"]]
    assert old and old[0]["status"] == "superseded"
    assert old[0].get("graded") is False
    assert "flipped the side" in str(old[0].get("supersede_reason"))
    # superseded rows are never settled/graded by the window loop
    assert all(r["status"] != "open" or r["id"] != a["id"]
               for r in j.rows)


def test_without_supersede_the_open_lock_still_holds(tmp_path):
    j = PredictionJournal(str(tmp_path / "locks.json"))
    a = _seal(j, 1)
    b = _seal(j, -1, supersede=False, created_at=2_000)
    assert b["locked"] is True and b["already"] is True
    assert a["id"] == b["id"] and b["status"] == "open"


def test_same_side_second_seal_never_supersedes(tmp_path):
    j = PredictionJournal(str(tmp_path / "locks.json"))
    a = _seal(j, 1)
    b = _seal(j, 1, supersede=True, created_at=2_000)
    assert b["already"] and b["id"] == a["id"]
    assert a["id"] in [r["id"] for r in j.rows
                       if r["status"] == "open"]


# ───────────────────────── key-prefix validation ──────────────────────
def test_key_prefix_rules_refuse_foreign_vendor_keys():
    from app.agents import key_prefix_mismatch
    # Gemini AQ. key in the OpenAI slot (the live 401 defect)
    msg = key_prefix_mismatch("backup2", "AQ.AbCdEfGh1234567890")
    assert msg and "Gemini" in msg and "backup2" in msg
    # Gemini AIza key in the OpenAI slot
    assert key_prefix_mismatch("backup2", "AIza" + "x" * 30)
    # OpenAI sk- key in the Gemini slot
    assert key_prefix_mismatch("gemini", "sk-proj-" + "x" * 30)
    # Anthropic sk-ant- must not pass as OpenAI
    assert key_prefix_mismatch("backup2", "sk-ant-" + "x" * 30)
    # correct placements and unknown prefixes are never refused
    assert key_prefix_mismatch("gemini", "AQ." + "x" * 30) is None
    assert key_prefix_mismatch("backup2", "sk-proj-" + "x" * 30) is None
    assert key_prefix_mismatch("backup3", "sk-ant-" + "x" * 30) is None
    assert key_prefix_mismatch("groq", "gsk_" + "x" * 30) is None
    assert key_prefix_mismatch("backup2", "not-a-known-key-shape") is None
    assert key_prefix_mismatch("gemini", "short") is None


def test_realign_reads_the_ladder_geometry_not_the_direction_label():
    """A self-contradictory frozen contract must be re-decided by geometry.

    Live defect 2026-12-17 (`POST /api/analyse/BTC?tf=tf1`): the published
    BUY carried `entry 278,987.95 · tp 280,779.61 · sl 279,883.78` — the
    stop sat ABOVE the entry, i.e. on the trade's own side, so "risk" was
    a second target. The frozen contract's `direction` label said `+1`, so
    `_realign_after_flips` returned early ("label already matches") and
    published the pair untouched. Geometry decides now, and the stop is
    rebuilt behind the entry at its own frozen distance.
    """
    entry, tp, sl = 278_987.947664, 280_779.608264, 279_883.777964
    bad = {"entry": entry, "tp": tp, "sl": sl, "direction": 1,
           "ratio": 2.0, "tp_dist": abs(tp - entry),
           "sl_dist": abs(sl - entry)}
    lv, e2, sl2, ratio2, _tps, _src = _realign_after_flips(
        bad, 1, None, [40], entry, sl, 2.0, [], "frozen contract")
    assert e2 == entry
    assert sl2 < e2, f"BUY stop must sit below entry, got {sl2} > {e2}"
    # the stop keeps its own measured distance, and TP stays where it was
    assert math.isclose(e2 - sl2, abs(sl - entry), rel_tol=1e-9)
    assert lv is not None and lv["tp"] > e2
    assert math.isclose(lv["tp"], tp, rel_tol=1e-9)
    assert ratio2 is not None and ratio2 > 0


def test_realign_leaves_a_coherent_pair_alone():
    good = {"entry": 100.0, "tp": 102.0, "sl": 99.0, "direction": -1}
    lv, e2, sl2, _ratio2, _tps, _src = _realign_after_flips(
        good, -1, None, [40], 100.0, 99.0, 2.0, [], "frozen contract")
    assert (lv.get("tp"), lv.get("sl")) == (102.0, 99.0) or sl2 > e2
    # a SELL is SL > entry > TP
    assert sl2 > e2 > lv["tp"]
