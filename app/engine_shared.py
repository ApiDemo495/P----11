"""Shared cycle-free helpers imported directly by app/engine.py and app/engine_*.py.

Eliminates the late-bound `_ENGINE_MIRROR` F821 blind spot across the five
extracted engine satellites (`engine_features`, `engine_tiers`, `engine_analyse`,
`engine_serialize`, `engine_continuous`) so `ruff --select E9,F821` checks
every module natively without per-file ignores.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as _fut
import functools as _ft
import logging
import math as _m
import os
from typing import Any

from .config import (
    RECHECK_CONF_REACH,
    RECHECK_PASS_SCORE,
    TF_ORDER,
)

log = logging.getLogger("engine")
NON_VOTING_IDS = frozenset({20, 97, 98, 99, 100, 101})

_PASS_WORKERS = max(2, min(4, (os.cpu_count() or 2)))
_pass_pool = _fut.ThreadPoolExecutor(
    max_workers=_PASS_WORKERS, thread_name_prefix="engine-pass"
)


async def run_pass(fn, /, *args, **kwargs):
    """Run a CPU-bound pass on the engine's own pool (never the loop)."""
    loop = asyncio.get_running_loop()
    call = _ft.partial(fn, *args, **kwargs)
    return await loop.run_in_executor(_pass_pool, call)


def _metacog_block() -> dict:
    """§4 metacognition telemetry: per-cell status + Exp3 weights."""
    try:
        from .metacognition import CELL_IDS, MC
        return {
            "statuses": {f"{s}|{t}": MC.status(s, t) for s, t in CELL_IDS},
            "weights": MC.cell_weights(),
        }
    except Exception:
        return {}


def _verdict_rule(*a, **k):
    from .verdict import public_verdict as _pv
    return _pv(*a, **k)


def public_verdict(symbol: str, tf: str, direction: int, confidence: float,
                   tier: str | None, issue_note: str | None = None,
                   ) -> tuple[bool, str, str]:
    """Backwards-compatible re-export — the rule lives in app/verdict.py."""
    return _verdict_rule(symbol, tf, direction, confidence, tier, issue_note)


def calib_should_record(done: dict, key: tuple[str, str], move: float) -> bool:
    """True once per settled window, whichever grading path asks first."""
    prev = done.get(key)
    if prev is not None and abs(float(prev) - float(move)) < 1e-12:
        return False
    done[key] = float(move)
    return True


def _trend_evidence(symbol: str, tf: str, side: int) -> dict:
    """The trend gate's own reading, for the card's evidence block."""
    try:
        from . import trend_gate
        return trend_gate.check(symbol, tf, side)
    except Exception:
        return {}


def _calibration_delta(audit: dict) -> float:
    """Additive correction for future P(target) forecasts from graded rows."""
    n2 = int(audit.get("n_v2") or 0)
    if n2 >= 30:
        gap2 = ((audit.get("tp_first_v2") or 0) / n2
                - (audit.get("sum_pred_v2") or 0) / n2)
        return round(max(-0.15, min(0.15, gap2)), 4)
    n = int(audit.get("n") or 0)
    if n < 30:
        return 0.0
    gap = audit["tp_first"] / n - audit["sum_pred"] / n
    if (n >= 60 and audit.get("brier_cal_sum") is not None
            and audit["brier_sum"] and audit["brier_cal_sum"] > audit["brier_sum"]):
        return 0.0
    return round(max(-0.15, min(0.15, gap)), 4)


def _recheck_prediction(*, direction: int, conf: float, floor: float,
                        feed_age_s, voters: dict, levels_ok: bool,
                        ratio, lock_dir: int, tfs_computed: int,
                        exp_bps=None, exp_n: int = 0,
                        exp_bps_all=None, exp_n_all: int = 0,
                        exp_sd=None, pa_conflict: bool = False,
                        asymmetric_ok: bool = False) -> dict:
    """The analysis RECHECK — correctness is hard, opinion is graded."""
    checks: list[dict] = []
    hard_failed: list[str] = []

    def add(name: str, ok: bool, detail: str, weight: float,
            hard: bool = False, credit: float | None = None) -> None:
        c = {"name": name, "ok": bool(ok), "detail": detail,
             "weight": float(weight), "hard": bool(hard)}
        if credit is not None:
            c["credit"] = round(max(0.0, min(1.0, float(credit))), 4)
        checks.append(c)
        if hard and not ok:
            hard_failed.append(name)

    live_ok = feed_age_s is not None and feed_age_s <= 20
    add("live data", live_ok,
        (f"feed age {feed_age_s:.1f}s" if feed_age_s is not None
         else "no ticks yet"), 0.0, hard=True)
    add("all timeframes computed", tfs_computed >= len(TF_ORDER),
        f"{tfs_computed}/{len(TF_ORDER)} timeframes in this run", 0.0, hard=True)

    agreeing = [k for k, v in voters.items()
                if v and direction and (v > 0) == (direction > 0)]
    disagreeing = [k for k, v in voters.items()
                   if v and direction and (v > 0) != (direction > 0)]
    n_agree = len(agreeing)
    add("subsystem consensus", direction != 0 and n_agree >= 3,
        (f"{n_agree} of {len(voters)} independent formula subsystems side "
         f"with this {'BUY' if direction > 0 else 'SELL'}"
         + (f" — for: {', '.join(agreeing)}" if agreeing else "")
         + (f"; against: {', '.join(disagreeing)}" if disagreeing else "")
         + f" (a head-count of {len(voters)} subsystem votes; "
           f"{3} or more agreeing = agreement; it is not a price target)")
        if direction else "no direction to agree with",
        0.45, credit=(min(1.0, n_agree / 4.0) if direction else 0.0))
    add("strong opposing price action", not pa_conflict,
        ("closed-bar structure + level + trigger oppose the proposed side; "
         "risk disclosed, side retained" if pa_conflict else
         "no strong context-gated conflict"), 0.0, hard=False)

    _ratio_min = 0.25 if (asymmetric_ok and float(ratio or 0.0) < 1.0) \
        else 1.0
    ratio_ok = bool(levels_ok and ratio is not None
                    and _ratio_min <= float(ratio) <= 4.0)
    add("preview levels valid", ratio_ok,
        (f"input TP:SL ratio {ratio}; "
         + ("asymmetric tier geometry (>= 0.25:1, net-EV checked)"
            if _ratio_min < 1.0 else
            "minimum is 1:1 and compliant geometry is preserved")
         if ratio is not None else "no levels"), 0.0, hard=True)

    conf_credit = (min(1.0, max(0.0, conf) / floor) if floor > 0 else 0.0)
    above_floor = direction != 0 and conf > floor
    _conf_detail = (f"conf {conf:.3f} vs floor {floor:.3f}" if above_floor
                    else f"confidence below floor ({conf:.3f} ≤ {floor:.3f})"
                         f" — gap {floor - conf:.3f}")
    add("confidence above floor", above_floor, _conf_detail,
        0.30, hard=False,
        credit=conf_credit if direction != 0 else 0.0)
    reachable = direction != 0 and conf >= RECHECK_CONF_REACH * floor
    add("conviction within reach of the floor", reachable,
        f"conf {conf:.3f} vs minimum {RECHECK_CONF_REACH * floor:.3f} "
        "reference (weak confidence is not a veto)", 0.0, hard=False)

    if exp_bps is not None and exp_n >= 20:
        _t = None
        if exp_sd and exp_n > 1:
            _t = exp_bps / (float(exp_sd) / _m.sqrt(exp_n))
        _all = (f" · all-time {exp_bps_all:+.1f} bp/window over n={exp_n_all}"
                if exp_bps_all is not None and exp_n_all else "")
        add("measured expectancy (settled ledger)", exp_bps > 0,
            f"recent {exp_bps:+.1f} bp/window over n={exp_n} settled"
            + (f" (t={_t:.2f}" + (", significant" if _t <= -2.0 else
                                  ", not significant") + ")"
               if _t is not None else "")
            + _all, 0.20, hard=False,
            credit=(1.0 if exp_bps > 0 else
                    max(0.0, min(1.0, 0.5 + 0.25 * (_t or -2.0)))))
    if lock_dir:
        agrees = direction == lock_dir
        add("agrees with locked call", agrees,
            ("locked " + ("BUY" if lock_dir > 0 else "SELL")
             + " vs analysis " + ("BUY" if direction > 0 else
                                  "SELL" if direction < 0 else "FLAT")
             + ("" if agrees else
                " · supersedes_prior_lock (informational — the fresh "
                "ANALYSE replaces the open side; ladder re-aligned)")),
            0.0, hard=False)

    graded = [c for c in checks if c["weight"] > 0]
    total_w = sum(c["weight"] for c in graded) or 1.0
    score = sum(c["weight"] * (c.get("credit", 1.0 if c["ok"] else 0.0))
                for c in graded) / total_w
    failed = [c["name"] for c in checks if not c["ok"]]
    passed = (not hard_failed) and direction in (-1, 1)
    if hard_failed:
        _det = {c["name"]: c["detail"] for c in checks if c["hard"]}
        verdict = ("WATCH ONLY — hard rule failed: " + "; ".join(
            f"{n} ({_det.get(n, '')})" for n in hard_failed))
    elif direction == 0:
        verdict = "NO CALL — no direction to issue"
    elif passed:
        verdict = (f"SIGNAL ISSUED — graded evidence score {score:.2f} "
                   f"(reference {RECHECK_PASS_SCORE:.2f}; score is not a veto)"
                   + (f"; risks disclosed: {', '.join(failed)}" if failed
                      else "; all measured checks green"))
    else:
        verdict = (f"WATCH ONLY — graded score {score:.2f} < "
                   f"{RECHECK_PASS_SCORE:.2f}; weakest: "
                   + ", ".join(c["name"] for c in graded if not c["ok"]))
    return {"passed": bool(passed), "checks": checks, "failed": failed,
            "hard_failed": hard_failed, "score": round(score, 4),
            "threshold": RECHECK_PASS_SCORE,
            "note": ("correctness and user rules are hard; consensus and "
                     "confidence are graded — the market is never unanimous"),
            "verdict": verdict}


def _forward_pick(eng: Any, symbol: str, tf: str, raws: dict) -> dict:
    """Measured forward-bucket evidence for a SIDE (win-rate tables)."""
    out = {"side": 0, "edge": 0.0, "n": 0, "tables": 0, "used": False,
           "note": "no forward bucket has enough settled readings yet"}
    num = den = 0.0
    n_min = 10 ** 9
    for fid, v in (raws or {}).items():
        try:
            w = abs(float(v))
            p, n = eng.forward.p_up(int(fid), symbol, tf, float(v))
        except Exception:
            continue
        if p is None or w <= 0:
            continue
        num += w * (float(p) - 0.5)
        den += w
        n_min = min(n_min, int(n))
        out["tables"] += 1
    if den <= 0 or not out["tables"]:
        return out
    edge = num / den
    out.update({
        "side": 1 if edge > 0.0 else (-1 if edge < 0.0 else 0),
        "edge": round(edge, 4),
        "n": int(0 if n_min >= 10 ** 9 else n_min),
        "used": True,
        "note": (f"forward-bucket P(up) {50.0 + 50.0 * edge:.1f}% across "
                 f"{out['tables']} formula table(s) (min bucket "
                 f"n={out['n']}) — the settled record, not a guess"),
    })
    return out
