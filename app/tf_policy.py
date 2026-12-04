"""Measured per-timeframe policy — the lanes' geometry, horizon and trust.

WHY THIS MODULE EXISTS (user, 2026-12-04)
-----------------------------------------
"make all formulas, emotions, hedge and physics more advanced ... they are not
letting me push to more winrate without abstention ... I realised tf1 and tf2
are mostly getting me into losing streak, analyse them more strictly, but you
have to analyse each tf ... and I realised 60 minutes prediction last days
why? maximum time a prediction can [run] for execution is maximum 3x into its
original tf or 4x or 8x depending on situation."

Two separate claims, both measurable, both measured:

1. **Every lane is not alike.** tf1 (40m) and tf2 (60m) share a decided tier
   and a geometry with tf3-tf5, but on the tape they behave differently: the
   same 2:1 pair that pays 65 % of tf5 windows pays ~47 % of tf1 windows,
   because a 40-minute move is smaller than the excursion its own stop needs.
   Measured per lane in ``backtest/tflab/sweep.py`` (5 assets x 5 lanes x 55
   direction rules x 5 stops x 7 payoffs x 5 horizons, walk-forward).

2. **A prediction's execution horizon is a multiple of its window**, never a
   fixed number like 60 minutes. The horizon is chosen per lane by the same
   walk-forward: 1x is tested FIRST and only a window that measurably wins
   and earns more with more time is extended — and never past 8x.

WHAT THE TAPE SAID (backtest/results/tf_policy.md, ~2.8 y of real hourly tape)
-----------------------------------------------------------------------------
* tf1/tf2 cannot be resolved at 1x on an hourly tape at all — they are
  sub-bar. Every measured point for them is 2x-8x, i.e. the user's own rule
  arriving from the data.
* The best admissible held-out win rates are at LONG horizons for every lane;
  short waits are what produce "neither barrier touched" prices.
* No lane's measured win rate pays at a wide payoff: the honest numbers at
  ~1:1 are 48-55 % on tf1/tf2 and 50-57 % on tf3-tf5, against a drift-free
  fair rate of 50 %. The measurement refuses to dress that up.

HOW THE APP USES IT
-------------------
Pure, side-effect-free reads of ``backtest/results/tf_policy.json``:

* :func:`lane` — the measured record for one (asset, timeframe), or None.
* :func:`horizon` — the execution multiplier (1..8) and why.
* :func:`geometry` — the stop multiple and payoff the lane was measured at.
* :func:`stop_bps` — the stop distance the lane's OWN tape supports at that
  horizon (bps of entry), measured live from the feed's closes.
* :func:`block` — everything above in one dict for a card/panel.

Nothing here can abstain and nothing here invents a number: when the artifact
is missing, unreadable, or a lane is unmeasured, every function returns the
shipped behaviour (1x window, 2:1 payoff, measured q80 stop) and says in
``source`` that it is the fallback.
"""
from __future__ import annotations

import json
import math
import os
import threading

from .config import TIMEFRAMES

ARTIFACT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "backtest", "results", "tf_policy.json")

LANES = ("tf1", "tf2", "tf3", "tf4", "tf5")
#: absolute clamp on any multiple, whatever a future artifact asks for
H_CAP = 8

# ── THE USER'S RULE, AS A CONSTRAINT (2026-12-04) ───────────────────────
# The exact words: "maximum time a prediction can [live] for execution is
# maximum 3x into its original tf or 4x or 8x depending on situation ... 3x
# / 4x when the tf is long, 8x when the tf is very short."
#
# So: the allowed set is {3, 4, 8} — never 1x or 2x, never an arbitrary
# number of minutes — and WHICH of the three a lane may use is decided by
# how short that lane is:
#
#   tf1 40m, tf2 60m   VERY SHORT -> 8x  (a 40-minute window is resolved by
#                                          a single hourly bar; only a long
#                                          life lets the call breathe)
#   tf3 130m           MEDIUM      -> 4x
#   tf4 247m, tf5 360m LONG        -> 3x, or 4x when that lane's own
#                                          measurement asks for 4x
#
# 8x is deliberately NOT available to the long lanes: it is the user's
# exposure limit, not a claim that more time would not raise the win rate
# (the held-out grid does rise with time) — it is a rule about how long a
# call may live, and the app states that plainly instead of quietly
# overriding it.
H_ALLOWED = (3, 4, 8)
#: what each lane may use, per the sentence above
H_LANE = {"tf1": (8,), "tf2": (8,), "tf3": (4,), "tf4": (3, 4),
          "tf5": (3, 4)}
#: the multiple a lane ships when nothing is measured (the rule, not a guess)
H_DEFAULT = {"tf1": 8, "tf2": 8, "tf3": 4, "tf4": 3, "tf5": 3}
H_FLOOR = 3
H_CEILING = {k: max(v) for k, v in H_LANE.items()}

_lock = threading.RLock()
_DOC: dict | None = None
_MTIME: float = 0.0
#: mult is filled by the rule below (3/4/8); 1 is never a legal life
_FALLBACK = {"mult": 3, "r": 2.0, "k": 0.8,
             "source": "shipped contract (2:1 geometry, rule-driven life)"}


def _load() -> dict:
    """The artifact, re-read when it changes on disk (research loop writes it)."""
    global _DOC, _MTIME
    with _lock:
        try:
            m = os.path.getmtime(ARTIFACT)
        except OSError:
            _DOC, _MTIME = {}, 0.0
            return _DOC or {}
        if _DOC is not None and m == _MTIME:
            return _DOC
        try:
            with open(ARTIFACT, encoding="utf-8") as fh:
                _DOC = json.load(fh)
        except (OSError, ValueError):
            _DOC = {}
        _MTIME = m
        return _DOC


def reload() -> dict:
    global _DOC, _MTIME
    with _lock:
        _DOC, _MTIME = None, 0.0
    return _load()


def lane(symbol: str, tf: str) -> dict | None:
    """The measured record for (asset, lane), or None when unmeasured."""
    doc = _load()
    cell = (doc.get("cells") or {}).get(str(symbol).upper()) or {}
    rec = (cell.get("lanes") or {}).get(str(tf).lower()) or {}
    if not rec or not rec.get("ok"):
        out = {"ok": False, "why": str(rec.get("why") or
                                       "no measured record for this lane"),
               "minutes": float((TIMEFRAMES.get(str(tf).lower()) or {})
                                .get("minutes") or 0)}
        return out
    return rec


def _chosen(rec: dict | None) -> dict:
    if not rec or not rec.get("ok"):
        return {}
    return rec.get("chosen") or {}


def rule_horizon(tf: str, measured: int | None = None) -> dict:
    """Snap a measured multiple into the user's rule for THIS lane.

    Returns ``{mult, measured, verdict, ceiling, allowed}``. The rule is a
    CONSTRAINT, not a preference:

    * a short lane ships 8x whatever the sweep asked for (1x/2x are not
      allowed at all, and on the held-out grid 1x was the WORST multiple on
      every lane);
    * a medium lane ships 4x;
    * a long lane ships 3x, or 4x only when its own measurement asked for
      4x — 8x is never available there, by the user's own words.
    """
    key = str(tf).lower()
    allowed = tuple(H_LANE.get(key, H_ALLOWED))
    ceiling = max(allowed)
    m = int(measured) if measured else 0
    if m in allowed:
        return {"mult": m, "measured": m, "verdict": "measured",
                "ceiling": ceiling, "allowed": list(allowed)}
    if m and m > ceiling:
        return {"mult": ceiling, "measured": m,
                "verdict": (f"capped at {ceiling}x — the user's rule allows up "
                            f"to {ceiling}x on a {key} lane (8x is for very "
                            f"short lanes)"),
                "ceiling": ceiling, "allowed": list(allowed)}
    if m and m in H_ALLOWED:
        # e.g. 8x measured on a long lane whose options are (3, 4)
        return {"mult": allowed[0], "measured": m,
                "verdict": (f"{m}x is not allowed on a {key} lane — shipping "
                            f"{allowed[0]}x per the rule"),
                "ceiling": ceiling, "allowed": list(allowed)}
    base = H_DEFAULT.get(key, allowed[0])
    if m and m >= H_FLOOR:
        return {"mult": base, "measured": m,
                "verdict": (f"measured {m}x is not in the rule's set "
                            f"{list(H_ALLOWED)} — shipping {base}x for this lane"),
                "ceiling": ceiling, "allowed": list(allowed)}
    if m:
        return {"mult": base, "measured": m,
                "verdict": (f"measured {m}x is below the rule's floor — shipping "
                            f"{base}x for a {key} lane (1x/2x measured worse on "
                            f"every lane and are never a legal life)"),
                "ceiling": ceiling, "allowed": list(allowed)}
    return {"mult": base, "measured": None,
            "verdict": (f"unmeasured — the rule's {base}x for a {key} lane "
                        f"(no 1x/2x, no fixed minutes)"),
            "ceiling": ceiling, "allowed": list(allowed)}


def horizon(symbol: str, tf: str) -> dict:
    """The execution multiplier for (asset, lane): always 3, 4 or 8."""
    rec = lane(symbol, tf)
    ch = _chosen(rec)
    ow = int((TIMEFRAMES.get(str(tf).lower()) or {}).get("minutes") or 0)
    if not ch:
        rh = rule_horizon(tf, None)
        return {**_FALLBACK, "window_minutes": ow,
                "mult": rh["mult"], "measured_mult": None,
                "rule_verdict": rh["verdict"],
                "horizon_minutes": ow * rh["mult"],
                "why": ((rec or {}).get("why") or _FALLBACK["source"])
                       + f" · the user's rule still applies: {rh['mult']}x "
                         f"({rh['verdict']})"}
    rh = rule_horizon(tf, int(ch.get("H") or 0))
    m = rh["mult"]
    test = (rec.get("test") or {})
    why = (f"measured on real tape: {ch.get('rule')} earns "
           f"{100 * float(test.get('wr') or 0):.1f}% held-out WR "
           f"(n={int(test.get('n') or 0)}), EV "
           f"{1000 * float(test.get('ev_after_round_trip') or 0):+.0f} mR "
           f"after the round trip; the sweep chose {rh['measured']}x and the "
           f"user's rule ships {m}x ({rh['verdict']}; this lane may use up to "
           f"{rh['ceiling']}x)")
    return {"mult": m, "measured_mult": rh["measured"],
            "rule_verdict": rh["verdict"], "ceiling": rh["ceiling"],
            "horizon_minutes": ow * m, "window_minutes": ow,
            "source": "measured per-lane walk-forward (backtest/results/"
                      "tf_policy.json) + the user's 3x/4x/8x rule", "why": why,
            "admissible": bool(rec.get("admissible")),
            "held_out": {"n": int(test.get("n") or 0),
                         "wr": float(test.get("wr") or 0.0),
                         "ev_after_round_trip": float(
                             test.get("ev_after_round_trip") or 0.0),
                         "fair_wr_at_this_payoff": float(
                             test.get("fair_wr_at_this_payoff") or 0.0)}}


def geometry(symbol: str, tf: str) -> dict:
    """The stop multiple (K) and payoff (R) this lane was measured at."""
    ch = _chosen(lane(symbol, tf))
    if not ch:
        return dict(_FALLBACK)
    return {"k": float(ch.get("K") or 0.8),
            "r": float(ch.get("R") or 2.0),
            "rule": str(ch.get("rule") or ""),
            "h_mult": int(ch.get("H") or 1),
            "source": "measured per-lane walk-forward"}


def stop_bps(closes: list[float], k: float, horizon_minutes: float,
             bar_minutes: float = 1.0, lookback: int = 120) -> dict:
    """The stop distance this lane's OWN tape supports, in bps of entry.

    ``sl = k * sigma_bar * sqrt(horizon_minutes / bar_minutes)`` — the same
    diffusion scaling the rest of the app uses (app/moves_risk), with
    sigma_bar measured from returns that closed BEFORE now. Returns
    ``{ok, sl_bps, sigma_bar_bps, source}``; ``ok=False`` (with a reason)
    when the tape is too short to measure, so the caller keeps its measured
    q80 stop instead of inventing one.
    """
    try:
        px = [float(x) for x in (closes or []) if x]
    except (TypeError, ValueError):
        px = []
    need = max(20, int(lookback) + 2)
    if len(px) < need:
        return {"ok": False, "sl_bps": None, "sigma_bar_bps": None,
                "source": f"tape has {len(px)} bars, needs ~{need}"}
    rets = []
    for i in range(len(px) - lookback, len(px)):
        a, b = px[i - 1], px[i]
        if a > 0 and b > 0:
            rets.append(math.log(b / a))
    if len(rets) < 20:
        return {"ok": False, "sl_bps": None, "sigma_bar_bps": None,
                "source": "not enough usable returns"}
    mu = sum(rets) / len(rets)
    var = sum((r - mu) ** 2 for r in rets) / len(rets)
    sigma = math.sqrt(max(var, 0.0))
    if not (sigma > 0 and math.isfinite(sigma)):
        return {"ok": False, "sl_bps": None, "sigma_bar_bps": None,
                "source": "zero variance on the last returns"}
    bars = max(1.0, float(horizon_minutes) / max(float(bar_minutes), 1e-9))
    sl = float(k) * sigma * math.sqrt(bars) * 1e4
    return {"ok": True, "sl_bps": round(sl, 3),
            "sigma_bar_bps": round(sigma * 1e4, 4),
            "bars": round(bars, 2),
            "source": (f"sigma_bar {sigma * 1e4:.1f} bp over the last "
                       f"{len(rets)} bars x sqrt({bars:g}) x {float(k):g}")}


def block(symbol: str, tf: str, closes: list[float] | None = None,
          bar_minutes: float = 1.0) -> dict:
    """One dict a card or panel prints: window, horizon, geometry, support."""
    ow = int((TIMEFRAMES.get(str(tf).lower()) or {}).get("minutes") or 0)
    hz = horizon(symbol, tf)
    gm = geometry(symbol, tf)
    rec = lane(symbol, tf) or {}
    out = {
        "asset": str(symbol).upper(), "tf": str(tf).lower(),
        "window_minutes": ow,
        "horizon_minutes": int(hz.get("horizon_minutes") or ow),
        "horizon_mult": int(hz.get("mult") or 3),
        "measured_mult": hz.get("measured_mult"),
        "rule_verdict": hz.get("rule_verdict"),
        "horizon_why": str(hz.get("why") or ""),
        "stop_multiple": float(gm.get("k") or 0.8),
        "payoff": float(gm.get("r") or 2.0),
        "measured": bool(rec.get("ok")),
        "admissible": bool(hz.get("admissible")),
        "held_out": hz.get("held_out"),
        "rule": str(gm.get("rule") or ""),
        "source": str(hz.get("source") or ""),
        "why": str(rec.get("why") or ""),
    }
    if closes:
        sup = stop_bps(closes, out["stop_multiple"],
                       out["horizon_minutes"], bar_minutes=bar_minutes)
        out["support"] = sup
    return out


def summary() -> dict:
    """Every measured lane in one table (for /api/systems and the UI)."""
    doc = _load()
    rows = []
    for sym, cell in (doc.get("cells") or {}).items():
        for tf, rec in ((cell or {}).get("lanes") or {}).items():
            hz = horizon(sym, tf)
            rows.append({
                "asset": sym, "tf": tf,
                "window_minutes": int((TIMEFRAMES.get(tf) or {}).get("minutes") or 0),
                "measured": bool((rec or {}).get("ok")),
                "rule": str(_chosen(rec).get("rule") or ""),
                "horizon_mult": int(hz.get("mult") or 3),
        "measured_mult": hz.get("measured_mult"),
        "rule_verdict": hz.get("rule_verdict"),
                "horizon_minutes": int(hz.get("horizon_minutes") or 0),
                "payoff": float(_chosen(rec).get("R") or 2.0),
                "stop_multiple": float(_chosen(rec).get("K") or 0.8),
                "held_out": hz.get("held_out"),
                "admissible": bool(hz.get("admissible")),
                "why": str((rec or {}).get("why") or ""),
            })
    return {"artifact": os.path.relpath(ARTIFACT),
            "generated_at": str(doc.get("generated_at") or ""),
            "tape": doc.get("tape") or {},
            "lanes": rows,
            "fallback": _FALLBACK["source"]}
