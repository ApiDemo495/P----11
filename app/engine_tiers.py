"""Extracted from app/engine.py (Part-1 modularisation,2026-12-13).

Cohesive cluster: tiers. Methods are re-attached
to PredictionEngine by app/engine.py at import time; module-level
globals from app.engine are injected there too (late binding — no
import cycle).
"""
from __future__ import annotations


def _tier_for(self, symbol: str, tf: str, score: float,
              strength: float | None = None, *,
              direction: int | None = None,
              dirs_by_tf: dict | None = None,
              confidence: float | None = None) -> dict:
    """Return the full-size tier and disclose weak evidence beside it.

    A weak score, low confidence, missing certification, or absent
    confluence is risk information, not permission to withhold a side or
    reduce size. The directional ladder has already chosen a side; this
    function never reduces size for weak evidence; only a missing side
    returns watch-only because there is nothing to size. Measured
    calibration and hold-policy evidence remain visible in the reason.
    """
    import math as _m
    pool = [abs(float(v)) for v in
            (self.score_hist.get((symbol, tf), []) or []) if v is not None]
    source = "in-process score history"
    if len(pool) < 10:
        try:
            ring = self.hist.ring(self.hist.tf_key(symbol, tf, "score_abs"),
                                  200)
            ring_vals = [abs(float(v)) for v in list(ring)
                         if v is not None and abs(float(v)) > 0]
            if len(ring_vals) >= 10:
                pool, source = ring_vals, "persisted |score| ring"
        except Exception:
            pass
    med = sorted(pool)[len(pool) // 2] if len(pool) >= 10 else 0.0
    floor_s = max(0.02, 0.5 * med)
    x = abs(float(score)) / floor_s if floor_s > 0 else 0.0
    p_side = 1.0 / (1.0 + _m.exp(-min(20.0, x)))
    if not pool:
        source = ("absolute floor 0.02 (no score history yet) — provisional"
                  + (f"; voter agreement {float(strength):.2f}"
                     if strength is not None else ""))

    notes = ["full size by directive; weak evidence is disclosed, not gated"]
    if x <= 1.0:
        notes.append(f"weak fused score {abs(float(score)):.4f} is within "
                     f"the measured noise floor {floor_s:.4f} (x={x:.2f})")
    if confidence is not None:
        try:
            conf = float(confidence)
            from .config import asset_issue_floor
            floor = float(asset_issue_floor(symbol))
            if conf <= floor:
                notes.append(f"confidence {conf:.3f} is below reference "
                             f"floor {floor:.3f}; risk accepted")
        except Exception:
            pass
    no_side = direction == 0
    if no_side:
        notes.append("direction fallback is unavailable; nothing to size")

    try:
        from . import hold_policy as _hp
        if _hp.managed(symbol, tf):
            _hs = _hp.summary(symbol, tf)
            _nearest = _hp.nearest_measured(symbol, tf)
            if _hs.get("win_rate") is None:
                notes.append(f"hold-policy certification [{_hs.get('tier')}] "
                             "with win rate unmeasured")
            else:
                notes.append(f"hold-policy certification [{_hs.get('tier')}] "
                             f"measured win rate {100 * float(_hs['win_rate']):.1f}%")
            if (_nearest and _hs.get("win_rate") is None
                    and _nearest.get("tf_min") != _hp.TF_MINUTES.get(tf)):
                notes.append(str(_nearest.get("note") or "nearest measured lane disclosed"))
    except Exception:
        pass

    issue_note = "; ".join(notes)
    return {"tier": "watch-only" if no_side else "full",
            "p_side": round(p_side, 4),
            "noise_floor_s": round(floor_s, 5),
            "score_floor_ratio": round(x, 3),
            "calib_n": len(pool), "calib_source": source,
            "calib_provisional": len(pool) < 40,
            "weak_score": bool(x <= 1.0),
            "issue_note": issue_note,
            "tier_rule": issue_note}


def _direction_ladder(self, symbol: str, tf: str, score: float,
                      comps: list, brain: dict, prev_side: int,
                      impulse: dict | None = None,
                      conf: float = 0.0) -> tuple[int, str, float]:
    """THE side decision — always returns a side, and PRINTS which
    evidence decided it. The meta-combiner and the walk-forward-
    validated edge model run first (their own measured takeover
    rules); everything below them is ONE strict total order over
    evidence tiers — app/sidechain.py — where the first tier that
    holds evidence decides and nothing below it may re-flip (score
    when decisive -> forward record -> impulse state -> brain ->
    formula lean -> weak score -> lock continuity -> last bar).
    HOLD does not exist — the chain forces a side."""
    hist = self.score_hist.setdefault((symbol, tf), __import__("collections").deque(maxlen=60))
    hist.append(abs(score))
    try:
        self.hist.ring(self.hist.tf_key(symbol, tf, "score_abs"),
                       200).append(abs(float(score)))
    except Exception:
        pass
    if len(hist) >= 10:
        ordered = sorted(hist)
        med = ordered[len(ordered) // 2]
    else:
        med = 0.0
    floor = max(0.02, 0.5 * med)

    # rung 0 (advice §8.4): the meta-combiner takes the side ONLY with
    # a 40-window strict-sign record ≥ 53 % and ≥ the recipe
    try:
        take, take_msg = self.meta.takeover(tf)
    except Exception:
        take, take_msg = False, "meta unavailable"
    if take:
        def _comp_val(cid: int) -> float:
            for c in comps or []:
                if str(c.get("id")) == str(cid):
                    return float(c.get("value") or 0.0)
            return 0.0
        mp = self.meta.meta_pick({
            "score": score, "brain": _comp_val(97), "physics": _comp_val(99),
            "emotion": _comp_val(98), "news": _comp_val(100),
            "agent": _comp_val(101)})
        if mp in (1, -1):
            return (mp, f"{take_msg} → side {'UP' if mp > 0 else 'DOWN'}", floor)

    # The WALK-FORWARD-VALIDATED EDGE MODEL: computed and REPORTED
    # here, but its raw side does NOT decide. backtest/wr_matrix.py
    # settled 2,550 real decision points and the raw edge veto measurably
    # HURT win rate wherever it sat near the top of the chain (edge-first
    # pooled OOS 49.3% WR vs 53.3% without it at 2:1 — its 2:1 win rate
    # is 39.9%, below coin-flip, even though its EV is positive because
    # its wins are big). Its calibrated weight stays INSIDE the fused z
    # where it was fitted (edge_beta in _score_z), and its state is
    # published below — measured discipline, not omission.
    _em_side = 0   # the model's vote — an evidence input to the chain
    try:
        from . import edge_model as _em
        if _em.available():
            _st_e = self.feed.state(symbol)
            _pe = _em.predict(list(_st_e.closes), list(_st_e.highs or
                                                      _st_e.closes),
                              list(_st_e.lows or _st_e.closes),
                              list(_st_e.volumes or []),
                              list(_st_e.times or []))
            if _pe:
                self._edge_model = _pe   # reported in the reason block
                _em_side = int(_pe.get("side") or 0)
    except Exception:
        log.exception("edge model state failed %s/%s", symbol, tf)

    # ── THE SIDE CHAIN (app/sidechain.py) ─────────────────────────
    # One strict total order over evidence tiers — the FIRST tier
    # that holds evidence decides and nothing below it may re-flip.
    # This used to be five rungs here AND a second chain in
    # compute_asset (zero-fallback + hysteresis + impulse rescue +
    # forward rescue) whose answer this method then silently
    # overwrote — the deep contradiction the user found. Now there
    # is exactly one resolution and its trace is published with it.
    from . import sidechain
    _chain_resolve = sidechain.resolve
    try:
        from .trend_gate import trend as _tg_fn
        _trend_vote = int(_tg_fn(symbol, tf) or 0)
    except Exception:
        _trend_vote = 0
    _imp_reg = impulse or {}
    _imp_state = str(_imp_reg.get("state") or "")
    try:
        _fwd_c = _forward_pick(
            self, symbol, tf,
            {int(c.get("id")): float(c.get("value") or 0.0)
             for c in (comps or []) if c.get("id") is not None})
    except Exception:
        _fwd_c = {"side": 0, "edge": 0.0}
    # window-formula lean (non-directional components excluded) +
    # the genesis fusion vote, which earns its weight from its own
    # active-set record
    _lean_c = 0.0
    for c in comps or []:
        try:
            if int(c.get("id")) in NON_VOTING_IDS:
                continue
            _lean_c += float(c.get("contribution") or 0.0)
        except (TypeError, ValueError):
            continue
    try:
        self.genesis.vote()
        _g_vals = self._genesis_values.get((symbol, tf)) or {}
        _gscore = self.genesis.live_score(_g_vals)
        _g_term = float(_gscore.get("score") or 0.0) * float(
            _gscore.get("weight") or 0.0)
        if _g_term:
            _lean_c += _g_term
    except Exception:
        pass
    try:
        _cl_l = list(self.feed.state(symbol).closes or [])
        _last_l = (1 if _cl_l[-1] >= _cl_l[-2] else -1) \
            if len(_cl_l) >= 2 else 1
    except Exception:
        _last_l = 1
    # ── THE TAPE READ (app/tape_regime.py) ─────────────────────
    # Is the tape TRENDING (and who owns it) or FLUCTUATING? The
    # chain's coherence tier and its regime-conditional fades read
    # this; it is also published so the chart card can say in plain
    # words what the tape is doing (user 2026-11-29: "it doesn't
    # know about fluctuations ... it give buy signal on a clear
    # sell side").
    try:
        from . import tape_regime as _tr_mod
        from .config import TIMEFRAMES as _TFS
        _st_tr = self.feed.state(symbol)
        # lookback = THIS cell's window in bars: the chart horizon
        # the user means by "a clear sell side" (identical read in
        # the mandate guard — they may never disagree again)
        _tape = _tr_mod.read(
            list(_st_tr.closes or []),
            list(_st_tr.highs or _st_tr.closes or []),
            list(_st_tr.lows or _st_tr.closes or []),
            n=int(_TFS.get(tf, {}).get("minutes") or _tr_mod.N),
            times=list(_st_tr.times or []) or None)
    except Exception:
        log.exception("tape regime read failed %s/%s", symbol, tf)
        _tape = {}
    # NO MORE FLAT CARDS — the chain always returns a side. When it
    # bottoms out at the last bar it is labelled UNINFORMATIVE below
    # (the record says fade it when the streak is a chase — that
    # measured fade sits ABOVE this as the trend-fade tier; this
    # fallback is the coin flip that exists only so the window is
    # never skipped, and it never pretends to be more).
    # ── THE PHYSICS CONSENSUS (app/physics.py) ─────────────────
    # Eight physics estimators (kinematics, spectral, OU, thermo,
    # elasticity, Boltzmann, potential, diffusion); the measured
    # consensus speaks only past its artifact margin gate (train-
    # fitted; OOS 52.6% on 576 held-out readings). No scan: silent.
    try:
        from . import physics as _ph
        _phv = _ph.vote(list(_st_tr.closes or []), None, None,
                        list(_st_tr.volumes or []) or None,
                        W=int(_TFS.get(tf, {}).get("minutes") or 60))
    except Exception:
        log.exception("physics read failed %s/%s", symbol, tf)
        _phv = {"side": 0, "margin": 0.0, "blocks": {}}
    self._physics_last = dict(_phv)
    # ── Part 2 (2026-12): the mandated anti-trap / sleeve inputs
    #    (OFF-WR lift, 0 abstentions).  `pa_rejection` is the FADE
    #    direction, priority: cheap 20-bar liquidity sweep (the
    #    receipt-backed source, capture test 58.2 → 59.5) → a
    #    VERIFIED OB/breaker/sweep rejection on the freshest tf
    #    bar (price_action.analyze, memoised per new bar) →
    #    euphoria-panic (display emotion aggregate ±0.60 fades the
    #    crowd).  Part 6 (final hardening): the OB/emotion/VPIN
    #    sources are no longer static-disabled env flags — they
    #    ARM automatically under sidechain.trap_armed (Hurst <
    #    0.48 chop or Reynolds-style range exhaustion; a clear
    #    trending tape keeps them disarmed). Unconditional arming
    #    measured tier off 50.7% (run1 receipt) — the regime
    #    condition is the fix, not the flag.
    _pa_rejection = 0
    _cl2 = list(getattr(_st_tr, "closes", []) or [])
    _hi2 = list(getattr(_st_tr, "highs", None) or _cl2)
    _lo2 = list(getattr(_st_tr, "lows", None) or _cl2)
    if (len(_cl2) >= 22 and len(_hi2) == len(_cl2)
            and len(_lo2) == len(_cl2)):
        _hh2 = max(_hi2[-21:-1])
        _ll2 = min(_lo2[-21:-1])
        if _lo2[-1] < _ll2 and _cl2[-1] > _ll2:
            _pa_rejection = 1      # lows swept + closed back → LONG
        elif _hi2[-1] > _hh2 and _cl2[-1] < _hh2:
            _pa_rejection = -1     # highs swept + closed back → SHORT
    _emo_agg2 = 0.0
    try:
        _emo_agg2 = float(
            (((self.display_systems or {}).get((symbol, tf))
              or {}).get("emotion") or {}).get("aggregate") or 0.0)
    except Exception:  # noqa: BLE001 — display absent → 0.0
        _emo_agg2 = 0.0
    # Part 6: regime arming — Hurst over this cell's closes
    # (memoised per cell+bar) feeds sidechain.trap_armed together
    # with the tape regime already read above.
    _hurst2 = None
    try:
        import numpy as _np_h

        from . import edge_model as _em_h
        _hm = getattr(self, "_hurst_memo", None)
        if not isinstance(_hm, dict):
            _hm = self._hurst_memo = {}
        _cl_last = float(_cl2[-1]) if _cl2 else 0.0
        _prev_h = _hm.get((symbol, tf))
        if (_prev_h is None or _prev_h[0] != len(_cl2)
                or _prev_h[1] != _cl_last):
            _hurst2 = float(_em_h._hurst(
                _np_h.asarray(_cl2, dtype=float)))
            if len(_hm) > 64:
                _hm.clear()
            _hm[(symbol, tf)] = (len(_cl2), _cl_last, _hurst2)
        else:
            _hurst2 = float(_prev_h[2])
    except Exception:  # noqa: BLE001 — Hurst optional → tape-only
        _hurst2 = None
    from . import sidechain as _sc2
    _armed2 = bool(_sc2.trap_armed(hurst=_hurst2, tape=_tape))
    # flip gates: the sweep keeps its default-on OOS receipt. The
    # OB/emotion/vpin sources ARM only in regime-armed chop
    # (trap_armed) — unconditional arming measured off 50.7%.
    # Part 6 receipts: regime-armed OB measured OFF on both state
    # lineages — contaminated-era 51.9 → 50.7 AND clean fresh-state
    # 51.9 → 50.7 (the same −1.2pp, n270), plus pooled p95 wait
    # coverage 95.9 → 75.3 under fresh state. Four measurements,
    # one verdict: the PA-analyze OB flip does not pay OOS.
    _OB_FADE_ENABLE = False
    if (_OB_FADE_ENABLE and not _pa_rejection and _armed2):
        try:
            _memo_k = (symbol, tf, len(_cl2),
                       _cl2[-1] if _cl2 else 0.0)
            _memo = getattr(self, "_pa_ev_memo", None)
            if not isinstance(_memo, dict):
                _memo = {}
                self._pa_ev_memo = _memo
            if _memo_k not in _memo:
                from .config import TIMEFRAMES as _TF2
                from .price_action import analyze as _pa_an2
                _bars1m = [
                    {"t": int(_st_tr.times[i]),
                     "o": float(_st_tr.opens[i]),
                     "h": float(_st_tr.highs[i]),
                     "l": float(_st_tr.lows[i]),
                     "c": float(_st_tr.closes[i]),
                     "v": float(_st_tr.volumes[i])}
                    for i in range(len(_st_tr.times))
                    if _st_tr.times[i] > 0]
                _rep2 = _pa_an2(
                    symbol, tf, bars_1m=_bars1m,
                    price=float(_cl2[-1] if _cl2 else 0.0),
                    tf_minutes=int((_TF2.get(tf) or {}).get("minutes")
                                   or 40))
                _ev_side = 0
                for _ev2 in reversed(_rep2.get("events") or []):
                    if (_ev2.get("type") in ("OrderBlock", "Breaker",
                                             "SWEEP")
                            and str(_ev2.get("status") or "")
                            .startswith("VERIFIED")):
                        _ev_side = int(_ev2.get("direction") or 0)
                        break
                if len(_memo) > 512:
                    _memo.clear()
                _memo[_memo_k] = _ev_side
            _pa_rejection = int(_memo.get(_memo_k) or 0)
        except Exception:  # noqa: BLE001 — PA read optional
            _pa_rejection = 0
    if (not _pa_rejection and _armed2
            and abs(_emo_agg2) >= 0.60):
        _pa_rejection = -1 if _emo_agg2 > 0 else 1
    _p_long2 = None
    try:
        _em2 = getattr(self, "_edge_model", None) or {}
        _p_long2 = float(_em2.get("prob_up"))
    except (TypeError, ValueError):
        _p_long2 = None
    _vpin2 = None
    if _armed2:
        try:
            from .micro_alpha import vpin as _vpin_fn
            _vpin2 = float(_vpin_fn(
                {"c": _cl2, "v": list(getattr(_st_tr, "volumes", [])
                                      or []),
                 "taker_buy_v": list(
                     getattr(_st_tr, "taker_buy_v", None) or [])},
                len(_cl2) - 1))
            if math.isnan(_vpin2):    # NaN → no evidence
                _vpin2 = None
        except Exception:  # noqa: BLE001 — VPIN optional
            _vpin2 = None
    # Part 2: verified PA signals (pa_score / confluence / walls) —
    # {} until an analyse cycle stashes them; backtests stay no-fold.
    try:
        from .price_action import pa_sidechain_evidence as _pa_ev_fn
        _pa_fold_ev = _pa_ev_fn(symbol, tf)
    except Exception:  # noqa: BLE001 — PA fold optional
        _pa_fold_ev = {}
    _side, _src, _trace = _chain_resolve({
        "cell": (symbol, tf),
        "tape_regime": _tape,
        "phys_side": int(_phv.get("side") or 0),
        "phys_margin": float(_phv.get("margin") or 0.0),
        "score": float(score), "gate": float(floor),
        "conf": float(conf or 0.0),
        "lock": int(prev_side or 0),
        # ── Part 2: the mandated fold inputs ──
        "pa_rejection": _pa_rejection,
        **_pa_fold_ev,
        "p_long": _p_long2,
        "emotion_display": _emo_agg2,
        "vpin": _vpin2,
        # the edge model's raw vote is EVIDENCE: the per-cell chain
        # decides where (and whether) it may speak — the matrix
        # measured it winning in some cells and hurting in others
        "edge_side": _em_side,
        "fwd_side": int(_fwd_c.get("side") or 0),
        "fwd_edge": float(_fwd_c.get("edge") or 0.0),
        "imp_side": sidechain.regime_side(_imp_reg),
        "imp_conf": float(_imp_reg.get("confidence") or 0.0),
        "brain_side": int((brain or {}).get("polarity") or 0),
        "brain_str": float((brain or {}).get("strength") or 0.0),
        "lean": _lean_c,
        # the measured fade of the chase (56.2% fade vs 46.0% chase,
        # n=861; app.trend_gate is its hysteresis-latched state)
        "trend_sign": _trend_vote,
        "last_side": _last_l,
    })
    self._side_chain_last = {"trace": _trace, "source": _src}
    self._tape_regime_last = dict(_tape or {})
    return (_side,
            f"{_src} — chain decided {'UP' if _side > 0 else 'DOWN'} "
            f"(noise floor {floor:.4f}; tiers: "
            + ">".join(t["tier"] for t in _trace if t["side"] or
                       t["tier"] == _src) + ")",
            floor)

@staticmethod
def _mass_for_against(comps: list, side: int) -> dict:
    """§8.1: print the consensus as weighted mass for and against, plus
    the strongest supporters and opponents (4–6), and the non-directional
    subsystem votes separately (they modulate, never vote)."""
    for_mass = against = 0.0
    supporters: list[dict] = []
    opponents: list[dict] = []
    subsystems: dict[str, float] = {}
    for c in comps or []:
        contribution = float(c.get("contribution") or 0.0)
        try:
            fid = int(c.get("id"))
        except (TypeError, ValueError):
            fid = None
        if fid is None or fid in NON_VOTING_IDS:
            subsystems[c.get("name", "?")] = round(contribution, 5)
            continue
        sgn = 1 if contribution > 0 else -1
        if side == 0 or sgn == side:
            for_mass += abs(contribution)
            supporters.append(c)
        else:
            against += abs(contribution)
            opponents.append(c)
    supporters.sort(key=lambda c: -abs(float(c.get("contribution") or 0)))
    opponents.sort(key=lambda c: -abs(float(c.get("contribution") or 0)))
    pick = lambda lst: [{"name": c.get("name"), "value": c.get("value"),
                         "contribution": c.get("contribution")}
                        for c in lst[:6]]
    return {"for": round(for_mass, 5), "against": round(against, 5),
            "supporters": pick(supporters), "opponents": pick(opponents),
            "subsystem_votes": subsystems}

# ==================================================================
# Staged ANALYSE flow (2026-11-29 recompute order, user: "it calculates
# everything after I click analysis"): formulas → emotions → physics →
# news → hedge → brain recheck (4 brains × 2 rounds over every system)
# → AI review (OFFLINE AGENT first, then the optional user API) →
# recheck → final box (signal, 4 TPs, SL). Each stage carries its own
# timestamps — the "calculation period" the user sees from the moment
# ANALYSE is pressed. The FINAL numbers are computed by THIS click
# (never served from a prepared cache); window locks remain read-only
# (they change only at the window boundary).
# ==================================================================
ANALYSE_STAGES = ("formulas", "price_action", "emotions", "physics",
                  "news", "hedge", "brain_recheck", "ai_review",
                  "recheck", "final")

# ── WR-TIER GATE + FORECASTER (abstention feature, 2026-12-10) ──
def _tier_ctx(self, symbol: str, tf: str, pop: bool = False) -> tuple:
    """Resolve (enabled, tier) for this cell: the per-request context
    stashed by start_analyse wins when present (the UI's toggle +
    pill travel with the POST), else the live settings."""
    ctx = None
    if pop:
        ctx = self._analyse_ctx.pop((symbol, tf), None)
    s = getattr(getattr(self, "agents", None), "settings", None) or {}
    if isinstance(ctx, dict) and ctx.get("abstention") is not None:
        enabled = bool(ctx.get("abstention"))
    else:
        enabled = bool(s.get("abstention_enabled", False))
    tier = str((ctx or {}).get("tier") or s.get("abstention_tier")
               or "easy").lower()
    return enabled, tier

def _tier_win_record(self, symbol: str, tf: str, won: bool) -> None:
    """One settled live outcome for the online WR-tier controller.

    Feeds learning.TierWinController's rolling per-tier window —
    the self-correcting leg that tightens τ / steps R_T down when
    a tier's realized live WR dips below its button.  OFF mode
    records nothing (continuous has no tier to correct).
    """
    try:
        enabled, tier = self._tier_ctx(symbol, tf)
        if not enabled:
            return
        ctl = getattr(getattr(self, "learning", None),
                      "tier_win", None)
        if ctl is not None:
            ctl.record(tier, bool(won))
    except Exception:  # noqa: BLE001, S110 — advisory telemetry
        pass

def _tier_gate(self, symbol: str, tf: str, conf, *,
               entry=None, sl=None, direction=None,
               round_trip_bps: float | None = None,
               pop: bool = False, vpin: float | None = None) -> dict:
    """Calibrated gate for one card — ON mode only.

    Returns {enabled, tier, target, p, p_source, geometry, passed}.
    OFF → {"enabled": False} (the continuous path is untouched).
    p is ALWAYS the calibrated number: TierCalibrator lane at the
    selected geometry when it has evidence, else the shipped
    isotonic p_correct + Wilson LCB, else None → WAIT with the
    honest insufficient note (raw confidence is never compared).
    """
    if not hasattr(self, "_tier_s"):
        # fixtures build engines via __new__ — keep the composite
        # score carrier lazily initialized like other gate state
        self._tier_s = {}
    enabled, tier = self._tier_ctx(symbol, tf, pop=pop)
    if not enabled:
        return {"enabled": False, "tier": tier}
    from .calib import calibrated_win_prob, tier_calibrator
    from .mandate_cfg import tier_label, tier_target
    from .rr_geometry import (
        SUB1_TIGHT_MAX,
        TIER_CONFLUENCE_MIN_TARGET,
        VPIN_MAX_TIER,
        breakeven_win_rate,
        fair_share_r,
        project_p_at_r,
        regime_family,
        reynolds_regime,
        rolling_pct,
        tier_geometry,
        tier_rungs,
    )
    target = tier_target(tier)
    label = tier_label(tier)
    rungs = tier_rungs(target)
    # regime family for the (r_bucket, regime) N≥200 pool —
    # honest "unknown" when this cell's history is too thin
    fam: str | None = None
    try:
        fam = regime_family(self.feed.state(symbol).closes[-60:])
    except Exception:  # noqa: BLE001 — advisory, never gating
        fam = None
    base = calibrated_win_prob(symbol, tf, 2.0, conf,
                               target=target, regime=fam)
    p_base = base.get("p")
    out: dict = {"enabled": True, "tier": tier, "tier_label": label,
                 "target": target, "p_base": p_base,
                 "base_source": base.get("source"),
                 "base_n": base.get("n"),
                 "lcb_z": base.get("lcb_z"),
                 "bias_delta": base.get("bias_delta"),
                 "p": p_base, "p_source": base.get("source"),
                 "p_r": 2.0, "geometry": None, "passed": False,
                 "r_selected": 2.0}
    if p_base is None:
        out["reason"] = "calibration insufficient — no settled lane"
        return out
    # ── CLOSED-LOOP EMPIRICAL CUTOFF (mandate 2026-12-10) ──────
    # The PRIMARY floor check is the solved (τ_T, R_T), not the
    # isotonic quote: conf ≥ τ ∧ R ≤ R_T on the walk-verified
    # threshold (+2.5pp held-out margin).  The live self-
    # correcting controller (learning.TierWinController) tightens
    # τ and steps R_T down while the rolling live WR sits below
    # the floor.  cutoff None (rows cannot back a solve) falls
    # back to the legacy calibrated-p floor check below.
    cutoff = None
    cutoff_applied = None
    if rungs is not None:
        tc = getattr(self, "tier_calib", None) or tier_calibrator()
        try:
            cutoff = tc.cutoff_for(target, rungs,
                                   sym=symbol, tf=tf)
        except Exception:  # noqa: BLE001 — solver outage → legacy
            cutoff = None
        if cutoff:
            ctl = getattr(getattr(self, "learning", None),
                          "tier_win", None)
            adj = (ctl.adjustment(tier, target)
                   if ctl is not None else
                   {"active": False, "steps": 0, "tau_add": 0.0,
                    "rung_skip": 0, "why": "no controller"})
            tau_eff = min(0.99, float(cutoff["tau"])
                          + float(adj.get("tau_add") or 0.0))
            # step R_T down the ladder (tight→wide) by rung_skip
            ladder_asc = sorted(float(x) for x in rungs)
            try:
                idx = ladder_asc.index(float(cutoff["r_max"]))
            except ValueError:
                idx = len(ladder_asc) - 1
            idx = min(len(ladder_asc) - 1,
                      idx + int(adj.get("rung_skip") or 0))
            cutoff_applied = dict(cutoff)
            cutoff_applied["tau"] = round(tau_eff, 4)
            cutoff_applied["r_max"] = ladder_asc[idx]
            cutoff_applied["controller"] = adj
            out["cutoff"] = cutoff_applied
    if entry and sl and direction in (-1, 1) and float(entry) > 0:
        try:
            stop_bps = abs(float(entry) - float(sl)) / float(entry) * 1e4
        except (TypeError, ValueError, ZeroDivisionError):
            stop_bps = 0.0
        if stop_bps > 0:
            rt = round_trip_bps
            if not rt:
                from .horizon import asset_rt as _art
                rt = _art(symbol)
            # CLOSED-LOOP LADDER: the tier trades only its own
            # rungs (rr_geometry.TIER_R_RUNGS), capped at the
            # solved cutoff's R_T (controller-adjusted above).
            _lad = ({"r_max": float(cutoff_applied["r_max"])}
                    if cutoff_applied else {})
            geom = tier_geometry(
                stop_bps=stop_bps,
                round_trip_bps=float(rt or 0.0),
                # structure tiers: the solved empirical cutoff IS
                # the floor — geometry certifies fee clearance
                # only (a p ≥ target projection would reject the
                # sub-0.25R rungs the mandate requires)
                p_base=(None if target >=
                        TIER_CONFLUENCE_MIN_TARGET else p_base),
                r_base=2.0, target=target, **_lad)
            if geom.get("fee_clear"):
                out["fee_clear"] = geom["fee_clear"]
            out["geometry"] = geom
            r_sel = (float(geom["r"])
                     if geom.get("feasible") else None)
            r_fair = (fair_share_r(target)
                      if target >= 0.70 else None)
            cand = None
            if r_sel is not None:
                out["r_selected"] = r_sel
                # a directly fitted lane at the selected geometry
                # beats the projection (best data, same LCB rule)
                cand = calibrated_win_prob(symbol, tf, r_sel, conf,
                                           target=target,
                                           regime=fam)
                if not (cand.get("p") is not None and str(
                        cand.get("source") or "").startswith(
                            ("tier-lane", "tier-bucket"))):
                    cand = None
            if (cand is None and r_fair is not None
                    and r_sel != r_fair):
                # MEASURED-EVIDENCE HOP (parity with tier_wf): the
                # widest model rung has no lane/bucket evidence
                # here — query the fair-share rung the pools can
                # actually answer so the live gate and the
                # receipt share one geometry.
                r_sel = r_fair
                out["r_selected"] = r_sel
                cand = calibrated_win_prob(symbol, tf, r_sel, conf,
                                           target=target,
                                           regime=fam)
                if not (cand.get("p") is not None and str(
                        cand.get("source") or "").startswith(
                            ("tier-lane", "tier-bucket"))):
                    cand = None
            if cand is not None:
                out["p"] = cand["p"]
                out["p_source"] = cand["source"]
                out["p_r"] = r_sel
            elif r_sel is not None:
                # raw carry-over (no per-tier bias): the closed-
                # loop empirical cutoff replaces the old parametric
                # selection-bias subtraction as the instrument
                # that keeps hot projections from certifying a
                # floor — the mandate gates on score ≥ τ, not on
                # a de-biased quote.
                out["p"] = project_p_at_r(p_base, 2.0, r_sel)
                out["p_source"] = "projected-lcb (edge carry-over)"
                out["p_r"] = r_sel
            if (not geom.get("feasible")
                    and out.get("p") is None):
                # no rung clears the floor and beats fees, and no
                # measured lane answered — never pass on a
                # geometry that cannot exist
                out["infeasible"] = True
                out["reason"] = geom.get("reason")
            if out.get("p") is not None and r_sel is not None:
                # NET-EV FLOOR for Easy/Normal/OK (mandate):
                # strictly positive EV after fees on the p that
                # actually gates.  Hard/Extreme are certified by
                # the fee-clearance rule inside tier_geometry
                # (TP > 2.2 × round trip) instead — at R ≤ 0.40
                # the fee-inclusive breakeven outruns any
                # quotable p, so the EV floor would refuse every
                # sub-0.25R rung the mandate unlocks.  ev_net is
                # still reported for all tiers as telemetry.
                try:
                    _be = breakeven_win_rate(
                        stop_bps, r_sel * stop_bps,
                        float(rt or 0.0))
                    _ev_net = float(out["p"]) - _be
                except (TypeError, ValueError, ZeroDivisionError):
                    _ev_net, _be = None, None
                out["ev_net"] = (round(_ev_net, 4)
                                 if _ev_net is not None else None)
                if (target < TIER_CONFLUENCE_MIN_TARGET
                        and _ev_net is not None and _ev_net <= 0.0):
                    out["ev_failed"] = True
                    out["ev_breakeven"] = _be
                    if not out.get("reason"):
                        out["reason"] = (
                            f"net EV not positive at {r_sel:g}R "
                            f"(p {float(out['p']):.3f} <= "
                            f"breakeven {_be:.3f})")
    # ── MULTI-TF CONFLUENCE + VPIN TOXICITY (user order
    # 2026-12-10): hard(80%)/extreme(90%) additionally require the
    # tf1-tf3 trend consensus on THIS side and low VPIN toxicity
    # when the tape carries an aggressor split (vpin=None → honest
    # unavailable, never an invented value).  Same rule in
    # backtest/tier_wf — the receipt and the live gate agree.
    out["confluence"] = None
    out["sub1"] = None
    out["align"] = None
    if (target >= TIER_CONFLUENCE_MIN_TARGET
            and out.get("p") is not None
            and int(direction or 0) in (-1, 1)
            and not out.get("infeasible")):
        cc = self._tier_confluence(symbol, int(direction))
        vp_ok = True
        vp_note = "vpin unavailable on this tape"
        if vpin is not None:
            try:
                vp_ok = float(vpin) <= VPIN_MAX_TIER
                vp_note = (f"vpin {float(vpin):.3f} "
                           f"(max {VPIN_MAX_TIER})")
            except (TypeError, ValueError):
                vp_ok = True
        out["confluence"] = {"tf1_tf3": cc, "vpin": vpin,
                             "vpin_ok": vp_ok, "vpin_note": vp_note,
                             "tf1_tf3_required":
                                 target < 0.90 - 1e-9}
        fail: str | None = None
        # mandate item 2: HARD = tf1-tf3 same-sign MTF alignment;
        # EXTREME = top-decile MTF + low VPIN (its structure leg
        # is the align block below — tf1-tf3 unanimity is NOT in
        # extreme's contract, and forcing it starves the tier's
        # gated set to ~2 takes/walk)
        if target < 0.90 - 1e-9 and not cc.get("ok"):
            fail = (f"multi-TF alignment required for {label}: "
                    + str(cc.get("why") or "tf1-tf3 disagree"))
        if fail is None and not vp_ok:
            fail = (f"VPIN toxicity {float(vpin):.3f} > "
                    f"{VPIN_MAX_TIER}")
        # ── EXTREME: TOP-DECILE multi-TF alignment (mandate
        # 2026-12-10): the share of FRESH sibling timeframes on
        # this side must sit at/above the cell's own alignment
        # history's top decile (n < ALIGN_MIN_HISTORY →
        # unanimous-on-available; never an invented percentile).
        if fail is None and target >= 0.90 - 1e-9:
            out["align"] = self._tier_align_topdec(
                symbol, int(direction))
            if not out["align"].get("ok"):
                fail = ("extreme requires top-decile multi-TF "
                        "alignment: "
                        + str(out["align"].get("why") or
                              "alignment below the top decile"))
        # ── 3-LAYER SUB-1:1 TAIL FILTER (final precision pass,
        # user order 2026-12-10): hard/extreme taking at a TIGHT
        # rung (0.25R-0.55R) additionally needs (2) VPIN below its
        # own rolling 60th percentile AND a laminar flow regime
        # (Reynolds-style efficiency proxy), and (3) strictly
        # positive net EV after fees — layer (1) is the tf1-tf3
        # alignment above.  Unmeasurable legs pass WITH A NOTE —
        # never an invented value (same doctrine as vpin=None).
        r_sel_g = float(out.get("r_selected") or 2.0)
        if r_sel_g <= SUB1_TIGHT_MAX + 1e-9:
            vp_rel_ok = True
            vp_rel_note = "vpin rolling p60 unavailable"
            vp_p60 = None
            if vpin is not None:
                try:
                    _vh = getattr(self, "_vpin_hist", None)
                    if _vh is None:
                        _vh = {}
                        self._vpin_hist = _vh
                    _dq = _vh.setdefault((symbol, tf),
                                         deque(maxlen=120))
                    _dq.append(float(vpin))
                    if len(_dq) >= 20:
                        vp_p60 = rolling_pct(list(_dq), 0.60)
                        if vp_p60 is not None:
                            vp_rel_ok = float(vpin) < vp_p60
                            vp_rel_note = (
                                f"vpin {float(vpin):.3f} vs its "
                                f"rolling p60 {vp_p60:.3f}")
                    else:
                        vp_rel_note = (
                            f"rolling vpin n={len(_dq)} < 20 — "
                            "p60 leg unavailable")
                except Exception:  # noqa: BLE001 — advisory leg
                    vp_rel_ok = True
            flow = {"ok": None, "regime": "unknown",
                    "why": "no closes on this engine"}
            try:
                flow = reynolds_regime(
                    self.feed.state(symbol).closes[-40:])
            except Exception:  # noqa: BLE001, S110 — advisory leg
                pass
            lam_ok = (True if flow.get("ok") is None
                      else bool(flow.get("ok")))
            ev = out.get("ev_net")
            if ev is None:
                ev = (out.get("geometry") or {}).get("ev")
            try:
                if target >= TIER_CONFLUENCE_MIN_TARGET:
                    # hard/extreme certify net positivity via the
                    # fee-clearance rule inside tier_geometry
                    # (TP > 2.2 × round trip) — the EV leg would
                    # refuse every sub-0.25R rung by construction
                    ev_ok = True
                else:
                    ev_ok = ev is None or float(ev) > 0.0
            except (TypeError, ValueError):
                ev_ok = True
            out["sub1"] = {"r": r_sel_g, "vpin_p60": vp_p60,
                           "vpin_rel_ok": vp_rel_ok,
                           "vpin_note": vp_rel_note,
                           "reynolds": flow, "laminar_ok": lam_ok,
                           "ev": ev, "ev_ok": ev_ok}
            if not (vp_rel_ok and lam_ok and ev_ok):
                fail = fail or (
                    f"sub-1:1 tail filter for {label} at "
                    f"{r_sel_g:g}R — "
                    + ("; ".join(x for x in (
                        None if vp_rel_ok else vp_rel_note,
                        None if lam_ok else
                        f"flow regime {flow.get('regime')}",
                        None if ev_ok else f"net EV {ev} ≤ 0",
                    ) if x)))
        if fail:
            out["confluence_failed"] = True
            out["reason"] = fail
    # FLOOR VERDICT: the solved empirical cutoff (score ≥ τ ∧
    # R ≤ R_T) when one exists; otherwise the legacy calibrated-p
    # floor check (cold store — never raw confidence).
    # COMPOSITE EDGE SCORE S (mandate item 1): the rank the
    # empirical cutoff was solved on — the confidence composite
    # (isotonic × Wilson LCB).  Structure (tf1-tf3 unanimity,
    # top-decile alignment, VPIN) is enforced as GATE FILTERS
    # below — on the receipt walk its rank factors measured
    # anti-correlated (structure-clean realized 76-84% vs pooled
    # 85.7% at extreme), so weighting the rank by them would
    # select the worst rows.
    _s = round(min(max(float(conf or 0.0), 0.0), 1.0), 4)
    out["score_s"] = _s
    if cutoff_applied is not None:
        _score_ok = float(out["score_s"]) >= float(
            cutoff_applied["tau"]) - 1e-12
        _r_ok = (out.get("r_selected") is not None
                 and float(out["r_selected"]) <= float(
                     cutoff_applied["r_max"]) + 1e-9
                 and bool((out.get("geometry") or {}).get(
                     "feasible")))
        out["cutoff_passed"] = bool(_score_ok and _r_ok)
        if not out["cutoff_passed"] and not out.get("reason"):
            out["reason"] = (
                f"empirical cutoff not met (score "
                f"{float(out['score_s']):.3f} < τ "
                f"{cutoff_applied['tau']:.3f} or R > "
                f"{cutoff_applied['r_max']:g})"
                if not _score_ok else
                f"no ladder rung ≤ R_T {cutoff_applied['r_max']:g} "
                f"available for this geometry")
        _floor_ok = out["cutoff_passed"]
    else:
        out["cutoff_passed"] = None
        _floor_ok = (out.get("p") is not None
                     and float(out["p"]) >= target)
    out["passed"] = (not out.get("infeasible")
                     and not out.get("confluence_failed")
                     and not out.get("ev_failed")
                     and _floor_ok)
    if out["passed"]:
        self._tier_rr[(symbol, tf)] = float(out.get("r_selected")
                                            or 2.0)
        self._tier_s[(symbol, tf)] = out.get("score_s")
        # arrival bookkeeping: the hazard ring the forecaster reads.
        # DEDUPE (pending defect): site1+site2 both fire inside one
        # analyse run — one arrival per 60s window, never a pair.
        try:
            _ring = self.hist.ring(self.hist.tf_key(symbol, tf,
                                                    "tier_arrival"),
                                   500)
            _now = time.time()
            _last = _ring[-1] if len(_ring) else None
            if _last is None or _now - float(_last) > 60.0:
                _ring.append(_now)
        except Exception:  # noqa: BLE001, S110 — history advisory
            pass
    else:
        self._tier_rr[(symbol, tf)] = 2.0
        self._tier_s[(symbol, tf)] = None
    return out

def _tier_confluence(self, symbol: str, direction: int) -> dict:
    """tf1+tf2+tf3 trend consensus from the latest finalized calls.

    The agree gate reads `self._last_dirs` — the newest finalized
    direction per (symbol, tf) stamped by the display pass — for
    the three trend timeframes.  All three must be non-flat, fresh
    (< 12h), unanimous and on the trade's side.
    """
    from .config import TF_ORDER
    from .rr_geometry import TIER_CONFLUENCE_TFS
    now = time.time()
    dirs: dict[str, int] = {}
    for tf2 in TIER_CONFLUENCE_TFS:
        if tf2 not in TF_ORDER:
            continue
        rec = self._last_dirs.get((symbol, tf2))
        if not rec:
            return {"ok": False, "dirs": dirs,
                    "why": f"no finalized {tf2} call yet"}
        try:
            ts, d = float(rec[0]), int(rec[1] or 0)
        except (TypeError, ValueError, IndexError):
            return {"ok": False, "dirs": dirs,
                    "why": f"unreadable {tf2} direction record"}
        if now - ts > 12 * 3600:
            return {"ok": False, "dirs": dirs,
                    "why": (f"{tf2} call is stale "
                            f"({round((now - ts) / 3600, 1)}h old)")}
        dirs[tf2] = d
    if not dirs:
        return {"ok": False, "dirs": dirs, "why": "no timeframes"}
    if any(v == 0 for v in dirs.values()):
        return {"ok": False, "dirs": dirs,
                "why": f"a timeframe is flat ({dirs})"}
    if len(set(dirs.values())) != 1:
        return {"ok": False, "dirs": dirs,
                "why": f"tf1-tf3 disagree ({dirs})"}
    if direction not in (-1, 1) or set(dirs.values()) != {direction}:
        return {"ok": False, "dirs": dirs,
                "why": "tf1-tf3 consensus opposes this side"}
    return {"ok": True, "dirs": dirs, "why": "tf1-tf3 agree"}

def _tier_align_topdec(self, symbol: str, direction: int) -> dict:
    """Extreme's TOP-DECILE multi-TF alignment leg.

    Score = share of fresh (≤12h, non-flat) sibling timeframes
    whose finalized direction is the trade's side.  With ≥
    ALIGN_MIN_HISTORY prior scores on this cell the leg passes
    when the current score reaches the rolling ALIGN_TOP_DECILE
    quantile of its own history; thinner history demands
    unanimity on the available readings — an honest fallback,
    never a fabricated percentile.
    """
    from .config import TF_ORDER
    from .rr_geometry import (
        ALIGN_MIN_HISTORY,
        ALIGN_TOP_DECILE,
        rolling_pct,
    )
    now = time.time()
    fresh: list[int] = []
    for tf2 in TF_ORDER:
        rec = self._last_dirs.get((symbol, tf2))
        if not rec:
            continue
        try:
            ts, d = float(rec[0]), int(rec[1] or 0)
        except (TypeError, ValueError, IndexError):
            continue
        if now - ts > 12 * 3600 or d == 0:
            continue
        fresh.append(d)
    if not fresh:
        return {"ok": False, "score": None, "threshold": None,
                "history_n": 0,
                "why": "no fresh sibling timeframe readings"}
    score = sum(1 for d in fresh if d == direction) / len(fresh)
    hist = getattr(self, "_align_hist", None)
    if hist is None:
        hist = {}
        self._align_hist = hist
    ring = hist.setdefault(symbol, deque(maxlen=200))
    n = len(ring)
    threshold: float | None = None
    if n >= ALIGN_MIN_HISTORY:
        threshold = rolling_pct(list(ring), ALIGN_TOP_DECILE)
        ring.append(score)
        if threshold is None:
            threshold = 1.0
        ok = score >= threshold - 1e-9
        return {"ok": ok, "score": round(score, 4),
                "threshold": round(threshold, 4),
                "history_n": n, "fresh": len(fresh),
                "why": (f"alignment {score:.0%} of {len(fresh)} "
                        f"fresh tfs vs top-decile threshold "
                        f"{threshold:.0%} (n={n} history)")}
    ring.append(score)
    ok = score >= 1.0 - 1e-9
    return {"ok": ok, "score": round(score, 4), "threshold": None,
            "history_n": n, "fresh": len(fresh),
            "why": (f"alignment {score:.0%} of {len(fresh)} fresh "
                    f"tfs · history n={n} < {ALIGN_MIN_HISTORY} → "
                    + ("unanimous readings required"
                       if not ok else
                       "unanimous — clears the fallback"))}

def _tier_forecast(self, symbol: str, tf: str, *, gate: dict,
                   direction=None, conf=None, price=None,
                   sigma=None) -> dict:
    """The Future Trade Window Forecaster payload for a held card."""
    from .config import TIMEFRAMES
    from .horizon import fpt_trigger_price, next_trade_forecast, wait_quantiles
    tfm = float((TIMEFRAMES.get(tf) or {}).get("minutes") or 60)
    try:
        ts = [float(x) for x in self.hist.ring(
            self.hist.tf_key(symbol, tf, "tier_arrival"), 500)]
    except Exception:  # noqa: BLE001
        ts = []
    from itertools import pairwise
    # The ring stores wall-clock epochs (seconds); the hazard needs
    # gaps in THIS timeframe's bars — the old seconds-as-bars read
    # inflated every countdown to nonsense (part of the forecaster
    # defect the user reported).
    gaps = [round((b - a) / (tfm * 60.0), 3)
            for a, b in pairwise(ts) if b >= a]
    wait = wait_quantiles(gaps)
    # Cross-asset radar (user order 2026-12-10): scan the whole
    # cell matrix for the earliest qualifying (symbol, tf) at THIS
    # tier.  p is the calibrated base-geometry (2:1) number — no
    # entry/stop exists for cells that have not been analysed, so
    # the uniform comparison is the base probability vs the tier
    # floor.  Non-ready cells quote their own hazard p50.
    cells: list = []
    try:
        from .calib import calibrated_win_prob as _cwp_r
        from .config import SYMBOL_ORDER
        from .config import TF_ORDER as _TFs_r
        _tgt_r = float(gate.get("target") or 0.0)
        for s2 in SYMBOL_ORDER:
            for tf2 in _TFs_r:
                rr2 = self.last_result.get((s2, tf2)) or {}
                conf2 = rr2.get("confidence")
                if conf2 is None:
                    continue
                try:
                    p2 = _cwp_r(s2, tf2, 2.0, conf2,
                                target=_tgt_r).get("p")
                except Exception:  # noqa: BLE001
                    p2 = None
                ready = p2 is not None and p2 >= _tgt_r
                tfm2 = float((TIMEFRAMES.get(tf2)
                              or {}).get("minutes") or 60)
                eta: float | None = 0.0 if ready else None
                if not ready:
                    try:
                        ts2 = [float(x) for x in self.hist.ring(
                            self.hist.tf_key(s2, tf2,
                                             "tier_arrival"), 500)]
                    except Exception:  # noqa: BLE001
                        ts2 = []
                    g2 = [round((b - a) / (tfm2 * 60.0), 3)
                          for a, b in pairwise(ts2) if b >= a]
                    w2 = wait_quantiles(g2)
                    eta = round(float(w2.get("p50_bars") or 0.0)
                                * tfm2, 1)
                cells.append({"symbol": s2, "tf": tf2,
                              "ready": bool(ready),
                              "p": p2, "target": _tgt_r,
                              "eta_minutes": eta})
    except Exception:  # noqa: BLE001
        cells = []
    px = None
    try:
        if price:
            px = float(price)
        elif entry := getattr(self, "_tier_entry", None):
            px = float(entry)
    except (TypeError, ValueError):
        px = None
    sig = None
    try:
        if sigma:
            sig = float(sigma)
    except (TypeError, ValueError):
        sig = None
    t_long = t_short = None
    if px and sig:
        mins = float(wait.get("p50_bars") or 0.0) * tfm
        t_long = fpt_trigger_price(px, sig, tfm, mins, True)
        t_short = fpt_trigger_price(px, sig, tfm, mins, False)
    tape = None
    try:
        tape = str((getattr(self, "_tape_regime_last", None)
                    or {}).get("state") or "") or None
    except Exception:  # noqa: BLE001
        tape = None
    return next_trade_forecast(
        now=time.time(), wait=wait, tf_minutes=tfm,
        symbol=symbol, tf=tf, current_price=px, sigma_per_bar=sig,
        trigger_long=t_long, trigger_short=t_short,
        direction=int(direction or 0),
        session_state=None, tape_state=tape,
        tier=gate.get("tier"), target=gate.get("target"),
        calibrated_p=gate.get("p"), cells=cells)

