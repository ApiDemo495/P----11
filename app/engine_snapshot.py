"""Read-only snapshot, branch_stats, and sleeve_block builders (extracted from app/engine.py)."""
from __future__ import annotations

import logging
import math
import time
from typing import Any

from . import levels as _levels
from .clock import grc_id, next_grc_ts, seconds_to_next_grc
from .config import (
    BRAIN_COMPONENT_ID,
    EMOTION_COMPONENT_ID,
    HEDGE_COMPONENT_ID,
    NEWS_CATEGORIES,
    NEWS_COMPONENT_ID,
    PHYSICS_COMPONENT_ID,
    SYMBOL_ORDER,
    TF_ORDER,
    TIMEFRAMES,
    TRIGGER_PANEL_ASSETS,
    WEIGHT_IDS,
)
from .engine_geometry import (
    _committee_block,
    _metacog_block,
    _reside_published_geometry,
    _sync_block,
)
from .formulas import FORMULA_FUNCTIONS, FORMULA_NAMES
from .silence import record as _silence_rec
from .silence import report as _silence_report
from .sleeves import evaluate_sleeves
from .sleeves import load_registry as load_sleeve_registry

log = logging.getLogger("engine.snapshot")

def branch_stats(engine: Any, d: dict, price: float, now: float,
                 tf: str) -> dict | None:
    """PROBABILITY BRANCHES (old-app inspiration): where price can go
    inside this window — quantile bands, P(target before stop),
    P(close down). Driftless-Brownian approximations on the remaining
    window (labelled `approx`); never presented as measurements."""
    try:
        dirn = int(d.get("direction") or 0)
        sl = float(d.get("sl") or 0.0)
        # the barrier pair is the cycle's gated TP/SL (locked-entry
        # anchored) — targets[0] is the 5-minute sub-frame, whose
        # tiny distance made the panel read 0%/0%/100%
        targets = d.get("targets") or []
        tp1 = float(d.get("tp") or 0.0) or (
            float((targets[0] or {}).get("level") or 0.0)
            if targets else 0.0)
        # STAGE-1 CALIBRATION FIX (2026-12-09): the settle audit
        # grades first-touch against ANY ladder target — the nearest
        # locked level still AHEAD of price is the barrier the window
        # is actually decided by (TP1 books the trade), while the far
        # macro TP only decided the panel, so forecasts ran ~50x below
        # the realised touch rate (1.6% predicted vs 82% TP-first).
        # The macro TP stays the default when no ladder exists.
        if dirn in (-1, 1) and price > 0 and targets:
            _ahead = [float(t.get("level") or 0.0) for t in targets
                      if t.get("level") and (
                          (float(t.get("level")) > price) if dirn > 0
                          else (float(t.get("level")) < price))]
            if _ahead:
                tp1 = max(_ahead) if dirn < 0 else min(_ahead)
        # A barrier that has ALREADY been touched is a resolved window,
        # not a reason to blank the panel. The old early-return threw
        # away the measured distribution too, so the whole
        # Probability-Branches chart (bands, median, NOW marker,
        # target / stop zones) rendered empty for the rest of the
        # window. Keep the empirical/fan computation, then state the
        # outcome plainly: a first touch of the target IS P(target
        # before stop) = 100% for this window.
        resolved: dict | None = None
        if dirn in (-1, 1) and price > 0 and tp1 > 0 and sl > 0:
            tp_touched = (price >= tp1 if dirn > 0 else price <= tp1)
            sl_touched = (price <= sl if dirn > 0 else price >= sl)
            hit_name = ("TP" if tp_touched else "SL" if sl_touched else None)
            # ANY ladder target counts as the graded "target" touch
            # (the settle audit reads target_hit events for every k)
            # Only a rung AT the active target (tp1) counts. A stale
            # rung that was hit behind price (e.g. k=1 locked below
            # entry) used to mark the window "target already touched"
            # while the forecast target was still untouched.
            _any_hit = any(
                str(t.get("status") or "") == "hit"
                and t.get("level") and tp1 > 0
                and abs(float(t.get("level")) - tp1) / tp1 < 1e-6
                for t in targets)
            if (d.get("contract_tp_hit") or d.get("sl_observed")
                    or tp_touched or sl_touched or _any_hit):
                tpf = bool(d.get("contract_tp_hit") or tp_touched
                           or _any_hit)
                slf = bool(d.get("sl_observed") or sl_touched) and not tpf
                resolved = {
                    "tp_first": tpf,
                    "sl_first": slf,
                    "barrier": ("target already touched" if tpf else
                                "stop already touched" if slf else
                                f"price at/past {hit_name}"),
                }
        if not dirn or price <= 0 or sl <= 0 or tp1 <= 0:
            return None
        rem_s = float(d.get("countdown_s") or 0)
        if rem_s <= 0:
            rem_s = max(1.0, float(d.get("cycle_end") or 0) - now)
        candle_min = float(
            (TIMEFRAMES.get(tf) or {}).get("minutes", 1) or 1)
        # ── EMPIRICAL probabilities (the real fix): replay the
        # actual 1-minute bar path over every historical start on
        # this asset's tape, translate today's TP/SL distances (in
        # bps) onto each start, and COUNT first touches. No
        # driftless formula, no invented distribution — measured
        # frequencies with the sample size printed next to them.
        # A bar that hits both barriers counts as STOP first
        # (conservative; also counted in `ambig`).
        _sym = d.get("symbol") or "BTC"
        # self may be None in the pure-function contract tests; the
        # empirical replay then simply has no tape and the driftless
        # fallback below answers instead of raising.
        _feed = getattr(engine, "feed", None)
        _st = _feed.state(_sym) if _feed is not None else None
        _cl = list(_st.closes or []) if _st is not None else []
        _hi = list(_st.highs or _cl) if _st is not None else []
        _lo = list(_st.lows or _cl) if _st is not None else []
        _rem_min = max(1, int(round(rem_s / 60.0)))
        _nb = min(len(_cl), len(_hi), len(_lo))
        # Part-5 perf: the empirical replay is O(tape × rem_min) per
        # call — every snapshot walked all 129 600 bars × up to 240
        # steps on the event loop. Cap the sample at the most recent
        # 12 000 bars (≥3× the longest 4 h window, thousands of
        # starts) and keep `tape_off` so a consumer can map slice
        # indices back to absolute tape positions.
        _off = 0
        if _nb > 12_000:
            _off = _nb - 12_000
            _cl = _cl[_off:]
            _hi = _hi[_off:]
            _lo = _lo[_off:]
            _nb = len(_cl)
        if _nb >= _rem_min + 20 and price > 0:
            _tpb = abs(tp1 - price) / price
            _slb = abs(price - sl) / price
            _n = _tpn = _sln = _amb = _up = 0
            _rets = {0.25: [], 0.5: [], 0.75: [], 1.0: []}
            # PRECISION PASS: unconditional frequencies mix every
            # regime together. Also count the subset of historical
            # starts whose SETUP matches now — (a) 5-bar momentum
            # agreeing with the direction, (b) realised-vol regime
            # (10-bar vol above/below the tape median). Conditional
            # frequencies on matched setups are sharper estimates;
            # they are reported alongside, never instead of, the
            # unconditional ones, each with its own n.
            _nc = _tpc = _slc = 0                    # momentum-matched
            _nd = _tpd = _sld = 0                    # direction-matched
            _rets_c = {0.25: [], 0.5: [], 0.75: [], 1.0: []}
            # ONE pass: 10-bar rolling volatility per index (the old
            # `_vol_at` rebuilt the same window for every start —
            # O(n^2) and a third of the snapshot build)
            _vol_idx: list = [None] * _nb
            # direction-matched returns: windows whose own 5-bar
            # momentum agreed with TODAY'S side. The fan is drawn from
            # this subset when it is thick enough, so a bullish window
            # carries the drift of bullish windows instead of the
            # unconditional median (which sloped into the SL).
            _rets_d = {0.25: [], 0.5: [], 0.75: [], 1.0: []}
            for _vi in range(10, _nb):
                _vr = [(_cl[_vj] - _cl[_vj - 1]) / _cl[_vj - 1]
                       for _vj in range(_vi - 9, _vi + 1)
                       if _cl[_vj - 1] > 0]
                if len(_vr) >= 8:
                    _vm = sum(_vr) / len(_vr)
                    _vol_idx[_vi] = (sum((x - _vm) ** 2 for x in _vr)
                                     / len(_vr)) ** 0.5
            _vols = [v for v in _vol_idx if v is not None]
            _vol_med = sorted(_vols)[len(_vols) // 2] if _vols else 0.0

            def _vol_at(i0):
                return _vol_idx[i0] if 0 <= i0 < _nb else None
            _cur_vol = _vol_at(_nb - 1)
            _cur_mom = (1 if _nb >= 6 and _cl[-1] > _cl[-6]
                        else -1 if _nb >= 6 else 0)
            _maxi = _nb - _rem_min
            # sample the historical starts: 1-in-1 for short windows,
            # 1-in-4 for the 4-hour one (still thousands of starts, and
            # `n` is printed next to every probability, so the reader
            # always knows the sample size)
            _step = (1 if _maxi <= 400 else
                     2 if _maxi <= 2000 else 4)
            for _i0 in range(0, _maxi, _step):
                _p0 = _cl[_i0]
                if _p0 <= 0:
                    continue
                _tpl = _p0 * (1 + dirn * _tpb)
                _sll = _p0 * (1 - dirn * _slb)
                _oc = 0                              # 1 tp / -1 sl first
                for _j in range(_i0 + 1, _i0 + _rem_min + 1):
                    _ht = (_hi[_j] >= _tpl) if dirn > 0 else (_lo[_j] <= _tpl)
                    _hs = (_lo[_j] <= _sll) if dirn > 0 else (_hi[_j] >= _sll)
                    if _ht and _hs:
                        _amb += 1
                        _oc = -1
                        break
                    if _ht:
                        _oc = 1
                        break
                    if _hs:
                        _oc = -1
                        break
                if _oc > 0:
                    _tpn += 1
                elif _oc < 0:
                    _sln += 1
                _n += 1
                # matched-setup subset: momentum agrees AND vol regime
                # matches the current one (both measured, both cheap)
                _mom_i = (1 if _i0 >= 5 and _cl[_i0] > _cl[_i0 - 5]
                          else -1 if _i0 >= 5 else 0)
                _v_i = _vol_at(_i0)
                _match = (_mom_i == dirn and _cur_mom == dirn
                          and (_v_i is None or _cur_vol is None
                               or (_v_i > _vol_med) == (_cur_vol > _vol_med)))
                if _match:
                    _nc += 1
                    if _oc > 0:
                        _tpc += 1
                    elif _oc < 0:
                        _slc += 1
                    for _f, _lst in _rets_c.items():
                        _k = _i0 + max(1, int(round(_rem_min * _f)))
                        _lst.append(_cl[_k] / _p0 - 1.0)
                if _mom_i == dirn:
                    _nd += 1
                    if _oc > 0:
                        _tpd += 1
                    elif _oc < 0:
                        _sld += 1
                    for _f, _lst in _rets_d.items():
                        _k = _i0 + max(1, int(round(_rem_min * _f)))
                        _lst.append(_cl[_k] / _p0 - 1.0)
                if _cl[_i0 + _rem_min] > _p0:
                    _up += 1
                for _f, _lst in _rets.items():
                    _k = _i0 + max(1, int(round(_rem_min * _f)))
                    _lst.append(_cl[_k] / _p0 - 1.0)
            if _n >= 20:
                def _q(vals, qv):
                    s = sorted(vals)
                    return s[min(len(s) - 1, max(0, int(qv * len(s))))]
                _bands = []
                # p10/p90 alongside the p05/p95 outer pair (2026-12
                # order: the chart's 10th–90th spread must be fed by
                # real p10/p90 keys, not relabelled p05/p95)
                for _qv in (0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95):
                    _bands.append({
                        "f": _qv,
                        "level": round(price * (1 + _q(_rets[1.0], _qv)), 6)})
                _end = _rets[1.0]
                _mu = sum(_end) / len(_end)
                _sig = (sum((x - _mu) ** 2 for x in _end)
                        / len(_end)) ** 0.5
                # ── DRIFT-ALIGNED FAN (audit §4.2) ────────────────
                # Draw the cone from the most specific honest subset:
                # setup-matched (momentum+vol) > direction-matched
                # (momentum) > all windows. The old code always drew
                # the unconditional quantiles, so a BULLISH window's
                # q50 could slope straight into the SL. The subset and
                # its n are printed, and if the median still points
                # against the call the payload says so ("against")
                # instead of implying support that is not in the tape.
                if _nc >= 50 and len(_rets_c[1.0]) >= 50:
                    _fan_src = _rets_c
                    _fan_basis = f"setup-matched (momentum+vol) n={_nc}"
                elif len(_rets_d[1.0]) >= 30:
                    _fan_src = _rets_d
                    _fan_basis = (f"direction-matched (momentum) "
                                  f"n={len(_rets_d[1.0])}")
                else:
                    _fan_src = _rets
                    _fan_basis = f"all windows n={_n}"
                _fan = [{"f": 0.0, "q05": round(price, 6),
                         "q10": round(price, 6),
                         "q25": round(price, 6), "q50": round(price, 6),
                         "q75": round(price, 6),
                         "q90": round(price, 6),
                         "q95": round(price, 6)}]
                for _f in (0.25, 0.5, 0.75, 1.0):
                    _vals = _fan_src.get(_f) or _rets[_f]
                    _fan.append({
                        "f": _f,
                        "q05": round(price * (1 + _q(_vals, 0.05)), 6),
                        "q10": round(price * (1 + _q(_vals, 0.10)), 6),
                        "q25": round(price * (1 + _q(_vals, 0.25)), 6),
                        "q50": round(price * (1 + _q(_vals, 0.50)), 6),
                        "q75": round(price * (1 + _q(_vals, 0.75)), 6),
                        "q90": round(price * (1 + _q(_vals, 0.90)), 6),
                        "q95": round(price * (1 + _q(_vals, 0.95)), 6)})
                _drift_bps = (round((_fan[-1]["q50"] / price - 1.0) * 1e4, 1)
                              if price else 0.0)
                _fan_drift = ("flat" if abs(_drift_bps) < 1.0
                              else "with" if (_drift_bps > 0) == (dirn > 0)
                              else "against")

                def _wilson(k, n):
                    if not n:
                        return [0.0, 0.0]
                    z, ph = 1.96, k / n
                    den = 1 + z * z / n
                    cen = (ph + z * z / (2 * n)) / den
                    half = z * ((ph * (1 - ph) / n
                                 + z * z / (4 * n * n)) ** 0.5) / den
                    return [round(max(0.0, cen - half), 4),
                            round(min(1.0, cen + half), 4)]
                # ── THE GRADED FORECAST (Stage-1) ───────────────
                # The settle audit only grades windows where a
                # barrier WAS touched, so its y lives in
                # P(target | touch) space — and the engine chose
                # this side under momentum, so condition on the
                # most specific subset that still has enough
                # touches to estimate it (setup > direction > all).
                _pt_cond = None
                _pt_n = 0
                for _ns, _tps, _sls in ((_nc, _tpc, _slc),
                                       (_nd, _tpd, _sld),
                                       (_n, _tpn, _sln)):
                    if _ns >= 30 and (_tps + _sls) >= 10:
                        _pt_cond = _tps / (_tps + _sls)
                        _pt_n = _ns
                        break
                # (the fan itself is built once, above, from the
                # most specific honest subset — no second rebuild)
                out = {
                    "approx": True,
                    "method": "empirical-first-touch",
                    "fan_basis": _fan_basis,
                    # does the median path point the way the call
                    # does? "with" / "against" / "flat" — measured,
                    # never assumed (audit §4.2)
                    "fan_drift": _fan_drift,
                    "drift_bps": _drift_bps,
                    "n": _n, "ambig": _amb,
                    # part-5: absolute tape offset of the replay
                    # sample (0 = the full tape was used)
                    "tape_off": _off,
                    # Wilson 95% intervals: a probability without
                    # its uncertainty is a claim; with n it is a
                    # measurement. EV = counted expectancy of the
                    # barrier pair in bps from the current price.
                    "ci_target": _wilson(_tpn, _n),
                    "ci_stop": _wilson(_sln, _n),
                    "ev_bps": round((_tpn / _n) * _tpb * 1e4
                                    - (_sln / _n) * _slb * 1e4, 1),
                    "p_target_cond": (round(_tpc / _nc, 4)
                                      if _nc >= 30 else None),
                    "n_cond": _nc,
                    "ev_bps_cond": (round((_tpc / _nc) * _tpb * 1e4
                                          - (_slc / _nc) * _slb * 1e4, 1)
                                    if _nc >= 30 else None),
                    "p_target": round(_tpn / _n, 4),
                    "p_stop": round(_sln / _n, 4),
                    "p_between": round(1 - _tpn / _n - _sln / _n, 4),
                    # P(target | a barrier was touched) on the best
                    # matched subset — the number the settle audit
                    # grades against (v2 rows store this one)
                    "p_target_touch": (round(_pt_cond, 4)
                                       if _pt_cond is not None else None),
                    "p_target_touch_n": _pt_n,
                    "p_close_down": round(1 - _up / _n, 4),
                    "sigma": round(price * _sig, 4),
                    "rem_s": int(rem_s),
                    "now": round(now, 3),
                    "entry": round(price, 6),
                    "tp": round(tp1, 6),
                    "sl": round(sl, 6),
                    "direction": dirn,
                    "bands": _bands,
                    "fan": _fan,
                }
                from .engine import PredictionEngine
                return PredictionEngine._apply_resolved(out, resolved)
        _lr_map = getattr(engine, "last_result", None) or {}
        lr = _lr_map.get((d.get("symbol") or "BTC", tf)) or {}
        atr = float(lr.get("atr") or 0.0)
        if atr <= 0:
            atr = abs(price) * 1e-3
        # sigma over the remaining time (per-candle ATR → sqrt time)
        t_min = max(rem_s / 60.0, 1e-3)
        sigma = atr * math.sqrt(max(t_min, 1e-3) / max(candle_min, 1.0))
        # the fan must be VISIBLE: ATR-of-1m-candles made σ so small
        # the cone glued itself to the price line (user: "only white
        # green and red line nothing else"). Floor σ by the measured
        # block σ (per-horizon, sqrt-scaled to the remaining time).
        _sig_bps = float((d.get("risk") or {}).get("sigma_bps") or 0.0)
        _hz_min = float((d.get("risk") or {}).get("minutes")
                        or candle_min or 1)
        if _sig_bps > 0 and price > 0:
            sigma = max(sigma, price * _sig_bps / 1e4
                        * math.sqrt(t_min / max(_hz_min, 1.0)))
        up = (tp1 - price) * dirn          # room to target (dir side)
        down = (price - sl) * dirn          # room to stop (against)
        if up <= 0 or down <= 0:
            up, down = max(up, 1e-9), max(down, 1e-9)
        # ── FIRST-PASSAGE, not terminal displacement (Stage-1) ──
        # The old erfc read the chance price FINISHES beyond a
        # barrier: a path that touches and reverts was invisible, so
        # hit_mass collapsed ~50x below the realised touch rate.
        # P(touch by T) per barrier is the inverse-Gaussian
        # first-passage CDF (2·(1−Φ) at zero drift — reflection
        # principle); P(target first) is the exact two-barrier
        # drift share solving μp' + (σ²/2)p'' = 0 with p(−b)=0,
        # p(a)=1 — in target-side coordinates so a rising tape
        # helps a long and hurts a short.
        sig_T = max(sigma, 1e-12)
        sq2 = math.sqrt(2.0)
        _mu_T = 0.0
        if _cl and len(_cl) >= 30 and _cl[0] > 0:
            # drift over the remaining window from the tape's own
            # per-bar log slope (fallback only runs on thin tape)
            _mu_T = (math.log(max(_cl[-1], 1e-12))
                     - math.log(max(_cl[0], 1e-12))) / len(_cl) \
                * _rem_min
            _mu_T = max(-2.0 * sig_T, min(2.0 * sig_T, _mu_T))
        _mu_side = _mu_T * dirn     # drift toward the target barrier

        def _phi(x: float) -> float:
            return 0.5 * (1.0 + math.erf(x / sq2))

        def _touch_p(dist: float, mu: float) -> float:
            if abs(mu) < 1e-15:
                return min(1.0, max(
                    0.0, 2.0 * (1.0 - _phi(dist / sig_T))))
            k = 2.0 * mu / (sig_T * sig_T)
            a_ = k * dist
            if a_ > 50.0:
                return 1.0
            if a_ < -50.0:
                return 0.0
            return min(1.0, max(0.0, _phi((mu - dist) / sig_T)
                                + math.exp(a_)
                                * _phi((-mu - dist) / sig_T)))

        hit_up = _touch_p(up, _mu_side)
        hit_dn = _touch_p(down, -_mu_side)
        hit_mass = min(1.0, hit_up + hit_dn - hit_up * hit_dn)
        k_f = 2.0 * _mu_side / (sig_T * sig_T)
        if abs(k_f) * (up + down) < 1e-9:
            p_first = down / (up + down)
        elif k_f > 0:
            p_first = ((1.0 - math.exp(-k_f * down))
                       / (1.0 - math.exp(-k_f * (up + down))))
        else:
            p_first = 1.0 - ((math.exp(k_f * up) - 1.0)
                             / (math.exp(k_f * (up + down)) - 1.0))
        p_first = min(1.0, max(0.0, p_first))
        p_target = p_first * hit_mass
        p_stop = (1.0 - p_first) * hit_mass
        p_between = 1.0 - hit_mass
        # quantile bands over the remaining window (approx) — the
        # √t-scaled sigma is the current ATR regime, so a stressed
        # tape widens every band by its own volatility, not a
        # full-window average
        z = {0.05: -1.6449, 0.10: -1.2816, 0.25: -0.6745, 0.5: 0.0,
             0.75: 0.6745, 0.90: 1.2816, 0.95: 1.6449}
        bands = []
        for f, qv in z.items():
            sig_f = atr * math.sqrt(max(t_min * f, 1e-4)
                                    / max(candle_min, 1.0))
            if _sig_bps > 0 and price > 0:
                sig_f = max(sig_f, price * _sig_bps / 1e4
                            * math.sqrt(max(t_min * f, 1e-4)
                                        / max(_hz_min, 1.0)))
            bands.append({"f": f, "level": round(price + qv * sig_f, 6)})
        out = {
            "approx": True,
            "method": "driftless-fallback (thin tape)",
            "n": 0, "ambig": 0,
            "ci_target": None, "ci_stop": None,
            "ev_bps": round(p_target * abs(tp1 - price) / price * 1e4
                            - p_stop * abs(price - sl) / price * 1e4, 1)
            if price > 0 else None,
            "p_target": round(p_target, 4),
            "p_stop": round(p_stop, 4),
            "p_between": round(p_between, 4),
            "p_close_down": 0.5,           # driftless: honest coin flip
            "sigma": round(sigma, 4),
            "rem_s": int(rem_s),
            "now": round(now, 3),
            "entry": round(price, 6),
            "tp": round(tp1, 6),
            "sl": round(sl, 6),
            "direction": dirn,
            "bands": bands,
            "fan": [{"f": f,
                     "q05": round(price - 1.6449 * sigma * (f ** 0.5), 6),
                     "q10": round(price - 1.2816 * sigma * (f ** 0.5), 6),
                     "q25": round(price - 0.6745 * sigma * (f ** 0.5), 6),
                     "q50": round(price, 6),
                     "q75": round(price + 0.6745 * sigma * (f ** 0.5), 6),
                     "q90": round(price + 1.2816 * sigma * (f ** 0.5), 6),
                     "q95": round(price + 1.6449 * sigma * (f ** 0.5), 6)}
                    for f in (0.0, 0.25, 0.5, 0.75, 1.0)],
        }
        from .engine import PredictionEngine
        return PredictionEngine._apply_resolved(out, resolved)
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
        _silence_rec("engine_snapshot", _exc)
        return None


def sleeve_block(engine: Any, now: float | None = None) -> dict[str, Any]:
    """Live status of every certified sleeve, plus honest coverage.

    The registry is produced by ``backtest/edge_scan.py`` and is the
    single source of truth: a sleeve that the gate did not promote to
    ``open`` cannot emit a state here. Results are cached for a few
    seconds because the snapshot is built far more often than the
    15m bar grid can change.
    """
    ttl = 5.0
    stamped = engine._sleeve_cache
    if (
        stamped is not None
        and now is not None
        and stamped[0] + ttl > now
    ):
        return stamped[1]
    try:
        reg = load_sleeve_registry()
        block = evaluate_sleeves(engine.feed, registry=reg, now=now)
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
        _silence_rec("engine_snapshot", _exc)
        log.exception("sleeve evaluation failed")
        block = {"signals": [], "assets": {}, "certified": [],
                 "summary": {}, "note": "sleeve evaluation failed"}

    # every UI asset gets a row, even with nothing certified — silence
    # is reported as silence, never as a signal
    # THE EDGE SCAN NEVER TESTED SOME ASSETS, and "none" used to read as
    # "we tested it and it failed" — the two are different facts and the
    # user asked which one they were looking at. The registry records
    # which assets it actually covered; anything outside that set is
    # reported as UNTESTED, with the scan's own candidate count.
    _covered = set((block.get("assets") or {}).keys())
    _summary = block.get("summary") or {}
    _tested = int(_summary.get("total") or 0)
    _scanned = set(_summary.get("covered_assets") or []) | _covered
    _closed = block.get("closed") or {}
    for symbol in TRIGGER_PANEL_ASSETS:
        if symbol in _covered:
            continue
        if symbol in _scanned:
            # SCANNED AND REJECTED IS NOT "NEVER SCANNED" (2026-11-28).
            # SOL was reported as outside the scan's search space while
            # three of its candidates sat in the scan's own payload,
            # all closed (best: catchup_btc_impulse::SOL, n=87,
            # net -53.2bp, PF 0.80). The user asked for SOL to be
            # implemented "properly" and the app told them it had never
            # looked. It looked; the answer was no. Both facts are now on
            # the card, with the numbers that produced the no.
            _c = (_closed or {}).get(symbol) or {}
            _best = _c.get("best") or {}
            # ── SOL FIX (2026-11-29): "why solona rejected" ──────────
            # A closed-by-the-gate asset used to render a wall of gate
            # text with NO live reading — "REJECTED" with nothing
            # current on it. Every measurable asset gets the same live
            # trigger reading the shadow cards carry (the gate rejected
            # the CANDIDATE, not the measurement), and the note is one
            # compact sentence with the numbers behind the no.
            _z, _zstate, _zthr = None, "unproven", None
            try:
                from .sleeves import Z_THRESHOLD as _ZTHR
                from .sleeves import impulse_z_for as _izf
                _z, _zstate = _izf(engine.feed, symbol, lead="BTC")
                _zthr = _ZTHR
            except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                _silence_rec("engine_snapshot", _exc)
                _z, _zstate = None, "unproven"
            block["assets"][symbol] = {
                "sleeve_id": str(_best.get("sleeve_id") or ""),
                "asset": symbol,
                "status": "closed",
                "state": "rejected",
                "untested": False,
                "n_sleeves": int(_c.get("n_sleeves") or 0),
                "n": int(_best.get("n") or 0),
                "net_ev_bps": _best.get("net_ev_bps"),
                "profit_factor": _best.get("profit_factor"),
                "win_rate": _best.get("win_rate"),
                # live trigger reading — the same measurement the open
                # and shadow sleeves publish (lead BTC impulse z)
                "z": (round(float(_z), 3) if _z is not None else None),
                "trigger": (str(_zstate)
                            if _zstate in ("long", "short", "flat")
                            else "warming_up"),
                "threshold": _zthr,
                "note": (f"edge scan tested {symbol}: "
                         f"{int(_c.get('n_sleeves') or 0)} candidate(s), "
                         f"all closed by the gate (best "
                         f"{_best.get('sleeve_id') or '—'!s}: net "
                         f"{float(_best.get('net_ev_bps') or 0):+.1f}bp, "
                         f"n={int(_best.get('n') or 0)}, PF "
                         f"{float(_best.get('profit_factor') or 0):.2f})"
                         " — live trigger reading shown separately"),
                "gate_note": ("; ".join(_best.get("reasons") or [])
                              or "closed by the sleeve gate"),
            }
            continue
        block["assets"][symbol] = {
            "sleeve_id": "",
            "asset": symbol,
            "status": "none",
            "state": "none",
            "untested": True,
            "note": (f"the edge scan ({_tested} candidates across the "
                     f"covered assets) never produced a candidate for "
                     f"{symbol}, so there is nothing to certify and "
                     f"nothing to reject"),
            "gate_note": ("not a failure and not a live signal — this "
                          "asset was outside the scan's search space"),
        }
    block["coverage"] = sorted(block["assets"].keys())

    # drive the paper portfolio from the same certified signals
    try:
        block["portfolio"] = engine._step_portfolio(block)
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
        _silence_rec("engine_snapshot", _exc)
        log.exception("portfolio step failed")
        block["portfolio"] = {"error": "portfolio step failed"}

    engine._sleeve_cache = (now if now is not None else time.time(), block)
    return block


def build_snapshot(engine: Any) -> dict[str, Any]:
    now = time.time()
    # §1.1 every snapshot is versioned at birth — the broadcast path
    # and the REST-primed cache serve the SAME monotonic counter
    engine._state_version += 1
    try:
        engine._refresh_flywire_display()
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
        _silence_rec("engine_snapshot", _exc)
        log.exception("flywire display refresh failed")
    assets: dict[str, Any] = {}
    prices = engine.feed.prices()
    for symbol in SYMBOL_ORDER:
        st = engine.feed.state(symbol)
        base = st.day_open or (st.closes[0] if st.closes else 0.0)
        price = prices.get(symbol, 0.0)
        tfs: dict[str, Any] = {}
        for tf in TF_ORDER:
            cyc = engine.cycles.get((symbol, tf))
            d = cyc.to_dict(now) if cyc else None
            if d is None:
                # PROVISIONAL CARD: a TF with a computed signal but no
                # locked cycle yet used to render an empty hero
                # ("waiting for the first lock…") even though the
                # analysis had a call, a confidence and a preview
                # ladder. Publish those, explicitly flagged preview.
                d = engine._provisional_cycle_dict(symbol, tf, now, price)
            if d:
                # the walk-forward edge model's vote, on the CARD.
                # It is published from the analysis result, not from the
                # cycle, because the rung re-runs every pass while the
                # cycle may still be the previous lock — a card must show
                # the probability that went into ITS side, not a stale one.
                try:
                    _emv = (engine.last_result.get((symbol, tf)) or {}).get(
                        "edge_model")
                    if _emv:
                        d["edge_model"] = _emv
                except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                    _silence_rec("engine_snapshot", _exc)
                    log.exception("edge model publish failed %s/%s",
                                  symbol, tf)
                # BADGE INVARIANT at the one place every card is printed.
                # Confidence can change between analyses (SL penalties,
                # tier cuts, ageing), so the published badge is checked
                # against the published number here: it may be
                # DOWNGRADED (ISSUE -> WATCH -> NO CALL) and never
                # upgraded, and gate_ok/verdict/issue_note are always
                # shipped together with the confidence they describe.
                try:
                    from .verdict import reconcile_card as _vcard
                    _vcard(symbol, tf, d)
                except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                    _silence_rec("engine_snapshot", _exc)
                    log.exception("verdict reconcile failed for %s|%s",
                                  symbol, tf)
                # FLIP_PENDING_LEVELS IS RESOLVED HERE, NOT LEFT OPEN
                # (2026-11-29). A card whose side was flipped at print
                # time used to keep the ORIGINAL side's contract, ladder
                # and rungs with a dangling `flip_pending_levels` flag —
                # the live "TP above entry on a SELL" defect. Mirror the
                # whole frozen geometry onto the side this card prints.
                if d.get("flip_pending_levels"):
                    try:
                        _reside_published_geometry(
                            d, int(d.get("direction") or 0),
                            allow_asymmetric=float(
                                engine._tier_rr.get(
                                    (symbol, tf), 2.0)) < 1.0)
                    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                        _silence_rec("engine_snapshot", _exc)
                        log.exception(
                            "flip-level resolution failed for %s|%s",
                            symbol, tf)
            # LEVELS GATE (rewrite): the snapshot NEVER invents a
            # level from the current price. Levels come only from
            # the cycle's frozen block anchored at the LOCKED entry
            # (app/levels.py). Valid levels pass untouched; a
            # wrong-side/missing pair is repaired from the frozen
            # block at the locked entry or withheld (UI shows
            # "levels pending") — a BUY stop above its entry can
            # never reach the screen again.
            if d and cyc is not None:
                lv = _levels.from_cycle(cyc)
                d["level_contract"] = (dict(cyc.level_contract)
                                        if cyc.level_contract else None)
                d["contract_id"] = ((cyc.level_contract or {}).get("id"))
                d["contract_state"] = ("locked" if lv and cyc.level_contract
                                        else "legacy" if lv else "unavailable")
                if lv:
                    # ── THE SCREEN'S OWN GUARANTEE (2026-11-26) ──────
                    # The contract layer now repairs a pair that arrives
                    # on the wrong side of the entry, but a display must
                    # not depend on an upstream fix having run: if this
                    # pair is still inverted against the side the card is
                    # about to print, mirror it (distances preserved) and
                    # SAY SO. Nine of sixteen live cells were shipping
                    # `SELL` above an entry with its targets on the buy
                    # side — a screen must never be the place where a
                    # trader discovers that.
                    _lv_side = int(d.get("direction") or 0) or \
                        int(cyc.direction or 0)
                    _lv_ok = (_lv_side == 0
                              or (float(lv["tp"]) > float(lv["entry"])
                                  > float(lv["sl"]) if _lv_side > 0
                                  else float(lv["tp"]) < float(lv["entry"])
                                  < float(lv["sl"])))
                    _lv_note = ""
                    if not _lv_ok:
                        try:
                            from .levels import mirror as _mir2
                            _fix = _mir2(
                                {"entry": lv["entry"], "tp": lv["tp"],
                                 "sl": lv["sl"], "direction": -_lv_side},
                                _lv_side)
                        except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                            _silence_rec("engine_snapshot", _exc)
                            _fix = None
                        if _fix:
                            lv = {**lv, "tp": _fix["tp"], "sl": _fix["sl"],
                                  "tp_dist": _fix["tp_dist"],
                                  "sl_dist": _fix["sl_dist"],
                                  "ratio": _fix["ratio"],
                                  "mirrored": True}
                            _lv_note = (" · levels mirrored onto the "
                                        "published side (the stored pair "
                                        "was inverted)")
                    # Apply the same 1:1 minimum as the sealed contract
                    # on this legacy/display path. Compliant geometry is
                    # preserved; the measured stop never moves.
                    try:
                        from .levels import floor_rr as _rrfloor
                        if float(engine._tier_rr.get(
                                (symbol, tf), 2.0)) < 1.0:
                            # asymmetric tier geometry selected —
                            # never raise the target back to 1:1
                            _lv_floored = lv
                        else:
                            _lv_floored = (_rrfloor(lv, _lv_side)
                                           or lv)
                    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                        _silence_rec("engine_snapshot", _exc)
                        _lv_floored = lv
                    if (float(_lv_floored["tp"]) != float(lv["tp"])):
                        _lv_note = ((_lv_note or "") +
                                    " · live target raised to 1:1 floor "
                                    f"from {_lv_floored.get('rr_normalized_from')}:1; "
                                    "measured stop unchanged")
                        _lv_floored["mirrored"] = lv.get("mirrored", False)
                    lv = _lv_floored
                    d["tp"], d["sl"] = lv["tp"], lv["sl"]
                    d["tp_dist"], d["sl_dist"] = lv["tp_dist"], lv["sl_dist"]
                    d["ratio"] = lv["ratio"]
                    d["entry"] = lv["entry"]
                    d["rr_floor"] = ({"before": lv.get("rr_normalized_from")}
                                     if lv.get("rr_normalized_from") is not None
                                     else None)
                    d["levels_ok"] = bool(_lv_ok or _lv_note)
                    d["levels_mirrored"] = lv.get("mirrored") is True
                    if _lv_note:
                        d["levels_note"] = _lv_note.strip(" ·")
                        d["issue_note"] = ((d.get("issue_note") or "")
                                           + _lv_note)
                    # ── THE STOP MUST BE ON THE SIDE THE MARKET WENT ──
                    # (live defect 2026-11-28, and the worst one on the
                    # board). BTC tf1 published `▼ BEARISH` with a stop
                    # at 62,292 while the live price was 68,337: the stop
                    # sat 875 bp BELOW the anchor, i.e. on the BUY side
                    # of a window that had risen. The label and the
                    # geometry were each self-consistent; neither was
                    # compared with the tape.
                    #
                    # The levels gate above checks the pair against the
                    # SIDE (`tp much-less-than entry much-less-than sl`
                    # for a sell). That is necessary and not sufficient:
                    # a pair can be legal for its side and still be
                    # priced off an anchor the market never traded at.
                    # This check compares the pair against the WINDOW'S
                    # OWN DISPLACEMENT (`lane_contract.tape_side`) and,
                    # for a SELL, against the live price a stop must
                    # never be below.
                    #
                    # Nothing is withheld: the side, the tier and the
                    # grading stay exactly as they were. What changes is
                    # that the card can no longer present that geometry
                    # as if it were the market's.
                    try:
                        from . import lane_contract as _lcg
                        _cl = list(st.closes or [])
                        _tape = _lcg.tape_side(tf, _cl,
                                               bar_minutes=1.0)
                        _sc = _lcg.side_check(_lv_side, _tape)
                        d["window_tape"] = _tape
                        d["side_check"] = _sc
                        _bad_stop = (
                            _lv_side != 0
                            and float(d.get("sl") or 0) > 0
                            and float(price or 0) > 0
                            and ((_lv_side < 0
                                  and float(d["sl"]) < float(price))
                                 or (_lv_side > 0
                                     and float(d["sl"]) > float(price))))
                        if _sc.get("agrees") is False                                     or (_bad_stop and _tape.get("ok")):
                            d["levels_trusted"] = False
                            _why_tape = (
                                f"published side {_lv_side:+d} does not "
                                f"match this window's own move of "
                                f"{float(_tape.get('move_bps') or 0):+.1f}"
                                f" bp"
                                if _sc.get("agrees") is False else
                                f"the stop {float(d['sl']):.2f} sits on "
                                f"the wrong side of the live price "
                                f"{float(price):.2f} for a "
                                f"{'SELL' if _lv_side < 0 else 'BUY'}")
                            d["levels_trust_note"] = (
                                _why_tape + " — the levels are shown as "
                                "a stored contract and are NOT evidence "
                                "the market agrees; routing is held")
                        else:
                            d["levels_trusted"] = True
                    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                        _silence_rec("engine_snapshot", _exc)
                        log.exception("tape-side check failed for %s|%s",
                                      symbol, tf)
                    _live_tape = getattr(engine.feed, "mode", None) == "binance"
                    _open = bool(cyc.issued
                                 and cyc.tier != "watch-only"
                                 and not cyc.contract_tp_hit
                                 and not cyc.sl_observed
                                 and not cyc.pending_reset)
                    d["execution_eligible"] = bool(
                        cyc.execution_eligible and _open and _live_tape)
                    # PAPER eligibility is separate from order routing: a
                    # simulator tape must never send an order, but it CAN
                    # carry a live signal — calling that "no trade" made
                    # the whole board look broken on sim data.
                    d["paper_eligible"] = bool(_open)
                    # window/lock provenance: how old the anchor is and
                    # whether anything re-anchored it (must stay 0 — a
                    # silent mid-window re-lock is the churn report)
                    _row = engine.locks.get((symbol, tf)) or {}
                    d["relocks"] = int(_row.get("relocks") or 0)
                    d["relocked_at"] = _row.get("relock_at")
                    d["lock_age_s"] = (
                        round(now - float(_row.get("locked_at") or now), 1)
                        if _row else None)
                    d["entry_age_s"] = (
                        round(now - float(cyc.cycle_start or now), 1))
                    # ── ANCHOR DRIFT (user report 2026-11-26) ────────
                    # "I got tp of 551 on BNB when market was on 556."
                    # The levels are anchored at the LOCKED entry, which
                    # is CORRECT (a target must be measured from where
                    # the position was opened, not from wherever price
                    # has since wandered). What was missing is the ONE
                    # number that makes that honest on screen: how far
                    # the live tape has moved away from the anchor since
                    # the lock. Without it the card prints an entry the
                    # market is no longer at, next to a target that looks
                    # wrong, and the user has to do the bps arithmetic
                    # themselves. Published here so every panel can say
                    # "anchor 439.43 · now 440.15 (+16 bps) · 4 m ago".
                    try:
                        _live_p = float(engine.feed.prices().get(symbol)
                                        or 0.0)
                        _ent_p = float(lv.get("entry") or 0.0)
                        if _live_p > 0 and _ent_p > 0:
                            d["live_price"] = round(_live_p, 6)
                            d["anchor_drift_bps"] = round(
                                (_live_p / _ent_p - 1.0) * 1e4, 2)
                            # has price already gone THROUGH the target
                            # we are still printing as "ahead"? That is
                            # stale-by-definition and must be labelled.
                            _tpv = float(lv.get("tp") or 0.0)
                            if _tpv > 0 and int(cyc.direction or 0):
                                _past = ((_live_p - _tpv) * int(cyc.direction) >= 0)
                                d["tp_already_reached"] = bool(
                                    _past and not cyc.contract_tp_hit)
                    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError) as _sexc:
                        _silence_rec("engine:8536", _sexc)
                    # why a high-P window is still watch-only: name the
                    # rule and the measured number, never a bare label
                    _ds = engine.display_systems.get((symbol, tf)) or {}
                    if _ds.get("tape_risk_alert"):
                        d["tape_risk_alert"] = True
                        d["tape_z"] = _ds.get("tape_z")
                        d["tape_need_bps"] = _ds.get("tape_need_bps")
                    _rank = {"watch-only": 0, "quarter": 1,
                             "half": 2, "full": 3}
                    _xr = float(d.get("score_floor_ratio") or 0.0)
                    _band = ("full" if _xr > 2.5 else "half" if _xr > 1.5
                             else "quarter" if _xr > 1.0 else "watch-only")
                    # explain ONLY a real cut below the measured band —
                    # a window that is simply "half" needs no excuse
                    if str(d.get("tier")) == "watch-only" or \
                            _rank.get(str(d.get("tier")), 0) < _rank[_band]:
                        _why = []
                        if getattr(cyc, "pending_reset", False):
                            _why.append("window closed by a barrier — "
                                        "side invalidated, no new entry")
                        if getattr(cyc, "contract_tp_hit", False):
                            _why.append("target already touched in this window")
                        if d.get("ratio") is not None and \
                                float(d["ratio"]) < 1.0:
                            _why.append(f"ratio {float(d['ratio']):.2f} < 1:1")
                        _nf = d.get("noise_floor_s") or 0
                        if _nf and abs(float(getattr(cyc, "cci", 0.0) or 0.0)) <= _nf:
                            _why.append(
                                f"|score| {abs(float(cyc.cci or 0.0)):.4f} ≤ "
                                f"noise floor {_nf:.4f} "
                                f"({float(d.get('score_floor_ratio') or 0):.2f}× floor)")
                        _safe = int(getattr(cyc, "safe_events", 0) or 0)
                        if _safe:
                            _why.append(
                                f"{_safe} SAFE event(s) cut size one step each "
                                f"(SL tightened, confidence −0.15 per event)")
                        if _ds.get("tape_risk_alert"):
                            _why.append(
                                f"adverse tape {float(_ds.get('tape_z') or 0):.2f}× "
                                "noise; full size retained, risk accepted")
                        _ev = [str(e.get("type")) for e in
                               (getattr(cyc, "events", None) or [])]
                        if "sl_crossed" in _ev:
                            _why.append("stop was crossed in this window")
                        if not _why:
                            # never a bare label: print the window's own
                            # event trace so the cut is auditable
                            _why.append("tier cut at lock by "
                                        + (", ".join(_ev[-3:]) or
                                           "an unrecorded rule"))
                        d["tier_why"] = "; ".join(_why)
                    d["execution_blocked_by"] = (
                        [] if d["execution_eligible"] else
                        (["simulated tape — orders are not routed"]
                         if _open and not _live_tape else
                         ["no open call: " + ", ".join(
                             k for k, v in (
                                 ("side not issued", not cyc.issued),
                                 ("size tier watch-only",
                                  cyc.tier == "watch-only"),
                                 ("target already touched",
                                  cyc.contract_tp_hit),
                                 ("stop already observed", cyc.sl_observed),
                                 ("cycle resetting", cyc.pending_reset),
                             ) if v)]))
                    d["sl_provisional"] = bool(
                        (cyc.risk or {}).get("provisional"))
                else:
                    d["tp"] = d["sl"] = d["entry"] = None
                    d["levels_ok"] = False
                    d["execution_eligible"] = False
                    if cyc.level_contract:
                        d["level_contract"] = _levels.unavailable_contract(
                            symbol=symbol, timeframe=tf, cycle=cyc.cycle_id,
                            reason="cycle lock/level contract failed validation",
                            lock_id=cyc.lock_id, side=cyc.direction,
                            revision=cyc.level_revision)
            # A card and the ledger use the same measured contract TP.
            if d and price > 0:
                bs = engine.branch_stats_cached(symbol, tf, d, price, now)
                if bs:
                    d["branches"] = bs
                    # remember this window's forecast ONCE (first
                    # snapshot of the cycle) for the settle audit
                    _pk = (symbol, tf)
                    _cs = d.get("cycle_start")
                    # the settle audit grades P(target | a barrier
                    # WAS touched) on the graded barrier pair — feed
                    # IT that number (v2); the donut keeps the
                    # unconditional pair above.
                    _praw = bs.get("p_target_touch")
                    if _praw is None and bs.get("p_target") is not None:
                        _pt = float(bs.get("p_target") or 0.0)
                        _ps = float(bs.get("p_stop") or 0.0)
                        _praw = (_pt / (_pt + _ps)
                                 if (_pt + _ps) > 1e-9 else None)
                    _d = engine.calibration_delta()
                    _pcal = (max(0.01, min(0.99, _praw + _d))
                             if _praw is not None else None)
                    bs["p_target_raw"] = _praw
                    bs["p_target_cal"] = (round(_pcal, 4)
                                          if _pcal is not None else None)
                    bs["cal_delta"] = _d
                    if _cs and engine._prob_pred.get(_pk, {}) \
                            .get("cycle_start") != _cs:
                        engine._prob_pred[_pk] = {
                            "cycle_start": _cs,
                            "p_target": _praw,
                            "p_target_cal": _pcal,
                            "p_target_pair": bs.get("p_target"),
                            "v": 2,
                            "method": bs.get("method")}
            if d:
                _lr = engine.last_result.get((symbol, tf)) or {}
                _adv2 = _lr.get("advanced") or \
                    getattr(engine, "_adv_last", {}).get((symbol, tf))
                if _adv2:
                    _conf = _lr.get("conformal")
                    if not _conf:
                        _cqn = len(list(engine.hist.ring(
                            engine.hist.tf_key(symbol, tf, "conf_q"),
                            400)))
                        _conf = {"q_bps": None, "n": _cqn,
                                 "state": ("calibrating — needs "
                                           "settled windows")}
                    d["advanced"] = {
                        "vote": _adv2.get("vote"),
                        "soft_gate": _adv2.get("soft_gate"),
                        "rqa_mult": _adv2.get("rqa_mult"),
                        "size_mult": _adv2.get("size_mult"),
                        "modules": {
                            k: {"vote": (v or {}).get("vote"),
                                "gate": (v or {}).get("gate"),
                                "why": ((v or {}).get("why")
                                        if not (v or {}).get("vote")
                                        else None),
                                "z": (v or {}).get("z"),
                                "half_life_bars": (v or {})
                                .get("half_life_bars")}
                            for k, v in (_adv2.get("modules")
                                         or {}).items()},
                        "har_rv": _adv2.get("har_rv"),
                        "evt": _adv2.get("evt"),
                        "rmt_mode_share": (_adv2.get("rmt") or {})
                        .get("mode_share"),
                        "conformal": _conf,
                    }
            # §1.3/§2/§4 — the decoupled context every TF card carries:
            # 5-state regime (classify_tape on THIS asset's tape —
            # never BTC's), the isolated Θ(a,τ) cell parameters, and
            # the metacognition CONFIRM/SHADOW status for this cell
            if d is not None:
                _rtf = engine.current_market_regime(symbol)
                d["regime"] = _rtf
                _flat_market = bool(
                    (_rtf or {}).get("state") == "MEAN_REVERTING_RANGE")
                d["flat_market_warning"] = _flat_market
                if _flat_market:
                    d["execution_eligible"] = False
                    d["execution_reason"] = (
                        "flat/range market — avoid this trade")
                    if cyc is not None:
                        cyc.market_regime = _rtf
                        cyc.execution_eligible = False
                try:
                    from .cell_registry import cell_params
                    _cp = cell_params(symbol, tf)
                    d["cell"] = _cp.to_dict()
                except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                    _silence_rec("engine_snapshot", _exc)
                    d["cell"] = None
                try:
                    from .metacognition import MC as _MC
                    d["metacog_status"] = _MC.status(symbol, tf)
                except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OSError, RuntimeError) as _exc:
                    _silence_rec("engine_snapshot", _exc)
                    d["metacog_status"] = "SHADOW"
            tfs[tf] = d
        # PRICE PROVENANCE — the chart, the rail and the analysis all
        # quote a different moment in time; saying which one is which is
        # the difference between "chart and analysis don't match" and a
        # readable board. `price_asof` is when the feed produced this
        # price; `chart` is the last closed/live candle the chart draws.
        _last_t = (float(st.times[-1]) if st.times else None)
        _last_c = (float(st.closes[-1]) if st.closes else None)
        assets[symbol] = {
            "price": price,
            "price_asof": (float(getattr(st, "last_tick", 0) or 0) or None),
            "feed_age_s": (round(now - float(st.last_tick), 1)
                           if getattr(st, "last_tick", 0) else None),
            "chart": {
                "last_bar_t": _last_t,
                "last_bar_close": _last_c,
                "age_s": (round(now - _last_t, 1)
                          if _last_t else None),
                "delta_bps": (round((price / _last_c - 1.0) * 1e4, 2)
                              if _last_c else None),
                "note": ("last candle the chart draws vs the live price "
                         "printed by the rail — same tape, different "
                         "instant"),
            },
            "window_change_pct": round(
                (price / base - 1.0) * 100, 3
            ) if base else 0.0,
            "mode": engine.feed.mode,
            "tfs": tfs,
        }
    # one-shot alert flags are consumed by this snapshot (Section 12)
    for cyc in engine.cycles.values():
        if cyc is not None:
            cyc.close_alert = False
            cyc.safe_alert = False
    return {
        "type": "snapshot",
        "ts": now,
        "state_version": engine._state_version,
        "snapshot_ts": now,
        "phase": engine.phase,
        "grc": {
            "count": engine.grc_count,
            "last": engine.last_grc,
            "next": next_grc_ts(now),
            "seconds_to_next": round(seconds_to_next_grc(now), 1),
            "id": grc_id(now),
        },
        "analysis": {
            "remaining_s": (
                max(0, int(engine.phase_deadline - now))
                if engine.phase == "analysis" else 0
            ),
            "readiness": dict(engine.readiness),
            "warning": engine.phase_warning,
        },
        "assets": assets,
        "sleeves": engine.sleeve_block(now=now),
        "prob_audit": engine.prob_audit_summary(),
        # §1.4 / §4 / §5 — the decoupled subsystems' telemetry:
        # one shared snapshot clock with the 5 named countdowns, the
        # metacognition book (weights + CONFIRM/SHADOW board), and the
        # four-agent committee's last vote
        "sync": _sync_block(),
        "metacog": _metacog_block(),
        "committee": _committee_block(),
        # the hold-policy registry's 25 cells: tier + win rate +
        # Wilson confidence + ANALYSE countdowns + era position
        "cells": engine.hold_cells_block(now),
        "bgn": {
            sym: {
                tf: {t2: round(v, 4) for t2, v in row.items()}
                for tf, row in (mat or {}).items()}
            for sym, mat in (engine.bgn.last_matrix or {}).items()
        },
        "weights": {
            str(f): round(
                sum(
                    engine.cci.get_weights(s, tf).get(f, 0.0)
                    for s in SYMBOL_ORDER for tf in TF_ORDER
                ) / (len(SYMBOL_ORDER) * len(TF_ORDER)),
                4,
            )
            for f in WEIGHT_IDS
        },
        "formula_names": {
            f: FORMULA_NAMES[f] for f in FORMULA_FUNCTIONS
        },
        "weight_labels": {
            **{str(f): FORMULA_NAMES[f] for f in FORMULA_FUNCTIONS},
            str(BRAIN_COMPONENT_ID): "BRAIN CONSENSUS",
            str(EMOTION_COMPONENT_ID): "CERC COMPOSITE",
            str(PHYSICS_COMPONENT_ID): "PHYSICS UFP",
            str(NEWS_COMPONENT_ID): "NEWS IMPACT",
            str(HEDGE_COMPONENT_ID): "HEDGE+DARK",
            "20": FORMULA_NAMES[20],
            "28": "ARC (risk)",
            "29": "DLP (risk)",
            "30": "PCV (validator)",
        },
        "physics": {"ready": False, "removed": True},
        "news_meta": {
            "status": engine.news.status(),
            "categories": {
                name: {"weight": c["weight"], "duration": c["duration"]}
                for name, c in NEWS_CATEGORIES.items()
            },
        },
        "brains": engine.brains.status(),
        # LIVE brain state, straight off the component every snapshot.
        # The chip used to read only the per-(asset,tf) display copy,
        # which is rebuilt at GRC — so a window that had not been
        # re-analysed yet painted "brain offline" over a healthy
        # connectome (the "brain disconnects at random" report).
        # (This dict used to declare "brain" twice — the AUTHORITATIVE
        # block above was silently overwritten by this one, and the
        # connectome's own vote was dropped. One entry now carries
        # both; the duplicate key is gone.)
        "brain": {**engine._brain_live(),
                  "vote": getattr(engine.brains, "last_vote", None)},
        "flat_watch": engine._flat_payload(),
        # §10.3 status chips: every subsystem's honesty state on top
        "chips": {
            "feed": ("simulated" if engine.feed.stats().get("simulated")
                     else "archive" if getattr(engine.feed, "mode", "") == "archive"
                     else "offline" if getattr(engine.feed, "mode", "") == "offline"
                     else "live"),
            # Phase-2b: three honest states, not on/off. "off" was shown
            # during boot before the lazy load even ran (the race).
            "local_model": "removed",
            "agents": (engine.agents.status().get("mode")
                       if hasattr(engine.agents, "status") else "unknown"),
            "news": (str(getattr(engine.news, "source", "") or "offline")
                     if getattr(engine.news, "source", "") in ("", "seed", "offline")
                     else "live"),
            "keyless": not any(engine.agents.settings.get(k) for k in
                               ("gemini_key", "backup1_key", "backup2_key",
                                "backup3_key")),
            "degrade": (_deg := engine.degrade_status())["level"],
            "degrade_reasons": list(_deg.get("reasons") or []),
            "deadline_misses": engine.agent_deadline_misses,
        },
        # pass the CURRENT frozen subsystem readings so the panel can
        # show the predictability gauge (1 − H₂) and this window's
        # P(up); the payload was called with no inputs, so the gauge
        # never appeared even after the 40-window record was complete.
        "meta": engine.meta.payload(engine._current_meta_inputs()),
        "formula_values": {
            f"{s}|{tf}": data
            for (s, tf), data in engine.display_formulas.items()
        },
        "systems": {
            f"{s}|{tf}": (
                {**data, "news": {nk: nv for nk, nv in data["news"].items() if nk != "items"}}
                if isinstance(data, dict) and isinstance(data.get("news"), dict) and "items" in data["news"]
                else data
            )
            for (s, tf), data in engine.display_systems.items()
        },
        # --- Part 4 blocks (Sections 10/11/13/14) ----------------------
        "learning": {
            "rates": dict(engine.learning.rates),
            "high_alert": engine.learning.high_alert,
            "probation_threshold": engine.learning.probation_threshold,
            "subsystem_shares": {
                k: round(v, 4)
                for k, v in engine.learning.subsystem_shares.items()
            },
            "tf_hr": {tf: round(engine.learning.tf_hr.get(tf, 0.5), 4)
                      for tf in TF_ORDER},
            "macro": {"count": engine.learning.macro_count,
                      "last_grc": engine.learning.last_macro_grc,
                      "tone": round(engine.learning.macro_tone, 4)},
            "deep": {"count": engine.learning.deep_count,
                     "last_ts": engine.learning.last_deep_ts,
                     "minutes_to_next": round(
                         max(0.0, engine.learning.last_deep_ts
                             + 247 * 60 - now) / 60, 1)},
            "brain_influence": {
                sym: {
                    tf: [round(x, 4) for x in
                         engine.learning.brain_influence(sym, tf)]
                    for tf in TF_ORDER}
                for sym in SYMBOL_ORDER
            },
            "formula_accuracy": {
                str(f): (round(a, 4) if (a := engine.learning.formula_accuracy(f)) is not None else None)
                for f in list(WEIGHT_IDS)[:12]
            },
            "probation_count": len(engine.learning.probation),
        },
        "agents": engine.agents.status(),
        # cosmetic settings the dashboard needs live (haptics off must
        # actually stop the vibration). NEVER the secret key fields.
        "settings": {
            "haptics": engine.agents.settings.get("haptics", True),
            "sound": engine.agents.settings.get("sound", True),
            "theme": engine.agents.settings.get("theme", "dark"),
            # "" when the last write reached disk. A non-empty string means
            # a setting is live in memory only and WILL be lost on restart,
            # so the dashboard must say so instead of showing it as saved.
            "save_error": getattr(engine.agents, "last_save_error", ""),
        },
        # exceptions swallowed by best-effort paths (learners, ring
        # buffers). Zero is the healthy answer; a rising count means a
        # panel is showing stale numbers.
        "silence": _silence_report(),
        "feed": engine.feed.stats(),
        "ledger": engine.ledger.api_payload(SYMBOL_ORDER, TF_ORDER),
        "locks": [dict(v) for v in engine.locks.values()],
        "hindsight": engine.hindsight(),
        "watchdog": {
            "seconds_since_window": round(time.time() - engine.last_window_ts, 1),
            "stalled": (time.time() - engine.last_window_ts) >
                        (TIMEFRAMES[TF_ORDER[-1]]["minutes"] * 60 + 45),
        },
        # SELF-EXAMINATION OF THE SEALED RECORD. The app checks its own
        # journal on every snapshot and publishes what it finds, so an
        # incoherent row becomes a visible in-app error instead of a
        # number the user has to notice for us. Cost is a linear scan of
        # at most KEEP (400) rows — sub-millisecond.
        "prediction_audit": engine._prediction_audit_cached(),
        "agent_signal": engine.last_agent_signal or {},
    }

