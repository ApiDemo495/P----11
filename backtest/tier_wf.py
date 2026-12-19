"""Walk-forward verification of the five WR-tier buttons (2026-12-10).

The abstention feature promises, per tier, a TARGET win rate on the
CALIBRATED probability (Easy ≥ 50% … Extreme ≥ 90%). This harness is
the out-of-sample receipt: it walks the real Binance Vision tape with
the shipped engine's published calls, runs the exact gate arithmetic
the live app runs (`app.calib.calibrated_win_prob` →
`app.rr_geometry.tier_geometry` → `project_p_at_r` → tier floor), and
reports for OFF + all five tiers:

  * target vs realized OOS win rate (taken trades, test split),
  * trade count and % of walked slots actually traded,
  * median / p90 WAIT in bars between takes (the forecaster's promise),
  * forecast accuracy: p50 mean absolute error and p90 coverage
    against the realized waits.

Design notes (read before quoting a number):
  * Slot-paced opportunities (one entry per tf window slot, like the
    wr_continuous "slot" model) — the gate is evaluated once per slot,
    NOT every bar, so the wall time stays minutes instead of hours.
  * WALK-FORWARD, no leakage: the calibrators are fitted only on rows
    settled BEFORE the current slot; each store is a fresh in-memory
    instance (the live data/*.json stores are never read or written).
  * Cold start is honest: while the calibrator cannot answer yet
    (`calibrated_win_prob` → None) the tier modes TAKE and grade the
    trade — the same warmup the live app has once its shipped store is
    present — and those rows are counted separately. The gate never
    passes on raw confidence; it either answers calibrated or the warm
    fallback takes and teaches.
  * OFF is the continuous baseline: every slot takes the canonical
    2:1 pair, always, never flat — the default mode's receipt.
  * Tape caveat (same as wr_continuous): 1h bars stand in for the
    app's 1m candles unless WR_INTERVAL=1m is set; waits are reported
    in BARS first.

Usage:
  .venv/bin/python -m backtest.tier_wf            # all assets
  .venv/bin/python -m backtest.tier_wf BTC ETH    # subset
Writes backtest/results/tier_wf.json + tier_wf.md.
"""
from __future__ import annotations

import json
import os
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .data import ROUND_TRIP_BPS

SYMS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "BNB": "BNBUSDT",
        "SOL": "SOLUSDT", "PAXG": "PAXGUSDT"}
TF_W = {"tf1": 40, "tf2": 60, "tf3": 130, "tf4": 247, "tf5": 360}
KEEP_BARS = 4200
EVAL_BARS = 2600
TRAIN_FRAC = 0.6
FALLBACK_SL_FRAC = 0.005
INTERVAL = os.environ.get("WR_INTERVAL", "1h")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")

# Tier floors come from the feature's single source of truth.
from app.mandate_cfg import WR_TIERS

TIERS: dict[str, float] = {k: float(v["min_win_prob"])
                           for k, v in WR_TIERS.items()}
MODES: tuple[str, ...] = ("off",) + tuple(TIERS)


# ─────────────────────────── settlement ──────────────────────────────
# Part-6 dedup: this first-touch loop was a byte-for-byte copy of
# wr_continuous.settle — one canonical implementation (SL wins ties,
# strict sign at close) now serves both receipt runners.
from .wr_continuous import settle  # after config constants


def _pct(x: float | None) -> str:
    return f"{x * 100:.1f}%" if x is not None else "—"


def _q(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = min(max(q, 0.0), 1.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo]) * (1 - frac) + float(s[hi]) * frac


# ─────────────────────────── per-asset worker ────────────────────────
def run_asset(sym: str, data_root: str) -> dict:
    os.environ.setdefault("BACKTEST_TF", "1m")   # bars ARE app-bars
    from app.calib import Calibrator, TierCalibrator, calibrated_win_prob
    from app.horizon import wait_quantiles
    from app.moves_risk import risk_block
    from app.rr_geometry import (
        ALIGN_MIN_HISTORY,
        ALIGN_TOP_DECILE,
        SUB1_TIGHT_MAX,
        TIER_CONFLUENCE_MIN_TARGET,
        TIER_CONFLUENCE_TFS,
        breakeven_win_rate,
        fair_share_r,
        project_p_at_r,
        regime_family,
        reynolds_regime,
        rolling_pct,
        tier_geometry,
        tier_rungs,
    )
    from backtest.per_tf_real import load_bars
    from backtest.predictor import AppPredictor
    from backtest.slice import DataSlice

    series = {}
    for s2, pair in SYMS.items():
        series[s2] = load_bars(data_root, pair, INTERVAL)[-KEEP_BARS:]
    bars = series[sym]
    t0 = len(bars) - EVAL_BARS
    ds = DataSlice(bars)

    # ISOLATION: the shared source-router singleton is constructed at
    # engine init and tails data/meta_router.jsonl — the documented
    # receipt knob points it at a per-process file so the walk both
    # starts clean (no ingested session rings) and never appends its
    # own outcomes to the live tail.
    os.environ.setdefault(
        "P11_META_ROUTER_PATH",
        os.path.join(tempfile.gettempdir(),
                     f"tierwf_router_{os.getpid()}.jsonl"))
    pred = AppPredictor()
    pred.boot()
    eng = pred.engine
    # Part 4 determinism: sync the connectome load before the walk
    # (background load races the first decisions → n drift run-to-run)
    try:
        eng.brains.fw.ensure()
    except Exception:  # noqa: BLE001
        pass
    # ISOLATION: fresh in-memory calibrators — the live data/*.json
    # stores are never read (leakage) or written (pollution).
    tmp = tempfile.gettempdir()
    mem_c = Calibrator(path=os.path.join(tmp, f"tierwf_{sym}_calib.json"))
    mem_t = TierCalibrator(path=os.path.join(tmp, f"tierwf_{sym}_tier.json"))
    eng.calib = mem_c
    eng.tier_calib = mem_t
    # ISOLATION, resumed stores: engine.start() also reloads the live
    # data/*.json state (CCI weights, learning rates/brain_w/HMM and
    # the restored adv/calib rings, physics alphas, emotion weights,
    # forward tables, live-NN counters) — the contract above says the
    # walk reads NONE of it. Reset each IN MEMORY to the spec priors a
    # stateless process gets; nothing here writes back to data/.
    import app.learning as _learn_mod
    from app.brain import BrainSystem
    from app.calib import ContinuousCalibrator
    from app.forward import ForwardTables
    from app.history import HistoryStore
    from app.learning import LearningSystem
    from app.ledger import SettlementLedger
    from app.rlsys import RLSystem
    eng.cci.weights.clear()
    eng.cci._loaded = True              # get_weights() → uniform prior
    eng.physics.reset_weights()         # UFP alpha → uniform prior
    try:
        eng.emotions.reset_weights()
    except Exception:  # noqa: BLE001 — emotion prior is optional
        pass
    eng.learning = LearningSystem()     # rates/shares/HMM/tier_win
    eng.hist = HistoryStore()           # drop restored scoring rings
    eng.forward = ForwardTables(path=os.path.join(
        tmp, "tierwf_forward_empty.json"))
    _learn_mod._LIVE_NN = None          # fresh counters on next call
    # ...and the three OFF-path stores compute_asset reads directly:
    # the OFF calibrator lanes, the settlement-expectancy ledger and
    # the RL damp/threshold controllers (all loaded from data/*.json
    # at engine init; clean receipts saw empty files).
    eng.continuous_calib = ContinuousCalibrator(
        path=os.path.join(tmp, "tierwf_cont_calib.json"))
    eng.ledger = SettlementLedger(path=os.path.join(tmp, "tierwf_ledger.json"))
    eng.rl = RLSystem(path=os.path.join(tmp, "tierwf_rl.json"))
    # damp_shares/damp_all go through the rlsys MODULE singleton
    # (get_rl()), not engine.rl — replace that too or data/rl.json's
    # damp/boost silently re-scaled every subsystem share in the pack.
    import app.rlsys as _rl_mod
    _rl_mod._RL = RLSystem(path=os.path.join(tmp, "tierwf_rl.json"))
    # load_state also installed the deep-cycle BGN anchor and the
    # persisted connectome — undo both (stateless = no anchor, seed
    # default brains), then re-sync the connectome like boot does.
    # The flywire singleton is process-shared: boot's
    # brains.load_state → fw.load_state poisoned it with the persisted
    # RPE learner (E/drg/flips/delta/balance), and BrainSystem()
    # re-acquires the SAME object — so drop it FIRST and let the fresh
    # BrainSystem build a clean one from the npz.
    import app.flywire as _fw_mod
    eng.bgn._deep_anchor = {}
    _fw_mod._GLOBAL = None
    eng.brains = BrainSystem()
    try:
        eng.brains.fw.ensure()
    except Exception:  # noqa: BLE001, S110
        pass
    # Part 4 isolation: the engine flip hook mutates packs the ON
    # modes share with OFF (receipt: ON floors 72->64 when the engine
    # flipped tf2).  The tier walk owns its flips — harness-side, at
    # the OFF settle only — so the engine router is detached here and
    # ON is structurally untouchable.  (wr/live keep the engine hook:
    # their populations are OFF-only.)
    from app.meta_label import source_router as _source_router
    _tier_router = _source_router()
    eng._src_router = None

    def set_state(sym2: str, bars2) -> None:
        st = pred.feed.state(sym2)
        st.times = [b.t for b in bars2]
        st.opens = [b.o for b in bars2]
        st.highs = [b.h for b in bars2]
        st.lows = [b.l for b in bars2]
        st.closes = [b.c for b in bars2]
        st.volumes = [b.v for b in bars2]
        st.sources = ["backtest"] * len(bars2)
        st.live_price = bars2[-1].c
        st.live_open, st.live_high = bars2[-1].o, bars2[-1].h
        st.live_low = bars2[-1].l
        st.day_open = bars2[0].o

    call_cache: dict[tuple, dict] = {}
    # DETERMINISM: the pack reads wall-clock ages (news decay, cycle
    # countdowns) — two identical-code runs otherwise diverge, and the
    # walk-forward feedback amplifies a single flipped gate into a
    # different calibration trajectory.  Freeze time at the bar
    # timestamp during each pack call so the receipt is reproducible
    # (PYTHONHASHSEED=0 is set by the runner for set-order stability).
    import time as _time_mod
    _real_time = _time_mod.time

    def published_call(t: int, tf: str) -> dict:
        key = (t, tf)
        if key in call_cache:
            return call_cache[key]
        if (t, "*") not in call_cache:
            for s2, b2 in series.items():
                set_state(s2, b2[:t + 1])
            _time_mod.time = lambda _t=t: float(bars[_t].t)
            try:
                pack = pred.pack(ds.at(t), sym)
            finally:
                _time_mod.time = _real_time
            for tf2 in TF_W:
                r = pack.get(tf2) or {}
                call_cache[(t, tf2)] = {
                    "direction": int(r.get("direction") or 0),
                    "conf": float(r.get("confidence") or 0.0),
                    "atr": float(r.get("atr") or 0.0),
                    # Part 4: source + meta-flip provenance so the off
                    # walk can feed the source-cell router the RAW
                    # published-side outcome after each settle
                    "source": str(r.get("direction_source") or "?"),
                    "meta_flip": bool(r.get("meta_flip")),
                }
            call_cache[(t, "*")] = {"ok": True}
        return call_cache[key]

    # accumulators per mode
    acc: dict[str, dict] = {}
    for m in MODES:
        acc[m] = {"taken": [], "waits": [], "fc": [], "slots": 0,
                  "warmup": 0, "infeasible": 0, "conf_blocked": 0,
                  "lane_required": 0, "sub1_blocked": 0,
                  "ev_blocked": 0, "cutoff_blocked": 0}
    # extreme's TOP-DECILE alignment history (engine parity: one
    # symbol-level ring of alignment scores across the walk)
    align_hist: list[float] = []
    n_off_settles = 0
    censored: dict[str, int] = {m: 0 for m in MODES}
    seed_rows: list[dict] = []   # cold-start seed (walk OOS outcomes)
    t_start = time.time()

    for tf, W in TF_W.items():
        last_take: dict[str, int | None] = {m: None for m in MODES}
        pending_fc: dict[str, list[tuple]] = {m: [] for m in MODES}
        atr_seen: list[float] = []   # ATR median for vol-scaled hazard
        # HAZARD IS PER-TF (receipt runC: pooling tf1..tf5 gaps into
        # one fit mixed 40-bar and 360-bar scales — p90 covered ~26%).
        # The forecast for THIS timeframe's next take may only use
        # THIS timeframe's inter-arrival history.
        waits_tf: dict[str, list[float]] = {m: [] for m in MODES}
        t = t0
        while t + W + 1 < len(bars):
            call = published_call(t, tf)
            try:
                if float(call.get("atr") or 0.0) > 0:
                    atr_seen.append(float(call["atr"]))
            except (TypeError, ValueError):
                pass
            side = call["direction"]
            if side not in (1, -1):
                side = 1 if call["conf"] >= 0 else -1   # never flat
            conf = call["conf"]
            entry = bars[t].c
            if entry <= 0:
                t += W
                continue
            sl_d = 0.0
            try:
                blk = risk_block(entry, side, W, call["conf"],
                                 [b.c for b in bars[:t + 1]],
                                 [b.h for b in bars[:t + 1]],
                                 [b.l for b in bars[:t + 1]],
                                 atr=call["atr"], bar_minutes=1.0)
                if blk.get("sl") is not None:
                    sl_d = abs(entry - float(blk["sl"]))
            except (KeyError, TypeError, ValueError, IndexError):
                sl_d = 0.0
            if sl_d <= 0:
                sl_d = FALLBACK_SL_FRAC * entry
            stop_bps = sl_d / entry * 1e4
            rt = float(ROUND_TRIP_BPS[sym])
            path = [(b.h, b.l, b.c) for b in bars[t + 1:t + W + 1]]
            # PAST closes only (never the forward path): regime family
            # for the (r_bucket, regime) pool + the laminar leg of the
            # sub-1:1 tail filter — both measured on what the gate can
            # actually see at formation time.
            closes_past = [b.c for b in bars[max(0, t - 59):t + 1]]
            fam = regime_family(closes_past)
            train = t < t0 + int(EVAL_BARS * TRAIN_FRAC)
            for m in MODES:
                acc[m]["slots"] += 1

            # ── OFF: continuous, canonical 2:1, every slot ────────────
            # Part 4 local flip (engine router detached above): the
            # cell's walk-forward raw record decides the SIDE the OFF
            # trade ships — mirrored when measurably losing (0
            # abstentions; only the side changes).  Applied here, at
            # the OFF settle, so ON rows never see it.
            _meta_flip = bool(
                _tier_router.should_flip(call.get("source") or "", tf)
                or _tier_router.should_flip_tf(tf))
            _side_off = -side if _meta_flip else side
            win_off, bps_off, _ = settle(entry, _side_off, sl_d, 2.0, path)
            bps_off -= rt
            # Part-3: report the SAME OFF side at all three R:R ratios —
            # router/observe above stay on the pure 2:1 lane (shipped).
            _off_r = {}
            for _r in (1.0, 1.5, 2.0):
                _w, _b, _ = settle(entry, _side_off, sl_d, _r, path)
                _off_r[str(_r)] = (_w, _b - rt)
            # Part 4: feed the source-cell router the RAW published
            # side's outcome (flip inverts it) — walk-forward, so the
            # next slot's decision sees only outcomes already settled.
            # QUALIFICATION IS TRAIN-ONLY EVIDENCE: feeding test
            # outcomes lets a cell cross N_MIN mid-test (the receipt's
            # tape-coherence trap: train n=84, crosses at test #16 and
            # flips winners) — rings cap at the train split.
            if train:
                _raw_off = (not win_off) if _meta_flip else bool(win_off)
                _tier_router.observe(call.get("source") or "", tf, _raw_off)
                # tf-dimension ring: tier-scoped by construction (wr
                # never feeds it — see app/meta_label.py note)
                _tier_router.observe_tf(tf, _raw_off)
            if last_take["off"] is not None:
                acc["off"]["waits"].append(t - last_take["off"])
                waits_tf["off"].append(t - last_take["off"])
            acc["off"]["taken"].append(
                {"train": train, "win": win_off, "bps": bps_off,
                 "r": 2.0, "p": None, "warmup": False,
                 "tf": tf, "conf": conf,
                 # Part 4: source provenance for the (source, tf)
                 # cell analysis (additive audit field)
                 "source": call.get("source") or "?",
                 # Part-3: the same OFF side settled at 1:1 / 1.5:1
                 "win_r": {k: v[0] for k, v in _off_r.items()},
                 "bps_r": {k: v[1] for k, v in _off_r.items()}})
            seed_rows.append({"tf": tf, "r": 2.0, "conf": conf,
                              "win": bool(win_off), "warmup": False,
                              "fam": fam})
            last_take["off"] = t
            mem_c.observe(sym, tf, conf, bool(win_off))   # pure 2:1 lane
            n_off_settles += 1

            # ── ON tiers: calibrated gate, walk-forward ──────────────
            for tier, target in TIERS.items():
                m = tier
                take, r_sel, p_gate, warm = False, 2.0, None, False
                gate_src = "none"
                # per-tier z (ok/hard/extreme = 2.05) + regime pool.
                # p_base is asked at r=2.0 first (the rung gated takes
                # occupy); while only warm-up rows exist the query
                # falls back to the TEACHING rung (fair-share) so the
                # lane the warm-up fills is the lane that answers —
                # geometry then projects from that measured rung.
                r_warm = fair_share_r(target)
                p_info = calibrated_win_prob(
                    sym, tf, 2.0, conf, calib=mem_c, tier_calib=mem_t,
                    target=target, regime=fam)
                p_base = p_info.get("p")
                p_base_r = 2.0
                if p_base is None:
                    p_info = calibrated_win_prob(
                        sym, tf, r_warm, conf, calib=mem_c,
                        tier_calib=mem_t, target=target, regime=fam)
                    p_base = p_info.get("p")
                    p_base_r = r_warm
                # COMPOSITE EDGE SCORE S (mandate item 1): the rank
                # the cutoff solve orders by — the confidence
                # composite (isotonic × Wilson LCB).  Structure
                # (tf1-tf3 unanimity, top-decile alignment) stays a
                # GATE FILTER below (the confluence/align blocks), not
                # a rank weight: on the receipt walk its factors
                # measured anti-correlated (structure-clean realized
                # 76-84% vs pooled 85.7% at extreme).  Recorded for
                # EVERY tier slot (warm included) so solve and gate
                # compare the same score.
                _s = round(min(max(float(conf or 0.0), 0.0), 1.0), 4)
                rungs = tier_rungs(target)
                # structure tiers (hard/extreme) may solve their
                # cutoff before any quotable p exists — their floor
                # IS the empirical (τ, R_T); easy/normal/ok still
                # need p_base (EV floor + projection).
                _struct = target >= TIER_CONFLUENCE_MIN_TARGET
                cutoff = (mem_t.cutoff_for(target, rungs,
                                           sym=sym, tf=tf)
                          if (rungs and (p_base is not None
                                         or _struct)) else None)
                _need_p = p_base is None and not _struct
                if _need_p or cutoff is None:
                    # CLOSED-LOOP WARM-UP: no empirical (τ, R_T) is
                    # solved yet (or a non-structure tier cannot
                    # quote p) — take and teach at the tier's
                    # fair-share rung (counted separately; NEVER a
                    # gated pass) until the rows back a cutoff solve.
                    take, warm = True, True
                    r_sel = r_warm
                    gate_src = ("warmup" if p_base is None
                                else "warmup-cutoff")
                else:
                    # CLOSED-LOOP LADDER: the tier trades only its own
                    # rungs (TIER_R_RUNGS), capped at the solved R_T.
                    # r_base = the rung p_base was measured at (2.0
                    # once gated takes built that lane, else the
                    # teaching rung) so the projection math is sound.
                    geom = tier_geometry(
                        stop_bps=stop_bps, round_trip_bps=rt,
                        # structure tiers: the solved empirical cutoff
                        # IS the floor — geometry certifies the fee
                        # clearance only (p ≥ target would reject
                        # every sub-0.25R rung whenever the projected
                        # p sits under 0.90, even at huge stops)
                        p_base=(None if _struct else p_base),
                        r_base=p_base_r, target=target,
                        r_max=float(cutoff["r_max"]))
                    if not geom.get("feasible"):
                        acc[m]["infeasible"] += 1
                    r_sel = (float(geom["r"])
                             if geom.get("feasible") else None)
                    cand = None
                    if r_sel is not None:
                        cand = calibrated_win_prob(
                            sym, tf, r_sel, conf,
                            calib=mem_c, tier_calib=mem_t,
                            target=target, regime=fam)
                        if not (cand.get("p") is not None and str(
                                cand.get("source") or ""
                        ).startswith(("tier-lane", "tier-bucket"))):
                            cand = None
                    # CLOSED-LOOP CUTOFF GATE (mandate 2026-12-10):
                    # the take decision is (score ≥ τ_T ∧ R ≤ R_T) on
                    # the EMPIRICALLY SOLVED cutoff (OOS folds with the
                    # 2.5pp margin, Wilson z=2.05) — the legacy raw
                    # p ≥ target projection is telemetry + the EV
                    # floor only, never the gate itself.
                    cutoff_pass = False
                    if (cutoff is not None and geom.get("feasible")
                            and r_sel is not None
                            and _s >= float(cutoff["tau"])
                            and r_sel <= float(cutoff["r_max"]) + 1e-9):
                        cutoff_pass = True
                    if cutoff_pass:
                        take = True
                        if cand is not None:
                            p_gate = cand["p"]
                            gate_src = str(cand.get("source") or "")
                        elif r_sel is not None and p_base is not None:
                            p_gate = project_p_at_r(p_base, p_base_r,
                                                    r_sel)
                            gate_src = "projected"
                        else:
                            p_gate = None
                            gate_src = "cutoff"
                        # LAYER-3 NET-EV FLOOR — Easy/Normal/OK only:
                        # strictly positive EV after fees on the p
                        # that gates.  Hard/Extreme carry NO p-floor
                        # here: their fee burden is structural —
                        # tier_geometry only returns rungs clearing
                        # fee_clearance_ok (TP > 2.2×round_trip_fee,
                        # barriers.py), the mandate's Hard/Extreme
                        # cost contract.
                        if (p_gate is not None and r_sel is not None
                                and target < TIER_CONFLUENCE_MIN_TARGET):
                            be = breakeven_win_rate(
                                stop_bps, r_sel * stop_bps, rt)
                            if p_gate <= be:
                                take = False
                                acc[m]["ev_blocked"] += 1
                        # MULTI-TF CONFLUENCE (parity with
                        # app/engine._tier_gate): HARD needs tf1-tf3
                        # unanimous on this side — mandate item 2
                        # gives EXTREME the top-decile MTF leg (below)
                        # instead, and forcing tf1-tf3 there starves
                        # the gated set to ~2 takes/walk.  VPIN: no
                        # aggressor split in this pack → None → the
                        # toxicity leg is honestly unavailable.
                        if (take
                                and TIER_CONFLUENCE_MIN_TARGET
                                <= target < 0.90 - 1e-9):
                            for tf_c in TIER_CONFLUENCE_TFS:
                                if tf_c not in TF_W:
                                    continue
                                d_c = published_call(
                                    t, tf_c)["direction"]
                                if d_c != side:
                                    take = False
                                    acc[m]["conf_blocked"] += 1
                                    break
                        # EXTREME: TOP-DECILE MTF ALIGNMENT (engine
                        # parity: the ring scores every extreme
                        # evaluation; a fresh-direction unanimity is
                        # required while history is young).
                        if (round(float(target), 2) == 0.90
                                and r_sel is not None):
                            # engine parity (_tier_align_topdec):
                            # flats are not readings; thin history
                            # (thr forced to 1.0) demands unanimity
                            # by construction, thick history passes
                            # on the rolling top-decile score alone
                            _dirs = [published_call(t, tf0)["direction"]
                                     for tf0 in sorted(TF_W)]
                            _dirs = [d for d in _dirs if d != 0]
                            _score = (sum(1 for d in _dirs
                                          if d == side)
                                      / max(1, len(_dirs)))
                            _thr = (rolling_pct(align_hist,
                                                ALIGN_TOP_DECILE)
                                    if len(align_hist)
                                    >= ALIGN_MIN_HISTORY else 1.0)
                            align_hist.append(_score)
                            _aligned = _score >= _thr - 1e-9
                            if take and not _aligned:
                                take = False
                                acc[m]["conf_blocked"] += 1
                        # 3-LAYER SUB-1:1 TAIL FILTER: tight rungs
                        # need laminar flow (layer 2); layer 3 is the
                        # EV floor above / the fee-clearance rung
                        # filter inside geometry (hard/extreme).
                        if (take and r_sel is not None
                                and r_sel <= SUB1_TIGHT_MAX + 1e-9):
                            flow = reynolds_regime(closes_past)
                            if flow.get("ok") is False:
                                take = False
                                acc[m]["sub1_blocked"] += 1
                    else:
                        acc[m]["cutoff_blocked"] += 1
                if take:
                    win, bps, _ = settle(entry, side, sl_d, r_sel, path)
                    bps -= rt
                    if last_take[m] is not None:
                        gap = t - last_take[m]
                        acc[m]["waits"].append(gap)
                        waits_tf[m].append(gap)
                    # resolve EVERY pending forecast against this take:
                    # one pending is appended per WAIT slot but takes
                    # are rarer — popping only one per take let old
                    # forecasts resolve cycles later (actuals inflated
                    # past every p90; pooled coverage ~21%).
                    while pending_fc[m]:
                        (w_t, p50, p90, p95, w_conf, w_n, w_atr,
                         w_src, w_slot) = pending_fc[m].pop(0)
                        actual = t - w_t
                        acc[m]["fc"].append(
                            {"actual": actual, "p50": p50,
                             "p90": p90, "p95": p95, "conf": w_conf,
                             "n_at_record": w_n,
                             "atr_ratio": round(w_atr, 3),
                             "source": w_src, "slot": w_slot,
                             "tf": tf})
                    acc[m]["taken"].append(
                        {"train": train, "win": win, "bps": bps,
                         "r": r_sel, "p": p_gate, "warmup": warm,
                         "tf": tf, "conf": conf, "s": _s,
                         "psrc": gate_src,
                         "source": call.get("source") or "?"})
                    seed_rows.append({"tf": tf, "r": r_sel,
                                      "conf": conf, "win": bool(win),
                                      "warmup": warm, "fam": fam,
                                      "s": _s})
                    if warm:
                        acc[m]["warmup"] += 1
                    last_take[m] = t
                    mem_t.observe(sym, tf, r_sel, conf, bool(win),
                                  fam=fam, s=_s)
                else:
                    # WAIT — ask the forecaster what it would say now
                    # (THIS tf's gaps only — see waits_tf)
                    gaps = waits_tf[m]
                    # volatility-scaled hazard: wait x median_ATR /
                    # current_ATR (user order 2026-12-10)
                    _atr_ratio = 1.0
                    try:
                        _cur_atr = float(call.get("atr") or 0.0)
                        _seen = [a for a in atr_seen if a > 0]
                        if _cur_atr > 0 and _seen:
                            _med_atr = _q(_seen, 0.5)
                            if _med_atr:
                                _atr_ratio = _med_atr / _cur_atr
                    except (TypeError, ValueError):
                        _atr_ratio = 1.0
                    fc = wait_quantiles(gaps, atr_ratio=_atr_ratio)
                    pending_fc[m].append(
                        (t, float(fc.get("p50_bars") or 0.0),
                         float(fc.get("p90_bars") or 0.0),
                         float(fc.get("p95_bars") or 0.0), conf,
                         int(fc.get("samples") or 0),
                         float(fc.get("atr_ratio") or 1.0),
                         str(fc.get("source") or ""),
                         W))
            t += W
        # forecasts still pending when this tf's walk ended are
        # censored (right-tracked waits) — reported honestly
        for m in MODES:
            censored[m] += len(pending_fc[m])

    # ── summarize this asset ─────────────────────────────────────────
    out_modes: dict[str, dict] = {}
    for m in MODES:
        rows = acc[m]["taken"]
        test = [r for r in rows if not r["train"]]
        waits = list(acc[m]["waits"])
        fcs = list(acc[m]["fc"])
        abs_err = [abs(f["p50"] - f["actual"]) for f in fcs]
        cover = [1.0 if f["actual"] <= f["p90"] else 0.0 for f in fcs]
        # MANDATE 2026-12-10: the acceptance coverage is measured on
        # the p95 high-certainty window (≥90%); p90 stays reported
        # for continuity (77.2% is why it was raised).
        cover95 = [1.0 if f["actual"] <= f.get("p95", f["p90"])
                   else 0.0 for f in fcs]
        # acceptance band (receipt-established): rows recorded with
        # ≥15 samples of gap history — early-history rows carry a
        # ladder-sized window no quantile can honestly cover.
        n15 = [f for f in fcs if (f.get("n_at_record") or 0) >= 15]
        cover95_n15 = [1.0 if f["actual"] <= f.get("p95", f["p90"])
                       else 0.0 for f in n15]
        out_modes[m] = {
            "slots": acc[m]["slots"],
            "taken": len(rows),
            "taken_test": len(test),
            "warmup": acc[m]["warmup"],
            "wr": (sum(r["win"] for r in rows) / len(rows)
                   if rows else None),
            "wr_test": (sum(r["win"] for r in test) / len(test)
                        if test else None),
            # Part-3: OFF mode reports WR + net bp/trade at all three
            # ratios (test rows); ON tiers stay on their 2:1 gate.
            "wr_test_by_r": (
                {r: sum(x["win_r"][r] for x in test) / len(test)
                 for r in sorted({k for x in test
                                  for k in x.get("win_r", {})})}
                if m == "off" and test else None),
            "net_bps_by_r": (
                {r: sum(x["bps_r"][r] for x in test) / len(test)
                 for r in sorted({k for x in test
                                  for k in x.get("bps_r", {})})}
                if m == "off" and test else None),
            "wr_test_gated": (
                sum(r["win"] for r in test if not r["warmup"])
                / max(1, sum(1 for r in test if not r["warmup"]))
                if m != "off" else None),
            "pct_slots_traded": (len(rows) / acc[m]["slots"]
                                 if acc[m]["slots"] else None),
            "wait_p50_bars": _q(waits, 0.5),
            "wait_p90_bars": _q(waits, 0.9),
            "fc_n": len(fcs),
            "fc_p50_mae": (statistics.mean(abs_err)
                           if abs_err else None),
            "fc_p90_coverage": (statistics.mean(cover)
                                if cover else None),
            "fc_p95_coverage": (statistics.mean(cover95)
                                if cover95 else None),
            "fc_p95_coverage_n15": (statistics.mean(cover95_n15)
                                    if cover95_n15 else None),
            "fc_censored": censored[m],
            "cutoff_blocked": acc[m]["cutoff_blocked"],
            "test": test,
            "waits": waits,
            "fc_rows": fcs,
            "r_hist": {str(r): sum(1 for x in rows
                                   if abs(float(x.get("r") or 0)
                                          - float(r)) < 1e-9)
                       for r in sorted({float(x.get("r") or 0)
                                        for x in rows})},
            "infeasible": acc[m]["infeasible"],
            "conf_blocked": acc[m]["conf_blocked"],
            "lane_required": acc[m]["lane_required"],
            "sub1_blocked": acc[m]["sub1_blocked"],
            "ev_blocked": acc[m]["ev_blocked"],
            # audit rows (final precision pass): gated test takes with
            # the quoted p and WHICH rung answered — survive the
            # test/waits strip so p-vs-realized can be diagnosed
            "taken_rows": [r for r in test if not r.get("warmup")],
            # Part 4 (2026-12-13): the TRAIN-split takes — the meta
            # rule must be derived here and evaluated once on
            # taken_rows (test), never the other way round
            "train_rows": [r for r in rows
                           if r.get("train") and not r.get("warmup")],
        }
    return {"sym": sym, "modes": out_modes,
            "wall_s": round(time.time() - t_start, 1),
            "n_off_settles": n_off_settles, "seed_rows": seed_rows}


# ─────────────────────────── aggregation + report ────────────────────
def agg(results: list[dict]) -> dict:
    out: dict = {"modes": {}}
    for m in MODES:
        rows: list[dict] = []
        waits: list[float] = []
        fcs: list[dict] = []
        slots = taken = warm = 0
        for r in results:
            mm = r["modes"][m]
            rows.extend(mm["test"])
            waits.extend(mm["waits"])
            fcs.extend(mm.get("fc_rows") or [])
            slots += mm["slots"]
            taken += mm["taken"]
            warm += mm["warmup"]
        gated = [x for x in rows if not x.get("warmup")]
        cover95 = [1.0 if f["actual"] <= f.get("p95", f["p90"])
                   else 0.0 for f in fcs]
        n15 = [f for f in fcs if (f.get("n_at_record") or 0) >= 15]
        cover95_n15 = [1.0 if f["actual"] <= f.get("p95", f["p90"])
                       else 0.0 for f in n15]
        out["modes"][m] = {
            "target": (TIERS.get(m) if m != "off" else None),
            "slots": slots,
            "taken": taken,
            "warmup": warm,
            "test_n": len(rows),
            "test_wr": (sum(x["win"] for x in rows) / len(rows)
                        if rows else None),
            # Part-3: pooled OFF WR + net bp/trade at 1:1 / 1.5:1 / 2:1
            "wr_test_by_r": (
                {r: sum(x["win_r"][r] for x in rows) / len(rows)
                 for r in sorted({k for x in rows
                                  for k in x.get("win_r", {})})}
                if m == "off" and rows else None),
            "net_bps_by_r": (
                {r: sum(x["bps_r"][r] for x in rows) / len(rows)
                 for r in sorted({k for x in rows
                                  for k in x.get("bps_r", {})})}
                if m == "off" and rows else None),
            "test_wr_gated": (sum(x["win"] for x in gated) / len(gated)
                              if gated and m != "off" else None),
            "pct_slots_traded": (taken / slots if slots else None),
            "wait_p50_bars": _q(waits, 0.5),
            "wait_p90_bars": _q(waits, 0.9),
            "fc_n": len(fcs),
            "fc_p95_coverage": (statistics.mean(cover95)
                                if cover95 else None),
            "fc_p95_coverage_n15": (statistics.mean(cover95_n15)
                                    if cover95_n15 else None),
        }
    return out


def write_report(out: dict, results: list[dict], wall: float) -> None:
    js = os.path.join(OUT_DIR, "tier_wf.json")
    md = os.path.join(OUT_DIR, "tier_wf.md")
    payload = {"meta": {"wall_s": round(wall, 1),
                        "eval_bars": EVAL_BARS,
                        "train_frac": TRAIN_FRAC,
                        "interval": INTERVAL,
                        "note": ("slot-paced walk-forward; gate = "
                                 "calibrated_win_prob + tier_geometry "
                                 "same code as live; 1h tape stand-in"),
                        "warmup_rule": (
                            "tier modes take while the calibrator "
                            "cannot answer (counted separately); the "
                            "gate never passes on raw confidence")},
               "agg": out, "per_asset": [
                   {k: v for k, v in r.items()
                if k not in ("modes", "seed_rows")}
                   | {"modes": {m: {kk: vv for kk, vv in mm.items()
                                    if kk not in ("test", "waits")}
                                for m, mm in r["modes"].items()}}
                   for r in results]}
    with open(js, "w") as fh:
        json.dump(payload, fh, indent=1)

    lines = [
        "# WR-tier walk-forward verification (abstention feature)",
        "",
        (f"Wall {wall:.0f}s · {EVAL_BARS} eval bars/asset · "
         f"train/test {int(TRAIN_FRAC * 100)}/{int((1 - TRAIN_FRAC) * 100)}"
         f" · tape {INTERVAL} (1h stand-in for 1m unless WR_INTERVAL=1m)"),
        "",
        ("Gate = CLOSED-LOOP empirical cutoff (solve_empirical_cutoff: "
         "OOS folds, WR ≥ target + 2.5pp, Wilson z=2.05) → "
         "`tier_geometry` (own rungs ≤ R_T, fee clearance) — the same "
         "functions the live engine calls. OFF = continuous 2:1 at "
         "every slot (never flat)."),
        "",
        ("| mode | target | taken (test) | realized WR (test) | "
         "WR gated | % slots traded | wait p50 | wait p90 |"),
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in MODES:
        mm = out["modes"][m]
        tgt = f"{mm['target']:.0%}" if mm.get("target") else "—"
        lines.append(
            f"| {m} | {tgt} | {mm['test_n']} | {_pct(mm['test_wr'])} "
            f"| {_pct(mm.get('test_wr_gated'))} "
            f"| {_pct(mm['pct_slots_traded'])} "
            f"| {mm['wait_p50_bars'] if mm['wait_p50_bars'] is not None else '—'}"
            f" bars | {mm['wait_p90_bars'] if mm['wait_p90_bars'] is not None else '—'} bars |")
    lines += ["", "## Forecaster accuracy (pooled, per asset)", "",
              ("| asset | mode | fc n | p50 MAE (bars) | p90 cov | "
               "p95 cov | p95 cov n≥15 |"),
              "|---|---|---|---|---|---|---|"]
    for r in results:
        for m in MODES:
            mm = r["modes"][m]
            if mm.get("fc_n"):
                lines.append(
                    f"| {r['sym']} | {m} | {mm['fc_n']} "
                    f"| {mm['fc_p50_mae']:.1f} "
                    f"| {_pct(mm['fc_p90_coverage'])} "
                    f"| {_pct(mm['fc_p95_coverage'])} "
                    f"| {_pct(mm.get('fc_p95_coverage_n15'))} |")
    _cov95 = [mm.get("fc_p95_coverage_n15")
              for mm in out["modes"].values()
              if mm.get("fc_p95_coverage_n15") is not None]
    if _cov95:
        lines += ["",
                  (f"**Pooled p95 coverage on the n≥15 acceptance band "
                   f"{statistics.mean(_cov95):.1%}** — mandate: "
                   f"future-window empirical coverage ≥ 90% on the p95 "
                   f"window (rows with ≥15 gap samples; early-history "
                   f"rows are reported unfiltered alongside).")]
    lines += ["", "## Honest notes", "",
              ("* Warmup trades (taken while the calibrator cannot "
               "answer yet) are counted separately; `WR gated` excludes "
               "them — that column is the tier promise measured."),
              ("* ACCEPTANCE = `WR gated` (the enforced OOS win rate of "
               "score≥τ ∧ R≤R_T takes, warmups excluded) per the "
               "mandate's gate contract; `realized WR (test)` shows the "
               "whole walk including teaching takes, never the promise."),
              ("* Waits are in BARS on this tape (1 bar = 1h unless "
               "WR_INTERVAL=1m); minutes = bars × 60 on the stand-in."),
              ("* p95 coverage: share of realized waits at or under the "
               "forecaster's Student-t scaled p95 window — ≥90% is the "
               "high-certainty acceptance; p90 (pre-raising baseline) "
               "is shown alongside.")]
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", js, "and", md)


def main() -> None:
    import sys
    os.environ.setdefault("PYTHONHASHSEED", "0")  # stable set iteration
    data_root = os.environ.get("CRYPTO_DATA") or "/tmp/crypto"
    syms = sys.argv[1:] or list(SYMS)
    syms = [s.upper() for s in syms if s.upper() in SYMS] or list(SYMS)
    t0 = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WR_WORKERS") or len(syms))) as ex:
        futs = {ex.submit(run_asset, s, data_root): s for s in syms}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: syms.index(r["sym"]))
    out = agg(results)
    wall = time.time() - t0
    write_report(out, results, wall)
    # ── COLD-START SEED (user order 2026-12-10) ─────────────────────
    # Every settled walk row is OOS relative to its own formation, so
    # the whole walk IS the walk-forward backtest result the live
    # TierCalibrator must be pre-seeded with.  Keyed exactly like the
    # live store (`symbol|tf|R<bucket>`); app/calib merges this file
    # under live rows at boot — bar-1 answers instead of days of
    # "Calibration insufficient".
    from app.calib import _rr_bucket
    _lanes: dict[str, list] = {}
    _n_seed = 0
    for r in results:
        for sr in r.get("seed_rows") or []:
            key = f"{r['sym']}|{sr['tf']}|R{_rr_bucket(sr['r'])}"
            # 4-elem lane rows (app/calib._tier_row): (conf, win, fam,
            # r) — r feeds the empirical cutoff solver's R filter;
            # 5th slot = composite score S when the walk recorded it
            _row = [round(float(sr["conf"]), 4),
                    1.0 if sr["win"] else 0.0,
                    str(sr.get("fam") or "mixed"),
                    float(sr.get("r") or 0.0)]
            try:
                _sv = float(sr.get("s") or 0.0)
                if _sv > 0:
                    _row.append(round(_sv, 4))
            except (TypeError, ValueError):
                pass
            _lanes.setdefault(key, []).append(_row)
            _n_seed += 1
    _seed_path = os.path.join(OUT_DIR, "tier_calibration_seed.json")
    with open(_seed_path, "w") as fh:
        json.dump({"lanes": _lanes,
                   "meta": {"source": "backtest/tier_wf walk-forward",
                            "rows": _n_seed,
                            "lanes_n": len(_lanes),
                            "note": ("settled OOS walk rows; merged "
                                     "under live rows by "
                                     "app/calib.TierCalibrator.load")}},
                  fh, indent=1)
    print("wrote", _seed_path, f"({_n_seed} rows, {len(_lanes)} lanes)")
    print(f"\ntier_wf wall {wall:.0f}s")
    for m in MODES:
        mm = out["modes"][m]
        print(f"  {m:8s} target={mm['target'] or '-':>4} "
              f"test_n={mm['test_n']:4d} "
              f"wr_enforced={_pct(mm.get('test_wr_gated')):>6} "
              f"wr_all={_pct(mm['test_wr']):>6} "
              f"slots={_pct(mm['pct_slots_traded']):>6} "
              f"wait50={mm['wait_p50_bars']} wait90={mm['wait_p90_bars']} "
              f"fc95_n15={_pct(mm.get('fc_p95_coverage_n15'))}")


if __name__ == "__main__":
    main()
