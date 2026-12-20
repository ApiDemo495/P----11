"""Formula registry — signal formulas that feed the CCI sum.

  F1..F19, F22..F27, F31 : direct [-1,1] signals (weighted summands)
  F32..F35               : live order-book / liquidation layer (DBI depth
                           imbalance, MPD micro-price, CWA cancel
                           elasticity, LNP liquidation pressure)
  F20 (DRHE)             : confidence multiplier only (not a signal)
  F28 (ARC), F29 (DLP)   : risk layer in app/risk.py (price-level outputs)
  F30 (PCV)              : post-CCI validator (needs the CCI as input)
  F21 (CCI)              : the aggregator itself (app.cci)
"""
from __future__ import annotations

from ..config import HIST_CWP, HIST_GAMMA_MAX, HIST_IDIV, HIST_IRECENT_MAX, HIST_R_ANOMALY, HIST_SA, HIST_SS, HIST_STD_R, HIST_TAU
from ..models import FormulaContext
from .f01_f10 import (
    f01_rpic,
    f02_cdif,
    f03_pem,
    f04_satd,
    f05_irkg,
    f06_ssbd,
    f07_wrpp,
    f08_rtdi,
    f09_cldf,
    f10_dvdi,
)
from .f11_f20 import (
    f11_msrc,
    f12_rmet,
    f13_diq,
    f14_tci,
    f15_arsi,
    f16_isa,
    f17_vad,
    f18_ccmdr,
    f19_pmtl,
    f20_drhe,
)
from .f22_f31 import (
    f22_bapr,
    f23_sard,
    f24_fbps,
    f25_tmdm,
    f26_ifds,
    f27_vcdp,
    f31_clre,
)
from .f32_f35 import f32_dbi, f33_mpd, f34_cwa, f35_lnp
from .f36_f44 import (
    f36_tvf,
    f37_rpg,
    f38_vrp,
    f39_ctx,
    f40_vlq,
    f41_fnd,
    f42_mdc,
    f43_crc,
    f44_hdg,
)

FORMULA_NAMES: dict[int, str] = {
    1: "RPIC", 2: "CDIF", 3: "PEM", 4: "SATD", 5: "IRKG",
    6: "SSBD", 7: "WRPP", 8: "RTDI", 9: "CLDF", 10: "DVDI",
    11: "MSRC", 12: "RMET", 13: "DIQ", 14: "TCI", 15: "ARSI",
    16: "ISA", 17: "VAD", 18: "CCMDR", 19: "PMTL", 20: "DRHE",
    21: "CCI", 22: "BAPR", 23: "SARD", 24: "FBPS", 25: "TMDM",
    26: "IFDS", 27: "VCDP", 28: "ARC", 29: "DLP", 30: "PCV", 31: "CLRE",
    32: "DBI", 33: "MPD", 34: "CWA", 35: "LNP",
    # F36-F44: diagnosis-driven block (see f36_f44.py) — each one answers a
    # defect measured on 3 years of tape, not a new theoretical story.
    36: "TVF", 37: "RPG", 38: "VRP", 39: "CTX", 40: "VLQ",
    41: "FND", 42: "MDC", 43: "CRC", 44: "HDG",
}

FORMULA_FUNCTIONS = {
    1: f01_rpic, 2: f02_cdif, 3: f03_pem, 4: f04_satd, 5: f05_irkg,
    6: f06_ssbd, 7: f07_wrpp, 8: f08_rtdi, 9: f09_cldf, 10: f10_dvdi,
    11: f11_msrc, 12: f12_rmet, 13: f13_diq, 14: f14_tci, 15: f15_arsi,
    16: f16_isa, 17: f17_vad, 18: f18_ccmdr, 19: f19_pmtl, 20: f20_drhe,
    22: f22_bapr, 23: f23_sard, 24: f24_fbps, 25: f25_tmdm,
    26: f26_ifds, 27: f27_vcdp, 31: f31_clre,
    # order-book / liquidation layer (user-authorized extension):
    32: f32_dbi, 33: f33_mpd, 34: f34_cwa, 35: f35_lnp,
    # diagnosis-driven layer (added 2026-11-23 after grading F1-F35 on
    # 3 years of real tape): trend persistence, exhaustion, cost-to-edge,
    # liquidity vacuum, carry, cross-asset confirmation, hold duration.
    36: f36_tvf, 37: f37_rpg, 38: f38_vrp, 39: f39_ctx, 40: f40_vlq,
    41: f41_fnd, 42: f42_mdc, 43: f43_crc, 44: f44_hdg,
}

# Formulas bounded to [-1, +1] (DRHE is the documented exception)
DIRECTIONAL_FORMULAS: list[int] = [f for f in list(FORMULA_FUNCTIONS) if f != 20]

# MEASURED SIGN REVERSALS (2026-11-09, backtest/REAL_RESULTS.md S4):
# F4 SATD, F13 DIQ and F22 BAPR are momentum-confirmation signals by
# design, and on the app's native 1-minute tape they were
# ANTI-predictive in every one of 10 walk-forward folds (9,706 graded
# full-engine decisions, BTC Aug-Sep 2026: pooled sign accuracy
# 47.7-48.3%, no fold above 49.1%) - at 22-247-minute horizons this
# market systematically fades the move these formulas confirm.
# Their votes are REVERSED, never removed: each still computes and
# votes at full weight, now as the mean-reversion voter the tape
# says it actually is.
SIGN_REVERSALS: dict[int, int] = {4: -1, 13: -1, 22: -1}

# Stage-2.1 formula families for the Hurst-regime weight tilt (engine
# cci.compute): momentum-confirming voters vs mean-reversion voters.
# F4/F13/F22 appear as REVERSION because the fusion consumes them
# through SIGN_REVERSALS — classify by the VOTE THE FUSION SEES, not
# by the raw formula body.
MOMENTUM_FIDS = frozenset({7, 11, 17, 19, 25, 36, 37, 40, 43, 44})
REVERSION_FIDS = frozenset({3, 4, 12, 13, 15, 18, 22, 23, 24, 27, 31,
                            41, 42})
# Everything else (structure/volatility/cost) stays regime-neutral.
FAMILY_TILT_TRENDING = (1.18, 0.78)    # (momentum, reversion) multipliers
FAMILY_TILT_REVERTING = (0.78, 1.18)   # mirrored

# intermediate key -> (ring name, maxlen) : pre-normalization scalars that feed
# the rolling baselines referenced by the formulas themselves.
_INTERMEDIATE_RINGS: dict[str, tuple[str, int]] = {
    "gamma": ("gamma", HIST_GAMMA_MAX),        # F1  Gamma_max (500 GRCs)
    "irecent": ("irecent", HIST_IRECENT_MAX),  # F2  max inversions (200 GRCs)
    "ss": ("ss", HIST_SS),                     # F6  SS baseline/sigma (100 GRCs)
    "cwp": ("cwp", HIST_CWP),                  # F7  sigma_CWP (200 GRCs)
    "tau": ("tau", HIST_TAU),                  # F9  tau_half baseline (300 GRCs)
    "idiv": ("idiv", HIST_IDIV),               # F10 I_div_max (300 GRCs)
    "sa": ("sa", HIST_SA),                     # F16 SA_max (300 GRCs)
    "std_r": ("std_r", HIST_STD_R),            # F20 volatility baseline (200 GRCs)
    "ranom": ("ranom", HIST_R_ANOMALY),        # F31 R_baseline/sigma_R (200 GRCs)
}


def compute_all(ctx: FormulaContext, record: bool = False,
                anomalies: list | None = None,
                only: set | None = None) -> dict[int, float]:
    """Run all registered signal formulas for one (asset, timeframe).

    `record=True` appends GRC-cadence history entries (used only at GRCs);
    event-driven recomputes pass record=False so baselines keep their cadence.

    `anomalies` (optional collector) receives (fid, kind, err) for every
    swallowed exception / NaN — feeds the Ollama formula auditor instead
    of failing silently.

    `only` (optional id set) evaluates JUST those formulas — P19's gauge
    passes need the top-5 weighted ids and nothing else, and the old
    full 44-formula recompute × 3 gauges was the measured 3.4 s hotspot
    inside compute_asset. Same math, same dict contract for the keys
    requested: unsignalled ids are simply absent from the output.
    """
    out: dict[int, float] = {}
    from .. import loadgov as _gov
    for fid, fn in FORMULA_FUNCTIONS.items():
        if only is not None and fid not in only:
            continue
        # issue: one compute_all used to run ~1 s of pure Python as a SINGLE
        # loadgov unit — the event loop starved behind it (ENGINE BUSY 3.5 s).
        # Yield between formulas: ~0 ms when the loop is healthy.
        _gov.cooperate()
        try:
            val = float(fn(ctx))
        except Exception as e:
            if anomalies is not None:
                import traceback as _tb
                anomalies.append((fid, "exception",
                                  _tb.format_exc()[-800:] or repr(e)))
            val = 0.0
        if val != val or val in (float("inf"), float("-inf")):   # NaN/inf
            if anomalies is not None:
                anomalies.append((fid, "nan", None))
            val = 0.0
        out[fid] = val * SIGN_REVERSALS.get(fid, 1)

    if record:
        hist = ctx.hist
        for key, (ring_name, maxlen) in _INTERMEDIATE_RINGS.items():
            val = ctx.intermediates.get(key)
            if val is None and key == "ranom":
                from .f22_f31 import clre_anomaly
                try:
                    val = clre_anomaly(ctx)
                except Exception:
                    val = None
            if val is not None and val == val:
                hist.ring(hist.tf_key(ctx.symbol, ctx.tf, ring_name), maxlen).append(val)
        # RPIC outputs feed Bgn coherence (last 50 GRC cycles per timeframe)
        hist.ring(hist.tf_key(ctx.symbol, ctx.tf, "rpic"), HIST_GAMMA_MAX).append(out[1])
        # Formula 20 regime label (drives durations + regime age)
        regime = ctx.intermediates.get("regime_label")
        if regime is not None:
            from ..history import _float_to_regime
            hist.append_regime(ctx.symbol, ctx.tf, _float_to_regime(regime))
        # Formula 18 auto-learning: commit streak outcome at GRC cadence only
        from .f11_f20 import current_streak
        sign_, n_, lam_ = current_streak(ctx)
        hist.commit_streak(ctx.symbol, sign_, n_, lam_)
        # Formula 27 auto-learning: commit finished volatility clusters
        from .f22_f31 import analyze_vol_clusters
        try:
            info = analyze_vol_clusters(ctx)
            hist.commit_vol_cluster(ctx.symbol, info)
        except Exception:
            pass
    return out
