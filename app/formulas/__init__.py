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

import math

from ..config import (
    HIST_GAMMA_MAX,
    HIST_IRECENT_MAX,
    HIST_R_ANOMALY,
    HIST_SS,
    HIST_STD_R,
)
from ..models import FormulaContext
from ..silence import record as _silence_rec
from .f02_cdif import f02_cdif
from .f05_irkg import f05_irkg
from .f06_ssbd import f06_ssbd
from .f20_drhe import f20_drhe
from .f27_vcdp import f27_vcdp
from .f31_clre import f31_clre
from .f32_dbi import f32_dbi
from .f33_mpd import f33_mpd
from .f34_cwa import f34_cwa
from .f37_rpg import f37_rpg
from .f42_mdc import f42_mdc

# Strictly surviving / active formula names only (29 proven-losing formulas purged).
FORMULA_NAMES: dict[int, str] = {
    2: "CDIF", 5: "IRKG", 6: "SSBD", 20: "DRHE",
    21: "CCI", 27: "VCDP", 28: "ARC", 29: "DLP", 30: "PCV", 31: "CLRE",
    32: "DBI", 33: "MPD", 34: "CWA",
    37: "RPG", 42: "MDC",
}

# Step 11A surviving registry: 7 TIER4_WATCHLIST (F02, F05, F06, F27, F31, F37, F42)
# + 3 L2-book-only (F32, F33, F34) + F20 DRHE confidence gauge = 11 total.
FORMULA_FUNCTIONS = {
    2: f02_cdif, 5: f05_irkg, 6: f06_ssbd, 20: f20_drhe,
    27: f27_vcdp, 31: f31_clre,
    32: f32_dbi, 33: f33_mpd, 34: f34_cwa,
    37: f37_rpg, 42: f42_mdc,
}

# Formulas bounded to [-1, +1] (DRHE is the documented exception)
DIRECTIONAL_FORMULAS: list[int] = [f for f in list(FORMULA_FUNCTIONS) if f != 20]

SIGN_REVERSALS: dict[int, int] = {}

# Hurst-regime weight tilt families (surviving formulas only).
MOMENTUM_FIDS = frozenset({37})
REVERSION_FIDS = frozenset({27, 31, 42})
# Everything else (structure/volatility/cost) stays regime-neutral.
FAMILY_TILT_TRENDING = (1.18, 0.78)    # (momentum, reversion) multipliers
FAMILY_TILT_REVERTING = (0.78, 1.18)   # mirrored

# intermediate key -> (ring name, maxlen) : surviving formula rolling baselines only.
_INTERMEDIATE_RINGS: dict[str, tuple[str, int]] = {
    "irecent": ("irecent", HIST_IRECENT_MAX),  # F2  max inversions (200 GRCs)
    "ss": ("ss", HIST_SS),                     # F6  SS baseline/sigma (100 GRCs)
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
        if math.isnan(val) or val in (float("inf"), float("-inf")):   # NaN/inf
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
            if val is not None and not math.isnan(val):
                hist.ring(hist.tf_key(ctx.symbol, ctx.tf, ring_name), maxlen).append(val)
        # Legacy rpic ring baseline (falls back to surviving F05 IRKG after F01 deletion)
        hist.ring(hist.tf_key(ctx.symbol, ctx.tf, "rpic"), HIST_GAMMA_MAX).append(out.get(5, 0.0))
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
        except Exception as _sexc:
            _silence_rec("__init__:208", _sexc)
    return out
