"""Bgn (Brain-Grid-Network) Synchronization System.

The master interconnection layer.  Every signal in the application — formula
outputs, brain outputs, emotion aggregates, physics signals, news impacts —
passes through the same 4x4 synchronization matrix before reaching the CCI
aggregation, preventing cross-timeframe contamination while enabling beneficial
cross-timeframe confirmation.
"""
from __future__ import annotations

import math

from .config import BGN_BETA, BGN_MIN_COHERENCE_POINTS, BGN_RPIC_HISTORY, TF_ORDER, TIMEFRAMES
from .history import HistoryStore
from ._helpers_pearson import pearson_or_default


def base_coupling(tau_i: int, tau_j: int, beta: float = BGN_BETA) -> float:
    """s_ij = exp(-|ln(tau_i/tau_j)|^2 / (2 * beta^2)); diagonal is always 1.0."""
    if tau_i == tau_j:
        return 1.0
    lr = math.log(tau_i / tau_j)
    return math.exp(-(lr * lr) / (2.0 * beta * beta))


# Precomputed base couplings — must match the specification:
#   s12=0.846  s13=0.334  s14=0.131  s23=0.664  s24=0.354  s34=0.867
BASE_COUPLING: dict[tuple[str, str], float] = {}
for _i, _ti in enumerate(TF_ORDER):
    for _j, _tj in enumerate(TF_ORDER):
        BASE_COUPLING[(_ti, _tj)] = base_coupling(
            TIMEFRAMES[_ti]["minutes"], TIMEFRAMES[_tj]["minutes"]
        )


class BgnSynchronizer:
    """Computes and applies the synchronization matrix per asset at every GRC."""

    def __init__(self, hist: HistoryStore):
        self.hist = hist
        self.last_matrix: dict[str, dict[str, float]] = {}
        # Section 10 deep-cycle anchor (full 247-minute RPIC history)
        self._deep_anchor: dict[str, dict[str, float]] = {}
        self._anchor_ts: float = 0.0
        #: number of (tf_i, tf_j) pairs evaluated with NO evidence at all.
        #: Non-zero means the matrix is bootstrapping and the UI should say
        #: "coherence unmeasured" rather than present it as a measurement.
        self.unmeasured: int = 0

    def status(self) -> dict:
        """How much of the coupling matrix is actually measured."""
        total = len(TF_ORDER) * (len(TF_ORDER) - 1)
        return {"unmeasured_pairs": int(self.unmeasured),
                "total_offdiagonal": total,
                "measured": bool(self.unmeasured == 0),
                "note": ("coherence unmeasured — matrix is neutral"
                         if self.unmeasured else
                         "coherence measured from RPIC history")}

    def force_anchor(self, anchor: dict[str, dict[str, float]]) -> None:
        """Installed by the deep learning cycle; live coherence blends with it."""
        if anchor:
            self._deep_anchor = anchor
            import time as _time
            self._anchor_ts = _time.time()

    # -- coherence ----------------------------------------------------------
    def _coherence(self, symbol: str, tf_i: str, tf_j: str) -> float:
        """|Pearson correlation| between RPIC outputs of two timeframes over
        the last 50 GRC cycles, blended 50/50 with the deep-cycle anchor
        (247-minute history) while the anchor is fresh.  Bootstrap: 1.0."""
        if tf_i == tf_j:
            return 1.0
        ki = self.hist.tf_key(symbol, tf_i, "rpic")
        kj = self.hist.tf_key(symbol, tf_j, "rpic")
        ri = self.hist.ring(ki, BGN_RPIC_HISTORY).values()[-BGN_RPIC_HISTORY:]
        rj = self.hist.ring(kj, BGN_RPIC_HISTORY).values()[-BGN_RPIC_HISTORY:]
        rolling_ok = (len(ri) >= BGN_MIN_COHERENCE_POINTS
                      and len(rj) >= BGN_MIN_COHERENCE_POINTS)
        import time as _time
        anchor_ok = (self._deep_anchor and
                     _time.time() - self._anchor_ts < 247 * 60 and
                     tf_i in self._deep_anchor and
                     tf_j in self._deep_anchor.get(tf_i, {}))
        if rolling_ok and anchor_ok:
            return 0.5 * pearson_or_default(ri, rj) + 0.5 * self._deep_anchor[tf_i][tf_j]
        if rolling_ok:
            return pearson_or_default(ri, rj)
        if anchor_ok:
            return self._deep_anchor[tf_i][tf_j]
        # NO EVIDENCE YET — do not claim perfect coherence.
        #
        # Bug fixed 2026-11-26: this used to `return 1.0`, so on a cold start
        # (the `n=0` rows users see in the MEASURED WIN-RATE panel) the
        # matrix asserted that every timeframe agreed with every other one.
        # That is the strongest possible cross-timeframe statement made with
        # zero observations: it silences the disagreement penalty exactly
        # when the app knows least, and it silently inflates the fused CCI.
        #
        # The honest bootstrap is the BASE coupling with no coherence bonus
        # and no penalty — i.e. coherence = 0.0, so s_ij = base_ij * 0.0 is
        # too harsh; instead return the neutral 0.5 so the matrix neither
        # rewards nor punishes unmeasured agreement, and flag it so callers
        # can label the state as unmeasured rather than measured.
        self.unmeasured += 1
        return 0.5

    def matrix(self, symbol: str) -> dict[str, dict[str, float]]:
        """Final coupling s_ij = base_coupling_ij * coherence_ij (diagonal = 1.0)."""
        self.unmeasured = 0
        m: dict[str, dict[str, float]] = {}
        for tf_i in TF_ORDER:
            row: dict[str, float] = {}
            for tf_j in TF_ORDER:
                if tf_i == tf_j:
                    row[tf_j] = 1.0
                else:
                    row[tf_j] = BASE_COUPLING[(tf_i, tf_j)] * self._coherence(
                        symbol, tf_i, tf_j
                    )
            m[tf_i] = row
        self.last_matrix[symbol] = m
        return m

    # -- application --------------------------------------------------------
    @staticmethod
    def adjust(matrix: dict[str, dict[str, float]], raw: dict[str, float]) -> dict[str, float]:
        """F_adjusted(TF_i) = sum_j s_ij * F_raw(TF_j) / sum_j s_ij.

        `raw` maps tf_key -> raw formula output.  Returns the same shape.
        """
        out: dict[str, float] = {}
        for tf_i in TF_ORDER:
            row = matrix[tf_i]
            num = 0.0
            den = 0.0
            for tf_j in TF_ORDER:
                s = row.get(tf_j, 0.0)
                if tf_j not in raw:
                    continue
                num += s * raw[tf_j]
                den += s
            out[tf_i] = (num / den) if den > 1e-12 else raw.get(tf_i, 0.0)
        # ── STAGE-2.6 WINNER-TAKE-ALL LATERAL INHIBITION (subsystem-6)
        # Competing cross-timeframe pathways must resolve to a WINNING
        # ACTION BOUNDARY instead of averaging into mush: when the RAW
        # pathways disagree in sign, the dominant raw side's rows are
        # amplified (×1.18) and the losing side's rows laterally
        # inhibited (×0.65), so the boundary between win and loss
        # sharpens. Full agreement (or no raw evidence) leaves the
        # average untouched — there is nothing to inhibit. The check is
        # on RAW signs: averaging first would already have erased the
        # very disagreement that needs resolving.
        raws = {t: raw[t] for t in TF_ORDER if t in raw}
        if raws:
            _wk = max(raws, key=lambda t: abs(raws[t]))
            _ws = 1.0 if raws[_wk] > 0 else -1.0
            if any(v * _ws < 0 for v in raws.values()):
                for t in TF_ORDER:
                    if t not in out:
                        continue
                    _rv = raws.get(t, 0.0)
                    if _rv == 0.0:
                        continue            # neutral row: nothing to inhibit
                    _scaled = out[t] * (1.18 if _rv * _ws > 0 else 0.65)
                    out[t] = max(-1.0, min(1.0, _scaled))
        return out
