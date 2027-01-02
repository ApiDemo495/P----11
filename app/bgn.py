"""Bgn (Brain-Grid-Network) Synchronization System.

The master interconnection layer.  Every signal in the application — formula
outputs, brain outputs, emotion aggregates, physics signals, news impacts —
passes through the same 4x4 synchronization matrix before reaching the CCI
aggregation, preventing cross-timeframe contamination while enabling beneficial
cross-timeframe confirmation.
"""
from __future__ import annotations

import math

from ._helpers_pearson import pearson_or_default
from .config import (
    BGN_BETA,
    BGN_MIN_COHERENCE_POINTS,
    BGN_RPIC_HISTORY,
    TF_ORDER,
    TIMEFRAMES,
)
from .history import HistoryStore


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
        min_pts = max(10, int(BGN_MIN_COHERENCE_POINTS))
        rolling_ok = len(ri) >= min_pts and len(rj) >= min_pts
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
        self.unmeasured += 1
        return 0.5

    def matrix(self, symbol: str) -> dict[str, dict[str, float]]:
        """5x5 coupling s_ij = base_coupling_ij * coherence_ij (diagonal = 1.0)."""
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
        """F_adjusted(TF_i) = sum_j s_ij * F_raw(TF_j) / sum_j s_ij."""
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
        # Consensus-weighted lateral inhibition: ONLY amplify when a genuine
        # majority (>= 60% of non-zero timeframes by count AND net signed mass)
        # agree — a single noisy outlier spike can never override 4 agreeing TFs.
        raws = {t: raw[t] for t in TF_ORDER if t in raw and abs(raw[t]) > 1e-12}
        if len(raws) >= 2:
            pos_n = sum(1 for v in raws.values() if v > 0)
            neg_n = len(raws) - pos_n
            net_sum = sum(raws.values())
            pos_share = pos_n / len(raws)
            neg_share = neg_n / len(raws)
            if pos_share >= 0.60 and net_sum > 0 and neg_n > 0:
                _ws = 1.0
            elif neg_share >= 0.60 and net_sum < 0 and pos_n > 0:
                _ws = -1.0
            else:
                _ws = 0.0
            if _ws != 0.0:
                for t in TF_ORDER:
                    if t not in out or t not in raws:
                        continue
                    _scaled = out[t] * (1.12 if raws[t] * _ws > 0 else 0.75)
                    out[t] = max(-1.0, min(1.0, _scaled))
        return out
