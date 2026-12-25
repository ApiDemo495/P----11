"""Individual formula module: F26_IFDS."""
from __future__ import annotations
import cmath
import math
import numpy as np
from ._helpers import ema, linear_slope, mean, median, pct_returns, safe_tanh, sign, std_pop
from ..config import HIST_R_ANOMALY
EPS = 1e-12

def f26_ifds(ctx) -> float:
    W_eff = ctx.W_eff
    if W_eff < 12:
        return 0.0
    P = ctx.P[-(W_eff + 1):]
    r = pct_returns(P)
    W = len(r)
    if W < 8:
        return 0.0

    half = W // 2
    if half < 2:
        return 0.0
    # DFT power for k = 1..floor(W/2)
    #
    # PERFORMANCE (2026-11-27). This was a double loop — k x n — with a
    # cmath.exp inside, i.e. O(W^2) transcendental calls. At the old
    # 22-minute lane W was ~22 and it was free. At the 24-hour 2:1 lane W is
    # 1440, so the inner product alone was ~1M cmath.exp calls and 2.9 s for
    # one formula on one cell. np.fft.rfft computes exactly the same
    # quantities, because
    #     F[k] = sum_n r[n] * exp(-2*pi*i*k*n/W)
    # is the definition the loop was evaluating. The only other change is
    # that k is now the 0-based FFT index, so k == fft_index for k >= 1 and
    # the DC term (index 0) is dropped exactly as `range(1, half+1)` did.
    spec = np.fft.rfft(np.asarray(r, dtype=np.float64))
    powers: dict[int, float] = {}
    re_im: dict[int, complex] = {}
    for k in range(1, half + 1):
        acc = complex(spec[k])
        powers[k] = (abs(acc) ** 2) / W
        re_im[k] = acc

    low_k = list(range(1, max(1, W // 6) + 1))
    high_k = list(range(W // 3, half + 1))
    e_low = mean([powers[k] for k in low_k]) if low_k else 0.0
    e_high = mean([powers[k] for k in high_k]) if high_k else 0.0

    k_dom = max(range(1, half + 1), key=lambda k: powers[k])
    # evaluate the dominant component at the most recent time point
    phase = re_im[k_dom] * cmath.exp(2j * math.pi * k_dom * (W - 1) / W)
    sign_a = 1.0 if phase.real > 0 else (-1.0 if phase.real < 0 else 0.0)

    return safe_tanh((e_low - e_high) / (e_low + e_high + EPS) * sign_a)

