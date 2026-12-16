"""p11_fast_core — accelerated kernels for the P-11 engine (Part 2).

Backend ladder (first that loads wins):

1. ``pyo3``    — the ``p11_fast_core._native`` extension built by
   maturin from ``rust_core/`` (normal environments).
2. ``ctypes``  — the C-ABI cdylib ``p11_fast_core/_native.so`` built
   straight from ``rust_core/src/lib.rs`` by
   ``scripts/build_rust_core.sh`` (environments without crates.io).
3. ``numpy``   — pure-NumPy fallback with the same math, so every
   caller works even when no compiler exists.

All public functions take/return NumPy arrays regardless of backend
and keep max_abs_diff < 1e-6 against the existing Python reference
implementations (tests/test_fast_core_parity.py).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import _numpy_backend

__all__ = [
    "BACKEND",
    "EMOTION_PROTOTYPE_ORDER",
    "compute_physics_batch",
    "consensus_kde_mode",
    "consensus_trimmed_mean",
    "consensus_weighted_median",
    "emotion_scores",
    "emotion_vad_stats",
    "kramers_escape",
    "kyle_lambda",
    "langevin_energy",
    "nn_forward_batch",
    "nn_online_step",
    "numpy_backend",
    "ou_fpt_probs",
    "pa_atr",
    "pa_candle_stats",
    "pa_engulfing",
    "pa_fvg_scan",
    "pa_nr_flags",
    "pa_pivots",
    "physics_votes",
    "propagate_connectome",
    "simulate_barriers_batch",
]

_PKG = Path(__file__).resolve().parent
#: "pyo3" | "ctypes" | "numpy"
BACKEND: str = "numpy"
_LIB: ctypes.CDLL | None = None


class _NNParams(ctypes.Structure):
    _fields_ = [
        ("wq", ctypes.c_void_p), ("wk", ctypes.c_void_p),
        ("wv", ctypes.c_void_p), ("wo", ctypes.c_void_p),
        ("ln1_g", ctypes.c_void_p), ("ln1_b", ctypes.c_void_p),
        ("w1", ctypes.c_void_p), ("wg", ctypes.c_void_p),
        ("w2", ctypes.c_void_p), ("ln2_g", ctypes.c_void_p),
        ("ln2_b", ctypes.c_void_p), ("w3", ctypes.c_void_p),
        ("wg3", ctypes.c_void_p), ("w4", ctypes.c_void_p),
        ("ln3_g", ctypes.c_void_p), ("ln3_b", ctypes.c_void_p),
        ("w_gate", ctypes.c_void_p), ("b_gate", ctypes.c_void_p),
        ("we0", ctypes.c_void_p), ("we1", ctypes.c_void_p),
        ("we2", ctypes.c_void_p),
        ("wge0", ctypes.c_void_p), ("wge1", ctypes.c_void_p),
        ("wge2", ctypes.c_void_p),
        ("woe0", ctypes.c_void_p), ("woe1", ctypes.c_void_p),
        ("woe2", ctypes.c_void_p),
        ("ln4_g", ctypes.c_void_p), ("ln4_b", ctypes.c_void_p),
        ("w_dir", ctypes.c_void_p), ("b_dir", ctypes.c_void_p),
        ("w_rung", ctypes.c_void_p), ("b_rung", ctypes.c_void_p),
        ("w_hor", ctypes.c_void_p), ("b_hor", ctypes.c_void_p),
    ]


# P11NNParams field order (must match rust_core/src/lib.rs)
_NN_ORDER = (
    "Wq", "Wk", "Wv", "Wo", "ln1_g", "ln1_b",
    "W1", "Wg", "W2", "ln2_g", "ln2_b",
    "W3", "wg3", "W4", "ln3_g", "ln3_b",
    "W_gate", "b_gate",
    "W_E0", "W_E1", "W_E2",
    "W_G0", "W_G1", "W_G2",
    "W_O0", "W_O1", "W_O2",
    "ln4_g", "ln4_b",
    "W_dir", "b_dir", "W_rung", "b_rung", "W_hor", "b_hor",
)
# actual EdgeNet key spellings (Wg3 lowercase-g in edge_model)
_NN_KEYS = (
    "Wq", "Wk", "Wv", "Wo", "ln1_g", "ln1_b",
    "W1", "Wg", "W2", "ln2_g", "ln2_b",
    "W3", "Wg3", "W4", "ln3_g", "ln3_b",
    "W_gate", "b_gate",
    "W_E0", "W_E1", "W_E2",
    "W_G0", "W_G1", "W_G2",
    "W_O0", "W_O1", "W_O2",
    "ln4_g", "ln4_b",
    "W_dir", "b_dir", "W_rung", "b_rung", "W_hor", "b_hor",
)


def _load_ctypes() -> ctypes.CDLL | None:
    so = _PKG / "_native.so"
    if not so.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so))
    except OSError:
        return None
    try:
        lib.p11_simulate_barriers_batch.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.p11_simulate_barriers_batch.restype = None
        lib.p11_reynolds_batch.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p]
        lib.p11_vpin_batch.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p]
        lib.p11_fpt_batch.argtypes = [
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_void_p]
        lib.p11_fracdiff_batch.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
            ctypes.c_void_p]
        lib.p11_propagate_connectome.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_size_t, ctypes.c_double, ctypes.c_void_p]
        lib.p11_nn_forward_batch.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.p11_nn_online_step.argtypes = [
            ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double]
        lib.p11_emotion_vad_stats.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.p11_emotion_vad_stats.restype = ctypes.c_int32
        lib.p11_emotion_ekman.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p]
        lib.p11_emotion_ekman.restype = ctypes.c_int32
        # Part-6 deep kernels (formulas/physics/consensus)
        lib.p11_ou_fpt_probs.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
            ctypes.c_double, ctypes.c_int32, ctypes.c_void_p]
        lib.p11_ou_fpt_probs.restype = ctypes.c_int32
        lib.p11_langevin_energy.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p]
        lib.p11_langevin_energy.restype = ctypes.c_int32
        lib.p11_kramers_escape.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
            ctypes.c_void_p]
        lib.p11_kramers_escape.restype = ctypes.c_int32
        lib.p11_kyle_lambda.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_void_p]
        lib.p11_kyle_lambda.restype = ctypes.c_int32
        lib.p11_physics_votes.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        lib.p11_physics_votes.restype = ctypes.c_int32
        lib.p11_consensus_trimmed_mean.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p]
        lib.p11_consensus_trimmed_mean.restype = ctypes.c_int32
        lib.p11_consensus_weighted_median.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p]
        lib.p11_consensus_weighted_median.restype = ctypes.c_int32
        lib.p11_consensus_kde_mode.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        lib.p11_consensus_kde_mode.restype = ctypes.c_int32
        lib.p11_formulas_batch.argtypes = [ctypes.c_void_p]
        lib.p11_formulas_batch.restype = ctypes.c_int32
        for name in (
            "p11_simulate_barriers_batch", "p11_reynolds_batch",
            "p11_vpin_batch", "p11_fpt_batch", "p11_fracdiff_batch",
            "p11_propagate_connectome", "p11_nn_forward_batch",
            "p11_nn_online_step", "p11_emotion_vad_stats",
            "p11_emotion_ekman",
            "p11_ou_fpt_probs", "p11_langevin_energy",
            "p11_kramers_escape", "p11_kyle_lambda",
            "p11_physics_votes",
            "p11_consensus_trimmed_mean", "p11_consensus_weighted_median",
            "p11_consensus_kde_mode", "p11_formulas_batch",
        ):
            getattr(lib, name)
    except AttributeError:
        return None
    return lib


def _load_pyo3() -> Any | None:
    if str(_PKG) not in os.sys.path:
        os.sys.path.insert(0, str(_PKG.parent))
    try:
        from . import _native  # type: ignore[attr-defined]
        return _native
    except (ImportError, OSError):
        return None


def _detect() -> None:
    global BACKEND, _LIB
    mod = _load_pyo3()
    if mod is not None:
        BACKEND = "pyo3"
        _PYO3 = mod
        globals()["_PYO3"] = mod
        return
    lib = _load_ctypes()
    if lib is not None:
        BACKEND = "ctypes"
        _LIB = lib
        return
    BACKEND = "numpy"


_PYO3: Any = None
_detect()


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


# ═══════════════════ public API ═══════════════════

def simulate_barriers_batch(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    entry: np.ndarray,
    sl_dist: np.ndarray,
    r_ratio: np.ndarray,
    side: np.ndarray,
    *,
    ratchet_frac: np.ndarray | float = 0.60,
    rt_bps: np.ndarray | float = 12.0,
    use_ratchet: np.ndarray | bool = False,
) -> dict[str, np.ndarray]:
    """First-touch TP/SL (+ optional 60% BE ratchet) over N trades × T bars."""
    if BACKEND == "numpy":
        return _numpy_backend.simulate_barriers_batch(
            highs, lows, closes, entry, sl_dist, r_ratio, side,
            ratchet_frac=ratchet_frac, rt_bps=rt_bps,
            use_ratchet=use_ratchet)
    h = np.ascontiguousarray(highs, dtype=np.float64)
    lo = np.ascontiguousarray(lows, dtype=np.float64)
    c = np.ascontiguousarray(closes, dtype=np.float64)
    e = np.ascontiguousarray(entry, dtype=np.float64)
    sd = np.ascontiguousarray(sl_dist, dtype=np.float64)
    rr = np.ascontiguousarray(r_ratio, dtype=np.float64)
    sn = np.ascontiguousarray(side, dtype=np.int32)
    n = e.shape[0]
    t = h.shape[1] if h.ndim == 2 else 0
    rf = np.ascontiguousarray(
        np.full(n, ratchet_frac, dtype=np.float64)
        if np.isscalar(ratchet_frac) else ratchet_frac, dtype=np.float64)
    rt = np.ascontiguousarray(
        np.full(n, rt_bps, dtype=np.float64)
        if np.isscalar(rt_bps) else rt_bps, dtype=np.float64)
    ur = np.ascontiguousarray(
        np.full(n, 1 if use_ratchet else 0, dtype=np.uint8)
        if np.isscalar(use_ratchet) or isinstance(use_ratchet, bool)
        else np.asarray(use_ratchet, dtype=np.uint8), dtype=np.uint8)
    res = np.zeros(n, dtype=np.int32)
    ei = np.zeros(n, dtype=np.int32)
    ep = np.zeros(n, dtype=np.float64)
    bps = np.zeros(n, dtype=np.float64)
    if BACKEND == "pyo3":
        (res, ei, ep, bps) = _PYO3.simulate_barriers_batch(
            h.tolist(), lo.tolist(), c.tolist(), e.tolist(), sd.tolist(),
            rr.tolist(), sn.tolist(), rf.tolist(), rt.tolist(),
            [bool(x) for x in ur])
        res = np.asarray(res, dtype=np.int32)
        ei = np.asarray(ei, dtype=np.int32)
        ep = np.asarray(ep, dtype=np.float64)
        bps = np.asarray(bps, dtype=np.float64)
        return {"res": res, "exit_i": ei, "exit_px": ep, "bps": bps}
    _LIB.p11_simulate_barriers_batch(
        n, t, _ptr(h), _ptr(lo), _ptr(c), _ptr(e), _ptr(sd), _ptr(rr),
        _ptr(sn), _ptr(rf), _ptr(rt), _ptr(ur),
        _ptr(res), _ptr(ei), _ptr(ep), _ptr(bps))
    return {"res": res, "exit_i": ei, "exit_px": ep, "bps": bps}


def compute_physics_batch(
    closes: np.ndarray,
    volumes: np.ndarray | None = None,
    prices: np.ndarray | None = None,
    *,
    d: float = 0.4,
    z: float = 1.2816,
    tf_minutes: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reynolds + VPIN + FPT minutes + frac-diff series (one batch)."""
    if BACKEND == "numpy":
        return _numpy_backend.compute_physics_batch(
            closes, volumes, prices, d=d, z=z,
            tf_minutes=tf_minutes, sigma=sigma)
    c = np.ascontiguousarray(closes, dtype=np.float64)
    n, t = c.shape
    v = (np.ascontiguousarray(volumes, dtype=np.float64)
         if volumes is not None else np.ones_like(c))
    p = (np.ascontiguousarray(prices, dtype=np.float64)
         if prices is not None else c)
    tf = (np.ascontiguousarray(
        np.full(n, 1.0) if tf_minutes is None else tf_minutes,
        dtype=np.float64))
    sg = (np.ascontiguousarray(
        np.zeros(n) if sigma is None else sigma, dtype=np.float64))
    rey = np.zeros(n, dtype=np.float64)
    vpin = np.zeros(n, dtype=np.float64)
    fpt = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int32)
    fd = np.zeros(n * t, dtype=np.float64)
    if BACKEND == "pyo3":
        (rey, vpin, fpt, cnt, fd) = _PYO3.compute_physics_batch(
            c.tolist(), v.tolist(), p.tolist(), sg.tolist(),
            float(d), float(z), tf.tolist())
        rey = np.asarray(rey, dtype=np.float64)
        vpin = np.asarray(vpin, dtype=np.float64)
        fpt = np.asarray(fpt, dtype=np.float64)
        cnt = np.asarray(cnt, dtype=np.int32)
        fd = np.asarray(fd, dtype=np.float64)
    else:
        _LIB.p11_reynolds_batch(n, t, _ptr(c), _ptr(rey))
        _LIB.p11_vpin_batch(n, t, _ptr(c), _ptr(v), _ptr(vpin))
        _LIB.p11_fpt_batch(n, _ptr(sg), _ptr(tf), float(z), _ptr(fpt))
        _LIB.p11_fracdiff_batch(n, t, _ptr(p), float(d), 1e-4,
                                _ptr(cnt), _ptr(fd))
    fd_rows = [fd[i * t:i * t + int(cnt[i])] for i in range(n)]
    return {"reynolds": rey, "vpin": vpin, "fpt": fpt,
            "fracdiff_counts": cnt, "fracdiff": fd_rows}


def propagate_connectome(
    indptr: np.ndarray,
    indices: np.ndarray,
    vals: np.ndarray,
    h: np.ndarray,
    *,
    hops: int = 3,
    kc_local: np.ndarray | None = None,
    sparsity: float = 0.05,
) -> np.ndarray:
    """CSR sparse matvec + ReLU + APL winner-take-all, `hops` rounds."""
    if BACKEND == "numpy":
        return _numpy_backend.propagate_connectome(
            indptr, indices, vals, h, hops=hops,
            kc_local=kc_local, sparsity=sparsity)
    ip = np.ascontiguousarray(indptr, dtype=np.int64)
    ix = np.ascontiguousarray(indices, dtype=np.int64)
    vv = np.ascontiguousarray(vals, dtype=np.float32)
    hv = np.ascontiguousarray(h, dtype=np.float32)
    kc = (np.ascontiguousarray(kc_local, dtype=np.int64)
          if kc_local is not None else np.zeros(0, dtype=np.int64))
    out = np.zeros_like(hv)
    if BACKEND == "pyo3":
        out = np.asarray(_PYO3.propagate_connectome(
            ip.tolist(), ix.tolist(), vv.tolist(), hv.tolist(),
            int(hops), kc.tolist(), float(sparsity)), dtype=np.float32)
        return out
    _LIB.p11_propagate_connectome(
        hv.shape[0], vv.shape[0], _ptr(ip), _ptr(ix), _ptr(vv),
        _ptr(hv), int(hops), _ptr(kc), kc.shape[0], float(sparsity),
        _ptr(out))
    return out


def nn_forward_batch(
    seqs: np.ndarray,
    params: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Batched EdgeNet forward (train=False) — dir/rung/gate/hor/attr/att."""
    if BACKEND == "numpy":
        return _numpy_backend.nn_forward_batch(seqs, params)
    x = np.ascontiguousarray(seqs, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    n, t, _f = x.shape
    carr = [np.ascontiguousarray(params[k], dtype=np.float32)
            for k in _NN_KEYS]
    dir_o = np.zeros((n, 8), dtype=np.float32)
    rung_o = np.zeros((n, 4), dtype=np.float32)
    gate_o = np.zeros((n, 3), dtype=np.float32)
    hor_o = np.zeros(n, dtype=np.float32)
    attr_o = np.zeros((n, _f), dtype=np.float32)
    att_o = np.zeros((n, t), dtype=np.float32)
    if BACKEND == "pyo3":
        raise NotImplementedError(
            "pyo3 nn_forward_batch wrapper: use ctypes/numpy backend")
    prm = _NNParams(*[a.ctypes.data for a in carr])
    _LIB.p11_nn_forward_batch(
        n, t, _ptr(x), ctypes.byref(prm),
        _ptr(dir_o), _ptr(rung_o), _ptr(gate_o), _ptr(hor_o),
        _ptr(attr_o), _ptr(att_o))
    return {"dir": dir_o.reshape(n, 2, 4), "rung": rung_o, "gate": gate_o,
            "hor": hor_o, "attr": attr_o, "att": att_o}


def nn_online_step(
    offsets: np.ndarray,
    theta: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    g_raw: np.ndarray,
    fisher: np.ndarray,
    anchor: np.ndarray,
    *,
    n_batch: int,
    step: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    ewc_l: float = 1.0,
    wd: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One EWC + globally-clipped AdamW update (LiveOnlineNet math)."""
    if BACKEND == "numpy":
        return _numpy_backend.nn_online_step(
            offsets, theta, m, v, g_raw, fisher, anchor,
            n_batch=n_batch, step=step, lr=lr, beta1=beta1,
            beta2=beta2, ewc_l=ewc_l, wd=wd)
    off = np.ascontiguousarray(offsets, dtype=np.int64)
    th = np.ascontiguousarray(theta, dtype=np.float64).copy()
    mm = np.ascontiguousarray(m, dtype=np.float64).copy()
    vv = np.ascontiguousarray(v, dtype=np.float64).copy()
    gg = np.ascontiguousarray(g_raw, dtype=np.float64)
    fi = np.ascontiguousarray(fisher, dtype=np.float64)
    an = np.ascontiguousarray(anchor, dtype=np.float64)
    if BACKEND == "pyo3":
        th, mm, vv = _PYO3.nn_online_step(
            off.tolist(), th.tolist(), mm.tolist(), vv.tolist(),
            gg.tolist(), fi.tolist(), an.tolist(),
            int(n_batch), int(step), float(lr), float(beta1),
            float(beta2), float(ewc_l), float(wd))
        return (np.asarray(th, dtype=np.float64),
                np.asarray(mm, dtype=np.float64),
                np.asarray(vv, dtype=np.float64))
    _LIB.p11_nn_online_step(
        off.shape[0] - 1, _ptr(off), _ptr(th), _ptr(mm), _ptr(vv),
        _ptr(gg), _ptr(fi), _ptr(an), int(n_batch), int(step),
        float(lr), float(beta1), float(beta2), float(ewc_l), float(wd))
    return th, mm, vv


# ═══════════════════ emotion kernels (2026-12) ═══════════════════

#: centroid order of every returned intensity/distance vector — MUST
#: match app.emotion.PROTOTYPES insertion order
EMOTION_PROTOTYPE_ORDER = (
    "enjoyment", "greed", "fear", "anger",
    "disgust", "surprise", "sadness", "neutral",
)


def emotion_vad_stats(hist) -> list | None:
    """(mean[3], std[3], R⁻¹ 3×3) of the rolling VAD window.

    Returns None when the window is thinner than VAD_MIN_N (8). Flat
    ``hist`` of n×3 (valence, arousal, dominance) samples.
    """
    if BACKEND == "numpy":
        return _numpy_backend.emotion_vad_stats(hist)
    flat = np.ascontiguousarray(
        np.asarray(hist, dtype=np.float64).reshape(-1))
    if flat.size % 3:
        raise ValueError("hist length must be a multiple of 3")
    if BACKEND == "pyo3":
        m, s, r = _PYO3.emotion_vad_stats(flat.tolist())
        if not m:
            return None
        return list(m), list(s), [
            [r[i * 3 + j] for j in range(3)] for i in range(3)]
    mean = np.zeros(3, dtype=np.float64)
    std = np.zeros(3, dtype=np.float64)
    rinv = np.zeros(9, dtype=np.float64)
    rc = _LIB.p11_emotion_vad_stats(
        _ptr(flat), flat.size // 3, _ptr(mean), _ptr(std), _ptr(rinv))
    if rc != 0:
        return None
    return (mean.tolist(), std.tolist(),
            [[rinv[i * 3 + j] for j in range(3)] for i in range(3)])


def emotion_scores(valence: float, arousal: float, dominance: float, *,
                   fg: float | None = None,
                   stats: list | None = None) -> tuple[list, list]:
    """(intensity[8], distance[8]) in EMOTION_PROTOTYPE_ORDER order.

    ``stats`` is the ``(mean[3], std[3], R⁻¹ 3×3)`` triple from
    :func:`emotion_vad_stats` (rolling z-score path) or None for the
    linear [0,1]→[-1,1] mapping. ``fg`` enables the Fear & Greed
    comparison-point coupling (>58 → Greed, <42 → Fear).
    """
    if BACKEND == "numpy":
        return _numpy_backend.emotion_scores(
            valence, arousal, dominance, fg=fg, stats=stats)
    flat_stats: list | None = None
    if stats is not None:
        mean, std, rinv = stats
        flat_stats = ([float(x) for x in mean] + [float(x) for x in std]
                      + [float(rinv[i][j]) for i in range(3)
                         for j in range(3)])
    if BACKEND == "pyo3":
        inten, dist = _PYO3.emotion_ekman(
            float(valence), float(arousal), float(dominance),
            float(fg) if fg is not None else 0.0, fg is not None,
            flat_stats)
        return [float(x) for x in inten], [float(x) for x in dist]
    inten = np.zeros(8, dtype=np.float64)
    dist = np.zeros(8, dtype=np.float64)
    rc = _LIB.p11_emotion_ekman(
        float(valence), float(arousal), float(dominance),
        float(fg) if fg is not None else 0.0, 1 if fg is not None else 0,
        None if flat_stats is None else
        np.ascontiguousarray(flat_stats, dtype=np.float64).ctypes.data,
        _ptr(inten), _ptr(dist))
    if rc != 0:
        raise RuntimeError(f"p11_emotion_ekman failed rc={rc}")
    return inten.tolist(), dist.tolist()


# ═══════════ Part-6 deep kernels: physics + consensus ═══════════

def ou_fpt_probs(prices, sl_dist: float, horizon: float,
                 scheme: int = 0) -> np.ndarray:
    """OU first-passage P(TP before SL) at 1:1 / 1.5:1 / 2:1.

    scheme 0 = spectral eigen-expansion, 1 = Crank-Nicolson.  Pure-Python
    fallback returns zeros (solver lives only in the native core).
    """
    p = np.ascontiguousarray(prices, dtype=np.float64).reshape(-1)
    out = np.zeros(3, dtype=np.float64)
    if BACKEND == "numpy" or _LIB is None:
        return out
    rc = _LIB.p11_ou_fpt_probs(
        _ptr(p), p.size, float(sl_dist), float(horizon),
        int(scheme), _ptr(out))
    if rc != 0:
        return np.zeros(3, dtype=np.float64)
    return out


def langevin_energy(prices, horizon: int = 24) -> float:
    """Signed Langevin drift/diffusion energy ratio in (-1, 1)."""
    p = np.ascontiguousarray(prices, dtype=np.float64).reshape(-1)
    out = np.zeros(1, dtype=np.float64)
    if BACKEND == "numpy" or _LIB is None:
        return 0.0
    rc = _LIB.p11_langevin_energy(_ptr(p), p.size, int(horizon), _ptr(out))
    return float(out[0]) if rc == 0 else 0.0


def kramers_escape(prices, barrier: float) -> float:
    """log10 Kramers escape rate for the fitted OU potential."""
    p = np.ascontiguousarray(prices, dtype=np.float64).reshape(-1)
    out = np.zeros(1, dtype=np.float64)
    if BACKEND == "numpy" or _LIB is None:
        return -300.0
    rc = _LIB.p11_kramers_escape(_ptr(p), p.size, float(barrier), _ptr(out))
    return float(out[0]) if rc == 0 else -300.0


def kyle_lambda(returns, taker_buy, volume) -> float:
    """Causal OLS Kyle λ on the standardised signed flow (0 without split)."""
    r = np.ascontiguousarray(returns, dtype=np.float64).reshape(-1)
    tb = np.ascontiguousarray(taker_buy, dtype=np.float64).reshape(-1)
    v = np.ascontiguousarray(volume, dtype=np.float64).reshape(-1)
    out = np.zeros(1, dtype=np.float64)
    if BACKEND == "numpy" or _LIB is None:
        return 0.0
    n = min(r.size, tb.size, v.size)
    if n < 5:
        return 0.0
    rc = _LIB.p11_kyle_lambda(_ptr(r[:n]), _ptr(tb[:n]), _ptr(v[:n]),
                              n, _ptr(out))
    return float(out[0]) if rc == 0 else 0.0


def physics_votes(closes, volumes=None, w: int = 120) -> np.ndarray:
    """The 8 physics-block votes (kinematics … diffusion) in registry order."""
    c = np.ascontiguousarray(closes, dtype=np.float64).reshape(-1)
    v = (np.ascontiguousarray(volumes, dtype=np.float64).reshape(-1)
         if volumes is not None else np.zeros(0, dtype=np.float64))
    out = np.zeros(8, dtype=np.float64)
    if BACKEND == "numpy" or _LIB is None:
        return out
    rc = _LIB.p11_physics_votes(
        _ptr(c), c.size, _ptr(v) if v.size else None, v.size,
        int(w), _ptr(out))
    if rc != 0:
        return np.zeros(8, dtype=np.float64)
    return out


class _F64Sl(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("len", ctypes.c_int64)]


class _I64Sl(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("len", ctypes.c_int64)]


class _FormulasIn(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int64),
        ("w", ctypes.c_int64),
        ("z_win", ctypes.c_int64),
        ("p", _F64Sl),
        ("v", _F64Sl),
        ("t", _F64Sl),
        ("o", _F64Sl),
        ("h", _F64Sl),
        ("l", _F64Sl),
        ("off", _I64Sl),
        ("r0v", _F64Sl),
        ("r0b", _I64Sl),
        ("r1v", _F64Sl),
        ("r1b", _I64Sl),
        ("r2v", _F64Sl),
        ("r2b", _I64Sl),
        ("r3v", _F64Sl),
        ("r3b", _I64Sl),
        ("r4v", _F64Sl),
        ("r4b", _I64Sl),
        ("r5v", _F64Sl),
        ("r5b", _I64Sl),
        ("r6v", _F64Sl),
        ("r6b", _I64Sl),
        ("r7v", _F64Sl),
        ("r7b", _I64Sl),
        ("r8v", _F64Sl),
        ("r8b", _I64Sl),
        ("streak_n", _I64Sl),
        ("streak_lam", _F64Sl),
        ("streak_off", _I64Sl),
        ("vol_dur", _F64Sl),
        ("vol_dur_off", _I64Sl),
        ("vol_gap", _F64Sl),
        ("vol_gap_off", _I64Sl),
        ("regime_lab", _I64Sl),
        ("regime_lab_off", _I64Sl),
        ("regime_dur", _F64Sl),
        ("regime_dur_off", _I64Sl),
        ("fund", _F64Sl),
        ("fund_off", _I64Sl),
        ("oth_t", _F64Sl),
        ("oth_px", _F64Sl),
        ("oth_off", _I64Sl),
        ("oth_seg", _I64Sl),
        ("bdbi_v", _F64Sl),
        ("bdbi_b", _I64Sl),
        ("bdev_v", _F64Sl),
        ("bdev_b", _I64Sl),
        ("blam_v", _F64Sl),
        ("blam_b", _I64Sl),
        ("liq", _F64Sl),
        ("brain", _F64Sl),
        ("conf", _F64Sl),
        ("ofti", _F64Sl),
        ("rt_bps", _F64Sl),
        ("prev_emo4", _F64Sl),
        ("news_pol", _F64Sl),
        ("news_count", _I64Sl),
        ("news_ts", _F64Sl),
        ("news_tier", _F64Sl),
        ("herd_corr", _F64Sl),
        ("sizes", _F64Sl),
        ("sizes_off", _I64Sl),
        ("peer_flat", _F64Sl),
        ("peer_off", _I64Sl),
        ("out_raw", ctypes.c_void_p),
        ("out_z", ctypes.c_void_p),
    ]


_F64_FIELDS = ('p', 'v', 't', 'o', 'h', 'l', 'r0v', 'r1v', 'r2v', 'r3v', 'r4v', 'r5v', 'r6v', 'r7v', 'r8v', 'streak_lam', 'vol_dur', 'vol_gap', 'regime_dur', 'fund', 'oth_t', 'oth_px', 'bdbi_v', 'bdev_v', 'blam_v', 'liq', 'brain', 'conf', 'ofti', 'rt_bps', 'prev_emo4', 'news_pol', 'news_ts', 'news_tier', 'herd_corr', 'sizes', 'peer_flat')
_I64_FIELDS = ('off', 'r0b', 'r1b', 'r2b', 'r3b', 'r4b', 'r5b', 'r6b', 'r7b', 'r8b', 'streak_n', 'streak_off', 'vol_dur_off', 'vol_gap_off', 'regime_lab', 'regime_lab_off', 'regime_dur_off', 'fund_off', 'oth_off', 'oth_seg', 'bdbi_b', 'bdev_b', 'blam_b', 'news_count', 'sizes_off', 'peer_off')

def formulas_batch(inputs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Batched F01-F44 via the native core: returns (raw[n,44], z[n,44]).

    `inputs` maps P11FormulasIn field names to arrays; missing fields are
    empty slices (null ptr, len 0 - legal per the Rust contract).  `n`
    defaults to len(p), `z_win` to 64 (min 8 enforced native-side).
    Raw values are exact f64; `z` is the rolling Z-scored signed signal
    (SIGN_REVERSALS applied on F04/F13/F22).
    """
    if BACKEND == "numpy" or _LIB is None:
        raise RuntimeError("formulas_batch needs the native core "
                           "(run scripts/build_rust_core.sh)")
    n = int(inputs.get("n") or len(inputs.get("p") or ()))
    w = int(inputs.get("w") or 0)
    z_win = int(inputs.get("z_win") or 64)
    keep: list[np.ndarray] = []

    def _arr(name: str, dtype: Any) -> np.ndarray | None:
        a = inputs.get(name)
        if a is None:
            return None
        arr = np.ascontiguousarray(a, dtype=dtype)
        keep.append(arr)
        return arr

    inp = _FormulasIn()
    inp.n, inp.w, inp.z_win = n, w, z_win
    for name in _F64_FIELDS:
        arr = _arr(name, np.float64)
        setattr(inp, name,
                _F64Sl(_ptr(arr) if arr is not None else None,
                       arr.size if arr is not None else 0))
    for name in _I64_FIELDS:
        arr = _arr(name, np.int64)
        setattr(inp, name,
                _I64Sl(_ptr(arr) if arr is not None else None,
                       arr.size if arr is not None else 0))
    raw = np.zeros((max(n, 0), 44), dtype=np.float64)
    z = np.zeros((max(n, 0), 44), dtype=np.float64)
    inp.out_raw, inp.out_z = _ptr(raw), _ptr(z)
    rc = int(_LIB.p11_formulas_batch(ctypes.byref(inp)))
    if rc != 0:
        raise RuntimeError(f"p11_formulas_batch rc={rc}")
    return raw, z


def _py_trimmed_mean(vals: np.ndarray, wts: np.ndarray | None) -> float:
    n = vals.size
    if n == 0:
        return 0.0
    k = int(np.ceil(n * 0.10))
    order = np.argsort(np.abs(vals))
    keep = order[k:max(k, n - k)] if n > 2 * k else order
    w = np.ones(n) if wts is None else np.where(wts > 0, wts, 1.0)
    den = w[keep].sum()
    return float(np.clip((vals[keep] * w[keep]).sum() / den, -1.0, 1.0)
                 if den > 0 else 0.0)


def _py_weighted_median(vals: np.ndarray, wts: np.ndarray | None) -> float:
    if vals.size == 0:
        return 0.0
    w = np.ones(vals.size) if wts is None else np.where(wts > 0, wts, 1.0)
    order = np.argsort(vals, kind="stable")
    acc = 0.0
    half = w.sum() * 0.5
    picked = vals[order[-1]]
    for i in order:
        acc += w[i]
        if acc >= half:
            picked = vals[i]
            break
    return float(np.clip(picked, -1.0, 1.0))


def consensus_trimmed_mean(vals, wts=None) -> float:
    """10% two-sided trimmed precision-weighted mean (native core)."""
    v = np.ascontiguousarray(vals, dtype=np.float64).reshape(-1)
    w = (None if wts is None else
         np.ascontiguousarray(wts, dtype=np.float64).reshape(-1))
    if BACKEND == "numpy" or _LIB is None:
        return _py_trimmed_mean(v, w)
    warr = (np.ones(v.size, dtype=np.float64) if w is None else w)
    if warr.size != v.size:
        warr = np.ones(v.size, dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    rc = _LIB.p11_consensus_trimmed_mean(
        _ptr(v), _ptr(warr), v.size, _ptr(out))
    return float(out[0]) if rc == 0 else _py_trimmed_mean(v, w)


def consensus_weighted_median(vals, wts=None) -> float:
    """Weighted median over the votes (native core)."""
    v = np.ascontiguousarray(vals, dtype=np.float64).reshape(-1)
    w = (None if wts is None else
         np.ascontiguousarray(wts, dtype=np.float64).reshape(-1))
    if BACKEND == "numpy" or _LIB is None:
        return _py_weighted_median(v, w)
    warr = (np.ones(v.size, dtype=np.float64) if w is None else w)
    if warr.size != v.size:
        warr = np.ones(v.size, dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    rc = _LIB.p11_consensus_weighted_median(
        _ptr(v), _ptr(warr), v.size, _ptr(out))
    return float(out[0]) if rc == 0 else _py_weighted_median(v, w)


def consensus_kde_mode(vals) -> tuple[float, float]:
    """Non-neutral KDE mode → (mode_value, peak_strength)."""
    v = np.ascontiguousarray(vals, dtype=np.float64).reshape(-1)
    if BACKEND == "numpy" or _LIB is None:
        if v.size == 0:
            return 0.0, 0.0
        # crude grid fallback: strongest non-neutral histogram bin
        grid = np.linspace(-1.0, 1.0, 201)
        h = max(1e-3, 0.9 * np.std(v) * v.size ** -0.2)
        dens = np.array([
            np.exp(-0.5 * ((g - v) / h) ** 2).sum()
            for g in grid])
        mask = np.abs(grid) >= 0.05
        if dens[mask].max() <= 0:
            i = int(np.argmax(dens))
        else:
            i = int(np.argmax(np.where(mask, dens, -np.inf)))
        mean_d = dens.mean()
        return (float(grid[i]),
                float(min(1.0, dens[i] / (mean_d * 3.0))) if mean_d > 0
                else 0.0)
    out = np.zeros(2, dtype=np.float64)
    rc = _LIB.p11_consensus_kde_mode(_ptr(v), v.size, _ptr(out))
    if rc != 0:
        return 0.0, 0.0
    return float(out[0]), float(out[1])


# ══════════════ price-action kernels (Part 2 mandate) ══════════════
# Native when the loaded library exports the p11_pa_* symbols (rebuilt
# via scripts/build_rust_core.sh / maturin), else the NumPy-backend
# reference — never a hard failure on a pre-Part-2 _native.so.


_PA_BIND_DONE = set()


def _pa_bind(fn, argtypes) -> None:
    """Register the C-ABI signature once per symbol (ctypes defaults
    would pass usize/i64 arguments as 32-bit c_int)."""
    key = getattr(fn, "__name__", str(id(fn)))
    if key in _PA_BIND_DONE:
        return
    try:
        fn.argtypes = argtypes
        fn.restype = None
    except (AttributeError, TypeError):
        return
    _PA_BIND_DONE.add(key)

def _pa_native(name: str):
    if BACKEND == "ctypes" and _LIB is not None and hasattr(_LIB, name):
        return getattr(_LIB, name)
    if BACKEND == "pyo3" and _PYO3 is not None and hasattr(_PYO3, name):
        return getattr(_PYO3, name)
    return None


def pa_pivots(highs, lows, left: int = 5, right: int = 5):
    """Fractal swing (high, low) index arrays — native or reference."""
    h = np.ascontiguousarray(highs, dtype=np.float64).reshape(-1)
    lo = np.ascontiguousarray(lows, dtype=np.float64).reshape(-1)
    fn = _pa_native("p11_pa_pivots")
    if fn is None or h.size != lo.size:
        return _numpy_backend.pa_pivots(h, lo, left, right)
    n = h.size
    hi_out = np.zeros(n, dtype=np.int64)
    lo_out = np.zeros(n, dtype=np.int64)
    hi_cnt = ctypes.c_int64(0)
    lo_cnt = ctypes.c_int64(0)
    _pa_bind(fn, [ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64,
                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p,
                  ctypes.POINTER(ctypes.c_int64)])
    fn(n, int(left), int(right), _ptr(h), _ptr(lo),
       _ptr(hi_out), ctypes.byref(hi_cnt), _ptr(lo_out), ctypes.byref(lo_cnt))
    return (hi_out[:int(hi_cnt.value)], lo_out[:int(lo_cnt.value)])


def pa_atr(highs, lows, closes, period: int = 14) -> np.ndarray:
    """Trailing ATR series — native or reference."""
    h = np.ascontiguousarray(highs, dtype=np.float64).reshape(-1)
    lo = np.ascontiguousarray(lows, dtype=np.float64).reshape(-1)
    c = np.ascontiguousarray(closes, dtype=np.float64).reshape(-1)
    fn = _pa_native("p11_pa_atr")
    if fn is None or not (h.size == lo.size == c.size):
        return _numpy_backend.pa_atr(h, lo, c, period)
    out = np.zeros(h.size, dtype=np.float64)
    _pa_bind(fn, [ctypes.c_size_t, ctypes.c_int64, ctypes.c_void_p,
                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
    fn(h.size, int(period), _ptr(h), _ptr(lo), _ptr(c), _ptr(out))
    return out


def pa_candle_stats(opens, highs, lows, closes) -> dict:
    """Per-bar body/range/wick magnitudes — native or reference."""
    o = np.ascontiguousarray(opens, dtype=np.float64).reshape(-1)
    h = np.ascontiguousarray(highs, dtype=np.float64).reshape(-1)
    lo = np.ascontiguousarray(lows, dtype=np.float64).reshape(-1)
    c = np.ascontiguousarray(closes, dtype=np.float64).reshape(-1)
    fn = _pa_native("p11_pa_candle_stats")
    if fn is None or not (o.size == h.size == lo.size == c.size):
        return _numpy_backend.pa_candle_stats(o, h, lo, c)
    n = o.size
    body = np.zeros(n, dtype=np.float64)
    rng = np.zeros(n, dtype=np.float64)
    lw = np.zeros(n, dtype=np.float64)
    uw = np.zeros(n, dtype=np.float64)
    _pa_bind(fn, [ctypes.c_size_t] + [ctypes.c_void_p] * 8)
    fn(n, _ptr(o), _ptr(h), _ptr(lo), _ptr(c),
       _ptr(body), _ptr(rng), _ptr(lw), _ptr(uw))
    return {"body": body, "rng": rng, "lw": lw, "uw": uw}


def pa_nr_flags(highs, lows, window: int = 4) -> np.ndarray:
    """NR4/NR7 range-compression flags — native or reference."""
    h = np.ascontiguousarray(highs, dtype=np.float64).reshape(-1)
    lo = np.ascontiguousarray(lows, dtype=np.float64).reshape(-1)
    fn = _pa_native("p11_pa_nr_flags")
    if fn is None or h.size != lo.size:
        return _numpy_backend.pa_nr_flags(h, lo, window)
    out = np.zeros(h.size, dtype=np.int8)
    _pa_bind(fn, [ctypes.c_size_t, ctypes.c_int64,
                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
    fn(h.size, int(window), _ptr(h), _ptr(lo), _ptr(out))
    return out


def pa_fvg_scan(highs, lows):
    """3-candle FVG (zone_lo, zone_hi, flag) — native or reference."""
    h = np.ascontiguousarray(highs, dtype=np.float64).reshape(-1)
    lo = np.ascontiguousarray(lows, dtype=np.float64).reshape(-1)
    fn = _pa_native("p11_pa_fvg_scan")
    if fn is None or h.size != lo.size:
        return _numpy_backend.pa_fvg_scan(h, lo)
    n = h.size
    zone_lo = np.zeros(n, dtype=np.float64)
    zone_hi = np.zeros(n, dtype=np.float64)
    flag = np.zeros(n, dtype=np.int8)
    _pa_bind(fn, [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
    fn(n, _ptr(h), _ptr(lo), _ptr(zone_lo), _ptr(zone_hi), _ptr(flag))
    return zone_lo, zone_hi, flag


def pa_engulfing(opens, closes) -> np.ndarray:
    """Strict 2-bar engulfing (+1/-1/0) — native or reference."""
    o = np.ascontiguousarray(opens, dtype=np.float64).reshape(-1)
    c = np.ascontiguousarray(closes, dtype=np.float64).reshape(-1)
    fn = _pa_native("p11_pa_engulfing")
    if fn is None or o.size != c.size:
        return _numpy_backend.pa_engulfing(o, c)
    out = np.zeros(o.size, dtype=np.int8)
    _pa_bind(fn, [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_void_p])
    fn(o.size, _ptr(o), _ptr(c), _ptr(out))
    return out
