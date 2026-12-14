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
    "emotion_scores",
    "emotion_vad_stats",
    "nn_forward_batch",
    "nn_online_step",
    "numpy_backend",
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
        for name in (
            "p11_simulate_barriers_batch", "p11_reynolds_batch",
            "p11_vpin_batch", "p11_fpt_batch", "p11_fracdiff_batch",
            "p11_propagate_connectome", "p11_nn_forward_batch",
            "p11_nn_online_step", "p11_emotion_vad_stats",
            "p11_emotion_ekman",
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
