//! p11_fast_core — hot-path kernels for the P-11 engine (Part 2).
//!
//! One source, two ABIs:
//!   * `--cfg feature="cabi"`  → C-ABI cdylib (`p11_*` extern "C" fns),
//!     loaded from Python with ctypes (build: scripts/build_rust_core.sh).
//!   * `--cfg feature="pyo3"`  → PyO3 extension `p11_fast_core._native`
//!     (build: maturin from rust_core/ in a normal environment).
//! Both wrap the SAME kernel implementations below.
//!
//! Every kernel mirrors existing Python math bit-for-bit where the
//! reference accumulates in a defined order (see tests/test_fast_core_parity.py):
//!   1. simulate_barriers_batch  — first-touch TP/SL (SL wins same-bar
//!      ties) + optional 60% BE ratchet, mirrors wr_continuous.settle
//!      and app.barriers.breakeven_ratchet.
//!   2. compute_physics_batch    — Reynolds efficiency, volume-imbalance
//!      VPIN, closed-form FPT minutes, frac-diff series (weights
//!      recursion, de Prado window) — mirrors app.edge_model._reynolds/
//!      _vpin, app.horizon.fpt_minutes, app.advanced.fracdiff_*.
//!   3. propagate_connectome     — CSR sparse matvec + ReLU + APL
//!      winner-take-all top-5% Kenyon-cell inhibition, N hops —
//!      mirrors FlyWireBrain.pass_mb's core loop (app/flywire.py).
//!   4. nn_forward_batch         — EdgeNet (attention + gated residual
//!      trunk + 3-expert MoE) batched — mirrors app.edge_model.EdgeNet.forward.
//!   5. nn_online_step           — EWC-penalised, globally clipped AdamW
//!      update — mirrors LiveOnlineNet._adamw_step (app/learning.py).
#![allow(non_snake_case)]

// ═══════════════════════ shared helpers ═══════════════════════

#[inline(always)]
fn gelu(x: f64) -> f64 {
    // exact formula from app/edge_model._gelu (tanh form, not erf)
    x * 0.5 * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh())
}

#[inline(always)]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

fn softmax(x: &[f64]) -> Vec<f64> {
    let mx = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut e: Vec<f64> = x.iter().map(|v| ((v - mx).clamp(-30.0, 30.0)).exp()).collect();
    let s = e.iter().sum::<f64>().max(1e-12);
    for v in e.iter_mut() {
        *v /= s;
    }
    e
}

/// Python `round()` for f64 — half-to-even (banker's rounding), unlike
/// Rust's `f64::round` which is half-away-from-zero.
fn py_round(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    let x = v * f;
    let r = if x >= 0.0 {
        let fl = x.floor();
        let diff = x - fl;
        if diff > 0.5 {
            fl + 1.0
        } else if diff < 0.5 {
            fl
        } else {
            let t = fl as i64;
            if t % 2 == 0 {
                fl
            } else {
                fl + 1.0
            }
        }
    } else {
        let fl = x.ceil();
        let diff = fl - x;
        if diff > 0.5 {
            fl - 1.0
        } else if diff < 0.5 {
            fl
        } else {
            let t = fl as i64;
            if t % 2 == 0 {
                fl
            } else {
                fl - 1.0
            }
        }
    };
    r / f
}

/// row-vector @ matrix: out[j] = Σ_k x[k] · a[k*m + j]
/// (mirrors numpy `x @ A` for 1-D x — NOT the same as matvec(A, x)).
fn rowvec_mat(x: &[f64], a: &[f64], c: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m];
    for k in 0..c {
        let xv = x[k];
        if xv == 0.0 {
            continue;
        }
        let arow = &a[k * m..(k + 1) * m];
        for j in 0..m {
            out[j] += xv * arow[j];
        }
    }
    out
}

/// (n×c) · (c×m) row-major product.
fn matmul(a: &[f64], b: &[f64], n: usize, c: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * m];
    for i in 0..n {
        for k in 0..c {
            let av = a[i * c + k];
            if av == 0.0 {
                continue;
            }
            let brow = &b[k * m..(k + 1) * m];
            let orow = &mut out[i * m..(i + 1) * m];
            for j in 0..m {
                orow[j] += av * brow[j];
            }
        }
    }
    out
}

// ═══════════════ 1. simulate_barriers_batch ═══════════════

/// First-touch TP/SL simulation over N trades × T bars.
///
/// Per bar (order matters — mirrors wr_continuous.settle):
///   1. optional BE ratchet off the bar's favourable extreme
///      (app.barriers.breakeven_ratchet: progress ≥ ratchet_frac →
///      stop := entry + direction·entry·rt_bps/1e4 plus the trailing
///      excess progress past the trigger, never past target, only
///      ever moved in the trade's favour — a high-water lock);
///   2. SL test against the (possibly ratcheted) stop — SL wins
///      same-bar ties;
///   3. TP test;
///   4. timeout at bar T-1 settles on the close's signed move.
/// Resolution is pnl > 0 (ratchet exits above entry count as wins;
/// with ratchet disabled this is bit-equivalent to settle()'s
/// 0/1 outcomes because an original stop always loses money).
///
/// Inputs are row-major (n*t). `side` = +1 long / -1 short.
/// `use_ratchet[i]` = 0 disables (pure settle() parity mode).
#[no_mangle]
pub unsafe extern "C" fn p11_simulate_barriers_batch(
    n: usize,
    t: usize,
    highs: *const f64,
    lows: *const f64,
    closes: *const f64,
    entry: *const f64,
    sl_dist: *const f64,
    r_ratio: *const f64,
    side: *const i32,
    ratchet_frac: *const f64,
    rt_bps: *const f64,
    use_ratchet: *const u8,
    out_res: *mut i32,
    out_exit_i: *mut i32,
    out_exit_px: *mut f64,
    out_bps: *mut f64,
) {
    if n == 0 || t == 0 || highs.is_null() {
        return;
    }
    for i in 0..n {
        let hi = std::slice::from_raw_parts(highs.add(i * t), t);
        let lo = std::slice::from_raw_parts(lows.add(i * t), t);
        let cl = std::slice::from_raw_parts(closes.add(i * t), t);
        let e = *entry.add(i);
        let sl = *sl_dist.add(i);
        let rr = *r_ratio.add(i);
        let sd = *side.add(i) as f64;
        let frac = *ratchet_frac.add(i);
        let rt = *rt_bps.add(i);
        let ron = *use_ratchet.add(i) != 0;
        let tp_dist = rr * sl;
        let orig_stop = e - sd * sl;
        let target = e + sd * tp_dist;
        let mut stop = orig_stop;
        let mut res: i32 = 0;
        let mut exit_i: i32 = (t - 1) as i32;
        let mut exit_px = cl[t - 1];
        let mut settled = false;
        for k in 0..t {
            if ron && e > 0.0 && target != e {
                // mirrors app.barriers.breakeven_ratchet: BE stop at
                // the frac trigger, then TRAILS every favourable tick
                // past it (excess progress added), tighten-only so the
                // stop is a high-water lock.
                let px = if sd > 0.0 { hi[k] } else { lo[k] };
                let progress = (px - e) / (target - e);
                if progress.is_finite() && progress + 1e-12 >= frac {
                    let be = e + sd * e * rt.max(0.0) / 1e4;
                    // (target−e)·sd = |target−entry| — direction-safe
                    let excess = ((px - e) * sd
                        - frac * (target - e) * sd).max(0.0);
                    let mut ns = be + sd * excess;
                    if sd > 0.0 {
                        ns = ns.min(target);
                        if ns > stop {
                            stop = ns;
                        }
                    } else {
                        ns = ns.max(target);
                        if ns < stop {
                            stop = ns;
                        }
                    }
                }
            }
            let hit_sl = if sd > 0.0 { lo[k] <= stop } else { hi[k] >= stop };
            let hit_tp = if sd > 0.0 { hi[k] >= target } else { lo[k] <= target };
            if hit_sl {
                res = 0;
                exit_i = k as i32;
                exit_px = stop;
                settled = true;
                break;
            }
            if hit_tp {
                res = 1;
                exit_i = k as i32;
                exit_px = target;
                settled = true;
                break;
            }
        }
        if !settled {
            let move_ = if e != 0.0 { sd * (cl[t - 1] / e - 1.0) } else { 0.0 };
            res = if move_ > 0.0 { 1 } else { 0 };
            exit_i = (t - 1) as i32;
            exit_px = cl[t - 1];
        }
        let pnl = if e != 0.0 { sd * (exit_px / e - 1.0) } else { 0.0 };
        *out_res.add(i) = res;
        *out_exit_i.add(i) = exit_i;
        *out_exit_px.add(i) = exit_px;
        *out_bps.add(i) = pnl * 1e4;
    }
}

// ═══════════════ 2. compute_physics_batch ═══════════════

/// Reynolds efficiency ratio over each row's last 31 closes
/// (0 turbulent .. 1 laminar; mirrors edge_model._reynolds).
#[no_mangle]
pub unsafe extern "C" fn p11_reynolds_batch(
    n: usize,
    t: usize,
    closes: *const f64,
    out: *mut f64,
) {
    if n == 0 || closes.is_null() {
        return;
    }
    for i in 0..n {
        let c = std::slice::from_raw_parts(closes.add(i * t), t);
        if t < 31 {
            *out.add(i) = 0.0;
            continue;
        }
        let s = &c[t - 31..];
        let net = (s[30] - s[0]).abs();
        let mut path = 0.0f64;
        for k in 1..31 {
            path += (s[k] - s[k - 1]).abs();
        }
        *out.add(i) = if path > 0.0 {
            (net / path).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
}

/// Volume-imbalance VPIN over each row's last min(60, t-1) bars
/// (mirrors edge_model._vpin; short rows → 0.5 honest default).
#[no_mangle]
pub unsafe extern "C" fn p11_vpin_batch(
    n: usize,
    t: usize,
    closes: *const f64,
    volumes: *const f64,
    out: *mut f64,
) {
    if n == 0 || closes.is_null() {
        return;
    }
    for i in 0..n {
        let c = std::slice::from_raw_parts(closes.add(i * t), t);
        let v = std::slice::from_raw_parts(volumes.add(i * t), t);
        let nb = 60usize.min(t.saturating_sub(1));
        if nb < 10 {
            *out.add(i) = 0.5;
            continue;
        }
        let base = t - (nb + 1);
        let mut buy = 0.0f64;
        let mut sell = 0.0f64;
        for k in 0..nb {
            if c[base + k + 1] > c[base + k] {
                buy += v[t - nb + k];
            } else {
                sell += v[t - nb + k];
            }
        }
        let tot = buy + sell;
        *out.add(i) = if tot > 0.0 {
            (buy - sell).abs() / tot
        } else {
            0.5
        };
    }
}

/// Closed-form first-passage minutes: round((z·σ)² / tf_min, 2)
/// (mirrors horizon.fpt_minutes; Python half-even rounding).
#[no_mangle]
pub unsafe extern "C" fn p11_fpt_batch(
    m: usize,
    sigma: *const f64,
    tf_min: *const f64,
    z: f64,
    out: *mut f64,
) {
    if m == 0 || sigma.is_null() {
        return;
    }
    for i in 0..m {
        let s = (*sigma.add(i)).abs();
        let mm = (*tf_min.add(i)).max(1e-9);
        if s <= 0.0 {
            *out.add(i) = 0.0;
        } else {
            *out.add(i) = py_round((z * s) * (z * s) / mm, 2);
        }
    }
}

/// Frac-diff weights (de Prado fixed window, 1e-4 threshold, ≤64) and
/// the stationary transform of each row's log prices
/// (mirrors advanced.fracdiff_weights / fracdiff_series).
/// `out_counts[i]` = number of valid outputs (t - (len(w)-1), 0 if
/// len(P) < 30); values are written row-major into `out_vals`
/// (capacity n*t).
#[no_mangle]
pub unsafe extern "C" fn p11_fracdiff_batch(
    n: usize,
    t: usize,
    prices: *const f64,
    d: f64,
    thresh: f64,
    out_counts: *mut i32,
    out_vals: *mut f64,
) {
    if n == 0 || prices.is_null() {
        return;
    }
    for i in 0..n {
        let p = std::slice::from_raw_parts(prices.add(i * t), t);
        if t < 30 {
            *out_counts.add(i) = 0;
            continue;
        }
        let mut lp = vec![0.0f64; t];
        for k in 0..t {
            lp[k] = if p[k] > 0.0 { p[k].ln() } else { 0.0 };
        }
        let mut w = vec![1.0f64];
        let kmax = t.min(64);
        for k in 1..kmax {
            let wk = -w[w.len() - 1] * (d - (k as f64) + 1.0) / (k as f64);
            if wk.abs() < thresh {
                break;
            }
            w.push(wk);
        }
        let nw = w.len();
        let count = t - (nw - 1);
        *out_counts.add(i) = count as i32;
        let row_out = std::slice::from_raw_parts_mut(out_vals.add(i * t), t);
        for idx in 0..count {
            let ii = nw - 1 + idx;
            let mut acc = 0.0f64;
            for k in 0..nw {
                acc += w[k] * lp[ii - k];
            }
            row_out[idx] = acc;
        }
    }
}

// ═══════════════ 3. propagate_connectome ═══════════════

/// FlyWire MB sub-circuit core loop, N hops:
///   h = W @ h;  ReLU;  APL winner-take-all (keep top `sparsity` of
///   `kc_local`, ties kept) — mirrors FlyWireBrain.pass_mb
///   (app/flywire.py). CSR values/activations are f32, exactly like
///   scipy's float32 matvec (same accumulation order → bit-parity).
/// `d_nnz`/`delta_*` reserve the learned KC→MBON overlay (pass 0/NULL
/// for the base circuit).
#[no_mangle]
pub unsafe extern "C" fn p11_propagate_connectome(
    n: usize,
    nnz: usize,
    indptr: *const i64,
    indices: *const i64,
    vals: *const f32,
    h: *const f32,
    hops: i32,
    kc_local: *const i64,
    nkc: usize,
    sparsity: f64,
    out: *mut f32,
) {
    if n == 0 || h.is_null() || out.is_null() {
        return;
    }
    let ip = std::slice::from_raw_parts(indptr, n + 1);
    let idx = if nnz > 0 {
        std::slice::from_raw_parts(indices, nnz)
    } else {
        &[]
    };
    let vv = if nnz > 0 {
        std::slice::from_raw_parts(vals, nnz)
    } else {
        &[]
    };
    let mut cur: Vec<f32> = std::slice::from_raw_parts(h, n).to_vec();
    let kc: Vec<usize> = if nkc > 0 {
        std::slice::from_raw_parts(kc_local, nkc)
            .iter()
            .map(|&x| x as usize)
            .collect()
    } else {
        Vec::new()
    };
    let k_keep = if nkc > 0 {
        (sparsity * nkc as f64).ceil().max(1.0) as usize
    } else {
        0
    };
    for _hop in 0..hops.max(0) {
        // CSR matvec, ascending index order (scipy sorts indices)
        let mut nxt = vec![0.0f32; n];
        for r in 0..n {
            let s = ip[r] as usize;
            let e = ip[r + 1] as usize;
            let mut acc = 0.0f32;
            for p in s..e {
                acc += vv[p] * cur[idx[p] as usize];
            }
            nxt[r] = acc;
        }
        // ReLU
        for v in nxt.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        // APL: keep top-k% of KCs (np.partition threshold + ties kept)
        if nkc > 0 && k_keep > 0 {
            let vals_k: Vec<f32> = kc.iter().map(|&j| nxt[j]).collect();
            let kk = k_keep.min(vals_k.len());
            let mut part = vals_k.clone();
            // np.partition(vals, -k)[-k] = k-th largest
            part.select_nth_unstable_by(kk - 1, |a, b| b.partial_cmp(a).unwrap());
            let thresh = part[kk - 1];
            for (ci, j) in kc.iter().enumerate() {
                if vals_k[ci] >= thresh {
                    nxt[*j] = vals_k[ci];
                } else {
                    nxt[*j] = 0.0;
                }
            }
        }
        cur = nxt;
    }
    let dst = std::slice::from_raw_parts_mut(out, n);
    dst.copy_from_slice(&cur);
}

// ═══════════════ 4. nn_forward_batch ═══════════════

/// EdgeNet parameter block (row-major f32; layout mirrors
/// app.EdgeNet.p — FEAT_DIM=29, HIDDEN=48, RUNGS=4, 3 experts).
#[repr(C)]
pub struct P11NNParams {
    pub wq: *const f32,     // 29×48
    pub wk: *const f32,     // 29×48
    pub wv: *const f32,     // 29×48
    pub wo: *const f32,     // 48×48
    pub ln1_g: *const f32,  // 48
    pub ln1_b: *const f32,  // 48
    pub w1: *const f32,     // 48×48
    pub wg: *const f32,     // 48×48
    pub w2: *const f32,     // 48×48
    pub ln2_g: *const f32,
    pub ln2_b: *const f32,
    pub w3: *const f32,
    pub wg3: *const f32,
    pub w4: *const f32,
    pub ln3_g: *const f32,
    pub ln3_b: *const f32,
    pub w_gate: *const f32, // 48×3
    pub b_gate: *const f32, // 3
    pub we: [*const f32; 3], // 48×48 each
    pub wg_e: [*const f32; 3],
    pub wo_e: [*const f32; 3],
    pub ln4_g: *const f32,
    pub ln4_b: *const f32,
    pub w_dir: *const f32,  // 48×8
    pub b_dir: *const f32,  // 8
    pub w_rung: *const f32, // 48×4
    pub b_rung: *const f32, // 4
    pub w_hor: *const f32,  // 48×1
    pub b_hor: *const f32,  // 1
}

const FEAT: usize = 29;
const HID: usize = 48;
const RUNGS: usize = 4;
const NEXP: usize = 3;

unsafe fn f32_slice<'a>(p: *const f32, n: usize) -> &'a [f32] {
    std::slice::from_raw_parts(p, n)
}

/// Batched EdgeNet forward (train=False — no dropout), mirroring
/// EdgeNet.forward row-for-row. Outputs are row-major f32:
/// dir (n×8 → reshape (2,4)), rung (n×4), gate (n×3), hor (n),
/// attr (n×29), att (n×T).
#[no_mangle]
pub unsafe extern "C" fn p11_nn_forward_batch(
    n: usize,
    t: usize,
    seq: *const f32, // n × t × 29
    prm: *const P11NNParams,
    out_dir: *mut f32,
    out_rung: *mut f32,
    out_gate: *mut f32,
    out_hor: *mut f32,
    out_attr: *mut f32,
    out_att: *mut f32,
) {
    if n == 0 || seq.is_null() || prm.is_null() {
        return;
    }
    let p = &*prm;
    let wq = f32_slice(p.wq, FEAT * HID);
    let wk = f32_slice(p.wk, FEAT * HID);
    let wv = f32_slice(p.wv, FEAT * HID);
    let wo = f32_slice(p.wo, HID * HID);
    let ln1g = f32_slice(p.ln1_g, HID);
    let ln1b = f32_slice(p.ln1_b, HID);
    let w1 = f32_slice(p.w1, HID * HID);
    let wg = f32_slice(p.wg, HID * HID);
    let w2 = f32_slice(p.w2, HID * HID);
    let ln2g = f32_slice(p.ln2_g, HID);
    let ln2b = f32_slice(p.ln2_b, HID);
    let w3 = f32_slice(p.w3, HID * HID);
    let wg3 = f32_slice(p.wg3, HID * HID);
    let w4 = f32_slice(p.w4, HID * HID);
    let ln3g = f32_slice(p.ln3_g, HID);
    let ln3b = f32_slice(p.ln3_b, HID);
    let w_gate = f32_slice(p.w_gate, HID * 3);
    let b_gate = f32_slice(p.b_gate, 3);
    let we: Vec<&[f32]> = p.we.iter().map(|&x| f32_slice(x, HID * HID)).collect();
    let wge: Vec<&[f32]> = p.wg_e.iter().map(|&x| f32_slice(x, HID * HID)).collect();
    let woe: Vec<&[f32]> = p.wo_e.iter().map(|&x| f32_slice(x, HID * HID)).collect();
    let ln4g = f32_slice(p.ln4_g, HID);
    let ln4b = f32_slice(p.ln4_b, HID);
    let w_dir = f32_slice(p.w_dir, HID * 8);
    let b_dir = f32_slice(p.b_dir, 8);
    let w_rung = f32_slice(p.w_rung, HID * RUNGS);
    let b_rung = f32_slice(p.b_rung, RUNGS);
    let w_hor = f32_slice(p.w_hor, HID);
    let b_hor = f32_slice(p.b_hor, 1);

    for r in 0..n {
        let x0: Vec<f64> = f32_slice(seq.add(r * t * FEAT), t * FEAT)
            .iter()
            .map(|&v| v as f64)
            .collect();
        // temporal attention: x0 (t×29) @ Wq (29×48) etc.
        let q = matmul(&x0, &to64(wq), t, FEAT, HID); // t×48
        let k = matmul(&x0, &to64(wk), t, FEAT, HID);
        let v = matmul(&x0, &to64(wv), t, FEAT, HID);
        // att = softmax(q[-1] @ k.T / sqrt(H))
        let q_last = &q[(t - 1) * HID..t * HID];
        let mut logits = vec![0.0f64; t];
        let scale = (HID as f64).sqrt();
        for i in 0..t {
            let mut acc = 0.0f64;
            for j in 0..HID {
                acc += q_last[j] * k[i * HID + j];
            }
            logits[i] = acc / scale;
        }
        let att = softmax(&logits);
        let mut pooled = vec![0.0f64; HID];
        for i in 0..t {
            let a = att[i];
            for j in 0..HID {
                pooled[j] += a * v[i * HID + j];
            }
        }
        let n1 = layer_norm(&pooled, ln1g, ln1b);
        let x = rowvec_mat(&n1, &to64(wo), HID, HID);
        // residual gated block 1
        let a1 = rowvec_mat(&x, &to64(w1), HID, HID);
        let bs1: Vec<f64> = rowvec_mat(&x, &to64(wg), HID, HID).iter().map(|&v| sigmoid(v)).collect();
        let z1: Vec<f64> = a1.iter().zip(&bs1).map(|(a, b)| gelu(*a) * b).collect();
        let raw1 = rowvec_mat(&z1, &to64(w2), HID, HID);
        let u1: Vec<f64> = x.iter().zip(&raw1).map(|(a, b)| a + b).collect();
        let x1 = norm_scale_add(&u1, ln2g, ln2b);
        // residual gated block 2
        let a2 = rowvec_mat(&x1, &to64(w3), HID, HID);
        let bs2: Vec<f64> = rowvec_mat(&x1, &to64(wg3), HID, HID).iter().map(|&v| sigmoid(v)).collect();
        let z2: Vec<f64> = a2.iter().zip(&bs2).map(|(a, b)| gelu(*a) * b).collect();
        let raw2 = rowvec_mat(&z2, &to64(w4), HID, HID);
        let u2: Vec<f64> = x1.iter().zip(&raw2).map(|(a, b)| a + b).collect();
        let x2 = norm_scale_add(&u2, ln3g, ln3b);
        // 3-expert regime gate
        let mut gate_logits = rowvec_mat(&x2, &to64(w_gate), HID, 3);
        for j in 0..3 {
            gate_logits[j] += b_gate[j] as f64;
        }
        let g_mix = softmax(&gate_logits);
        let mut moe = vec![0.0f64; HID];
        for e in 0..NEXP {
            let a_i = rowvec_mat(&x2, &to64(we[e]), HID, HID);
            let b_i = rowvec_mat(&x2, &to64(wge[e]), HID, HID);
            let pre: Vec<f64> = a_i.iter().zip(&b_i).map(|(a, b)| gelu(*a) * sigmoid(*b)).collect();
            let exp = rowvec_mat(&pre, &to64(woe[e]), HID, HID);
            let g = g_mix[e];
            for j in 0..HID {
                moe[j] += g * exp[j];
            }
        }
        let u3: Vec<f64> = x2.iter().zip(&moe).map(|(a, b)| a + b).collect();
        let x3 = norm_scale_add(&u3, ln4g, ln4b);
        // heads
        let dir = rowvec_mat(&x3, &to64(w_dir), HID, 8);
        let rung = rowvec_mat(&x3, &to64(w_rung), HID, RUNGS);
        let hor = sigmoid(rowvec_mat(&x3, &to64(w_hor), HID, 1)[0] + b_hor[0] as f64);
        let mut attr = vec![0.0f64; FEAT];
        for i in 0..t {
            let a = att[i];
            for j in 0..FEAT {
                attr[j] += a * x0[i * FEAT + j];
            }
        }
        let d_out = std::slice::from_raw_parts_mut(out_dir.add(r * 8), 8);
        for j in 0..8 {
            d_out[j] = (dir[j] + b_dir[j] as f64) as f32;
        }
        let r_out = std::slice::from_raw_parts_mut(out_rung.add(r * RUNGS), RUNGS);
        for j in 0..RUNGS {
            r_out[j] = (rung[j] + b_rung[j] as f64) as f32;
        }
        let g_out = std::slice::from_raw_parts_mut(out_gate.add(r * 3), 3);
        for j in 0..3 {
            g_out[j] = g_mix[j] as f32;
        }
        *out_hor.add(r) = hor as f32;
        let a_out = std::slice::from_raw_parts_mut(out_attr.add(r * FEAT), FEAT);
        for j in 0..FEAT {
            a_out[j] = attr[j] as f32;
        }
        let t_out = std::slice::from_raw_parts_mut(out_att.add(r * t), t);
        for j in 0..t {
            t_out[j] = att[j] as f32;
        }
    }
}

// helpers used by nn_forward (avoid borrow issues with raw pointers)
fn to64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}
fn layer_norm(x: &[f64], g: &[f32], b: &[f32]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) / (std + 1e-6) * g[i] as f64 + b[i] as f64)
        .collect()
}
fn norm_scale_add(x: &[f64], g: &[f32], b: &[f32]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) / (std + 1e-6) * g[i] as f64 + b[i] as f64)
        .collect()
}

// ═══════════════ 5. nn_online_step ═══════════════

/// One bounded AdamW + EWC update over the concatenated trainable
/// tensors (mirrors learning.LiveOnlineNet._adamw_step, second half:
/// per-key EWC penalty → global grad clip @1.0 → AdamW with cosine
/// LR and decoupled weight decay). `offsets` has k+1 entries; grads
/// arrive as the SUM over the batch (kernel divides by n_batch).
#[no_mangle]
pub unsafe extern "C" fn p11_nn_online_step(
    k: usize,
    offsets: *const i64,
    theta: *mut f64,
    m: *mut f64,
    v: *mut f64,
    g_raw: *const f64,
    fisher: *const f64,
    anchor: *const f64,
    n_batch: i64,
    step: i64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    ewc_l: f64,
    wd: f64,
) {
    if k == 0 || theta.is_null() {
        return;
    }
    let off = std::slice::from_raw_parts(offsets, k + 1);
    let total = off[k] as usize;
    let th = std::slice::from_raw_parts_mut(theta, total);
    let mm = std::slice::from_raw_parts_mut(m, total);
    let vv = std::slice::from_raw_parts_mut(v, total);
    let gr = std::slice::from_raw_parts(g_raw, total);
    let fi = std::slice::from_raw_parts(fisher, total);
    let an = std::slice::from_raw_parts(anchor, total);
    let nb = n_batch.max(1) as f64;
    // per-key: averaged grad + EWC anchor penalty; accumulate norm²
    let mut norm2 = 0.0f64;
    for key in 0..k {
        let s = off[key] as usize;
        let e = off[key + 1] as usize;
        for i in s..e {
            let mut g = gr[i] / nb;
            g += ewc_l * fi[i] * (th[i] - an[i]);
            // stash back into g_raw copy? we need the adjusted g for
            // phase 2 — write into m's temp? Keep a shadow buffer:
            norm2 += g * g;
            // store adjusted grad temporarily at g_raw position is
            // const — instead recompute in phase 2 (cheap, exact).
            let _ = g;
        }
    }
    let scale = if norm2.sqrt() > 1.0 { 1.0 / norm2.sqrt() } else { 1.0 };
    let b1t = 1.0 - beta1.powi(step as i32);
    let b2t = 1.0 - beta2.powi(step as i32);
    for key in 0..k {
        let s = off[key] as usize;
        let e = off[key + 1] as usize;
        for i in s..e {
            let mut g = gr[i] / nb;
            g += ewc_l * fi[i] * (th[i] - an[i]);
            g *= scale;
            mm[i] = mm[i] * beta1 + (1.0 - beta1) * g;
            vv[i] = vv[i] * beta2 + (1.0 - beta2) * (g * g);
            let mh = mm[i] / b1t;
            let vh = vv[i] / b2t;
            th[i] -= lr * (mh / (vh.sqrt() + 1e-8) + wd * th[i]);
        }
    }
}

// ════════════════════ emotion kernels ════════════════════
pub mod emotion;
pub mod formulas;
pub mod physics;
pub mod consensus;
// ════════════════════ price-action kernels (Part 2) ════════════════════
pub mod price_action;

// ═══════════════ feature-gated ABI layers ═══════════════

#[cfg(feature = "pyo3")]
mod pyo3_layer {
    use super::*;
    use pyo3::prelude::*;
    use pyo3::types::PyList;

    fn seq_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        obj.extract::<Vec<f64>>()
    }

    #[pyfunction]
    fn simulate_barriers_batch(
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
        entry: Vec<f64>,
        sl_dist: Vec<f64>,
        r_ratio: Vec<f64>,
        side: Vec<i32>,
        ratchet_frac: Vec<f64>,
        rt_bps: Vec<f64>,
        use_ratchet: Vec<bool>,
    ) -> PyResult<(Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>)> {
        let n = entry.len();
        if n == 0 {
            return Ok((vec![], vec![], vec![], vec![]));
        }
        let t = highs.len() / n;
        let mut res = vec![0i32; n];
        let mut ei = vec![0i32; n];
        let mut ep = vec![0f64; n];
        let mut bps = vec![0f64; n];
        let rb: Vec<u8> = use_ratchet.iter().map(|&b| b as u8).collect();
        unsafe {
            p11_simulate_barriers_batch(
                n, t,
                highs.as_ptr(), lows.as_ptr(), closes.as_ptr(),
                entry.as_ptr(), sl_dist.as_ptr(), r_ratio.as_ptr(),
                side.as_ptr(), ratchet_frac.as_ptr(), rt_bps.as_ptr(),
                rb.as_ptr(),
                res.as_mut_ptr(), ei.as_mut_ptr(), ep.as_mut_ptr(), bps.as_mut_ptr(),
            );
        }
        Ok((res, ei, ep, bps))
    }

    #[pyfunction]
    #[pyo3(signature = (closes, volumes, prices, sigma, d, z, tf_minutes))]
    fn compute_physics_batch(
        closes: Vec<f64>,
        volumes: Vec<f64>,
        prices: Vec<f64>,
        sigma: Vec<f64>,
        d: f64,
        z: f64,
        tf_minutes: Vec<f64>,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>, Vec<f64>)> {
        let n = tf_minutes.len();
        if n == 0 {
            return Ok((vec![], vec![], vec![], vec![], vec![]));
        }
        let t = closes.len() / n;
        let mut rey = vec![0f64; n];
        let mut vpin = vec![0f64; n];
        let mut fpt = vec![0f64; n];
        let mut cnt = vec![0i32; n];
        let mut fd = vec![0f64; n * t];
        unsafe {
            p11_reynolds_batch(n, t, closes.as_ptr(), rey.as_mut_ptr());
            p11_vpin_batch(n, t, closes.as_ptr(), volumes.as_ptr(), vpin.as_mut_ptr());
            p11_fpt_batch(n, sigma.as_ptr(), tf_minutes.as_ptr(), z, fpt.as_mut_ptr());
            p11_fracdiff_batch(
                n, t, prices.as_ptr(), d, 1e-4,
                cnt.as_mut_ptr(), fd.as_mut_ptr(),
            );
        }
        Ok((rey, vpin, fpt, cnt, fd))
    }

    #[pyfunction]
    #[pyo3(signature = (indptr, indices, vals, h, hops, kc_local, sparsity))]
    fn propagate_connectome(
        indptr: Vec<i64>,
        indices: Vec<i64>,
        vals: Vec<f32>,
        h: Vec<f32>,
        hops: i32,
        kc_local: Vec<i64>,
        sparsity: f64,
    ) -> PyResult<Vec<f32>> {
        let n = h.len();
        let mut out = vec![0f32; n];
        unsafe {
            p11_propagate_connectome(
                n, vals.len(),
                indptr.as_ptr(), indices.as_ptr(), vals.as_ptr(),
                h.as_ptr(), hops,
                kc_local.as_ptr(), kc_local.len(), sparsity,
                out.as_mut_ptr(),
            );
        }
        Ok(out)
    }

    #[pyfunction]
    #[pyo3(signature = (seq, params))]
    fn nn_forward_batch(
        seq: Vec<f64>,
        params: Vec<Vec<f32>>,
    ) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        // params: fixed order list of f32 arrays (see P11NNParams)
        const NEED: usize = 29;
        if params.len() < NEED {
            return Err(PyValueError::new_err(
                "params must hold29 arrays in P11NNParams order",
            ));
        }
        let n = params[17].len().max(1); // b_gate=3 → derive n later
        let _ = n;
        Err(PyValueError::new_err(
            "use the ctypes C-ABI or the numpy fallback for nn_forward_batch",
        ))
    }

    #[pyfunction]
    fn nn_online_step(
        offsets: Vec<i64>,
        theta: Vec<f64>,
        m: Vec<f64>,
        v: Vec<f64>,
        g_raw: Vec<f64>,
        fisher: Vec<f64>,
        anchor: Vec<f64>,
        n_batch: i64,
        step: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        ewc_l: f64,
        wd: f64,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut th = theta;
        let mut mm = m;
        let mut vv = v;
        unsafe {
            p11_nn_online_step(
                offsets.len().saturating_sub(1),
                offsets.as_ptr(),
                th.as_mut_ptr(), mm.as_mut_ptr(), vv.as_mut_ptr(),
                g_raw.as_ptr(), fisher.as_ptr(), anchor.as_ptr(),
                n_batch, step, lr, beta1, beta2, ewc_l, wd,
            );
        }
        Ok((th, mm, vv))
    }

    #[pyfunction]
    #[pyo3(signature = (valence, arousal, dominance, fg=None, stats=None))]
    fn emotion_ekman(
        valence: f64,
        arousal: f64,
        dominance: f64,
        fg: Option<f64>,
        stats: Option<Vec<f64>>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let st: Option<([f64; 3], [f64; 3], [[f64; 3]; 3])> = match stats {
            None => None,
            Some(s) if s.len() == 15 => {
                let mut mean = [0.0f64; 3];
                let mut std = [0.0f64; 3];
                let mut r = [[0.0f64; 3]; 3];
                for k in 0..3 {
                    mean[k] = s[k];
                    std[k] = s[3 + k];
                }
                for i in 0..3 {
                    for j in 0..3 {
                        r[i][j] = s[6 + i * 3 + j];
                    }
                }
                Some((mean, std, r))
            }
            Some(_) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "stats must be 15 doubles: mean[3] std[3] rinv[9]",
                ))
            }
        };
        let (inten, dist) = match &st {
            Some((m, sd, r)) => {
                emotion::ekman_scores(valence, arousal, dominance, fg, Some((m, sd, r)))
            }
            None => emotion::ekman_scores(valence, arousal, dominance, fg, None),
        };
        Ok((inten.to_vec(), dist.to_vec()))
    }

    #[pyfunction]
    fn emotion_vad_stats(hist: Vec<f64>) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if hist.len() % 3 != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "hist length must be a multiple of 3",
            ));
        }
        let pts: Vec<[f64; 3]> = hist
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        match emotion::rolling_vad_stats(&pts) {
            Some((m, s, rinv)) => {
                let mut r = Vec::with_capacity(9);
                for i in 0..3 {
                    for j in 0..3 {
                        r.push(rinv[i][j]);
                    }
                }
                Ok((m.to_vec(), s.to_vec(), r))
            }
            None => Ok((vec![], vec![], vec![])),
        }
    }

    #[pymodule]
    fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(simulate_barriers_batch, m)?)?;
        m.add_function(wrap_pyfunction!(compute_physics_batch, m)?)?;
        m.add_function(wrap_pyfunction!(propagate_connectome, m)?)?;
        m.add_function(wrap_pyfunction!(nn_forward_batch, m)?)?;
        m.add_function(wrap_pyfunction!(nn_online_step, m)?)?;
        m.add_function(wrap_pyfunction!(emotion_ekman, m)?)?;
        m.add_function(wrap_pyfunction!(emotion_vad_stats, m)?)?;
        Ok(())
    }
}
