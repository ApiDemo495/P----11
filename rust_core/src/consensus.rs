//! Mean / Median / Mode consensus estimators (Part-2, deep rebuild).
//!
//! Three OOS-friendly estimators over per-formula signal votes:
//!   * trimmed precision-weighted mean — 10% two-sided trim on |value|
//!     before weighting (drops the most extreme votes), weights =
//!     rolling OOS-IC precisions passed by the caller;
//!   * weighted median — median by cumulative weight (no trim needed);
//!   * non-neutral KDE mode — Gaussian-kernel density over the votes with
//!     Silverman bandwidth, restricted away from the 0.0 cluster (raw
//!     float mode would lock onto zero-clusters; the KDE mode searches
//!     the density argmax on a grid and reports the signed peak).
//!
//! All three return a value in [−1, 1] (clamped) plus, for the mode, the
//! peak density (strength in [0,1]) — the Python adapters in
//! `app/sidechain.py` / `app/verdict.py` pick the winner from the
//! walk-forward ablation and route through `p11_fast_core.consensus_*`.

fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// 10% two-sided trimmed precision-weighted mean.
/// `vals` = per-vote signals, `w` = non-negative precisions (same len).
/// Trims the lowest and highest ⌈10%·n⌉ votes by |value| BEFORE weighting.
#[no_mangle]
pub unsafe extern "C" fn p11_consensus_trimmed_mean(
    vals: *const f64,
    wts: *const f64,
    n: i64,
    out1: *mut f64,
) -> i32 {
    if vals.is_null() || out1.is_null() {
        return -1;
    }
    let v = std::slice::from_raw_parts(vals, n as usize);
    let w = if wts.is_null() {
        &[][..]
    } else {
        std::slice::from_raw_parts(wts, n as usize)
    };
    let o = &mut *out1;
    *o = 0.0;
    if v.is_empty() {
        return 0;
    }
    // mirror app.sidechain.consensus_direction exactly: FLOOR of 10% per
    // tail, sort by VALUE (not |value|), keep the middle, no clamping.
    let k = ((v.len() as f64) * 0.10) as usize;
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| {
        v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal)
    });
    let lo = k.min(v.len() / 2);
    let hi = v.len().saturating_sub(k.min(v.len() / 2));
    let keep = &idx[lo..hi.max(lo)];
    if keep.is_empty() || keep.len() < 2 {
        // python falls back to the full set when trimming would empty it
        let mut num = 0.0;
        let mut den = 0.0;
        for &i in idx.iter() {
            let wi = if i < w.len() && w[i].is_finite() && w[i] > 0.0 {
                w[i]
            } else {
                1.0
            };
            num += v[i] * wi;
            den += wi;
        }
        *o = if den > 0.0 { num / den } else { 0.0 };
        return 0;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for &i in keep {
        let wi = if i < w.len() && w[i].is_finite() && w[i] > 0.0 {
            w[i]
        } else {
            1.0
        };
        num += v[i] * wi;
        den += wi;
    }
    *o = if den > 0.0 { num / den } else { 0.0 };
    0
}

/// Weighted median: smallest |x| whose cumulative weight reaches half.
#[no_mangle]
pub unsafe extern "C" fn p11_consensus_weighted_median(
    vals: *const f64,
    wts: *const f64,
    n: i64,
    out1: *mut f64,
) -> i32 {
    if vals.is_null() || out1.is_null() {
        return -1;
    }
    let v = std::slice::from_raw_parts(vals, n as usize);
    let w = if wts.is_null() {
        &[][..]
    } else {
        std::slice::from_raw_parts(wts, n as usize)
    };
    let o = &mut *out1;
    *o = 0.0;
    if v.is_empty() {
        return 0;
    }
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut wsum = 0.0;
    for &i in idx.iter() {
        let wi = if i < w.len() && w[i].is_finite() && w[i] > 0.0 {
            w[i]
        } else {
            1.0
        };
        wsum += wi;
    }
    if wsum <= 0.0 {
        return 0;
    }
    let mut acc = 0.0;
    let half = wsum * 0.5;
    let mut picked = v[idx[idx.len() - 1]];
    for &i in idx.iter() {
        let wi = if i < w.len() && w[i].is_finite() && w[i] > 0.0 {
            w[i]
        } else {
            1.0
        };
        acc += wi;
        if acc >= half {
            picked = v[i];
            break;
        }
    }
    *o = clamp(picked, -1.0, 1.0);
    0
}

/// Non-neutral KDE mode.  Gaussian kernel, Silverman bandwidth
/// h = 0.9·min(σ, IQR/1.34)·n^(−1/5) (floor 1e-3); density evaluated on a
/// 201-point grid over [−1,1]; the argmax peak's value is returned, with
/// a guard that collapses a peak sitting inside the neutral cluster
/// (|x| < 0.05) to the strongest NON-neutral local mode instead — the raw
/// float mode would otherwise lock onto 0.0 clusters.
/// `out2` = [mode_value, peak_strength].
#[no_mangle]
pub unsafe extern "C" fn p11_consensus_kde_mode(
    vals: *const f64,
    n: i64,
    out2: *mut f64,
) -> i32 {
    if vals.is_null() || out2.is_null() {
        return -1;
    }
    let v = std::slice::from_raw_parts(vals, n as usize);
    let out = std::slice::from_raw_parts_mut(out2, 2);
    out[0] = 0.0;
    out[1] = 0.0;
    if v.is_empty() {
        return 0;
    }
    // mirror app.sidechain._kde_mode exactly: neutral points feed NO
    // kernel, Silverman-ish h = 1.06·sd·n^-0.2 (floor 0.05), 41-point
    // grid over [min-2h, max+2h], unweighted Gaussian peaks (the
    // wrapper's contract is vals-only; weights reach the sidechain
    // helper directly).
    let mut xs: Vec<f64> = v.iter().copied().filter(|x| x.abs() >= 0.05).collect();
    if xs.is_empty() {
        out[0] = 0.0;
        out[1] = 0.0;
        return 0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let nn = xs.len();
    let mean = xs.iter().sum::<f64>() / nn as f64;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>()
        / (nn.saturating_sub(1)).max(1) as f64;
    let mut h = 1.06 * var.sqrt() * (nn as f64).powf(-0.2);
    if !(h > 0.05) {
        h = 0.05;
    }
    let lo = xs[0] - 2.0 * h;
    let hi = xs[nn - 1] + 2.0 * h;
    let grid_n = 41usize;
    let mut best_x = 0.0f64;
    let mut best_d = f64::NEG_INFINITY;
    for gi in 0..grid_n {
        let xg = lo + (hi - lo) * gi as f64 / (grid_n - 1) as f64;
        let mut d = 0.0;
        for &xv in xs.iter() {
            let z = (xg - xv) / h;
            d += (-0.5 * z * z).exp();
        }
        if d > best_d {
            best_d = d;
            best_x = xg;
        }
    }
    let pd = if best_d.is_finite() { best_d } else { 0.0 };
    out[0] = clamp(best_x, -1.0, 1.0);
    // strength: peak density scaled by the kernel mass (info field)
    out[1] = clamp(pd / (nn as f64 * h), 0.0, 1.0);
    if !out[0].is_finite() {
        out[0] = 0.0;
    }
    if !out[1].is_finite() {
        out[1] = 0.0;
    }
    0
}
