//! Emotion kernels — rolling z-scored VAD statistics + Ekman prototype
//! scoring (cosine direction + Mahalanobis correlation distance).
//!
//! Ported from `app/emotion.py` (2026-12 stuck-"Sadness" fix):
//!   * `rolling_vad_stats` mirrors `_rolling_vad_stats` — per-axis mean,
//!     std (floored at `VAD_STD_FLOOR`), and the regularized correlation
//!     inverse (`+0.05` ridge on the diagonal);
//!   * `ekman_scores` mirrors `ekman_scores` — rolling z-score +
//!     tanh squash, Fear & Greed comparison-point coupling (>58 blends
//!     toward the Greed centroid, <42 toward Fear), cosine + Mahalanobis
//!     distance, `exp(-d²/2σ²)` intensity with Python half-even rounding
//!     to 4 decimals.
//!
//! Both ABIs wrap the SAME kernels:
//!   * `--cfg feature="cabi"`  → `p11_emotion_*` extern "C" (ctypes);
//!   * `--cfg feature="pyo3"`  → `emotion_ekman` / `emotion_vad_stats`
//!     pyfunctions (maturin).
//! Reference parity: `tests/test_fast_core_parity.py` (TOL 1e-6).

use super::py_round;

pub const EKMAN_SIGMA: f64 = 0.55;
pub const FG_BIAS_HI: f64 = 58.0;
pub const FG_BIAS_LO: f64 = 42.0;
pub const FG_BIAS_STRENGTH: f64 = 0.75;
pub const VAD_MIN_N: usize = 8;
pub const VAD_STD_FLOOR: f64 = 0.03;
pub const COS_W: f64 = 1.0;
pub const MAHA_W: f64 = 1.0;

/// Centroid order MUST match `app.emotion.PROTOTYPES` insertion order:
/// enjoyment, greed, fear, anger, disgust, surprise, sadness, neutral.
pub const PROTOTYPES: [[f64; 3]; 8] = [
    [0.75, 0.35, 0.45],
    [0.55, 0.75, 0.25],
    [-0.55, 0.70, -0.65],
    [-0.55, 0.60, 0.45],
    [-0.60, 0.05, 0.25],
    [0.00, 0.85, -0.15],
    [-0.65, -0.55, -0.55],
    [0.00, 0.00, 0.00],
];
pub const NEUTRAL_IDX: usize = 7;
pub const FEAR_IDX: usize = 2;
pub const GREED_IDX: usize = 1;

#[inline(always)]
fn inv3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let (a, b, c) = (m[0][0], m[0][1], m[0][2]);
    let (d, e, f) = (m[1][0], m[1][1], m[1][2]);
    let (g, h, i) = (m[2][0], m[2][1], m[2][2]);
    let ta = e * i - f * h;
    let tb = -(d * i - f * g);
    let tc = d * h - e * g;
    let det = a * ta + b * tb + c * tc;
    if det.abs() < 1e-12 {
        return None;
    }
    Some([
        [ta / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [tb / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [tc / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ])
}

/// `(mean, std, R⁻¹)` of the rolling VAD window; `None` below
/// `VAD_MIN_N`. Mirrors `app.emotion._rolling_vad_stats` exactly.
pub fn rolling_vad_stats(hist: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3], [[f64; 3]; 3])> {
    let n = hist.len();
    if n < VAD_MIN_N {
        return None;
    }
    let nf = n as f64;
    let mut mean = [0.0f64; 3];
    let mut var = [0.0f64; 3];
    for k in 0..3 {
        let s: f64 = hist.iter().map(|p| p[k]).sum();
        mean[k] = s / nf;
        var[k] = hist.iter().map(|p| (p[k] - mean[k]).powi(2)).sum::<f64>() / nf;
    }
    let mut std = [0.0f64; 3];
    for k in 0..3 {
        std[k] = var[k].sqrt().max(VAD_STD_FLOOR);
    }
    let mut r = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            if i == j {
                r[i][j] = var[i] / (std[i] * std[i]) + 0.05;
            } else {
                let cv: f64 = hist
                    .iter()
                    .map(|p| (p[i] - mean[i]) * (p[j] - mean[j]))
                    .sum::<f64>()
                    / nf;
                r[i][j] = cv / (std[i] * std[j]);
            }
        }
    }
    let rinv = inv3(&r)?;
    Some((mean, std, rinv))
}

/// `(intensity[8], distance[8])` in `PROTOTYPES` order.
///
/// * `stats = None` → linear `[0,1]→[-1,1]` mapping (pure-function path,
///   also the mood-MOVEMENT match);
/// * `stats = Some((mean, std, rinv))` → per-axis `tanh((x−μ)/σ)` with
///   the Mahalanobis term on the window's correlation inverse;
/// * `fg = Some(index)` → comparison-point coupling (blend toward the
///   Greed centroid above 58, Fear centroid below 42).
pub fn ekman_scores(
    valence: f64,
    arousal: f64,
    dominance: f64,
    fg: Option<f64>,
    stats: Option<(&[f64; 3], &[f64; 3], &[[f64; 3]; 3])>,
) -> ([f64; 8], [f64; 8]) {
    let mut z = [0.0f64; 3];
    let cov_inv: Option<[[f64; 3]; 3]> = match stats {
        Some((mean, std, rinv)) => {
            let raw = [valence, arousal, dominance];
            for k in 0..3 {
                z[k] = ((raw[k] - mean[k]) / std[k]).tanh();
            }
            Some(*rinv)
        }
        None => {
            z = [
                2.0 * valence - 1.0,
                2.0 * arousal - 1.0,
                2.0 * dominance - 1.0,
            ];
            None
        }
    };
    if let Some(fgi) = fg {
        let (t, target) = if fgi > FG_BIAS_HI {
            let t = ((fgi - FG_BIAS_HI) / (100.0 - FG_BIAS_HI)).min(1.0);
            (t, GREED_IDX)
        } else if fgi < FG_BIAS_LO {
            let t = ((FG_BIAS_LO - fgi) / FG_BIAS_LO).min(1.0);
            (t, FEAR_IDX)
        } else {
            (0.0, NEUTRAL_IDX)
        };
        if t > 0.0 {
            let w = FG_BIAS_STRENGTH * t;
            let p = PROTOTYPES[target];
            for k in 0..3 {
                z[k] = (1.0 - w) * z[k] + w * p[k];
            }
        }
        for k in 0..3 {
            z[k] = z[k].clamp(-1.0, 1.0);
        }
    }
    let nz = (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]).sqrt();
    let mut intensity = [0.0f64; 8];
    let mut distance = [0.0f64; 8];
    for (idx, p) in PROTOTYPES.iter().enumerate() {
        let diff = [z[0] - p[0], z[1] - p[1], z[2] - p[2]];
        let np_ = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let cos = if nz > 1e-9 && np_ > 1e-9 {
            (z[0] * p[0] + z[1] * p[1] + z[2] * p[2]) / (nz * np_)
        } else {
            1.0
        };
        let cos_d = 1.0 - cos.clamp(-1.0, 1.0);
        let maha = match &cov_inv {
            Some(mi) => {
                let mv = [
                    mi[0][0] * diff[0] + mi[0][1] * diff[1] + mi[0][2] * diff[2],
                    mi[1][0] * diff[0] + mi[1][1] * diff[1] + mi[1][2] * diff[2],
                    mi[2][0] * diff[0] + mi[2][1] * diff[1] + mi[2][2] * diff[2],
                ];
                diff[0] * mv[0] + diff[1] * mv[1] + diff[2] * mv[2]
            }
            None => diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2],
        };
        let dist2 = COS_W * cos_d + MAHA_W * maha.max(0.0);
        let inten = (-(dist2) / (2.0 * EKMAN_SIGMA * EKMAN_SIGMA)).exp();
        intensity[idx] = py_round(inten.clamp(0.0, 0.99), 4);
        distance[idx] = py_round(dist2.max(0.0).sqrt(), 4);
    }
    (intensity, distance)
}

// ═══════════════════════ C-ABI (ctypes) ═══════════════════════

/// `hist` is `n × 3` row-major. Returns 0 on success, 1 when the window
/// is thinner than `VAD_MIN_N`. Outputs: mean[3], std[3], R⁻¹[9].
#[no_mangle]
pub unsafe extern "C" fn p11_emotion_vad_stats(
    hist: *const f64,
    n: usize,
    out_mean: *mut f64,
    out_std: *mut f64,
    out_rinv: *mut f64,
) -> i32 {
    if hist.is_null() || out_mean.is_null() || out_std.is_null() || out_rinv.is_null() {
        return 2;
    }
    let slice = std::slice::from_raw_parts(hist, n * 3);
    let pts: Vec<[f64; 3]> = slice.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    match rolling_vad_stats(&pts) {
        Some((mean, std, rinv)) => {
            for k in 0..3 {
                *out_mean.add(k) = mean[k];
                *out_std.add(k) = std[k];
            }
            for i in 0..3 {
                for j in 0..3 {
                    *out_rinv.add(i * 3 + j) = rinv[i][j];
                }
            }
            0
        }
        None => 1,
    }
}

/// Flat `stats` pointer = `mean[3] + std[3] + R⁻¹[9]` (or null for the
/// raw path). `use_fg` selects the coupling (`fg` then carries the
/// index). Outputs: intensity[8], distance[8] in PROTOTYPES order.
#[no_mangle]
pub unsafe extern "C" fn p11_emotion_ekman(
    valence: f64,
    arousal: f64,
    dominance: f64,
    fg: f64,
    use_fg: i32,
    stats: *const f64,
    out_intensity: *mut f64,
    out_distance: *mut f64,
) -> i32 {
    if out_intensity.is_null() || out_distance.is_null() {
        return 2;
    }
    let st: Option<([f64; 3], [f64; 3], [[f64; 3]; 3])> = if stats.is_null() {
        None
    } else {
        let s = std::slice::from_raw_parts(stats, 15);
        let mean = [s[0], s[1], s[2]];
        let std = [s[3], s[4], s[5]];
        let mut rinv = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rinv[i][j] = s[6 + i * 3 + j];
            }
        }
        Some((mean, std, rinv))
    };
    let fgo = if use_fg != 0 { Some(fg) } else { None };
    let borrowed = st.as_ref().map(|(m, sd, r)| (m as *const [f64; 3], sd as *const [f64; 3], r as *const [[f64; 3]; 3]));
    let (inten, dist) = match borrowed {
        Some((m, sd, r)) => ekman_scores(
            valence,
            arousal,
            dominance,
            fgo,
            Some((&*m, &*sd, &*r)),
        ),
        None => ekman_scores(valence, arousal, dominance, fgo, None),
    };
    for k in 0..8 {
        *out_intensity.add(k) = inten[k];
        *out_distance.add(k) = dist[k];
    }
    0
}
