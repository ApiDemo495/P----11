//! F01–F44 — the full formula engine in f64 (Part-6, deep rebuild).
//!
//! Exact transcriptions of `app/formulas/f01_f10.py`, `f11_f20.py`,
//! `f22_f31.py`, `f32_f35.py`, `f36_f44.py` plus the F21/F28/F29/F30
//! pipeline columns (uniform-prior CCI core → ARC → DLP → PCV), so every
//! one of the 44 registry ids has a native column in one batched FFI call.
//!
//! Inputs are marshalled by `p11_fast_core.formulas_batch` (thin adapter):
//! per-bar window slices (flat + offsets), GRC ring append streams, and the
//! history-derived inputs (streaks, volatility clusters, regime labels and
//! durations, funding, cross-asset series, book rings, per-bar scalars).
//! The Python side keeps ONLY orchestration (GRC cadence, ring appends,
//! registry ordering); all arithmetic runs here.
//!
//! Outputs: `raw[n*44]` (pre-reversal formula values) and `z[n*44]`
//! (rolling z-score of the SIGN-REVERSED series — the "signed signal").
//! NaN/Inf are forced to 0.0 on the way out (zero-NaN gate).

use std::collections::VecDeque;

pub const NF: usize = 44;
/// Measured sign reversals (app/formulas/__init__.SIGN_REVERSALS).
pub const SIGN_REVERSALS: [i32; NF + 1] = {
    let mut s = [1i32; NF + 1];
    s[4] = -1;
    s[13] = -1;
    s[22] = -1;
    s
};

// ── ring maxlens (app/config.py) ────────────────────────────────────
pub const HIST_GAMMA_MAX: usize = 500;
pub const HIST_IRECENT_MAX: usize = 200;
pub const HIST_SS: usize = 100;
pub const HIST_CWP: usize = 200;
pub const HIST_TAU: usize = 300;
pub const HIST_IDIV: usize = 300;
pub const HIST_SA: usize = 300;
pub const HIST_STD_R: usize = 200;
pub const HIST_R_ANOMALY: usize = 200;

const EPS: f64 = 1e-12;

// ── helpers (app/formulas/_helpers.py, exact semantics) ─────────────
#[inline(always)]
pub fn sign(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}
#[inline(always)]
fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}
#[inline(always)]
fn std_pop(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let m = mean(xs);
    (xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64).sqrt()
}
fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    let mid = n / 2;
    if n % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}
fn skewness(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 3 {
        return 0.0;
    }
    let m = mean(xs);
    let m2 = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64;
    if m2 <= 1e-30 {
        return 0.0;
    }
    let m3 = xs.iter().map(|x| (x - m).powi(3)).sum::<f64>() / n as f64;
    m3 / m2.powf(1.5)
}
fn excess_kurtosis(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 4 {
        return 0.0;
    }
    let m = mean(xs);
    let m2 = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64;
    if m2 <= 1e-30 {
        return 0.0;
    }
    let m4 = xs.iter().map(|x| (x - m).powi(4)).sum::<f64>() / n as f64;
    m4 / (m2 * m2) - 3.0
}
#[allow(dead_code)]
fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 3 {
        return 0.0;
    }
    let x = &x[x.len() - n..];
    let y = &y[y.len() - n..];
    let mx = mean(x);
    let my = mean(y);
    let sx = (x.iter().map(|a| (a - mx) * (a - mx)).sum::<f64>()).sqrt();
    let sy = (y.iter().map(|a| (a - my) * (a - my)).sum::<f64>()).sqrt();
    if sx <= 1e-30 || sy <= 1e-30 {
        return 0.0;
    }
    let cov = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>() / n as f64;
    (cov / (sx * sy)).max(-1.0).min(1.0)
}
fn linear_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let mx = mean(xs);
    let my = mean(ys);
    let den = xs.iter().map(|a| (a - mx) * (a - mx)).sum::<f64>();
    if den <= 1e-30 {
        return 0.0;
    }
    xs.iter()
        .zip(ys)
        .map(|(a, b)| (a - mx) * (b - my))
        .sum::<f64>()
        / den
}
fn ema(values: &[f64], period: usize) -> Vec<f64> {
    if values.is_empty() {
        return vec![];
    }
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut out = Vec::with_capacity(values.len());
    out.push(values[0]);
    for &v in &values[1..] {
        out.push(alpha * v + (1.0 - alpha) * out[out.len() - 1]);
    }
    out
}
fn pct_returns(prices: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(prices.len().saturating_sub(1));
    for i in 1..prices.len() {
        let prev = prices[i - 1];
        out.push(if prev.abs() > 1e-30 {
            (prices[i] - prev) / prev
        } else {
            0.0
        });
    }
    out
}
fn abs_changes(prices: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(prices.len().saturating_sub(1));
    for i in 1..prices.len() {
        out.push(prices[i] - prices[i - 1]);
    }
    out
}
#[inline(always)]
fn safe_tanh(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x.is_infinite() {
        if x > 0.0 {
            1.0
        } else {
            -1.0
        }
    } else {
        x.tanh()
    }
}
#[inline(always)]
fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

// ── GRC ring (app/history.py Ring, exact) ───────────────────────────
#[derive(Clone, Default)]
pub struct Ring {
    maxlen: usize,
    q: Vec<f64>,
}
impl Ring {
    fn new(maxlen: usize) -> Self {
        Ring { maxlen, q: Vec::new() }
    }
    fn push(&mut self, v: f64) {
        if self.maxlen > 0 && self.q.len() >= self.maxlen {
            self.q.remove(0);
        }
        self.q.push(v);
    }
    fn len(&self) -> usize {
        self.q.len()
    }
    /// contiguous view for the batch marshalling
    pub fn q_vec(&self) -> &[f64] {
        &self.q
    }
    fn vmax(&self) -> f64 {
        self.q.iter().fold(0.0f64, |a, &v| a.max(v.abs()))
    }
    fn mean(&self) -> f64 {
        if self.q.is_empty() {
            0.0
        } else {
            self.q.iter().sum::<f64>() / self.q.len() as f64
        }
    }
    fn std(&self) -> f64 {
        let n = self.q.len();
        if n < 2 {
            return 0.0;
        }
        let m = self.mean();
        (self.q.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n as f64).sqrt()
    }
    fn median(&self) -> f64 {
        if self.q.is_empty() {
            return 0.0;
        }
        let mut s: Vec<f64> = self.q.iter().copied().collect();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        let mid = n / 2;
        if n % 2 == 1 {
            s[mid]
        } else {
            0.5 * (s[mid - 1] + s[mid])
        }
    }
}

pub const RING_MAXLENS: [usize; 9] = [
    HIST_GAMMA_MAX,
    HIST_IRECENT_MAX,
    HIST_SS,
    HIST_CWP,
    HIST_TAU,
    HIST_IDIV,
    HIST_SA,
    HIST_STD_R,
    HIST_R_ANOMALY,
];

/// Per-bar view of every input a formula can read.
pub struct BarIn<'a> {
    pub p: &'a [f64],
    pub v: &'a [f64],
    pub t: &'a [f64],
    pub o: &'a [f64],
    pub h: &'a [f64],
    pub l: &'a [f64],
    pub w: i64,
    pub rings: [&'a [f64]; 9], // ring CONTENTS at this bar (gamma,irecent,ss,cwp,tau,idiv,sa,std_r,ranom)
    pub streak_n: &'a [i64],
    pub streak_lam: &'a [f64],
    pub vol_dur: &'a [f64],
    pub vol_gap: &'a [f64],
    pub regime_lab: &'a [i64],
    pub regime_dur: [&'a [f64]; 5], // trending, volatile_trending, volatile_ranging, calm_ranging, transitional
    pub funding: &'a [f64],         // empty = None
    pub others_t: &'a [f64],        // concatenated pairs (see others_seg)
    pub others_px: &'a [f64],
    pub others_seg: &'a [i64],      // lengths of each other-series within this bar
    pub book_dbi: &'a [f64],
    pub book_dev: &'a [f64],
    pub book_lam: &'a [f64],
    pub liq_flow: f64, // NaN = absent
    pub brain: f64,
    pub conf: f64, // NaN = None
    pub ofti: f64,
    pub rt_bps: f64,
    pub prev_emo4: f64, // NaN = absent (E4 cascade depletion cross-pass)
    pub news_pol: f64,
    pub news_count: i64,
    pub news_ts: f64,
    pub news_tier: f64,
    pub herd_corr: f64, // NaN = absent
    pub trade_sizes: &'a [f64],
    pub peer_flat: &'a [f64],
    pub peer_off: &'a [i64],
}

impl<'a> BarIn<'a> {
    fn weff(&self) -> usize {
        self.p.len().saturating_sub(1)
    }
    fn candles(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.p.len();
        if self.o.len() == n && self.h.len() == n && self.l.len() == n {
            return (self.o.to_vec(), self.h.to_vec(), self.l.to_vec());
        }
        let mut o = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        let mut lo = Vec::with_capacity(n);
        if n == 0 {
            return (o, hi, lo);
        }
        o.push(self.p[0]);
        for i in 1..n {
            o.push(self.p[i - 1]);
        }
        for i in 0..n {
            hi.push(self.p[i].max(o[i]));
            lo.push(self.p[i].min(o[i]));
        }
        (o, hi, lo)
    }
    fn ring_of(&self, i: usize) -> Ring {
        // reconstruct a Ring view from the flat contents (maxlen from table)
        let mut r = Ring::new(RING_MAXLENS[i]);
        for &x in self.rings[i] {
            r.push(x);
        }
        r
    }
}

// regime label ids (history._REGIME_MAP / regime.classify_regime)
fn regime_id(name: &str) -> usize {
    match name {
        "trending" => 0,
        "volatile_trending" => 1,
        "volatile_ranging" => 2,
        "calm_ranging" => 3,
        _ => 4, // transitional
    }
}

fn classify_regime(trend_strength: f64, volatility_level: f64) -> &'static str {
    if trend_strength > 0.12 {
        if volatility_level > 1.5 {
            "volatile_trending"
        } else {
            "trending"
        }
    } else if volatility_level > 1.6 {
        "volatile_ranging"
    } else if volatility_level <= 0.75 {
        "calm_ranging"
    } else if trend_strength < 0.04 {
        "calm_ranging"
    } else {
        "transitional"
    }
}

/// Rolling z-score of `signed` over `z_win` (min 8 samples else 0).
fn rolling_z(series: &[f64], z_win: usize) -> Vec<f64> {
    let n = series.len();
    let mut out = vec![0.0f64; n];
    let win = z_win.max(8);
    for i in 0..n {
        let start = (i + 1).saturating_sub(win);
        let seg = &series[start..=i];
        if seg.len() < 8 {
            out[i] = 0.0;
            continue;
        }
        let m = mean(seg);
        let s = std_pop(seg);
        out[i] = if s > 1e-15 {
            (series[i] - m) / s
        } else {
            0.0
        };
        if !out[i].is_finite() {
            out[i] = 0.0;
        }
    }
    out
}

/// Compute the 44 raw formula columns for ONE bar snapshot.
/// Column index = fid-1. NaN/Inf already guarded per formula; final sweep
/// enforces finiteness.
pub fn compute_at(b: &BarIn) -> [f64; NF] {
    let mut out = [0.0f64; NF];
    out[0] = f01(b);
    out[1] = f02(b);
    out[2] = f03(b);
    out[3] = f04(b);
    out[4] = f05(b);
    out[5] = f06(b);
    out[6] = f07(b);
    out[7] = f08(b);
    out[8] = f09(b);
    out[9] = f10(b);
    out[10] = f11(b);
    out[11] = f12(b);
    out[12] = f13(b);
    out[13] = f14(b);
    out[14] = f15(b);
    out[15] = f16(b);
    out[16] = f17(b);
    out[17] = f18(b);
    out[18] = f19(b);
    out[19] = f20(b);
    out[21] = f22(b);
    out[22] = f23(b);
    out[23] = f24(b);
    out[24] = f25(b);
    out[25] = f26(b);
    out[26] = f27(b);
    out[30] = f31(b);
    out[31] = f32(b);
    out[32] = f33(b);
    out[33] = f34(b);
    out[34] = f35(b);
    out[35] = f36(b);
    out[36] = f37(b);
    out[37] = f38(b);
    out[38] = f39(b);
    out[39] = f40(b);
    out[40] = f41(b);
    out[41] = f42(b);
    out[42] = f43(b);
    out[43] = f44(b);
    // F21 → F28 → F29 → F30 pipeline LAST: the CCI core aggregates the
    // bounded signal columns above, then ARC/DLP/PCV consume it.
    let cci = f21_cci(&out);
    out[20] = cci;
    let (arc, _ratio) = f28_arc(b, cci);
    out[27] = arc;
    out[28] = f29_dlp(b, cci, arc);
    out[29] = f30_pcv(b, cci);
    for x in out.iter_mut() {
        if !x.is_finite() {
            *x = 0.0;
        }
    }
    out
}

// ═══════════════════════ F01 – F10 ═══════════════════════

fn f01(b: &BarIn) -> f64 {
    // RPIC — windowed path-identity vectors (numpy-free, O(n·L))
    let w_eff = b.weff();
    if w_eff < 15 {
        return 0.0;
    }
    let p = b.p;
    let w = b.w.max(0) as usize;
    let l = (3f64).max((w / 5) as f64).min(w as f64) as usize;
    let n_pts = p.len();
    if n_pts < l + 1 || l < 1 {
        return 0.0;
    }
    let n_win = n_pts - l + 1;
    if n_win < 2 {
        return 0.0;
    }
    // rolling sums of |diff|
    let mut abs_cum = vec![0.0f64; n_pts];
    for i in 1..n_pts {
        abs_cum[i] = abs_cum[i - 1] + (p[i] - p[i - 1]).abs();
    }
    let seg = l - 1;
    // sliding max/min with FIRST index (monotonic deque, matches numpy argmax)
    let slide = |want_max: bool| -> (Vec<f64>, Vec<i64>) {
        let mut out_v = vec![0.0f64; n_win];
        let mut out_i = vec![0i64; n_win];
        let mut dq: VecDeque<usize> = VecDeque::new();
        for i in 0..n_pts {
            while let Some(&last) = dq.back() {
                let pop = if want_max {
                    p[last] <= p[i]
                } else {
                    p[last] >= p[i]
                };
                if pop {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(i);
            if dq.front().copied().unwrap_or(0) + seg < i {
                dq.pop_front();
            }
            if i >= seg {
                let j = i - seg;
                let head = dq.front().copied().unwrap_or(0);
                out_v[j] = p[head];
                out_i[j] = (head - j) as i64;
            }
        }
        (out_v, out_i)
    };
    let (hi, hi_i) = slide(true);
    let (lo, lo_i) = slide(false);
    // direction flips
    let mut flip_cum = vec![0i64; n_pts];
    for i in 2..n_pts {
        let s0 = sign(p[i - 1] - p[i - 2]);
        let s1 = sign(p[i] - p[i - 1]);
        let fl = if s0 != 0 && s1 != 0 && s0 != s1 { 1 } else { 0 };
        flip_cum[i] = flip_cum[i - 1] + fl;
    }
    // PIVs
    let mut piv: Vec<[f64; 6]> = Vec::with_capacity(n_win);
    for j in 0..n_win {
        let first = p[j];
        let net = p[j + seg] - first;
        let dir_changes = (flip_cum[j + seg] - flip_cum[j]).max(0) as f64;
        let sum_abs = abs_cum[j + seg] - abs_cum[j];
        piv.push([
            net / (if first.abs() > EPS { first } else { EPS }),
            hi[j] - lo[j],
            dir_changes / l as f64,
            hi_i[j] as f64 / l as f64,
            lo_i[j] as f64 / l as f64,
            sum_abs / (net.abs() + EPS),
        ]);
    }
    let n_piv = piv.len();
    if n_piv < 2 {
        return 0.0;
    }
    // average pairwise Euclidean distance
    let mut total = 0.0f64;
    for i in 0..n_piv {
        for j in (i + 1)..n_piv {
            let mut d2 = 0.0f64;
            for k in 0..6 {
                let d = piv[i][k] - piv[j][k];
                d2 += d * d;
            }
            total += d2.sqrt();
        }
    }
    let gamma = 2.0 * total / (n_piv as f64 * (n_piv as f64 - 1.0));
    let g_hist = b.ring_of(0);
    let mut g_max = g_hist.vmax();
    if g_max <= EPS {
        g_max = (gamma * 1.35).max(EPS);
    }
    let ratio = if g_max > EPS {
        clamp(gamma / g_max, 0.0, 1.0)
    } else {
        1.0
    };
    let quarter_start = ((n_pts - 1) as f64 * 0.75) as usize;
    let recent = if quarter_start < n_piv {
        &piv[quarter_start..]
    } else {
        &piv[..]
    };
    let s: f64 = recent.iter().map(|r| r[0]).sum();
    let d_bias = sign(s);
    let d_collapse = d_bias as f64 * (1.0 - ratio);
    safe_tanh(ratio * d_collapse)
}

fn f02(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 16 {
        return 0.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let n = r.len();
    let mut cd = Vec::with_capacity(n);
    let mut acc = 0.0;
    for &v in &r {
        acc += v;
        cd.push(acc);
    }
    let diffs: Vec<f64> = cd.windows(2).map(|w| w[1] - w[0]).collect();
    let threshold = 0.3 * std_pop(&diffs);
    let mut inversions = vec![0i32; cd.len()];
    for k in 2..cd.len() {
        let d_now = cd[k] - cd[k - 1];
        let d_prev = cd[k - 1] - cd[k - 2];
        if sign(d_now) != sign(d_prev) && d_now.abs() > threshold {
            inversions[k] = 1;
        }
    }
    let q = (n / 4).max(1);
    let q0: i64 = inversions.iter().take(q).map(|&x| x as i64).sum();
    let q1: i64 = inversions.iter().skip(q).take(q).map(|&x| x as i64).sum();
    let q2: i64 = inversions.iter().skip(2 * q).take(q).map(|&x| x as i64).sum();
    let q3: i64 = inversions.iter().skip(3 * q).map(|&x| x as i64).sum();
    let i_recent = q3 as f64;
    let i_baseline = (q0 + q1 + q2) as f64 / 3.0;
    let quarters = [q0 as f64, q1 as f64, q2 as f64, q3 as f64];
    let mut sigma_i = std_pop(&quarters);
    if sigma_i < 1e-9 {
        sigma_i = 1.0;
    }
    let cd_t = *cd.last().unwrap_or(&0.0);
    let i_hist = b.ring_of(1);
    let i_max = i_hist.vmax();
    let phi = sign(cd_t) as f64 * (1.0 - i_recent / (i_max + 1.0));
    safe_tanh((i_recent - i_baseline) / sigma_i * phi)
}

fn f03(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 10 {
        return 0.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let t_last = p.len() - 1;
    let runs = |up: bool| -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < r.len() {
            let in_run = if up { r[i] >= 0.0 } else { r[i] <= 0.0 };
            if !in_run {
                i += 1;
                continue;
            }
            let mut j = i;
            while j + 1 < r.len() {
                let ok = if up { r[j + 1] >= 0.0 } else { r[j + 1] <= 0.0 };
                if !ok {
                    break;
                }
                j += 1;
            }
            let p_start = p[i];
            let distance = if up { p[j + 1] - p[i] } else { p[i] - p[j + 1] };
            let energy: f64 = r[i..=j].iter().map(|v| v * v).sum();
            let eff = distance / (energy * p_start + EPS);
            let weight = (-0.1 * (t_last - (j + 1)) as f64).exp();
            out.push((eff, weight));
            i = j + 2;
        }
        out
    };
    let weighted = |effs: &[(f64, f64)]| -> f64 {
        if effs.is_empty() {
            return 0.0;
        }
        let wsum: f64 = effs.iter().map(|(_, w)| w).sum();
        if wsum <= EPS {
            return 0.0;
        }
        effs.iter().map(|(e, w)| e * w).sum::<f64>() / wsum
    };
    let eta_up = weighted(&runs(true));
    let eta_down = weighted(&runs(false));
    let direction = sign(p[p.len() - 1] - p[0]);
    safe_tanh((eta_up - eta_down) * direction as f64)
}

fn f04(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 5 {
        return 0.0;
    }
    let p = b.p;
    let changes = abs_changes(p);
    let atr = changes.iter().map(|c| c.abs()).sum::<f64>() / changes.len() as f64;
    let mu = (p[p.len() - 1] - p[0]) / w_eff as f64;
    let sigma = std_pop(&changes);
    let eps2 = (sigma / (10.0 * w_eff as f64)).max(1e-15);
    let bull_target = p[p.len() - 1] + atr;
    let bear_target = p[p.len() - 1] - atr;
    let e_bull = (bull_target - p[p.len() - 1]).abs() / mu.max(eps2);
    let e_bear = (bear_target - p[p.len() - 1]).abs() / (-mu).max(eps2);
    safe_tanh((e_bear - e_bull) / (e_bear + e_bull + EPS))
}

const FIB_SCALES: [usize; 7] = [1, 2, 3, 5, 8, 13, 21];

fn f05(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 10 {
        return 0.0;
    }
    let p = b.p;
    let mut scales: Vec<usize> = vec![];
    let mut kappas: Vec<f64> = vec![];
    let mut returns_at: Vec<(usize, Vec<f64>)> = vec![];
    for &s in FIB_SCALES.iter() {
        if s > w_eff {
            continue;
        }
        let rs: Vec<f64> = (s..p.len())
            .filter(|&i| p[i - s].abs() > EPS)
            .map(|i| (p[i] - p[i - s]) / p[i - s])
            .collect();
        if rs.len() < 6 {
            continue;
        }
        scales.push(s);
        kappas.push(excess_kurtosis(&rs));
        returns_at.push((s, rs));
    }
    if scales.len() < 2 {
        return 0.0;
    }
    let xs: Vec<f64> = scales.iter().map(|&s| s as f64).collect();
    let gradient = linear_slope(&xs, &kappas);
    let target_w = (b.w / 10).max(1) as usize;
    let s_target = *scales
        .iter()
        .min_by_key(|&&s| (s as i64 - target_w as i64).abs())
        .unwrap_or(&scales[0]);
    let skew_t = returns_at
        .iter()
        .find(|(s, _)| *s == s_target)
        .map(|(_, rs)| skewness(rs))
        .unwrap_or(0.0);
    safe_tanh(gradient * sign(skew_t) as f64)
}

fn f06(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 20 {
        return 0.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let m = 5usize;
    let seg_len = r.len() / m;
    if seg_len < 3 {
        return 0.0;
    }
    let pos_frac = |xs: &[f64]| -> f64 {
        xs.iter().filter(|&&v| v > 0.0).count() as f64 / xs.len() as f64
    };
    let whole = [mean(&r), std_pop(&r), skewness(&r), pos_frac(&r)];
    let mut fingerprints: Vec<[f64; 4]> = Vec::with_capacity(m);
    for mi in 0..m {
        let seg: Vec<f64> = if mi < m - 1 {
            r[mi * seg_len..(mi + 1) * seg_len].to_vec()
        } else {
            r[mi * seg_len..].to_vec()
        };
        let seg = if seg.len() < 3 {
            let take = (r.len() / m).max(3);
            r[r.len() - take..].to_vec()
        } else {
            seg
        };
        fingerprints.push([mean(&seg), std_pop(&seg), skewness(&seg), pos_frac(&seg)]);
    }
    let mut devs: Vec<Vec<f64>> = Vec::with_capacity(m);
    for fp in fingerprints.iter() {
        let mut normed = Vec::with_capacity(4);
        for k in 0..4 {
            let base = if whole[k].abs() > EPS { whole[k] } else { EPS };
            normed.push(clamp(fp[k] / base, -50.0, 50.0));
        }
        devs.push(normed);
    }
    let dists: Vec<f64> = devs
        .iter()
        .map(|d| d.iter().map(|v| (v - 1.0) * (v - 1.0)).sum::<f64>().sqrt())
        .collect();
    let ss_current = 1.0 / (1.0 + mean(&dists));
    let ss_hist = b.ring_of(2);
    if ss_hist.len() < 2 {
        return 0.0;
    }
    let ss_baseline = ss_hist.mean();
    let mut sigma_ss = ss_hist.std();
    if sigma_ss < 1e-9 {
        sigma_ss = 1e-9;
    }
    let mut m_star = 0usize;
    for i in 1..m {
        if dists[i] > dists[m_star] {
            m_star = i;
        }
    }
    let d_break = sign(fingerprints[m_star][0]);
    safe_tanh((ss_baseline - ss_current) / sigma_ss * d_break as f64)
}

fn f07(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 8 {
        return 0.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let delta = (w_eff / 8).max(3);
    let cwp_at = |end_idx: i64| -> f64 {
        if end_idx < 0 || end_idx as usize >= r.len() {
            return 0.0;
        }
        let e = end_idx as usize;
        let s = sign(r[e]);
        if s == 0 {
            return 0.0;
        }
        let mut l = 0i64;
        let mut i = e as i64;
        while i >= 0 && sign(r[i as usize]) == s {
            l += 1;
            i -= 1;
        }
        if l == 0 {
            return 0.0;
        }
        let mut acc = 0.0;
        for k in 0..l {
            let val = r[e - k as usize];
            let weight = (l - k) as f64 / l as f64;
            acc += val * weight;
        }
        s as f64 * acc
    };
    let cur = cwp_at((r.len() - 1) as i64);
    let prev = cwp_at(r.len() as i64 - 1 - delta as i64);
    let sigma_hist = b.ring_of(3);
    if sigma_hist.len() < 5 {
        return 0.0;
    }
    let sigma = sigma_hist.std();
    if sigma < 1e-12 {
        return 0.0;
    }
    let _ = prev;
    // Python computes prev but the shipped formula uses (cur - prev)
    safe_tanh((cur - prev) / sigma)
}

fn f08(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 5 {
        return 0.0;
    }
    let p = b.p;
    let v = b.v;
    let pv: f64 = p.iter().zip(v.iter()).map(|(a, c)| a * c).sum();
    let vv: f64 = v.iter().sum();
    let vwap = if vv.abs() < EPS { mean(p) } else { pv / vv };
    let mut above_mass = 0.0;
    let mut below_mass = 0.0;
    let mut above_n = 0.0;
    let mut below_n = 0.0;
    for i in 1..p.len() {
        let vi = if i < v.len() { v[i].abs() } else { 0.0 };
        if p[i] > vwap {
            above_mass += vi;
            above_n += 1.0;
        } else if p[i] < vwap {
            below_mass += vi;
            below_n += 1.0;
        }
    }
    if above_n == 0.0 || below_n == 0.0 {
        return 0.0;
    }
    let rho_above = above_mass / above_n;
    let rho_below = below_mass / below_n;
    let denom = rho_above + rho_below;
    if denom < EPS {
        return 0.0;
    }
    safe_tanh(2.0 * (rho_above - rho_below) / denom)
}

fn f09(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 12 {
        return 0.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let n = r.len();
    let r_mean = mean(&r);
    let denom: f64 = r.iter().map(|v| (v - r_mean) * (v - r_mean)).sum();
    if denom < 1e-30 {
        return 0.0;
    }
    let mut l_max = (n / 3).max(1);
    l_max = l_max.min(n.saturating_sub(2));
    if l_max < 1 {
        return 0.0;
    }
    let mut acf = Vec::with_capacity(l_max);
    for k in 1..=l_max {
        let mut num = 0.0;
        for i in 0..(n - k) {
            num += (r[i] - r_mean) * (r[i + k] - r_mean);
        }
        acf.push(num / denom);
    }
    if acf.is_empty() {
        return 0.0;
    }
    let rho1 = acf[0];
    let threshold = 0.5 * rho1.abs();
    let mut tau_half = l_max as f64;
    if rho1.abs() > EPS {
        for (idx, &val) in acf.iter().enumerate() {
            if val.abs() < threshold {
                tau_half = (idx + 1) as f64;
                break;
            }
        }
    }
    let tau_hist = b.ring_of(4);
    if tau_hist.len() < 5 {
        return 0.0;
    }
    let tau_base = tau_hist.median();
    if tau_base <= 0.0 {
        return 0.0;
    }
    safe_tanh((tau_half - tau_base) / tau_base * sign(rho1) as f64)
}

fn f10(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 8 {
        return 0.0;
    }
    let p = b.p;
    let v = b.v;
    let last = p.len() - 1;
    let p_range = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - p.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut cum_v = Vec::with_capacity(v.len());
    let mut acc = 0.0;
    for &x in v {
        acc += x;
        cum_v.push(acc);
    }
    if cum_v.is_empty() {
        return 0.0;
    }
    let v_total = *cum_v.last().unwrap() - cum_v[0];
    let mut i_div = 0.0;
    for k in 1..p.len() {
        let np_k = (p[k] - p[0]) / (p_range + EPS);
        let nv_k = (cum_v[k] - cum_v[0]) / (v_total + EPS);
        let div = np_k - nv_k;
        let r_sign = sign(p[k] - p[k - 1]);
        let recency = 1.0 / (1.0 + (last - k) as f64 / (w_eff as f64).max(1.0));
        i_div += div * r_sign as f64 * recency;
    }
    let idiv_hist = b.ring_of(5);
    let i_max = idiv_hist.vmax().max(i_div.abs()).max(EPS);
    safe_tanh(i_div / i_max)
}

// ═══════════════════════ F11 – F20 ═══════════════════════

fn f11(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 14 {
        return 0.0;
    }
    let p = b.p;
    let granularities = [1usize, 2, 5, 8, 13];
    let mut mu: Vec<(usize, f64)> = Vec::with_capacity(5);
    for &g in granularities.iter() {
        if g >= p.len() {
            return 0.0;
        }
        let rs: Vec<f64> = (g..p.len())
            .filter(|&i| p[i - g].abs() > EPS)
            .map(|i| (p[i] - p[i - g]) / p[i - g])
            .collect();
        if rs.is_empty() {
            return 0.0;
        }
        mu.push((g, mean(&rs)));
    }
    let mut total = 0.0;
    let mut pairs = 0;
    for ai in 0..mu.len() {
        for bi in (ai + 1)..mu.len() {
            let ma = mu[ai].1;
            let mb = mu[bi].1;
            let lo = ma.abs().min(mb.abs());
            let hi = ma.abs().max(mb.abs());
            total += sign(ma) as f64 * sign(mb) as f64 * (lo / (hi + EPS));
            pairs += 1;
        }
    }
    if pairs == 0 {
        return 0.0;
    }
    clamp(total / pairs as f64, -1.0, 1.0)
}

fn f12(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 8 {
        return 0.0;
    }
    let p = b.p;
    let v = b.v;
    let w = b.w.max(0) as usize;
    let base_alpha = 2.0 / (w as f64 + 1.0);
    let first_len = p.len().min(w);
    if first_len == 0 {
        return 0.0;
    }
    let first = &p[..first_len];
    let first_v = &v[..first_len.min(v.len())];
    let v_sum: f64 = first_v.iter().sum();
    let mut e_prev = if v_sum > EPS {
        first.iter().zip(first_v.iter()).map(|(a, c)| a * c).sum::<f64>() / v_sum
    } else {
        first[0]
    };
    let mut equilibria = Vec::with_capacity(p.len());
    equilibria.push(e_prev);
    for i in 1..p.len() {
        let dev = p[i] - e_prev;
        let start = i + 1 - w.min(i + 1);
        let seg_v = &v[start..=i.min(v.len() - 1)];
        let avg_vol = mean(seg_v);
        let v_up = if p[i] > p[i - 1] { v[i.min(v.len() - 1)] } else { 0.0 };
        let v_dn = if p[i] < p[i - 1] { v[i.min(v.len() - 1)] } else { 0.0 };
        let r_up = if avg_vol > EPS { v_up / avg_vol } else { 0.0 };
        let r_dn = if avg_vol > EPS { v_dn / avg_vol } else { 0.0 };
        let a_up = clamp(base_alpha * (1.0 + r_up), 0.0, 1.0);
        let a_dn = clamp(base_alpha * (1.0 + r_dn), 0.0, 1.0);
        let e_new = e_prev + a_up * dev.max(0.0) + a_dn * dev.min(0.0);
        equilibria.push(e_new);
        e_prev = e_new;
    }
    let e_now = *equilibria.last().unwrap();
    let take = w.min(p.len());
    let pts_p = &p[p.len() - take..];
    let pts_e = &equilibria[equilibria.len() - take..];
    let above: Vec<f64> = pts_p
        .iter()
        .zip(pts_e.iter())
        .filter(|(pp, ee)| pp > ee)
        .map(|(pp, ee)| (pp - ee) * (pp - ee))
        .collect();
    let below: Vec<f64> = pts_p
        .iter()
        .zip(pts_e.iter())
        .filter(|(pp, ee)| pp < ee)
        .map(|(pp, ee)| (pp - ee) * (pp - ee))
        .collect();
    let sigma_above = if above.is_empty() { 0.0 } else { mean(&above).sqrt() };
    let sigma_below = if below.is_empty() { 0.0 } else { mean(&below).sqrt() };
    let u_band = e_now + 2.0 * sigma_above;
    let l_band = e_now - 2.0 * sigma_below;
    safe_tanh((p[p.len() - 1] - e_now) / (u_band - l_band + EPS))
}

fn f13(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 8 {
        return 0.0;
    }
    let p = b.p;
    let v = b.v;
    let r = pct_returns(p);
    let n = r.len();
    let half = w_eff / 2;
    let back = half.min(p.len() - 1);
    let dir_ = sign(p[p.len() - 1] - p[p.len() - 1 - back]);
    if dir_ == 0 {
        return 0.0;
    }
    let mut mass = 0.0;
    let mut vel_num = 0.0;
    let mut vel_den = 0.0;
    let mut counter = 0.0;
    for i in 0..n {
        let idx = n - 1 - i;
        let decay = (-0.05 * i as f64).exp();
        let vv = if idx + 1 < v.len() { v[idx + 1] } else { v[idx.min(v.len() - 1)] };
        let rv = r[idx];
        let s = sign(rv);
        if s == dir_ {
            mass += vv * decay;
            vel_num += rv.abs() * decay;
            vel_den += decay;
        } else {
            counter += vv * rv.abs() * decay;
        }
    }
    let v_dir = if vel_den > EPS { dir_ as f64 * (vel_num / vel_den) } else { 0.0 };
    counter += EPS;
    safe_tanh(mass * v_dir / counter)
}

fn f14(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 10 {
        return 0.0;
    }
    let r = pct_returns(b.p);
    if r.len() < 8 {
        return 0.0;
    }
    let abs_r: Vec<f64> = r.iter().map(|v| v.abs()).collect();
    let med = median(&abs_r);
    if med <= EPS {
        return 0.0;
    }
    let sig: Vec<(usize, f64)> = r
        .iter()
        .enumerate()
        .filter(|(i, _)| abs_r[*i] > 1.5 * med)
        .map(|(i, &rv)| (i, rv))
        .collect();
    let n_sig = sig.len();
    if n_sig == 0 {
        return 0.0;
    }
    let bb = (w_eff / 10).max(4);
    let mut counts = vec![0usize; bb];
    let mut bin_returns: Vec<Vec<f64>> = vec![vec![]; bb];
    for (i, rv) in sig {
        let bidx = ((i as f64 / r.len() as f64) * bb as f64) as usize;
        let bidx = bidx.min(bb - 1);
        counts[bidx] += 1;
        bin_returns[bidx].push(rv);
    }
    let mut h_sig = 0.0;
    for &c in counts.iter() {
        if c > 0 {
            let pp = c as f64 / n_sig as f64;
            h_sig -= pp * (pp + EPS).log2();
        }
    }
    let h_max = (bb as f64).log2();
    if h_max <= EPS {
        return 0.0;
    }
    let mut best_bin = 0usize;
    for i in 1..bb {
        if counts[i] > counts[best_bin] {
            best_bin = i;
        }
    }
    let r_conc = mean(&bin_returns[best_bin]);
    clamp((h_max - h_sig) / h_max, 0.0, 1.0) * sign(r_conc) as f64
}

fn f15(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 12 {
        return 0.0;
    }
    let p = b.p;
    let changes = abs_changes(p);
    let atr = mean(&changes.iter().map(|c| c.abs()).collect::<Vec<_>>());
    if atr <= EPS {
        return 0.0;
    }
    let n = p.len();
    let last = n - 1;
    let threshold = 0.5 * atr;
    let mut local_max: Vec<usize> = vec![];
    let mut local_min: Vec<usize> = vec![];
    for i in 1..n.saturating_sub(1) {
        if p[i] > p[i - 1] && p[i] > p[i + 1] {
            local_max.push(i);
        }
        if p[i] < p[i - 1] && p[i] < p[i + 1] {
            local_min.push(i);
        }
    }
    let mut drops: Vec<(f64, f64)> = vec![];
    for &mx in local_max.iter() {
        let nxt = local_min.iter().copied().find(|&m| m > mx);
        let nxt = match nxt {
            Some(x) => x,
            None => continue,
        };
        let drop_size = p[mx] - p[nxt];
        if drop_size <= threshold {
            continue;
        }
        let target = p[nxt] + 0.5 * drop_size;
        let mut recovery_time: Option<usize> = None;
        for k in (nxt + 1)..n {
            if p[k] >= target {
                recovery_time = Some(k - nxt);
                break;
            }
        }
        let recovery_time = recovery_time.unwrap_or_else(|| (last - nxt).max(1));
        let speed = 0.5 * drop_size / (recovery_time + 1) as f64;
        drops.push((speed, (-0.1 * (last - nxt) as f64).exp()));
    }
    let mut gains: Vec<(f64, f64)> = vec![];
    for &mn in local_min.iter() {
        let nxt = local_max.iter().copied().find(|&m| m > mn);
        let nxt = match nxt {
            Some(x) => x,
            None => continue,
        };
        let gain_size = p[nxt] - p[mn];
        if gain_size <= threshold {
            continue;
        }
        let target = p[nxt] - 0.5 * gain_size;
        let mut giveback_time: Option<usize> = None;
        for k in (nxt + 1)..n {
            if p[k] <= target {
                giveback_time = Some(k - nxt);
                break;
            }
        }
        let giveback_time = giveback_time.unwrap_or_else(|| (last - nxt).max(1));
        let speed = 0.5 * gain_size / (giveback_time + 1) as f64;
        gains.push((speed, (-0.1 * (last - nxt) as f64).exp()));
    }
    let wavg = |items: &[(f64, f64)]| -> f64 {
        if items.is_empty() {
            return 0.0;
        }
        let wsum: f64 = items.iter().map(|(_, w)| w).sum();
        if wsum <= EPS {
            return 0.0;
        }
        items.iter().map(|(s, w)| s * w).sum::<f64>() / wsum
    };
    let r_drop = wavg(&drops);
    let r_gain = wavg(&gains);
    safe_tanh((r_drop - r_gain) / (r_drop + r_gain + EPS))
}

fn f16(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 16 {
        return 0.0;
    }
    let p = b.p;
    let last = p.len() - 1;
    let r = pct_returns(p);
    let recent_start = (11usize).max(last.saturating_sub((w_eff / 4).max(1)));
    let mut sa = 0.0;
    let mut surprise_sum = 0.0;
    for k in recent_start..=last {
        if k < 4 {
            continue;
        }
        let mu_local = (p[k - 1] - p[k - 4]) / 3.0;
        let p_pred = p[k - 1] + mu_local;
        let ws_start = (k as i64 - 11).max(0) as usize;
        let window_r = &r[ws_start..(k.saturating_sub(1)).min(r.len())];
        if window_r.len() < 3 {
            continue;
        }
        let sigma_local = (std_pop(window_r) * p[k - 1]).max(EPS);
        let surprise = (p[k] - p_pred) * (p[k] - p_pred) / (sigma_local * sigma_local);
        sa += surprise * (-0.1 * (last - k) as f64).exp();
        surprise_sum += p[k] - p_pred;
    }
    let sa_hist = b.ring_of(6);
    let sa_max = sa_hist.vmax().max(sa).max(EPS);
    let d_surprise = sign(surprise_sum);
    if d_surprise == 0 {
        return 0.0;
    }
    safe_tanh(sa / sa_max * d_surprise as f64)
}

fn f17(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 22 {
        return 0.0;
    }
    let p = b.p;
    let v = b.v;
    let d_p: Vec<f64> = p.windows(2).map(|w| w[1] - w[0]).collect();
    let d_v: Vec<f64> = v.windows(2).map(|w| w[1] - w[0]).collect();
    let v_p = ema(&d_p, 10);
    let a_p = {
        let dv: Vec<f64> = v_p.windows(2).map(|w| w[1] - w[0]).collect();
        ema(&dv, 10)
    };
    let v_v = ema(&d_v, 10);
    let a_v = {
        let dv: Vec<f64> = v_v.windows(2).map(|w| w[1] - w[0]).collect();
        ema(&dv, 10)
    };
    if a_p.is_empty() || a_v.is_empty() {
        return 0.0;
    }
    let v_p_now = *v_p.last().unwrap();
    let a_p_now = *a_p.last().unwrap();
    let a_v_now = *a_v.last().unwrap();
    safe_tanh(
        (a_v_now - a_p_now) / (a_v_now.abs() + a_p_now.abs() + EPS) * sign(v_p_now) as f64,
    )
}

/// F18 streak state (shared with the engine commit path).
pub fn current_streak(b: &BarIn) -> (i32, i64, f64) {
    let w_eff = b.weff();
    if w_eff < 8 {
        return (0, 0, 0.0);
    }
    let span = (w_eff as i64).clamp(8, 30) as usize;
    let take = (span + 1).min(b.p.len());
    let r = pct_returns(&b.p[b.p.len() - take..]);
    if r.is_empty() {
        return (0, 0, 0.0);
    }
    let streak_sign = sign(r[r.len() - 1]);
    if streak_sign == 0 {
        return (0, 0, 0.0);
    }
    let mut magnitudes: Vec<f64> = vec![];
    for &v in r.iter().rev() {
        if sign(v) != streak_sign {
            break;
        }
        magnitudes.push(v.abs());
    }
    magnitudes.reverse();
    let nn = magnitudes.len() as i64;
    if nn < 3 {
        return (streak_sign, nn, 0.0);
    }
    let b_est = magnitudes.iter().cloned().fold(f64::INFINITY, f64::min) * 0.5;
    let xs: Vec<f64> = (1..=nn).map(|i| i as f64).collect();
    let ys: Vec<f64> = magnitudes
        .iter()
        .map(|c| (c - b_est).max(1e-12).ln())
        .collect();
    let slope = linear_slope(&xs, &ys);
    (streak_sign, nn, -slope)
}

/// `hist.lambda_critical` — mean lambda of last ≤50 streaks within ±2 of n.
fn lambda_critical(b: &BarIn, n: i64) -> Option<f64> {
    if b.streak_n.is_empty() {
        return None;
    }
    let mut match_: Vec<f64> = vec![];
    for i in 0..b.streak_n.len() {
        if (b.streak_n[i] - n).abs() <= 2 {
            match_.push(b.streak_lam[i.min(b.streak_lam.len() - 1)]);
        }
    }
    if match_.is_empty() {
        return None;
    }
    let take = match_.len().min(50);
    let w = &match_[match_.len() - take..];
    Some(w.iter().sum::<f64>() / w.len() as f64)
}

fn f18(b: &BarIn) -> f64 {
    let (_sign, nn, lam_current) = current_streak(b);
    if nn < 3 {
        return 0.0;
    }
    let lam_critical = lambda_critical(b, nn).unwrap_or(0.15);
    safe_tanh((lam_current - lam_critical) / (lam_critical.abs() + EPS))
}

fn f19(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 8 || b.others_seg.is_empty() || b.others_seg.iter().all(|&x| x == 0) {
        return 0.0;
    }
    let p = b.p;
    let t = b.t;
    let r_t = pct_returns(p);
    let n = r_t.len();
    let l_max = (w_eff / 4).max(1);
    let rt: Vec<f64> = r_t.iter().rev().copied().collect();
    let mut num_total = 0.0;
    let mut w_total = 0.0;
    // walk the per-bar other-series segments
    let mut base = 0usize;
    for &seg_len in b.others_seg.iter() {
        let seg_len = seg_len.max(0) as usize;
        let times = &b.others_t[base..(base + seg_len).min(b.others_t.len())];
        let prices = &b.others_px[base..(base + seg_len).min(b.others_px.len())];
        base += seg_len;
        if times.len() < 4 || prices.len() != times.len() {
            continue;
        }
        // forward-fill onto the target minute grid (Python dict semantics:
        // exact ts match, else latest prior, else first prior)
        let mut series: Vec<f64> = Vec::with_capacity(t.len());
        let mut last_val: Option<f64> = None;
        let mut broke = false;
        for &ts in t.iter() {
            // exact match
            let mut found = None;
            for i in 0..times.len() {
                if times[i] == ts {
                    found = Some(prices[i]);
                    break;
                }
            }
            if let Some(v) = found {
                last_val = Some(v);
            } else if last_val.is_none() {
                let mut prior = None;
                for i in 0..times.len() {
                    if times[i] <= ts {
                        prior = Some(prices[i]);
                    }
                }
                match prior {
                    Some(v) => last_val = Some(v),
                    None => {
                        broke = true;
                        break;
                    }
                }
            }
            match last_val {
                Some(v) => series.push(v),
                None => {
                    broke = true;
                    break;
                }
            }
        }
        if broke || series.len() != t.len() || series.len() < 4 {
            continue;
        }
        let ra_fwd = pct_returns(&series);
        if ra_fwd.len() != n {
            continue;
        }
        let ra: Vec<f64> = ra_fwd.iter().rev().copied().collect();
        if ra.len() != n {
            continue;
        }
        let denom = (0..n)
            .map(|i| ra[i] * ra[i])
            .sum::<f64>()
            .sqrt()
            * (0..n).map(|i| rt[i] * rt[i]).sum::<f64>().sqrt();
        if denom < EPS {
            continue;
        }
        let mut best_lag = 1usize;
        let mut best_ccf = 0.0f64;
        for lag in 1..=(l_max.min(n.saturating_sub(1))) {
            let mut acc = 0.0;
            for i in 0..(n - lag) {
                acc += ra[lag + i] * rt[i];
            }
            let ccf = acc / denom;
            if ccf.abs() > best_ccf.abs() {
                best_lag = lag;
                best_ccf = ccf;
            }
        }
        let lag_sign = sign(best_ccf);
        let confidence = best_ccf.abs();
        let w = 1.0 / (best_lag + 1) as f64;
        let z = |seq: &[f64], i: usize| -> f64 {
            let vals: Vec<f64> = seq[..n.min(seq.len())].iter().copied().filter(|v| v.is_finite()).collect();
            if vals.len() < 3 {
                return 0.0;
            }
            let mu = mean(&vals);
            let sd = std_pop(&vals);
            if sd <= EPS {
                return 0.0;
            }
            (seq[i] - mu) / sd
        };
        let z_lead = z(&ra, best_lag.min(n - 1));
        let z_self = z(&rt, 0);
        num_total += lag_sign as f64 * confidence * (z_lead - z_self) * w;
        w_total += w;
    }
    if w_total <= EPS {
        return 0.0;
    }
    safe_tanh(num_total / w_total)
}

fn weibull_k_mle(durations: &[f64]) -> f64 {
    if durations.len() < 3 {
        return 1.0;
    }
    let n = durations.len();
    let logs: Vec<f64> = durations.iter().map(|d| d.max(1e-9).ln()).collect();
    let mean_log = mean(&logs);
    let mut k = 1.0;
    for _ in 0..40 {
        let pow_d: Vec<f64> = durations.iter().map(|d| d.powf(k)).collect();
        let s_pow: f64 = pow_d.iter().sum();
        if s_pow <= 0.0 || !s_pow.is_finite() {
            break;
        }
        let weighted: f64 = pow_d.iter().zip(&logs).map(|(p, lg)| p * lg).sum();
        let g = weighted / s_pow - 1.0 / k - mean_log;
        let d_weighted: f64 = pow_d.iter().zip(&logs).map(|(p, lg)| p * lg * lg).sum();
        let d_g = (d_weighted / s_pow - (weighted / s_pow).powi(2)) + 1.0 / (k * k);
        if d_g.abs() < 1e-12 {
            break;
        }
        let step = g / d_g;
        let k_new = clamp(k - step, 0.1, 10.0);
        if (k_new - k).abs() < 1e-6 {
            k = k_new;
            break;
        }
        k = k_new;
    }
    k
}

fn f20(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 12 {
        return 1.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let sd = std_pop(&r);
    let mu = mean(&r);
    let trend_strength = if sd > EPS { (mu / sd).abs() } else { 0.0 };
    let std_hist = b.ring_of(7);
    let vol_baseline = std_hist.median();
    let volatility_level = if vol_baseline > EPS { sd / vol_baseline } else { 1.0 };
    let regime = classify_regime(trend_strength, volatility_level);
    // regime age from GRC labels (each GRC step = 4 minutes)
    let age_grcs: i64 = {
        if b.regime_lab.is_empty() {
            0
        } else {
            let cur = *b.regime_lab.last().unwrap();
            let mut age = 1i64;
            for &lab in b.regime_lab[..b.regime_lab.len() - 1].iter().rev() {
                if lab != cur {
                    break;
                }
                age += 1;
            }
            age
        }
    };
    let regime_age_minutes = age_grcs * 4;
    let rid = regime_id(regime);
    let durations = b.regime_dur[rid];
    let tau = b.w as f64;
    if durations.len() < 3 {
        return 1.0;
    }
    let d_avg = mean(durations);
    let kk = weibull_k_mle(durations);
    let lam = (durations.iter().map(|d| d.powf(kk)).sum::<f64>() / durations.len() as f64)
        .powf(1.0 / kk);
    if lam <= EPS {
        return 1.0;
    }
    let s_age = (-(regime_age_minutes as f64 / lam).powf(kk)).exp();
    let t_remaining = (d_avg * s_age * (d_avg - regime_age_minutes as f64 * (1.0 - s_age))).max(1.0);
    (t_remaining / tau).max(0.0)
}

// ═══════════════ F21 – F30: aggregation + risk pipeline ═══════════════

/// F21 — CCI core: uniform-prior weighted mean of the bounded signal
/// columns (the engine's learned-weight CCI stays in `app/cci.py`; this
/// column is the aggregator CORE the F28→F29→F30 pipeline consumes, and
/// the parity harness feeds the same proxy to Python).
fn f21_cci(raw: &[f64; NF]) -> f64 {
    // bounded signals excluding F20 (multiplier), F21 itself, and the
    // pipeline columns F28-F30 — matches DIRECTIONAL_FORMULAS + core ids
    let mut acc = 0.0;
    let mut n = 0;
    for (i, &v) in raw.iter().enumerate() {
        let fid = i + 1;
        if fid == 20 || fid == 21 || fid == 28 || fid == 29 || fid == 30 {
            continue;
        }
        let sv = v * SIGN_REVERSALS[fid] as f64;
        let sv = clamp(sv, -1.0, 1.0);
        acc += sv;
        n += 1;
    }
    if n == 0 {
        return 0.0;
    }
    let cci = acc / n as f64;
    clamp(cci, -1.0, 1.0)
}

/// F28 — ARC (app/risk.arc_ratio): (arc ∈ [1,3], tp:sl ratio).
fn f28_arc(b: &BarIn, cci_value: f64) -> (f64, f64) {
    if !b.conf.is_nan() && b.conf < 0.35 {
        // CONFIDENCE_FLOOR (app/config) — NO TRADE path returns (1, None)
        return (1.0, f64::NAN);
    }
    let certainty_mult = 1.0 + cci_value.abs();
    // sigma_current = recent return sigma; sigma_baseline = std_r ring median
    let r = pct_returns(b.p);
    let sigma_current = std_pop(&r);
    let std_hist = b.ring_of(7);
    let sigma_baseline = std_hist.median();
    let vol_state = 1.0 / (1.0 + sigma_current / sigma_baseline.max(EPS));
    let brain_agreement = 0.8 + 0.4 * b.brain.clamp(0.0, 1.0);
    let mut arc = 1.5 * certainty_mult * vol_state * brain_agreement;
    arc = clamp(arc, 1.0, 3.0);
    let ratio = if arc < 1.3 {
        1.0
    } else if arc < 2.0 {
        1.5
    } else {
        3.0
    };
    (arc, ratio)
}

/// F29 — DLP (app/risk.dynamic_level_placement): returns the TP price.
fn f29_dlp(b: &BarIn, cci_value: f64, arc: f64) -> f64 {
    let p = b.p;
    if p.is_empty() {
        return 0.0;
    }
    let price = p[p.len() - 1];
    let direction = sign(cci_value);
    let ratio = if arc < 1.3 {
        1.0
    } else if arc < 2.0 {
        1.5
    } else {
        3.0
    };
    let changes = abs_changes(p);
    let atr = if changes.is_empty() {
        price * 1e-4
    } else {
        mean(&changes.iter().map(|c| c.abs()).collect::<Vec<_>>())
    };
    let (below, above) = fractal_boundary_levels(b);
    let drhe = out_drhe(b);
    let ofti = b.ofti;
    let tighten = 1.0;
    let direction = if direction == 0 { 1 } else { direction };
    let atr = if atr <= 0.0 {
        (price * 1e-4).max(1e-4)
    } else {
        atr
    };
    let nearest = |cands: &[f64]| -> Option<f64> {
        cands
            .iter()
            .copied()
            .min_by(|a, bb| {
                (a - price)
                    .abs()
                    .partial_cmp(&(bb - price).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    };
    let raw_tp = atr * ratio;
    let tp_boundary = nearest(if direction > 0 { &above } else { &below });
    let fbps_tp = match tp_boundary {
        None => 1.0,
        Some(tb) => {
            let d = (tb - price).abs();
            if d > 1.05 * raw_tp {
                1.0
            } else if d >= 0.5 * raw_tp {
                0.0
            } else {
                -0.5
            }
        }
    };
    let phi_tp = 1.0 + 0.3 * fbps_tp + 0.2 * drhe.clamp(0.0, f64::INFINITY).min(1.0);
    let tp_dist = atr * ratio * phi_tp;
    let _ = (sl_dist_helper(b, price, direction, atr, &below, &above, ofti, tighten), );
    // engine uses tp/sl DISTANCES; the DLP formula column reports the
    // normalised TP placement: (tp_dist / (atr*ratio)) - 1 ∈ [-1,1]-ish
    clamp(tp_dist / (atr * ratio + EPS) - 1.0, -1.0, 1.0)
}

fn sl_dist_helper(
    b: &BarIn,
    price: f64,
    direction: i32,
    atr: f64,
    below: &[f64],
    above: &[f64],
    ofti: f64,
    tighten: f64,
) -> f64 {
    let nearest = |cands: &[f64]| -> Option<f64> {
        cands.iter().copied().min_by(|a, bb| {
            (a - price)
                .abs()
                .partial_cmp(&(bb - price).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    };
    let raw_sl = atr;
    let sl_boundary = nearest(if direction > 0 { below } else { above });
    let fbps_sl = match sl_boundary {
        None => 0.0,
        Some(sb) => {
            let d = (sb - price).abs();
            if d < raw_sl {
                -0.3
            } else if d <= 1.5 * raw_sl {
                1.0
            } else {
                0.0
            }
        }
    };
    let phi_sl = 1.0 + 0.3 * fbps_sl - 0.2 * ofti.clamp(0.0, 1.0);
    atr * phi_sl * tighten
    // (value unused by the column; kept for parity of the pipeline)
    + 0.0 * b.w as f64
}

/// F20 value for the pipeline (recomputed; cheap).
fn out_drhe(b: &BarIn) -> f64 {
    f20(b)
}

/// F30 — PCV (formulas/f22_f31.f30_pcv) consuming the CCI proxy.
fn f30_pcv(b: &BarIn, cci: f64) -> f64 {
    let prices = b.p;
    let m = 4usize;
    if prices.len() < m + 2 {
        return 0.0;
    }
    let mut freq = [0i64; 24];
    let mut total = 0i64;
    for s in 0..=(prices.len() - m) {
        let window = &prices[s..s + m];
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &bb| {
            window[bb]
                .partial_cmp(&window[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&bb))
        });
        let mut ranks = vec![0i64; m];
        for (rank_pos, &idx) in order.iter().enumerate() {
            ranks[idx] = (m - rank_pos) as i64;
        }
        freq[perm_rank(&ranks)] += 1;
        total += 1;
    }
    if total == 0 {
        return 0.0;
    }
    let mut dir_sum = 0.0;
    for j in 0..24 {
        if freq[j] == 0 {
            continue;
        }
        let ranks = perm_unrank(j as i64, m);
        let dir_score = (ranks[m - 1] - ranks[0]) as f64 / (m - 1) as f64;
        dir_sum += (freq[j] as f64 / total as f64) * dir_score;
    }
    let cci_sign = sign(cci);
    let dir_sign = sign(dir_sum);
    let alignment = (dir_sign * cci_sign) as f64;
    let agreement = 1.0 - (dir_sum - cci).abs() / 2.0;
    agreement * alignment
}

fn perm_rank(ranks: &[i64]) -> usize {
    let m = ranks.len();
    if m == 0 {
        return 0;
    }
    let mut avail: Vec<i64> = (1..=(m as i64)).collect();
    let mut idx: i64 = 0;
    for (i, &r) in ranks.iter().enumerate() {
        let pos = avail.iter().position(|&a| a == r).unwrap_or(0);
        idx = idx * (m - i) as i64 + pos as i64;
        avail.remove(pos);
    }
    (idx.min(23)) as usize
}

fn perm_unrank(mut idx: i64, m: usize) -> [i64; 4] {
    let mut avail: Vec<i64> = (1..=(m as i64)).collect();
    let mut out = [0i64; 4];
    for i in 0..m {
        let divisor = (m - i - 1) as i64;
        let base = if divisor > 0 { (1..=divisor).product::<i64>() } else { 1 };
        let pos = idx / base;
        idx %= base;
        let pi = (pos as usize).min(avail.len() - 1);
        out[i] = avail.remove(pi);
    }
    out
}

// ═══════════════════════ F22 – F27, F31 ═══════════════════════

fn f22(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 10 {
        return 0.0;
    }
    let p = b.p;
    let v = b.v;
    let (o, h, l) = b.candles();
    let n = p.len();
    let ema_v = ema(v, 20);
    let last = n - 1;
    let mut phi_bid = 0.0;
    let mut phi_ask = 0.0;
    for i in 0..n {
        let rng = h[i] - l[i];
        let price_position = (p[i] - l[i]) / (rng + EPS);
        let ev = if i < ema_v.len() { ema_v[i] } else { 0.0 };
        let vol_intensity = if ev > EPS { v[i] / ev } else { 0.0 };
        let recency = (-0.03 * (last - i) as f64).exp();
        let close_open = p[i] - o[i];
        let bid_c = price_position * vol_intensity * (1.0 + close_open.max(0.0) / (rng + EPS));
        let ask_c = (1.0 - price_position) * vol_intensity
            * (1.0 + (-close_open).max(0.0) / (rng + EPS));
        phi_bid += bid_c * recency;
        phi_ask += ask_c * recency;
    }
    safe_tanh((phi_bid - phi_ask) / (phi_bid + phi_ask + EPS))
}

fn f23(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 8 {
        return 0.0;
    }
    let p = b.p;
    let v = b.v;
    let r = pct_returns(p);
    let last = p.len() - 1;
    let waves = |up: bool| -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < r.len() {
            let in_wave = if up { r[i] >= 0.0 } else { r[i] <= 0.0 };
            if !in_wave {
                i += 1;
                continue;
            }
            let mut j = i;
            while j + 1 < r.len() {
                let ok = if up { r[j + 1] >= 0.0 } else { r[j + 1] <= 0.0 };
                if !ok {
                    break;
                }
                j += 1;
            }
            let distance = if up { p[j + 1] - p[i] } else { p[i] - p[j + 1] };
            let wave_vol: f64 = v[i..=(j + 1).min(v.len() - 1)].iter().sum();
            let absorption = wave_vol / (distance.abs() + EPS);
            let wave_age = last - (j + 1);
            out.push((absorption, (-0.1 * wave_age as f64).exp()));
            i = j + 2;
        }
        out
    };
    let efficiency = |ws: &[(f64, f64)]| -> f64 {
        if ws.is_empty() {
            return 0.0;
        }
        let wsum: f64 = ws.iter().map(|(_, w)| w).sum();
        if wsum <= EPS {
            return 0.0;
        }
        let weighted_abs: f64 = ws.iter().map(|(a, w)| a * w).sum::<f64>() / wsum;
        1.0 / (weighted_abs + EPS)
    };
    let ae_buy = efficiency(&waves(true));
    let ae_sell = efficiency(&waves(false));
    safe_tanh((ae_buy - ae_sell) / ae_buy.max(ae_sell))
}

fn fractal_boundary_levels(b: &BarIn) -> (Vec<f64>, Vec<f64>) {
    let w_eff = b.weff();
    if w_eff < 10 {
        return (vec![], vec![]);
    }
    let p = b.p;
    let p_min = p.iter().cloned().fold(f64::INFINITY, f64::min);
    let p_max = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if p_max <= p_min {
        return (vec![], vec![]);
    }
    let grid_n = 100usize;
    let spacing = (p_max - p_min) / (grid_n - 1) as f64;
    let levels: Vec<f64> = (0..grid_n).map(|k| p_min + k as f64 * spacing).collect();
    let mut h_values: Vec<f64> = Vec::with_capacity(grid_n);
    for &lv in levels.iter() {
        let visits: Vec<usize> = p
            .iter()
            .enumerate()
            .filter(|(_, &pp)| (pp - lv).abs() < spacing / 2.0)
            .map(|(i, _)| i)
            .collect();
        let mut hs: Vec<f64> = vec![];
        for &vv in visits.iter() {
            let mut acc: Vec<f64> = vec![];
            for &delta in [2usize, 3, 5].iter() {
                if vv + delta >= p.len() {
                    continue;
                }
                let d = (p[vv + delta] - p[vv]).abs();
                if d < 1e-18 {
                    continue;
                }
                acc.push(d.ln() / (delta as f64).ln());
            }
            if !acc.is_empty() {
                hs.push(mean(&acc));
            }
        }
        h_values.push(if hs.is_empty() { f64::NAN } else { mean(&hs) });
    }
    let valid: Vec<(f64, f64)> = levels
        .iter()
        .zip(h_values.iter())
        .filter(|(_, hv)| hv.is_finite())
        .map(|(&lv, &hv)| (lv, hv))
        .collect();
    if valid.len() < 10 {
        return (vec![], vec![]);
    }
    let mut hs_sorted: Vec<f64> = valid.iter().map(|(_, hv)| *hv).collect();
    hs_sorted.sort_by(|a, bb| a.partial_cmp(bb).unwrap_or(std::cmp::Ordering::Equal));
    let p20 = hs_sorted[((0.2 * (hs_sorted.len() - 1) as f64) as usize).min(hs_sorted.len() - 1)];
    let boundary_levels: Vec<f64> = valid
        .iter()
        .filter(|(_, hv)| *hv < p20)
        .map(|(lv, _)| *lv)
        .collect();
    let price = p[p.len() - 1];
    let mut below: Vec<f64> = boundary_levels.iter().copied().filter(|&x| x < price).collect();
    below.sort_by(|a, bb| (price - a).partial_cmp(&(price - bb)).unwrap_or(std::cmp::Ordering::Equal));
    let mut above: Vec<f64> = boundary_levels.iter().copied().filter(|&x| x > price).collect();
    above.sort_by(|a, bb| (a - price).partial_cmp(&(bb - price)).unwrap_or(std::cmp::Ordering::Equal));
    (below, above)
}

fn f24(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 10 {
        return 0.0;
    }
    let p = b.p;
    let changes = abs_changes(p);
    let atr = if changes.is_empty() {
        0.0
    } else {
        mean(&changes.iter().map(|c| c.abs()).collect::<Vec<_>>())
    };
    if atr <= EPS {
        return 0.0;
    }
    let price = p[p.len() - 1];
    let (below, above) = fractal_boundary_levels(b);
    let p_min = p.iter().cloned().fold(f64::INFINITY, f64::min);
    let p_max = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut d_upper = if !above.is_empty() {
        (above[0] - price) / atr
    } else {
        (p_max - price).max(0.0) / atr
    };
    let mut d_lower = if !below.is_empty() {
        (price - below[0]) / atr
    } else {
        (price - p_min).max(0.0) / atr
    };
    if above.is_empty() && d_upper <= 0.0 {
        d_upper = 1.0;
    }
    if below.is_empty() && d_lower <= 0.0 {
        d_lower = 1.0;
    }
    safe_tanh((d_upper - d_lower) / (d_upper + d_lower + EPS))
}

fn f25(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 12 {
        return 0.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let q_count = (w_eff / 3).max(1);
    let mut momenta: Vec<f64> = vec![];
    for q in 0..q_count {
        let start = q;
        let end = start + 3;
        if end >= p.len() {
            break;
        }
        let seg_r = &r[start.min(r.len())..end.min(r.len())];
        if seg_r.is_empty() {
            continue;
        }
        let mut sigma_local = std_pop(seg_r);
        if sigma_local < EPS {
            sigma_local = EPS;
        }
        momenta.push((p[end] - p[start]) / (3.0 * sigma_local));
    }
    let q = momenta.len();
    if q < 3 {
        return 0.0;
    }
    let xs: Vec<f64> = (1..=q).map(|i| i as f64).collect();
    let bb = linear_slope(&xs, &momenta);
    let a = mean(&momenta) - bb * mean(&xs);
    let horizon_steps = (b.w / 3) as i64;
    let mu_projected = a + bb * (q as f64 + horizon_steps as f64);
    let fit: Vec<f64> = xs.iter().map(|x| a + bb * x).collect();
    let resid: Vec<f64> = momenta
        .iter()
        .zip(fit.iter())
        .map(|(m, f)| m - f)
        .collect();
    let sigma_momentum = std_pop(&resid);
    if sigma_momentum < EPS {
        if mu_projected.abs() < EPS {
            return 0.0;
        }
        return safe_tanh(if mu_projected > 0.0 { 50.0 } else { -50.0 });
    }
    safe_tanh(mu_projected / sigma_momentum)
}

/// Naive-matching arbitrary-N real FFT via Bluestein (exact DFT grid —
/// matches `np.fft.rfft` for any length, no zero-padding distortion).
fn rfft(r: &[f64]) -> Vec<(f64, f64)> {
    let n = r.len();
    if n == 0 {
        return vec![];
    }
    // Bluestein: F[k] = sum r[j] exp(-2iπjk/n)
    // a[j] = r[j] * exp(-iπj²/n), b[m] = exp(iπm²/n) chirp convolution
    let mut m = 1usize;
    while m < n * 2 - 1 {
        m <<= 1;
    }
    let chirp = |j: usize| -> (f64, f64) {
        let ang = std::f64::consts::PI * ((j * j) % (2 * n)) as f64 / n as f64;
        (ang.cos(), -ang.sin())
    };
    let mut a = vec![(0.0f64, 0.0f64); m];
    for j in 0..n {
        let (cr, ci) = chirp(j);
        // exp(-iπj²/n) = conj(chirp)
        a[j] = (r[j] * cr, r[j] * (-ci));
    }
    let mut b = vec![(0.0f64, 0.0f64); m];
    for j in 0..n {
        let (cr, ci) = chirp(j);
        b[j] = (cr, ci);
    }
    for j in (1..n).rev() {
        let (cr, ci) = chirp(m - j);
        b[m - j] = (cr, ci);
    }
    fft_inplace(&mut a);
    fft_inplace(&mut b);
    for j in 0..m {
        let (ar, ai) = a[j];
        let (br, bi) = b[j];
        a[j] = (ar * br - ai * bi, ar * bi + ai * br);
    }
    // inverse FFT (conjugate trick)
    for x in a.iter_mut() {
        x.1 = -x.1;
    }
    fft_inplace(&mut a);
    let mut out = Vec::with_capacity(n / 2 + 1);
    for k in 0..=(n / 2) {
        let (cr, ci) = chirp(k);
        let (ar, ai) = a[k];
        let re = (ar / m as f64) * cr - (ai / m as f64) * (-ci);
        let im = (ar / m as f64) * (-ci) + (ai / m as f64) * cr;
        out.push((re, im));
    }
    out
}

fn fft_inplace(a: &mut [(f64, f64)]) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    // bit reversal
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let mut cur_r = 1.0;
            let mut cur_i = 0.0;
            for k in 0..(len / 2) {
                let u = a[i + k];
                let (vr, vi) = a[i + k + len / 2];
                let t_r = cur_r * vr - cur_i * vi;
                let t_i = cur_r * vi + cur_i * vr;
                a[i + k] = (u.0 + t_r, u.1 + t_i);
                a[i + k + len / 2] = (u.0 - t_r, u.1 - t_i);
                let n_r = cur_r * wr - cur_i * wi;
                cur_i = cur_r * wi + cur_i * wr;
                cur_r = n_r;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn f26(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 12 {
        return 0.0;
    }
    let p = b.p;
    let r = pct_returns(p);
    let wlen = r.len();
    if wlen < 8 {
        return 0.0;
    }
    let half = wlen / 2;
    if half < 2 {
        return 0.0;
    }
    let spec = rfft(&r);
    let mut powers = vec![0.0f64; half + 1];
    let mut re_im = vec![(0.0f64, 0.0f64); half + 1];
    for k in 1..=half {
        if k >= spec.len() {
            break;
        }
        let (re, im) = spec[k];
        powers[k] = (re * re + im * im) / wlen as f64;
        re_im[k] = (re, im);
    }
    let low_end = (wlen / 6).max(1);
    let e_low = (1..=low_end.min(half))
        .map(|k| powers[k])
        .sum::<f64>()
        / (low_end.min(half)) as f64;
    let high_start = (wlen / 3).min(half);
    let e_high = if high_start <= half {
        (high_start..=half).map(|k| powers[k]).sum::<f64>()
            / (half - high_start + 1) as f64
    } else {
        0.0
    };
    let mut k_dom = 1usize;
    for k in 2..=half {
        if powers[k] > powers[k_dom] {
            k_dom = k;
        }
    }
    // evaluate dominant component at the most recent time point
    let (re, im) = re_im[k_dom];
    let ang = 2.0 * std::f64::consts::PI * k_dom as f64 * (wlen - 1) as f64 / wlen as f64;
    let phase_re = re * ang.cos() - im * ang.sin();
    let sign_a = if phase_re > 0.0 {
        1.0
    } else if phase_re < 0.0 {
        -1.0
    } else {
        0.0
    };
    safe_tanh((e_low - e_high) / (e_low + e_high + EPS) * sign_a)
}

/// F27 volatility-cluster state over the window (analyze_vol_clusters).
struct VolInfo {
    in_cluster: bool,
    run: i64,
    gap: i64,
    ended: Vec<(f64, f64, f64)>, // (end_ts, duration, mean_r)
    cluster_mean_r: f64,
    last_end_ts: f64,
}

fn analyze_vol_clusters(b: &BarIn) -> VolInfo {
    let w_eff = b.weff();
    if w_eff < 10 {
        return VolInfo {
            in_cluster: false,
            run: 0,
            gap: 0,
            ended: vec![],
            cluster_mean_r: 0.0,
            last_end_ts: 0.0,
        };
    }
    let p = b.p;
    let t = b.t;
    let r = pct_returns(p);
    let abs_r: Vec<f64> = r.iter().map(|x| x.abs()).collect();
    let mut med = if abs_r.len() >= 20 {
        median(&abs_r[abs_r.len() - 50..])
    } else {
        median(&abs_r)
    };
    if med <= 0.0 {
        med = if !abs_r.is_empty() { median(&abs_r) } else { EPS };
        if med <= 0.0 {
            med = EPS;
        }
    }
    let thresh = 1.5 * med;
    let flags: Vec<bool> = abs_r.iter().map(|&a| a > thresh).collect();
    let mut clusters: Vec<(usize, usize)> = vec![];
    let mut i = 0usize;
    while i < flags.len() {
        if !flags[i] {
            i += 1;
            continue;
        }
        let s = i;
        let mut e = i;
        while e + 1 < flags.len() && flags[e + 1] {
            e += 1;
        }
        clusters.push((s, e));
        i = e + 2;
    }
    let in_cluster = !flags.is_empty() && flags[flags.len() - 1];
    let mut run = 0i64;
    if in_cluster {
        let mut k = flags.len() as i64 - 1;
        while k >= 0 && flags[k as usize] {
            run += 1;
            k -= 1;
        }
    }
    let mut gap = 0i64;
    let mut last_end_ts = None;
    if let Some(&(ls, le)) = clusters.last() {
        last_end_ts = Some(if le + 1 < t.len() { t[le + 1] } else { *t.last().unwrap_or(&0.0) });
        if !in_cluster {
            gap = flags.len() as i64 - 1 - le as i64;
        }
        let _ = ls;
    }
    let mut ended: Vec<(f64, f64, f64)> = vec![];
    let cluster_iter: &[(usize, usize)] = if in_cluster {
        &clusters[..clusters.len().saturating_sub(1)]
    } else {
        &clusters
    };
    for &(s, e) in cluster_iter {
        let end_ts = if e + 1 < t.len() { t[e + 1] } else { *t.last().unwrap_or(&0.0) };
        let duration = (e - s + 2) as f64;
        let mean_r = mean(&r[s..=e.min(r.len() - 1)]);
        ended.push((end_ts, duration, mean_r));
    }
    let cluster_mean_r = if let Some(&(s, e)) = clusters.last() {
        mean(&r[s..=e.min(r.len() - 1)])
    } else {
        0.0
    };
    VolInfo {
        in_cluster,
        run,
        gap,
        ended,
        cluster_mean_r,
        last_end_ts: last_end_ts.unwrap_or(0.0),
    }
}

fn f27(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 12 {
        return 0.0;
    }
    let tau_tf = b.w as f64;
    let info = analyze_vol_clusters(b);
    if info.in_cluster {
        let durations = b.vol_dur;
        let age = info.run as f64;
        let tau_remaining = if durations.len() >= 3 {
            let nn = durations.len() as f64;
            let lam = nn / durations.iter().sum::<f64>();
            let mean_dur = durations.iter().sum::<f64>() / nn;
            (1.0 / lam * (-lam * age / mean_dur).exp() * mean_dur).max(1.0)
        } else {
            (0.5 * tau_tf).max(1.0)
        };
        let trend_sign = sign(info.cluster_mean_r);
        if trend_sign == 0 {
            return 0.0;
        }
        let ratio = tau_remaining / tau_tf;
        return safe_tanh((ratio - 0.5) * 2.0 * trend_sign as f64);
    }
    let gaps = b.vol_gap;
    let durations = b.vol_dur;
    let tau_remaining = if gaps.len() >= 3 && !durations.is_empty() {
        let lam_gap = gaps.len() as f64 / gaps.iter().sum::<f64>();
        let mean_dur = durations.iter().sum::<f64>() / durations.len() as f64;
        let p_new = 1.0 - (-lam_gap * tau_tf).exp();
        p_new * mean_dur
    } else {
        0.5 * tau_tf
    };
    let trend_sign = if info.cluster_mean_r != 0.0 {
        sign(info.cluster_mean_r)
    } else {
        0
    };
    if trend_sign == 0 {
        return 0.0;
    }
    let ratio = tau_remaining / tau_tf;
    safe_tanh((ratio - 0.5) * 2.0 * trend_sign as f64)
}

fn ar_fit(series: &[f64], p: usize) -> (f64, Vec<f64>) {
    let n = series.len();
    if n <= p + 1 {
        return (0.0, vec![0.0; p]);
    }
    let dim = p + 1;
    let mut xtx = vec![vec![0.0f64; dim]; dim];
    let mut xty = vec![0.0f64; dim];
    for s in p..n {
        let mut row = vec![1.0f64; dim];
        for l in 1..=p {
            row[l] = series[s - l];
        }
        let y = series[s];
        for ai in 0..dim {
            for bi in 0..dim {
                xtx[ai][bi] += row[ai] * row[bi];
            }
            xty[ai] += row[ai] * y;
        }
    }
    for i in 0..dim {
        xtx[i][i] += 1e-8 * 1.0f64.max(xtx[i][i]);
    }
    for col in 0..dim {
        let mut piv = col;
        for rr in col..dim {
            if xtx[rr][col].abs() > xtx[piv][col].abs() {
                piv = rr;
            }
        }
        if xtx[piv][col].abs() < 1e-18 {
            continue;
        }
        xtx.swap(col, piv);
        xty.swap(col, piv);
        for rr in (col + 1)..dim {
            let f = xtx[rr][col] / xtx[col][col];
            for cc in col..dim {
                xtx[rr][cc] -= f * xtx[col][cc];
            }
            xty[rr] -= f * xty[col];
        }
    }
    let mut sol = vec![0.0f64; dim];
    for rr in (0..dim).rev() {
        if xtx[rr][rr].abs() < 1e-18 {
            continue;
        }
        let mut acc = xty[rr];
        for cc in (rr + 1)..dim {
            acc -= xtx[rr][cc] * sol[cc];
        }
        sol[rr] = acc / xtx[rr][rr];
    }
    (sol[0], sol[1..].to_vec())
}

fn ar_iterate(history: &[f64], c: f64, a: &[f64], steps: usize) -> Vec<f64> {
    let mut buf: Vec<f64> = history.to_vec();
    let p = a.len();
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        let mut nxt = c;
        for l in 1..=p {
            nxt += a[l - 1] * buf[buf.len() - l];
        }
        buf.push(nxt);
        out.push(nxt);
    }
    out
}

fn retro_pair(p: &[f64], pp: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let half = (pp + 2).max(p.len() / 2);
    if half >= p.len() || p.len() - half < 5 {
        return None;
    }
    let retro_src = &p[p.len() - half..];
    let r_rev: Vec<f64> = retro_src.iter().rev().copied().collect();
    let (c_r, a_r) = ar_fit(&r_rev, pp);
    let steps = p.len() - pp;
    let preds = ar_iterate(&r_rev[..pp.min(r_rev.len())], c_r, &a_r, steps);
    let mut segment: Vec<(usize, f64)> = vec![];
    for k in (half.saturating_sub(pp))..steps {
        if k >= preds.len() {
            break;
        }
        let q = pp + k;
        if q >= p.len() {
            break;
        }
        let orig = p.len() - 1 - q;
        segment.push((orig, preds[k]));
    }
    if segment.len() < 5 {
        return None;
    }
    segment.reverse();
    let act: Vec<f64> = segment.iter().map(|(o, _)| p[*o]).collect();
    let ret: Vec<f64> = segment.iter().map(|(_, v)| *v).collect();
    Some((act, ret))
}

fn f31(b: &BarIn) -> f64 {
    let w_eff = b.weff();
    if w_eff < 20 {
        return 0.0;
    }
    let p = b.p;
    let pp = (10usize).min((w_eff / 5).max(3));
    if p.len() <= pp + 2 {
        return 0.0;
    }
    let (c_f, a_f) = ar_fit(p, pp);
    let forward = ar_iterate(p, c_f, &a_f, (b.w as usize).max(1));
    let p_forward = *forward.last().unwrap_or(&p[p.len() - 1]);
    let p_now = p[p.len() - 1];
    let pair = retro_pair(p, pp);
    let (act, ret) = match pair {
        Some(x) => x,
        None => return 0.0,
    };
    let mut r_anomaly: f64 = act
        .iter()
        .zip(ret.iter())
        .map(|(a_, b_)| ((a_ - b_) / (a_ + EPS)).powi(2))
        .sum();
    r_anomaly /= w_eff as f64 / 2.0;
    let ranom_hist = b.ring_of(8);
    if ranom_hist.len() < 5 {
        return 0.0;
    }
    let r_base = ranom_hist.mean();
    let mut sigma_r = ranom_hist.std();
    if sigma_r < 1e-12 {
        sigma_r = 1e-12;
    }
    let mean_diff = mean(
        &act
            .iter()
            .zip(ret.iter())
            .map(|(a_, b_)| b_ - a_)
            .collect::<Vec<_>>(),
    );
    let d_retro = sign(p_forward - p_now) * sign(mean_diff);
    if d_retro == 0 {
        return 0.0;
    }
    safe_tanh((r_anomaly - r_base) / sigma_r * d_retro as f64)
}

// ═══════════════════════ F32 – F35 (book layer) ═══════════════════════

fn mean_last(ring: &[f64], n: usize) -> Option<f64> {
    if ring.is_empty() || ring.len() < n {
        return None;
    }
    let vals = &ring[ring.len() - n..];
    Some(vals.iter().sum::<f64>() / vals.len() as f64)
}

fn f32(b: &BarIn) -> f64 {
    match mean_last(b.book_dbi, 10) {
        Some(v) => clamp(v, -1.0, 1.0),
        None => 0.0,
    }
}
fn f33(b: &BarIn) -> f64 {
    match mean_last(b.book_dev, 10) {
        Some(v) => clamp(v, -1.0, 1.0),
        None => 0.0,
    }
}
fn f34(b: &BarIn) -> f64 {
    if b.book_lam.len() < 10 {
        return 0.0;
    }
    let lam = *b.book_lam.last().unwrap();
    clamp(lam / 3.0, -1.0, 1.0)
}
fn f35(b: &BarIn) -> f64 {
    if !b.liq_flow.is_nan() && b.liq_flow.abs() >= 1e-9 {
        return clamp(b.liq_flow, -1.0, 1.0);
    }
    let p = b.p;
    let v = b.v;
    if p.len() < 22 || v.len() < 22 {
        return 0.0;
    }
    let win = &v[v.len() - 21..v.len() - 1];
    if win.len() < 8 {
        return 0.0;
    }
    let mu = mean(win);
    let sd = std_pop(win);
    if sd <= 1e-12 {
        return 0.0;
    }
    let z = (v[v.len() - 1] - mu) / sd;
    if z < 2.0 {
        return 0.0;
    }
    let direction = if p[p.len() - 1] >= p[p.len() - 2] { 1.0 } else { -1.0 };
    clamp(direction * (((z - 2.0) / 3.0).min(1.0)) * 0.75, -1.0, 1.0)
}

// ═══════════════════════ F36 – F44 ═══════════════════════

fn fx_ret(xs: &[f64], n: usize) -> Option<f64> {
    if n == 0 || xs.len() <= n || xs[xs.len() - n - 1] <= 0.0 {
        return None;
    }
    Some(xs[xs.len() - 1] / xs[xs.len() - n - 1] - 1.0)
}
fn fx_stdev(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    (xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64).sqrt()
}
fn fx_diffs(xs: &[f64]) -> Vec<f64> {
    xs.windows(2).map(|w| w[1] - w[0]).collect()
}
fn z_move(r: f64, vol: f64) -> f64 {
    if vol > 1e-12 {
        r / vol
    } else if r > 1e-12 {
        3.0
    } else if r < -1e-12 {
        -3.0
    } else {
        0.0
    }
}

fn f36(b: &BarIn) -> f64 {
    let p = b.p;
    if p.len() < 12 {
        return 0.0;
    }
    let w = (b.w as usize).clamp(12, p.len() - 1);
    let legs = [(w / 8).max(3), (w / 4).max(6), (w / 2).max(12)];
    let mut votes: Vec<f64> = vec![];
    let mut weights: Vec<f64> = vec![];
    for (i, n) in legs.iter().enumerate() {
        let r = match fx_ret(p, *n) {
            Some(x) => x,
            None => continue,
        };
        let seg = fx_diffs(&p[p.len() - n - 1..]);
        let vol = fx_stdev(&seg);
        let unit = vol / p[p.len() - 1].max(EPS);
        let zz = if unit > 0.0 { z_move(r, unit) } else { z_move(r, 0.0) };
        votes.push((zz / 2.0).tanh());
        weights.push(1.0 + 0.5 * i as f64);
    }
    if votes.is_empty() {
        return 0.0;
    }
    let tot: f64 = weights.iter().sum();
    let avg = votes
        .iter()
        .zip(weights.iter())
        .map(|(v, w)| v * w)
        .sum::<f64>()
        / tot;
    let agree = votes.iter().map(|v| v.abs()).sum::<f64>() / votes.len() as f64;
    clamp(avg * (0.5 + 0.5 * agree), -1.0, 1.0)
}

fn f37(b: &BarIn) -> f64 {
    let p = b.p;
    if p.len() < 24 {
        return 0.0;
    }
    let w = (b.w as usize).clamp(12, p.len() - 1);
    let full = match fx_ret(p, w.min(p.len() - 1)) {
        Some(x) => x,
        None => return 0.0,
    };
    let third = (w / 3).max(2);
    let recent = match fx_ret(p, third.min(p.len() - 1)) {
        Some(x) => x,
        None => return 0.0,
    };
    let seg = fx_diffs(&p[p.len() - w.min(p.len() - 1)..]);
    let vol = fx_stdev(&seg) / p[p.len() - 1].max(EPS);
    let zf = z_move(full, vol);
    let zr = z_move(recent, vol);
    if zf.abs() < 1e-9 {
        return 0.0;
    }
    let spent = (zr / zf).clamp(-2.0, 2.0);
    let tilt = (zf / 2.0).tanh() * (0.5 - 0.5 * spent);
    clamp(tilt, -1.0, 1.0)
}

fn f38(b: &BarIn) -> f64 {
    let p = b.p;
    if p.len() < 40 {
        return 0.0;
    }
    let w = (b.w as usize).clamp(30, p.len() - 1);
    let short_n = (w / 4).max(5);
    let long_n = w.max(20);
    let s = fx_stdev(&fx_diffs(&p[p.len() - short_n - 1..]));
    let l = fx_stdev(&fx_diffs(&p[p.len() - long_n - 1..]));
    if l <= 1e-12 {
        let drift = fx_ret(p, (short_n * 2).min(p.len() - 1)).unwrap_or(0.0);
        return if drift > 0.0 {
            1.0
        } else if drift < 0.0 {
            -1.0
        } else {
            0.0
        };
    }
    let ratio = s / l;
    let calm = ((1.0 - ratio) * 2.0).tanh();
    let drift = fx_ret(p, (short_n * 2).min(p.len() - 1)).unwrap_or(0.0);
    let direction = if drift > 0.0 {
        1.0
    } else if drift < 0.0 {
        -1.0
    } else {
        0.0
    };
    clamp(calm * direction * 0.7 + calm * 0.3, -1.0, 1.0)
}

fn f39(b: &BarIn) -> f64 {
    let p = b.p;
    if p.len() < 12 {
        return 0.0;
    }
    let w = (b.w as usize).clamp(6, p.len() - 1);
    let r = match fx_ret(p, w) {
        Some(x) => x,
        None => return 0.0,
    };
    let move_bps = r.abs() * 1e4;
    let rt = if b.rt_bps > 0.0 { b.rt_bps } else { 30.0 };
    let ratio = move_bps / rt;
    let sgn = if r > 0.0 {
        1.0
    } else if r < 0.0 {
        -1.0
    } else {
        0.0
    };
    let pay = (ratio.max(1e-6)).ln().tanh();
    clamp(sgn * pay, -1.0, 1.0)
}

fn f40_raw(b: &BarIn) -> f64 {
    let v = b.v;
    let p = b.p;
    if v.len() < 20 || p.len() < 20 {
        return 0.0;
    }
    let n = ((b.w as usize) / 2).clamp(10, v.len() - 1);
    let recent_v = v[v.len() - n..].iter().sum::<f64>() / n as f64;
    let base_slice = &v[v.len().saturating_sub(4 * n)..];
    let base_v = base_slice.iter().sum::<f64>() / base_slice.len().max(1) as f64;
    if base_v <= 1e-12 {
        return 0.0;
    }
    let v_ratio = recent_v / base_v;
    let r = fx_ret(p, n).unwrap_or(0.0);
    let seg = fx_diffs(&p[p.len() - n - 1..]);
    let vol = fx_stdev(&seg) / p[p.len() - 1].max(EPS);
    let move_z = (z_move(r, vol) / 2.0).tanh();
    let vacuum = ((1.0 - v_ratio) * 1.5).tanh();
    clamp(move_z * (0.5 + 0.5 * vacuum), -1.0, 1.0)
}

fn f13_slice(p: &[f64], v: &[f64], w: i64, w_eff: usize) -> f64 {
    // f13 on a bare slice (F40 orthogonalisation samples)
    let bi = BarIn {
        p,
        v,
        t: &[],
        o: &[],
        h: &[],
        l: &[],
        w,
        rings: [&[]; 9],
        streak_n: &[],
        streak_lam: &[],
        vol_dur: &[],
        vol_gap: &[],
        regime_lab: &[],
        regime_dur: [&[]; 5],
        funding: &[],
        others_t: &[],
        others_px: &[],
        others_seg: &[],
        book_dbi: &[],
        book_dev: &[],
        book_lam: &[],
        liq_flow: f64::NAN,
        brain: 1.0,
        conf: f64::NAN,
        ofti: 0.0,
        rt_bps: 30.0,
        prev_emo4: f64::NAN,
        news_pol: 0.0,
        news_count: 0,
        news_ts: 0.0,
        news_tier: 1.0,
        herd_corr: f64::NAN,
        trade_sizes: &[],
        peer_flat: &[],
        peer_off: &[],
    };
    let _ = w_eff;
    f13(&bi)
}

fn f40(b: &BarIn) -> f64 {
    let raw = f40_raw(b);
    let p = b.p;
    let v = b.v;
    let n = p.len();
    if n >= 60 && v.len() >= 60 {
        let mut xs: Vec<f64> = vec![];
        let mut ys: Vec<f64> = vec![];
        let step = ((n - 40) / 16).max(1);
        let mut i = 40usize;
        while i <= n {
            let sl_p = &p[..i];
            let sl_v = &v[..i.min(v.len())];
            let w_eff_slice = i - 1;
            xs.push(f13_slice(sl_p, sl_v, b.w, w_eff_slice));
            ys.push({
                let bi = BarIn {
                    p: sl_p,
                    v: sl_v,
                    t: &[],
                    o: &[],
                    h: &[],
                    l: &[],
                    w: b.w,
                    rings: [&[]; 9],
                    streak_n: &[],
                    streak_lam: &[],
                    vol_dur: &[],
                    vol_gap: &[],
                    regime_lab: &[],
                    regime_dur: [&[]; 5],
                    funding: &[],
                    others_t: &[],
                    others_px: &[],
                    others_seg: &[],
                    book_dbi: &[],
                    book_dev: &[],
                    book_lam: &[],
                    liq_flow: f64::NAN,
                    brain: 1.0,
                    conf: f64::NAN,
                    ofti: 0.0,
                    rt_bps: 30.0,
                    prev_emo4: f64::NAN,
                    news_pol: 0.0,
                    news_count: 0,
                    news_ts: 0.0,
                    news_tier: 1.0,
                    herd_corr: f64::NAN,
                    trade_sizes: &[],
                    peer_flat: &[],
                    peer_off: &[],
                };
                f40_raw(&bi)
            });
            i += step;
        }
        if xs.len() >= 8 {
            let m_x = mean(&xs);
            let m_y = mean(&ys);
            let var_x = xs.iter().map(|x| (x - m_x).powi(2)).sum::<f64>() / xs.len() as f64;
            let cov_xy = xs
                .iter()
                .zip(ys.iter())
                .map(|(x, y)| (x - m_x) * (y - m_y))
                .sum::<f64>()
                / xs.len() as f64;
            if var_x > 1e-9 {
                let beta = cov_xy / var_x;
                if beta.abs() > 1e-4 {
                    return clamp(raw - beta * f13(b), -1.0, 1.0);
                }
            }
        }
    }
    raw
}

fn f41(b: &BarIn) -> f64 {
    let f = b.funding;
    if f.is_empty() {
        return 0.0;
    }
    let take = f.len().min(8);
    let vals = &f[f.len() - take..];
    let m = mean(vals);
    clamp(-((m / 0.0005).tanh()), -1.0, 1.0)
}

fn f42(b: &BarIn) -> f64 {
    let p = b.p;
    if p.len() < 24 {
        return 0.0;
    }
    let n = (b.w as usize).clamp(12, p.len() - 1);
    let seg = &p[p.len() - n - 1..];
    let d = fx_diffs(seg);
    if d.len() < 12 {
        return 0.0;
    }
    let half = d.len() / 2;
    let early = d[..half].iter().map(|x| x.abs()).sum::<f64>() / half as f64;
    let late = d[half..].iter().map(|x| x.abs()).sum::<f64>() / (d.len() - half).max(1) as f64;
    let accel = if early <= 1e-12 {
        if late > 1e-12 {
            3.0
        } else {
            0.0
        }
    } else {
        late / early - 1.0
    };
    let direction = {
        let dd = seg[seg.len() - 1] - seg[0];
        if dd > 0.0 {
            1.0
        } else if dd < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let strength = accel.tanh();
    if accel < 0.0 {
        clamp(-direction * (-accel).tanh() * 0.8, -1.0, 1.0)
    } else {
        clamp(direction * strength * 0.8, -1.0, 1.0)
    }
}

fn f43(b: &BarIn) -> f64 {
    let p = b.p;
    if b.others_seg.iter().all(|&x| x == 0) || p.len() < 12 {
        return 0.0;
    }
    let w = (b.w as usize).clamp(6, p.len() - 1);
    let mine = match fx_ret(p, w) {
        Some(x) => x,
        None => return 0.0,
    };
    let mut agree = 0.0;
    let mut nn = 0;
    let mut base = 0usize;
    for &seg_len in b.others_seg.iter() {
        let seg_len = seg_len.max(0) as usize;
        let ps = &b.others_px[base..(base + seg_len).min(b.others_px.len())];
        base += seg_len;
        if ps.is_empty() || ps.len() < w + 1 {
            continue;
        }
        let theirs = ps[ps.len() - 1] / ps[ps.len() - w - 1] - 1.0;
        agree += if (mine > 0.0) == (theirs > 0.0) { 1.0 } else { -1.0 };
        nn += 1;
    }
    if nn == 0 {
        return 0.0;
    }
    let conf = agree / nn as f64;
    let sgn = if mine > 0.0 {
        1.0
    } else if mine < 0.0 {
        -1.0
    } else {
        0.0
    };
    clamp(sgn * conf, -1.0, 1.0)
}

fn f44(b: &BarIn) -> f64 {
    let p = b.p;
    if p.len() < 20 {
        return 0.0;
    }
    let n = ((b.w as usize) * 2).clamp(15, p.len() - 1);
    let d: Vec<f64> = fx_diffs(&p[p.len() - n - 1..])
        .into_iter()
        .filter(|x| x.abs() > 1e-12)
        .collect();
    if d.len() < 10 {
        return 0.0;
    }
    let mut flips = 0usize;
    for i in 0..d.len() - 1 {
        if (d[i] > 0.0) != (d[i + 1] > 0.0) {
            flips += 1;
        }
    }
    let flip_rate = flips as f64 / (d.len() - 1) as f64;
    let pers = 1.0 - 2.0 * flip_rate;
    let net = (p[p.len() - 1] - p[p.len() - n - 1]).abs();
    let path: f64 = d.iter().map(|x| x.abs()).sum();
    let eff = if path > 1e-12 { net / path } else { 0.0 };
    clamp(0.5 * pers + 0.5 * ((eff - 0.2) * 2.0).tanh(), -1.0, 1.0)
}

// ═══════════════════ batched FFI (C ABI) ═══════════════════

#[repr(C)]
#[derive(Clone, Copy)]
pub struct F64Sl {
    pub ptr: *const f64,
    pub len: i64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct I64Sl {
    pub ptr: *const i64,
    pub len: i64,
}
#[repr(C)]
pub struct P11FormulasIn {
    pub n: i64,
    pub w: i64,
    pub z_win: i64,
    // per-bar windows (flat concatenation; off has n+1 entries)
    pub p: F64Sl,
    pub v: F64Sl,
    pub t: F64Sl,
    pub o: F64Sl,
    pub h: F64Sl,
    pub l: F64Sl,
    pub off: I64Sl,
    // GRC ring append streams (value + append-after-bar),9 rings
    pub r0v: F64Sl,
    pub r0b: I64Sl,
    pub r1v: F64Sl,
    pub r1b: I64Sl,
    pub r2v: F64Sl,
    pub r2b: I64Sl,
    pub r3v: F64Sl,
    pub r3b: I64Sl,
    pub r4v: F64Sl,
    pub r4b: I64Sl,
    pub r5v: F64Sl,
    pub r5b: I64Sl,
    pub r6v: F64Sl,
    pub r6b: I64Sl,
    pub r7v: F64Sl,
    pub r7b: I64Sl,
    pub r8v: F64Sl,
    pub r8b: I64Sl,
    // per-bar histories (flat + n+1 offsets)
    pub streak_n: I64Sl,
    pub streak_lam: F64Sl,
    pub streak_off: I64Sl,
    pub vol_dur: F64Sl,
    pub vol_dur_off: I64Sl,
    pub vol_gap: F64Sl,
    pub vol_gap_off: I64Sl,
    pub regime_lab: I64Sl,
    pub regime_lab_off: I64Sl,
    // regime durations: flat packed as [bar0×5][bar1×5]…, off len n+1
    pub regime_dur: F64Sl,
    pub regime_dur_off: I64Sl,
    pub fund: F64Sl,
    pub fund_off: I64Sl,
    // others per bar: flat region [off[b],off[b+1]) split by others_seg (4/b)
    pub oth_t: F64Sl,
    pub oth_px: F64Sl,
    pub oth_off: I64Sl,
    pub oth_seg: I64Sl, // len n*4
    // book rings (append streams)
    pub bdbi_v: F64Sl,
    pub bdbi_b: I64Sl,
    pub bdev_v: F64Sl,
    pub bdev_b: I64Sl,
    pub blam_v: F64Sl,
    pub blam_b: I64Sl,
    // per-bar scalars (len n; NaN = absent)
    pub liq: F64Sl,
    pub brain: F64Sl,
    pub conf: F64Sl,
    pub ofti: F64Sl,
    pub rt_bps: F64Sl,
    pub prev_emo4: F64Sl,
    pub news_pol: F64Sl,
    pub news_count: I64Sl,
    pub news_ts: F64Sl,
    pub news_tier: F64Sl,
    pub herd_corr: F64Sl,
    // trade sizes + peer rows for this bar (flat region per bar)
    pub sizes: F64Sl,
    pub sizes_off: I64Sl,
    pub peer_flat: F64Sl,
    pub peer_off: I64Sl, // len n+1 → rows for bar b = peer_flat[off[b]..off[b+1]] (pairs of row-len? see adapter)
    pub out_raw: *mut f64,
    pub out_z: *mut f64,
}

unsafe fn sl64(s: F64Sl) -> &'static [f64] {
    if s.ptr.is_null() || s.len <= 0 {
        &[]
    } else {
        std::slice::from_raw_parts(s.ptr, s.len as usize)
    }
}
unsafe fn sli64(s: I64Sl) -> &'static [i64] {
    if s.ptr.is_null() || s.len <= 0 {
        &[]
    } else {
        std::slice::from_raw_parts(s.ptr, s.len as usize)
    }
}

/// Batched F01–F44: computes `raw[n*44]` and rolling z `z[n*44]`.
/// Returns 0 on success, negative on invalid input.
#[no_mangle]
pub unsafe extern "C" fn p11_formulas_batch(inp: *const P11FormulasIn) -> i32 {
    if inp.is_null() {
        return -1;
    }
    let inp = &*inp;
    let n = inp.n.max(0) as usize;
    if n == 0 {
        return 0;
    }
    if inp.out_raw.is_null() || inp.out_z.is_null() {
        return -2;
    }
    let p_flat = sl64(inp.p);
    let v_flat = sl64(inp.v);
    let t_flat = sl64(inp.t);
    let o_flat = sl64(inp.o);
    let h_flat = sl64(inp.h);
    let l_flat = sl64(inp.l);
    let off = sli64(inp.off);
    if off.len() < n + 1 {
        return -3;
    }
    let z_win = if inp.z_win > 0 { inp.z_win as usize } else { 64 };
    let w = inp.w;
    // rings: pre-split streams
    let ring_v = [
        sl64(inp.r0v),
        sl64(inp.r1v),
        sl64(inp.r2v),
        sl64(inp.r3v),
        sl64(inp.r4v),
        sl64(inp.r5v),
        sl64(inp.r6v),
        sl64(inp.r7v),
        sl64(inp.r8v),
    ];
    let ring_b = [
        sli64(inp.r0b),
        sli64(inp.r1b),
        sli64(inp.r2b),
        sli64(inp.r3b),
        sli64(inp.r4b),
        sli64(inp.r5b),
        sli64(inp.r6b),
        sli64(inp.r7b),
        sli64(inp.r8b),
    ];
    let streak_n = sli64(inp.streak_n);
    let streak_lam = sl64(inp.streak_lam);
    let streak_off = sli64(inp.streak_off);
    let vol_dur = sl64(inp.vol_dur);
    let vol_dur_off = sli64(inp.vol_dur_off);
    let vol_gap = sl64(inp.vol_gap);
    let vol_gap_off = sli64(inp.vol_gap_off);
    let regime_lab = sli64(inp.regime_lab);
    let regime_lab_off = sli64(inp.regime_lab_off);
    let regime_dur = sl64(inp.regime_dur);
    let regime_dur_off = sli64(inp.regime_dur_off);
    let fund = sl64(inp.fund);
    let fund_off = sli64(inp.fund_off);
    let oth_t = sl64(inp.oth_t);
    let oth_px = sl64(inp.oth_px);
    let oth_off = sli64(inp.oth_off);
    let oth_seg = sli64(inp.oth_seg);
    let book = [
        (sl64(inp.bdbi_v), sli64(inp.bdbi_b)),
        (sl64(inp.bdev_v), sli64(inp.bdev_b)),
        (sl64(inp.blam_v), sli64(inp.blam_b)),
    ];
    let liq = sl64(inp.liq);
    let brain_s = sl64(inp.brain);
    let conf_s = sl64(inp.conf);
    let ofti_s = sl64(inp.ofti);
    let rt_s = sl64(inp.rt_bps);
    let p4_s = sl64(inp.prev_emo4);
    let npol = sl64(inp.news_pol);
    let ncnt = sli64(inp.news_count);
    let nts = sl64(inp.news_ts);
    let ntier = sl64(inp.news_tier);
    let herd = sl64(inp.herd_corr);
    let sizes = sl64(inp.sizes);
    let sizes_off = sli64(inp.sizes_off);
    let peer_flat = sl64(inp.peer_flat);
    let peer_off = sli64(inp.peer_off);

    let out_raw = std::slice::from_raw_parts_mut(inp.out_raw, n * NF);
    let out_z = std::slice::from_raw_parts_mut(inp.out_z, n * NF);

    // ring states (deque replay: append events with bar < k applied)
    let mut rings: [Ring; 9] = [
        Ring::new(RING_MAXLENS[0]),
        Ring::new(RING_MAXLENS[1]),
        Ring::new(RING_MAXLENS[2]),
        Ring::new(RING_MAXLENS[3]),
        Ring::new(RING_MAXLENS[4]),
        Ring::new(RING_MAXLENS[5]),
        Ring::new(RING_MAXLENS[6]),
        Ring::new(RING_MAXLENS[7]),
        Ring::new(RING_MAXLENS[8]),
    ];
    let mut ring_pos = [0usize; 9];
    let mut book_rings: [Vec<f64>; 3] = [vec![], vec![], vec![]];
    let mut book_pos = [0usize; 3];

    // signed series for z (post-reversal)
    let mut signed: Vec<f64> = vec![0.0; n * NF];

    for k in 0..n {
        // apply ring appends scheduled BEFORE this bar's compute
        // (append-after-bar g means: visible from bar g+1)
        for ri in 0..9 {
            while ring_pos[ri] < ring_b[ri].len() && ring_b[ri][ring_pos[ri]] <= k as i64 - 1 {
                let idx = ring_pos[ri];
                if idx < ring_v[ri].len() {
                    rings[ri].push(ring_v[ri][idx]);
                }
                ring_pos[ri] += 1;
            }
        }
        for bi in 0..3 {
            while book_pos[bi] < book[bi].1.len() && book[bi].1[book_pos[bi]] <= k as i64 - 1 {
                let idx = book_pos[bi];
                if idx < book[bi].0.len() {
                    book_rings[bi].push(book[bi].0[idx]);
                }
                book_pos[bi] += 1;
            }
        }
        let s0 = off[k] as usize;
        let s1 = off[k + 1] as usize;
        let p = if s0 <= p_flat.len() && s1 <= p_flat.len() { &p_flat[s0..s1] } else { &[] };
        let v = if s0 <= v_flat.len() && s1 <= v_flat.len() { &v_flat[s0..s1] } else { &[] };
        let t = if s0 <= t_flat.len() && s1 <= t_flat.len() { &t_flat[s0..s1] } else { &[] };
        let (o, h, l) = if o_flat.len() >= s1 && h_flat.len() >= s1 && l_flat.len() >= s1 {
            (&o_flat[s0..s1], &h_flat[s0..s1], &l_flat[s0..s1])
        } else {
            (&[][..], &[][..], &[][..])
        };
        // per-bar histories
        let (st_n, st_lam) = slice2(streak_off, k, streak_n, streak_lam);
        let vd = slice1(vol_dur_off, k, vol_dur);
        let vg = slice1(vol_gap_off, k, vol_gap);
        let rl = slice1_i(regime_lab_off, k, regime_lab);
        let mut rd: [&[f64]; 5] = [&[]; 5];
        if !regime_dur_off.is_empty() && regime_dur_off.len() >= n + 1 {
            let a = regime_dur_off[k] as usize;
            let bnd = regime_dur_off[k + 1] as usize;
            let a = a.min(regime_dur.len());
            let bnd = bnd.min(regime_dur.len());
            if bnd - a >= 5 {
                for rid in 0..5 {
                    rd[rid] = &regime_dur[a + rid..a + rid + 1];
                }
                // packed as5 values per bar — but durations are VECTORS per
                // regime; the adapter packs each regime's vector with its own
                // offset table. Use regime_dur_off as a per-(bar,regime) index:
                // layout = for bar b: [o0,o1,o2,o3,o4,o5] pair offsets into
                // a separate flat? Simpler contract (adapter honors it):
                // regime_dur flat = concat over bars of concat over regimes of
                // that regime's vector; regime_dur_off (len n+1) points at
                // variable-length blocks; inside a block,5 sub-offsets lead to
                // the vectors. See p11_fast_core.formulas_batch.
                let block = &regime_dur[a..bnd];
                if block.len() >= 6 {
                    let so: Vec<usize> = (0..6).map(|i| block[i] as usize).collect();
                    for rid in 0..5 {
                        let x0 = so[rid].min(block.len());
                        let x1 = so[rid + 1].min(block.len());
                        if x1 > x0 {
                            rd[rid] = &block[x0..x1];
                        }
                    }
                }
            }
        }
        let fo = slice1(fund_off, k, fund);
        // others region
        let (o_t, o_p, o_s) = if oth_off.len() >= n + 1 && !oth_seg.is_empty() {
            let a = oth_off[k].max(0) as usize;
            let bnd = oth_off[k + 1].max(0) as usize;
            let a = a.min(oth_t.len());
            let bnd = bnd.min(oth_t.len());
            let at = a.min(oth_px.len());
            let bt = bnd.min(oth_px.len());
            let seg_base = (k * 4).min(oth_seg.len().saturating_sub(1));
            let segs = if oth_seg.len() >= seg_base + 4 {
                &oth_seg[seg_base..seg_base + 4]
            } else {
                &[][..]
            };
            (&oth_t[a..bnd], &oth_px[at..bt], segs)
        } else {
            (&[][..], &[][..], &[][..])
        };
        let g = |arr: &[f64]| -> f64 { if arr.len() > k { arr[k] } else { f64::NAN } };
        let gi = |arr: &[i64]| -> i64 { if arr.len() > k { arr[k] } else { 0 } };
        let bi = BarIn {
            p,
            v,
            t,
            o,
            h,
            l,
            w,
            rings: [
                &rings[0].q_vec(),
                &rings[1].q_vec(),
                &rings[2].q_vec(),
                &rings[3].q_vec(),
                &rings[4].q_vec(),
                &rings[5].q_vec(),
                &rings[6].q_vec(),
                &rings[7].q_vec(),
                &rings[8].q_vec(),
            ],
            streak_n: st_n,
            streak_lam: st_lam,
            vol_dur: vd,
            vol_gap: vg,
            regime_lab: rl,
            regime_dur: rd,
            funding: fo,
            others_t: o_t,
            others_px: o_p,
            others_seg: o_s,
            book_dbi: &book_rings[0],
            book_dev: &book_rings[1],
            book_lam: &book_rings[2],
            liq_flow: g(liq),
            brain: {
                let x = g(brain_s);
                if x.is_nan() {
                    1.0
                } else {
                    x
                }
            },
            conf: g(conf_s),
            ofti: {
                let x = g(ofti_s);
                if x.is_nan() {
                    0.0
                } else {
                    x
                }
            },
            rt_bps: {
                let x = g(rt_s);
                if x.is_nan() || x <= 0.0 {
                    30.0
                } else {
                    x
                }
            },
            prev_emo4: g(p4_s),
            news_pol: {
                let x = g(npol);
                if x.is_nan() {
                    0.0
                } else {
                    x
                }
            },
            news_count: gi(ncnt),
            news_ts: {
                let x = g(nts);
                if x.is_nan() {
                    0.0
                } else {
                    x
                }
            },
            news_tier: {
                let x = g(ntier);
                if x.is_nan() {
                    1.0
                } else {
                    x
                }
            },
            herd_corr: g(herd),
            trade_sizes: {
                if sizes_off.len() >= n + 1 {
                    let a = sizes_off[k].max(0) as usize;
                    let bnd = sizes_off[k + 1].max(0) as usize;
                    let a = a.min(sizes.len());
                    let bnd = bnd.min(sizes.len());
                    &sizes[a..bnd]
                } else {
                    &[]
                }
            },
            peer_flat: {
                if peer_off.len() >= n + 1 {
                    let a = peer_off[k].max(0) as usize;
                    let bnd = peer_off[k + 1].max(0) as usize;
                    let a = a.min(peer_flat.len());
                    let bnd = bnd.min(peer_flat.len());
                    &peer_flat[a..bnd]
                } else {
                    &[]
                }
            },
            peer_off: &[],
        };
        let raw = compute_at(&bi);
        for fid in 0..NF {
            let sv = raw[fid] * SIGN_REVERSALS[fid + 1] as f64;
            out_raw[k * NF + fid] = raw[fid];
            signed[k * NF + fid] = if sv.is_finite() { sv } else { 0.0 };
        }
    }
    // rolling z per column over the signed series
    for fid in 0..NF {
        let col: Vec<f64> = (0..n).map(|k| signed[k * NF + fid]).collect();
        let zs = rolling_z(&col, z_win);
        for k in 0..n {
            out_z[k * NF + fid] = zs[k];
        }
    }
    0
}

fn slice1<'a>(off: &[i64], k: usize, flat: &'a [f64]) -> &'a [f64] {
    if off.len() < k + 2 || flat.is_empty() {
        return &[];
    }
    let a = off[k].max(0) as usize;
    let b = off[k + 1].max(0) as usize;
    let a = a.min(flat.len());
    let b = b.min(flat.len());
    if b < a {
        &[]
    } else {
        &flat[a..b]
    }
}
fn slice1_i<'a>(off: &[i64], k: usize, flat: &'a [i64]) -> &'a [i64] {
    if off.len() < k + 2 || flat.is_empty() {
        return &[];
    }
    let a = off[k].max(0) as usize;
    let b = off[k + 1].max(0) as usize;
    let a = a.min(flat.len());
    let b = b.min(flat.len());
    if b < a {
        &[]
    } else {
        &flat[a..b]
    }
}
fn slice2<'a>(off: &[i64], k: usize, a_arr: &'a [i64], b_arr: &'a [f64]) -> (&'a [i64], &'a [f64]) {
    if off.len() < k + 2 {
        return (&[], &[]);
    }
    let a = off[k].max(0) as usize;
    let b = off[k + 1].max(0) as usize;
    let a1 = a.min(a_arr.len());
    let b1 = b.min(a_arr.len());
    let a2 = a.min(b_arr.len());
    let b2 = b.min(b_arr.len());
    (
        if b1 >= a1 { &a_arr[a1..b1] } else { &[] },
        if b2 >= a2 { &b_arr[a2..b2] } else { &[] },
    )
}
