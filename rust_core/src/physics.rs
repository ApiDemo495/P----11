//! Deep physics kernels (Part-6): the five named FFI kernels that extend
//! the existing `p11_*` physics exports (reynolds/vpin/fpt/fracdiff).
//!
//!   * `p11_ou_fpt_probs`   — Ornstein–Uhlenbeck first-passage: TP-before-SL
//!     hitting probabilities for barrier ratios 1:1 / 1.5:1 / 2:1, solved
//!     from the Fokker–Planck equation with either a Crank–Nicolson time
//!     stepper (scheme=1) or the spectral eigen-expansion of the generator
//!     (scheme=0).  Absorbing boundaries at SL (−1 in SL units) and TP (+r).
//!   * `p11_langevin_energy` — Langevin drift/diffusion energy ratio for a
//!     price window: (Σ drift²) / (Σ diffusion² + ε), squeezed to (−1,1)
//!     with the sign of the net move (drift dominates ⇒ directional).
//!   * `p11_kramers_escape` — Kramers escape rate k = (ω/2π)·exp(−ΔU/D)
//!     for the fitted mean-reverting potential (θ from AR(1), ΔU = ½θb²,
//!     D = σ²/2).  Returns log10(k) to stay finite.
//!   * `p11_kyle_lambda`    — causal OLS Kyle λ: Δlogp regressed on the
//!     standardised signed flow (2·tb − v)/v (micro_alpha.kyle_lambda
//!     semantics; NaN-free: empty input → 0).
//!   * `p11_physics_votes`  — the 8 physics-block votes ported from
//!     `app/physics_blocks.py` (kinematics, spectral, statmech, thermo,
//!     elasticity, boltzmann, potential, diffusion) as one call.
//!
//! Physics.py Scene estimators (p01–p21) keep their Python Scene glue and
//! call these kernels for the heavy inner math where it applies.

// ═══════════════════ helpers ═══════════════════

#[inline]
fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}
#[inline]
fn std_pop(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let m = mean(xs);
    (xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64).sqrt()
}
fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// AR(1) fit on levels: x_t = c + a·x_{t-1} + e → drift/reversion params.
/// Returns (c, a, sigma_e).
fn ar1(xs: &[f64]) -> (f64, f64, f64) {
    let n = xs.len();
    if n < 3 {
        return (0.0, 1.0, 0.0);
    }
    let mut num = 0.0;
    let mut den = 0.0;
    let mx = mean(&xs[..n - 1]);
    let my = mean(&xs[1..]);
    for i in 1..n {
        num += (xs[i - 1] - mx) * (xs[i] - my);
        den += (xs[i - 1] - mx) * (xs[i - 1] - mx);
    }
    let a = if den > 1e-18 { num / den } else { 1.0 };
    let c = my - a * mx;
    let mut ss = 0.0;
    for i in 1..n {
        let e = xs[i] - c - a * xs[i - 1];
        ss += e * e;
    }
    let sigma = (ss / (n - 1) as f64).sqrt();
    (c, a.clamp(-0.999, 0.999), sigma)
}

// ═══════════════════ OU first-passage ═══════════════════

/// Interior tridiagonal generator of the FP operator on
/// x ∈ (−1, a_max) with absorbing ends, drift A(x) = θ(μ − x), diffusion D.
/// L f = −∂(A f) + D ∂²f discretised centrally:
///   sub_i  = D/dx² + A_{i−1/2}/(2dx)   (flux form → conservative)
///   diag_i = −2D/dx² − (A_{i+1/2} − A_{i−1/2})/(2dx)
///   sup_i  = D/dx² − A_{i+1/2}/(2dx)
fn ou_generator(theta: f64, mu: f64, nu: f64, d_diff: f64, lo: f64, hi: f64, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64) {
    let dx = (hi - lo) / (n + 1) as f64;
    let mut sub = vec![0.0f64; n];
    let mut diag = vec![0.0f64; n];
    let mut sup = vec![0.0f64; n];
    let a_half = |x: f64| theta * (mu - x) + nu; // A at half points (nu = constant drift)
    for i in 0..n {
        let xl = lo + (i as f64 + 0.5) * dx; // left  face x_{i−1/2}
        let xr = lo + (i as f64 + 1.5) * dx; // right face x_{i+1/2}
        let al = a_half(xl);
        let ar = a_half(xr);
        diag[i] = -2.0 * d_diff / (dx * dx) - (ar - al) / (2.0 * dx);
        if i > 0 {
            sub[i] = d_diff / (dx * dx) + al / (2.0 * dx);
        }
        if i + 1 < n {
            sup[i] = d_diff / (dx * dx) - ar / (2.0 * dx);
        }
    }
    (sub, diag, sup, dx, 0.0)
}

/// Crank–Nicolson time-stepping of the FP density with absorbing ends.
/// Returns (p_top, p_sl) — cumulative exit flux through each boundary by T.
fn fpt_crank_nicolson(
    theta: f64,
    mu: f64,
    nu: f64,
    d_diff: f64,
    lo: f64,
    hi: f64,
    x0: f64,
    horizon: f64,
) -> (f64, f64) {
    let n: usize = 240;
    let (sub, diag, sup, dx, _) = ou_generator(theta, mu, nu, d_diff, lo, hi, n);
    // initial density: narrow Gaussian around x0
    let mut f = vec![0.0f64; n];
    let sig0 = (2.0 * dx).max(1e-9);
    let mut mass = 0.0;
    for i in 0..n {
        let x = lo + (i as f64 + 1.0) * dx;
        f[i] = (-((x - x0) * (x - x0)) / (2.0 * sig0 * sig0)).exp();
        mass += f[i];
    }
    if mass <= 1e-15 {
        return (0.0, 0.0);
    }
    for v in f.iter_mut() {
        *v /= mass * dx;
    }
    // time step: stable + resolved
    let d_eff = d_diff.max(1e-12);
    let dt_max = 0.4 * dx * dx / d_eff;
    // Stiffness guard: at small σ_x (coarse scaled diffusion) dt_max can
    // need 1e5+ steps — CN's amplification for the stiffest modes is
    // ≈(1+dtλ/2)/(1−dtλ/2), so a 65×-over dt_max parks those modes at
    // |g|≈1 (no decay) and the absorbed flux/split goes wrong in the
    // σ_x≈0.4 regime.  1e5 keeps |g| ≤ 0.6 for the stiffest mode.
    let steps = ((horizon / dt_max).ceil() as usize).clamp(50, 100_000);
    let dt = horizon / steps as f64;
    // A-matrix coefficients for CN: (I − dt/2 L) f* = (I + dt/2 L) f
    let mut p_top = 0.0f64;
    let mut p_sl = 0.0f64;
    let a_half = |x: f64| theta * (mu - x) + nu;
    for _ in 0..steps {
        // explicit half: g = (I + dt/2 L) f
        let mut g = f.clone();
        for i in 0..n {
            let mut lv = diag[i] * f[i];
            if i > 0 {
                lv += sub[i] * f[i - 1];
            }
            if i + 1 < n {
                lv += sup[i] * f[i + 1];
            }
            g[i] += 0.5 * dt * lv;
        }
        // boundary fluxes this step (density at boundary faces from g):
        // left face x = lo + 0.5dx (nearest interior to SL at lo),
        // right face x = hi − 0.5dx (nearest interior to TP at hi).
        let f_left = g[0];
        let f_right = g[n - 1];
        let x_l = lo + 0.5 * dx;
        let x_r = lo + (n as f64 - 0.5) * dx;
        // Outward flux with absorbing ends (ghost value 0):
        //   J_out = D·f_face/dx − A(face)·f_face   (diffusive term dominates
        //   on the fine grid; drift adds/subtracts at the respective face).
        // J_out = D·f_face/dx −/+ A(face)·f_face  is already a mass flux
        // (density/x · x²/time · …): integrate J·dt directly — no /dx.
        let out_sl = (d_eff * f_left / dx - a_half(x_l) * f_left).max(0.0);
        let out_tp = (d_eff * f_right / dx + a_half(x_r) * f_right).max(0.0);
        p_sl += out_sl * dt;
        p_top += out_tp * dt;
        // implicit solve: tridiagonal (I − dt/2 L) f_{n+1} = g
        let (mut a_sub, mut a_diag, mut a_sup) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
        for i in 0..n {
            a_diag[i] = 1.0 - 0.5 * dt * diag[i];
            if i > 0 {
                a_sub[i] = -0.5 * dt * sub[i];
            }
            if i + 1 < n {
                a_sup[i] = -0.5 * dt * sup[i];
            }
        }
        if let Some(sol) = thomas(&a_sub, &a_diag, &a_sup, &g) {
            f = sol;
        } else {
            break;
        }
        // renormalise against runaway (numerical safety)
        let mut m = 0.0;
        for v in f.iter_mut() {
            if v.is_finite() {
                m += *v;
            } else {
                *v = 0.0;
            }
        }
        if m * dx > 1.0 + 1e-6 {
            for v in f.iter_mut() {
                *v /= m * dx;
            }
        }
    }
    let p_top = p_top.min(1.0).max(0.0);
    let p_sl = p_sl.min(1.0).max(0.0);
    let tot = p_top + p_sl;
    if tot > 1.0 {
        (p_top / tot, p_sl / tot)
    } else {
        (p_top, p_sl)
    }
}

#[allow(non_snake_case)]
fn p_tp_accum(p_top: &mut f64, out_tp: f64, dt: f64, dx: f64) {
    *p_top += out_tp * dt / dx;
}

/// Thomas algorithm for a tridiagonal system.
fn thomas(sub: &[f64], diag: &[f64], sup: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = diag.len();
    if n == 0 {
        return None;
    }
    let mut c = vec![0.0f64; n];
    let mut d = vec![0.0f64; n];
    if diag[0].abs() < 1e-18 {
        return None;
    }
    c[0] = sup[0] / diag[0];
    d[0] = rhs[0] / diag[0];
    for i in 1..n {
        let m = diag[i] - sub[i] * c[i - 1];
        if m.abs() < 1e-18 {
            return None;
        }
        c[i] = if i + 1 < n { sup[i] / m } else { 0.0 };
        d[i] = (rhs[i] - sub[i] * d[i - 1]) / m;
    }
    let mut x = vec![0.0f64; n];
    x[n - 1] = d[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d[i] - c[i] * x[i + 1];
    }
    Some(x)
}

/// Spectral solution: eigen-expansion of the (similar-transformed symmetric)
/// generator L = Σ λ_k φ_k ψ_k,  f(T) = Σ e^{λ_k T} φ_k (ψ_k·f0),
/// boundary exit probabilities from the cumulative flux functional.
fn fpt_spectral(
    theta: f64,
    mu: f64,
    nu: f64,
    d_diff: f64,
    lo: f64,
    hi: f64,
    x0: f64,
    horizon: f64,
) -> (f64, f64) {
    let n: usize = 160;
    let (sub, diag, sup, dx, _) = ou_generator(theta, mu, nu, d_diff, lo, hi, n);
    // similarity to symmetric: off-diag' = sqrt(sub[i]·sup[i−1]) when >0
    // S[i,i+1] = sqrt(sup[i]·sub[i+1]); fall back to the absolute mean.
    let mut off = vec![0.0f64; n.saturating_sub(1)];
    for i in 0..n.saturating_sub(1) {
        let prod = sup[i] * sub[i + 1];
        off[i] = if prod > 0.0 { prod.sqrt() } else { (sup[i].abs() + sub[i + 1].abs()) * 0.5 };
    }
    // symmetric tridiagonal QL with implicit shifts (tql2)
    let (eigval, eigvec_s) = tql2(&diag, &off);
    // L = M S M⁻¹ with m_{i+1} = m_i·sqrt(sub[i+1]/sup[i]) — the
    // right eigenvectors of L are M·v, the left ones v/M (both needed
    // for the expansion; using S's vectors directly gives a symmetric
    // split that ignores the drift).
    let mut m_scale = vec![1.0f64; n];
    for i in 0..n.saturating_sub(1) {
        let r = if sup[i].abs() > 1e-18 {
            (sub[i + 1] / sup[i]).max(0.0).sqrt()
        } else {
            1.0
        };
        m_scale[i + 1] = m_scale[i] * r;
    }
    // initial density → coefficients c_k = (v_k/M)·f0
    let mut f0 = vec![0.0f64; n];
    let sig0 = (2.0 * dx).max(1e-9);
    let mut mass = 0.0;
    for i in 0..n {
        let x = lo + (i as f64 + 1.0) * dx;
        f0[i] = (-((x - x0) * (x - x0)) / (2.0 * sig0 * sig0)).exp();
        mass += f0[i];
    }
    if mass <= 1e-15 {
        return (0.0, 0.0);
    }
    for v in f0.iter_mut() {
        *v /= mass * dx;
    }
    let mut f_t = vec![0.0f64; n];
    for k in 0..n {
        let lam = eigval[k].min(0.0); // stable semigroup
        let decay = (lam * horizon).exp();
        if decay < 1e-14 {
            continue;
        }
        let c_k: f64 = (0..n)
            .map(|i| eigvec_s[k * n + i] * f0[i] / m_scale[i])
            .sum::<f64>();
        let coef = decay * c_k;
        for i in 0..n {
            f_t[i] += coef * eigvec_s[k * n + i] * m_scale[i];
        }
    }
    let mut inside = 0.0;
    for v in f_t.iter() {
        inside += v.max(0.0);
    }
    inside *= dx;
    let exited = (1.0 - inside).clamp(0.0, 1.0);
    if exited < 1e-12 {
        return (0.0, 0.0);
    }
    // Time-integrated boundary fluxals per mode — the terminal density
    // is symmetric about the interval midpoint (sin ground state hits
    // both faces identically), so the SPLIT must come from ∫J dt:
    //   Φ_b = Σ_k c_k·g_b,k·∫₀^T e^{λ_k t}dt
    let x_l = lo + 0.5 * dx;
    let x_r = lo + (n as f64 - 0.5) * dx;
    let a_half = |x: f64| theta * (mu - x) + nu;
    let mut phi_top = 0.0f64;
    let mut phi_sl = 0.0f64;
    for k in 0..n {
        let lam = eigval[k].min(0.0);
        let integ = if lam.abs() > 1e-12 {
            ((lam * horizon).exp() - 1.0) / lam
        } else {
            horizon
        };
        if integ <= 0.0 {
            continue;
        }
        let c_k: f64 = (0..n)
            .map(|i| eigvec_s[k * n + i] * f0[i] / m_scale[i])
            .sum::<f64>();
        if c_k.abs() < 1e-18 {
            continue;
        }
        let u_first = eigvec_s[k * n] * m_scale[0];
        let u_last = eigvec_s[k * n + (n - 1)] * m_scale[n - 1];
        // SIGNED per-mode fluxals — clamping here is NOT sign-invariant
        // (an eigenvector's sign is arbitrary; a per-mode max(0) drops
        // the SL flux for one sign convention and skews the split,
        // measured 0.77 vs 0.50).  Only the final probabilities clamp.
        let g_top = d_diff * u_last / dx + a_half(x_r) * u_last;
        let g_sl = d_diff * u_first / dx - a_half(x_l) * u_first;
        let w = c_k * integ;
        phi_top += w * g_top;
        phi_sl += w * g_sl;
    }
    let tot = phi_top + phi_sl;
    if !(tot > 1e-18) || !tot.is_finite() {
        return (exited * 0.5, exited * 0.5);
    }
    let p_top = (exited * phi_top / tot).clamp(0.0, 1.0);
    let p_sl = (exited * phi_sl / tot).clamp(0.0, 1.0);
    (p_top, p_sl)
}

/// Eigendecomposition of a real symmetric tridiagonal matrix (exact
/// cyclic Jacobi — the spectrum here is small (n≤240) and Jacobi is
/// unconditionally stable, unlike a hand-rolled QL recurrence).
/// Returns (eigenvalues ascending, eigenvectors as rows k of n).
fn tql2(d_in: &[f64], e_in: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = d_in.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = d_in[i];
        if i + 1 < n {
            a[i * n + i + 1] = e_in[i];
            a[(i + 1) * n + i] = e_in[i];
        }
    }
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = {
                    let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                    sign / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| a[i * n + i].partial_cmp(&a[j * n + j]).unwrap_or(std::cmp::Ordering::Equal));
    let mut evals = vec![0.0f64; n];
    let mut evecs = vec![0.0f64; n * n];
    for (new_k, &old) in idx.iter().enumerate() {
        evals[new_k] = a[old * n + old];
        for i in 0..n {
            evecs[new_k * n + i] = v[i * n + old];
        }
    }
    (evals, evecs)
}

/// OU first-passage TP-before-SL probabilities for ratios (1, 1.5, 2).
/// `p` = price window, `sl_dist` = SL distance in price, `horizon` bars,
/// `scheme` 0 = spectral, 1 = Crank–Nicolson.  Returns [3 probs].
#[no_mangle]
pub unsafe extern "C" fn p11_ou_fpt_probs(
    p_ptr: *const f64,
    p_len: i64,
    sl_dist: f64,
    horizon: f64,
    scheme: i32,
    out3: *mut f64,
) -> i32 {
    if p_ptr.is_null() || out3.is_null() {
        return -1;
    }
    let p = std::slice::from_raw_parts(p_ptr, p_len as usize);
    let out = std::slice::from_raw_parts_mut(out3, 3);
    out[0] = 0.0;
    out[1] = 0.0;
    out[2] = 0.0;
    if p.len() < 10 || !(sl_dist.is_finite()) || sl_dist <= 0.0 || !(horizon.is_finite()) || horizon <= 0.0 {
        return -2;
    }
    // estimateθ, μ, σ on SL-scaled levels (start at 0)
    let last = p[p.len() - 1];
    let x: Vec<f64> = p.iter().map(|v| (v - last) / sl_dist).collect();
    let (c, a, sigma_e) = ar1(&x);
    // OU params: a = e^{−θ·dt} ⇒ θ = −ln(a) (dt = 1 bar); μ = c/(1−a).
    // REVERSION IS ONLY TRUSTED WHEN CLEAR (a < 0.95): near-unit-root
    // windows blow up c/(1−a) — a microscopically wrong μ becomes a
    // large spurious drift over the horizon and crushes the far-barrier
    // flux (measured: 0.049 vs MC 0.28 at sl=5).  Everything above that
    // threshold runs as Brownian motion with the window's own mean
    // increment ν = mean(Δx) (≈0 on a random walk — matches MC), which
    // also covers the a ≥ 0.999 unit-root receipt case.
    let nu_hat = if x.len() >= 2 {
        let mut s = 0.0;
        for i in 1..x.len() {
            s += x[i] - x[i - 1];
        }
        s / (x.len() - 1) as f64
    } else {
        0.0
    };
    let (theta, mu, nu) = if a > 0.0 && a < 0.95 {
        (-a.ln(), c / (1.0 - a).max(1e-6), 0.0)
    } else {
        (0.0, 0.0, nu_hat)
    };
    let d_diff = (sigma_e * sigma_e * 0.5).max(1e-12);
    let ratios = [1.0f64, 1.5, 2.0];
    for (i, &r) in ratios.iter().enumerate() {
        let lo = -1.0f64; // SL at −1 (SL units)
        let hi = r; // TP at +r
        let (pt, _ps) = if scheme == 1 {
            fpt_crank_nicolson(theta, mu, nu, d_diff, lo, hi, 0.0, horizon)
        } else {
            fpt_spectral(theta, mu, nu, d_diff, lo, hi, 0.0, horizon)
        };
        out[i] = if pt.is_finite() { pt.clamp(0.0, 1.0) } else { 0.0 };
    }
    0
}

// ═══════════════════ Langevin energy ratio ═══════════════════

/// Langevin drift/diffusion energy ratio over the window, signed by the
/// net move: drift power = (Σ a_t)² vs diffusion power = Σ b_t² (per-bar
/// estimates a = Δx, b = |Δx − a|…).  Squeezed with tanh to (−1,1).
#[no_mangle]
pub unsafe extern "C" fn p11_langevin_energy(
    p_ptr: *const f64,
    p_len: i64,
    horizon: i64,
    out1: *mut f64,
) -> i32 {
    if p_ptr.is_null() || out1.is_null() {
        return -1;
    }
    let p = std::slice::from_raw_parts(p_ptr, p_len as usize);
    let o = &mut *out1;
    *o = 0.0;
    if p.len() < 8 {
        return -2;
    }
    let win = (horizon as usize).clamp(4, p.len() - 1);
    let seg = &p[p.len() - win - 1..];
    let dx: Vec<f64> = seg.windows(2).map(|w| w[1] - w[0]).collect();
    if dx.is_empty() {
        return -2;
    }
    // drift = local mean reversion fit (AR1 drift term), diffusion = resid σ
    let (_c, _a, sigma_e) = ar1(seg);
    let drift = mean(&dx);
    let drift_energy = (drift * drift) * dx.len() as f64;
    let diff_energy = (sigma_e * sigma_e).max(0.0) * dx.len() as f64;
    let ratio = drift_energy / (diff_energy + 1e-18);
    let sign = if drift > 0.0 {
        1.0
    } else if drift < 0.0 {
        -1.0
    } else {
        0.0
    };
    *o = (ratio.max(0.0).sqrt()).tanh() * sign;
    if !o.is_finite() {
        *o = 0.0;
    }
    0
}

// ═══════════════════ Kramers escape ═══════════════════

/// Kramers escape rate for the fitted OU potential:
///   U(x) = ½θ(x−μ)², barrier at distance b from the minimum,
///   ω = θ (attempt frequency), D = σ²/2,
///   k = (ω/2π)·exp(−ΔU/D),  ΔU = ½θb².
/// Returns log10(max(k, tiny)) so the value stays finite offline.
#[no_mangle]
pub unsafe extern "C" fn p11_kramers_escape(
    p_ptr: *const f64,
    p_len: i64,
    barrier: f64,
    out1: *mut f64,
) -> i32 {
    if p_ptr.is_null() || out1.is_null() {
        return -1;
    }
    let p = std::slice::from_raw_parts(p_ptr, p_len as usize);
    let o = &mut *out1;
    *o = 0.0;
    if p.len() < 8 || !(barrier.is_finite()) || barrier <= 0.0 {
        return -2;
    }
    let x: Vec<f64> = p.iter().map(|v| (v - p[p.len() - 1]) / barrier).collect();
    let (_c, a, sigma_e) = ar1(&x);
    let theta = if a > 0.0 && a < 1.0 { -a.ln() } else { 1e-6 };
    let d_diff = ((sigma_e * sigma_e) * 0.5).max(1e-15);
    let delta_u = 0.5 * theta; // b = 1 in barrier units
    let k = (theta / (2.0 * std::f64::consts::PI)) * (-delta_u / d_diff).exp();
    *o = if k > 0.0 { k.log10() } else { -300.0 };
    if !o.is_finite() {
        *o = -300.0;
    }
    0
}

// ═══════════════════ Kyle's lambda ═══════════════════

/// Causal OLS Kyle λ: regress Δlogp_t on the standardised signed flow
/// q_t = (2·tb_t − v_t)/v_t.  `ret` = per-bar log returns (len n),
/// `tb`/`v` = taker-buy / total volume (len n).  Returns λ (price impact
/// per standardised flow unit).
#[no_mangle]
pub unsafe extern "C" fn p11_kyle_lambda(
    ret_ptr: *const f64,
    tb_ptr: *const f64,
    v_ptr: *const f64,
    n: i64,
    out1: *mut f64,
) -> i32 {
    if ret_ptr.is_null() || tb_ptr.is_null() || v_ptr.is_null() || out1.is_null() {
        return -1;
    }
    let ret = std::slice::from_raw_parts(ret_ptr, n as usize);
    let tb = std::slice::from_raw_parts(tb_ptr, n as usize);
    let v = std::slice::from_raw_parts(v_ptr, n as usize);
    let o = &mut *out1;
    *o = 0.0;
    let nn = ret.len().min(tb.len()).min(v.len());
    if nn < 5 {
        return -2;
    }
    let mut flow = Vec::with_capacity(nn);
    let mut rts = Vec::with_capacity(nn);
    // mirror app.micro_alpha.kyle_lambda EXACTLY: signed net flow
    // (2·tb − v) standardised by its own population std, then the
    // demeaned OLS slope on Δlogp (the old /v scaling was a different
    // parameterisation and missed parity by ~19%).
    for i in 0..nn {
        flow.push(2.0 * tb[i] - v[i]);
        rts.push(ret[i]);
    }
    if flow.len() < 5 {
        return -3;
    }
    let sd = std_pop(&flow);
    if !(sd > 0.0) {
        return -4;
    }
    let xs: Vec<f64> = flow.iter().map(|q| q / sd).collect();
    let mx = mean(&xs);
    let my = mean(&rts);
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..xs.len() {
        num += (xs[i] - mx) * (rts[i] - my);
        den += (xs[i] - mx) * (xs[i] - mx);
    }
    if den <= 1e-18 {
        return -4;
    }
    *o = num / den;
    if !o.is_finite() {
        *o = 0.0;
    }
    0
}

// ═══════════════════ 8 physics-block votes ═══════════════════

fn logc(c: &[f64]) -> Vec<f64> {
    c.iter().map(|v| v.max(1e-12).ln()).collect()
}
fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}
fn clip(x: f64) -> f64 {
    clamp(x, -1.0, 1.0)
}

/// The 8 votes of `app/physics_blocks.py` as one native call.
/// `closes` (len n), `volumes` (len n or 0), `W` window.  Returns the 8
/// direction votes in registry order (kinematics, spectral, statmech,
/// thermo, elasticity, boltzmann, potential, diffusion).
#[no_mangle]
pub unsafe extern "C" fn p11_physics_votes(
    c_ptr: *const f64,
    c_len: i64,
    v_ptr: *const f64,
    v_len: i64,
    w: i64,
    out8: *mut f64,
) -> i32 {
    if c_ptr.is_null() || out8.is_null() {
        return -1;
    }
    let closes = std::slice::from_raw_parts(c_ptr, c_len as usize);
    let vols = if v_ptr.is_null() || v_len <= 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(v_ptr, v_len as usize)
    };
    let out = std::slice::from_raw_parts_mut(out8, 8);
    for v in out.iter_mut() {
        *v = 0.0;
    }
    let w = (w as usize).clamp(8, closes.len());
    if closes.len() < w + 2 {
        return -2;
    }
    let lc = logc(closes);
    let i0 = lc.len() - w;
    let win = &lc[i0..];
    let r: Vec<f64> = win.windows(2).map(|x| x[1] - x[0]).collect();
    if r.len() < 6 {
        return -3;
    }
    let last = r.len() - 1;
    // 1 kinematics — velocity/acceleration of log-price
    {
        let v1: Vec<f64> = r.windows(2).map(|x| x[1] - x[0]).collect();
        let acc = if v1.len() >= 2 {
            let vv = mean(&v1);
            let d: Vec<f64> = v1.windows(2).map(|x| x[1] - x[0]).collect();
            (mean(&d) / (std_pop(&v1) + 1e-12)) * (if vv > 0.0 { 1.0 } else { -1.0 })
        } else {
            0.0
        };
        out[0] = clip(acc.tanh());
    }
    // 2 spectral — dominant FFT band direction (Goertzel at 2 freqs)
    {
        let n = r.len();
        let goertzel = |freq: f64| -> (f64, f64) {
            let wr = 2.0 * std::f64::consts::PI * freq;
            let (mut cos2, mut sin2) = (wr.cos(), wr.sin());
            let coeff = 2.0 * cos2;
            let (mut s0, mut s1, mut s2) = (0.0f64, 0.0f64, 0.0f64);
            for &xv in r.iter() {
                s0 = xv + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let re = s1 - s2 * cos2;
            let im = s2 * sin2;
            (re, im)
        };
        let f1 = 2.0 / n as f64;
        let f2 = 4.0 / n as f64;
        let (re1, im1) = goertzel(f1);
        let (re2, im2) = goertzel(f2);
        let p1 = re1 * re1 + im1 * im1;
        let p2 = re2 * re2 + im2 * im2;
        let (re, im) = if p1 >= p2 { (re1, im1) } else { (re2, im2) };
        // phase advance between the two most recent samples of the band
        let ph = (im.atan2(re)).sin(); // ≈ direction of the band at the edge
        out[1] = clip(ph * 2.0);
    }
    // 3 statmech — OU restoring force
    {
        let (_c1, a, _s) = ar1(win);
        let force = (1.0 - a) * win[last];
        out[2] = clip((force * 40.0).tanh());
    }
    // 4 thermo — entropy production rate of the return path
    {
        let m = mean(&r);
        let s = std_pop(&r);
        let mut epr = 0.0;
        for i in 1..r.len() {
            let d = r[i] - r[i - 1];
            epr += d * (r[i] - m) / (s * s + 1e-18);
        }
        out[3] = clip((epr / r.len() as f64 * 5.0).tanh());
    }
    // 5 elasticity — Hooke regression slope of Δr vs r
    {
        let xs = &r[..r.len() - 1];
        let ys: Vec<f64> = r[1..].to_vec();
        let mx = mean(xs);
        let my = mean(&ys);
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..xs.len() {
            num += (xs[i] - mx) * (ys[i] - my);
            den += (xs[i] - mx) * (xs[i] - mx);
        }
        let k = if den > 1e-18 { num / den } else { 0.0 };
        out[4] = clip((-(k - 1.0)) * 2.0); // restoring (k<1) → positive
    }
    // 6 boltzmann — sigmoid of standardized position in the return range
    {
        let rr = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - r.iter().cloned().fold(f64::INFINITY, f64::min);
        let pos = if rr > 1e-12 { (r[last] - r.iter().cloned().fold(f64::INFINITY, f64::min)) / rr } else { 0.5 };
        out[5] = clip(sig((pos - 0.5) * 6.0) * 2.0 - 1.0);
    }
    // 7 potential — −log ρ(price) gradient over the price histogram
    {
        let pmin = r.iter().cloned().fold(f64::INFINITY, f64::min);
        let pmax = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let bins = 12usize;
        let mut hist = vec![0.0f64; bins];
        let span = (pmax - pmin).max(1e-12);
        for &xv in r.iter() {
            let bi = (((xv - pmin) / span) * bins as f64) as usize;
            hist[bi.min(bins - 1)] += 1.0;
        }
        let bi_now = (((r[last] - pmin) / span) * bins as f64) as usize;
        let bi_now = bi_now.min(bins - 1);
        let d_left = if bi_now > 0 { hist[bi_now] - hist[bi_now - 1] } else { 0.0 };
        let d_right = if bi_now + 1 < bins {
            hist[bi_now + 1] - hist[bi_now]
        } else {
            0.0
        };
        out[6] = clip(((d_right - d_left) / (hist[bi_now] + 1.0)) * 2.0);
    }
    // 8 diffusion — SNR of the return walk (drift / diffusivity)
    {
        let m = mean(&r);
        let s = std_pop(&r);
        let snr = m / (s + 1e-12) * (r.len() as f64).sqrt();
        out[7] = clip(snr.tanh());
    }
    let _ = (vols, last);
    for v in out.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    0
}
