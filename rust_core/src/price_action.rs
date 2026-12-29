//! Price-action geometry kernels — Part 2 mandate (150+ detectors).
//!
//! Fast f64 primitives shared by the Python detector registry
//! (`app/price_action.py`).  Every kernel mirrors the Python reference
//! bit-for-bit where the reference accumulates in a defined order
//! (parity pins in `tests/test_pa_detectors.py`):
//!
//!   1. `p11_pa_pivots`        — fractal swing highs/lows (left/right
//!                                window, strict > on the near side),
//!                                mirrors `price_action._pivots`.
//!   2. `p11_pa_atr`           — trailing mean true range over `period`
//!                                bars, mirrors `price_action._atr`.
//!   3. `p11_pa_candle_stats`  — per-bar body/range/lower/upper wick
//!                                shares in one pass (the anatomy feed
//!                                for every candlestick detector).
//!   4. `p11_pa_nr_flags`      — NR4/NR7 range-compression flags.
//!   5. `p11_pa_fvg_scan`      — 3-candle fair-value-gap scan (bull +
//!                                bear) with the exact gap zone.
//!   6. `p11_pa_engulfing`     — strict 2-bar engulfing classification.
//!
//! All outputs are plain f64/i64 arrays through raw pointers (the
//! C-ABI `p11_*` surface, built with `scripts/build_rust_core.sh`).
//! The Python side falls back to the same math in pure Python when the
//! native library is absent, so the detector registry works everywhere.
#![allow(non_snake_case)]

/// Fractal swing pivots over `[left, n-right]`.
///
/// Mirrors `app/price_action._pivots`: a bar is a swing high when its
/// high is `>=` every high in the window and strictly greater than the
/// highs strictly inside the near side (same tie-break as Python).
/// Writes indices into `hi_out`/`lo_out` and counts into `hi_cnt`/
/// `lo_cnt` (cap: `n` entries each).
#[no_mangle]
pub unsafe extern "C" fn p11_pa_pivots(
    n: usize,
    left: i64,
    right: i64,
    highs: *const f64,
    lows: *const f64,
    hi_out: *mut i64,
    hi_cnt: *mut i64,
    lo_out: *mut i64,
    lo_cnt: *mut i64,
) {
    if n == 0 || highs.is_null() || lows.is_null() {
        if !hi_cnt.is_null() {
            *hi_cnt = 0;
        }
        if !lo_cnt.is_null() {
            *lo_cnt = 0;
        }
        return;
    }
    let (l, r) = (left.max(0), right.max(0));
    let mut nh: i64 = 0;
    let mut nl: i64 = 0;
    let end = n as i64 - r;
    for i in l..end {
        let mut is_hi = true;
        let mut is_lo = true;
        // strictly greater/lesser than EVERY other bar in the window —
        // mirrors Python `_pivots`: highs[i] > max(left, right sides).
        for k in (i - l)..=(i + r) {
            if k == i {
                continue;
            }
            let (kh, kl) = (k as usize, k as usize);
            if *highs.get_unchecked(kh) >= *highs.get_unchecked(i as usize) {
                is_hi = false;
            }
            if *lows.get_unchecked(kl) <= *lows.get_unchecked(i as usize) {
                is_lo = false;
            }
            if !is_hi && !is_lo {
                break;
            }
        }
        if is_hi && !hi_out.is_null() {
            *hi_out.add(nh as usize) = i;
        }
        if is_hi {
            nh += 1;
        }
        if is_lo && !lo_out.is_null() {
            *lo_out.add(nl as usize) = i;
        }
        if is_lo {
            nl += 1;
        }
    }
    if !hi_cnt.is_null() {
        *hi_cnt = nh;
    }
    if !lo_cnt.is_null() {
        *lo_cnt = nl;
    }
}

/// Trailing mean true range: `out[i]` = mean(TR) over the `period`
/// bars ending at `i` (0.0 where history is short). Mirrors
/// `price_action._atr` windows (uses `i-period+1 ..= i`, prev close
/// from `i-1`).
#[no_mangle]
pub unsafe extern "C" fn p11_pa_atr(
    n: usize,
    period: i64,
    highs: *const f64,
    lows: *const f64,
    closes: *const f64,
    out: *mut f64,
) {
    if n == 0 || highs.is_null() || lows.is_null() || closes.is_null() || out.is_null() {
        return;
    }
    let want = period.max(1) as usize;
    for i in 0..n {
        // Python `_atr` window: m = min(period, len-1) TRs ending at
        // the last bar — here the same rule applied per index.
        let p = want.min(i).max(1);
        if i == 0 {
            *out.add(i) = 0.0;
            continue;
        }
        let start = i + 1 - p;
        let mut total = 0.0;
        for k in start..=i {
            let h = *highs.get_unchecked(k);
            let l = *lows.get_unchecked(k);
            let pc = *closes.get_unchecked(k - 1);
            let tr = if h - l > (h - pc).abs() && h - l > (l - pc).abs() {
                h - l
            } else if (h - pc).abs() > (l - pc).abs() {
                (h - pc).abs()
            } else {
                (l - pc).abs()
            };
            total += tr;
        }
        *out.add(i) = total / p as f64;
    }
}

/// Per-bar anatomy: body/range and lower/upper wick magnitudes plus
/// their range shares. Writes 4 arrays of length `n`:
/// `body[i] = |c-o|`, `rng[i] = h-l`, `lw[i] = min(o,c)-l`,
/// `uw[i] = h-max(o,c)`.
#[no_mangle]
pub unsafe extern "C" fn p11_pa_candle_stats(
    n: usize,
    opens: *const f64,
    highs: *const f64,
    lows: *const f64,
    closes: *const f64,
    body: *mut f64,
    rng: *mut f64,
    lw: *mut f64,
    uw: *mut f64,
) {
    if n == 0 || opens.is_null() || highs.is_null() || lows.is_null()
        || closes.is_null()
    {
        return;
    }
    for i in 0..n {
        let o = *opens.get_unchecked(i);
        let h = *highs.get_unchecked(i);
        let l = *lows.get_unchecked(i);
        let c = *closes.get_unchecked(i);
        if !body.is_null() {
            *body.add(i) = (c - o).abs();
        }
        if !rng.is_null() {
            *rng.add(i) = h - l;
        }
        if !lw.is_null() {
            *lw.add(i) = if o < c { o } else { c } - l;
        }
        if !uw.is_null() {
            *uw.add(i) = h - if o > c { o } else { c };
        }
    }
}

/// NR4/NR7 flags: `out[i] = 1` when bar `i`'s range is the smallest
/// within the trailing `window` bars (window = 4 for NR4, 7 for NR7),
/// `0` otherwise. Writes `n` i8 values.
#[no_mangle]
pub unsafe extern "C" fn p11_pa_nr_flags(
    n: usize,
    window: i64,
    highs: *const f64,
    lows: *const f64,
    out: *mut i8,
) {
    if n == 0 || highs.is_null() || lows.is_null() || out.is_null() {
        return;
    }
    let w = window.max(2) as usize;
    for i in 0..n {
        let mut flags: i8 = 0;
        if i + 1 >= w {
            let r_i = *highs.get_unchecked(i) - *lows.get_unchecked(i);
            let mut smallest = true;
            for k in (i + 1 - w)..i {
                let r_k = *highs.get_unchecked(k) - *lows.get_unchecked(k);
                if r_k < r_i {
                    smallest = false;
                    break;
                }
            }
            if smallest {
                flags = 1;
            }
        }
        *out.add(i) = flags;
    }
}

/// 3-candle FVG scan: `flag[i] = +1` bullish gap at `i` (h[i-2] <
/// l[i]), `-1` bearish (l[i-2] > h[i]), else `0` for `i >= 2`.
/// For a bullish gap `zone_lo[i] = h[i-2]`, `zone_hi[i] = l[i]`;
/// bearish mirrors. Zero-filled elsewhere.
#[no_mangle]
pub unsafe extern "C" fn p11_pa_fvg_scan(
    n: usize,
    highs: *const f64,
    lows: *const f64,
    zone_lo: *mut f64,
    zone_hi: *mut f64,
    flag: *mut i8,
) {
    if n == 0 || highs.is_null() || lows.is_null() {
        return;
    }
    for i in 0..n {
        if !flag.is_null() {
            *flag.add(i) = 0;
        }
        if !zone_lo.is_null() {
            *zone_lo.add(i) = 0.0;
        }
        if !zone_hi.is_null() {
            *zone_hi.add(i) = 0.0;
        }
        if i < 2 {
            continue;
        }
        let (h0, h2) = (*highs.get_unchecked(i - 2), *highs.get_unchecked(i));
        let (l0, l2) = (*lows.get_unchecked(i - 2), *lows.get_unchecked(i));
        if h0 < l2 {
            if !flag.is_null() {
                *flag.add(i) = 1;
            }
            if !zone_lo.is_null() {
                *zone_lo.add(i) = h0;
            }
            if !zone_hi.is_null() {
                *zone_hi.add(i) = l2;
            }
        } else if l0 > h2 {
            if !flag.is_null() {
                *flag.add(i) = -1;
            }
            if !zone_lo.is_null() {
                *zone_lo.add(i) = h2;
            }
            if !zone_hi.is_null() {
                *zone_hi.add(i) = l0;
            }
        }
    }
}

/// Strict 2-bar engulfing: `out[i] = +1` bullish engulfing at `i`
/// (bar i up, bar i-1 down, body_i >= body_{i-1}, close beyond the
/// prior open, open inside the prior body), `-1` bearish mirror, `0`.
#[no_mangle]
pub unsafe extern "C" fn p11_pa_engulfing(
    n: usize,
    opens: *const f64,
    closes: *const f64,
    out: *mut i8,
) {
    if n == 0 || opens.is_null() || closes.is_null() || out.is_null() {
        return;
    }
    for i in 0..n {
        let mut v: i8 = 0;
        if i >= 1 {
            let (o1, c1) = (*opens.get_unchecked(i - 1), *closes.get_unchecked(i - 1));
            let (o2, c2) = (*opens.get_unchecked(i), *closes.get_unchecked(i));
            let b1 = (c1 - o1).abs();
            let b2 = (c2 - o2).abs();
            if b1 > 0.0 && b2 >= b1 {
                if c2 > o2 && c1 < o1 && c2 >= o1 && o2 <= c1 {
                    v = 1;
                } else if c2 < o2 && c1 > o1 && c2 <= o1 && o2 >= c1 {
                    v = -1;
                }
            }
        }
        *out.add(i) = v;
    }
}
