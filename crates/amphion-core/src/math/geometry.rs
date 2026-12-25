//! Acoustic geometry utilities: Bessel `J_n` roots, smooth rim profiles, and selection rules.

use std::f64::consts::{FRAC_PI_4, PI};

/// One root of the integer-order Bessel function `J_m(alpha_{m,n}) = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularModeRoot {
    /// Azimuthal wave number `m >= 0`.
    pub azimuthal_m: usize,
    /// Radial wave number `n >= 1` (1-indexed).
    pub radial_n: usize,
    /// Dimensionless root `alpha_{m,n} > 0`.
    pub root: f64,
}

/// Evaluates the integer-order Bessel function of the first kind `J_order(x)` for `x >= 0`.
///
/// Uses the convergent power series for small arguments and Miller's downward
/// recurrence for larger arguments so accuracy stays near machine precision across
/// all radial orders used by circular membranes, plates, and shells.
pub fn bessel_j(order: usize, x: f64) -> f64 {
    if x == 0.0 {
        return if order == 0 { 1.0 } else { 0.0 };
    }
    if x < 0.0 {
        let sign = if order % 2 == 1 { -1.0 } else { 1.0 };
        return sign * bessel_j(order, -x);
    }
    if x <= 8.0 {
        bessel_j_series(order, x)
    } else if x > 500.0 && order <= 12 {
        bessel_j_asymptotic(order, x)
    } else {
        bessel_j_miller(order, x)
    }
}

fn bessel_j_series(order: usize, x: f64) -> f64 {
    let mut term = 1.0_f64;
    for k in 1..=order {
        term *= x / (2.0 * k as f64);
    }
    let mut sum = term;
    let neg_x2_4 = -0.25 * x * x;
    for k in 1..120 {
        term *= neg_x2_4 / (k * (k + order)) as f64;
        sum += term;
        if term.abs() <= 1e-16 * sum.abs().max(1e-30) {
            break;
        }
    }
    sum
}

fn bessel_j_miller(order: usize, x: f64) -> f64 {
    let m_start = order.max(x.ceil() as usize) + 56;
    let m_even = if m_start % 2 == 0 {
        m_start
    } else {
        m_start + 1
    };
    let mut j_next = 0.0_f64;
    let mut j_curr = 1.0e-30_f64;
    let mut target = 0.0_f64;
    let mut norm = 0.0_f64;
    for k in (1..=m_even).rev() {
        let j_prev = (2.0 * k as f64 / x) * j_curr - j_next;
        if k - 1 == order {
            target = j_prev;
        }
        if (k - 1) % 2 == 0 {
            norm += if k - 1 == 0 { j_prev } else { 2.0 * j_prev };
        }
        if j_prev.abs() > 1e150 {
            let scale = 1e-150;
            j_next = j_curr * scale;
            j_curr = j_prev * scale;
            target *= scale;
            norm *= scale;
        } else {
            j_next = j_curr;
            j_curr = j_prev;
        }
    }
    if norm.abs() <= 1e-300 {
        0.0
    } else {
        target / norm
    }
}

fn bessel_j_asymptotic(order: usize, x: f64) -> f64 {
    let mu = 4.0 * (order as f64) * (order as f64);
    let eight_x = 8.0 * x;
    let p0 = 1.0;
    let p1 = -(mu - 1.0) * (mu - 9.0) / (2.0 * eight_x * eight_x);
    let p2 = (mu - 1.0) * (mu - 9.0) * (mu - 25.0) * (mu - 49.0) / (24.0 * eight_x.powi(4));
    let q0 = (mu - 1.0) / eight_x;
    let q1 = -(mu - 1.0) * (mu - 9.0) * (mu - 25.0) / (6.0 * eight_x.powi(3));
    let chi = x - (0.5 * order as f64 + 0.25) * PI;
    let (s, c) = chi.sin_cos();
    (2.0 / (PI * x)).sqrt() * ((p0 + p1 + p2) * c - (q0 + q1) * s)
}

/// Computes the first `radial_count` positive zeros of `J_m` for `m in 0..=max_order`, sorted ascending.
pub fn bessel_j_roots(max_order: usize, radial_count: usize) -> Vec<CircularModeRoot> {
    let mut roots = Vec::with_capacity((max_order + 1) * radial_count);
    let step = FRAC_PI_4 * 0.5;
    for m in 0..=max_order {
        let mut low = (m as f64).max(0.05);
        let mut low_val = bessel_j(m, low);
        for radial in 1..=radial_count {
            let mut high = low + step;
            while low_val * bessel_j(m, high) > 0.0 {
                high += step;
            }
            for _ in 0..60 {
                let mid = 0.5 * (low + high);
                let mid_val = bessel_j(m, mid);
                if low_val * mid_val > 0.0 {
                    low = mid;
                    low_val = mid_val;
                } else {
                    high = mid;
                }
            }
            let root = 0.5 * (low + high);
            roots.push(CircularModeRoot {
                azimuthal_m: m,
                radial_n: radial,
                root,
            });
            low = high + 0.02;
            low_val = bessel_j(m, low);
        }
    }
    roots.sort_unstable_by(|a, b| a.root.total_cmp(&b.root));
    roots
}

/// Strictly `C^infinity` curved-bight soundboard rim profile `y(x)` and exact spatial derivatives `(y, y', y'')`.
///
/// Evaluated at normalized chord coordinate `u = x / lx` in `[0, 1]` with zero clamping kink at `u = 0`.
#[inline]
pub fn eval_smooth_rim_y(u: f64, lx: f64, ly: f64, b_depth: f64, b_exp: f64) -> (f64, f64, f64) {
    let u0 = 1.0e-3;
    let uu = u.max(0.0) + u0;
    let u0_p = u0.powf(b_exp);
    let denom = ((1.0 + u0).powf(b_exp) - u0_p).max(1.0e-12);
    let f = (uu.powf(b_exp) - u0_p) / denom;
    let fp = (b_exp * uu.powf(b_exp - 1.0)) / denom;
    let fpp = (b_exp * (b_exp - 1.0) * uu.powf(b_exp - 2.0)) / denom;
    let y = ly * (1.0 - b_depth * f);
    let yp = -ly * b_depth * fp / lx;
    let ypp = -ly * b_depth * fpp / (lx * lx);
    (y, yp, ypp)
}

/// Axisymmetric angular-momentum selection rule `m_p = |m_j +/- m_k|` for circular plates and shells.
///
/// Per Thomas, Touzé & Chaigne (2005), the Monge-Ampère modal triple integral vanishes identically
/// unless the Airy stress azimuthal number `m_p` satisfies this triad rule.
#[inline]
pub const fn axisymmetric_selection_allowed(m_p: usize, m_j: usize, m_k: usize) -> bool {
    m_p == m_j + m_k || m_p == m_j.abs_diff(m_k)
}
