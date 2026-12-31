//! Adaptive-width `fearless_simd` kernels for SoA modal banks (`f64s` and `f32s`).
//!
//! Dispatches automatically across AVX-512 (`f64x8`/`f32x16`), AVX2 (`f64x4`/`f32x8`),
//! NEON/SSE2 (`f64x2`/`f32x4`), and scalar fallback with `#![forbid(unsafe_code)]`.

use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Returns the active hardware SIMD lane width for `f64` vectors.
pub fn detected_f64_lanes() -> usize {
    let level = Level::new();
    dispatch!(level, simd => lanes_f64(simd))
}

/// Returns the active hardware SIMD lane width for `f32` vectors.
pub fn detected_f32_lanes() -> usize {
    let level = Level::new();
    dispatch!(level, simd => lanes_f32(simd))
}

#[simd]
fn lanes_f64<S: Simd>(_: S) -> usize {
    S::f64s::LEN
}

#[simd]
fn lanes_f32<S: Simd>(_: S) -> usize {
    S::f32s::LEN
}

/// Computes `sum_i a[i] * b[i]` using adaptive-width `f64s` SIMD lanes.
#[inline]
pub fn dot_f64(level: Level, a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    dispatch!(level, simd => dot_f64_impl(simd, a, b))
}

#[simd]
fn dot_f64_impl<S: Simd>(simd: S, a: &[f64], b: &[f64]) -> f64 {
    let lanes = S::f64s::LEN;
    let n = a.len().min(b.len());
    let vec_end = (n / lanes) * lanes;
    let mut acc = S::f64s::splat(simd, 0.0);
    let mut i = 0;
    while i < vec_end {
        let va = S::f64s::from_slice(simd, &a[i..i + lanes]);
        let vb = S::f64s::from_slice(simd, &b[i..i + lanes]);
        acc += va * vb;
        i += lanes;
    }
    let mut total: f64 = acc.as_slice().iter().copied().sum();
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// Computes `y[i] += alpha * x[i]` in place using adaptive-width `f64s` SIMD lanes.
#[inline]
pub fn axpy_f64(level: Level, alpha: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    dispatch!(level, simd => axpy_f64_impl(simd, alpha, x, y));
}

#[simd]
fn axpy_f64_impl<S: Simd>(simd: S, alpha: f64, x: &[f64], y: &mut [f64]) {
    let lanes = S::f64s::LEN;
    let n = x.len().min(y.len());
    let vec_end = (n / lanes) * lanes;
    let va = S::f64s::splat(simd, alpha);
    let mut i = 0;
    while i < vec_end {
        let vx = S::f64s::from_slice(simd, &x[i..i + lanes]);
        let vy = S::f64s::from_slice(simd, &y[i..i + lanes]);
        (vy + va * vx).store_slice(&mut y[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        y[i] += alpha * x[i];
        i += 1;
    }
}

/// Computes `sum_i a[i] * b[i]` using adaptive-width `f32s` SIMD lanes.
#[inline]
pub fn dot_f32(level: Level, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    dispatch!(level, simd => dot_f32_impl(simd, a, b))
}

#[simd]
fn dot_f32_impl<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let lanes = S::f32s::LEN;
    let n = a.len().min(b.len());
    let vec_end = (n / lanes) * lanes;
    let mut acc = S::f32s::splat(simd, 0.0);
    let mut i = 0;
    while i < vec_end {
        let va = S::f32s::from_slice(simd, &a[i..i + lanes]);
        let vb = S::f32s::from_slice(simd, &b[i..i + lanes]);
        acc += va * vb;
        i += lanes;
    }
    let mut total: f32 = acc.as_slice().iter().copied().sum();
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// Computes `sum_i w[i] * (q[i]^2 + p[i]^2)` using adaptive-width `f64s` SIMD lanes.
#[inline]
pub fn weighted_energy_f64(level: Level, w: &[f64], q: &[f64], p: &[f64]) -> f64 {
    debug_assert_eq!(w.len(), q.len());
    debug_assert_eq!(q.len(), p.len());
    dispatch!(level, simd => weighted_energy_f64_impl(simd, w, q, p))
}

#[simd]
fn weighted_energy_f64_impl<S: Simd>(simd: S, w: &[f64], q: &[f64], p: &[f64]) -> f64 {
    let lanes = S::f64s::LEN;
    let n = w.len().min(q.len()).min(p.len());
    let vec_end = (n / lanes) * lanes;
    let mut acc = S::f64s::splat(simd, 0.0);
    let mut i = 0;
    while i < vec_end {
        let vw = S::f64s::from_slice(simd, &w[i..i + lanes]);
        let vq = S::f64s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f64s::from_slice(simd, &p[i..i + lanes]);
        acc += vw * (vq * vq + vp * vp);
        i += lanes;
    }
    let mut total: f64 = acc.as_slice().iter().copied().sum();
    while i < n {
        total += w[i] * (q[i] * q[i] + p[i] * p[i]);
        i += 1;
    }
    total
}

/// Computes `sum_i a[i] * b[i] * c[i]` using adaptive-width `f64s` SIMD lanes.
#[inline]
pub fn dot3_f64(level: Level, a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());
    dispatch!(level, simd => dot3_f64_impl(simd, a, b, c))
}

#[simd]
fn dot3_f64_impl<S: Simd>(simd: S, a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    let lanes = S::f64s::LEN;
    let n = a.len().min(b.len()).min(c.len());
    let vec_end = (n / lanes) * lanes;
    let mut acc = S::f64s::splat(simd, 0.0);
    let mut i = 0;
    while i < vec_end {
        let va = S::f64s::from_slice(simd, &a[i..i + lanes]);
        let vb = S::f64s::from_slice(simd, &b[i..i + lanes]);
        let vc = S::f64s::from_slice(simd, &c[i..i + lanes]);
        acc += va * vb * vc;
        i += lanes;
    }
    let mut total: f64 = acc.as_slice().iter().copied().sum();
    while i < n {
        total += a[i] * b[i] * c[i];
        i += 1;
    }
    total
}

/// Computes `0.5 * sum_i (q[i]^2 + p[i]^2)` using adaptive-width `f64s` SIMD lanes.
#[inline]
pub fn modal_energy_f64(level: Level, q: &[f64], p: &[f64]) -> f64 {
    debug_assert_eq!(q.len(), p.len());
    dispatch!(level, simd => modal_energy_f64_impl(simd, q, p))
}

#[simd]
fn modal_energy_f64_impl<S: Simd>(simd: S, q: &[f64], p: &[f64]) -> f64 {
    let lanes = S::f64s::LEN;
    let n = q.len().min(p.len());
    let vec_end = (n / lanes) * lanes;
    let mut acc = S::f64s::splat(simd, 0.0);
    let mut i = 0;
    while i < vec_end {
        let vq = S::f64s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f64s::from_slice(simd, &p[i..i + lanes]);
        acc += vq * vq + vp * vp;
        i += lanes;
    }
    let mut total: f64 = acc.as_slice().iter().copied().sum();
    while i < n {
        total += q[i] * q[i] + p[i] * p[i];
        i += 1;
    }
    0.5 * total
}

/// Computes `sum_i w[i] * (q[i]^2 + p[i]^2)` using adaptive-width `f64s` SIMD lanes.
#[inline]
pub fn weighted_modal_energy_f64(level: Level, w: &[f64], q: &[f64], p: &[f64]) -> f64 {
    debug_assert_eq!(w.len(), q.len());
    debug_assert_eq!(q.len(), p.len());
    dispatch!(level, simd => weighted_modal_energy_f64_impl(simd, w, q, p))
}

#[simd]
fn weighted_modal_energy_f64_impl<S: Simd>(simd: S, w: &[f64], q: &[f64], p: &[f64]) -> f64 {
    let lanes = S::f64s::LEN;
    let n = w.len().min(q.len()).min(p.len());
    let vec_end = (n / lanes) * lanes;
    let mut acc = S::f64s::splat(simd, 0.0);
    let mut i = 0;
    while i < vec_end {
        let vw = S::f64s::from_slice(simd, &w[i..i + lanes]);
        let vq = S::f64s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f64s::from_slice(simd, &p[i..i + lanes]);
        acc += vw * (vq * vq + vp * vp);
        i += lanes;
    }
    let mut total: f64 = acc.as_slice().iter().copied().sum();
    while i < n {
        total += w[i] * (q[i] * q[i] + p[i] * p[i]);
        i += 1;
    }
    total
}

/// PLIM-SAV-PH Pass 1: computes midpoint predictor `(q_mid, p_mid) = A_0^{-1} (q, p)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn predict_midpoint_f64(
    level: Level,
    dt: f64,
    omega: &[f64],
    sigma: &[f64],
    inv_denom: &[f64],
    q: &[f64],
    p: &[f64],
    q_mid: &mut [f64],
    p_mid: &mut [f64],
) {
    dispatch!(
        level,
        simd => predict_midpoint_f64_impl(simd, dt, omega, sigma, inv_denom, q, p, q_mid, p_mid)
    );
}

#[allow(clippy::too_many_arguments)]
#[simd]
fn predict_midpoint_f64_impl<S: Simd>(
    simd: S,
    dt: f64,
    omega: &[f64],
    sigma: &[f64],
    inv_denom: &[f64],
    q: &[f64],
    p: &[f64],
    q_mid: &mut [f64],
    p_mid: &mut [f64],
) {
    let lanes = S::f64s::LEN;
    let n = q.len();
    let vec_end = (n / lanes) * lanes;
    let half_dt = S::f64s::splat(simd, 0.5 * dt);
    let v_dt = S::f64s::splat(simd, dt);
    let one = S::f64s::splat(simd, 1.0);
    let mut i = 0;
    while i < vec_end {
        let hw = half_dt * S::f64s::from_slice(simd, &omega[i..i + lanes]);
        let d_sig = one + v_dt * S::f64s::from_slice(simd, &sigma[i..i + lanes]);
        let inv_d = S::f64s::from_slice(simd, &inv_denom[i..i + lanes]);
        let vq = S::f64s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f64s::from_slice(simd, &p[i..i + lanes]);
        let qm = (d_sig * vq + hw * vp) * inv_d;
        let pm = (vp - hw * vq) * inv_d;
        qm.store_slice(&mut q_mid[i..i + lanes]);
        pm.store_slice(&mut p_mid[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        let hw = 0.5 * dt * omega[i];
        let d_sig = 1.0 + dt * sigma[i];
        let inv_d = inv_denom[i];
        q_mid[i] = (d_sig * q[i] + hw * p[i]) * inv_d;
        p_mid[i] = (p[i] - hw * q[i]) * inv_d;
        i += 1;
    }
}

/// PLIM-SAV-PH Pass 3a: scatters port force `force` into midpoint state `(q_mid, p_mid)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn scatter_midpoint_f64(
    level: Level,
    dt: f64,
    force: f64,
    omega: &[f64],
    inv_denom: &[f64],
    phi: &[f64],
    q_mid: &mut [f64],
    p_mid: &mut [f64],
) {
    dispatch!(
        level,
        simd => scatter_midpoint_f64_impl(simd, dt, force, omega, inv_denom, phi, q_mid, p_mid)
    );
}

#[allow(clippy::too_many_arguments)]
#[simd]
fn scatter_midpoint_f64_impl<S: Simd>(
    simd: S,
    dt: f64,
    force: f64,
    omega: &[f64],
    inv_denom: &[f64],
    phi: &[f64],
    q_mid: &mut [f64],
    p_mid: &mut [f64],
) {
    let lanes = S::f64s::LEN;
    let n = q_mid.len();
    let vec_end = (n / lanes) * lanes;
    let h = 0.5 * dt;
    let v_h = S::f64s::splat(simd, h);
    let v_hf = S::f64s::splat(simd, h * force);
    let mut i = 0;
    while i < vec_end {
        let dp = v_hf
            * S::f64s::from_slice(simd, &phi[i..i + lanes])
            * S::f64s::from_slice(simd, &inv_denom[i..i + lanes]);
        let dq = dp * v_h * S::f64s::from_slice(simd, &omega[i..i + lanes]);
        let qm = S::f64s::from_slice(simd, &q_mid[i..i + lanes]) + dq;
        let pm = S::f64s::from_slice(simd, &p_mid[i..i + lanes]) + dp;
        qm.store_slice(&mut q_mid[i..i + lanes]);
        pm.store_slice(&mut p_mid[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        let dp = h * force * phi[i] * inv_denom[i];
        q_mid[i] += dp * h * omega[i];
        p_mid[i] += dp;
        i += 1;
    }
}

/// PLIM-SAV-PH Pass 3b: reflects `q = 2 * q_mid - q` and `p = 2 * p_mid - p`.
#[inline]
pub fn reflect_state_f64(level: Level, q: &mut [f64], p: &mut [f64], q_mid: &[f64], p_mid: &[f64]) {
    dispatch!(level, simd => reflect_state_f64_impl(simd, q, p, q_mid, p_mid));
}

#[simd]
fn reflect_state_f64_impl<S: Simd>(
    simd: S,
    q: &mut [f64],
    p: &mut [f64],
    q_mid: &[f64],
    p_mid: &[f64],
) {
    let lanes = S::f64s::LEN;
    let n = q.len();
    let vec_end = (n / lanes) * lanes;
    let two = S::f64s::splat(simd, 2.0);
    let mut i = 0;
    while i < vec_end {
        let vq = S::f64s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f64s::from_slice(simd, &p[i..i + lanes]);
        let qm = S::f64s::from_slice(simd, &q_mid[i..i + lanes]);
        let pm = S::f64s::from_slice(simd, &p_mid[i..i + lanes]);
        (two * qm - vq).store_slice(&mut q[i..i + lanes]);
        (two * pm - vp).store_slice(&mut p[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        q[i] = 2.0 * q_mid[i] - q[i];
        p[i] = 2.0 * p_mid[i] - p[i];
        i += 1;
    }
}

/// Applies exact 2x2 step matrix `(a_qq, a_qp, a_pq, a_pp)` to `(q, p)` with adaptive `f64s` SIMD.
#[inline]
pub fn step_matrix2x2_f64(
    level: Level,
    a_qq: &[f64],
    a_qp: &[f64],
    a_pq: &[f64],
    a_pp: &[f64],
    q: &mut [f64],
    p: &mut [f64],
) {
    dispatch!(level, simd => step_matrix2x2_f64_impl(simd, a_qq, a_qp, a_pq, a_pp, q, p));
}

#[simd]
fn step_matrix2x2_f64_impl<S: Simd>(
    simd: S,
    a_qq: &[f64],
    a_qp: &[f64],
    a_pq: &[f64],
    a_pp: &[f64],
    q: &mut [f64],
    p: &mut [f64],
) {
    let lanes = S::f64s::LEN;
    let n = q.len();
    let vec_end = (n / lanes) * lanes;
    let mut i = 0;
    while i < vec_end {
        let vq = S::f64s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f64s::from_slice(simd, &p[i..i + lanes]);
        let cqq = S::f64s::from_slice(simd, &a_qq[i..i + lanes]);
        let cqp = S::f64s::from_slice(simd, &a_qp[i..i + lanes]);
        let cpq = S::f64s::from_slice(simd, &a_pq[i..i + lanes]);
        let cpp = S::f64s::from_slice(simd, &a_pp[i..i + lanes]);
        (cqq * vq + cqp * vp).store_slice(&mut q[i..i + lanes]);
        (cpq * vq + cpp * vp).store_slice(&mut p[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        let q0 = q[i];
        let p0 = p[i];
        q[i] = a_qq[i] * q0 + a_qp[i] * p0;
        p[i] = a_pq[i] * q0 + a_pp[i] * p0;
        i += 1;
    }
}

/// Applies exact 2x2 step matrix in `f32` using adaptive `f32s` SIMD lanes.
#[inline]
pub fn step_matrix2x2_f32(
    level: Level,
    a_qq: &[f32],
    a_qp: &[f32],
    a_pq: &[f32],
    a_pp: &[f32],
    q: &mut [f32],
    p: &mut [f32],
) {
    dispatch!(level, simd => step_matrix2x2_f32_impl(simd, a_qq, a_qp, a_pq, a_pp, q, p));
}

#[simd]
fn step_matrix2x2_f32_impl<S: Simd>(
    simd: S,
    a_qq: &[f32],
    a_qp: &[f32],
    a_pq: &[f32],
    a_pp: &[f32],
    q: &mut [f32],
    p: &mut [f32],
) {
    let lanes = S::f32s::LEN;
    let n = q.len();
    let vec_end = (n / lanes) * lanes;
    let mut i = 0;
    while i < vec_end {
        let vq = S::f32s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f32s::from_slice(simd, &p[i..i + lanes]);
        let cqq = S::f32s::from_slice(simd, &a_qq[i..i + lanes]);
        let cqp = S::f32s::from_slice(simd, &a_qp[i..i + lanes]);
        let cpq = S::f32s::from_slice(simd, &a_pq[i..i + lanes]);
        let cpp = S::f32s::from_slice(simd, &a_pp[i..i + lanes]);
        (cqq * vq + cqp * vp).store_slice(&mut q[i..i + lanes]);
        (cpq * vq + cpp * vp).store_slice(&mut p[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        let q0 = q[i];
        let p0 = p[i];
        q[i] = a_qq[i] * q0 + a_qp[i] * p0;
        p[i] = a_pq[i] * q0 + a_pp[i] * p0;
        i += 1;
    }
}

/// Applies cancellation-free incremental `f32` Cayley rotation using adaptive `f32s` SIMD lanes:
/// `q_next = q + (dm1 * q + sn * p)`, `p_next = p + (dm1 * p - sn * q)`,
/// where `dm1 = d * cos(theta) - 1 = d_m1 + delta_cos + d_m1 * delta_cos` and
/// `delta_cos = -2 * a^2 / (1 + a^2)`.
///
/// Avoids catastrophic `1 - a^2` cancellation at low frequencies (e.g. 27.5 Hz at 96 kHz),
/// reducing phase error from `O(eps_f32 / (w * dt))` to `O(eps_f32 * w * dt)`.
#[inline]
pub fn step_cayley_incremental_f32(
    level: Level,
    dm1: &[f32],
    sn: &[f32],
    q: &mut [f32],
    p: &mut [f32],
) {
    dispatch!(level, simd => step_cayley_incremental_f32_impl(simd, dm1, sn, q, p));
}

#[simd]
fn step_cayley_incremental_f32_impl<S: Simd>(
    simd: S,
    dm1: &[f32],
    sn: &[f32],
    q: &mut [f32],
    p: &mut [f32],
) {
    let lanes = S::f32s::LEN;
    let n = q.len();
    let vec_end = (n / lanes) * lanes;
    let mut i = 0;
    while i < vec_end {
        let vq = S::f32s::from_slice(simd, &q[i..i + lanes]);
        let vp = S::f32s::from_slice(simd, &p[i..i + lanes]);
        let vd = S::f32s::from_slice(simd, &dm1[i..i + lanes]);
        let vs = S::f32s::from_slice(simd, &sn[i..i + lanes]);
        (vq + (vd * vq + vs * vp)).store_slice(&mut q[i..i + lanes]);
        (vp + (vd * vp - vs * vq)).store_slice(&mut p[i..i + lanes]);
        i += lanes;
    }
    while i < n {
        let q0 = q[i];
        let p0 = p[i];
        q[i] = q0 + (dm1[i] * q0 + sn[i] * p0);
        p[i] = p0 + (dm1[i] * p0 - sn[i] * q0);
        i += 1;
    }
}
