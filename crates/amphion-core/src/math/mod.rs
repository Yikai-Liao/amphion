//! Pure numerical linear algebra, geometry, and adaptive SIMD kernels.
//!
//! This module has zero upward dependencies on `phs` or `instruments`.

/// Dense symmetric eigensolvers (Cholesky, triangular inverse, Householder `tred2` + implicit QL `tql2`).
pub mod eigen;
/// Circular Bessel roots, smooth rim profiles, and axisymmetric selection rules.
pub mod geometry;
/// Adaptive-width `fearless_simd` vector kernels spanning SSE2, AVX2, AVX-512, and NEON.
pub mod simd;

/// Deterministic radial finite-element shell Galerkin compiler.
pub mod shell_fem;

/// Padding granularity (lanes) shared with `phs::SIMD_PAD`.
pub const SIMD_PAD_LANES: usize = 8;

/// Rounds `len` up to the next multiple of [`SIMD_PAD_LANES`].
#[inline]
pub const fn pad_to_simd(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.div_ceil(SIMD_PAD_LANES) * SIMD_PAD_LANES
    }
}

/// Exact 2x2 damped harmonic oscillator ZOH transition `(c_qq, c_qv, c_vq, c_vv)` for `(w0, sig, dt)`.
pub fn exact_oscillator_zoh_2x2(w0: f64, sig: f64, dt: f64) -> (f64, f64, f64, f64) {
    let e = (-sig * dt).exp();
    if sig < w0 - 1e-12 {
        let wd = (w0 * w0 - sig * sig).sqrt();
        let (s, c) = (wd * dt).sin_cos();
        (
            e * (c + (sig / wd) * s),
            e * (s / wd),
            -e * (w0 * w0 / wd) * s,
            e * (c - (sig / wd) * s),
        )
    } else if sig > w0 + 1e-12 {
        let g = (sig * sig - w0 * w0).sqrt();
        let (sh, ch) = ((g * dt).sinh(), (g * dt).cosh());
        (
            e * (ch + (sig / g) * sh),
            e * (sh / g),
            -e * (w0 * w0 / g) * sh,
            e * (ch - (sig / g) * sh),
        )
    } else {
        (
            e * (1.0 + sig * dt),
            e * dt,
            -e * w0 * w0 * dt,
            e * (1.0 - sig * dt),
        )
    }
}
