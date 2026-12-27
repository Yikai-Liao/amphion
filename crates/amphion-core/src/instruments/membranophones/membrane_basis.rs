//! Shared circular membrane modal geometry built on [`crate::math::geometry::bessel_j_roots`].
//!
//! Computes clamped circular membrane `(m, n)` Bessel modes (including cosine/sine azimuthal
//! degeneracy with small physical lug-tension asymmetry), exact analytical modal masses,
//! axisymmetric piston volume-displacement areas, Berger quartic strain weights, and
//! mass-normalized spatial [`ModalAccess`] projections.

use crate::math::geometry::{bessel_j, bessel_j_roots};
use crate::phs::ModalAccess;
use std::f64::consts::PI;

/// Descriptor for one circular membrane normal mode `(m, n, orientation)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularMembraneMode {
    /// Azimuthal wave number `m >= 0`.
    pub m: usize,
    /// Radial wave number `n >= 1`.
    pub n: usize,
    /// Dimensionless Bessel zero `alpha_{m,n}` where `J_m(alpha_{m,n}) = 0`.
    pub alpha: f64,
    /// `false` = `cos(m * theta)` orientation, `true` = `sin(m * theta)` orientation (`m >= 1`).
    pub is_sine: bool,
    /// Small physical lug-tension azimuthal split multiplier around `1.0`.
    pub split_mult: f64,
    /// Analytical modal mass `m_k` in kg for raw shape `J_m(alpha * r / R) * {cos, sin}(m * theta)`.
    pub modal_mass_kg: f64,
    /// Axisymmetric piston volume integral `A_k = int_Omega psi_k dA` in `m^2` (`0` for `m >= 1`).
    pub volume_area_m2: f64,
}

/// Generates `count` sorted circular membrane modes with cosine/sine doublets for `m >= 1`.
///
/// `lug_split` introduces realistic small azimuthal frequency splitting (e.g. `0.006`) between
/// degenerate `cos(m*theta)` and `sin(m*theta)` pairs caused by tension-rod inhomogeneity.
pub fn build_circular_modes(
    count: usize,
    max_order: usize,
    radial_count: usize,
    radius_m: f64,
    areal_density_kg_m2: f64,
    lug_split: f64,
) -> Vec<CircularMembraneMode> {
    let roots = bessel_j_roots(max_order, radial_count);
    let total_mass = PI * radius_m * radius_m * areal_density_kg_m2.max(1e-4);
    let mut modes = Vec::with_capacity(count);
    for r in roots {
        if modes.len() >= count {
            break;
        }
        let j_next = bessel_j(r.azimuthal_m + 1, r.root);
        let j_sq = (j_next * j_next).max(1e-12);
        if r.azimuthal_m == 0 {
            let m_k = total_mass * j_sq;
            let area = 2.0 * PI * radius_m * radius_m * j_next / r.root;
            modes.push(CircularMembraneMode {
                m: 0,
                n: r.radial_n,
                alpha: r.root,
                is_sine: false,
                split_mult: 1.0,
                modal_mass_kg: m_k,
                volume_area_m2: area,
            });
        } else {
            let m_k = 0.5 * total_mass * j_sq;
            let split = lug_split * (1.0 / (1.0 + 0.15 * r.azimuthal_m as f64));
            modes.push(CircularMembraneMode {
                m: r.azimuthal_m,
                n: r.radial_n,
                alpha: r.root,
                is_sine: false,
                split_mult: 1.0 - 0.5 * split,
                modal_mass_kg: m_k,
                volume_area_m2: 0.0,
            });
            if modes.len() < count {
                modes.push(CircularMembraneMode {
                    m: r.azimuthal_m,
                    n: r.radial_n,
                    alpha: r.root,
                    is_sine: true,
                    split_mult: 1.0 + 0.5 * split,
                    modal_mass_kg: m_k,
                    volume_area_m2: 0.0,
                });
            }
        }
    }
    modes
}

/// Refines a high-order zero of `J_m(x)` near an asymptotic McMahon seed via bisection.
fn refine_bessel_zero(m: usize, seed: f64) -> f64 {
    let mut lo = (seed - 1.2).max(m as f64 + 0.2);
    let mut hi = seed + 1.2;
    let f_lo = bessel_j(m, lo);
    let f_hi = bessel_j(m, hi);
    if f_lo * f_hi > 0.0 {
        // Scan outward in small steps to bracket the nearest sign change cleanly.
        let mut x = lo;
        let mut fx = f_lo;
        let step = 0.25;
        let mut found = false;
        for _ in 0..32 {
            let nx = x + step;
            let fnx = bessel_j(m, nx);
            if fx * fnx <= 0.0 {
                lo = x;
                hi = nx;
                found = true;
                break;
            }
            x = nx;
            fx = fnx;
        }
        if !found {
            return seed;
        }
    }
    let mut fl = bessel_j(m, lo);
    for _ in 0..36 {
        let mid = 0.5 * (lo + hi);
        let fm = bessel_j(m, mid);
        if fl * fm > 0.0 {
            lo = mid;
            fl = fm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Builds `total_count` circular membrane Bessel modes combining `dense_count` exact lowest
/// modes with `total_count - dense_count` log-spaced high-order circular Bessel modes reaching
/// dimensionless root `alpha_max` (spanning up to ~10-12 kHz for crisp stick/mallet transients).
#[allow(clippy::too_many_arguments)]
pub fn build_broadband_circular_modes(
    dense_count: usize,
    total_count: usize,
    max_order: usize,
    radial_count: usize,
    alpha_max: f64,
    radius_m: f64,
    areal_density_kg_m2: f64,
    lug_split: f64,
) -> Vec<CircularMembraneMode> {
    let mut modes = build_circular_modes(
        dense_count.min(total_count),
        max_order,
        radial_count,
        radius_m,
        areal_density_kg_m2,
        lug_split,
    );
    let upper_need = total_count.saturating_sub(modes.len());
    if upper_need == 0 {
        return modes;
    }
    let total_mass = PI * radius_m * radius_m * areal_density_kg_m2.max(1e-4);
    let alpha_start = modes.last().map_or(15.0, |m| m.alpha * 1.04);
    let alpha_end = alpha_max.max(alpha_start * 1.2);

    for i in 0..upper_need {
        let u = (i as f64 + 0.5) / upper_need as f64;
        let target_alpha = alpha_start * (alpha_end / alpha_start).powf(u);
        // Distribute azimuthal orders across 0..24 so spatial strike/pickup shapes never align on nodes.
        let m = ((i * 7 + 3) % 23) + 1;
        // Asymptotic root of J_m(alpha) ~ cos(alpha - m*pi/2 - pi/4) = 0 => alpha ~ (n + m/2 - 1/4)*pi
        let n_est = ((target_alpha / PI) - 0.5 * (m as f64) + 0.25)
            .round()
            .max(2.0) as usize;
        let seed = (n_est as f64 + 0.5 * (m as f64) - 0.25) * PI;
        let alpha = refine_bessel_zero(m, seed);
        let j_next = bessel_j(m + 1, alpha);
        // Fallback to asymptotic J_{m+1}(alpha)^2 ~ 2 / (pi * alpha) if numerical underflow occurs
        let j_sq = (j_next * j_next).max(2.0 / (PI * alpha.max(1.0)) * 0.25);
        let m_k = 0.5 * total_mass * j_sq;
        let is_sine = i % 2 == 1;
        let split = lug_split * (1.0 / (1.0 + 0.1 * m as f64));
        modes.push(CircularMembraneMode {
            m,
            n: n_est,
            alpha,
            is_sine,
            split_mult: if is_sine {
                1.0 + 0.5 * split
            } else {
                1.0 - 0.5 * split
            },
            modal_mass_kg: m_k,
            volume_area_m2: 0.0,
        });
    }
    modes.sort_unstable_by(|a, b| a.alpha.total_cmp(&b.alpha));
    modes
}

/// Evaluates raw spatial mode shape `J_m(alpha * r_frac) * {cos, sin}(m * theta)`.
#[inline]
pub fn eval_mode_shape(mode: &CircularMembraneMode, r_frac: f64, theta_rad: f64) -> f64 {
    let r = r_frac.clamp(0.0, 0.999);
    let radial = bessel_j(mode.m, mode.alpha * r);
    if mode.m == 0 {
        radial
    } else {
        let ang = mode.m as f64 * theta_rad;
        radial * if mode.is_sine { ang.sin() } else { ang.cos() }
    }
}

/// Builds a mass-normalized point [`ModalAccess`] at normalized `(r_frac, theta_rad)`.
///
/// Uses `inv_mass[k].sqrt()` for every mode regardless of current sample-rate culling so the
/// access remains valid across arbitrary [`crate::phs::PassiveSubsystem::prepare`] rate changes.
pub fn build_point_access(
    modes: &[CircularMembraneMode],
    inv_mass: &[f64],
    padded_len: usize,
    r_frac: f64,
    theta_rad: f64,
    sign: f64,
) -> ModalAccess {
    let mut phi = vec![0.0_f64; padded_len];
    let n = modes.len().min(inv_mass.len()).min(padded_len);
    for k in 0..n {
        let raw = eval_mode_shape(&modes[k], r_frac, theta_rad);
        phi[k] = sign * raw * inv_mass[k].sqrt();
    }
    ModalAccess::from_normalized(&phi, padded_len)
}

/// Updates an existing point [`ModalAccess`] in place without heap allocation.
pub fn update_point_access(
    access: &mut ModalAccess,
    modes: &[CircularMembraneMode],
    inv_mass: &[f64],
    r_frac: f64,
    theta_rad: f64,
    sign: f64,
) {
    let n = modes.len().min(inv_mass.len()).min(access.phi.len());
    let mut eff = 0.0_f64;
    for k in 0..n {
        let s = sign * eval_mode_shape(&modes[k], r_frac, theta_rad) * inv_mass[k].sqrt();
        access.phi[k] = s;
        eff += s * s;
    }
    for v in &mut access.phi[n..] {
        *v = 0.0;
    }
    access.eff_inv_mass = eff;
}

/// Builds a mass-normalized piston volume-displacement [`ModalAccess`] for cavity coupling.
///
/// `sign = -1.0` when positive membrane displacement compresses the enclosed cavity.
pub fn build_piston_area_access(
    modes: &[CircularMembraneMode],
    inv_mass: &[f64],
    padded_len: usize,
    sign: f64,
) -> ModalAccess {
    let mut phi = vec![0.0_f64; padded_len];
    let n = modes.len().min(inv_mass.len()).min(padded_len);
    for k in 0..n {
        phi[k] = sign * modes[k].volume_area_m2 * inv_mass[k].sqrt();
    }
    ModalAccess::from_normalized(&phi, padded_len)
}

/// Updates an existing piston volume-displacement [`ModalAccess`] in place without allocating.
pub fn update_piston_area_access(
    access: &mut ModalAccess,
    modes: &[CircularMembraneMode],
    inv_mass: &[f64],
    sign: f64,
) {
    let n = modes.len().min(inv_mass.len()).min(access.phi.len());
    let mut eff = 0.0_f64;
    for k in 0..n {
        let s = sign * modes[k].volume_area_m2 * inv_mass[k].sqrt();
        access.phi[k] = s;
        eff += s * s;
    }
    for v in &mut access.phi[n..] {
        *v = 0.0;
    }
    access.eff_inv_mass = eff;
}

/// Computes exact Berger quartic strain weights `gamma_k = alpha_k^2 / (rho_s * R^2)` padded.
///
/// Matches `int_Omega |grad w|^2 dA = sum_k gamma_k * (q_k / omega_k)^2` in unit-energy
/// [`crate::phs::ModalDiscretization::PrewarpedCayley`] coordinates.
pub fn build_berger_gamma(
    modes: &[CircularMembraneMode],
    padded_len: usize,
    radius_m: f64,
    areal_density_kg_m2: f64,
) -> Box<[f64]> {
    let mut gamma = vec![0.0_f64; padded_len];
    let denom = (areal_density_kg_m2 * radius_m * radius_m).max(1e-8);
    let n = modes.len().min(padded_len);
    for k in 0..n {
        gamma[k] = (modes[k].alpha * modes[k].alpha) / denom;
    }
    gamma.into_boxed_slice()
}

/// Acoustic radiation pickup geometry and spectral tilt specification for a circular head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiationPickupSpec {
    /// Head radius `R` (m).
    pub radius_m: f64,
    /// Normalized microphone projection radius `r / R`.
    pub mic_r_frac: f64,
    /// Microphone projection azimuth angle (rad).
    pub mic_theta: f64,
    /// Radiation spectral tilt exponent around `ref_freq_hz`.
    pub rad_tilt: f64,
    /// Reference normalization frequency (Hz).
    pub ref_freq_hz: f64,
}

/// Computes acoustic radiation pickup weights for a circular membrane mode table.
///
/// Combines baffled acoustic radiation efficiency `(kR)^2 / (1 + (kR)^2)` (naturally
/// suppressing subsonic/DC leakage and emphasizing radiating modes) with spatial pickup
/// projection at `(mic_r_frac, mic_theta)` and optional spectral tilt.
pub fn fill_radiation_weights(
    out: &mut [f64],
    modes: &[CircularMembraneMode],
    freqs_hz: &[f64],
    inv_mass: &[f64],
    spec: RadiationPickupSpec,
) {
    const C_AIR: f64 = 343.2;
    let n = modes
        .len()
        .min(freqs_hz.len())
        .min(inv_mass.len())
        .min(out.len());
    let f_ref = spec.ref_freq_hz.max(40.0);
    for k in 0..n {
        let f = freqs_hz[k].max(1.0);
        let kr = (2.0 * PI * f / C_AIR) * spec.radius_m;
        let rad_eff = (kr * kr / (1.0 + kr * kr)).sqrt();
        let spatial = eval_mode_shape(&modes[k], spec.mic_r_frac, spec.mic_theta);
        // Blend monopole volume radiation with off-axis spatial pickup so axisymmetric
        // and asymmetric modes both project cleanly without zero-node dropouts.
        let mono_term = if modes[k].m == 0 {
            0.65 * modes[k].volume_area_m2 / (PI * spec.radius_m * spec.radius_m)
        } else {
            0.0
        };
        let tilt = (f / f_ref).powf(spec.rad_tilt);
        let hi_rolloff = 1.0 / (1.0 + (f / 11_000.0).powi(4));
        out[k] = (spatial + mono_term) * inv_mass[k].sqrt() * rad_eff * tilt * hi_rolloff;
    }
    for v in &mut out[n..] {
        *v = 0.0;
    }
}
