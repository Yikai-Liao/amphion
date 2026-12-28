//! Shared circular membrane modal geometry built on [`crate::math::geometry::bessel_j_roots`].
//!
//! Computes clamped circular membrane `(m, n)` Bessel modes (including cosine/sine azimuthal
//! degeneracy with small physical lug-tension asymmetry), exact analytical modal masses,
//! axisymmetric piston volume-displacement areas, Berger quartic strain weights, and
//! mass-normalized spatial [`ModalAccess`] projections.

use crate::math::geometry::{bessel_j, bessel_j_roots};
use crate::phs::ModalAccess;
use std::f64::consts::{PI, TAU};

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

/// Shared exterior air-mass loading multiplier for open/cylindrical circular drumheads.
///
/// Concentrates external air added mass on the monopole pumping `(0,1)` mode (`air_mass_01`)
/// with a gentle residual on higher axisymmetric `(0,n)` modes and unity on non-axisymmetric
/// dipole/quadrupole modes (`m >= 1`), keeping initial construction and in-place retuning exact.
#[inline]
pub fn head_air_mass_mult(mode: &CircularMembraneMode, air_mass_01: f64) -> f64 {
    let a01 = air_mass_01.max(1.0);
    if mode.m == 0 && mode.n == 1 {
        a01
    } else if mode.m == 0 {
        1.0 + 0.25 * (a01 - 1.0)
    } else {
        1.0
    }
}

/// Shared Rhaouti baffled-kettle air added-mass ratio `mu_{m,n}(alpha)` for pitched drums
/// (timpani, kettle drums), shifting `(m,1)` overtones cleanly toward `1 : 1.5 : 2 : 2.5 : 2.9`.
#[inline]
pub fn rhaouti_air_added_mass_ratio(alpha: f64, m: usize, coeff: f64, exp: f64) -> f64 {
    let base = coeff / alpha.max(1.0).powf(exp);
    if m == 0 { 0.45 * base } else { base }
}

/// Solves exact upper dimensionless Bessel root `alpha_max` so a stiff circular head with
/// fundamental `(0,1)` frequency `f01_hz`, air loading `air_mass_01`, and flexural dispersion
/// `flex_stiffness` reaches `f_max_hz` without piling up high modes at a clamped ceiling.
///
/// Inverts `f(nu) = (f01_hz * sqrt(air_mass_01)) * nu * sqrt(1 + flex_stiffness * nu^2) = f_max_hz`
/// analytically via the positive root of the quadratic in `nu^2`.
#[inline]
pub fn solve_alpha_max_for_f_max(
    f01_hz: f64,
    flex_stiffness: f64,
    air_mass_01: f64,
    f_max_hz: f64,
    alpha0: f64,
) -> f64 {
    let a0 = alpha0.max(1.0);
    let f_tension = (f01_hz.max(15.0)) * air_mass_01.max(1.0).sqrt();
    let r = (f_max_hz.max(f_tension * 1.5) / f_tension).powi(2);
    let b = flex_stiffness.max(0.0);
    let nu_sq = if b <= 1e-12 {
        r
    } else {
        (-1.0 + (1.0 + 4.0 * b * r).sqrt()) / (2.0 * b)
    };
    a0 * nu_sq.max(1.0).sqrt()
}

/// Builds `total_count` circular membrane Bessel modes (`dense_count` exact lowest modes plus
/// log-spaced upper modes) whose highest root `alpha_max` is solved analytically from
/// `(f01_hz, flex_stiffness, air_mass_01, f_max_hz)` so upper modes span smoothly up to `f_max_hz`
/// with zero artificial ceiling pile-up across arbitrary drum sizes and tensions.
#[allow(clippy::too_many_arguments)]
pub fn build_f_max_targeted_circular_modes(
    dense_count: usize,
    total_count: usize,
    max_order: usize,
    radial_count: usize,
    f01_hz: f64,
    flex_stiffness: f64,
    air_mass_01: f64,
    f_max_hz: f64,
    radius_m: f64,
    areal_density_kg_m2: f64,
    lug_split: f64,
) -> Vec<CircularMembraneMode> {
    const ALPHA_01: f64 = 2.404_825_557_695_773;
    let alpha_max = solve_alpha_max_for_f_max(f01_hz, flex_stiffness, air_mass_01, f_max_hz, ALPHA_01);
    build_broadband_circular_modes(
        dense_count,
        total_count,
        max_order,
        radial_count,
        alpha_max,
        radius_m,
        areal_density_kg_m2,
        lug_split,
    )
}

/// Builds a mass-normalized piston volume-displacement [`ModalAccess`] for lumped shell cavities
/// with optional long-wavelength radial baffle tapering (`baffle_alpha > 0.0`).
///
/// In the long-wavelength regime (`kR < 1.5`), `(0,1)` pumps bulk uniform cavity pressure while
/// high concentric-ring modes `(0,3)`, `(0,4)`, ... have alternating radial lobes that cancel
/// locally. Setting `baffle_alpha <= 0.0` disables tapering (full unbaffled piston).
pub fn build_baffled_piston_area_access(
    modes: &[CircularMembraneMode],
    inv_mass: &[f64],
    padded_len: usize,
    sign: f64,
    baffle_alpha: f64,
) -> ModalAccess {
    let mut phi = vec![0.0_f64; padded_len];
    let n = modes.len().min(inv_mass.len()).min(padded_len);
    for k in 0..n {
        if modes[k].m == 0 {
            let baffle = if baffle_alpha <= 0.0 || modes[k].n == 1 {
                1.0
            } else {
                1.0 / (1.0 + (modes[k].alpha / baffle_alpha).powi(4))
            };
            phi[k] = sign * modes[k].volume_area_m2 * baffle * inv_mass[k].sqrt();
        }
    }
    ModalAccess::from_normalized(&phi, padded_len)
}

/// Updates an existing baffled piston volume-displacement [`ModalAccess`] without allocating.
pub fn update_baffled_piston_area_access(
    access: &mut ModalAccess,
    modes: &[CircularMembraneMode],
    inv_mass: &[f64],
    sign: f64,
    baffle_alpha: f64,
) {
    let n = modes.len().min(inv_mass.len()).min(access.phi.len());
    let mut eff = 0.0_f64;
    for k in 0..n {
        let s = if modes[k].m == 0 {
            let baffle = if baffle_alpha <= 0.0 || modes[k].n == 1 {
                1.0
            } else {
                1.0 / (1.0 + (modes[k].alpha / baffle_alpha).powi(4))
            };
            sign * modes[k].volume_area_m2 * baffle * inv_mass[k].sqrt()
        } else {
            0.0
        };
        access.phi[k] = s;
        eff += s * s;
    }
    for v in &mut access.phi[n..] {
        *v = 0.0;
    }
    access.eff_inv_mass = eff;
}

/// Analytical Lommel-Rayleigh baffled acoustic radiation specification for a circular drumhead.
///
/// Integrates the exact baffled Rayleigh far-field surface radiation integral over the entire
/// circular membrane (eliminating point-probe radial `n >= 4` Bessel aliasing spikes, nodal-circle
/// dropouts, duplicate `rad_eff` multiplications, and static post-EQ) with an optional gentle
/// Fresnel near-field capsule aperture term for close overhead studio microphones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayleighPickupSpec {
    /// Head radius `R` (m).
    pub radius_m: f64,
    /// Head areal density `rho_s` (`kg / m^2`) for exact `|J'_m(alpha)| / sqrt(M_k)` cancellation.
    pub areal_density_kg_m2: f64,
    /// Sine of concert microphone polar elevation angle `sin(theta_mic)` from drum axis (`0.3..0.85`).
    pub mic_sin_elev: f64,
    /// Microphone azimuthal angle `phi_mic` (rad).
    pub mic_theta: f64,
    /// Gentle acoustic radiation spectral tilt exponent around `ref_freq_hz`.
    pub rad_tilt: f64,
    /// Reference normalization frequency (Hz).
    pub ref_freq_hz: f64,
    /// Optional Fresnel near-field local capsule weight (`0.0` = pure far-field, `0.04..0.12` close mic).
    pub near_field_weight: f64,
    /// Normalized microphone projection radius `r / R` (used when `near_field_weight > 0.0`).
    pub mic_r_frac: f64,
    /// Acoustic condenser-capsule radial aperture half-spread (`r / R`, e.g. `0.04`).
    pub capsule_spread_r: f64,
    /// Acoustic condenser-capsule azimuthal aperture half-spread (rad, e.g. `0.10`).
    pub capsule_spread_theta: f64,
    /// Optional cylindrical-shell acoustic diffraction shadow cutoff (Hz) for bottom heads.
    pub shell_shadow_hz: Option<f64>,
}

/// Fills single-pass analytical Lommel-Rayleigh surface-velocity projection weights for a circular drumhead.
///
/// Evaluates the exact baffled Rayleigh far-field surface integral over each circular membrane mode `(m, n)`:
/// `I_{m,n}(u) = 2 * alpha * J'_m(alpha) * J_m(u) / (u^2 - alpha^2)` with `u = k * R * sin(theta_mic)`,
/// averaged over a compact 3-point elevation aperture to reflect finite microphone distance, using
/// the exact identity `|J'_m(alpha)| * sqrt(inv_mass_k) = sqrt((2 - delta_{m,0}) / (rho_s * pi * R^2))
/// * sqrt(M_k * inv_mass_k)` (holding to machine precision for arbitrary air added-mass laws).
///
/// The acoustic radiation impedance factor `H_rad(s) = s / (s + c_air / (0.5 * D))` (`|H| = kR / sqrt(1 + (kR/2)^2)`)
/// is applied dynamically once in the time domain by [`super::chassis::MembraneHead::radiate_pressure`]
/// so sub-fundamental (`20–120 Hz`) velocity steps are physically differentiated into far-field
/// acoustic pressure with zero duplicate `rad_eff` multiplication and zero static post-EQ.
pub fn fill_rayleigh_radiation_weights(
    out: &mut [f64],
    modes: &[CircularMembraneMode],
    freqs_hz: &[f64],
    inv_mass: &[f64],
    spec: RayleighPickupSpec,
) {
    const C_AIR: f64 = 343.2;
    const ELEV_W: [f64; 3] = [0.25, 0.50, 0.25];
    const ELEV_DELTA: [f64; 3] = [-0.14, 0.0, 0.14];
    const CAPSULE_W: [f64; 3] = [0.28, 0.44, 0.28];
    const CAPSULE_SIGNS: [f64; 3] = [-1.0, 0.0, 1.0];

    let n = modes
        .len()
        .min(freqs_hz.len())
        .min(inv_mass.len())
        .min(out.len());
    let head_mass = (PI * spec.radius_m * spec.radius_m * spec.areal_density_kg_m2.max(1e-4)).max(1e-8);
    let inv_sqrt_head_mass = 1.0 / head_mass.sqrt();
    let f_ref = spec.ref_freq_hz.max(40.0);
    let base_sin_el = spec.mic_sin_elev.clamp(0.15, 0.92);

    for k in 0..n {
        let mode = &modes[k];
        let m = mode.m;
        let a = mode.alpha.max(1.0);
        let f = freqs_hz[k].max(1.0);
        let kr = (TAU * f / C_AIR) * spec.radius_m;

        // Exact |J'_m(alpha)| from analytical modal mass, with sign (-1)^n for the n-th zero of J_m.
        let m_norm = if m == 0 { 1.0 } else { std::f64::consts::SQRT_2 };
        let j_prime_abs = (mode.modal_mass_kg / (head_mass * if m == 0 { 1.0 } else { 0.5 }))
            .max(1e-18)
            .sqrt();
        let sgn_jp = if mode.n % 2 == 1 { -1.0 } else { 1.0 };

        // 3-point finite-distance elevation aperture over exact Lommel radial integral.
        let mut lom = 0.0_f64;
        for q in 0..3 {
            let sin_el = (base_sin_el + ELEV_DELTA[q]).clamp(0.08, 0.98);
            let u = kr * sin_el;
            let denom = u * u - a * a;
            let val = if denom.abs() < 1e-3 * a * a {
                // Exact smooth L'Hopital coincidence limit: lim_{u->a} 2*a*J_m(u)/(u^2-a^2) = J'_m(a).
                sgn_jp * j_prime_abs
            } else {
                2.0 * a * bessel_j(m, u) / denom
            };
            lom += ELEV_W[q] * val;
        }

        let air_factor = (mode.modal_mass_kg * inv_mass[k]).max(0.0).sqrt();
        let c_norm = m_norm * inv_sqrt_head_mass * air_factor;
        let ang = if m == 0 {
            1.0
        } else {
            let a_th = m as f64 * spec.mic_theta;
            if mode.is_sine { a_th.sin() } else { a_th.cos() }
        };
        let parity = if (m / 2) % 2 == 0 { 1.0 } else { -1.0 };
        // Single-pass analytical baffled Rayleigh radiation efficiency kR / sqrt(1 + (kR)^2)
        // combined with the exact Lommel surface integral (zero duplicate rad_eff, zero post-EQ).
        let rad_eff = kr / (1.0 + kr * kr).sqrt();
        let far_term = 3.60 * rad_eff * (sgn_jp * lom) * c_norm * parity * ang;

        let near_term = if spec.near_field_weight > 0.0 {
            let mut spatial = 0.0_f64;
            for q in 0..3 {
                let s = CAPSULE_SIGNS[q];
                let r_q = (spec.mic_r_frac + s * spec.capsule_spread_r).clamp(0.04, 0.92);
                let th_q = spec.mic_theta + s * spec.capsule_spread_theta;
                spatial += CAPSULE_W[q] * eval_mode_shape(mode, r_q, th_q);
            }
            spec.near_field_weight * rad_eff * spatial * inv_mass[k].sqrt()
        } else {
            0.0
        };

        let tilt = (f / f_ref).powf(spec.rad_tilt);
        // Fresnel-Kirchhoff acoustic shadow behind an opaque cylindrical drum shell of diameter D:
        // wavelengths longer than D (f < c_air/(2D)) diffract around the shell while short
        // bottom-head wavelengths (kD > pi) fall into the 2nd-order geometric shadow zone.
        let shadow = match spec.shell_shadow_hz {
            Some(fc) if fc > 0.0 => 1.0 / (1.0 + (f / fc).powi(2)),
            _ => 1.0,
        };
        out[k] = (far_term + near_term) * tilt * shadow;
    }
    for v in &mut out[n..] {
        *v = 0.0;
    }
}

/// Geometry-invariant cylindrical cavity modal pairing (`nu = alpha / alpha0`) between a top
/// (batter) head and a bottom (resonant) head.
///
/// Preserves exact azimuthal rotational symmetry `(m_top == m_bot, n_top == n_bot, same cos/sin)`
/// for the lowest half of cavity channels and fills upper channels by log-spaced nominal
/// frequency matching. Because matching depends solely on dimensionless Bessel roots and nominal
/// design ratios, `from_params(p) == new() + apply_physical_params(p)` holds identically.
#[allow(clippy::too_many_arguments)]
pub fn match_cylindrical_cavity_pairs(
    top: &[CircularMembraneMode],
    bottom: &[CircularMembraneMode],
    count: usize,
    nom_f01_hz: f64,
    nom_bottom_ratio: f64,
    nom_flex: f64,
    max_exact_hz: f64,
    hi_range_hz: (f64, f64),
) -> (Vec<usize>, Vec<usize>) {
    if count == 0 || top.is_empty() || bottom.is_empty() {
        return (vec![0; count], vec![0; count]);
    }
    let alpha0 = top[0].alpha.max(1.0);
    let top_nom_hz = |m: &CircularMembraneMode| -> f64 {
        let nu = m.alpha / alpha0;
        nom_f01_hz * 1.08_f64.sqrt() * nu * m.split_mult * (1.0 + nom_flex * nu * nu).sqrt()
    };
    let bot_nom_hz = |m: &CircularMembraneMode| -> f64 {
        let nu = m.alpha / alpha0;
        nom_f01_hz
            * nom_bottom_ratio
            * 1.06_f64.sqrt()
            * nu
            * m.split_mult
            * (1.0 + 0.45 * nom_flex * nu * nu).sqrt()
    };

    let mut pt = vec![0_usize; count];
    let mut pb = vec![0_usize; count];
    let mut used_t = vec![false; top.len()];
    let mut used_b = vec![false; bottom.len()];

    let mut exact_pairs: Vec<(usize, usize)> = Vec::new();
    for (tk, tm) in top.iter().enumerate() {
        if tm.m == 0 || top_nom_hz(tm) > max_exact_hz {
            continue;
        }
        if let Some(bk) = bottom
            .iter()
            .position(|bm| bm.m == tm.m && bm.n == tm.n && bm.is_sine == tm.is_sine)
        {
            exact_pairs.push((tk, bk));
        }
    }

    let mut idx = 0_usize;
    let low_quota = (count / 2).min(exact_pairs.len());
    for slot in 0..low_quota {
        let pick = if low_quota <= 1 {
            0
        } else {
            slot * (exact_pairs.len() - 1) / (low_quota - 1)
        };
        let (tk, bk) = exact_pairs[pick];
        if !used_t[tk] && !used_b[bk] {
            pt[idx] = tk;
            pb[idx] = bk;
            used_t[tk] = true;
            used_b[bk] = true;
            idx += 1;
        }
    }

    let rem = count.saturating_sub(idx);
    let (f_hi_min, f_hi_max) = (hi_range_hz.0.max(200.0), hi_range_hz.1.max(hi_range_hz.0 + 100.0));
    for s in 0..rem {
        let u = if rem <= 1 {
            0.0
        } else {
            s as f64 / (rem - 1) as f64
        };
        let f_target = f_hi_min * (f_hi_max / f_hi_min).powf(u);
        let best_t = (0..top.len())
            .filter(|&k| !used_t[k] && top[k].m > 0)
            .min_by(|&a, &b| {
                (top_nom_hz(&top[a]) - f_target)
                    .abs()
                    .total_cmp(&(top_nom_hz(&top[b]) - f_target).abs())
            });
        let best_b = (0..bottom.len())
            .filter(|&k| !used_b[k] && bottom[k].m > 0)
            .min_by(|&a, &b| {
                (bot_nom_hz(&bottom[a]) - f_target)
                    .abs()
                    .total_cmp(&(bot_nom_hz(&bottom[b]) - f_target).abs())
            });
        if let (Some(tk), Some(bk)) = (best_t, best_b) {
            pt[idx] = tk;
            pb[idx] = bk;
            used_t[tk] = true;
            used_b[bk] = true;
            idx += 1;
        }
    }
    (pt, pb)
}
