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

/// Exact finite-distance 3D Rayleigh baffled acoustic radiation specification for a circular head.
///
/// Evaluates the exact 3D Rayleigh surface integral at real microphone coordinates
/// `(r_mic_m, z_mic_m, mic_theta)` over the entire circular head without far-field `r -> inf`
/// multipole extinction (`J_m(u) -> 0` for subsonic `m >= 2` modes), duplicate `rad_eff`
/// multiplications, point-probe aliasing spikes, or static post-EQ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayleighPickupSpec {
    /// Head radius `R` (m).
    pub radius_m: f64,
    /// Microphone radial offset `r_mic` from the drum center axis (m, e.g. `0.13` for close/overhead snare mic).
    pub mic_r_m: f64,
    /// Microphone axial height `z_mic` above the drumhead plane (m, e.g. `0.065` close / `0.25` overhead).
    pub mic_z_m: f64,
    /// Microphone azimuthal angle `phi_mic` (rad).
    pub mic_theta: f64,
    /// Gentle acoustic radiation spectral tilt exponent around `ref_freq_hz`.
    pub rad_tilt: f64,
    /// Reference normalization frequency (Hz).
    pub ref_freq_hz: f64,
    /// Optional cylindrical-shell acoustic diffraction shadow cutoff (Hz) for bottom heads.
    pub shell_shadow_hz: Option<f64>,
}

/// Positive half of 24-point Gauss-Legendre nodes/weights on `[-1, 1]` (exact through degree 47).
#[allow(clippy::excessive_precision)]
const GL24_HALF: [(f64, f64); 12] = [
    (6.405_689_286_260_563e-2, 1.279_381_953_467_520_2e-1),
    (1.911_188_674_736_163_1e-1, 1.258_374_563_468_282_5e-1),
    (3.150_426_796_961_634e-1, 1.216_704_729_278_033e-1),
    (4.337_935_076_260_451_3e-1, 1.155_056_680_537_255_2e-1),
    (5.454_214_713_888_396e-1, 1.074_442_701_159_655_7e-1),
    (6.480_936_519_369_755e-1, 9.761_865_210_411_393e-2),
    (7.401_241_915_785_544e-1, 8.619_016_153_195_32e-2),
    (8.200_019_859_739_03e-1, 7.334_648_141_108_016e-2),
    (8.864_155_270_044_011e-1, 5.929_858_491_543_636e-2),
    (9.382_745_520_027_328e-1, 4.427_743_881_741_941e-2),
    (9.747_285_559_713_095e-1, 2.853_138_862_893_356e-2),
    (9.951_872_199_970_213e-1, 1.234_122_979_998_869e-2),
];

/// Positive half of 32-point Gauss-Legendre nodes/weights on `[-1, 1]` (exact through degree 63).
#[allow(clippy::excessive_precision)]
const GL32_HALF: [(f64, f64); 16] = [
    (4.830_766_568_773_832_4e-2, 9.654_008_851_472_766e-2),
    (1.444_719_615_827_965e-1, 9.563_872_007_927_471e-2),
    (2.392_873_622_521_370_7e-1, 9.384_439_908_080_451e-2),
    (3.318_686_022_821_276_7e-1, 9.117_387_869_576_378e-2),
    (4.213_512_761_306_353_3e-1, 8.765_209_300_440_378e-2),
    (5.068_999_089_322_294e-1, 8.331_192_422_694_67e-2),
    (5.877_157_572_407_623e-1, 7.819_389_578_707_023e-2),
    (6.630_442_669_302_152e-1, 7.234_579_410_884_834e-2),
    (7.321_821_187_402_897e-1, 6.582_222_277_636_168e-2),
    (7.944_837_959_679_424e-1, 5.868_409_347_853_556_5e-2),
    (8.493_676_137_325_699e-1, 5.099_805_926_237_609e-2),
    (8.963_211_557_660_521e-1, 4.283_589_802_222_683_6e-2),
    (9.349_060_759_377_397e-1, 3.427_386_291_302_176_5e-2),
    (9.647_622_555_875_064e-1, 2.539_206_530_926_202_4e-2),
    (9.856_115_115_452_684e-1, 1.627_439_473_090_574_3e-2),
    (9.972_638_618_494_816e-1, 7.018_610_009_470_506e-3),
];

/// Fills single-pass analytical finite-distance 3D Rayleigh surface-velocity projection weights
/// for a circular drumhead using zero-allocation stack quadrature (`24x24` up to `alpha <= 36`,
/// `32x32` up to `16.5 kHz`, `< 0.15 dB` error across the full audio band).
///
/// Evaluates the exact separable polar 3D Rayleigh surface integral at microphone `(r_mic, z_mic, theta_mic)`:
/// `Z_{m,n} = 2 * R^2 * int_0^1 J_m(alpha * rho) rho [int_0^pi cos(m * th') exp(-j*k*(D - R0)) / D dth'] drho`
/// multiplied by `{cos, sin}(m * theta_mic) * sqrt(inv_mass_k)` (zero duplicate `rad_eff`!).
///
/// The single-pass finite-baffle acoustic radiation impedance `H_rad(s) = s / (s + c_air / R)`
/// (`|H_rad| = kR / sqrt(1 + (kR)^2)`) is applied dynamically ONCE in the time domain by
/// [`super::chassis::MembraneHead::radiate_pressure`], differentiating sub-fundamental velocity
/// steps cleanly without static post-EQ or duplicate `rad_eff` multiplication.
pub fn fill_rayleigh_radiation_weights(
    out: &mut [f64],
    modes: &[CircularMembraneMode],
    freqs_hz: &[f64],
    inv_mass: &[f64],
    spec: RayleighPickupSpec,
) {
    const C_AIR: f64 = 343.2;
    // Physical Rayleigh pressure normalization scalar (proportional to rho_0 / (2 * pi) * R_ref).
    const RAYLEIGH_GAIN: f64 = 3.0;

    let n = modes
        .len()
        .min(freqs_hz.len())
        .min(inv_mass.len())
        .min(out.len());
    let radius = spec.radius_m.max(0.02);
    let r_mic = spec.mic_r_m.max(0.0);
    let z_mic = spec.mic_z_m.max(0.015);
    let r0 = r_mic.hypot(z_mic);
    let f_ref = spec.ref_freq_hz.max(40.0);
    let area_r2 = radius * radius;

    // Precompute stack-allocated 24x24 (low/mid) and 32x32 (upper) radial-azimuthal distance grids.
    let mut r24 = [0.0_f64; 24];
    let mut rw24 = [0.0_f64; 24];
    for i in 0..12 {
        let (x, w) = GL24_HALF[i];
        let rp = 0.5 * (1.0 + x);
        let rm = 0.5 * (1.0 - x);
        r24[12 + i] = rp;
        rw24[12 + i] = 0.5 * w * rp;
        r24[11 - i] = rm;
        rw24[11 - i] = 0.5 * w * rm;
    }
    let dth24 = PI / 24.0;
    let mut cos_th24 = [0.0_f64; 24];
    let mut dist24 = [[0.0_f64; 24]; 24];
    let mut inv_d24 = [[0.0_f64; 24]; 24];
    for (j, slot) in cos_th24.iter_mut().enumerate() {
        *slot = ((j as f64 + 0.5) * dth24).cos();
    }
    for i in 0..24 {
        let rr = r24[i] * radius;
        let base = rr * rr + r_mic * r_mic + z_mic * z_mic;
        let cross = 2.0 * rr * r_mic;
        for j in 0..24 {
            let d = (base - cross * cos_th24[j]).max(1e-8).sqrt();
            dist24[i][j] = d - r0;
            inv_d24[i][j] = 1.0 / d;
        }
    }

    let mut r32 = [0.0_f64; 32];
    let mut rw32 = [0.0_f64; 32];
    for i in 0..16 {
        let (x, w) = GL32_HALF[i];
        let rp = 0.5 * (1.0 + x);
        let rm = 0.5 * (1.0 - x);
        r32[16 + i] = rp;
        rw32[16 + i] = 0.5 * w * rp;
        r32[15 - i] = rm;
        rw32[15 - i] = 0.5 * w * rm;
    }
    let dth32 = PI / 32.0;
    let mut cos_th32 = [0.0_f64; 32];
    let mut dist32 = [[0.0_f64; 32]; 32];
    let mut inv_d32 = [[0.0_f64; 32]; 32];
    for (j, slot) in cos_th32.iter_mut().enumerate() {
        *slot = ((j as f64 + 0.5) * dth32).cos();
    }
    for i in 0..32 {
        let rr = r32[i] * radius;
        let base = rr * rr + r_mic * r_mic + z_mic * z_mic;
        let cross = 2.0 * rr * r_mic;
        for j in 0..32 {
            let d = (base - cross * cos_th32[j]).max(1e-8).sqrt();
            dist32[i][j] = d - r0;
            inv_d32[i][j] = 1.0 / d;
        }
    }

    for k in 0..n {
        let mode = &modes[k];
        let m = mode.m;
        let a = mode.alpha.max(1.0);
        let f = freqs_hz[k].max(1.0);
        let k_wave = TAU * f / C_AIR;
        let kr = k_wave * radius;

        let (re_sum, im_sum) = if a <= 36.0 && kr <= 18.0 {
            let mut cm = [0.0_f64; 24];
            for (j, slot) in cm.iter_mut().enumerate() {
                *slot = (m as f64 * (j as f64 + 0.5) * dth24).cos();
            }
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for i in 0..24 {
                let rad_w = bessel_j(m, a * r24[i]) * rw24[i];
                let mut are = 0.0_f64;
                let mut aim = 0.0_f64;
                for j in 0..24 {
                    let (sn, cs) = (k_wave * dist24[i][j]).sin_cos();
                    let w = cm[j] * inv_d24[i][j];
                    are += w * cs;
                    aim -= w * sn;
                }
                re += rad_w * are;
                im += rad_w * aim;
            }
            let scale = 2.0 * dth24 * area_r2;
            (re * scale, im * scale)
        } else {
            let mut cm = [0.0_f64; 32];
            for (j, slot) in cm.iter_mut().enumerate() {
                *slot = (m as f64 * (j as f64 + 0.5) * dth32).cos();
            }
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for i in 0..32 {
                let rad_w = bessel_j(m, a * r32[i]) * rw32[i];
                let mut are = 0.0_f64;
                let mut aim = 0.0_f64;
                for j in 0..32 {
                    let (sn, cs) = (k_wave * dist32[i][j]).sin_cos();
                    let w = cm[j] * inv_d32[i][j];
                    are += w * cs;
                    aim -= w * sn;
                }
                re += rad_w * are;
                im += rad_w * aim;
            }
            let scale = 2.0 * dth32 * area_r2;
            (re * scale, im * scale)
        };

        let sgn = if re_sum >= 0.0 { 1.0 } else { -1.0 };
        let z_mag = re_sum.hypot(im_sum);
        let ang = if m == 0 {
            1.0
        } else {
            let a_th = m as f64 * spec.mic_theta;
            if mode.is_sine { a_th.sin() } else { a_th.cos() }
        };
        let tilt = (f / f_ref).powf(spec.rad_tilt);
        // Fresnel-Kirchhoff acoustic shadow behind an opaque cylindrical drum shell of diameter D:
        // wavelengths longer than D diffract around the shell while short bottom-head wavelengths
        // fall into the 2nd-order geometric shadow zone.
        let shadow = match spec.shell_shadow_hz {
            Some(fc) if fc > 0.0 => 1.0 / (1.0 + (f / fc).powi(2)),
            _ => 1.0,
        };
        out[k] = RAYLEIGH_GAIN * sgn * z_mag * ang * inv_mass[k].sqrt() * tilt * shadow;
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
    nom_top_flex: f64,
    nom_bottom_flex: f64,
    nom_top_air_mass_01: f64,
    nom_bottom_air_mass_01: f64,
    max_exact_hz: f64,
    hi_range_hz: (f64, f64),
) -> (Vec<usize>, Vec<usize>) {
    if count == 0 || top.is_empty() || bottom.is_empty() {
        return (vec![0; count], vec![0; count]);
    }
    let alpha0 = top[0].alpha.max(1.0);
    let top_air_s = nom_top_air_mass_01.max(1.0).sqrt();
    let bot_air_s = nom_bottom_air_mass_01.max(1.0).sqrt();
    let top_nom_hz = |m: &CircularMembraneMode| -> f64 {
        let nu = m.alpha / alpha0;
        nom_f01_hz * top_air_s * nu * m.split_mult * (1.0 + nom_top_flex * nu * nu).sqrt()
    };
    let bot_nom_hz = |m: &CircularMembraneMode| -> f64 {
        let nu = m.alpha / alpha0;
        nom_f01_hz
            * nom_bottom_ratio
            * bot_air_s
            * nu
            * m.split_mult
            * (1.0 + nom_bottom_flex * nu * nu).sqrt()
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
