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
    /// Weyl modal-density multiplicity (`1.0` for exact dense modes; `Delta N_Weyl >= 1.0` for
    /// sparse log-spaced upper representative modes so radiated acoustic power stays isometric).
    pub weyl_mult: f64,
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
                weyl_mult: 1.0,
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
                weyl_mult: 1.0,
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
                    weyl_mult: 1.0,
                });
            }
        }
    }
    modes
}

/// Refines the zero of `J_m(x)` closest to `target` (for `target` above the first turning point
/// of `J_m`) via symmetric outward bracketing followed by bisection.
fn refine_bessel_zero_near(m: usize, target: f64, min_alpha: f64) -> f64 {
    let x0 = target.max(min_alpha).max(m as f64 + 0.5);
    let f0 = bessel_j(m, x0);
    if f0 == 0.0 {
        return x0;
    }
    // Scan symmetrically outward in small steps (`0.20` rad << pi/2) to bracket the nearest zero
    // without crossing multiple roots or dipping below `min_alpha`.
    let step = 0.20;
    let mut lo = x0;
    let mut hi = x0;
    let mut found = false;
    let mut prev_hi = x0;
    let mut prev_fhi = f0;
    let mut prev_lo = x0;
    let mut prev_flo = f0;
    for k in 1..=24 {
        let off = k as f64 * step;
        let x_hi = x0 + off;
        let f_hi = bessel_j(m, x_hi);
        if prev_fhi * f_hi <= 0.0 {
            lo = prev_hi;
            hi = x_hi;
            found = true;
            break;
        }
        prev_hi = x_hi;
        prev_fhi = f_hi;

        let x_lo = x0 - off;
        if x_lo >= min_alpha.max(m as f64 + 0.2) {
            let f_lo = bessel_j(m, x_lo);
            if prev_flo * f_lo <= 0.0 {
                lo = x_lo;
                hi = prev_lo;
                found = true;
                break;
            }
            prev_lo = x_lo;
            prev_flo = f_lo;
        }
    }
    if !found {
        return x0;
    }
    let mut fl = bessel_j(m, lo);
    for _ in 0..42 {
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
/// dimensionless root `alpha_max` (spanning up to ~10-16 kHz for crisp stick/mallet transients).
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
    let dense_len = modes.len();
    let total_mass = PI * radius_m * radius_m * areal_density_kg_m2.max(1e-4);
    let dense_last_alpha = modes.last().map_or(14.5, |m| m.alpha);
    let alpha_start = dense_last_alpha * 1.04;
    let alpha_end = alpha_max.max(alpha_start * 1.2);

    for i in 0..upper_need {
        let u = (i as f64 + 0.5) / upper_need as f64;
        let target_alpha = alpha_start * (alpha_end / alpha_start).powf(u);
        // Keep azimuthal order strictly below the Bessel turning point of `target_alpha`
        // (`j_{m,1} ~ m + 1.86*m^(1/3) < target_alpha`) so the refined zero lands within
        // `<= pi/2` of `target_alpha` with zero spectral holes or frequency pile-ups.
        let m_cap = ((0.50 * target_alpha - 1.5).floor() as usize).clamp(1, 23);
        let m = ((i * 7 + 3) % m_cap) + 1;
        let alpha = refine_bessel_zero_near(m, target_alpha, dense_last_alpha + 0.15);
        let n_est = ((alpha / PI) - 0.5 * (m as f64) + 0.25)
            .round()
            .max(1.0) as usize;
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
            weyl_mult: 1.0,
        });
    }
    modes[dense_len..].sort_unstable_by(|a, b| a.alpha.total_cmp(&b.alpha));
    // Assign exact 2D circular-disk Dirichlet Weyl cumulative multiplicity
    // `N(a) = a^2 / 4 - a / 2` over sorted Voronoi sub-intervals so total modal density
    // across `[dense_last_alpha, alpha_end]` stays smooth and isometric after sorting.
    let weyl_n = |a: f64| 0.25 * a * a - 0.5 * a;
    for i in 0..upper_need {
        let idx = dense_len + i;
        let a_cur = modes[idx].alpha;
        let a_lo = if i == 0 {
            dense_last_alpha.min(a_cur)
        } else {
            0.5 * (modes[idx - 1].alpha + a_cur)
        };
        let a_hi = if i + 1 == upper_need {
            alpha_end.max(a_cur + 0.5 * (a_cur - a_lo))
        } else {
            0.5 * (a_cur + modes[idx + 1].alpha)
        };
        modes[idx].weyl_mult = (weyl_n(a_hi) - weyl_n(a_lo)).max(1.0);
    }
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

/// Positive half of 16-point Gauss-Legendre nodes/weights on `[-1, 1]` (exact through degree 31).
#[allow(clippy::excessive_precision)]
const GL16_HALF: [(f64, f64); 8] = [
    (9.501_250_983_763_744e-2, 1.894_506_104_550_686_4e-1),
    (2.816_035_507_792_589e-1, 1.826_034_150_449_236_4e-1),
    (4.580_167_776_572_273_7e-1, 1.691_565_193_950_026_5e-1),
    (6.178_762_444_026_438e-1, 1.495_959_888_165_767e-1),
    (7.554_044_083_550_03e-1, 1.246_289_712_555_340_7e-1),
    (8.656_312_023_878_318e-1, 9.515_851_168_249_261e-2),
    (9.445_750_230_732_326e-1, 6.225_352_393_864_746e-2),
    (9.894_009_349_916_499e-1, 2.715_245_941_175_417_6e-2),
];

/// Stack cache capacity for azimuthal cosine tables in [`eval_rayleigh_surface_integral`].
const MAX_AZIMUTH_CACHE: usize = 256;

/// Evaluates the exact separable finite-distance 3D Rayleigh surface velocity-potential integral
/// for one circular mode `(m, alpha)` at microphone `(r_mic, z_mic)` and acoustic wavenumber `k_wave`:
///
/// `Z_{m,n} = 2 * R^2 * int_0^1 J_m(alpha * rho) rho [int_0^pi cos(m * th') exp(-j*k*(D - R0)) / D dth'] drho`
///
/// Uses zero-allocation adaptive composite 16-point Gauss-Legendre radial panels and an adaptive
/// periodic midpoint azimuthal grid sized from `(alpha, m, kR, r_mic, z_mic)`, achieving `< 0.01 dB`
/// error against a 512×512 reference across the entire audio band up to `alpha >= 175` (covering
/// both snare drums and orchestral timpani) with zero heap allocations.
pub fn eval_rayleigh_surface_integral(
    m: usize,
    alpha: f64,
    k_wave: f64,
    radius: f64,
    r_mic: f64,
    z_mic: f64,
) -> (f64, f64) {
    let radius = radius.max(0.02);
    let r_mic = r_mic.max(0.0);
    let z_mic = z_mic.max(0.015);
    let r0 = r_mic.hypot(z_mic);
    let area_r2 = radius * radius;
    let kr = k_wave * radius;

    // Radial phase oscillation bandwidth is `alpha + kR`; each 16-point GL panel resolves up to
    // ~18 rad to < 1e-6 relative error, plus geometric resolution for very close axial mics.
    let omega_r = alpha.max(1.0) + kr;
    let geom_r_panels = (0.25 * radius / z_mic).ceil() as usize;
    let n_panels = ((omega_r / 18.0).ceil() as usize).max(geom_r_panels).max(1);
    let h_panel = 1.0 / (n_panels as f64);

    // Exact on-axis fast path (`r_mic == 0`): `D(rho)` is azimuthally constant, so the azimuthal
    // integral is `PI` for `m == 0` and identically `0` for `m >= 1`.
    if r_mic <= 1.0e-9 {
        if m > 0 {
            return (0.0, 0.0);
        }
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let mut r16 = [0.0_f64; 16];
        let mut w16 = [0.0_f64; 16];
        for p in 0..n_panels {
            let a0 = p as f64 * h_panel;
            let mid = a0 + 0.5 * h_panel;
            let half = 0.5 * h_panel;
            for i in 0..8 {
                let (x, w) = GL16_HALF[i];
                let rp = mid + half * x;
                let rm = mid - half * x;
                r16[8 + i] = rp;
                w16[8 + i] = half * w * rp;
                r16[7 - i] = rm;
                w16[7 - i] = half * w * rm;
            }
            for i in 0..16 {
                let rr = r16[i] * radius;
                let d = rr.hypot(z_mic).max(1.0e-8);
                let (sn, cs) = (k_wave * (d - r0)).sin_cos();
                let rad_w = bessel_j(0, alpha * r16[i]) * w16[i] / d;
                re += rad_w * cs;
                im -= rad_w * sn;
            }
        }
        let scale = TAU * area_r2;
        return (re * scale, im * scale);
    }

    // Azimuthal bandwidth bound: `|k * dD/dtheta| <= k * min(R, r_mic)` unconditionally by the
    // triangle law of sines, plus near-field `1/D` angular lobe width `~ z_mic / r_mic`.
    let bw_th = m as f64 + k_wave * radius.min(r_mic);
    let geom_th = PI * r_mic / (0.5 * z_mic);
    let n_th = ((1.35 * bw_th + 0.40 * geom_th).ceil() as usize + 14).max(20);
    let dth = PI / (n_th as f64);

    // Precompute stack-cached azimuthal cosines when `n_th <= MAX_AZIMUTH_CACHE` (true for all
    // practical drums up to 20 kHz), with a zero-allocation recurrence fallback for extreme radii.
    let use_cache = n_th <= MAX_AZIMUTH_CACHE;
    let mut cos_th_cache = [0.0_f64; MAX_AZIMUTH_CACHE];
    let mut cos_m_cache = [0.0_f64; MAX_AZIMUTH_CACHE];
    if use_cache {
        for j in 0..n_th {
            let th = (j as f64 + 0.5) * dth;
            cos_th_cache[j] = th.cos();
            cos_m_cache[j] = (m as f64 * th).cos();
        }
    }
    let (step_s1, step_c1) = dth.sin_cos();
    let (step_sm, step_cm) = (m as f64 * dth).sin_cos();
    let (init_s1, init_c1) = (0.5 * dth).sin_cos();
    let (init_sm, init_cm) = (0.5 * m as f64 * dth).sin_cos();

    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    let mut r16 = [0.0_f64; 16];
    let mut w16 = [0.0_f64; 16];
    let mic_r2_z2 = r_mic * r_mic + z_mic * z_mic;

    for p in 0..n_panels {
        let a0 = p as f64 * h_panel;
        let mid = a0 + 0.5 * h_panel;
        let half = 0.5 * h_panel;
        for i in 0..8 {
            let (x, w) = GL16_HALF[i];
            let rp = mid + half * x;
            let rm = mid - half * x;
            r16[8 + i] = rp;
            w16[8 + i] = half * w * rp;
            r16[7 - i] = rm;
            w16[7 - i] = half * w * rm;
        }
        for i in 0..16 {
            let rad_w = bessel_j(m, alpha * r16[i]) * w16[i];
            let rr = r16[i] * radius;
            let base = rr * rr + mic_r2_z2;
            let cross = 2.0 * rr * r_mic;
            let mut are = 0.0_f64;
            let mut aim = 0.0_f64;
            if use_cache {
                for j in 0..n_th {
                    let d = (base - cross * cos_th_cache[j]).max(1.0e-8).sqrt();
                    let (sn, cs) = (k_wave * (d - r0)).sin_cos();
                    let w = cos_m_cache[j] / d;
                    are += w * cs;
                    aim -= w * sn;
                }
            } else {
                let (mut c1, mut s1) = (init_c1, init_s1);
                let (mut cm, mut sm) = (init_cm, init_sm);
                for _ in 0..n_th {
                    let d = (base - cross * c1).max(1.0e-8).sqrt();
                    let (sn, cs) = (k_wave * (d - r0)).sin_cos();
                    let w = cm / d;
                    are += w * cs;
                    aim -= w * sn;
                    let nc1 = c1 * step_c1 - s1 * step_s1;
                    s1 = s1 * step_c1 + c1 * step_s1;
                    c1 = nc1;
                    let ncm = cm * step_cm - sm * step_sm;
                    sm = sm * step_cm + cm * step_sm;
                    cm = ncm;
                }
            }
            re += rad_w * are;
            im += rad_w * aim;
        }
    }

    let scale = 2.0 * dth * area_r2;
    (re * scale, im * scale)
}

/// Fills single-pass analytical finite-distance 3D Rayleigh acoustic pressure projection weights
/// for a circular drumhead using zero-allocation adaptive composite Gauss-Legendre quadrature
/// ([`eval_rayleigh_surface_integral`], `< 0.01 dB` error vs 512×512 across the full audio band
/// up to `alpha >= 175`).
///
/// # Physical `j·k` Velocity-to-Pressure Pairing (Zero Double-Counting)
/// The exact baffled Rayleigh pressure is `p(x_mic, w) = (j * k * rho_0 * c / (2 * pi)) * Z_{m,n} * v`.
/// [`super::chassis::MembraneHead::radiate_pressure`] dynamically applies the causal 1-pole
/// radiation impedance `H_rad(s) = s / (s + c_air / R)` (`|H_rad(j*w)| = kR / sqrt(1 + (kR)^2)`)
/// in the time domain to differentiate sub-fundamental velocity steps cleanly; this function
/// supplies the exact complementary factor `sqrt(1 + (kR)^2)` so the combined modal transfer
/// magnitude `|H_rad| * sqrt(1 + (kR)^2) == kR` holds identically at every frequency without
/// double-counting or high-frequency head collapse above `1.6 kHz`.
pub fn fill_rayleigh_radiation_weights(
    out: &mut [f64],
    modes: &[CircularMembraneMode],
    freqs_hz: &[f64],
    inv_mass: &[f64],
    spec: RayleighPickupSpec,
) {
    const C_AIR: f64 = 343.2;
    // Physical Rayleigh pressure normalization scalar (proportional to rho_0 * c / (2 * pi * R)).
    const RAYLEIGH_GAIN: f64 = 3.0;

    let n = modes
        .len()
        .min(freqs_hz.len())
        .min(inv_mass.len())
        .min(out.len());
    let radius = spec.radius_m.max(0.02);
    let r_mic = spec.mic_r_m.max(0.0);
    let z_mic = spec.mic_z_m.max(0.015);
    let f_ref = spec.ref_freq_hz.max(40.0);

    for k in 0..n {
        let mode = &modes[k];
        let m = mode.m;
        let a = mode.alpha.max(1.0);
        let f = freqs_hz[k].max(1.0);
        let k_wave = TAU * f / C_AIR;
        let kr = k_wave * radius;

        let (re_sum, im_sum) =
            eval_rayleigh_surface_integral(m, a, k_wave, radius, r_mic, z_mic);

        let z_mag = re_sum.hypot(im_sum);
        let sgn = if re_sum.abs() >= 1.0e-12 * z_mag {
            if re_sum >= 0.0 { 1.0 } else { -1.0 }
        } else if im_sum >= 0.0 {
            1.0
        } else {
            -1.0
        };
        // Exact complementary Rayleigh `j*k` velocity-to-pressure factor paired with
        // `H_rad(s) = s / (s + c_air / R)` (`|H_rad| * sqrt(1 + (kR)^2) == kR` identically).
        let jk_comp = (1.0 + kr * kr).sqrt();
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
        // Weyl modal-density energy isometry (`sqrt(Delta N_Weyl)`): `1.0` for exact dense modes,
        // restoring true incoherent RMS acoustic radiation power for sparse log-spaced upper modes.
        let weyl_iso = mode.weyl_mult.max(1.0).sqrt();
        out[k] =
            RAYLEIGH_GAIN * sgn * jk_comp * z_mag * ang * inv_mass[k].sqrt() * weyl_iso * tilt * shadow;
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
