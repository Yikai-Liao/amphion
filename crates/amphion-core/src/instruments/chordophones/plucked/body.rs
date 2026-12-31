//! Unified orthotropic plucked-chordophone soundboard resonator (`PluckedResonator`)
//! supporting `1..=3` spatial bridge zones, either an open Helmholtz soundhole cavity
//! ([`PluckedCavityKind::HelmholtzOpen`]) or a sealed hardwood pneumatic air spring
//! ([`PluckedCavityKind::SealedAirSpring`], zero soundhole), 3D retarded Rayleigh-Sommerfeld
//! stereo radiation (`phs::radiation::ModalRayleighArray` with `StereoORTF`), and strictly
//! feed-forward room acoustics (`room::FeedForwardRoom`, bit-exact dry passthrough at
//! `room_mix == 0.0`).
//!
//! # Information Hiding & Contract
//! - **Hides**: 3D soundboard surface quadrature, orthotropic flexural mode shapes `(m, n)`,
//!   Helmholtz compliance compensation vs Rayleigh-Ritz sealed-cavity stiffening
//!   (`Delta w^2 = K_air * A_k^2 / m_k`), spatial bridge-zone access projection, retarded
//!   multi-mic radiation, and feed-forward room delay/absorption scaling.
//! - **Contract**: Callers provide a `'static` [`PluckedBodyProfile`] and pure-SI
//!   [`PluckedBodyTuning`]. Zero heap allocations occur in `prepare`, `reset`, `apply_tuning`,
//!   `step_with_diss`, and `step_and_radiate_stereo`.
//! - **Failure semantics**: `new` rejects `bridge_zones` outside `1..=3`, mismatched continuum
//!   zone tables, insufficient `top_modes`, or invalid sample rates.

use super::super::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::{PassiveBodyBaseline, PassiveBodyBpttPreset};
use crate::math::simd;
use crate::phs::radiation::{
    AirMedium, AperturePort3D, Element3D, MicArrayPreset, MicCapsuleSpec, RayleighMicArray,
};
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use crate::room::{FeedForwardRoom, ROOM_FDN_CHANNELS, RoomSpec};
use fearless_simd::Level;
use std::f64::consts::{E, PI, TAU};

const RHO_AIR: f64 = 1.204;
const C_AIR: f64 = 343.2;
const FDN_CHANNELS: usize = ROOM_FDN_CHANNELS;

/// Cavity air-coupling physics for [`PluckedResonator`].
#[derive(Clone, Copy, Debug)]
pub enum PluckedCavityKind {
    /// Open soundbox with soundhole Helmholtz resonator (`A_0` coupled air-piston port).
    HelmholtzOpen {
        /// Internal soundbox air volume (`m^3`).
        cavity_vol_m3: f64,
        /// Target coupled Helmholtz resonance frequency `A_0` (`Hz`).
        a0_hz: f64,
        /// Soundhole monopole radiation ratio relative to unity SI volume velocity `U_h`.
        cav_rad_ratio: f64,
    },
    /// Sealed hardwood shell with zero soundhole: pneumatic stiffening
    /// `Delta w^2 = K_air * A_k^2 / m_k`.
    SealedAirSpring {
        /// Sealed internal air volume (`m^3`, scaled by `size_scale^3`).
        cavity_vol_m3: f64,
    },
}

/// 3D acoustic soundboard geometry for Rayleigh-Sommerfeld surface quadrature.
#[derive(Clone, Copy, Debug)]
pub enum SoundboardShape {
    /// Arched rectangular soundboard (e.g., 1.63 m Guzheng arched Paulownia top).
    ArchedRectangular {
        /// Active radiating board width along `x` (`m`, bass at `-x`, treble at `+x`).
        width_x_m: f64,
        /// Active radiating board depth along `y` (`m`).
        height_y_m: f64,
        /// Center arch crown height along `+z` (`m`).
        arch_z_m: f64,
        /// Quadrature patches along `x`.
        nx: usize,
        /// Quadrature patches along `y`.
        ny: usize,
        /// Optional Helmholtz soundhole aperture port.
        aperture: Option<AperturePort3D>,
    },
    /// Pear-shaped sealed soundboard (e.g., Pipa Wutong top, zero soundhole).
    PearShaped {
        /// Maximum lower-belly width along `x` (`m`).
        max_width_x_m: f64,
        /// Soundbox length along `y` (`m`).
        length_y_m: f64,
        /// Center arch crown height along `+z` (`m`).
        arch_z_m: f64,
        /// Seated playing-posture roll angle in the `x-y` plane (`rad`, `+` tilts neck toward `-x`).
        tilt_rad: f64,
        /// Quadrature patches along `x`.
        nx: usize,
        /// Quadrature patches along `y`.
        ny: usize,
    },
    /// Figure-eight guitar soundboard with an aperture and seated-mic offset.
    FigureEight {
        /// Lower-bout width (`m`).
        lower_bout_m: f64,
        /// Waist width (`m`).
        waist_m: f64,
        /// Upper-bout width (`m`).
        upper_bout_m: f64,
        /// Body length (`m`).
        length_y_m: f64,
        /// Soundhole position (`m`).
        aperture_pos_m: [f64; 3],
        /// Soundhole area (`m^2`).
        aperture_area_m2: f64,
        /// Surface shift on the microphone axis (`m`).
        x_shift_m: f64,
        /// Seated playing-posture rotation (`rad`).
        tilt_rad: f64,
        /// Quadrature patches along `x`.
        nx: usize,
        /// Quadrature patches along `y`.
        ny: usize,
    },
}

/// Discrete low-frequency mode of an optional coupled back plate.
#[derive(Clone, Copy, Debug)]
pub struct PluckedBackModeSpec {
    /// Modal Q relative to the body `q_factor`.
    pub q_rel: f64,
    /// Pneumatic piston area (`m^2`).
    pub area_m2: f64,
}

/// Declarative mode-count and continuum settings for a coupled back plate.
#[derive(Clone, Copy, Debug)]
pub struct PluckedBackPlateProfile {
    /// Number of back-plate modes.
    pub modes: usize,
    /// Low-order mode metadata.
    pub low_modes: &'static [PluckedBackModeSpec],
    /// Back-plate continuum frequency endpoint (`Hz`).
    pub cont_end_hz: f64,
    /// Back-plate continuum start frequency as a multiple of its fundamental.
    pub cont_start_ratio: f64,
    /// Back modal mass relative to the top modal mass.
    pub mass_ratio: f64,
    /// Rosewood plate thickness (`m`).
    pub thickness_m: f64,
    /// Rosewood density (`kg/m^3`).
    pub density_kg_m3: f64,
    /// Back plate length along `x` (`m`).
    pub length_x_m: f64,
    /// Back plate length along `y` (`m`).
    pub length_y_m: f64,
    /// Orthotropic Young's modulus along `x` (`Pa`).
    pub youngs_x_pa: f64,
    /// Orthotropic Young's modulus along `y` (`Pa`).
    pub youngs_y_pa: f64,
    /// Back plate shear modulus (`Pa`).
    pub shear_pa: f64,
    /// Back plate Poisson ratio.
    pub poisson_xy: f64,
    /// Back plate offset behind the top surface (`m`).
    pub surface_offset_m: f64,
}

impl SoundboardShape {
    /// Aspect ratio `L_x / L_y` for ordering orthotropic flexural mode pairs `(m, n)`.
    #[inline]
    pub fn aspect_x_over_y(self) -> f64 {
        match self {
            Self::ArchedRectangular {
                width_x_m,
                height_y_m,
                ..
            } => (width_x_m / height_y_m.max(1e-3)).max(0.1),
            Self::PearShaped {
                max_width_x_m,
                length_y_m,
                ..
            } => (max_width_x_m / length_y_m.max(1e-3)).max(0.1),
            Self::FigureEight {
                lower_bout_m,
                length_y_m,
                ..
            } => (lower_bout_m / length_y_m.max(1e-3)).max(0.1),
        }
    }

    fn build_scaled(self, size_scale: f64) -> SoundboardSurface3D {
        let s = size_scale.clamp(0.75, 1.35);
        match self {
            Self::ArchedRectangular {
                width_x_m,
                height_y_m,
                arch_z_m,
                nx,
                ny,
                aperture,
            } => {
                let ap = aperture.map(|a| AperturePort3D {
                    pos_m: [a.pos_m[0] * s, a.pos_m[1] * s, a.pos_m[2] * s],
                    area_m2: a.area_m2 * s * s,
                });
                build_arched_soundboard_3d(width_x_m * s, height_y_m * s, arch_z_m * s, nx, ny, ap)
            }
            Self::PearShaped {
                max_width_x_m,
                length_y_m,
                arch_z_m,
                tilt_rad,
                nx,
                ny,
            } => build_pear_soundboard_3d(
                max_width_x_m * s,
                length_y_m * s,
                arch_z_m * s,
                tilt_rad,
                nx,
                ny,
            ),
            Self::FigureEight {
                lower_bout_m,
                waist_m,
                upper_bout_m,
                length_y_m,
                aperture_pos_m,
                aperture_area_m2,
                x_shift_m,
                tilt_rad,
                nx,
                ny,
            } => {
                let aperture = AperturePort3D {
                    pos_m: [
                        aperture_pos_m[0] * s,
                        aperture_pos_m[1] * s,
                        aperture_pos_m[2] * s,
                    ],
                    area_m2: aperture_area_m2 * s * s,
                };
                let mut surface = build_figure8_soundboard_3d(
                    lower_bout_m * s,
                    waist_m * s,
                    upper_bout_m * s,
                    length_y_m * s,
                    tilt_rad,
                    nx,
                    ny,
                    Some(aperture),
                );
                for elem in &mut surface.elements {
                    elem.pos_m[0] += x_shift_m * s;
                }
                for aperture in &mut surface.apertures {
                    aperture.pos_m[0] += x_shift_m * s;
                }
                surface
            }
        }
    }
}

/// Discretized 3D soundboard surface patch grid and optional soundhole apertures.
#[derive(Clone, Debug)]
pub struct SoundboardSurface3D {
    /// Radiating surface quadrature elements with outward normals and patch areas (`m^2`).
    pub elements: Vec<Element3D>,
    /// Normalized local surface coordinates `(u_x, u_y)` in `[0, 1]^2` aligned with `elements`.
    pub uv: Vec<(f64, f64)>,
    /// Optional monopole aperture ports (empty for sealed shells).
    pub apertures: Vec<AperturePort3D>,
}

/// Builds a 3D arched rectangular soundboard quadrature grid.
pub fn build_arched_soundboard_3d(
    width_x_m: f64,
    height_y_m: f64,
    arch_z_m: f64,
    nx: usize,
    ny: usize,
    aperture: Option<AperturePort3D>,
) -> SoundboardSurface3D {
    let nx = nx.max(2);
    let ny = ny.max(2);
    let dx = width_x_m / nx as f64;
    let dy = height_y_m / ny as f64;
    let half_y = 0.5 * height_y_m;
    let mut elements = Vec::with_capacity(nx * ny);
    let mut uv = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let u_y = (iy as f64 + 0.5) / ny as f64;
        let y = (u_y - 0.5) * height_y_m;
        let yn = y / half_y.max(1e-6);
        let z = arch_z_m * (1.0 - yn * yn);
        let dz_dy = -2.0 * arch_z_m * y / (half_y * half_y).max(1e-12);
        let n_len = (dz_dy * dz_dy + 1.0).sqrt();
        let normal_unit = [0.0, -dz_dy / n_len, 1.0 / n_len];
        let area_m2 = dx * dy * n_len;
        for ix in 0..nx {
            let u_x = (ix as f64 + 0.5) / nx as f64;
            let x = (u_x - 0.5) * width_x_m;
            elements.push(Element3D {
                pos_m: [x, y, z],
                normal_unit,
                area_m2,
            });
            uv.push((u_x, u_y));
        }
    }
    SoundboardSurface3D {
        elements,
        uv,
        apertures: aperture.into_iter().collect(),
    }
}

/// Builds a 3D pear-shaped sealed soundboard quadrature grid (tapered neck at `+y`, broad belly at `-y`)
/// rotated in the `x-y` plane by seated playing-posture angle `tilt_rad`.
pub fn build_pear_soundboard_3d(
    max_width_x_m: f64,
    length_y_m: f64,
    arch_z_m: f64,
    tilt_rad: f64,
    nx: usize,
    ny: usize,
) -> SoundboardSurface3D {
    let nx = nx.max(2);
    let ny = ny.max(2);
    let dy = length_y_m / ny as f64;
    let (st, ct) = tilt_rad.sin_cos();
    let mut elements = Vec::with_capacity(nx * ny);
    let mut uv = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let u_y = (iy as f64 + 0.5) / ny as f64;
        let y0 = (u_y - 0.5) * length_y_m;
        // Authentic pear profile: wide lower bout (~0.28 from bottom), tapering gracefully to neck.
        let s_sin = (PI * u_y).sin().max(0.10);
        let width_frac = (0.28 + 0.72 * (1.0 - u_y).powf(0.55) * s_sin.powf(0.55)).clamp(0.24, 1.0);
        let row_w = max_width_x_m * width_frac;
        let dx = row_w / nx as f64;
        let half_w = 0.5 * row_w;
        for ix in 0..nx {
            let u_x = (ix as f64 + 0.5) / nx as f64;
            let x0 = (u_x - 0.5) * row_w;
            let xn = x0 / half_w.max(1e-6);
            let yn = (u_y - 0.5) * 2.0;
            let z = arch_z_m * (1.0 - xn * xn).max(0.0) * (1.0 - 0.5 * yn * yn).max(0.0);
            let dz_dx = -2.0 * arch_z_m * x0 / (half_w * half_w).max(1e-12) * (1.0 - 0.5 * yn * yn);
            let n_len = (dz_dx * dz_dx + 1.0).sqrt();
            let nx0 = -dz_dx / n_len;
            let x = ct * x0 - st * y0;
            let y = st * x0 + ct * y0;
            elements.push(Element3D {
                pos_m: [x, y, z],
                normal_unit: [ct * nx0, st * nx0, 1.0 / n_len],
                area_m2: dx * dy * n_len,
            });
            uv.push((u_x, u_y));
        }
    }
    SoundboardSurface3D {
        elements,
        uv,
        apertures: Vec::new(),
    }
}

/// Builds a 3D figure-8 classical guitar spruce top quadrature grid rotated in the `x-y` plane
/// by seated neck-up playing angle `tilt_rad`, with optional circular soundhole.
#[allow(clippy::too_many_arguments)]
pub fn build_figure8_soundboard_3d(
    lower_bout_m: f64,
    waist_m: f64,
    upper_bout_m: f64,
    length_y_m: f64,
    tilt_rad: f64,
    nx: usize,
    ny: usize,
    aperture: Option<AperturePort3D>,
) -> SoundboardSurface3D {
    let nx = nx.max(2);
    let ny = ny.max(2);
    let dy = length_y_m / ny as f64;
    let (st, ct) = tilt_rad.sin_cos();
    let hole_r = aperture.map_or(0.0, |a| (a.area_m2 / PI).sqrt());
    let hole_local = aperture.map_or([0.0, 0.0, 0.0], |a| a.pos_m);
    let mut elements = Vec::with_capacity(nx * ny);
    let mut uv = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let u_y = (iy as f64 + 0.5) / ny as f64;
        let y0 = (u_y - 0.5) * length_y_m;
        // Smooth Torres/Hauser bout contour: lower bout (u=0.22), waist (u=0.58), upper bout (u=0.82).
        let end_taper = (PI * u_y).sin().powf(0.42).max(0.28);
        let l_bump = (-(u_y - 0.24).powi(2) / (2.0 * 0.19_f64.powi(2))).exp();
        let u_bump = (-(u_y - 0.80).powi(2) / (2.0 * 0.17_f64.powi(2))).exp();
        let base_w =
            waist_m + (lower_bout_m - waist_m) * l_bump + (upper_bout_m - waist_m) * u_bump;
        let row_w = (base_w * end_taper).clamp(waist_m * 0.65, lower_bout_m);
        let dx = row_w / nx as f64;
        for ix in 0..nx {
            let u_x = (ix as f64 + 0.5) / nx as f64;
            let x0 = (u_x - 0.5) * row_w;
            // Exclude patches centered strictly inside the circular soundhole opening.
            let dist_hole = (x0 - hole_local[0]).hypot(y0 - hole_local[1]);
            if hole_r > 0.0 && dist_hole < hole_r * 0.92 {
                continue;
            }
            elements.push(Element3D {
                pos_m: [ct * x0 - st * y0, st * x0 + ct * y0, 0.0],
                normal_unit: [0.0, 0.0, 1.0],
                area_m2: dx * dy,
            });
            uv.push((u_x, u_y));
        }
    }
    let apertures = aperture
        .into_iter()
        .map(|a| AperturePort3D {
            pos_m: [
                ct * a.pos_m[0] - st * a.pos_m[1],
                st * a.pos_m[0] + ct * a.pos_m[1],
                a.pos_m[2],
            ],
            area_m2: a.area_m2,
        })
        .collect();
    SoundboardSurface3D {
        elements,
        uv,
        apertures,
    }
}

/// Returns the first `count` orthotropic simply-supported plate mode orders `(m, n)`
/// sorted deterministically by wavenumber `(m / aspect_x_over_y)^2 + n^2`.
pub fn ordered_plate_mode_pairs(aspect_x_over_y: f64, count: usize) -> Vec<(usize, usize)> {
    let asp = aspect_x_over_y.max(0.1);
    let max_m = 20_usize;
    let max_n = 12_usize;
    let mut pairs: Vec<(usize, usize, f64)> = Vec::with_capacity(max_m * max_n);
    for m in 1..=max_m {
        for n in 1..=max_n {
            let k2 = (m as f64 / asp).powi(2) + (n as f64).powi(2);
            pairs.push((m, n, k2));
        }
    }
    pairs.sort_by(|a, b| {
        a.2.total_cmp(&b.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    pairs
        .into_iter()
        .take(count)
        .map(|(m, n, _)| (m, n))
        .collect()
}

/// Evaluates row-major `[n_modes * n_elems]` flexural mode shapes `Phi_k(x_e, y_e)` across
/// `surface`, area-RMS-normalized and scaled by `mode_amps[k]`.
///
/// When `zone_weights` is `Some`, smoothly modulates each mode's spatial envelope across
/// `u_x in [0, 1]` using the 3 bridge-zone weights anchored at `[1/6, 1/2, 5/6]`, giving
/// physically authentic left-to-right stereo localization on wide multi-zone boards (Guzheng).
pub fn build_modal_shapes_3d(
    surface: &SoundboardSurface3D,
    mode_orders: &[(usize, usize)],
    mode_amps: &[f64],
    zone_weights: Option<&[[f64; 3]]>,
) -> Vec<f64> {
    let n_modes = mode_orders.len().min(mode_amps.len());
    let n_elems = surface.elements.len();
    let total_area: f64 = surface
        .elements
        .iter()
        .map(|e| e.area_m2)
        .sum::<f64>()
        .max(1e-12);
    let mut phi = vec![0.0_f64; n_modes * n_elems];
    for k in 0..n_modes {
        let (m, n) = mode_orders[k];
        let mf = m as f64 * PI;
        let nf = n as f64 * PI;
        let zw = zone_weights.and_then(|z| z.get(k));
        let mut sq_sum = 0.0_f64;
        let row = &mut phi[k * n_elems..(k + 1) * n_elems];
        for (e, &(u_x, u_y)) in surface.uv.iter().enumerate() {
            let env = if let Some(&[w0, w1, w2]) = zw {
                if u_x <= 0.5 {
                    let t = ((u_x - 1.0 / 6.0) / (1.0 / 3.0)).clamp(0.0, 1.0);
                    w0 + t * (w1 - w0)
                } else {
                    let t = ((u_x - 0.5) / (1.0 / 3.0)).clamp(0.0, 1.0);
                    w1 + t * (w2 - w1)
                }
            } else {
                1.0
            };
            let val = env * (mf * u_x).sin() * (nf * u_y).sin();
            row[e] = val;
            sq_sum += surface.elements[e].area_m2 * val * val;
        }
        let rms = (sq_sum / total_area).sqrt().max(1e-9);
        let scale = mode_amps[k] / rms;
        for slot in row.iter_mut() {
            *slot *= scale;
        }
    }
    phi
}

/// Declarative specification for one low-order orthotropic soundboard mode.
#[derive(Clone, Copy, Debug)]
pub struct PluckedLowModeSpec {
    /// In-vacuo frequency ratio relative to `t1_freq_hz`.
    pub freq_ratio: f64,
    /// Quality-factor multiplier relative to `q_factor`.
    pub q_rel: f64,
    /// Normalized bridge coupling weights across spatial bridge zones (`0..bridge_zones`).
    pub zone_weights: [f64; 3],
    /// Effective monopole piston displacement area (`m^2`) for cavity air coupling.
    pub area_m2: f64,
    /// Relative acoustic radiation weight.
    pub rad_weight: f64,
}

/// Spatial continuum bridge-zone weighting `(base + slope * u).max(min_weight)` over `u in [0, 1]`.
#[derive(Clone, Copy, Debug)]
pub struct PluckedContinuumZone {
    /// Coupling weight at the low end of the modal continuum (`u = 0`).
    pub base: f64,
    /// Linear variation across the modal continuum (`u in [0, 1]`).
    pub slope: f64,
    /// Lower clamp preserving high-frequency bridge coupling.
    pub min_weight: f64,
}

/// Declarative geometric and acoustic profile for a plucked-chordophone soundbox.
#[derive(Clone, Copy, Debug)]
pub struct PluckedBodyProfile {
    /// Total orthotropic soundboard modes (SIMD-aligned multiple of 8).
    pub top_modes: usize,
    /// Number of spatial bridge zones (`1..=3`).
    pub bridge_zones: usize,
    /// 3D radiating soundboard geometry for `ModalRayleighArray`.
    pub soundboard_shape: SoundboardShape,
    /// Low-order discrete soundboard modes.
    pub low_modes: &'static [PluckedLowModeSpec],
    /// Explicit orthotropic `(m, n)` orders for `low_modes` (same length as `low_modes`).
    pub low_mode_orders: &'static [(usize, usize)],
    /// Continuum bridge-zone profiles (length must equal `bridge_zones`).
    pub continuum_zones: &'static [PluckedContinuumZone],
    /// Frequency clamp `(min_hz, max_hz)` for low-order modes.
    pub low_freq_clamp_hz: (f64, f64),
    /// Minimum Q factor for low-order modes.
    pub low_q_floor: f64,
    /// Damping clamp `(min_s_inv, max_s_inv)` for low-order modes.
    pub low_sigma_clamp: (f64, f64),
    /// Horizontal-to-vertical bridge-rocking coupling ratio on low-order modes.
    pub bridge_h_ratio_low: f64,
    /// Horizontal-to-vertical bridge-rocking coupling ratio on continuum modes.
    pub bridge_h_ratio_cont: f64,
    /// If true, continuum starts from `last_low_hz * cont_start_ratio`; else `t1_hz * cont_start_ratio`.
    pub cont_start_from_last_low: bool,
    /// Frequency multiplier anchoring continuum lower edge.
    pub cont_start_ratio: f64,
    /// Lower frequency floor (`Hz`) for continuum lower edge.
    pub cont_start_min_hz: f64,
    /// Upper continuum frequency target (`Hz`).
    pub cont_end_hz: f64,
    /// Hard upper frequency ceiling (`Hz`) after modal jitter.
    pub cont_max_hz: f64,
    /// Relative deterministic spacing jitter amplitude.
    pub cont_jitter: f64,
    /// Continuum base Q multiplier relative to `q_factor`.
    pub cont_q_scale: f64,
    /// Continuum HF Q-drop coefficient.
    pub cont_q_hf_drop: f64,
    /// Reference frequency (`Hz`) for continuum Q-drop rolloff.
    pub cont_q_ref_hz: f64,
    /// Minimum Q factor for continuum modes.
    pub cont_q_floor: f64,
    /// Damping clamp `(min_s_inv, max_s_inv)` for continuum modes.
    pub cont_sigma_clamp: (f64, f64),
    /// Exponent applied to `1 + (f / hf_rolloff_hz)^2` wood absorption lowpass.
    pub cont_wood_lp_exp: f64,
    /// Bridge admittance lowpass corner (`Hz`).
    pub cont_bridge_lp_hz: f64,
    /// Bridge admittance lowpass exponent.
    pub cont_bridge_lp_exp: f64,
    /// Continuum bridge access scale factor.
    pub cont_bridge_amp: f64,
    /// Continuum radiation scale factor.
    pub cont_rad_amp: f64,
    /// Number of low soundboard modes exported to Stage-2 BPTT metadata.
    pub fdn_subspace_modes: usize,
    /// Representative port coupling angle (`rad`) exported to Stage-2 BPTT metadata.
    pub fdn_port_angle: f64,
    /// Studio room RT60 clamp `(min_s, max_s)`.
    pub fdn_rt60_clamp: (f64, f64),
    /// Helmholtz cavity Q factor multiplier relative to `q_factor`.
    pub cav_q_ratio: f64,
    /// Helmholtz cavity Q clamp `(min, max)`.
    pub cav_q_clamp: (f64, f64),
    /// Rigid-wall Helmholtz target frequency clamp `(min_hz, max_hz)`.
    pub cav_a0_clamp_hz: (f64, f64),
}

/// Pure-SI runtime soundbox tuning derived from an instrument's parameter vector.
#[derive(Clone, Copy, Debug)]
pub struct PluckedBodyTuning {
    /// Open Helmholtz soundhole or sealed pneumatic air spring.
    pub cavity: PluckedCavityKind,
    /// Primary top-plate resonance frequency `T(1,1)` (`Hz`).
    pub t1_freq_hz: f64,
    /// Effective top-plate modal mass (`kg`).
    pub top_mass_kg: f64,
    /// Nominal soundboard quality factor.
    pub q_factor: f64,
    /// High-frequency wood absorption cutoff (`Hz`).
    pub hf_rolloff_hz: f64,
    /// Close-mic studio observation distance (`m`).
    pub mic_distance_m: f64,
    /// Studio room reverberation time `RT60` (`s`).
    pub room_rt60_s: f64,
    /// Geometric body-size macro multiplier.
    pub size_scale: f64,
    /// Normalized room wet mix (`0.0` = bit-exact dry passthrough).
    pub room_mix: f64,
    /// Per-zone bridge coupling multipliers (`0..bridge_zones`).
    pub zone_gains: [f64; 3],
}

/// Optional coupled Helmholtz/back-plate configuration, separate from source-compatible profiles.
#[derive(Clone, Copy, Debug)]
pub struct PluckedCoupledBackPlateConfig {
    /// Orthotropic physical plate specification.
    pub profile: PluckedBackPlateProfile,
    /// Back-plate fundamental frequency (`Hz`).
    pub t1_freq_hz: f64,
}

/// Coupled orthotropic soundboard, optional Helmholtz cavity, `1..=3` spatial bridge zones,
/// 3D retarded `ModalRayleighArray` stereo radiation, and strictly feed-forward `FeedForwardRoom`.
#[derive(Clone, Debug)]
pub struct PluckedResonator {
    profile: &'static PluckedBodyProfile,
    coupled_back_plate: Option<PluckedCoupledBackPlateConfig>,
    /// Orthotropic soundboard `ModalBank` (`PrewarpedCayley`).
    pub top_bank: ModalBank,
    /// Optional open-soundhole Helmholtz port (`None` for sealed shells).
    pub cavity: Option<HelmholtzCavityPort>,
    /// Optional coupled back-plate `ModalBank`.
    pub back_bank: Option<ModalBank>,
    /// Optional back-plate pneumatic piston access.
    pub back_area_acc: Option<ModalAccess>,
    /// Strictly feed-forward studio chamber room processor (bit-exact dry at `room_mix == 0.0`).
    pub room: FeedForwardRoom,
    /// Representative soundboard mode indices exported to Stage-2 BPTT.
    pub fdn_modes: [usize; FDN_CHANNELS],
    /// Vertical bridge accesses across `1..=3` spatial soundboard zones.
    pub bridge_v_acc: Box<[ModalAccess]>,
    /// Horizontal rocking bridge accesses across `1..=3` spatial soundboard zones.
    pub bridge_h_acc: Box<[ModalAccess]>,
    /// Effective monopole piston area access (`m^2 / sqrt(kg)`) for Helmholtz coupling.
    pub top_area_acc: ModalAccess,
    bridge_v_raw: Box<[Box<[f64]>]>,
    bridge_h_raw: Box<[Box<[f64]>]>,
    top_area_raw: Box<[f64]>,
    /// 3D retarded Rayleigh-Sommerfeld stereo microphone array (`StereoORTF`, exact `dv/dt`).
    rad_array: RayleighMicArray,
    /// Row-major `[n_elems * n_modes]` top mode shapes.
    phi_elem_mode: Box<[f64]>,
    /// Preallocated top-surface velocity scratch.
    elem_vel_buf: Box<[f64]>,
    simd_level: Level,
    mode_orders: Box<[(usize, usize)]>,
    mode_rad_amp: Box<[f64]>,
    /// Number of explicit top-surface quadrature elements.
    top_elem_count: usize,
    /// Whether the physical back plate contributes to stereo radiation.
    back_radiation_enabled: bool,
    /// Row-major back-surface mode shapes `[back_elem * back_modes]`.
    back_phi_elem_mode: Box<[f64]>,
    /// Preallocated back-surface velocity scratch.
    back_elem_vel_buf: Box<[f64]>,
    /// Back-plate modal mass used by mass-normalized accesses (`kg`).
    back_modal_mass_kg: f64,
    /// Back-plate acoustic mode orders.
    back_mode_orders: Box<[(usize, usize)]>,
    /// Back-plate radiation amplitudes.
    back_mode_rad_amp: Box<[f64]>,
    mode_zone_weights: Box<[[f64; 3]]>,
    base_mic_distance_m: f64,
    base_top_mass_kg: f64,
    live_rad_scale: f64,
    cav_rad_scale: f64,
    last_room_mix: f64,
    last_rt60_low_s: f64,
    sample_rate_hz: f64,
    // Pre-allocated zero-RT-alloc scratch buffer for scaled/BPTT modal projection.
    proj_p_buf: Box<[f64]>,
    // Un-attenuated SI baseline operators (independent of live `room_mix` and Stage-2 BPTT overlay).
    si_base_sigma: Box<[f64]>,
    si_base_bv: Box<[Box<[f64]>]>,
    si_base_bh: Box<[Box<[f64]>]>,
    si_base_rad_l: Box<[f64]>,
    si_base_rad_r: Box<[f64]>,
    si_base_cav_rad_scale: f64,
    si_base_fdn_phi: [f64; FDN_CHANNELS],
    si_base_fdn_rt60_s: [f64; FDN_CHANNELS],
    si_base_fdn_rad_l: [f64; FDN_CHANNELS],
    si_base_fdn_rad_r: [f64; FDN_CHANNELS],
    // Pre-allocated zero-RT-alloc Stage-2 passive BPTT multiplicative operator ratios.
    bptt_active: bool,
    bptt_sigma_ratio: Box<[f64]>,
    bptt_adm_ratio: Box<[f64]>,
    bptt_rad_ratio: Box<[f64]>,
    bptt_fdn_phi_ratio: [f64; FDN_CHANNELS],
    bptt_fdn_rt60_ratio: [f64; FDN_CHANNELS],
    bptt_fdn_rad_ratio: [f64; FDN_CHANNELS],
}

impl PluckedResonator {
    /// Constructs a [`PluckedResonator`] from a declarative profile and initial tuning.
    pub fn new(
        profile: &'static PluckedBodyProfile,
        tuning: &PluckedBodyTuning,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        Self::construct(profile, tuning, sample_rate_hz, None)
    }

    /// Constructs a source-compatible profile with a coupled orthotropic back plate.
    pub fn with_coupled_back_plate(
        profile: &'static PluckedBodyProfile,
        tuning: &PluckedBodyTuning,
        sample_rate_hz: f64,
        back_plate: PluckedCoupledBackPlateConfig,
    ) -> Result<Self, &'static str> {
        Self::construct(profile, tuning, sample_rate_hz, Some(back_plate))
    }

    fn construct(
        profile: &'static PluckedBodyProfile,
        tuning: &PluckedBodyTuning,
        sample_rate_hz: f64,
        coupled_back_plate: Option<PluckedCoupledBackPlateConfig>,
    ) -> Result<Self, &'static str> {
        if !(1..=3).contains(&profile.bridge_zones)
            || profile.continuum_zones.len() != profile.bridge_zones
        {
            return Err("plucked body bridge_zones must be in 1..=3 and match continuum_zones");
        }
        if profile.low_modes.is_empty()
            || profile.low_mode_orders.len() != profile.low_modes.len()
            || profile.top_modes < profile.low_modes.len().max(8)
        {
            return Err("plucked body top_modes/low_mode_orders mismatch or < 8");
        }
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("plucked body sample rate must be finite and positive");
        }
        let n_modes = profile.top_modes;
        let init_surface = profile.soundboard_shape.build_scaled(tuning.size_scale);
        let back_profile = coupled_back_plate.map(|config| config.profile);
        let back_modal_mass_kg =
            back_profile.map_or(0.0, |back| (tuning.top_mass_kg * back.mass_ratio).max(0.05));
        let top_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![tuning.t1_freq_hz; n_modes],
                sigma_s_inv: vec![16.0; n_modes],
                inv_mass: vec![1.0; n_modes],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let back_bank = back_profile
            .map(|back| {
                ModalBank::from_spec(
                    ModalBankSpec {
                        freq_hz: vec![
                            coupled_back_plate
                                .map_or(tuning.t1_freq_hz, |cfg| cfg.t1_freq_hz);
                            back.modes
                        ],
                        sigma_s_inv: vec![16.0; back.modes],
                        inv_mass: vec![1.0 / back_modal_mass_kg.max(1.0e-9); back.modes],
                        discretization: ModalDiscretization::PrewarpedCayley,
                        nonlinear: None,
                    },
                    sample_rate_hz,
                )
            })
            .transpose()?;
        let mut back_mode_orders = Vec::new();
        if let Some(back) = back_profile {
            for pair in
                ordered_plate_mode_pairs(back.length_x_m / back.length_y_m.max(1.0e-6), back.modes)
            {
                if back_mode_orders.len() >= back.modes {
                    break;
                }
                back_mode_orders.push(pair);
            }
            while back_mode_orders.len() < back.modes {
                let k = back_mode_orders.len();
                back_mode_orders.push((1 + k % 8, 1 + (k / 8) % 4));
            }
        }
        let back_mode_orders = back_mode_orders.into_boxed_slice();
        let back_surface = back_profile.map(|back| {
            let mut surface = profile.soundboard_shape.build_scaled(tuning.size_scale);
            for element in &mut surface.elements {
                element.pos_m[2] -= back.surface_offset_m * tuning.size_scale;
            }
            surface
        });
        let back_elem_count = back_surface.as_ref().map_or(0, |s| s.elements.len());
        let back_mode_count = back_bank.as_ref().map_or(0, |b| b.padded_len);
        let back_area_acc = back_bank
            .as_ref()
            .map(|bank| ModalAccess::from_normalized(&vec![0.0; bank.padded_len], bank.padded_len));
        let cavity = match tuning.cavity {
            PluckedCavityKind::HelmholtzOpen {
                cavity_vol_m3,
                a0_hz,
                ..
            } => Some(build_helmholtz_cavity(
                profile,
                cavity_vol_m3,
                a0_hz,
                tuning.q_factor,
                1.0,
            )),
            PluckedCavityKind::SealedAirSpring { .. } => None,
        };
        let room = build_studio_room(tuning.room_rt60_s, sample_rate_hz)?;

        let zt = vec![0.0; n_modes];
        let bridge_v_acc: Vec<ModalAccess> = (0..profile.bridge_zones)
            .map(|_| ModalAccess::from_normalized(&zt, top_bank.padded_len))
            .collect();
        let bridge_h_acc: Vec<ModalAccess> = (0..profile.bridge_zones)
            .map(|_| ModalAccess::from_normalized(&zt, top_bank.padded_len))
            .collect();
        let bridge_v_raw: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();
        let bridge_h_raw: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();
        let si_base_bv: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();
        let si_base_bh: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();

        let mut mode_orders = Vec::with_capacity(n_modes);
        mode_orders.extend_from_slice(profile.low_mode_orders);
        let cont_orders =
            ordered_plate_mode_pairs(profile.soundboard_shape.aspect_x_over_y(), n_modes);
        for pair in cont_orders {
            if mode_orders.len() >= n_modes {
                break;
            }
            if !profile.low_mode_orders.contains(&pair) {
                mode_orders.push(pair);
            }
        }
        while mode_orders.len() < n_modes {
            mode_orders.push((1 + mode_orders.len() % 12, 1 + (mode_orders.len() / 12) % 4));
        }

        let r_mic = tuning.mic_distance_m.clamp(0.25, 2.0);
        let init_mics = MicArrayPreset::StereoORTF { distance_m: r_mic }.capsules()?;
        let mut combined_surface = init_surface.clone();
        if let Some(back_surface) = &back_surface {
            combined_surface
                .elements
                .extend_from_slice(&back_surface.elements);
            combined_surface.uv.extend_from_slice(&back_surface.uv);
        }
        let n_elems = combined_surface.elements.len();
        let rad_array = RayleighMicArray::new_with_max_sample_rate(
            &combined_surface.elements,
            &combined_surface.apertures,
            &init_mics,
            AirMedium::standard_20c(),
            sample_rate_hz,
            96_000.0_f64.max(sample_rate_hz),
        )?;

        let fdn_modes: [usize; FDN_CHANNELS] =
            core::array::from_fn(|i| (i * 4).min(profile.fdn_subspace_modes.min(n_modes) - 1));

        let mut body = Self {
            profile,
            coupled_back_plate,
            bridge_v_acc: bridge_v_acc.into_boxed_slice(),
            bridge_h_acc: bridge_h_acc.into_boxed_slice(),
            top_area_acc: ModalAccess::from_normalized(&zt, top_bank.padded_len),
            bridge_v_raw: bridge_v_raw.into_boxed_slice(),
            bridge_h_raw: bridge_h_raw.into_boxed_slice(),
            top_area_raw: vec![0.0; n_modes].into_boxed_slice(),
            top_bank,
            cavity,
            back_bank,
            back_area_acc,
            room,
            fdn_modes,
            rad_array,
            phi_elem_mode: vec![0.0; n_elems * n_modes].into_boxed_slice(),
            elem_vel_buf: vec![0.0; n_elems].into_boxed_slice(),
            top_elem_count: init_surface.elements.len(),
            back_phi_elem_mode: vec![0.0; back_elem_count * back_mode_count].into_boxed_slice(),
            back_elem_vel_buf: vec![0.0; back_elem_count].into_boxed_slice(),
            back_modal_mass_kg,
            back_mode_orders,
            back_mode_rad_amp: vec![0.0; back_mode_count].into_boxed_slice(),
            back_radiation_enabled: true,
            simd_level: Level::new(),
            mode_orders: mode_orders.into_boxed_slice(),
            mode_rad_amp: vec![0.0; n_modes].into_boxed_slice(),
            mode_zone_weights: vec![[1.0; 3]; n_modes].into_boxed_slice(),
            base_mic_distance_m: r_mic,
            base_top_mass_kg: tuning.top_mass_kg.max(0.03),
            live_rad_scale: 1.0,
            cav_rad_scale: 0.0,
            last_room_mix: tuning.room_mix,
            last_rt60_low_s: tuning.room_rt60_s.clamp(0.05, 20.0),
            sample_rate_hz,
            proj_p_buf: vec![0.0; n_modes].into_boxed_slice(),
            si_base_sigma: vec![16.0; n_modes].into_boxed_slice(),
            si_base_bv: si_base_bv.into_boxed_slice(),
            si_base_bh: si_base_bh.into_boxed_slice(),
            si_base_rad_l: vec![0.0; n_modes].into_boxed_slice(),
            si_base_rad_r: vec![0.0; n_modes].into_boxed_slice(),
            si_base_cav_rad_scale: 0.0,
            si_base_fdn_phi: [profile.fdn_port_angle; FDN_CHANNELS],
            si_base_fdn_rt60_s: [tuning.room_rt60_s; FDN_CHANNELS],
            si_base_fdn_rad_l: [0.0; FDN_CHANNELS],
            si_base_fdn_rad_r: [0.0; FDN_CHANNELS],
            bptt_active: false,
            bptt_sigma_ratio: vec![1.0; n_modes].into_boxed_slice(),
            bptt_adm_ratio: vec![1.0; n_modes].into_boxed_slice(),
            bptt_rad_ratio: vec![1.0; n_modes].into_boxed_slice(),
            bptt_fdn_phi_ratio: [1.0; FDN_CHANNELS],
            bptt_fdn_rt60_ratio: [1.0; FDN_CHANNELS],
            bptt_fdn_rad_ratio: [1.0; FDN_CHANNELS],
        };
        body.apply_tuning(tuning);
        body.rebuild_radiation_array(tuning.mic_distance_m, tuning.size_scale)?;
        Ok(body)
    }

    /// Borrows the underlying strictly feed-forward room acoustics processor.
    #[inline]
    pub fn room(&self) -> &FeedForwardRoom {
        &self.room
    }

    /// Active pairwise-coprime odd-prime FDN delay lengths in samples.
    #[inline]
    pub fn fdn_delay_lengths(&self) -> &[usize; FDN_CHANNELS] {
        self.room.delay_lengths_samples()
    }

    /// Current soundhole monopole volume-velocity radiation scale (`0.0` for sealed shells).
    #[inline]
    pub fn cav_rad_scale(&self) -> f64 {
        self.cav_rad_scale
    }

    /// Number of spatial bridge zones (`1..=3`).
    #[inline]
    pub fn bridge_zones(&self) -> usize {
        self.profile.bridge_zones
    }

    /// Enables or disables the physical back-plate stereo radiation contribution.
    pub fn set_back_radiation_enabled(&mut self, enabled: bool) {
        self.back_radiation_enabled = enabled;
    }

    /// Returns the coupled back-plate modal mass used for mass normalization (`kg`).
    pub fn back_plate_modal_mass_kg(&self) -> f64 {
        self.back_modal_mass_kg
    }

    /// Returns active back-plate modal energy (`J`).
    pub fn back_plate_energy_j(&self) -> f64 {
        self.back_bank
            .as_ref()
            .map_or(0.0, ModalBank::hamiltonian_energy_j)
    }

    /// Re-discretizes top plate, optional cavity, 3D radiation rings, and feed-forward room
    /// with zero heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.top_bank.prepare(sample_rate_hz)?;
        if let Some(back_bank) = &mut self.back_bank {
            back_bank.prepare(sample_rate_hz)?;
        }
        if let Some(cav) = &mut self.cavity {
            cav.prepare(sample_rate_hz)?;
        }
        self.rad_array.prepare(sample_rate_hz)?;
        self.room.prepare(sample_rate_hz)?;
        self.sample_rate_hz = sample_rate_hz;
        self.sync_active_caches();
        Ok(())
    }

    /// Clears dynamic state across plate, optional cavity, 3D radiation rings, and room.
    pub fn reset(&mut self) {
        self.top_bank.reset();
        if let Some(back_bank) = &mut self.back_bank {
            back_bank.reset();
        }
        if let Some(cav) = &mut self.cavity {
            cav.reset();
        }
        self.rad_array.reset();
        self.room.reset();
    }

    /// Rebuilds the 3D retarded [`RayleighMicArray`] geometry off the RT audio thread
    /// (called during construction and `apply_physical_params`).
    pub fn rebuild_radiation_array(
        &mut self,
        mic_distance_m: f64,
        size_scale: f64,
    ) -> Result<(), &'static str> {
        let r_mic = mic_distance_m.clamp(0.25, 2.0);
        let top_surface = self.profile.soundboard_shape.build_scaled(size_scale);
        let back_surface = self
            .coupled_back_plate
            .map(|config| config.profile)
            .map(|back| {
                let mut surface = self.profile.soundboard_shape.build_scaled(size_scale);
                for element in &mut surface.elements {
                    element.pos_m[2] -= back.surface_offset_m * size_scale;
                }
                surface
            });
        let mics = MicArrayPreset::StereoORTF { distance_m: r_mic }.capsules()?;
        let zone_opt = if self.profile.bridge_zones > 1 {
            Some(&self.mode_zone_weights[..])
        } else {
            None
        };
        let top_phi = build_modal_shapes_3d(
            &top_surface,
            &self.mode_orders,
            &self.mode_rad_amp,
            zone_opt,
        );
        let back_phi = back_surface.as_ref().map(|surface| {
            build_modal_shapes_3d(
                surface,
                &self.back_mode_orders,
                &self.back_mode_rad_amp,
                None,
            )
        });
        let top_n = top_surface.elements.len();
        let back_n = back_surface.as_ref().map_or(0, |s| s.elements.len());
        let mut combined = top_surface.clone();
        if let Some(back) = &back_surface {
            combined.elements.extend_from_slice(&back.elements);
            combined.uv.extend_from_slice(&back.uv);
        }
        let n_modes = self.profile.top_modes;
        let mut phi_em = vec![0.0_f64; (top_n + back_n) * n_modes];
        for k in 0..n_modes {
            for e in 0..top_n {
                phi_em[e * n_modes + k] = top_phi[k * top_n + e];
            }
        }
        if let Some(back_phi) = &back_phi {
            let back_modes = self.back_mode_orders.len();
            for k in 0..back_modes {
                for e in 0..back_n {
                    self.back_phi_elem_mode[e * back_modes + k] = back_phi[k * back_n + e];
                }
            }
        }
        self.rad_array = RayleighMicArray::new_with_max_sample_rate(
            &combined.elements,
            &combined.apertures,
            &mics,
            AirMedium::standard_20c(),
            self.sample_rate_hz,
            96_000.0_f64.max(self.sample_rate_hz),
        )?;
        self.phi_elem_mode = phi_em.into_boxed_slice();
        self.elem_vel_buf = vec![0.0_f64; top_n + back_n].into_boxed_slice();
        self.top_elem_count = top_n;
        self.base_mic_distance_m = r_mic;
        self.live_rad_scale = 1.0;

        compute_modal_rad_magnitudes(
            &top_surface.elements,
            &mics,
            &top_phi,
            &self.top_bank.freq_hz[..n_modes],
            &mut self.si_base_rad_l,
            &mut self.si_base_rad_r,
        );
        self.sync_fdn_bptt_baseline(self.last_room_mix);
        Ok(())
    }

    /// Rebuilds soundboard modes, spatial bridge accesses, cavity air coupling, and room RT60
    /// strictly without heap allocation (RT-safe for `set_macros`).
    pub fn apply_tuning(&mut self, tuning: &PluckedBodyTuning) {
        let p = self.profile;
        let inv_sz = (1.0 / tuning.size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let t1_hz = tuning.t1_freq_hz * inv_sz;
        let q_base = tuning.q_factor.clamp(3.0, 40.0);
        let m_top = tuning.top_mass_kg.max(0.03);
        let inv_sqrt_m = 1.0 / m_top.sqrt();
        let r_mic = tuning.mic_distance_m.clamp(0.25, 2.0);
        self.last_room_mix = tuning.room_mix;
        self.live_rad_scale =
            (self.base_mic_distance_m / r_mic) * (self.base_top_mass_kg / m_top).sqrt();

        for z in 0..p.bridge_zones {
            self.bridge_v_acc[z].phi.fill(0.0);
            self.bridge_h_acc[z].phi.fill(0.0);
        }
        self.top_area_acc.phi.fill(0.0);

        let (k_air_open, w_a0_open) = match tuning.cavity {
            PluckedCavityKind::HelmholtzOpen {
                cavity_vol_m3,
                a0_hz,
                ..
            } => (
                RHO_AIR * C_AIR * C_AIR / cavity_vol_m3.max(1e-4),
                TAU * a0_hz * inv_sz,
            ),
            PluckedCavityKind::SealedAirSpring { .. } => (0.0, 0.0),
        };
        let k_air_sealed = match tuning.cavity {
            PluckedCavityKind::SealedAirSpring { cavity_vol_m3 } => {
                let v_cav = (cavity_vol_m3 * tuning.size_scale.powi(3)).clamp(1.5e-3, 1.2e-2);
                RHO_AIR * C_AIR * C_AIR / v_cav
            }
            PluckedCavityKind::HelmholtzOpen { .. } => 0.0,
        };
        let mut c_plates_dyn = 0.0_f64;

        let n_low = p.low_modes.len();
        let mut last_low_hz = t1_hz;
        for (k, mode) in p.low_modes.iter().enumerate() {
            let f_plate = t1_hz * mode.freq_ratio;
            let hz = match tuning.cavity {
                PluckedCavityKind::HelmholtzOpen { .. } => f_plate,
                PluckedCavityKind::SealedAirSpring { .. } => {
                    let w_sq = (TAU * f_plate).powi(2)
                        + k_air_sealed * (mode.area_m2 * mode.area_m2) / m_top;
                    w_sq.sqrt() / TAU
                }
            }
            .clamp(p.low_freq_clamp_hz.0, p.low_freq_clamp_hz.1);
            last_low_hz = hz;
            self.top_bank.freq_hz[k] = hz;
            let sig = PI * hz / (q_base * mode.q_rel).max(p.low_q_floor);
            self.top_bank.sigma_s_inv[k] =
                (sig * 1.0).clamp(p.low_sigma_clamp.0, p.low_sigma_clamp.1);

            let sign_h = if k % 2 == 0 { 1.0 } else { -1.0 };
            for z in 0..p.bridge_zones {
                let br_v = mode.zone_weights[z] * tuning.zone_gains[z] * inv_sqrt_m;
                self.bridge_v_acc[z].phi[k] = br_v;
                self.bridge_h_acc[z].phi[k] = p.bridge_h_ratio_low * br_v * sign_h;
            }
            self.mode_zone_weights[k] = if p.bridge_zones == 3 {
                [
                    mode.zone_weights[0] * tuning.zone_gains[0],
                    mode.zone_weights[1] * tuning.zone_gains[1],
                    mode.zone_weights[2] * tuning.zone_gains[2],
                ]
            } else {
                [1.0; 3]
            };
            if let PluckedCavityKind::HelmholtzOpen { a0_hz, .. } = tuning.cavity {
                let phi_area = mode.area_m2 * inv_sqrt_m;
                self.top_area_acc.phi[k] = phi_area;
                if hz > a0_hz * inv_sz * 1.15 && phi_area > 0.0 {
                    let wk = TAU * hz;
                    c_plates_dyn += (phi_area * phi_area) / (wk * wk - w_a0_open * w_a0_open);
                }
            }
            self.mode_rad_amp[k] = mode.rad_weight * inv_sqrt_m;
        }

        if let (Some(back_profile), Some(back_bank), Some(back_area_acc)) = (
            self.coupled_back_plate.map(|config| config.profile),
            self.back_bank.as_mut(),
            self.back_area_acc.as_mut(),
        ) {
            let inv_sqrt_back_mass = 1.0 / self.back_modal_mass_kg.max(1.0e-9).sqrt();
            let denominator = (1.0 - back_profile.poisson_xy * back_profile.poisson_xy).max(1.0e-6);
            let d_x =
                back_profile.youngs_x_pa * back_profile.thickness_m.powi(3) / (12.0 * denominator);
            let d_y =
                back_profile.youngs_y_pa * back_profile.thickness_m.powi(3) / (12.0 * denominator);
            let d_xy = back_profile.poisson_xy
                * back_profile.youngs_y_pa
                * back_profile.thickness_m.powi(3)
                / (12.0 * denominator);
            let d_s = back_profile.shear_pa * back_profile.thickness_m.powi(3) / 12.0;
            let areal_mass = back_profile.density_kg_m3 * back_profile.thickness_m;
            let raw_frequency = |m: usize, n: usize| {
                let kx = PI * m as f64 / back_profile.length_x_m.max(1.0e-6);
                let ky = PI * n as f64 / back_profile.length_y_m.max(1.0e-6);
                let omega_sq = (d_x * kx.powi(4)
                    + 2.0 * (d_xy + 2.0 * d_s) * kx * kx * ky * ky
                    + d_y * ky.powi(4))
                    / areal_mass.max(1.0e-9);
                omega_sq.max(0.0).sqrt() / TAU
            };
            let raw_t1 = raw_frequency(1, 1).max(1.0e-6);
            back_area_acc.phi.fill(0.0);
            for k in 0..back_profile.modes {
                let (m, n) = self.back_mode_orders[k];
                let back_t1_hz = self
                    .coupled_back_plate
                    .map_or(tuning.t1_freq_hz, |config| config.t1_freq_hz);
                let hz = if k < back_profile.low_modes.len() {
                    back_t1_hz * inv_sz * raw_frequency(m, n) / raw_t1
                } else {
                    let continuum_modes = back_profile.modes - back_profile.low_modes.len();
                    let continuum_index = k - back_profile.low_modes.len();
                    let u = if continuum_modes <= 1 {
                        0.0
                    } else {
                        continuum_index as f64 / (continuum_modes - 1) as f64
                    };
                    let start_hz = back_t1_hz * back_profile.cont_start_ratio;
                    (start_hz * (back_profile.cont_end_hz / start_hz).powf(u)) * inv_sz
                };
                back_bank.freq_hz[k] = hz;
                let q_rel = if k < back_profile.low_modes.len() {
                    back_profile.low_modes[k].q_rel
                } else {
                    18.0 / q_base
                };
                let q = (q_base * q_rel).max(1.0);
                back_bank.sigma_s_inv[k] =
                    ((PI * hz / q) * 1.0).clamp(p.cont_sigma_clamp.0, p.cont_sigma_clamp.1);
                let area_m2 = if k < back_profile.low_modes.len() {
                    back_profile.low_modes[k].area_m2
                } else {
                    0.0
                };
                let phi_area = area_m2 * inv_sqrt_back_mass;
                back_area_acc.phi[k] = phi_area;
                self.back_mode_rad_amp[k] = inv_sqrt_back_mass;
                if let PluckedCavityKind::HelmholtzOpen { a0_hz, .. } = tuning.cavity
                    && hz > a0_hz * inv_sz * 1.15
                    && phi_area > 0.0
                {
                    let wk = TAU * hz;
                    c_plates_dyn += (phi_area * phi_area) / (wk * wk - w_a0_open * w_a0_open);
                }
            }
            back_area_acc.eff_inv_mass = back_area_acc.phi.iter().map(|v| v * v).sum();
            back_area_acc.window = 0..back_profile.low_modes.len();
        }

        match tuning.cavity {
            PluckedCavityKind::HelmholtzOpen {
                cavity_vol_m3,
                a0_hz,
                cav_rad_ratio,
            } => {
                self.cav_rad_scale = cav_rad_ratio;
                let wall_ratio = (k_air_open * c_plates_dyn).clamp(0.0, 0.82);
                let a0_rigid = a0_hz * inv_sz * (1.0 + wall_ratio).sqrt();
                let cav_new = build_helmholtz_cavity(p, cavity_vol_m3, a0_rigid, q_base, 1.0);
                if let Some(cav) = &mut self.cavity {
                    cav.mass_h = cav_new.mass_h;
                    cav.k_air = cav_new.k_air;
                    cav.r_h = cav_new.r_h;
                }
            }
            PluckedCavityKind::SealedAirSpring { .. } => {
                self.cav_rad_scale = 0.0;
            }
        }

        let f_anchor = if p.cont_start_from_last_low {
            last_low_hz
        } else {
            t1_hz
        };
        let f_start = (f_anchor * p.cont_start_ratio).max(p.cont_start_min_hz);
        let hf_fc = tuning.hf_rolloff_hz.max(1_400.0);
        populate_plate_continuum(
            &mut self.top_bank,
            &mut self.bridge_v_acc,
            &mut self.bridge_h_acc,
            &mut self.top_area_acc,
            &mut self.mode_rad_amp,
            &ContinuumParams {
                n_low,
                n_total: p.top_modes,
                f_start,
                f_end: p.cont_end_hz,
                f_max: p.cont_max_hz,
                jitter: p.cont_jitter,
                q_base: q_base * p.cont_q_scale,
                q_hf_drop: p.cont_q_hf_drop,
                q_ref_hz: p.cont_q_ref_hz,
                q_floor: p.cont_q_floor,
                sigma_scale: 1.0,
                sigma_clamp: p.cont_sigma_clamp,
                hf_fc,
                wood_lp_exp: p.cont_wood_lp_exp,
                bridge_lp_hz: p.cont_bridge_lp_hz,
                bridge_lp_exp: p.cont_bridge_lp_exp,
                bridge_amp: p.cont_bridge_amp,
                bridge_h_ratio: p.bridge_h_ratio_cont,
                rad_amp: p.cont_rad_amp,
                amp_var_scale: 0.18,
                inv_sqrt_m,
                zones: p.continuum_zones,
                zone_gains: &tuning.zone_gains,
            },
        );
        if p.bridge_zones == 3 {
            let rem = (p.top_modes - n_low) as f64;
            for idx in n_low..p.top_modes {
                let u = (idx - n_low) as f64 / (rem - 1.0).max(1.0);
                // Partition continuum flexural modes across the 3 spatial bridge zones so
                // bridge admittance and 3D radiating mode shapes share the same spatial region
                // (bass zone 0 -> left `-x`, mid zone 1 -> center, treble zone 2 -> right `+x`),
                // while retaining weak cross-board overlap for physical sympathetic resonance.
                let dom_z = idx % 3;
                let loc = match dom_z {
                    0 => [1.00, 0.38, 0.14],
                    1 => [0.36, 1.00, 0.36],
                    _ => [0.14, 0.38, 1.00],
                };
                // Normalize RMS gain across the 3 zones so aggregate modal density matches `continuum_zones`.
                let base_w = [
                    (p.continuum_zones[0].base + p.continuum_zones[0].slope * u)
                        .max(p.continuum_zones[0].min_weight)
                        * tuning.zone_gains[0],
                    (p.continuum_zones[1].base + p.continuum_zones[1].slope * u)
                        .max(p.continuum_zones[1].min_weight)
                        * tuning.zone_gains[1],
                    (p.continuum_zones[2].base + p.continuum_zones[2].slope * u)
                        .max(p.continuum_zones[2].min_weight)
                        * tuning.zone_gains[2],
                ];
                let loc_norm = 3.0 / (loc[0] + loc[1] + loc[2]);
                let zw = [
                    base_w[0] * loc[0] * loc_norm,
                    base_w[1] * loc[1] * loc_norm,
                    base_w[2] * loc[2] * loc_norm,
                ];
                for (z, &loc_z) in loc.iter().enumerate() {
                    let ratio = loc_z * loc_norm;
                    self.bridge_v_acc[z].phi[idx] *= ratio;
                    self.bridge_h_acc[z].phi[idx] *= ratio;
                }
                self.mode_zone_weights[idx] = zw;
            }
        }

        self.fdn_modes =
            core::array::from_fn(|i| (i * 4).min(p.fdn_subspace_modes.min(p.top_modes) - 1));
        self.si_base_sigma
            .copy_from_slice(&self.top_bank.sigma_s_inv[..p.top_modes]);
        for z in 0..p.bridge_zones {
            self.si_base_bv[z].copy_from_slice(&self.bridge_v_acc[z].phi[..p.top_modes]);
            self.si_base_bh[z].copy_from_slice(&self.bridge_h_acc[z].phi[..p.top_modes]);
        }
        self.si_base_cav_rad_scale = self.cav_rad_scale;
        for ch in 0..FDN_CHANNELS {
            self.si_base_fdn_phi[ch] = p.fdn_port_angle;
            self.si_base_fdn_rt60_s[ch] = (tuning.room_rt60_s * (0.88 + 0.015 * ch as f64))
                .clamp(p.fdn_rt60_clamp.0, p.fdn_rt60_clamp.1);
        }
        self.sync_fdn_bptt_baseline(tuning.room_mix);
        self.apply_bptt_overlay_and_finalize();
    }

    fn sync_fdn_bptt_baseline(&mut self, _room_mix: f64) {
        let mut rad_sq = 0.0_f64;
        let max_idx = self.si_base_rad_l.len().saturating_sub(1);
        for &m in &self.fdn_modes {
            let k = m.min(max_idx);
            rad_sq += 0.5
                * (self.si_base_rad_l[k] * self.si_base_rad_l[k]
                    + self.si_base_rad_r[k] * self.si_base_rad_r[k]);
        }
        let scale = rad_sq.sqrt().max(0.2);
        let norm = 1.0 / (FDN_CHANNELS as f64).sqrt();
        for ch in 0..FDN_CHANNELS {
            let sign = if ch % 4 < 2 { 1.0 } else { -1.0 };
            if ch % 2 == 0 {
                self.si_base_fdn_rad_l[ch] = norm * sign * scale;
                self.si_base_fdn_rad_r[ch] = 0.0;
            } else {
                self.si_base_fdn_rad_l[ch] = 0.0;
                self.si_base_fdn_rad_r[ch] = norm * sign * scale;
            }
        }
    }

    fn apply_bptt_overlay_and_finalize(&mut self) {
        let p = self.profile;
        let n_modes = p.top_modes;
        let mut avg_rt60 = 0.0_f64;
        if self.bptt_active {
            for k in 0..n_modes {
                self.top_bank.sigma_s_inv[k] =
                    (self.si_base_sigma[k] * self.bptt_sigma_ratio[k]).clamp(0.5, 18_000.0);
                let adm_r = self.bptt_adm_ratio[k];
                for z in 0..p.bridge_zones {
                    self.bridge_v_acc[z].phi[k] = self.si_base_bv[z][k] * adm_r;
                    self.bridge_h_acc[z].phi[k] = self.si_base_bh[z][k] * adm_r;
                }
            }
            for ch in 0..FDN_CHANNELS {
                avg_rt60 += self.si_base_fdn_rt60_s[ch] * self.bptt_fdn_rt60_ratio[ch];
            }
            avg_rt60 /= FDN_CHANNELS as f64;
            if self.cavity.is_some() {
                self.cav_rad_scale =
                    self.si_base_cav_rad_scale * self.bptt_rad_ratio[0].clamp(0.4, 2.5);
            }
        } else {
            self.top_bank.sigma_s_inv[..n_modes].copy_from_slice(&self.si_base_sigma);
            for z in 0..p.bridge_zones {
                self.bridge_v_acc[z].phi[..n_modes].copy_from_slice(&self.si_base_bv[z]);
                self.bridge_h_acc[z].phi[..n_modes].copy_from_slice(&self.si_base_bh[z]);
            }
            self.cav_rad_scale = self.si_base_cav_rad_scale;
            avg_rt60 = self.si_base_fdn_rt60_s.iter().sum::<f64>();
            avg_rt60 /= FDN_CHANNELS as f64;
        }
        let rt_low = avg_rt60.clamp(0.05, p.fdn_rt60_clamp.1.max(0.05));
        if (rt_low - self.last_rt60_low_s).abs() > 1e-12 {
            let rt_high = (rt_low * 0.56).clamp(0.05, 20.0);
            let _ = self.room.set_rt60(rt_low, rt_high, 1_800.0);
            self.last_rt60_low_s = rt_low;
        }
        self.finalize_caches();
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] (free of any Stage-2 BPTT overlay)
    /// across all `top_modes`. Multi-zone instruments report sign-preserving RMS bridge admittance
    /// across active zones.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        let p = self.profile;
        let n_modes = p.top_modes;
        let n_zones = p.bridge_zones;
        let mut bw_v = Vec::with_capacity(n_modes);
        let mut bw_h = Vec::with_capacity(n_modes);
        let inv_z = 1.0 / n_zones as f64;
        for k in 0..n_modes {
            if n_zones == 1 {
                bw_v.push(self.si_base_bv[0][k]);
                bw_h.push(self.si_base_bh[0][k]);
            } else {
                let (mut sv, mut sh, mut sum_v, mut sum_h) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for z in 0..n_zones {
                    let v = self.si_base_bv[z][k];
                    let h = self.si_base_bh[z][k];
                    sv += v * v;
                    sh += h * h;
                    sum_v += v;
                    sum_h += h;
                }
                bw_v.push(
                    (sv * inv_z)
                        .sqrt()
                        .copysign(if sum_v < 0.0 { -1.0 } else { 1.0 }),
                );
                bw_h.push(
                    (sh * inv_z)
                        .sqrt()
                        .copysign(if sum_h < 0.0 { -1.0 } else { 1.0 }),
                );
            }
        }
        let mut fdn_gain = Vec::with_capacity(FDN_CHANNELS);
        let sr = self.sample_rate_hz.max(1.0);
        let lens = self.room.delay_lengths_samples();
        for (ch, &len) in lens.iter().enumerate().take(FDN_CHANNELS) {
            let tau = len as f64 / sr;
            let rt60 = self.si_base_fdn_rt60_s[ch].max(1e-3);
            let g = (-6.907_755_278_982_137 * tau / rt60)
                .exp()
                .clamp(1e-6, 0.999_999_999);
            fdn_gain.push(g);
        }
        Ok(PassiveBodyBaseline {
            freq_hz: self.top_bank.freq_hz[..n_modes].to_vec(),
            sigma_s_inv: self.si_base_sigma.to_vec(),
            bw_v,
            bw_h,
            rad_l: self.si_base_rad_l.to_vec(),
            rad_r: self.si_base_rad_r.to_vec(),
            fdn_phi: self.si_base_fdn_phi.to_vec(),
            fdn_gain,
            fdn_rad_l: self.si_base_fdn_rad_l.to_vec(),
            fdn_rad_r: self.si_base_fdn_rad_r.to_vec(),
        })
    }

    /// Validates and caches a strictly passive Stage-2 [`PassiveBodyBpttPreset`] off the audio
    /// thread so subsequent RT `apply_tuning`/`prepare` calls stay strictly allocation-free.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        preset.validate()?;
        let baseline = self.body_bptt_baseline()?;
        let ops = preset.project(&baseline);
        let n_modes = self.profile.top_modes;
        let nm = n_modes.min(ops.sigma_s_inv.len());
        for k in 0..nm {
            let base_sig = baseline.sigma_s_inv[k].max(1e-9);
            self.bptt_sigma_ratio[k] = (ops.sigma_s_inv[k] / base_sig).clamp(0.05, 20.0);
            let base_bv = baseline.bw_v[k];
            let base_bh = baseline.bw_h[k];
            self.bptt_adm_ratio[k] = if base_bv.abs() > 1e-12 {
                (ops.bw_v[k] / base_bv).clamp(0.05, 20.0)
            } else if base_bh.abs() > 1e-12 {
                (ops.bw_h[k] / base_bh).clamp(0.05, 20.0)
            } else {
                1.0
            };
            let base_rl = baseline.rad_l[k];
            let base_rr = baseline.rad_r[k];
            self.bptt_rad_ratio[k] = if base_rl.abs() > 1e-12 {
                (ops.rad_l[k] / base_rl).clamp(0.05, 20.0)
            } else if base_rr.abs() > 1e-12 {
                (ops.rad_r[k] / base_rr).clamp(0.05, 20.0)
            } else {
                1.0
            };
        }
        for k in nm..n_modes {
            self.bptt_sigma_ratio[k] = 1.0;
            self.bptt_adm_ratio[k] = 1.0;
            self.bptt_rad_ratio[k] = 1.0;
        }
        let max_rt60 = self.profile.fdn_rt60_clamp.1;
        let sr = self.sample_rate_hz.max(1.0);
        let lens = self.room.delay_lengths_samples();
        for (ch, &len) in lens.iter().enumerate().take(FDN_CHANNELS) {
            if ch < ops.fdn_gain.len() {
                let base_phi = self.si_base_fdn_phi[ch].max(1e-9);
                self.bptt_fdn_phi_ratio[ch] = (ops.fdn_phi[ch] / base_phi).clamp(0.0, 20.0);
                let g = ops.fdn_gain[ch].clamp(1e-6, 0.999_999);
                let tau = len as f64 / sr;
                let rt60 = (-6.907_755_278_982_137 * tau / g.ln()).clamp(0.04, max_rt60);
                let base_rt60 = self.si_base_fdn_rt60_s[ch].max(1e-3);
                self.bptt_fdn_rt60_ratio[ch] = (rt60 / base_rt60).clamp(0.05, 20.0);
                let base_rl = self.si_base_fdn_rad_l[ch];
                let base_rr = self.si_base_fdn_rad_r[ch];
                self.bptt_fdn_rad_ratio[ch] = if base_rl.abs() > 1e-12 {
                    (ops.fdn_rad_l[ch] / base_rl).clamp(0.05, 20.0)
                } else if base_rr.abs() > 1e-12 {
                    (ops.fdn_rad_r[ch] / base_rr).clamp(0.05, 20.0)
                } else {
                    1.0
                };
            } else {
                self.bptt_fdn_phi_ratio[ch] = 1.0;
                self.bptt_fdn_rt60_ratio[ch] = 1.0;
                self.bptt_fdn_rad_ratio[ch] = 1.0;
            }
        }
        self.bptt_active = true;
        self.apply_bptt_overlay_and_finalize();
        Ok(())
    }

    /// Clears any active Stage-2 [`PassiveBodyBpttPreset`] overlay and restores the
    /// un-attenuated SI baseline operators with zero heap allocations.
    pub fn clear_body_bptt_preset(&mut self) {
        self.bptt_sigma_ratio.fill(1.0);
        self.bptt_adm_ratio.fill(1.0);
        self.bptt_rad_ratio.fill(1.0);
        self.bptt_fdn_phi_ratio.fill(1.0);
        self.bptt_fdn_rt60_ratio.fill(1.0);
        self.bptt_fdn_rad_ratio.fill(1.0);
        self.bptt_active = false;
        self.apply_bptt_overlay_and_finalize();
    }

    fn finalize_caches(&mut self) {
        let p = self.profile;
        let n_modes = p.top_modes;
        for z in 0..p.bridge_zones {
            self.bridge_v_raw[z].copy_from_slice(&self.bridge_v_acc[z].phi[..n_modes]);
            self.bridge_h_raw[z].copy_from_slice(&self.bridge_h_acc[z].phi[..n_modes]);
        }
        self.top_area_raw
            .copy_from_slice(&self.top_area_acc.phi[..n_modes]);
        let _ = self.top_bank.prepare(self.sample_rate_hz);
        if let Some(back_bank) = &mut self.back_bank {
            let _ = back_bank.prepare(self.sample_rate_hz);
        }
        self.sync_active_caches();
    }

    /// Masks un-culled bridge and cavity-area geometric accesses against live
    /// `top_bank.omega_prewarped[k] > 0.0` and recomputes effective inverse inertias
    /// with zero heap allocation.
    pub fn sync_active_caches(&mut self) {
        let p = self.profile;
        let n_modes = p.top_modes;
        let padded = self.top_bank.padded_len;
        let n_low = p.low_modes.len();
        for z in 0..p.bridge_zones {
            let mut ev = 0.0_f64;
            let mut eh = 0.0_f64;
            for k in 0..n_modes {
                if self.top_bank.omega_prewarped[k] > 0.0 {
                    let bv = self.bridge_v_raw[z][k];
                    let bh = self.bridge_h_raw[z][k];
                    self.bridge_v_acc[z].phi[k] = bv;
                    self.bridge_h_acc[z].phi[k] = bh;
                    ev += bv * bv;
                    eh += bh * bh;
                } else {
                    self.bridge_v_acc[z].phi[k] = 0.0;
                    self.bridge_h_acc[z].phi[k] = 0.0;
                }
            }
            self.bridge_v_acc[z].phi[n_modes..padded].fill(0.0);
            self.bridge_h_acc[z].phi[n_modes..padded].fill(0.0);
            self.bridge_v_acc[z].eff_inv_mass = ev;
            self.bridge_h_acc[z].eff_inv_mass = eh;
            self.bridge_v_acc[z].window = 0..padded;
            self.bridge_h_acc[z].window = 0..padded;
        }
        let mut ea = 0.0_f64;
        for k in 0..n_low {
            if self.top_bank.omega_prewarped[k] > 0.0 {
                let a = self.top_area_raw[k];
                self.top_area_acc.phi[k] = a;
                ea += a * a;
            } else {
                self.top_area_acc.phi[k] = 0.0;
            }
        }
        self.top_area_acc.phi[n_low..padded].fill(0.0);
        self.top_area_acc.eff_inv_mass = ea;
        self.top_area_acc.window = 0..n_low;
        if let Some(back_area_acc) = &mut self.back_area_acc {
            if let Some(back_bank) = &self.back_bank {
                let active_len = back_bank.padded_len;
                for k in 0..active_len {
                    if back_bank.omega_prewarped[k] <= 0.0 {
                        back_area_acc.phi[k] = 0.0;
                    }
                }
                back_area_acc.eff_inv_mass = back_area_acc.phi.iter().map(|v| v * v).sum();
            }
        }
    }

    /// Advances the coupled soundboard and optional Helmholtz cavity, returning
    /// `(midpoint_cavity_velocity, dissipated_j)`. Sealed shells return `0.0` velocity.
    #[inline]
    pub fn step_with_diss(&mut self, dt: f64) -> (f64, f64) {
        if let Some(cav) = &mut self.cavity {
            let u_h_prev = cav.p_h / cav.mass_h;
            let back = self.back_bank.as_mut().zip(self.back_area_acc.as_ref());
            let (_p_cav, diss) = DiracJunction::step_pneumatic_cavity_port_with_dissipation(
                cav,
                &mut self.top_bank,
                &self.top_area_acc,
                back,
                dt,
            );
            let u_h_next = cav.p_h / cav.mass_h;
            (0.5 * (u_h_prev + u_h_next), diss)
        } else {
            (0.0, self.top_bank.step_exact_simd_with_dissipation(None))
        }
    }

    /// Projects 3D retarded stereo acoustic pressure (`Pa`) from exact surface acceleration
    /// `dv_e/dt` + optional soundhole monopole (`-u_h_mid`), then superimposes strictly
    /// feed-forward `FeedForwardRoom`.
    ///
    /// Uses `RayleighMicArray` (backward-difference `dv_e/dt`) rather than free-oscillation
    /// `-w_k^2 x_k` so forced sub-resonance soundboard motion (e.g., 110 Hz on a 560 Hz Pipa top)
    /// radiates exact physical dipole/monopole pressure without `F_k/m_k` bridge-force inflation.
    ///
    /// Returns `((out_l, out_r), room_dissipated_j, room_external_work_j)`.
    #[inline]
    pub fn step_and_radiate_stereo(
        &mut self,
        u_h_mid: f64,
        room_mix: f64,
        lossless_audit: bool,
    ) -> ((f64, f64), f64, f64) {
        let n = self.profile.top_modes;
        let p_slice: &[f64] = if self.bptt_active {
            let s = self.live_rad_scale;
            for k in 0..n {
                self.proj_p_buf[k] = self.top_bank.p[k] * (s * self.bptt_rad_ratio[k]);
            }
            &self.proj_p_buf
        } else if (self.live_rad_scale - 1.0).abs() > 1e-12 {
            let s = self.live_rad_scale;
            for k in 0..n {
                self.proj_p_buf[k] = self.top_bank.p[k] * s;
            }
            &self.proj_p_buf
        } else {
            &self.top_bank.p[..n]
        };
        let n_elems = self.top_elem_count;
        let lvl = self.simd_level;
        for e in 0..n_elems {
            let row = &self.phi_elem_mode[e * n..(e + 1) * n];
            self.elem_vel_buf[e] = simd::dot_f64(lvl, row, p_slice);
        }
        if self.back_radiation_enabled {
            if let Some(back_bank) = &self.back_bank {
                let back_modes = self.back_mode_orders.len();
                for e in 0..self.back_elem_vel_buf.len() {
                    let row = &self.back_phi_elem_mode[e * back_modes..(e + 1) * back_modes];
                    self.back_elem_vel_buf[e] = simd::dot_f64(lvl, row, &back_bank.p[..back_modes]);
                    self.elem_vel_buf[n_elems + e] = self.back_elem_vel_buf[e];
                }
            }
        } else {
            self.elem_vel_buf[n_elems..].fill(0.0);
            self.back_elem_vel_buf.fill(0.0);
        }
        let ap_val = [-self.cav_rad_scale * u_h_mid * self.live_rad_scale];
        let ap_slice: &[f64] = if self.cavity.is_some() { &ap_val } else { &[] };
        let (p_l, p_r) = self.rad_array.step_stereo(&self.elem_vel_buf, ap_slice);
        if lossless_audit || room_mix <= 0.0 {
            let out = self.room.process_stereo(p_l, p_r, 0.0);
            return (out, 0.0, 0.0);
        }
        let out = self.room.process_stereo(p_l, p_r, room_mix);
        let rled = self.room.last_step_energy();
        (out, rled.dissipated_j, rled.external_work_j)
    }

    /// Enables or disables lossless audit mode across plate, optional cavity, and resets room.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.top_bank.set_lossless_audit(enabled);
        if let Some(back_bank) = &mut self.back_bank {
            back_bank.set_lossless_audit(enabled);
        }
        if let Some(cav) = &mut self.cavity {
            cav.set_lossless_audit(enabled);
        }
        if enabled {
            self.room.reset();
        }
    }

    /// Stored linear energy across soundboard and optional Helmholtz cavity (`J`).
    #[inline]
    pub fn plate_and_cavity_energy_j(&self) -> f64 {
        let mut e = self.top_bank.hamiltonian_energy_j();
        let mut vol = self.top_bank.current_port_displacement(&self.top_area_acc);
        if let (Some(back_bank), Some(back_area_acc)) = (&self.back_bank, &self.back_area_acc) {
            e += back_bank.hamiltonian_energy_j();
            vol += back_bank.current_port_displacement(back_area_acc);
        }
        if let Some(cav) = &self.cavity {
            e += cav.kinetic_energy_j() + cav.coupled_potential_energy_j(vol);
        }
        e
    }

    /// Stored recursive FDN wave energy inside the feed-forward room (`0.0` at `room_mix == 0.0`).
    #[inline]
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.fdn_energy_j()
    }

    /// Returns Gate G9 narrow-waist primitive usage counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.top_bank.usage_counters();
        if let Some(back_bank) = &self.back_bank {
            c.merge(back_bank.usage_counters());
        }
        if let Some(cav) = &self.cavity {
            c.merge(cav.usage_counters());
        }
        c
    }

    /// Exports the active top modal bank and feed-forward room snapshot for chordophone GPU use.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        let sample_rate_hz = self.sample_rate_hz.max(1.0);
        let delays: Vec<f64> = self
            .room
            .delay_lengths_samples()
            .iter()
            .map(|&n| n as f64 / sample_rate_hz)
            .collect();
        let rt60s: Vec<f64> = self
            .si_base_fdn_rt60_s
            .iter()
            .map(|&r| r.clamp(0.05, 2.0))
            .collect();
        let mut fdn = UnitaryFdnBank::new(
            FdnMixerKind::Fwht16,
            &delays,
            &rt60s,
            4_500.0,
            sample_rate_hz,
            96_000.0_f64.max(sample_rate_hz),
        )
        .expect("build chordophone FDN snapshot");
        if self.last_room_mix > 1.0e-12 {
            for ch in 0..FDN_CHANNELS {
                fdn.set_port_angle(ch, self.si_base_fdn_phi[ch] * self.last_room_mix);
                fdn.rad_l[ch] = self.si_base_fdn_rad_l[ch] * self.last_room_mix;
                fdn.rad_r[ch] = self.si_base_fdn_rad_r[ch] * self.last_room_mix;
            }
        } else {
            for ch in 0..FDN_CHANNELS {
                fdn.set_port_angle(ch, 0.0);
                fdn.rad_l[ch] = 0.0;
                fdn.rad_r[ch] = 0.0;
            }
        }
        ChordophoneGpuBodyTables::from_modal_and_fdn(
            &self.top_bank,
            &self.bridge_v_acc[0].phi,
            &self.bridge_h_acc[0].phi,
            &self.si_base_rad_l,
            &self.si_base_rad_r,
            &fdn,
            &self.fdn_modes,
            512,
            sample_rate_hz,
        )
    }
}

fn build_helmholtz_cavity(
    p: &PluckedBodyProfile,
    cavity_vol_m3: f64,
    a0_hz: f64,
    q_factor: f64,
    body_damping_scale: f64,
) -> HelmholtzCavityPort {
    let k_air = RHO_AIR * C_AIR * C_AIR / cavity_vol_m3.max(1e-4);
    let w0 = TAU * a0_hz.clamp(p.cav_a0_clamp_hz.0, p.cav_a0_clamp_hz.1);
    let mass_h = k_air / (w0 * w0);
    let q_cav = (q_factor * p.cav_q_ratio / body_damping_scale.max(0.25).sqrt())
        .clamp(p.cav_q_clamp.0, p.cav_q_clamp.1);
    HelmholtzCavityPort {
        p_h: 0.0,
        q_h: 0.0,
        mass_h,
        k_air,
        r_h: w0 * mass_h / q_cav,
        lossless_audit: false,
        steps_executed: 0,
    }
}

/// Shared parameter block for [`populate_plate_continuum`].
pub struct ContinuumParams<'a> {
    /// Index of the first continuum mode (immediately after low discrete modes).
    pub n_low: usize,
    /// Total mode count in the soundboard bank.
    pub n_total: usize,
    /// Lower continuum frequency edge (`Hz`).
    pub f_start: f64,
    /// Upper target frequency edge (`Hz`).
    pub f_end: f64,
    /// Hard frequency ceiling after modal spacing jitter (`Hz`).
    pub f_max: f64,
    /// Relative deterministic spacing jitter amplitude.
    pub jitter: f64,
    /// Base quality factor at low frequencies.
    pub q_base: f64,
    /// High-frequency Q-drop coefficient.
    pub q_hf_drop: f64,
    /// Reference frequency (`Hz`) for Q-drop rolloff.
    pub q_ref_hz: f64,
    /// Minimum Q factor floor.
    pub q_floor: f64,
    /// Extra damping multiplier (e.g. `body_damping_scale`).
    pub sigma_scale: f64,
    /// Modal damping clamp `(min_s_inv, max_s_inv)`.
    pub sigma_clamp: (f64, f64),
    /// Wood viscoelastic HF rolloff corner (`Hz`).
    pub hf_fc: f64,
    /// Wood viscoelastic HF rolloff exponent.
    pub wood_lp_exp: f64,
    /// Bridge admittance lowpass corner (`Hz`).
    pub bridge_lp_hz: f64,
    /// Bridge admittance lowpass exponent.
    pub bridge_lp_exp: f64,
    /// Continuum bridge access scale factor.
    pub bridge_amp: f64,
    /// Horizontal-to-vertical bridge-rocking ratio.
    pub bridge_h_ratio: f64,
    /// Continuum radiation amplitude scale factor.
    pub rad_amp: f64,
    /// Mode-to-mode amplitude variation coefficient (`0.88 + amp_var_scale * |cos|`).
    pub amp_var_scale: f64,
    /// Inverse square root of effective top-plate modal mass (`kg^-0.5`).
    pub inv_sqrt_m: f64,
    /// Spatial bridge-zone profiles (`1..=3` zones).
    pub zones: &'a [PluckedContinuumZone],
    /// Per-zone bridge coupling gains.
    pub zone_gains: &'a [f64],
}

/// Populates the orthotropic high-frequency soundboard continuum across `top_bank`,
/// bridge-zone accesses, `top_area_acc`, and per-mode radiation amplitudes `mode_rad_amp`.
pub fn populate_plate_continuum(
    top_bank: &mut ModalBank,
    bridge_v_acc: &mut [ModalAccess],
    bridge_h_acc: &mut [ModalAccess],
    top_area_acc: &mut ModalAccess,
    mode_rad_amp: &mut [f64],
    c: &ContinuumParams<'_>,
) {
    let rem = (c.n_total - c.n_low) as f64;
    let log_step = (c.f_end / c.f_start).ln() / (rem - 1.0).max(1.0);
    let dens_norm = log_step.powf(0.25);

    for (idx, mode_amp) in mode_rad_amp
        .iter_mut()
        .enumerate()
        .take(c.n_total)
        .skip(c.n_low)
    {
        let u = (idx - c.n_low) as f64 / (rem - 1.0).max(1.0);
        let jitter = 1.0 + c.jitter * ((idx as f64 * 1.618_033_988_7) * PI).sin();
        let hz = (c.f_start * (c.f_end / c.f_start).powf(u) * jitter).min(c.f_max);
        top_bank.freq_hz[idx] = hz;

        let q_wood = (c.q_base / (1.0 + c.q_hf_drop * (hz / c.q_ref_hz).powf(0.55))).max(c.q_floor);
        let sigma = (PI * hz / q_wood) * c.sigma_scale;
        top_bank.sigma_s_inv[idx] = sigma.clamp(c.sigma_clamp.0, c.sigma_clamp.1);

        let wood_lp = 1.0 / (1.0 + (hz / c.hf_fc).powi(2)).powf(c.wood_lp_exp);
        let bridge_lp = 1.0 / (1.0 + (hz / c.bridge_lp_hz).powi(2)).powf(c.bridge_lp_exp);

        let sgn = if idx % 2 == 0 { 1.0 } else { -1.0 };
        let amp_var = 0.88 + c.amp_var_scale * (idx as f64 * E).cos().abs();
        let h_cos = (idx as f64 * 1.732_050_8).cos();
        for (z, zp) in c.zones.iter().enumerate() {
            let zw = (zp.base + zp.slope * u).max(zp.min_weight) * c.zone_gains[z];
            let br_v = sgn * c.bridge_amp * dens_norm * bridge_lp * amp_var * zw * c.inv_sqrt_m;
            bridge_v_acc[z].phi[idx] = br_v;
            bridge_h_acc[z].phi[idx] = c.bridge_h_ratio * br_v * h_cos;
        }
        top_area_acc.phi[idx] = 0.0;

        *mode_amp = c.rad_amp * dens_norm * wood_lp * amp_var * c.inv_sqrt_m;
    }
}

/// Computes per-mode retarded acoustic pressure magnitudes (`Pa / sqrt(J)`) at capsules 0 and 1
/// for Stage-2 BPTT baselines and off-RT GPU table export.
pub fn compute_modal_rad_magnitudes(
    elements: &[Element3D],
    mics: &[MicCapsuleSpec],
    phi_mode_elem: &[f64],
    freq_hz: &[f64],
    out_l: &mut [f64],
    out_r: &mut [f64],
) {
    let air = AirMedium::standard_20c();
    let n_elems = elements.len();
    let n_modes = freq_hz.len().min(out_l.len()).min(out_r.len());
    for (m_idx, out) in [(0_usize, out_l), (1_usize, out_r)] {
        let mic = mics[m_idx];
        for k in 0..n_modes {
            let w = TAU * freq_hz[k].max(0.0);
            let row = &phi_mode_elem[k * n_elems..(k + 1) * n_elems];
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (e, elem) in elements.iter().enumerate() {
                let dx = mic.pos_m[0] - elem.pos_m[0];
                let dy = mic.pos_m[1] - elem.pos_m[1];
                let dz = mic.pos_m[2] - elem.pos_m[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                let ux = dx / dist;
                let uy = dy / dist;
                let uz = dz / dist;
                let cos_phi = (elem.normal_unit[0] * ux
                    + elem.normal_unit[1] * uy
                    + elem.normal_unit[2] * uz)
                    .max(0.0);
                let cos_theta =
                    -(mic.aim_unit[0] * ux + mic.aim_unit[1] * uy + mic.aim_unit[2] * uz);
                let dir = mic.pattern.gain(cos_theta);
                let coeff = (air.rho_air * elem.area_m2 / (2.0 * PI * dist)) * dir * cos_phi;
                let (sn, cs) = (-w * dist / air.c_air).sin_cos();
                let amp = coeff * row[e];
                re += amp * cs;
                im += amp * sn;
            }
            out[k] = w * re.hypot(im);
        }
    }
}

/// Builds a strictly feed-forward studio chamber [`FeedForwardRoom`] scaled to `rt60_s`.
pub fn build_studio_room(rt60_s: f64, sr_hz: f64) -> Result<FeedForwardRoom, &'static str> {
    let mut spec = RoomSpec::studio_chamber();
    let rt_low = rt60_s.clamp(0.05, 20.0);
    spec.rt60_low_s = rt_low;
    spec.rt60_high_s = (rt_low * 0.56).clamp(0.05, 20.0);
    spec.crossover_hz = 1_800.0;
    FeedForwardRoom::new(spec, sr_hz, 96_000.0_f64.max(sr_hz))
}
