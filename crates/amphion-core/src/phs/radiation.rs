//! Shared 3D retarded Rayleigh–Sommerfeld multi-microphone acoustic radiation.
//!
//! Replaces 1st/2nd-order nearfield shelf filters with exact SI retarded surface
//! quadrature and modal-basis complex transfer across arbitrary 3D microphone arrays:
//! - Thermodynamic air state via Cramer (*JASA* 93(5), 2510–2516, 1993), Davis (1992)
//!   CIPM moist-air density, and Sutherland's dynamic viscosity law.
//! - First-order pressure-gradient polar patterns `D(theta) = (1 - a) + a cos(theta)`.
//! - Fractional delay propagation (4-point cubic Lagrange scatter-add ring buffers)
//!   with zero heap allocations on audio-thread `step_*` entry points.
//! - Monopole retarded aperture ports (Helmholtz soundhole / f-hole / bell) radiating
//!   true pressure `p_h(x_m, t) = rho_0 / (4 pi R_hm) * D_m(r_hat_hm) * dU_h/dt(t - R_hm/c_0)`.
//!
//! Coordinate convention for [`MicArrayPreset`]:
//! - Instrument / source sits near origin `[0, 0, 0]` radiating toward `+z`.
//! - `+x` is listener right, `-x` is listener left, `+y` is up.
//! - Microphone arrays sit at `z > 0` aimed generally toward `-z` (origin).

use crate::math::{pad_to_simd, simd};
use crate::phs::{ModalBank, ModalDiscretization};
use fearless_simd::Level;
use std::f64::consts::{FRAC_PI_4, PI};

/// Standard ambient CO2 mole fraction used in Cramer (1993) air-state evaluation.
const DEFAULT_CO2_MOLE_FRACTION: f64 = 0.0004;

/// Universal molar gas constant (`J / (mol * K)`, CODATA 2018).
const R_GAS_J_MOL_K: f64 = 8.314_462_618;

/// Molar mass of dry air at 400 ppm CO2 (`kg / mol`, Davis 1992 / CIPM).
const M_DRY_AIR_KG_MOL: f64 = 0.028_965_46;

/// Molar mass of water vapor (`kg / mol`, Davis 1992 / CIPM).
const M_WATER_VAPOR_KG_MOL: f64 = 0.018_015_28;

/// Thermodynamic acoustic air state (Cramer *JASA* 1993; Davis 1992 CIPM; Sutherland).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirMedium {
    /// Ambient moist-air density (`kg / m^3`).
    pub rho_air: f64,
    /// Ambient speed of sound (`m / s`).
    pub c_air: f64,
    /// Ambient dynamic viscosity (`Pa * s`).
    pub mu_air: f64,
    /// Ambient temperature (`deg C`).
    pub temp_c: f64,
    /// Ambient static pressure (`Pa`).
    pub pressure_pa: f64,
    /// Relative humidity in `[0.0, 1.0]`.
    pub rel_humidity: f64,
}

impl AirMedium {
    /// Standard dry air at 20.0 °C and 101 325 Pa (1 atm).
    #[inline]
    pub fn standard_20c() -> Self {
        Self::from_atmosphere(20.0, 101_325.0, 0.0)
            .expect("standard 20 C atmosphere is always valid")
    }

    /// Computes thermodynamic `(rho_air, c_air, mu_air)` from atmospheric state.
    ///
    /// Uses Cramer (*JASA* 93(5), 2510–2516, 1993) Eq. (17) interpolating polynomial for
    /// sound speed (with standard CO2 mole fraction `x_c = 0.0004`), Davis (1992) CIPM
    /// moist-air density with enhancement factor and compressibility `Z`, and Sutherland's
    /// law for dynamic viscosity.
    ///
    /// Strict validation: rejects non-finite or out-of-range inputs (`temp_c in [-10, 50]`,
    /// `pressure_pa in [50_000, 120_000]`, `rel_humidity in [0, 1]`).
    pub fn from_atmosphere(
        temp_c: f64,
        pressure_pa: f64,
        rel_humidity: f64,
    ) -> Result<Self, &'static str> {
        if !temp_c.is_finite() || !(-10.0..=50.0).contains(&temp_c) {
            return Err("AirMedium temp_c must be finite and within [-10.0, 50.0] C");
        }
        if !pressure_pa.is_finite() || !(50_000.0..=120_000.0).contains(&pressure_pa) {
            return Err("AirMedium pressure_pa must be finite and within [50000.0, 120000.0] Pa");
        }
        if !rel_humidity.is_finite() || !(0.0..=1.0).contains(&rel_humidity) {
            return Err("AirMedium rel_humidity must be finite and within [0.0, 1.0]");
        }

        let t = temp_c;
        let t2 = t * t;
        let t_k = t + 273.15;
        let p = pressure_pa;
        let x_c = DEFAULT_CO2_MOLE_FRACTION;

        // Davis (1992) / CIPM saturation vapor pressure (Pa) and enhancement factor.
        let p_sv = (1.237_884_7e-5 * t_k * t_k - 1.912_131_6e-2 * t_k + 33.937_110_47
            - 6.343_164_5e3 / t_k)
            .exp();
        let f_enh = 1.000_62 + 3.14e-8 * p + 5.6e-7 * t2;
        let x_w = (rel_humidity * f_enh * p_sv / p).clamp(0.0, 1.0);

        // Cramer (1993) JASA 93(5), 2510-2516, Eq. (17) speed of sound polynomial (m/s).
        const A0: f64 = 331.5024;
        const A1: f64 = 0.603_055;
        const A2: f64 = -0.000_528;
        const A3: f64 = 51.471_935;
        const A4: f64 = 0.149_587_4;
        const A5: f64 = -0.000_782;
        const A6: f64 = -1.82e-7;
        const A7: f64 = 3.73e-8;
        const A8: f64 = -2.93e-10;
        const A9: f64 = -85.209_31;
        const A10: f64 = -0.228_525;
        const A11: f64 = 5.91e-5;
        const A12: f64 = -2.835_149;
        const A13: f64 = -2.15e-13;
        const A14: f64 = 29.179_762;
        const A15: f64 = 0.000_486;

        let c_air = A0
            + A1 * t
            + A2 * t2
            + (A3 + A4 * t + A5 * t2) * x_w
            + (A6 + A7 * t + A8 * t2) * p
            + (A9 + A10 * t + A11 * t2) * x_c
            + A12 * x_w * x_w
            + A13 * p * p
            + A14 * x_c * x_c
            + A15 * x_w * p * x_c;

        // Davis (1992) CIPM compressibility factor Z and moist-air density (kg/m^3).
        let p_over_tk = p / t_k;
        let z = 1.0
            - p_over_tk
                * (1.581_23e-6 - 2.933_1e-8 * t + 1.104_3e-10 * t2
                    + (5.707e-6 - 2.051e-8 * t) * x_w
                    + (1.989_8e-4 - 2.376e-6 * t) * x_w * x_w)
            + p_over_tk * p_over_tk * (1.83e-11 - 0.765e-8 * x_w * x_w);
        let rho_air =
            (p * M_DRY_AIR_KG_MOL / (z * R_GAS_J_MOL_K * t_k))
                * (1.0 - x_w * (1.0 - M_WATER_VAPOR_KG_MOL / M_DRY_AIR_KG_MOL));

        // Sutherland's law for dry-air dynamic viscosity anchored at 20 C (293.15 K,
        // mu0 = phs::MU_AIR = 1.825e-5 Pa*s, S = 110.4 K, ISO 2533 / NIST reference slope).
        const T0_K: f64 = 293.15;
        const MU0_PA_S: f64 = crate::phs::MU_AIR;
        const S_K: f64 = 110.4;
        let mu_air = MU0_PA_S * (t_k / T0_K).powf(1.5) * ((T0_K + S_K) / (t_k + S_K));

        Ok(Self {
            rho_air,
            c_air,
            mu_air,
            temp_c,
            pressure_pa,
            rel_humidity,
        })
    }
}

/// First-order pressure-gradient microphone polar pattern: `D(theta) = (1 - a) + a cos(theta)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PolarPattern {
    /// Omnidirectional pressure capsule (`a = 0.0`).
    Omni,
    /// Cardioid capsule (`a = 0.5`, exact null at 180 deg).
    Cardioid,
    /// Supercardioid capsule (`a = 0.63`, exact null at ~126 deg).
    Supercardioid,
    /// Bidirectional figure-8 pressure-gradient capsule (`a = 1.0`, exact null at 90 deg).
    Figure8,
    /// Custom first-order polar coefficient `a in [0.0, 1.0]`.
    Custom(f64),
}

impl PolarPattern {
    /// Validates and returns the first-order pressure-gradient coefficient `a in [0.0, 1.0]`.
    #[inline]
    pub fn coefficient(self) -> Result<f64, &'static str> {
        let a = match self {
            Self::Omni => 0.0,
            Self::Cardioid => 0.5,
            Self::Supercardioid => 0.63,
            Self::Figure8 => 1.0,
            Self::Custom(v) => v,
        };
        if !a.is_finite() || !(0.0..=1.0).contains(&a) {
            return Err("PolarPattern custom coefficient must be finite and within [0.0, 1.0]");
        }
        Ok(a)
    }

    /// Evaluates directional sensitivity `D(theta) = (1 - a) + a cos(theta)`.
    #[inline]
    pub fn gain(self, cos_theta: f64) -> f64 {
        let a = self.coefficient().expect("validated PolarPattern");
        (1.0 - a) + a * cos_theta
    }
}

/// 3D microphone capsule placement, pointing axis, and polar directivity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicCapsuleSpec {
    /// Capsule Cartesian coordinates in meters.
    pub pos_m: [f64; 3],
    /// Unit pointing vector (normalized on construction inside arrays).
    pub aim_unit: [f64; 3],
    /// First-order polar directivity pattern.
    pub pattern: PolarPattern,
}

impl MicCapsuleSpec {
    /// Validates position, normalizes `aim_unit`, and validates `pattern`.
    pub fn validated(self) -> Result<(Self, f64), &'static str> {
        validate_vec3(self.pos_m, "MicCapsuleSpec pos_m")?;
        let aim_unit = normalize_vec3(self.aim_unit, "MicCapsuleSpec aim_unit")?;
        let pattern_a = self.pattern.coefficient()?;
        Ok((
            Self {
                pos_m: self.pos_m,
                aim_unit,
                pattern: self.pattern,
            },
            pattern_a,
        ))
    }
}

/// Radiating surface quadrature patch for the Rayleigh–Sommerfeld integral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Element3D {
    /// Patch center coordinates in meters.
    pub pos_m: [f64; 3],
    /// Outward surface normal unit vector (front hemisphere `cos_phi >= 0`).
    pub normal_unit: [f64; 3],
    /// Surface patch area `Delta S_e` in `m^2` (`> 0`).
    pub area_m2: f64,
}

impl Element3D {
    /// Validates position, area, and normalizes `normal_unit`.
    pub fn validated(self) -> Result<Self, &'static str> {
        validate_vec3(self.pos_m, "Element3D pos_m")?;
        let normal_unit = normalize_vec3(self.normal_unit, "Element3D normal_unit")?;
        if !self.area_m2.is_finite() || self.area_m2 <= 0.0 {
            return Err("Element3D area_m2 must be finite and positive");
        }
        Ok(Self {
            pos_m: self.pos_m,
            normal_unit,
            area_m2: self.area_m2,
        })
    }
}

/// Retarded acoustic monopole aperture port (Helmholtz soundhole, f-hole, or bell mouth).
///
/// Radiates true acoustic pressure `p_h(x_m, t) = rho_0 / (4 pi R_hm) * D_m(r_hat_hm) * dU_h/dt(t - R_hm/c_0)`
/// where `U_h` is volume velocity (`m^3 / s`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AperturePort3D {
    /// Aperture acoustic center coordinates in meters.
    pub pos_m: [f64; 3],
    /// Physical aperture cross-sectional area in `m^2` (`> 0`).
    pub area_m2: f64,
}

impl AperturePort3D {
    /// Validates aperture coordinates and positive physical area.
    pub fn validated(self) -> Result<Self, &'static str> {
        validate_vec3(self.pos_m, "AperturePort3D pos_m")?;
        if !self.area_m2.is_finite() || self.area_m2 <= 0.0 {
            return Err("AperturePort3D area_m2 must be finite and positive");
        }
        Ok(self)
    }
}

/// Standard studio and orchestral stereo/multi-out microphone array geometries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MicArrayPreset {
    /// ORTF stereo pair: 17 cm capsule spacing, ±55° outward cardioids.
    StereoORTF {
        /// Distance from origin along `+z` in meters (`> 0.05`).
        distance_m: f64,
    },
    /// Spaced AB stereo pair: 45 cm spaced forward-facing omnis.
    StereoAB {
        /// Distance from origin along `+z` in meters (`> 0.05`).
        distance_m: f64,
    },
    /// Coincident XY stereo pair: ±45° cardioids at a shared capsule position.
    StereoXY {
        /// Distance from origin along `+z` in meters (`> 0.05`).
        distance_m: f64,
    },
    /// Three-capsule Decca Tree (L/C/R omnis): 2.0 m L-R width, C placed 1.5 m forward.
    DeccaTree {
        /// Center capsule distance from origin along `+z` in meters (`> 0.05`).
        distance_m: f64,
    },
    /// Five-capsule multi-out studio rig: Close L/R, Body, and Room L/R.
    StudioMultiMic {
        /// Close stereo pair distance from origin along `+z` in meters (`> 0.05`).
        close_distance_m: f64,
        /// Room stereo pair distance from origin along `+z` in meters (`> close_distance_m`).
        room_distance_m: f64,
    },
}

impl MicArrayPreset {
    /// Materializes validated [`MicCapsuleSpec`] capsules for this array preset.
    pub fn capsules(self) -> Result<Vec<MicCapsuleSpec>, &'static str> {
        let check_dist = |d: f64, label: &'static str| -> Result<f64, &'static str> {
            if !d.is_finite() || d <= 0.05 || d > 100.0 {
                return Err(label);
            }
            Ok(d)
        };
        match self {
            Self::StereoORTF { distance_m } => {
                let d = check_dist(distance_m, "StereoORTF distance_m must be in (0.05, 100.0]")?;
                let (s, c) = 55.0_f64.to_radians().sin_cos();
                Ok(vec![
                    MicCapsuleSpec {
                        pos_m: [-0.085, 0.0, d],
                        aim_unit: [-s, 0.0, -c],
                        pattern: PolarPattern::Cardioid,
                    },
                    MicCapsuleSpec {
                        pos_m: [0.085, 0.0, d],
                        aim_unit: [s, 0.0, -c],
                        pattern: PolarPattern::Cardioid,
                    },
                ])
            }
            Self::StereoAB { distance_m } => {
                let d = check_dist(distance_m, "StereoAB distance_m must be in (0.05, 100.0]")?;
                Ok(vec![
                    MicCapsuleSpec {
                        pos_m: [-0.225, 0.0, d],
                        aim_unit: [0.0, 0.0, -1.0],
                        pattern: PolarPattern::Omni,
                    },
                    MicCapsuleSpec {
                        pos_m: [0.225, 0.0, d],
                        aim_unit: [0.0, 0.0, -1.0],
                        pattern: PolarPattern::Omni,
                    },
                ])
            }
            Self::StereoXY { distance_m } => {
                let d = check_dist(distance_m, "StereoXY distance_m must be in (0.05, 100.0]")?;
                let s = FRAC_PI_4.sin();
                Ok(vec![
                    MicCapsuleSpec {
                        pos_m: [0.0, 0.0, d],
                        aim_unit: [-s, 0.0, -s],
                        pattern: PolarPattern::Cardioid,
                    },
                    MicCapsuleSpec {
                        pos_m: [0.0, 0.0, d],
                        aim_unit: [s, 0.0, -s],
                        pattern: PolarPattern::Cardioid,
                    },
                ])
            }
            Self::DeccaTree { distance_m } => {
                let d = check_dist(distance_m, "DeccaTree distance_m must be in (0.05, 100.0]")?;
                Ok(vec![
                    MicCapsuleSpec {
                        pos_m: [-1.0, 0.0, d + 1.5],
                        aim_unit: [0.0, 0.0, -1.0],
                        pattern: PolarPattern::Omni,
                    },
                    MicCapsuleSpec {
                        pos_m: [0.0, 0.0, d],
                        aim_unit: [0.0, 0.0, -1.0],
                        pattern: PolarPattern::Omni,
                    },
                    MicCapsuleSpec {
                        pos_m: [1.0, 0.0, d + 1.5],
                        aim_unit: [0.0, 0.0, -1.0],
                        pattern: PolarPattern::Omni,
                    },
                ])
            }
            Self::StudioMultiMic {
                close_distance_m,
                room_distance_m,
            } => {
                let dc = check_dist(
                    close_distance_m,
                    "StudioMultiMic close_distance_m must be in (0.05, 100.0]",
                )?;
                let dr = check_dist(
                    room_distance_m,
                    "StudioMultiMic room_distance_m must be in (0.05, 100.0]",
                )?;
                if dr <= dc {
                    return Err("StudioMultiMic room_distance_m must exceed close_distance_m");
                }
                let aim_close_l = normalize_vec3([0.12, -0.05, -dc], "close_l aim")?;
                let aim_close_r = normalize_vec3([-0.12, -0.05, -dc], "close_r aim")?;
                let aim_body = normalize_vec3([0.0, 0.05, -dc * 1.4], "body aim")?;
                let aim_room_l = normalize_vec3([0.225, -0.15, -dr], "room_l aim")?;
                let aim_room_r = normalize_vec3([-0.225, -0.15, -dr], "room_r aim")?;
                Ok(vec![
                    MicCapsuleSpec {
                        pos_m: [-0.12, 0.05, dc],
                        aim_unit: aim_close_l,
                        pattern: PolarPattern::Cardioid,
                    },
                    MicCapsuleSpec {
                        pos_m: [0.12, 0.05, dc],
                        aim_unit: aim_close_r,
                        pattern: PolarPattern::Cardioid,
                    },
                    MicCapsuleSpec {
                        pos_m: [0.0, -0.05, dc * 1.4],
                        aim_unit: aim_body,
                        pattern: PolarPattern::Supercardioid,
                    },
                    MicCapsuleSpec {
                        pos_m: [-0.225, 0.15, dr],
                        aim_unit: aim_room_l,
                        pattern: PolarPattern::Omni,
                    },
                    MicCapsuleSpec {
                        pos_m: [0.225, 0.15, dr],
                        aim_unit: aim_room_r,
                        pattern: PolarPattern::Omni,
                    },
                ])
            }
        }
    }
}

/// Precomputed 4-point cubic Lagrange retarded tap for one `(source, mic)` link.
#[derive(Clone, Copy, Debug)]
struct RetardedTap {
    delay_idx: usize,
    delay_samples: f64,
    weights: [f64; 4],
}

/// Zero-alloc discrete 3D retarded Rayleigh–Sommerfeld multi-microphone radiation array.
#[derive(Clone, Debug)]
pub struct RayleighMicArray {
    elements: Box<[Element3D]>,
    apertures: Box<[AperturePort3D]>,
    mics: Box<[MicCapsuleSpec]>,
    medium: AirMedium,
    sample_rate_hz: f64,
    max_sample_rate_hz: f64,
    // Flat `[elem * n_mics + mic]` and `[aperture * n_mics + mic]` retarded taps.
    elem_taps: Box<[RetardedTap]>,
    aperture_taps: Box<[RetardedTap]>,
    prev_elem_vel: Box<[f64]>,
    prev_aperture_flow: Box<[f64]>,
    // Per-mic circular scatter-add ring buffer (power-of-two stride).
    rings: Box<[f64]>,
    ring_stride: usize,
    ring_mask: usize,
    cursor: usize,
}

impl RayleighMicArray {
    /// Constructs a retarded Rayleigh–Sommerfeld array sized for `sample_rate_hz`.
    pub fn new(
        elements: &[Element3D],
        apertures: &[AperturePort3D],
        mics: &[MicCapsuleSpec],
        medium: AirMedium,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        Self::new_with_max_sample_rate(
            elements,
            apertures,
            mics,
            medium,
            sample_rate_hz,
            sample_rate_hz,
        )
    }

    /// Constructs an array pre-allocated for up to `max_sample_rate_hz` so later
    /// [`Self::prepare`] calls remain strictly allocation-free.
    pub fn new_with_max_sample_rate(
        elements: &[Element3D],
        apertures: &[AperturePort3D],
        mics: &[MicCapsuleSpec],
        medium: AirMedium,
        sample_rate_hz: f64,
        max_sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        validate_air_and_sr(medium, sample_rate_hz, max_sample_rate_hz)?;
        if mics.is_empty() {
            return Err("RayleighMicArray requires at least one microphone capsule");
        }
        if elements.is_empty() && apertures.is_empty() {
            return Err("RayleighMicArray requires at least one surface element or aperture port");
        }

        let val_elems: Vec<Element3D> = elements
            .iter()
            .copied()
            .map(Element3D::validated)
            .collect::<Result<_, _>>()?;
        let val_aps: Vec<AperturePort3D> = apertures
            .iter()
            .copied()
            .map(AperturePort3D::validated)
            .collect::<Result<_, _>>()?;
        let val_mics: Vec<MicCapsuleSpec> = mics
            .iter()
            .copied()
            .map(|m| m.validated().map(|(spec, _)| spec))
            .collect::<Result<_, _>>()?;

        let max_dist = compute_max_distance(&val_elems, &val_aps, &val_mics)?;
        let max_delay_samples = max_dist / medium.c_air * max_sample_rate_hz;
        let ring_stride = required_ring_pow2(max_delay_samples)?;
        let n_mics = val_mics.len();

        let mut arr = Self {
            elem_taps: vec![
                RetardedTap {
                    delay_idx: 1,
                    delay_samples: 1.0,
                    weights: [0.0; 4],
                };
                val_elems.len() * n_mics
            ]
            .into_boxed_slice(),
            aperture_taps: vec![
                RetardedTap {
                    delay_idx: 1,
                    delay_samples: 1.0,
                    weights: [0.0; 4],
                };
                val_aps.len() * n_mics
            ]
            .into_boxed_slice(),
            prev_elem_vel: vec![0.0_f64; val_elems.len()].into_boxed_slice(),
            prev_aperture_flow: vec![0.0_f64; val_aps.len()].into_boxed_slice(),
            rings: vec![0.0_f64; n_mics * ring_stride].into_boxed_slice(),
            elements: val_elems.into_boxed_slice(),
            apertures: val_aps.into_boxed_slice(),
            mics: val_mics.into_boxed_slice(),
            medium,
            sample_rate_hz,
            max_sample_rate_hz,
            ring_stride,
            ring_mask: ring_stride - 1,
            cursor: 0,
        };
        arr.prepare(sample_rate_hz)?;
        Ok(arr)
    }

    /// Recomputes fractional delays and attenuation weights for `sample_rate_hz` with zero heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || sample_rate_hz > self.max_sample_rate_hz
        {
            return Err("RayleighMicArray sample_rate_hz outside pre-allocated bounds");
        }
        let n_mics = self.mics.len();
        let rho = self.medium.rho_air;
        let c = self.medium.c_air;

        for (e, elem) in self.elements.iter().enumerate() {
            for (m, mic) in self.mics.iter().enumerate() {
                let (dist, u_mic) = distance_and_unit_vec(elem.pos_m, mic.pos_m)?;
                let delay_samples = dist / c * sample_rate_hz;
                let (idx, frac, lw) = cubic_lagrange_tap(delay_samples, self.ring_stride)?;
                let _ = frac;
                let cos_phi = dot3(elem.normal_unit, u_mic).max(0.0);
                let cos_theta = dot3(mic.aim_unit, negate3(u_mic));
                let directivity = mic.pattern.gain(cos_theta);
                let gain = (rho * elem.area_m2 / (2.0 * PI * dist)) * directivity * cos_phi;
                self.elem_taps[e * n_mics + m] = RetardedTap {
                    delay_idx: idx,
                    delay_samples,
                    weights: [gain * lw[0], gain * lw[1], gain * lw[2], gain * lw[3]],
                };
            }
        }
        for (a, ap) in self.apertures.iter().enumerate() {
            for (m, mic) in self.mics.iter().enumerate() {
                let (dist, u_mic) = distance_and_unit_vec(ap.pos_m, mic.pos_m)?;
                let delay_samples = dist / c * sample_rate_hz;
                let (idx, _frac, lw) = cubic_lagrange_tap(delay_samples, self.ring_stride)?;
                let cos_theta = dot3(mic.aim_unit, negate3(u_mic));
                let directivity = mic.pattern.gain(cos_theta);
                // Exact monopole acoustic pressure: rho_0 / (4 pi R) * D(theta) * dU/dt.
                let gain = (rho / (4.0 * PI * dist)) * directivity;
                self.aperture_taps[a * n_mics + m] = RetardedTap {
                    delay_idx: idx,
                    delay_samples,
                    weights: [gain * lw[0], gain * lw[1], gain * lw[2], gain * lw[3]],
                };
            }
        }
        self.sample_rate_hz = sample_rate_hz;
        self.reset();
        Ok(())
    }

    /// Clears all delay ring buffers and differentiator history without allocating.
    pub fn reset(&mut self) {
        self.rings.fill(0.0);
        self.prev_elem_vel.fill(0.0);
        self.prev_aperture_flow.fill(0.0);
        self.cursor = 0;
    }

    /// Number of microphone capsules.
    #[inline]
    pub fn mic_count(&self) -> usize {
        self.mics.len()
    }

    /// Number of radiating surface elements.
    #[inline]
    pub fn element_count(&self) -> usize {
        self.elements.len()
    }

    /// Number of monopole aperture ports.
    #[inline]
    pub fn aperture_count(&self) -> usize {
        self.apertures.len()
    }

    /// Exact propagation delay in samples from element `elem_idx` to microphone `mic_idx`.
    #[inline]
    pub fn element_delay_samples(&self, elem_idx: usize, mic_idx: usize) -> f64 {
        self.elem_taps[elem_idx * self.mics.len() + mic_idx].delay_samples
    }

    /// Exact propagation delay in samples from aperture `ap_idx` to microphone `mic_idx`.
    #[inline]
    pub fn aperture_delay_samples(&self, ap_idx: usize, mic_idx: usize) -> f64 {
        self.aperture_taps[ap_idx * self.mics.len() + mic_idx].delay_samples
    }

    /// Steps one sample using normal surface velocities (`m/s`) and aperture volume velocities (`m^3/s`).
    ///
    /// Computes backward-difference acceleration `(x[n] - x[n-1]) * sr` and scatters into
    /// each capsule's 4-point cubic Lagrange delay ring. Strictly zero heap allocation.
    pub fn step_mics(
        &mut self,
        element_velocities: &[f64],
        aperture_flows: &[f64],
        out_pa: &mut [f64],
    ) {
        let n_mics = self.mics.len();
        let n_out = out_pa.len().min(n_mics);
        let sr = self.sample_rate_hz;
        let stride = self.ring_stride;
        let mask = self.ring_mask;
        let cur = self.cursor;

        let n_e = element_velocities.len().min(self.elements.len());
        for e in 0..n_e {
            let v = element_velocities[e];
            let accel = (v - self.prev_elem_vel[e]) * sr;
            self.prev_elem_vel[e] = v;
            if accel == 0.0 {
                continue;
            }
            let row = &self.elem_taps[e * n_mics..(e + 1) * n_mics];
            for (m, tap) in row.iter().enumerate() {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    tap,
                    accel,
                );
            }
        }

        let n_a = aperture_flows.len().min(self.apertures.len());
        for a in 0..n_a {
            let u = aperture_flows[a];
            let u_dot = (u - self.prev_aperture_flow[a]) * sr;
            self.prev_aperture_flow[a] = u;
            if u_dot == 0.0 {
                continue;
            }
            let row = &self.aperture_taps[a * n_mics..(a + 1) * n_mics];
            for (m, tap) in row.iter().enumerate() {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    tap,
                    u_dot,
                );
            }
        }

        for (m, slot) in out_pa.iter_mut().take(n_out).enumerate() {
            let idx = m * stride + cur;
            *slot = self.rings[idx];
            self.rings[idx] = 0.0;
        }
        for m in n_out..n_mics {
            self.rings[m * stride + cur] = 0.0;
        }
        self.cursor = (cur + 1) & mask;
    }

    /// Steps one sample using exact analytical surface accelerations (`m/s^2`) and aperture
    /// volume accelerations (`m^3/s^2`), bypassing finite-difference lag. Zero heap allocation.
    pub fn step_mics_with_accel(
        &mut self,
        element_accels: &[f64],
        aperture_flow_accels: &[f64],
        out_pa: &mut [f64],
    ) {
        let n_mics = self.mics.len();
        let n_out = out_pa.len().min(n_mics);
        let stride = self.ring_stride;
        let mask = self.ring_mask;
        let cur = self.cursor;

        let n_e = element_accels.len().min(self.elements.len());
        for (e, &accel) in element_accels.iter().enumerate().take(n_e) {
            if accel == 0.0 {
                continue;
            }
            let row = &self.elem_taps[e * n_mics..(e + 1) * n_mics];
            for (m, tap) in row.iter().enumerate() {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    tap,
                    accel,
                );
            }
        }

        let n_a = aperture_flow_accels.len().min(self.apertures.len());
        for (a, &u_dot) in aperture_flow_accels.iter().enumerate().take(n_a) {
            if u_dot == 0.0 {
                continue;
            }
            let row = &self.aperture_taps[a * n_mics..(a + 1) * n_mics];
            for (m, tap) in row.iter().enumerate() {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    tap,
                    u_dot,
                );
            }
        }

        for (m, slot) in out_pa.iter_mut().take(n_out).enumerate() {
            let idx = m * stride + cur;
            *slot = self.rings[idx];
            self.rings[idx] = 0.0;
        }
        for m in n_out..n_mics {
            self.rings[m * stride + cur] = 0.0;
        }
        self.cursor = (cur + 1) & mask;
    }

    /// Convenience stereo wrapper reading capsules `0` and `1` (returns zero if fewer than 2 mics).
    #[inline]
    pub fn step_stereo(
        &mut self,
        element_velocities: &[f64],
        aperture_flows: &[f64],
    ) -> (f64, f64) {
        let mut lr = [0.0_f64; 2];
        self.step_mics(element_velocities, aperture_flows, &mut lr);
        (lr[0], lr[1])
    }

    /// Convenience stereo wrapper for exact analytical accelerations. Zero heap allocation.
    #[inline]
    pub fn step_stereo_with_accel(
        &mut self,
        element_accels: &[f64],
        aperture_flow_accels: &[f64],
    ) -> (f64, f64) {
        let mut lr = [0.0_f64; 2];
        self.step_mics_with_accel(element_accels, aperture_flow_accels, &mut lr);
        (lr[0], lr[1])
    }
}

/// Modal-basis complex retarded Rayleigh–Sommerfeld radiation array with per-mic bulk delay
/// and retarded monopole aperture ports.
///
/// Decomposes each mode's retarded surface sum
/// `G_{k,m} = (rho_0 / 2 pi) sum_e (Phi_k(y_e) dS_e / R_{em}) D_m(r_hat_{em}) cos(phi_{em}) exp(-j omega_k (R_{em} - R_{bulk,m}) / c_0)`
/// into exact real quadrature weights `(w_vel, w_disp)` fed through an `O(1)` per-mic
/// 4-point cubic Lagrange bulk delay ring at `tau_{bulk,m} = R_{bulk,m} / c_0`, preserving
/// transient ITD/ILD localization and eliminating velocity-as-pressure shelving artifacts.
#[derive(Clone, Debug)]
pub struct ModalRayleighArray {
    n_modes: usize,
    stride: usize,
    mics: Box<[MicCapsuleSpec]>,
    apertures: Box<[AperturePort3D]>,
    medium: AirMedium,
    sample_rate_hz: f64,
    max_sample_rate_hz: f64,
    // Row-major `[mic * stride + mode]` SIMD-padded weights.
    w_vel: Box<[f64]>,
    w_disp: Box<[f64]>,
    // Exact velocity-differentiated weights (`w_accel * dv/dt + w_quad * v`) for forced bodies.
    w_accel: Box<[f64]>,
    w_quad: Box<[f64]>,
    prev_vel: Box<[f64]>,
    dv_scratch: Box<[f64]>,
    // Per-mic bulk delay taps anchored at the area-weighted surface centroid.
    centroid_m: [f64; 3],
    bulk_taps: Box<[RetardedTap]>,
    // Flat `[aperture * n_mics + mic]` monopole retarded taps.
    aperture_taps: Box<[RetardedTap]>,
    prev_aperture_flow: Box<[f64]>,
    rings: Box<[f64]>,
    ring_stride: usize,
    ring_mask: usize,
    cursor: usize,
    simd_level: Level,
}

impl ModalRayleighArray {
    /// Builds a modal-basis retarded Rayleigh array for physical modal coordinates `(x_k, v_k)`.
    ///
    /// - `omega_rad_s`: length `K`, modal angular frequencies (`> 0`).
    /// - `sigma_s_inv`: length `K`, modal decay rates (`>= 0`, included in the exact damped
    ///   acceleration identity `a_k = -omega_k^2 x_k - 2 sigma_k v_k`).
    /// - `phi_mode_elem`: row-major `[K * N]` mode shapes at each element center.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        omega_rad_s: &[f64],
        sigma_s_inv: &[f64],
        elements: &[Element3D],
        phi_mode_elem: &[f64],
        apertures: &[AperturePort3D],
        mics: &[MicCapsuleSpec],
        medium: AirMedium,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        Self::build_inner(
            omega_rad_s,
            sigma_s_inv,
            None,
            false,
            elements,
            phi_mode_elem,
            apertures,
            mics,
            medium,
            sample_rate_hz,
            sample_rate_hz,
        )
    }

    /// Builds a modal-basis retarded Rayleigh array directly matched to a [`ModalBank`]'s
    /// coordinate convention (`PrewarpedCayley`/`RationalCayley` unit-energy `(q, p)` or
    /// `ExactZoh` physical `(x, v)`), baking `inv_mass` and `omega_k` scaling into `(w_vel, w_disp)`.
    ///
    /// `phi_mode_elem` must contain either `bank.active_modes * elements.len()` or
    /// `bank.padded_len * elements.len()` entries (strictly rejecting other lengths).
    #[allow(clippy::too_many_arguments)]
    pub fn from_modal_bank(
        bank: &ModalBank,
        elements: &[Element3D],
        phi_mode_elem: &[f64],
        apertures: &[AperturePort3D],
        mics: &[MicCapsuleSpec],
        medium: AirMedium,
        sample_rate_hz: f64,
        max_sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let n_elems = elements.len();
        let n_modes = if n_elems == 0 {
            if !phi_mode_elem.is_empty() {
                return Err("ModalRayleighArray phi_mode_elem must be empty when elements is empty");
            }
            bank.active_modes.max(1)
        } else if phi_mode_elem.len() == bank.active_modes * n_elems {
            bank.active_modes
        } else if phi_mode_elem.len() == bank.padded_len * n_elems {
            bank.padded_len
        } else {
            return Err("ModalRayleighArray phi_mode_elem must have length active_modes * n_elements or padded_len * n_elements");
        };
        let omega: Vec<f64> = bank.freq_hz[..n_modes]
            .iter()
            .map(|&f| f * std::f64::consts::TAU)
            .collect();
        let unit_energy = bank.discretization != ModalDiscretization::ExactZoh;
        let inv_mass = &bank.inv_mass[..n_modes];
        Self::build_inner(
            &omega,
            &bank.sigma_s_inv[..n_modes],
            Some(inv_mass),
            unit_energy,
            elements,
            phi_mode_elem,
            apertures,
            mics,
            medium,
            sample_rate_hz,
            max_sample_rate_hz,
        )
    }

    /// Builds a modal-basis retarded Rayleigh array directly from pre-integrated complex
    /// retarded surface transfers `(g_re_mic_mode, g_im_mic_mode)` (row-major `[mic * n_modes + k]`,
    /// e.g. from adaptive Gauss-Legendre circular membrane quadrature) paired with `bank`'s
    /// coordinate convention, avoiding coarse-grid spatial aliasing on high-order modes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_modal_transfer(
        bank: &ModalBank,
        centroid_m: [f64; 3],
        g_re_mic_mode: &[f64],
        g_im_mic_mode: &[f64],
        apertures: &[AperturePort3D],
        mics: &[MicCapsuleSpec],
        medium: AirMedium,
        sample_rate_hz: f64,
        max_sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        validate_air_and_sr(medium, sample_rate_hz, max_sample_rate_hz)?;
        validate_vec3(centroid_m, "ModalRayleighArray centroid_m")?;
        let n_mics = mics.len();
        if n_mics == 0 {
            return Err("ModalRayleighArray requires at least one microphone capsule");
        }
        let n_modes = if g_re_mic_mode.len() == n_mics * bank.active_modes {
            bank.active_modes
        } else if g_re_mic_mode.len() == n_mics * bank.padded_len {
            bank.padded_len
        } else {
            return Err("ModalRayleighArray transfer length must equal n_mics * active_modes or n_mics * padded_len");
        };
        if g_im_mic_mode.len() != g_re_mic_mode.len() {
            return Err("ModalRayleighArray g_re and g_im lengths must match");
        }
        if g_re_mic_mode.iter().any(|v| !v.is_finite())
            || g_im_mic_mode.iter().any(|v| !v.is_finite())
        {
            return Err("ModalRayleighArray modal transfer contains non-finite value");
        }
        let val_aps: Vec<AperturePort3D> = apertures
            .iter()
            .copied()
            .map(AperturePort3D::validated)
            .collect::<Result<_, _>>()?;
        let val_mics: Vec<MicCapsuleSpec> = mics
            .iter()
            .copied()
            .map(|m| m.validated().map(|(spec, _)| spec))
            .collect::<Result<_, _>>()?;

        let mut max_dist = 0.0_f64;
        for mic in &val_mics {
            let (d_bulk, _) = distance_and_unit_vec(centroid_m, mic.pos_m)?;
            max_dist = max_dist.max(d_bulk);
            for ap in &val_aps {
                let (d_ap, _) = distance_and_unit_vec(ap.pos_m, mic.pos_m)?;
                max_dist = max_dist.max(d_ap);
            }
        }
        let ring_stride = required_ring_pow2(max_dist / medium.c_air * max_sample_rate_hz)?;
        let stride = pad_to_simd(n_modes);
        let mut w_vel = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let mut w_disp = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let mut w_accel = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let mut w_quad = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let unit_energy = bank.discretization != ModalDiscretization::ExactZoh;
        let nyq_limit = 0.44 * sample_rate_hz;

        for m in 0..n_mics {
            let row_base = m * stride;
            let in_base = m * n_modes;
            for k in 0..n_modes {
                let freq_hz = bank.freq_hz[k];
                let w = freq_hz * std::f64::consts::TAU;
                if w <= 0.0 || freq_hz >= nyq_limit {
                    continue;
                }
                let g_re = g_re_mic_mode[in_base + k];
                let g_im = g_im_mic_mode[in_base + k];
                let sig = bank.sigma_s_inv[k];
                let mass_scale = bank.inv_mass[k].sqrt();
                w_accel[row_base + k] = g_re * mass_scale;
                w_quad[row_base + k] = (-w * g_im) * mass_scale;
                if unit_energy {
                    w_vel[row_base + k] = (-w * g_im - 2.0 * sig * g_re) * mass_scale;
                    w_disp[row_base + k] = (-w * g_re) * mass_scale;
                } else {
                    w_vel[row_base + k] = (-w * g_im - 2.0 * sig * g_re) * mass_scale;
                    w_disp[row_base + k] = (-w * w * g_re) * mass_scale;
                }
            }
        }

        let mut arr = Self {
            n_modes,
            stride,
            mics: val_mics.into_boxed_slice(),
            apertures: val_aps.into_boxed_slice(),
            medium,
            sample_rate_hz,
            max_sample_rate_hz,
            w_vel,
            w_disp,
            w_accel,
            w_quad,
            prev_vel: vec![0.0_f64; stride].into_boxed_slice(),
            dv_scratch: vec![0.0_f64; stride].into_boxed_slice(),
            centroid_m,
            bulk_taps: vec![
                RetardedTap {
                    delay_idx: 1,
                    delay_samples: 1.0,
                    weights: [0.0; 4],
                };
                n_mics
            ]
            .into_boxed_slice(),
            aperture_taps: vec![
                RetardedTap {
                    delay_idx: 1,
                    delay_samples: 1.0,
                    weights: [0.0; 4],
                };
                n_mics * apertures.len()
            ]
            .into_boxed_slice(),
            prev_aperture_flow: vec![0.0_f64; apertures.len()].into_boxed_slice(),
            rings: vec![0.0_f64; n_mics * ring_stride].into_boxed_slice(),
            ring_stride,
            ring_mask: ring_stride - 1,
            cursor: 0,
            simd_level: Level::new(),
        };
        arr.prepare(sample_rate_hz)?;
        Ok(arr)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        omega_rad_s: &[f64],
        sigma_s_inv: &[f64],
        inv_mass: Option<&[f64]>,
        unit_energy_coords: bool,
        elements: &[Element3D],
        phi_mode_elem: &[f64],
        apertures: &[AperturePort3D],
        mics: &[MicCapsuleSpec],
        medium: AirMedium,
        sample_rate_hz: f64,
        max_sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        validate_air_and_sr(medium, sample_rate_hz, max_sample_rate_hz)?;
        let n_modes = omega_rad_s.len();
        let n_elems = elements.len();
        if n_modes == 0 || sigma_s_inv.len() != n_modes {
            return Err("ModalRayleighArray omega_rad_s and sigma_s_inv must be non-empty and equal length");
        }
        if mics.is_empty() {
            return Err("ModalRayleighArray requires at least one microphone capsule");
        }
        if n_elems == 0 && apertures.is_empty() {
            return Err("ModalRayleighArray requires at least one surface element or aperture");
        }
        if phi_mode_elem.len() != n_modes * n_elems {
            return Err("ModalRayleighArray phi_mode_elem must have length n_modes * n_elements");
        }
        for (&w, &sig) in omega_rad_s.iter().zip(sigma_s_inv) {
            if !w.is_finite() || w < 0.0 || !sig.is_finite() || sig < 0.0 {
                return Err("ModalRayleighArray modal frequencies and sigmas must be finite and >= 0");
            }
        }
        if let Some(im) = inv_mass {
            if im.len() != n_modes || im.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err("ModalRayleighArray inv_mass must match modes with finite positive values");
            }
        }
        if phi_mode_elem.iter().any(|&v| !v.is_finite()) {
            return Err("ModalRayleighArray phi_mode_elem contains non-finite value");
        }

        let val_elems: Vec<Element3D> = elements
            .iter()
            .copied()
            .map(Element3D::validated)
            .collect::<Result<_, _>>()?;
        let val_aps: Vec<AperturePort3D> = apertures
            .iter()
            .copied()
            .map(AperturePort3D::validated)
            .collect::<Result<_, _>>()?;
        let val_mics: Vec<MicCapsuleSpec> = mics
            .iter()
            .copied()
            .map(|m| m.validated().map(|(spec, _)| spec))
            .collect::<Result<_, _>>()?;

        let centroid_m = if val_elems.is_empty() {
            let n = val_aps.len() as f64;
            let mut c = [0.0; 3];
            for ap in &val_aps {
                c[0] += ap.pos_m[0] / n;
                c[1] += ap.pos_m[1] / n;
                c[2] += ap.pos_m[2] / n;
            }
            c
        } else {
            let mut area_sum = 0.0_f64;
            let mut c = [0.0; 3];
            for e in &val_elems {
                c[0] += e.area_m2 * e.pos_m[0];
                c[1] += e.area_m2 * e.pos_m[1];
                c[2] += e.area_m2 * e.pos_m[2];
                area_sum += e.area_m2;
            }
            [c[0] / area_sum, c[1] / area_sum, c[2] / area_sum]
        };

        // Ring buffer must accommodate bulk delays AND aperture delays at max_sample_rate_hz.
        let mut max_dist = 0.0_f64;
        for mic in &val_mics {
            let (d_bulk, _) = distance_and_unit_vec(centroid_m, mic.pos_m)?;
            max_dist = max_dist.max(d_bulk);
            for ap in &val_aps {
                let (d_ap, _) = distance_and_unit_vec(ap.pos_m, mic.pos_m)?;
                max_dist = max_dist.max(d_ap);
            }
        }
        let ring_stride = required_ring_pow2(max_dist / medium.c_air * max_sample_rate_hz)?;

        let n_mics = val_mics.len();
        let stride = pad_to_simd(n_modes);
        let mut w_vel = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let mut w_disp = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let mut w_accel = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let mut w_quad = vec![0.0_f64; n_mics * stride].into_boxed_slice();
        let rho = medium.rho_air;
        let c = medium.c_air;
        let nyq_limit = 0.44 * sample_rate_hz;

        for (m, mic) in val_mics.iter().enumerate() {
            let (r_bulk, _) = distance_and_unit_vec(centroid_m, mic.pos_m)?;
            // Precompute per-element geometry & directivity for this mic.
            let mut elem_geom = Vec::with_capacity(val_elems.len());
            for elem in &val_elems {
                let (r_em, u_mic) = distance_and_unit_vec(elem.pos_m, mic.pos_m)?;
                let cos_phi = dot3(elem.normal_unit, u_mic).max(0.0);
                let cos_theta = dot3(mic.aim_unit, negate3(u_mic));
                let directivity = mic.pattern.gain(cos_theta);
                let coeff = (rho * elem.area_m2 / (2.0 * PI * r_em)) * directivity * cos_phi;
                elem_geom.push((coeff, (r_em - r_bulk) / c));
            }

            let row_base = m * stride;
            for k in 0..n_modes {
                let w = omega_rad_s[k];
                let freq_hz = w / std::f64::consts::TAU;
                if w <= 0.0 || freq_hz >= nyq_limit {
                    continue;
                }
                let phi_row = &phi_mode_elem[k * n_elems..(k + 1) * n_elems];
                let mut g_re = 0.0_f64;
                let mut g_im = 0.0_f64;
                for (e, &(coeff, d_tau)) in elem_geom.iter().enumerate() {
                    let phi = phi_row[e];
                    if phi == 0.0 || coeff == 0.0 {
                        continue;
                    }
                    let (sn, cs) = (-w * d_tau).sin_cos();
                    let amp = coeff * phi;
                    g_re += amp * cs;
                    g_im += amp * sn;
                }
                let sig = sigma_s_inv[k];
                let mass_scale = inv_mass.map_or(1.0, |im| im[k].sqrt());
                w_accel[row_base + k] = g_re * mass_scale;
                w_quad[row_base + k] = (-w * g_im) * mass_scale;
                // Exact pressure decomposition for G * A_k where a_k = -w^2 x_k - 2 sig v_k:
                //   p_k = (-w G_i - 2 sig G_r) v_k + (-w^2 G_r) x_k.
                // In unit-energy (q, p) coordinates: v_k = p_k * sqrt(inv_m), x_k = q_k * sqrt(inv_m) / w.
                if unit_energy_coords {
                    w_vel[row_base + k] = (-w * g_im - 2.0 * sig * g_re) * mass_scale;
                    w_disp[row_base + k] = (-w * g_re) * mass_scale;
                } else {
                    w_vel[row_base + k] = (-w * g_im - 2.0 * sig * g_re) * mass_scale;
                    w_disp[row_base + k] = (-w * w * g_re) * mass_scale;
                }
            }
        }

        let mut arr = Self {
            n_modes,
            stride,
            mics: val_mics.into_boxed_slice(),
            apertures: val_aps.into_boxed_slice(),
            medium,
            sample_rate_hz,
            max_sample_rate_hz,
            w_vel,
            w_disp,
            w_accel,
            w_quad,
            prev_vel: vec![0.0_f64; stride].into_boxed_slice(),
            dv_scratch: vec![0.0_f64; stride].into_boxed_slice(),
            centroid_m,
            bulk_taps: vec![
                RetardedTap {
                    delay_idx: 1,
                    delay_samples: 1.0,
                    weights: [0.0; 4],
                };
                n_mics
            ]
            .into_boxed_slice(),
            aperture_taps: vec![
                RetardedTap {
                    delay_idx: 1,
                    delay_samples: 1.0,
                    weights: [0.0; 4],
                };
                n_mics * apertures.len()
            ]
            .into_boxed_slice(),
            prev_aperture_flow: vec![0.0_f64; apertures.len()].into_boxed_slice(),
            rings: vec![0.0_f64; n_mics * ring_stride].into_boxed_slice(),
            ring_stride,
            ring_mask: ring_stride - 1,
            cursor: 0,
            simd_level: Level::new(),
        };
        arr.prepare(sample_rate_hz)?;
        Ok(arr)
    }

    /// Recomputes bulk and aperture fractional delay taps for `sample_rate_hz` with zero allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
            || sample_rate_hz > self.max_sample_rate_hz
        {
            return Err("ModalRayleighArray sample_rate_hz outside pre-allocated bounds");
        }
        let n_mics = self.mics.len();
        let rho = self.medium.rho_air;
        let c = self.medium.c_air;
        for (m, mic) in self.mics.iter().enumerate() {
            let (r_bulk, _) = distance_and_unit_vec(self.centroid_m, mic.pos_m)?;
            let delay_samples = r_bulk / c * sample_rate_hz;
            let (idx, _frac, lw) = cubic_lagrange_tap(delay_samples, self.ring_stride)?;
            self.bulk_taps[m] = RetardedTap {
                delay_idx: idx,
                delay_samples,
                weights: lw,
            };
        }
        for (a, ap) in self.apertures.iter().enumerate() {
            for (m, mic) in self.mics.iter().enumerate() {
                let (dist, u_mic) = distance_and_unit_vec(ap.pos_m, mic.pos_m)?;
                let delay_samples = dist / c * sample_rate_hz;
                let (idx, _frac, lw) = cubic_lagrange_tap(delay_samples, self.ring_stride)?;
                let cos_theta = dot3(mic.aim_unit, negate3(u_mic));
                let gain = (rho / (4.0 * PI * dist)) * mic.pattern.gain(cos_theta);
                self.aperture_taps[a * n_mics + m] = RetardedTap {
                    delay_idx: idx,
                    delay_samples,
                    weights: [gain * lw[0], gain * lw[1], gain * lw[2], gain * lw[3]],
                };
            }
        }
        self.sample_rate_hz = sample_rate_hz;
        self.reset();
        Ok(())
    }

    /// Clears all bulk/aperture delay rings and differentiator state without allocating.
    pub fn reset(&mut self) {
        self.rings.fill(0.0);
        self.prev_vel.fill(0.0);
        self.dv_scratch.fill(0.0);
        self.prev_aperture_flow.fill(0.0);
        self.cursor = 0;
    }

    /// Number of microphone capsules.
    #[inline]
    pub fn mic_count(&self) -> usize {
        self.mics.len()
    }

    /// Bulk propagation delay in samples from the surface centroid to microphone `mic_idx`.
    #[inline]
    pub fn bulk_delay_samples(&self, mic_idx: usize) -> f64 {
        self.bulk_taps[mic_idx].delay_samples
    }

    /// Returns the `(w_vel, w_disp)` quadrature weight slices for microphone `mic_idx`.
    #[inline]
    pub fn mic_weights(&self, mic_idx: usize) -> (&[f64], &[f64]) {
        let s = mic_idx * self.stride;
        (
            &self.w_vel[s..s + self.n_modes],
            &self.w_disp[s..s + self.n_modes],
        )
    }

    /// Advances one sample from modal displacement/velocity slices (or `(q, p)` when built via
    /// [`Self::from_modal_bank`]) plus monopole aperture volume velocities. Zero heap allocation.
    pub fn step_mics(
        &mut self,
        disp: &[f64],
        vel: &[f64],
        aperture_flows: &[f64],
        out_pa: &mut [f64],
    ) {
        let n_mics = self.mics.len();
        let n_out = out_pa.len().min(n_mics);
        let n = self.n_modes.min(disp.len()).min(vel.len());
        let sr = self.sample_rate_hz;
        let stride = self.ring_stride;
        let mask = self.ring_mask;
        let cur = self.cursor;

        for m in 0..n_mics {
            let base = m * self.stride;
            let p_inst = simd::dot_f64(self.simd_level, &self.w_vel[base..base + n], &vel[..n])
                + simd::dot_f64(self.simd_level, &self.w_disp[base..base + n], &disp[..n]);
            if p_inst != 0.0 {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    &self.bulk_taps[m],
                    p_inst,
                );
            }
        }

        let n_a = aperture_flows.len().min(self.apertures.len());
        for (a, &u) in aperture_flows.iter().enumerate().take(n_a) {
            let u_dot = (u - self.prev_aperture_flow[a]) * sr;
            self.prev_aperture_flow[a] = u;
            if u_dot == 0.0 {
                continue;
            }
            let row = &self.aperture_taps[a * n_mics..(a + 1) * n_mics];
            for (m, tap) in row.iter().enumerate() {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    tap,
                    u_dot,
                );
            }
        }

        for (m, slot) in out_pa.iter_mut().take(n_out).enumerate() {
            let idx = m * stride + cur;
            *slot = self.rings[idx];
            self.rings[idx] = 0.0;
        }
        for m in n_out..n_mics {
            self.rings[m * stride + cur] = 0.0;
        }
        self.cursor = (cur + 1) & mask;
    }

    /// Advances one sample directly from a [`ModalBank`] built with [`Self::from_modal_bank`].
    #[inline]
    pub fn step_mics_from_bank(
        &mut self,
        bank: &ModalBank,
        aperture_flows: &[f64],
        out_pa: &mut [f64],
    ) {
        self.step_mics(&bank.q, &bank.p, aperture_flows, out_pa);
    }

    /// Convenience stereo wrapper reading capsules `0` and `1`. Zero heap allocation.
    #[inline]
    pub fn step_stereo(&mut self, disp: &[f64], vel: &[f64], aperture_flows: &[f64]) -> (f64, f64) {
        let mut lr = [0.0_f64; 2];
        self.step_mics(disp, vel, aperture_flows, &mut lr);
        (lr[0], lr[1])
    }

    /// Advances one sample directly from modal velocities `vel` (or `bank.p` when built from
    /// a [`ModalBank`]) using exact causal backward-difference modal acceleration
    /// `dv_k/dt = (v_k[n] - v_k[n-1]) * sr` paired with quadrature phase `w_quad * v_k`.
    ///
    /// Eliminates free-oscillation sub-resonance forcing distortion and steady-force DC offset
    /// on strongly forced resonators (mallet strikes, bowed bridges) with zero heap allocation.
    pub fn step_mics_from_velocity(
        &mut self,
        vel: &[f64],
        aperture_flows: &[f64],
        out_pa: &mut [f64],
    ) {
        let n_mics = self.mics.len();
        let n_out = out_pa.len().min(n_mics);
        let n = self.n_modes.min(vel.len());
        let sr = self.sample_rate_hz;
        let stride = self.ring_stride;
        let mask = self.ring_mask;
        let cur = self.cursor;

        for k in 0..n {
            let v = vel[k];
            self.dv_scratch[k] = (v - self.prev_vel[k]) * sr;
            self.prev_vel[k] = v;
        }
        for m in 0..n_mics {
            let base = m * self.stride;
            let p_inst =
                simd::dot_f64(self.simd_level, &self.w_accel[base..base + n], &self.dv_scratch[..n])
                    + simd::dot_f64(self.simd_level, &self.w_quad[base..base + n], &vel[..n]);
            if p_inst != 0.0 {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    &self.bulk_taps[m],
                    p_inst,
                );
            }
        }

        let n_a = aperture_flows.len().min(self.apertures.len());
        for (a, &u) in aperture_flows.iter().enumerate().take(n_a) {
            let u_dot = (u - self.prev_aperture_flow[a]) * sr;
            self.prev_aperture_flow[a] = u;
            if u_dot == 0.0 {
                continue;
            }
            let row = &self.aperture_taps[a * n_mics..(a + 1) * n_mics];
            for (m, tap) in row.iter().enumerate() {
                scatter_tap(
                    &mut self.rings[m * stride..(m + 1) * stride],
                    mask,
                    cur,
                    tap,
                    u_dot,
                );
            }
        }

        for (m, slot) in out_pa.iter_mut().take(n_out).enumerate() {
            let idx = m * stride + cur;
            *slot = self.rings[idx];
            self.rings[idx] = 0.0;
        }
        for m in n_out..n_mics {
            self.rings[m * stride + cur] = 0.0;
        }
        self.cursor = (cur + 1) & mask;
    }

    /// Convenience stereo wrapper for [`Self::step_mics_from_velocity`]. Zero heap allocation.
    #[inline]
    pub fn step_stereo_from_velocity(
        &mut self,
        vel: &[f64],
        aperture_flows: &[f64],
    ) -> (f64, f64) {
        let mut lr = [0.0_f64; 2];
        self.step_mics_from_velocity(vel, aperture_flows, &mut lr);
        (lr[0], lr[1])
    }
}

#[inline]
fn scatter_tap(ring: &mut [f64], mask: usize, cur: usize, tap: &RetardedTap, val: f64) {
    let base = cur + tap.delay_idx - 1;
    ring[base & mask] += val * tap.weights[0];
    ring[(base + 1) & mask] += val * tap.weights[1];
    ring[(base + 2) & mask] += val * tap.weights[2];
    ring[(base + 3) & mask] += val * tap.weights[3];
}

#[inline]
fn cubic_lagrange_tap(delay_samples: f64, ring_stride: usize) -> Result<(usize, f64, [f64; 4]), &'static str> {
    if !delay_samples.is_finite() || delay_samples < 1.0 {
        return Err("source-to-mic propagation delay must be >= 1.0 sample for causal cubic Lagrange interpolation");
    }
    let idx = delay_samples.floor() as usize;
    if idx + 3 >= ring_stride {
        return Err("propagation delay exceeds allocated fractional delay ring capacity");
    }
    let u = delay_samples - idx as f64;
    let w0 = -u * (u - 1.0) * (u - 2.0) / 6.0;
    let w1 = (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0;
    let w2 = -(u + 1.0) * u * (u - 2.0) / 2.0;
    let w3 = (u + 1.0) * u * (u - 1.0) / 6.0;
    Ok((idx, u, [w0, w1, w2, w3]))
}

fn required_ring_pow2(max_delay_samples: f64) -> Result<usize, &'static str> {
    if !max_delay_samples.is_finite() || max_delay_samples < 0.0 || max_delay_samples > 1_048_576.0
    {
        return Err("propagation delay exceeds reasonable ring limit (1M samples)");
    }
    let needed = (max_delay_samples.ceil() as usize).saturating_add(8).max(16);
    needed
        .checked_next_power_of_two()
        .ok_or("ring buffer capacity overflow")
}

fn compute_max_distance(
    elements: &[Element3D],
    apertures: &[AperturePort3D],
    mics: &[MicCapsuleSpec],
) -> Result<f64, &'static str> {
    let mut max_d = 0.0_f64;
    for mic in mics {
        for elem in elements {
            let (d, _) = distance_and_unit_vec(elem.pos_m, mic.pos_m)?;
            max_d = max_d.max(d);
        }
        for ap in apertures {
            let (d, _) = distance_and_unit_vec(ap.pos_m, mic.pos_m)?;
            max_d = max_d.max(d);
        }
    }
    Ok(max_d)
}

fn validate_air_and_sr(
    medium: AirMedium,
    sample_rate_hz: f64,
    max_sample_rate_hz: f64,
) -> Result<(), &'static str> {
    if !medium.rho_air.is_finite()
        || medium.rho_air <= 0.0
        || !medium.c_air.is_finite()
        || medium.c_air <= 0.0
        || !medium.mu_air.is_finite()
        || medium.mu_air <= 0.0
    {
        return Err("AirMedium physical properties must be finite and positive");
    }
    if !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.0
        || !max_sample_rate_hz.is_finite()
        || max_sample_rate_hz < sample_rate_hz
    {
        return Err("invalid radiation sample rate bounds");
    }
    Ok(())
}

fn validate_vec3(v: [f64; 3], label: &'static str) -> Result<(), &'static str> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(label)
    }
}

fn normalize_vec3(v: [f64; 3], label: &'static str) -> Result<[f64; 3], &'static str> {
    validate_vec3(v, label)?;
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(label);
    }
    Ok([v[0] / norm, v[1] / norm, v[2] / norm])
}

#[inline]
fn distance_and_unit_vec(from: [f64; 3], to: [f64; 3]) -> Result<(f64, [f64; 3]), &'static str> {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if !dist.is_finite() || dist <= 1e-6 {
        return Err("source element/aperture coincides with microphone capsule");
    }
    Ok((dist, [dx / dist, dy / dist, dz / dist]))
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn negate3(v: [f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], -v[2]]
}
