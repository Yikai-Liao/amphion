//! Passive physical SI parameters and calibration bounds for [`super::Marimba`].
//!
//! # Information Hiding & Contract
//! - **Hides**: Passive SI parameter bounds, log-scale hints, and serialization
//!   order for the 5-octave Honduran rosewood concert marimba (`C2-C7`).
//! - **Contract**: Every bound in [`MARIMBA_PARAM_SPECS`] guarantees positive
//!   masses, stiffnesses, viscoelastic damping rates, dual-layer yarn+core
//!   contact passivity, and sub-critical resonator-tube coupling. Zero
//!   dimensionless curve-hack exponents exist in this schema.
//! - **Failure**: [`MarimbaParams::from_slice`] returns `Err` on length mismatch,
//!   non-finite values, or out-of-bounds values.

use crate::instruments::PhysicalParamBound;
use crate::instruments::idiophones::validate_bounded_params;

/// Number of model-driven calibratable physical SI parameters exposed by [`super::Marimba`].
pub const MARIMBA_PARAM_COUNT: usize = 28;

/// Continuous physical SI parameters for the 5-octave concert rosewood marimba.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarimbaParams {
    /// Arch-undercut 2nd flexural partial ratio `f2 / f1` (concert rosewood = `4.000`).
    pub f2_ratio: f64,
    /// Arch-undercut 3rd flexural partial ratio `f3 / f1` (concert rosewood = `10.00`).
    pub f3_ratio: f64,
    /// Cord-suspension and air-drag baseline amplitude decay rate `sigma_0` (`s^-1`).
    pub sigma_0_s_inv: f64,
    /// Honduran rosewood along-grain viscoelastic loss tangent `tan(delta_L)` (`ratio`).
    pub loss_factor_eta: f64,
    /// Kelvin-Voigt shear/bending viscoelastic relaxation time `tau_kv` (`us`).
    pub kelvin_voigt_tau_us: f64,
    /// Nominal off-center mallet strike offset `|xi - 0.5|` along bar length (`ratio`).
    pub strike_offset_ratio: f64,
    /// Longitudinal-dipole radiation coupling of antisymmetric `4*f0` mode (`ratio`).
    pub f2_rad_efficiency: f64,
    /// Quadrupole radiation coupling of 3rd flexural `10*f0` mode (`ratio`).
    pub f3_rad_efficiency: f64,
    /// Cross-grain torsional & localized surface-contact wood-knock radiation coupling (`ratio`).
    pub wood_knock_coupling: f64,
    /// Viscoelastic decay rate of localized rosewood surface-contact knock modes (`s^-1`).
    pub wood_knock_sigma_s_inv: f64,
    /// Concert yarn mallet effective head mass (`kg`).
    pub mallet_mass_kg: f64,
    /// Outer plush yarn-wrap contact stiffness `K_outer` (`N / m^p_outer`).
    pub yarn_stiffness_k: f64,
    /// Outer yarn-wrap contact exponent `p_outer` (Hertzian `1.45` to plush wool `2.15`).
    pub yarn_exponent_p: f64,
    /// Outer yarn-wrap viscoelastic Hunt-Crossley damping `eta_outer` (`s / m`).
    pub yarn_damping_eta: f64,
    /// Inner rubber/composite core contact stiffness `K_inner` (`N / m^p_inner`).
    pub core_stiffness_k: f64,
    /// Inner core progressive stiffening exponent `p_inner` (`2.1..3.2`).
    pub core_exponent_p: f64,
    /// Inner core Hunt-Crossley viscoelastic damping `eta_inner` (`s / m`).
    pub core_damping_eta: f64,
    /// Physical `pp` striking velocity at `vel -> 0` (`m / s`, Weber-Fechner dB-linear kinematics).
    pub mallet_v_min_m_s: f64,
    /// Physical `ff` concert striking velocity at `vel = 1.0` (`m / s`, Dahl 2004).
    pub mallet_v_max_m_s: f64,
    /// Physical mallet yarn-crown contact footprint radius `r_c` (`m`).
    pub mallet_contact_radius_m: f64,
    /// Quarter-wave cylindrical aluminum resonator tube quality factor at `C3` (`ratio`).
    pub tube_q_ref: f64,
    /// Bar-to-tube pneumatic piston aperture efficiency `S_piston / A_tube` (`ratio`).
    pub tube_aperture_coupling: f64,
    /// Tube mouth acoustic monopole projection efficiency under bar shadowing (`ratio`).
    pub tube_mouth_rad_efficiency: f64,
    /// Close-mic stereo overhead microphone distance above bars (`m`).
    pub mic_distance_m: f64,
    /// Close-mic studio `SubspaceFdnCoupler` bar-to-room wave-port angle at 48 kHz (`rad`).
    pub room_fdn_coupling_rad: f64,
    /// Close-mic studio reverberation `RT60` (`s`).
    pub room_fdn_rt60_s: f64,
    /// Studio room passive 1-pole HF wall/air absorption cutoff (`Hz`).
    pub room_fdn_lp_hz: f64,
    /// Close-mic studio room radiation gain at default `room_mix = 1.0` (`ratio`).
    pub room_fdn_wet_gain: f64,
}

impl Default for MarimbaParams {
    fn default() -> Self {
        Self {
            f2_ratio: 4.000,
            f3_ratio: 10.00,
            sigma_0_s_inv: 0.73,
            loss_factor_eta: 0.0054,
            kelvin_voigt_tau_us: 0.28,
            strike_offset_ratio: 0.034,
            f2_rad_efficiency: 0.67,
            f3_rad_efficiency: 0.08,
            wood_knock_coupling: 1.30,
            wood_knock_sigma_s_inv: 240.0,
            mallet_mass_kg: 0.036,
            yarn_stiffness_k: 1.13e6,
            yarn_exponent_p: 1.20,
            yarn_damping_eta: 0.032,
            core_stiffness_k: 3.9e9,
            core_exponent_p: 2.75,
            core_damping_eta: 0.022,
            mallet_v_min_m_s: 0.084,
            mallet_v_max_m_s: 3.15,
            mallet_contact_radius_m: 0.015,
            tube_q_ref: 25.0,
            tube_aperture_coupling: 0.24,
            tube_mouth_rad_efficiency: 1.50,
            mic_distance_m: 0.56,
            room_fdn_coupling_rad: 0.0022,
            room_fdn_rt60_s: 0.92,
            room_fdn_lp_hz: 2_400.0,
            room_fdn_wet_gain: 0.28,
        }
    }
}

/// Static passive SI parameter bounds for [`super::Marimba`] calibration.
pub const MARIMBA_PARAM_SPECS: [PhysicalParamBound; MARIMBA_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "bar.f2_ratio",
        unit: "ratio",
        min: 3.94,
        max: 4.06,
        default_value: 4.000,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bar.f3_ratio",
        unit: "ratio",
        min: 9.20,
        max: 10.60,
        default_value: 10.00,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bar.sigma_0_s_inv",
        unit: "1/s",
        min: 0.60,
        max: 7.50,
        default_value: 0.73,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.loss_factor_eta",
        unit: "ratio",
        min: 0.0015,
        max: 0.0150,
        default_value: 0.0054,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.kelvin_voigt_tau_us",
        unit: "us",
        min: 0.08,
        max: 12.0,
        default_value: 0.28,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.strike_offset_ratio",
        unit: "ratio",
        min: 0.008,
        max: 0.16,
        default_value: 0.034,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.f2_rad_efficiency",
        unit: "ratio",
        min: 0.15,
        max: 2.50,
        default_value: 0.67,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.f3_rad_efficiency",
        unit: "ratio",
        min: 0.02,
        max: 0.90,
        default_value: 0.08,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.wood_knock_coupling",
        unit: "ratio",
        min: 0.05,
        max: 6.00,
        default_value: 1.30,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.wood_knock_sigma_s_inv",
        unit: "1/s",
        min: 80.0,
        max: 750.0,
        default_value: 240.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.mass_kg",
        unit: "kg",
        min: 0.022,
        max: 0.058,
        default_value: 0.036,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.yarn_stiffness_k",
        unit: "N/m^p",
        min: 1.5e5,
        max: 1.2e7,
        default_value: 1.13e6,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.yarn_exponent_p",
        unit: "ratio",
        min: 1.15,
        max: 1.95,
        default_value: 1.20,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "mallet.yarn_damping_eta",
        unit: "s/m",
        min: 0.008,
        max: 0.35,
        default_value: 0.032,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.core_stiffness_k",
        unit: "N/m^p",
        min: 5.0e7,
        max: 2.5e10,
        default_value: 3.9e9,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.core_exponent_p",
        unit: "ratio",
        min: 2.10,
        max: 2.90,
        default_value: 2.75,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "mallet.core_damping_eta",
        unit: "s/m",
        min: 0.008,
        max: 0.30,
        default_value: 0.022,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.v_min_m_s",
        unit: "m/s",
        min: 0.005,
        max: 0.20,
        default_value: 0.084,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.v_max_m_s",
        unit: "m/s",
        min: 1.60,
        max: 5.20,
        default_value: 3.15,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.contact_radius_m",
        unit: "m",
        min: 0.008,
        max: 0.026,
        default_value: 0.015,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "tube.q_ref",
        unit: "ratio",
        min: 10.0,
        max: 45.0,
        default_value: 25.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "tube.aperture_coupling",
        unit: "ratio",
        min: 0.06,
        max: 0.55,
        default_value: 0.24,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "tube.mouth_rad_efficiency",
        unit: "ratio",
        min: 0.25,
        max: 2.80,
        default_value: 1.50,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.mic_distance_m",
        unit: "m",
        min: 0.32,
        max: 1.35,
        default_value: 0.56,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_coupling_rad",
        unit: "rad",
        min: 0.001,
        max: 0.016,
        default_value: 0.0022,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_rt60_s",
        unit: "s",
        min: 0.22,
        max: 1.05,
        default_value: 0.92,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_lp_hz",
        unit: "Hz",
        min: 1_800.0,
        max: 9_500.0,
        default_value: 2_400.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_wet_gain",
        unit: "ratio",
        min: 0.04,
        max: 0.65,
        default_value: 0.28,
        log_scale: true,
    },
];

impl MarimbaParams {
    /// Writes all `MARIMBA_PARAM_COUNT` SI values into `out` in [`MARIMBA_PARAM_SPECS`] order.
    pub fn write_to_slice(&self, out: &mut [f64]) {
        if out.len() < MARIMBA_PARAM_COUNT {
            return;
        }
        out[0] = self.f2_ratio;
        out[1] = self.f3_ratio;
        out[2] = self.sigma_0_s_inv;
        out[3] = self.loss_factor_eta;
        out[4] = self.kelvin_voigt_tau_us;
        out[5] = self.strike_offset_ratio;
        out[6] = self.f2_rad_efficiency;
        out[7] = self.f3_rad_efficiency;
        out[8] = self.wood_knock_coupling;
        out[9] = self.wood_knock_sigma_s_inv;
        out[10] = self.mallet_mass_kg;
        out[11] = self.yarn_stiffness_k;
        out[12] = self.yarn_exponent_p;
        out[13] = self.yarn_damping_eta;
        out[14] = self.core_stiffness_k;
        out[15] = self.core_exponent_p;
        out[16] = self.core_damping_eta;
        out[17] = self.mallet_v_min_m_s;
        out[18] = self.mallet_v_max_m_s;
        out[19] = self.mallet_contact_radius_m;
        out[20] = self.tube_q_ref;
        out[21] = self.tube_aperture_coupling;
        out[22] = self.tube_mouth_rad_efficiency;
        out[23] = self.mic_distance_m;
        out[24] = self.room_fdn_coupling_rad;
        out[25] = self.room_fdn_rt60_s;
        out[26] = self.room_fdn_lp_hz;
        out[27] = self.room_fdn_wet_gain;
    }

    /// Validates and decodes a `MARIMBA_PARAM_COUNT`-element SI slice against [`MARIMBA_PARAM_SPECS`].
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        validate_bounded_params(
            theta,
            &MARIMBA_PARAM_SPECS,
            "Marimba calibration parameter vector length mismatch",
        )?;
        Ok(Self {
            f2_ratio: theta[0],
            f3_ratio: theta[1],
            sigma_0_s_inv: theta[2],
            loss_factor_eta: theta[3],
            kelvin_voigt_tau_us: theta[4],
            strike_offset_ratio: theta[5],
            f2_rad_efficiency: theta[6],
            f3_rad_efficiency: theta[7],
            wood_knock_coupling: theta[8],
            wood_knock_sigma_s_inv: theta[9],
            mallet_mass_kg: theta[10],
            yarn_stiffness_k: theta[11],
            yarn_exponent_p: theta[12],
            yarn_damping_eta: theta[13],
            core_stiffness_k: theta[14],
            core_exponent_p: theta[15],
            core_damping_eta: theta[16],
            mallet_v_min_m_s: theta[17],
            mallet_v_max_m_s: theta[18],
            mallet_contact_radius_m: theta[19],
            tube_q_ref: theta[20],
            tube_aperture_coupling: theta[21],
            tube_mouth_rad_efficiency: theta[22],
            mic_distance_m: theta[23],
            room_fdn_coupling_rad: theta[24],
            room_fdn_rt60_s: theta[25],
            room_fdn_lp_hz: theta[26],
            room_fdn_wet_gain: theta[27],
        })
    }
}
