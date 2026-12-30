//! Passive physical SI parameters and calibration bounds for [`super::BronzeGong`].
//!
//! # Information Hiding & Contract
//! - **Hides**: Exact passive SI parameter ranges, log-scale search flags, and
//!   default-to-SI vector mapping for the 28" B20 orchestral tam-tam.
//! - **Contract**: Every parameter in [`GONG_PARAM_SPECS`] is strictly bounded
//!   inside its passive physical domain (positive stiffness, mass, damping, and
//!   Airy stress weights), guaranteeing passivity under arbitrary CMA-ES search.
//! - **Failure**: [`BronzeGongParams::from_slice`] returns `Err` on length mismatch,
//!   non-finite values, or out-of-bounds values.

use crate::instruments::PhysicalParamBound;
use crate::instruments::registry::validate_bounded_params;

/// Number of model-driven calibratable physical SI parameters exposed by [`super::BronzeGong`].
pub const GONG_PARAM_COUNT: usize = 16;
/// Physical radius of the 28-inch gong shell in metres.
pub const GONG_RADIUS_M: f64 = 0.355;

/// Continuous physical SI parameters for the 28" orchestral bronze tam-tam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BronzeGongParams {
    /// Lowest flexural shallow-shell fundamental frequency `f0` (`Hz`).
    pub fundamental_hz: f64,
    /// Upper flexural modal span `f_max` (`Hz`, below Nyquist).
    pub max_mode_hz: f64,
    /// Low-frequency bronze amplitude decay rate `sigma_0` (`s^-1`).
    pub sigma_base_s_inv: f64,
    /// Frequency knee where viscoelastic/radiation damping steepens (`Hz`).
    pub damp_knee_hz: f64,
    /// High-frequency damping power-law exponent.
    pub damp_exponent: f64,
    /// Shallow-shell thickness in metres.
    pub shell_thickness_m: f64,
    /// Spherical curvature radius in metres.
    pub shell_curvature_radius_m: f64,
    /// Young's modulus in pascals.
    pub shell_youngs_modulus_pa: f64,
    /// Heavy plush fleece tam-tam beater head mass (`kg`).
    pub mallet_mass_kg: f64,
    /// Hunt-Crossley fleece contact stiffness `K_H` (`N / m^p`).
    pub mallet_stiffness_k: f64,
    /// Hunt-Crossley contact exponent `p >= 1.5` (soft fleece `~2.0-2.8`).
    pub mallet_exponent_p: f64,
    /// Hunt-Crossley viscoelastic damping coefficient `eta_H` (`s / m`).
    pub mallet_damping_eta: f64,
    /// Beater spatial footprint low-pass cutoff (`Hz`) on `phi_mallet`.
    pub beater_cutoff_hz: f64,
    /// Strike velocity curve exponent for Weber-Fechner dB-linear mapping
    /// (`v = v_min * (v_max / v_min)^(dyn^velocity_curve)`).
    pub velocity_curve: f64,
    /// Radiation spectral slope exponent (`(f / 250 Hz)^(-rad_rolloff_exp)`).
    pub rad_rolloff_exp: f64,
    /// Concert-hall FDN Givens coupling angle (`rad`) at 48 kHz.
    pub fdn_coupling_rad: f64,
}

impl Default for BronzeGongParams {
    fn default() -> Self {
        Self {
            fundamental_hz: 70.5,
            max_mode_hz: 10_600.0,
            sigma_base_s_inv: 0.74,
            damp_knee_hz: 600.0,
            damp_exponent: 1.42,
            shell_thickness_m: 0.0022,
            shell_curvature_radius_m: 2.4,
            shell_youngs_modulus_pa: 1.08e11,
            mallet_mass_kg: 0.18,
            mallet_stiffness_k: 4.5e7,
            mallet_exponent_p: 2.35,
            mallet_damping_eta: 0.18,
            beater_cutoff_hz: 262.0,
            velocity_curve: 1.62,
            rad_rolloff_exp: 1.24,
            fdn_coupling_rad: 0.0045,
        }
    }
}

/// Static passive SI parameter bounds for [`super::BronzeGong`] calibration.
pub const GONG_PARAM_SPECS: [PhysicalParamBound; GONG_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "shell.fundamental_hz",
        unit: "Hz",
        min: 52.0,
        max: 86.0,
        default_value: 70.5,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.max_mode_hz",
        unit: "Hz",
        min: 4_500.0,
        max: 12_500.0,
        default_value: 10_600.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.sigma_base_s_inv",
        unit: "1/s",
        min: 0.18,
        max: 3.5,
        default_value: 0.74,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.damp_knee_hz",
        unit: "Hz",
        min: 220.0,
        max: 4_000.0,
        default_value: 600.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.damp_exponent",
        unit: "ratio",
        min: 0.35,
        max: 2.1,
        default_value: 1.42,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "shell.thickness_m",
        unit: "m",
        min: 0.0012,
        max: 0.0045,
        default_value: 0.0022,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.curvature_radius_m",
        unit: "m",
        min: GONG_RADIUS_M,
        max: 8.0,
        default_value: 2.4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.youngs_modulus_pa",
        unit: "Pa",
        min: 8.5e10,
        max: 1.35e11,
        default_value: 1.08e11,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.mass_kg",
        unit: "kg",
        min: 0.06,
        max: 0.45,
        default_value: 0.18,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.stiffness_k",
        unit: "N/m^p",
        min: 2.0e6,
        max: 1.5e9,
        default_value: 4.5e7,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.exponent_p",
        unit: "ratio",
        min: 1.5,
        max: 2.9,
        default_value: 2.35,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "mallet.damping_eta",
        unit: "s/m",
        min: 0.01,
        max: 1.2,
        default_value: 0.18,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.beater_cutoff_hz",
        unit: "Hz",
        min: 90.0,
        max: 650.0,
        default_value: 262.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.velocity_curve",
        unit: "ratio",
        min: 0.9,
        max: 3.2,
        default_value: 1.62,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "rad.rolloff_exp",
        unit: "ratio",
        min: -0.25,
        max: 1.65,
        default_value: 1.24,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "hall.fdn_coupling_rad",
        unit: "rad",
        min: 0.001,
        max: 0.022,
        default_value: 0.0045,
        log_scale: true,
    },
];

impl BronzeGongParams {
    /// Writes all `GONG_PARAM_COUNT` SI values into `out` in [`GONG_PARAM_SPECS`] order.
    pub fn write_to_slice(&self, out: &mut [f64]) {
        if out.len() < GONG_PARAM_COUNT {
            return;
        }
        out[0] = self.fundamental_hz;
        out[1] = self.max_mode_hz;
        out[2] = self.sigma_base_s_inv;
        out[3] = self.damp_knee_hz;
        out[4] = self.damp_exponent;
        out[5] = self.shell_thickness_m;
        out[6] = self.shell_curvature_radius_m;
        out[7] = self.shell_youngs_modulus_pa;
        out[8] = self.mallet_mass_kg;
        out[9] = self.mallet_stiffness_k;
        out[10] = self.mallet_exponent_p;
        out[11] = self.mallet_damping_eta;
        out[12] = self.beater_cutoff_hz;
        out[13] = self.velocity_curve;
        out[14] = self.rad_rolloff_exp;
        out[15] = self.fdn_coupling_rad;
    }

    /// Validates and decodes a `GONG_PARAM_COUNT`-element SI parameter slice against [`GONG_PARAM_SPECS`].
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        validate_bounded_params(
            theta,
            &GONG_PARAM_SPECS,
            "BronzeGong calibration parameter vector length mismatch",
        )?;
        Ok(Self {
            fundamental_hz: theta[0],
            max_mode_hz: theta[1],
            sigma_base_s_inv: theta[2],
            damp_knee_hz: theta[3],
            damp_exponent: theta[4],
            shell_thickness_m: theta[5],
            shell_curvature_radius_m: theta[6],
            shell_youngs_modulus_pa: theta[7],
            mallet_mass_kg: theta[8],
            mallet_stiffness_k: theta[9],
            mallet_exponent_p: theta[10],
            mallet_damping_eta: theta[11],
            beater_cutoff_hz: theta[12],
            velocity_curve: theta[13],
            rad_rolloff_exp: theta[14],
            fdn_coupling_rad: theta[15],
        })
    }
}
