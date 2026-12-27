//! Passive physical SI parameters and calibration bounds for [`super::Marimba`].
//!
//! # Information Hiding & Contract
//! - **Hides**: Passive SI parameter bounds, log-scale hints, and serialization
//!   order for the 5-octave Honduran rosewood concert marimba (`C2-C7`).
//! - **Contract**: Every bound in [`MARIMBA_PARAM_SPECS`] guarantees positive
//!   masses, stiffnesses, damping rates, and sub-critical resonator-tube coupling.
//! - **Failure**: [`MarimbaParams::from_slice`] returns `Err` on length mismatch.

use crate::instruments::PhysicalParamBound;

/// Number of model-driven calibratable physical SI parameters exposed by [`super::Marimba`].
pub const MARIMBA_PARAM_COUNT: usize = 18;

/// Continuous physical SI parameters for the 5-octave concert rosewood marimba.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarimbaParams {
    /// Arch-undercut 2nd flexural partial ratio `f2 / f1` (concert rosewood = `4.000`).
    pub f2_ratio: f64,
    /// Arch-undercut 3rd flexural partial ratio `f3 / f1` (concert rosewood = `10.00`).
    pub f3_ratio: f64,
    /// Fundamental amplitude decay rate `sigma_1` at `C3 = 130.81 Hz` (`s^-1`).
    pub sigma_f1_ref_s_inv: f64,
    /// Register frequency scaling exponent for fundamental decay `(f / f_ref)^exp`.
    pub decay_freq_exp: f64,
    /// Overtone damping multiplier relative to fundamental (`f2/f3` melt into singing `f1`).
    pub overtone_damp_mult: f64,
    /// Radiation gain of the arch-undercut `4x` double-octave flexural mode.
    pub f2_rad_gain: f64,
    /// Radiation gain of the `10x` 3rd flexural mode.
    pub f3_rad_gain: f64,
    /// Radiation gain of lateral/torsional rosewood attack knock modes.
    pub wood_knock_gain: f64,
    /// Soft yarn mallet head mass (`kg`).
    pub mallet_mass_kg: f64,
    /// Hunt-Crossley yarn contact stiffness `K_H` (`N / m^p`).
    pub mallet_stiffness_k: f64,
    /// Hunt-Crossley yarn contact exponent `p` (`~2.2-2.8` plush yarn).
    pub mallet_exponent_p: f64,
    /// Hunt-Crossley viscoelastic yarn damping `eta_H` (`s / m`).
    pub mallet_damping_eta: f64,
    /// Strike velocity curve exponent (`v = v_min + (v_max - v_min) * vel^gamma`).
    pub velocity_curve: f64,
    /// Quarter-wave cylindrical aluminum resonator tube quality factor `Q_tube`.
    pub tube_q_factor: f64,
    /// Bar-to-resonator dimensionless pneumatic coupling ratio `gamma = sqrt(K_air)*phi/omega_0`.
    pub tube_coupling_ratio: f64,
    /// Acoustic radiation mix of resonator tube pressure relative to direct bar velocity.
    pub tube_rad_mix: f64,
    /// Recital-hall `Fwht16` FDN Givens coupling angle (`rad`) at 48 kHz.
    pub fdn_coupling_rad: f64,
    /// Recital-hall reverberation `RT60` (`s`).
    pub hall_rt60_s: f64,
}

impl Default for MarimbaParams {
    fn default() -> Self {
        Self {
            f2_ratio: 4.000,
            f3_ratio: 10.00,
            sigma_f1_ref_s_inv: 2.55,
            decay_freq_exp: 0.60,
            overtone_damp_mult: 3.10,
            f2_rad_gain: 0.48,
            f3_rad_gain: 0.14,
            wood_knock_gain: 0.24,
            mallet_mass_kg: 0.023,
            mallet_stiffness_k: 7.2e9,
            mallet_exponent_p: 2.42,
            mallet_damping_eta: 0.22,
            velocity_curve: 2.38,
            tube_q_factor: 20.0,
            tube_coupling_ratio: 0.0045,
            tube_rad_mix: 1.25,
            fdn_coupling_rad: 0.0030,
            hall_rt60_s: 0.62,
        }
    }
}

/// Static passive SI parameter bounds for [`super::Marimba`] calibration.
pub const MARIMBA_PARAM_SPECS: [PhysicalParamBound; MARIMBA_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "bar.f2_ratio",
        unit: "ratio",
        min: 3.92,
        max: 4.08,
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
        name: "bar.sigma_f1_ref_s_inv",
        unit: "1/s",
        min: 0.55,
        max: 7.50,
        default_value: 2.05,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.decay_freq_exp",
        unit: "ratio",
        min: 0.15,
        max: 1.35,
        default_value: 0.62,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bar.overtone_damp_mult",
        unit: "ratio",
        min: 1.40,
        max: 12.0,
        default_value: 2.8,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.f2_rad_gain",
        unit: "ratio",
        min: 0.04,
        max: 2.20,
        default_value: 0.62,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.f3_rad_gain",
        unit: "ratio",
        min: 0.005,
        max: 0.85,
        default_value: 0.14,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bar.wood_knock_gain",
        unit: "ratio",
        min: 0.005,
        max: 2.40,
        default_value: 0.36,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.mass_kg",
        unit: "kg",
        min: 0.008,
        max: 0.055,
        default_value: 0.022,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.stiffness_k",
        unit: "N/m^p",
        min: 5.0e7,
        max: 5.0e10,
        default_value: 1.6e9,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.exponent_p",
        unit: "ratio",
        min: 1.50,
        max: 2.90,
        default_value: 2.25,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "mallet.damping_eta",
        unit: "s/m",
        min: 0.01,
        max: 1.50,
        default_value: 0.12,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.velocity_curve",
        unit: "ratio",
        min: 0.70,
        max: 3.20,
        default_value: 2.45,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "tube.q_factor",
        unit: "ratio",
        min: 10.0,
        max: 75.0,
        default_value: 30.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "tube.coupling_ratio",
        unit: "ratio",
        min: 0.003,
        max: 0.024,
        default_value: 0.012,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "tube.rad_mix",
        unit: "ratio",
        min: 0.10,
        max: 2.80,
        default_value: 0.90,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "hall.fdn_coupling_rad",
        unit: "rad",
        min: 0.0008,
        max: 0.014,
        default_value: 0.0032,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "hall.rt60_s",
        unit: "s",
        min: 0.25,
        max: 2.20,
        default_value: 0.62,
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
        out[2] = self.sigma_f1_ref_s_inv;
        out[3] = self.decay_freq_exp;
        out[4] = self.overtone_damp_mult;
        out[5] = self.f2_rad_gain;
        out[6] = self.f3_rad_gain;
        out[7] = self.wood_knock_gain;
        out[8] = self.mallet_mass_kg;
        out[9] = self.mallet_stiffness_k;
        out[10] = self.mallet_exponent_p;
        out[11] = self.mallet_damping_eta;
        out[12] = self.velocity_curve;
        out[13] = self.tube_q_factor;
        out[14] = self.tube_coupling_ratio;
        out[15] = self.tube_rad_mix;
        out[16] = self.fdn_coupling_rad;
        out[17] = self.hall_rt60_s;
    }

    /// Parses and sanitizes a `MARIMBA_PARAM_COUNT`-element SI slice into passive bounds.
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        if theta.len() != MARIMBA_PARAM_COUNT {
            return Err("Marimba calibration parameter vector length mismatch");
        }
        let s = |i: usize| MARIMBA_PARAM_SPECS[i].sanitize(theta[i]);
        Ok(Self {
            f2_ratio: s(0),
            f3_ratio: s(1),
            sigma_f1_ref_s_inv: s(2),
            decay_freq_exp: s(3),
            overtone_damp_mult: s(4),
            f2_rad_gain: s(5),
            f3_rad_gain: s(6),
            wood_knock_gain: s(7),
            mallet_mass_kg: s(8),
            mallet_stiffness_k: s(9),
            mallet_exponent_p: s(10),
            mallet_damping_eta: s(11),
            velocity_curve: s(12),
            tube_q_factor: s(13),
            tube_coupling_ratio: s(14),
            tube_rad_mix: s(15),
            fdn_coupling_rad: s(16),
            hall_rt60_s: s(17),
        })
    }
}
