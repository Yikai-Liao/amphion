//! Passive SI physical parameters, bounds, and JSON presets for [`super::SnareDrum`].

use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Number of calibratable passive SI parameters exposed by [`super::SnareDrum`].
pub const SNARE_PARAM_COUNT: usize = 23;

/// Static passive parameter bounds for [`super::SnareDrum`] calibration.
pub const SNARE_PARAM_SPECS: [PhysicalParamBound; SNARE_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "batter.f01_hz",
        unit: "Hz",
        min: 155.0,
        max: 235.0,
        default_value: 178.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "batter.sigma0_s_inv",
        unit: "1/s",
        min: 15.0,
        max: 120.0,
        default_value: 58.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "batter.sigma_freq_exp",
        unit: "ratio",
        min: 0.35,
        max: 1.55,
        default_value: 1.05,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "batter.berger_scale",
        unit: "ratio",
        min: 0.08,
        max: 2.8,
        default_value: 0.95,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "batter.flex_stiffness",
        unit: "ratio",
        min: 1.0e-5,
        max: 8.0e-4,
        default_value: 1.4e-4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "resonant.freq_ratio",
        unit: "ratio",
        min: 1.20,
        max: 1.75,
        default_value: 1.48,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "resonant.sigma0_s_inv",
        unit: "1/s",
        min: 15.0,
        max: 140.0,
        default_value: 64.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.coupling_scale",
        unit: "ratio",
        min: 0.20,
        max: 2.50,
        default_value: 0.85,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.vent_resistance",
        unit: "Pa*s/m^3",
        min: 80.0,
        max: 6_000.0,
        default_value: 750.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.cross_mode_couple",
        unit: "ratio",
        min: 0.002,
        max: 0.090,
        default_value: 0.028,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.stiffness_k",
        unit: "N/m^p",
        min: 8.0e6,
        max: 4.5e8,
        default_value: 9.5e6,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.damping_eta",
        unit: "s/m",
        min: 0.02,
        max: 0.65,
        default_value: 0.42,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.strike_radius_frac",
        unit: "ratio",
        min: 0.14,
        max: 0.48,
        default_value: 0.28,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "snare.wire_stiffness_k",
        unit: "N/m^p",
        min: 1.5e6,
        max: 1.5e8,
        default_value: 2.0e7,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.wire_clearance_um",
        unit: "um",
        min: -20.0,
        max: 16.0,
        default_value: -1.5,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "snare.coil_couple_angle",
        unit: "rad",
        min: 0.05,
        max: 0.45,
        default_value: 0.085,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.coil_sigma0_s_inv",
        unit: "1/s",
        min: 15.0,
        max: 160.0,
        default_value: 17.5,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.coil_rad_gain",
        unit: "ratio",
        min: 0.60,
        max: 9.50,
        default_value: 2.15,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.coil_rad_tilt",
        unit: "ratio",
        min: -0.75,
        max: 0.85,
        default_value: 0.22,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "snare.body_rad_tilt",
        unit: "ratio",
        min: -0.65,
        max: 0.75,
        default_value: -0.22,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "hall.fdn_mix",
        unit: "ratio",
        min: 0.04,
        max: 0.34,
        default_value: 0.12,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "hall.fdn_rt60_s",
        unit: "s",
        min: 0.20,
        max: 0.95,
        default_value: 0.42,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "hall.fdn_lp_hz",
        unit: "Hz",
        min: 3_500.0,
        max: 11_000.0,
        default_value: 6_800.0,
        log_scale: true,
    },
];

/// Complete passive SI parameter set for a 14-inch symphonic concert snare drum.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnarePhysicalParams {
    /// Batter head `(0,1)` fundamental frequency (Hz).
    pub batter_f01_hz: f64,
    /// Batter head base amplitude decay rate `sigma_0` (`s^-1`).
    pub batter_sigma0_s_inv: f64,
    /// Batter head frequency-dependent damping exponent.
    pub batter_sigma_freq_exp: f64,
    /// Multiplier on nominal Mylar Berger quartic stretching stiffness.
    pub batter_berger_scale: f64,
    /// Mylar flexural bending dispersion coefficient `B_s`.
    pub batter_flex_stiffness: f64,
    /// Resonant head to batter head fundamental tension ratio.
    pub resonant_freq_ratio: f64,
    /// Resonant head base amplitude decay rate `sigma_0` (`s^-1`).
    pub resonant_sigma0_s_inv: f64,
    /// Cylindrical shell cavity bulk stiffness multiplier.
    pub cavity_coupling_scale: f64,
    /// Shell vent acoustic resistance (`Pa * s / m^3`).
    pub cavity_vent_resistance: f64,
    /// Non-axisymmetric cylindrical cavity cross-mode coupling angle at 48 kHz.
    pub cavity_cross_mode_couple: f64,
    /// Wooden drumstick Hunt-Crossley contact stiffness (`N / m^p`).
    pub stick_stiffness_k: f64,
    /// Wooden drumstick Hunt-Crossley loss coefficient (`s / m`).
    pub stick_damping_eta: f64,
    /// Normalized nominal radial strike position `r_0 / R`.
    pub stick_strike_radius_frac: f64,
    /// Unilateral snare-wire contact stiffness (`N / m^p`).
    pub snare_wire_stiffness_k: f64,
    /// Snare strainer clearance offset in micrometers (`um`).
    pub snare_wire_clearance_um: f64,
    /// Orthogonal Givens coupling angle between wire points and coiled-steel modal bank.
    pub snare_coil_couple_angle: f64,
    /// Coiled-steel snare wire base modal damping (`s^-1`).
    pub snare_coil_sigma0_s_inv: f64,
    /// Acoustic radiation mix gain of coiled snare wires relative to drumheads.
    pub snare_coil_rad_gain: f64,
    /// Spectral tilt exponent on coiled-steel wire acoustic radiation.
    pub snare_coil_rad_tilt: f64,
    /// Spectral tilt exponent on drumhead acoustic radiation pickup.
    pub snare_body_rad_tilt: f64,
    /// Concert hall `Fwht16` FDN wet acoustic mix.
    pub hall_fdn_mix: f64,
    /// Concert hall FDN RT60 (seconds).
    pub hall_fdn_rt60_s: f64,
    /// Concert hall FDN HF absorption cutoff (Hz).
    pub hall_fdn_lp_hz: f64,
}

impl Default for SnarePhysicalParams {
    fn default() -> Self {
        let mut vals = [0.0_f64; SNARE_PARAM_COUNT];
        for (i, s) in SNARE_PARAM_SPECS.iter().enumerate() {
            vals[i] = s.default_value;
        }
        Self::from_slice(&vals).expect("default snare specs are valid")
    }
}

impl SnarePhysicalParams {
    /// Decodes a parameter vector strictly sanitized to [`SNARE_PARAM_SPECS`].
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        if theta.len() != SNARE_PARAM_COUNT {
            return Err("snare calibration parameter vector length mismatch");
        }
        let s = |idx: usize| SNARE_PARAM_SPECS[idx].sanitize(theta[idx]);
        Ok(Self {
            batter_f01_hz: s(0),
            batter_sigma0_s_inv: s(1),
            batter_sigma_freq_exp: s(2),
            batter_berger_scale: s(3),
            batter_flex_stiffness: s(4),
            resonant_freq_ratio: s(5),
            resonant_sigma0_s_inv: s(6),
            cavity_coupling_scale: s(7),
            cavity_vent_resistance: s(8),
            cavity_cross_mode_couple: s(9),
            stick_stiffness_k: s(10),
            stick_damping_eta: s(11),
            stick_strike_radius_frac: s(12),
            snare_wire_stiffness_k: s(13),
            snare_wire_clearance_um: s(14),
            snare_coil_couple_angle: s(15),
            snare_coil_sigma0_s_inv: s(16),
            snare_coil_rad_gain: s(17),
            snare_coil_rad_tilt: s(18),
            snare_body_rad_tilt: s(19),
            hall_fdn_mix: s(20),
            hall_fdn_rt60_s: s(21),
            hall_fdn_lp_hz: s(22),
        })
    }

    /// Writes all parameters in canonical [`SNARE_PARAM_SPECS`] order into `out`.
    pub fn write_to_slice(&self, out: &mut [f64]) {
        let vals = self.to_array();
        let n = out.len().min(SNARE_PARAM_COUNT);
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Returns all parameters as a fixed-size array in [`SNARE_PARAM_SPECS`] order.
    pub const fn to_array(&self) -> [f64; SNARE_PARAM_COUNT] {
        [
            self.batter_f01_hz,
            self.batter_sigma0_s_inv,
            self.batter_sigma_freq_exp,
            self.batter_berger_scale,
            self.batter_flex_stiffness,
            self.resonant_freq_ratio,
            self.resonant_sigma0_s_inv,
            self.cavity_coupling_scale,
            self.cavity_vent_resistance,
            self.cavity_cross_mode_couple,
            self.stick_stiffness_k,
            self.stick_damping_eta,
            self.stick_strike_radius_frac,
            self.snare_wire_stiffness_k,
            self.snare_wire_clearance_um,
            self.snare_coil_couple_angle,
            self.snare_coil_sigma0_s_inv,
            self.snare_coil_rad_gain,
            self.snare_coil_rad_tilt,
            self.snare_body_rad_tilt,
            self.hall_fdn_mix,
            self.hall_fdn_rt60_s,
            self.hall_fdn_lp_hz,
        ]
    }

    /// Builds a [`SnarePhysicalParams`] from a [`PhysicalCalibrationPreset`].
    pub fn from_preset(preset: &PhysicalCalibrationPreset) -> Result<Self, &'static str> {
        let mut vals = Self::default().to_array();
        for (name, val) in &preset.params {
            if let Some(idx) = SNARE_PARAM_SPECS.iter().position(|s| s.name == name) {
                vals[idx] = SNARE_PARAM_SPECS[idx].sanitize(*val);
            }
        }
        Self::from_slice(&vals)
    }

    /// Loads a [`PhysicalCalibrationPreset`] JSON file from disk.
    pub fn load_preset_file(path: &Path) -> Result<Self, &'static str> {
        let text = std::fs::read_to_string(path).map_err(|_| "failed to read snare preset file")?;
        let preset: PhysicalCalibrationPreset =
            serde_json::from_str(&text).map_err(|_| "failed to parse snare preset JSON")?;
        Self::from_preset(&preset)
    }

    /// Exports these parameters as a clean-room [`PhysicalCalibrationPreset`].
    pub fn to_preset(&self) -> PhysicalCalibrationPreset {
        let vals = self.to_array();
        let params = SNARE_PARAM_SPECS
            .iter()
            .zip(vals)
            .map(|(s, v)| (s.name.to_string(), s.sanitize(v)))
            .collect();
        PhysicalCalibrationPreset {
            instrument: "snare_drum".to_string(),
            params,
        }
    }
}
