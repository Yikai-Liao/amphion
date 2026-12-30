//! Passive SI physical parameters, bounds, and JSON presets for [`super::SnareDrum`].

use crate::instruments::registry::{merge_strict_preset_into_slice, validate_bounded_params};
use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Number of calibratable passive SI parameters exposed by [`super::SnareDrum`].
pub const SNARE_PARAM_COUNT: usize = 32;

/// Static passive SI parameter bounds for [`super::SnareDrum`] calibration.
pub const SNARE_PARAM_SPECS: [PhysicalParamBound; SNARE_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "batter.f01_hz",
        unit: "Hz",
        min: 182.0,
        max: 210.0,
        default_value: 196.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "batter.sigma0_s_inv",
        unit: "1/s",
        min: 12.0,
        max: 44.0,
        default_value: 26.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "batter.sigma_freq_exp",
        unit: "ratio",
        min: 0.25,
        max: 1.45,
        default_value: 0.58,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "batter.mono_damp_mult",
        unit: "ratio",
        min: 0.80,
        max: 2.20,
        default_value: 1.35,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "batter.berger_scale",
        unit: "ratio",
        min: 0.45,
        max: 1.80,
        default_value: 0.90,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "batter.flex_stiffness",
        unit: "ratio",
        min: 2.0e-5,
        max: 4.5e-4,
        default_value: 1.4e-4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "resonant.freq_ratio",
        unit: "ratio",
        min: 1.18,
        max: 1.52,
        default_value: 1.32,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "resonant.sigma0_s_inv",
        unit: "1/s",
        min: 20.0,
        max: 115.0,
        default_value: 52.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.wall_sigma0_s_inv",
        unit: "1/s",
        min: 26.0,
        max: 95.0,
        default_value: 41.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.wall_rim_couple",
        unit: "rad",
        min: 0.015,
        max: 0.120,
        default_value: 0.055,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "shell.wall_rad_gain",
        unit: "ratio",
        min: 0.50,
        max: 6.20,
        default_value: 3.60,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "cavity.coupling_scale",
        unit: "ratio",
        min: 0.25,
        max: 1.90,
        default_value: 0.85,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.vent_resistance",
        unit: "Pa*s/m^3",
        min: 10_000.0,
        max: 85_000.0,
        default_value: 28_000.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.cross_mode_couple",
        unit: "rad",
        min: 0.004,
        max: 0.085,
        default_value: 0.045,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.v_min_m_s",
        unit: "m/s",
        min: 0.025,
        max: 0.070,
        default_value: 0.048,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.v_max_m_s",
        unit: "m/s",
        min: 7.2,
        max: 11.2,
        default_value: 9.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "stick.stiffness_k",
        unit: "N/m^p",
        min: 1.0e7,
        max: 6.0e7,
        default_value: 2.2e7,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.core_stiffness_k",
        unit: "N/m^p",
        min: 8.0e7,
        max: 8.0e8,
        default_value: 2.4e8,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.damping_eta",
        unit: "s/m",
        min: 0.12,
        max: 0.45,
        default_value: 0.26,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "stick.strike_radius_frac",
        unit: "ratio",
        min: 0.24,
        max: 0.44,
        default_value: 0.35,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "snare.wire_stiffness_k",
        unit: "N/m^p",
        min: 1.2e7,
        max: 1.2e8,
        default_value: 3.6e7,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.wire_clearance_um",
        unit: "um",
        min: 1.0,
        max: 12.0,
        default_value: 3.5,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "snare.wire_stagger_um",
        unit: "um",
        min: 4.0,
        max: 65.0,
        default_value: 26.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.coil_couple_angle",
        unit: "rad",
        min: 0.07,
        max: 0.28,
        default_value: 0.145,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.coil_sigma0_s_inv",
        unit: "1/s",
        min: 16.0,
        max: 80.0,
        default_value: 34.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.coil_rad_gain",
        unit: "ratio",
        min: 0.15,
        max: 14.0,
        default_value: 7.00,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "snare.coil_rad_tilt",
        unit: "ratio",
        min: -0.22,
        max: 0.24,
        default_value: 0.02,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "snare.body_rad_tilt",
        unit: "ratio",
        min: -0.25,
        max: 0.20,
        default_value: 0.00,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "hall.fdn_mix",
        unit: "ratio",
        min: 0.06,
        max: 0.38,
        default_value: 0.18,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "hall.fdn_rt60_s",
        unit: "s",
        min: 0.25,
        max: 2.10,
        default_value: 0.85,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "hall.fdn_lp_hz",
        unit: "Hz",
        min: 1_500.0,
        max: 16_000.0,
        default_value: 7_500.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "hall.wire_port_angle",
        unit: "rad",
        min: 0.010,
        max: 0.30,
        default_value: 0.090,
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
    /// Physical acoustic radiation damping multiplier on `(0,1)` cavity thump.
    pub batter_mono_damp_mult: f64,
    /// Multiplier on nominal Mylar Berger quartic stretching stiffness.
    pub batter_berger_scale: f64,
    /// Mylar flexural bending dispersion coefficient `B_s`.
    pub batter_flex_stiffness: f64,
    /// Resonant head to batter head fundamental tension ratio.
    pub resonant_freq_ratio: f64,
    /// Resonant head base amplitude decay rate `sigma_0` (`s^-1`).
    pub resonant_sigma0_s_inv: f64,
    /// Wooden cylindrical shell wall base modal decay rate (`s^-1`, `340–820 Hz`).
    pub shell_wall_sigma0_s_inv: f64,
    /// Bearing-edge rim Givens coupling angle between batter head and shell wall at 48 kHz (`rad`).
    pub shell_wall_rim_couple: f64,
    /// Wooden cylindrical shell acoustic body radiation gain.
    pub shell_wall_rad_gain: f64,
    /// Cylindrical shell cavity bulk stiffness multiplier.
    pub cavity_coupling_scale: f64,
    /// Shell vent acoustic resistance (`Pa * s / m^3`).
    pub cavity_vent_resistance: f64,
    /// Non-axisymmetric cylindrical cavity cross-mode coupling angle at 48 kHz (`rad`).
    pub cavity_cross_mode_couple: f64,
    /// Minimum SI drumstick impact velocity at `ppp` (`m / s`).
    pub stick_v_min_m_s: f64,
    /// Maximum SI drumstick impact velocity at `ff` (`m / s`).
    pub stick_v_max_m_s: f64,
    /// Outer coated-head / stick-tip Hunt-Crossley contact stiffness (`N / m^p`).
    pub stick_stiffness_k: f64,
    /// Inner hardwood hickory bead Hertzian core contact stiffness (`N / m^p`).
    pub stick_core_stiffness_k: f64,
    /// Wooden drumstick Hunt-Crossley loss coefficient (`s / m`).
    pub stick_damping_eta: f64,
    /// Normalized nominal radial strike position `r_0 / R`.
    pub stick_strike_radius_frac: f64,
    /// Unilateral snare-wire contact stiffness (`N / m^p`).
    pub snare_wire_stiffness_k: f64,
    /// Base snare strainer clearance offset in micrometers (`um`).
    pub snare_wire_clearance_um: f64,
    /// Concave snare-bed wire-to-wire clearance stagger span in micrometers (`um`).
    pub snare_wire_stagger_um: f64,
    /// Orthogonal Givens coupling angle between wire points and coiled-steel modal bank (`rad`).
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
    /// Concert hall FDN air-absorption LP cutoff (Hz).
    pub hall_fdn_lp_hz: f64,
    /// Impedance-matched FDN Givens wave-port angle for broadband snare wire subspaces (`rad`).
    pub hall_wire_port_angle: f64,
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
    /// Strictly validates and decodes a parameter vector against [`SNARE_PARAM_SPECS`].
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        validate_bounded_params(
            theta,
            &SNARE_PARAM_SPECS,
            "snare calibration parameter vector length mismatch",
        )?;
        Ok(Self {
            batter_f01_hz: theta[0],
            batter_sigma0_s_inv: theta[1],
            batter_sigma_freq_exp: theta[2],
            batter_mono_damp_mult: theta[3],
            batter_berger_scale: theta[4],
            batter_flex_stiffness: theta[5],
            resonant_freq_ratio: theta[6],
            resonant_sigma0_s_inv: theta[7],
            shell_wall_sigma0_s_inv: theta[8],
            shell_wall_rim_couple: theta[9],
            shell_wall_rad_gain: theta[10],
            cavity_coupling_scale: theta[11],
            cavity_vent_resistance: theta[12],
            cavity_cross_mode_couple: theta[13],
            stick_v_min_m_s: theta[14],
            stick_v_max_m_s: theta[15],
            stick_stiffness_k: theta[16],
            stick_core_stiffness_k: theta[17],
            stick_damping_eta: theta[18],
            stick_strike_radius_frac: theta[19],
            snare_wire_stiffness_k: theta[20],
            snare_wire_clearance_um: theta[21],
            snare_wire_stagger_um: theta[22],
            snare_coil_couple_angle: theta[23],
            snare_coil_sigma0_s_inv: theta[24],
            snare_coil_rad_gain: theta[25],
            snare_coil_rad_tilt: theta[26],
            snare_body_rad_tilt: theta[27],
            hall_fdn_mix: theta[28],
            hall_fdn_rt60_s: theta[29],
            hall_fdn_lp_hz: theta[30],
            hall_wire_port_angle: theta[31],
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
            self.batter_mono_damp_mult,
            self.batter_berger_scale,
            self.batter_flex_stiffness,
            self.resonant_freq_ratio,
            self.resonant_sigma0_s_inv,
            self.shell_wall_sigma0_s_inv,
            self.shell_wall_rim_couple,
            self.shell_wall_rad_gain,
            self.cavity_coupling_scale,
            self.cavity_vent_resistance,
            self.cavity_cross_mode_couple,
            self.stick_v_min_m_s,
            self.stick_v_max_m_s,
            self.stick_stiffness_k,
            self.stick_core_stiffness_k,
            self.stick_damping_eta,
            self.stick_strike_radius_frac,
            self.snare_wire_stiffness_k,
            self.snare_wire_clearance_um,
            self.snare_wire_stagger_um,
            self.snare_coil_couple_angle,
            self.snare_coil_sigma0_s_inv,
            self.snare_coil_rad_gain,
            self.snare_coil_rad_tilt,
            self.snare_body_rad_tilt,
            self.hall_fdn_mix,
            self.hall_fdn_rt60_s,
            self.hall_fdn_lp_hz,
            self.hall_wire_port_angle,
        ]
    }

    /// Strictly builds a [`SnarePhysicalParams`] from a [`PhysicalCalibrationPreset`]
    /// (rejects wrong slug, unknown keys, duplicate keys, non-finite values, and OOB values).
    pub fn from_preset(preset: &PhysicalCalibrationPreset) -> Result<Self, &'static str> {
        let mut vals = Self::default().to_array();
        merge_strict_preset_into_slice("snare_drum", preset, &SNARE_PARAM_SPECS, &mut vals)
            .map_err(|_| "strict snare_drum preset validation failed")?;
        Self::from_slice(&vals)
    }

    /// Loads a [`PhysicalCalibrationPreset`] JSON file from disk.
    #[cfg(not(target_arch = "wasm32"))]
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
            .map(|(s, v)| (s.name.to_string(), v))
            .collect();
        PhysicalCalibrationPreset {
            instrument: "snare_drum".to_string(),
            params,
            calibration_provenance: None,
        }
    }
}
