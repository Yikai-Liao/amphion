//! Passive SI physical parameters, kettle geometries, and JSON presets for [`super::Timpani`].

use crate::instruments::registry::{merge_strict_preset_into_slice, validate_bounded_params};
use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Number of copper kettles in the standard orchestral timpani set (`32", 29", 26", 23"`).
pub const NUM_KETTLES: usize = 4;

/// Number of calibratable passive SI parameters exposed by [`super::Timpani`].
pub const TIMPANI_PARAM_COUNT: usize = 20;

/// Physical geometry and default orchestral tuning for one copper timpani kettle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KettleGeometry {
    /// Head playing radius `R` (m).
    pub radius_m: f64,
    /// Sealed parabolic copper bowl air volume `V_0` (`m^3`).
    pub volume_m3: f64,
    /// Mylar/calfskin head areal density `rho_s` (`kg / m^2`).
    pub areal_density_kg_m2: f64,
    /// Default MIDI note (`G2=43, B2=47, C#3=49, E3=52` for Carter *VIII. March*).
    pub default_midi: u8,
    /// Stereo pan position in `[-1.0, +1.0]` (`-1` = left, `+1` = right).
    pub stereo_pan: f64,
}

/// Canonical 4-kettle orchestral timpani geometry table (`32", 29", 26", 23"`).
pub const ORCHESTRAL_KETTLES: [KettleGeometry; NUM_KETTLES] = [
    KettleGeometry {
        radius_m: 0.406,
        volume_m3: 0.142,
        areal_density_kg_m2: 0.265,
        default_midi: 43, // G2 (98.00 Hz)
        stereo_pan: -0.14,
    },
    KettleGeometry {
        radius_m: 0.368,
        volume_m3: 0.108,
        areal_density_kg_m2: 0.255,
        default_midi: 47, // B2 (123.47 Hz)
        stereo_pan: -0.05,
    },
    KettleGeometry {
        radius_m: 0.330,
        volume_m3: 0.080,
        areal_density_kg_m2: 0.245,
        default_midi: 49, // C#3 (138.59 Hz)
        stereo_pan: 0.05,
    },
    KettleGeometry {
        radius_m: 0.292,
        volume_m3: 0.056,
        areal_density_kg_m2: 0.235,
        default_midi: 52, // E3 (164.81 Hz)
        stereo_pan: 0.14,
    },
];

/// Static passive parameter bounds for [`super::Timpani`] calibration.
pub const TIMPANI_PARAM_SPECS: [PhysicalParamBound; TIMPANI_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "membrane.air_mass_coeff",
        unit: "ratio",
        min: 6.0,
        max: 12.5,
        default_value: 9.65,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "membrane.air_mass_exp",
        unit: "ratio",
        min: 1.15,
        max: 1.65,
        default_value: 1.41,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "membrane.flex_stiffness",
        unit: "ratio",
        min: 1.0e-5,
        max: 3.2e-4,
        default_value: 1.65e-4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "membrane.sigma0_s_inv",
        unit: "1/s",
        min: 1.20,
        max: 5.50,
        default_value: 2.40,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "membrane.sigma_freq_exp",
        unit: "ratio",
        min: 0.25,
        max: 1.85,
        default_value: 0.73,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "membrane.mono_damp_mult",
        unit: "ratio",
        min: 4.0,
        max: 28.0,
        default_value: 24.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "membrane.berger_scale",
        unit: "ratio",
        min: 0.05,
        max: 2.20,
        default_value: 0.68,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "kettle.cavity_stiff_scale",
        unit: "ratio",
        min: 0.25,
        max: 2.20,
        default_value: 0.90,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "kettle.vent_resistance",
        unit: "Pa*s/m^3",
        min: 60.0,
        max: 3_500.0,
        default_value: 420.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.mass_kg",
        unit: "kg",
        min: 0.014,
        max: 0.060,
        default_value: 0.030,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.stiffness_k",
        unit: "N/m^p",
        min: 2.0e5,
        max: 8.0e7,
        default_value: 1.14e7,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.exponent_p",
        unit: "ratio",
        min: 1.45,
        max: 2.65,
        default_value: 1.90,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "mallet.damping_eta",
        unit: "s/m",
        min: 0.02,
        max: 0.85,
        default_value: 0.25,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "mallet.strike_radius_frac",
        unit: "ratio",
        min: 0.62,
        max: 0.82,
        default_value: 0.74,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "radiation.rad_tilt",
        unit: "ratio",
        min: -0.65,
        max: 1.35,
        default_value: 0.20,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "radiation.cavity_mix",
        unit: "ratio",
        min: 0.0,
        max: 0.85,
        default_value: 0.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "hall.fdn_mix",
        unit: "ratio",
        min: 0.06,
        max: 0.38,
        default_value: 0.16,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "hall.fdn_rt60_s",
        unit: "s",
        min: 0.45,
        max: 1.80,
        default_value: 0.74,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "hall.fdn_lp_hz",
        unit: "Hz",
        min: 1_200.0,
        max: 9_500.0,
        default_value: 2_800.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "hall.symp_angle",
        unit: "rad",
        min: 0.0012,
        max: 0.0055,
        default_value: 0.0026,
        log_scale: true,
    },
];

/// Complete passive SI parameter set for 4-kettle orchestral concert timpani.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimpaniPhysicalParams {
    /// Rhaouti fluid-structure air added-mass coefficient `c_air` shifting `(m,1)` to `1:1.5:2:2.46`.
    pub membrane_air_mass_coeff: f64,
    /// Wavenumber decay exponent `p_air` of baffled-kettle air added-mass loading.
    pub membrane_air_mass_exp: f64,
    /// Head flexural stiffness dispersion coefficient `B_s`.
    pub membrane_flex_stiffness: f64,
    /// Preferred `(1,1)` modal decay rate `sigma_0` (`s^-1`).
    pub membrane_sigma0_s_inv: f64,
    /// Frequency-dependent viscoelastic damping slope exponent.
    pub membrane_sigma_freq_exp: f64,
    /// Extra monopole acoustic radiation damping multiplier on axisymmetric `(0,n)` modes.
    pub membrane_mono_damp_mult: f64,
    /// Berger quartic tension stiffening multiplier.
    pub membrane_berger_scale: f64,
    /// Parabolic copper kettle air cavity compliance coupling scale.
    pub kettle_cavity_stiff_scale: f64,
    /// Kettle bottom pinhole vent acoustic resistance (`Pa * s / m^3`).
    pub kettle_vent_resistance: f64,
    /// Effective timpani mallet head mass (`kg`).
    pub mallet_mass_kg: f64,
    /// Felt/wood-core mallet Hunt-Crossley contact stiffness (`N / m^p`).
    pub mallet_stiffness_k: f64,
    /// Hunt-Crossley contact power exponent `p`.
    pub mallet_exponent_p: f64,
    /// Hunt-Crossley mallet felt loss coefficient (`s / m`).
    pub mallet_damping_eta: f64,
    /// Normalized beating spot radius `r_0 / R` (typically `~0.72`).
    pub mallet_strike_radius_frac: f64,
    /// Baffled multipole acoustic radiation spectral tilt exponent.
    pub radiation_rad_tilt: f64,
    /// Kettle monopole air pressure acoustic blend ratio.
    pub radiation_cavity_mix: f64,
    /// Shared concert hall `Fwht16` FDN wet radiation mix.
    pub hall_fdn_mix: f64,
    /// Concert hall FDN RT60 (seconds).
    pub hall_fdn_rt60_s: f64,
    /// Concert hall FDN HF absorption cutoff (Hz).
    pub hall_fdn_lp_hz: f64,
    /// Cross-kettle and concert hall Givens wave-port coupling angle at 48 kHz.
    pub hall_symp_angle: f64,
}

impl Default for TimpaniPhysicalParams {
    fn default() -> Self {
        let mut vals = [0.0_f64; TIMPANI_PARAM_COUNT];
        for (i, s) in TIMPANI_PARAM_SPECS.iter().enumerate() {
            vals[i] = s.default_value;
        }
        Self::from_slice(&vals).expect("default timpani specs are valid")
    }
}

impl TimpaniPhysicalParams {
    /// Strictly validates and decodes a parameter vector against [`TIMPANI_PARAM_SPECS`].
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        validate_bounded_params(
            theta,
            &TIMPANI_PARAM_SPECS,
            "timpani calibration parameter vector length mismatch",
        )?;
        Ok(Self {
            membrane_air_mass_coeff: theta[0],
            membrane_air_mass_exp: theta[1],
            membrane_flex_stiffness: theta[2],
            membrane_sigma0_s_inv: theta[3],
            membrane_sigma_freq_exp: theta[4],
            membrane_mono_damp_mult: theta[5],
            membrane_berger_scale: theta[6],
            kettle_cavity_stiff_scale: theta[7],
            kettle_vent_resistance: theta[8],
            mallet_mass_kg: theta[9],
            mallet_stiffness_k: theta[10],
            mallet_exponent_p: theta[11],
            mallet_damping_eta: theta[12],
            mallet_strike_radius_frac: theta[13],
            radiation_rad_tilt: theta[14],
            radiation_cavity_mix: theta[15],
            hall_fdn_mix: theta[16],
            hall_fdn_rt60_s: theta[17],
            hall_fdn_lp_hz: theta[18],
            hall_symp_angle: theta[19],
        })
    }

    /// Writes all parameters in canonical [`TIMPANI_PARAM_SPECS`] order into `out`.
    pub fn write_to_slice(&self, out: &mut [f64]) {
        let vals = self.to_array();
        let n = out.len().min(TIMPANI_PARAM_COUNT);
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Returns all parameters as a fixed-size array in [`TIMPANI_PARAM_SPECS`] order.
    pub const fn to_array(&self) -> [f64; TIMPANI_PARAM_COUNT] {
        [
            self.membrane_air_mass_coeff,
            self.membrane_air_mass_exp,
            self.membrane_flex_stiffness,
            self.membrane_sigma0_s_inv,
            self.membrane_sigma_freq_exp,
            self.membrane_mono_damp_mult,
            self.membrane_berger_scale,
            self.kettle_cavity_stiff_scale,
            self.kettle_vent_resistance,
            self.mallet_mass_kg,
            self.mallet_stiffness_k,
            self.mallet_exponent_p,
            self.mallet_damping_eta,
            self.mallet_strike_radius_frac,
            self.radiation_rad_tilt,
            self.radiation_cavity_mix,
            self.hall_fdn_mix,
            self.hall_fdn_rt60_s,
            self.hall_fdn_lp_hz,
            self.hall_symp_angle,
        ]
    }

    /// Strictly builds a [`TimpaniPhysicalParams`] from a [`PhysicalCalibrationPreset`]
    /// (rejects wrong slug, unknown keys, duplicate keys, non-finite values, and OOB values).
    pub fn from_preset(preset: &PhysicalCalibrationPreset) -> Result<Self, &'static str> {
        let mut vals = Self::default().to_array();
        merge_strict_preset_into_slice("timpani", preset, &TIMPANI_PARAM_SPECS, &mut vals)
            .map_err(|_| "strict timpani preset validation failed")?;
        Self::from_slice(&vals)
    }

    /// Loads a [`PhysicalCalibrationPreset`] JSON file from disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_preset_file(path: &Path) -> Result<Self, &'static str> {
        let text =
            std::fs::read_to_string(path).map_err(|_| "failed to read timpani preset file")?;
        let preset: PhysicalCalibrationPreset =
            serde_json::from_str(&text).map_err(|_| "failed to parse timpani preset JSON")?;
        Self::from_preset(&preset)
    }

    /// Exports these parameters as a clean-room [`PhysicalCalibrationPreset`].
    pub fn to_preset(&self) -> PhysicalCalibrationPreset {
        let vals = self.to_array();
        let params = TIMPANI_PARAM_SPECS
            .iter()
            .zip(vals)
            .map(|(s, v)| (s.name.to_string(), v))
            .collect();
        PhysicalCalibrationPreset {
            instrument: "timpani".to_string(),
            params,
            calibration_provenance: None,
        }
    }
}
