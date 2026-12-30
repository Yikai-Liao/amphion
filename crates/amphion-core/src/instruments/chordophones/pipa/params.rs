//! Pure-SI physical parameters, passive calibration bounds, and 4-string concert Pipa
//! (`A2, D3, E3, A3`) string specifications for [`super::Pipa`].
//!
//! Every calibratable parameter declares an explicit physical SI unit with zero
//! dimensionless empirical fudge multipliers (zero `GRANDFATHERED_NON_SI` debt).

use crate::instruments::chordophones::plucked::PluckedStringSpec;
use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Standard 4-string Chinese concert Pipa (`A2=45, D3=50, E3=52, A3=57`).
pub const NUM_PIPA_STRINGS: usize = 4;

/// Number of pure-SI calibratable physical parameters for [`super::Pipa`].
pub const PIPA_PARAM_COUNT: usize = 25;

/// Concert Pipa open string specifications (`L = 0.750 m`, steel-core nylon-wound strings).
pub const PIPA_STRING_SPECS: [PluckedStringSpec; NUM_PIPA_STRINGS] = [
    // 4th string (缠弦, A2 = 110.0 Hz)
    PluckedStringSpec {
        open_midi: 45,
        open_freq_hz: 110.000_000,
        open_length_m: 0.750,
        linear_mass_kg_m: 2.497e-3,
        tension_n: 68.0,
        inharm_b: 1.8e-5,
        axial_ea_n: 3_800.0,
        is_wound: true,
    },
    // 3rd string (老弦, D3 = 146.832 Hz)
    PluckedStringSpec {
        open_midi: 50,
        open_freq_hz: 146.832_384,
        open_length_m: 0.750,
        linear_mass_kg_m: 1.278e-3,
        tension_n: 62.0,
        inharm_b: 2.3e-5,
        axial_ea_n: 3_300.0,
        is_wound: true,
    },
    // 2nd string (中弦, E3 = 164.814 Hz)
    PluckedStringSpec {
        open_midi: 52,
        open_freq_hz: 164.813_778,
        open_length_m: 0.750,
        linear_mass_kg_m: 0.916e-3,
        tension_n: 56.0,
        inharm_b: 2.8e-5,
        axial_ea_n: 2_900.0,
        is_wound: true,
    },
    // 1st string (子弦, A3 = 220.0 Hz)
    PluckedStringSpec {
        open_midi: 57,
        open_freq_hz: 220.000_000,
        open_length_m: 0.750,
        linear_mass_kg_m: 0.478e-3,
        tension_n: 52.0,
        inharm_b: 3.4e-5,
        axial_ea_n: 2_500.0,
        is_wound: false,
    },
];

/// Strictly passive pure-SI calibration bounds for [`super::Pipa`].
pub const PIPA_PARAM_BOUNDS: [PhysicalParamBound; PIPA_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "nail.distance_m",
        unit: "m",
        min: 0.055,
        max: 0.190,
        default_value: 0.105,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "nail.contact_width_m",
        unit: "m",
        min: 0.0006,
        max: 0.0045,
        default_value: 0.0015,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "nail.force_min_n",
        unit: "N",
        min: 0.06,
        max: 0.35,
        default_value: 0.15,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "nail.force_max_n",
        unit: "N",
        min: 2.0,
        max: 10.5,
        default_value: 5.4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "nail.stiffness_n_m",
        unit: "N/m",
        min: 800.0,
        max: 9_500.0,
        default_value: 3_400.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "nail.damping_ns_m",
        unit: "N*s/m",
        min: 0.012,
        max: 0.25,
        default_value: 0.052,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "nail.release_time_s",
        unit: "s",
        min: 0.0006,
        max: 0.0045,
        default_value: 0.0013,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "nail.angle_rad",
        unit: "rad",
        min: 0.15,
        max: 1.25,
        default_value: 0.62,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "nail.lunzhi_damp_s_inv",
        unit: "1/s",
        min: 180.0,
        max: 3_200.0,
        default_value: 950.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.sigma0_s_inv",
        unit: "1/s",
        min: 0.45,
        max: 6.50,
        default_value: 1.85,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.sigma1_s_inv_khz",
        unit: "1/(s*kHz)",
        min: 0.30,
        max: 8.00,
        default_value: 2.20,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.hf_loss_s_inv_khz2",
        unit: "1/(s*kHz^2)",
        min: 0.05,
        max: 4.00,
        default_value: 0.45,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.release_damp_s_inv",
        unit: "1/s",
        min: 0.50,
        max: 48.0,
        default_value: 12.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.pol_detune_ratio",
        unit: "ratio",
        min: 0.0001,
        max: 0.0020,
        default_value: 0.00055,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.axial_ea_ratio",
        unit: "ratio",
        min: 0.08,
        max: 1.25,
        default_value: 0.48,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "fret.clearance_m",
        unit: "m",
        min: 0.0010,
        max: 0.0055,
        default_value: 0.0022,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "fret.stiffness_n_m",
        unit: "N/m",
        min: 8.0e4,
        max: 2.5e7,
        default_value: 2.4e6,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.lever_ratio",
        unit: "ratio",
        min: 0.30,
        max: 2.20,
        default_value: 1.05,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.cavity_volume_m3",
        unit: "m^3",
        min: 2.2e-3,
        max: 8.5e-3,
        default_value: 4.2e-3,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.t1_freq_hz",
        unit: "Hz",
        min: 340.0,
        max: 580.0,
        default_value: 440.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.top_mass_kg",
        unit: "kg",
        min: 0.055,
        max: 0.240,
        default_value: 0.105,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.q_factor",
        unit: "ratio",
        min: 3.5,
        max: 16.0,
        default_value: 6.8,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.hf_rolloff_hz",
        unit: "Hz",
        min: 2_200.0,
        max: 11_000.0,
        default_value: 5_200.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.plate_radius_m",
        unit: "m",
        min: 0.095,
        max: 0.210,
        default_value: 0.145,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "room.rt60_s",
        unit: "s",
        min: 0.10,
        max: 0.55,
        default_value: 0.28,
        log_scale: true,
    },
];

/// Complete pure-SI physical parameter struct for [`super::Pipa`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipaPhysicalParams {
    /// Nominal false-nail pluck distance from glued `复手` bridge (`m`).
    pub nail_distance_m: f64,
    /// False-nail contact edge width (`m`).
    pub nail_contact_width_m: f64,
    /// Minimum pianissimo pluck release force (`N`).
    pub nail_force_min_n: f64,
    /// Maximum fortissimo pluck release force (`N`).
    pub nail_force_max_n: f64,
    /// False-nail contact elastic stiffness (`N / m`).
    pub nail_stiffness_n_m: f64,
    /// False-nail contact viscoelastic damping (`N*s / m`).
    pub nail_damping_ns_m: f64,
    /// Nominal nail draw duration before slip release (`s`).
    pub nail_release_time_s: f64,
    /// Nominal nail pluck polarization angle (`rad`).
    pub nail_angle_rad: f64,
    /// Passive nail-touch damping rate during rapid 5-finger `轮指` (`1 / s`).
    pub nail_lunzhi_damp_s_inv: f64,
    /// String frequency-independent decay rate `sigma_0` (`1 / s`).
    pub string_sigma0_s_inv: f64,
    /// String linear frequency damping `sigma_1` (`1 / (s * kHz)`).
    pub string_sigma1_s_inv_khz: f64,
    /// String quadratic internal viscoelastic loss `sigma_2` (`1 / (s * kHz^2)`).
    pub string_hf_loss_s_inv_khz2: f64,
    /// Passive left-hand release damping rate on `note_off` (`1 / s`).
    pub string_release_damp_s_inv: f64,
    /// Horizontal-to-vertical polarization detuning (`ratio`).
    pub string_pol_detune_ratio: f64,
    /// Effective axial stretching stiffness ratio (`ratio`).
    pub string_axial_ea_ratio: f64,
    /// Tall-fret (`相/品`) vertical clearance (`m`).
    pub fret_clearance_m: f64,
    /// Tall-fret unilateral contact stiffness (`N / m`).
    pub fret_stiffness_n_m: f64,
    /// Glued `复手` bridge lever coupling (`ratio`).
    pub bridge_lever_ratio: f64,
    /// Sealed pear-wood soundbox internal air volume (`m^3`).
    pub body_cavity_volume_m3: f64,
    /// Nominal in-vacuo Wutong top-plate fundamental frequency (`Hz`).
    pub body_t1_freq_hz: f64,
    /// Effective Wutong top-plate modal mass (`kg`).
    pub body_top_mass_kg: f64,
    /// Nominal Wutong soundboard quality factor (`ratio`).
    pub body_q_factor: f64,
    /// High-frequency wood absorption cutoff (`Hz`).
    pub body_hf_rolloff_hz: f64,
    /// Effective acoustic radiator radius (`m`).
    pub body_plate_radius_m: f64,
    /// Close-mic studio room reverberation time `RT60` (`s`).
    pub room_rt60_s: f64,
}

impl Default for PipaPhysicalParams {
    fn default() -> Self {
        let d = |i: usize| PIPA_PARAM_BOUNDS[i].default_value;
        Self {
            nail_distance_m: d(0),
            nail_contact_width_m: d(1),
            nail_force_min_n: d(2),
            nail_force_max_n: d(3),
            nail_stiffness_n_m: d(4),
            nail_damping_ns_m: d(5),
            nail_release_time_s: d(6),
            nail_angle_rad: d(7),
            nail_lunzhi_damp_s_inv: d(8),
            string_sigma0_s_inv: d(9),
            string_sigma1_s_inv_khz: d(10),
            string_hf_loss_s_inv_khz2: d(11),
            string_release_damp_s_inv: d(12),
            string_pol_detune_ratio: d(13),
            string_axial_ea_ratio: d(14),
            fret_clearance_m: d(15),
            fret_stiffness_n_m: d(16),
            bridge_lever_ratio: d(17),
            body_cavity_volume_m3: d(18),
            body_t1_freq_hz: d(19),
            body_top_mass_kg: d(20),
            body_q_factor: d(21),
            body_hf_rolloff_hz: d(22),
            body_plate_radius_m: d(23),
            room_rt60_s: d(24),
        }
    }
}

impl PipaPhysicalParams {
    /// Serializes all 25 pure-SI parameters into `out`.
    pub fn write_slice(&self, out: &mut [f64]) {
        let vals = [
            self.nail_distance_m,
            self.nail_contact_width_m,
            self.nail_force_min_n,
            self.nail_force_max_n,
            self.nail_stiffness_n_m,
            self.nail_damping_ns_m,
            self.nail_release_time_s,
            self.nail_angle_rad,
            self.nail_lunzhi_damp_s_inv,
            self.string_sigma0_s_inv,
            self.string_sigma1_s_inv_khz,
            self.string_hf_loss_s_inv_khz2,
            self.string_release_damp_s_inv,
            self.string_pol_detune_ratio,
            self.string_axial_ea_ratio,
            self.fret_clearance_m,
            self.fret_stiffness_n_m,
            self.bridge_lever_ratio,
            self.body_cavity_volume_m3,
            self.body_t1_freq_hz,
            self.body_top_mass_kg,
            self.body_q_factor,
            self.body_hf_rolloff_hz,
            self.body_plate_radius_m,
            self.room_rt60_s,
        ];
        let n = out.len().min(vals.len());
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Strict validating constructor rejecting length mismatch, non-finite, or out-of-bounds values.
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        if theta.len() != PIPA_PARAM_COUNT {
            return Err("pipa physical parameter vector length mismatch");
        }
        if PIPA_PARAM_BOUNDS
            .iter()
            .zip(theta)
            .any(|(b, &v)| !b.is_valid(v))
        {
            return Err("pipa physical parameter is non-finite or outside passive bounds");
        }
        Ok(Self {
            nail_distance_m: theta[0],
            nail_contact_width_m: theta[1],
            nail_force_min_n: theta[2],
            nail_force_max_n: theta[3],
            nail_stiffness_n_m: theta[4],
            nail_damping_ns_m: theta[5],
            nail_release_time_s: theta[6],
            nail_angle_rad: theta[7],
            nail_lunzhi_damp_s_inv: theta[8],
            string_sigma0_s_inv: theta[9],
            string_sigma1_s_inv_khz: theta[10],
            string_hf_loss_s_inv_khz2: theta[11],
            string_release_damp_s_inv: theta[12],
            string_pol_detune_ratio: theta[13],
            string_axial_ea_ratio: theta[14],
            fret_clearance_m: theta[15],
            fret_stiffness_n_m: theta[16],
            bridge_lever_ratio: theta[17],
            body_cavity_volume_m3: theta[18],
            body_t1_freq_hz: theta[19],
            body_top_mass_kg: theta[20],
            body_q_factor: theta[21],
            body_hf_rolloff_hz: theta[22],
            body_plate_radius_m: theta[23],
            room_rt60_s: theta[24],
        })
    }

    /// Strictly parses a [`PhysicalCalibrationPreset`] targeting `"pipa"`.
    pub fn from_preset(preset: &PhysicalCalibrationPreset) -> Result<Self, &'static str> {
        if preset.instrument != "pipa" {
            return Err("expected a pipa physical calibration preset");
        }
        let mut theta = [0.0_f64; PIPA_PARAM_COUNT];
        Self::default().write_slice(&mut theta);
        let mut seen = [false; PIPA_PARAM_COUNT];
        for (name, val) in &preset.params {
            let idx = PIPA_PARAM_BOUNDS
                .iter()
                .position(|b| b.name == name)
                .ok_or("unrecognized pipa calibration parameter")?;
            if seen[idx] {
                return Err("duplicate pipa calibration parameter");
            }
            seen[idx] = true;
            theta[idx] = *val;
        }
        Self::from_slice(&theta)
    }
}
