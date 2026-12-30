//! Pure-SI physical parameters, passive calibration bounds, and 21-string concert D-major
//! pentatonic string specifications for [`super::Guzheng`].
//!
//! Every calibratable parameter declares an explicit physical SI unit and avoids all
//! dimensionless empirical fudge multipliers (zero `GRANDFATHERED_NON_SI` debt).

use crate::instruments::chordophones::plucked::PluckedStringSpec;
use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Standard concert 21-string Chinese Guzheng (`D2..D6`, D-major pentatonic).
pub const NUM_GUZHENG_STRINGS: usize = 21;

/// Number of pure-SI calibratable physical parameters for [`super::Guzheng`].
pub const GUZHENG_PARAM_COUNT: usize = 25;

/// Concert D-major pentatonic open MIDI pitches (`D2, E2, F#2, A2, B2, ..., D6`).
pub const GUZHENG_OPEN_MIDIS: [u8; NUM_GUZHENG_STRINGS] = [
    38, 40, 42, 45, 47, // D2..B2 (bass wound steel-core)
    50, 52, 54, 57, 59, // D3..B3 (low-mid wound)
    62, 64, 66, 69, 71, // D4..B4 (mid)
    74, 76, 78, 81, 83, // D5..B5 (upper-mid)
    86, // D6 (top treble)
];

/// Builds verified SI string specifications for a concert 1.63 m S-curved 21-string Guzheng
/// (steel-core nylon-wound strings over movable `雁柱` bridges, `L = 1.18 m .. 0.24 m`).
pub fn build_guzheng_string_specs() -> [PluckedStringSpec; NUM_GUZHENG_STRINGS] {
    core::array::from_fn(|i| {
        let u = i as f64 / (NUM_GUZHENG_STRINGS - 1) as f64;
        let open_midi = GUZHENG_OPEN_MIDIS[i];
        let open_freq_hz = 440.0 * 2.0_f64.powf((f64::from(open_midi) - 69.0) / 12.0);
        // S-curved bridge layout along 1.63 m Paulownia soundboard: 1.18 m (D2) -> 0.24 m (D6).
        let open_length_m = 1.18 * (0.24 / 1.18_f64).powf(u.powf(1.06));
        // Concert steel-core nylon-wound tension tapers gently from ~112 N (D2) to ~58 N (D6).
        let tension_n = 112.0 - 54.0 * u;
        let c_wave = 2.0 * open_length_m * open_freq_hz;
        let linear_mass_kg_m = tension_n / (c_wave * c_wave);
        // Steel core bending inharmonicity grows slightly on short high strings.
        let inharm_b = 1.2e-5 * (5.2_f64).powf(u);
        // Steel-core axial stiffness EA (N): higher on thick bass strings, ~1850 N on top D6.
        let axial_ea_n = 4_400.0 - 2_550.0 * u;
        PluckedStringSpec {
            open_midi,
            open_freq_hz,
            open_length_m,
            linear_mass_kg_m,
            tension_n,
            inharm_b,
            axial_ea_n,
            is_wound: i < 14,
        }
    })
}

/// Strictly passive pure-SI calibration bounds for [`super::Guzheng`].
pub const GUZHENG_PARAM_BOUNDS: [PhysicalParamBound; GUZHENG_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "pick.distance_ratio",
        unit: "ratio",
        min: 0.08,
        max: 0.28,
        default_value: 0.145,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pick.contact_width_m",
        unit: "m",
        min: 0.0008,
        max: 0.0065,
        default_value: 0.0022,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pick.force_min_n",
        unit: "N",
        min: 0.06,
        max: 0.35,
        default_value: 0.14,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pick.force_max_n",
        unit: "N",
        min: 2.0,
        max: 11.0,
        default_value: 5.2,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pick.stiffness_n_m",
        unit: "N/m",
        min: 600.0,
        max: 7_500.0,
        default_value: 2_400.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pick.damping_ns_m",
        unit: "N*s/m",
        min: 0.015,
        max: 0.30,
        default_value: 0.065,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pick.release_time_s",
        unit: "s",
        min: 0.0008,
        max: 0.0055,
        default_value: 0.0018,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pick.angle_rad",
        unit: "rad",
        min: 0.15,
        max: 1.25,
        default_value: 0.58,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pick.yaozhi_damp_s_inv",
        unit: "1/s",
        min: 120.0,
        max: 2_400.0,
        default_value: 620.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.sigma0_s_inv",
        unit: "1/s",
        min: 0.18,
        max: 2.20,
        default_value: 0.52,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.sigma1_s_inv_khz",
        unit: "1/(s*kHz)",
        min: 0.15,
        max: 4.50,
        default_value: 0.95,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.hf_loss_s_inv_khz2",
        unit: "1/(s*kHz^2)",
        min: 0.03,
        max: 2.40,
        default_value: 0.24,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.release_damp_s_inv",
        unit: "1/s",
        min: 0.05,
        max: 12.0,
        default_value: 0.85,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.pol_detune_ratio",
        unit: "ratio",
        min: 0.0001,
        max: 0.0018,
        default_value: 0.00045,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.axial_ea_ratio",
        unit: "ratio",
        min: 0.08,
        max: 1.20,
        default_value: 0.42,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.lever_ratio",
        unit: "ratio",
        min: 0.25,
        max: 1.80,
        default_value: 0.82,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.treble_coupling_ratio",
        unit: "ratio",
        min: 0.45,
        max: 2.20,
        default_value: 1.15,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.a0_freq_hz",
        unit: "Hz",
        min: 72.0,
        max: 118.0,
        default_value: 88.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.t1_freq_hz",
        unit: "Hz",
        min: 110.0,
        max: 220.0,
        default_value: 148.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.top_mass_kg",
        unit: "kg",
        min: 0.14,
        max: 0.65,
        default_value: 0.26,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.q_factor",
        unit: "ratio",
        min: 4.5,
        max: 22.0,
        default_value: 9.5,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.hf_rolloff_hz",
        unit: "Hz",
        min: 1_800.0,
        max: 10_000.0,
        default_value: 4_400.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.plate_radius_m",
        unit: "m",
        min: 0.12,
        max: 0.34,
        default_value: 0.21,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.mic_distance_m",
        unit: "m",
        min: 0.28,
        max: 1.50,
        default_value: 0.62,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.rt60_s",
        unit: "s",
        min: 0.14,
        max: 0.65,
        default_value: 0.36,
        log_scale: true,
    },
];

/// Complete pure-SI physical parameter struct for [`super::Guzheng`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuzhengPhysicalParams {
    /// Normalized pick contact position from `岳山` (`ratio`).
    pub pick_distance_ratio: f64,
    /// Tortoiseshell/keratin pick contact width (`m`).
    pub pick_contact_width_m: f64,
    /// Minimum pianissimo pluck release force (`N`).
    pub pick_force_min_n: f64,
    /// Maximum fortissimo pluck release force (`N`).
    pub pick_force_max_n: f64,
    /// Pick contact elastic stiffness (`N / m`).
    pub pick_stiffness_n_m: f64,
    /// Pick contact viscoelastic damping (`N*s / m`).
    pub pick_damping_ns_m: f64,
    /// Nominal pick draw duration before slip release (`s`).
    pub pick_release_time_s: f64,
    /// Pick pluck polarization angle (`rad`).
    pub pick_angle_rad: f64,
    /// Passive pick-touch damping rate during rapid `摇指` re-plucks (`1 / s`).
    pub pick_yaozhi_damp_s_inv: f64,
    /// String frequency-independent decay rate `sigma_0` (`1 / s`).
    pub string_sigma0_s_inv: f64,
    /// String linear frequency damping `sigma_1` (`1 / (s * kHz)`).
    pub string_sigma1_s_inv_khz: f64,
    /// String quadratic internal viscoelastic loss `sigma_2` (`1 / (s * kHz^2)`).
    pub string_hf_loss_s_inv_khz2: f64,
    /// Passive release damping rate on `note_off` (`1 / s`).
    pub string_release_damp_s_inv: f64,
    /// Horizontal-to-vertical polarization detuning (`ratio`).
    pub string_pol_detune_ratio: f64,
    /// Effective axial stretching stiffness ratio (`ratio`).
    pub string_axial_ea_ratio: f64,
    /// Movable `雁柱` bridge lever coupling (`ratio`).
    pub bridge_lever_ratio: f64,
    /// Treble bridge-zone coupling factor (`ratio`).
    pub bridge_treble_coupling_ratio: f64,
    /// Bottom soundhole Helmholtz frequency `A_0` (`Hz`).
    pub body_a0_freq_hz: f64,
    /// Primary arched Paulownia top-plate resonance `T(1,1)` (`Hz`).
    pub body_t1_freq_hz: f64,
    /// Effective Paulownia top-plate modal mass (`kg`).
    pub body_top_mass_kg: f64,
    /// Nominal Paulownia soundboard quality factor (`ratio`).
    pub body_q_factor: f64,
    /// High-frequency wood absorption cutoff (`Hz`).
    pub body_hf_rolloff_hz: f64,
    /// Effective acoustic radiator radius (`m`).
    pub body_plate_radius_m: f64,
    /// Close-mic studio observation distance (`m`).
    pub body_mic_distance_m: f64,
    /// Close-mic studio room reverberation time `RT60` (`s`).
    pub room_rt60_s: f64,
}

impl Default for GuzhengPhysicalParams {
    fn default() -> Self {
        let d = |i: usize| GUZHENG_PARAM_BOUNDS[i].default_value;
        Self {
            pick_distance_ratio: d(0),
            pick_contact_width_m: d(1),
            pick_force_min_n: d(2),
            pick_force_max_n: d(3),
            pick_stiffness_n_m: d(4),
            pick_damping_ns_m: d(5),
            pick_release_time_s: d(6),
            pick_angle_rad: d(7),
            pick_yaozhi_damp_s_inv: d(8),
            string_sigma0_s_inv: d(9),
            string_sigma1_s_inv_khz: d(10),
            string_hf_loss_s_inv_khz2: d(11),
            string_release_damp_s_inv: d(12),
            string_pol_detune_ratio: d(13),
            string_axial_ea_ratio: d(14),
            bridge_lever_ratio: d(15),
            bridge_treble_coupling_ratio: d(16),
            body_a0_freq_hz: d(17),
            body_t1_freq_hz: d(18),
            body_top_mass_kg: d(19),
            body_q_factor: d(20),
            body_hf_rolloff_hz: d(21),
            body_plate_radius_m: d(22),
            body_mic_distance_m: d(23),
            room_rt60_s: d(24),
        }
    }
}

impl GuzhengPhysicalParams {
    /// Serializes all 25 pure-SI parameters into `out`.
    pub fn write_slice(&self, out: &mut [f64]) {
        let vals = [
            self.pick_distance_ratio,
            self.pick_contact_width_m,
            self.pick_force_min_n,
            self.pick_force_max_n,
            self.pick_stiffness_n_m,
            self.pick_damping_ns_m,
            self.pick_release_time_s,
            self.pick_angle_rad,
            self.pick_yaozhi_damp_s_inv,
            self.string_sigma0_s_inv,
            self.string_sigma1_s_inv_khz,
            self.string_hf_loss_s_inv_khz2,
            self.string_release_damp_s_inv,
            self.string_pol_detune_ratio,
            self.string_axial_ea_ratio,
            self.bridge_lever_ratio,
            self.bridge_treble_coupling_ratio,
            self.body_a0_freq_hz,
            self.body_t1_freq_hz,
            self.body_top_mass_kg,
            self.body_q_factor,
            self.body_hf_rolloff_hz,
            self.body_plate_radius_m,
            self.body_mic_distance_m,
            self.room_rt60_s,
        ];
        let n = out.len().min(vals.len());
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Strict validating constructor rejecting length mismatch, non-finite, or out-of-bounds values.
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        if theta.len() != GUZHENG_PARAM_COUNT {
            return Err("guzheng physical parameter vector length mismatch");
        }
        if GUZHENG_PARAM_BOUNDS
            .iter()
            .zip(theta)
            .any(|(b, &v)| !b.is_valid(v))
        {
            return Err("guzheng physical parameter is non-finite or outside passive bounds");
        }
        Ok(Self {
            pick_distance_ratio: theta[0],
            pick_contact_width_m: theta[1],
            pick_force_min_n: theta[2],
            pick_force_max_n: theta[3],
            pick_stiffness_n_m: theta[4],
            pick_damping_ns_m: theta[5],
            pick_release_time_s: theta[6],
            pick_angle_rad: theta[7],
            pick_yaozhi_damp_s_inv: theta[8],
            string_sigma0_s_inv: theta[9],
            string_sigma1_s_inv_khz: theta[10],
            string_hf_loss_s_inv_khz2: theta[11],
            string_release_damp_s_inv: theta[12],
            string_pol_detune_ratio: theta[13],
            string_axial_ea_ratio: theta[14],
            bridge_lever_ratio: theta[15],
            bridge_treble_coupling_ratio: theta[16],
            body_a0_freq_hz: theta[17],
            body_t1_freq_hz: theta[18],
            body_top_mass_kg: theta[19],
            body_q_factor: theta[20],
            body_hf_rolloff_hz: theta[21],
            body_plate_radius_m: theta[22],
            body_mic_distance_m: theta[23],
            room_rt60_s: theta[24],
        })
    }

    /// Strictly parses a [`PhysicalCalibrationPreset`] targeting `"guzheng"`.
    pub fn from_preset(preset: &PhysicalCalibrationPreset) -> Result<Self, &'static str> {
        if preset.instrument != "guzheng" {
            return Err("expected a guzheng physical calibration preset");
        }
        let mut theta = [0.0_f64; GUZHENG_PARAM_COUNT];
        Self::default().write_slice(&mut theta);
        let mut seen = [false; GUZHENG_PARAM_COUNT];
        for (name, val) in &preset.params {
            let idx = GUZHENG_PARAM_BOUNDS
                .iter()
                .position(|b| b.name == name)
                .ok_or("unrecognized guzheng calibration parameter")?;
            if seen[idx] {
                return Err("duplicate guzheng calibration parameter");
            }
            seen[idx] = true;
            theta[idx] = *val;
        }
        Self::from_slice(&theta)
    }
}
