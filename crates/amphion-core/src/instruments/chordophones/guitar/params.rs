//! Physical SI parameter definitions, passive bounds, and 6-string classical nylon specs.

use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Number of classical guitar strings (`E2, A2, D3, G3, B3, E4`).
pub const NUM_GUITAR_STRINGS: usize = 6;

/// Number of calibratable SI physical parameters for [`super::ClassicalGuitar`].
pub const GUITAR_PARAM_COUNT: usize = 24;

/// Open classical guitar string SI specification (concert Pro-Arte nylon + silver-wound bass).
#[derive(Clone, Copy, Debug)]
pub struct GuitarStringSpec {
    /// Open MIDI note (`40=E2, 45=A2, 50=D3, 55=G3, 59=B3, 64=E4`).
    pub open_midi: u8,
    /// Open fundamental frequency in hertz.
    pub open_freq_hz: f64,
    /// Standard concert classical scale length (`0.650 m`).
    pub open_length_m: f64,
    /// Linear mass density `mu` (`kg / m`).
    pub linear_mass_kg_m: f64,
    /// Nominal tension `T_0` (`N`).
    pub tension_n: f64,
    /// Open-string bending inharmonicity coefficient `B`.
    pub inharm_b: f64,
    /// Effective axial stiffness `E * A` (`N`) for Kirchhoff-Carrier tension modulation.
    pub axial_ea_n: f64,
    /// True for silver-plated copper-wound nylon bass strings (`E2, A2, D3`).
    pub is_wound_bass: bool,
}

/// Verified SI physical specifications for standard concert classical guitar strings.
pub const GUITAR_STRING_SPECS: [GuitarStringSpec; NUM_GUITAR_STRINGS] = [
    GuitarStringSpec {
        open_midi: 40,
        open_freq_hz: 82.406_889,
        open_length_m: 0.650,
        linear_mass_kg_m: 6.18e-3,
        tension_n: 70.6,
        inharm_b: 0.85e-5,
        axial_ea_n: 3_600.0,
        is_wound_bass: true,
    },
    GuitarStringSpec {
        open_midi: 45,
        open_freq_hz: 110.000_000,
        open_length_m: 0.650,
        linear_mass_kg_m: 3.74e-3,
        tension_n: 76.2,
        inharm_b: 1.15e-5,
        axial_ea_n: 3_200.0,
        is_wound_bass: true,
    },
    GuitarStringSpec {
        open_midi: 50,
        open_freq_hz: 146.832_384,
        open_length_m: 0.650,
        linear_mass_kg_m: 2.13e-3,
        tension_n: 77.3,
        inharm_b: 1.55e-5,
        axial_ea_n: 2_800.0,
        is_wound_bass: true,
    },
    GuitarStringSpec {
        open_midi: 55,
        open_freq_hz: 195.997_718,
        open_length_m: 0.650,
        linear_mass_kg_m: 0.94e-3,
        tension_n: 61.0,
        inharm_b: 1.40e-5,
        axial_ea_n: 2_450.0,
        is_wound_bass: false,
    },
    GuitarStringSpec {
        open_midi: 59,
        open_freq_hz: 246.941_651,
        open_length_m: 0.650,
        linear_mass_kg_m: 0.61e-3,
        tension_n: 62.6,
        inharm_b: 1.80e-5,
        axial_ea_n: 2_100.0,
        is_wound_bass: false,
    },
    GuitarStringSpec {
        open_midi: 64,
        open_freq_hz: 329.627_557,
        open_length_m: 0.650,
        linear_mass_kg_m: 0.44e-3,
        tension_n: 80.5,
        inharm_b: 2.20e-5,
        axial_ea_n: 1_900.0,
        is_wound_bass: false,
    },
];

/// Strictly passive SI parameter bounds for lightweight calibration of [`super::ClassicalGuitar`].
pub const GUITAR_PARAM_BOUNDS: [PhysicalParamBound; GUITAR_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "pluck.position_beta",
        unit: "ratio",
        min: 0.09,
        max: 0.30,
        default_value: 0.175,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.stiffness_k",
        unit: "N/m",
        min: 600.0,
        max: 12_000.0,
        default_value: 3_600.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.damping_c",
        unit: "N*s/m",
        min: 0.006,
        max: 0.30,
        default_value: 0.040,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.slip_max_n",
        unit: "N",
        min: 0.45,
        max: 6.50,
        default_value: 2.40,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.vel_gamma",
        unit: "ratio",
        min: 0.70,
        max: 2.40,
        default_value: 1.25,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.nail_click",
        unit: "ratio",
        min: 0.0,
        max: 0.35,
        default_value: 0.02,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.angle_apoyando",
        unit: "rad",
        min: 0.15,
        max: 1.20,
        default_value: 0.46,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.angle_tirando",
        unit: "rad",
        min: 0.25,
        max: 1.35,
        default_value: 0.78,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "string.damping_scale",
        unit: "ratio",
        min: 0.45,
        max: 3.50,
        default_value: 1.55,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.hf_loss_scale",
        unit: "ratio",
        min: 0.12,
        max: 3.50,
        default_value: 0.55,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.pol_detune",
        unit: "ratio",
        min: 0.0002,
        max: 0.0050,
        default_value: 0.0008,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.sav_alpha_scale",
        unit: "ratio",
        min: 0.05,
        max: 3.50,
        default_value: 0.45,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "fret.clearance_mm",
        unit: "mm",
        min: 1.50,
        max: 4.50,
        default_value: 2.50,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "fret.stiffness_k",
        unit: "N/m",
        min: 5.0e4,
        max: 2.5e7,
        default_value: 1.2e6,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.coupling_kappa",
        unit: "N*s/m",
        min: 4.0,
        max: 80.0,
        default_value: 20.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.a0_freq_hz",
        unit: "Hz",
        min: 82.0,
        max: 118.0,
        default_value: 97.5,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.t1_freq_hz",
        unit: "Hz",
        min: 170.0,
        max: 225.0,
        default_value: 196.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.back_freq_hz",
        unit: "Hz",
        min: 205.0,
        max: 290.0,
        default_value: 244.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.damping_scale",
        unit: "ratio",
        min: 0.35,
        max: 2.60,
        default_value: 0.95,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.mid_sculpt",
        unit: "ratio",
        min: 0.40,
        max: 3.20,
        default_value: 1.65,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.spruce_sheen",
        unit: "ratio",
        min: 0.12,
        max: 4.00,
        default_value: 1.35,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.rad_mix",
        unit: "ratio",
        min: 0.10,
        max: 4.00,
        default_value: 0.72,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_rt60_s",
        unit: "s",
        min: 0.18,
        max: 0.90,
        default_value: 0.42,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_wet",
        unit: "ratio",
        min: 0.02,
        max: 0.24,
        default_value: 0.12,
        log_scale: false,
    },
];

/// Calibratable physical SI parameters for [`super::ClassicalGuitar`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuitarPhysicalParams {
    /// Nominal relative pluck distance from saddle `beta`.
    pub pluck_position_beta: f64,
    /// Viscoelastic fingertip+nail compliance stiffness (`N / m`).
    pub pluck_stiffness_k: f64,
    /// Fingertip flesh damping (`N * s / m`).
    pub pluck_damping_c: f64,
    /// Fortissimo tangential slip-release force threshold (`N`).
    pub pluck_slip_max_n: f64,
    /// Velocity-to-pluck-force dynamic response exponent.
    pub pluck_vel_gamma: f64,
    /// Physical nail-release spruce transient intensity.
    pub pluck_nail_click: f64,
    /// Thumb/bass *apoyando* pluck angle relative to top-plate normal (`rad`).
    pub pluck_angle_apoyando: f64,
    /// Finger/treble *tirando* pluck angle relative to top-plate normal (`rad`).
    pub pluck_angle_tirando: f64,
    /// Global nylon string damping scale.
    pub string_damping_scale: f64,
    /// Internal viscoelastic high-frequency nylon loss scale.
    pub string_hf_loss_scale: f64,
    /// Vertical-to-horizontal bridge termination detuning ratio.
    pub string_pol_detune: f64,
    /// Kirchhoff-Carrier quartic stretching stiffness scale.
    pub string_sav_alpha_scale: f64,
    /// Downstream buzz-fret clearance (`mm`).
    pub fret_clearance_mm: f64,
    /// Unilateral fret contact stiffness (`N / m`).
    pub fret_stiffness_k: f64,
    /// Bidirectional saddle-to-top-plate Dirac coupling (`N * s / m`).
    pub bridge_coupling_kappa: f64,
    /// Helmholtz soundhole resonance target `A_0` (`Hz`).
    pub body_a0_freq_hz: f64,
    /// Spruce top-plate fundamental monopole `T(1,1)` frequency (`Hz`).
    pub body_t1_freq_hz: f64,
    /// Rosewood back-plate fundamental `B(1,1)` frequency (`Hz`).
    pub body_back_freq_hz: f64,
    /// Spruce/rosewood body modal damping scale.
    pub body_damping_scale: f64,
    /// Mid-band (`500..1000 Hz`) spruce dipole radiation balance.
    pub body_mid_sculpt: f64,
    /// Upper spruce plate (`1.6..11 kHz`) treble radiation weight.
    pub body_spruce_sheen: f64,
    /// Soundhole Helmholtz monopole radiation mix.
    pub cavity_rad_mix: f64,
    /// Concert-room unitary FDN RT60 (`s`).
    pub room_fdn_rt60_s: f64,
    /// Concert-room stereo FDN wet mix.
    pub room_fdn_wet: f64,
}

impl Default for GuitarPhysicalParams {
    fn default() -> Self {
        let mut vals = [0.0_f64; GUITAR_PARAM_COUNT];
        for (dst, spec) in vals.iter_mut().zip(&GUITAR_PARAM_BOUNDS) {
            *dst = spec.default_value;
        }
        Self::from_slice(&vals).expect("default guitar params inside bounds")
    }
}

impl GuitarPhysicalParams {
    /// Decodes a parameter vector strictly clamped to [`GUITAR_PARAM_BOUNDS`].
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        if theta.len() != GUITAR_PARAM_COUNT {
            return Err("guitar calibration parameter vector length mismatch");
        }
        let s = |i: usize| GUITAR_PARAM_BOUNDS[i].sanitize(theta[i]);
        Ok(Self {
            pluck_position_beta: s(0),
            pluck_stiffness_k: s(1),
            pluck_damping_c: s(2),
            pluck_slip_max_n: s(3),
            pluck_vel_gamma: s(4),
            pluck_nail_click: s(5),
            pluck_angle_apoyando: s(6),
            pluck_angle_tirando: s(7),
            string_damping_scale: s(8),
            string_hf_loss_scale: s(9),
            string_pol_detune: s(10),
            string_sav_alpha_scale: s(11),
            fret_clearance_mm: s(12),
            fret_stiffness_k: s(13),
            bridge_coupling_kappa: s(14),
            body_a0_freq_hz: s(15),
            body_t1_freq_hz: s(16),
            body_back_freq_hz: s(17),
            body_damping_scale: s(18),
            body_mid_sculpt: s(19),
            body_spruce_sheen: s(20),
            cavity_rad_mix: s(21),
            room_fdn_rt60_s: s(22),
            room_fdn_wet: s(23),
        })
    }

    /// Exports current SI parameters into `out` (`out.len() >= GUITAR_PARAM_COUNT`).
    pub fn write_slice(&self, out: &mut [f64]) {
        let vals = [
            self.pluck_position_beta,
            self.pluck_stiffness_k,
            self.pluck_damping_c,
            self.pluck_slip_max_n,
            self.pluck_vel_gamma,
            self.pluck_nail_click,
            self.pluck_angle_apoyando,
            self.pluck_angle_tirando,
            self.string_damping_scale,
            self.string_hf_loss_scale,
            self.string_pol_detune,
            self.string_sav_alpha_scale,
            self.fret_clearance_mm,
            self.fret_stiffness_k,
            self.bridge_coupling_kappa,
            self.body_a0_freq_hz,
            self.body_t1_freq_hz,
            self.body_back_freq_hz,
            self.body_damping_scale,
            self.body_mid_sculpt,
            self.body_spruce_sheen,
            self.cavity_rad_mix,
            self.room_fdn_rt60_s,
            self.room_fdn_wet,
        ];
        let n = out.len().min(GUITAR_PARAM_COUNT);
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Applies a [`PhysicalCalibrationPreset`] by parameter name, preserving defaults for omitted keys.
    pub fn from_preset(preset: &PhysicalCalibrationPreset) -> Result<Self, &'static str> {
        let mut theta = [0.0_f64; GUITAR_PARAM_COUNT];
        Self::default().write_slice(&mut theta);
        for (name, val) in &preset.params {
            if let Some(idx) = GUITAR_PARAM_BOUNDS.iter().position(|b| b.name == name) {
                theta[idx] = GUITAR_PARAM_BOUNDS[idx].sanitize(*val);
            }
        }
        Self::from_slice(&theta)
    }
}
