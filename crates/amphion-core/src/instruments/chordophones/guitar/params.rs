//! Physical SI parameter definitions, passive bounds, and 6-string classical nylon specs.
//!
//! All calibratable parameters are strictly grounded in SI physical units (meters, Newtons,
//! seconds, kilograms, hertz, radians) with zero dimensionless curve exponents or static EQ
//! proxies.

use crate::instruments::registry::{merge_strict_preset_into_slice, validate_bounded_params};
use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Number of classical guitar strings (`E2, A2, D3, G3, B3, E4`).
pub const NUM_GUITAR_STRINGS: usize = 6;

/// Number of calibratable SI physical parameters for [`super::ClassicalGuitar`].
pub const GUITAR_PARAM_COUNT: usize = 36;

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

/// Strictly passive SI parameter bounds for calibration of [`super::ClassicalGuitar`].
///
/// Ranges follow Torres / Christensen & Vistisen (1980) / Pavlidou & Richardson (1995) /
/// Woodhouse (2004) SI concert classical guitar measurements and close-mic studio presence
/// (`room.fdn_rt60_s <= 0.45 s`, `room.fdn_wet <= 0.14`).
pub const GUITAR_PARAM_BOUNDS: [PhysicalParamBound; GUITAR_PARAM_COUNT] = [
    PhysicalParamBound {
        name: "pluck.distance_m",
        unit: "m",
        min: 0.130,
        max: 0.285,
        default_value: 0.210,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.vel_shift_m",
        unit: "m",
        min: 0.000,
        max: 0.045,
        default_value: 0.014,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.flesh_width_m",
        unit: "m",
        min: 0.0025,
        max: 0.0160,
        default_value: 0.0058,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.nail_width_m",
        unit: "m",
        min: 0.0008,
        max: 0.0065,
        default_value: 0.0022,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.force_min_n",
        unit: "N",
        min: 0.06,
        max: 0.25,
        default_value: 0.12,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.force_max_n",
        unit: "N",
        min: 2.20,
        max: 9.00,
        default_value: 5.20,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.stiffness_k",
        unit: "N/m",
        min: 400.0,
        max: 4_500.0,
        default_value: 1_500.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.damping_c",
        unit: "N*s/m",
        min: 0.02,
        max: 0.35,
        default_value: 0.09,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.release_time_s",
        unit: "s",
        min: 0.0008,
        max: 0.0065,
        default_value: 0.0020,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.angle_apoyando",
        unit: "rad",
        min: 0.15,
        max: 1.25,
        default_value: 0.85,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.angle_tirando",
        unit: "rad",
        min: 0.15,
        max: 1.25,
        default_value: 0.35,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "string.damping_scale",
        unit: "ratio",
        min: 0.60,
        max: 3.50,
        default_value: 2.20,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.hf_loss_scale",
        unit: "ratio",
        min: 0.25,
        max: 4.50,
        default_value: 1.65,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.release_mute_s_inv",
        unit: "1/s",
        min: 0.5,
        max: 45.0,
        default_value: 28.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.pol_detune",
        unit: "ratio",
        min: 0.0001,
        max: 0.0012,
        default_value: 0.00035,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "string.sav_alpha_scale",
        unit: "ratio",
        min: 0.05,
        max: 1.00,
        default_value: 0.35,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "fret.clearance_mm",
        unit: "mm",
        min: 2.40,
        max: 5.00,
        default_value: 3.20,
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
        name: "bridge.lever_ratio",
        unit: "ratio",
        min: 0.35,
        max: 1.35,
        default_value: 0.90,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.a0_freq_hz",
        unit: "Hz",
        min: 92.0,
        max: 108.0,
        default_value: 101.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.t1_freq_hz",
        unit: "Hz",
        min: 185.0,
        max: 238.0,
        default_value: 212.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.back_freq_hz",
        unit: "Hz",
        min: 220.0,
        max: 300.0,
        default_value: 256.0,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.top_mass_kg",
        unit: "kg",
        min: 0.095,
        max: 0.220,
        default_value: 0.115,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.damping_scale",
        unit: "ratio",
        min: 0.65,
        max: 2.60,
        default_value: 1.35,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.plate_radius_m",
        unit: "m",
        min: 0.120,
        max: 0.240,
        default_value: 0.175,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "body.mic_distance_m",
        unit: "m",
        min: 0.25,
        max: 1.50,
        default_value: 0.55,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "body.hf_rolloff_hz",
        unit: "Hz",
        min: 2_000.0,
        max: 12_000.0,
        default_value: 7_500.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.rad_mix",
        unit: "ratio",
        min: 0.25,
        max: 1.80,
        default_value: 1.05,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_rt60_s",
        unit: "s",
        min: 0.12,
        max: 0.45,
        default_value: 0.24,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "room.fdn_wet",
        unit: "ratio",
        min: 0.005,
        max: 0.140,
        default_value: 0.045,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.tip_radius_m",
        unit: "m",
        min: 1.5e-4,
        max: 2.2e-3,
        default_value: 6.5e-4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.tip_mass_kg",
        unit: "kg",
        min: 1.5e-4,
        max: 3.0e-3,
        default_value: 9.0e-4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "pluck.bevel_angle_rad",
        unit: "rad",
        min: 0.35,
        max: 1.15,
        default_value: 0.78,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.friction_mu_kinetic",
        unit: "ratio",
        min: 0.08,
        max: 0.70,
        default_value: 0.34,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.friction_delta_mu",
        unit: "ratio",
        min: 0.0,
        max: 0.45,
        default_value: 0.16,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "pluck.youngs_modulus_pa",
        unit: "Pa",
        min: 3.0e7,
        max: 5.0e9,
        default_value: 4.0e8,
        log_scale: true,
    },
];

/// Calibratable physical SI parameters for [`super::ClassicalGuitar`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuitarPhysicalParams {
    /// Physical right-hand plucking distance from the bone saddle (`m`).
    pub pluck_distance_m: f64,
    /// Velocity-coupled right-hand bridge-ward shift at fortissimo vs pianissimo (`m`).
    pub pluck_vel_shift_m: f64,
    /// Fingertip flesh pad contact patch radius (`m`).
    pub pluck_flesh_width_m: f64,
    /// Fingernail release-ramp contact width (`m`).
    pub pluck_nail_width_m: f64,
    /// Pianissimo static pluck release force (`N`).
    pub pluck_force_min_n: f64,
    /// Fortissimo static pluck release force (`N`).
    pub pluck_force_max_n: f64,
    /// Viscoelastic fingertip+nail compliance stiffness (`N / m`).
    pub pluck_stiffness_k: f64,
    /// Fingertip flesh damping (`N * s / m`).
    pub pluck_damping_c: f64,
    /// Fingertip-to-nail slip release ramp duration (`s`).
    pub pluck_release_time_s: f64,
    /// Thumb/bass *apoyando* pluck angle relative to top-plate normal (`rad`).
    pub pluck_angle_apoyando: f64,
    /// Finger/treble *tirando* pluck angle relative to top-plate normal (`rad`).
    pub pluck_angle_tirando: f64,
    /// Global nylon/wound string air & support damping scale.
    pub string_damping_scale: f64,
    /// Internal viscoelastic high-frequency nylon loss scale.
    pub string_hf_loss_scale: f64,
    /// Finger-lift / right-hand planting passive contact damping rate (`s^-1`).
    pub string_release_mute_s_inv: f64,
    /// Vertical-to-horizontal bridge termination detuning ratio.
    pub string_pol_detune: f64,
    /// Kirchhoff-Carrier quartic stretching stiffness scale.
    pub string_sav_alpha_scale: f64,
    /// Downstream buzz-fret clearance (`mm`).
    pub fret_clearance_mm: f64,
    /// Unilateral fret contact stiffness (`N / m`).
    pub fret_stiffness_k: f64,
    /// Saddle-to-top-plate mechanical lever ratio for monolithic Schur bridge coupling.
    pub bridge_lever_ratio: f64,
    /// Coupled Helmholtz soundhole resonance target `A_0` (`Hz`).
    pub body_a0_freq_hz: f64,
    /// Spruce top-plate fundamental monopole `T(1,1)` frequency (`Hz`).
    pub body_t1_freq_hz: f64,
    /// Rosewood back-plate fundamental `B(1,1)` frequency (`Hz`).
    pub body_back_freq_hz: f64,
    /// Effective modal mass of the fan-braced spruce top plate (`kg`).
    pub body_top_mass_kg: f64,
    /// Spruce/rosewood body modal damping scale.
    pub body_damping_scale: f64,
    /// Effective lower-bout acoustic radiator radius (`m`) for 3D Rayleigh radiation.
    pub body_plate_radius_m: f64,
    /// Finite close-mic observation distance (`m`) for 3D Rayleigh radiation.
    pub body_mic_distance_m: f64,
    /// Spruce plate bending-wave viscoelastic HF radiation cutoff (`Hz`).
    pub body_hf_rolloff_hz: f64,
    /// Soundhole Helmholtz monopole volume-velocity radiation mix.
    pub cavity_rad_mix: f64,
    /// Close-mic studio unitary FDN RT60 (`s`).
    pub room_fdn_rt60_s: f64,
    /// Close-mic studio stereo FDN wet radiation weight.
    pub room_fdn_wet: f64,
    /// Physical curved fingertip/nail cross-sectional nose radius `R_tip` (`m`).
    pub pluck_tip_radius_m: f64,
    /// Effective fingertip/nail modal mass (`kg`).
    pub pluck_tip_mass_kg: f64,
    /// Physical nail bevel/presentation rake angle relative to `e_perp` (`rad`).
    pub pluck_bevel_angle_rad: f64,
    /// Kinetic Coulomb friction coefficient `mu_k`.
    pub pluck_friction_mu_kinetic: f64,
    /// Static-minus-kinetic Stribeck friction excess `mu_s - mu_k >= 0`.
    pub pluck_friction_delta_mu: f64,
    /// Effective fingertip/nail Young's modulus `E` (`Pa`) for Hertzian contact stiffness.
    pub pluck_youngs_modulus_pa: f64,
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
    /// Strictly validates and decodes a parameter vector against [`GUITAR_PARAM_BOUNDS`] and
    /// cross-parameter pluck-force invariants.
    pub fn from_slice(theta: &[f64]) -> Result<Self, &'static str> {
        validate_bounded_params(
            theta,
            &GUITAR_PARAM_BOUNDS,
            "guitar calibration parameter vector length mismatch",
        )?;
        let force_min = theta[4];
        let force_max = theta[5];
        if force_max < force_min * 1.5 {
            return Err("guitar pluck.force_max_n must be at least 1.5 * pluck.force_min_n");
        }
        Ok(Self {
            pluck_distance_m: theta[0],
            pluck_vel_shift_m: theta[1],
            pluck_flesh_width_m: theta[2],
            pluck_nail_width_m: theta[3],
            pluck_force_min_n: force_min,
            pluck_force_max_n: force_max,
            pluck_stiffness_k: theta[6],
            pluck_damping_c: theta[7],
            pluck_release_time_s: theta[8],
            pluck_angle_apoyando: theta[9],
            pluck_angle_tirando: theta[10],
            string_damping_scale: theta[11],
            string_hf_loss_scale: theta[12],
            string_release_mute_s_inv: theta[13],
            string_pol_detune: theta[14],
            string_sav_alpha_scale: theta[15],
            fret_clearance_mm: theta[16],
            fret_stiffness_k: theta[17],
            bridge_lever_ratio: theta[18],
            body_a0_freq_hz: theta[19],
            body_t1_freq_hz: theta[20],
            body_back_freq_hz: theta[21],
            body_top_mass_kg: theta[22],
            body_damping_scale: theta[23],
            body_plate_radius_m: theta[24],
            body_mic_distance_m: theta[25],
            body_hf_rolloff_hz: theta[26],
            cavity_rad_mix: theta[27],
            room_fdn_rt60_s: theta[28],
            room_fdn_wet: theta[29],
            pluck_tip_radius_m: theta[30],
            pluck_tip_mass_kg: theta[31],
            pluck_bevel_angle_rad: theta[32],
            pluck_friction_mu_kinetic: theta[33],
            pluck_friction_delta_mu: theta[34],
            pluck_youngs_modulus_pa: theta[35],
        })
    }

    /// Exports current SI parameters into `out` (`out.len() >= GUITAR_PARAM_COUNT`).
    pub fn write_slice(&self, out: &mut [f64]) {
        let vals = [
            self.pluck_distance_m,
            self.pluck_vel_shift_m,
            self.pluck_flesh_width_m,
            self.pluck_nail_width_m,
            self.pluck_force_min_n,
            self.pluck_force_max_n,
            self.pluck_stiffness_k,
            self.pluck_damping_c,
            self.pluck_release_time_s,
            self.pluck_angle_apoyando,
            self.pluck_angle_tirando,
            self.string_damping_scale,
            self.string_hf_loss_scale,
            self.string_release_mute_s_inv,
            self.string_pol_detune,
            self.string_sav_alpha_scale,
            self.fret_clearance_mm,
            self.fret_stiffness_k,
            self.bridge_lever_ratio,
            self.body_a0_freq_hz,
            self.body_t1_freq_hz,
            self.body_back_freq_hz,
            self.body_top_mass_kg,
            self.body_damping_scale,
            self.body_plate_radius_m,
            self.body_mic_distance_m,
            self.body_hf_rolloff_hz,
            self.cavity_rad_mix,
            self.room_fdn_rt60_s,
            self.room_fdn_wet,
            self.pluck_tip_radius_m,
            self.pluck_tip_mass_kg,
            self.pluck_bevel_angle_rad,
            self.pluck_friction_mu_kinetic,
            self.pluck_friction_delta_mu,
            self.pluck_youngs_modulus_pa,
        ];
        let n = out.len().min(GUITAR_PARAM_COUNT);
        out[..n].copy_from_slice(&vals[..n]);
    }

    /// Strictly applies a [`PhysicalCalibrationPreset`] by parameter name, validating the
    /// canonical `"classical_guitar"` slug, preserving defaults for omitted keys, and rejecting
    /// unknown keys, duplicate keys, non-finite values, and out-of-bounds values atomically.
    pub fn from_preset(preset: &PhysicalCalibrationPreset) -> Result<Self, &'static str> {
        let mut theta = [0.0_f64; GUITAR_PARAM_COUNT];
        Self::default().write_slice(&mut theta);
        merge_strict_preset_into_slice("classical_guitar", preset, &GUITAR_PARAM_BOUNDS, &mut theta)
            .map_err(|_| "strict classical_guitar preset validation failed")?;
        Self::from_slice(&theta)
    }
}
