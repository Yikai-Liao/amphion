//! Multiphysics **Concert Violin** (`ConcertViolin`) parameterized by Stradivarius /
//! Desvages (2018) / Woodhouse & Galluzzo (2004) SI specifications over the shared
//! [`super::bowed::BowedStringInstrument`] Port-Hamiltonian narrow-waist substrate.

use super::bowed::{
    BOWED_PARAM_COUNT, BowedCorpus, BowedFamilyProfile, BowedLowModeSpec, BowedPhysicalParams,
    BowedStringInstrument, BowedStringSpec, LowModeAnchor, NUM_BOWED_STRINGS,
};
use super::gpu_tables::ChordophoneGpuBodyTables;
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};

/// Number of physical violin strings (`G3, D4, A4, E5`).
pub const NUM_VIOLIN_STRINGS: usize = NUM_BOWED_STRINGS;
/// Number of calibratable SI physical parameters for [`ConcertViolin`].
pub const VIOLIN_PARAM_COUNT: usize = BOWED_PARAM_COUNT;

/// Open violin string specification alias.
pub type ViolinStringSpec = BowedStringSpec;
/// Calibratable SI physical parameters alias for [`ConcertViolin`].
pub type ViolinPhysicalParams = BowedPhysicalParams;
/// Coupled Stradivarius violin corpus alias.
pub type ViolinCorpus = BowedCorpus;

/// Verified SI physical parameters for 4/4 concert violin strings (`G3, D4, A4, E5`, `L = 0.325 m`).
///
/// Volumetric densities match `mu = density * pi * r^2` from Woodhouse & Galluzzo (2004)
/// and Desvages (2018): `G3: 2.79e-3`, `D4: 1.52e-3`, `A4: 6.85e-4`, `E5: 4.18e-4 kg/m`.
pub const VIOLIN_STRING_SPECS: [BowedStringSpec; NUM_VIOLIN_STRINGS] = [
    BowedStringSpec {
        open_midi: 55,
        open_freq_hz: 195.997_718,
        open_length_m: 0.325,
        radius_m: 4.25e-4,
        density_kg_m3: 4_917.0,
        tension_n: 43.9,
        young_pa: 4.8e9,
        torsion_speed_ratio: 3.8,
    },
    BowedStringSpec {
        open_midi: 62,
        open_freq_hz: 293.664_768,
        open_length_m: 0.325,
        radius_m: 4.10e-4,
        density_kg_m3: 2_878.0,
        tension_n: 53.5,
        young_pa: 4.6e9,
        torsion_speed_ratio: 4.1,
    },
    BowedStringSpec {
        open_midi: 69,
        open_freq_hz: 440.000_000,
        open_length_m: 0.325,
        radius_m: 3.25e-4,
        density_kg_m3: 2_064.0,
        tension_n: 55.0,
        young_pa: 19.5e9,
        torsion_speed_ratio: 4.4,
    },
    BowedStringSpec {
        open_midi: 76,
        open_freq_hz: 659.255_114,
        open_length_m: 0.325,
        radius_m: 1.50e-4,
        density_kg_m3: 5_914.0,
        tension_n: 76.5,
        young_pa: 78.0e9,
        torsion_speed_ratio: 4.8,
    },
];

/// Strictly passive SI parameter bounds for lightweight calibration of [`ConcertViolin`].
pub const VIOLIN_PARAM_BOUNDS: [PhysicalParamBound; VIOLIN_PARAM_COUNT] = [
    PhysicalParamBound { name: "bow.position_beta", unit: "ratio", min: 0.075, max: 0.16, default_value: 0.110, log_scale: false },
    PhysicalParamBound { name: "bow.force_schelleng", unit: "ratio", min: 0.14, max: 0.52, default_value: 0.41, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_max", unit: "m/s", min: 0.16, max: 0.52, default_value: 0.43, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_min", unit: "m/s", min: 0.012, max: 0.12, default_value: 0.018, log_scale: true },
    PhysicalParamBound { name: "bow.vel_gamma", unit: "ratio", min: 0.70, max: 2.60, default_value: 1.32, log_scale: false },
    PhysicalParamBound { name: "bow.mu_static", unit: "ratio", min: 0.80, max: 1.40, default_value: 1.04, log_scale: false },
    PhysicalParamBound { name: "bow.mu_dynamic", unit: "ratio", min: 0.22, max: 0.50, default_value: 0.36, log_scale: false },
    PhysicalParamBound { name: "bow.v_stribeck", unit: "m/s", min: 0.18, max: 0.65, default_value: 0.40, log_scale: true },
    PhysicalParamBound { name: "bow.rosin_texture", unit: "ratio", min: 0.0, max: 0.18, default_value: 0.055, log_scale: false },
    PhysicalParamBound { name: "string.damping_scale", unit: "ratio", min: 0.35, max: 2.80, default_value: 0.95, log_scale: true },
    PhysicalParamBound { name: "string.hf_loss_scale", unit: "ratio", min: 0.10, max: 4.00, default_value: 1.15, log_scale: true },
    PhysicalParamBound { name: "string.torsion_couple", unit: "ratio", min: 0.15, max: 0.90, default_value: 0.42, log_scale: false },
    PhysicalParamBound { name: "string.sav_alpha_scale", unit: "ratio", min: 0.05, max: 4.00, default_value: 1.20, log_scale: true },
    PhysicalParamBound { name: "bridge.coupling_kappa", unit: "N*s/m", min: 3.0, max: 55.0, default_value: 20.0, log_scale: true },
    PhysicalParamBound { name: "corpus.a0_freq_hz", unit: "Hz", min: 255.0, max: 295.0, default_value: 275.0, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_minus_hz", unit: "Hz", min: 430.0, max: 490.0, default_value: 452.0, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_plus_hz", unit: "Hz", min: 500.0, max: 565.0, default_value: 532.0, log_scale: false },
    PhysicalParamBound { name: "corpus.bridge_hill_hz", unit: "Hz", min: 2_000.0, max: 3_400.0, default_value: 2_380.0, log_scale: true },
    PhysicalParamBound { name: "corpus.bridge_hill_gain", unit: "ratio", min: 0.15, max: 3.50, default_value: 1.05, log_scale: true },
    PhysicalParamBound { name: "corpus.upper_sheen_gain", unit: "ratio", min: 0.05, max: 8.00, default_value: 0.85, log_scale: true },
    PhysicalParamBound { name: "corpus.damping_scale", unit: "ratio", min: 0.40, max: 2.50, default_value: 1.00, log_scale: true },
    PhysicalParamBound { name: "cavity.rad_mix", unit: "ratio", min: 0.005, max: 1.50, default_value: 0.55, log_scale: true },
    PhysicalParamBound { name: "room.fdn_rt60_s", unit: "s", min: 0.12, max: 1.50, default_value: 0.38, log_scale: true },
    PhysicalParamBound { name: "room.fdn_wet", unit: "ratio", min: 0.01, max: 0.22, default_value: 0.11, log_scale: false },
];

/// Verified Stradivarius Concert Violin geometric & acoustic profile (`A0=275, B1-=452, B1+=532, BH=2380 Hz`).
pub const VIOLIN_PROFILE: BowedFamilyProfile = BowedFamilyProfile {
    strings: VIOLIN_STRING_SPECS,
    param_bounds: &VIOLIN_PARAM_BOUNDS,
    default_active_string: 2,
    low_modes: [
        // 0: B_0 fingerboard-neck-scroll structural mode (~187 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::A0, freq_ratio: 0.68, q_factor: 18.0, bridge_v: 0.28, bridge_h_ratio: 0.35, cavity_area: 0.008, rad: 0.26 },
        // 1: CBR C-bout rhomboidal lower body mode (~350 Hz; genuine Stradivarius |Y_B| ~ 8-10 mm/(N*s), radiation-damped Q~8)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.785, q_factor: 8.0, bridge_v: 0.90, bridge_h_ratio: 0.38, cavity_area: 0.056, rad: 0.84 },
        // 2: CBR/B1- upper shoulder (~388 Hz, opposite rad polarity bridges 350-420 Hz warmth, radiation-damped Q~8)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.870, q_factor: 8.0, bridge_v: 0.86, bridge_h_ratio: 0.38, cavity_area: 0.054, rad: -1.06 },
        // 3: B1- main breathing mode (~448 Hz; balanced soundpost damping cures Bb4 wolf-beating while preserving radiation)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 1.005, q_factor: 13.5, bridge_v: 0.66, bridge_h_ratio: 0.38, cavity_area: 0.068, rad: 0.72 },
        // 4: B1+ main breathing monopole radiator (~518 Hz; strong monopole radiation damping Q~8.5)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 0.995, q_factor: 8.5, bridge_v: 0.86, bridge_h_ratio: 0.38, cavity_area: 0.082, rad: 0.72 },
        // 5: B1+ upper breathing companion (~580 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.120, q_factor: 13.5, bridge_v: 0.72, bridge_h_ratio: 0.38, cavity_area: 0.038, rad: 0.46 },
        // 6: Mid-body arched plate mode (~685 Hz; opposite to B1+ supports 660-700 Hz, same sign as mode 7 places exact ~822 Hz wood valley)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.322, q_factor: 14.5, bridge_v: -0.62, bridge_h_ratio: 0.38, cavity_area: 0.008, rad: 0.78 },
        // 7: First upper arched-plate resonance (~930 Hz, forming the authentic ~820 Hz Stradivarius wood valley with mode 6)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.795, q_factor: 16.0, bridge_v: -0.64, bridge_h_ratio: 0.38, cavity_area: 0.004, rad: 0.68 },
    ],
    cavity_vol_m3: 0.0020,
    fhole_area_m2: 0.0012,
    cavity_q: 15.0,
    cavity_rad_scale: 6.4e-4,
    continuum_ref_hz: 520.0,
    continuum_q_base: 21.0,
    continuum_q_hf_drop: 0.24,
    continuum_bridge_scale: 0.48,
    continuum_rad_scale: 0.48,
    chest_center_hz: 1_050.0,
    continuum_mid_weight: 0.62,
    continuum_bh_width: 0.38,
    continuum_bh_weight: 0.58,
    continuum_bridge_lp_hz: 9_800.0,
    plate_lp_hz: 5_600.0,
    upper_air_start_hz: 4_800.0,
    corpus_f_max_hz: 16_500.0,
    bridge_notch_hz: 11_000.0,
    bridge_lever_per_kappa: 0.045,
    bow_sigma_0: 8_500.0,
    bow_sigma_1: 0.13,
    bow_sigma_2: 0.010,
    bow_force_clamp: (0.008, 1.85),
    ribbon_half_width_m: 0.0033,
    stop_force_len_exp: 0.0,
    bow_tau_v: (0.0075, 0.0048),
    bow_tau_f: (0.0035, 0.0045),
    bow_preengage_force: 0.48,
    bow_preengage_vel: 0.03,
    slur_gap_max_s: 0.0,
    slur_vel_dip: 0.84,
    attack_grab_force_boost: 0.295,
    attack_grab_tau_s: 0.026,
    attack_rosin_bite: 0.22,
    dyn_beta_shift: 0.016,
    fingertip_hf_damp: 0.15,
    rest_damp_scale: 5.8,
    rest_damp_floor_s_inv: 46.0,
    bow_turn_dip_s: 0.0085,
    pitch_glide_tau_s: 0.0012,
    auto_vibrato_semi: 0.065,
    intonation_comp_semi: -0.115,
    expression_gamma: 2.70,
    fdn_primes_48k: [
        787.0, 883.0, 991.0, 1093.0, 1201.0, 1319.0, 1433.0, 1553.0, 1667.0, 1789.0, 1907.0,
        2039.0, 2161.0, 2293.0, 2437.0, 2591.0,
    ],
    fdn_modes: [3, 5, 7, 9, 11, 13, 14, 16, 19, 22, 26, 31, 37, 44, 52, 62],
    fdn_lp_cutoff_hz: 3_400.0,
    fdn_port_angle: 0.056,
    output_gain: 82.0,
};

/// Multiphysics 4-string Stradivarius Concert Violin implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct ConcertViolin(BowedStringInstrument);

impl ConcertViolin {
    /// Constructs a new [`ConcertViolin`] with Stradivarius SI defaults at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Ok(Self(BowedStringInstrument::new(&VIOLIN_PROFILE, sample_rate_hz)?))
    }

    /// Constructs a [`ConcertViolin`] from a deserialized [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        Ok(Self(BowedStringInstrument::from_preset(
            &VIOLIN_PROFILE,
            sample_rate_hz,
            preset,
        )?))
    }

    /// Constructs a [`ConcertViolin`] from explicit [`ViolinPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: ViolinPhysicalParams,
    ) -> Result<Self, &'static str> {
        Ok(Self(BowedStringInstrument::with_params(
            &VIOLIN_PROFILE,
            sample_rate_hz,
            params,
        )?))
    }

    /// Borrows the active SI physical parameters.
    pub fn physical_params(&self) -> &ViolinPhysicalParams {
        self.0.physical_params()
    }

    /// Borrows the coupled Stradivarius violin corpus.
    pub fn corpus(&self) -> &ViolinCorpus {
        self.0.corpus()
    }

    /// Exports 512-mode GPU modal-body + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        self.0.gpu_body_tables()
    }

    /// Steps one frame in `f64` precision.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        self.0.step_frame_f64()
    }
}

impl Instrument for ConcertViolin {
    fn prepare(&mut self, sample_rate_hz: f64, max_block_frames: usize) -> Result<(), &'static str> {
        self.0.prepare(sample_rate_hz, max_block_frames)
    }
    fn reset(&mut self) { self.0.reset(); }
    fn note_on(&mut self, note: u8, velocity: f64) { self.0.note_on(note, velocity); }
    fn note_off(&mut self, note: u8) { self.0.note_off(note); }
    fn set_pedal(&mut self, pedal: f64) { self.0.set_pedal(pedal); }
    fn set_pitch_bend(&mut self, semitones: f64) { self.0.set_pitch_bend(semitones); }
    fn set_expression(&mut self, value: f64) { self.0.set_expression(value); }
    fn set_macros(&mut self, params: &MacroParams) { self.0.set_macros(params); }
    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.0.process_block(out_left, out_right);
    }
    fn set_lossless_audit(&mut self, enabled: bool) { self.0.set_lossless_audit(enabled); }
    fn energy_ledger(&self) -> EnergyLedger { self.0.energy_ledger() }
    fn primitive_usage(&self) -> PrimitiveUsageCounters { self.0.primitive_usage() }
    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> { self.0.body_gpu_spec() }
    fn physical_param_specs(&self) -> &[PhysicalParamBound] { self.0.physical_param_specs() }
    fn get_physical_params(&self, out: &mut [f64]) { self.0.get_physical_params(out); }
    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.0.apply_physical_params(theta)
    }
}
