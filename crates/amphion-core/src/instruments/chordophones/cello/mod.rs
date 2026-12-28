//! Multiphysics **Bowed Cello** (`BowedCello`) parameterized by Desvages (2018) 4/4
//! concert cello SI specifications over the shared [`super::bowed::BowedStringInstrument`]
//! Port-Hamiltonian narrow-waist substrate.

use super::bowed::{
    BOWED_PARAM_COUNT, BowedCorpus, BowedFamilyProfile, BowedLowModeSpec, BowedPhysicalParams,
    BowedStringInstrument, BowedStringSpec, LowModeAnchor, NUM_BOWED_STRINGS,
};
use super::gpu_tables::ChordophoneGpuBodyTables;
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PassiveBodyBaseline, PassiveBodyBpttPreset,
    PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};

/// Number of physical cello strings (`C2, G2, D3, A3`).
pub const NUM_CELLO_STRINGS: usize = NUM_BOWED_STRINGS;
/// Number of calibratable SI physical parameters for [`BowedCello`].
pub const CELLO_PARAM_COUNT: usize = BOWED_PARAM_COUNT;

/// Open cello string specification alias.
pub type CelloStringSpec = BowedStringSpec;
/// Calibratable SI physical parameters alias for [`BowedCello`].
pub type CelloPhysicalParams = BowedPhysicalParams;
/// Coupled cello corpus alias.
pub type CelloCorpus = BowedCorpus;

/// Verified SI physical parameters for 4/4 concert cello strings (`C2, G2, D3, A3`).
pub const CELLO_STRING_SPECS: [BowedStringSpec; NUM_CELLO_STRINGS] = [
    BowedStringSpec {
        open_midi: 36,
        open_freq_hz: 65.406_391,
        open_length_m: 0.690,
        radius_m: 7.20e-4,
        density_kg_m3: 13_017.0,
        tension_n: 172.74,
        young_pa: 22.4e9,
        torsion_speed_ratio: 3.6,
        viscoelastic_loss_factor: 2.8e-4,
    },
    BowedStringSpec {
        open_midi: 43,
        open_freq_hz: 97.998_859,
        open_length_m: 0.690,
        radius_m: 6.05e-4,
        density_kg_m3: 5_357.0,
        tension_n: 112.67,
        young_pa: 8.6e9,
        torsion_speed_ratio: 3.9,
        viscoelastic_loss_factor: 2.5e-4,
    },
    BowedStringSpec {
        open_midi: 50,
        open_freq_hz: 146.832_384,
        open_length_m: 0.690,
        radius_m: 4.40e-4,
        density_kg_m3: 4_110.4,
        tension_n: 102.60,
        young_pa: 25.0e9,
        torsion_speed_ratio: 4.2,
        viscoelastic_loss_factor: 2.2e-4,
    },
    BowedStringSpec {
        open_midi: 57,
        open_freq_hz: 220.000_000,
        open_length_m: 0.690,
        radius_m: 3.75e-4,
        density_kg_m3: 3_757.5,
        tension_n: 153.00,
        young_pa: 25.0e9,
        torsion_speed_ratio: 4.5,
        viscoelastic_loss_factor: 1.8e-4,
    },
];

/// Strictly passive SI parameter bounds for lightweight calibration of [`BowedCello`].
pub const CELLO_PARAM_BOUNDS: [PhysicalParamBound; CELLO_PARAM_COUNT] = [
    PhysicalParamBound { name: "bow.position_beta", unit: "ratio", min: 0.075, max: 0.18, default_value: 0.128, log_scale: false },
    PhysicalParamBound { name: "bow.force_schelleng", unit: "ratio", min: 0.14, max: 0.31, default_value: 0.265, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_max", unit: "m/s", min: 0.18, max: 0.46, default_value: 0.41, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_min", unit: "m/s", min: 0.008, max: 0.12, default_value: 0.014, log_scale: true },
    PhysicalParamBound { name: "bow.bridge_shift_m", unit: "m", min: 0.0, max: 0.045, default_value: 0.024, log_scale: false },
    PhysicalParamBound { name: "bow.mu_static", unit: "ratio", min: 0.80, max: 1.40, default_value: 1.07, log_scale: false },
    PhysicalParamBound { name: "bow.mu_dynamic", unit: "ratio", min: 0.22, max: 0.50, default_value: 0.37, log_scale: false },
    PhysicalParamBound { name: "bow.v_stribeck", unit: "m/s", min: 0.08, max: 0.55, default_value: 0.22, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_cap_j_per_k", unit: "J/K", min: 8.0e-6, max: 1.5e-4, default_value: 2.6e-5, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_res_k_per_w", unit: "K/W", min: 80.0, max: 900.0, default_value: 380.0, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_softening_per_k", unit: "1/K", min: 0.005, max: 0.050, default_value: 0.022, log_scale: true },
    PhysicalParamBound { name: "bow.hair_stiffness_n_m", unit: "N/m", min: 8.0e3, max: 1.0e5, default_value: 3.2e4, log_scale: true },
    PhysicalParamBound { name: "bow.hair_damping_kg_s", unit: "kg/s", min: 0.20, max: 3.20, default_value: 1.05, log_scale: true },
    PhysicalParamBound { name: "bow.rosin_grain_wavelength_m", unit: "m", min: 1.5e-5, max: 7.5e-5, default_value: 3.2e-5, log_scale: true },
    PhysicalParamBound { name: "bow.rosin_asperity_depth", unit: "ratio", min: 0.02, max: 0.22, default_value: 0.08, log_scale: false },
    PhysicalParamBound { name: "bow.rosin_long_coupling", unit: "ratio", min: 0.003, max: 0.35, default_value: 0.045, log_scale: true },
    PhysicalParamBound { name: "string.damping_scale", unit: "ratio", min: 0.35, max: 2.80, default_value: 0.72, log_scale: true },
    PhysicalParamBound { name: "string.hf_loss_scale", unit: "ratio", min: 0.15, max: 5.00, default_value: 1.55, log_scale: true },
    PhysicalParamBound { name: "string.torsion_couple", unit: "ratio", min: 0.15, max: 0.95, default_value: 0.40, log_scale: false },
    PhysicalParamBound { name: "string.sav_alpha_scale", unit: "ratio", min: 0.05, max: 4.00, default_value: 1.10, log_scale: true },
    PhysicalParamBound { name: "bridge.coupling_kappa", unit: "N*s/m", min: 4.0, max: 65.0, default_value: 8.5, log_scale: true },
    PhysicalParamBound { name: "corpus.a0_freq_hz", unit: "Hz", min: 55.0, max: 76.0, default_value: 63.5, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_minus_hz", unit: "Hz", min: 108.0, max: 145.0, default_value: 130.5, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_plus_hz", unit: "Hz", min: 158.0, max: 210.0, default_value: 178.5, log_scale: false },
    PhysicalParamBound { name: "corpus.bridge_hill_hz", unit: "Hz", min: 800.0, max: 2_200.0, default_value: 1_600.0, log_scale: true },
    PhysicalParamBound { name: "corpus.bridge_hill_gain", unit: "ratio", min: 0.05, max: 3.00, default_value: 0.62, log_scale: true },
    PhysicalParamBound { name: "corpus.upper_sheen_gain", unit: "ratio", min: 0.02, max: 6.00, default_value: 2.20, log_scale: true },
    PhysicalParamBound { name: "corpus.long_bridge_hp_hz", unit: "Hz", min: 600.0, max: 3_200.0, default_value: 1_350.0, log_scale: true },
    PhysicalParamBound { name: "corpus.damping_scale", unit: "ratio", min: 0.40, max: 2.50, default_value: 1.08, log_scale: true },
    PhysicalParamBound { name: "cavity.rad_mix", unit: "ratio", min: 0.005, max: 1.00, default_value: 0.018, log_scale: true },
    PhysicalParamBound { name: "room.fdn_rt60_s", unit: "s", min: 0.12, max: 0.95, default_value: 0.38, log_scale: true },
    PhysicalParamBound { name: "room.fdn_wet", unit: "ratio", min: 0.01, max: 0.45, default_value: 0.14, log_scale: false },
];

/// Verified 4/4 Concert Cello geometric & acoustic profile.
pub const CELLO_PROFILE: BowedFamilyProfile = BowedFamilyProfile {
    strings: CELLO_STRING_SPECS,
    param_bounds: &CELLO_PARAM_BOUNDS,
    default_active_string: 2,
    low_modes: [
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.78, q_factor: 18.0, bridge_v: 0.42, bridge_h_ratio: 0.36, cavity_area: 0.085, rad: 0.65 },
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.90, q_factor: 20.0, bridge_v: 0.58, bridge_h_ratio: 0.38, cavity_area: 0.110, rad: 0.95 },
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 1.00, q_factor: 22.0, bridge_v: 0.68, bridge_h_ratio: 0.38, cavity_area: 0.145, rad: -1.10 },
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 1.12, q_factor: 20.0, bridge_v: 0.56, bridge_h_ratio: 0.38, cavity_area: 0.095, rad: 0.90 },
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 0.91, q_factor: 20.0, bridge_v: 0.64, bridge_h_ratio: 0.38, cavity_area: 0.105, rad: 1.15 },
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.00, q_factor: 22.0, bridge_v: 0.78, bridge_h_ratio: 0.38, cavity_area: 0.155, rad: 1.45 },
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.16, q_factor: 20.0, bridge_v: -0.62, bridge_h_ratio: 0.38, cavity_area: 0.060, rad: 1.10 },
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.36, q_factor: 20.0, bridge_v: 0.55, bridge_h_ratio: 0.38, cavity_area: 0.030, rad: 1.05 },
    ],
    cavity_vol_m3: 0.028,
    fhole_area_m2: 0.0022,
    cavity_q: 14.0,
    cavity_rad_scale: 2.0,
    continuum_start_ratio: 1.78,
    continuum_ref_hz: 220.0,
    continuum_q_base: 22.0,
    continuum_q_hf_drop: 0.25,
    continuum_bridge_scale: 0.30,
    continuum_rad_scale: 0.35,
    chest_center_hz: 380.0,
    continuum_mid_weight: 0.38,
    continuum_bh_width: 0.44,
    continuum_bh_weight: 0.45,
    continuum_bridge_lp_hz: 3_600.0,
    plate_lp_hz: 3_200.0,
    upper_air_start_hz: 4_200.0,
    corpus_f_max_hz: 15_500.0,
    bridge_notch_hz: 3_800.0,
    bridge_lever_per_kappa: 0.10,
    bow_sigma_0: 14_000.0,
    bow_sigma_1: 0.22,
    bow_sigma_2: 0.012,
    bow_force_clamp: (0.045, 2.25),
    ribbon_half_width_m: 0.0045,
    stop_force_len_exp: 0.0,
    bow_tau_v: (0.028, 0.012),
    bow_tau_f: (0.009, 0.008),
    bow_preengage_force: 0.24,
    bow_preengage_vel: 0.14,
    slur_gap_max_s: 0.065,
    slur_vel_dip: 1.0,
    attack_grab_force_boost: 0.0,
    attack_grab_tau_s: 0.015,
    bow_hair_mass_kg: 7.0e-4,
    thermal_stribeck_expand: 2.8,
    long_bridge_scale: 0.28,
    fingertip_hf_damp: 0.35,
    rest_damp_scale: 2.2,
    rest_damp_floor_s_inv: 12.0,
    bow_turn_dip_s: 0.014,
    pitch_glide_tau_s: 0.008,
    auto_vibrato_semi: 0.125,
    intonation_comp_semi: -0.04,
    fdn_primes_48k: [
        293.0, 349.0, 409.0, 463.0, 521.0, 577.0, 641.0, 701.0, 761.0, 823.0, 887.0, 953.0,
        1019.0, 1087.0, 1153.0, 1223.0,
    ],
    fdn_modes: [1, 2, 4, 5, 8, 12, 17, 23, 30, 38, 48, 60, 74, 88, 102, 116],
    fdn_lp_cutoff_hz: 3_000.0,
    fdn_port_angle: 0.026,
    output_gain: 18.0,
};

/// Multiphysics 4-string Bowed Concert Cello implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct BowedCello(BowedStringInstrument);

impl BowedCello {
    /// Constructs a new [`BowedCello`] with calibrated concert SI defaults at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Ok(Self(BowedStringInstrument::new(&CELLO_PROFILE, sample_rate_hz)?))
    }

    /// Constructs a [`BowedCello`] from a deserialized [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        Ok(Self(BowedStringInstrument::from_preset(
            &CELLO_PROFILE,
            sample_rate_hz,
            preset,
        )?))
    }

    /// Constructs a [`BowedCello`] from explicit [`CelloPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: CelloPhysicalParams,
    ) -> Result<Self, &'static str> {
        Ok(Self(BowedStringInstrument::with_params(
            &CELLO_PROFILE,
            sample_rate_hz,
            params,
        )?))
    }

    /// Borrows the active SI physical parameters.
    pub fn physical_params(&self) -> &CelloPhysicalParams {
        self.0.physical_params()
    }

    /// Borrows the coupled cello corpus.
    pub fn corpus(&self) -> &CelloCorpus {
        self.0.corpus()
    }

    /// Borrows the 4 physical cello strings (telemetry & verification).
    pub fn strings(&self) -> &[super::bowed::BowedString] {
        self.0.strings()
    }

    /// Exports 512-mode GPU modal-body + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        self.0.gpu_body_tables()
    }

    /// Returns the most recent per-frame coupled vertical & horizontal bridge impulses `(N * s)`.
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.0.last_bridge_drive()
    }

    /// Returns the most recent per-frame 3-channel bridge impulses `(v, h, longitudinal_rosin)` (`N * s`).
    #[inline]
    pub fn last_bridge_drive_3ch(&self) -> (f64, f64, f64) {
        self.0.last_bridge_drive_3ch()
    }

    /// Returns the most recent per-frame f-hole Helmholtz monopole radiation contribution.
    #[inline]
    pub fn last_cavity_rad(&self) -> f64 {
        self.0.last_cavity_rad()
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] for Stage-2 BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        self.0.body_bptt_baseline()
    }

    /// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the coupled corpus.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        self.0.apply_body_bptt_preset(preset)
    }

    /// Steps one frame in `f64` precision.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        self.0.step_frame_f64()
    }

    /// Steps one frame returning `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h))`.
    pub fn step_frame_with_bridge_drive(&mut self) -> ((f64, f64), (f64, f64)) {
        self.0.step_frame_with_bridge_drive()
    }

    /// Steps one frame returning `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h, bridge_impulse_l))`.
    pub fn step_frame_with_bridge_drive_3ch(&mut self) -> ((f64, f64), (f64, f64, f64)) {
        self.0.step_frame_with_bridge_drive_3ch()
    }
}

impl Instrument for BowedCello {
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
