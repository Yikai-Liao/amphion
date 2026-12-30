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

/// Verified SI physical parameters for 4/4 concert cello strings (`C2, G2, D3, A3`,
/// Desvages PhD 2018 Table 4.1 geometry/tension + steel-rope/tungsten-wound viscoelastic loss).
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
        viscoelastic_loss_factor: 1.4e-3,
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
        viscoelastic_loss_factor: 1.25e-3,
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
        viscoelastic_loss_factor: 1.05e-3,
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
        viscoelastic_loss_factor: 7.5e-4,
    },
];

/// Strictly passive SI parameter bounds for lightweight calibration of [`BowedCello`].
///
/// Ranges reflect measured 4/4 concert cello SI acoustics (Desvages 2018 / Woodhouse &
/// Langley 2012) and clean close-mic studio presence (`room.fdn_rt60_s <= 0.42 s`,
/// `room.fdn_wet <= 0.14`).
pub const CELLO_PARAM_BOUNDS: [PhysicalParamBound; CELLO_PARAM_COUNT] = [
    PhysicalParamBound { name: "bow.position_beta", unit: "ratio", min: 0.075, max: 0.200, default_value: 0.172, log_scale: false },
    PhysicalParamBound { name: "bow.force_schelleng", unit: "ratio", min: 0.24, max: 0.56, default_value: 0.40, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_max", unit: "m/s", min: 0.18, max: 0.46, default_value: 0.36, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_min", unit: "m/s", min: 0.006, max: 0.065, default_value: 0.018, log_scale: true },
    PhysicalParamBound { name: "bow.bridge_shift_m", unit: "m", min: 0.008, max: 0.048, default_value: 0.032, log_scale: false },
    PhysicalParamBound { name: "bow.mu_static", unit: "ratio", min: 0.85, max: 1.40, default_value: 1.12, log_scale: false },
    PhysicalParamBound { name: "bow.mu_dynamic", unit: "ratio", min: 0.24, max: 0.46, default_value: 0.36, log_scale: false },
    PhysicalParamBound { name: "bow.v_stribeck", unit: "m/s", min: 0.060, max: 0.26, default_value: 0.11, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_cap_j_per_k", unit: "J/K", min: 5.0e-6, max: 1.2e-4, default_value: 2.0e-5, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_res_k_per_w", unit: "K/W", min: 80.0, max: 1_200.0, default_value: 520.0, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_softening_per_k", unit: "1/K", min: 0.005, max: 0.055, default_value: 0.015, log_scale: true },
    PhysicalParamBound { name: "bow.hair_stiffness_n_m", unit: "N/m", min: 6.0e3, max: 9.0e4, default_value: 1.8e4, log_scale: true },
    PhysicalParamBound { name: "bow.hair_damping_kg_s", unit: "kg/s", min: 0.20, max: 2.50, default_value: 1.10, log_scale: true },
    PhysicalParamBound { name: "bow.rosin_grain_wavelength_m", unit: "m", min: 1.4e-5, max: 7.5e-5, default_value: 2.6e-5, log_scale: true },
    PhysicalParamBound { name: "bow.rosin_asperity_depth", unit: "ratio", min: 0.02, max: 0.11, default_value: 0.065, log_scale: false },
    PhysicalParamBound { name: "bow.rosin_long_coupling", unit: "ratio", min: 0.02, max: 0.40, default_value: 0.14, log_scale: true },
    PhysicalParamBound { name: "string.damping_scale", unit: "ratio", min: 0.45, max: 2.20, default_value: 0.80, log_scale: true },
    PhysicalParamBound { name: "string.hf_loss_scale", unit: "ratio", min: 0.35, max: 3.20, default_value: 0.95, log_scale: true },
    PhysicalParamBound { name: "string.torsion_couple", unit: "ratio", min: 0.15, max: 0.85, default_value: 0.50, log_scale: false },
    PhysicalParamBound { name: "string.sav_alpha_scale", unit: "ratio", min: 0.08, max: 4.00, default_value: 0.90, log_scale: true },
    PhysicalParamBound { name: "bridge.coupling_kappa", unit: "N*s/m", min: 4.0, max: 36.0, default_value: 7.5, log_scale: true },
    PhysicalParamBound { name: "corpus.a0_freq_hz", unit: "Hz", min: 56.0, max: 74.0, default_value: 62.0, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_minus_hz", unit: "Hz", min: 108.0, max: 142.0, default_value: 120.0, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_plus_hz", unit: "Hz", min: 158.0, max: 196.0, default_value: 170.0, log_scale: false },
    PhysicalParamBound { name: "corpus.bridge_hill_hz", unit: "Hz", min: 650.0, max: 1_800.0, default_value: 1_020.0, log_scale: true },
    PhysicalParamBound { name: "corpus.bridge_hill_gain", unit: "ratio", min: 0.25, max: 1.80, default_value: 1.05, log_scale: true },
    PhysicalParamBound { name: "corpus.upper_sheen_gain", unit: "ratio", min: 0.02, max: 0.80, default_value: 0.18, log_scale: true },
    PhysicalParamBound { name: "corpus.long_bridge_hp_hz", unit: "Hz", min: 650.0, max: 2_600.0, default_value: 1_050.0, log_scale: true },
    PhysicalParamBound { name: "corpus.damping_scale", unit: "ratio", min: 0.60, max: 2.20, default_value: 1.08, log_scale: true },
    PhysicalParamBound { name: "cavity.rad_mix", unit: "ratio", min: 0.01, max: 0.80, default_value: 0.06, log_scale: true },
    PhysicalParamBound { name: "room.fdn_rt60_s", unit: "s", min: 0.12, max: 0.42, default_value: 0.30, log_scale: true },
    PhysicalParamBound { name: "room.fdn_wet", unit: "ratio", min: 0.01, max: 0.14, default_value: 0.095, log_scale: false },
];

/// Verified 4/4 Concert Cello geometric & acoustic profile (`A0=64, B1-=120, B1+=175, BH=1050 Hz`).
pub const CELLO_PROFILE: BowedFamilyProfile = BowedFamilyProfile {
    slug: "bowed_cello",
    strings: CELLO_STRING_SPECS,
    param_bounds: &CELLO_PARAM_BOUNDS,
    default_active_string: 2,
    low_modes: [
        // 0: Lower rib / neck-body coupling mode (~89 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.74, q_factor: 10.0, bridge_v: 0.20, bridge_h_ratio: 0.36, cavity_area: 0.050, rad: 0.60 },
        // 1: CBR C-bout rhomboidal shear mode (~104 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.87, q_factor: 9.5, bridge_v: 0.22, bridge_h_ratio: 0.38, cavity_area: 0.068, rad: 0.68 },
        // 2: B1- main lower corpus breathing mode (~120 Hz; low admittance prevents wolf bifurcation)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 1.00, q_factor: 8.5, bridge_v: 0.24, bridge_h_ratio: 0.38, cavity_area: 0.090, rad: 0.60 },
        // 3: B1-/B1+ transition saddle mode (~154 Hz; real cello monopole dip across 135-150 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 0.88, q_factor: 8.5, bridge_v: 0.24, bridge_h_ratio: 0.38, cavity_area: 0.065, rad: 0.56 },
        // 4: B1+ lower top-plate monopole lobe (~166 Hz; strong woody E3 radiation, low wolf admittance)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 0.95, q_factor: 8.5, bridge_v: 0.30, bridge_h_ratio: 0.38, cavity_area: 0.095, rad: 1.72 },
        // 5: B1+ primary spruce-plate monopole radiator (~179 Hz; strong woody F#3 radiation, wolf-free)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.02, q_factor: 9.0, bridge_v: 0.32, bridge_h_ratio: 0.38, cavity_area: 0.105, rad: 2.25 },
        // 6: Upper-low arched-plate mode (~218 Hz; clean A3 fundamental without 240 Hz noise hump)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.25, q_factor: 9.5, bridge_v: 0.28, bridge_h_ratio: 0.38, cavity_area: 0.035, rad: 1.38 },
        // 7: Lower-wood chest formant mode (~286 Hz; warm C#3/D3 2nd-harmonic radiation peak)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.64, q_factor: 7.0, bridge_v: 0.30, bridge_h_ratio: 0.38, cavity_area: 0.018, rad: 2.20 },
    ],
    cavity_vol_m3: 0.028,
    fhole_area_m2: 0.0022,
    cavity_q: 12.0,
    cavity_rad_scale: 6.0,
    continuum_start_ratio: 1.64,
    continuum_ref_hz: 288.0,
    continuum_q_base: 11.2,
    continuum_q_hf_drop: 0.25,
    continuum_bridge_scale: 0.28,
    continuum_rad_scale: 0.66,
    chest_center_hz: 465.0,
    continuum_mid_weight: 0.95,
    continuum_bh_width: 0.44,
    continuum_bh_weight: 0.72,
    continuum_bridge_lp_hz: 4_000.0,
    plate_lp_hz: 3_400.0,
    upper_air_start_hz: 2_200.0,
    corpus_f_max_hz: 15_500.0,
    bridge_notch_hz: 3_400.0,
    bridge_lever_per_kappa: 0.032,
    bow_sigma_0: 10_000.0,
    bow_sigma_1: 0.16,
    bow_sigma_2: 0.012,
    bow_force_clamp: (0.030, 3.20),
    ribbon_half_width_m: 0.0050,
    stop_force_len_exp: 0.0,
    bow_tau_v: (0.010, 0.014),
    bow_tau_f: (0.0085, 0.0065),
    bow_preengage_force: 0.21,
    bow_preengage_vel: 0.23,
    slur_gap_max_s: 0.0,
    slur_vel_dip: 0.86,
    attack_grab_force_boost: 0.12,
    attack_grab_tau_s: 0.018,
    bow_hair_mass_kg: 6.5e-4,
    thermal_stribeck_expand: 2.0,
    long_bridge_scale: 0.42,
    fingertip_hf_damp: 0.35,
    rest_damp_scale: 1.05,
    rest_damp_floor_s_inv: 2.2,
    bow_turn_dip_s: 0.012,
    pitch_glide_tau_s: 0.0025,
    auto_vibrato_semi: 0.218,
    intonation_comp_semi: 0.014,
    fdn_primes_48k: [
        293.0, 349.0, 409.0, 463.0, 521.0, 577.0, 641.0, 701.0, 761.0, 823.0, 887.0, 953.0,
        1019.0, 1087.0, 1153.0, 1223.0,
    ],
    fdn_modes: [6, 8, 10, 13, 17, 22, 28, 35, 43, 52, 62, 74, 86, 98, 110, 122],
    fdn_lp_cutoff_hz: 2_800.0,
    fdn_port_angle: 0.020,
    output_gain: 140.0,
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

    /// Constructs a [`BowedCello`] from a Stage-1 SI preset and optional Stage-2 passive
    /// [`PassiveBodyBpttPreset`].
    pub fn from_presets(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
        bptt_preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<Self, &'static str> {
        let mut c = Self::from_preset(sample_rate_hz, preset)?;
        if let Some(bp) = bptt_preset {
            c.apply_body_bptt_preset(bp)?;
        }
        Ok(c)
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
    fn apply_body_bptt_preset(
        &mut self,
        preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        match preset {
            Some(p) => self.0.apply_body_bptt_preset(p),
            None => {
                self.0.clear_body_bptt_preset();
                Ok(())
            }
        }
    }
    fn physical_param_specs(&self) -> &[PhysicalParamBound] { self.0.physical_param_specs() }
    fn get_physical_params(&self, out: &mut [f64]) { self.0.get_physical_params(out); }
    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.0.apply_physical_params(theta)
    }
}
