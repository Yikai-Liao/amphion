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
    BodyGpuSpec, Instrument, PassiveBodyBaseline, PassiveBodyBpttPreset,
    PhysicalCalibrationPreset, PhysicalParamBound,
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
        viscoelastic_loss_factor: 3.4e-3,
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
        viscoelastic_loss_factor: 3.2e-3,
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
        viscoelastic_loss_factor: 2.6e-3,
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
        viscoelastic_loss_factor: 2.2e-4,
    },
];

/// Strictly passive SI parameter bounds for lightweight calibration of [`ConcertViolin`].
///
/// Ranges reflect measured Stradivarius / Woodhouse (2004) / Desvages (2018) SI acoustics
/// and close-mic studio presence (`room.fdn_rt60_s <= 0.42 s`, `room.fdn_wet <= 0.11`).
pub const VIOLIN_PARAM_BOUNDS: [PhysicalParamBound; VIOLIN_PARAM_COUNT] = [
    PhysicalParamBound { name: "bow.position_beta", unit: "ratio", min: 0.080, max: 0.145, default_value: 0.118, log_scale: false },
    PhysicalParamBound { name: "bow.force_schelleng", unit: "ratio", min: 0.22, max: 0.52, default_value: 0.42, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_max", unit: "m/s", min: 0.20, max: 0.42, default_value: 0.30, log_scale: false },
    PhysicalParamBound { name: "bow.velocity_min", unit: "m/s", min: 0.025, max: 0.055, default_value: 0.036, log_scale: true },
    PhysicalParamBound { name: "bow.bridge_shift_m", unit: "m", min: 0.006, max: 0.022, default_value: 0.012, log_scale: false },
    PhysicalParamBound { name: "bow.mu_static", unit: "ratio", min: 0.95, max: 1.40, default_value: 1.18, log_scale: false },
    PhysicalParamBound { name: "bow.mu_dynamic", unit: "ratio", min: 0.30, max: 0.46, default_value: 0.36, log_scale: false },
    PhysicalParamBound { name: "bow.v_stribeck", unit: "m/s", min: 0.080, max: 0.24, default_value: 0.17, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_cap_j_per_k", unit: "J/K", min: 2.0e-6, max: 6.0e-5, default_value: 6.5e-6, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_res_k_per_w", unit: "K/W", min: 150.0, max: 1_500.0, default_value: 520.0, log_scale: true },
    PhysicalParamBound { name: "bow.thermal_softening_per_k", unit: "1/K", min: 0.005, max: 0.055, default_value: 0.022, log_scale: true },
    PhysicalParamBound { name: "bow.hair_stiffness_n_m", unit: "N/m", min: 6.0e3, max: 8.0e4, default_value: 2.4e4, log_scale: true },
    PhysicalParamBound { name: "bow.hair_damping_kg_s", unit: "kg/s", min: 0.15, max: 2.50, default_value: 0.75, log_scale: true },
    PhysicalParamBound { name: "bow.rosin_grain_wavelength_m", unit: "m", min: 1.0e-5, max: 6.0e-5, default_value: 2.4e-5, log_scale: true },
    PhysicalParamBound { name: "bow.rosin_asperity_depth", unit: "ratio", min: 0.02, max: 0.22, default_value: 0.08, log_scale: false },
    PhysicalParamBound { name: "bow.rosin_long_coupling", unit: "ratio", min: 0.01, max: 0.95, default_value: 0.20, log_scale: true },
    PhysicalParamBound { name: "string.damping_scale", unit: "ratio", min: 0.50, max: 1.35, default_value: 0.95, log_scale: true },
    PhysicalParamBound { name: "string.hf_loss_scale", unit: "ratio", min: 0.40, max: 2.80, default_value: 1.25, log_scale: true },
    PhysicalParamBound { name: "string.torsion_couple", unit: "ratio", min: 0.18, max: 0.85, default_value: 0.40, log_scale: false },
    PhysicalParamBound { name: "string.sav_alpha_scale", unit: "ratio", min: 0.10, max: 3.50, default_value: 1.00, log_scale: true },
    PhysicalParamBound { name: "bridge.coupling_kappa", unit: "N*s/m", min: 5.0, max: 45.0, default_value: 16.0, log_scale: true },
    PhysicalParamBound { name: "corpus.a0_freq_hz", unit: "Hz", min: 258.0, max: 292.0, default_value: 272.0, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_minus_hz", unit: "Hz", min: 432.0, max: 488.0, default_value: 468.0, log_scale: false },
    PhysicalParamBound { name: "corpus.b1_plus_hz", unit: "Hz", min: 505.0, max: 562.0, default_value: 536.0, log_scale: false },
    PhysicalParamBound { name: "corpus.bridge_hill_hz", unit: "Hz", min: 2_000.0, max: 3_300.0, default_value: 2_450.0, log_scale: true },
    PhysicalParamBound { name: "corpus.bridge_hill_gain", unit: "ratio", min: 0.60, max: 2.80, default_value: 0.90, log_scale: true },
    PhysicalParamBound { name: "corpus.upper_sheen_gain", unit: "ratio", min: 0.12, max: 3.50, default_value: 0.35, log_scale: true },
    PhysicalParamBound { name: "corpus.long_bridge_hp_hz", unit: "Hz", min: 1_200.0, max: 5_500.0, default_value: 2_600.0, log_scale: true },
    PhysicalParamBound { name: "corpus.damping_scale", unit: "ratio", min: 0.72, max: 2.20, default_value: 0.92, log_scale: true },
    PhysicalParamBound { name: "cavity.rad_mix", unit: "ratio", min: 0.12, max: 1.20, default_value: 0.35, log_scale: true },
    PhysicalParamBound { name: "room.fdn_rt60_s", unit: "s", min: 0.12, max: 0.30, default_value: 0.26, log_scale: true },
    PhysicalParamBound { name: "room.fdn_wet", unit: "ratio", min: 0.01, max: 0.11, default_value: 0.06, log_scale: false },
];

/// Verified Stradivarius Concert Violin geometric & acoustic profile (`A0=274, B1-=462, B1+=540, BH=2450 Hz`).
pub const VIOLIN_PROFILE: BowedFamilyProfile = BowedFamilyProfile {
    slug: "concert_violin",
    strings: VIOLIN_STRING_SPECS,
    param_bounds: &VIOLIN_PARAM_BOUNDS,
    default_active_string: 2,
    low_modes: [
        // 0: B_0 fingerboard-neck-scroll structural mode (~186 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::A0, freq_ratio: 0.680, q_factor: 16.0, bridge_v: 0.34, bridge_h_ratio: 0.35, cavity_area: 0.010, rad: 0.40 },
        // 1: CBR C-bout rhomboidal shear mode (~373 Hz; warm lower body)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.808, q_factor: 11.5, bridge_v: 0.52, bridge_h_ratio: 0.38, cavity_area: 0.048, rad: 0.80 },
        // 2: CBR/B1- upper shoulder (~417 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 0.903, q_factor: 11.5, bridge_v: 0.54, bridge_h_ratio: 0.38, cavity_area: 0.052, rad: 0.86 },
        // 3: B1- main breathing monopole mode (~462 Hz; damped wooden Q prevents comb spike)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Minus, freq_ratio: 1.000, q_factor: 8.5, bridge_v: 0.58, bridge_h_ratio: 0.38, cavity_area: 0.074, rad: 0.86 },
        // 4: B1+ primary spruce-plate monopole radiator (~540 Hz)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.000, q_factor: 8.5, bridge_v: 0.60, bridge_h_ratio: 0.38, cavity_area: 0.094, rad: 0.92 },
        // 5: Transition arched-plate mode (~602 Hz; bridges B1+ cleanly into D5)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.115, q_factor: 9.0, bridge_v: 0.56, bridge_h_ratio: 0.38, cavity_area: 0.036, rad: 0.90 },
        // 6: Mid-body arched plate mode (~670 Hz; eliminates E5/F5 antiresonance canyon)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.240, q_factor: 9.5, bridge_v: 0.56, bridge_h_ratio: 0.38, cavity_area: 0.010, rad: 0.90 },
        // 7: Upper-transition arched plate mode (~740 Hz; smooth handoff into 778 Hz continuum)
        BowedLowModeSpec { anchor: LowModeAnchor::B1Plus, freq_ratio: 1.370, q_factor: 9.5, bridge_v: 0.52, bridge_h_ratio: 0.38, cavity_area: 0.005, rad: 0.84 },
    ],
    cavity_vol_m3: 0.0020,
    fhole_area_m2: 0.0012,
    cavity_q: 15.0,
    cavity_rad_scale: 34.0,
    continuum_start_ratio: 1.44,
    continuum_ref_hz: 520.0,
    continuum_q_base: 19.0,
    continuum_q_hf_drop: 0.24,
    continuum_bridge_scale: 0.30,
    continuum_rad_scale: 0.52,
    chest_center_hz: 860.0,
    continuum_mid_weight: 0.26,
    continuum_bh_width: 0.44,
    continuum_bh_weight: 0.72,
    continuum_bridge_lp_hz: 10_500.0,
    plate_lp_hz: 5_200.0,
    upper_air_start_hz: 4_800.0,
    corpus_f_max_hz: 16_500.0,
    bridge_notch_hz: 11_500.0,
    bridge_lever_per_kappa: 0.045,
    bow_sigma_0: 8_500.0,
    bow_sigma_1: 0.13,
    bow_sigma_2: 0.010,
    bow_force_clamp: (0.008, 1.85),
    ribbon_half_width_m: 0.0040,
    stop_force_len_exp: 0.0,
    // Crisp Guettler (2002) bow speak (matched v_pre >= f_pre inside Schelleng corridor for
    // zero-scratch Helmholtz lock and realistic wooden corpus bloom) + smooth 4.2 ms détaché
    // bow-stop deceleration & lift-off into natural unbowed string ringdown during phrase rests.
    bow_tau_v: (0.0044, 0.012),
    bow_tau_f: (0.0046, 0.0042),
    bow_preengage_force: 0.20,
    bow_preengage_vel: 0.22,
    slur_gap_max_s: 0.0,
    slur_vel_dip: 0.84,
    attack_grab_force_boost: 0.28,
    attack_grab_tau_s: 0.014,
    bow_hair_mass_kg: 4.5e-4,
    thermal_stribeck_expand: 2.6,
    long_bridge_scale: 0.42,
    fingertip_hf_damp: 0.15,
    rest_damp_scale: 1.03,
    rest_damp_floor_s_inv: 2.50,
    bow_turn_dip_s: 0.0085,
    pitch_glide_tau_s: 0.0012,
    auto_vibrato_semi: 0.065,
    intonation_comp_semi: -0.175,
    // Close-mic studio prime delay lengths (~5.90..24.73 ms at 48 kHz, all < Fwht16 2048 stride).
    fdn_primes_48k: [
        283.0, 337.0, 389.0, 443.0, 499.0, 557.0, 613.0, 673.0, 733.0, 797.0, 859.0, 929.0,
        997.0, 1063.0, 1129.0, 1187.0,
    ],
    fdn_modes: [3, 5, 7, 9, 11, 13, 15, 17, 20, 23, 27, 32, 38, 45, 53, 62],
    fdn_lp_cutoff_hz: 4_200.0,
    fdn_port_angle: 0.028,
    output_gain: 900.0,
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

    /// Constructs a [`ConcertViolin`] from a Stage-1 SI preset and optional Stage-2 passive
    /// [`PassiveBodyBpttPreset`].
    pub fn from_presets(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
        bptt_preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<Self, &'static str> {
        let mut v = Self::from_preset(sample_rate_hz, preset)?;
        if let Some(bp) = bptt_preset {
            v.apply_body_bptt_preset(bp)?;
        }
        Ok(v)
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

    /// Borrows the 4 physical violin strings (telemetry & verification).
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
