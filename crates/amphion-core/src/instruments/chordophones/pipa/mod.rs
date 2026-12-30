//! Multiphysics 4-string Chinese **Pipa** (`Pipa`, 琵琶) built on Amphion's Layer-2.5
//! [`super::plucked`] substrate and 4-primitive Port-Hamiltonian narrow waist.
//!
//! - 4 steel-core nylon-wound strings (`A2, D3, E3, A3`, `L = 0.750 m`), 2-polarization
//!   stiff `ModalBank`s with DAFx25 `QuarticStretching` SAV, and tall-fret (`6相24品`)
//!   unilateral `UnilateralBarrierBedSav` snap/buzz barriers.
//! - 5-finger bidirectional false-nail (`假指甲`) live `PluckExciter` supporting alternating
//!   `弹挑`, cyclic 5-digit `轮指` tremolos, and isolated per-string `推拉弦` bends.
//! - Sealed pear-wood shell + Wutong soundboard (`128` modes, zero soundhole) stiffened by
//!   closed-cavity pneumatic air spring (`Delta w^2 = K_air * A_k^2 / m_k`) and 5-port
//!   simultaneous conservative `复手` Schur bridge coupling.

use super::plucked::{
    BoundedParams, PluckedBodyProfile, PluckedBodyTuning, PluckedBridgeCoupling, PluckedCavityKind,
    PluckedContinuumZone, PluckedEngine, PluckedEngineConfig, PluckedLowModeSpec, PluckedResonator,
    PluckedString, PluckedStringParams, PluckedStringSpec, PluckTriggerParams, SoundboardShape,
    hertz_contact_stiffness,
};
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PassiveBodyBaseline, PassiveBodyBpttPreset,
    PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};

/// Standard 4-string Chinese concert Pipa (`A2=45, D3=50, E3=52, A3=57`).
pub const NUM_PIPA_STRINGS: usize = 4;
/// Number of pure-SI calibratable physical parameters for [`Pipa`].
pub const PIPA_PARAM_COUNT: usize = 31;
/// Orthotropic Wutong soundboard modes (SIMD-aligned multiple of 8).
pub const PIPA_TOP_MODES: usize = 128;

const PIPA_MIC_DISTANCE_M: f64 = 0.48;
const OUTPUT_GAIN: f64 = 0.12;
const LUNZHI_WINDOW_S: f64 = 0.145;

/// 5-finger `轮指` digit profile `(pos_shift_m, width_mult, angle_offset_rad, dir_sign)`
/// in authentic order `食 -> 中 -> 名 -> 小 -> 大`.
const LUNZHI_DIGITS: [(f64, f64, f64, f64); 5] = [
    (0.0020, 0.96, 0.14, 1.0),   // 食指 index (弹 outward)
    (0.0055, 0.92, 0.20, 1.0),   // 中指 middle (outward)
    (0.0030, 0.88, 0.12, 1.0),   // 无名指 ring (outward)
    (-0.0020, 0.84, 0.04, 1.0),  // 小指 pinky (outward)
    (-0.0055, 1.12, 0.18, -1.0), // 大指 thumb (挑 inward)
];

/// Concert Pipa open string specifications (`L = 0.750 m`, steel-core nylon-wound strings).
pub const PIPA_STRING_SPECS: [PluckedStringSpec; NUM_PIPA_STRINGS] = [
    PluckedStringSpec { open_midi: 45, open_freq_hz: 110.000_000, open_length_m: 0.750, linear_mass_kg_m: 2.497e-3, tension_n: 68.0, inharm_b: 1.8e-5, axial_ea_n: 3_800.0, is_wound: true },
    PluckedStringSpec { open_midi: 50, open_freq_hz: 146.832_384, open_length_m: 0.750, linear_mass_kg_m: 1.278e-3, tension_n: 62.0, inharm_b: 2.3e-5, axial_ea_n: 3_300.0, is_wound: true },
    PluckedStringSpec { open_midi: 52, open_freq_hz: 164.813_778, open_length_m: 0.750, linear_mass_kg_m: 0.916e-3, tension_n: 56.0, inharm_b: 2.8e-5, axial_ea_n: 2_900.0, is_wound: true },
    PluckedStringSpec { open_midi: 57, open_freq_hz: 220.000_000, open_length_m: 0.750, linear_mass_kg_m: 0.478e-3, tension_n: 52.0, inharm_b: 3.4e-5, axial_ea_n: 2_500.0, is_wound: false },
];

/// Compact validated pure-SI physical parameter storage for [`Pipa`].
pub type PipaPhysicalParams = BoundedParams<PIPA_PARAM_COUNT>;

/// Strictly passive pure-SI calibration bounds for [`Pipa`] (zero `GRANDFATHERED_NON_SI` debt).
pub const PIPA_PARAM_BOUNDS: [PhysicalParamBound; PIPA_PARAM_COUNT] = [
    PhysicalParamBound { name: "nail.distance_m", unit: "m", min: 0.040, max: 0.145, default_value: 0.068, log_scale: false },
    PhysicalParamBound { name: "nail.contact_width_m", unit: "m", min: 0.00035, max: 0.0032, default_value: 0.0009, log_scale: true },
    PhysicalParamBound { name: "nail.force_min_n", unit: "N", min: 0.03, max: 0.30, default_value: 0.10, log_scale: true },
    PhysicalParamBound { name: "nail.force_max_n", unit: "N", min: 3.0, max: 18.0, default_value: 7.2, log_scale: true },
    PhysicalParamBound { name: "nail.stiffness_n_m", unit: "N/m", min: 800.0, max: 12_000.0, default_value: 5_200.0, log_scale: true },
    PhysicalParamBound { name: "nail.damping_ns_m", unit: "N*s/m", min: 0.010, max: 0.25, default_value: 0.042, log_scale: true },
    PhysicalParamBound { name: "nail.release_time_s", unit: "s", min: 0.0010, max: 0.0042, default_value: 0.0020, log_scale: true },
    PhysicalParamBound { name: "nail.angle_rad", unit: "rad", min: 0.25, max: 1.08, default_value: 0.62, log_scale: false },
    PhysicalParamBound { name: "nail.lunzhi_damp_s_inv", unit: "1/s", min: 180.0, max: 3_200.0, default_value: 950.0, log_scale: true },
    PhysicalParamBound { name: "string.sigma0_s_inv", unit: "1/s", min: 0.80, max: 10.0, default_value: 2.40, log_scale: true },
    PhysicalParamBound { name: "string.sigma1_s_inv_khz", unit: "1/(s*kHz)", min: 0.60, max: 12.0, default_value: 2.20, log_scale: true },
    PhysicalParamBound { name: "string.hf_loss_s_inv_khz2", unit: "1/(s*kHz^2)", min: 0.10, max: 5.00, default_value: 0.45, log_scale: true },
    PhysicalParamBound { name: "string.release_damp_s_inv", unit: "1/s", min: 0.50, max: 48.0, default_value: 12.0, log_scale: true },
    PhysicalParamBound { name: "string.pol_detune_ratio", unit: "ratio", min: 0.0001, max: 0.0020, default_value: 0.00055, log_scale: true },
    PhysicalParamBound { name: "string.axial_ea_ratio", unit: "ratio", min: 0.08, max: 1.25, default_value: 0.48, log_scale: true },
    PhysicalParamBound { name: "fret.clearance_m", unit: "m", min: 0.0007, max: 0.0030, default_value: 0.0016, log_scale: true },
    PhysicalParamBound { name: "fret.stiffness_n_m", unit: "N/m", min: 8.0e4, max: 2.5e7, default_value: 2.4e6, log_scale: true },
    PhysicalParamBound { name: "bridge.lever_ratio", unit: "ratio", min: 0.30, max: 2.20, default_value: 1.05, log_scale: true },
    PhysicalParamBound { name: "body.cavity_volume_m3", unit: "m^3", min: 2.0e-3, max: 7.5e-3, default_value: 3.6e-3, log_scale: true },
    PhysicalParamBound { name: "body.t1_freq_hz", unit: "Hz", min: 440.0, max: 920.0, default_value: 560.0, log_scale: false },
    PhysicalParamBound { name: "body.top_mass_kg", unit: "kg", min: 0.050, max: 0.220, default_value: 0.095, log_scale: true },
    PhysicalParamBound { name: "body.q_factor", unit: "ratio", min: 4.5, max: 24.0, default_value: 11.0, log_scale: true },
    PhysicalParamBound { name: "body.hf_rolloff_hz", unit: "Hz", min: 3_000.0, max: 13_000.0, default_value: 6_800.0, log_scale: true },
    PhysicalParamBound { name: "body.plate_radius_m", unit: "m", min: 0.060, max: 0.220, default_value: 0.160, log_scale: false },
    PhysicalParamBound { name: "room.rt60_s", unit: "s", min: 0.10, max: 0.55, default_value: 0.28, log_scale: true },
    PhysicalParamBound { name: "nail.tip_radius_m", unit: "m", min: 6.0e-5, max: 1.2e-3, default_value: 1.8e-4, log_scale: true },
    PhysicalParamBound { name: "nail.tip_mass_kg", unit: "kg", min: 3.0e-5, max: 8.0e-4, default_value: 1.2e-4, log_scale: true },
    PhysicalParamBound { name: "nail.bevel_angle_rad", unit: "rad", min: 0.30, max: 1.15, default_value: 0.60, log_scale: false },
    PhysicalParamBound { name: "nail.friction_mu_kinetic", unit: "ratio", min: 0.05, max: 0.60, default_value: 0.18, log_scale: false },
    PhysicalParamBound { name: "nail.friction_delta_mu", unit: "ratio", min: 0.0, max: 0.45, default_value: 0.10, log_scale: false },
    PhysicalParamBound { name: "nail.youngs_modulus_pa", unit: "Pa", min: 4.0e8, max: 2.0e10, default_value: 5.0e9, log_scale: true },
];

const P_NAIL_DIST: usize = 0;
const P_NAIL_WIDTH: usize = 1;
const P_NAIL_FMIN: usize = 2;
const P_NAIL_FMAX: usize = 3;
const P_NAIL_K: usize = 4;
const P_NAIL_C: usize = 5;
const P_NAIL_TAU: usize = 6;
const P_NAIL_ANGLE: usize = 7;
const P_NAIL_LUNZHI: usize = 8;
const P_STR_S0: usize = 9;
const P_STR_S1: usize = 10;
const P_STR_S2: usize = 11;
const P_STR_REL: usize = 12;
const P_STR_DET: usize = 13;
const P_STR_EA: usize = 14;
const P_FRET_CLR: usize = 15;
const P_FRET_K: usize = 16;
const P_BR_LEVER: usize = 17;
const P_BODY_VOL: usize = 18;
const P_BODY_T1: usize = 19;
const P_BODY_MASS: usize = 20;
const P_BODY_Q: usize = 21;
const P_BODY_HF: usize = 22;
const P_ROOM_RT60: usize = 24;
const P_NAIL_TIP_RAD: usize = 25;
const P_NAIL_TIP_MASS: usize = 26;
const P_NAIL_BEVEL: usize = 27;
const P_NAIL_MU_K: usize = 28;
const P_NAIL_DELTA_MU: usize = 29;
const P_NAIL_YOUNGS: usize = 30;

const PIPA_LOW_MODES: [PluckedLowModeSpec; 8] = [
    PluckedLowModeSpec { freq_ratio: 1.00, q_rel: 1.10, zone_weights: [1.18, 0.0, 0.0], area_m2: 0.050, rad_weight: 2.05 },
    PluckedLowModeSpec { freq_ratio: 1.24, q_rel: 1.02, zone_weights: [1.02, 0.0, 0.0], area_m2: 0.018, rad_weight: 1.95 },
    PluckedLowModeSpec { freq_ratio: 1.52, q_rel: 0.94, zone_weights: [0.88, 0.0, 0.0], area_m2: 0.008, rad_weight: 1.78 },
    PluckedLowModeSpec { freq_ratio: 1.84, q_rel: 0.88, zone_weights: [0.76, 0.0, 0.0], area_m2: 0.003, rad_weight: 1.52 },
    PluckedLowModeSpec { freq_ratio: 2.20, q_rel: 0.84, zone_weights: [0.68, 0.0, 0.0], area_m2: 0.001, rad_weight: 1.32 },
    PluckedLowModeSpec { freq_ratio: 2.60, q_rel: 0.80, zone_weights: [0.60, 0.0, 0.0], area_m2: 0.000, rad_weight: 1.22 },
    PluckedLowModeSpec { freq_ratio: 3.06, q_rel: 0.78, zone_weights: [0.54, 0.0, 0.0], area_m2: 0.000, rad_weight: 1.15 },
    PluckedLowModeSpec { freq_ratio: 3.58, q_rel: 0.76, zone_weights: [0.48, 0.0, 0.0], area_m2: 0.000, rad_weight: 1.10 },
];

const PIPA_CONT_ZONES: [PluckedContinuumZone; 1] = [
    PluckedContinuumZone { base: 1.0, slope: 0.0, min_weight: 1.0 },
];

const PIPA_LOW_MODE_ORDERS: [(usize, usize); 8] = [
    (1, 1), (1, 2), (2, 1), (1, 3), (2, 2), (3, 1), (2, 3), (1, 4),
];

const PIPA_BODY_PROFILE: PluckedBodyProfile = PluckedBodyProfile {
    top_modes: PIPA_TOP_MODES,
    bridge_zones: 1,
    soundboard_shape: SoundboardShape::PearShaped {
        max_width_x_m: 0.32,
        length_y_m: 0.58,
        arch_z_m: 0.015,
        tilt_rad: 34.0_f64.to_radians(),
        nx: 5,
        ny: 5,
    },
    low_modes: &PIPA_LOW_MODES,
    low_mode_orders: &PIPA_LOW_MODE_ORDERS,
    continuum_zones: &PIPA_CONT_ZONES,
    low_freq_clamp_hz: (220.0, 14_000.0),
    low_q_floor: 8.0,
    low_sigma_clamp: (16.0, 6_000.0),
    bridge_h_ratio_low: 0.34,
    bridge_h_ratio_cont: 0.32,
    cont_start_from_last_low: true,
    cont_start_ratio: 1.12,
    cont_start_min_hz: 1_350.0,
    cont_end_hz: 14_500.0,
    cont_max_hz: 15_200.0,
    cont_jitter: 0.015,
    cont_q_scale: 0.90,
    cont_q_hf_drop: 0.25,
    cont_q_ref_hz: 3_000.0,
    cont_q_floor: 8.0,
    cont_sigma_clamp: (35.0, 11_000.0),
    cont_wood_lp_exp: 0.58,
    cont_bridge_lp_hz: 9_000.0,
    cont_bridge_lp_exp: 0.22,
    cont_bridge_amp: 0.56,
    cont_rad_amp: 1.65,
    fdn_subspace_modes: 64,
    fdn_port_angle: 0.088,
    fdn_rt60_clamp: (0.06, 0.70),
    cav_q_ratio: 0.65,
    cav_q_clamp: (4.0, 14.0),
    cav_a0_clamp_hz: (55.0, 145.0),
};

/// Multiphysics 4-string Chinese Concert Pipa implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct Pipa {
    params: PipaPhysicalParams,
    engine: PluckedEngine,
    lunzhi_digit: usize,
    last_plucked_string: usize,
    last_any_pluck_sample: u64,
}

impl Pipa {
    /// Constructs a concert 4-string Pipa with default pure-SI parameters.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::with_params(sample_rate_hz, BoundedParams::defaults(&PIPA_PARAM_BOUNDS))
    }

    /// Constructs a [`Pipa`] from a strictly validated [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        Self::with_params(
            sample_rate_hz,
            BoundedParams::from_preset(preset, "pipa", &PIPA_PARAM_BOUNDS)?,
        )
    }

    /// Constructs a [`Pipa`] from a Stage-1 SI preset and optional Stage-2 passive
    /// [`PassiveBodyBpttPreset`].
    pub fn from_presets(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
        bptt_preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<Self, &'static str> {
        let mut p = Self::from_preset(sample_rate_hz, preset)?;
        if let Some(bp) = bptt_preset {
            p.apply_body_bptt_preset(bp)?;
        }
        Ok(p)
    }

    /// Constructs a [`Pipa`] from explicit [`PipaPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: PipaPhysicalParams,
    ) -> Result<Self, &'static str> {
        let st_params = Self::string_params(&params);
        let body_tuning = Self::body_tuning(&params, 1.0, 1.0);
        let engine = PluckedEngine::new(
            PluckedEngineConfig {
                string_specs: &PIPA_STRING_SPECS,
                string_params: &st_params,
                body_profile: &PIPA_BODY_PROFILE,
                body_tuning: &body_tuning,
                bridge_coupling: PluckedBridgeCoupling {
                    v_clamp: (0.05, 3.2),
                    h_ratio: 0.28,
                    pol_ratio: 1.8,
                },
                default_last_string: 3,
                output_gain: OUTPUT_GAIN,
                sympathetic_bridge_coupling: false,
            },
            sample_rate_hz,
        )?;
        let mut p = Self {
            params,
            engine,
            lunzhi_digit: 0,
            last_plucked_string: 0,
            last_any_pluck_sample: 0,
        };
        p.apply_all_params_internal();
        Ok(p)
    }

    /// Borrows the active pure-SI physical parameters.
    pub fn physical_params(&self) -> &PipaPhysicalParams {
        &self.params
    }

    /// Borrows all 4 physical strings.
    #[inline]
    pub fn strings(&self) -> &[PluckedString] {
        self.engine.strings()
    }

    /// Borrows the coupled soundboard resonator.
    #[inline]
    pub fn body(&self) -> &PluckedResonator {
        self.engine.body()
    }

    /// Returns the most recent per-frame coupled vertical & horizontal bridge impulses `(N * s)`.
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.engine.last_bridge_drive()
    }

    /// Returns the most recent per-frame cavity monopole radiation contribution (`0.0`, sealed shell).
    #[inline]
    pub fn last_cavity_rad(&self) -> f64 {
        self.engine.last_cavity_rad()
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] for Stage-2 BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        self.engine.body_bptt_baseline()
    }

    /// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the coupled soundbox.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        if preset.instrument != "pipa" {
            return Err("BPTT preset instrument slug mismatch");
        }
        self.engine.apply_body_bptt_preset(preset)
    }

    /// Steps one frame returning `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h))`.
    pub fn step_frame_with_bridge_drive(&mut self) -> ((f64, f64), (f64, f64)) {
        self.engine.step_frame_with_bridge_drive()
    }

    /// Steps one frame in `f64` precision.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        self.engine.step_frame_f64()
    }

    fn string_params(p: &PipaPhysicalParams) -> PluckedStringParams {
        PluckedStringParams {
            sigma0_s_inv: p.get(P_STR_S0),
            sigma1_s_inv_khz: p.get(P_STR_S1),
            hf_loss_s_inv_khz2: p.get(P_STR_S2),
            release_damp_s_inv: p.get(P_STR_REL),
            pol_detune_ratio: p.get(P_STR_DET),
            axial_ea_ratio: p.get(P_STR_EA),
            horiz_damp_ratio: 0.70,
            fret_barrier: Some((p.get(P_FRET_CLR), p.get(P_FRET_K), 0.055)),
        }
    }

    fn body_tuning(p: &PipaPhysicalParams, size: f64, room_mix: f64) -> PluckedBodyTuning {
        PluckedBodyTuning {
            cavity: PluckedCavityKind::SealedAirSpring {
                cavity_vol_m3: p.get(P_BODY_VOL),
            },
            t1_freq_hz: p.get(P_BODY_T1),
            top_mass_kg: p.get(P_BODY_MASS),
            q_factor: p.get(P_BODY_Q),
            hf_rolloff_hz: p.get(P_BODY_HF),
            mic_distance_m: PIPA_MIC_DISTANCE_M,
            room_rt60_s: p.get(P_ROOM_RT60),
            size_scale: size,
            room_mix,
            zone_gains: [1.0, 1.0, 1.0],
        }
    }

    /// Ergonomic 4-string concert Pipa fingering allocator across `6相24品` (`0..=24` frets).
    fn allocate_string_for_note(&self, midi: u8) -> usize {
        for (idx, st) in self.engine.strings().iter().enumerate() {
            if st.spec.open_midi == midi {
                return idx;
            }
        }
        let mut best_idx = 0_usize;
        let mut best_cost = f64::INFINITY;
        for (idx, st) in self.engine.strings().iter().enumerate() {
            if midi < st.spec.open_midi {
                continue;
            }
            let fret = midi - st.spec.open_midi;
            if fret > 24 {
                continue;
            }
            let same_bonus = if st.active_midi == midi && st.last_pluck_seq > 0 { -5.5 } else { 0.0 };
            let busy = if st.key_down && st.active_midi != midi { 4.5 } else { 0.0 };
            let cost = f64::from(fret) * 0.85 - (idx as f64) * 0.35 + busy + same_bonus;
            if cost < best_cost {
                best_cost = cost;
                best_idx = idx;
            }
        }
        if best_cost.is_finite() {
            best_idx
        } else if midi < PIPA_STRING_SPECS[0].open_midi {
            0
        } else {
            NUM_PIPA_STRINGS - 1
        }
    }

    fn apply_all_params_internal(&mut self) {
        let m = self.engine.macro_modifiers();
        let st_params = Self::string_params(&self.params);
        let lossless = self.engine.lossless_audit();
        let w_prim = self.params.get(P_NAIL_WIDTH);
        let w_edge = (0.78 * w_prim).clamp(0.00025, w_prim);
        let nail_dist = self.params.get(P_NAIL_DIST);
        let release_damp = self.params.get(P_STR_REL);
        let mut work_j = 0.0_f64;
        for st in self.engine.strings_mut() {
            let beta = ((nail_dist + m.exciter_pos_delta * 0.05) / st.active_length_m)
                .clamp(0.06, 0.44);
            work_j += st.tune_fretted(st.active_midi, &st_params, m.inharm, m.decay, beta, w_prim, w_edge, 0.22);
            if !st.key_down && !lossless {
                st.apply_release_damping(release_damp);
            }
        }
        self.engine.record_external_work_j(work_j);
        self.engine.set_bridge_lever_ratio(self.params.get(P_BR_LEVER));
        let tuning = Self::body_tuning(&self.params, m.size, m.mic_wet);
        self.engine.apply_body_tuning(&tuning);
    }
}

impl Instrument for Pipa {
    fn prepare(&mut self, sample_rate_hz: f64, _max_block_frames: usize) -> Result<(), &'static str> {
        self.engine.prepare(sample_rate_hz)
    }

    fn reset(&mut self) {
        let st_params = Self::string_params(&self.params);
        let nail_dist = self.params.get(P_NAIL_DIST);
        let rel = self.params.get(P_STR_REL);
        self.engine.reset(
            &st_params,
            |st| (nail_dist / st.spec.open_length_m).clamp(0.06, 0.42),
            Some(rel),
        );
        self.lunzhi_digit = 0;
        self.last_plucked_string = 0;
        self.last_any_pluck_sample = 0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        self.note_on_channel(0, note, velocity);
    }

    fn note_on_channel(&mut self, channel: u8, note: u8, velocity: f64) {
        let ch = channel & 0x0F;
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off_channel(ch, note);
            return;
        }
        let s_idx = self.allocate_string_for_note(note);
        let m = self.engine.macro_modifiers();
        let st_params = Self::string_params(&self.params);
        let seq = self.engine.next_pluck_seq();
        let now = self.engine.sample_counter();
        let dt = self.engine.dt();
        let expr = self.engine.expression();
        let bend = self.engine.channel_pitch_bend_semi(ch);
        let lossless = self.engine.lossless_audit();
        let prev_s = self.last_plucked_string;
        let dt_any = now.saturating_sub(self.last_any_pluck_sample) as f64 * dt;

        let is_lunzhi = {
            let st = &self.engine.strings()[s_idx];
            let dt_same = now.saturating_sub(st.last_pluck_sample) as f64 * dt;
            st.last_pluck_seq > 0 && st.active_midi == note && dt_same < LUNZHI_WINDOW_S
        };
        let is_saofu = !is_lunzhi && seq > 1 && s_idx != prev_s && dt_any < 0.038;
        self.lunzhi_digit = if is_lunzhi {
            (self.lunzhi_digit + 1) % LUNZHI_DIGITS.len()
        } else if seq % 2 == 1 {
            0
        } else {
            4
        };
        let (pos_shift, w_mult, ang_off, digit_dir) = LUNZHI_DIGITS[self.lunzhi_digit];
        let dir_sign = if is_saofu {
            if s_idx > prev_s { 1.0 } else { -1.0 }
        } else {
            digit_dir
        };
        self.last_plucked_string = s_idx;
        self.last_any_pluck_sample = now;
        self.engine.set_last_plucked_string_for_channel(ch, s_idx);

        let st = &mut self.engine.strings_mut()[s_idx];
        st.last_pluck_seq = seq;
        st.last_pluck_sample = now;
        st.active_channel = ch;
        let w_prim = self.params.get(P_NAIL_WIDTH) * w_mult;
        let w_edge = (0.78 * w_prim).clamp(0.00025, w_prim);
        let raw_dist =
            (self.params.get(P_NAIL_DIST) + m.exciter_pos_delta * 0.05 + pos_shift).clamp(0.024, 0.20);
        let fret_len = st.spec.open_length_m
            * 2.0_f64.powf(-f64::from(note.saturating_sub(st.spec.open_midi)) / 12.0);
        let beta = (raw_dist / fret_len.max(0.14)).clamp(0.06, 0.45);
        let vel_eff = (velocity * expr.clamp(0.25, 1.35)).clamp(0.05, 1.0);
        let edge_share = ((0.14 + 0.10 * vel_eff) * m.hardness.clamp(0.5, 1.8)).clamp(0.08, 0.25);
        let fret_work_j =
            st.tune_fretted(note, &st_params, m.inharm, m.decay, beta, w_prim, w_edge, edge_share);
        let bend_work_j = st.update_tension_bend(0.0, 0.0);

        let lunzhi_damp = self.params.get(P_NAIL_LUNZHI);
        let (plant_dur, plant_damp, release_scale) = if is_lunzhi {
            (0.000_10, (lunzhi_damp * 0.18).max(25.0), 0.72)
        } else if is_saofu {
            (0.0, 0.0, 0.78)
        } else {
            (0.000_90, (lunzhi_damp * 1.9).min(4_000.0), 1.0)
        };
        let rho_str = if st.spec.is_wound { 5_200.0 } else { 2_400.0 };
        let string_radius_m = (st.spec.linear_mass_kg_m / (std::f64::consts::PI * rho_str))
            .sqrt()
            .clamp(8.0e-5, 2.0e-3);
        let tip_radius_m = self.params.get(P_NAIL_TIP_RAD);
        let mu_k = self.params.get(P_NAIL_MU_K);
        let mu_s = mu_k + self.params.get(P_NAIL_DELTA_MU);
        let contact_stiffness_hertz =
            hertz_contact_stiffness(self.params.get(P_NAIL_YOUNGS), tip_radius_m, string_radius_m);
        let trigger = PluckTriggerParams {
            velocity: vel_eff,
            beta,
            primary_width_m: w_prim,
            edge_width_m: w_edge,
            edge_share,
            force_min_n: self.params.get(P_NAIL_FMIN),
            force_max_n: self.params.get(P_NAIL_FMAX),
            stiffness_n_m: self.params.get(P_NAIL_K) * m.hardness,
            damping_ns_m: self.params.get(P_NAIL_C),
            release_time_s: self.params.get(P_NAIL_TAU) * release_scale,
            angle_rad: dir_sign * (self.params.get(P_NAIL_ANGLE) + ang_off).clamp(0.12, 1.48),
            plant_duration_s: plant_dur,
            plant_damp_s_inv: plant_damp,
            inharm_mod: m.inharm,
            slip_width_m: tip_radius_m,
            tip_mass_kg: self.params.get(P_NAIL_TIP_MASS),
            friction_mu_static: mu_s,
            friction_mu_kinetic: mu_k,
            contact_stiffness_hertz,
            string_radius_m,
            bevel_angle_rad: self.params.get(P_NAIL_BEVEL),
        };
        st.trigger_pluck(&trigger, lossless);
        self.engine.record_external_work_j(fret_work_j + bend_work_j);
        self.engine.set_channel_pitch_bend(ch, bend);
    }

    fn note_off(&mut self, note: u8) {
        let base_rel = self.params.get(P_STR_REL);
        let now = self.engine.sample_counter();
        let dt = self.engine.dt();
        self.engine.note_off(note, |st| {
            let dt_since_pluck = now.saturating_sub(st.last_pluck_sample) as f64 * dt;
            if dt_since_pluck < LUNZHI_WINDOW_S {
                // Consecutive rapid lunzhi strokes connect legato without harsh mute chop.
                0.0
            } else {
                base_rel * if st.active_fret == 0 { 0.42 } else { 1.0 }
            }
        });
    }

    fn note_off_channel(&mut self, channel: u8, note: u8) {
        let base_rel = self.params.get(P_STR_REL);
        let now = self.engine.sample_counter();
        let dt = self.engine.dt();
        self.engine.note_off_channel(channel, note, |st| {
            let dt_since_pluck = now.saturating_sub(st.last_pluck_sample) as f64 * dt;
            if dt_since_pluck < LUNZHI_WINDOW_S {
                0.0
            } else {
                base_rel * if st.active_fret == 0 { 0.42 } else { 1.0 }
            }
        });
    }

    fn set_pedal(&mut self, pedal: f64) { self.engine.set_pedal(pedal); }
    fn set_pitch_bend(&mut self, semitones: f64) { self.engine.set_pitch_bend(semitones); }
    fn set_channel_pitch_bend(&mut self, channel: u8, semitones: f64) {
        self.engine.set_channel_pitch_bend(channel, semitones);
    }
    fn set_expression(&mut self, value: f64) { self.engine.set_expression(value); }
    fn set_macros(&mut self, params: &MacroParams) {
        if self.engine.set_macros(params) {
            self.apply_all_params_internal();
        }
    }
    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.engine.process_block(out_left, out_right);
    }
    fn set_lossless_audit(&mut self, enabled: bool) { self.engine.set_lossless_audit(enabled); }
    fn energy_ledger(&self) -> EnergyLedger { self.engine.energy_ledger() }
    fn primitive_usage(&self) -> PrimitiveUsageCounters { self.engine.primitive_usage() }
    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> { None }
    fn apply_body_bptt_preset(
        &mut self,
        preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        match preset {
            Some(p) => Self::apply_body_bptt_preset(self, p),
            None => {
                self.engine.clear_body_bptt_preset();
                Ok(())
            }
        }
    }
    fn physical_param_specs(&self) -> &[PhysicalParamBound] { &PIPA_PARAM_BOUNDS }
    fn get_physical_params(&self, out: &mut [f64]) { self.params.write_slice(out); }
    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = BoundedParams::from_slice(theta, &PIPA_PARAM_BOUNDS)?;
        self.apply_all_params_internal();
        let size = self.engine.macro_modifiers().size;
        self.engine
            .rebuild_body_radiation(PIPA_MIC_DISTANCE_M, size)?;
        Ok(())
    }
}
