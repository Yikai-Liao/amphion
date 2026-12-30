//! Multiphysics 21-string Chinese **Guzheng** (`Guzheng`, 古筝) built on Amphion's
//! Layer-2.5 [`super::plucked`] substrate and 4-primitive Port-Hamiltonian narrow waist.
//!
//! - 21 steel-core nylon-wound strings (`D2..D6`, D-major pentatonic), 2-polarization
//!   stiff `ModalBank`s with DAFx25 `QuarticStretching` SAV, and live `PluckExciter` with
//!   automatic rapid `摇指` alternation.
//! - Per-string left-hand tension-press pitch bend (`按音 / 滑音 / 颤音`): chromatic notes
//!   pre-press the nearest lower pentatonic string, and live MIDI pitch bend bends only
//!   currently held / most recently plucked string(s).
//! - 3 spatial `雁柱` bridge zones (7 strings each, 8-port Schur coupling) on a 1.63 m
//!   arched Paulownia soundboard (`128` modes) with coupled bottom Helmholtz soundholes.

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
use crate::phs::radiation::AperturePort3D;
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};

/// Standard concert 21-string Chinese Guzheng (`D2..D6`, D-major pentatonic).
pub const NUM_GUZHENG_STRINGS: usize = 21;
/// Number of pure-SI calibratable physical parameters for [`Guzheng`].
pub const GUZHENG_PARAM_COUNT: usize = 31;
/// Orthotropic arched Paulownia soundboard modes (SIMD-aligned multiple of 8).
pub const GUZHENG_TOP_MODES: usize = 128;
/// Spatial `雁柱` bridge zones along the 1.63 m soundboard (7 strings per zone -> 8-port Schur).
pub const GUZHENG_BRIDGE_ZONES: usize = 3;

const GUZHENG_CAVITY_VOL_M3: f64 = 0.038;
const OUTPUT_GAIN: f64 = 0.16;
const YAOZHI_WINDOW_S: f64 = 0.135;

/// Concert D-major pentatonic open MIDI pitches (`D2, E2, F#2, A2, B2, ..., D6`).
pub const GUZHENG_OPEN_MIDIS: [u8; NUM_GUZHENG_STRINGS] = [
    38, 40, 42, 45, 47, 50, 52, 54, 57, 59, 62, 64, 66, 69, 71, 74, 76, 78, 81, 83, 86,
];

/// Compact validated pure-SI physical parameter storage for [`Guzheng`].
pub type GuzhengPhysicalParams = BoundedParams<GUZHENG_PARAM_COUNT>;

/// Builds verified SI string specs for a 1.63 m S-curved 21-string concert Guzheng.
pub fn build_guzheng_string_specs() -> [PluckedStringSpec; NUM_GUZHENG_STRINGS] {
    core::array::from_fn(|i| {
        let u = i as f64 / (NUM_GUZHENG_STRINGS - 1) as f64;
        let open_midi = GUZHENG_OPEN_MIDIS[i];
        let open_freq_hz = 440.0 * 2.0_f64.powf((f64::from(open_midi) - 69.0) / 12.0);
        let open_length_m = 1.18 * (0.24 / 1.18_f64).powf(u.powf(1.06));
        let tension_n = 112.0 - 54.0 * u;
        let c_wave = 2.0 * open_length_m * open_freq_hz;
        PluckedStringSpec {
            open_midi,
            open_freq_hz,
            open_length_m,
            linear_mass_kg_m: tension_n / (c_wave * c_wave),
            tension_n,
            inharm_b: 1.2e-5 * (5.2_f64).powf(u),
            axial_ea_n: 19_500.0 - 11_500.0 * u,
            is_wound: i < 14,
        }
    })
}

/// Strictly passive pure-SI calibration bounds for [`Guzheng`] (zero `GRANDFATHERED_NON_SI` debt).
pub const GUZHENG_PARAM_BOUNDS: [PhysicalParamBound; GUZHENG_PARAM_COUNT] = [
    PhysicalParamBound { name: "pick.distance_ratio", unit: "ratio", min: 0.10, max: 0.28, default_value: 0.155, log_scale: false },
    PhysicalParamBound { name: "pick.contact_width_m", unit: "m", min: 0.00045, max: 0.0065, default_value: 0.0014, log_scale: true },
    PhysicalParamBound { name: "pick.force_min_n", unit: "N", min: 0.04, max: 0.35, default_value: 0.14, log_scale: true },
    PhysicalParamBound { name: "pick.force_max_n", unit: "N", min: 2.5, max: 14.0, default_value: 6.2, log_scale: true },
    PhysicalParamBound { name: "pick.stiffness_n_m", unit: "N/m", min: 600.0, max: 12_000.0, default_value: 3_200.0, log_scale: true },
    PhysicalParamBound { name: "pick.damping_ns_m", unit: "N*s/m", min: 0.012, max: 0.30, default_value: 0.055, log_scale: true },
    PhysicalParamBound { name: "pick.release_time_s", unit: "s", min: 0.0010, max: 0.0065, default_value: 0.0022, log_scale: true },
    PhysicalParamBound { name: "pick.angle_rad", unit: "rad", min: 0.15, max: 1.25, default_value: 0.55, log_scale: false },
    PhysicalParamBound { name: "pick.yaozhi_damp_s_inv", unit: "1/s", min: 120.0, max: 2_400.0, default_value: 620.0, log_scale: true },
    PhysicalParamBound { name: "string.sigma0_s_inv", unit: "1/s", min: 0.85, max: 4.20, default_value: 1.55, log_scale: true },
    PhysicalParamBound { name: "string.sigma1_s_inv_khz", unit: "1/(s*kHz)", min: 1.05, max: 9.00, default_value: 2.40, log_scale: true },
    PhysicalParamBound { name: "string.hf_loss_s_inv_khz2", unit: "1/(s*kHz^2)", min: 0.40, max: 4.50, default_value: 1.10, log_scale: true },
    PhysicalParamBound { name: "string.release_damp_s_inv", unit: "1/s", min: 0.05, max: 12.0, default_value: 0.85, log_scale: true },
    PhysicalParamBound { name: "string.pol_detune_ratio", unit: "ratio", min: 0.0001, max: 0.0018, default_value: 0.00045, log_scale: true },
    PhysicalParamBound { name: "string.axial_ea_ratio", unit: "ratio", min: 0.08, max: 1.20, default_value: 0.42, log_scale: true },
    PhysicalParamBound { name: "bridge.lever_ratio", unit: "ratio", min: 0.25, max: 1.80, default_value: 0.82, log_scale: true },
    PhysicalParamBound { name: "bridge.treble_coupling_ratio", unit: "ratio", min: 0.75, max: 2.50, default_value: 1.35, log_scale: false },
    PhysicalParamBound { name: "body.a0_freq_hz", unit: "Hz", min: 72.0, max: 118.0, default_value: 88.0, log_scale: false },
    PhysicalParamBound { name: "body.t1_freq_hz", unit: "Hz", min: 120.0, max: 235.0, default_value: 165.0, log_scale: false },
    PhysicalParamBound { name: "body.top_mass_kg", unit: "kg", min: 0.14, max: 0.65, default_value: 0.26, log_scale: true },
    PhysicalParamBound { name: "body.q_factor", unit: "ratio", min: 4.5, max: 32.0, default_value: 14.0, log_scale: true },
    PhysicalParamBound { name: "body.hf_rolloff_hz", unit: "Hz", min: 3_200.0, max: 12_500.0, default_value: 6_500.0, log_scale: true },
    PhysicalParamBound { name: "body.plate_radius_m", unit: "m", min: 0.12, max: 0.48, default_value: 0.36, log_scale: false },
    PhysicalParamBound { name: "body.mic_distance_m", unit: "m", min: 0.28, max: 1.50, default_value: 0.62, log_scale: true },
    PhysicalParamBound { name: "room.rt60_s", unit: "s", min: 0.14, max: 0.65, default_value: 0.36, log_scale: true },
    PhysicalParamBound { name: "pick.tip_radius_m", unit: "m", min: 8.0e-5, max: 1.5e-3, default_value: 2.8e-4, log_scale: true },
    PhysicalParamBound { name: "pick.tip_mass_kg", unit: "kg", min: 5.0e-5, max: 1.5e-3, default_value: 3.5e-4, log_scale: true },
    PhysicalParamBound { name: "pick.bevel_angle_rad", unit: "rad", min: 0.30, max: 1.15, default_value: 0.65, log_scale: false },
    PhysicalParamBound { name: "pick.friction_mu_kinetic", unit: "ratio", min: 0.05, max: 0.60, default_value: 0.20, log_scale: false },
    PhysicalParamBound { name: "pick.friction_delta_mu", unit: "ratio", min: 0.0, max: 0.45, default_value: 0.12, log_scale: false },
    PhysicalParamBound { name: "pick.youngs_modulus_pa", unit: "Pa", min: 2.0e8, max: 1.2e10, default_value: 2.5e9, log_scale: true },
];

const P_PICK_DIST: usize = 0;
const P_PICK_WIDTH: usize = 1;
const P_PICK_FMIN: usize = 2;
const P_PICK_FMAX: usize = 3;
const P_PICK_K: usize = 4;
const P_PICK_C: usize = 5;
const P_PICK_TAU: usize = 6;
const P_PICK_ANGLE: usize = 7;
const P_PICK_YAOZHI: usize = 8;
const P_STR_S0: usize = 9;
const P_STR_S1: usize = 10;
const P_STR_S2: usize = 11;
const P_STR_REL: usize = 12;
const P_STR_DET: usize = 13;
const P_STR_EA: usize = 14;
const P_BR_LEVER: usize = 15;
const P_BR_TREB: usize = 16;
const P_BODY_A0: usize = 17;
const P_BODY_T1: usize = 18;
const P_BODY_MASS: usize = 19;
const P_BODY_Q: usize = 20;
const P_BODY_HF: usize = 21;
const P_BODY_MIC: usize = 23;
const P_ROOM_RT60: usize = 24;
const P_PICK_TIP_RAD: usize = 25;
const P_PICK_TIP_MASS: usize = 26;
const P_PICK_BEVEL: usize = 27;
const P_PICK_MU_K: usize = 28;
const P_PICK_DELTA_MU: usize = 29;
const P_PICK_YOUNGS: usize = 30;

const GUZHENG_LOW_MODES: [PluckedLowModeSpec; 8] = [
    PluckedLowModeSpec { freq_ratio: 1.00, q_rel: 1.00, zone_weights: [1.05, 0.55, 0.20], area_m2: 0.068, rad_weight: 1.35 },
    PluckedLowModeSpec { freq_ratio: 1.42, q_rel: 0.96, zone_weights: [0.95, 0.45, 0.12], area_m2: 0.022, rad_weight: 1.55 },
    PluckedLowModeSpec { freq_ratio: 1.94, q_rel: 0.92, zone_weights: [0.55, 1.02, 0.55], area_m2: 0.014, rad_weight: 1.65 },
    PluckedLowModeSpec { freq_ratio: 2.48, q_rel: 0.88, zone_weights: [0.50, 0.86, 0.82], area_m2: 0.008, rad_weight: 1.55 },
    PluckedLowModeSpec { freq_ratio: 3.08, q_rel: 0.86, zone_weights: [0.35, 0.82, 0.95], area_m2: 0.005, rad_weight: 1.75 },
    PluckedLowModeSpec { freq_ratio: 3.76, q_rel: 0.84, zone_weights: [0.30, 0.70, 1.02], area_m2: 0.003, rad_weight: 1.85 },
    PluckedLowModeSpec { freq_ratio: 4.52, q_rel: 0.82, zone_weights: [0.25, 0.65, 1.05], area_m2: 0.002, rad_weight: 1.70 },
    PluckedLowModeSpec { freq_ratio: 5.40, q_rel: 0.80, zone_weights: [0.22, 0.55, 1.02], area_m2: 0.000, rad_weight: 1.45 },
];

const GUZHENG_CONT_ZONES: [PluckedContinuumZone; GUZHENG_BRIDGE_ZONES] = [
    PluckedContinuumZone { base: 0.95, slope: -0.35, min_weight: 0.45 },
    PluckedContinuumZone { base: 0.85, slope: 0.00, min_weight: 0.85 },
    PluckedContinuumZone { base: 0.75, slope: 0.45, min_weight: 0.75 },
];

const GUZHENG_LOW_MODE_ORDERS: [(usize, usize); 8] = [
    (1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (4, 1), (3, 2), (5, 1),
];

const GUZHENG_BODY_PROFILE: PluckedBodyProfile = PluckedBodyProfile {
    top_modes: GUZHENG_TOP_MODES,
    bridge_zones: GUZHENG_BRIDGE_ZONES,
    soundboard_shape: SoundboardShape::ArchedRectangular {
        width_x_m: 1.30,
        height_y_m: 0.28,
        arch_z_m: 0.022,
        aperture: Some(AperturePort3D {
            pos_m: [0.0, -0.04, -0.06],
            area_m2: 0.016,
        }),
        nx: 10,
        ny: 3,
    },
    low_modes: &GUZHENG_LOW_MODES,
    low_mode_orders: &GUZHENG_LOW_MODE_ORDERS,
    continuum_zones: &GUZHENG_CONT_ZONES,
    low_freq_clamp_hz: (60.0, 12_000.0),
    low_q_floor: 8.0,
    low_sigma_clamp: (8.0, 4_500.0),
    bridge_h_ratio_low: 0.28,
    bridge_h_ratio_cont: 0.26,
    cont_start_from_last_low: false,
    cont_start_ratio: 5.8,
    cont_start_min_hz: 780.0,
    cont_end_hz: 13_500.0,
    cont_max_hz: 14_200.0,
    cont_jitter: 0.013,
    cont_q_scale: 0.92,
    cont_q_hf_drop: 0.28,
    cont_q_ref_hz: 2_400.0,
    cont_q_floor: 10.0,
    cont_sigma_clamp: (28.0, 9_500.0),
    cont_wood_lp_exp: 0.65,
    cont_bridge_lp_hz: 7_800.0,
    cont_bridge_lp_exp: 0.25,
    cont_bridge_amp: 0.50,
    cont_rad_amp: 1.35,
    fdn_subspace_modes: 64,
    fdn_port_angle: 0.095,
    fdn_rt60_clamp: (0.08, 0.85),
    cav_q_ratio: 0.65,
    cav_q_clamp: (4.0, 14.0),
    cav_a0_clamp_hz: (55.0, 145.0),
};

/// Multiphysics 21-string Chinese Concert Guzheng implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct Guzheng {
    params: GuzhengPhysicalParams,
    engine: PluckedEngine,
    yaozhi_polarity: f64,
    last_plucked_string: usize,
    last_any_pluck_sample: u64,
}

impl Guzheng {
    /// Constructs a concert 21-string Guzheng with default pure-SI parameters.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::with_params(sample_rate_hz, BoundedParams::defaults(&GUZHENG_PARAM_BOUNDS))
    }

    /// Constructs a [`Guzheng`] from a strictly validated [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        Self::with_params(
            sample_rate_hz,
            BoundedParams::from_preset(preset, "guzheng", &GUZHENG_PARAM_BOUNDS)?,
        )
    }

    /// Constructs a [`Guzheng`] from a Stage-1 SI preset and optional Stage-2 passive
    /// [`PassiveBodyBpttPreset`].
    pub fn from_presets(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
        bptt_preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<Self, &'static str> {
        let mut gz = Self::from_preset(sample_rate_hz, preset)?;
        if let Some(bp) = bptt_preset {
            gz.apply_body_bptt_preset(bp)?;
        }
        Ok(gz)
    }

    /// Constructs a [`Guzheng`] from explicit [`GuzhengPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: GuzhengPhysicalParams,
    ) -> Result<Self, &'static str> {
        let specs = build_guzheng_string_specs();
        let st_params = Self::string_params(&params);
        let body_tuning = Self::body_tuning(&params, 1.0, 1.0);
        let engine = PluckedEngine::new(
            PluckedEngineConfig {
                string_specs: &specs,
                string_params: &st_params,
                body_profile: &GUZHENG_BODY_PROFILE,
                body_tuning: &body_tuning,
                bridge_coupling: PluckedBridgeCoupling {
                    v_clamp: (0.04, 3.0),
                    h_ratio: 0.24,
                    pol_ratio: 1.6,
                },
                default_last_string: 10,
                output_gain: OUTPUT_GAIN,
                sympathetic_bridge_coupling: true,
            },
            sample_rate_hz,
        )?;
        let mut gz = Self {
            params,
            engine,
            yaozhi_polarity: 1.0,
            last_plucked_string: 0,
            last_any_pluck_sample: 0,
        };
        gz.apply_all_params_internal();
        Ok(gz)
    }

    /// Borrows the active pure-SI physical parameters.
    pub fn physical_params(&self) -> &GuzhengPhysicalParams {
        &self.params
    }

    /// Borrows all 21 physical strings.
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

    /// Returns the most recent per-frame Helmholtz soundhole monopole radiation contribution.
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
        if preset.instrument != "guzheng" {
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

    fn string_params(p: &GuzhengPhysicalParams) -> PluckedStringParams {
        PluckedStringParams {
            sigma0_s_inv: p.get(P_STR_S0),
            sigma1_s_inv_khz: p.get(P_STR_S1),
            hf_loss_s_inv_khz2: p.get(P_STR_S2),
            release_damp_s_inv: p.get(P_STR_REL),
            pol_detune_ratio: p.get(P_STR_DET),
            axial_ea_ratio: p.get(P_STR_EA),
            horiz_damp_ratio: 0.62,
            fret_barrier: None,
        }
    }

    fn body_tuning(p: &GuzhengPhysicalParams, size: f64, room_mix: f64) -> PluckedBodyTuning {
        PluckedBodyTuning {
            cavity: PluckedCavityKind::HelmholtzOpen {
                cavity_vol_m3: GUZHENG_CAVITY_VOL_M3,
                a0_hz: p.get(P_BODY_A0),
                cav_rad_ratio: 0.85,
            },
            t1_freq_hz: p.get(P_BODY_T1),
            top_mass_kg: p.get(P_BODY_MASS),
            q_factor: p.get(P_BODY_Q),
            hf_rolloff_hz: p.get(P_BODY_HF),
            mic_distance_m: p.get(P_BODY_MIC),
            room_rt60_s: p.get(P_ROOM_RT60),
            size_scale: size,
            room_mix,
            zone_gains: [1.0, 1.0, p.get(P_BR_TREB)],
        }
    }

    /// Maps a MIDI pitch to `(string_index, left_hand_press_semitones)` (`按音`).
    fn allocate_string_and_press(midi: u8) -> (usize, f64) {
        if midi <= GUZHENG_OPEN_MIDIS[0] {
            return (0, f64::from(midi as i16 - GUZHENG_OPEN_MIDIS[0] as i16));
        }
        for i in (0..NUM_GUZHENG_STRINGS).rev() {
            if midi >= GUZHENG_OPEN_MIDIS[i] {
                return (i, f64::from(midi - GUZHENG_OPEN_MIDIS[i]).min(5.0));
            }
        }
        (0, 0.0)
    }

    fn apply_all_params_internal(&mut self) {
        let m = self.engine.macro_modifiers();
        let st_params = Self::string_params(&self.params);
        let beta = (self.params.get(P_PICK_DIST) + m.exciter_pos_delta * 0.08).clamp(0.06, 0.42);
        let w_prim = self.params.get(P_PICK_WIDTH);
        let w_edge = (0.78 * w_prim).clamp(0.00025, w_prim);
        let mut work_j = 0.0_f64;
        for st in self.engine.strings_mut() {
            let saved_midi = st.active_midi;
            work_j += st.tune_fretted(st.spec.open_midi, &st_params, m.inharm, m.decay, beta, w_prim, w_edge, 0.22);
            st.active_midi = saved_midi;
            work_j += st.update_tension_bend(st.base_press_semi, st.live_bend_semi);
        }
        self.engine.record_external_work_j(work_j);
        self.engine.set_bridge_lever_ratio(self.params.get(P_BR_LEVER));
        let tuning = Self::body_tuning(&self.params, m.size, m.mic_wet);
        self.engine.apply_body_tuning(&tuning);
    }
}

impl Instrument for Guzheng {
    fn prepare(&mut self, sample_rate_hz: f64, _max_block_frames: usize) -> Result<(), &'static str> {
        self.engine.prepare(sample_rate_hz)
    }

    fn reset(&mut self) {
        let st_params = Self::string_params(&self.params);
        let beta = self.params.get(P_PICK_DIST);
        self.engine.reset(&st_params, |_| beta, None);
        self.yaozhi_polarity = 1.0;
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
        let (s_idx, base_press) = Self::allocate_string_and_press(note);
        let m = self.engine.macro_modifiers();
        let seq = self.engine.next_pluck_seq();
        let now = self.engine.sample_counter();
        let dt = self.engine.dt();
        let expr = self.engine.expression();
        let bend = self.engine.channel_pitch_bend_semi(ch);
        let lossless = self.engine.lossless_audit();
        let prev_s = self.last_plucked_string;
        let dt_any = now.saturating_sub(self.last_any_pluck_sample) as f64 * dt;

        let (is_yaozhi, pol) = {
            let st = &self.engine.strings()[s_idx];
            let dt_same = now.saturating_sub(st.last_pluck_sample) as f64 * dt;
            let yaozhi = st.last_pluck_seq > 0 && dt_same < YAOZHI_WINDOW_S;
            (yaozhi, if yaozhi { -self.yaozhi_polarity } else { 1.0 })
        };
        let is_guazou = !is_yaozhi
            && seq > 1
            && s_idx != prev_s
            && s_idx.abs_diff(prev_s) <= 3
            && dt_any < 0.055;
        let dir = if is_yaozhi {
            pol
        } else if is_guazou {
            if s_idx > prev_s { 1.0 } else { -1.0 }
        } else {
            1.0
        };
        self.yaozhi_polarity = pol;
        self.last_plucked_string = s_idx;
        self.last_any_pluck_sample = now;
        self.engine.set_last_plucked_string_for_channel(ch, s_idx);

        let st = &mut self.engine.strings_mut()[s_idx];
        st.last_pluck_seq = seq;
        st.last_pluck_sample = now;
        st.active_midi = note;
        st.active_channel = ch;
        let bend_work_j = st.update_tension_bend(base_press, 0.0);

        let vel_eff = (velocity * expr.clamp(0.25, 1.35)).clamp(0.05, 1.0);
        let base_beta = self.params.get(P_PICK_DIST) + m.exciter_pos_delta * 0.08;
        let beta = if is_yaozhi {
            (base_beta - 0.024 + 0.008 * pol).clamp(0.065, 0.42)
        } else {
            base_beta.clamp(0.06, 0.42)
        };
        let w_prim = self.params.get(P_PICK_WIDTH) * if st.spec.is_wound { 1.18 } else { 0.92 };
        let yaozhi_damp = self.params.get(P_PICK_YAOZHI);
        let (plant_dur, plant_damp, release_scale) = if is_yaozhi {
            (0.000_18, (yaozhi_damp * 0.55).max(80.0), 0.72)
        } else if is_guazou {
            (0.0, 0.0, 0.78)
        } else {
            (0.001_10, (yaozhi_damp * 1.8).min(3_200.0), 1.0)
        };
        let base_edge = (0.14 + 0.10 * vel_eff) * m.hardness.clamp(0.5, 1.8);
        let edge_share = if is_guazou {
            (base_edge + 0.02).clamp(0.08, 0.25)
        } else {
            base_edge.clamp(0.08, 0.25)
        };
        let mag = (self.params.get(P_PICK_ANGLE) + if is_yaozhi { 0.10 * pol } else { 0.0 })
            .clamp(0.12, 1.35);
        let angle_rad = dir * mag;
        let rho_str = if st.spec.is_wound { 4_200.0 } else { 4_800.0 };
        let string_radius_m = (st.spec.linear_mass_kg_m / (std::f64::consts::PI * rho_str))
            .sqrt()
            .clamp(8.0e-5, 2.0e-3);
        let tip_radius_m = self.params.get(P_PICK_TIP_RAD);
        let mu_k = self.params.get(P_PICK_MU_K);
        let mu_s = mu_k + self.params.get(P_PICK_DELTA_MU);
        let contact_stiffness_hertz =
            hertz_contact_stiffness(self.params.get(P_PICK_YOUNGS), tip_radius_m, string_radius_m);
        let trigger = PluckTriggerParams {
            velocity: vel_eff,
            beta,
            primary_width_m: w_prim,
            edge_width_m: (0.78 * w_prim).clamp(0.00025, w_prim),
            edge_share,
            force_min_n: self.params.get(P_PICK_FMIN),
            force_max_n: self.params.get(P_PICK_FMAX),
            stiffness_n_m: self.params.get(P_PICK_K) * m.hardness,
            damping_ns_m: self.params.get(P_PICK_C),
            release_time_s: self.params.get(P_PICK_TAU) * release_scale,
            angle_rad,
            plant_duration_s: plant_dur,
            plant_damp_s_inv: plant_damp,
            inharm_mod: m.inharm,
            slip_width_m: tip_radius_m,
            tip_mass_kg: self.params.get(P_PICK_TIP_MASS),
            friction_mu_static: mu_s,
            friction_mu_kinetic: mu_k,
            contact_stiffness_hertz,
            string_radius_m,
            bevel_angle_rad: self.params.get(P_PICK_BEVEL),
        };
        st.trigger_pluck(&trigger, lossless);
        self.engine.record_external_work_j(bend_work_j);
        self.engine.set_channel_pitch_bend(ch, bend);
    }

    fn note_off(&mut self, note: u8) {
        let base_rel = self.params.get(P_STR_REL);
        self.engine.note_off(note, |st| {
            base_rel * if st.base_press_semi.abs() > 0.05 { 1.0 } else { 0.28 }
        });
    }

    fn note_off_channel(&mut self, channel: u8, note: u8) {
        let base_rel = self.params.get(P_STR_REL);
        self.engine.note_off_channel(channel, note, |st| {
            base_rel * if st.base_press_semi.abs() > 0.05 { 1.0 } else { 0.28 }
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
    fn physical_param_specs(&self) -> &[PhysicalParamBound] { &GUZHENG_PARAM_BOUNDS }
    fn get_physical_params(&self, out: &mut [f64]) { self.params.write_slice(out); }
    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = BoundedParams::from_slice(theta, &GUZHENG_PARAM_BOUNDS)?;
        self.apply_all_params_internal();
        let size = self.engine.macro_modifiers().size;
        self.engine
            .rebuild_body_radiation(self.params.get(P_BODY_MIC), size)?;
        Ok(())
    }
}
