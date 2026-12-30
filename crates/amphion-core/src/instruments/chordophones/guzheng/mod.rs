//! Multiphysics 21-string Chinese **Guzheng** (`Guzheng`, 古筝) built on Amphion's
//! Layer-2.5 [`super::plucked`] chassis and 4-primitive Port-Hamiltonian narrow waist:
//! - 21 steel-core nylon-wound strings (`D2..D6`, D-major pentatonic) with 2-polarization
//!   stiff `ModalBank`s and DAFx25 drift-regulated `QuarticStretching` SAV.
//! - Live real-time tortoiseshell/keratin pick (`义甲`) `PluckExciter` with automatic rapid
//!   `摇指` alternating-stroke detection and 19+ simultaneous string `刮奏` arpeggio washes.
//! - Authentic **per-string left-hand tension-press pitch bend (`按音 / 滑音 / 颤音`)**:
//!   chromatic notes automatically pre-press the nearest lower pentatonic string, and live
//!   MIDI pitch bend stretches ONLY the active pressed string(s) while open companion strings
//!   continue ringing unbent!
//! - 3 spatial `雁柱` bridge zones (7 strings + 1 zone Paulownia soundboard access = 8-port
//!   simultaneous conservative `DiracJunction::solve_schur_ports` coupling) on an arched
//!   1.63 m Paulownia (`泡桐`) soundboard (`128` modes, `CpuSimdNative`) with coupled bottom
//!   Helmholtz soundholes, causal Kinsler & Frey 3D Rayleigh radiation, and strict dry `room_mix`.

/// Arched Paulownia soundboard, bottom Helmholtz soundholes, 3 bridge zones, and studio FDN.
pub mod body;
/// Pure-SI physical parameters, passive bounds, and 21-string concert D-major pentatonic specs.
pub mod params;

pub use body::{GUZHENG_BRIDGE_ZONES, GUZHENG_TOP_MODES, GuzhengBody};
pub use params::{
    GUZHENG_OPEN_MIDIS, GUZHENG_PARAM_BOUNDS, GUZHENG_PARAM_COUNT, GuzhengPhysicalParams,
    NUM_GUZHENG_STRINGS, build_guzheng_string_specs,
};

use super::bowed::couple_banks_cayley_2way;
use super::plucked::{
    PluckTriggerParams, PluckedSchurBridge, PluckedString, PluckedStringParams,
    RayleighNearfieldFilter,
};
use crate::MacroParams;
use crate::instruments::{
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PassiveSubsystem, PrimitiveUsageCounters};

/// Vertical modes per Guzheng string (SIMD-aligned multiple of 8).
const GUZHENG_VERT_MODES: usize = 32;
/// Horizontal modes per Guzheng string carrying DAFx25 SAV (SIMD-aligned multiple of 8).
const GUZHENG_HORIZ_MODES: usize = 16;
/// Nominal studio output scaling (~ -18 LUFS headroom-preserving close-mic output).
const OUTPUT_GAIN: f64 = 16.0;
/// Inter-onset threshold (`s`) below which re-plucking the same string engages `摇指` alternation.
const YAOZHI_WINDOW_S: f64 = 0.135;

/// Multiphysics 21-string Chinese Concert Guzheng implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct Guzheng {
    sample_rate_hz: f64,
    dt: f64,
    params: GuzhengPhysicalParams,
    strings: Box<[PluckedString]>,
    body: GuzhengBody,
    bridge: PluckedSchurBridge,
    rayleigh: RayleighNearfieldFilter,
    sample_counter: u64,
    pluck_seq: u64,
    last_plucked_string: usize,
    yaozhi_polarity: f64,
    pedal: f64,
    pitch_bend_semi: f64,
    expression: f64,
    macros: MacroParams,
    lossless_audit: bool,
    dirac_counters: PrimitiveUsageCounters,
    last_dissipated_j: f64,
    last_external_work_j: f64,
}

impl Guzheng {
    /// Constructs a concert 21-string Guzheng with default pure-SI parameters.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::with_params(sample_rate_hz, GuzhengPhysicalParams::default())
    }

    /// Constructs a [`Guzheng`] from a strictly validated [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        let params = GuzhengPhysicalParams::from_preset(preset)?;
        Self::with_params(sample_rate_hz, params)
    }

    /// Constructs a [`Guzheng`] from explicit [`GuzhengPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: GuzhengPhysicalParams,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("guzheng sample rate must be finite and positive");
        }
        let specs = build_guzheng_string_specs();
        let st_params = Self::to_string_params(&params);
        let mut strings_vec = Vec::with_capacity(NUM_GUZHENG_STRINGS);
        for spec in specs {
            strings_vec.push(PluckedString::new(
                spec,
                &st_params,
                GUZHENG_VERT_MODES,
                GUZHENG_HORIZ_MODES,
                sample_rate_hz,
            )?);
        }
        let body = GuzhengBody::new(&params, sample_rate_hz)?;
        let rayleigh = RayleighNearfieldFilter::new(
            params.body_plate_radius_m,
            params.body_mic_distance_m,
            34.0,
            sample_rate_hz,
        );
        let mut g = Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            params,
            strings: strings_vec.into_boxed_slice(),
            body,
            bridge: PluckedSchurBridge::new(),
            rayleigh,
            sample_counter: 0,
            pluck_seq: 0,
            last_plucked_string: 10,
            yaozhi_polarity: 1.0,
            pedal: 0.0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            macros: MacroParams::default(),
            lossless_audit: false,
            dirac_counters: PrimitiveUsageCounters::default(),
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
        };
        g.apply_all_params_internal();
        Ok(g)
    }

    /// Borrows the active pure-SI physical parameters.
    pub fn physical_params(&self) -> &GuzhengPhysicalParams {
        &self.params
    }

    fn to_string_params(p: &GuzhengPhysicalParams) -> PluckedStringParams {
        PluckedStringParams {
            sigma0_s_inv: p.string_sigma0_s_inv,
            sigma1_s_inv_khz: p.string_sigma1_s_inv_khz,
            hf_loss_s_inv_khz2: p.string_hf_loss_s_inv_khz2,
            release_damp_s_inv: p.string_release_damp_s_inv,
            pol_detune_ratio: p.string_pol_detune_ratio,
            axial_ea_ratio: p.string_axial_ea_ratio,
            horiz_damp_ratio: 0.62,
            fret_barrier: None,
        }
    }

    /// Maps an arbitrary MIDI pitch to `(string_index, left_hand_press_semitones)`:
    /// - Exact D-major pentatonic notes map 1-to-1 to their dedicated open string (`press = 0.0`).
    /// - Non-pentatonic pitches (e.g., G = F# + 1, C = B + 1) press the nearest lower pentatonic
    ///   string via left-hand tension stretching (`按音`, authentic concert Guzheng technique).
    fn allocate_string_and_press(midi: u8) -> (usize, f64) {
        if midi <= GUZHENG_OPEN_MIDIS[0] {
            return (0, f64::from(midi as i16 - GUZHENG_OPEN_MIDIS[0] as i16));
        }
        for i in (0..NUM_GUZHENG_STRINGS).rev() {
            if midi >= GUZHENG_OPEN_MIDIS[i] {
                let press = f64::from(midi - GUZHENG_OPEN_MIDIS[i]);
                return (i, press.min(5.0));
            }
        }
        (0, 0.0)
    }

    fn macro_modifiers(&self) -> (f64, f64, f64, f64, f64, f64, f64) {
        let m = &self.macros;
        let hardness = 0.65 + 0.70 * m.exciter_hardness;
        let beta_off = (m.exciter_position - 0.5) * 0.08;
        let inharm = 0.50 + 1.00 * m.resonator_inharmonicity;
        let decay = 1.0 / (0.60 + 0.80 * m.resonator_decay_time);
        let bridge = 0.50 + 1.00 * m.body_coupling;
        let size = 0.85 + 0.30 * m.body_size;
        let mic_wet = 2.0 * m.room_mix;
        (hardness, beta_off, inharm, decay, bridge, size, mic_wet)
    }

    fn apply_all_params_internal(&mut self) {
        let (_, beta_off, inharm, decay, _, size, mic_wet) = self.macro_modifiers();
        let st_params = Self::to_string_params(&self.params);
        let beta = (self.params.pick_distance_ratio + beta_off).clamp(0.06, 0.42);
        let w_prim = self.params.pick_contact_width_m;
        let w_edge = (0.45 * w_prim).max(0.0004);
        for st in self.strings.iter_mut() {
            let open = st.spec.open_midi;
            st.tune_fretted(open, &st_params, inharm, decay, beta, w_prim, w_edge, 0.55);
            st.update_tension_bend(st.base_press_semi, st.live_bend_semi);
        }
        self.body.apply_params(&self.params, size, mic_wet);
        self.rayleigh.configure(
            self.params.body_plate_radius_m * size,
            self.params.body_mic_distance_m,
            self.sample_rate_hz,
        );
    }

    /// Steps one frame across all 21 strings, 3 spatial `雁柱` bridge Schur zones, Paulownia
    /// top plate, bottom Helmholtz soundholes, close-mic studio FDN, and 3D Rayleigh radiation.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        let dt = self.dt;
        let (_, _, _, _, bridge_mod, _, _) = self.macro_modifiers();
        let c_bridge_v = (self.params.bridge_lever_ratio * bridge_mod).clamp(0.04, 3.0);
        let c_bridge_h = 0.24 * c_bridge_v;
        let kappa_vh = 1.6 * c_bridge_v;

        let mut step_diss_j = 0.0_f64;
        let mut step_ext_work_j = 0.0_f64;

        // 1. Local 2-polarization string evolution (O(1) sleep for silent unplucked strings).
        for st in self.strings.iter_mut() {
            let (d, w) = st.step_local(dt, self.lossless_audit);
            step_diss_j += d;
            step_ext_work_j += w;
        }

        // 2. Conservative saddle polarization exchange on active strings + 3 spatial 8-port
        //    simultaneous Schur bridge zones (`7 strings + 1 Paulownia zone access`).
        for st in self.strings.iter_mut() {
            if self.lossless_audit || st.is_active() {
                couple_banks_cayley_2way(
                    &mut st.vert_bank,
                    &st.pol_v_acc,
                    &mut st.horiz_bank,
                    &st.pol_h_acc,
                    kappa_vh,
                    dt,
                    &mut self.dirac_counters,
                );
            }
        }
        const ZONE_SIZE: usize = NUM_GUZHENG_STRINGS / GUZHENG_BRIDGE_ZONES;
        for z in 0..GUZHENG_BRIDGE_ZONES {
            let lo = z * ZONE_SIZE;
            let hi = lo + ZONE_SIZE;
            let slice = &mut self.strings[lo..hi];
            self.bridge.couple_vertical_slice(
                slice,
                &mut self.body.top_bank,
                &self.body.bridge_v_acc[z],
                c_bridge_v,
                dt,
                self.lossless_audit,
            );
            self.bridge.couple_horizontal_slice(
                slice,
                &mut self.body.top_bank,
                &self.body.bridge_h_acc[z],
                c_bridge_h,
                dt,
                self.lossless_audit,
            );
        }

        // 3. Coupled Paulownia soundboard + bottom Helmholtz soundholes.
        let (u_h_mid, bc_diss) = self.body.step_plate_and_cavity_with_diss(dt);
        if !self.lossless_audit {
            step_diss_j += bc_diss;
        }

        // 4. Close-mic studio FDN (strictly decoupled at `room_mix == 0.0`).
        let (fdn_lr, fdn_diss) = self.body.step_fdn_with_diss();
        if !self.lossless_audit {
            step_diss_j += fdn_diss;
        }

        self.sample_counter += 1;
        self.last_dissipated_j += step_diss_j;
        self.last_external_work_j += step_ext_work_j;

        let (rad_l, rad_r) = self.body.radiate_stereo(u_h_mid, fdn_lr);
        let (p_l, p_r) = self.rayleigh.process_stereo(rad_l, rad_r);
        let bright_scale = 0.70 + 0.60 * self.macros.resonator_brightness;
        let gain = OUTPUT_GAIN * bright_scale;
        (p_l * gain, p_r * gain)
    }
}

impl Instrument for Guzheng {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("guzheng sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        let (_, _, _, _, _, size, _) = self.macro_modifiers();
        self.rayleigh.configure(
            self.params.body_plate_radius_m * size,
            self.params.body_mic_distance_m,
            sample_rate_hz,
        );
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz)?;
        }
        self.body.prepare(sample_rate_hz)?;
        Ok(())
    }

    fn reset(&mut self) {
        let st_params = Self::to_string_params(&self.params);
        let beta = self.params.pick_distance_ratio;
        for st in self.strings.iter_mut() {
            st.reset(&st_params, beta);
        }
        self.body.reset();
        self.rayleigh.reset();
        self.sample_counter = 0;
        self.pluck_seq = 0;
        self.last_plucked_string = 10;
        self.yaozhi_polarity = 1.0;
        self.pedal = 0.0;
        self.pitch_bend_semi = 0.0;
        self.expression = 1.0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let (s_idx, base_press) = Self::allocate_string_and_press(note);
        let (hardness, beta_off, inharm, _, _, _, _) = self.macro_modifiers();
        self.pluck_seq += 1;

        let st = &mut self.strings[s_idx];
        let dt_since_same =
            self.sample_counter.saturating_sub(st.last_pluck_sample) as f64 * self.dt;
        let is_yaozhi = st.last_pluck_seq > 0 && dt_since_same < YAOZHI_WINDOW_S;
        if is_yaozhi {
            self.yaozhi_polarity = -self.yaozhi_polarity;
        } else {
            self.yaozhi_polarity = 1.0;
        }
        st.last_pluck_seq = self.pluck_seq;
        st.last_pluck_sample = self.sample_counter;
        st.active_midi = note;
        // Apply current live left-hand bend ONLY to this newly plucked active string.
        st.update_tension_bend(base_press, self.pitch_bend_semi);
        self.last_plucked_string = s_idx;

        let vel_eff = (velocity * self.expression.clamp(0.25, 1.35)).clamp(0.05, 1.0);
        let yaozhi_beta_jitter = if is_yaozhi {
            0.012 * self.yaozhi_polarity
        } else {
            0.0
        };
        let beta = (self.params.pick_distance_ratio + beta_off + yaozhi_beta_jitter)
            .clamp(0.06, 0.42);
        let w_prim = self.params.pick_contact_width_m * if st.spec.is_wound { 1.18 } else { 0.92 };
        let w_edge = (0.42 * w_prim).max(0.0004);
        let angle = (self.params.pick_angle_rad
            + if is_yaozhi {
                0.14 * self.yaozhi_polarity
            } else {
                0.0
            })
        .clamp(0.10, 1.35);

        // During rapid `摇指`, keep pick touch ultra-brief & gentle so the string blooms smoothly.
        let (plant_dur, plant_damp) = if is_yaozhi {
            (0.000_45, self.params.pick_yaozhi_damp_s_inv)
        } else {
            (0.001_10, (self.params.pick_yaozhi_damp_s_inv * 1.8).min(3_200.0))
        };

        let trigger = PluckTriggerParams {
            velocity: vel_eff,
            beta,
            primary_width_m: w_prim,
            edge_width_m: w_edge,
            edge_share: ((0.42 + 0.36 * vel_eff) * hardness.clamp(0.5, 1.8)).clamp(0.22, 0.84),
            force_min_n: self.params.pick_force_min_n,
            force_max_n: self.params.pick_force_max_n,
            stiffness_n_m: self.params.pick_stiffness_n_m * hardness,
            damping_ns_m: self.params.pick_damping_ns_m,
            release_time_s: self.params.pick_release_time_s,
            angle_rad: angle,
            plant_duration_s: plant_dur,
            plant_damp_s_inv: plant_damp,
            inharm_mod: inharm,
            asperity_depth: if st.spec.is_wound { 0.16 } else { 0.10 },
        };
        st.trigger_pluck(&trigger, self.lossless_audit);
    }

    fn note_off(&mut self, note: u8) {
        for st in self.strings.iter_mut() {
            if st.key_down && st.active_midi == note {
                st.key_down = false;
                if self.pedal < 0.5 && !self.lossless_audit {
                    // Open pentatonic Guzheng strings ring freely (*let vibrare*) with very light
                    // natural air/bridge decay; pressed chromatic strings damp slightly faster as
                    // the left hand lifts off the tail side.
                    let mult = if st.base_press_semi.abs() > 0.05 {
                        1.0
                    } else {
                        0.28
                    };
                    st.apply_release_damping(self.params.string_release_damp_s_inv * mult);
                }
            }
        }
    }

    fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
        }
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        if !semitones.is_finite() {
            return;
        }
        self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
        // Authentic Guzheng left-hand press: bend ONLY currently held / most recently plucked
        // string(s), leaving earlier ringing open pentatonic strings completely unbent!
        let mut bent_any = false;
        for st in self.strings.iter_mut() {
            if st.key_down {
                st.update_tension_bend(st.base_press_semi, self.pitch_bend_semi);
                bent_any = true;
            }
        }
        if !bent_any {
            let idx = self.last_plucked_string.min(NUM_GUZHENG_STRINGS - 1);
            let st = &mut self.strings[idx];
            st.update_tension_bend(st.base_press_semi, self.pitch_bend_semi);
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if params.is_valid() {
            let was_dry = self.macros.room_mix <= 1e-6;
            let now_dry = params.room_mix <= 1e-6;
            self.macros = *params;
            if was_dry != now_dry {
                self.body.room.reset();
            }
            self.apply_all_params_internal();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        let frames = out_left.len().min(out_right.len());
        for f in 0..frames {
            let (l, r) = self.step_frame_f64();
            out_left[f] = l as f32;
            out_right[f] = r as f32;
        }
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        for st in self.strings.iter_mut() {
            st.set_lossless_audit(enabled);
        }
        self.body.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let mut linear_j = self.body.plate_and_cavity_energy_j();
        let mut nonlinear_j = 0.0_f64;
        for st in self.strings.iter() {
            let (sl, snl) = st.energies_j();
            linear_j += sl;
            nonlinear_j += snl;
        }
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j: self.body.fdn_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.dirac_counters;
        total.merge(self.bridge.usage_counters());
        total.merge(self.body.usage_counters());
        for st in self.strings.iter() {
            total.merge(st.usage_counters());
        }
        total
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &GUZHENG_PARAM_BOUNDS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = GuzhengPhysicalParams::from_slice(theta)?;
        self.apply_all_params_internal();
        Ok(())
    }
}
