//! Multiphysics 4-string Chinese **Pipa** (`Pipa`, 琵琶) built on Amphion's Layer-2.5
//! [`super::plucked`] chassis and 4-primitive Port-Hamiltonian narrow waist:
//! - 4 steel-core nylon-wound strings (`A2, D3, E3, A3`, `L = 0.750 m`) with 2-polarization
//!   stiff `ModalBank`s, DAFx25 drift-regulated `QuarticStretching` SAV, and active tall-fret
//!   (`6相24品`) unilateral [`crate::phs::UnilateralBarrierBedSav`] snap/buzz barriers.
//! - 5-finger bidirectional false-nail (`假指甲`) live viscoelastic `PluckExciter` supporting
//!   alternating `弹挑` and sparkling cyclic 5-digit `轮指` tremolos plus per-string `推拉弦`
//!   left-hand pitch bends.
//! - Sealed pear-shaped solid hardwood back + air-stiffened Wutong (`梧桐`) soundboard
//!   (`128` modes, `CpuSimdNative`, zero soundhole), simultaneous 5-port conservative
//!   `DiracJunction::solve_schur_ports` `复手` bridge coupling, causal Kinsler & Frey
//!   3D Rayleigh radiation, and strict dry `room_mix == 0.0`.

/// Sealed pear-wood cavity + Wutong soundboard and close-mic studio FDN.
pub mod body;
/// Pure-SI physical parameters, passive bounds, and 4-string concert Pipa specs.
pub mod params;

pub use body::{PIPA_TOP_MODES, PipaBody};
pub use params::{
    NUM_PIPA_STRINGS, PIPA_PARAM_BOUNDS, PIPA_PARAM_COUNT, PIPA_STRING_SPECS, PipaPhysicalParams,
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

/// Vertical modes per Pipa string (SIMD-aligned multiple of 8).
const PIPA_VERT_MODES: usize = 48;
/// Horizontal modes per Pipa string carrying DAFx25 SAV (SIMD-aligned multiple of 8).
const PIPA_HORIZ_MODES: usize = 24;
/// Nominal close-mic studio output scaling (~ -18 LUFS).
const OUTPUT_GAIN: f64 = 18.0;
/// Inter-onset threshold (`s`) below which rapid repeated plucks engage 5-finger `轮指` rotation.
const LUNZHI_WINDOW_S: f64 = 0.145;

/// 5-finger `轮指` physical digit profile `(position_shift_m, width_mult, angle_offset_rad)`
/// cycling across thumb/index/middle/ring/little false nails (`大/食/中/名/小`).
const LUNZHI_DIGITS: [(f64, f64, f64); 5] = [
    (-0.0055, 1.12, -0.18), // thumb (挑 inward)
    (0.0020, 0.96, 0.14),   // index (弹 outward)
    (0.0055, 0.92, 0.20),   // middle
    (0.0030, 0.88, 0.12),   // ring
    (-0.0020, 0.84, 0.04),  // little
];

/// Multiphysics 4-string Chinese Concert Pipa implementing [`Instrument`].
#[derive(Clone, Debug)]
pub struct Pipa {
    sample_rate_hz: f64,
    dt: f64,
    params: PipaPhysicalParams,
    strings: Box<[PluckedString]>,
    body: PipaBody,
    bridge: PluckedSchurBridge,
    rayleigh: RayleighNearfieldFilter,
    sample_counter: u64,
    pluck_seq: u64,
    lunzhi_digit: usize,
    last_plucked_string: usize,
    pedal: f64,
    pitch_bend_semi: f64,
    expression: f64,
    macros: MacroParams,
    lossless_audit: bool,
    dirac_counters: PrimitiveUsageCounters,
    last_dissipated_j: f64,
    last_external_work_j: f64,
}

impl Pipa {
    /// Constructs a concert 4-string Pipa with default pure-SI parameters.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::with_params(sample_rate_hz, PipaPhysicalParams::default())
    }

    /// Constructs a [`Pipa`] from a strictly validated [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        let params = PipaPhysicalParams::from_preset(preset)?;
        Self::with_params(sample_rate_hz, params)
    }

    /// Constructs a [`Pipa`] from explicit [`PipaPhysicalParams`].
    pub fn with_params(
        sample_rate_hz: f64,
        params: PipaPhysicalParams,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("pipa sample rate must be finite and positive");
        }
        let st_params = Self::to_string_params(&params);
        let mut strings_vec = Vec::with_capacity(NUM_PIPA_STRINGS);
        for spec in PIPA_STRING_SPECS {
            strings_vec.push(PluckedString::new(
                spec,
                &st_params,
                PIPA_VERT_MODES,
                PIPA_HORIZ_MODES,
                sample_rate_hz,
            )?);
        }
        let body = PipaBody::new(&params, sample_rate_hz)?;
        // Sealed pear-shaped small Wutong plate has a higher finite-baffle low-frequency rolloff (~85 Hz).
        let rayleigh =
            RayleighNearfieldFilter::new(params.body_plate_radius_m, 0.52, 85.0, sample_rate_hz);
        let mut p = Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            params,
            strings: strings_vec.into_boxed_slice(),
            body,
            bridge: PluckedSchurBridge::new(),
            rayleigh,
            sample_counter: 0,
            pluck_seq: 0,
            lunzhi_digit: 0,
            last_plucked_string: 3,
            pedal: 0.0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            macros: MacroParams::default(),
            lossless_audit: false,
            dirac_counters: PrimitiveUsageCounters::default(),
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
        };
        p.apply_all_params_internal();
        Ok(p)
    }

    /// Borrows the active pure-SI physical parameters.
    pub fn physical_params(&self) -> &PipaPhysicalParams {
        &self.params
    }

    fn to_string_params(p: &PipaPhysicalParams) -> PluckedStringParams {
        PluckedStringParams {
            sigma0_s_inv: p.string_sigma0_s_inv,
            sigma1_s_inv_khz: p.string_sigma1_s_inv_khz,
            hf_loss_s_inv_khz2: p.string_hf_loss_s_inv_khz2,
            release_damp_s_inv: p.string_release_damp_s_inv,
            pol_detune_ratio: p.string_pol_detune_ratio,
            axial_ea_ratio: p.string_axial_ea_ratio,
            horiz_damp_ratio: 0.70,
            // Active tall-fret (相/品) unilateral barrier ~5.5% downstream of stopped fret.
            fret_barrier: Some((p.fret_clearance_m, p.fret_stiffness_n_m, 0.055)),
        }
    }

    /// Ergonomic 4-string concert Pipa fingering allocator across `6相24品` (`0..=24` frets):
    /// - Re-plucks exact matching open or active string (crucial for continuous `轮指`!).
    /// - Prefers the bright lead 1st (`A3`) / 2nd (`E3`) strings for melody while preserving
    ///   open bass drone/pedal strings (`A2`, `D3`).
    fn allocate_string_for_note(&self, midi: u8) -> usize {
        for (idx, st) in self.strings.iter().enumerate() {
            if st.spec.open_midi == midi {
                return idx;
            }
        }
        let mut best_idx = 0_usize;
        let mut best_cost = f64::INFINITY;
        for (idx, st) in self.strings.iter().enumerate() {
            if midi < st.spec.open_midi {
                continue;
            }
            let fret = midi - st.spec.open_midi;
            if fret > 24 {
                continue;
            }
            let same_note_bonus = if st.active_midi == midi && st.last_pluck_seq > 0 {
                -5.5
            } else {
                0.0
            };
            let busy_penalty = if st.key_down && st.active_midi != midi {
                4.5
            } else {
                0.0
            };
            // Prefer higher (1st/2nd) strings slightly for melody clarity and comfortable hand position.
            let fret_cost = f64::from(fret) * 0.85 - (idx as f64) * 0.35;
            let cost = fret_cost + busy_penalty + same_note_bonus;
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

    fn macro_modifiers(&self) -> (f64, f64, f64, f64, f64, f64, f64) {
        let m = &self.macros;
        let hardness = 0.65 + 0.70 * m.exciter_hardness;
        let dist_off_m = (m.exciter_position - 0.5) * 0.05;
        let inharm = 0.50 + 1.00 * m.resonator_inharmonicity;
        let decay = 1.0 / (0.60 + 0.80 * m.resonator_decay_time);
        let bridge = 0.50 + 1.00 * m.body_coupling;
        let size = 0.85 + 0.30 * m.body_size;
        let mic_wet = 2.0 * m.room_mix;
        (hardness, dist_off_m, inharm, decay, bridge, size, mic_wet)
    }

    fn apply_all_params_internal(&mut self) {
        let (_, dist_off_m, inharm, decay, _, size, mic_wet) = self.macro_modifiers();
        let st_params = Self::to_string_params(&self.params);
        let w_prim = self.params.nail_contact_width_m;
        let w_edge = (0.45 * w_prim).max(0.0004);
        for st in self.strings.iter_mut() {
            let midi = st.active_midi;
            let beta = ((self.params.nail_distance_m + dist_off_m) / st.active_length_m)
                .clamp(0.06, 0.44);
            st.tune_fretted(midi, &st_params, inharm, decay, beta, w_prim, w_edge, 0.65);
            if !st.key_down && !self.lossless_audit {
                st.apply_release_damping(self.params.string_release_damp_s_inv);
            }
        }
        self.body.apply_params(&self.params, size, mic_wet);
        self.rayleigh
            .configure(self.params.body_plate_radius_m * size, 0.52, self.sample_rate_hz);
    }

    /// Steps one frame across all 4 strings, tall-fret barriers, 5-port `复手` Schur bridge,
    /// air-stiffened Wutong soundboard, close-mic studio FDN, and 3D Rayleigh radiation.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        let dt = self.dt;
        let (_, _, _, _, bridge_mod, _, _) = self.macro_modifiers();
        let c_bridge_v = (self.params.bridge_lever_ratio * bridge_mod).clamp(0.05, 3.2);
        let c_bridge_h = 0.28 * c_bridge_v;
        let kappa_vh = 1.8 * c_bridge_v;

        let mut step_diss_j = 0.0_f64;
        let mut step_ext_work_j = 0.0_f64;

        for st in self.strings.iter_mut() {
            let (d, w) = st.step_local(dt, self.lossless_audit);
            step_diss_j += d;
            step_ext_work_j += w;
        }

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
        self.bridge.couple_vertical_slice(
            &mut self.strings,
            &mut self.body.top_bank,
            &self.body.bridge_v_acc,
            c_bridge_v,
            dt,
            self.lossless_audit,
        );
        self.bridge.couple_horizontal_slice(
            &mut self.strings,
            &mut self.body.top_bank,
            &self.body.bridge_h_acc,
            c_bridge_h,
            dt,
            self.lossless_audit,
        );

        let plate_diss = self.body.step_plate_with_diss();
        if !self.lossless_audit {
            step_diss_j += plate_diss;
        }
        let (fdn_lr, fdn_diss) = self.body.step_fdn_with_diss();
        if !self.lossless_audit {
            step_diss_j += fdn_diss;
        }

        self.sample_counter += 1;
        self.last_dissipated_j += step_diss_j;
        self.last_external_work_j += step_ext_work_j;

        let (rad_l, rad_r) = self.body.radiate_stereo(fdn_lr);
        let (p_l, p_r) = self.rayleigh.process_stereo(rad_l, rad_r);
        let bright_scale = 0.70 + 0.60 * self.macros.resonator_brightness;
        let gain = OUTPUT_GAIN * bright_scale;
        (p_l * gain, p_r * gain)
    }
}

impl Instrument for Pipa {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("pipa sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        let (_, _, _, _, _, size, _) = self.macro_modifiers();
        self.rayleigh
            .configure(self.params.body_plate_radius_m * size, 0.52, sample_rate_hz);
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz)?;
        }
        self.body.prepare(sample_rate_hz)?;
        Ok(())
    }

    fn reset(&mut self) {
        let st_params = Self::to_string_params(&self.params);
        for st in self.strings.iter_mut() {
            let beta = (self.params.nail_distance_m / st.spec.open_length_m).clamp(0.06, 0.42);
            st.reset(&st_params, beta);
            if !self.lossless_audit {
                st.apply_release_damping(self.params.string_release_damp_s_inv);
            }
        }
        self.body.reset();
        self.rayleigh.reset();
        self.sample_counter = 0;
        self.pluck_seq = 0;
        self.lunzhi_digit = 0;
        self.last_plucked_string = 3;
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
        let s_idx = self.allocate_string_for_note(note);
        let (hardness, dist_off_m, inharm, decay, _, _, _) = self.macro_modifiers();
        let st_params = Self::to_string_params(&self.params);
        self.pluck_seq += 1;

        let st = &mut self.strings[s_idx];
        let dt_since_same =
            self.sample_counter.saturating_sub(st.last_pluck_sample) as f64 * self.dt;
        let is_lunzhi =
            st.last_pluck_seq > 0 && st.active_midi == note && dt_since_same < LUNZHI_WINDOW_S;
        if is_lunzhi {
            self.lunzhi_digit = (self.lunzhi_digit + 1) % LUNZHI_DIGITS.len();
        } else {
            // Alternate `弹` (index) and `挑` (thumb) on regular single strokes.
            self.lunzhi_digit = usize::from(self.pluck_seq % 2 == 0);
        }
        let (pos_shift, w_mult, ang_off) = LUNZHI_DIGITS[self.lunzhi_digit];

        st.last_pluck_seq = self.pluck_seq;
        st.last_pluck_sample = self.sample_counter;
        let w_prim = self.params.nail_contact_width_m * w_mult;
        let w_edge = (0.42 * w_prim).max(0.0004);
        let raw_dist = (self.params.nail_distance_m + dist_off_m + pos_shift).clamp(0.035, 0.24);
        let fret_len = st.spec.open_length_m
            * 2.0_f64.powf(-f64::from(note.saturating_sub(st.spec.open_midi)) / 12.0);
        let beta = (raw_dist / fret_len.max(0.14)).clamp(0.06, 0.45);
        st.tune_fretted(note, &st_params, inharm, decay, beta, w_prim, w_edge, 0.68);
        st.update_tension_bend(0.0, self.pitch_bend_semi);
        self.last_plucked_string = s_idx;

        let vel_eff = (velocity * self.expression.clamp(0.25, 1.35)).clamp(0.05, 1.0);
        let (plant_dur, plant_damp) = if is_lunzhi {
            (0.000_45, self.params.nail_lunzhi_damp_s_inv)
        } else {
            (0.000_90, (self.params.nail_lunzhi_damp_s_inv * 1.9).min(4_000.0))
        };
        let trigger = PluckTriggerParams {
            velocity: vel_eff,
            beta,
            primary_width_m: w_prim,
            edge_width_m: w_edge,
            edge_share: ((0.52 + 0.34 * vel_eff) * hardness.clamp(0.5, 1.8)).clamp(0.28, 0.88),
            force_min_n: self.params.nail_force_min_n,
            force_max_n: self.params.nail_force_max_n,
            stiffness_n_m: self.params.nail_stiffness_n_m * hardness,
            damping_ns_m: self.params.nail_damping_ns_m,
            release_time_s: self.params.nail_release_time_s,
            angle_rad: (self.params.nail_angle_rad + ang_off).clamp(0.12, 1.35),
            plant_duration_s: plant_dur,
            plant_damp_s_inv: plant_damp,
            inharm_mod: inharm,
            asperity_depth: if st.spec.is_wound { 0.20 } else { 0.14 },
        };
        st.trigger_pluck(&trigger, self.lossless_audit);
    }

    fn note_off(&mut self, note: u8) {
        for st in self.strings.iter_mut() {
            if st.key_down && st.active_midi == note {
                st.key_down = false;
                if self.pedal < 0.5 && !self.lossless_audit {
                    let mult = if st.active_fret == 0 { 0.42 } else { 1.0 };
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
        let mut bent_any = false;
        for st in self.strings.iter_mut() {
            if st.key_down {
                st.update_tension_bend(0.0, self.pitch_bend_semi);
                bent_any = true;
            }
        }
        if !bent_any {
            let idx = self.last_plucked_string.min(NUM_PIPA_STRINGS - 1);
            self.strings[idx].update_tension_bend(0.0, self.pitch_bend_semi);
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
        let mut linear_j = self.body.plate_energy_j();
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
        &PIPA_PARAM_BOUNDS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = PipaPhysicalParams::from_slice(theta)?;
        self.apply_all_params_internal();
        Ok(())
    }
}
