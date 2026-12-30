//! Shared 4-string bowed chordophone engine powering [`super::BowedCello`] and
//! [`super::ConcertViolin`] on Amphion's closed 4-primitive Port-Hamiltonian narrow waist.

/// Coupled arched spruce/maple corpus, f-hole Helmholtz cavity, and studio FDN.
pub mod corpus;
/// Shared physical parameter schema and family geometry profiles.
pub mod params;
mod schur;
/// Stiff 2-polarization transverse + torsional bowed string with 3-pt Dupont bow ribbon.
pub mod string;

pub use corpus::{BOWED_FDN_CH, BowedCorpus, CORPUS_MODES};
pub use params::{
    BOWED_PARAM_COUNT, BowedFamilyProfile, BowedLowModeSpec, BowedPhysicalParams, BowedStringSpec,
    LOW_CORPUS_MODES, LowModeAnchor, NUM_BOWED_STRINGS,
};
pub use string::{
    BOW_RIBBON_PTS, BOWED_BANK_MODES, BowedString, HORIZ_MODES, TORS_MODES, TRANS_MODES,
};

use crate::MacroParams;
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::{
    BodyGpuSpec, Instrument, PassiveBodyBaseline, PassiveBodyBpttPreset,
    PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{EnergyLedger, PassiveSubsystem, PrimitiveUsageCounters};
use schur::BowedSchurSolver;
use std::f64::consts::TAU;

/// Shared 4-string violin-family multiphysics instrument parameterized by [`BowedFamilyProfile`].
#[derive(Clone, Debug)]
pub struct BowedStringInstrument {
    profile: &'static BowedFamilyProfile,
    sample_rate_hz: f64,
    dt: f64,
    params: BowedPhysicalParams,
    strings: Box<[BowedString]>,
    corpus: BowedCorpus,
    schur: BowedSchurSolver,
    active_string: usize,
    active_note: Option<u8>,
    expression: f64,
    pitch_bend_semi: f64,
    received_pitch_bend: bool,
    pedal: f64,
    macros: MacroParams,
    lossless_audit: bool,
    sample_counter: u64,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    /// Parametric pitch-retune work booked by control events, flushed into the next frame's ledger.
    pending_external_work_j: f64,
    last_bridge_drive: (f64, f64, f64),
    last_cavity_rad: f64,
}

impl BowedStringInstrument {
    /// Constructs a bowed family instrument from `profile` and explicit `params`.
    pub fn with_params(
        profile: &'static BowedFamilyProfile,
        sample_rate_hz: f64,
        params: BowedPhysicalParams,
    ) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let mut strings_vec = Vec::with_capacity(NUM_BOWED_STRINGS);
        for (idx, &spec) in profile.strings.iter().enumerate() {
            strings_vec.push(BowedString::new(
                spec,
                profile,
                &params,
                sample_rate_hz,
                idx as u64 + 1,
            )?);
        }
        let corpus = BowedCorpus::new(profile, &params, sample_rate_hz)?;
        let mut inst = Self {
            profile,
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            params,
            strings: strings_vec.into_boxed_slice(),
            corpus,
            schur: BowedSchurSolver::new(),
            active_string: profile.default_active_string.min(NUM_BOWED_STRINGS - 1),
            active_note: None,
            expression: 0.85,
            pitch_bend_semi: 0.0,
            received_pitch_bend: false,
            pedal: 0.0,
            macros: MacroParams::default(),
            lossless_audit: false,
            sample_counter: 0,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            pending_external_work_j: 0.0,
            last_bridge_drive: (0.0, 0.0, 0.0),
            last_cavity_rad: 0.0,
        };
        inst.refresh_all_caches();
        Ok(inst)
    }

    /// Constructs from `profile` defaults.
    pub fn new(
        profile: &'static BowedFamilyProfile,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        Self::with_params(
            profile,
            sample_rate_hz,
            BowedPhysicalParams::defaults_from_bounds(profile.param_bounds),
        )
    }

    /// Constructs from `profile` and a deserialized [`PhysicalCalibrationPreset`].
    pub fn from_preset(
        profile: &'static BowedFamilyProfile,
        sample_rate_hz: f64,
        preset: &PhysicalCalibrationPreset,
    ) -> Result<Self, &'static str> {
        let params = BowedPhysicalParams::from_preset_with_bounds(
            profile.slug,
            preset,
            profile.param_bounds,
        )?;
        Self::with_params(profile, sample_rate_hz, params)
    }

    /// Borrows the active SI physical parameters.
    pub fn physical_params(&self) -> &BowedPhysicalParams {
        &self.params
    }

    /// Borrows the coupled wooden corpus.
    pub fn corpus(&self) -> &BowedCorpus {
        &self.corpus
    }

    /// Borrows the 4 physical bowed strings (telemetry & verification).
    pub fn strings(&self) -> &[BowedString] {
        &self.strings
    }

    /// Exports CubeCL GPU-ready 512-mode corpus + 16-ch FWHT FDN tables for Gate G5.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        self.corpus.gpu_body_tables()
    }

    /// Returns the most recent per-frame coupled vertical & horizontal bridge impulses `(N * s)`.
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        (self.last_bridge_drive.0, self.last_bridge_drive.1)
    }

    /// Returns the most recent per-frame 3-channel bridge impulses `(v, h, longitudinal_rosin)` (`N * s`).
    #[inline]
    pub fn last_bridge_drive_3ch(&self) -> (f64, f64, f64) {
        self.last_bridge_drive
    }

    /// Returns the most recent per-frame f-hole Helmholtz monopole radiation contribution
    /// (in the same pre-`output_gain` acoustic radiation units as `corpus.rad_l/rad_r`).
    #[inline]
    pub fn last_cavity_rad(&self) -> f64 {
        self.last_cavity_rad
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] for Stage-2 BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        self.corpus.body_bptt_baseline()
    }

    /// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto the coupled corpus
    /// and refreshes Schur mobility caches.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        if preset.instrument != self.profile.slug {
            return Err("BPTT preset instrument slug mismatch");
        }
        let (_, _, _, _, _, size_sc, room_mix) = self.macro_modifiers();
        self.corpus
            .apply_bptt_preset(self.profile, &self.params, size_sc, room_mix, preset)?;
        self.refresh_all_caches();
        Ok(())
    }

    /// Clears any active Stage-2 BPTT overlay and restores pure Stage-1 SI operators.
    pub fn clear_body_bptt_preset(&mut self) {
        let (_, _, _, _, _, size_sc, room_mix) = self.macro_modifiers();
        self.corpus
            .clear_bptt_preset(self.profile, &self.params, size_sc, room_mix);
        self.refresh_all_caches();
    }

    /// Steps one frame and returns `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h))`.
    pub fn step_frame_with_bridge_drive(&mut self) -> ((f64, f64), (f64, f64)) {
        let lr = self.step_frame_f64();
        (lr, self.last_bridge_drive())
    }

    /// Steps one frame and returns `((out_l, out_r), (bridge_impulse_v, bridge_impulse_h, bridge_impulse_l))`.
    pub fn step_frame_with_bridge_drive_3ch(&mut self) -> ((f64, f64), (f64, f64, f64)) {
        let lr = self.step_frame_f64();
        (lr, self.last_bridge_drive)
    }

    fn string_bank_energy_j(&self, s: usize) -> f64 {
        let st = &self.strings[s];
        st.bowed_bank.hamiltonian_energy_j() + st.horiz_bank.hamiltonian_energy_j()
    }

    fn dt_sub(&self) -> f64 {
        self.dt / self.strings[0].oversample() as f64
    }

    fn refresh_string_cache(&mut self, s: usize) {
        let dt_sub = self.dt_sub();
        let beta_scale = self.strings[s].bowed_bank.pitch_ratio.sqrt();
        self.schur
            .refresh_string_cache(s, &self.strings[s], beta_scale, dt_sub);
    }

    fn refresh_all_caches(&mut self) {
        self.schur.refresh_corpus_cache(&self.corpus);
        for s in 0..NUM_BOWED_STRINGS {
            self.refresh_string_cache(s);
        }
    }

    fn select_string_for_note(&self, midi: u8) -> usize {
        if midi < self.profile.strings[1].open_midi {
            0
        } else if midi < self.profile.strings[2].open_midi {
            1
        } else if midi < self.profile.strings[3].open_midi {
            2
        } else {
            3
        }
    }

    fn macro_modifiers(&self) -> (f64, f64, f64, f64, f64, f64, f64) {
        let m = &self.macros;
        let friction_mod = 0.75 + 0.50 * m.exciter_friction;
        let inharm_mod = 0.50 + 1.00 * m.resonator_inharmonicity;
        let decay_mod = 1.0 / (0.60 + 0.80 * m.resonator_decay_time);
        let beta_offset = (m.exciter_position - 0.5) * 0.08;
        let bridge_mod = 0.50 + 1.00 * m.body_coupling;
        let size_scale = 0.85 + 0.30 * m.body_size;
        let room_mix = m.room_mix;
        (
            friction_mod,
            inharm_mod,
            decay_mod,
            beta_offset,
            bridge_mod,
            size_scale,
            room_mix,
        )
    }

    fn update_live_pitch_and_vibrato(&mut self) {
        if self.lossless_audit {
            return;
        }
        let use_auto_vib = !self.received_pitch_bend && self.profile.auto_vibrato_semi > 0.0;
        let dt_sub = self.dt_sub();
        for s in 0..NUM_BOWED_STRINGS {
            let st = &mut self.strings[s];
            let open_f = f64::from(st.spec.open_midi);
            let is_active = s == self.active_string;
            let vib_semi = if use_auto_vib && is_active && st.held && st.note_age_s > 0.12 {
                let env = ((st.note_age_s - 0.12) / 0.22).clamp(0.0, 1.0);
                let phase = TAU * 5.4 * (st.note_age_s - 0.12);
                self.profile.auto_vibrato_semi * env * phase.sin()
            } else {
                0.0
            };
            // Keep intonation compensation latched continuously across release (no +15c release snap!).
            let intonation_comp = st.cur_intonation_comp_semi;
            let bend = if is_active { self.pitch_bend_semi } else { 0.0 };
            let semi = (st.cur_pitch_midi - open_f) + bend + vib_semi + intonation_comp;
            let ratio = 2.0_f64.powf(semi / 12.0).clamp(0.5, 4.0);
            let prev = st.bowed_bank.pitch_ratio;
            if (ratio - prev).abs() > 1e-12 {
                let e_before = st.bowed_bank.hamiltonian_energy_j()
                    + st.horiz_bank.hamiltonian_energy_j();
                st.bowed_bank.set_pitch_ratio(ratio);
                st.bowed_bank.sync_sav_from_state();
                st.horiz_bank.set_pitch_ratio(ratio);
                st.horiz_bank.sync_sav_from_state();
                let e_after = st.bowed_bank.hamiltonian_energy_j()
                    + st.horiz_bank.hamiltonian_energy_j();
                self.pending_external_work_j += e_after - e_before;
                self.schur
                    .refresh_string_cache(s, st, ratio.sqrt(), dt_sub);
            }
        }
    }

    /// Steps one frame in `f64` precision across all 4 coupled strings, corpus, Helmholtz, and FDN.
    pub fn step_frame_f64(&mut self) -> (f64, f64) {
        let dt = self.dt;
        if self.sample_counter & 7 == 0 {
            self.update_live_pitch_and_vibrato();
        }
        self.last_external_work_j += self.pending_external_work_j;
        self.pending_external_work_j = 0.0;
        self.sample_counter += 1;

        let (_, _, _, beta_offset, bridge_mod, _, _) = self.macro_modifiers();
        let c_bridge =
            (self.params.bridge_coupling_kappa * self.profile.bridge_lever_per_kappa * bridge_mod)
                .clamp(0.05, 4.0);
        let c_horiz = 0.42 * c_bridge;

        for s in 0..NUM_BOWED_STRINGS {
            self.strings[s].advance_frame_controls(
                dt,
                self.profile,
                &self.params,
                beta_offset,
                s == self.active_string,
                self.lossless_audit,
            );
        }

        let beta_scales: [f64; NUM_BOWED_STRINGS] =
            core::array::from_fn(|s| self.strings[s].bowed_bank.pitch_ratio.sqrt());
        let sub_n = self.strings[0].oversample();
        let dt_sub = dt / sub_n as f64;

        let mut step_work_j = 0.0_f64;
        let mut step_diss_j = 0.0_f64;
        let mut u_h_mid = 0.0_f64;
        let mut impulse_v = 0.0_f64;
        let mut impulse_l = 0.0_f64;

        // 1. Exact monolithic 10-port Woodbury/Schur substeps (2x oversampled < 64 kHz):
        //    3-pt thermal elasto-plastic bow + compliant hair + 4 vertical strings +
        //    corpus shell + Helmholtz A_0 + passive longitudinal rosin traction.
        for _ in 0..sub_n {
            let tel = self.schur.step_monolithic(
                &mut self.strings,
                beta_scales,
                self.active_string,
                &mut self.corpus,
                c_bridge,
                dt_sub,
                self.lossless_audit,
            );
            step_work_j += tel.external_work_j;
            step_diss_j += tel.dissipated_j;
            u_h_mid = tel.cavity_flow_m3_s;
            impulse_v += tel.bridge_impulse_v;
            impulse_l += tel.bridge_impulse_l;
        }

        // 2. Orthogonal horizontal string polarization (Kirchhoff-Carrier SAV) + conservative
        //    5-port horizontal bridge-slope Schur coupling into corpus rocking admittance.
        for s in 0..NUM_BOWED_STRINGS {
            step_diss_j += self.strings[s].step_horiz_sav(dt);
        }
        let impulse_h = self.schur.couple_horiz_bridge_slope_kick(
            &mut self.strings,
            beta_scales,
            &mut self.corpus,
            c_horiz,
            dt,
        );
        self.last_bridge_drive = (impulse_v, impulse_h, impulse_l);

        // 3. Dry 3D retarded Rayleigh–Sommerfeld ORTF stereo radiation (arched corpus + f-holes),
        //    followed by strictly feed-forward studio chamber room (bit-exact dry at room_mix == 0.0).
        let bright_tilt = 0.70 + 0.60 * self.macros.resonator_brightness;
        let gain = self.profile.output_gain * bright_tilt;
        // Sample instantaneous monopole pressure BEFORE `radiate_dry_stereo` advances `prev_u_h_mid`.
        self.last_cavity_rad = self.corpus.cavity_rad_mono(u_h_mid, &self.params);
        let inv_dt = self.sample_rate_hz;
        let (rad_l, rad_r) = self.corpus.radiate_dry_stereo(
            u_h_mid,
            &self.params,
            impulse_v * inv_dt,
            impulse_h * inv_dt,
            impulse_l * inv_dt,
        );
        let dry_l = rad_l * gain;
        let dry_r = rad_r * gain;

        let ((out_l, out_r), room_led) = self.corpus.process_room_stereo(dry_l, dry_r);
        if !self.lossless_audit {
            step_diss_j += room_led.dissipated_j;
            step_work_j += room_led.external_work_j;
        }
        self.last_dissipated_j += step_diss_j;
        self.last_external_work_j += step_work_j;
        (out_l, out_r)
    }

    fn apply_all_params_internal(&mut self) {
        let (fric, inh, dec, beta_off, _, size_sc, mic_wet) = self.macro_modifiers();
        for s in 0..NUM_BOWED_STRINGS {
            let midi = self.strings[s].active_midi;
            self.strings[s].apply_params(self.profile, &self.params, fric, inh);
            self.strings[s].tune_open_base(self.profile, &self.params, inh, dec, beta_off);
            self.strings[s].tune_to_midi(midi, self.profile, &self.params, beta_off);
        }
        self.corpus
            .apply_params(self.profile, &self.params, size_sc, mic_wet);
        self.refresh_all_caches();
    }
}

impl Instrument for BowedStringInstrument {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        let (_, _, _, beta_off, _, _, _) = self.macro_modifiers();
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz, self.profile, &self.params, beta_off)?;
        }
        self.corpus.prepare(sample_rate_hz)?;
        self.refresh_all_caches();
        Ok(())
    }

    fn reset(&mut self) {
        let (fric, inh, dec, beta_off, _, _, _) = self.macro_modifiers();
        for st in self.strings.iter_mut() {
            st.reset(self.profile, &self.params, fric, inh, dec, beta_off);
        }
        self.corpus.reset();
        self.schur.reset();
        self.active_string = self.profile.default_active_string.min(NUM_BOWED_STRINGS - 1);
        self.active_note = None;
        self.expression = 0.85;
        self.pitch_bend_semi = 0.0;
        self.received_pitch_bend = false;
        self.pedal = 0.0;
        self.sample_counter = 0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.pending_external_work_j = 0.0;
        self.last_bridge_drive = (0.0, 0.0, 0.0);
        self.last_cavity_rad = 0.0;
        self.refresh_all_caches();
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let target_s = self.select_string_for_note(note);
        let (_, _, _, beta_off, _, _, _) = self.macro_modifiers();
        let old_s = self.active_string;
        let mut carry_vel_abs = 0.0_f64;
        if target_s != old_s {
            if self.strings[old_s].held || self.strings[old_s].release_age_s < 0.04 {
                carry_vel_abs = self.strings[old_s].cur_vel.abs();
            }
            self.strings[old_s].release_bow(self.lossless_audit, true, self.profile, &self.params);
            self.refresh_string_cache(old_s);
        }
        self.active_string = target_s;
        self.active_note = Some(note);
        let e_tune_before = self.string_bank_energy_j(target_s);
        let st = &mut self.strings[target_s];
        st.tune_to_midi(note, self.profile, &self.params, beta_off);
        let e_tune_after = st.bowed_bank.hamiltonian_energy_j() + st.horiz_bank.hamiltonian_energy_j();
        self.pending_external_work_j += e_tune_after - e_tune_before;
        let st = &mut self.strings[target_s];
        st.engage_bow(
            velocity,
            self.expression,
            carry_vel_abs,
            self.profile,
            &self.params,
            beta_off,
            self.lossless_audit,
        );
        self.refresh_string_cache(target_s);
        self.update_live_pitch_and_vibrato();
    }

    fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            if self.pedal < 0.5 || self.lossless_audit {
                let s = self.active_string;
                self.strings[s].release_bow(self.lossless_audit, false, self.profile, &self.params);
                self.refresh_string_cache(s);
            }
        }
    }

    fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
            if self.pedal < 0.5 && self.active_note.is_none() {
                let s = self.active_string;
                self.strings[s].release_bow(self.lossless_audit, false, self.profile, &self.params);
                self.refresh_string_cache(s);
            }
        }
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            if semitones.abs() > 1e-5 {
                self.received_pitch_bend = true;
            }
            self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            self.update_live_pitch_and_vibrato();
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
            let (_, _, _, beta_off, _, _, _) = self.macro_modifiers();
            let s = self.active_string;
            self.strings[s].update_expression(
                self.expression,
                self.profile,
                &self.params,
                beta_off,
                self.lossless_audit,
            );
            self.refresh_string_cache(s);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if params.is_valid() {
            self.macros = *params;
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
            st.set_lossless_audit(enabled, self.profile, &self.params);
        }
        self.corpus.set_lossless_audit(enabled);
        self.refresh_all_caches();
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let mut linear_j = self.corpus.body_and_cavity_energy_j();
        let mut nonlinear_j = 0.0_f64;
        for st in self.strings.iter() {
            let (sl, snl) = st.energies_j();
            linear_j += sl;
            nonlinear_j += snl;
        }
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j: self.corpus.fdn_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.schur.usage_counters();
        total.merge(self.corpus.usage_counters());
        for st in self.strings.iter() {
            total.merge(st.usage_counters());
        }
        total
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn apply_body_bptt_preset(
        &mut self,
        preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        match preset {
            Some(p) => Self::apply_body_bptt_preset(self, p),
            None => {
                self.clear_body_bptt_preset();
                Ok(())
            }
        }
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        self.profile.param_bounds
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params =
            BowedPhysicalParams::from_slice_with_bounds(theta, self.profile.param_bounds)?;
        // Always rebuild `ModalRayleighArray` from un-modulated baseline (`size_scale = 1.0`)
        // so `from_preset` + `set_macros` matches `apply_physical_params` + `reset` bit-exact.
        self.corpus.apply_params(self.profile, &self.params, 1.0, 0.5);
        self.corpus.rebuild_rayleigh(self.profile)?;
        self.apply_all_params_internal();
        Ok(())
    }
}
