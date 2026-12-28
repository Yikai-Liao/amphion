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
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use crate::phs::{DiracJunction, EnergyLedger, ModalAccess, ModalBank, PrimitiveUsageCounters};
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
        let params = BowedPhysicalParams::from_preset_with_bounds(preset, profile.param_bounds)?;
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

    /// Exports CubeCL GPU-ready 512-mode corpus + 16-ch FWHT FDN tables for Gate G5.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        self.corpus.gpu_body_tables()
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
        let mic_wet = 0.40 + 1.20 * m.body_mic_distance;
        (
            friction_mod,
            inharm_mod,
            decay_mod,
            beta_offset,
            bridge_mod,
            size_scale,
            mic_wet,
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
                st.bowed_bank.set_pitch_ratio(ratio);
                st.horiz_bank.set_pitch_ratio(ratio);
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
        self.sample_counter += 1;

        let (_, _, _, _, bridge_mod, _, mic_wet) = self.macro_modifiers();
        let c_bridge =
            (self.params.bridge_coupling_kappa * self.profile.bridge_lever_per_kappa * bridge_mod)
                .clamp(0.05, 4.0);
        let c_horiz = 0.42 * c_bridge;

        for s in 0..NUM_BOWED_STRINGS {
            self.strings[s].advance_frame_controls(
                dt,
                self.profile,
                &self.params,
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
        let mut p_cav_mid = 0.0_f64;

        // 1. Exact monolithic 10-port Woodbury/Schur substeps (2x oversampled < 64 kHz):
        //    3-pt Dupont bow + 4 vertical string bridge-slopes + corpus shell + Helmholtz A_0.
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
            p_cav_mid = tel.cavity_pressure_pa;
        }

        // 2. Orthogonal horizontal string polarization (Kirchhoff-Carrier SAV) + conservative
        //    5-port horizontal bridge-slope Schur coupling into corpus rocking admittance.
        for s in 0..NUM_BOWED_STRINGS {
            step_diss_j += self.strings[s].step_horiz_sav(dt);
        }
        self.schur.couple_horiz_bridge_slope_kick(
            &mut self.strings,
            beta_scales,
            &mut self.corpus,
            c_horiz,
            dt,
        );

        // 3. Conservative 2-way Givens wave-port exchange with close-mic studio FWHT16 FDN.
        let (fdn_lr, fdn_diss) = self.corpus.step_fdn_with_diss();
        if !self.lossless_audit {
            step_diss_j += fdn_diss;
        }

        self.last_dissipated_j += step_diss_j;
        self.last_external_work_j += step_work_j;

        let (rad_l, rad_r) = self
            .corpus
            .radiate_stereo(p_cav_mid, fdn_lr, &self.params, mic_wet);
        let bright_tilt = 0.70 + 0.60 * self.macros.resonator_brightness;
        let gain = self.profile.output_gain * bright_tilt;
        (rad_l * gain, rad_r * gain)
    }

    fn apply_all_params_internal(&mut self) {
        let (fric, inh, dec, beta_off, _, size_sc, _) = self.macro_modifiers();
        for s in 0..NUM_BOWED_STRINGS {
            let midi = self.strings[s].active_midi;
            self.strings[s].apply_params(self.profile, &self.params, fric, inh);
            self.strings[s].tune_open_base(self.profile, &self.params, inh, dec, beta_off);
            self.strings[s].tune_to_midi(midi, self.profile, &self.params, beta_off);
        }
        self.corpus.apply_params(self.profile, &self.params, size_sc);
        self.refresh_all_caches();
    }
}

/// Exact zero-work bidirectional 2-way Cayley Dirac velocity-port exchange between two [`ModalBank`]s
/// (retained for [`super::ClassicalGuitar`]).
#[inline]
pub(crate) fn couple_banks_cayley_2way(
    bank_a: &mut ModalBank,
    acc_a: &ModalAccess,
    bank_b: &mut ModalBank,
    acc_b: &ModalAccess,
    kappa: f64,
    dt: f64,
    counters: &mut PrimitiveUsageCounters,
) {
    if kappa <= 0.0 || acc_a.eff_inv_mass <= 0.0 || acc_b.eff_inv_mass <= 0.0 {
        return;
    }
    let sa = acc_a.window.start.min(bank_a.padded_len);
    let na = acc_a.window.end.min(bank_a.padded_len);
    let sb = acc_b.window.start.min(bank_b.padded_len);
    let nb = acc_b.window.end.min(bank_b.padded_len);
    let lvl = bank_a.simd_level();
    let v_a0 = crate::math::simd::dot_f64(lvl, &acc_a.phi[sa..na], &bank_a.p[sa..na]);
    let v_b0 = crate::math::simd::dot_f64(lvl, &acc_b.phi[sb..nb], &bank_b.p[sb..nb]);
    let (v_a_mid, v_b_mid) = DiracJunction::cayley_2way_counted(
        counters,
        kappa * acc_a.eff_inv_mass,
        kappa * acc_b.eff_inv_mass,
        v_a0,
        v_b0,
        dt,
    );
    let imp_a = -dt * kappa * v_b_mid;
    let imp_b = dt * kappa * v_a_mid;
    for k in sa..na {
        bank_a.p[k] += imp_a * acc_a.phi[k];
    }
    for k in sb..nb {
        bank_b.p[k] += imp_b * acc_b.phi[k];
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
        for st in self.strings.iter_mut() {
            st.prepare(sample_rate_hz)?;
        }
        self.corpus.prepare(sample_rate_hz)?;
        self.refresh_all_caches();
        Ok(())
    }

    fn reset(&mut self) {
        for st in self.strings.iter_mut() {
            st.reset(self.profile, &self.params);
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
        if target_s != old_s {
            self.strings[old_s].release_bow(self.lossless_audit, self.profile, &self.params);
            self.refresh_string_cache(old_s);
        }
        self.active_string = target_s;
        self.active_note = Some(note);
        let st = &mut self.strings[target_s];
        st.tune_to_midi(note, self.profile, &self.params, beta_off);
        st.engage_bow(
            velocity,
            self.expression,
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
                self.strings[s].release_bow(self.lossless_audit, self.profile, &self.params);
                self.refresh_string_cache(s);
            }
        }
    }

    fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal = pedal.clamp(0.0, 1.0);
            if self.pedal < 0.5 && self.active_note.is_none() {
                let s = self.active_string;
                self.strings[s].release_bow(self.lossless_audit, self.profile, &self.params);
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
            self.expression = value.clamp(0.0, 1.5);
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
        Some(BowedCorpus::gpu_spec())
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
        self.apply_all_params_internal();
        Ok(())
    }
}
