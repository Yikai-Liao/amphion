//! Shared Layer-2.5 keyboard runtime orchestration ([`DcBlockerStereo`], [`PluckedKeyboardEngine`]).
//!
//! # Information Hiding & Invariants
//! - **Hides**: Complete assembly and zero-allocation audio-thread stepping for plucked-string
//!   keyboard instruments (`Harpsichord`, `Spinet`, `Virginal`, `Lautenwerck`) over the shared
//!   [`SoundboardModel`], [`KeyboardSoundboardBody`], [`PluckedKeyScale`], [`PluckedKeyVoice`],
//!   and [`SympatheticHarp`], including exact Gate-G3 [`EnergyLedger`] integration, passive
//!   wooden jack-fall buffering, true dry `room_mix == 0.0`, and GPU modal-body table export.
//! - **Contract**: Layer-3 declarative instruments (e.g., `Harpsichord`) supply only their
//!   physical SI geometry, string scaling, and registration policy via [`PluckedKeyboardConfig`].

use super::piano_spec::{
    RadiationAndCavitySpec, RibAndBridgeSpec, SolverConfigSpec, SoundboardPanelSpec,
};
use super::soundboard_fem::{
    BridgeKeyPoint, SoundboardEigenDiagnostics, SoundboardFemConfig, SoundboardModel,
};
use super::string_scale::{
    PluckedKeyScale, PluckedKeySpec, SympatheticHarp, build_plucked_keyboard_scale,
};
use super::upper_body::{CoupledSoundboardBodyConfig, KeyboardSoundboardBody};
use super::voice::{KeyboardMacroMods, PluckedKeyVoice};
use crate::MacroParams;
use crate::phs::{EnergyLedger, PassiveSubsystem, PrimitiveUsageCounters};
use std::f64::consts::PI;

/// First-order stereo DC-blocking acoustic pressure output stage shared across keyboard families.
#[derive(Clone, Copy, Debug, Default)]
pub struct DcBlockerStereo {
    hp_in: [f64; 2],
    hp_out: [f64; 2],
}

impl DcBlockerStereo {
    /// Clears filter history without allocation.
    #[inline]
    pub fn reset(&mut self) {
        self.hp_in = [0.0; 2];
        self.hp_out = [0.0; 2];
    }

    /// Scales stereo acoustic pressure (`Pa`) by `gain` and removes sub-sonic DC drift.
    #[inline]
    pub fn process(&mut self, pl: f64, pr: f64, gain: f64, corner_hz: f64, dt: f64) -> [f64; 2] {
        let r_hp = (-2.0 * PI * corner_hz * dt).exp();
        let raw = [pl * gain, pr * gain];
        let mut out = [0.0; 2];
        for ch in 0..2 {
            let y = raw[ch] - self.hp_in[ch] + r_hp * self.hp_out[ch];
            self.hp_in[ch] = raw[ch];
            self.hp_out[ch] = y;
            out[ch] = y;
        }
        out
    }
}

/// Complete declarative SI specification consumed by [`PluckedKeyboardEngine`].
#[derive(Clone, Debug)]
pub struct PluckedKeyboardConfig {
    /// Lowest playable MIDI note (e.g., `29` = F1).
    pub lowest_midi: u8,
    /// Soundboard orthotropic panel specification.
    pub panel: SoundboardPanelSpec,
    /// Rib and bridge material specification.
    pub ribs_bridge: RibAndBridgeSpec,
    /// Air cavity, rim diffraction, lid, microphone, and output scaling specification.
    pub radiation: RadiationAndCavitySpec,
    /// FEM quadrature and radiation grid solver settings.
    pub solver: SolverConfigSpec,
    /// Rayleigh-Ritz basis count along x.
    pub fem_nx: usize,
    /// Rayleigh-Ritz basis count along y.
    pub fem_ny: usize,
    /// Reference key index for driving-point mobility diagnostics.
    pub mobility_ref_key: usize,
    /// Per-key curved bridge layout (`len == num_keys`).
    pub bridge_points: Vec<BridgeKeyPoint>,
    /// Upper spruce continuum + close-mic FDN body configuration.
    pub body_cfg: CoupledSoundboardBodyConfig,
    /// Per-key SI string and plectrum specifications (`len == num_keys`).
    pub key_specs: Vec<PluckedKeySpec>,
    /// Sympathetic harp `(open, damped, pedal)` coupling gains.
    pub symp_gains: (f64, f64, f64),
    /// Base pluck position offset from physical parameters.
    pub base_pluck_beta_offset: f64,
    /// Passive wooden jack-fall impulse gain on key release (`N`).
    pub jack_fall_gain_n: f64,
    /// Resistive jack-felt damper slew time constant (`s`).
    pub damper_slew_tau_s: f64,
    /// Whether the secondary octave choir (e.g. `4'`) is initially engaged.
    pub octave_choir_enabled: bool,
}

/// Shared plucked-string keyboard multiphysics engine built strictly on `crate::phs::*`.
#[derive(Clone, Debug)]
pub struct PluckedKeyboardEngine {
    sample_rate_hz: f64,
    dt: f64,
    lowest_midi: u8,
    highest_midi: u8,
    panel: SoundboardPanelSpec,
    ribs_bridge: RibAndBridgeSpec,
    radiation: RadiationAndCavitySpec,
    solver: SolverConfigSpec,
    fem_nx: usize,
    fem_ny: usize,
    mobility_ref_key: usize,
    bridge_points: Box<[BridgeKeyPoint]>,
    body: KeyboardSoundboardBody,
    symp_harp: SympatheticHarp,
    symp_gains: (f64, f64, f64),
    scales: Box<[PluckedKeyScale]>,
    voices: Box<[PluckedKeyVoice]>,
    octave_choir_enabled: bool,
    base_pluck_beta_offset: f64,
    damper_slew_tau_s: f64,
    room_wet_active: bool,
    pedal_hold: bool,
    last_pedal_macro: f64,
    pitch_bend_semi: f64,
    expression: f64,
    macros: MacroParams,
    macro_mods: KeyboardMacroMods,
    last_decay_macro: f64,
    lossless_audit: bool,
    dirac_counters: PrimitiveUsageCounters,
    jack_force_buf: Box<[f64]>,
    has_pending_jack: bool,
    dc_blocker: DcBlockerStereo,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    last_bridge_drive: (f64, f64),
}

impl PluckedKeyboardEngine {
    /// Constructs a plucked keyboard engine from declarative SI [`PluckedKeyboardConfig`].
    pub fn new(cfg: PluckedKeyboardConfig, sample_rate_hz: f64) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        let num_keys = cfg.key_specs.len();
        let valid_bridges =
            cfg.bridge_points.len() == num_keys || cfg.bridge_points.len() == 2 * num_keys;
        if num_keys == 0 || !valid_bridges {
            return Err("PluckedKeyboardConfig requires matching non-empty keys and bridge points");
        }
        let highest_midi = cfg
            .lowest_midi
            .checked_add((num_keys - 1) as u8)
            .ok_or("MIDI key range overflows u8")?;
        let fem_cfg = SoundboardFemConfig {
            panel: &cfg.panel,
            ribs_bridge: &cfg.ribs_bridge,
            radiation: &cfg.radiation,
            solver: &cfg.solver,
            rr_nx: cfg.fem_nx,
            rr_ny: cfg.fem_ny,
            bridge_points: &cfg.bridge_points,
            mobility_ref_key: cfg.mobility_ref_key.min(num_keys - 1),
        };
        let sb = SoundboardModel::solve_general(&fem_cfg, sample_rate_hz)?;
        let body = KeyboardSoundboardBody::from_soundboard_model(
            &sb,
            &cfg.bridge_points,
            &cfg.body_cfg,
            sample_rate_hz,
        )?;
        let (scales_vec, symp_harp) = build_plucked_keyboard_scale(
            &cfg.key_specs,
            &body.board_bank.freq_hz[..body.total_modes],
            &body.key_phi,
            &body.key_phi_h,
            cfg.symp_gains,
            sample_rate_hz,
        )?;
        let mut voices_vec = Vec::with_capacity(num_keys);
        for sc in &scales_vec {
            voices_vec.push(PluckedKeyVoice::new(sc, cfg.jack_fall_gain_n, sample_rate_hz)?);
        }
        let total_modes = body.total_modes;
        Ok(Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            lowest_midi: cfg.lowest_midi,
            highest_midi,
            panel: cfg.panel,
            ribs_bridge: cfg.ribs_bridge,
            radiation: cfg.radiation,
            solver: cfg.solver,
            fem_nx: cfg.fem_nx,
            fem_ny: cfg.fem_ny,
            mobility_ref_key: cfg.mobility_ref_key.min(num_keys - 1),
            bridge_points: cfg.bridge_points.into_boxed_slice(),
            body,
            symp_harp,
            symp_gains: cfg.symp_gains,
            scales: scales_vec.into_boxed_slice(),
            voices: voices_vec.into_boxed_slice(),
            octave_choir_enabled: cfg.octave_choir_enabled,
            base_pluck_beta_offset: cfg.base_pluck_beta_offset,
            damper_slew_tau_s: cfg.damper_slew_tau_s.max(1e-4),
            room_wet_active: cfg.body_cfg.fdn_wet_mix > 1e-12,
            pedal_hold: false,
            last_pedal_macro: 0.0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            macros: MacroParams::default(),
            macro_mods: KeyboardMacroMods::default(),
            last_decay_macro: 0.5,
            lossless_audit: false,
            dirac_counters: PrimitiveUsageCounters::default(),
            jack_force_buf: vec![0.0; total_modes].into_boxed_slice(),
            has_pending_jack: false,
            dc_blocker: DcBlockerStereo::default(),
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            last_bridge_drive: (0.0, 0.0),
        })
    }

    /// Returns a fast fresh clone with zeroed dynamic state without re-solving the FEM.
    pub fn clone_fresh(&self) -> Self {
        let mut copy = self.clone();
        copy.reset();
        copy.dirac_counters = PrimitiveUsageCounters::default();
        copy
    }

    /// Enables or disables the secondary octave choir (e.g. harpsichord `4'`).
    #[inline]
    pub fn set_octave_choir_enabled(&mut self, enabled: bool) {
        self.octave_choir_enabled = enabled;
    }

    /// Sets explicit close-mic `room_mix` (`0.0` = true dry decoupling with zero FDN leak).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.body.set_room_mix(room_mix);
    }

    /// Returns current close-mic `room_mix`.
    #[inline]
    pub fn room_mix(&self) -> f64 {
        self.body.room_mix()
    }

    /// Returns physical Euler-Bernoulli inharmonicity coefficient `B` for `midi_note`.
    pub fn inharmonicity_b(&self, midi_note: u8) -> f64 {
        let idx = (midi_note.clamp(self.lowest_midi, self.highest_midi) - self.lowest_midi) as usize;
        self.scales[idx].main.inharm_b
    }

    /// Returns the most recent net vertical and horizontal bridge forces `(fv, fh)` (`N`).
    #[inline]
    pub fn last_bridge_drive(&self) -> (f64, f64) {
        self.last_bridge_drive
    }

    /// Updates string scales, voices, jack-fall impulse, and close-mic room parameters in place
    /// reusing the already-solved soundboard FEM (zero FEM eigensolve or Rayleigh recomputation).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_physical_updates(
        &mut self,
        key_specs: &[PluckedKeySpec],
        base_pluck_beta_offset: f64,
        jack_fall_gain_n: f64,
        room_fdn_rt60_s: f64,
        room_fdn_wet_mix: f64,
        octave_choir_enabled: bool,
    ) -> Result<(), &'static str> {
        let sr = self.sample_rate_hz;
        let (scales_vec, symp_harp) = build_plucked_keyboard_scale(
            key_specs,
            &self.body.board_bank.freq_hz[..self.body.total_modes],
            &self.body.key_phi,
            &self.body.key_phi_h,
            self.symp_gains,
            sr,
        )?;
        let mut voices_vec = Vec::with_capacity(scales_vec.len());
        for sc in &scales_vec {
            voices_vec.push(PluckedKeyVoice::new(sc, jack_fall_gain_n, sr)?);
        }
        self.scales = scales_vec.into_boxed_slice();
        self.voices = voices_vec.into_boxed_slice();
        self.symp_harp = symp_harp;
        self.base_pluck_beta_offset = base_pluck_beta_offset;
        self.room_wet_active = room_fdn_wet_mix > 1e-12;
        self.octave_choir_enabled = octave_choir_enabled;
        self.body.set_room_params(room_fdn_rt60_s, room_fdn_wet_mix);
        if self.pitch_bend_semi.abs() > 1e-12 {
            let ratio = (self.pitch_bend_semi / 12.0).exp2();
            for v in self.voices.iter_mut() {
                v.set_pitch_ratio(ratio, sr);
            }
        }
        Ok(())
    }

    /// Runs a full soundboard FEM eigenresidual and M-orthonormality diagnostic solve.
    pub fn soundboard_diagnostics(&self) -> Result<SoundboardEigenDiagnostics, &'static str> {
        let fem_cfg = SoundboardFemConfig {
            panel: &self.panel,
            ribs_bridge: &self.ribs_bridge,
            radiation: &self.radiation,
            solver: &self.solver,
            rr_nx: self.fem_nx,
            rr_ny: self.fem_ny,
            bridge_points: &self.bridge_points,
            mobility_ref_key: self.mobility_ref_key,
        };
        let (_, diag) =
            SoundboardModel::solve_general_with_diagnostics(&fem_cfg, self.sample_rate_hz)?;
        Ok(diag)
    }

    /// Re-discretizes soundboard, sympathetic harp, and string voices for `sample_rate_hz`.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        self.body.prepare(sample_rate_hz)?;
        self.symp_harp.prepare(sample_rate_hz)?;
        for (sc, v) in self.scales.iter_mut().zip(self.voices.iter_mut()) {
            sc.rediscretize(sample_rate_hz);
            v.prepare(sample_rate_hz)?;
        }
        Ok(())
    }

    /// Clears dynamic state without allocating.
    pub fn reset(&mut self) {
        self.body.reset();
        self.symp_harp.bank.reset();
        for v in self.voices.iter_mut() {
            v.reset();
        }
        self.pedal_hold = false;
        self.last_pedal_macro = 0.0;
        self.jack_force_buf.fill(0.0);
        self.has_pending_jack = false;
        self.dc_blocker.reset();
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.last_bridge_drive = (0.0, 0.0);
    }

    /// Triggers a live real-time quill pluck on `note`.
    pub fn note_on(&mut self, note: u8, velocity: f64) {
        if !(self.lowest_midi..=self.highest_midi).contains(&note) {
            return;
        }
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let idx = (note - self.lowest_midi) as usize;
        self.voices[idx].note_on(
            &self.scales[idx],
            velocity,
            self.octave_choir_enabled,
            &self.macro_mods,
            self.sample_rate_hz,
        );
    }

    /// Releases `note`, engaging the passive jack-felt damper and delayed wooden jack-fall tap.
    pub fn note_off(&mut self, note: u8) {
        if (self.lowest_midi..=self.highest_midi).contains(&note) {
            self.voices[(note - self.lowest_midi) as usize].note_off(self.sample_rate_hz);
        }
    }

    /// Sets sustain/coupler damper hold state (`>= 0.5` holds dampers open).
    pub fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            self.pedal_hold = pedal >= 0.5;
        }
    }

    /// Applies continuous pitch bend in semitones (`[-12, 12]`).
    pub fn set_pitch_bend(&mut self, semitones: f64) {
        if !semitones.is_finite() {
            return;
        }
        let clamped = semitones.clamp(-12.0, 12.0);
        if (clamped - self.pitch_bend_semi).abs() <= 1e-12 {
            return;
        }
        self.pitch_bend_semi = clamped;
        let ratio = (clamped / 12.0).exp2();
        for v in self.voices.iter_mut() {
            v.set_pitch_ratio(ratio, self.sample_rate_hz);
        }
    }

    /// Sets continuous expression scaling (`[0.0, 1.0]`).
    pub fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    /// Applies validated normalized [`MacroParams`] strictly in place without allocating.
    /// Rejects non-finite or out-of-bounds updates atomically without mutating state.
    pub fn set_macros(&mut self, params: &MacroParams) {
        if !params.is_valid() {
            return;
        }
        let p = *params;
        self.macros = p;
        let d = |v: f64| v - 0.5;
        self.macro_mods = KeyboardMacroMods {
            felt_stiff_scale: (1.6 * d(p.exciter_hardness)).exp2(),
            felt_c2_scale: 1.0,
            hyst_scale: (1.2 * d(p.exciter_friction)).exp2(),
            action_wood_scale: (1.4 * d(p.exciter_position)).exp2(),
            sav_scale: (1.4 * d(p.body_nonlinearity) + 0.5 * d(p.resonator_inharmonicity)).exp2(),
            bridge_upper_scale: (1.2 * d(p.body_coupling)).exp2(),
            upper_rad_scale: (1.4 * d(p.resonator_brightness)).exp2(),
            stereo_width: 1.0 + 1.2 * d(p.resonator_detune_stereo),
            direct_dry_scale: 1.0,
            symp_scale: (1.2 * d(p.body_coupling)).exp2(),
        };
        let beta_off = self.base_pluck_beta_offset + 0.08 * d(p.exciter_position);
        for (v, sc) in self.voices.iter_mut().zip(self.scales.iter()) {
            v.update_pluck_position_in_place(sc, beta_off);
        }
        self.body.upper_rad_scale = self.macro_mods.upper_rad_scale;
        self.body.stereo_width = self.macro_mods.stereo_width;
        self.body.set_pitch_ratio((-0.35 * d(p.body_size)).exp2());
        let room_mix = if p.room_mix <= 1e-6 || !self.room_wet_active {
            0.0
        } else {
            (2.0 * p.room_mix).clamp(0.0, 2.0)
        };
        self.body.set_room_mix(room_mix);
        if (p.resonator_decay_time - self.last_decay_macro).abs() > 1e-12 {
            self.last_decay_macro = p.resonator_decay_time;
            let decay_scale = (-1.4 * d(p.resonator_decay_time)).exp2();
            self.body.apply_decay_scale(decay_scale, self.sample_rate_hz);
            for (v, sc) in self.voices.iter_mut().zip(self.scales.iter()) {
                v.apply_decay_scale(sc, decay_scale, self.sample_rate_hz);
            }
        }
        if (p.perf_damping_pedal - self.last_pedal_macro).abs() > 1e-12 {
            self.last_pedal_macro = p.perf_damping_pedal;
            self.pedal_hold = p.perf_damping_pedal >= 0.5;
        }
    }

    /// Steps one frame in full `f64` precision with genuine Gate-G3 energy telemetry.
    pub fn step_frame_f64(&mut self) -> [f64; 2] {
        let dt = self.dt;
        let lossless = self.lossless_audit;
        let damper_slew = 1.0 - (-dt / self.damper_slew_tau_s).exp();

        let ext_imp = if self.has_pending_jack && !lossless {
            Some((self.jack_force_buf.as_ref(), 1.0))
        } else {
            None
        };
        let (mut diss, mut work) = self.body.step_board(ext_imp, dt, lossless);
        if self.has_pending_jack {
            self.jack_force_buf.fill(0.0);
            self.has_pending_jack = false;
        }

        let board_all_active = self.body.all_modes_active();
        let (mut net_fv, mut net_fh) = (0.0_f64, 0.0_f64);
        for (idx, v) in self.voices.iter_mut().enumerate() {
            if !v.active {
                continue;
            }
            let sc = &self.scales[idx];
            let step = v.step(
                sc,
                &mut self.body.board_bank,
                board_all_active,
                self.pedal_hold,
                damper_slew,
                dt,
                lossless,
                &self.macro_mods,
                &mut self.dirac_counters,
            );
            net_fv += step.fv;
            net_fh += step.fh;
            diss += step.dissipated_j;
            work += step.external_work_j;
            if step.jack_fall_impulse_n.abs() > 1e-15 && !lossless {
                for (dst, &phi) in self.jack_force_buf.iter_mut().zip(sc.sb_coupling.iter()) {
                    *dst += step.jack_fall_impulse_n * phi;
                }
                self.has_pending_jack = true;
            }
        }

        let (scales, voices) = (&self.scales, &self.voices);
        diss += self.symp_harp.step_coupled(
            &mut self.body.board_bank,
            board_all_active,
            !lossless,
            |ki| &scales[ki].sb_coupling,
            |ki| if voices[ki].key_down { 1.0 } else { 0.0 },
            if self.pedal_hold { 0.85 } else { 0.0 },
            self.macro_mods.symp_scale,
            dt,
            &mut self.dirac_counters,
        );

        let (pa, diss_room) = self.body.step_room_and_radiate();
        diss += diss_room;
        self.last_dissipated_j = diss;
        self.last_external_work_j = work;
        self.last_bridge_drive = (net_fv, net_fh);
        self.dc_blocker.process(
            pa[0],
            pa[1],
            self.radiation.pa_to_fullscale * self.expression,
            self.radiation.dc_blocker_hz,
            dt,
        )
    }

    /// Renders a stereo block strictly without heap allocations.
    pub fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let frames = out_left.len().min(out_right.len());
        for f in 0..frames {
            let y = self.step_frame_f64();
            out_left[f] = y[0] as f32;
            out_right[f] = y[1] as f32;
        }
    }

    /// Enables or disables lossless Hamiltonian audit mode across all primitives.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.body.set_lossless_audit(enabled);
        self.symp_harp.bank.set_lossless_audit(enabled);
        for v in self.voices.iter_mut() {
            v.set_lossless_audit(enabled);
        }
    }

    /// Returns exact multi-domain discrete energy and power-balance telemetry.
    pub fn energy_ledger(&self) -> EnergyLedger {
        let (board_lin, room_wave) = self.body.energies();
        let mut linear_j = board_lin + self.symp_harp.bank.hamiltonian_energy_j();
        let mut nonlinear_j = 0.0_f64;
        for v in self.voices.iter() {
            let (vl, vnl) = v.energies();
            linear_j += vl;
            nonlinear_j += vnl;
        }
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j: room_wave,
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    /// Returns Gate-G9 primitive execution counters.
    pub fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.dirac_counters;
        total.merge(self.body.usage_counters());
        total.merge(self.symp_harp.bank.usage_counters());
        for v in self.voices.iter() {
            total.merge(v.usage_counters());
        }
        total
    }
}
