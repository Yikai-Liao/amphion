//! 88-key [`ConcertPiano`] multiphysics orchestrator implementing [`crate::instruments::Instrument`].
//!
//! Connects 88 unison key voices, the 560-mode Reissner-Mindlin core soundboard,
//! 352 sympathetic/duplex oscillators, 64-channel core FWHT FDN, and the 3,536-mode
//! upper orthotropic spruce + 64-channel FWHT FDN stage strictly through `crate::phs::*`.

mod controls;

use super::chassis::DcBlockerStereo;
use super::piano_spec::{
    CanonicalDiscreteSpec, FDN_CHANNELS, GpuVibroTablesF32, NUM_KEYS, PianoPhysicalSpec, SB_MODES,
    UPPER_GPU_MODES, calibration_param_bounds,
};
use super::soundboard_fem::{SoundboardEigenDiagnostics, SoundboardModel};
use super::string_scale::{KeyScale, SympatheticHarp, build_keyboard_scale};
use super::upper_body::UpperBodyStage;
use super::voice::{KeyVoice, PianoMacroMods};
use super::{load_yamaha_c5_canonical_spec, load_yamaha_c5_si_spec};
use crate::MacroParams;
use crate::instruments::{BodyGpuSpec, Instrument, ModalBodyTableExport, PhysicalParamBound};
use crate::phs::{
    EnergyLedger, FdnMixerKind, ModalBank, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use controls::build_uncalibrated_canonical;

/// Per-frame core bridge drive and core FDN stereo radiation exported for `amphion-gpu`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CoreBridgeDrive {
    /// Net vertical bridge force across active keys (`N`).
    pub fv: f64,
    /// Net horizontal bridge rocking force across active keys (`N`).
    pub fh: f64,
    /// Core 64-channel FWHT FDN left acoustic pressure (`Pa`).
    pub core_fdn_l: f64,
    /// Core 64-channel FWHT FDN right acoustic pressure (`Pa`).
    pub core_fdn_r: f64,
}

/// Unified 88-key Concert Grand Piano built strictly on `amphion-core::{math, phs}`.
#[derive(Clone, Debug)]
pub struct ConcertPiano {
    sample_rate_hz: f64,
    dt: f64,
    spec: PianoPhysicalSpec,
    base_si_spec: PianoPhysicalSpec,
    canonical: CanonicalDiscreteSpec,
    soundboard: SoundboardModel,
    core_board: ModalBank,
    base_core_sigma: Box<[f64]>,
    symp_harp: SympatheticHarp,
    core_fdn: UnitaryFdnBank,
    core_fdn_modes: [usize; FDN_CHANNELS],
    core_fdn_base_angles: [f64; FDN_CHANNELS],
    room_mix: f64,
    upper_body: UpperBodyStage,
    scales: Box<[KeyScale]>,
    voices: Box<[KeyVoice]>,
    pedal_raw: f64,
    last_pedal_macro: f64,
    pedal_gap_target_m: f64,
    symp_lift: f64,
    una_corda: f64,
    sostenuto: f64,
    pitch_bend_semi: f64,
    expression: f64,
    macros: MacroParams,
    macro_mods: PianoMacroMods,
    last_decay_macro: f64,
    lossless_audit: bool,
    dirac_counters: PrimitiveUsageCounters,
    param_specs: Box<[PhysicalParamBound]>,
    ext_core_force: Box<[f64]>,
    dc_blocker: DcBlockerStereo,
    last_net_fv: f64,
    last_net_fh: f64,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    pending_external_work_j: f64,
}

impl ConcertPiano {
    /// Constructs a calibrated Yamaha C5 concert grand piano at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        let canonical = load_yamaha_c5_canonical_spec()?;
        Self::from_canonical_spec(sample_rate_hz, canonical)
    }

    /// Constructs a concert grand from a [`CanonicalDiscreteSpec`] (re-discretized cleanly at `sr`).
    pub fn from_canonical_spec(
        sample_rate_hz: f64,
        canonical: CanonicalDiscreteSpec,
    ) -> Result<Self, &'static str> {
        validate_sr(sample_rate_hz)?;
        #[cfg(not(target_arch = "wasm32"))]
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(1);
        #[cfg(target_arch = "wasm32")]
        let n_threads = 1_usize;
        let spec = canonical.decode_physical_spec(Some(n_threads))?;
        let base_si_spec = load_yamaha_c5_si_spec().unwrap_or_else(|_| spec.clone());
        let sb = SoundboardModel::solve(&spec, sample_rate_hz)?;
        Self::assemble_with_board(sample_rate_hz, spec, base_si_spec, canonical, sb)
    }

    /// Constructs a concert grand directly from an uncalibrated SI [`PianoPhysicalSpec`].
    pub fn from_physical_spec(
        sample_rate_hz: f64,
        spec: PianoPhysicalSpec,
    ) -> Result<Self, &'static str> {
        validate_sr(sample_rate_hz)?;
        let sb = SoundboardModel::solve(&spec, sample_rate_hz)?;
        let canonical = build_uncalibrated_canonical(&spec, &sb)?;
        Self::assemble_with_board(sample_rate_hz, spec.clone(), spec, canonical, sb)
    }

    fn assemble_with_board(
        sr: f64,
        spec: PianoPhysicalSpec,
        base_si_spec: PianoPhysicalSpec,
        canonical: CanonicalDiscreteSpec,
        soundboard: SoundboardModel,
    ) -> Result<Self, &'static str> {
        let core_board = soundboard.build_core_modal_bank(sr)?;
        let base_core_sigma = core_board.sigma_s_inv[..SB_MODES]
            .to_vec()
            .into_boxed_slice();
        let (core_fdn, core_fdn_modes, core_fdn_base_angles) =
            soundboard.build_core_fdn_with_angles(&spec.radiation, sr)?;
        let (scales_vec, symp_harp) = build_keyboard_scale(&spec, &soundboard, sr)?;
        let mut voices_vec = Vec::with_capacity(NUM_KEYS);
        for (ki, sc) in scales_vec.iter().enumerate() {
            voices_vec.push(KeyVoice::new(ki, sc, &spec, sr)?);
        }
        let upper_body = UpperBodyStage::from_operators(&canonical.ops_f64, sr)?;
        let init_preload = spec.dampers.damper_preload_bass_m;
        Ok(Self {
            sample_rate_hz: sr,
            dt: 1.0 / sr,
            spec,
            base_si_spec,
            canonical,
            soundboard,
            core_board,
            base_core_sigma,
            symp_harp,
            core_fdn,
            core_fdn_modes,
            core_fdn_base_angles,
            room_mix: 1.0,
            upper_body,
            scales: scales_vec.into_boxed_slice(),
            voices: voices_vec.into_boxed_slice(),
            pedal_raw: 0.0,
            last_pedal_macro: 0.0,
            pedal_gap_target_m: -init_preload,
            symp_lift: 0.0,
            una_corda: 0.0,
            sostenuto: 0.0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            macros: MacroParams::default(),
            macro_mods: PianoMacroMods::default(),
            last_decay_macro: 0.5,
            lossless_audit: false,
            dirac_counters: PrimitiveUsageCounters::default(),
            param_specs: calibration_param_bounds(),
            ext_core_force: vec![0.0_f64; SB_MODES].into_boxed_slice(),
            dc_blocker: DcBlockerStereo::default(),
            last_net_fv: 0.0,
            last_net_fh: 0.0,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            pending_external_work_j: 0.0,
        })
    }

    /// Triggers a key using raw 7-bit MIDI velocity (`0..=127`).
    pub fn note_on_midi(&mut self, midi_note: u8, midi_vel: u8) {
        if midi_vel == 0 {
            self.note_off(midi_note);
        } else {
            self.note_on(midi_note, f64::from(midi_vel) / 127.0);
        }
    }

    /// Steps only the 88-key core + 560-mode soundboard + sympathetic harp + core FDN for `amphion-gpu`.
    pub fn step_core_frame_for_gpu(&mut self) -> CoreBridgeDrive {
        let fdn_lr = self.step_coupled_core_frame();
        CoreBridgeDrive {
            fv: self.last_net_fv,
            fh: self.last_net_fh,
            core_fdn_l: fdn_lr[0],
            core_fdn_r: fdn_lr[1],
        }
    }

    /// Steps one core frame and computes the 560-mode CPU SIMD core Rayleigh radiation,
    /// returning the 4-float port-only GPU drive `[fv, fh, core_l, core_r]` (`<= 3 KiB` PCIe
    /// per 128-frame block in `SharedGpuScheduler`, skipping CPU upper-body compute completely).
    pub fn step_core_frame_port_only_for_gpu(&mut self) -> [f32; 4] {
        let core_fdn_lr = self.step_coupled_core_frame();
        let (c_l, c_r) = self
            .upper_body
            .core_radiation(&self.core_board.q, &self.core_board.p);
        let mods = &self.macro_mods;
        [
            (self.last_net_fv * mods.bridge_upper_scale) as f32,
            (self.last_net_fh * mods.bridge_upper_scale) as f32,
            (c_l * mods.direct_dry_scale + core_fdn_lr[0]) as f32,
            (c_r * mods.direct_dry_scale + core_fdn_lr[1]) as f32,
        ]
    }

    /// Applies stereo width, expression gain, `pa_to_fullscale`, and DC blocking to one stereo
    /// acoustic-pressure frame returned from the port-only GPU upper-body + FDN engine.
    #[inline]
    pub fn finalize_gpu_frame(&mut self, gpu_l: f64, gpu_r: f64) -> [f32; 2] {
        let (pl, pr) = if (self.macro_mods.stereo_width - 1.0).abs() <= 1e-12 {
            (gpu_l, gpu_r)
        } else {
            let mid = 0.5 * (gpu_l + gpu_r);
            let side = 0.5 * (gpu_l - gpu_r) * self.macro_mods.stereo_width;
            (mid + side, mid - side)
        };
        let y = self.apply_dc_and_scale(pl, pr);
        [y[0] as f32, y[1] as f32]
    }

    /// Returns the live close-mic room-FDN scale synchronized with `body.room_mix`
    /// (`0.0` = true dry flush, `1.0` = calibrated studio presence at macro `0.5`,
    /// up to `2.0` at full concert-room perspective).
    #[inline]
    pub fn room_mix(&self) -> f64 {
        self.room_mix
    }

    /// Returns the live GPU upper-FDN `room_mix` target synchronized identically with
    /// [`Self::room_mix`] across the entire `body.room_mix` macro range `[0.0, 1.0]`
    /// (zero CPU-vs-GPU saturation divergence above macro `0.5`).
    #[inline]
    pub fn gpu_room_mix(&self) -> f32 {
        self.room_mix.clamp(0.0, 2.0) as f32
    }

    /// Returns live 560-mode core soundboard displacements and velocities `(q[..560], v[..560])`.
    pub fn core_board_states(&self) -> (&[f64], &[f64]) {
        (
            &self.core_board.q[..SB_MODES],
            &self.core_board.p[..SB_MODES],
        )
    }

    /// Returns the packed `f32` GPU vibroacoustic tables for `amphion-gpu`.
    pub fn gpu_vibro_tables(&self) -> &GpuVibroTablesF32 {
        &self.upper_body.gpu_tables
    }

    /// Returns the inharmonicity coefficient `B` for `midi_note` (`21..=108`).
    pub fn inharmonicity_b(&self, midi_note: u8) -> f64 {
        self.scales[(midi_note.clamp(21, 108) - 21) as usize].inharm_b
    }

    /// Borrows the active [`CanonicalDiscreteSpec`] (including `post_eq_bypass` and nuisance vector).
    pub fn canonical_spec(&self) -> &CanonicalDiscreteSpec {
        &self.canonical
    }

    /// Borrows the active [`PianoPhysicalSpec`].
    pub fn physical_spec(&self) -> &PianoPhysicalSpec {
        &self.spec
    }

    /// Synchronizes all active free-vibrating string SAV scalars from live modal displacements.
    pub fn sync_string_sav_from_state(&mut self) {
        for (v, sc) in self.voices.iter_mut().zip(self.scales.iter()) {
            v.sync_sav_from_state(sc, self.macro_mods.sav_scale);
        }
    }

    /// Seeds the 3,536-mode upper spruce bank for closed-box lossless/dissipative energy audits.
    pub fn seed_upper_body_energy_probe(&mut self) {
        self.upper_body.reset();
        for m in 0..256 {
            self.upper_body.upper_bank.p[m] = 0.20 / (1.0 + 0.05 * m as f64);
        }
    }

    /// Runs a full `560x560` soundboard FEM residual and M-orthonormality diagnostic solve.
    pub fn soundboard_diagnostics(&self) -> Result<SoundboardEigenDiagnostics, &'static str> {
        let (_, diag) = SoundboardModel::solve_with_diagnostics(&self.spec, self.sample_rate_hz)?;
        Ok(diag)
    }

    /// Steps one frame in full `f64` precision (88-key core + 3,536 upper spruce + dual 64-ch FWHT).
    pub fn step_frame_f64(&mut self) -> [f64; 2] {
        let core_fdn_lr = self.step_coupled_core_frame();
        let upper_diss = if self.lossless_audit {
            0.0
        } else {
            exact_modal_bank_dissipation_j(&self.upper_body.upper_bank, self.dt)
                + fdn_attenuation_dissipation_j(&self.upper_body.upper_fdn, self.room_mix > 1e-12)
        };
        let pa = self.upper_body.step_frame(
            &self.core_board.q,
            &self.core_board.p,
            self.last_net_fv,
            self.last_net_fh,
            core_fdn_lr,
            &self.macro_mods,
        );
        self.last_dissipated_j += upper_diss;
        self.apply_dc_and_scale(pa[0], pa[1])
    }

    fn step_coupled_core_frame(&mut self) -> [f64; 2] {
        let dt = self.dt;
        let lossless = self.lossless_audit;
        let damper_slew = 1.0 - (-dt / self.spec.dampers.damper_slew_tau_s).exp();
        let (mut net_fv, mut net_fh) = (0.0_f64, 0.0_f64);
        let mut step_diss_j = 0.0_f64;
        let mut step_ext_work_j = self.pending_external_work_j;
        self.pending_external_work_j = 0.0;
        let mut any_action = false;
        self.ext_core_force.fill(0.0);

        for (v, sc) in self.voices.iter_mut().zip(self.scales.iter()) {
            let preload_sc =
                sc.damper_preload_m / self.spec.dampers.damper_preload_bass_m.max(1e-6);
            let target_gap = if !sc.has_damper || v.key_down || v.sostenuto_held {
                self.spec.dampers.open_gap_m
            } else if self.pedal_gap_target_m < 0.0 {
                self.pedal_gap_target_m * preload_sc
            } else {
                self.pedal_gap_target_m
            };
            v.damper_gap_m += (target_gap - v.damper_gap_m) * damper_slew;
            if !lossless && v.action_age < sc.action_len {
                let fa = v.action_amp_n * sc.action_pulse[v.action_age];
                net_fv += 0.25 * fa;
                v.action_age += 1;
                any_action = true;
                for (dst, &c) in self.ext_core_force.iter_mut().zip(sc.sb_coupling.iter()) {
                    *dst += fa * c;
                }
            }
        }
        if !lossless {
            step_diss_j += exact_modal_bank_dissipation_j(&self.core_board, dt);
        }
        self.core_board.step_exact_simd(None);
        if any_action {
            for i in 0..SB_MODES {
                let fe = self.ext_core_force[i];
                let q0 = self.core_board.q[i];
                let p0 = self.core_board.p[i];
                let dq = self.core_board.zoh_q[i] * fe;
                let dp = self.core_board.zoh_v[i] * fe;
                self.core_board.q[i] = q0 + dq;
                self.core_board.p[i] = p0 + dp;
                let w_i = self.core_board.omega_prewarped[i];
                if w_i > 0.0 {
                    let m_i = 1.0 / self.core_board.inv_mass[i];
                    step_ext_work_j +=
                        0.5 * m_i * ((w_i * w_i) * (2.0 * q0 + dq) * dq + (2.0 * p0 + dp) * dp);
                }
            }
        }
        for (idx, v) in self.voices.iter_mut().enumerate() {
            if !v.active {
                continue;
            }
            let sc = &self.scales[idx];
            let (fv, fh) = if v.in_contact {
                v.step_contact(
                    sc,
                    &self.spec,
                    &mut self.core_board,
                    dt,
                    lossless,
                    &self.macro_mods,
                    &mut self.dirac_counters,
                )
            } else {
                v.step_free(
                    idx,
                    sc,
                    &self.spec,
                    &mut self.core_board,
                    dt,
                    lossless,
                    &self.macro_mods,
                    &mut self.dirac_counters,
                )
            };
            net_fv += fv;
            net_fh += fh;
        }
        if !lossless {
            step_diss_j += exact_modal_bank_dissipation_j(&self.symp_harp.bank, dt);
        }
        self.step_sympathetic_harp();
        let (fdn_l, fdn_r) = if self.room_mix <= 1e-12 {
            (0.0, 0.0)
        } else {
            let ((rl, rr), core_fdn_diss) = self
                .core_fdn
                .step_coupled_modal_bank(&mut self.core_board, &self.core_fdn_modes);
            if !lossless {
                step_diss_j += core_fdn_diss;
            }
            (rl * self.room_mix, rr * self.room_mix)
        };
        self.last_dissipated_j = step_diss_j;
        self.last_external_work_j = step_ext_work_j;
        self.last_net_fv = net_fv;
        self.last_net_fh = net_fh;
        [fdn_l, fdn_r]
    }
}

impl Instrument for ConcertPiano {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        validate_sr(sample_rate_hz)?;
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        self.core_board.prepare(sample_rate_hz)?;
        self.symp_harp.prepare(sample_rate_hz)?;
        self.core_fdn.prepare(sample_rate_hz)?;
        self.apply_core_fdn_port_angles();
        self.upper_body.prepare(sample_rate_hz)?;
        for (ki, (sc, v)) in self
            .scales
            .iter_mut()
            .zip(self.voices.iter_mut())
            .enumerate()
        {
            sc.rediscretize(ki, &self.spec, sample_rate_hz);
            v.prepare(sample_rate_hz)?;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.core_board.reset();
        self.symp_harp.bank.reset();
        self.core_fdn.reset();
        self.upper_body.reset();
        for (v, sc) in self.voices.iter_mut().zip(self.scales.iter()) {
            v.reset(sc, &self.spec);
        }
        self.pedal_raw = 0.0;
        self.last_pedal_macro = 0.0;
        self.pedal_gap_target_m = -self.spec.dampers.damper_preload_bass_m;
        self.symp_lift = 0.0;
        self.una_corda = 0.0;
        self.sostenuto = 0.0;
        self.dc_blocker.reset();
        self.last_net_fv = 0.0;
        self.last_net_fh = 0.0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.pending_external_work_j = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !(21..=108).contains(&note) {
            return;
        }
        if !velocity.is_finite() || velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        let idx = (note - 21) as usize;
        let (vl0, vnl0) = self.voices[idx].energies();
        self.voices[idx].note_on(
            idx,
            &self.scales[idx],
            &self.spec,
            velocity,
            self.una_corda,
            &self.macro_mods,
        );
        let (vl1, vnl1) = self.voices[idx].energies();
        self.pending_external_work_j += (vl1 + vnl1) - (vl0 + vnl0);
    }

    fn note_off(&mut self, note: u8) {
        if (21..=108).contains(&note) {
            self.voices[(note - 21) as usize].key_down = false;
        }
    }

    fn set_pedal(&mut self, pedal: f64) {
        self.apply_sustain_pedal(pedal);
    }

    fn set_sostenuto(&mut self, value: f64) {
        ConcertPiano::set_sostenuto(self, value);
    }

    fn set_una_corda(&mut self, value: f64) {
        ConcertPiano::set_una_corda(self, value);
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        self.apply_pitch_bend_control(semitones);
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        self.apply_macro_controls(params);
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let frames = out_left.len().min(out_right.len());
        let mut block_diss = 0.0_f64;
        let mut block_work = 0.0_f64;
        for f in 0..frames {
            let y = self.step_frame_f64();
            block_diss += self.last_dissipated_j;
            block_work += self.last_external_work_j;
            out_left[f] = y[0] as f32;
            out_right[f] = y[1] as f32;
        }
        self.last_dissipated_j = block_diss;
        self.last_external_work_j = block_work;
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.core_board.set_lossless_audit(enabled);
        self.symp_harp.bank.set_lossless_audit(enabled);
        self.core_fdn.set_lossless_audit(enabled);
        self.upper_body.set_lossless_audit(enabled);
        for v in self.voices.iter_mut() {
            v.set_lossless_audit(enabled);
        }
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let (upper_lin, upper_wave) = self.upper_body.energies();
        let mut linear_j = self.core_board.hamiltonian_energy_j()
            + self.symp_harp.bank.hamiltonian_energy_j()
            + upper_lin;
        let mut nonlinear_j = 0.0_f64;
        for v in self.voices.iter() {
            let (vl, vnl) = v.energies();
            linear_j += vl;
            nonlinear_j += vnl;
        }
        let wave_j = self.core_fdn.hamiltonian_energy_j() + upper_wave;
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j,
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut total = self.dirac_counters;
        total.merge(self.core_board.usage_counters());
        total.merge(self.symp_harp.bank.usage_counters());
        total.merge(self.core_fdn.usage_counters());
        total.merge(self.upper_body.usage_counters());
        for v in self.voices.iter() {
            total.merge(v.usage_counters());
        }
        total
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        Some(BodyGpuSpec {
            core_modes: SB_MODES as u32,
            upper_modes: UPPER_GPU_MODES as u32,
            mixer_kind: FdnMixerKind::Fwht64,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        })
    }

    fn export_gpu_modal_tables(&self) -> Option<ModalBodyTableExport> {
        ModalBodyTableExport::from_piano_vibro_operators(
            &self.canonical.ops_f64,
            self.sample_rate_hz,
            1.0,
            false,
        )
        .ok()
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &self.param_specs
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.copy_physical_params(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.apply_calibration_vector(theta)
    }
}

fn validate_sr(sr: f64) -> Result<(), &'static str> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    Ok(())
}

/// Analytical passive modal damping loss `sum_k E_k * (1 - exp(-2 * sigma_k * dt))`.
fn exact_modal_bank_dissipation_j(bank: &ModalBank, dt: f64) -> f64 {
    let mut sum = 0.0_f64;
    if bank.discretization == crate::phs::ModalDiscretization::ExactZoh {
        for k in 0..bank.padded_len {
            let w = bank.omega_prewarped[k];
            if w > 0.0 {
                let m = 1.0 / bank.inv_mass[k];
                let e_k = 0.5 * m * ((w * bank.q[k]).powi(2) + bank.p[k] * bank.p[k]);
                sum += e_k * (-(-2.0 * bank.sigma_s_inv[k].max(0.0) * dt).exp_m1());
            }
        }
    } else {
        for k in 0..bank.padded_len {
            if bank.omega_prewarped[k] > 0.0 {
                let e_k = 0.5 * (bank.q[k] * bank.q[k] + bank.p[k] * bank.p[k]);
                sum += e_k * (-(-2.0 * bank.sigma_s_inv[k].max(0.0) * dt).exp_m1());
            }
        }
    }
    sum
}

/// Analytical per-step FDN feedback attenuation loss `sum_c 0.5 * (1 - gain[c]^2) * y_c^2`.
fn fdn_attenuation_dissipation_j(fdn: &UnitaryFdnBank, active: bool) -> f64 {
    if !active {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for ch in 0..fdn.channels {
        let len = fdn.lens[ch];
        if len == 0 {
            continue;
        }
        let idx = fdn.offsets[ch] + (fdn.ptrs[ch] % len);
        let y = fdn.buf[idx];
        let g = fdn.gain[ch];
        sum += 0.5 * (1.0 - g * g).max(0.0) * y * y;
    }
    sum
}
