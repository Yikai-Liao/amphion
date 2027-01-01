//! 28" orchestral tam-tam (`BronzeGong`) built strictly on `amphion-core::{phs, room}`.
//!
//! # Information Hiding & Contract
//! - **Hides**: Complete-square Factored Airy-stress shallow-shell FvK modal
//!   evolution (`N_m = 256, N_phi = 64`), heavy plush fleece Hunt-Crossley mallet
//!   contact, 2x oversampled simultaneous 2-port Schur stepping, 3D retarded
//!   Rayleigh–Sommerfeld `StereoORTF` radiation, strictly feed-forward concert-hall
//!   [`FeedForwardRoom`], and exact CubeCL `AiryFvkGpuEngine` export.
//! - **Contract**: Implements [`Instrument`] with zero audio-thread allocations,
//!   `< 1e-11` lossless Hamiltonian conservation, exact two-sided dissipative
//!   energy balance (`< 1e-11`), bit-exact dry passthrough at `room_mix == 0.0`,
//!   and bounded passive SI calibration.

/// Passive SI parameters and calibration bounds for [`BronzeGong`].
pub mod params;
/// Axisymmetric shallow-shell modal design, CSR coupling, and GPU table export.
pub mod shell_modes;
mod step;

pub use params::{BronzeGongParams, GONG_PARAM_COUNT, GONG_PARAM_SPECS};
pub use shell_modes::{
    GONG_AIRY_MODES, GONG_FDN_CHANNELS, GONG_MALLET_SHIFT_C0, GONG_MODES, GONG_SHELL_SHIFT_C0,
    GONG_STRUCK_MODES, GongAiryGpuExport, ShellModalDesign,
};

use super::load_gong_calibrated_preset;
use crate::MacroParams;
use crate::instruments::{BodyGpuSpec, Instrument, InstrumentId, PhysicalParamBound, apply_preset};
use crate::phs::radiation::ModalRayleighArray;
use crate::phs::{
    EnergyLedger, FdnMixerKind, MalletContactSav, ModalAccess, ModalBank, ModalNonlinearity,
    PassiveSubsystem, PrimitiveUsageCounters, SchurPortWorkspace,
};
use crate::room::{FeedForwardRoom, RoomSpec};
use shell_modes::{build_gong_rayleigh, build_mallet_weights_into, build_shell_design};
use step::step_gong_substep;

const GONG_OVERSAMPLE: usize = 2;
const GONG_RSAV_STRIDE_FRAMES: u64 = 4;
const MAX_SR_HZ: f64 = 192_000.0;
const BASE_STRIKE_POS: f64 = 0.34;

/// 28" orchestral bronze tam-tam on complete-square Factored Airy-FvK shallow shell.
#[derive(Clone, Debug)]
pub struct BronzeGong {
    sample_rate_hz: f64,
    dt_substep: f64,
    params: BronzeGongParams,
    /// Strictly un-modulated physical shell design built solely from `self.params` + `BASE_STRIKE_POS`.
    design: ShellModalDesign,
    bank: ModalBank,
    mallet_access: ModalAccess,
    mallet: MalletContactSav,
    /// 3D retarded Rayleigh–Sommerfeld `StereoORTF` radiation array over 64 circular patches.
    rayleigh: ModalRayleighArray,
    rayleigh_base_rad: Box<[f64]>,
    rad_q_scratch: Box<[f64]>,
    rad_p_scratch: Box<[f64]>,
    rad_ratio_live: Box<[f64]>,
    stereo_width_scale: f64,
    /// Strictly feed-forward orchestral concert hall (zero feedback into `self.bank`).
    hall: FeedForwardRoom,
    fdn_steps: u64,
    pending_room_diss_j: f64,
    ws: SchurPortWorkspace,
    macros: MacroParams,
    pitch_bend_semi: f64,
    note_pitch_ratio: f64,
    pedal: f64,
    expression: f64,
    lossless_audit: bool,
    frame_counter: u64,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    pending_ext_work_j: f64,
    output_gain: f64,
}

impl BronzeGong {
    /// Constructs a calibrated 28" orchestral [`BronzeGong`] at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        let mut gong = Self::from_params(sample_rate_hz, BronzeGongParams::default())?;
        let preset = load_gong_calibrated_preset()?;
        apply_preset(InstrumentId::BronzeGong, &mut gong, &preset)
            .map_err(|_| "failed to apply embedded BronzeGong preset")?;
        Ok(gong)
    }

    /// Constructs a [`BronzeGong`] directly from explicit passive SI [`BronzeGongParams`].
    pub fn from_params(
        sample_rate_hz: f64,
        params: BronzeGongParams,
    ) -> Result<Self, &'static str> {
        validate_sr(sample_rate_hz)?;
        let macros = MacroParams::default();
        let design = build_shell_design(&params, BASE_STRIKE_POS, 1.0, 1.0, 1.0, 0.72)?;
        let substep_sr = sample_rate_hz * (GONG_OVERSAMPLE as f64);
        let bank = design.build_modal_bank(substep_sr)?;
        let mallet_access = design.build_mallet_access(&bank);
        let mut mallet = MalletContactSav::new(
            params.mallet_mass_kg,
            params.mallet_stiffness_k,
            params.mallet_exponent_p,
            params.mallet_damping_eta,
        );
        mallet.shift_c0 = GONG_MALLET_SHIFT_C0;
        mallet.reset();
        let (rayleigh, base_rad) = build_gong_rayleigh(
            &design,
            &bank,
            sample_rate_hz,
            sample_rate_hz.max(MAX_SR_HZ),
        )?;
        let hall = FeedForwardRoom::new(
            build_gong_room_spec(),
            sample_rate_hz,
            sample_rate_hz.max(MAX_SR_HZ),
        )?;
        let mut gong = Self {
            sample_rate_hz,
            dt_substep: 1.0 / substep_sr,
            params,
            design,
            bank,
            mallet_access,
            mallet,
            rayleigh,
            rayleigh_base_rad: base_rad.into_boxed_slice(),
            rad_q_scratch: vec![0.0_f64; GONG_MODES].into_boxed_slice(),
            rad_p_scratch: vec![0.0_f64; GONG_MODES].into_boxed_slice(),
            rad_ratio_live: vec![1.0_f64; GONG_MODES].into_boxed_slice(),
            stereo_width_scale: 1.0,
            hall,
            fdn_steps: 0,
            pending_room_diss_j: 0.0,
            ws: SchurPortWorkspace::new(2),
            macros,
            pitch_bend_semi: 0.0,
            note_pitch_ratio: 1.0,
            pedal: 0.0,
            expression: 1.0,
            lossless_audit: false,
            frame_counter: 0,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            pending_ext_work_j: 0.0,
            output_gain: 1.0,
        };
        gong.apply_control_mods_no_alloc();
        Ok(gong)
    }

    /// Returns current passive SI parameters.
    #[inline]
    pub fn params(&self) -> BronzeGongParams {
        self.params
    }

    /// Exports exact CubeCL GPU tables matching this gong's shallow-shell modal & CSR model.
    pub fn airy_gpu_tables(&self, frames: u32, oversample: u32) -> GongAiryGpuExport {
        self.design
            .to_gpu_export(&self.params, self.sample_rate_hz, frames, oversample)
    }

    /// Evaluates the compiled Airy-FvK potential and its exact modal gradient at a probe state.
    /// This cold-path oracle shares the same SAV CSR consumer as the audio-thread stepper.
    pub fn airy_sav_energy_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>), &'static str> {
        if q.len() > self.bank.padded_len {
            return Err("probe state exceeds modal bank length");
        }
        let mut probe = self.bank.clone();
        probe.q.fill(0.0);
        probe.q[..q.len()].copy_from_slice(q);
        probe.sync_sav_from_state();
        let inv_omega = probe.inv_omega_prewarped[..q.len()].to_vec();
        let (potential, gradient, r_sav) = probe
            .eval_sav_gradient()
            .ok_or("gong has no Airy-FvK nonlinearity")?;
        let mut out = vec![0.0_f64; q.len()];
        for (index, (dst, &value)) in out.iter_mut().zip(&gradient[..q.len()]).enumerate() {
            *dst = value * r_sav * inv_omega[index];
        }
        Ok((potential, out))
    }
    /// Returns active mode count below Nyquist culling cutoff.
    #[inline]
    pub fn active_modes(&self) -> usize {
        self.bank.active_modes
    }

    /// Rebuilds strictly un-modulated `self.design` from pure `self.params` and syncs base
    /// bank/mallet/Rayleigh tables. Macro modulations are applied solely inside
    /// `apply_control_mods_no_alloc()` called at the end of `apply_physical_params()`.
    fn rebuild_in_place(&mut self) -> Result<(), &'static str> {
        self.design = build_shell_design(&self.params, BASE_STRIKE_POS, 1.0, 1.0, 1.0, 0.72)?;
        let n = GONG_MODES.min(self.bank.padded_len);
        for k in 0..n {
            self.bank.freq_hz[k] = self.design.freq_hz[k];
            self.bank.sigma_s_inv[k] = self.design.sigma_s_inv[k];
            self.mallet_access.phi[k] = self.design.phi_mallet[k];
        }
        self.mallet_access.eff_inv_mass = self.mallet_access.phi.iter().map(|&v| v * v).sum();
        if let Some(ModalNonlinearity::FactoredAiryShell {
            mu_p,
            gamma_val,
            curv_val,
            ..
        }) = self.bank.nonlinear.as_mut()
        {
            if mu_p.len() == self.design.mu_p.len() {
                mu_p.copy_from_slice(&self.design.mu_p);
            }
            if gamma_val.len() == self.design.gamma_val.len() {
                gamma_val.copy_from_slice(&self.design.gamma_val);
            }
            if curv_val.len() == self.design.curv_val.len() {
                curv_val.copy_from_slice(&self.design.curv_val);
            }
        }
        self.mallet.mass_kg = self.params.mallet_mass_kg;
        self.mallet.stiffness_k = self.params.mallet_stiffness_k;
        self.mallet.exponent_p = self.params.mallet_exponent_p;
        self.mallet.damping_eta = self.params.mallet_damping_eta;
        self.note_pitch_ratio = 1.0;

        let (rayleigh, base_rad) = build_gong_rayleigh(
            &self.design,
            &self.bank,
            self.sample_rate_hz,
            self.sample_rate_hz.max(MAX_SR_HZ),
        )?;
        self.rayleigh = rayleigh;
        self.rayleigh_base_rad.copy_from_slice(&base_rad);

        let substep_sr = self.sample_rate_hz * (GONG_OVERSAMPLE as f64);
        self.bank.prepare(substep_sr)?;
        self.bank.sync_sav_from_state();
        Ok(())
    }

    fn apply_control_mods_no_alloc(&mut self) {
        let size_pitch = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.45);
        let bend_pitch = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        let e_bank_before = self.bank.hamiltonian_energy_j();
        self.bank
            .set_pitch_ratio(size_pitch * bend_pitch * self.note_pitch_ratio);
        self.bank.sync_sav_from_state();
        self.pending_ext_work_j += self.bank.hamiltonian_energy_j() - e_bank_before;

        // Update mallet strike footprint for `exciter_position` and `exciter_hardness` with zero alloc.
        let strike_pos = 0.12 + 0.44 * self.macros.exciter_position;
        let beater_cutoff_hz =
            self.params.beater_cutoff_hz * (0.65 + 0.70 * self.macros.exciter_hardness);
        build_mallet_weights_into(
            &self.params,
            &self.design.freq_hz,
            &self.design.m_azimuth,
            strike_pos,
            beater_cutoff_hz,
            &mut self.mallet_access.phi,
        );
        self.mallet_access.eff_inv_mass = self.mallet_access.phi.iter().map(|&v| v * v).sum();

        let decay_scale =
            (0.45 + 1.10 * self.macros.resonator_decay_time) * (1.0 + 0.25 * self.pedal);
        let inv_decay = 1.0 / decay_scale.clamp(0.25, 4.0);
        let bright = 0.55 + 0.90 * self.macros.resonator_brightness;
        let base_exp = self.params.rad_rolloff_exp.clamp(-0.4, 2.2);
        let live_exp = (self.params.rad_rolloff_exp / bright.clamp(0.4, 2.5)).clamp(-0.4, 2.2);
        for k in 0..GONG_MODES.min(self.bank.padded_len) {
            self.bank.sigma_s_inv[k] = (self.design.sigma_s_inv[k] * inv_decay).clamp(0.12, 220.0);
            let f = self.design.freq_hz[k];
            let rel = (f / 250.0).max(0.28);
            self.rad_ratio_live[k] = rel.powf(base_exp - live_exp).clamp(0.05, 20.0);
        }
        // Linear M/S width factor (`1.0` at default macro `0.5` preserves pure ORTF stereo).
        self.stereo_width_scale =
            (0.35 + 1.30 * self.macros.resonator_detune_stereo).clamp(0.0, 2.0);

        let hardness = 0.40 + 1.20 * self.macros.exciter_hardness;
        self.mallet.stiffness_k = self.params.mallet_stiffness_k * hardness * hardness;
        self.mallet.damping_eta =
            self.params.mallet_damping_eta * (0.60 + 0.80 * self.macros.exciter_friction);

        let nonlin_scale = 0.15 + 1.70 * self.macros.body_nonlinearity;
        if let Some(ModalNonlinearity::FactoredAiryShell {
            gamma_val,
            curv_val,
            ..
        }) = self.bank.nonlinear.as_mut()
        {
            for (dst, &src) in gamma_val.iter_mut().zip(&self.design.gamma_val) {
                *dst = src * nonlin_scale;
            }
            for (dst, &src) in curv_val.iter_mut().zip(&self.design.curv_val) {
                *dst = src * nonlin_scale;
            }
        }
        if self.macros.room_mix <= 1e-6 {
            let e_room = self.hall.fdn_energy_j();
            if e_room > 0.0 {
                self.pending_room_diss_j += e_room;
                self.hall.reset();
            }
        }
        let substep_sr = self.sample_rate_hz * (GONG_OVERSAMPLE as f64);
        let _ = self.bank.prepare(substep_sr);
    }

    #[inline]
    fn effective_room_mix(&self) -> f64 {
        if self.lossless_audit || self.macros.room_mix <= 1e-6 {
            0.0
        } else {
            let max_rad = GONG_PARAM_SPECS
                .iter()
                .find(|s| s.name == "hall.fdn_coupling_rad")
                .map(|s| s.max)
                .unwrap_or(0.022);
            let scale = (self.params.fdn_coupling_rad / max_rad.max(1e-6))
                .clamp(0.0, 1.0)
                .sqrt();
            (self.macros.room_mix * scale).clamp(0.0, 1.0)
        }
    }

    fn step_frame_f64(&mut self) -> (f64, f64, f64, f64) {
        let mut diss = 0.0_f64;
        let mut ext_work = 0.0_f64;
        let do_rsav = (self.frame_counter + 1) % GONG_RSAV_STRIDE_FRAMES == 0;
        for sub in 0..GONG_OVERSAMPLE {
            let rsav_now = do_rsav && (sub + 1 == GONG_OVERSAMPLE);
            diss += step_gong_substep(
                &mut self.bank,
                &mut self.mallet,
                &self.mallet_access,
                &mut self.ws,
                self.dt_substep,
                self.lossless_audit,
                rsav_now,
            );
        }
        self.frame_counter += 1;

        // Passive subnormal flush every 32 frames eliminates x86-64 denormal CPU stalls.
        if !self.lossless_audit && self.frame_counter % 32 == 0 {
            for k in 0..GONG_MODES.min(self.bank.padded_len) {
                if self.bank.q[k].abs() < 1.0e-22 {
                    self.bank.q[k] = 0.0;
                }
                if self.bank.p[k].abs() < 1.0e-22 {
                    self.bank.p[k] = 0.0;
                }
            }
        }

        // Dry 3D retarded Rayleigh–Sommerfeld ORTF stereo pressure radiation.
        let use_ratio = (self.macros.resonator_brightness - 0.5).abs() > 1e-12;
        let (mut pl, mut pr) = if use_ratio {
            for k in 0..GONG_MODES {
                let r = self.rad_ratio_live[k];
                self.rad_q_scratch[k] = self.bank.q[k] * r;
                self.rad_p_scratch[k] = self.bank.p[k] * r;
            }
            self.rayleigh
                .step_stereo(&self.rad_q_scratch, &self.rad_p_scratch, &[])
        } else {
            self.rayleigh
                .step_stereo(&self.bank.q[..GONG_MODES], &self.bank.p[..GONG_MODES], &[])
        };
        if (self.stereo_width_scale - 1.0).abs() > 1e-12 {
            let mid = 0.5 * (pl + pr);
            let side = 0.5 * (pl - pr) * self.stereo_width_scale;
            pl = mid + side;
            pr = mid - side;
        }
        let g = self.output_gain;
        let dry_l = g * pl;
        let dry_r = g * pr;

        let mix = self.effective_room_mix();
        let flushed = self.pending_room_diss_j;
        self.pending_room_diss_j = 0.0;
        let (out_l, out_r) = if self.lossless_audit || mix <= 1e-6 {
            let e_room = self.hall.fdn_energy_j();
            if e_room > 0.0 {
                self.hall.reset();
                diss += e_room;
            }
            diss += flushed;
            (dry_l, dry_r)
        } else {
            let out = self.hall.process_stereo(dry_l, dry_r, mix);
            self.fdn_steps += 1;
            let led = self.hall.last_step_energy();
            diss += flushed + led.dissipated_j;
            ext_work += led.external_work_j;
            out
        };
        (out_l, out_r, diss, ext_work)
    }
}

impl Instrument for BronzeGong {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        validate_sr(sample_rate_hz)?;
        self.sample_rate_hz = sample_rate_hz;
        let substep_sr = sample_rate_hz * (GONG_OVERSAMPLE as f64);
        self.dt_substep = 1.0 / substep_sr;
        self.bank.prepare(substep_sr)?;
        self.rayleigh.prepare(sample_rate_hz)?;
        self.hall.prepare(sample_rate_hz)?;
        self.pending_room_diss_j = 0.0;
        Ok(())
    }

    fn reset(&mut self) {
        self.bank.reset();
        self.mallet.reset();
        self.rayleigh.reset();
        self.hall.reset();
        self.note_pitch_ratio = 1.0;
        self.frame_counter = 0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.pending_ext_work_j = 0.0;
        self.pending_room_diss_j = 0.0;
        self.apply_control_mods_no_alloc();
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        if !velocity.is_finite() || velocity <= 0.0 {
            return;
        }
        let vel = velocity.clamp(0.0, 1.0);
        let dyn_norm = (vel * self.expression).clamp(0.0, 1.0);
        if dyn_norm <= 0.0 {
            return;
        }
        // Unconditionally set note_pitch_ratio (cleanly resetting to 1.0 on GM tam-tam MIDI 36/60
        // instead of sticking on prior notes' pitch shifts).
        let semi = if note == 36 || note == 60 {
            0.0
        } else {
            (f64::from(note) - 36.0).clamp(-12.0, 24.0) * 0.25
        };
        let next_note_ratio = 2.0_f64.powf(semi / 12.0);
        if (next_note_ratio - self.note_pitch_ratio).abs() > 1e-12 {
            self.note_pitch_ratio = next_note_ratio;
            let size_pitch = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.45);
            let bend_pitch = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
            let e_bank_before = self.bank.hamiltonian_energy_j();
            self.bank
                .set_pitch_ratio(size_pitch * bend_pitch * self.note_pitch_ratio);
            self.bank.sync_sav_from_state();
            self.pending_ext_work_j += self.bank.hamiltonian_energy_j() - e_bank_before;
        }
        // Physical SI Weber-Fechner dB-linear strike velocity mapping shaped by `velocity_curve`.
        const V_MIN_M_S: f64 = 0.16;
        const V_MAX_M_S: f64 = 3.61;
        let dyn_shaped = dyn_norm.powf(self.params.velocity_curve);
        let v_strike = V_MIN_M_S * (V_MAX_M_S / V_MIN_M_S).powf(dyn_shaped);
        // Start mallet 1.5 mm clear of shell surface so approach + contact + rebound are physical.
        let e_m_before = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s
            + 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        let w_now = self.bank.current_port_displacement(&self.mallet_access);
        self.mallet.strike_surface(w_now - 0.0015, v_strike, w_now);
        let e_m_after = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s
            + 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        self.pending_ext_work_j += e_m_after - e_m_before;
    }

    fn note_off(&mut self, _note: u8) {}

    fn set_pedal(&mut self, pedal: f64) {
        if pedal.is_finite() {
            let next = pedal.clamp(0.0, 1.0);
            if (next - self.pedal).abs() > 1e-9 {
                self.pedal = next;
                self.apply_control_mods_no_alloc();
            }
        }
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        if semitones.is_finite() {
            let next = semitones.clamp(-24.0, 24.0);
            if (next - self.pitch_bend_semi).abs() > 1e-9 {
                self.pitch_bend_semi = next;
                self.apply_control_mods_no_alloc();
            }
        }
    }

    fn set_expression(&mut self, value: f64) {
        if value.is_finite() {
            self.expression = value.clamp(0.0, 1.0);
        }
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if !params.is_valid() {
            return;
        }
        let next = *params;
        if next != self.macros {
            self.macros = next;
            self.apply_control_mods_no_alloc();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let frames = out_left.len().min(out_right.len());
        let mut block_diss = 0.0_f64;
        let mut block_work = self.pending_ext_work_j;
        self.pending_ext_work_j = 0.0;
        for i in 0..frames {
            let (l, r, d, w) = self.step_frame_f64();
            out_left[i] = l as f32;
            out_right[i] = r as f32;
            block_diss += d;
            block_work += w;
        }
        self.last_dissipated_j = if self.lossless_audit { 0.0 } else { block_diss };
        self.last_external_work_j = if self.lossless_audit { 0.0 } else { block_work };
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.bank.set_lossless_audit(enabled);
        self.mallet.lossless_audit = enabled;
        if enabled {
            self.hall.reset();
            self.pending_room_diss_j = 0.0;
        }
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let bank_total = self.bank.hamiltonian_energy_j();
        let bank_sav = self.bank.sav_energy_j();
        let mallet_kin = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s;
        let mallet_sav = 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        EnergyLedger {
            linear_j: (bank_total - bank_sav).max(0.0) + mallet_kin,
            nonlinear_j: bank_sav + mallet_sav,
            wave_j: self.hall.fdn_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut c = self.bank.usage_counters();
        c.merge(self.ws.usage_counters());
        c.fdn_steps += self.fdn_steps;
        c.exciter_steps += self.mallet.steps_executed;
        c
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        Some(BodyGpuSpec {
            core_modes: 0,
            upper_modes: GONG_MODES as u32,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: true,
            airy_modes: GONG_AIRY_MODES as u32,
        })
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &GONG_PARAM_SPECS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.params.write_to_slice(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.params = BronzeGongParams::from_slice(theta)?;
        self.rebuild_in_place()?;
        self.apply_control_mods_no_alloc();
        Ok(())
    }
}

fn build_gong_room_spec() -> RoomSpec {
    let mut spec = RoomSpec::concert_hall();
    spec.rt60_low_s = 2.20;
    spec.rt60_high_s = 1.15;
    spec.crossover_hz = 2_400.0;
    spec
}

fn validate_sr(sr: f64) -> Result<(), &'static str> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    Ok(())
}
