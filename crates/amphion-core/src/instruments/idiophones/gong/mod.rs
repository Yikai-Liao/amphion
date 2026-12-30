//! 28" orchestral tam-tam (`BronzeGong`) built strictly on `amphion-core::phs`.
//!
//! # Information Hiding & Contract
//! - **Hides**: Complete-square Factored Airy-stress shallow-shell FvK modal
//!   evolution (`N_m = 256, N_phi = 64`), heavy plush fleece Hunt-Crossley mallet
//!   contact, 2x oversampled simultaneous 2-port Schur stepping, concert-hall
//!   unitary `Fwht16` FDN coupling, and exact CubeCL `AiryFvkGpuEngine` export.
//! - **Contract**: Implements [`Instrument`] with zero audio-thread allocations,
//!   `< 1e-11` lossless Hamiltonian conservation, `<= 1e-11` per-step dissipative
//!   monotonicity, and bounded passive SI calibration.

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
use crate::phs::{
    EnergyLedger, FdnMixerKind, MalletContactSav, ModalAccess, ModalBank, ModalNonlinearity,
    PassiveSubsystem, PrimitiveUsageCounters, SchurPortWorkspace, UnitaryFdnBank,
};
use shell_modes::{build_gong_hall_fdn, build_shell_design};
use step::step_gong_substep;

const GONG_OVERSAMPLE: usize = 2;
const GONG_RSAV_STRIDE_FRAMES: u64 = 4;

/// 28" orchestral bronze tam-tam on complete-square Factored Airy-FvK shallow shell.
#[derive(Clone, Debug)]
pub struct BronzeGong {
    sample_rate_hz: f64,
    dt_substep: f64,
    params: BronzeGongParams,
    design: ShellModalDesign,
    bank: ModalBank,
    mallet_access: ModalAccess,
    mallet: MalletContactSav,
    fdn: UnitaryFdnBank,
    fdn_coupled_modes: [usize; GONG_FDN_CHANNELS],
    ws: SchurPortWorkspace,
    macros: MacroParams,
    pitch_bend_semi: f64,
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
        let design = build_shell_design(&params, 0.34, 1.0, 1.0, 1.0, 0.72);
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
        let (fdn, fdn_coupled_modes) = build_gong_hall_fdn(params.fdn_coupling_rad, sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            dt_substep: 1.0 / substep_sr,
            params,
            design,
            bank,
            mallet_access,
            mallet,
            fdn,
            fdn_coupled_modes,
            ws: SchurPortWorkspace::new(2),
            macros,
            pitch_bend_semi: 0.0,
            pedal: 0.0,
            expression: 1.0,
            lossless_audit: false,
            frame_counter: 0,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            pending_ext_work_j: 0.0,
            output_gain: 1.0,
        })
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

    /// Returns active mode count below Nyquist culling cutoff.
    #[inline]
    pub fn active_modes(&self) -> usize {
        self.bank.active_modes
    }

    fn rebuild_in_place(&mut self) {
        let strike_pos = 0.20 + 0.44 * self.macros.exciter_position;
        let nonlin_scale = 0.15 + 1.70 * self.macros.body_nonlinearity;
        let bright_scale = 0.55 + 0.90 * self.macros.resonator_brightness;
        let decay_scale = (0.45 + 1.10 * self.macros.resonator_decay_time)
            * (1.0 + 0.25 * self.pedal);
        let stereo_width = 0.25 + 0.94 * self.macros.resonator_detune_stereo;
        let hardness = 0.40 + 1.20 * self.macros.exciter_hardness;
        let size_pitch = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.45);
        let bend_pitch = 2.0_f64.powf(self.pitch_bend_semi / 12.0);

        let mut eff_params = self.params;
        eff_params.fundamental_hz *= size_pitch * bend_pitch;
        eff_params.beater_cutoff_hz *= 0.65 + 0.70 * self.macros.exciter_hardness;
        eff_params.mallet_stiffness_k *= hardness * hardness;

        self.design = build_shell_design(
            &eff_params,
            strike_pos,
            nonlin_scale,
            bright_scale,
            decay_scale,
            stereo_width,
        );
        self.sync_bank_tables_in_place(&eff_params);
    }

    fn sync_bank_tables_in_place(&mut self, eff_params: &BronzeGongParams) {
        let n = GONG_MODES.min(self.bank.padded_len);
        for k in 0..n {
            self.bank.freq_hz[k] = self.design.freq_hz[k];
            self.bank.sigma_s_inv[k] = self.design.sigma_s_inv[k];
            self.mallet_access.phi[k] = self.design.phi_mallet[k];
        }
        self.mallet_access.eff_inv_mass = self
            .mallet_access
            .phi
            .iter()
            .map(|&v| v * v)
            .sum();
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
        self.mallet.mass_kg = eff_params.mallet_mass_kg;
        self.mallet.stiffness_k = eff_params.mallet_stiffness_k;
        self.mallet.exponent_p = eff_params.mallet_exponent_p;
        self.mallet.damping_eta = eff_params.mallet_damping_eta;

        let fdn_scale = 0.25 + 1.50 * self.macros.body_coupling;
        let scaled_angle =
            (eff_params.fdn_coupling_rad * fdn_scale * (48_000.0 / self.sample_rate_hz).sqrt())
                .clamp(0.0, 0.25);
        for ch in 0..GONG_FDN_CHANNELS {
            self.fdn.set_port_angle(ch, scaled_angle);
        }
        let substep_sr = self.sample_rate_hz * (GONG_OVERSAMPLE as f64);
        let _ = self.bank.prepare(substep_sr);
        self.bank.sync_sav_from_state();
    }

    fn apply_control_mods_no_alloc(&mut self) {
        let size_pitch = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.45);
        let bend_pitch = 2.0_f64.powf(self.pitch_bend_semi / 12.0);
        let e_bank_before = self.bank.hamiltonian_energy_j();
        self.bank.set_pitch_ratio(size_pitch * bend_pitch);
        self.bank.sync_sav_from_state();
        self.pending_ext_work_j += self.bank.hamiltonian_energy_j() - e_bank_before;

        let decay_scale = (0.45 + 1.10 * self.macros.resonator_decay_time)
            * (1.0 + 0.25 * self.pedal);
        let inv_decay = 1.0 / decay_scale.clamp(0.25, 4.0);
        let bright = 0.55 + 0.90 * self.macros.resonator_brightness;
        let width = (0.25 + 0.94 * self.macros.resonator_detune_stereo).clamp(0.0, 1.0);
        let exp = (self.params.rad_rolloff_exp / bright.clamp(0.4, 2.5)).clamp(-0.4, 2.2);
        for k in 0..GONG_MODES.min(self.bank.padded_len) {
            self.bank.sigma_s_inv[k] = (self.design.sigma_s_inv[k] * inv_decay).clamp(0.12, 220.0);
            let f = self.design.freq_hz[k];
            let kr = (std::f64::consts::TAU * f / crate::phs::C_AIR) * 0.355;
            let kr_p = kr.powf(2.10);
            let rad_eff = kr_p / (1.0 + kr_p * kr_p).sqrt();
            let rel = (f / 250.0).max(0.28);
            let tilt = rel.powf(-exp);
            let air_roll = 1.0 / (1.0 + (f / 13_000.0).powi(4));
            let gain = 0.45 * rad_eff * tilt * air_roll;
            let ang = (k as f64 + 0.5) * 2.399_963_229_728_653;
            let pan = 0.5 + 0.44 * width * ang.cos();
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            self.design.rad_l[k] = gain * (0.35 + 0.65 * pan) * sign;
            self.design.rad_r[k] = gain * (0.35 + 0.65 * (1.0 - pan)) * sign;
        }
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
        let room_active = self.macros.room_mix > 1e-6;
        let room_scale = if room_active {
            (2.0 * self.macros.room_mix).min(1.0)
        } else {
            0.0
        };
        let fdn_scale = 0.25 + 1.50 * self.macros.body_coupling;
        let scaled_angle = (self.params.fdn_coupling_rad
            * fdn_scale
            * room_scale
            * (48_000.0 / self.sample_rate_hz).sqrt())
        .clamp(0.0, 0.25);
        for ch in 0..GONG_FDN_CHANNELS {
            self.fdn.set_port_angle(ch, scaled_angle);
        }
        let substep_sr = self.sample_rate_hz * (GONG_OVERSAMPLE as f64);
        let _ = self.bank.prepare(substep_sr);
    }

    fn step_frame_f64(&mut self) -> (f64, f64, f64) {
        let mut diss = 0.0_f64;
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

        let room_active = self.macros.room_mix > 1e-6;
        let ((fdn_l, fdn_r), fdn_diss) = if room_active {
            self.fdn
                .step_coupled_modal_with_dissipation(&mut self.bank.p, &self.fdn_coupled_modes)
        } else {
            ((0.0, 0.0), 0.0)
        };
        if !self.lossless_audit {
            diss += fdn_diss;
        }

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

        let (mut out_l, mut out_r) = (0.0_f64, 0.0_f64);
        let n = GONG_MODES.min(self.bank.padded_len);
        for k in 0..n {
            let v = self.bank.p[k];
            out_l += v * self.design.rad_l[k];
            out_r += v * self.design.rad_r[k];
        }
        let wet = if !room_active {
            0.0
        } else if self.macros.room_mix <= 0.5 {
            0.98 * self.macros.room_mix
        } else {
            0.22 + 0.54 * self.macros.room_mix
        };
        let dry = 1.0 - 0.18 * self.macros.room_mix;
        let g = self.output_gain;
        (g * (dry * out_l + wet * fdn_l), g * (dry * out_r + wet * fdn_r), diss)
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
        self.fdn.prepare(sample_rate_hz)?;
        let room_scale = if self.macros.room_mix > 1e-6 {
            (2.0 * self.macros.room_mix).min(1.0)
        } else {
            0.0
        };
        let fdn_scale = 0.25 + 1.50 * self.macros.body_coupling;
        let scaled_angle = (self.params.fdn_coupling_rad
            * fdn_scale
            * room_scale
            * (48_000.0 / sample_rate_hz).sqrt())
        .clamp(0.0, 0.25);
        for ch in 0..GONG_FDN_CHANNELS {
            self.fdn.set_port_angle(ch, scaled_angle);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.bank.reset();
        self.mallet.reset();
        self.fdn.reset();
        self.frame_counter = 0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.pending_ext_work_j = 0.0;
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
        // Subtle musical pitch shift only if note differs far from canonical GM tam-tam (36).
        if note != 36 && note != 60 {
            let semi = (f64::from(note) - 36.0).clamp(-12.0, 24.0) * 0.25;
            let size_pitch = 2.0_f64.powf((0.5 - self.macros.body_size) * 0.45);
            let bend_pitch = 2.0_f64.powf((self.pitch_bend_semi + semi) / 12.0);
            let e_bank_before = self.bank.hamiltonian_energy_j();
            self.bank.set_pitch_ratio(size_pitch * bend_pitch);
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
        self.mallet
            .strike_surface(w_now - 0.0015, v_strike, w_now);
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
            let was_active = self.macros.room_mix > 1e-6;
            let now_active = next.room_mix > 1e-6;
            self.macros = next;
            if was_active != now_active {
                self.fdn.reset();
            }
            self.apply_control_mods_no_alloc();
        }
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let frames = out_left.len().min(out_right.len());
        let mut block_diss = 0.0_f64;
        for i in 0..frames {
            let (l, r, d) = self.step_frame_f64();
            out_left[i] = l as f32;
            out_right[i] = r as f32;
            block_diss += d;
        }
        self.last_dissipated_j = block_diss;
        self.last_external_work_j = self.pending_ext_work_j;
        self.pending_ext_work_j = 0.0;
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.bank.set_lossless_audit(enabled);
        self.mallet.lossless_audit = enabled;
        self.fdn.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let bank_total = self.bank.hamiltonian_energy_j();
        let bank_sav = self.bank.sav_energy_j();
        let mallet_kin = 0.5 * self.mallet.mass_kg * self.mallet.vel_m_s * self.mallet.vel_m_s;
        let mallet_sav = 0.5 * self.mallet.r_sav * self.mallet.r_sav;
        EnergyLedger {
            linear_j: (bank_total - bank_sav).max(0.0) + mallet_kin,
            nonlinear_j: bank_sav + mallet_sav,
            wave_j: self.fdn.hamiltonian_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut c = self.bank.usage_counters();
        c.merge(self.fdn.usage_counters());
        c.merge(self.ws.usage_counters());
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
        self.rebuild_in_place();
        Ok(())
    }
}

fn validate_sr(sr: f64) -> Result<(), &'static str> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err("sample rate must be finite and positive");
    }
    Ok(())
}
