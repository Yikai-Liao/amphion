//! Shared keyboard radiating soundboard body, close-mic [`SubspaceFdnCoupler`] stage
//! with true dry `room_mix == 0.0`, and ConcertPiano live-SR [`UpperBodyStage`].
//!
//! # Information Hiding & Invariants
//! - **Hides**:
//!   - [`KeyboardSoundboardBody`]: conservative coupled FEM + high-frequency orthotropic spruce
//!     soundboard [`ModalBank`] + orthogonal [`SubspaceFdnCoupler`] room stage returning exact
//!     Gate-G3 physical dissipation (never back-solved) for `CpuSimdNative` keyboard instruments.
//!   - [`UpperBodyStage`]: calibrated 3,536-mode ConcertPiano upper spruce + 64-ch FWHT
//!     [`UnitaryFdnBank`] stage preserving bit-exact `233b249` parity at 48 kHz / default `room_mix`
//!     while supporting live-SR GPU table export, `sqrt(48_000/sr)` port-angle scaling, and
//!     true dry `room_mix == 0.0`.
//! - **Contract**: All real-time stepping, macro/room updates, and `prepare(sr)` paths are
//!   strictly allocation-free.

use super::piano_spec::{
    DT_HOST, FDN_CHANNELS, GpuVibroTablesF32, SB_MODES, SR_HOST, UPPER_GPU_MODES, VibroOperatorsF64,
};
use super::soundboard_fem::{BridgeKeyPoint, SoundboardModel};
use super::voice::KeyboardMacroMods;
use crate::math::{pad_to_simd, simd};
use crate::phs::cavity_fdn::apply_unitary_mixer;
use crate::phs::{
    FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem,
    PrimitiveUsageCounters, SubspaceFdnCoupler, UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::{PI, TAU};

const MAX_UPPER_FDN_SR: f64 = 192_000.0;

/// Configuration for a conservative coupled FEM + upper spruce [`KeyboardSoundboardBody`].
#[derive(Clone, Debug)]
pub struct CoupledSoundboardBodyConfig {
    /// Number of high-frequency orthotropic spruce continuum modes appended above FEM modes.
    pub upper_continuum_modes: usize,
    /// Upper continuum maximum frequency (`Hz`, e.g. `17_500.0`).
    pub upper_f_max_hz: f64,
    /// Upper spruce base loss factor at continuum start.
    pub upper_loss_eta_lo: f64,
    /// Upper spruce high-frequency loss factor at `upper_f_max_hz`.
    pub upper_loss_eta_hi: f64,
    /// Upper spruce Mindlin radiation roll-off reference frequency (`Hz`).
    pub mindlin_ref_freq_hz: f64,
    /// Upper spruce Mindlin radiation roll-off slope exponent.
    pub mindlin_soft_exp: f64,
    /// Upper spruce bridge admittance scale relative to high-FEM asymptotic RMS.
    pub upper_admittance_scale: f64,
    /// Upper spruce radiation gain scale relative to FEM `mean_rad_vel_rms`.
    pub upper_rad_scale: f64,
    /// Global modal soundboard damping multiplier (`1.0` = nominal FEM/spruce loss).
    pub board_damping_scale: f64,
    /// Close-mic studio FDN prime delay lengths at 48 kHz (`16` entries for `Fwht16`).
    pub fdn_delays_48k: [usize; 16],
    /// Close-mic studio FDN low-frequency RT60 (`s`).
    pub fdn_rt60_s: f64,
    /// Close-mic studio FDN passive 1-pole HF absorption cutoff (`Hz`).
    pub fdn_lp_cutoff_hz: f64,
    /// Close-mic studio FDN Givens wave-port angle at 48 kHz (`rad`).
    pub fdn_port_angle_rad: f64,
    /// Close-mic studio FDN wet radiation scale relative to `mean_rad_vel_rms`.
    pub fdn_wet_mix: f64,
}

/// Conservative coupled keyboard soundboard (`FEM + upper spruce`) and close-mic
/// [`SubspaceFdnCoupler`] room stage with true dry `room_mix == 0.0`.
#[derive(Clone, Debug)]
pub struct KeyboardSoundboardBody {
    /// Combined FEM + upper orthotropic spruce passive soundboard [`ModalBank`] (`PrewarpedCayley`).
    pub board_bank: ModalBank,
    /// Unscaled baseline modal damping rates (`[total_modes]`).
    pub base_sigma: Box<[f64]>,
    /// Left velocity Rayleigh radiation weights (`[padded_len]`).
    pub rad_lv: Box<[f64]>,
    /// Left displacement Rayleigh radiation weights (`[padded_len]`, raw `Pa / m`).
    pub rad_ld_raw: Box<[f64]>,
    /// Left displacement radiation divided by `omega_prewarped` (`[padded_len]`).
    pub rad_ld_q: Box<[f64]>,
    /// Right velocity Rayleigh radiation weights (`[padded_len]`).
    pub rad_rv: Box<[f64]>,
    /// Right displacement Rayleigh radiation weights (`[padded_len]`, raw `Pa / m`).
    pub rad_rd_raw: Box<[f64]>,
    /// Right displacement radiation divided by `omega_prewarped` (`[padded_len]`).
    pub rad_rd_q: Box<[f64]>,
    /// Orthogonal modal-subspace close-mic studio 16-ch FWHT FDN with true dry decoupling.
    pub room: SubspaceFdnCoupler,
    /// Extended per-key vertical bridge mode shapes `[num_bridge_pts][total_modes]`.
    pub key_phi: Vec<Box<[f64]>>,
    /// Extended per-key horizontal rocking bridge mode shapes `[num_bridge_pts][total_modes]`.
    pub key_phi_h: Vec<Box<[f64]>>,
    /// Number of solved Reissner-Mindlin FEM core modes (`0..n_fem_modes`).
    pub n_fem_modes: usize,
    /// Total logical soundboard modes (`n_fem_modes + n_upper_modes`).
    pub total_modes: usize,
    /// Mean FEM velocity radiation RMS used to scale close-mic FDN wet output in place.
    mean_rad_vel_rms: f64,
    /// Live stereo width multiplier (`1.0` nominal).
    pub stereo_width: f64,
    /// Live upper spruce radiation brightness multiplier (`1.0` nominal).
    pub upper_rad_scale: f64,
    diss_weights: Box<[f64]>,
    board_all_active: bool,
    sample_rate_hz: f64,
    simd_level: Level,
}

impl KeyboardSoundboardBody {
    /// Assembles a conservative coupled soundboard + close-mic studio room from a solved
    /// [`SoundboardModel`] and per-key [`BridgeKeyPoint`] layout.
    pub fn from_soundboard_model(
        sb: &SoundboardModel,
        bridge_points: &[BridgeKeyPoint],
        cfg: &CoupledSoundboardBodyConfig,
        sr: f64,
    ) -> Result<Self, &'static str> {
        let n_fem = sb.n_modes;
        let n_up = cfg.upper_continuum_modes;
        let total = n_fem + n_up;
        let padded = pad_to_simd(total);
        let num_keys = bridge_points.len();
        if n_fem == 0 || num_keys == 0 {
            return Err("KeyboardSoundboardBody requires non-empty FEM modes and bridge points");
        }

        let mut freqs = Vec::with_capacity(total);
        let mut sigmas = Vec::with_capacity(total);
        let (mut rad_lv, mut rad_ld_raw, mut rad_rv, mut rad_rd_raw) = (
            vec![0.0_f64; padded],
            vec![0.0_f64; padded],
            vec![0.0_f64; padded],
            vec![0.0_f64; padded],
        );

        let damp_sc = cfg.board_damping_scale.max(0.2);
        for i in 0..n_fem {
            let f = sb.freqs_hz[i];
            freqs.push(f);
            sigmas.push((0.5 * sb.loss_eta[i] * TAU * f * damp_sc).max(1.2));
            rad_lv[i] = sb.base_rad_lv[i];
            rad_ld_raw[i] = sb.base_rad_ld[i];
            rad_rv[i] = sb.base_rad_rv[i];
            rad_rd_raw[i] = sb.base_rad_rd[i];
        }

        let f_fem_hi = sb.freqs_hz[n_fem - 1].max(600.0);
        let f_lo_up = (0.62 * f_fem_hi).clamp(900.0, 3_600.0);
        let f_hi_up = cfg.upper_f_max_hz.clamp(f_lo_up + 500.0, 18_500.0);

        // Estimate asymptotic high-FEM spatial RMS amplitude (removing bridge roll-off) so the
        // upper orthotropic spruce continuum matches the FEM's driving-point mobility seamlessly.
        let top_start = (3 * n_fem) / 4;
        let mut fem_phi_sq_sum = 0.0_f64;
        let mut fem_phi_cnt = 0_usize;
        for (ki, pt) in bridge_points.iter().enumerate() {
            let f_bar = pt.cutoff_hz.max(400.0);
            for i in top_start..n_fem {
                let tf_v = 1.0 / (1.0 + (sb.freqs_hz[i] / f_bar).powi(2)).powf(0.55);
                let raw_p = sb.key_phi[ki][i] / tf_v.max(1e-3);
                fem_phi_sq_sum += raw_p * raw_p;
                fem_phi_cnt += 1;
            }
        }
        let asymp_phi_rms =
            (fem_phi_sq_sum / fem_phi_cnt.max(1) as f64).sqrt().clamp(0.05, 4.0)
                * cfg.upper_admittance_scale;

        let mut upper_freqs = Vec::with_capacity(n_up);
        for u_idx in 0..n_up {
            let frac = u_idx as f64 / n_up.saturating_sub(1).max(1) as f64;
            let jit = (((u_idx as f64 * 1.618_033_988_75).fract()) - 0.5) * 0.012;
            let f = f_lo_up * (f_hi_up / f_lo_up).powf((frac + jit).clamp(0.0, 1.0));
            upper_freqs.push(f);
            freqs.push(f);
            let eta = cfg.upper_loss_eta_lo + (cfg.upper_loss_eta_hi - cfg.upper_loss_eta_lo) * frac;
            sigmas.push((0.5 * eta * TAU * f * damp_sc).max(4.0));

            let m_idx = n_fem + u_idx;
            let mindlin_eff = 1.0
                / (1.0 + (f / cfg.mindlin_ref_freq_hz.max(800.0)).powf(cfg.mindlin_soft_exp));
            let ang = (u_idx as f64 + 0.5) * 2.399_963_229_728_653;
            let base_r = sb.mean_rad_vel_rms * cfg.upper_rad_scale * mindlin_eff;
            rad_lv[m_idx] = base_r * (0.62 + 0.38 * ang.cos());
            rad_rv[m_idx] = base_r * (0.62 + 0.38 * ang.sin());
        }

        let base_sigma = sigmas.clone().into_boxed_slice();
        let board_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0; total],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sr,
        )?;

        let mut key_phi = Vec::with_capacity(num_keys);
        let mut key_phi_h = Vec::with_capacity(num_keys);
        for (ki, pt) in bridge_points.iter().enumerate() {
            let mut pv = vec![0.0_f64; total].into_boxed_slice();
            let mut ph = vec![0.0_f64; total].into_boxed_slice();
            pv[..n_fem].copy_from_slice(&sb.key_phi[ki]);
            ph[..n_fem].copy_from_slice(&sb.key_phi_h[ki]);
            let f_bar = pt.cutoff_hz.max(400.0);
            let u = pt.u.clamp(0.04, 0.96);
            let v = pt.v.clamp(0.05, 0.95);
            for (u_idx, &fm) in upper_freqs.iter().enumerate() {
                let m_idx = n_fem + u_idx;
                let kx = (9.0 + 0.14 * u_idx as f64) * PI;
                let ky = (7.0 + 0.11 * ((u_idx * 7) % 89) as f64) * PI;
                let spatial_v = 2.0 * (kx * u + 0.37 * u_idx as f64).sin() * (ky * v).sin();
                let spatial_h = 2.0 * (kx * u + 1.13 * u_idx as f64).cos() * (ky * v + 0.7).sin();
                let tf_v = 1.0 / (1.0 + (fm / f_bar).powi(2)).powf(0.55);
                let tf_h = 1.0 / (1.0 + (fm / (0.85 * f_bar)).powi(2)).powf(0.65);
                let norm_scale = asymp_phi_rms / (n_up.max(1) as f64 / 64.0).sqrt().max(1.0);
                pv[m_idx] = norm_scale * spatial_v * tf_v;
                ph[m_idx] = (norm_scale * 0.35 * pt.horiz_admittance_ratio * spatial_h * tf_h)
                    .clamp(-2.0, 2.0);
            }
            key_phi.push(pv);
            key_phi_h.push(ph);
        }

        let mut delays_s = [0.0_f64; 16];
        let mut rt60s = [0.0_f64; 16];
        let mut fdn_rad_l = [0.0_f64; 16];
        let mut fdn_rad_r = [0.0_f64; 16];
        for c in 0..16 {
            delays_s[c] = cfg.fdn_delays_48k[c] as f64 / SR_HOST;
            rt60s[c] = cfg.fdn_rt60_s.max(0.08);
            let ang = (c as f64 + 0.5) * 2.399_963_229_728_653;
            let norm = 1.0 / 4.0; // 1 / sqrt(16)
            fdn_rad_l[c] = norm * ang.cos();
            fdn_rad_r[c] = norm * ang.sin();
        }
        apply_unitary_mixer(FdnMixerKind::Fwht16, &mut fdn_rad_l);
        apply_unitary_mixer(FdnMixerKind::Fwht16, &mut fdn_rad_r);
        let mut fdn = UnitaryFdnBank::new(
            FdnMixerKind::Fwht16,
            &delays_s,
            &rt60s,
            cfg.fdn_lp_cutoff_hz,
            sr,
            sr.max(MAX_UPPER_FDN_SR),
        )?;
        for c in 0..16 {
            fdn.rad_l[c] = fdn_rad_l[c];
            fdn.rad_r[c] = fdn_rad_r[c];
        }
        let wet_rad_scale = (sb.mean_rad_vel_rms * cfg.fdn_wet_mix).max(0.0);
        // Couple the 16-ch FWHT studio room over the core body modes (<= 64 modes, 4 orthonormal
        // modes per FWHT channel) for fast L1-resident stepping with full chamber diffusion.
        let n_sub = n_fem.min(64).max(16.min(n_fem));
        let mut room = SubspaceFdnCoupler::partitioned_zero_mean(
            fdn,
            0..n_sub,
            n_sub,
            cfg.fdn_port_angle_rad,
            wet_rad_scale,
            sr,
        )?;
        room.set_room_mix(if cfg.fdn_wet_mix <= 1e-12 { 0.0 } else { 1.0 });

        let mut body = Self {
            board_bank,
            base_sigma,
            rad_lv: rad_lv.into_boxed_slice(),
            rad_ld_raw: rad_ld_raw.into_boxed_slice(),
            rad_ld_q: vec![0.0_f64; padded].into_boxed_slice(),
            rad_rv: rad_rv.into_boxed_slice(),
            rad_rd_raw: rad_rd_raw.into_boxed_slice(),
            rad_rd_q: vec![0.0_f64; padded].into_boxed_slice(),
            room,
            key_phi,
            key_phi_h,
            n_fem_modes: n_fem,
            total_modes: total,
            mean_rad_vel_rms: sb.mean_rad_vel_rms,
            stereo_width: 1.0,
            upper_rad_scale: 1.0,
            diss_weights: vec![0.0_f64; padded].into_boxed_slice(),
            board_all_active: true,
            sample_rate_hz: sr,
            simd_level: Level::new(),
        };
        body.refresh_disp_rad_weights();
        body.refresh_diss_weights();
        Ok(body)
    }

    /// Returns `true` iff every logical soundboard mode (`0..total_modes`) is active (not Nyquist-culled).
    #[inline]
    pub fn all_modes_active(&self) -> bool {
        self.board_all_active
    }

    /// Re-discretizes soundboard & studio FDN for `sr` with zero heap allocations.
    pub fn prepare(&mut self, sr: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sr;
        self.board_bank.prepare(sr)?;
        self.room.prepare(sr)?;
        self.refresh_disp_rad_weights();
        self.refresh_diss_weights();
        Ok(())
    }

    /// Resets dynamic soundboard and room FDN states without allocating.
    pub fn reset(&mut self) {
        self.board_bank.reset();
        self.room.reset();
    }

    /// Enables or disables lossless Hamiltonian audit mode across soundboard and room FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.board_bank.set_lossless_audit(enabled);
        self.room.set_lossless_audit(enabled);
    }

    /// Sets live close-mic `room_mix` (`0.0` = true dry decoupling with zero Givens exchange).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.room.set_room_mix(room_mix);
    }

    /// Returns current `room_mix`.
    #[inline]
    pub fn room_mix(&self) -> f64 {
        self.room.room_mix()
    }

    /// Scales soundboard pitch (body size macro) and updates displacement radiation weights.
    pub fn set_pitch_ratio(&mut self, body_ratio: f64) {
        self.board_bank.set_pitch_ratio(body_ratio);
        self.refresh_disp_rad_weights();
        self.refresh_diss_weights();
    }

    /// Scales soundboard modal decay rates in place without allocating.
    pub fn apply_decay_scale(&mut self, decay_scale: f64, sr: f64) {
        for (k, &s0) in self.base_sigma.iter().enumerate() {
            self.board_bank.sigma_s_inv[k] = (s0 * decay_scale).max(0.4);
        }
        let _ = self.board_bank.prepare(sr);
        self.refresh_diss_weights();
    }

    /// Advances soundboard modes by one frame, optionally injecting a passive mechanical impulse
    /// `(phi, force_n)` (e.g., wooden jack-fall tap on key release) with exact midpoint work.
    ///
    /// Returns `(dissipated_j, external_work_j)`.
    pub fn step_board(
        &mut self,
        ext_impulse: Option<(&[f64], f64)>,
        dt: f64,
        lossless: bool,
    ) -> (f64, f64) {
        if let Some((phi, force)) = ext_impulse
            && !lossless
            && force.abs() > 1e-15
        {
            self.board_bank.predict_midpoint_simd(dt);
            self.board_bank.scatter_slice_midpoint_simd(phi, force, dt);
            let n = phi.len().min(self.board_bank.padded_len);
            let v_mid = simd::dot_f64(self.simd_level, &phi[..n], &self.board_bank.p_mid[..n]);
            self.board_bank.reflect_state_simd();
            let diss = self.board_bank.midpoint_dissipation_j(dt);
            let work = dt * force * v_mid;
            return (diss, work);
        }
        // Exact analytical unforced Cayley exponential contraction dissipation via adaptive SIMD.
        let diss = if !lossless {
            let n = self.total_modes;
            super::voice::choir::weighted_energy_f64(
                self.simd_level,
                &self.diss_weights[..n],
                &self.board_bank.q[..n],
                &self.board_bank.p[..n],
            )
        } else {
            0.0
        };
        self.board_bank.step_exact_simd(None);
        (diss, 0.0)
    }

    /// Advances the orthogonal close-mic [`SubspaceFdnCoupler`] and computes stereo Rayleigh pressure.
    ///
    /// Returns `([pa_l, pa_r], fdn_dissipated_j)`.
    pub fn step_room_and_radiate(&mut self) -> ([f64; 2], f64) {
        let ((wet_l, wet_r), diss_room) = self.room.step_modal_bank(&mut self.board_bank);
        let n_fem = self.n_fem_modes;
        let n_pad = self.board_bank.padded_len;
        let c_l = simd::dot_f64(
            self.simd_level,
            &self.board_bank.p[..n_fem],
            &self.rad_lv[..n_fem],
        ) + simd::dot_f64(
            self.simd_level,
            &self.board_bank.q[..n_fem],
            &self.rad_ld_q[..n_fem],
        );
        let c_r = simd::dot_f64(
            self.simd_level,
            &self.board_bank.p[..n_fem],
            &self.rad_rv[..n_fem],
        ) + simd::dot_f64(
            self.simd_level,
            &self.board_bank.q[..n_fem],
            &self.rad_rd_q[..n_fem],
        );
        let u_l = if n_fem < n_pad {
            simd::dot_f64(
                self.simd_level,
                &self.board_bank.p[n_fem..n_pad],
                &self.rad_lv[n_fem..n_pad],
            ) * self.upper_rad_scale
        } else {
            0.0
        };
        let u_r = if n_fem < n_pad {
            simd::dot_f64(
                self.simd_level,
                &self.board_bank.p[n_fem..n_pad],
                &self.rad_rv[n_fem..n_pad],
            ) * self.upper_rad_scale
        } else {
            0.0
        };
        let pl = c_l + u_l + wet_l;
        let pr = c_r + u_r + wet_r;
        let stereo = if (self.stereo_width - 1.0).abs() <= 1e-12 {
            [pl, pr]
        } else {
            let mid = 0.5 * (pl + pr);
            let side = 0.5 * (pl - pr) * self.stereo_width;
            [mid + side, mid - side]
        };
        (stereo, diss_room)
    }

    /// Updates close-mic room RT60 and wet radiation scale in place without re-solving FEM.
    pub fn set_room_params(&mut self, rt60_s: f64, wet_mix: f64) {
        self.room.set_rt60_seconds(rt60_s.max(0.08));
        self.room
            .set_wet_rad_scale((self.mean_rad_vel_rms * wet_mix).max(0.0));
        if wet_mix <= 1e-12 {
            self.room.set_room_mix(0.0);
        }
    }

    /// Returns exact `(linear_board_j, wave_fdn_j)` stored Hamiltonian energies.
    #[inline]
    pub fn energies(&self) -> (f64, f64) {
        (
            self.board_bank.hamiltonian_energy_j(),
            self.room.hamiltonian_energy_j(),
        )
    }

    /// Returns Gate-G9 primitive execution counters.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.board_bank.usage_counters();
        c.merge(self.room.usage_counters());
        c
    }

    fn refresh_disp_rad_weights(&mut self) {
        for k in 0..self.board_bank.padded_len {
            let w = self.board_bank.omega_prewarped[k];
            if w > 0.0 {
                self.rad_ld_q[k] = self.rad_ld_raw[k] / w;
                self.rad_rd_q[k] = self.rad_rd_raw[k] / w;
            } else {
                self.rad_ld_q[k] = 0.0;
                self.rad_rd_q[k] = 0.0;
            }
        }
    }

    fn refresh_diss_weights(&mut self) {
        let dt = 1.0 / self.sample_rate_hz;
        let mut all_active = true;
        for k in 0..self.board_bank.padded_len {
            let active = self.board_bank.omega_prewarped[k] > 0.0;
            if k < self.total_modes && !active {
                all_active = false;
            }
            let sig = self.board_bank.sigma_eff[k];
            self.diss_weights[k] = if active && sig > 0.0 {
                0.5 * (-(-2.0 * sig * dt).exp_m1())
            } else {
                0.0
            };
        }
        self.board_all_active = all_active;
    }
}

/// Expands 192 calibrated upper prototypes energy-isometrically into `3,536` modes + `GpuVibroTablesF32`.
pub fn build_full_4096_tables(ops: &VibroOperatorsF64) -> (Vec<[f64; 8]>, GpuVibroTablesF32) {
    let mut upper_rows = Vec::with_capacity(UPPER_GPU_MODES);
    for p in 0..FDN_CHANNELS {
        upper_rows.push([
            ops.proto_freqs_hz[p],
            ops.proto_cos[p],
            ops.proto_sin[p],
            ops.proto_decay[p],
            ops.proto_bw_v[p],
            ops.proto_bw_h[p],
            ops.proto_rad_l[p],
            ops.proto_rad_r[p],
        ]);
    }
    for idx in 0..128 {
        let p = FDN_CHANNELS + idx;
        let mult = if idx < 16 { 28usize } else { 27usize };
        let inv_sqrt_m = 1.0 / (mult as f64).sqrt();
        let f_base = ops.proto_freqs_hz[p];
        for j in 0..mult {
            let cent_jit = (j as f64 / (mult - 1).max(1) as f64 - 0.5) * 0.0028;
            let fj = (f_base * (1.0 + cent_jit)).min(20_500.0);
            let a = 0.5 * (2.0 * PI * fj) * DT_HOST;
            let den = 1.0 + a * a;
            upper_rows.push([
                fj,
                (1.0 - a * a) / den,
                (2.0 * a) / den,
                ops.proto_decay[p],
                ops.proto_bw_v[p] * inv_sqrt_m,
                ops.proto_bw_h[p] * inv_sqrt_m,
                ops.proto_rad_l[p] * inv_sqrt_m,
                ops.proto_rad_r[p] * inv_sqrt_m,
            ]);
        }
    }
    let mut upper_params = Vec::with_capacity(UPPER_GPU_MODES * 7);
    for row in &upper_rows {
        for &v in &row[1..] {
            upper_params.push(v as f32);
        }
    }
    let mut core_rad = Vec::with_capacity(SB_MODES * 4);
    for i in 0..SB_MODES {
        core_rad.push(ops.core_rad_lv[i] as f32);
        core_rad.push(ops.core_rad_ld[i] as f32);
        core_rad.push(ops.core_rad_rv[i] as f32);
        core_rad.push(ops.core_rad_rd[i] as f32);
    }
    let mut fdn_params = Vec::with_capacity(FDN_CHANNELS * 5);
    for c in 0..FDN_CHANNELS {
        fdn_params.push(ops.fdn_cos[c] as f32);
        fdn_params.push(ops.fdn_sin[c] as f32);
        fdn_params.push(ops.fdn_gain[c] as f32);
        fdn_params.push(ops.fdn_rad_l[c] as f32);
        fdn_params.push(ops.fdn_rad_r[c] as f32);
    }
    let gpu = GpuVibroTablesF32 {
        upper_params,
        core_rad,
        fdn_lens: ops.fdn_lens.clone(),
        fdn_params,
    };
    (upper_rows, gpu)
}

/// ConcertPiano CPU reference stage owning the 3,536-mode upper spruce [`ModalBank`] and
/// O(64) 64-ch FWHT [`UnitaryFdnBank`] (preserving `233b249` parity at 48 kHz / `room_mix = 1.0`,
/// updating GPU tables at live sample rate, scaling Givens angles by `sqrt(48_000/sr)`, and
/// supporting true dry `room_mix == 0.0` decoupling with zero double-scaling).
#[derive(Clone, Debug)]
pub(crate) struct UpperBodyStage {
    pub upper_bank: ModalBank,
    pub upper_fdn: UnitaryFdnBank,
    pub coupled_modes: [usize; FDN_CHANNELS],
    pub base_port_angles: [f64; FDN_CHANNELS],
    pub base_fdn_cos_48k: [f64; FDN_CHANNELS],
    pub base_fdn_sin_48k: [f64; FDN_CHANNELS],
    pub post_fdn_rad_l: [f64; FDN_CHANNELS],
    pub post_fdn_rad_r: [f64; FDN_CHANNELS],
    pub room_mix: f64,
    pub base_freqs: Box<[f64]>,
    pub base_upper_sigma: Box<[f64]>,
    pub bw_v: Box<[f64]>,
    pub bw_h: Box<[f64]>,
    pub rad_l: Box<[f64]>,
    pub rad_r: Box<[f64]>,
    pub core_rad_lv: Box<[f64]>,
    pub core_rad_ld: Box<[f64]>,
    pub core_rad_rv: Box<[f64]>,
    pub core_rad_rd: Box<[f64]>,
    pub gpu_tables: GpuVibroTablesF32,
    pub sample_rate_hz: f64,
    pub dt_drive_scale: f64,
    pub lossless_audit: bool,
    simd_level: Level,
}

impl UpperBodyStage {
    pub(crate) fn from_operators(ops: &VibroOperatorsF64, sr: f64) -> Result<Self, &'static str> {
        let (rows, gpu_tables) = build_full_4096_tables(ops);
        let pad_u = pad_to_simd(UPPER_GPU_MODES);
        let pad_c = pad_to_simd(SB_MODES);
        let mut freqs = Vec::with_capacity(UPPER_GPU_MODES);
        let mut sigmas = Vec::with_capacity(UPPER_GPU_MODES);
        let (mut bw_v, mut bw_h) = (vec![0.0; pad_u], vec![0.0; pad_u]);
        let (mut rad_l, mut rad_r) = (vec![0.0; pad_u], vec![0.0; pad_u]);
        for (m, r) in rows.iter().enumerate() {
            freqs.push(r[0]);
            sigmas.push(-r[3].clamp(1e-9, 0.999_999_999).ln() * SR_HOST);
            bw_v[m] = r[4];
            bw_h[m] = r[5];
            rad_l[m] = r[6];
            rad_r[m] = r[7];
        }
        let base_freqs = freqs.clone().into_boxed_slice();
        let base_upper_sigma = sigmas.clone().into_boxed_slice();
        let upper_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs,
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0; UPPER_GPU_MODES],
                discretization: ModalDiscretization::RationalCayley,
                nonlinear: None,
            },
            sr,
        )?;
        let (upper_fdn, base_port_angles) = build_upper_fdn_bank(ops, sr)?;
        let mut base_fdn_cos_48k = [1.0; FDN_CHANNELS];
        let mut base_fdn_sin_48k = [0.0; FDN_CHANNELS];
        let mut post_fdn_rad_l = [0.0; FDN_CHANNELS];
        let mut post_fdn_rad_r = [0.0; FDN_CHANNELS];
        base_fdn_cos_48k.copy_from_slice(&ops.fdn_cos[..FDN_CHANNELS]);
        base_fdn_sin_48k.copy_from_slice(&ops.fdn_sin[..FDN_CHANNELS]);
        post_fdn_rad_l.copy_from_slice(&ops.fdn_rad_l[..FDN_CHANNELS]);
        post_fdn_rad_r.copy_from_slice(&ops.fdn_rad_r[..FDN_CHANNELS]);
        let mut core_rad_lv = vec![0.0; pad_c].into_boxed_slice();
        let mut core_rad_ld = vec![0.0; pad_c].into_boxed_slice();
        let mut core_rad_rv = vec![0.0; pad_c].into_boxed_slice();
        let mut core_rad_rd = vec![0.0; pad_c].into_boxed_slice();
        core_rad_lv[..SB_MODES].copy_from_slice(&ops.core_rad_lv[..SB_MODES]);
        core_rad_ld[..SB_MODES].copy_from_slice(&ops.core_rad_ld[..SB_MODES]);
        core_rad_rv[..SB_MODES].copy_from_slice(&ops.core_rad_rv[..SB_MODES]);
        core_rad_rd[..SB_MODES].copy_from_slice(&ops.core_rad_rd[..SB_MODES]);
        let coupled_modes = std::array::from_fn(|c| c);
        let mut stage = Self {
            upper_bank,
            upper_fdn,
            coupled_modes,
            base_port_angles,
            base_fdn_cos_48k,
            base_fdn_sin_48k,
            post_fdn_rad_l,
            post_fdn_rad_r,
            room_mix: 1.0,
            base_freqs,
            base_upper_sigma,
            bw_v: bw_v.into_boxed_slice(),
            bw_h: bw_h.into_boxed_slice(),
            rad_l: rad_l.into_boxed_slice(),
            rad_r: rad_r.into_boxed_slice(),
            core_rad_lv,
            core_rad_ld,
            core_rad_rv,
            core_rad_rd,
            gpu_tables,
            sample_rate_hz: sr,
            dt_drive_scale: SR_HOST / sr,
            lossless_audit: false,
            simd_level: Level::new(),
        };
        if (sr - SR_HOST).abs() > 1e-6 {
            stage.apply_port_angles();
            stage.refresh_live_gpu_tables();
        }
        Ok(stage)
    }

    pub(crate) fn prepare(&mut self, sr: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sr;
        self.upper_bank.prepare(sr)?;
        self.upper_fdn.prepare(sr)?;
        self.dt_drive_scale = SR_HOST / sr;
        self.apply_port_angles();
        self.refresh_live_gpu_tables();
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.upper_bank.reset();
        self.upper_fdn.reset();
    }

    pub(crate) fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.upper_bank.set_lossless_audit(enabled);
        self.upper_fdn.set_lossless_audit(enabled);
    }

    pub(crate) fn set_room_mix(&mut self, room_mix: f64) {
        if !room_mix.is_finite() {
            return;
        }
        let clamped = room_mix.clamp(0.0, 2.0);
        if (clamped - self.room_mix).abs() <= 1e-12 {
            return;
        }
        self.room_mix = clamped;
        if clamped <= 1e-12 {
            for c in 0..self.upper_fdn.channels {
                let start = self.upper_fdn.offsets[c];
                let len = self.upper_fdn.lens[c];
                self.upper_fdn.buf[start..start + len].fill(0.0);
                self.upper_fdn.ptrs[c] = 0;
                self.upper_fdn.lp_state[c] = 0.0;
            }
        }
        self.apply_port_angles();
        self.refresh_live_gpu_tables_fdn_only();
    }

    fn apply_port_angles(&mut self) {
        let dry = self.room_mix <= 1e-12;
        let at_host = (self.sample_rate_hz - SR_HOST).abs() <= 1e-6;
        if !dry && at_host && (self.room_mix - 1.0).abs() <= 1e-12 {
            for c in 0..FDN_CHANNELS {
                self.upper_fdn.cos_port[c] = self.base_fdn_cos_48k[c];
                self.upper_fdn.sin_port[c] = self.base_fdn_sin_48k[c];
            }
            return;
        }
        let sr_scale = (SR_HOST / self.sample_rate_hz).sqrt();
        let angle_scale = self.room_mix.clamp(0.0, 1.5) * sr_scale;
        for c in 0..FDN_CHANNELS {
            let phi = if dry {
                0.0
            } else {
                (self.base_port_angles[c] * angle_scale).clamp(0.0, std::f64::consts::FRAC_PI_4)
            };
            self.upper_fdn.set_port_angle(c, phi);
        }
    }

    /// Re-discretizes live-SR `gpu_tables` (zero heap allocations) so `amphion-gpu` always
    /// receives exact coefficients at `44.1 / 48 / 96 kHz` (curing the `DT_HOST` 48 kHz freeze).
    fn refresh_live_gpu_tables(&mut self) {
        let dt = 1.0 / self.sample_rate_hz;
        let drive_sc = self.dt_drive_scale;
        let nyquist = 0.44 * self.sample_rate_hz;
        for m in 0..UPPER_GPU_MODES {
            let base = m * 7;
            let f = self.base_freqs[m] * self.upper_bank.pitch_ratio;
            if self.upper_bank.omega_prewarped[m] <= 0.0 || f >= nyquist {
                self.gpu_tables.upper_params[base] = 1.0;
                self.gpu_tables.upper_params[base + 1] = 0.0;
                self.gpu_tables.upper_params[base + 2] = 0.99;
                self.gpu_tables.upper_params[base + 3] = 0.0;
                self.gpu_tables.upper_params[base + 4] = 0.0;
                self.gpu_tables.upper_params[base + 5] = 0.0;
                self.gpu_tables.upper_params[base + 6] = 0.0;
            } else {
                let a = 0.5 * (TAU * f) * dt;
                let den = 1.0 + a * a;
                let cs = (1.0 - a * a) / den;
                let sn = (2.0 * a) / den;
                let dc = (-self.upper_bank.sigma_s_inv[m].max(0.0) * dt)
                    .exp()
                    .clamp(1e-6, 0.999_999);
                self.gpu_tables.upper_params[base] = cs as f32;
                self.gpu_tables.upper_params[base + 1] = sn as f32;
                self.gpu_tables.upper_params[base + 2] = dc as f32;
                self.gpu_tables.upper_params[base + 3] = (self.bw_v[m] * drive_sc) as f32;
                self.gpu_tables.upper_params[base + 4] = (self.bw_h[m] * drive_sc) as f32;
                self.gpu_tables.upper_params[base + 5] = self.rad_l[m] as f32;
                self.gpu_tables.upper_params[base + 6] = self.rad_r[m] as f32;
            }
        }
        self.refresh_live_gpu_tables_fdn_only();
    }

    fn refresh_live_gpu_tables_fdn_only(&mut self) {
        let dry = self.room_mix <= 1e-12;
        let wet_scale = if dry { 0.0 } else { self.room_mix };
        for c in 0..FDN_CHANNELS {
            self.gpu_tables.fdn_lens[c] = self.upper_fdn.lens[c] as u32;
            let base = c * 5;
            self.gpu_tables.fdn_params[base] = if dry {
                1.0
            } else {
                self.upper_fdn.cos_port[c] as f32
            };
            self.gpu_tables.fdn_params[base + 1] = if dry {
                0.0
            } else {
                self.upper_fdn.sin_port[c] as f32
            };
            self.gpu_tables.fdn_params[base + 2] = self.upper_fdn.gain[c] as f32;
            self.gpu_tables.fdn_params[base + 3] = (self.post_fdn_rad_l[c] * wet_scale) as f32;
            self.gpu_tables.fdn_params[base + 4] = (self.post_fdn_rad_r[c] * wet_scale) as f32;
        }
    }

    pub(crate) fn apply_decay_scale(&mut self, decay_scale: f64, sr: f64) {
        for (k, &s0) in self.base_upper_sigma.iter().enumerate() {
            self.upper_bank.sigma_s_inv[k] = s0 * decay_scale;
        }
        let _ = self.upper_bank.prepare(sr);
        self.refresh_live_gpu_tables();
    }

    /// Computes 560-mode core soundboard stereo Rayleigh radiation on CPU SIMD (`< 1 us`).
    #[inline]
    pub(crate) fn core_radiation(&self, core_q: &[f64], core_v: &[f64]) -> (f64, f64) {
        let c_l = simd::dot_f64(self.simd_level, core_v, &self.core_rad_lv)
            + simd::dot_f64(self.simd_level, core_q, &self.core_rad_ld);
        let c_r = simd::dot_f64(self.simd_level, core_v, &self.core_rad_rv)
            + simd::dot_f64(self.simd_level, core_q, &self.core_rad_rd);
        (c_l, c_r)
    }

    /// Advances 3,536 upper spruce modes + 64-ch FWHT FDN and sums stereo Rayleigh radiation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_frame(
        &mut self,
        core_q: &[f64],
        core_v: &[f64],
        fv: f64,
        fh: f64,
        core_fdn_lr: [f64; 2],
        mods: &KeyboardMacroMods,
    ) -> [f64; 2] {
        self.upper_bank.step_exact_simd(None);
        if !self.lossless_audit && (fv != 0.0 || fh != 0.0) {
            let fv_s = fv * self.dt_drive_scale * mods.bridge_upper_scale;
            let fh_s = fh * self.dt_drive_scale * mods.bridge_upper_scale;
            for m in 0..UPPER_GPU_MODES {
                self.upper_bank.p[m] += fv_s * self.bw_v[m] + fh_s * self.bw_h[m];
            }
        }
        let (ufdn_l, ufdn_r) = if self.room_mix <= 1e-12 {
            (0.0, 0.0)
        } else {
            let (rl, rr) = self
                .upper_fdn
                .step_coupled_modal(&mut self.upper_bank.p, &self.coupled_modes);
            (rl * self.room_mix, rr * self.room_mix)
        };

        let u_l =
            simd::dot_f64(self.simd_level, &self.upper_bank.p, &self.rad_l) * mods.upper_rad_scale;
        let u_r =
            simd::dot_f64(self.simd_level, &self.upper_bank.p, &self.rad_r) * mods.upper_rad_scale;
        let (c_l, c_r) = self.core_radiation(core_q, core_v);
        let pl = (c_l + u_l) * mods.direct_dry_scale + (core_fdn_lr[0] + ufdn_l);
        let pr = (c_r + u_r) * mods.direct_dry_scale + (core_fdn_lr[1] + ufdn_r);
        if (mods.stereo_width - 1.0).abs() <= 1e-12 {
            [pl, pr]
        } else {
            let mid = 0.5 * (pl + pr);
            let side = 0.5 * (pl - pr) * mods.stereo_width;
            [mid + side, mid - side]
        }
    }

    pub(crate) fn energies(&self) -> (f64, f64) {
        (
            self.upper_bank.hamiltonian_energy_j(),
            self.upper_fdn.hamiltonian_energy_j(),
        )
    }

    pub(crate) fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.upper_bank.usage_counters();
        c.merge(self.upper_fdn.usage_counters());
        c
    }
}

fn build_upper_fdn_bank(
    ops: &VibroOperatorsF64,
    sr: f64,
) -> Result<(UnitaryFdnBank, [f64; FDN_CHANNELS]), &'static str> {
    let mut delays_s = [0.0_f64; FDN_CHANNELS];
    let mut rt60s = [0.0_f64; FDN_CHANNELS];
    let mut rad_l = [0.0_f64; FDN_CHANNELS];
    let mut rad_r = [0.0_f64; FDN_CHANNELS];
    let mut angles = [0.0_f64; FDN_CHANNELS];
    for c in 0..FDN_CHANNELS {
        let d_s = ops.fdn_lens[c] as f64 / SR_HOST;
        delays_s[c] = d_s;
        let g = ops.fdn_gain[c].clamp(1e-6, 0.999_999);
        rt60s[c] = (-6.907_755_278_982_137 * d_s / g.ln()).max(0.02);
        rad_l[c] = ops.fdn_rad_l[c];
        rad_r[c] = ops.fdn_rad_r[c];
        angles[c] = ops.fdn_sin[c].atan2(ops.fdn_cos[c]).max(0.0);
    }
    apply_unitary_mixer(FdnMixerKind::Fwht64, &mut rad_l);
    apply_unitary_mixer(FdnMixerKind::Fwht64, &mut rad_r);
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht64,
        &delays_s,
        &rt60s,
        0.0,
        sr,
        sr.max(MAX_UPPER_FDN_SR),
    )?;
    for c in 0..FDN_CHANNELS {
        fdn.cos_port[c] = ops.fdn_cos[c];
        fdn.sin_port[c] = ops.fdn_sin[c];
        if (sr - SR_HOST).abs() <= 1e-6 {
            fdn.gain[c] = ops.fdn_gain[c];
        }
        fdn.rad_l[c] = rad_l[c];
        fdn.rad_r[c] = rad_r[c];
    }
    Ok((fdn, angles))
}
