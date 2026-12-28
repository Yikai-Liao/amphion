//! Shared coupled arched spruce/maple corpus, maple bridge hill, f-hole
//! [`HelmholtzCavityPort`], orthogonal modal-subspace close-mic studio
//! [`SubspaceFdnCoupler`], zero-alloc Stage-2 [`PassiveBodyBpttPreset`] support,
//! and GPU table export.

use super::params::{BowedFamilyProfile, BowedPhysicalParams, LOW_CORPUS_MODES, LowModeAnchor};
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::{BodyGpuSpec, PassiveBodyBaseline, PassiveBodyBpttPreset};
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, SubspaceFdnCoupler,
    UnitaryFdnBank,
};
use std::f64::consts::{E, PI, TAU};

/// Number of arched-spruce/maple corpus shell modes (multiple of `SIMD_PAD = 8`).
pub const CORPUS_MODES: usize = 128;
/// Number of unitary close-mic studio FDN channels (`Fwht16`).
pub const BOWED_FDN_CH: usize = 16;

/// Coupled arched spruce/maple corpus + f-hole Helmholtz cavity + orthogonal studio FDN.
#[derive(Clone, Debug)]
pub struct BowedCorpus {
    /// Arched spruce top + maple back + bridge-hill modal shell (`PrewarpedCayley`).
    pub shell_bank: ModalBank,
    /// F-hole compressible air cavity oscillator (`A_0`).
    pub cavity: HelmholtzCavityPort,
    /// Orthogonal modal-subspace close-mic studio 16-channel FWHT FDN with true dry decoupling.
    pub room: SubspaceFdnCoupler,
    /// Representative corpus mode indices used for Gate-G5 GPU table & BPTT surrogate export.
    pub fdn_modes: [usize; BOWED_FDN_CH],
    /// Bridge vertical-force modal access into `shell_bank`.
    pub bridge_v_acc: ModalAccess,
    /// Bridge horizontal-rocking modal access into `shell_bank`.
    pub bridge_h_acc: ModalAccess,
    /// Bridge longitudinal rosin-friction traction modal access into `shell_bank`.
    pub bridge_l_acc: ModalAccess,
    /// Effective plate piston area access for rank-1 pneumatic Helmholtz coupling.
    pub cavity_area_acc: ModalAccess,
    /// Left stereo Rayleigh acoustic radiation weights across `shell_bank`.
    pub rad_l: Box<[f64]>,
    /// Right stereo Rayleigh acoustic radiation weights across `shell_bank`.
    pub rad_r: Box<[f64]>,
    sample_rate_hz: f64,
    core_oversample: usize,
    fdn_port_angle: f64,
    cav_rad_scale: f64,
    fdn_rad_scale: f64,
    // Un-attenuated SI baseline operators (independent of live `room_mix` and BPTT overlay).
    si_base_sigma: Box<[f64]>,
    si_base_bv: Box<[f64]>,
    si_base_bh: Box<[f64]>,
    si_base_bl: Box<[f64]>,
    si_base_rad_l: Box<[f64]>,
    si_base_rad_r: Box<[f64]>,
    si_base_fdn_phi: [f64; BOWED_FDN_CH],
    si_base_fdn_rt60_s: [f64; BOWED_FDN_CH],
    si_base_fdn_rad_l: [f64; BOWED_FDN_CH],
    si_base_fdn_rad_r: [f64; BOWED_FDN_CH],
    // Pre-allocated zero-RT-alloc Stage-2 passive BPTT multiplicative operator ratios.
    bptt_active: bool,
    bptt_sigma_ratio: Box<[f64]>,
    bptt_adm_ratio: Box<[f64]>,
    bptt_rad_ratio: Box<[f64]>,
    bptt_fdn_phi_ratio: [f64; BOWED_FDN_CH],
    bptt_fdn_rt60_ratio: [f64; BOWED_FDN_CH],
    bptt_fdn_rad_ratio: [f64; BOWED_FDN_CH],
}

impl BowedCorpus {
    /// Builds a coupled bowed-family corpus from `profile` and `params` at `sample_rate_hz`.
    pub fn new(
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let core_oversample = if sample_rate_hz < 64_000.0 { 2 } else { 1 };
        let core_sr = sample_rate_hz * core_oversample as f64;
        let spec = ModalBankSpec {
            freq_hz: vec![params.corpus_b1_minus_hz; CORPUS_MODES],
            sigma_s_inv: vec![10.0; CORPUS_MODES],
            inv_mass: vec![1.0; CORPUS_MODES],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        };
        let shell_bank = ModalBank::from_spec(spec, core_sr)?;
        let cavity = build_fhole_cavity(
            profile.cavity_vol_m3,
            profile.fhole_area_m2,
            params.corpus_a0_freq_hz,
            profile.cavity_q,
            params.corpus_damping_scale,
        );
        let fdn = build_studio_fdn(
            &profile.fdn_primes_48k,
            params.room_fdn_rt60_s,
            profile.fdn_lp_cutoff_hz,
            sample_rate_hz,
        )?;
        let fdn_mode_end = profile
            .fdn_modes
            .iter()
            .copied()
            .max()
            .map(|m| (m + 1).div_ceil(BOWED_FDN_CH) * BOWED_FDN_CH)
            .unwrap_or(CORPUS_MODES)
            .clamp(BOWED_FDN_CH * 2, CORPUS_MODES);
        let mut room = SubspaceFdnCoupler::partitioned_zero_mean(
            fdn,
            0..fdn_mode_end,
            shell_bank.padded_len,
            profile.fdn_port_angle,
            1.0,
            sample_rate_hz,
        )?;
        room.set_room_mix(1.0);

        let zeros = vec![0.0; CORPUS_MODES];
        let bridge_v_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let bridge_l_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let cavity_area_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);

        let mut corpus = Self {
            shell_bank,
            cavity,
            room,
            fdn_modes: profile.fdn_modes,
            bridge_v_acc,
            bridge_h_acc,
            bridge_l_acc,
            cavity_area_acc,
            rad_l: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            rad_r: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            sample_rate_hz,
            core_oversample,
            fdn_port_angle: profile.fdn_port_angle,
            cav_rad_scale: profile.cavity_rad_scale,
            fdn_rad_scale: 1.0,
            si_base_sigma: vec![10.0; CORPUS_MODES].into_boxed_slice(),
            si_base_bv: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            si_base_bh: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            si_base_bl: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            si_base_rad_l: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            si_base_rad_r: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            si_base_fdn_phi: [profile.fdn_port_angle; BOWED_FDN_CH],
            si_base_fdn_rt60_s: [params.room_fdn_rt60_s; BOWED_FDN_CH],
            si_base_fdn_rad_l: [0.0; BOWED_FDN_CH],
            si_base_fdn_rad_r: [0.0; BOWED_FDN_CH],
            bptt_active: false,
            bptt_sigma_ratio: vec![1.0; CORPUS_MODES].into_boxed_slice(),
            bptt_adm_ratio: vec![1.0; CORPUS_MODES].into_boxed_slice(),
            bptt_rad_ratio: vec![1.0; CORPUS_MODES].into_boxed_slice(),
            bptt_fdn_phi_ratio: [1.0; BOWED_FDN_CH],
            bptt_fdn_rt60_ratio: [1.0; BOWED_FDN_CH],
            bptt_fdn_rad_ratio: [1.0; BOWED_FDN_CH],
        };
        corpus.apply_params(profile, params, 1.0, 1.0);
        Ok(corpus)
    }

    /// Borrows the underlying [`UnitaryFdnBank`] owned by [`Self::room`].
    #[inline]
    pub fn fdn(&self) -> &UnitaryFdnBank {
        self.room.fdn()
    }

    /// Borrows the un-attenuated SI longitudinal rosin-bridge admittance vector `[CORPUS_MODES]`.
    #[inline]
    pub fn bridge_long_admittance(&self) -> &[f64] {
        &self.si_base_bl
    }

    /// Sets live close-mic room mix (`0.0` = strict dry decoupling with zero Givens exchange).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.room.set_room_mix(room_mix);
    }

    /// Re-discretizes shell modes, cavity, and studio FDN for `sample_rate_hz` without allocating.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.core_oversample = if sample_rate_hz < 64_000.0 { 2 } else { 1 };
        let core_sr = sample_rate_hz * self.core_oversample as f64;
        self.shell_bank.prepare(core_sr)?;
        self.cavity.prepare(core_sr)?;
        self.room.prepare(sample_rate_hz)?;
        Ok(())
    }

    /// Clears dynamic modal, Helmholtz, and FDN state without allocating.
    pub fn reset(&mut self) {
        self.shell_bank.reset();
        self.cavity.reset();
        self.room.reset();
    }

    /// Rebuilds corpus eigenfrequencies, bridge-hill mobilities, radiation weights, cavity,
    /// and orthogonal FDN parameters cleanly in-place without allocating.
    pub fn apply_params(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        size_scale: f64,
        room_mix: f64,
    ) {
        self.build_si_baseline_in_place(profile, params, size_scale);
        let max_rt60 = profile
            .param_bounds
            .iter()
            .find(|b| b.name == "room.fdn_rt60_s")
            .map(|b| b.max)
            .unwrap_or(0.95);
        if self.bptt_active {
            for k in 0..CORPUS_MODES {
                self.shell_bank.sigma_s_inv[k] =
                    (self.si_base_sigma[k] * self.bptt_sigma_ratio[k]).clamp(0.25, 18_000.0);
                self.bridge_v_acc.phi[k] = self.si_base_bv[k] * self.bptt_adm_ratio[k];
                self.bridge_h_acc.phi[k] = self.si_base_bh[k] * self.bptt_adm_ratio[k];
                self.bridge_l_acc.phi[k] = self.si_base_bl[k] * self.bptt_adm_ratio[k];
                self.rad_l[k] = self.si_base_rad_l[k] * self.bptt_rad_ratio[k];
                self.rad_r[k] = self.si_base_rad_r[k] * self.bptt_rad_ratio[k];
            }
            let mut fdn_phi = [0.0_f64; BOWED_FDN_CH];
            let mut fdn_rl = [0.0_f64; BOWED_FDN_CH];
            let mut fdn_rr = [0.0_f64; BOWED_FDN_CH];
            for ch in 0..BOWED_FDN_CH {
                fdn_phi[ch] =
                    (self.si_base_fdn_phi[ch] * self.bptt_fdn_phi_ratio[ch]).clamp(0.0, 0.25);
                let max_ch_rt60 = (max_rt60 * 1.15).max(self.si_base_fdn_rt60_s[ch]);
                let rt60 = (self.si_base_fdn_rt60_s[ch] * self.bptt_fdn_rt60_ratio[ch])
                    .clamp(0.04, max_ch_rt60);
                self.room.set_channel_rt60_seconds(ch, rt60);
                fdn_rl[ch] = self.si_base_fdn_rad_l[ch] * self.bptt_fdn_rad_ratio[ch];
                fdn_rr[ch] = self.si_base_fdn_rad_r[ch] * self.bptt_fdn_rad_ratio[ch];
            }
            self.room.set_port_angles(&fdn_phi);
            self.room.set_radiation_weights(&fdn_rl, &fdn_rr);
        } else {
            self.room.set_port_angles(&self.si_base_fdn_phi);
            for ch in 0..BOWED_FDN_CH {
                self.room
                    .set_channel_rt60_seconds(ch, self.si_base_fdn_rt60_s[ch]);
            }
            self.room
                .set_radiation_weights(&self.si_base_fdn_rad_l, &self.si_base_fdn_rad_r);
        }

        let effective_mix = if params.room_fdn_wet <= 1e-12 {
            0.0
        } else {
            room_mix
        };
        self.room.set_room_mix(effective_mix);
        self.finalize_modal_caches();
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] (at `room_mix = 1.0`, free of any
    /// active BPTT overlay) for Stage-2 BPTT training or preset application.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        let mut fdn_gain = Vec::with_capacity(BOWED_FDN_CH);
        let sr = self.sample_rate_hz.max(1.0);
        let fdn = self.room.fdn();
        for ch in 0..BOWED_FDN_CH {
            let tau = fdn.lens[ch] as f64 / sr;
            let rt60 = self.si_base_fdn_rt60_s[ch].max(1e-3);
            let g = (-6.907_755_278_982_137 * tau / rt60)
                .exp()
                .clamp(1e-6, 0.999_999_999);
            fdn_gain.push(g);
        }
        Ok(PassiveBodyBaseline {
            freq_hz: self.shell_bank.freq_hz[..CORPUS_MODES].to_vec(),
            sigma_s_inv: self.si_base_sigma.to_vec(),
            bw_v: self.si_base_bv.to_vec(),
            bw_h: self.si_base_bh.to_vec(),
            rad_l: self.si_base_rad_l.to_vec(),
            rad_r: self.si_base_rad_r.to_vec(),
            fdn_phi: self.si_base_fdn_phi.to_vec(),
            fdn_gain,
            fdn_rad_l: self.si_base_fdn_rad_l.to_vec(),
            fdn_rad_r: self.si_base_fdn_rad_r.to_vec(),
        })
    }

    /// Projects and caches a strictly passive Stage-2 [`PassiveBodyBpttPreset`] off the audio
    /// thread so subsequent RT `set_macros`/`prepare` calls remain strictly allocation-free.
    pub fn apply_bptt_preset(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        size_scale: f64,
        room_mix: f64,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        preset.validate()?;
        self.bptt_active = false;
        self.build_si_baseline_in_place(profile, params, size_scale);
        let baseline = self.body_bptt_baseline()?;
        let ops = preset.project(&baseline);
        let nm = CORPUS_MODES.min(ops.sigma_s_inv.len());
        for k in 0..nm {
            let base_sig = baseline.sigma_s_inv[k].max(1e-9);
            self.bptt_sigma_ratio[k] = (ops.sigma_s_inv[k] / base_sig).clamp(0.05, 20.0);
            let base_bv = baseline.bw_v[k];
            let base_bh = baseline.bw_h[k];
            self.bptt_adm_ratio[k] = if base_bv.abs() > 1e-12 {
                (ops.bw_v[k] / base_bv).clamp(0.05, 20.0)
            } else if base_bh.abs() > 1e-12 {
                (ops.bw_h[k] / base_bh).clamp(0.05, 20.0)
            } else {
                1.0
            };
            let base_rl = baseline.rad_l[k];
            let base_rr = baseline.rad_r[k];
            self.bptt_rad_ratio[k] = if base_rl.abs() > 1e-12 {
                (ops.rad_l[k] / base_rl).clamp(0.05, 20.0)
            } else if base_rr.abs() > 1e-12 {
                (ops.rad_r[k] / base_rr).clamp(0.05, 20.0)
            } else {
                1.0
            };
        }
        let max_rt60 = profile
            .param_bounds
            .iter()
            .find(|b| b.name == "room.fdn_rt60_s")
            .map(|b| b.max)
            .unwrap_or(0.95);
        let sr = self.sample_rate_hz.max(1.0);
        let fdn = self.room.fdn();
        for ch in 0..BOWED_FDN_CH {
            if ch < ops.fdn_gain.len() {
                let base_phi = self.si_base_fdn_phi[ch].max(1e-9);
                self.bptt_fdn_phi_ratio[ch] = (ops.fdn_phi[ch] / base_phi).clamp(0.0, 20.0);
                let g = ops.fdn_gain[ch].clamp(1e-6, 0.999_999);
                let tau = fdn.lens[ch] as f64 / sr;
                let max_ch_rt60 = (max_rt60 * 1.15).max(self.si_base_fdn_rt60_s[ch]);
                let rt60 = (-6.907_755_278_982_137 * tau / g.ln()).clamp(0.04, max_ch_rt60);
                let base_rt60 = self.si_base_fdn_rt60_s[ch].max(1e-3);
                self.bptt_fdn_rt60_ratio[ch] = (rt60 / base_rt60).clamp(0.05, 20.0);
                let base_rl = self.si_base_fdn_rad_l[ch];
                let base_rr = self.si_base_fdn_rad_r[ch];
                self.bptt_fdn_rad_ratio[ch] = if base_rl.abs() > 1e-12 {
                    (ops.fdn_rad_l[ch] / base_rl).clamp(0.05, 20.0)
                } else if base_rr.abs() > 1e-12 {
                    (ops.fdn_rad_r[ch] / base_rr).clamp(0.05, 20.0)
                } else {
                    1.0
                };
            } else {
                self.bptt_fdn_phi_ratio[ch] = 1.0;
                self.bptt_fdn_rt60_ratio[ch] = 1.0;
                self.bptt_fdn_rad_ratio[ch] = 1.0;
            }
        }
        self.bptt_active = true;
        self.apply_params(profile, params, size_scale, room_mix);
        Ok(())
    }

    /// Clears any cached Stage-2 BPTT override and restores pure Stage-1 SI operators.
    pub fn clear_bptt_preset(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        size_scale: f64,
        room_mix: f64,
    ) {
        self.bptt_active = false;
        self.bptt_sigma_ratio.fill(1.0);
        self.bptt_adm_ratio.fill(1.0);
        self.bptt_rad_ratio.fill(1.0);
        self.bptt_fdn_phi_ratio = [1.0; BOWED_FDN_CH];
        self.bptt_fdn_rt60_ratio = [1.0; BOWED_FDN_CH];
        self.bptt_fdn_rad_ratio = [1.0; BOWED_FDN_CH];
        self.apply_params(profile, params, size_scale, room_mix);
    }

    fn build_si_baseline_in_place(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        size_scale: f64,
    ) {
        let inv_sz = (1.0 / size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let a0_hz = params.corpus_a0_freq_hz * inv_sz;
        let b1m = params.corpus_b1_minus_hz * inv_sz;
        let b1p = params.corpus_b1_plus_hz * inv_sz;
        let bh_hz = params.corpus_bridge_hill_hz * inv_sz;
        let f_long_hp = (params.corpus_long_bridge_hp_hz * inv_sz).max(300.0);

        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);
        self.bridge_l_acc.phi.fill(0.0);
        self.cavity_area_acc.phi.fill(0.0);

        // 1. Explicit signature low arched-plate structural modes (no fake A_0 structural mode).
        let w_a0 = TAU * a0_hz;
        let mut c_plates_dyn = 0.0_f64;
        for (k, spec) in profile.low_modes.iter().enumerate() {
            let anchor_hz = match spec.anchor {
                LowModeAnchor::A0 => a0_hz,
                LowModeAnchor::B1Minus => b1m,
                LowModeAnchor::B1Plus => b1p,
            };
            let hz = (anchor_hz * spec.freq_ratio).clamp(25.0, profile.corpus_f_max_hz);
            self.shell_bank.freq_hz[k] = hz;
            let sigma = (PI * hz / spec.q_factor.max(2.0)) * params.corpus_damping_scale;
            self.shell_bank.sigma_s_inv[k] = sigma.clamp(4.0, 5_000.0);

            self.bridge_v_acc.phi[k] = spec.bridge_v;
            self.bridge_h_acc.phi[k] = spec.bridge_h_ratio * spec.bridge_v.abs();
            let hp_l = (hz / f_long_hp).powi(2) / (1.0 + (hz / f_long_hp).powi(2));
            let sgn_l0 = if k % 2 == 0 { 1.0 } else { -1.0 };
            self.bridge_l_acc.phi[k] =
                0.22 * profile.long_bridge_scale * hp_l * spec.bridge_v.abs() * sgn_l0;
            self.cavity_area_acc.phi[k] = spec.cavity_area;
            let pan = 0.04 * if k % 2 == 0 { 1.0 } else { -1.0 };
            self.rad_l[k] = spec.rad * (1.0 + pan);
            self.rad_r[k] = spec.rad * (1.0 - pan);

            // Dynamic plate compliance above A_0 shifts rigid-wall Helmholtz downward physically.
            if hz > a0_hz * 1.15 && spec.cavity_area != 0.0 {
                let wk = TAU * hz;
                c_plates_dyn += (spec.cavity_area * spec.cavity_area) / (wk * wk - w_a0 * w_a0);
            }
        }

        // Exact dynamic wall-compliance compensation so coupled A_0 lands accurately on `a0_hz`.
        const RHO_AIR: f64 = 1.204;
        const C_AIR: f64 = 343.2;
        let k_air = RHO_AIR * C_AIR * C_AIR / profile.cavity_vol_m3.max(1e-6);
        let wall_compliance_ratio = (k_air * c_plates_dyn).clamp(0.0, 0.85);
        let a0_rigid = a0_hz * (1.0 + wall_compliance_ratio).sqrt();
        let cav_new = build_fhole_cavity(
            profile.cavity_vol_m3,
            profile.fhole_area_m2,
            a0_rigid,
            profile.cavity_q,
            params.corpus_damping_scale,
        );
        self.cavity.mass_h = cav_new.mass_h;
        self.cavity.k_air = cav_new.k_air;
        self.cavity.r_h = cav_new.r_h;

        // 2. Arched spruce/maple upper shell continuum (`Q ~ 18..30` wood damping + mixed
        //    driving-point x radiation polarities restoring pole-zero wood formants and
        //    2–5 dB Mathews-Kohut vibrato harmonic AM shimmer).
        let f_start = (b1p * profile.continuum_start_ratio).max(b1p + 120.0);
        let f_end = profile.corpus_f_max_hz;
        let rem = (CORPUS_MODES - LOW_CORPUS_MODES) as f64;
        let bh_width = profile.continuum_bh_width.max(0.18);
        for idx in LOW_CORPUS_MODES..CORPUS_MODES {
            let u = (idx - LOW_CORPUS_MODES) as f64 / (rem - 1.0).max(1.0);
            let u_warp = 0.74 * u + 0.26 * u * u;
            let jitter = 1.0 + 0.012 * ((idx as f64 * 1.618_033_988_7) * PI).sin();
            let hz = (f_start * (f_end / f_start).powf(u_warp) * jitter).min(f_end * 1.03);
            self.shell_bank.freq_hz[idx] = hz;

            let q_wood = (profile.continuum_q_base
                / (1.0 + profile.continuum_q_hf_drop * (hz / 2_500.0).powf(0.55)))
            .max(6.0);
            let sigma = (PI * hz / q_wood) * params.corpus_damping_scale;
            self.shell_bank.sigma_s_inv[idx] = sigma.clamp(16.0, 9_500.0);

            let skudrzyk = (hz / profile.continuum_ref_hz).sqrt().clamp(0.85, 8.5);
            let mid_body = (-0.5 * ((hz / profile.chest_center_hz).ln() / 0.36).powi(2)).exp();
            let bridge_hill = (-0.5 * ((hz / bh_hz).ln() / bh_width).powi(2)).exp();
            let upper_air = ((hz - profile.upper_air_start_hz)
                / (0.75 * profile.upper_air_start_hz.max(500.0)))
            .clamp(0.0, 1.0);
            let br_lp = 1.0
                / (1.0 + (hz / profile.continuum_bridge_lp_hz.max(500.0)).powi(2)).powf(0.40);
            let rad_lp = 1.0 / (1.0 + (hz / profile.plate_lp_hz.max(500.0)).powi(2)).powf(0.42);

            let sgn_b = if (idx as f64 * 2.399_963_229_7).sin() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let rel_rad_pol = if idx % 5 == 0 { -0.28 } else { 1.0 };
            let phase_h = (idx as f64 * 1.732_050_807_5).cos();
            let amp_var = 0.84 + 0.26 * (idx as f64 * E).cos().abs();

            let br_env = (0.40
                + profile.continuum_mid_weight * mid_body
                + profile.continuum_bh_weight * bridge_hill * params.corpus_bridge_hill_gain.sqrt())
                * br_lp
                + 0.16 * upper_air * params.corpus_upper_sheen_gain.sqrt();
            let br_v = sgn_b * profile.continuum_bridge_scale * skudrzyk * br_env * amp_var;
            self.bridge_v_acc.phi[idx] = br_v;
            self.bridge_h_acc.phi[idx] = 0.34 * br_v * phase_h;
            // Longitudinal bridge-top / arched-spruce traction admittance: high-passed above
            // `corpus.long_bridge_hp_hz` and rolled off by maple-bridge crown inertia above
            // `1.45 * plate_lp_hz`, radiating balanced wooden rosin breath across 2.5-8 kHz
            // and silky rosin air across 8-16 kHz without muddying low/mid fundamentals.
            let hp_l = (hz / f_long_hp).powi(2) / (1.0 + (hz / f_long_hp).powi(2));
            let long_lp_hz = (1.45 * profile.plate_lp_hz).max(1_200.0);
            let long_lp = 1.0 / (1.0 + (hz / long_lp_hz).powi(2)).powf(0.50);
            let sgn_l = if idx % 2 == 0 { 1.0 } else { -1.0 };
            let amp_l = 0.85 + 0.25 * (idx as f64 * 2.236_067_977_5).sin().abs();
            let long_env = hp_l * long_lp * (0.55 + 0.25 * bridge_hill + 0.45 * upper_air);
            self.bridge_l_acc.phi[idx] =
                sgn_l * profile.long_bridge_scale * skudrzyk * long_env * amp_l;
            self.cavity_area_acc.phi[idx] = 0.0;

            let rad_env = (0.42
                + profile.continuum_mid_weight * 1.15 * mid_body
                + profile.continuum_bh_weight * 1.18 * bridge_hill * params.corpus_bridge_hill_gain
                + 0.14 * params.corpus_upper_sheen_gain)
                * rad_lp
                + 0.30 * upper_air * params.corpus_upper_sheen_gain;
            let rad_amp =
                (sgn_b * rel_rad_pol) * profile.continuum_rad_scale * skudrzyk * rad_env * amp_var;
            let pan = 0.08 * ((idx as f64 * 1.17).sin());
            self.rad_l[idx] = rad_amp * (1.0 + pan);
            self.rad_r[idx] = rad_amp * (1.0 - pan);
        }

        for k in 0..CORPUS_MODES {
            self.si_base_sigma[k] = self.shell_bank.sigma_s_inv[k];
            self.si_base_bv[k] = self.bridge_v_acc.phi[k];
            self.si_base_bh[k] = self.bridge_h_acc.phi[k];
            self.si_base_bl[k] = self.bridge_l_acc.phi[k];
            self.si_base_rad_l[k] = self.rad_l[k];
            self.si_base_rad_r[k] = self.rad_r[k];
        }

        let mut fdn_rad_sq = 0.0_f64;
        for &m in &self.fdn_modes {
            let k = m.min(CORPUS_MODES - 1);
            fdn_rad_sq += 0.5 * (self.rad_l[k] * self.rad_l[k] + self.rad_r[k] * self.rad_r[k]);
        }
        // Physical radiation-impedance scaling for clean close-mic studio presence
        // (~-12..-20 dB below direct corpus radiation across the coupled modal band).
        self.fdn_rad_scale = 24.0 * fdn_rad_sq.sqrt().max(0.5);
        let norm = 1.0 / (BOWED_FDN_CH as f64).sqrt();
        let rad_gain = params.room_fdn_wet * self.fdn_rad_scale;
        for ch in 0..BOWED_FDN_CH {
            self.si_base_fdn_phi[ch] = self.fdn_port_angle;
            self.si_base_fdn_rt60_s[ch] = params.room_fdn_rt60_s * (0.88 + 0.015 * ch as f64);
            let sign = if ch % 4 < 2 { 1.0 } else { -1.0 };
            if ch % 2 == 0 {
                self.si_base_fdn_rad_l[ch] = norm * sign * rad_gain;
                self.si_base_fdn_rad_r[ch] = 0.0;
            } else {
                self.si_base_fdn_rad_l[ch] = 0.0;
                self.si_base_fdn_rad_r[ch] = norm * sign * rad_gain;
            }
        }
    }

    fn finalize_modal_caches(&mut self) {
        let core_sr = self.sample_rate_hz * self.core_oversample as f64;
        let _ = self.shell_bank.prepare(core_sr);
        self.bridge_v_acc.eff_inv_mass = self.bridge_v_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_h_acc.eff_inv_mass = self.bridge_h_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_l_acc.eff_inv_mass = self.bridge_l_acc.phi.iter().map(|v| v * v).sum();
        self.cavity_area_acc.eff_inv_mass = self.cavity_area_acc.phi[..LOW_CORPUS_MODES]
            .iter()
            .map(|v| v * v)
            .sum();
        self.bridge_v_acc.window = 0..self.shell_bank.padded_len;
        self.bridge_h_acc.window = 0..self.shell_bank.padded_len;
        self.bridge_l_acc.window = 0..self.shell_bank.padded_len;
        self.cavity_area_acc.window = 0..LOW_CORPUS_MODES;
    }

    /// Standalone pneumatic corpus+cavity step (retained for direct unit tests).
    pub fn step_body_and_cavity(&mut self, dt: f64) -> f64 {
        DiracJunction::step_pneumatic_cavity_port(
            &mut self.cavity,
            &mut self.shell_bank,
            &self.cavity_area_acc,
            None,
            dt,
        )
    }

    /// Advances the orthogonal modal-subspace studio FDN with exact passive dissipation
    /// accounting, automatic Nyquist-cull protection, and true dry `room_mix == 0.0` decoupling.
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        self.room.step_modal_bank(&mut self.shell_bank)
    }

    /// Computes f-hole Helmholtz monopole radiation contribution (`-cav_rad_scale * mix * u_h`).
    #[inline]
    pub fn cavity_rad_mono(&self, u_h_mid: f64, params: &BowedPhysicalParams) -> f64 {
        -self.cav_rad_scale * params.cavity_rad_mix * u_h_mid
    }

    /// Evaluates radiated stereo acoustic pressure from shell modal velocities + f-hole
    /// outward volume velocity `-u_h_mid` + close-mic studio FDN (already `room_mix`-scaled).
    pub fn radiate_stereo(
        &self,
        u_h_mid: f64,
        fdn_lr: (f64, f64),
        params: &BowedPhysicalParams,
    ) -> (f64, f64) {
        let mut l = 0.0_f64;
        let mut r = 0.0_f64;
        for k in 0..CORPUS_MODES {
            let pk = self.shell_bank.p[k];
            l += self.rad_l[k] * pk;
            r += self.rad_r[k] * pk;
        }
        let cav_rad = self.cavity_rad_mono(u_h_mid, params);
        (l + cav_rad + fdn_lr.0, r + cav_rad + fdn_lr.1)
    }

    /// Sets lossless Hamiltonian audit mode across shell, Helmholtz cavity, and FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.shell_bank.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        self.room.set_lossless_audit(enabled);
    }

    /// Exact coupled energy of the corpus shell + pneumatic Helmholtz cavity (J).
    pub fn body_and_cavity_energy_j(&self) -> f64 {
        let vol = self
            .shell_bank
            .current_port_displacement(&self.cavity_area_acc);
        self.shell_bank.hamiltonian_energy_j()
            + self.cavity.kinetic_energy_j()
            + self.cavity.coupled_potential_energy_j(vol)
    }

    /// Stored FDN room acoustic energy including built-in 1-pole HF absorption state (J).
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.hamiltonian_energy_j()
    }

    /// Narrow-waist execution counters for Gate G9.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.shell_bank.usage_counters();
        c.merge(self.cavity.usage_counters());
        c.merge(self.room.usage_counters());
        c
    }

    /// Exports GPU-ready 512-mode modal body + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        let mut tbl = ChordophoneGpuBodyTables::from_modal_and_fdn(
            &self.shell_bank,
            &self.bridge_v_acc.phi,
            &self.bridge_h_acc.phi,
            &self.rad_l,
            &self.rad_r,
            self.room.fdn(),
            &self.fdn_modes,
            512,
            self.sample_rate_hz,
        );
        // Scale exported FDN radiation weights by live `room_mix` so GPU wet radiation matches
        // `SubspaceFdnCoupler::step_modal_bank` identically across all `body_mic_distance` settings.
        let mix = self.room.room_mix() as f32;
        for ch in 0..tbl.fdn_channels {
            tbl.fdn_params_f32[ch * 5 + 3] *= mix;
            tbl.fdn_params_f32[ch * 5 + 4] *= mix;
        }
        tbl
    }

    /// CubeCL GPU body coprocessor layout specification for Gate G5.
    pub fn gpu_spec() -> BodyGpuSpec {
        BodyGpuSpec {
            core_modes: CORPUS_MODES as u32,
            upper_modes: 512,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        }
    }
}

fn build_fhole_cavity(
    vol_m3: f64,
    area_m2: f64,
    a0_rigid_hz: f64,
    cavity_q: f64,
    damping_scale: f64,
) -> HelmholtzCavityPort {
    const RHO_AIR: f64 = 1.204;
    const C_AIR: f64 = 343.2;
    let omega = TAU * a0_rigid_hz.clamp(45.0, 520.0);
    let l_eff = (C_AIR * C_AIR * area_m2 / (vol_m3 * omega * omega)).clamp(0.008, 0.22);
    let mass_h = RHO_AIR * l_eff / area_m2.max(1e-6);
    let r_h = (mass_h * omega / cavity_q.max(4.0)) * damping_scale;
    HelmholtzCavityPort::from_geometry(vol_m3, area_m2, l_eff, r_h)
}

fn build_studio_fdn(
    primes_48k: &[f64; BOWED_FDN_CH],
    rt60_s: f64,
    lp_cutoff_hz: f64,
    sr: f64,
) -> Result<UnitaryFdnBank, &'static str> {
    let delays: Vec<f64> = primes_48k.iter().map(|&p| p / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..BOWED_FDN_CH)
        .map(|c| rt60_s * (0.88 + 0.015 * c as f64))
        .collect();
    UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        lp_cutoff_hz.max(0.0),
        sr,
        sr.max(192_000.0),
    )
}
