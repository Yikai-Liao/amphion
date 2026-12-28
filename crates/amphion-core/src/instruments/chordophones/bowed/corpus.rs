//! Shared coupled arched spruce/maple corpus, maple bridge hill, f-hole
//! [`HelmholtzCavityPort`], intimate studio [`UnitaryFdnBank`], and GPU table export.

use super::params::{BowedFamilyProfile, BowedPhysicalParams, LOW_CORPUS_MODES, LowModeAnchor};
use crate::instruments::BodyGpuSpec;
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use std::f64::consts::{E, PI, TAU};

/// Number of arched-spruce/maple corpus shell modes (multiple of `SIMD_PAD = 8`).
pub const CORPUS_MODES: usize = 128;
/// Number of unitary recital-studio FDN channels (`Fwht16`).
pub const BOWED_FDN_CH: usize = 16;

/// Coupled arched spruce/maple corpus + f-hole Helmholtz cavity + studio room FDN.
#[derive(Clone, Debug)]
pub struct BowedCorpus {
    /// Arched spruce top + maple back + bridge-hill modal shell (`PrewarpedCayley`).
    pub shell_bank: ModalBank,
    /// F-hole compressible air cavity oscillator (`A_0`).
    pub cavity: HelmholtzCavityPort,
    /// Intimate close-mic studio unitary 16-channel FWHT FDN with built-in HF air absorption.
    pub fdn: UnitaryFdnBank,
    /// Corpus mode indices coupled 2-way via Givens ports to the FDN.
    pub fdn_modes: [usize; BOWED_FDN_CH],
    /// Bridge vertical-force modal access into `shell_bank`.
    pub bridge_v_acc: ModalAccess,
    /// Bridge horizontal-rocking modal access into `shell_bank`.
    pub bridge_h_acc: ModalAccess,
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
        let fdn = build_recital_fdn(
            &profile.fdn_primes_48k,
            params.room_fdn_rt60_s,
            profile.fdn_lp_cutoff_hz,
            profile.fdn_port_angle,
            sample_rate_hz,
        )?;

        let zeros = vec![0.0; CORPUS_MODES];
        let bridge_v_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let cavity_area_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);

        let mut corpus = Self {
            shell_bank,
            cavity,
            fdn,
            fdn_modes: profile.fdn_modes,
            bridge_v_acc,
            bridge_h_acc,
            cavity_area_acc,
            rad_l: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            rad_r: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            sample_rate_hz,
            core_oversample,
            fdn_port_angle: profile.fdn_port_angle,
            cav_rad_scale: profile.cavity_rad_scale,
            fdn_rad_scale: 1.0,
        };
        corpus.apply_params(profile, params, 1.0);
        Ok(corpus)
    }

    /// Re-discretizes shell modes, cavity, and FDN for `sample_rate_hz` without allocating.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.core_oversample = if sample_rate_hz < 64_000.0 { 2 } else { 1 };
        let core_sr = sample_rate_hz * self.core_oversample as f64;
        self.shell_bank.prepare(core_sr)?;
        self.cavity.prepare(core_sr)?;
        self.fdn.prepare(sample_rate_hz)?;
        let scaled = self.fdn_port_angle * (48_000.0 / sample_rate_hz).sqrt();
        for ch in 0..BOWED_FDN_CH {
            self.fdn.set_port_angle(ch, scaled);
        }
        Ok(())
    }

    /// Clears dynamic modal, Helmholtz, and FDN state without allocating.
    pub fn reset(&mut self) {
        self.shell_bank.reset();
        self.cavity.reset();
        self.fdn.reset();
    }

    /// Rebuilds corpus eigenfrequencies, bridge-hill mobilities, radiation weights, and cavity.
    pub fn apply_params(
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

        let sr = self.sample_rate_hz;
        for ch in 0..BOWED_FDN_CH {
            let rt_ch = params.room_fdn_rt60_s * (0.88 + 0.015 * ch as f64);
            self.fdn.set_rt60_seconds(ch, rt_ch, sr);
        }

        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);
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
        let f_start = (b1p * 1.78).max(b1p + 120.0);
        let f_end = profile.corpus_f_max_hz;
        let rem = (CORPUS_MODES - LOW_CORPUS_MODES) as f64;
        let bh_width = profile.continuum_bh_width.max(0.18);
        for idx in LOW_CORPUS_MODES..CORPUS_MODES {
            let u = (idx - LOW_CORPUS_MODES) as f64 / (rem - 1.0).max(1.0);
            // Smooth non-singular 2D plate modal spacing: denser in 860..3500 Hz without
            // zero-derivative pile-up at `u = 0`.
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

            // Authentic 3D arched-shell monopole + dipole far-field radiation polarity:
            // ~2/3 monopole-aligned and ~1/3 opposite-polarity dipole modes yield genuine
            // pole-zero wood formant valleys and 2–6 dB Mathews-Kohut vibrato AM shimmer
            // without pathological local antiresonance canyons on E6 or the Bridge Hill.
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

        let mut fdn_rad_sq = 0.0_f64;
        for &m in &self.fdn_modes {
            let k = m.min(CORPUS_MODES - 1);
            fdn_rad_sq += 0.5 * (self.rad_l[k] * self.rad_l[k] + self.rad_r[k] * self.rad_r[k]);
        }
        // Physical radiation-impedance scaling for clean close-mic studio presence (~-20..-24 dB tail).
        self.fdn_rad_scale = 41.0 * fdn_rad_sq.sqrt().max(0.5);

        let core_sr = self.sample_rate_hz * self.core_oversample as f64;
        let _ = self.shell_bank.prepare(core_sr);
        self.bridge_v_acc.eff_inv_mass = self.bridge_v_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_h_acc.eff_inv_mass = self.bridge_h_acc.phi.iter().map(|v| v * v).sum();
        self.cavity_area_acc.eff_inv_mass = self.cavity_area_acc.phi[..LOW_CORPUS_MODES]
            .iter()
            .map(|v| v * v)
            .sum();
        self.bridge_v_acc.window = 0..self.shell_bank.padded_len;
        self.bridge_h_acc.window = 0..self.shell_bank.padded_len;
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

    /// Advances the 2-way Givens-coupled studio unitary FDN in O(16) time with exact LP + gain
    /// passive dissipation accounting.
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        let track_lp = !self.fdn.lossless_audit && self.fdn.lp_alpha < 0.999_999;
        let lp_w = if track_lp {
            0.5 * (1.0 - self.fdn.lp_alpha) / self.fdn.lp_alpha
        } else {
            0.0
        };
        let mut e_head_before = 0.0_f64;
        let mut idxs = [0_usize; BOWED_FDN_CH];
        for ch in 0..BOWED_FDN_CH {
            let idx = self.fdn.offsets[ch] + self.fdn.ptrs[ch];
            idxs[ch] = idx;
            let s = self.fdn.buf[idx];
            let pm = self.shell_bank.p[self.fdn_modes[ch]];
            e_head_before += 0.5 * (s * s + pm * pm);
            if track_lp {
                let lp = self.fdn.lp_state[ch];
                e_head_before += lp_w * lp * lp;
            }
        }
        let lr = self
            .fdn
            .step_coupled_modal(&mut self.shell_bank.p, &self.fdn_modes);
        let mut e_head_after = 0.0_f64;
        for ch in 0..BOWED_FDN_CH {
            let s = self.fdn.buf[idxs[ch]];
            let pm = self.shell_bank.p[self.fdn_modes[ch]];
            e_head_after += 0.5 * (s * s + pm * pm);
            if track_lp {
                let lp = self.fdn.lp_state[ch];
                e_head_after += lp_w * lp * lp;
            }
        }
        (lr, (e_head_before - e_head_after).max(0.0))
    }

    /// Evaluates radiated stereo acoustic pressure from shell modal velocities + f-hole
    /// outward volume velocity `-u_h_mid` + studio FDN.
    pub fn radiate_stereo(
        &self,
        u_h_mid: f64,
        fdn_lr: (f64, f64),
        params: &BowedPhysicalParams,
        mic_wet_scale: f64,
    ) -> (f64, f64) {
        let mut l = 0.0_f64;
        let mut r = 0.0_f64;
        for k in 0..CORPUS_MODES {
            let pk = self.shell_bank.p[k];
            l += self.rad_l[k] * pk;
            r += self.rad_r[k] * pk;
        }
        // Outward f-hole monopole volume velocity `-u_h` matches velocity-domain `rad_k * p_k`:
        // gives exact sub-A0 acoustic short-circuit, active A0 peak, and -12 dB/oct rolloff above A0.
        let cav_rad = -self.cav_rad_scale * params.cavity_rad_mix * u_h_mid;
        let wet = params.room_fdn_wet * mic_wet_scale * self.fdn_rad_scale;
        (l + cav_rad + wet * fdn_lr.0, r + cav_rad + wet * fdn_lr.1)
    }

    /// Sets lossless Hamiltonian audit mode across shell, Helmholtz cavity, and FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.shell_bank.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        self.fdn.set_lossless_audit(enabled);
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
        let mut e = self.fdn.hamiltonian_energy_j();
        if !self.fdn.lossless_audit && self.fdn.lp_alpha < 0.999_999 {
            let lp_w = 0.5 * (1.0 - self.fdn.lp_alpha) / self.fdn.lp_alpha;
            for &lp in self.fdn.lp_state.iter() {
                e += lp_w * lp * lp;
            }
        }
        e
    }

    /// Narrow-waist execution counters for Gate G9.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.shell_bank.usage_counters();
        c.merge(self.cavity.usage_counters());
        c.merge(self.fdn.usage_counters());
        c
    }

    /// Exports GPU-ready 512-mode modal body + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        ChordophoneGpuBodyTables::from_modal_and_fdn(
            &self.shell_bank,
            &self.bridge_v_acc.phi,
            &self.bridge_h_acc.phi,
            &self.rad_l,
            &self.rad_r,
            &self.fdn,
            &self.fdn_modes,
            512,
            self.sample_rate_hz,
        )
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

fn build_recital_fdn(
    primes_48k: &[f64; BOWED_FDN_CH],
    rt60_s: f64,
    lp_cutoff_hz: f64,
    port_angle: f64,
    sr: f64,
) -> Result<UnitaryFdnBank, &'static str> {
    let delays: Vec<f64> = primes_48k.iter().map(|&p| p / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..BOWED_FDN_CH)
        .map(|c| rt60_s * (0.88 + 0.015 * c as f64))
        .collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        lp_cutoff_hz.max(0.0),
        sr,
        96_000.0,
    )?;
    let angle = port_angle * (48_000.0 / sr).sqrt();
    for ch in 0..BOWED_FDN_CH {
        fdn.set_port_angle(ch, angle);
    }
    Ok(fdn)
}
