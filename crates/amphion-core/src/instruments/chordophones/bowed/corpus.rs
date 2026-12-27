//! Shared coupled arched spruce/maple corpus, maple bridge hill, f-hole
//! [`HelmholtzCavityPort`], intimate studio [`UnitaryFdnBank`], and GPU table export.

use super::params::{BowedFamilyProfile, BowedPhysicalParams};
use crate::instruments::BodyGpuSpec;
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use std::f64::consts::PI;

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
    /// Intimate recital-studio unitary 16-channel FWHT FDN (`lp_cutoff_hz = 0.0`).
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
        let spec = ModalBankSpec {
            freq_hz: vec![params.corpus_b1_minus_hz; CORPUS_MODES],
            sigma_s_inv: vec![10.0; CORPUS_MODES],
            inv_mass: vec![1.0; CORPUS_MODES],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        };
        let shell_bank = ModalBank::from_spec(spec, sample_rate_hz)?;
        let cavity = build_fhole_cavity(
            profile.cavity_vol_m3,
            profile.fhole_area_m2,
            params.corpus_a0_freq_hz,
            params.corpus_damping_scale,
        );
        let fdn = build_recital_fdn(
            &profile.fdn_primes_48k,
            params.room_fdn_rt60_s,
            profile.fdn_port_angle,
            sample_rate_hz,
        )?;

        let zeros = vec![0.0; CORPUS_MODES];
        let bridge_v_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let cavity_area_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let fdn_modes: [usize; BOWED_FDN_CH] = core::array::from_fn(|c| 2 + c * 5);

        let mut corpus = Self {
            shell_bank,
            cavity,
            fdn,
            fdn_modes,
            bridge_v_acc,
            bridge_h_acc,
            cavity_area_acc,
            rad_l: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            rad_r: vec![0.0; CORPUS_MODES].into_boxed_slice(),
            sample_rate_hz,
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
        self.shell_bank.prepare(sample_rate_hz)?;
        self.cavity.prepare(sample_rate_hz)?;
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

        let cav_new = build_fhole_cavity(
            profile.cavity_vol_m3,
            profile.fhole_area_m2,
            a0_hz,
            params.corpus_damping_scale,
        );
        self.cavity.mass_h = cav_new.mass_h;
        self.cavity.k_air = cav_new.k_air;
        self.cavity.r_h = cav_new.r_h;

        let sr = self.sample_rate_hz;
        for ch in 0..BOWED_FDN_CH {
            let rt_ch = params.room_fdn_rt60_s * (0.88 + 0.015 * ch as f64);
            self.fdn.set_rt60_seconds(ch, rt_ch, sr);
        }

        // Signature low corpus modes scaled proportionally to `A_0`, `B_1^-`, `B_1^+`.
        // For higher-pitched violins (`a0_hz > 140 Hz`), include physical neck-chinrest (`~115 Hz`)
        // and fingerboard-scroll (`B_0 ~ 185 Hz`) structural modes (Bissinger 2008 / Gough 2015).
        let area_scale = (profile.cavity_vol_m3 / 0.028).powf(0.55);
        let sig_scale = (b1p / 180.0).sqrt().clamp(0.85, 2.5);
        let low_specs: [(f64, f64, f64, f64, f64); 8] = if a0_hz > 140.0 {
            [
                (a0_hz * 0.36, 30.0, 0.14, 0.001 * area_scale, 0.24),
                (a0_hz * 0.68, 28.0, 0.18, 0.003 * area_scale, 0.30),
                (a0_hz * 1.02, 26.0 * sig_scale, 0.34, 0.012 * area_scale, 0.62),
                (b1m * 0.86, 26.0 * sig_scale, 0.48, 0.010 * area_scale, 0.82),
                (b1m, 26.0 * sig_scale, 0.60, 0.016 * area_scale, 0.98),
                (b1p * 0.93, 26.0 * sig_scale, 0.60, 0.011 * area_scale, 1.04),
                (b1p, 26.0 * sig_scale, 0.64, 0.014 * area_scale, 1.10),
                (b1p * 1.24, 28.0 * sig_scale, 0.74, 0.005 * area_scale, 1.38),
            ]
        } else {
            [
                (a0_hz * 1.06, 26.0 * sig_scale, 0.22, 0.010 * area_scale, 0.32),
                (b1m * 0.85, 24.0 * sig_scale, 0.44, 0.009 * area_scale, 0.70),
                (b1m, 24.0 * sig_scale, 0.64, 0.016 * area_scale, 1.05),
                (b1m * 1.12, 26.0 * sig_scale, 0.64, 0.011 * area_scale, 1.15),
                (b1p * 0.90, 26.0 * sig_scale, 0.70, 0.011 * area_scale, 1.28),
                (b1p, 26.0 * sig_scale, 0.76, 0.014 * area_scale, 1.42),
                (b1p * 1.16, 26.0 * sig_scale, 0.90, 0.007 * area_scale, 1.78),
                (b1p * 1.35, 26.0 * sig_scale, 0.98, 0.004 * area_scale, 2.02),
            ]
        };

        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);
        self.cavity_area_acc.phi.fill(0.0);

        for (k, &(hz, sig, br, area, rad)) in low_specs.iter().enumerate() {
            self.shell_bank.freq_hz[k] = hz;
            self.shell_bank.sigma_s_inv[k] = sig * params.corpus_damping_scale;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            self.bridge_v_acc.phi[k] = sign * br;
            self.bridge_h_acc.phi[k] = 0.38 * br;
            self.cavity_area_acc.phi[k] = area;
            self.rad_l[k] = rad * (1.0 + 0.05 * sign);
            self.rad_r[k] = rad * (1.0 - 0.05 * sign);
        }

        // Continuous Skudrzyk arched spruce/maple shell continuum up to `corpus_f_max_hz`.
        let f_start = (b1p * 1.48).max(b1p + 60.0);
        let f_end = profile.corpus_f_max_hz;
        let rem = (CORPUS_MODES - low_specs.len()) as f64;
        for idx in low_specs.len()..CORPUS_MODES {
            let u = (idx - low_specs.len()) as f64 / (rem - 1.0).max(1.0);
            let jitter = 1.0 + 0.016 * ((idx as f64 * 1.618_033_988_7) * PI).sin();
            let hz = (f_start * (f_end / f_start).powf(u) * jitter).min(f_end * 1.04);
            self.shell_bank.freq_hz[idx] = hz;

            let skudrzyk = (hz / profile.continuum_ref_hz).sqrt().clamp(1.0, 8.5);
            let chest = (-0.5 * ((hz / profile.chest_center_hz).ln() / 0.48).powi(2)).exp();
            let bridge_hill = (-0.5 * ((hz / bh_hz).ln() / 0.52).powi(2)).exp();
            let upper_air = ((hz - profile.upper_air_start_hz) / (0.75 * profile.upper_air_start_hz))
                .clamp(0.0, 1.0);
            let bridge_lp = 1.0 / (1.0 + (hz / (bh_hz * 1.95)).powi(2)).sqrt();
            let plate_lp = 1.0 / (1.0 + (hz / profile.plate_lp_hz).powi(2)).powf(0.55);

            let q_base = if hz < bh_hz * 0.55 {
                4.2
            } else if hz < bh_hz * 1.75 {
                4.4 + 0.9 * bridge_hill
            } else {
                4.2
            };
            let sigma = (PI * hz / q_base) * params.corpus_damping_scale;
            self.shell_bank.sigma_s_inv[idx] = sigma.clamp(42.0, 7_000.0);

            let phase = (idx as f64 * 2.399_963_229_7).sin();
            let phase_h = (idx as f64 * 1.732_050_807_5).cos();
            // Energy-isometric coherent-plate scaling eliminates deep inter-modal comb valleys
            // while keeping calibrated concert level and smooth arched-plate phase response.
            let br_env = (0.34
                + 0.22 * chest
                + 0.44 * bridge_hill * params.corpus_bridge_hill_gain.sqrt())
                * bridge_lp
                + 0.14 * upper_air * params.corpus_upper_sheen_gain.sqrt();
            let br_v = (skudrzyk * br_env)
                * (0.88 + 0.12 * phase.abs())
                * if idx % 2 == 0 { 1.0 } else { -1.0 };
            self.bridge_v_acc.phi[idx] = br_v;
            self.bridge_h_acc.phi[idx] = 0.34 * br_v * phase_h;
            self.cavity_area_acc.phi[idx] = 0.0;

            let rad_env = (0.42
                + 0.24 * chest
                + 0.55 * bridge_hill * params.corpus_bridge_hill_gain)
                * plate_lp
                + 0.28 * upper_air * params.corpus_upper_sheen_gain;
            let rad_amp = (skudrzyk * rad_env) * if idx % 2 == 0 { 1.0 } else { -1.0 };
            let pan = 0.08 * ((idx as f64 * 1.17).sin());
            self.rad_l[idx] = rad_amp * (1.0 + pan);
            self.rad_r[idx] = rad_amp * (1.0 - pan);
        }

        let mut fdn_rad_sq = 0.0_f64;
        for &m in &self.fdn_modes {
            fdn_rad_sq += 0.5 * (self.rad_l[m] * self.rad_l[m] + self.rad_r[m] * self.rad_r[m]);
        }
        // Physical radiation-impedance conversion from unit-energy FDN port velocity to
        // acoustic pressure matching the 16 coupled corpus shell modes (~-22 dB studio tail at wet=0.16).
        self.fdn_rad_scale = 88.0 * fdn_rad_sq.sqrt().max(1.0);
        let _ = self.shell_bank.prepare(self.sample_rate_hz);
        self.bridge_v_acc.eff_inv_mass = self.bridge_v_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_h_acc.eff_inv_mass = self.bridge_h_acc.phi.iter().map(|v| v * v).sum();
        self.cavity_area_acc.eff_inv_mass = self.cavity_area_acc.phi[..8].iter().map(|v| v * v).sum();
        self.bridge_v_acc.window = 0..self.shell_bank.padded_len;
        self.bridge_h_acc.window = 0..self.shell_bank.padded_len;
        self.cavity_area_acc.window = 0..8;
    }

    /// Advances the coupled corpus shell + f-hole Helmholtz cavity port by `dt`.
    pub fn step_body_and_cavity(&mut self, dt: f64) -> f64 {
        DiracJunction::step_pneumatic_cavity_port(
            &mut self.cavity,
            &mut self.shell_bank,
            &self.cavity_area_acc,
            None,
            dt,
        )
    }

    /// Advances the 2-way Givens-coupled studio unitary FDN in O(16) time.
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        let mut e_head_before = 0.0_f64;
        let mut idxs = [0_usize; BOWED_FDN_CH];
        for ch in 0..BOWED_FDN_CH {
            let idx = self.fdn.offsets[ch] + self.fdn.ptrs[ch];
            idxs[ch] = idx;
            let s = self.fdn.buf[idx];
            let pm = self.shell_bank.p[self.fdn_modes[ch]];
            e_head_before += 0.5 * (s * s + pm * pm);
        }
        let lr = self
            .fdn
            .step_coupled_modal(&mut self.shell_bank.p, &self.fdn_modes);
        let mut e_head_after = 0.0_f64;
        for ch in 0..BOWED_FDN_CH {
            let s = self.fdn.buf[idxs[ch]];
            let pm = self.shell_bank.p[self.fdn_modes[ch]];
            e_head_after += 0.5 * (s * s + pm * pm);
        }
        (lr, (e_head_before - e_head_after).max(0.0))
    }

    /// Evaluates radiated stereo acoustic pressure from shell modal velocities + f-hole + FDN.
    pub fn radiate_stereo(
        &self,
        p_cav_mid: f64,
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
        let cav_rad = -self.cav_rad_scale * params.cavity_rad_mix * p_cav_mid;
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

    /// Stored FDN room acoustic energy (J).
    pub fn fdn_energy_j(&self) -> f64 {
        self.fdn.hamiltonian_energy_j()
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
    a0_hz: f64,
    damping_scale: f64,
) -> HelmholtzCavityPort {
    const RHO_AIR: f64 = 1.204;
    const C_AIR: f64 = 343.2;
    let omega = 2.0 * PI * a0_hz.clamp(45.0, 420.0);
    let l_eff = (C_AIR * C_AIR * area_m2 / (vol_m3 * omega * omega)).clamp(0.008, 0.16);
    let mass_h = RHO_AIR * l_eff / area_m2;
    let r_h = (mass_h * omega / 14.0) * damping_scale;
    HelmholtzCavityPort::from_geometry(vol_m3, area_m2, l_eff, r_h)
}

fn build_recital_fdn(
    primes_48k: &[f64; BOWED_FDN_CH],
    rt60_s: f64,
    port_angle: f64,
    sr: f64,
) -> Result<UnitaryFdnBank, &'static str> {
    let delays: Vec<f64> = primes_48k.iter().map(|&p| p / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..BOWED_FDN_CH)
        .map(|c| rt60_s * (0.88 + 0.015 * c as f64))
        .collect();
    let mut fdn = UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &rt60s, 0.0, sr, 96_000.0)?;
    let angle = port_angle * (48_000.0 / sr).sqrt();
    for ch in 0..BOWED_FDN_CH {
        fdn.set_port_angle(ch, angle);
    }
    Ok(fdn)
}
