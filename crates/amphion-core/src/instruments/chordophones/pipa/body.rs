//! Sealed pear-shaped hardwood back + Wutong (`梧桐`) Pipa soundboard (`128` modes) +
//! pneumatic closed-cavity air-spring stiffening (`无音孔封闭箱体`, zero soundhole!) +
//! glued `复手` bridge access + close-mic studio `SubspaceFdnCoupler` (`Fwht16`, strict dry at `0.0`).

use super::params::PipaPhysicalParams;
use crate::math::simd;
use crate::phs::{
    FdnMixerKind, ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem,
    PrimitiveUsageCounters, SubspaceFdnCoupler, UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::{E, PI, TAU};

/// Orthotropic Wutong soundboard modes (SIMD-aligned multiple of 8, `CpuSimdNative`).
pub const PIPA_TOP_MODES: usize = 128;
/// Close-mic studio FDN channels (`Fwht16`).
pub const PIPA_FDN_CH: usize = 16;
const LOW_TOP_MODES: usize = 8;
const PIPA_FDN_SUBSPACE_MODES: usize = 64;
const BASE_FDN_PORT_ANGLE: f64 = 0.030;
const PIPA_FDN_LP_HZ: f64 = 5_800.0;
const PIPA_FDN_PRIMES_48K: [f64; PIPA_FDN_CH] = [
    263.0, 311.0, 367.0, 421.0, 479.0, 541.0, 599.0, 653.0, 719.0, 773.0, 839.0, 907.0, 977.0,
    1049.0, 1117.0, 1171.0,
];

/// Coupled sealed-box Wutong soundboard and close-mic studio FDN for [`super::Pipa`].
#[derive(Clone, Debug)]
pub struct PipaBody {
    /// 128-mode Wutong top plate stiffened by sealed pear-wood internal air spring (`PrewarpedCayley`).
    pub top_bank: ModalBank,
    /// Close-mic studio `Fwht16` FDN with strict true-dry decoupling (`room_mix == 0.0`).
    pub room: SubspaceFdnCoupler,
    /// Glued `复手` vertical bridge-plunge access into `top_bank`.
    pub bridge_v_acc: ModalAccess,
    /// Glued `复手` horizontal bridge-rocking access into `top_bank`.
    pub bridge_h_acc: ModalAccess,
    /// Left finite-distance acoustic radiation weights across `top_bank`.
    pub rad_l: Box<[f64]>,
    /// Right finite-distance acoustic radiation weights across `top_bank`.
    pub rad_r: Box<[f64]>,
    sample_rate_hz: f64,
    simd_level: Level,
}

impl PipaBody {
    /// Constructs a sealed pear-shaped concert Pipa resonator from `params` at `sample_rate_hz`.
    pub fn new(params: &PipaPhysicalParams, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let top_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![params.body_t1_freq_hz; PIPA_TOP_MODES],
                sigma_s_inv: vec![24.0; PIPA_TOP_MODES],
                inv_mass: vec![1.0; PIPA_TOP_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let fdn = build_studio_fdn(params.room_rt60_s, sample_rate_hz)?;
        let mut room = SubspaceFdnCoupler::partitioned_zero_mean(
            fdn,
            0..PIPA_FDN_SUBSPACE_MODES,
            top_bank.padded_len,
            BASE_FDN_PORT_ANGLE,
            1.0,
            sample_rate_hz,
        )?;
        room.set_room_mix(1.0);

        let zt = vec![0.0; PIPA_TOP_MODES];
        let mut body = Self {
            bridge_v_acc: ModalAccess::from_normalized(&zt, top_bank.padded_len),
            bridge_h_acc: ModalAccess::from_normalized(&zt, top_bank.padded_len),
            top_bank,
            room,
            rad_l: vec![0.0; PIPA_TOP_MODES].into_boxed_slice(),
            rad_r: vec![0.0; PIPA_TOP_MODES].into_boxed_slice(),
            sample_rate_hz,
            simd_level: Level::new(),
        };
        body.apply_params(params, 1.0, 1.0);
        Ok(body)
    }

    /// Re-discretizes Wutong soundboard and studio FDN without heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.top_bank.prepare(sample_rate_hz)?;
        self.room.prepare(sample_rate_hz)?;
        Ok(())
    }

    /// Clears dynamic state across soundboard and studio FDN.
    pub fn reset(&mut self) {
        self.top_bank.reset();
        self.room.reset();
    }

    /// Rebuilds sealed-cavity-stiffened Wutong modes, `复手` bridge access, and studio FDN.
    pub fn apply_params(&mut self, params: &PipaPhysicalParams, size_scale: f64, room_mix: f64) {
        const RHO_AIR: f64 = 1.204;
        const C_AIR: f64 = 343.2;
        const MIC_DIST_M: f64 = 0.52;

        let inv_sz = (1.0 / size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let t1_plate_hz = params.body_t1_freq_hz * inv_sz;
        let q_base = params.body_q_factor.clamp(3.0, 20.0);
        let m_top = params.body_top_mass_kg.max(0.03);
        let inv_sqrt_m = 1.0 / m_top.sqrt();
        // Sealed pear-wood cavity pneumatic stiffness `K_air = rho * c^2 / V_0` (zero soundhole!):
        // stiffens monopole modes via Rayleigh-Ritz closed-box air compliance `Delta w^2 = K_air * A_k^2 / m_k`,
        // naturally placing the Pipa's signature dry resonant peak right in `450..850 Hz` while
        // strongly high-passing frequencies below `350 Hz` (`-30..-55 dB` matching live Pipa).
        let v_cav = (params.body_cavity_volume_m3 * size_scale.powi(3)).clamp(1.5e-3, 1.2e-2);
        let k_air = RHO_AIR * C_AIR * C_AIR / v_cav;
        let dist_gain = 0.65 / MIC_DIST_M;

        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);

        // 1. Low-order Wutong soundboard modes (in-vacuo ratio, Q_rel, bridge_v_norm, piston_area_m2, rad_w)
        //    Coupled with sealed pear-wood cavity air spring: monopole modes lift strongly into 450..900 Hz.
        let low_top: [(f64, f64, f64, f64, f64); LOW_TOP_MODES] = [
            (0.86, 1.00, 1.04, 0.022, 1.35), // T(1,1) air-stiffened main Wutong monopole (~470-550 Hz!)
            (1.18, 0.94, 0.90, 0.008, 1.65), // T(2,1) longitudinal pear-body dipole (~560-660 Hz)
            (1.48, 0.90, 0.84, 0.004, 1.72), // T(1,2) cross-bout bright mode (~680-780 Hz)
            (1.82, 0.86, 0.78, 0.002, 1.60), // T(3,1) nasal woody upper body (~820-920 Hz)
            (2.20, 0.84, 0.72, 0.001, 1.48), // T(2,2) crisp ~1.0 kHz pearl resonance
            (2.62, 0.82, 0.66, 0.000, 1.42), // T(3,2) ~1.2 kHz upper-mid projection
            (3.08, 0.80, 0.60, 0.000, 1.32), // T(4,1) ~1.4 kHz fret-loaded Wutong mode
            (3.60, 0.78, 0.54, 0.000, 1.20), // T(4,2) smooth handoff into continuum
        ];

        for (k, &(ratio, q_rel, br_norm, area_m2, rad_w)) in low_top.iter().enumerate() {
            let f_plate = t1_plate_hz * ratio;
            let w_plate_sq = (TAU * f_plate).powi(2);
            let w_air_sq = k_air * (area_m2 * area_m2) / m_top;
            let hz = ((w_plate_sq + w_air_sq).sqrt() / TAU).clamp(220.0, 14_000.0);
            self.top_bank.freq_hz[k] = hz;
            let sig = PI * hz / (q_base * q_rel).max(2.8);
            self.top_bank.sigma_s_inv[k] = sig.clamp(16.0, 6_000.0);

            let sign_h = if k % 2 == 0 { 1.0 } else { -1.0 };
            let br_v = br_norm * inv_sqrt_m;
            self.bridge_v_acc.phi[k] = br_v;
            self.bridge_h_acc.phi[k] = 0.34 * br_v * sign_h;

            let rad_amp = dist_gain * rad_w * inv_sqrt_m;
            let pan = 0.07 * sign_h;
            self.rad_l[k] = rad_amp * (1.0 + pan);
            self.rad_r[k] = rad_amp * (1.0 - pan);
        }

        // 2. Continuous orthotropic Wutong soundboard continuum (`~1.6 kHz .. 14.5 kHz`).
        let f_start = (self.top_bank.freq_hz[LOW_TOP_MODES - 1] * 1.12).max(1_350.0);
        let f_end = 14_500.0_f64;
        let rem = (PIPA_TOP_MODES - LOW_TOP_MODES) as f64;
        let log_step = (f_end / f_start).ln() / (rem - 1.0).max(1.0);
        let dens_norm = log_step.powf(0.25);
        let hf_fc = params.body_hf_rolloff_hz.max(1_800.0);

        for idx in LOW_TOP_MODES..PIPA_TOP_MODES {
            let u = (idx - LOW_TOP_MODES) as f64 / (rem - 1.0).max(1.0);
            let jitter = 1.0 + 0.015 * ((idx as f64 * 1.618_033_988_7) * PI).sin();
            let hz = (f_start * (f_end / f_start).powf(u) * jitter).min(15_200.0);
            self.top_bank.freq_hz[idx] = hz;

            let q_wood = (q_base * 0.90 / (1.0 + 0.25 * (hz / 3_000.0).powf(0.55))).max(3.5);
            self.top_bank.sigma_s_inv[idx] = (PI * hz / q_wood).clamp(35.0, 11_000.0);

            let wood_lp = 1.0 / (1.0 + (hz / hf_fc).powi(2)).powf(0.58);
            let bridge_lp = 1.0 / (1.0 + (hz / 9_000.0).powi(2)).powf(0.22);
            let coinc = (1.0 + (hz / 2_400.0).powi(2)).powf(0.42);
            let rad_hf = ((hz / f_start).powf(0.72) * coinc).clamp(1.0, 22.0);

            let sgn = if (idx as f64 * 2.399_963_229_7).sin() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let amp_var = 0.88 + 0.18 * (idx as f64 * E).cos().abs();

            let br_v = sgn * 0.56 * dens_norm * bridge_lp * amp_var * inv_sqrt_m;
            self.bridge_v_acc.phi[idx] = br_v;
            self.bridge_h_acc.phi[idx] = 0.32 * br_v * (idx as f64 * 1.732_050_8).cos();

            let rad_amp = sgn * dist_gain * 1.48 * dens_norm * rad_hf * wood_lp * amp_var * inv_sqrt_m;
            let pan = 0.14 * (idx as f64 * 1.29).sin();
            self.rad_l[idx] = rad_amp * (1.0 + pan);
            self.rad_r[idx] = rad_amp * (1.0 - pan);
        }

        let mut fdn_rad_sq = 0.0_f64;
        for m in (0..PIPA_FDN_SUBSPACE_MODES).step_by(4) {
            fdn_rad_sq += 0.5 * (self.rad_l[m] * self.rad_l[m] + self.rad_r[m] * self.rad_r[m]);
        }
        let fdn_rad_scale = 1.4 * fdn_rad_sq.sqrt().max(0.2);
        let norm = 1.0 / (PIPA_FDN_CH as f64).sqrt();
        let mut fdn_phi = [BASE_FDN_PORT_ANGLE; PIPA_FDN_CH];
        let mut fdn_rl = [0.0_f64; PIPA_FDN_CH];
        let mut fdn_rr = [0.0_f64; PIPA_FDN_CH];
        for ch in 0..PIPA_FDN_CH {
            fdn_phi[ch] = BASE_FDN_PORT_ANGLE;
            self.room.set_channel_rt60_seconds(
                ch,
                (params.room_rt60_s * (0.88 + 0.015 * ch as f64)).clamp(0.06, 0.70),
            );
            let sign = if ch % 4 < 2 { 1.0 } else { -1.0 };
            if ch % 2 == 0 {
                fdn_rl[ch] = norm * sign * fdn_rad_scale;
            } else {
                fdn_rr[ch] = norm * sign * fdn_rad_scale;
            }
        }
        self.room.set_port_angles(&fdn_phi);
        self.room.set_radiation_weights(&fdn_rl, &fdn_rr);
        self.room.set_room_mix(room_mix);

        self.finalize_caches();
    }

    fn finalize_caches(&mut self) {
        let _ = self.top_bank.prepare(self.sample_rate_hz);
        for k in 0..self.top_bank.padded_len {
            if self.top_bank.omega_prewarped[k] <= 0.0 {
                self.bridge_v_acc.phi[k] = 0.0;
                self.bridge_h_acc.phi[k] = 0.0;
            }
        }
        self.bridge_v_acc.eff_inv_mass = self.bridge_v_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_h_acc.eff_inv_mass = self.bridge_h_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_v_acc.window = 0..self.top_bank.padded_len;
        self.bridge_h_acc.window = 0..self.top_bank.padded_len;
    }

    /// Advances the Wutong soundboard (`PrewarpedCayley`) with exact analytical dissipation.
    #[inline]
    pub fn step_plate_with_diss(&mut self) -> f64 {
        self.top_bank.step_exact_simd_with_dissipation(None)
    }

    /// Advances the studio `Fwht16` FDN (strictly decoupled at `room_mix == 0.0`).
    #[inline]
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        self.room.step_modal_bank(&mut self.top_bank)
    }

    /// Projects stereo Wutong soundboard + studio FDN acoustic radiation.
    #[inline]
    pub fn radiate_stereo(&self, fdn_lr: (f64, f64)) -> (f64, f64) {
        let p = &self.top_bank.p[..PIPA_TOP_MODES];
        let rad_l = simd::dot_f64(self.simd_level, &self.rad_l, p) + fdn_lr.0;
        let rad_r = simd::dot_f64(self.simd_level, &self.rad_r, p) + fdn_lr.1;
        (rad_l, rad_r)
    }

    /// Enables or disables lossless audit mode across Wutong plate and studio FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.top_bank.set_lossless_audit(enabled);
        self.room.set_lossless_audit(enabled);
    }

    /// Stored linear energy in the Wutong soundboard (`J`).
    #[inline]
    pub fn plate_energy_j(&self) -> f64 {
        self.top_bank.hamiltonian_energy_j()
    }

    /// Stored wave energy in the studio FDN (`J`; strictly `0.0` at `room_mix == 0.0`).
    #[inline]
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.hamiltonian_energy_j()
    }

    /// Gate G9 primitive usage counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.top_bank.usage_counters();
        c.merge(self.room.usage_counters());
        c
    }
}

fn build_studio_fdn(rt60_s: f64, sr_hz: f64) -> Result<UnitaryFdnBank, &'static str> {
    let delays: Vec<f64> = PIPA_FDN_PRIMES_48K.iter().map(|&s| s / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..PIPA_FDN_CH)
        .map(|ch| (rt60_s * (0.88 + 0.015 * ch as f64)).clamp(0.06, 0.70))
        .collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        0.0,
        sr_hz,
        96_000.0_f64.max(sr_hz),
    )?;
    fdn.set_lp_cutoff_hz(PIPA_FDN_LP_HZ, sr_hz);
    Ok(fdn)
}
