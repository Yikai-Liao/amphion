//! Coupled 1.63 m arched Paulownia (`泡桐`) Guzheng soundboard (`128` modes) + bottom
//! Helmholtz soundholes (`HelmholtzCavityPort`) + 3 spatial `雁柱` bridge zones
//! (bass / mid / treble) + close-mic studio `SubspaceFdnCoupler` (`Fwht16`, strict dry at `0.0`).

use super::params::GuzhengPhysicalParams;
use crate::math::simd;
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, SubspaceFdnCoupler,
    UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::{E, PI, TAU};

/// Orthotropic arched Paulownia soundboard modes (SIMD-aligned multiple of 8, `CpuSimdNative`).
pub const GUZHENG_TOP_MODES: usize = 128;
/// Spatial `雁柱` bridge zones along the 1.63 m soundboard (7 strings per zone -> 8-port Schur).
pub const GUZHENG_BRIDGE_ZONES: usize = 3;
/// Close-mic studio FDN channels (`Fwht16`).
pub const GUZHENG_FDN_CH: usize = 16;
const LOW_TOP_MODES: usize = 8;
const GUZHENG_FDN_SUBSPACE_MODES: usize = 64;
const BASE_FDN_PORT_ANGLE: f64 = 0.032;
const GUZHENG_FDN_LP_HZ: f64 = 5_200.0;
const GUZHENG_FDN_PRIMES_48K: [f64; GUZHENG_FDN_CH] = [
    271.0, 317.0, 373.0, 431.0, 487.0, 547.0, 607.0, 661.0, 727.0, 787.0, 853.0, 919.0, 991.0,
    1061.0, 1123.0, 1181.0,
];

/// Coupled arched Paulownia soundboard, bottom Helmholtz soundholes, and close-mic studio FDN.
#[derive(Clone, Debug)]
pub struct GuzhengBody {
    /// 128-mode arched Paulownia top plate (`PrewarpedCayley`).
    pub top_bank: ModalBank,
    /// Bottom oval/rectangular soundholes (`A_0 ~ 82..98 Hz`).
    pub cavity: HelmholtzCavityPort,
    /// Close-mic studio `Fwht16` FDN with strict true-dry decoupling (`room_mix == 0.0`).
    pub room: SubspaceFdnCoupler,
    /// Vertical `雁柱` bridge accesses across `[bass, mid, treble]` zones along the 1.63 m arch.
    pub bridge_v_acc: [ModalAccess; GUZHENG_BRIDGE_ZONES],
    /// Horizontal rocking `雁柱` bridge accesses across `[bass, mid, treble]` zones.
    pub bridge_h_acc: [ModalAccess; GUZHENG_BRIDGE_ZONES],
    /// Effective Paulownia monopole piston area access (`m^2 / sqrt(kg)`) for Helmholtz coupling.
    pub top_area_acc: ModalAccess,
    /// Left finite-distance acoustic radiation weights across `top_bank`.
    pub rad_l: Box<[f64]>,
    /// Right finite-distance acoustic radiation weights across `top_bank`.
    pub rad_r: Box<[f64]>,
    cav_rad_scale: f64,
    sample_rate_hz: f64,
    simd_level: Level,
}

impl GuzhengBody {
    /// Constructs a concert 1.63 m Paulownia Guzheng soundbox from `params` at `sample_rate_hz`.
    pub fn new(params: &GuzhengPhysicalParams, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let top_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![params.body_t1_freq_hz; GUZHENG_TOP_MODES],
                sigma_s_inv: vec![12.0; GUZHENG_TOP_MODES],
                inv_mass: vec![1.0; GUZHENG_TOP_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let cavity = build_guzheng_cavity(params.body_a0_freq_hz, params.body_q_factor);
        let fdn = build_studio_fdn(params.room_rt60_s, sample_rate_hz)?;
        let mut room = SubspaceFdnCoupler::partitioned_zero_mean(
            fdn,
            0..GUZHENG_FDN_SUBSPACE_MODES,
            top_bank.padded_len,
            BASE_FDN_PORT_ANGLE,
            1.0,
            sample_rate_hz,
        )?;
        room.set_room_mix(1.0);

        let zt = vec![0.0; GUZHENG_TOP_MODES];
        let mut body = Self {
            bridge_v_acc: core::array::from_fn(|_| {
                ModalAccess::from_normalized(&zt, top_bank.padded_len)
            }),
            bridge_h_acc: core::array::from_fn(|_| {
                ModalAccess::from_normalized(&zt, top_bank.padded_len)
            }),
            top_area_acc: ModalAccess::from_normalized(&zt, top_bank.padded_len),
            top_bank,
            cavity,
            room,
            rad_l: vec![0.0; GUZHENG_TOP_MODES].into_boxed_slice(),
            rad_r: vec![0.0; GUZHENG_TOP_MODES].into_boxed_slice(),
            cav_rad_scale: 8.0,
            sample_rate_hz,
            simd_level: Level::new(),
        };
        body.apply_params(params, 1.0, 1.0);
        Ok(body)
    }

    /// Re-discretizes top plate, Helmholtz cavity, and studio FDN without heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.top_bank.prepare(sample_rate_hz)?;
        self.cavity.prepare(sample_rate_hz)?;
        self.room.prepare(sample_rate_hz)?;
        Ok(())
    }

    /// Clears dynamic state across Paulownia plate, cavity, and studio FDN.
    pub fn reset(&mut self) {
        self.top_bank.reset();
        self.cavity.reset();
        self.room.reset();
    }

    /// Rebuilds Paulownia top-plate modes, 3 spatial bridge zone accesses, cavity, and studio FDN.
    pub fn apply_params(
        &mut self,
        params: &GuzhengPhysicalParams,
        size_scale: f64,
        room_mix: f64,
    ) {
        const RHO_AIR: f64 = 1.204;
        const C_AIR: f64 = 343.2;
        // Concert 1.63 m × 0.34 m × 0.085 m hollow Guzheng soundbox internal air volume (~38 L).
        const CAVITY_VOL_M3: f64 = 0.038;

        let inv_sz = (1.0 / size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let a0_hz = params.body_a0_freq_hz * inv_sz;
        let t1_hz = params.body_t1_freq_hz * inv_sz;
        let q_base = params.body_q_factor.clamp(4.0, 26.0);
        let inv_sqrt_m = 1.0 / params.body_top_mass_kg.max(0.06).sqrt();
        let r_mic = params.body_mic_distance_m.clamp(0.25, 2.0);
        let dist_gain = 0.60 / r_mic;

        for z in 0..GUZHENG_BRIDGE_ZONES {
            self.bridge_v_acc[z].phi.fill(0.0);
            self.bridge_h_acc[z].phi.fill(0.0);
        }
        self.top_area_acc.phi.fill(0.0);

        let w_a0 = TAU * a0_hz;
        let mut c_plates_dyn = 0.0_f64;

        // 1. Low-order arched Paulownia top-plate modes (~148..880 Hz):
        //    (freq_ratio, Q_rel, [bass_z, mid_z, treb_z], piston_area_m2, rad_shape)
        //    Long arched Paulownia box has warm multi-modal bloom across 180..900 Hz matching
        //    GuzhengTech99 live recordings (`180-400 Hz: -4..-9 dB`, `400-900 Hz: -1..-5 dB`).
        let low_top: [(f64, f64, [f64; 3], f64, f64); LOW_TOP_MODES] = [
            (1.00, 1.00, [1.05, 0.72, 0.34], 0.068, 0.58), // T(1,1) longitudinal arch monopole
            (1.42, 0.96, [0.88, 0.94, 0.48], 0.022, 0.95), // T(2,1) bass/mid bridge arch mode
            (1.94, 0.92, [0.64, 1.02, 0.68], 0.014, 1.35), // T(3,1) central bridge-line singing mode
            (2.48, 0.88, [0.58, 0.86, 0.82], 0.008, 1.55), // T(1,2) cross-arch breathing mode
            (3.08, 0.86, [0.52, 0.82, 0.92], 0.005, 1.75), // T(4,1) warm 450 Hz Guzheng body bloom
            (3.76, 0.84, [0.46, 0.78, 0.98], 0.003, 1.85), // T(2,2) singing 560 Hz mid-arch mode
            (4.52, 0.82, [0.40, 0.74, 1.02], 0.002, 1.70), // T(5,1) upper-mid 670 Hz bridge line
            (5.40, 0.80, [0.36, 0.68, 0.96], 0.000, 1.45), // T(3,2) handoff to Paulownia continuum
        ];

        for (k, &(ratio, q_rel, zone_w, area_m2, rad_w)) in low_top.iter().enumerate() {
            let hz = (t1_hz * ratio).clamp(60.0, 12_000.0);
            self.top_bank.freq_hz[k] = hz;
            let sig = PI * hz / (q_base * q_rel).max(3.5);
            self.top_bank.sigma_s_inv[k] = sig.clamp(8.0, 4_500.0);

            let sign_h = if k % 2 == 0 { 1.0 } else { -1.0 };
            for z in 0..GUZHENG_BRIDGE_ZONES {
                let z_gain = if z == 2 {
                    params.bridge_treble_coupling_ratio
                } else {
                    1.0
                };
                let br_v = zone_w[z] * z_gain * inv_sqrt_m;
                self.bridge_v_acc[z].phi[k] = br_v;
                self.bridge_h_acc[z].phi[k] = 0.28 * br_v * sign_h;
            }
            let phi_area = area_m2 * inv_sqrt_m;
            self.top_area_acc.phi[k] = phi_area;
            if hz > a0_hz * 1.15 && phi_area > 0.0 {
                let wk = TAU * hz;
                c_plates_dyn += (phi_area * phi_area) / (wk * wk - w_a0 * w_a0);
            }

            let kr = (TAU * hz / C_AIR) * r_mic;
            let near_field = (1.0 + 0.5 / (1.0 + kr * kr)).sqrt();
            let rad_amp = dist_gain * near_field * rad_w * inv_sqrt_m;
            // Subtle stereo spread along the 1.63 m Paulownia box.
            let pan = (0.08 / r_mic.sqrt()).min(0.16) * sign_h;
            self.rad_l[k] = rad_amp * (1.0 + pan);
            self.rad_r[k] = rad_amp * (1.0 - pan);
        }

        let t1_rad_mono = 0.5 * (self.rad_l[0] + self.rad_r[0]);
        let t1_area = self.top_area_acc.phi[0].max(1e-4);
        self.cav_rad_scale = 0.85 * (t1_rad_mono / t1_area);

        // Compensate pneumatic air spring for Paulownia top compliance so coupled A_0 hits a0_hz.
        let k_air = RHO_AIR * C_AIR * C_AIR / CAVITY_VOL_M3;
        let wall_ratio = (k_air * c_plates_dyn).clamp(0.0, 0.82);
        let a0_rigid = a0_hz * (1.0 + wall_ratio).sqrt();
        let cav_new = build_guzheng_cavity(a0_rigid, q_base);
        self.cavity.mass_h = cav_new.mass_h;
        self.cavity.k_air = cav_new.k_air;
        self.cavity.r_h = cav_new.r_h;

        // 2. Continuous orthotropic Paulownia soundboard continuum (`~820 Hz .. 13.5 kHz`).
        let f_start = (t1_hz * 5.8).max(780.0);
        let f_end = 13_500.0_f64;
        let rem = (GUZHENG_TOP_MODES - LOW_TOP_MODES) as f64;
        let log_step = (f_end / f_start).ln() / (rem - 1.0).max(1.0);
        let dens_norm = log_step.powf(0.25);
        let hf_fc = params.body_hf_rolloff_hz.max(1_400.0);

        for idx in LOW_TOP_MODES..GUZHENG_TOP_MODES {
            let u = (idx - LOW_TOP_MODES) as f64 / (rem - 1.0).max(1.0);
            let jitter = 1.0 + 0.013 * ((idx as f64 * 1.618_033_988_7) * PI).sin();
            let hz = (f_start * (f_end / f_start).powf(u) * jitter).min(14_200.0);
            self.top_bank.freq_hz[idx] = hz;

            let q_wood = (q_base * 0.92 / (1.0 + 0.28 * (hz / 2_400.0).powf(0.55))).max(4.0);
            self.top_bank.sigma_s_inv[idx] = (PI * hz / q_wood).clamp(28.0, 9_500.0);

            let wood_lp = 1.0 / (1.0 + (hz / hf_fc).powi(2)).powf(0.65);
            let bridge_lp = 1.0 / (1.0 + (hz / 7_800.0).powi(2)).powf(0.25);
            let coinc = (1.0 + (hz / 2_100.0).powi(2)).powf(0.38);
            let rad_hf = ((hz / f_start).powf(0.75) * coinc).clamp(1.0, 20.0);

            let sgn = if (idx as f64 * 2.399_963_229_7).sin() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let amp_var = 0.88 + 0.18 * (idx as f64 * E).cos().abs();
            // Spatial bridge-zone weighting: bass bridges excite lower continuum, treble bridges
            // excite upper crystalline modes cleanly.
            let zone_prof = [
                (0.95 - 0.35 * u).max(0.45),
                0.85,
                (0.75 + 0.45 * u) * params.bridge_treble_coupling_ratio,
            ];
            for (z, &zw) in zone_prof.iter().enumerate() {
                let br_v = sgn * 0.50 * dens_norm * bridge_lp * amp_var * zw * inv_sqrt_m;
                self.bridge_v_acc[z].phi[idx] = br_v;
                self.bridge_h_acc[z].phi[idx] = 0.26 * br_v * (idx as f64 * 1.732_050_8).cos();
            }
            self.top_area_acc.phi[idx] = 0.0;

            let rad_amp = sgn * dist_gain * 1.35 * dens_norm * rad_hf * wood_lp * amp_var * inv_sqrt_m;
            // Subtle stereo width across the soundboard (bass slightly left, treble slightly right).
            let pan = (0.16 / r_mic.sqrt()).min(0.26) * (idx as f64 * 1.29).sin();
            self.rad_l[idx] = rad_amp * (1.0 + pan);
            self.rad_r[idx] = rad_amp * (1.0 - pan);
        }

        // Studio FDN scaling derived strictly from Paulownia radiation impedance & Sabine RT60.
        let mut fdn_rad_sq = 0.0_f64;
        for m in (0..GUZHENG_FDN_SUBSPACE_MODES).step_by(4) {
            fdn_rad_sq += 0.5 * (self.rad_l[m] * self.rad_l[m] + self.rad_r[m] * self.rad_r[m]);
        }
        let fdn_rad_scale = 1.6 * fdn_rad_sq.sqrt().max(0.2);
        let norm = 1.0 / (GUZHENG_FDN_CH as f64).sqrt();
        let mut fdn_phi = [BASE_FDN_PORT_ANGLE; GUZHENG_FDN_CH];
        let mut fdn_rl = [0.0_f64; GUZHENG_FDN_CH];
        let mut fdn_rr = [0.0_f64; GUZHENG_FDN_CH];
        for ch in 0..GUZHENG_FDN_CH {
            fdn_phi[ch] = BASE_FDN_PORT_ANGLE;
            self.room.set_channel_rt60_seconds(
                ch,
                (params.room_rt60_s * (0.88 + 0.015 * ch as f64)).clamp(0.08, 0.85),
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
                for z in 0..GUZHENG_BRIDGE_ZONES {
                    self.bridge_v_acc[z].phi[k] = 0.0;
                    self.bridge_h_acc[z].phi[k] = 0.0;
                }
                self.top_area_acc.phi[k] = 0.0;
            }
        }
        for z in 0..GUZHENG_BRIDGE_ZONES {
            self.bridge_v_acc[z].eff_inv_mass =
                self.bridge_v_acc[z].phi.iter().map(|v| v * v).sum();
            self.bridge_h_acc[z].eff_inv_mass =
                self.bridge_h_acc[z].phi.iter().map(|v| v * v).sum();
            self.bridge_v_acc[z].window = 0..self.top_bank.padded_len;
            self.bridge_h_acc[z].window = 0..self.top_bank.padded_len;
        }
        self.top_area_acc.eff_inv_mass = self.top_area_acc.phi[..LOW_TOP_MODES]
            .iter()
            .map(|v| v * v)
            .sum();
        self.top_area_acc.window = 0..LOW_TOP_MODES;
    }

    /// Advances the coupled Paulownia top plate + bottom Helmholtz soundholes.
    #[inline]
    pub fn step_plate_and_cavity_with_diss(&mut self, dt: f64) -> (f64, f64) {
        let u_h_prev = self.cavity.p_h / self.cavity.mass_h;
        let (_p_cav, diss) = DiracJunction::step_pneumatic_cavity_port_with_dissipation(
            &mut self.cavity,
            &mut self.top_bank,
            &self.top_area_acc,
            None,
            dt,
        );
        let u_h_next = self.cavity.p_h / self.cavity.mass_h;
        (0.5 * (u_h_prev + u_h_next), diss)
    }

    /// Advances the studio `Fwht16` FDN (strictly bypassed when `room_mix == 0.0`).
    #[inline]
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        self.room.step_modal_bank(&mut self.top_bank)
    }

    /// Projects stereo soundboard + bottom-soundhole + studio FDN acoustic radiation.
    #[inline]
    pub fn radiate_stereo(&self, u_h_mid: f64, fdn_lr: (f64, f64)) -> (f64, f64) {
        let p = &self.top_bank.p[..GUZHENG_TOP_MODES];
        let mut rad_l = simd::dot_f64(self.simd_level, &self.rad_l, p);
        let mut rad_r = simd::dot_f64(self.simd_level, &self.rad_r, p);
        let cav = -self.cav_rad_scale * u_h_mid;
        rad_l += cav + fdn_lr.0;
        rad_r += cav + fdn_lr.1;
        (rad_l, rad_r)
    }

    /// Enables or disables lossless audit mode across plate, cavity, and studio FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.top_bank.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        self.room.set_lossless_audit(enabled);
    }

    /// Stored linear energy across Paulownia plate and coupled Helmholtz cavity (`J`).
    #[inline]
    pub fn plate_and_cavity_energy_j(&self) -> f64 {
        let v_top = self.top_bank.current_port_displacement(&self.top_area_acc);
        self.top_bank.hamiltonian_energy_j()
            + self.cavity.kinetic_energy_j()
            + self.cavity.coupled_potential_energy_j(v_top)
    }

    /// Stored wave energy in the studio FDN (`J`; strictly `0.0` at `room_mix == 0.0`).
    #[inline]
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.hamiltonian_energy_j()
    }

    /// Gate G9 primitive usage counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.top_bank.usage_counters();
        c.merge(self.cavity.usage_counters());
        c.merge(self.room.usage_counters());
        c
    }
}

fn build_guzheng_cavity(a0_hz: f64, q_factor: f64) -> HelmholtzCavityPort {
    const RHO_AIR: f64 = 1.204;
    const C_AIR: f64 = 343.2;
    const CAVITY_VOL_M3: f64 = 0.038;
    let k_air = RHO_AIR * C_AIR * C_AIR / CAVITY_VOL_M3;
    let w0 = TAU * a0_hz.clamp(55.0, 145.0);
    let mass_h = k_air / (w0 * w0);
    let q_cav = (q_factor * 0.65).clamp(4.0, 14.0);
    let r_h = w0 * mass_h / q_cav;
    HelmholtzCavityPort {
        p_h: 0.0,
        q_h: 0.0,
        mass_h,
        k_air,
        r_h,
        lossless_audit: false,
        steps_executed: 0,
    }
}

fn build_studio_fdn(rt60_s: f64, sr_hz: f64) -> Result<UnitaryFdnBank, &'static str> {
    let delays: Vec<f64> = GUZHENG_FDN_PRIMES_48K
        .iter()
        .map(|&s| s / 48_000.0)
        .collect();
    let rt60s: Vec<f64> = (0..GUZHENG_FDN_CH)
        .map(|ch| (rt60_s * (0.88 + 0.015 * ch as f64)).clamp(0.08, 0.85))
        .collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        0.0,
        sr_hz,
        96_000.0_f64.max(sr_hz),
    )?;
    fdn.set_lp_cutoff_hz(GUZHENG_FDN_LP_HZ, sr_hz);
    Ok(fdn)
}
