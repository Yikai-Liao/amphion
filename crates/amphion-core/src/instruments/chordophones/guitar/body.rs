//! Coupled classical guitar spruce top plate + rosewood back plate + rank-1 pneumatic
//! soundhole [`HelmholtzCavityPort`] (`A_0 ~ 98 Hz`, `T(1,1) ~ 198 Hz`, `B(1,1) ~ 248 Hz`)
//! + finite-distance 3D Rayleigh radiation + close-mic studio [`SubspaceFdnCoupler`]
//! + zero-alloc Stage-2 [`PassiveBodyBpttPreset`] support and Gate-G5 GPU table export.

use super::params::GuitarPhysicalParams;
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::{BodyGpuSpec, PassiveBodyBaseline, PassiveBodyBpttPreset};
use crate::math::simd;
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, SubspaceFdnCoupler,
    UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::{E, PI, TAU};

/// Number of orthotropic fan-braced spruce top-plate modes (multiple of `SIMD_PAD = 8`).
pub const GUITAR_TOP_MODES: usize = 128;
/// Number of rosewood back-plate modes (multiple of `SIMD_PAD = 8`).
pub const GUITAR_BACK_MODES: usize = 16;
/// Number of unitary close-mic studio FDN channels (`Fwht16`).
pub const GUITAR_FDN_CH: usize = 16;
/// Number of explicit low-order fan-braced spruce top eigenmodes (`T(1,1)..T(3,2)`).
const LOW_TOP_MODES: usize = 8;
/// Close-mic studio prime delay lengths (~5.9..22.8 ms at 48 kHz, `< Fwht16` 2048 stride).
const GUITAR_FDN_PRIMES_48K: [f64; GUITAR_FDN_CH] = [
    283.0, 337.0, 389.0, 443.0, 499.0, 557.0, 613.0, 673.0, 733.0, 797.0, 859.0, 929.0, 997.0,
    1063.0, 1129.0, 1187.0,
];
/// Number of spruce top-plate modes coupled into the studio FDN subspace (`~190..3800 Hz`,
/// matching `GUITAR_FDN_LP_HZ` and `BowedCorpus`).
const GUITAR_FDN_SUBSPACE_MODES: usize = 64;
/// Representative spruce top-plate mode indices for GPU table & Stage-2 BPTT export.
const GUITAR_FDN_MODES: [usize; GUITAR_FDN_CH] = [
    0, 1, 2, 4, 6, 8, 11, 14, 18, 22, 27, 32, 38, 45, 53, 61,
];
/// Base FDN wave-port coupling angle at 48 kHz (`rad`).
const BASE_FDN_PORT_ANGLE: f64 = 0.026;
/// Passive 1-pole HF absorption cutoff inside the close-mic studio FDN (`Hz`).
const GUITAR_FDN_LP_HZ: f64 = 3_800.0;

/// Coupled classical guitar body (spruce top + rosewood back + Helmholtz soundhole + studio FDN).
#[derive(Clone, Debug)]
pub struct GuitarBody {
    /// Orthotropic fan-braced spruce top plate (`PrewarpedCayley`).
    pub top_bank: ModalBank,
    /// Rosewood back plate coupled via the shared compressible air cavity (`PrewarpedCayley`).
    pub back_bank: ModalBank,
    /// Soundhole Helmholtz cavity oscillator (`A_0 ~ 98 Hz`).
    pub cavity: HelmholtzCavityPort,
    /// Orthogonal modal-subspace close-mic studio 16-ch FWHT FDN with true dry decoupling.
    pub room: SubspaceFdnCoupler,
    /// Representative top-plate mode indices exported to GPU tables & Stage-2 BPTT.
    pub fdn_modes: [usize; GUITAR_FDN_CH],
    /// Saddle vertical-force access into `top_bank` (`1 / sqrt(m_eff)`).
    pub bridge_v_acc: ModalAccess,
    /// Saddle horizontal-rocking access into `top_bank`.
    pub bridge_h_acc: ModalAccess,
    /// Effective spruce top-plate piston area access (`m^2 / sqrt(kg)`) for Helmholtz coupling.
    pub top_area_acc: ModalAccess,
    /// Effective rosewood back-plate piston area access (`m^2 / sqrt(kg)`) for Helmholtz coupling.
    pub back_area_acc: ModalAccess,
    /// Left stereo finite-distance 3D Rayleigh acoustic radiation weights across `top_bank`.
    pub rad_l: Box<[f64]>,
    /// Right stereo finite-distance 3D Rayleigh acoustic radiation weights across `top_bank`.
    pub rad_r: Box<[f64]>,
    /// Rosewood back-plate acoustic radiation weights.
    pub back_rad: Box<[f64]>,
    /// Monopole volume-velocity radiation scale matching `T(1,1)` top piston radiation.
    cav_rad_scale: f64,
    /// Current sample rate (`Hz`).
    sample_rate_hz: f64,
    /// Runtime SIMD level for acoustic radiation inner products.
    simd_level: Level,
    // Un-attenuated SI baseline operators (independent of live `room_mix` and Stage-2 BPTT overlay).
    si_base_sigma: Box<[f64]>,
    si_base_bv: Box<[f64]>,
    si_base_bh: Box<[f64]>,
    si_base_rad_l: Box<[f64]>,
    si_base_rad_r: Box<[f64]>,
    si_base_fdn_phi: [f64; GUITAR_FDN_CH],
    si_base_fdn_rt60_s: [f64; GUITAR_FDN_CH],
    si_base_fdn_rad_l: [f64; GUITAR_FDN_CH],
    si_base_fdn_rad_r: [f64; GUITAR_FDN_CH],
    // Pre-allocated zero-RT-alloc Stage-2 passive BPTT multiplicative operator ratios.
    bptt_active: bool,
    bptt_sigma_ratio: Box<[f64]>,
    bptt_adm_ratio: Box<[f64]>,
    bptt_rad_ratio: Box<[f64]>,
    bptt_fdn_phi_ratio: [f64; GUITAR_FDN_CH],
    bptt_fdn_rt60_ratio: [f64; GUITAR_FDN_CH],
    bptt_fdn_rad_ratio: [f64; GUITAR_FDN_CH],
}

impl GuitarBody {
    /// Builds a coupled concert classical guitar body from `params` at `sample_rate_hz`.
    pub fn new(params: &GuitarPhysicalParams, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let top_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![params.body_t1_freq_hz; GUITAR_TOP_MODES],
                sigma_s_inv: vec![12.0; GUITAR_TOP_MODES],
                inv_mass: vec![1.0; GUITAR_TOP_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let back_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![params.body_back_freq_hz; GUITAR_BACK_MODES],
                sigma_s_inv: vec![14.0; GUITAR_BACK_MODES],
                inv_mass: vec![1.0; GUITAR_BACK_MODES],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let cavity = build_guitar_cavity(params.body_a0_freq_hz, params.body_damping_scale);
        let fdn = build_studio_fdn(params.room_fdn_rt60_s, sample_rate_hz)?;
        let mut room = SubspaceFdnCoupler::partitioned_zero_mean(
            fdn,
            0..GUITAR_FDN_SUBSPACE_MODES,
            top_bank.padded_len,
            BASE_FDN_PORT_ANGLE,
            1.0,
            sample_rate_hz,
        )?;
        room.set_room_mix(1.0);

        let zt = vec![0.0; GUITAR_TOP_MODES];
        let zb = vec![0.0; GUITAR_BACK_MODES];
        let bridge_v_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let top_area_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let back_area_acc = ModalAccess::from_normalized(&zb, back_bank.padded_len);

        let mut body = Self {
            top_bank,
            back_bank,
            cavity,
            room,
            fdn_modes: GUITAR_FDN_MODES,
            bridge_v_acc,
            bridge_h_acc,
            top_area_acc,
            back_area_acc,
            rad_l: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            rad_r: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            back_rad: vec![0.0; GUITAR_BACK_MODES].into_boxed_slice(),
            cav_rad_scale: 12.0,
            sample_rate_hz,
            simd_level: Level::new(),
            si_base_sigma: vec![12.0; GUITAR_TOP_MODES].into_boxed_slice(),
            si_base_bv: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            si_base_bh: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            si_base_rad_l: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            si_base_rad_r: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            si_base_fdn_phi: [BASE_FDN_PORT_ANGLE; GUITAR_FDN_CH],
            si_base_fdn_rt60_s: [params.room_fdn_rt60_s; GUITAR_FDN_CH],
            si_base_fdn_rad_l: [0.0; GUITAR_FDN_CH],
            si_base_fdn_rad_r: [0.0; GUITAR_FDN_CH],
            bptt_active: false,
            bptt_sigma_ratio: vec![1.0; GUITAR_TOP_MODES].into_boxed_slice(),
            bptt_adm_ratio: vec![1.0; GUITAR_TOP_MODES].into_boxed_slice(),
            bptt_rad_ratio: vec![1.0; GUITAR_TOP_MODES].into_boxed_slice(),
            bptt_fdn_phi_ratio: [1.0; GUITAR_FDN_CH],
            bptt_fdn_rt60_ratio: [1.0; GUITAR_FDN_CH],
            bptt_fdn_rad_ratio: [1.0; GUITAR_FDN_CH],
        };
        body.apply_params(params, 1.0, 1.0);
        Ok(body)
    }

    /// Borrows the underlying [`UnitaryFdnBank`] owned by [`Self::room`].
    #[inline]
    pub fn fdn(&self) -> &UnitaryFdnBank {
        self.room.fdn()
    }

    /// Sets live close-mic room mix (`0.0` = strict dry decoupling with zero Givens exchange).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.room.set_room_mix(room_mix);
    }

    /// Applies quasi-static equilibrium deflection to the upper bending-wave continuum
    /// (`720 Hz..14 kHz`) matching the pre-release static bridge load `(delta_f_v, delta_f_h)`.
    ///
    /// Eliminates unphysical single-sample `2..14 kHz` Heaviside step clicks on `note_on`
    /// without injecting a low-frequency DC/subsonic step into `T(1,1)`/`A_0`, while preserving
    /// exact zero-allocation execution and exact Gate-G3 unforced passivity.
    pub fn apply_static_bridge_preload(
        &mut self,
        delta_f_v: f64,
        delta_f_h: f64,
        c_bridge_v: f64,
        c_bridge_h: f64,
    ) {
        let lam_v = c_bridge_v * delta_f_v;
        let lam_h = c_bridge_h * delta_f_h;
        if lam_v == 0.0 && lam_h == 0.0 {
            return;
        }
        for m in LOW_TOP_MODES..GUITAR_TOP_MODES {
            let w = self.top_bank.omega_prewarped[m];
            if w > 0.0 {
                let f_m = lam_v * self.bridge_v_acc.phi[m] + lam_h * self.bridge_h_acc.phi[m];
                self.top_bank.q[m] += f_m / w;
            }
        }
    }

    /// Re-discretizes top plate, back plate, Helmholtz cavity, and studio FDN without allocating.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.top_bank.prepare(sample_rate_hz)?;
        self.back_bank.prepare(sample_rate_hz)?;
        self.cavity.prepare(sample_rate_hz)?;
        self.room.prepare(sample_rate_hz)?;
        Ok(())
    }

    /// Clears dynamic state across plates, Helmholtz cavity, and studio FDN without allocating.
    pub fn reset(&mut self) {
        self.top_bank.reset();
        self.back_bank.reset();
        self.cavity.reset();
        self.room.reset();
    }

    /// Rebuilds top-plate, back-plate, Helmholtz cavity, and FDN parameters strictly in place.
    pub fn apply_params(
        &mut self,
        params: &GuitarPhysicalParams,
        size_scale: f64,
        room_mix: f64,
    ) {
        self.build_si_baseline_in_place(params, size_scale);
        let max_rt60 = 0.55_f64;
        if self.bptt_active {
            for k in 0..GUITAR_TOP_MODES {
                self.top_bank.sigma_s_inv[k] =
                    (self.si_base_sigma[k] * self.bptt_sigma_ratio[k]).clamp(0.5, 18_000.0);
                self.bridge_v_acc.phi[k] = self.si_base_bv[k] * self.bptt_adm_ratio[k];
                self.bridge_h_acc.phi[k] = self.si_base_bh[k] * self.bptt_adm_ratio[k];
                self.rad_l[k] = self.si_base_rad_l[k] * self.bptt_rad_ratio[k];
                self.rad_r[k] = self.si_base_rad_r[k] * self.bptt_rad_ratio[k];
            }
            let mut fdn_phi = [0.0_f64; GUITAR_FDN_CH];
            let mut fdn_rl = [0.0_f64; GUITAR_FDN_CH];
            let mut fdn_rr = [0.0_f64; GUITAR_FDN_CH];
            for ch in 0..GUITAR_FDN_CH {
                fdn_phi[ch] =
                    (self.si_base_fdn_phi[ch] * self.bptt_fdn_phi_ratio[ch]).clamp(0.0, 0.25);
                let rt60 = (self.si_base_fdn_rt60_s[ch] * self.bptt_fdn_rt60_ratio[ch])
                    .clamp(0.04, max_rt60);
                self.room.set_channel_rt60_seconds(ch, rt60);
                fdn_rl[ch] = self.si_base_fdn_rad_l[ch] * self.bptt_fdn_rad_ratio[ch];
                fdn_rr[ch] = self.si_base_fdn_rad_r[ch] * self.bptt_fdn_rad_ratio[ch];
            }
            self.room.set_port_angles(&fdn_phi);
            self.room.set_radiation_weights(&fdn_rl, &fdn_rr);
        } else {
            self.room.set_port_angles(&self.si_base_fdn_phi);
            for ch in 0..GUITAR_FDN_CH {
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
        // Keep soundhole monopole radiation matched to T(1,1) top piston radiation even under BPTT.
        if self.bptt_active {
            let base_t1 = 0.5 * (self.si_base_rad_l[0] + self.si_base_rad_r[0]);
            let cur_t1 = 0.5 * (self.rad_l[0] + self.rad_r[0]);
            if base_t1.abs() > 1e-12 {
                self.cav_rad_scale *= (cur_t1 / base_t1).clamp(0.4, 2.5);
            }
        }
        self.finalize_modal_caches();
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] (free of any BPTT overlay) for
    /// Stage-2 passive vibroacoustic BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        let mut fdn_gain = Vec::with_capacity(GUITAR_FDN_CH);
        let sr = self.sample_rate_hz.max(1.0);
        let fdn = self.room.fdn();
        for ch in 0..GUITAR_FDN_CH {
            let tau = fdn.lens[ch] as f64 / sr;
            let rt60 = self.si_base_fdn_rt60_s[ch].max(1e-3);
            let g = (-6.907_755_278_982_137 * tau / rt60)
                .exp()
                .clamp(1e-6, 0.999_999_999);
            fdn_gain.push(g);
        }
        Ok(PassiveBodyBaseline {
            freq_hz: self.top_bank.freq_hz[..GUITAR_TOP_MODES].to_vec(),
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
        params: &GuitarPhysicalParams,
        size_scale: f64,
        room_mix: f64,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        preset.validate()?;
        self.bptt_active = false;
        self.build_si_baseline_in_place(params, size_scale);
        let baseline = self.body_bptt_baseline()?;
        let ops = preset.project(&baseline);
        let nm = GUITAR_TOP_MODES.min(ops.sigma_s_inv.len());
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
        let max_rt60 = 0.55_f64;
        let sr = self.sample_rate_hz.max(1.0);
        let fdn = self.room.fdn();
        for ch in 0..GUITAR_FDN_CH {
            if ch < ops.fdn_gain.len() {
                let base_phi = self.si_base_fdn_phi[ch].max(1e-9);
                self.bptt_fdn_phi_ratio[ch] = (ops.fdn_phi[ch] / base_phi).clamp(0.0, 20.0);
                let g = ops.fdn_gain[ch].clamp(1e-6, 0.999_999);
                let tau = fdn.lens[ch] as f64 / sr;
                let rt60 = (-6.907_755_278_982_137 * tau / g.ln()).clamp(0.04, max_rt60);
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
        self.apply_params(params, size_scale, room_mix);
        Ok(())
    }

    /// Clears any cached Stage-2 BPTT override and restores pure Stage-1 SI operators.
    pub fn clear_bptt_preset(
        &mut self,
        params: &GuitarPhysicalParams,
        size_scale: f64,
        room_mix: f64,
    ) {
        self.bptt_active = false;
        self.bptt_sigma_ratio.fill(1.0);
        self.bptt_adm_ratio.fill(1.0);
        self.bptt_rad_ratio.fill(1.0);
        self.bptt_fdn_phi_ratio = [1.0; GUITAR_FDN_CH];
        self.bptt_fdn_rt60_ratio = [1.0; GUITAR_FDN_CH];
        self.bptt_fdn_rad_ratio = [1.0; GUITAR_FDN_CH];
        self.apply_params(params, size_scale, room_mix);
    }

    fn build_si_baseline_in_place(&mut self, params: &GuitarPhysicalParams, size_scale: f64) {
        const RHO_AIR: f64 = 1.204;
        const C_AIR: f64 = 343.2;
        const CAVITY_VOL_M3: f64 = 0.0155;

        let inv_sz = (1.0 / size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let a0_hz = params.body_a0_freq_hz * inv_sz;
        let t1_hz = params.body_t1_freq_hz * inv_sz;
        let b1_hz = params.body_back_freq_hz * inv_sz;
        let inv_sqrt_m = 1.0 / params.body_top_mass_kg.max(0.03).sqrt();
        let a_eff = params.body_plate_radius_m.clamp(0.10, 0.28);
        let r_mic = params.body_mic_distance_m.clamp(0.20, 2.0);
        let dist_gain = 0.55 / r_mic;

        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);
        self.top_area_acc.phi.fill(0.0);
        self.back_area_acc.phi.fill(0.0);

        let w_a0 = TAU * a0_hz;
        let mut c_plates_dyn = 0.0_f64;

        // 1. Signature low-order Torres fan-braced spruce top-plate eigenmodes (~190..690 Hz):
        //    (freq_ratio, Q, bridge_v_norm, piston_area_m2, rad_shape_weight)
        //    Follows Fletcher & Rossing (Ch. 9) / Meyer (1983) acoustic radiation physics:
        //    - T(1,1) monopole is chest-damped (Q ~ 5.5) with moderate admittance (no wolf boom);
        //    - T(1,1)_2 top-back breathing monopole (~250 Hz) projects the singing treble core;
        //    - T(2,1) fan-braced cross mode (~330 Hz) radiates cleanly via asymmetric lower bout;
        //    - T(1,2) longitudinal dipole (~385..445 Hz) exhibits natural dipole cancellation;
        //    - T(3,1) tripole (~520 Hz) carries net monopole volume velocity again.
        let low_top: [(f64, f64, f64, f64, f64); LOW_TOP_MODES] = [
            (0.95, 5.5, 0.44, 0.036, 0.80), // T(1,1) chest-damped spruce monopole (~196 Hz)
            (1.20, 7.6, 0.60, 0.012, 1.24), // T(1,1)_2 coupled top-back breathing monopole (~247 Hz)
            (1.58, 6.8, 0.48, 0.004, 0.98), // T(2,1) fan-braced cross-bout mode (~325 Hz)
            (1.82, 7.0, 0.42, 0.002, 0.72), // T(1,2)- lower longitudinal dipole (~375 Hz)
            (2.14, 7.5, 0.34, 0.001, 0.48), // T(1,2)+ upper longitudinal dipole (~441 Hz)
            (2.52, 7.6, 0.50, 0.002, 0.98), // T(3,1) tripole net-monopole (~519 Hz)
            (2.94, 8.0, 0.44, 0.001, 0.84), // T(2,2) quadrupole (~606 Hz)
            (3.32, 8.2, 0.42, 0.000, 0.84), // T(3,2) continuum handoff (~684 Hz)
        ];

        for (k, &(ratio, q_val, br_norm, area_m2, rad_w)) in low_top.iter().enumerate() {
            let hz = (t1_hz * ratio).clamp(50.0, 12_000.0);
            self.top_bank.freq_hz[k] = hz;
            let sig = (PI * hz / q_val) * params.body_damping_scale;
            self.top_bank.sigma_s_inv[k] = sig.clamp(12.0, 4_000.0);

            let br_v = br_norm * inv_sqrt_m;
            let pan_sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            self.bridge_v_acc.phi[k] = br_v;
            self.bridge_h_acc.phi[k] = 0.32 * br_v * pan_sign;

            let phi_area = area_m2 * inv_sqrt_m;
            self.top_area_acc.phi[k] = phi_area;
            if hz > a0_hz * 1.15 && phi_area > 0.0 {
                let wk = TAU * hz;
                c_plates_dyn += (phi_area * phi_area) / (wk * wk - w_a0 * w_a0);
            }

            // Genuine finite-distance 3D Rayleigh radiation efficiency `ka / sqrt(1 + ka^2)`.
            let ka = (TAU * hz / C_AIR) * a_eff;
            let kr = (TAU * hz / C_AIR) * r_mic;
            let near_field = (1.0 + 0.6 / (1.0 + kr * kr)).sqrt();
            let rad_eff = ka / (1.0 + ka * ka).sqrt();
            let rad_amp = dist_gain * near_field * rad_eff * rad_w * inv_sqrt_m;
            let pan = (0.045 / r_mic.sqrt()).min(0.10) * pan_sign;
            self.rad_l[k] = rad_amp * (1.0 + pan);
            self.rad_r[k] = rad_amp * (1.0 - pan);
        }

        // Match soundhole monopole source strength to T(1,1) top piston radiation scaled by
        // finite-baffle soundhole vs lower-bout Rayleigh radiation ratio (`~0.75 * rad_t1`).
        let t1_rad_mono = 0.5 * (self.rad_l[0] + self.rad_r[0]);
        let t1_area = self.top_area_acc.phi[0].max(1e-4);
        let ka_a0 = (TAU * a0_hz / C_AIR) * a_eff;
        let ka_t1 = (TAU * t1_hz / C_AIR) * a_eff;
        let rad_a0 = ka_a0 / (1.0 + ka_a0 * ka_a0).sqrt();
        let rad_t1 = ka_t1 / (1.0 + ka_t1 * ka_t1).sqrt();
        self.cav_rad_scale = (t1_rad_mono / t1_area) * (rad_a0 / rad_t1.max(1e-3)).sqrt();

        // 2. Rosewood back plate (16 modes) coupled through shared compressible air cavity.
        let inv_sqrt_m_back = 1.0 / (params.body_top_mass_kg * 1.55).max(0.05).sqrt();
        for k in 0..GUITAR_BACK_MODES {
            let u = k as f64 / (GUITAR_BACK_MODES - 1) as f64;
            let hz = if k == 0 {
                b1_hz
            } else {
                (b1_hz * 1.38) * (4_200.0 / (b1_hz * 1.38)).powf(u)
            };
            self.back_bank.freq_hz[k] = hz;
            let q = if k == 0 { 20.0 } else { 18.0 };
            self.back_bank.sigma_s_inv[k] =
                ((PI * hz / q) * params.body_damping_scale).clamp(10.0, 1_200.0);
            let area_m2 = if k == 0 {
                0.024
            } else if k < 4 {
                0.005 / k as f64
            } else {
                0.0
            };
            let phi_a = area_m2 * inv_sqrt_m_back;
            self.back_area_acc.phi[k] = phi_a;
            if hz > a0_hz * 1.15 && phi_a > 0.0 {
                let wk = TAU * hz;
                c_plates_dyn += (phi_a * phi_a) / (wk * wk - w_a0 * w_a0);
            }
            let ka = (TAU * hz / C_AIR) * a_eff;
            let rad_eff = (ka / (1.0 + ka * ka).sqrt()).max(0.20);
            self.back_rad[k] =
                dist_gain * rad_eff * (0.28 / (1.0 + 0.30 * k as f64)) * inv_sqrt_m_back
                    * if k % 2 == 0 { 1.0 } else { -1.0 };
        }

        // Exact dynamic wall-compliance compensation so coupled A_0 lands accurately on `a0_hz`.
        let k_air = RHO_AIR * C_AIR * C_AIR / CAVITY_VOL_M3;
        let wall_compliance_ratio = (k_air * c_plates_dyn).clamp(0.0, 0.85);
        let a0_rigid = a0_hz * (1.0 + wall_compliance_ratio).sqrt();
        let cav_new = build_guitar_cavity(a0_rigid, params.body_damping_scale);
        self.cavity.mass_h = cav_new.mass_h;
        self.cavity.k_air = cav_new.k_air;
        self.cavity.r_h = cav_new.r_h;

        // 3. Continuous orthotropic spruce top-plate Skudrzyk continuum (720 Hz .. 14.0 kHz).
        let f_start = (t1_hz * 3.65).max(720.0);
        let f_end = 14_000.0_f64;
        let rem = (GUITAR_TOP_MODES - LOW_TOP_MODES) as f64;
        let log_step = (f_end / f_start).ln() / (rem - 1.0).max(1.0);
        let dens_norm = log_step.powf(0.25);
        let hf_fc = params.body_hf_rolloff_hz.max(1_200.0);

        for idx in LOW_TOP_MODES..GUITAR_TOP_MODES {
            let u = (idx - LOW_TOP_MODES) as f64 / (rem - 1.0).max(1.0);
            let jitter = 1.0 + 0.014 * ((idx as f64 * 1.618_033_988_7) * PI).sin();
            let hz = (f_start * (f_end / f_start).powf(u) * jitter).min(14_600.0);
            self.top_bank.freq_hz[idx] = hz;

            // Orthotropic Sitka spruce hysteretic Q (~9.5..6.0 across 0.7..14 kHz -> smooth modal overlap).
            let q_wood = (9.5 / (1.0 + 0.30 * (hz / 2_500.0).powf(0.55))).max(4.5);
            let sigma = (PI * hz / q_wood) * params.body_damping_scale;
            self.top_bank.sigma_s_inv[idx] = sigma.clamp(36.0, 9_500.0);

            let skudrzyk_sqrt = (hz / f_start).sqrt().clamp(1.0, 5.2);
            let ka = (TAU * hz / C_AIR) * a_eff;
            let rayleigh_eff = ka / (1.0 + ka * ka).sqrt();
            // Bridge-wing / orthotropic Sitka spruce viscoelastic bending-wave rolloff above hf_fc:
            // preserves crisp 1..6 kHz fingernail/string presence while rolling off 8..14 kHz air hiss.
            let wood_lp = 1.0 / (1.0 + (hz / hf_fc).powi(2)).powf(0.75);
            let bridge_lp = 1.0 / (1.0 + (hz / (hf_fc * 1.50)).powi(2)).powf(0.50);

            // Quasi-random bridge sign `sgn_b` keeps Schur bridge-force cancellation realistic
            // while matching close-mic radiation polarity (`sgn_b * sgn_b > 0`) eliminates
            // artificial high-frequency block-boundary cancellation notches across 0.7..14 kHz.
            let sgn_b = if (idx as f64 * 2.399_963_229_7).sin() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let amp_var = 0.88 + 0.20 * (idx as f64 * E).cos().abs();

            let br_v = sgn_b * 0.72 * dens_norm * skudrzyk_sqrt * bridge_lp * amp_var * inv_sqrt_m;
            self.bridge_v_acc.phi[idx] = br_v;
            self.bridge_h_acc.phi[idx] = 0.30 * br_v * (idx as f64 * 1.732_050_8).cos();
            self.top_area_acc.phi[idx] = 0.0;

            let rad_amp = sgn_b
                * dist_gain
                * 1.12
                * dens_norm
                * skudrzyk_sqrt
                * rayleigh_eff
                * wood_lp
                * amp_var
                * inv_sqrt_m;
            let pan = (0.14 / r_mic.sqrt()).min(0.24) * (idx as f64 * 1.29).sin();
            self.rad_l[idx] = rad_amp * (1.0 + pan);
            self.rad_r[idx] = rad_amp * (1.0 - pan);
        }

        for k in 0..GUITAR_TOP_MODES {
            self.si_base_sigma[k] = self.top_bank.sigma_s_inv[k];
            self.si_base_bv[k] = self.bridge_v_acc.phi[k];
            self.si_base_bh[k] = self.bridge_h_acc.phi[k];
            self.si_base_rad_l[k] = self.rad_l[k];
            self.si_base_rad_r[k] = self.rad_r[k];
        }

        // Physical radiation-impedance scaling for clean close-mic studio FDN presence.
        let mut fdn_rad_sq = 0.0_f64;
        for &m in &self.fdn_modes {
            let k = m.min(GUITAR_TOP_MODES - 1);
            fdn_rad_sq += 0.5 * (self.rad_l[k] * self.rad_l[k] + self.rad_r[k] * self.rad_r[k]);
        }
        let fdn_rad_scale = 20.0 * fdn_rad_sq.sqrt().max(0.5);
        let norm = 1.0 / (GUITAR_FDN_CH as f64).sqrt();
        let rad_gain = params.room_fdn_wet * fdn_rad_scale;
        for ch in 0..GUITAR_FDN_CH {
            self.si_base_fdn_phi[ch] = BASE_FDN_PORT_ANGLE;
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
        let _ = self.top_bank.prepare(self.sample_rate_hz);
        let _ = self.back_bank.prepare(self.sample_rate_hz);
        for k in 0..self.top_bank.padded_len {
            if self.top_bank.omega_prewarped[k] <= 0.0 {
                self.bridge_v_acc.phi[k] = 0.0;
                self.bridge_h_acc.phi[k] = 0.0;
                self.top_area_acc.phi[k] = 0.0;
            }
        }
        self.bridge_v_acc.eff_inv_mass = self.bridge_v_acc.phi.iter().map(|v| v * v).sum();
        self.bridge_h_acc.eff_inv_mass = self.bridge_h_acc.phi.iter().map(|v| v * v).sum();
        self.top_area_acc.eff_inv_mass = self.top_area_acc.phi[..LOW_TOP_MODES]
            .iter()
            .map(|v| v * v)
            .sum();
        self.back_area_acc.eff_inv_mass = self.back_area_acc.phi[..4].iter().map(|v| v * v).sum();
        self.bridge_v_acc.window = 0..self.top_bank.padded_len;
        self.bridge_h_acc.window = 0..self.top_bank.padded_len;
        self.top_area_acc.window = 0..LOW_TOP_MODES;
        self.back_area_acc.window = 0..4;
    }

    /// Advances the coupled top-plate + back-plate + rank-1 pneumatic Helmholtz soundhole port.
    ///
    /// Returns `(u_h_mid_m3_s, dissipated_j)` with exact analytical dissipation (zero back-solving).
    pub fn step_plates_and_cavity_with_diss(&mut self, dt: f64) -> (f64, f64) {
        let u_h_prev = self.cavity.p_h / self.cavity.mass_h;
        let (_p_cav_mid, diss) = DiracJunction::step_pneumatic_cavity_port_with_dissipation(
            &mut self.cavity,
            &mut self.top_bank,
            &self.top_area_acc,
            Some((&mut self.back_bank, &self.back_area_acc)),
            dt,
        );
        let u_h_next = self.cavity.p_h / self.cavity.mass_h;
        (0.5 * (u_h_prev + u_h_next), diss)
    }

    /// Advances the orthogonal modal-subspace studio FDN with exact analytical passive dissipation
    /// and true dry `room_mix == 0.0` decoupling.
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        self.room.step_modal_bank(&mut self.top_bank)
    }

    /// Evaluates stereo acoustic radiation (spruce top + back plate + Helmholtz soundhole
    /// volume-velocity monopole `-u_h_mid` + close-mic studio FDN already `room_mix`-scaled).
    pub fn radiate_stereo(
        &self,
        u_h_mid: f64,
        fdn_lr: (f64, f64),
        params: &GuitarPhysicalParams,
    ) -> (f64, f64) {
        let p_top = &self.top_bank.p[..GUITAR_TOP_MODES];
        let l = simd::dot_f64(self.simd_level, &self.rad_l, p_top);
        let r = simd::dot_f64(self.simd_level, &self.rad_r, p_top);
        let back_s = simd::dot_f64(
            self.simd_level,
            &self.back_rad,
            &self.back_bank.p[..GUITAR_BACK_MODES],
        );
        // Christensen-Vistisen outward soundhole volume velocity `-u_h_mid` matched to T(1,1).
        let cav_rad = -self.cav_rad_scale * params.cavity_rad_mix * u_h_mid;
        (
            l + 0.16 * back_s + cav_rad + fdn_lr.0,
            r - 0.16 * back_s + cav_rad + fdn_lr.1,
        )
    }

    /// Enables or disables lossless Hamiltonian audit mode across plates, cavity, and FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.top_bank.set_lossless_audit(enabled);
        self.back_bank.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        self.room.set_lossless_audit(enabled);
    }

    /// Exact coupled energy of top plate + back plate + pneumatic Helmholtz cavity (J).
    pub fn plates_and_cavity_energy_j(&self) -> f64 {
        let vol = self.top_bank.current_port_displacement(&self.top_area_acc)
            + self.back_bank.current_port_displacement(&self.back_area_acc);
        self.top_bank.hamiltonian_energy_j()
            + self.back_bank.hamiltonian_energy_j()
            + self.cavity.kinetic_energy_j()
            + self.cavity.coupled_potential_energy_j(vol)
    }

    /// Stored FDN studio-room acoustic energy including built-in 1-pole HF absorption state (J).
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.hamiltonian_energy_j()
    }

    /// Gate G9 narrow-waist primitive execution counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.top_bank.usage_counters();
        c.merge(self.back_bank.usage_counters());
        c.merge(self.cavity.usage_counters());
        c.merge(self.room.usage_counters());
        c
    }

    /// Exports 512-mode GPU spruce top + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        ChordophoneGpuBodyTables::from_modal_and_subspace_fdn(
            &self.top_bank,
            &self.bridge_v_acc.phi,
            &self.bridge_h_acc.phi,
            &self.rad_l,
            &self.rad_r,
            &self.room,
            &self.fdn_modes,
            512,
            self.sample_rate_hz,
        )
    }

    /// CubeCL GPU body coprocessor layout specification for Gate G5.
    pub fn gpu_spec() -> BodyGpuSpec {
        BodyGpuSpec {
            core_modes: (GUITAR_TOP_MODES + GUITAR_BACK_MODES) as u32,
            upper_modes: 512,
            mixer_kind: FdnMixerKind::Fwht16,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        }
    }
}

fn build_guitar_cavity(a0_rigid_hz: f64, damping_scale: f64) -> HelmholtzCavityPort {
    // Classical guitar internal cavity ~ 15.5 liters, 85 mm diameter circular soundhole.
    // Soundhole air-neck viscous drag scales weakly (sqrt) with player chest-plate damping,
    // keeping A0 crisp (Q ~ 17) near 101 Hz without broadening into B2 (123.5 Hz).
    const RHO_AIR: f64 = 1.204;
    const C_AIR: f64 = 343.2;
    let vol_m3 = 0.0155;
    let area_m2 = PI * 0.0425 * 0.0425;
    let omega = TAU * a0_rigid_hz.clamp(65.0, 165.0);
    let l_eff = (C_AIR * C_AIR * area_m2 / (vol_m3 * omega * omega)).clamp(0.025, 0.16);
    let mass_h = RHO_AIR * l_eff / area_m2;
    let r_h = (mass_h * omega / 30.0) * damping_scale.max(0.25).sqrt();
    HelmholtzCavityPort::from_geometry(vol_m3, area_m2, l_eff, r_h)
}

fn build_studio_fdn(rt60_s: f64, sr: f64) -> Result<UnitaryFdnBank, &'static str> {
    let delays: Vec<f64> = GUITAR_FDN_PRIMES_48K.iter().map(|&p| p / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..GUITAR_FDN_CH)
        .map(|c| rt60_s * (0.88 + 0.015 * c as f64))
        .collect();
    UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        GUITAR_FDN_LP_HZ,
        sr,
        96_000.0,
    )
}
