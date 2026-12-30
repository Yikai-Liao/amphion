//! Unified orthotropic plucked-chordophone soundboard resonator (`PluckedResonator`)
//! supporting `1..=3` spatial bridge zones, either an open Helmholtz soundhole cavity
//! ([`PluckedCavityKind::HelmholtzOpen`]) or a sealed hardwood pneumatic air spring
//! ([`PluckedCavityKind::SealedAirSpring`], zero soundhole), and a close-mic studio
//! `SubspaceFdnCoupler` (`Fwht16`, strict true-dry decoupling at `room_mix == 0.0`).
//!
//! # Information Hiding & Contract
//! - **Hides**: Orthotropic low-mode and continuum modal layout, Helmholtz compliance
//!   compensation vs Rayleigh-Ritz sealed-cavity stiffening (`Delta w^2 = K_air * A_k^2 / m_k`),
//!   spatial bridge-zone access projection, stereo radiation weights, and studio FDN scaling.
//! - **Contract**: Callers provide a `'static` [`PluckedBodyProfile`] and pure-SI
//!   [`PluckedBodyTuning`]. Zero heap allocations occur in `prepare`, `reset`, `apply_tuning`,
//!   `step_with_diss`, `step_fdn_with_diss`, and `radiate_stereo`.
//! - **Failure semantics**: `new` rejects `bridge_zones` outside `1..=3`, mismatched continuum
//!   zone tables, insufficient `top_modes`, or invalid sample rates.

use super::RayleighNearfieldFilter;
use crate::instruments::{PassiveBodyBaseline, PassiveBodyBpttPreset};
use crate::math::simd;
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, SubspaceFdnCoupler,
    UnitaryFdnBank,
};
use fearless_simd::Level;
use std::f64::consts::{E, PI, TAU};

const RHO_AIR: f64 = 1.204;
const C_AIR: f64 = 343.2;
const FDN_CHANNELS: usize = 16;

/// Cavity air-coupling physics for [`PluckedResonator`].
#[derive(Clone, Copy, Debug)]
pub enum PluckedCavityKind {
    /// Open soundbox with soundhole Helmholtz resonator (`A_0` coupled air-piston port).
    HelmholtzOpen {
        /// Internal soundbox air volume (`m^3`).
        cavity_vol_m3: f64,
        /// Target coupled Helmholtz resonance frequency `A_0` (`Hz`).
        a0_hz: f64,
        /// Soundhole monopole radiation ratio relative to primary top-plate mode `T(1,1)`.
        cav_rad_ratio: f64,
    },
    /// Sealed hardwood shell with zero soundhole: pneumatic stiffening
    /// `Delta w^2 = K_air * A_k^2 / m_k`.
    SealedAirSpring {
        /// Sealed internal air volume (`m^3`, scaled by `size_scale^3`).
        cavity_vol_m3: f64,
    },
}

/// Declarative specification for one low-order orthotropic soundboard mode.
#[derive(Clone, Copy, Debug)]
pub struct PluckedLowModeSpec {
    /// In-vacuo frequency ratio relative to `t1_freq_hz`.
    pub freq_ratio: f64,
    /// Quality-factor multiplier relative to `q_factor`.
    pub q_rel: f64,
    /// Normalized bridge coupling weights across spatial bridge zones (`0..bridge_zones`).
    pub zone_weights: [f64; 3],
    /// Effective monopole piston displacement area (`m^2`) for cavity air coupling.
    pub area_m2: f64,
    /// Relative acoustic radiation weight.
    pub rad_weight: f64,
}

/// Spatial continuum bridge-zone weighting `(base + slope * u).max(min_weight)` over `u in [0, 1]`.
#[derive(Clone, Copy, Debug)]
pub struct PluckedContinuumZone {
    /// Coupling weight at the low end of the modal continuum (`u = 0`).
    pub base: f64,
    /// Linear variation across the modal continuum (`u in [0, 1]`).
    pub slope: f64,
    /// Lower clamp preserving high-frequency bridge coupling.
    pub min_weight: f64,
}

/// Declarative geometric and acoustic profile for a plucked-chordophone soundbox.
#[derive(Clone, Copy, Debug)]
pub struct PluckedBodyProfile {
    /// Total orthotropic soundboard modes (SIMD-aligned multiple of 8).
    pub top_modes: usize,
    /// Number of spatial bridge zones (`1..=3`).
    pub bridge_zones: usize,
    /// Low-order discrete soundboard modes.
    pub low_modes: &'static [PluckedLowModeSpec],
    /// Continuum bridge-zone profiles (length must equal `bridge_zones`).
    pub continuum_zones: &'static [PluckedContinuumZone],
    /// Frequency clamp `(min_hz, max_hz)` for low-order modes.
    pub low_freq_clamp_hz: (f64, f64),
    /// Minimum Q factor for low-order modes.
    pub low_q_floor: f64,
    /// Damping clamp `(min_s_inv, max_s_inv)` for low-order modes.
    pub low_sigma_clamp: (f64, f64),
    /// Horizontal-to-vertical bridge-rocking coupling ratio on low-order modes.
    pub bridge_h_ratio_low: f64,
    /// Horizontal-to-vertical bridge-rocking coupling ratio on continuum modes.
    pub bridge_h_ratio_cont: f64,
    /// Numerator `k` in `dist_gain = k / mic_distance_m`.
    pub dist_gain_num: f64,
    /// Whether low-order modes apply near-field `(1 + 0.5 / (1 + (kr)^2))^(1/2)` radiation gain.
    pub low_near_field: bool,
    /// Stereo pan numerator `p / sqrt(mic_distance_m)` for low-order modes.
    pub low_pan_num: f64,
    /// Maximum stereo pan magnitude for low-order modes.
    pub low_pan_max: f64,
    /// Stereo pan numerator `p / sqrt(mic_distance_m)` for continuum modes.
    pub cont_pan_num: f64,
    /// Maximum stereo pan magnitude for continuum modes.
    pub cont_pan_max: f64,
    /// If true, continuum starts from `last_low_hz * cont_start_ratio`; else `t1_hz * cont_start_ratio`.
    pub cont_start_from_last_low: bool,
    /// Frequency multiplier anchoring continuum lower edge.
    pub cont_start_ratio: f64,
    /// Lower frequency floor (`Hz`) for continuum lower edge.
    pub cont_start_min_hz: f64,
    /// Upper continuum frequency target (`Hz`).
    pub cont_end_hz: f64,
    /// Hard upper frequency ceiling (`Hz`) after modal jitter.
    pub cont_max_hz: f64,
    /// Relative deterministic spacing jitter amplitude.
    pub cont_jitter: f64,
    /// Continuum base Q multiplier relative to `q_factor`.
    pub cont_q_scale: f64,
    /// Continuum HF Q-drop coefficient.
    pub cont_q_hf_drop: f64,
    /// Reference frequency (`Hz`) for continuum Q-drop rolloff.
    pub cont_q_ref_hz: f64,
    /// Minimum Q factor for continuum modes.
    pub cont_q_floor: f64,
    /// Damping clamp `(min_s_inv, max_s_inv)` for continuum modes.
    pub cont_sigma_clamp: (f64, f64),
    /// Exponent applied to `1 + (f / hf_rolloff_hz)^2` wood absorption lowpass.
    pub cont_wood_lp_exp: f64,
    /// Bridge admittance lowpass corner (`Hz`).
    pub cont_bridge_lp_hz: f64,
    /// Bridge admittance lowpass exponent.
    pub cont_bridge_lp_exp: f64,
    /// Coincidence radiation corner (`Hz`).
    pub cont_coinc_hz: f64,
    /// Coincidence radiation exponent.
    pub cont_coinc_exp: f64,
    /// Continuum radiation slope exponent `(f / f_start)^exp`.
    pub cont_rad_hf_exp: f64,
    /// Maximum continuum radiation boost factor.
    pub cont_rad_hf_max: f64,
    /// Continuum bridge access scale factor.
    pub cont_bridge_amp: f64,
    /// Continuum radiation scale factor.
    pub cont_rad_amp: f64,
    /// Number of low soundboard modes coupled into the studio FDN subspace.
    pub fdn_subspace_modes: usize,
    /// Unitary FDN port coupling angle (`rad`).
    pub fdn_port_angle: f64,
    /// FDN feedback damping lowpass cutoff (`Hz`).
    pub fdn_lp_hz: f64,
    /// Mutually prime delay lengths in samples at 48 kHz (`Fwht16`).
    pub fdn_primes_48k: [f64; FDN_CHANNELS],
    /// Studio FDN per-channel RT60 clamp `(min_s, max_s)`.
    pub fdn_rt60_clamp: (f64, f64),
    /// FDN radiation scaling factor derived from RMS soundboard radiation weights.
    pub fdn_rad_mult: f64,
    /// Helmholtz cavity Q factor multiplier relative to `q_factor`.
    pub cav_q_ratio: f64,
    /// Helmholtz cavity Q clamp `(min, max)`.
    pub cav_q_clamp: (f64, f64),
    /// Rigid-wall Helmholtz target frequency clamp `(min_hz, max_hz)`.
    pub cav_a0_clamp_hz: (f64, f64),
}

/// Pure-SI runtime soundbox tuning derived from an instrument's parameter vector.
#[derive(Clone, Copy, Debug)]
pub struct PluckedBodyTuning {
    /// Open Helmholtz soundhole or sealed pneumatic air spring.
    pub cavity: PluckedCavityKind,
    /// Primary top-plate resonance frequency `T(1,1)` (`Hz`).
    pub t1_freq_hz: f64,
    /// Effective top-plate modal mass (`kg`).
    pub top_mass_kg: f64,
    /// Nominal soundboard quality factor.
    pub q_factor: f64,
    /// High-frequency wood absorption cutoff (`Hz`).
    pub hf_rolloff_hz: f64,
    /// Close-mic studio observation distance (`m`).
    pub mic_distance_m: f64,
    /// Studio room reverberation time `RT60` (`s`).
    pub room_rt60_s: f64,
    /// Geometric body-size macro multiplier.
    pub size_scale: f64,
    /// Normalized room wet coupling (`0.0` = strictly decoupled true dry).
    pub room_mix: f64,
    /// Per-zone bridge coupling multipliers (`0..bridge_zones`).
    pub zone_gains: [f64; 3],
}

/// Coupled orthotropic soundboard, optional Helmholtz cavity, `1..=3` spatial bridge zones,
/// and close-mic studio `Fwht16` FDN.
#[derive(Clone, Debug)]
pub struct PluckedResonator {
    profile: &'static PluckedBodyProfile,
    /// Orthotropic soundboard `ModalBank` (`PrewarpedCayley`).
    pub top_bank: ModalBank,
    /// Optional open-soundhole Helmholtz port (`None` for sealed shells).
    pub cavity: Option<HelmholtzCavityPort>,
    /// Close-mic studio `Fwht16` FDN with strict true-dry decoupling at `room_mix == 0.0`.
    pub room: SubspaceFdnCoupler,
    /// Representative soundboard mode indices exported to Stage-2 BPTT.
    pub fdn_modes: [usize; FDN_CHANNELS],
    /// Vertical bridge accesses across `1..=3` spatial soundboard zones.
    pub bridge_v_acc: Box<[ModalAccess]>,
    /// Horizontal rocking bridge accesses across `1..=3` spatial soundboard zones.
    pub bridge_h_acc: Box<[ModalAccess]>,
    /// Effective monopole piston area access (`m^2 / sqrt(kg)`) for Helmholtz coupling.
    pub top_area_acc: ModalAccess,
    bridge_v_raw: Box<[Box<[f64]>]>,
    bridge_h_raw: Box<[Box<[f64]>]>,
    top_area_raw: Box<[f64]>,
    /// Left finite-distance radiation weights across `top_bank`.
    pub rad_l: Box<[f64]>,
    /// Right finite-distance radiation weights across `top_bank`.
    pub rad_r: Box<[f64]>,
    cav_rad_scale: f64,
    plate_radius_m: f64,
    mic_distance_m: f64,
    rayleigh_dc_hz: f64,
    rayleigh_baffle_order: u8,
    last_room_mix: f64,
    sample_rate_hz: f64,
    simd_level: Level,
    // Un-attenuated SI baseline operators (independent of live `room_mix` and Stage-2 BPTT overlay).
    si_base_sigma: Box<[f64]>,
    si_base_bv: Box<[Box<[f64]>]>,
    si_base_bh: Box<[Box<[f64]>]>,
    si_base_rad_l: Box<[f64]>,
    si_base_rad_r: Box<[f64]>,
    si_base_cav_rad_scale: f64,
    si_base_fdn_phi: [f64; FDN_CHANNELS],
    si_base_fdn_rt60_s: [f64; FDN_CHANNELS],
    si_base_fdn_rad_l: [f64; FDN_CHANNELS],
    si_base_fdn_rad_r: [f64; FDN_CHANNELS],
    // Pre-allocated zero-RT-alloc Stage-2 passive BPTT multiplicative operator ratios.
    bptt_active: bool,
    bptt_sigma_ratio: Box<[f64]>,
    bptt_adm_ratio: Box<[f64]>,
    bptt_rad_ratio: Box<[f64]>,
    bptt_fdn_phi_ratio: [f64; FDN_CHANNELS],
    bptt_fdn_rt60_ratio: [f64; FDN_CHANNELS],
    bptt_fdn_rad_ratio: [f64; FDN_CHANNELS],
}

impl PluckedResonator {
    /// Constructs a [`PluckedResonator`] from a declarative profile and initial tuning.
    pub fn new(
        profile: &'static PluckedBodyProfile,
        tuning: &PluckedBodyTuning,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if !(1..=3).contains(&profile.bridge_zones)
            || profile.continuum_zones.len() != profile.bridge_zones
        {
            return Err("plucked body bridge_zones must be in 1..=3 and match continuum_zones");
        }
        if profile.low_modes.is_empty() || profile.top_modes < profile.low_modes.len().max(8) {
            return Err("plucked body top_modes must cover low_modes and be >= 8");
        }
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("plucked body sample rate must be finite and positive");
        }
        let n_modes = profile.top_modes;
        let top_bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![tuning.t1_freq_hz; n_modes],
                sigma_s_inv: vec![16.0; n_modes],
                inv_mass: vec![1.0; n_modes],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;
        let cavity = match tuning.cavity {
            PluckedCavityKind::HelmholtzOpen {
                cavity_vol_m3,
                a0_hz,
                ..
            } => Some(build_helmholtz_cavity(profile, cavity_vol_m3, a0_hz, tuning.q_factor)),
            PluckedCavityKind::SealedAirSpring { .. } => None,
        };
        let fdn = build_studio_fdn(
            &profile.fdn_primes_48k,
            tuning.room_rt60_s,
            profile.fdn_rt60_clamp,
            profile.fdn_lp_hz,
            sample_rate_hz,
        )?;
        let mut room = SubspaceFdnCoupler::partitioned_zero_mean(
            fdn,
            0..profile.fdn_subspace_modes.min(n_modes),
            top_bank.padded_len,
            profile.fdn_port_angle,
            1.0,
            sample_rate_hz,
        )?;
        room.set_room_mix(1.0);

        let zt = vec![0.0; n_modes];
        let bridge_v_acc: Vec<ModalAccess> = (0..profile.bridge_zones)
            .map(|_| ModalAccess::from_normalized(&zt, top_bank.padded_len))
            .collect();
        let bridge_h_acc: Vec<ModalAccess> = (0..profile.bridge_zones)
            .map(|_| ModalAccess::from_normalized(&zt, top_bank.padded_len))
            .collect();

        let bridge_v_raw: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();
        let bridge_h_raw: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();
        let si_base_bv: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();
        let si_base_bh: Vec<Box<[f64]>> = (0..profile.bridge_zones)
            .map(|_| vec![0.0; n_modes].into_boxed_slice())
            .collect();
        let fdn_modes: [usize; FDN_CHANNELS] =
            core::array::from_fn(|i| (i * 4).min(profile.fdn_subspace_modes.min(n_modes) - 1));

        let mut body = Self {
            profile,
            bridge_v_acc: bridge_v_acc.into_boxed_slice(),
            bridge_h_acc: bridge_h_acc.into_boxed_slice(),
            top_area_acc: ModalAccess::from_normalized(&zt, top_bank.padded_len),
            bridge_v_raw: bridge_v_raw.into_boxed_slice(),
            bridge_h_raw: bridge_h_raw.into_boxed_slice(),
            top_area_raw: vec![0.0; n_modes].into_boxed_slice(),
            top_bank,
            cavity,
            room,
            fdn_modes,
            rad_l: vec![0.0; n_modes].into_boxed_slice(),
            rad_r: vec![0.0; n_modes].into_boxed_slice(),
            cav_rad_scale: 0.0,
            plate_radius_m: 0.15,
            mic_distance_m: tuning.mic_distance_m.clamp(0.25, 2.0),
            rayleigh_dc_hz: 78.0,
            rayleigh_baffle_order: 1,
            last_room_mix: tuning.room_mix,
            sample_rate_hz,
            simd_level: Level::new(),
            si_base_sigma: vec![16.0; n_modes].into_boxed_slice(),
            si_base_bv: si_base_bv.into_boxed_slice(),
            si_base_bh: si_base_bh.into_boxed_slice(),
            si_base_rad_l: vec![0.0; n_modes].into_boxed_slice(),
            si_base_rad_r: vec![0.0; n_modes].into_boxed_slice(),
            si_base_cav_rad_scale: 0.0,
            si_base_fdn_phi: [profile.fdn_port_angle; FDN_CHANNELS],
            si_base_fdn_rt60_s: [tuning.room_rt60_s; FDN_CHANNELS],
            si_base_fdn_rad_l: [0.0; FDN_CHANNELS],
            si_base_fdn_rad_r: [0.0; FDN_CHANNELS],
            bptt_active: false,
            bptt_sigma_ratio: vec![1.0; n_modes].into_boxed_slice(),
            bptt_adm_ratio: vec![1.0; n_modes].into_boxed_slice(),
            bptt_rad_ratio: vec![1.0; n_modes].into_boxed_slice(),
            bptt_fdn_phi_ratio: [1.0; FDN_CHANNELS],
            bptt_fdn_rt60_ratio: [1.0; FDN_CHANNELS],
            bptt_fdn_rad_ratio: [1.0; FDN_CHANNELS],
        };
        body.apply_tuning(tuning);
        Ok(body)
    }

    /// Borrows the underlying [`UnitaryFdnBank`] owned by [`Self::room`].
    #[inline]
    pub fn fdn(&self) -> &UnitaryFdnBank {
        self.room.fdn()
    }

    /// Current soundhole monopole volume-velocity radiation scale (`0.0` for sealed shells).
    #[inline]
    pub fn cav_rad_scale(&self) -> f64 {
        self.cav_rad_scale
    }

    /// Updates cached Rayleigh near-field and finite-baffle geometry
    /// `(plate_radius_m, mic_distance_m, dc_hz, baffle_order)` used when computing
    /// [`Self::body_bptt_baseline`].
    #[inline]
    pub fn set_rayleigh_geometry(
        &mut self,
        plate_radius_m: f64,
        mic_distance_m: f64,
        dc_hz: f64,
        baffle_order: u8,
    ) {
        self.plate_radius_m = plate_radius_m.clamp(0.055, 0.45);
        self.mic_distance_m = mic_distance_m.clamp(0.25, 2.0);
        self.rayleigh_dc_hz = dc_hz.clamp(15.0, 600.0);
        self.rayleigh_baffle_order = baffle_order.clamp(1, 2);
    }

    /// Number of spatial bridge zones (`1..=3`).
    #[inline]
    pub fn bridge_zones(&self) -> usize {
        self.profile.bridge_zones
    }

    /// Re-discretizes top plate, optional cavity, and studio FDN without heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.top_bank.prepare(sample_rate_hz)?;
        if let Some(cav) = &mut self.cavity {
            cav.prepare(sample_rate_hz)?;
        }
        self.room.prepare(sample_rate_hz)?;
        self.sample_rate_hz = sample_rate_hz;
        self.sync_active_caches();
        Ok(())
    }

    /// Clears dynamic state across plate, optional cavity, and studio FDN.
    pub fn reset(&mut self) {
        self.top_bank.reset();
        if let Some(cav) = &mut self.cavity {
            cav.reset();
        }
        self.room.reset();
    }

    /// Rebuilds soundboard modes, spatial bridge accesses, cavity air coupling, and studio FDN.
    pub fn apply_tuning(&mut self, tuning: &PluckedBodyTuning) {
        let p = self.profile;
        let inv_sz = (1.0 / tuning.size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let t1_hz = tuning.t1_freq_hz * inv_sz;
        let q_base = tuning.q_factor.clamp(3.0, 40.0);
        let m_top = tuning.top_mass_kg.max(0.03);
        let inv_sqrt_m = 1.0 / m_top.sqrt();
        let r_mic = tuning.mic_distance_m.clamp(0.25, 2.0);
        self.mic_distance_m = r_mic;
        self.last_room_mix = tuning.room_mix;
        let dist_gain = p.dist_gain_num / r_mic;
        let inv_sqrt_r = 1.0 / r_mic.sqrt();

        for z in 0..p.bridge_zones {
            self.bridge_v_acc[z].phi.fill(0.0);
            self.bridge_h_acc[z].phi.fill(0.0);
        }
        self.top_area_acc.phi.fill(0.0);

        let (k_air_open, w_a0_open) = match tuning.cavity {
            PluckedCavityKind::HelmholtzOpen {
                cavity_vol_m3,
                a0_hz,
                ..
            } => (RHO_AIR * C_AIR * C_AIR / cavity_vol_m3.max(1e-4), TAU * a0_hz * inv_sz),
            PluckedCavityKind::SealedAirSpring { .. } => (0.0, 0.0),
        };
        let k_air_sealed = match tuning.cavity {
            PluckedCavityKind::SealedAirSpring { cavity_vol_m3 } => {
                let v_cav = (cavity_vol_m3 * tuning.size_scale.powi(3)).clamp(1.5e-3, 1.2e-2);
                RHO_AIR * C_AIR * C_AIR / v_cav
            }
            PluckedCavityKind::HelmholtzOpen { .. } => 0.0,
        };
        let mut c_plates_dyn = 0.0_f64;

        let n_low = p.low_modes.len();
        let mut last_low_hz = t1_hz;
        for (k, mode) in p.low_modes.iter().enumerate() {
            let f_plate = t1_hz * mode.freq_ratio;
            let hz = match tuning.cavity {
                PluckedCavityKind::HelmholtzOpen { .. } => f_plate,
                PluckedCavityKind::SealedAirSpring { .. } => {
                    let w_sq = (TAU * f_plate).powi(2)
                        + k_air_sealed * (mode.area_m2 * mode.area_m2) / m_top;
                    w_sq.sqrt() / TAU
                }
            }
            .clamp(p.low_freq_clamp_hz.0, p.low_freq_clamp_hz.1);
            last_low_hz = hz;
            self.top_bank.freq_hz[k] = hz;
            let sig = PI * hz / (q_base * mode.q_rel).max(p.low_q_floor);
            self.top_bank.sigma_s_inv[k] = sig.clamp(p.low_sigma_clamp.0, p.low_sigma_clamp.1);

            let sign_h = if k % 2 == 0 { 1.0 } else { -1.0 };
            for z in 0..p.bridge_zones {
                let br_v = mode.zone_weights[z] * tuning.zone_gains[z] * inv_sqrt_m;
                self.bridge_v_acc[z].phi[k] = br_v;
                self.bridge_h_acc[z].phi[k] = p.bridge_h_ratio_low * br_v * sign_h;
            }
            if let PluckedCavityKind::HelmholtzOpen { a0_hz, .. } = tuning.cavity {
                let phi_area = mode.area_m2 * inv_sqrt_m;
                self.top_area_acc.phi[k] = phi_area;
                if hz > a0_hz * inv_sz * 1.15 && phi_area > 0.0 {
                    let wk = TAU * hz;
                    c_plates_dyn += (phi_area * phi_area) / (wk * wk - w_a0_open * w_a0_open);
                }
            }
            let near_field = if p.low_near_field {
                let kr = (TAU * hz / C_AIR) * r_mic;
                (1.0 + 0.5 / (1.0 + kr * kr)).sqrt()
            } else {
                1.0
            };
            let rad_amp = dist_gain * near_field * mode.rad_weight * inv_sqrt_m;
            let pan = (p.low_pan_num * inv_sqrt_r).min(p.low_pan_max) * sign_h;
            self.rad_l[k] = rad_amp * (1.0 + pan);
            self.rad_r[k] = rad_amp * (1.0 - pan);
        }

        match tuning.cavity {
            PluckedCavityKind::HelmholtzOpen {
                cavity_vol_m3,
                a0_hz,
                cav_rad_ratio,
            } => {
                let t1_rad_mono = 0.5 * (self.rad_l[0] + self.rad_r[0]);
                let t1_area = self.top_area_acc.phi[0].max(1e-4);
                self.cav_rad_scale = cav_rad_ratio * (t1_rad_mono / t1_area);
                let wall_ratio = (k_air_open * c_plates_dyn).clamp(0.0, 0.82);
                let a0_rigid = a0_hz * inv_sz * (1.0 + wall_ratio).sqrt();
                let cav_new = build_helmholtz_cavity(p, cavity_vol_m3, a0_rigid, q_base);
                if let Some(cav) = &mut self.cavity {
                    cav.mass_h = cav_new.mass_h;
                    cav.k_air = cav_new.k_air;
                    cav.r_h = cav_new.r_h;
                }
            }
            PluckedCavityKind::SealedAirSpring { .. } => {
                self.cav_rad_scale = 0.0;
            }
        }

        let f_anchor = if p.cont_start_from_last_low {
            last_low_hz
        } else {
            t1_hz
        };
        let f_start = (f_anchor * p.cont_start_ratio).max(p.cont_start_min_hz);
        let hf_fc = tuning.hf_rolloff_hz.max(1_400.0);
        populate_plate_continuum(
            &mut self.top_bank,
            &mut self.bridge_v_acc,
            &mut self.bridge_h_acc,
            &mut self.top_area_acc,
            &mut self.rad_l,
            &mut self.rad_r,
            &ContinuumParams {
                n_low,
                n_total: p.top_modes,
                f_start,
                f_end: p.cont_end_hz,
                f_max: p.cont_max_hz,
                jitter: p.cont_jitter,
                q_base: q_base * p.cont_q_scale,
                q_hf_drop: p.cont_q_hf_drop,
                q_ref_hz: p.cont_q_ref_hz,
                q_floor: p.cont_q_floor,
                sigma_scale: 1.0,
                sigma_clamp: p.cont_sigma_clamp,
                hf_fc,
                wood_lp_exp: p.cont_wood_lp_exp,
                bridge_lp_hz: p.cont_bridge_lp_hz,
                bridge_lp_exp: p.cont_bridge_lp_exp,
                coinc_hz: p.cont_coinc_hz,
                coinc_exp: p.cont_coinc_exp,
                rad_hf_exp: p.cont_rad_hf_exp,
                rad_hf_max: p.cont_rad_hf_max,
                bridge_amp: p.cont_bridge_amp,
                bridge_h_ratio: p.bridge_h_ratio_cont,
                rad_amp: p.cont_rad_amp,
                amp_var_scale: 0.18,
                dist_gain,
                inv_sqrt_m,
                pan_num: p.cont_pan_num,
                pan_max: p.cont_pan_max,
                inv_sqrt_r,
                zones: p.continuum_zones,
                zone_gains: &tuning.zone_gains,
            },
        );

        self.fdn_modes =
            core::array::from_fn(|i| (i * 4).min(p.fdn_subspace_modes.min(p.top_modes) - 1));
        self.si_base_sigma.copy_from_slice(&self.top_bank.sigma_s_inv[..p.top_modes]);
        for z in 0..p.bridge_zones {
            self.si_base_bv[z].copy_from_slice(&self.bridge_v_acc[z].phi[..p.top_modes]);
            self.si_base_bh[z].copy_from_slice(&self.bridge_h_acc[z].phi[..p.top_modes]);
        }
        self.si_base_rad_l.copy_from_slice(&self.rad_l[..p.top_modes]);
        self.si_base_rad_r.copy_from_slice(&self.rad_r[..p.top_modes]);
        self.si_base_cav_rad_scale = self.cav_rad_scale;

        fill_fdn_radiation_weights(
            &self.si_base_rad_l,
            &self.si_base_rad_r,
            &self.fdn_modes,
            p.fdn_rad_mult,
            0.2,
            1.0,
            &mut self.si_base_fdn_rad_l,
            &mut self.si_base_fdn_rad_r,
        );
        for ch in 0..FDN_CHANNELS {
            self.si_base_fdn_phi[ch] = p.fdn_port_angle;
            self.si_base_fdn_rt60_s[ch] =
                (tuning.room_rt60_s * (0.88 + 0.015 * ch as f64))
                    .clamp(p.fdn_rt60_clamp.0, p.fdn_rt60_clamp.1);
        }
        self.apply_bptt_overlay_and_finalize();
    }

    fn apply_bptt_overlay_and_finalize(&mut self) {
        let p = self.profile;
        let n_modes = p.top_modes;
        if self.bptt_active {
            for k in 0..n_modes {
                self.top_bank.sigma_s_inv[k] =
                    (self.si_base_sigma[k] * self.bptt_sigma_ratio[k]).clamp(0.5, 18_000.0);
                let adm_r = self.bptt_adm_ratio[k];
                for z in 0..p.bridge_zones {
                    self.bridge_v_acc[z].phi[k] = self.si_base_bv[z][k] * adm_r;
                    self.bridge_h_acc[z].phi[k] = self.si_base_bh[z][k] * adm_r;
                }
                let rad_r = self.bptt_rad_ratio[k];
                self.rad_l[k] = self.si_base_rad_l[k] * rad_r;
                self.rad_r[k] = self.si_base_rad_r[k] * rad_r;
            }
            let max_rt60 = p.fdn_rt60_clamp.1;
            let mut fdn_phi = [0.0_f64; FDN_CHANNELS];
            let mut fdn_rl = [0.0_f64; FDN_CHANNELS];
            let mut fdn_rr = [0.0_f64; FDN_CHANNELS];
            for ch in 0..FDN_CHANNELS {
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
            if self.cavity.is_some() {
                let base_t1 = 0.5 * (self.si_base_rad_l[0] + self.si_base_rad_r[0]);
                let cur_t1 = 0.5 * (self.rad_l[0] + self.rad_r[0]);
                if base_t1.abs() > 1e-12 {
                    self.cav_rad_scale =
                        self.si_base_cav_rad_scale * (cur_t1 / base_t1).clamp(0.4, 2.5);
                }
            }
        } else {
            self.top_bank.sigma_s_inv[..n_modes].copy_from_slice(&self.si_base_sigma);
            for z in 0..p.bridge_zones {
                self.bridge_v_acc[z].phi[..n_modes].copy_from_slice(&self.si_base_bv[z]);
                self.bridge_h_acc[z].phi[..n_modes].copy_from_slice(&self.si_base_bh[z]);
            }
            self.rad_l[..n_modes].copy_from_slice(&self.si_base_rad_l);
            self.rad_r[..n_modes].copy_from_slice(&self.si_base_rad_r);
            self.cav_rad_scale = self.si_base_cav_rad_scale;
            self.room.set_port_angles(&self.si_base_fdn_phi);
            for ch in 0..FDN_CHANNELS {
                self.room
                    .set_channel_rt60_seconds(ch, self.si_base_fdn_rt60_s[ch]);
            }
            self.room
                .set_radiation_weights(&self.si_base_fdn_rad_l, &self.si_base_fdn_rad_r);
        }
        self.room.set_room_mix(self.last_room_mix);
        self.finalize_caches();
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] (free of any Stage-2 BPTT overlay)
    /// across all `top_modes`. Multi-zone instruments report sign-preserving RMS bridge admittance
    /// across active zones.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        let p = self.profile;
        let n_modes = p.top_modes;
        let n_zones = p.bridge_zones;
        let mut bw_v = Vec::with_capacity(n_modes);
        let mut bw_h = Vec::with_capacity(n_modes);
        let mut rad_l = Vec::with_capacity(n_modes);
        let mut rad_r = Vec::with_capacity(n_modes);
        let inv_z = 1.0 / n_zones as f64;
        for k in 0..n_modes {
            if n_zones == 1 {
                bw_v.push(self.si_base_bv[0][k]);
                bw_h.push(self.si_base_bh[0][k]);
            } else {
                let (mut sv, mut sh, mut sum_v, mut sum_h) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for z in 0..n_zones {
                    let v = self.si_base_bv[z][k];
                    let h = self.si_base_bh[z][k];
                    sv += v * v;
                    sh += h * h;
                    sum_v += v;
                    sum_h += h;
                }
                bw_v.push((sv * inv_z).sqrt().copysign(if sum_v < 0.0 { -1.0 } else { 1.0 }));
                bw_h.push((sh * inv_z).sqrt().copysign(if sum_h < 0.0 { -1.0 } else { 1.0 }));
            }
            let eff = RayleighNearfieldFilter::transfer_magnitude(
                self.top_bank.freq_hz[k],
                self.plate_radius_m,
                self.mic_distance_m,
                self.rayleigh_dc_hz,
                self.rayleigh_baffle_order,
            );
            rad_l.push(self.si_base_rad_l[k] * eff);
            rad_r.push(self.si_base_rad_r[k] * eff);
        }
        let mut fdn_gain = Vec::with_capacity(FDN_CHANNELS);
        let sr = self.sample_rate_hz.max(1.0);
        let fdn = self.room.fdn();
        for ch in 0..FDN_CHANNELS {
            let tau = fdn.lens[ch] as f64 / sr;
            let rt60 = self.si_base_fdn_rt60_s[ch].max(1e-3);
            let g = (-6.907_755_278_982_137 * tau / rt60)
                .exp()
                .clamp(1e-6, 0.999_999_999);
            fdn_gain.push(g);
        }
        Ok(PassiveBodyBaseline {
            freq_hz: self.top_bank.freq_hz[..n_modes].to_vec(),
            sigma_s_inv: self.si_base_sigma.to_vec(),
            bw_v,
            bw_h,
            rad_l,
            rad_r,
            fdn_phi: self.si_base_fdn_phi.to_vec(),
            fdn_gain,
            fdn_rad_l: self.si_base_fdn_rad_l.to_vec(),
            fdn_rad_r: self.si_base_fdn_rad_r.to_vec(),
        })
    }

    /// Validates and caches a strictly passive Stage-2 [`PassiveBodyBpttPreset`] off the audio
    /// thread so subsequent RT `apply_tuning`/`prepare` calls stay strictly allocation-free.
    pub fn apply_body_bptt_preset(
        &mut self,
        preset: &PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        preset.validate()?;
        let baseline = self.body_bptt_baseline()?;
        let ops = preset.project(&baseline);
        let n_modes = self.profile.top_modes;
        let nm = n_modes.min(ops.sigma_s_inv.len());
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
        for k in nm..n_modes {
            self.bptt_sigma_ratio[k] = 1.0;
            self.bptt_adm_ratio[k] = 1.0;
            self.bptt_rad_ratio[k] = 1.0;
        }
        let max_rt60 = self.profile.fdn_rt60_clamp.1;
        let sr = self.sample_rate_hz.max(1.0);
        let fdn = self.room.fdn();
        for ch in 0..FDN_CHANNELS {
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
        self.apply_bptt_overlay_and_finalize();
        Ok(())
    }

    /// Clears any active Stage-2 [`PassiveBodyBpttPreset`] overlay and restores the
    /// un-attenuated SI baseline operators with zero heap allocations.
    pub fn clear_body_bptt_preset(&mut self) {
        self.bptt_sigma_ratio.fill(1.0);
        self.bptt_adm_ratio.fill(1.0);
        self.bptt_rad_ratio.fill(1.0);
        self.bptt_fdn_phi_ratio.fill(1.0);
        self.bptt_fdn_rt60_ratio.fill(1.0);
        self.bptt_fdn_rad_ratio.fill(1.0);
        self.bptt_active = false;
        self.apply_bptt_overlay_and_finalize();
    }

    fn finalize_caches(&mut self) {
        let p = self.profile;
        let n_modes = p.top_modes;
        for z in 0..p.bridge_zones {
            self.bridge_v_raw[z].copy_from_slice(&self.bridge_v_acc[z].phi[..n_modes]);
            self.bridge_h_raw[z].copy_from_slice(&self.bridge_h_acc[z].phi[..n_modes]);
        }
        self.top_area_raw.copy_from_slice(&self.top_area_acc.phi[..n_modes]);
        let _ = self.top_bank.prepare(self.sample_rate_hz);
        self.sync_active_caches();
    }

    /// Masks un-culled bridge and cavity-area geometric accesses against live
    /// `top_bank.omega_prewarped[k] > 0.0` and recomputes effective inverse inertias
    /// with zero heap allocation.
    pub fn sync_active_caches(&mut self) {
        let p = self.profile;
        let n_modes = p.top_modes;
        let padded = self.top_bank.padded_len;
        let n_low = p.low_modes.len();
        for z in 0..p.bridge_zones {
            let mut ev = 0.0_f64;
            let mut eh = 0.0_f64;
            for k in 0..n_modes {
                if self.top_bank.omega_prewarped[k] > 0.0 {
                    let bv = self.bridge_v_raw[z][k];
                    let bh = self.bridge_h_raw[z][k];
                    self.bridge_v_acc[z].phi[k] = bv;
                    self.bridge_h_acc[z].phi[k] = bh;
                    ev += bv * bv;
                    eh += bh * bh;
                } else {
                    self.bridge_v_acc[z].phi[k] = 0.0;
                    self.bridge_h_acc[z].phi[k] = 0.0;
                }
            }
            self.bridge_v_acc[z].phi[n_modes..padded].fill(0.0);
            self.bridge_h_acc[z].phi[n_modes..padded].fill(0.0);
            self.bridge_v_acc[z].eff_inv_mass = ev;
            self.bridge_h_acc[z].eff_inv_mass = eh;
            self.bridge_v_acc[z].window = 0..padded;
            self.bridge_h_acc[z].window = 0..padded;
        }
        let mut ea = 0.0_f64;
        for k in 0..n_low {
            if self.top_bank.omega_prewarped[k] > 0.0 {
                let a = self.top_area_raw[k];
                self.top_area_acc.phi[k] = a;
                ea += a * a;
            } else {
                self.top_area_acc.phi[k] = 0.0;
            }
        }
        self.top_area_acc.phi[n_low..padded].fill(0.0);
        self.top_area_acc.eff_inv_mass = ea;
        self.top_area_acc.window = 0..n_low;
    }

    /// Advances the coupled soundboard and optional Helmholtz cavity, returning
    /// `(midpoint_cavity_velocity, dissipated_j)`. Sealed shells return `0.0` velocity.
    #[inline]
    pub fn step_with_diss(&mut self, dt: f64) -> (f64, f64) {
        if let Some(cav) = &mut self.cavity {
            let u_h_prev = cav.p_h / cav.mass_h;
            let (_p_cav, diss) = DiracJunction::step_pneumatic_cavity_port_with_dissipation(
                cav,
                &mut self.top_bank,
                &self.top_area_acc,
                None,
                dt,
            );
            let u_h_next = cav.p_h / cav.mass_h;
            (0.5 * (u_h_prev + u_h_next), diss)
        } else {
            (0.0, self.top_bank.step_exact_simd_with_dissipation(None))
        }
    }

    /// Advances the studio `Fwht16` FDN (strictly bypassed when `room_mix == 0.0`).
    #[inline]
    pub fn step_fdn_with_diss(&mut self) -> ((f64, f64), f64) {
        self.room.step_modal_bank(&mut self.top_bank)
    }

    /// Projects stereo soundboard, optional soundhole monopole, and studio FDN radiation.
    #[inline]
    pub fn radiate_stereo(&self, u_h_mid: f64, fdn_lr: (f64, f64)) -> (f64, f64) {
        let p = &self.top_bank.p[..self.profile.top_modes];
        let cav = -self.cav_rad_scale * u_h_mid;
        (
            simd::dot_f64(self.simd_level, &self.rad_l, p) + cav + fdn_lr.0,
            simd::dot_f64(self.simd_level, &self.rad_r, p) + cav + fdn_lr.1,
        )
    }

    /// Enables or disables lossless audit mode across plate, optional cavity, and studio FDN.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.top_bank.set_lossless_audit(enabled);
        if let Some(cav) = &mut self.cavity {
            cav.set_lossless_audit(enabled);
        }
        self.room.set_lossless_audit(enabled);
    }

    /// Stored linear energy across soundboard and optional Helmholtz cavity (`J`).
    #[inline]
    pub fn plate_and_cavity_energy_j(&self) -> f64 {
        let mut e = self.top_bank.hamiltonian_energy_j();
        if let Some(cav) = &self.cavity {
            let v_top = self.top_bank.current_port_displacement(&self.top_area_acc);
            e += cav.kinetic_energy_j() + cav.coupled_potential_energy_j(v_top);
        }
        e
    }

    /// Stored wave energy in the studio FDN (`J`; strictly `0.0` at `room_mix == 0.0`).
    #[inline]
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.hamiltonian_energy_j()
    }

    /// Returns Gate G9 narrow-waist primitive usage counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.top_bank.usage_counters();
        if let Some(cav) = &self.cavity {
            c.merge(cav.usage_counters());
        }
        c.merge(self.room.usage_counters());
        c
    }
}

fn build_helmholtz_cavity(
    p: &PluckedBodyProfile,
    cavity_vol_m3: f64,
    a0_hz: f64,
    q_factor: f64,
) -> HelmholtzCavityPort {
    let k_air = RHO_AIR * C_AIR * C_AIR / cavity_vol_m3.max(1e-4);
    let w0 = TAU * a0_hz.clamp(p.cav_a0_clamp_hz.0, p.cav_a0_clamp_hz.1);
    let mass_h = k_air / (w0 * w0);
    let q_cav = (q_factor * p.cav_q_ratio).clamp(p.cav_q_clamp.0, p.cav_q_clamp.1);
    HelmholtzCavityPort {
        p_h: 0.0,
        q_h: 0.0,
        mass_h,
        k_air,
        r_h: w0 * mass_h / q_cav,
        lossless_audit: false,
        steps_executed: 0,
    }
}

/// Shared parameter block for [`populate_plate_continuum`].
pub struct ContinuumParams<'a> {
    /// Index of the first continuum mode (immediately after low discrete modes).
    pub n_low: usize,
    /// Total mode count in the soundboard bank.
    pub n_total: usize,
    /// Lower continuum frequency edge (`Hz`).
    pub f_start: f64,
    /// Upper target frequency edge (`Hz`).
    pub f_end: f64,
    /// Hard frequency ceiling after modal spacing jitter (`Hz`).
    pub f_max: f64,
    /// Relative deterministic spacing jitter amplitude.
    pub jitter: f64,
    /// Base quality factor at low frequencies.
    pub q_base: f64,
    /// High-frequency Q-drop coefficient.
    pub q_hf_drop: f64,
    /// Reference frequency (`Hz`) for Q-drop rolloff.
    pub q_ref_hz: f64,
    /// Minimum Q factor floor.
    pub q_floor: f64,
    /// Extra damping multiplier (e.g. `body_damping_scale`).
    pub sigma_scale: f64,
    /// Modal damping clamp `(min_s_inv, max_s_inv)`.
    pub sigma_clamp: (f64, f64),
    /// Wood viscoelastic HF rolloff corner (`Hz`).
    pub hf_fc: f64,
    /// Wood viscoelastic HF rolloff exponent.
    pub wood_lp_exp: f64,
    /// Bridge admittance lowpass corner (`Hz`).
    pub bridge_lp_hz: f64,
    /// Bridge admittance lowpass exponent.
    pub bridge_lp_exp: f64,
    /// Coincidence radiation corner (`Hz`).
    pub coinc_hz: f64,
    /// Coincidence radiation exponent.
    pub coinc_exp: f64,
    /// Continuum radiation slope exponent `(f / f_start)^exp`.
    pub rad_hf_exp: f64,
    /// Maximum continuum radiation boost.
    pub rad_hf_max: f64,
    /// Continuum bridge access scale factor.
    pub bridge_amp: f64,
    /// Horizontal-to-vertical bridge-rocking ratio.
    pub bridge_h_ratio: f64,
    /// Continuum radiation scale factor.
    pub rad_amp: f64,
    /// Mode-to-mode amplitude variation coefficient (`0.88 + amp_var_scale * |cos|`).
    pub amp_var_scale: f64,
    /// Distance gain factor (`dist_gain_num / r_mic`).
    pub dist_gain: f64,
    /// Inverse square root of effective top-plate modal mass (`kg^-0.5`).
    pub inv_sqrt_m: f64,
    /// Stereo pan numerator (`pan_num / sqrt(r_mic)`).
    pub pan_num: f64,
    /// Maximum stereo pan magnitude.
    pub pan_max: f64,
    /// Inverse square root of microphone distance (`m^-0.5`).
    pub inv_sqrt_r: f64,
    /// Spatial bridge-zone profiles (`1..=3` zones).
    pub zones: &'a [PluckedContinuumZone],
    /// Per-zone bridge coupling gains.
    pub zone_gains: &'a [f64],
}

/// Populates the orthotropic high-frequency soundboard continuum across `top_bank`,
/// bridge-zone accesses, `top_area_acc`, and stereo radiation arrays.
#[allow(clippy::too_many_arguments)]
pub fn populate_plate_continuum(
    top_bank: &mut ModalBank,
    bridge_v_acc: &mut [ModalAccess],
    bridge_h_acc: &mut [ModalAccess],
    top_area_acc: &mut ModalAccess,
    rad_l: &mut [f64],
    rad_r: &mut [f64],
    c: &ContinuumParams<'_>,
) {
    let rem = (c.n_total - c.n_low) as f64;
    let log_step = (c.f_end / c.f_start).ln() / (rem - 1.0).max(1.0);
    let dens_norm = log_step.powf(0.25);

    for idx in c.n_low..c.n_total {
        let u = (idx - c.n_low) as f64 / (rem - 1.0).max(1.0);
        let jitter = 1.0 + c.jitter * ((idx as f64 * 1.618_033_988_7) * PI).sin();
        let hz = (c.f_start * (c.f_end / c.f_start).powf(u) * jitter).min(c.f_max);
        top_bank.freq_hz[idx] = hz;

        let q_wood =
            (c.q_base / (1.0 + c.q_hf_drop * (hz / c.q_ref_hz).powf(0.55))).max(c.q_floor);
        let sigma = (PI * hz / q_wood) * c.sigma_scale;
        top_bank.sigma_s_inv[idx] = sigma.clamp(c.sigma_clamp.0, c.sigma_clamp.1);

        let wood_lp = 1.0 / (1.0 + (hz / c.hf_fc).powi(2)).powf(c.wood_lp_exp);
        let bridge_lp = 1.0 / (1.0 + (hz / c.bridge_lp_hz).powi(2)).powf(c.bridge_lp_exp);
        let coinc = (1.0 + (hz / c.coinc_hz).powi(2)).powf(c.coinc_exp);
        let rad_hf = ((hz / c.f_start).powf(c.rad_hf_exp) * coinc).clamp(1.0, c.rad_hf_max);

        let sgn = if (idx as f64 * 2.399_963_229_7).sin() >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let amp_var = 0.88 + c.amp_var_scale * (idx as f64 * E).cos().abs();
        let h_cos = (idx as f64 * 1.732_050_8).cos();
        for (z, zp) in c.zones.iter().enumerate() {
            let zw = (zp.base + zp.slope * u).max(zp.min_weight) * c.zone_gains[z];
            let br_v = sgn * c.bridge_amp * dens_norm * bridge_lp * amp_var * zw * c.inv_sqrt_m;
            bridge_v_acc[z].phi[idx] = br_v;
            bridge_h_acc[z].phi[idx] = c.bridge_h_ratio * br_v * h_cos;
        }
        top_area_acc.phi[idx] = 0.0;

        let rad_amp =
            sgn * c.dist_gain * c.rad_amp * dens_norm * rad_hf * wood_lp * amp_var * c.inv_sqrt_m;
        let pan = (c.pan_num * c.inv_sqrt_r).min(c.pan_max) * (idx as f64 * 1.29).sin();
        rad_l[idx] = rad_amp * (1.0 + pan);
        rad_r[idx] = rad_amp * (1.0 - pan);
    }
}

/// Computes balanced stereo `Fwht16` studio FDN radiation weights from representative
/// soundboard radiation modes.
#[allow(clippy::too_many_arguments)]
pub fn fill_fdn_radiation_weights(
    rad_l: &[f64],
    rad_r: &[f64],
    sample_modes: &[usize; FDN_CHANNELS],
    rad_mult: f64,
    rms_floor: f64,
    wet_gain: f64,
    out_l: &mut [f64; FDN_CHANNELS],
    out_r: &mut [f64; FDN_CHANNELS],
) {
    let max_idx = rad_l.len().min(rad_r.len()).saturating_sub(1);
    let mut fdn_rad_sq = 0.0_f64;
    for &m in sample_modes {
        let k = m.min(max_idx);
        fdn_rad_sq += 0.5 * (rad_l[k] * rad_l[k] + rad_r[k] * rad_r[k]);
    }
    let scale = wet_gain * rad_mult * fdn_rad_sq.sqrt().max(rms_floor);
    let norm = 1.0 / (FDN_CHANNELS as f64).sqrt();
    for ch in 0..FDN_CHANNELS {
        let sign = if ch % 4 < 2 { 1.0 } else { -1.0 };
        if ch % 2 == 0 {
            out_l[ch] = norm * sign * scale;
            out_r[ch] = 0.0;
        } else {
            out_l[ch] = 0.0;
            out_r[ch] = norm * sign * scale;
        }
    }
}

/// Builds a close-mic studio 16-channel `Fwht16` [`UnitaryFdnBank`] with prime delays
/// scaled from 48 kHz and passive 1-pole HF absorption.
pub fn build_studio_fdn(
    primes_48k: &[f64; FDN_CHANNELS],
    rt60_s: f64,
    rt60_clamp: (f64, f64),
    lp_hz: f64,
    sr_hz: f64,
) -> Result<UnitaryFdnBank, &'static str> {
    let delays: Vec<f64> = primes_48k.iter().map(|&s| s / 48_000.0).collect();
    let rt60s: Vec<f64> = (0..FDN_CHANNELS)
        .map(|ch| (rt60_s * (0.88 + 0.015 * ch as f64)).clamp(rt60_clamp.0, rt60_clamp.1))
        .collect();
    UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        lp_hz,
        sr_hz,
        96_000.0_f64.max(sr_hz),
    )
}
