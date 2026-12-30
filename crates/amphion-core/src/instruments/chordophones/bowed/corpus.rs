//! Shared coupled arched spruce/maple corpus, maple bridge hill, f-hole
//! [`HelmholtzCavityPort`], 3D retarded Rayleigh–Sommerfeld multi-microphone
//! radiation ([`ModalRayleighArray`] with `StereoORTF` pair and retarded f-hole
//! monopole apertures), strictly feed-forward stereo [`FeedForwardRoom`],
//! zero-alloc Stage-2 [`PassiveBodyBpttPreset`] support, and GPU table export.

use super::params::{BowedFamilyProfile, BowedPhysicalParams, LOW_CORPUS_MODES, LowModeAnchor};
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::{PassiveBodyBaseline, PassiveBodyBpttPreset};
use crate::math::simd;
use crate::phs::radiation::{
    AirMedium, AperturePort3D, Element3D, MicArrayPreset, RayleighMicArray,
};
use crate::phs::{
    DiracJunction, EnergyLedger, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use crate::room::{FeedForwardRoom, RoomSpec};
use fearless_simd::Level;
use std::f64::consts::{E, PI, TAU};

/// Number of arched-spruce/maple corpus shell modes (multiple of `SIMD_PAD = 8`).
pub const CORPUS_MODES: usize = 128;
/// Number of unitary close-mic studio FDN channels (`Fwht16`).
pub const BOWED_FDN_CH: usize = 16;

const PLATE_GRID_X: usize = 4;
const PLATE_GRID_Y: usize = 6;
const PLATE_ELEMS: usize = PLATE_GRID_X * PLATE_GRID_Y;
const MAX_AUDIO_SR_HZ: f64 = 192_000.0;

/// Coupled arched spruce/maple corpus + f-hole Helmholtz cavity + 3D retarded
/// Rayleigh–Sommerfeld radiation + strictly feed-forward studio chamber room.
#[derive(Clone, Debug)]
pub struct BowedCorpus {
    /// Arched spruce top + maple back + bridge-hill modal shell (`PrewarpedCayley`).
    pub shell_bank: ModalBank,
    /// F-hole compressible air cavity oscillator (`A_0`).
    pub cavity: HelmholtzCavityPort,
    /// Strictly feed-forward stereo studio chamber (early image sources + 16-ch FWHT FDN).
    /// Zero feedback into `shell_bank` and bit-exact dry at `room_mix == 0.0`.
    pub room: FeedForwardRoom,
    /// Cold-path parameter/GPU export descriptor synced with `room` (`sin_port == 0.0` always).
    fdn_export: UnitaryFdnBank,
    /// 3D retarded Rayleigh–Sommerfeld ORTF stereo array covering arched spruce plate
    /// modes (finite-patch Fresnel-bandlimited `dv_e/dt` acceleration) and both symmetric f-hole apertures.
    rayleigh: RayleighMicArray,
    phi_elem_mode: Box<[f64]>,
    elem_vel_buf: Box<[f64]>,
    elem_lp_state: Box<[f64]>,
    patch_tau_s: f64,
    patch_lp_alpha: f64,
    prev_u_out: f64,
    simd_level: Level,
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
    /// Left stereo radiation weights across `shell_bank` (BPTT & GPU export surface).
    pub rad_l: Box<[f64]>,
    /// Right stereo radiation weights across `shell_bank` (BPTT & GPU export surface).
    pub rad_r: Box<[f64]>,
    sample_rate_hz: f64,
    core_oversample: usize,
    fdn_port_angle: f64,
    fdn_rad_scale: f64,
    si_pa_scale: f64,
    max_fdn_wet: f64,
    effective_room_mix: f64,
    fdn_steps: u64,
    pending_room_diss_j: f64,
    lossless_audit: bool,
    fhole_avg_dist_m: f64,
    prev_u_h_mid: f64,
    // Pre-allocated RT-safe scratch buffers mapping live `rad_ratio` onto `rayleigh`.
    rayleigh_base_rad: Box<[f64]>,
    rad_p_scratch: Box<[f64]>,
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
        let max_sr = sample_rate_hz.max(MAX_AUDIO_SR_HZ);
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
        let room_spec = build_bowed_room_spec(profile, params);
        let room = FeedForwardRoom::new(room_spec, sample_rate_hz, max_sr)?;
        let fdn_export = build_export_fdn(
            &profile.fdn_primes_48k,
            params.room_fdn_rt60_s,
            profile.fdn_lp_cutoff_hz,
            sample_rate_hz,
            max_sr,
        )?;
        let max_fdn_wet = profile
            .param_bounds
            .iter()
            .find(|b| b.name == "room.fdn_wet")
            .map(|b| b.max)
            .unwrap_or(0.14)
            .max(1e-3);

        let geom = BowedPlateGeometry::from_profile(profile);
        let placeholder_mics = MicArrayPreset::StereoORTF {
            distance_m: geom.mic_dist_m,
        }
        .capsules()?;
        let air = AirMedium::standard_20c();
        let patch_area = geom.elements.first().map_or(1e-3, |e| e.area_m2);
        let patch_tau_s = ((patch_area / PI).sqrt() / air.c_air).max(1e-6);
        let patch_lp_alpha = (-1.0 / (sample_rate_hz * patch_tau_s)).exp();
        let rayleigh = RayleighMicArray::new_with_max_sample_rate(
            &geom.elements,
            &geom.apertures,
            &placeholder_mics,
            air,
            sample_rate_hz,
            max_sr,
        )?;

        let zeros = vec![0.0; CORPUS_MODES];
        let bridge_v_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let bridge_l_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);
        let cavity_area_acc = ModalAccess::from_normalized(&zeros, shell_bank.padded_len);

        let mut corpus = Self {
            shell_bank,
            cavity,
            room,
            fdn_export,
            rayleigh,
            phi_elem_mode: vec![0.0; PLATE_ELEMS * CORPUS_MODES].into_boxed_slice(),
            elem_vel_buf: vec![0.0; PLATE_ELEMS].into_boxed_slice(),
            elem_lp_state: vec![0.0; PLATE_ELEMS].into_boxed_slice(),
            patch_tau_s,
            patch_lp_alpha,
            prev_u_out: 0.0,
            simd_level: Level::new(),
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
            fdn_rad_scale: 1.0,
            si_pa_scale: geom.si_pa_scale,
            max_fdn_wet,
            effective_room_mix: 0.0,
            fdn_steps: 0,
            pending_room_diss_j: 0.0,
            lossless_audit: false,
            fhole_avg_dist_m: geom.fhole_avg_dist_m,
            prev_u_h_mid: 0.0,
            rayleigh_base_rad: vec![1.0; CORPUS_MODES].into_boxed_slice(),
            rad_p_scratch: vec![0.0; CORPUS_MODES].into_boxed_slice(),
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
        corpus.apply_params(profile, params, 1.0, 0.5);
        corpus.rebuild_rayleigh(profile)?;
        Ok(corpus)
    }

    /// Rebuilds the 3D retarded [`RayleighMicArray`] and modal surface velocity projection
    /// matrix from live `shell_bank` frequencies and `si_base_rad_l/r`. Cold-path only (allocates).
    pub fn rebuild_rayleigh(&mut self, profile: &BowedFamilyProfile) -> Result<(), &'static str> {
        let geom = BowedPlateGeometry::from_profile(profile);
        let mics = MicArrayPreset::StereoORTF {
            distance_m: geom.mic_dist_m,
        }
        .capsules()?;
        let air = AirMedium::standard_20c();
        let n_elems = geom.elements.len();
        let patch_area = geom.elements.first().map_or(1e-3, |e| e.area_m2);
        // Beranek finite-piston Fresnel diffraction time constant `tau = a_patch / c_0`
        // (`a_patch = sqrt(dS / pi)`): exact `j*w` acceleration below `ka_patch = 1` and
        // exact finite-patch plane-wave limit above `ka_patch = 1` (eliminates coarse-grid
        // point-source `+6 dB/oct` inflation on low corpus modes driven above resonance).
        let patch_tau_s = ((patch_area / PI).sqrt() / air.c_air).max(1e-6);
        let dt = 1.0 / self.sample_rate_hz.max(1.0);
        let patch_lp_alpha = (-dt / patch_tau_s).exp();
        let mut phi_em = vec![0.0_f64; n_elems * CORPUS_MODES];

        let mut base_rad = vec![1.0_f64; CORPUS_MODES];
        for k in 0..CORPUS_MODES {
            let hz = self.shell_bank.freq_hz[k].max(1.0);
            let w = TAU * hz;
            let (sn_h, cs_h) = (-w * dt).sin_cos();
            let h_patch_mag = (patch_lp_alpha / patch_tau_s)
                * ((1.0 - cs_h).hypot(-sn_h)
                    / (1.0 - patch_lp_alpha * cs_h)
                        .hypot(-patch_lp_alpha * sn_h)
                        .max(1e-12));
            let target_rad = 0.5 * (self.si_base_rad_l[k] + self.si_base_rad_r[k]);
            base_rad[k] = target_rad.abs().max(1e-12);
            let target_pa_per_p = target_rad * self.si_pa_scale;

            // Evaluate normalized spatial plate eigenmode shape at all arched patches.
            let mut raw = [0.0_f64; PLATE_ELEMS];
            for e in 0..n_elems {
                raw[e] = plate_mode_shape(k, geom.uv[e][0], geom.uv[e][1]);
            }

            // Compute exact unit-shape complex retarded transfer `|H_patch(e^{jw dt}) * G_{k,m}|`
            // at the ORTF pair so calibration gain holds identically at modal resonance while
            // preserving genuine broadband 3D retarded ITD, ILD, cardioid directivity, and
            // finite-patch Fresnel diffraction across all 24 arched patches.
            let mut mag_sum = 0.0_f64;
            for mic in &mics {
                let r_bulk = dist3(geom.centroid_m, mic.pos_m);
                let (mut g_re, mut g_im) = (0.0_f64, 0.0_f64);
                for (e, elem) in geom.elements.iter().enumerate() {
                    let (r_em, u_mic) = dist_and_unit(elem.pos_m, mic.pos_m);
                    let cos_phi = dot3(elem.normal_unit, u_mic).max(0.0);
                    let cos_theta = dot3(mic.aim_unit, [-u_mic[0], -u_mic[1], -u_mic[2]]);
                    let directivity = mic.pattern.gain(cos_theta);
                    let coeff =
                        (air.rho_air * elem.area_m2 / (2.0 * PI * r_em)) * directivity * cos_phi;
                    let d_tau = (r_em - r_bulk) / air.c_air;
                    let (sn, cs) = (-w * d_tau).sin_cos();
                    let amp = coeff * raw[e];
                    g_re += amp * cs;
                    g_im += amp * sn;
                }
                mag_sum += h_patch_mag * g_re.hypot(g_im);
            }
            let unit_pa = 0.5 * mag_sum;
            let scale = if unit_pa > 1e-18 {
                target_pa_per_p / unit_pa
            } else {
                0.0
            };
            for e in 0..n_elems {
                phi_em[e * CORPUS_MODES + k] = raw[e] * scale;
            }
        }

        let rayleigh = RayleighMicArray::new_with_max_sample_rate(
            &geom.elements,
            &geom.apertures,
            &mics,
            air,
            self.sample_rate_hz,
            self.sample_rate_hz.max(MAX_AUDIO_SR_HZ),
        )?;
        self.rayleigh = rayleigh;
        self.phi_elem_mode = phi_em.into_boxed_slice();
        self.elem_vel_buf = vec![0.0; n_elems].into_boxed_slice();
        self.elem_lp_state = vec![0.0; n_elems].into_boxed_slice();
        self.patch_tau_s = patch_tau_s;
        self.patch_lp_alpha = patch_lp_alpha;
        self.prev_u_out = 0.0;
        self.rayleigh_base_rad.copy_from_slice(&base_rad);
        self.si_pa_scale = geom.si_pa_scale;
        self.fhole_avg_dist_m = geom.fhole_avg_dist_m;
        Ok(())
    }

    /// Borrows the cold-path [`UnitaryFdnBank`] export descriptor (`sin_port == 0.0` always;
    /// the live audio room is strictly feed-forward [`Self::room`]).
    #[inline]
    pub fn fdn(&self) -> &UnitaryFdnBank {
        &self.fdn_export
    }

    /// Borrows the un-attenuated SI longitudinal rosin-bridge admittance vector `[CORPUS_MODES]`.
    #[inline]
    pub fn bridge_long_admittance(&self) -> &[f64] {
        &self.si_base_bl
    }

    /// Sets live feed-forward room mix (`0.0` = bit-exact dry passthrough and state flush).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        if room_mix.is_finite() {
            let clamped = room_mix.clamp(0.0, 1.0);
            if clamped <= 1e-6 {
                self.flush_room_energy();
                self.effective_room_mix = 0.0;
            } else {
                self.effective_room_mix = clamped;
            }
        }
    }

    /// Re-discretizes shell modes, cavity, 3D Rayleigh array, and feed-forward room
    /// for `sample_rate_hz` with zero heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.core_oversample = if sample_rate_hz < 64_000.0 { 2 } else { 1 };
        let core_sr = sample_rate_hz * self.core_oversample as f64;
        self.shell_bank.prepare(core_sr)?;
        self.cavity.prepare(core_sr)?;
        self.rayleigh.prepare(sample_rate_hz)?;
        self.patch_lp_alpha = (-1.0 / (sample_rate_hz * self.patch_tau_s.max(1e-6))).exp();
        self.elem_lp_state.fill(0.0);
        self.prev_u_out = 0.0;
        self.room.prepare(sample_rate_hz)?;
        self.fdn_export.prepare(sample_rate_hz)?;
        for ch in 0..BOWED_FDN_CH {
            self.fdn_export.set_port_angle(ch, 0.0);
        }
        self.prev_u_h_mid = 0.0;
        Ok(())
    }

    /// Clears dynamic modal, Helmholtz, Rayleigh delay, and room state without allocating.
    pub fn reset(&mut self) {
        self.shell_bank.reset();
        self.cavity.reset();
        self.rayleigh.reset();
        self.elem_lp_state.fill(0.0);
        self.prev_u_out = 0.0;
        self.room.reset();
        self.fdn_export.reset();
        self.prev_u_h_mid = 0.0;
        self.pending_room_diss_j = 0.0;
    }

    /// Rebuilds corpus eigenfrequencies, bridge-hill mobilities, radiation weights, cavity,
    /// and feed-forward room parameters cleanly in-place without allocating.
    pub fn apply_params(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        size_scale: f64,
        room_mix_macro: f64,
    ) {
        self.build_si_baseline_in_place(profile, params, size_scale);
        let max_rt60 = profile
            .param_bounds
            .iter()
            .find(|b| b.name == "room.fdn_rt60_s")
            .map(|b| b.max)
            .unwrap_or(0.95);
        let mut rt60_sum = 0.0_f64;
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
            for ch in 0..BOWED_FDN_CH {
                let max_ch_rt60 = (max_rt60 * 1.15).max(self.si_base_fdn_rt60_s[ch]);
                let rt60 = (self.si_base_fdn_rt60_s[ch] * self.bptt_fdn_rt60_ratio[ch])
                    .clamp(0.05, max_ch_rt60);
                rt60_sum += rt60;
                self.fdn_export
                    .set_rt60_seconds(ch, rt60, self.sample_rate_hz);
                self.fdn_export.rad_l[ch] =
                    self.si_base_fdn_rad_l[ch] * self.bptt_fdn_rad_ratio[ch];
                self.fdn_export.rad_r[ch] =
                    self.si_base_fdn_rad_r[ch] * self.bptt_fdn_rad_ratio[ch];
                // Feed-forward room never feeds back into `shell_bank`.
                self.fdn_export.set_port_angle(ch, 0.0);
            }
        } else {
            for ch in 0..BOWED_FDN_CH {
                let rt60 = self.si_base_fdn_rt60_s[ch].clamp(0.05, 20.0);
                rt60_sum += rt60;
                self.fdn_export
                    .set_rt60_seconds(ch, rt60, self.sample_rate_hz);
                self.fdn_export.rad_l[ch] = self.si_base_fdn_rad_l[ch];
                self.fdn_export.rad_r[ch] = self.si_base_fdn_rad_r[ch];
                self.fdn_export.set_port_angle(ch, 0.0);
            }
        }

        let avg_rt60 = (rt60_sum / BOWED_FDN_CH as f64).clamp(0.05, 20.0);
        let rt60_hi = (0.58 * avg_rt60).clamp(0.05, 20.0);
        let fc = profile.fdn_lp_cutoff_hz.clamp(100.0, 12_000.0);
        let _ = self.room.set_rt60(avg_rt60, rt60_hi, fc);

        let wet_norm = (params.room_fdn_wet / self.max_fdn_wet).clamp(0.0, 1.0);
        let effective_mix = if room_mix_macro <= 1e-6 || wet_norm <= 1e-12 {
            0.0
        } else {
            (room_mix_macro * wet_norm).clamp(0.0, 1.0)
        };
        if effective_mix == 0.0 {
            self.flush_room_energy();
        }
        self.effective_room_mix = effective_mix;
        self.finalize_modal_caches();
    }

    fn flush_room_energy(&mut self) {
        let e_room = self.room.fdn_energy_j();
        if e_room > 0.0 {
            self.pending_room_diss_j += e_room;
            self.room.reset();
        }
    }

    /// Takes any room energy flushed by a wet->dry transition for exact Gate-G3 accounting.
    #[inline]
    pub fn take_pending_room_dissipation_j(&mut self) -> f64 {
        let d = self.pending_room_diss_j;
        self.pending_room_diss_j = 0.0;
        d
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] (free of any active BPTT overlay)
    /// for Stage-2 BPTT training or preset application.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        let mut fdn_gain = Vec::with_capacity(BOWED_FDN_CH);
        let sr = self.sample_rate_hz.max(1.0);
        for ch in 0..BOWED_FDN_CH {
            let tau = self.fdn_export.lens[ch] as f64 / sr;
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
        room_mix_macro: f64,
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
        for ch in 0..BOWED_FDN_CH {
            if ch < ops.fdn_gain.len() {
                let base_phi = self.si_base_fdn_phi[ch].max(1e-9);
                self.bptt_fdn_phi_ratio[ch] = (ops.fdn_phi[ch] / base_phi).clamp(0.0, 20.0);
                let g = ops.fdn_gain[ch].clamp(1e-6, 0.999_999);
                let tau = self.fdn_export.lens[ch] as f64 / sr;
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
        self.apply_params(profile, params, size_scale, room_mix_macro);
        Ok(())
    }

    /// Clears any cached Stage-2 BPTT override and restores pure Stage-1 SI operators.
    pub fn clear_bptt_preset(
        &mut self,
        profile: &BowedFamilyProfile,
        params: &BowedPhysicalParams,
        size_scale: f64,
        room_mix_macro: f64,
    ) {
        self.bptt_active = false;
        self.bptt_sigma_ratio.fill(1.0);
        self.bptt_adm_ratio.fill(1.0);
        self.bptt_rad_ratio.fill(1.0);
        self.bptt_fdn_phi_ratio = [1.0; BOWED_FDN_CH];
        self.bptt_fdn_rt60_ratio = [1.0; BOWED_FDN_CH];
        self.bptt_fdn_rad_ratio = [1.0; BOWED_FDN_CH];
        self.apply_params(profile, params, size_scale, room_mix_macro);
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
        let k_air = crate::phs::RHO_AIR * crate::phs::C_AIR * crate::phs::C_AIR
            / profile.cavity_vol_m3.max(1e-6);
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

        // 2. Arched spruce/maple upper shell continuum (`Q ~ 18..30` wood damping + orthotropic
        //    plate eigenmode spatial distribution restoring pole-zero wood formants).
        let f_start = (b1p * profile.continuum_start_ratio).max(b1p * 1.22);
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

            let (mx, my) = orthotropic_orders(idx);
            let sgn_b = if (mx + my) % 2 == 0 { 1.0 } else { -1.0 };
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

    /// Computes instantaneous physical f-hole monopole acoustic pressure
    /// `p_h = -(rho_0 / (4 pi R)) * dU_h/dt` (Pa, scaled by `cavity.rad_mix`) for telemetry.
    #[inline]
    pub fn cavity_rad_mono(&self, u_h_mid: f64, params: &BowedPhysicalParams) -> f64 {
        let du_dt = (u_h_mid - self.prev_u_h_mid) * self.sample_rate_hz;
        -(crate::phs::RHO_AIR / (4.0 * PI * self.fhole_avg_dist_m)) * params.cavity_rad_mix * du_dt
    }

    /// Evaluates dry 3D retarded Rayleigh–Sommerfeld ORTF stereo acoustic pressure (in
    /// normalized audio units via `1 / si_pa_scale`) from exact causal surface acceleration
    /// `dv_e/dt` across the 24 arched spruce patches plus both symmetric f-hole monopole
    /// apertures. Zero heap allocation, zero sub-resonance forcing inflation, zero DC offset.
    pub fn radiate_dry_stereo(
        &mut self,
        u_h_mid: f64,
        params: &BowedPhysicalParams,
    ) -> (f64, f64) {
        let u_out = -0.5 * params.cavity_rad_mix * u_h_mid;
        self.prev_u_h_mid = u_h_mid;
        let du_out_dt = (u_out - self.prev_u_out) * self.sample_rate_hz;
        self.prev_u_out = u_out;
        let ap_accels = [du_out_dt, du_out_dt];

        let mut needs_scale = self.bptt_active;
        if !needs_scale {
            for k in 0..CORPUS_MODES {
                let live_mag = 0.5 * (self.rad_l[k].abs() + self.rad_r[k].abs());
                if (live_mag - self.rayleigh_base_rad[k]).abs() > 1e-6 * self.rayleigh_base_rad[k] {
                    needs_scale = true;
                    break;
                }
            }
        }
        let p_slice: &[f64] = if needs_scale {
            for k in 0..CORPUS_MODES {
                let live_mag = 0.5 * (self.rad_l[k].abs() + self.rad_r[k].abs());
                let ratio = (live_mag / self.rayleigh_base_rad[k].max(1e-12)).clamp(0.0, 20.0);
                self.rad_p_scratch[k] = self.shell_bank.p[k] * ratio;
            }
            &self.rad_p_scratch
        } else {
            &self.shell_bank.p[..CORPUS_MODES]
        };

        let n_elems = self.elem_vel_buf.len();
        let lvl = self.simd_level;
        let alpha = self.patch_lp_alpha;
        let one_minus_alpha = 1.0 - alpha;
        let inv_tau = 1.0 / self.patch_tau_s.max(1e-9);
        for e in 0..n_elems {
            let row = &self.phi_elem_mode[e * CORPUS_MODES..(e + 1) * CORPUS_MODES];
            let v_e = simd::dot_f64(lvl, row, p_slice);
            let lp = alpha * self.elem_lp_state[e] + one_minus_alpha * v_e;
            self.elem_lp_state[e] = lp;
            self.elem_vel_buf[e] = (v_e - lp) * inv_tau;
        }
        let (pl_pa, pr_pa) = self
            .rayleigh
            .step_stereo_with_accel(&self.elem_vel_buf, &ap_accels);
        let inv_pa = 1.0 / self.si_pa_scale.max(1e-12);
        (pl_pa * inv_pa, pr_pa * inv_pa)
    }

    /// Passes dry stereo pressure through the strictly feed-forward studio chamber room
    /// (bit-exact dry at `room_mix == 0.0` or in `lossless_audit`). Returns
    /// `((out_l, out_r), room_ledger)`.
    pub fn process_room_stereo(&mut self, dry_l: f64, dry_r: f64) -> ((f64, f64), EnergyLedger) {
        if self.lossless_audit || self.effective_room_mix <= 1e-6 {
            let flushed = self.take_pending_room_dissipation_j();
            if self.room.fdn_energy_j() > 0.0 {
                let e = self.room.fdn_energy_j();
                self.room.reset();
                return (
                    (dry_l, dry_r),
                    EnergyLedger {
                        dissipated_j: flushed + e,
                        ..EnergyLedger::default()
                    },
                );
            }
            return (
                (dry_l, dry_r),
                EnergyLedger {
                    dissipated_j: flushed,
                    ..EnergyLedger::default()
                },
            );
        }
        let flushed = self.take_pending_room_dissipation_j();
        let out = self
            .room
            .process_stereo(dry_l, dry_r, self.effective_room_mix);
        self.fdn_steps += 1;
        let mut led = self.room.last_step_energy();
        led.dissipated_j += flushed;
        (out, led)
    }

    /// Sets lossless Hamiltonian audit mode across shell, Helmholtz cavity, and room.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        self.shell_bank.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        self.fdn_export.set_lossless_audit(enabled);
        if enabled {
            self.room.reset();
            self.pending_room_diss_j = 0.0;
        }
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

    /// Stored feed-forward room recursive FDN acoustic energy (J, `0.0` at dry `room_mix == 0`).
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.fdn_energy_j()
    }

    /// Narrow-waist execution counters for Gate G9.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.shell_bank.usage_counters();
        c.merge(self.cavity.usage_counters());
        c.fdn_steps += self.fdn_steps;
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
            &self.fdn_export,
            &self.fdn_modes,
            512,
            self.sample_rate_hz,
        );
        let mix = self.effective_room_mix as f32;
        for ch in 0..tbl.fdn_channels {
            let base = ch * 5;
            if mix <= 1e-6 {
                tbl.fdn_params_f32[base] = 1.0;
                tbl.fdn_params_f32[base + 1] = 0.0;
                tbl.fdn_params_f32[base + 3] = 0.0;
                tbl.fdn_params_f32[base + 4] = 0.0;
            } else {
                tbl.fdn_params_f32[base + 3] *= mix;
                tbl.fdn_params_f32[base + 4] *= mix;
            }
        }
        tbl
    }
}

struct BowedPlateGeometry {
    elements: Vec<Element3D>,
    uv: Vec<[f64; 2]>,
    apertures: Vec<AperturePort3D>,
    centroid_m: [f64; 3],
    mic_dist_m: f64,
    fhole_avg_dist_m: f64,
    si_pa_scale: f64,
}

impl BowedPlateGeometry {
    fn from_profile(profile: &BowedFamilyProfile) -> Self {
        let vol = profile.cavity_vol_m3.max(1e-5);
        let vol_scale = (vol / 0.0020).clamp(0.5, 30.0);
        let depth_m = 0.042 * vol_scale.powf(0.45);
        let area_m2 = vol / depth_m;
        let width_m = (area_m2 / 2.0).sqrt();
        let height_m = 2.0 * width_m;
        let arch_m = 0.015 * (width_m / 0.154);
        let mic_dist_m = (0.45 * vol_scale.powf(0.18)).clamp(0.35, 1.20);

        let dx = width_m / PLATE_GRID_X as f64;
        let dy = height_m / PLATE_GRID_Y as f64;
        let patch_area = dx * dy;
        let mut elements = Vec::with_capacity(PLATE_ELEMS);
        let mut uv = Vec::with_capacity(PLATE_ELEMS);
        let mut centroid_z = 0.0_f64;
        for iy in 0..PLATE_GRID_Y {
            let v = (iy as f64 + 0.5) / PLATE_GRID_Y as f64;
            let y = (v - 0.5) * height_m;
            let cy = (PI * (v - 0.5)).cos();
            let dcy = -(PI / height_m) * (PI * (v - 0.5)).sin();
            for ix in 0..PLATE_GRID_X {
                let u = (ix as f64 + 0.5) / PLATE_GRID_X as f64;
                let x = (u - 0.5) * width_m;
                let cx = (PI * (u - 0.5)).cos();
                let dcx = -(PI / width_m) * (PI * (u - 0.5)).sin();
                let z = arch_m * cx * cy;
                let dz_dx = arch_m * dcx * cy;
                let dz_dy = arch_m * cx * dcy;
                let norm = (dz_dx * dz_dx + dz_dy * dz_dy + 1.0).sqrt();
                elements.push(Element3D {
                    pos_m: [x, y, z],
                    normal_unit: [-dz_dx / norm, -dz_dy / norm, 1.0 / norm],
                    area_m2: patch_area,
                });
                uv.push([u, v]);
                centroid_z += z;
            }
        }
        let centroid_m = [0.0, 0.0, centroid_z / PLATE_ELEMS as f64];

        let fh_area = 0.5 * profile.fhole_area_m2.max(1e-6);
        let fh_x = 0.24 * width_m;
        let fh_y = -0.08 * height_m;
        let fh_z = 0.65 * arch_m;
        let apertures = vec![
            AperturePort3D {
                pos_m: [-fh_x, fh_y, fh_z],
                area_m2: fh_area,
            },
            AperturePort3D {
                pos_m: [fh_x, fh_y, fh_z],
                area_m2: fh_area,
            },
        ];
        let fhole_avg_dist_m = dist3(apertures[0].pos_m, [-0.085, 0.0, mic_dist_m]);

        // Derive physical SI Pa-per-normalized-rad scale directly from the primary B1+
        // monopole mode (`rho_0 / (2 pi R) * A_eff * omega_B1+ / spec.rad`) so both plate
        // and f-hole monopole apertures radiate in exact common SI Pascals.
        let b1p_hz = profile
            .param_bounds
            .iter()
            .find(|b| b.name == "corpus.b1_plus_hz")
            .map(|b| b.default_value)
            .unwrap_or(536.0);
        let b1p_spec = &profile.low_modes[4];
        let b1p_area = b1p_spec.cavity_area.abs().max(0.02);
        let b1p_rad = b1p_spec.rad.abs().max(0.1);
        let si_pa_scale = ((crate::phs::RHO_AIR / (2.0 * PI * mic_dist_m))
            * b1p_area
            * (TAU * b1p_hz)
            / b1p_rad)
            .max(1.0);

        Self {
            elements,
            uv,
            apertures,
            centroid_m,
            mic_dist_m,
            fhole_avg_dist_m,
            si_pa_scale,
        }
    }
}

#[inline]
fn orthotropic_orders(idx: usize) -> (usize, usize) {
    let i = idx.saturating_sub(LOW_CORPUS_MODES);
    let mx = 1 + ((i * 3) % 7);
    let my = 1 + ((i * 5 + i / 7) % 9);
    (mx, my)
}

fn plate_mode_shape(k: usize, u: f64, v: f64) -> f64 {
    let m11 = (PI * u).sin() * (PI * v).sin();
    if k < LOW_CORPUS_MODES {
        match k {
            0 => 0.35 * m11 + (PI * u).sin() * (2.0 * PI * v).sin(),
            1 | 2 => 0.55 * m11 + (2.0 * PI * u).sin() * (PI * v).sin(),
            3..=5 => m11,
            _ => 0.45 * m11 + (2.0 * PI * u).sin() * (2.0 * PI * v).sin(),
        }
    } else {
        let (mx, my) = orthotropic_orders(k);
        // Physical bass-bar / soundpost asymmetry imparts a monopole component to upper
        // arched-spruce eigenmodes (Weinreich 1997 / Bissinger 2008), preventing artificial
        // dead-mono dipole cancellations at the symmetric ORTF pair.
        0.65 * m11 + (mx as f64 * PI * u).sin() * (my as f64 * PI * v).sin()
    }
}

fn build_bowed_room_spec(profile: &BowedFamilyProfile, params: &BowedPhysicalParams) -> RoomSpec {
    let mut spec = RoomSpec::studio_chamber();
    let rt_lo = params.room_fdn_rt60_s.clamp(0.05, 20.0);
    spec.rt60_low_s = rt_lo;
    spec.rt60_high_s = (0.58 * rt_lo).clamp(0.05, 20.0);
    spec.crossover_hz = profile.fdn_lp_cutoff_hz.clamp(100.0, 12_000.0);
    spec
}

fn build_fhole_cavity(
    vol_m3: f64,
    area_m2: f64,
    a0_rigid_hz: f64,
    cavity_q: f64,
    damping_scale: f64,
) -> HelmholtzCavityPort {
    let omega = TAU * a0_rigid_hz.clamp(45.0, 520.0);
    let l_eff = (crate::phs::C_AIR * crate::phs::C_AIR * area_m2 / (vol_m3 * omega * omega))
        .clamp(0.008, 0.22);
    let mass_h = crate::phs::RHO_AIR * l_eff / area_m2.max(1e-6);
    let r_h = (mass_h * omega / cavity_q.max(4.0)) * damping_scale;
    HelmholtzCavityPort::from_geometry(vol_m3, area_m2, l_eff, r_h)
}

fn build_export_fdn(
    primes_48k: &[f64; BOWED_FDN_CH],
    rt60_s: f64,
    lp_cutoff_hz: f64,
    sr: f64,
    max_sr: f64,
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
        max_sr,
    )?;
    for ch in 0..BOWED_FDN_CH {
        fdn.set_port_angle(ch, 0.0);
    }
    Ok(fdn)
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn dist_and_unit(from: [f64; 3], to: [f64; 3]) -> (f64, [f64; 3]) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-9);
    (d, [dx / d, dy / d, dz / d])
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
