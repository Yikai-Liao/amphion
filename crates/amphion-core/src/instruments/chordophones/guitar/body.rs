//! Coupled classical guitar spruce top plate + rosewood back plate + rank-1 pneumatic
//! soundhole [`HelmholtzCavityPort`] (`A_0 ~ 98 Hz`, `T(1,1) ~ 210 Hz`, `B(1,1) ~ 256 Hz`)
//! + 3D retarded Rayleigh-Sommerfeld stereo radiation (`phs::radiation::ModalRayleighArray`
//! with `StereoORTF` + true soundhole monopole `AperturePort3D`) + strictly feed-forward
//! studio chamber (`room::FeedForwardRoom`) + zero-alloc Stage-2 [`PassiveBodyBpttPreset`]
//! support and off-RT Gate-G5 GPU table export.

use super::params::GuitarPhysicalParams;
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::chordophones::plucked::{
    ContinuumParams, PluckedContinuumZone, build_figure8_soundboard_3d, build_modal_shapes_3d,
    build_studio_room, compute_modal_rad_magnitudes, ordered_plate_mode_pairs,
    populate_plate_continuum,
};
use crate::instruments::{PassiveBodyBaseline, PassiveBodyBpttPreset};
use crate::math::simd;
use crate::phs::radiation::{
    AirMedium, AperturePort3D, MicArrayPreset, RayleighMicArray,
};
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec,
    ModalDiscretization, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use crate::room::{FeedForwardRoom, ROOM_FDN_CHANNELS};
use fearless_simd::Level;
use std::f64::consts::{PI, TAU};

/// Number of orthotropic fan-braced spruce top-plate modes (multiple of `SIMD_PAD = 8`).
pub const GUITAR_TOP_MODES: usize = 128;
/// Number of rosewood back-plate modes (multiple of `SIMD_PAD = 8`).
pub const GUITAR_BACK_MODES: usize = 16;
/// Number of late diffuse studio room FDN channels (`Fwht16`).
pub const GUITAR_FDN_CH: usize = ROOM_FDN_CHANNELS;
/// Number of explicit low-order fan-braced spruce top eigenmodes (`T(1,1)..T(3,2)`).
const LOW_TOP_MODES: usize = 8;
/// Authentic Torres/Hauser low-order mode indices `(m, n)`.
const LOW_TOP_ORDERS: [(usize, usize); LOW_TOP_MODES] = [
    (1, 1), // T(1,1) concert spruce monopole
    (1, 1), // T(1,1)_2 coupled top-back breathing monopole
    (2, 1), // T(2,1) cross-bout dipole
    (1, 2), // T(1,2)- longitudinal dipole
    (1, 2), // T(1,2)+ longitudinal dipole
    (3, 1), // T(3,1) tripole
    (2, 2), // T(2,2) quadrupole
    (3, 2), // T(3,2) continuum handoff
];
/// Representative spruce top-plate mode indices for GPU table & Stage-2 BPTT export.
const GUITAR_FDN_MODES: [usize; GUITAR_FDN_CH] = [
    0, 1, 2, 4, 6, 8, 11, 14, 18, 22, 27, 32, 38, 45, 53, 61,
];
/// Base FDN port angle exported to Stage-2 BPTT & off-RT GPU tables.
const BASE_FDN_PORT_ANGLE: f64 = 0.036;
/// Classical guitar circular soundhole radius (`m`, 85 mm diameter).
const SOUNDHOLE_RADIUS_M: f64 = 0.0425;
/// Classical guitar internal air cavity volume (`m^3`, 15.5 L).
const CAVITY_VOL_M3: f64 = 0.0155;

/// Coupled classical guitar body (spruce top + rosewood back + Helmholtz soundhole + 3D radiation
/// + strictly feed-forward studio chamber).
#[derive(Clone, Debug)]
pub struct GuitarBody {
    /// Orthotropic fan-braced spruce top plate (`PrewarpedCayley`).
    pub top_bank: ModalBank,
    /// Rosewood back plate coupled via the shared compressible air cavity (`PrewarpedCayley`).
    pub back_bank: ModalBank,
    /// Soundhole Helmholtz cavity oscillator (`A_0 ~ 98 Hz`).
    pub cavity: HelmholtzCavityPort,
    /// Strictly feed-forward studio chamber room processor (bit-exact dry at `room_mix == 0.0`).
    pub room: FeedForwardRoom,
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
    /// 3D retarded Rayleigh-Sommerfeld stereo array (`StereoORTF` + soundhole `AperturePort3D`, exact `dv/dt`).
    rad_array: RayleighMicArray,
    phi_elem_mode: Box<[f64]>,
    elem_vel_buf: Box<[f64]>,
    simd_level: Level,
    mode_orders: Box<[(usize, usize)]>,
    mode_rad_amp: Box<[f64]>,
    base_mic_distance_m: f64,
    base_top_mass_kg: f64,
    live_rad_scale: f64,
    last_room_mix: f64,
    last_rt60_low_s: f64,
    /// Current sample rate (`Hz`).
    sample_rate_hz: f64,
    // Pre-allocated zero-RT-alloc scratch buffer for scaled/BPTT modal projection.
    proj_p_buf: Box<[f64]>,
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
        let room = build_studio_room(params.room_fdn_rt60_s, sample_rate_hz)?;

        let zt = vec![0.0; GUITAR_TOP_MODES];
        let zb = vec![0.0; GUITAR_BACK_MODES];
        let bridge_v_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let bridge_h_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let top_area_acc = ModalAccess::from_normalized(&zt, top_bank.padded_len);
        let back_area_acc = ModalAccess::from_normalized(&zb, back_bank.padded_len);

        let mut mode_orders = Vec::with_capacity(GUITAR_TOP_MODES);
        mode_orders.extend_from_slice(&LOW_TOP_ORDERS);
        for pair in ordered_plate_mode_pairs(0.37 / 0.48, GUITAR_TOP_MODES) {
            if mode_orders.len() >= GUITAR_TOP_MODES {
                break;
            }
            if !LOW_TOP_ORDERS.contains(&pair) {
                mode_orders.push(pair);
            }
        }
        while mode_orders.len() < GUITAR_TOP_MODES {
            let i = mode_orders.len();
            mode_orders.push((1 + i % 10, 1 + (i / 10) % 6));
        }

        let r_mic = (params.body_mic_distance_m * 0.72).clamp(0.25, 2.0);
        let init_surface = build_guitar_surface(1.0);
        let init_mics = MicArrayPreset::StereoORTF { distance_m: r_mic }.capsules()?;
        let n_elems = init_surface.elements.len();
        let rad_array = RayleighMicArray::new_with_max_sample_rate(
            &init_surface.elements,
            &init_surface.apertures,
            &init_mics,
            AirMedium::standard_20c(),
            sample_rate_hz,
            96_000.0_f64.max(sample_rate_hz),
        )?;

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
            rad_array,
            phi_elem_mode: vec![0.0; n_elems * GUITAR_TOP_MODES].into_boxed_slice(),
            elem_vel_buf: vec![0.0; n_elems].into_boxed_slice(),
            simd_level: Level::new(),
            mode_orders: mode_orders.into_boxed_slice(),
            mode_rad_amp: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
            base_mic_distance_m: r_mic,
            base_top_mass_kg: params.body_top_mass_kg.max(0.03),
            live_rad_scale: 1.0,
            last_room_mix: 0.5,
            last_rt60_low_s: params.room_fdn_rt60_s.clamp(0.05, 0.55),
            sample_rate_hz,
            proj_p_buf: vec![0.0; GUITAR_TOP_MODES].into_boxed_slice(),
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
        body.apply_params(params, 1.0, 0.5);
        body.rebuild_radiation_array(params, 1.0)?;
        Ok(body)
    }

    /// Borrows the underlying strictly feed-forward studio chamber room processor.
    #[inline]
    pub fn room(&self) -> &FeedForwardRoom {
        &self.room
    }

    /// Active pairwise-coprime odd-prime FDN delay lengths in samples.
    #[inline]
    pub fn fdn_delay_lengths(&self) -> &[usize; GUITAR_FDN_CH] {
        self.room.delay_lengths_samples()
    }

    /// Sets live close-mic room mix (flushing room rings immediately when `<= 0.0`).
    #[inline]
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.last_room_mix = room_mix.clamp(0.0, 1.0);
        if self.last_room_mix <= 0.0 {
            self.room.reset();
        }
    }

    /// Re-discretizes top plate, back plate, Helmholtz cavity, 3D radiation rings, and room
    /// with zero heap allocation.
    pub fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str> {
        self.sample_rate_hz = sample_rate_hz;
        self.top_bank.prepare(sample_rate_hz)?;
        self.back_bank.prepare(sample_rate_hz)?;
        self.cavity.prepare(sample_rate_hz)?;
        self.rad_array.prepare(sample_rate_hz)?;
        self.room.prepare(sample_rate_hz)?;
        Ok(())
    }

    /// Clears dynamic state across plates, Helmholtz cavity, 3D radiation rings, and room.
    pub fn reset(&mut self) {
        self.top_bank.reset();
        self.back_bank.reset();
        self.cavity.reset();
        self.rad_array.reset();
        self.room.reset();
    }

    /// Rebuilds the 3D retarded [`RayleighMicArray`] geometry off the RT audio thread
    /// (called during construction and `apply_physical_params`).
    pub fn rebuild_radiation_array(
        &mut self,
        params: &GuitarPhysicalParams,
        size_scale: f64,
    ) -> Result<(), &'static str> {
        let r_mic = (params.body_mic_distance_m * 0.72).clamp(0.25, 2.0);
        let surface = build_guitar_surface(size_scale);
        let mics = MicArrayPreset::StereoORTF { distance_m: r_mic }.capsules()?;
        let phi_me = build_modal_shapes_3d(&surface, &self.mode_orders, &self.mode_rad_amp, None);
        let n_elems = surface.elements.len();
        let mut phi_em = vec![0.0_f64; n_elems * GUITAR_TOP_MODES];
        for k in 0..GUITAR_TOP_MODES {
            for e in 0..n_elems {
                phi_em[e * GUITAR_TOP_MODES + k] = phi_me[k * n_elems + e];
            }
        }
        self.rad_array = RayleighMicArray::new_with_max_sample_rate(
            &surface.elements,
            &surface.apertures,
            &mics,
            AirMedium::standard_20c(),
            self.sample_rate_hz,
            96_000.0_f64.max(self.sample_rate_hz),
        )?;
        self.phi_elem_mode = phi_em.into_boxed_slice();
        self.elem_vel_buf = vec![0.0_f64; n_elems].into_boxed_slice();
        self.base_mic_distance_m = r_mic;
        self.base_top_mass_kg = params.body_top_mass_kg.max(0.03);
        self.live_rad_scale = 1.0;

        compute_modal_rad_magnitudes(
            &surface.elements,
            &mics,
            &phi_me,
            &self.top_bank.freq_hz[..GUITAR_TOP_MODES],
            &mut self.si_base_rad_l,
            &mut self.si_base_rad_r,
        );
        self.sync_fdn_bptt_baseline(params);
        Ok(())
    }

    /// Rebuilds top-plate, back-plate, Helmholtz cavity, and room RT60 strictly in place
    /// (zero heap allocation, RT-safe for `set_macros`).
    pub fn apply_params(
        &mut self,
        params: &GuitarPhysicalParams,
        size_scale: f64,
        room_mix: f64,
    ) {
        self.build_si_baseline_in_place(params, size_scale);
        let mut avg_rt60 = 0.0_f64;
        if self.bptt_active {
            for k in 0..GUITAR_TOP_MODES {
                self.top_bank.sigma_s_inv[k] =
                    (self.si_base_sigma[k] * self.bptt_sigma_ratio[k]).clamp(0.5, 18_000.0);
                self.bridge_v_acc.phi[k] = self.si_base_bv[k] * self.bptt_adm_ratio[k];
                self.bridge_h_acc.phi[k] = self.si_base_bh[k] * self.bptt_adm_ratio[k];
            }
            for ch in 0..GUITAR_FDN_CH {
                avg_rt60 += self.si_base_fdn_rt60_s[ch] * self.bptt_fdn_rt60_ratio[ch];
            }
            avg_rt60 /= GUITAR_FDN_CH as f64;
        } else {
            avg_rt60 = self.si_base_fdn_rt60_s.iter().sum::<f64>();
            avg_rt60 /= GUITAR_FDN_CH as f64;
        }
        let rt_low = avg_rt60.clamp(0.05, 0.55);
        if (rt_low - self.last_rt60_low_s).abs() > 1e-12 {
            let rt_high = (rt_low * 0.56).clamp(0.05, 20.0);
            let _ = self.room.set_rt60(rt_low, rt_high, 1_800.0);
            self.last_rt60_low_s = rt_low;
        }

        let effective_mix = if params.room_fdn_wet <= 1e-12 {
            0.0
        } else {
            room_mix.clamp(0.0, 1.0)
        };
        self.set_room_mix(effective_mix);
        self.finalize_modal_caches();
    }

    /// Captures the un-attenuated SI [`PassiveBodyBaseline`] (free of any BPTT overlay) for
    /// Stage-2 passive vibroacoustic BPTT calibration.
    pub fn body_bptt_baseline(&self) -> Result<PassiveBodyBaseline, &'static str> {
        let mut fdn_gain = Vec::with_capacity(GUITAR_FDN_CH);
        let sr = self.sample_rate_hz.max(1.0);
        let lens = self.room.delay_lengths_samples();
        for ch in 0..GUITAR_FDN_CH {
            let tau = lens[ch] as f64 / sr;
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
        let lens = self.room.delay_lengths_samples();
        for ch in 0..GUITAR_FDN_CH {
            if ch < ops.fdn_gain.len() {
                let base_phi = self.si_base_fdn_phi[ch].max(1e-9);
                self.bptt_fdn_phi_ratio[ch] = (ops.fdn_phi[ch] / base_phi).clamp(0.0, 20.0);
                let g = ops.fdn_gain[ch].clamp(1e-6, 0.999_999);
                let tau = lens[ch] as f64 / sr;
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

    fn sync_fdn_bptt_baseline(&mut self, params: &GuitarPhysicalParams) {
        let mut rad_sq = 0.0_f64;
        for &m in &self.fdn_modes {
            let k = m.min(GUITAR_TOP_MODES - 1);
            rad_sq += 0.5
                * (self.si_base_rad_l[k] * self.si_base_rad_l[k]
                    + self.si_base_rad_r[k] * self.si_base_rad_r[k]);
        }
        let scale = params.room_fdn_wet * rad_sq.sqrt().max(0.5);
        let norm = 1.0 / (GUITAR_FDN_CH as f64).sqrt();
        for ch in 0..GUITAR_FDN_CH {
            let sign = if ch % 4 < 2 { 1.0 } else { -1.0 };
            if ch % 2 == 0 {
                self.si_base_fdn_rad_l[ch] = norm * sign * scale;
                self.si_base_fdn_rad_r[ch] = 0.0;
            } else {
                self.si_base_fdn_rad_l[ch] = 0.0;
                self.si_base_fdn_rad_r[ch] = norm * sign * scale;
            }
        }
    }

    fn build_si_baseline_in_place(&mut self, params: &GuitarPhysicalParams, size_scale: f64) {
        use crate::phs::{C_AIR, RHO_AIR};

        let inv_sz = (1.0 / size_scale.clamp(0.75, 1.35)).clamp(0.74, 1.33);
        let a0_hz = params.body_a0_freq_hz * inv_sz;
        let t1_hz = params.body_t1_freq_hz * inv_sz;
        let b1_hz = params.body_back_freq_hz * inv_sz;
        let m_top = params.body_top_mass_kg.max(0.03);
        let inv_sqrt_m = 1.0 / m_top.sqrt();
        let r_mic = (params.body_mic_distance_m * 0.72).clamp(0.25, 2.0);
        self.live_rad_scale =
            (self.base_mic_distance_m / r_mic) * (self.base_top_mass_kg / m_top).sqrt();

        self.bridge_v_acc.phi.fill(0.0);
        self.bridge_h_acc.phi.fill(0.0);
        self.top_area_acc.phi.fill(0.0);
        self.back_area_acc.phi.fill(0.0);

        let w_a0 = TAU * a0_hz;
        let mut c_plates_dyn = 0.0_f64;

        // 1. Signature low-order Torres/Hauser fan-braced spruce top-plate eigenmodes (~195..685 Hz):
        //    (freq_ratio, Q, bridge_v_norm, piston_area_m2, rad_shape_weight)
        let low_top: [(f64, f64, f64, f64, f64); LOW_TOP_MODES] = [
            (0.98, 7.1, 0.96, 0.035, 0.39), // T(1,1) concert spruce monopole
            (1.20, 7.0, 0.62, 0.012, 1.25), // T(1,1)_2 coupled top-back breathing monopole
            (1.63, 5.2, 0.64, 0.004, 2.48), // T(2,1) fan-braced cross-bout mode
            (1.84, 5.3, 0.43, 0.002, 1.02), // T(1,2)- lower longitudinal dipole
            (2.14, 5.4, 0.38, 0.001, 0.84), // T(1,2)+ upper longitudinal dipole
            (2.48, 5.8, 0.60, 0.002, 1.80), // T(3,1) tripole net-monopole
            (2.86, 5.5, 0.56, 0.001, 1.75), // T(2,2) quadrupole
            (3.36, 5.8, 0.44, 0.000, 1.05), // T(3,2) smooth continuum handoff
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
            self.mode_rad_amp[k] = rad_w * inv_sqrt_m;
        }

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
        const GUITAR_CONT_ZONES: [PluckedContinuumZone; 1] =
            [PluckedContinuumZone { base: 1.0, slope: 0.0, min_weight: 1.0 }];
        populate_plate_continuum(
            &mut self.top_bank,
            core::slice::from_mut(&mut self.bridge_v_acc),
            core::slice::from_mut(&mut self.bridge_h_acc),
            &mut self.top_area_acc,
            &mut self.mode_rad_amp,
            &ContinuumParams {
                n_low: LOW_TOP_MODES,
                n_total: GUITAR_TOP_MODES,
                f_start: (t1_hz * 3.65).max(720.0),
                f_end: 14_000.0,
                f_max: 14_600.0,
                jitter: 0.014,
                q_base: 9.5,
                q_hf_drop: 0.30,
                q_ref_hz: 2_500.0,
                q_floor: 8.0,
                sigma_scale: params.body_damping_scale,
                sigma_clamp: (36.0, 9_500.0),
                hf_fc: params.body_hf_rolloff_hz.max(1_200.0),
                wood_lp_exp: 0.60,
                bridge_lp_hz: 8_500.0,
                bridge_lp_exp: 0.25,
                bridge_amp: 0.56,
                bridge_h_ratio: 0.30,
                rad_amp: 1.62,
                amp_var_scale: 0.20,
                inv_sqrt_m,
                zones: &GUITAR_CONT_ZONES,
                zone_gains: &[1.0],
            },
        );

        for k in 0..GUITAR_TOP_MODES {
            self.si_base_sigma[k] = self.top_bank.sigma_s_inv[k];
            self.si_base_bv[k] = self.bridge_v_acc.phi[k];
            self.si_base_bh[k] = self.bridge_h_acc.phi[k];
        }
        self.sync_fdn_bptt_baseline(params);
        for ch in 0..GUITAR_FDN_CH {
            self.si_base_fdn_phi[ch] = BASE_FDN_PORT_ANGLE;
            self.si_base_fdn_rt60_s[ch] = params.room_fdn_rt60_s * (0.88 + 0.015 * ch as f64);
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

    /// Projects 3D retarded stereo acoustic pressure (`Pa`) from exact surface acceleration
    /// `dv_e/dt` + circular soundhole monopole (`-u_h_mid`), then superimposes strictly
    /// feed-forward `FeedForwardRoom`.
    ///
    /// Returns `((out_l, out_r), room_dissipated_j, room_external_work_j)`.
    #[inline]
    pub fn step_and_radiate_stereo(
        &mut self,
        u_h_mid: f64,
        params: &GuitarPhysicalParams,
        room_mix: f64,
        lossless_audit: bool,
    ) -> ((f64, f64), f64, f64) {
        let p_slice: &[f64] = if self.bptt_active {
            let s = self.live_rad_scale;
            for k in 0..GUITAR_TOP_MODES {
                self.proj_p_buf[k] = self.top_bank.p[k] * (s * self.bptt_rad_ratio[k]);
            }
            &self.proj_p_buf
        } else if (self.live_rad_scale - 1.0).abs() > 1e-12 {
            let s = self.live_rad_scale;
            for k in 0..GUITAR_TOP_MODES {
                self.proj_p_buf[k] = self.top_bank.p[k] * s;
            }
            &self.proj_p_buf
        } else {
            &self.top_bank.p[..GUITAR_TOP_MODES]
        };
        let n_elems = self.elem_vel_buf.len();
        let lvl = self.simd_level;
        for e in 0..n_elems {
            let row = &self.phi_elem_mode[e * GUITAR_TOP_MODES..(e + 1) * GUITAR_TOP_MODES];
            self.elem_vel_buf[e] = simd::dot_f64(lvl, row, p_slice);
        }
        // Outward soundhole volume velocity `-u_h_mid` produces exact retarded monopole pressure
        // `p_h(x_m, t) = -rho_0 / (4 pi R) * D(theta) * dU_h/dt(t - R/c_0)`.
        let ap_flow = [-params.cavity_rad_mix * u_h_mid * self.live_rad_scale];
        let (p_l, p_r) = self.rad_array.step_stereo(&self.elem_vel_buf, &ap_flow);
        let eff_mix = if lossless_audit || params.room_fdn_wet <= 1e-12 {
            0.0
        } else {
            room_mix.clamp(0.0, 1.0)
        };
        if eff_mix <= 0.0 {
            let out = self.room.process_stereo(p_l, p_r, 0.0);
            return (out, 0.0, 0.0);
        }
        let out = self.room.process_stereo(p_l, p_r, eff_mix);
        let rled = self.room.last_step_energy();
        (out, rled.dissipated_j, rled.external_work_j)
    }

    /// Enables or disables lossless Hamiltonian audit mode across plates, cavity, and resets room.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.top_bank.set_lossless_audit(enabled);
        self.back_bank.set_lossless_audit(enabled);
        self.cavity.set_lossless_audit(enabled);
        if enabled {
            self.room.reset();
        }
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

    /// Stored recursive FDN wave energy inside the feed-forward studio chamber (`0.0` when dry).
    pub fn fdn_energy_j(&self) -> f64 {
        self.room.fdn_energy_j()
    }

    /// Gate G9 narrow-waist primitive execution counters.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.top_bank.usage_counters();
        c.merge(self.back_bank.usage_counters());
        c.merge(self.cavity.usage_counters());
        c
    }

    /// Off-RT export of 512-mode GPU spruce top + 16-ch FWHT FDN snapshot tables
    /// (for `amphion-gpu/tests/modal_body_gpu.rs` compatibility without holding a live FDN mirror).
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        let sr = self.sample_rate_hz.max(1.0);
        let lens = self.room.delay_lengths_samples();
        let delays: Vec<f64> = lens.iter().map(|&n| n as f64 / sr).collect();
        let rt60s: Vec<f64> = self
            .si_base_fdn_rt60_s
            .iter()
            .map(|&r| r.clamp(0.05, 2.0))
            .collect();
        let mut fdn = UnitaryFdnBank::new(
            FdnMixerKind::Fwht16,
            &delays,
            &rt60s,
            4_500.0,
            sr,
            96_000.0_f64.max(sr),
        )
        .expect("build guitar FDN snapshot");
        let mix = self.last_room_mix;
        if mix > 1e-12 {
            for ch in 0..GUITAR_FDN_CH {
                fdn.set_port_angle(ch, self.si_base_fdn_phi[ch] * mix);
                fdn.rad_l[ch] = self.si_base_fdn_rad_l[ch] * mix;
                fdn.rad_r[ch] = self.si_base_fdn_rad_r[ch] * mix;
            }
        } else {
            for ch in 0..GUITAR_FDN_CH {
                fdn.set_port_angle(ch, 0.0);
                fdn.rad_l[ch] = 0.0;
                fdn.rad_r[ch] = 0.0;
            }
        }
        ChordophoneGpuBodyTables::from_modal_and_fdn(
            &self.top_bank,
            &self.bridge_v_acc.phi,
            &self.bridge_h_acc.phi,
            &self.si_base_rad_l,
            &self.si_base_rad_r,
            &fdn,
            &self.fdn_modes,
            512,
            sr,
        )
    }
}

fn build_guitar_surface(size_scale: f64) -> crate::instruments::chordophones::plucked::SoundboardSurface3D {
    let s = size_scale.clamp(0.75, 1.35);
    let soundhole = AperturePort3D {
        pos_m: [0.0, 0.085 * s, 0.0],
        area_m2: PI * SOUNDHOLE_RADIUS_M * SOUNDHOLE_RADIUS_M * s * s,
    };
    let mut surface = build_figure8_soundboard_3d(
        0.37 * s,
        0.24 * s,
        0.28 * s,
        0.48 * s,
        48.0_f64.to_radians(),
        5,
        6,
        Some(soundhole),
    );
    // Authentic studio classical-guitar miking: position body offset -0.14 m from mic axis
    // so the StereoORTF pair aims off-axis toward the 12th-fret / upper-bout transition.
    let x_shift = -0.14 * s;
    for elem in &mut surface.elements {
        elem.pos_m[0] += x_shift;
    }
    for ap in &mut surface.apertures {
        ap.pos_m[0] += x_shift;
    }
    surface
}

fn build_guitar_cavity(a0_rigid_hz: f64, damping_scale: f64) -> HelmholtzCavityPort {
    use crate::phs::{C_AIR, RHO_AIR};
    let area_m2 = PI * SOUNDHOLE_RADIUS_M * SOUNDHOLE_RADIUS_M;
    let omega = TAU * a0_rigid_hz.clamp(65.0, 165.0);
    let l_eff = (C_AIR * C_AIR * area_m2 / (CAVITY_VOL_M3 * omega * omega)).clamp(0.025, 0.16);
    let mass_h = RHO_AIR * l_eff / area_m2;
    let r_h = (mass_h * omega / 22.0) * damping_scale.max(0.25).sqrt();
    HelmholtzCavityPort::from_geometry(CAVITY_VOL_M3, area_m2, l_eff, r_h)
}
